"""Scientific checks for dimension search and validation-only selection."""
import tempfile
import unittest
import pickle
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from search_core import (build_selection, candidates, fusion, prep, sliced_views,
                         validation_de_indices)
from evaluate_search import evaluate_and_report
from compact_ridge import compact_checkpoint


class SearchProtocolTests(unittest.TestCase):
    def test_compact_ridge_preserves_fitted_predictions(self):
        rng = np.random.default_rng(12)
        x, y, v = rng.normal(size=(11, 30)), rng.normal(size=(11, 7)), rng.normal(size=(4, 30))
        estimator = make_pipeline(StandardScaler(), Ridge(alpha=.001, solver="cholesky")).fit(x, y)
        expected = estimator.predict(v)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with (root / "checkpoint.pkl").open("wb") as f:
                pickle.dump(dict(estimator=estimator), f)
            compact_checkpoint(root, x, y, v)
            with (root / "checkpoint.pkl").open("rb") as f:
                restored = pickle.load(f)
            np.testing.assert_allclose(restored["estimator"].predict(v), expected, atol=1e-11, rtol=1e-9)

    def test_full_and_asymmetric_grid(self):
        grid = candidates([8, 16, 32, 64], [8, 16, 32, 63])
        self.assertEqual(len(grid), 24)
        self.assertIn(("gears_genept_depmap", 64, 32), grid)
        self.assertIn(("gears_genept_depmap", 8, 63), grid)
        self.assertIn(("gears_depmap", 0, 63), grid)

    def test_independent_feature_slicing(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            out = root / "features/seed1"
            out.mkdir(parents=True)
            for name in ["genept", "depmap"]:
                np.savez_compressed(out / f"{name}.npz", genes=np.array(["A", "B"]),
                    embeddings=np.arange(128).reshape(2, 64), available=np.array([True, False]))
            views = sliced_views(root, 1, 8, 16)
            data = dict(conditions=np.array(["A+B"]), pair_embeddings=np.zeros((1, 2, 64)))
            tokens = fusion.fused_tokens(data, views, "gears_genept_depmap")
            self.assertEqual(tokens.shape, (1, 2, 90))
            np.testing.assert_array_equal(tokens[0, 0, 64:72], np.arange(8))
            np.testing.assert_array_equal(tokens[0, 0, 73:89], np.arange(16))
            self.assertEqual(tokens[0, 1, 72], 0)
            self.assertEqual(tokens[0, 1, 89], 0)

    def test_pca_prefix_equivalence_and_training_only_fit(self):
        rng = np.random.default_rng(3)
        raw = rng.normal(size=(18, 21))
        genes = np.array([f"G{i}" for i in range(18)])
        available = np.ones(18, dtype=bool)
        available[-1] = False
        train = np.arange(18) < 12
        for name in ["genept", "depmap"]:
            x = raw.copy()
            if name == "depmap":
                x[:12, 0] = np.nan
                x[3, 4] = np.nan
            with tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                for dim in [4, 8]:
                    out = root / str(dim)
                    out.mkdir()
                    with threadpool_limits(limits=1):
                        prep.fit_view(name, x, available, genes, train, dim, out)
                small = fusion.legacy_common.load_npz(root / f"4/{name}_4.npz")
                large = fusion.legacy_common.load_npz(root / f"8/{name}_8.npz")
                np.testing.assert_allclose(small["embeddings"], large["embeddings"][:, :4], atol=1e-12)
                np.testing.assert_array_equal(large["fit_genes"], genes[train & available])
                self.assertTrue(np.all(large["embeddings"][~available] == 0))

    def test_selection_is_within_split_and_ignores_test_metrics(self):
        rows = []
        for seed in [1, 2]:
            for dim in [8, 16]:
                rows.append(dict(seed=seed, fusion="gears_genept_depmap", method="ridge",
                    genept_dim=dim, depmap_dim=8, external_dim=dim + 8,
                    val_mse=1 if (seed == 1) == (dim == 8) else 2,
                    val_top20_de_mse=1 if (seed == 1) == (dim == 16) else 2,
                    test_mse=-1000 if dim == 16 else 1000))
        trials = pd.DataFrame(rows)
        baseline = pd.DataFrame([dict(seed=s, fusion="baseline", method="additive_gears",
            genept_dim=0, depmap_dim=0, external_dim=0, val_mse=10, val_top20_de_mse=10) for s in [1, 2]])
        chosen = build_selection(trials, baseline)
        per = chosen.loc[chosen.selection.eq("per_method_dimensions")].set_index(["objective", "seed"])
        self.assertEqual(per.loc[("all_gene", 1), "genept_dim"], 8)
        self.assertEqual(per.loc[("all_gene", 2), "genept_dim"], 16)
        self.assertEqual(per.loc[("top20_de", 1), "genept_dim"], 16)
        altered = build_selection(trials.assign(test_mse=-trials.test_mse), baseline)
        np.testing.assert_array_equal(chosen.genept_dim, altered.genept_dim)

    def test_test_evaluation_is_blocked_before_selection_lock(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            fusion.dump(root / "search.json", dict(selection_locked=False))
            with patch.object(fusion.legacy_eval, "metric_metadata") as meta, \
                    patch.object(fusion.legacy_eval, "test_data") as truth:
                with self.assertRaisesRegex(ValueError, "not locked"):
                    evaluate_and_report(root)
                meta.assert_not_called()
                truth.assert_not_called()

    def test_real_pca_limits_and_validation_indices(self):
        limits = []
        for seed in range(1, 6):
            train, val, _ = fusion.legacy_common.training_data(seed)
            views = fusion.external_features(seed, 32)
            limits.append(len(views["depmap"]["fit_genes"]) - 1)
            indices = validation_de_indices(val["conditions"])
            self.assertEqual(indices.shape, (len(val["conditions"]), 20))
            self.assertTrue(np.all(indices < train["residual"].shape[1]))
        self.assertEqual(min(limits), 63)


if __name__ == "__main__":
    fusion.torch.set_num_threads(4)
    unittest.main(verbosity=2)
