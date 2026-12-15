"""Checks for target isolation, gene joins, missingness and exchange symmetry."""
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import fusion
import evaluate_fusion


class FusionProtocolTests(unittest.TestCase):
    def test_training_loader_never_opens_test(self):
        actual = fusion.legacy_common.load_npz
        opened = []
        def guarded(path):
            opened.append(Path(path).name)
            self.assertIn(Path(path).name, ["train.npz", "val.npz"])
            return actual(path)
        with patch.object(fusion.legacy_common, "load_npz", side_effect=guarded):
            for seed in range(1, 6):
                fusion.legacy_common.training_data(seed)
        self.assertEqual(len(opened), 10)

    def test_gene_alignment_availability_and_unchanged_targets(self):
        for seed in range(1, 6):
            train, val, _ = fusion.legacy_common.training_data(seed)
            views = fusion.external_features(seed, 32)
            for source in [train, val]:
                original_target = source["residual"].copy()
                for name, modalities in fusion.FUSIONS.items():
                    tokens = fusion.fused_tokens(source, views, name)
                    self.assertEqual(tokens.shape, (len(source["conditions"]), 2, 64 + 33 * len(modalities)))
                    np.testing.assert_array_equal(tokens[:, :, :64], source["pair_embeddings"])
                    offset = 64
                    for modality in modalities:
                        view = views[modality]
                        index = {g: i for i, g in enumerate(view["genes"])}
                        for i, condition in enumerate(source["conditions"]):
                            for j, gene in enumerate(condition.split("+")):
                                k = index[gene]
                                np.testing.assert_array_equal(tokens[i, j, offset:offset + 32], view["embeddings"][k])
                                self.assertEqual(tokens[i, j, offset + 32], float(view["available"][k]))
                        offset += 33
                    np.testing.assert_array_equal(original_target, source["residual"])
            test = fusion.legacy_common.load_npz(fusion.LEGACY / f"cache/seed{seed}/test.npz")
            self.assertNotIn("truth_mean", test)
            self.assertNotIn("residual", test)

    def test_neural_zero_initialization_and_exchange_symmetry(self):
        torch.manual_seed(9)
        for dim in [97, 130]:
            tokens = torch.randn(4, 2, dim)
            for method in fusion.NEURAL:
                model = fusion.FusionHead(method, dim, 11).eval()
                with torch.no_grad():
                    torch.testing.assert_close(model(tokens), torch.zeros(4, 11), atol=0, rtol=0)
                    model.residual.head.weight.normal_()
                    model.residual.head.bias.normal_()
                    torch.testing.assert_close(model(tokens), model(tokens.flip(1)), atol=1e-5, rtol=1e-5)

    def test_classical_exchange_symmetry(self):
        tokens = np.random.default_rng(3).normal(size=(5, 2, 130))
        np.testing.assert_array_equal(fusion.legacy_models.pair_features(tokens),
                                      fusion.legacy_models.pair_features(tokens[:, ::-1]))

    def test_missing_fit_blocks_test_labels_and_de_metadata(self):
        with tempfile.TemporaryDirectory() as folder:
            experiment = Path(folder)
            fusion.dump(experiment / "experiment.json", dict(config=dict(seeds=[1],
                fusions=["gears_genept"], methods=["mlp"])))
            with patch.object(fusion.legacy_eval, "metric_metadata") as metadata, \
                    patch.object(fusion.legacy_eval, "test_data") as truth:
                with self.assertRaisesRegex(ValueError, "fit missing"):
                    evaluate_fusion.evaluate(experiment)
                metadata.assert_not_called()
                truth.assert_not_called()

    def test_mean_residual_remains_embedding_independent(self):
        for seed in range(1, 6):
            train, val, _ = fusion.legacy_common.training_data(seed)
            root = fusion.LEGACY / f"results/mean_residual/seed{seed}"
            info = fusion.read_json(root / "run_info.json")
            with (root / info["checkpoint"]).open("rb") as f:
                saved = pickle.load(f)
            constant = train["residual"].mean(axis=0)
            mse = fusion.legacy_train.mse
            use_mean = mse(np.broadcast_to(constant, val["residual"].shape), val["residual"]) < \
                       mse(np.zeros_like(val["residual"]), val["residual"])
            if use_mean:
                np.testing.assert_array_equal(saved["constant"], constant)
            else:
                self.assertIsNone(saved["constant"])
            self.assertIsNone(saved["estimator"])


if __name__ == "__main__":
    torch.set_num_threads(4)
    unittest.main(verbosity=2)
