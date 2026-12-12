"""Scientific protocol checks: isolation, frozen features and set symmetry."""
import json
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import common
import evaluate
from common import BASE, HERE, METHODS, digest, load_npz, training_data
from models import neural_model, pair_features
from train import fit_classical


class ProtocolTests(unittest.TestCase):
    def test_test_features_have_no_targets_and_reuse_existing_hybrid(self):
        for seed in range(1, 6):
            cache = load_npz(HERE / "cache" / f"seed{seed}/test.npz")
            self.assertNotIn("truth_mean", cache)
            self.assertNotIn("residual", cache)
            path = BASE / "additive_withgreas_baseline/results" / f"additive_gears_seed{seed}/condition_means.npz"
            with np.load(path) as saved:
                index = {p: i for i, p in enumerate(saved["conditions"])}
                np.testing.assert_array_equal(cache["base_prediction"],
                    saved["pred_mean"][[index[p] for p in cache["conditions"]]])

    def test_fit_loader_can_only_open_training_and_validation_npz(self):
        real_loader = common.load_npz
        opened = []
        def guard(path):
            opened.append(Path(path).name)
            self.assertIn(Path(path).name, ["train.npz", "val.npz"])
            return real_loader(path)
        with patch.object(common, "load_npz", side_effect=guard):
            for seed in range(1, 6):
                train, val, info = training_data(seed)
                self.assertFalse(set(train["conditions"]) & set(val["conditions"]))
                self.assertFalse(set(train["conditions"]) & set(info["split_conditions"]["test"]))
                self.assertFalse(set(val["conditions"]) & set(info["split_conditions"]["test"]))
        self.assertEqual(len(opened), 10)

    def test_checkpoint_files_unchanged_after_fitting(self):
        for seed in range(1, 6):
            info = json.loads((HERE / "cache" / f"seed{seed}/manifest.json").read_text())
            self.assertEqual(digest(BASE / info["checkpoint"]), info["checkpoint_sha256"])
            self.assertEqual(info["embedding_stage"], "GEARS pert_emb -> GO sim_layers, before sum and pert_fuse")
            self.assertTrue(info["frozen_gears"])

    def test_nonzero_neural_heads_are_exchange_invariant(self):
        torch.manual_seed(7)
        tokens = torch.randn(5, 2, 64)
        for method in ["set_transformer", "mlp", "bilinear"]:
            model = neural_model(method, 9).eval()
            with torch.no_grad():
                model.head.weight.normal_()
                model.head.bias.normal_()
                original = model(tokens)
                swapped = model(tokens.flip(1))
            torch.testing.assert_close(original, swapped, atol=1e-5, rtol=1e-5)

    def test_classical_pair_features_are_exchange_invariant(self):
        tokens = np.random.default_rng(7).normal(size=(8, 2, 64))
        np.testing.assert_array_equal(pair_features(tokens), pair_features(tokens[:, ::-1]))

    def test_normalization_uses_training_tokens_only(self):
        for seed in range(1, 6):
            train, _, _ = training_data(seed)
            expected = train["pair_embeddings"].astype(np.float64).mean(axis=(0, 1))
            for method in ["set_transformer", "mlp", "bilinear"]:
                checkpoint = torch.load(HERE / "results" / method / f"seed{seed}/checkpoint.pt",
                                        map_location="cpu", weights_only=True)
                np.testing.assert_array_equal(checkpoint["input_mean"], expected)

    def test_bad_validation_correction_reverts_to_zero(self):
        tokens = np.random.default_rng(0).normal(size=(4, 2, 64))
        train = dict(pair_embeddings=tokens, residual=np.ones((4, 3)))
        val = dict(pair_embeddings=tokens[:2], residual=-np.ones((2, 3)))
        with tempfile.TemporaryDirectory() as temporary:
            info = fit_classical("mean_residual", train, val, Path(temporary))
            self.assertEqual(info["best_candidate"], "zero")
            with (Path(temporary) / "checkpoint.pkl").open("rb") as f:
                checkpoint = pickle.load(f)
            self.assertIsNone(checkpoint["estimator"])
            self.assertIsNone(checkpoint["constant"])

    def test_test_evaluation_is_blocked_before_all_fits(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "cache/seed1").mkdir(parents=True)
            (root / "cache/seed1/manifest.json").write_text(json.dumps(dict(fit_file_hashes={})))
            with patch.object(evaluate, "HERE", root), patch.object(evaluate, "metric_metadata") as meta:
                with self.assertRaisesRegex(ValueError, "fit missing"):
                    evaluate.evaluate([1], ["mlp"], "cpu")
                meta.assert_not_called()

    def test_fitting_logs_all_validation_candidates_and_methods(self):
        for seed in range(1, 6):
            for method in METHODS:
                root = HERE / "results" / method / f"seed{seed}"
                info = json.loads((root / "run_info.json").read_text())
                self.assertTrue(info["frozen_gears"])
                self.assertFalse(info["external_embeddings"])
                self.assertFalse(info["test_labels_accessed_during_fit"])
                self.assertIn("residual MSE", info["selection"])
                self.assertTrue((root / "training_history.csv").is_file())


if __name__ == "__main__":
    torch.set_num_threads(4)
    unittest.main(verbosity=2)
