"""Protocol checks for train-only state construction and validation-only selection."""
import sys
sys.dont_write_bytecode = True
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

import shared
import evaluate_latent
from run_all import select
from train import configurations


class LatentProtocolTests(unittest.TestCase):
    def test_loader_opens_only_train_and_validation_targets(self):
        actual = shared.existing.load_npz
        opened = []

        def guarded(path):
            opened.append(Path(path).name)
            self.assertIn(Path(path).name, ["train.npz", "val.npz"])
            return actual(path)

        with patch.object(shared.existing, "load_npz", side_effect=guarded):
            for seed in range(1, 6):
                train, val, manifest = shared.training_data(seed)
                self.assertFalse(set(train["conditions"]) & set(val["conditions"]))
                self.assertFalse(set(train["conditions"]) & set(manifest["split_conditions"]["test"]))
                self.assertFalse(set(val["conditions"]) & set(manifest["split_conditions"]["test"]))
        self.assertEqual(opened, ["train.npz", "val.npz"] * 5)

    def test_scaling_is_train_only_and_independent_of_expression_targets(self):
        for seed in range(1, 6):
            train, val, _ = shared.training_data(seed)
            expected = shared.fit_scaling(train)
            self.assertEqual(expected, shared.fit_scaling(train))
            minimal = {key: train[key] for key in ["pair_embeddings", "base_prediction", "control_mean"]}
            self.assertEqual(expected, shared.fit_scaling(minimal))
            poisoned = dict(train, truth_mean=np.full_like(train["truth_mean"], 1e12),
                            residual=np.full_like(train["residual"], -1e12))
            self.assertEqual(expected, shared.fit_scaling(poisoned))
            tokens = train["pair_embeddings"].astype(np.float64)
            np.testing.assert_array_equal(expected["token_mean"], tokens.mean(axis=(0, 1)))
            token_scale = tokens.std(axis=(0, 1))
            token_scale[token_scale < 1e-8] = 1
            np.testing.assert_array_equal(expected["token_scale"], token_scale)
            delta = train["base_prediction"] - train["control_mean"]
            self.assertEqual(expected["state_scale"], max(float(np.sqrt(np.mean(delta ** 2))), 1e-6))
            poisoned_val = dict(val, truth_mean=np.full_like(val["truth_mean"], -1e20),
                                residual=np.full_like(val["residual"], 1e20))
            before = shared.inputs(val, expected, "cpu")
            after = shared.inputs(poisoned_val, expected, "cpu")
            for a, b in zip(before, after):
                torch.testing.assert_close(a, b, atol=0, rtol=0)

    def test_additive_state_input_uses_only_cached_prediction_and_control(self):
        train, val, _ = shared.training_data(1)
        scaling = shared.fit_scaling(train)
        minimal = {key: val[key] for key in ["pair_embeddings", "base_prediction", "control_mean"]}
        state, tokens = shared.inputs(minimal, scaling, "cpu")
        original = shared.inputs(val, scaling, "cpu")
        torch.testing.assert_close(state, original[0], atol=0, rtol=0)
        torch.testing.assert_close(tokens, original[1], atol=0, rtol=0)
        expected = (val["base_prediction"] - val["control_mean"]) / scaling["state_scale"]
        torch.testing.assert_close(state, torch.as_tensor(expected, dtype=torch.float32), atol=0, rtol=0)
        changed = dict(minimal, base_prediction=minimal["base_prediction"] + .5)
        changed_state, changed_tokens = shared.inputs(changed, scaling, "cpu")
        self.assertFalse(torch.equal(state, changed_state))
        torch.testing.assert_close(tokens, changed_tokens, atol=0, rtol=0)
        at_control = dict(minimal, base_prediction=np.broadcast_to(minimal["control_mean"],
                                                                  minimal["base_prediction"].shape))
        zero_state, _ = shared.inputs(at_control, scaling, "cpu")
        torch.testing.assert_close(zero_state, torch.zeros_like(zero_state), atol=0, rtol=0)

    def test_normalized_tokens_preserve_model_gene_exchange_symmetry(self):
        train, _, _ = shared.training_data(1)
        scaling = shared.fit_scaling(train)
        small = {key: value[:4] if key in ["pair_embeddings", "base_prediction"] else value
                 for key, value in train.items() if key in ["pair_embeddings", "base_prediction", "control_mean"]}
        swapped = dict(small, pair_embeddings=small["pair_embeddings"][:, ::-1].copy())
        x, a = shared.inputs(small, scaling, "cpu")
        sx, b = shared.inputs(swapped, scaling, "cpu")
        for family, steps in [("mlp_state", 1), ("iterative_residual", 3)]:
            torch.manual_seed(5)
            config = dict(family=family, latent_dim=32, steps=steps, eta=.5)
            model = shared.model_for(config, x.shape[1]).eval()
            with torch.no_grad():
                model.decoder.weight.normal_(std=.01)
                original, exchanged = model(x, a), model(sx, b)
            self.assertGreater(original.abs().sum().item(), 0)
            torch.testing.assert_close(original, exchanged, atol=1e-6, rtol=1e-5)

    def test_unlocked_experiment_cannot_open_test_truth_or_de_metadata(self):
        with tempfile.TemporaryDirectory(dir=shared.HERE) as folder:
            root = Path(folder)
            shared.dump(root / "experiment.json", dict(selection_locked=False))
            with patch.object(shared, "HERE", root), \
                    patch.object(shared.existing_eval, "metric_metadata") as metadata, \
                    patch.object(shared.existing_eval, "test_data") as test_data:
                with self.assertRaisesRegex(ValueError, "not locked"):
                    evaluate_latent.evaluate("cpu")
                metadata.assert_not_called()
                test_data.assert_not_called()

    def test_reused_mlp_and_frozen_gears_match_current_cache(self):
        for seed in range(1, 6):
            cache = shared.LEGACY / f"cache/seed{seed}"
            manifest = shared.read_json(cache / "manifest.json")
            self.assertEqual(shared.digest(shared.BASE / manifest["checkpoint"]), manifest["checkpoint_sha256"])
            root = shared.LEGACY / f"results/mlp/seed{seed}"
            old = shared.read_json(root / "run_info.json")
            self.assertEqual(old["fit_file_hashes"], manifest["fit_file_hashes"])
            self.assertEqual(shared.digest(root / "checkpoint.pt"), old["checkpoint_sha256"])
            for relative, expected in manifest["fit_file_hashes"].items():
                self.assertEqual(shared.digest(cache / relative), expected)
            test_features = shared.existing.load_npz(cache / "test.npz")
            self.assertNotIn("truth_mean", test_features)
            self.assertNotIn("residual", test_features)

    def test_selection_uses_only_each_splits_specified_validation_metric(self):
        configs = configurations()
        rows = []
        for seed in [1, 2]:
            for family in ["mlp_state", "iterative_residual"]:
                group = [c for c in configs if c["family"] == family]
                for i, config in enumerate(group):
                    rows.append(dict(seed=seed, **config,
                        val_mse=1 if i == (0 if seed == 1 else len(group)-1) else 10+i/1000,
                        val_top20_de_mse=1 if i == (len(group)-1 if seed == 1 else 0) else 10+i/1000,
                        test_score=(-1000 if i == 2 else 1000)))
        trials = pd.DataFrame(rows)
        chosen = select(trials)
        self.assertEqual(len(chosen), 12)
        for seed in [1, 2]:
            for family in ["mlp_state", "iterative_residual"]:
                group = [c for c in configs if c["family"] == family]
                actual = chosen.loc[chosen.seed.eq(seed) & chosen.family.eq(family)].set_index("selection")
                self.assertEqual(actual.loc["val_mse", "config_id"], group[0 if seed == 1 else -1]["config_id"])
                self.assertEqual(actual.loc["val_top20_de_mse", "config_id"], group[-1 if seed == 1 else 0]["config_id"])
        changed_test = select(trials.assign(test_score=-trials.test_score))
        pd.testing.assert_frame_equal(chosen[["model", "seed", "config_id"]],
                                      changed_test[["model", "seed", "config_id"]])
        changed_split = trials.copy()
        changed_split.loc[changed_split.seed.eq(2), ["val_mse", "val_top20_de_mse"]] = -999
        independent = select(changed_split)
        pd.testing.assert_frame_equal(chosen.loc[chosen.seed.eq(1), ["model", "config_id"]].reset_index(drop=True),
                                      independent.loc[independent.seed.eq(1), ["model", "config_id"]].reset_index(drop=True))

    def test_fixed_pair_is_present_with_identical_parameter_shapes(self):
        configs = configurations()
        self.assertEqual(len(configs), 108)
        self.assertEqual(len({(c["family"], c["config_id"]) for c in configs}), 108)
        pair = []
        for family, steps in [("mlp_state", 1), ("iterative_residual", 3)]:
            fixed = [c for c in configs if c["family"] == family and c["latent_dim"] == 32
                     and c["steps"] == steps and c["eta"] == .5
                     and c["lambda_residual"] == .01 and c["lr"] == .001]
            self.assertEqual(len(fixed), 1)
            pair.append(shared.model_for(fixed[0], 19))
        shapes = [{name: tuple(p.shape) for name, p in model.named_parameters()} for model in pair]
        self.assertEqual(shapes[0], shapes[1])
        self.assertEqual(sum(p.numel() for p in pair[0].parameters()), sum(p.numel() for p in pair[1].parameters()))


if __name__ == "__main__":
    torch.set_num_threads(4)
    unittest.main(verbosity=2)
