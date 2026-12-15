"""Verify completed artifacts, locked validation decisions and unchanged references."""
import argparse

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from search_core import (HERE, assert_locked, build_selection, fusion, sliced_views)
import run_all as previous_run


def verify(run):
    assert_locked(run)
    record = fusion.read_json(run / "search.json")
    trials = pd.read_csv(run / "validation_trials.csv")
    selected = pd.read_csv(run / "selected_configs.csv")
    baseline = pd.read_csv(run / "baseline_validation.csv")
    expected = build_selection(trials, baseline)
    columns = ["objective", "seed", "model", "fusion", "method", "genept_dim", "depmap_dim"]
    pd.testing.assert_frame_equal(selected[columns].reset_index(drop=True),
                                  expected[columns].reset_index(drop=True), check_dtype=False)
    unique = ["seed", "fusion", "method", "genept_dim", "depmap_dim"]
    assert len(trials) == record["n_trials"] and not trials.duplicated(unique).any()
    for _, trial in trials.iterrows():
        root = run / trial.checkpoint_root
        info = fusion.read_json(root / "run_info.json")
        assert not info["test_labels_accessed_during_fit"] and info["frozen_gears"]
        assert fusion.digest(root / info["checkpoint"]) == info["checkpoint_sha256"]
        history = pd.read_csv(root / "training_history.csv")
        np.testing.assert_allclose(history.val_residual_mse.min(), info["best_val_residual_mse"], atol=1e-12)
    checked = 0
    for seed in record["config"]["seeds"]:
        train, _, manifest = fusion.legacy_common.training_data(seed)
        test = fusion.legacy_common.load_npz(fusion.LEGACY / f"cache/seed{seed}/test.npz")
        loaded = {}
        for _, choice in selected.loc[selected.seed.eq(seed)].iterrows():
            output = run / "selected_results" / choice.model / f"seed{seed}"
            with np.load(output / "condition_means.npz", allow_pickle=False) as z:
                np.testing.assert_array_equal(z["base_prediction"], test["base_prediction"])
                np.testing.assert_array_equal(z["conditions"], test["conditions"])
                np.testing.assert_array_equal(z["pred_mean"], z["base_prediction"] + z["predicted_residual"])
                saved = z["predicted_residual"].copy()
            if choice.source_kind == "trial":
                root = run / choice.checkpoint_root
                if choice.checkpoint_root not in loaded:
                    views = sliced_views(run, seed, int(choice.genept_dim), int(choice.depmap_dim))
                    tokens = fusion.fused_tokens(test, views, choice.fusion)
                    with threadpool_limits(limits=1):
                        prediction = fusion.predicted_residual(root, tokens, "cpu")
                        swapped = fusion.predicted_residual(root, tokens[:, ::-1].copy(), "cpu")
                    np.testing.assert_allclose(prediction, swapped, rtol=2e-5, atol=2e-6)
                    info = fusion.read_json(root / "run_info.json")
                    assert info["fit_file_hashes"] == manifest["fit_file_hashes"]
                    if choice.method in fusion.NEURAL:
                        checkpoint = torch.load(root / "checkpoint.pt", weights_only=True, map_location="cpu")
                        train_tokens = fusion.fused_tokens(train, views, choice.fusion)
                        np.testing.assert_allclose(checkpoint["input_mean"], train_tokens.mean(axis=(0, 1)), atol=1e-12)
                        scale = train_tokens.std(axis=(0, 1))
                        scale[scale < 1e-8] = 1
                        np.testing.assert_allclose(checkpoint["input_scale"], scale, atol=1e-12)
                    loaded[choice.checkpoint_root] = prediction
                np.testing.assert_allclose(saved, loaded[choice.checkpoint_root], rtol=2e-5, atol=2e-6)
            checked += 1
        print(f"PASS seed{seed}: selected checkpoints, training-only scaling, exchange symmetry, saved predictions", flush=True)
    output = run / "report_results"
    each = pd.read_csv(output / "comparison_each_seed.csv")
    summary = pd.read_csv(output / "comparison_summary.csv")
    assert each.complete.all() and summary.n_seeds.eq(len(record["config"]["seeds"])).all()
    for _, frame in each.groupby(["scope", "seed"]):
        assert frame.n_conditions.nunique() == 1
    old = pd.read_csv(fusion.LEGACY / "report_results/comparison_each_seed.csv")
    reused = each.loc[each.model.isin(["additive_gears", "residual_mean_residual"])].merge(
        old, on=["model", "scope", "seed"], suffixes=("", "_old"), validate="one_to_one")
    for metric in fusion.legacy_eval.SCORES:
        np.testing.assert_allclose(reused[metric], reused[metric + "_old"], rtol=1e-12, atol=1e-12)
    previous_run.check_sources(record["input_hashes"])
    result = dict(n_trial_checkpoints_verified=len(trials), n_selected_predictions_verified=checked,
        dimension_choices_reproduced_from_validation_only=True, all_reference_inputs_unchanged=True,
        baseline_metrics_unchanged=True, selected_neural_scaling_uses_training_only=True,
        restored_predictions_and_exchange_symmetry_verified=True, all_evaluation_condition_counts_match=True)
    fusion.dump(output / "verification.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", default="grid_search")
    args = parser.parse_args()
    torch.set_num_threads(4)
    verify(HERE / args.run_name)
