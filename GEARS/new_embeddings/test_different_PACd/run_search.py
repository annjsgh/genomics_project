"""Search independent PCA dimensions; freeze all validation choices before testing."""
import contextlib
import shutil
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from search_core import (HERE, PARENT, METHODS, FUSIONS, args_parser, build_selection, candidates,
                         fit_fusion, fusion, sliced_views, trial_root, validation_de_indices,
                         validation_scores)
from prepare_search import prepare
from compact_ridge import compact_checkpoint
import run_all as previous_run


def input_snapshot(args):
    old_args = SimpleNamespace(n_components=32, seeds=args.seeds, methods=args.methods)
    paths = set(previous_run.input_paths(old_args))
    paths.add(fusion.legacy_common.DATA / "perturb_processed.h5ad")
    paths.update(PARENT / name for name in ["fusion.py", "fit_fusion.py", "evaluate_fusion.py",
                                            "process_embeddings/preprocess_embeddings.py"])
    fixed = PARENT / "experiments/pca_32"
    paths.add(fixed / "experiment.json")
    paths.add(fixed / "report_results/per_condition_metrics.csv")
    for seed in args.seeds:
        for feature_set in FUSIONS:
            for method in args.methods:
                out = fusion.result_root(fixed, feature_set, method, seed)
                info = fusion.read_json(out / "run_info.json")
                paths.update([out / "run_info.json", out / info["checkpoint"],
                              out / "training_history.csv", out / "train.log"])
    return {str(p.resolve()): fusion.digest(p) for p in sorted(paths)}


def fixed_32_reuse(output, seed, feature_set, g, d, method, args):
    if (g not in [0, 32]) or (d not in [0, 32]):
        return None
    experiment = PARENT / "experiments/pca_32"
    config = fusion.read_json(experiment / "experiment.json")["config"]
    fields = ["device", "epochs", "patience", "batch_size", "lr", "train_seed"]
    if any(config[field] != getattr(args, field) for field in fields):
        return None
    source = fusion.result_root(experiment, feature_set, method, seed)
    info = fusion.read_json(source / "run_info.json")
    if fusion.digest(source / info["checkpoint"]) != info["checkpoint_sha256"]:
        raise ValueError("Fixed-32 selected checkpoint changed")
    for name in [info["checkpoint"], "training_history.csv", "train.log"]:
        shutil.copyfile(source / name, output / name)
    keep = ["checkpoint", "best_val_residual_mse", "best_epoch", "epochs_run", "best_candidate",
            "elapsed_seconds", "trainable_parameters", "candidates_tried", "sklearn_version"]
    return dict({key: info[key] for key in keep if key in info}, reused_fixed_32=True)


def fit_trial(run, seed, feature_set, g, d, method, train, val, manifest, de, args):
    output = trial_root(run, seed, feature_set, g, d, method)
    if (output / "run_info.json").is_file():
        info = fusion.read_json(output / "run_info.json")
        if fusion.digest(output / info["checkpoint"]) != info["checkpoint_sha256"]:
            raise ValueError("Trial checkpoint changed")
        if "validation_row" in info:
            return info["validation_row"]
    output.mkdir(parents=True, exist_ok=True)
    views = sliced_views(run, seed, g, d)
    t = dict(train, pair_embeddings=fusion.fused_tokens(train, views, feature_set))
    v = dict(val, pair_embeddings=fusion.fused_tokens(val, views, feature_set))
    info = fixed_32_reuse(output, seed, feature_set, g, d, method, args)
    if info is None:
        with (run / "fit_console.log").open("a", encoding="utf-8", buffering=1) as log:
            with contextlib.redirect_stdout(log):
                if method in fusion.NEURAL:
                    info = fit_fusion.fit_neural(method, t, v, args, output)
                else:
                    with threadpool_limits(limits=4):
                        info = fusion.legacy_train.fit_classical(method, t, v, output)
        info["reused_fixed_32"] = False
    info.update(status="trained", seed=seed, fusion=feature_set, method=method,
        genept_dim=g, depmap_dim=d, external_dim=g + d, input_dim=t["pair_embeddings"].shape[2],
        n_train_pairs=len(train["conditions"]), n_val_pairs=len(val["conditions"]),
        fit_file_hashes=manifest["fit_file_hashes"], frozen_gears=True,
        test_labels_accessed_during_fit=False, checkpoint_sha256=fusion.digest(output / info["checkpoint"]))
    if method == "ridge":
        with threadpool_limits(limits=4):
            compact_checkpoint(output, fusion.legacy_models.pair_features(t["pair_embeddings"]),
                               train["residual"], fusion.legacy_models.pair_features(v["pair_embeddings"]))
        info.update(compact_ridge=True, checkpoint_sha256=fusion.digest(output / info["checkpoint"]))
    fusion.dump(output / "run_info.json", info)
    with threadpool_limits(limits=4):
        prediction = fusion.predicted_residual(output, v["pair_embeddings"], args.device)
    scores = validation_scores(prediction, val["residual"], de)
    np.testing.assert_allclose(scores["val_mse"], info["best_val_residual_mse"], atol=1e-10, rtol=1e-6)
    row = dict(seed=seed, fusion=feature_set, method=method, genept_dim=g, depmap_dim=d,
        external_dim=g + d, input_dim=t["pair_embeddings"].shape[2],
        checkpoint_root=str(output.relative_to(run)), source_kind="trial", baseline_model="",
        **scores, val_mse_ratio=scores["val_mse"] / float((val["residual"] ** 2).mean()),
        val_top20_de_mse_ratio=scores["val_top20_de_mse"] / validation_scores(
            np.zeros_like(val["residual"]), val["residual"], de)["val_top20_de_mse"],
        reused_fixed_32=info["reused_fixed_32"], best_epoch=info.get("best_epoch"),
        best_candidate=info.get("best_candidate"), elapsed_seconds=info["elapsed_seconds"])
    info["validation_row"] = row
    fusion.dump(output / "run_info.json", info)
    (output / "LOG.md").write_text(f"# {feature_set}, PCA {g}/{d}, {method}, seed {seed}\n\n"
        f"Train/validation pairs: {len(train['conditions'])}/{len(val['conditions'])}.\n\n"
        "Only residual head trained; cached Additive+GEARS targets reused unchanged.\n"
        "Checkpoint selected by validation all-gene residual MSE; test data not used.\n\n"
        f"Validation all-gene MSE: {scores['val_mse']:.10f}.\n\n"
        f"Validation Top20 DE MSE: {scores['val_top20_de_mse']:.10f}.\n", encoding="utf-8")
    return row


def baseline_rows(seed, val, de):
    mean_root = fusion.LEGACY / f"results/mean_residual/seed{seed}"
    corrections = {"additive_gears": np.zeros_like(val["residual"]),
                   "residual_mean_residual": fusion.legacy_eval.predicted_residual(
                       mean_root, val["pair_embeddings"], "cpu")}
    return [dict(seed=seed, fusion="baseline", method=model, genept_dim=0, depmap_dim=0,
                 external_dim=0, input_dim=0, source_kind="baseline", baseline_model=model,
                 checkpoint_root=str(mean_root) if model == "residual_mean_residual" else "",
                 **validation_scores(prediction, val["residual"], de))
            for model, prediction in corrections.items()]


def main():
    args = args_parser()
    run = HERE / args.run_name
    config = {k: v for k, v in vars(args).items() if k not in ["resume", "run_name"]}
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    if run.exists():
        if not args.resume:
            raise FileExistsError(f"Run exists: {run}; use --resume or another --run-name")
        record = fusion.read_json(run / "search.json")
        if config != record["config"]:
            raise ValueError("Resume requires identical search configuration")
        previous_run.check_sources(record["input_hashes"])
    else:
        hashes = input_snapshot(args)
        run.mkdir(parents=True)
        record = dict(config=config, input_hashes=hashes, selection_locked=False,
            checkpoint_selection="validation all-gene residual MSE, zero correction included",
            dimension_selection=["validation all-gene MSE", "validation Top20 DE MSE"],
            selection_scope="independently within each split; no cross-split or test-based selection")
        fusion.dump(run / "search.json", record)
    prepare(run, args)
    grid = candidates(args.genept_dims, args.depmap_dims)
    pd.DataFrame([dict(fusion=f, genept_dim=g, depmap_dim=d, external_dim=g+d,
                       input_dim=64 + g + d + len(FUSIONS[f])) for f, g, d in grid]).to_csv(
                       run / "dimension_grid.csv", index=False)
    total = len(grid) * len(args.methods) * len(args.seeds)
    rows, baseline = [], []
    for seed in args.seeds:
        train, val, manifest = fusion.legacy_common.training_data(seed)
        de = validation_de_indices(val["conditions"])
        baseline.extend(baseline_rows(seed, val, de))
        for feature_set, g, d in grid:
            for method in args.methods:
                row = fit_trial(run, seed, feature_set, g, d, method, train, val, manifest, de, args)
                rows.append(row)
                pd.DataFrame(rows).to_csv(run / "validation_trials.csv", index=False)
                print(f"FIT {len(rows)}/{total} seed{seed} {feature_set} g{g}/d{d} {method} "
                      f"val={row['val_mse']:.7f} val_DE={row['val_top20_de_mse']:.6f}", flush=True)
    trials, base = pd.DataFrame(rows), pd.DataFrame(baseline)
    base.to_csv(run / "baseline_validation.csv", index=False)
    selected = build_selection(trials, base)
    selected.to_csv(run / "selected_configs.csv", index=False)
    # All trials and selection decisions are immutable before opening any test target.
    selected_hashes = {}
    for relative in selected.loc[selected.source_kind.eq("trial"), "checkpoint_root"].unique():
        root = run / relative
        info = fusion.read_json(root / "run_info.json")
        path = root / info["checkpoint"]
        selected_hashes[str(path.relative_to(run))] = fusion.digest(path)
    record.update(selection_locked=True, n_trials=len(trials), n_reused_fixed_32=int(trials.reused_fixed_32.sum()),
        validation_trials_sha256=fusion.digest(run / "validation_trials.csv"),
        selection_sha256=fusion.digest(run / "selected_configs.csv"), selected_checkpoint_hashes=selected_hashes)
    previous_run.check_sources(record["input_hashes"])
    fusion.dump(run / "search.json", record)
    print(f"LOCKED {len(selected)} validation choices after {len(trials)} trials; opening final test evaluation", flush=True)
    from evaluate_search import evaluate_and_report
    evaluate_and_report(run)
    previous_run.check_sources(record["input_hashes"])
    fusion.dump(run / "report_results/protocol_audit.json", dict(n_trials=len(trials),
        n_new_fits=int((~trials.reused_fixed_32).sum()), n_reused_fixed_32=int(trials.reused_fixed_32.sum()),
        n_selected=len(selected), all_trials_complete_before_test=True,
        selection_locked_before_test=True, original_sources_and_results_unchanged=True,
        k562_excluded=True, pca_fitted_on_training_genes_only=True,
        dimension_selection_within_each_split_only=True, baseline_retrained=False,
        test_targets_used_for_hyperparameter_selection=False))
    print(f"DONE: {run / 'report_results'}", flush=True)


if __name__ == "__main__":
    main()
