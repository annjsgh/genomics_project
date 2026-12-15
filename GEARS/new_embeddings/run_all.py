"""Fit all requested fusion models before unlocking test expression labels."""
import sys

import torch

from fusion import (BASE, HERE, LEGACY, arguments, assert_all_fitted, digest, dump,
                    external_features, legacy_common, preprocessing_root, read_json)
from fit_fusion import fit


def input_paths(args):
    paths = set()
    pre = preprocessing_root(args.n_components)
    run = read_json(pre / "run_manifest.json")
    paths.add(pre / "run_manifest.json")
    for name in ["genept", "depmap"]:
        path = BASE.parent / run["sources"][name]["path"]
        if digest(path) != run["sources"][name]["sha256"]:
            raise ValueError(f"External source changed after PCA: {path}")
        paths.add(path)
    paths.update([LEGACY / "report_results/per_condition_metrics.csv",
                  LEGACY / "report_results/comparison_each_seed.csv"])
    for seed in args.seeds:
        cache = LEGACY / f"cache/seed{seed}"
        manifest = read_json(cache / "manifest.json")
        if digest(BASE / manifest["checkpoint"]) != manifest["checkpoint_sha256"]:
            raise ValueError(f"Original GEARS checkpoint no longer matches its feature cache: seed{seed}")
        paths.update(cache / name for name in ["manifest.json", "train.npz", "val.npz", "test.npz"])
        paths.add(BASE / manifest["checkpoint"])
        paths.add(BASE / manifest["test_baseline_source"])
        paths.add(legacy_common.DATA / f"splits/norman_simulation_{seed}_0.75.pkl")
        paths.update((pre / f"seed{seed}").iterdir())
        # Snapshot saved baselines/references without loading their test labels during fitting.
        for method in ["mean_residual"] + args.methods:
            previous = LEGACY / "results" / method / f"seed{seed}"
            info = read_json(previous / "run_info.json")
            if info["status"] != "complete":
                raise ValueError(f"Existing baseline/reference incomplete: {previous}")
            paths.update([previous / "run_info.json", previous / info["checkpoint"],
                          previous / "condition_means.npz", previous / "per_condition_metrics.csv"])
    paths.update(LEGACY / name for name in ["common.py", "models.py", "train.py", "evaluate.py"])
    return sorted(paths)


def snapshot(args):
    return {str(path.resolve()): digest(path) for path in input_paths(args) if path.is_file()}


def check_sources(record):
    for path, expected in record.items():
        if digest(path) != expected:
            raise ValueError(f"Existing data, model or reference result changed: {path}")


def main():
    args = arguments()
    experiment = HERE / "experiments" / (args.run_name or f"pca_{args.n_components}")
    config = {k: v for k, v in vars(args).items() if k not in ["resume", "run_name"]}
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    if experiment.exists():
        if not args.resume:
            raise FileExistsError(f"Experiment exists: {experiment}; use --resume or a different --run-name")
        record = read_json(experiment / "experiment.json")
        if record["config"] != config:
            raise ValueError("Resume requires exactly the same configuration")
        check_sources(record["input_hashes"])
    else:
        hashes = snapshot(args)
        # Validate all PCA splits and training caches before creating the experiment.
        for seed in args.seeds:
            external_features(seed, args.n_components)
            legacy_common.training_data(seed)
        experiment.mkdir(parents=True)
        record = dict(config=config, input_hashes=hashes, test_evaluation_unlocked=False,
                      baseline_retrained=False, mean_residual_retrained=False)
        dump(experiment / "experiment.json", record)
    for seed in args.seeds:
        train, val, manifest = legacy_common.training_data(seed)
        external = external_features(seed, args.n_components)
        for fusion in args.fusions:
            for method in args.methods:
                fit(experiment, seed, fusion, method, train, val, manifest, external, args)
    assert_all_fitted(experiment)
    check_sources(record["input_hashes"])
    record["test_evaluation_unlocked"] = True
    dump(experiment / "experiment.json", record)
    from evaluate_fusion import evaluate, report
    evaluate(experiment)
    report(experiment)
    check_sources(record["input_hashes"])
    dump(experiment / "report_results/protocol_audit.json", dict(
        n_new_fits=len(args.seeds) * len(args.fusions) * len(args.methods),
        all_fits_locked_before_test=True, test_labels_used_during_fit=False,
        pca_fitted_on_training_genes_only=True, k562_excluded=True,
        original_inputs_checkpoints_and_results_unchanged=True,
        baseline_retrained=False, mean_residual_retrained=False,
        residual_target="unchanged cached Additive+GEARS residual",
        n_components=args.n_components, missing_genes_dropped=False))
    print(f"DONE: {experiment / 'report_results'}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"FAILED: {error}", file=sys.stderr, flush=True)
        raise
