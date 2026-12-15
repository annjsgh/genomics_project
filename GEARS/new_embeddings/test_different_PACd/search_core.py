"""Independent PCA dimensions and validation-only hyperparameter selection."""
import argparse
import sys
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
sys.path.insert(0, str(PARENT))
import fusion
import fit_fusion
from process_embeddings import preprocess_embeddings as prep

METHODS = fusion.METHODS
FUSIONS = fusion.FUSIONS
OBJECTIVES = {"all_gene": "val_mse", "top20_de": "val_top20_de_mse"}


def args_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--genept-dims", type=int, nargs="+", default=[4, 8, 16, 24, 32, 48, 64])
    parser.add_argument("--depmap-dims", type=int, nargs="+", default=[4, 8, 16, 24, 32, 48, 63])
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--device", default="cuda:0" if fusion.torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=.001)
    parser.add_argument("--train-seed", type=int, default=0)
    parser.add_argument("--run-name", default="grid_search")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if any(len(set(v)) != len(v) for v in [args.genept_dims, args.depmap_dims, args.seeds, args.methods]):
        parser.error("Dimensions, seeds and methods must be unique")
    if min(args.genept_dims + args.depmap_dims + [args.epochs, args.patience, args.batch_size]) < 1 or args.lr <= 0:
        parser.error("Dimensions and training parameters must be positive")
    if Path(args.run_name).name != args.run_name or args.run_name in [".", ".."]:
        parser.error("--run-name must be one directory name")
    return args


def candidates(genept_dims, depmap_dims):
    return [("gears_genept_depmap", g, d) for g in sorted(genept_dims) for d in sorted(depmap_dims)] + \
           [("gears_genept", g, 0) for g in sorted(genept_dims)] + \
           [("gears_depmap", 0, d) for d in sorted(depmap_dims)]


def trial_root(run, seed, feature_set, genept_dim, depmap_dim, method):
    return run / "trials" / feature_set / f"g{genept_dim}_d{depmap_dim}" / method / f"seed{seed}"


def sliced_views(run, seed, genept_dim, depmap_dim):
    views = {}
    for name, dim in [("genept", genept_dim), ("depmap", depmap_dim)]:
        data = fusion.legacy_common.load_npz(run / f"features/seed{seed}/{name}.npz")
        views[name] = dict(data, embeddings=data["embeddings"][:, :dim])
    return views


def validation_de_indices(conditions):
    """Read DE indices only for this split's validation conditions, never test DE."""
    with h5py.File(fusion.legacy_common.DATA / "perturb_processed.h5ad", "r") as f:
        labels = fusion.legacy_common.column(f, "obs", "condition")
        full = dict(zip(labels, fusion.legacy_common.column(f, "obs", "condition_name")))
        genes = fusion.legacy_common.column(f, "var", "gene_id")
        index = {g: i for i, g in enumerate(genes)}
        return np.asarray([[index[g] for g in f[f"uns/top_non_dropout_de_20/{full[c]}"].asstr()[:]]
                           for c in conditions], dtype=np.int64)


def validation_scores(prediction, target, de):
    errors = (np.asarray(prediction, dtype=np.float64) - target) ** 2
    return dict(val_mse=float(errors.mean()),
                val_top20_de_mse=float(np.take_along_axis(errors, de, axis=1).mean()))


def choose(frame, metric):
    """Deterministic tie-break: lower external dimension, then stable method/config order."""
    return frame.sort_values([metric, "external_dim", "genept_dim", "depmap_dim", "fusion", "method"],
                             kind="stable").iloc[0]


def build_selection(trials, baselines):
    import pandas as pd
    rows = []
    for objective, metric in OBJECTIVES.items():
        for (seed, feature_set, method), frame in trials.groupby(["seed", "fusion", "method"]):
            chosen = choose(frame, metric).to_dict()
            rows.append(dict(chosen, objective=objective, selection="per_method_dimensions",
                             model=f"{objective}__{feature_set}__{method}"))
        for seed, frame in trials.groupby("seed"):
            pool = pd.concat([frame, baselines.loc[baselines.seed.eq(seed)]], ignore_index=True)
            chosen = choose(pool, metric).to_dict()
            rows.append(dict(chosen, objective=objective, selection="best_model_including_baselines",
                             model=f"{objective}__validation_best"))
    return pd.DataFrame(rows)


def assert_locked(run):
    record = fusion.read_json(run / "search.json")
    if not record.get("selection_locked"):
        raise ValueError("Test evaluation blocked: dimension selection is not locked")
    selected = run / "selected_configs.csv"
    if fusion.digest(selected) != record["selection_sha256"]:
        raise ValueError("Locked dimension selection changed")
    if fusion.digest(run / "validation_trials.csv") != record["validation_trials_sha256"]:
        raise ValueError("Validation search results changed after locking")
    for relative, expected in record["selected_checkpoint_hashes"].items():
        if fusion.digest(run / relative) != expected:
            raise ValueError("Selected checkpoint changed")
