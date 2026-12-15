"""Frozen additive state and train-only external embeddings for matched residual heads."""
import sys
sys.dont_write_bytecode = True
import os
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
LCD = BASE / "LCD_try"
sys.path.insert(0, str(LCD / "RBF_and_ridge"))
import features as frozen
import readouts as classical
sys.path.pop(0)
os.environ["MPLCONFIGDIR"] = str(HERE / "matplotlib_cache")
lcd = frozen.lcd

FUSIONS = {"genept_depmap": ("genept", "depmap"), "genept": ("genept",), "depmap": ("depmap",)}
SEEDS = [1, 2, 3, 4, 5]
METHODS = ["kernel_ridge", "mlp"]


def external_path(seed, view, dim):
    standard = BASE / f"new_embeddings/process_embeddings/results/pca_{dim}/seed{seed}/{view}_{dim}.npz"
    if standard.is_file():
        return standard
    return BASE / f"new_embeddings/test_different_PACd/grid_search/features/seed{seed}/{view}.npz"


def external_features(seed, genept_dim, depmap_dim):
    train_genes = {g for c in lcd.existing.split_for(seed)["train"] for g in c.split("+") if g != "ctrl"}
    views = {}
    for view, dim in [("genept", genept_dim), ("depmap", depmap_dim)]:
        path = external_path(seed, view, dim)
        data = lcd.existing.load_npz(path)
        genes, available = data["genes"], data["available"]
        if len(set(genes)) != len(genes) or dim < 1 or dim > data["embeddings"].shape[1]:
            raise ValueError(f"Invalid {view} dimension or gene identifiers: {dim}")
        if set(data["fit_genes"]) != train_genes & set(genes[available]):
            raise ValueError("External PCA was not fitted only on matched training genes")
        if set(genes[data["train_mask"]]) != train_genes:
            raise ValueError("External PCA training split changed")
        if not np.isfinite(data["embeddings"]).all() or np.any(data["embeddings"][~available] != 0):
            raise ValueError("Invalid external embedding/missingness representation")
        if view == "depmap" and "ACH-000551" in data["cell_lines"]:
            raise ValueError("K562 must be excluded from DepMap")
        if path.parent.parent.name == f"pca_{dim}":
            manifest = lcd.read_json(path.parent / "manifest.json")
            run = lcd.read_json(path.parent.parent / "run_manifest.json")
            split = lcd.existing.DATA / f"splits/norman_simulation_{seed}_0.75.pkl"
            if not run["k562_excluded"] or manifest["split_sha256"] != lcd.digest(split):
                raise ValueError("External preprocessing split/K562 provenance changed")
            if manifest["source_sha256"][view] != run["sources"][view]["sha256"]:
                raise ValueError("Inconsistent preprocessing source hashes")
        views[view] = dict(data, embeddings=data["embeddings"][:, :dim], path=str(path))
    np.testing.assert_array_equal(views["genept"]["genes"], views["depmap"]["genes"])
    return views


def pair_features(tokens):
    a, b = tokens[:, 0], tokens[:, 1]
    return np.concatenate([a + b, a * b, np.abs(a - b)], axis=1)


def extract(data, bundle, views):
    # State/pair block is bit-identical to the previous frozen Ridge/RBF-state experiment.
    base = frozen.extract(data, bundle)["state"]
    result = {"state_only": base}
    external = {}
    for view in ["genept", "depmap"]:
        source = views[view]
        index = {g:i for i,g in enumerate(source["genes"])}
        rows = np.array([[index[g] for g in p.split("+")] for p in data["conditions"]])
        tokens = np.concatenate([source["embeddings"][rows], source["available"][rows, None]], axis=2)
        external[view] = pair_features(tokens)
    for name, modalities in FUSIONS.items():
        result[name] = np.concatenate([base] + [external[m] for m in modalities], axis=1)
    if not all(np.isfinite(x).all() for x in result.values()):
        raise ValueError("Nonfinite combined feature matrix")
    return result


def snapshot(genept_dim, depmap_dim):
    hashes = frozen.snapshot()
    paths = [LCD / "RBF_and_ridge/experiment.json", LCD / "RBF_and_ridge/features.py",
             LCD / "RBF_and_ridge/readouts.py", LCD / "RBF_and_ridge/report_results/per_condition_metrics.csv",
             BASE / "new_embeddings/experiments/pca_32/report_results/per_condition_metrics.csv"]
    for seed in SEEDS:
        views = external_features(seed, genept_dim, depmap_dim)
        paths.extend(Path(views[v]["path"]) for v in views)
        for v in views.values():
            path = Path(v["path"])
            if (path.parent / "manifest.json").is_file():
                paths.append(path.parent / "manifest.json")
            if (path.parent.parent / "run_manifest.json").is_file():
                paths.append(path.parent.parent / "run_manifest.json")
        root = LCD / f"RBF_and_ridge/results/kernel_ridge_state/seed{seed}"
        info = lcd.read_json(root / "run_info.json")
        if lcd.digest(root / "checkpoint.pkl") != info["checkpoint_sha256"]:
            raise ValueError("Existing state-only RBF checkpoint changed")
        paths.extend([root / "checkpoint.pkl", root / "run_info.json", root / "training_history.csv", root / "train.log"])
    hashes.update({str(p.resolve()): lcd.digest(p) for p in paths})
    return hashes


def assert_locked(run):
    record = lcd.read_json(run / "experiment.json")
    if not record.get("selection_locked"):
        raise ValueError("Test evaluation blocked: all selected models must be locked")
    for relative, expected in record["locked_artifacts"].items():
        if lcd.digest(run / relative) != expected:
            raise ValueError(f"Locked artifact changed: {relative}")
