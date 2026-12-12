"""Paths, split validation and cache I/O shared by the residual experiments."""
import hashlib
import json
import pickle
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
DATA = BASE / "demo/data/norman"
HYBRID = BASE / "additive_withgreas_baseline"
HISTORY = BASE / "allgears_additive_baseline/report_results"
METHODS = ["set_transformer", "mlp", "ridge", "bilinear", "kernel_ridge", "mean_residual"]
CATEGORIES = ["combo_seen2", "combo_seen1", "combo_seen0"]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def column(file, group, name):
    ds = file[f"{group}/{name}"]
    return file[ds.attrs["categories"]].asstr()[:][ds[:]] if "categories" in ds.attrs else ds.asstr()[:]


def identifiers():
    with h5py.File(DATA / "perturb_processed.h5ad", "r") as f:
        return column(f, "obs", "condition"), column(f, "var", "gene_name")


def split_for(seed):
    path = DATA / f"splits/norman_simulation_{seed}_0.75.pkl"
    with path.open("rb") as f:
        split = pickle.load(f)
    sets = {s: set(p) for s, p in split.items()}
    if any(sets[a] & sets[b] for a, b in [("train", "val"), ("train", "test"), ("val", "test")]):
        raise ValueError("Split conditions overlap")
    canonical = [{tuple(sorted(p.split("+"))) for p in sets[s] if is_pair(p)} for s in ["train", "val", "test"]]
    if any(canonical[a] & canonical[b] for a, b in [(0, 1), (0, 2), (1, 2)]):
        raise ValueError("A+B and B+A cross split boundaries")
    if "ctrl" not in sets["train"] or "ctrl" in sets["val"] | sets["test"]:
        raise ValueError("All control cells must belong to training")
    return split


def is_pair(condition):
    genes = condition.split("+")
    return len(genes) == 2 and "ctrl" not in genes


def load_npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {key: z[key] for key in z.files}


def training_data(seed):
    """The fitting API deliberately exposes train/val only, never test labels."""
    root = HERE / "cache" / f"seed{seed}"
    info = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    for relative, expected in info["fit_file_hashes"].items():
        if digest(root / relative) != expected:
            raise ValueError(f"Changed training cache: {relative}")
    train, val = load_npz(root / "train.npz"), load_npz(root / "val.npz")
    for name, data in [("train", train), ("val", val)]:
        if not set(data["conditions"]).issubset(info["split_conditions"][name]):
            raise ValueError("Cache partition does not match the original split")
        np.testing.assert_array_equal(data["residual"], data["truth_mean"] - data["base_prediction"])
    if set(train["conditions"]) & set(val["conditions"]):
        raise ValueError("Training/validation overlap")
    return train, val, info
