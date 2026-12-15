"""Read-only interfaces to existing GEARS/additive caches; local experiment paths."""
import sys
sys.dont_write_bytecode = True
import hashlib
import json
import os
from pathlib import Path

import h5py
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
LEGACY = BASE / "additive_residual"
os.environ["MPLCONFIGDIR"] = str(HERE / "matplotlib_cache")
sys.path.insert(0, str(LEGACY))
import common as existing
import evaluate as existing_eval
sys.path.pop(0)

from interaction_models import LatentInteraction


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def training_data(seed):
    train, val, manifest = existing.training_data(seed)
    split = existing.split_for(seed)
    for part, data in [("train", train), ("val", val)]:
        assert all(existing.is_pair(p) for p in data["conditions"])
        assert set(data["conditions"]).issubset(split[part])
        np.testing.assert_array_equal(data["residual"], data["truth_mean"] - data["base_prediction"])
    return train, val, manifest


def fit_scaling(train):
    tokens = train["pair_embeddings"].astype(np.float64)
    mean, scale = tokens.mean(axis=(0, 1)), tokens.std(axis=(0, 1))
    scale[scale < 1e-8] = 1
    delta = train["base_prediction"] - train["control_mean"]
    # One train-only RMS preserves relative gene magnitudes and the zero-control origin.
    state_scale = max(float(np.sqrt(np.mean(delta ** 2))), 1e-6)
    return dict(token_mean=mean.tolist(), token_scale=scale.tolist(), state_scale=state_scale)


def inputs(data, scaling, device):
    delta = (data["base_prediction"] - data["control_mean"]) / scaling["state_scale"]
    tokens = (data["pair_embeddings"] - np.asarray(scaling["token_mean"])) / np.asarray(scaling["token_scale"])
    return (torch.as_tensor(delta, dtype=torch.float32, device=device),
            torch.as_tensor(tokens, dtype=torch.float32, device=device))


def model_for(config, n_genes):
    return LatentInteraction(n_genes=n_genes, latent_dim=config["latent_dim"],
        hidden_dim=64, steps=config["steps"], eta=config["eta"], dropout=0.,
        iterative=config["family"] == "iterative_residual")


def predict(root, data, device="cpu"):
    cp = torch.load(Path(root) / "checkpoint.pt", map_location="cpu", weights_only=True)
    model = model_for(cp["config"], cp["n_genes"]).to(device)
    model.load_state_dict(cp["state_dict"])
    model.eval()
    with torch.no_grad():
        result = model(*inputs(data, cp["scaling"], device)).cpu().numpy().astype(np.float64)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite latent residual prediction")
    return result


def val_de_indices(conditions):
    with h5py.File(existing.DATA / "perturb_processed.h5ad", "r") as f:
        labels = existing.column(f, "obs", "condition")
        full = dict(zip(labels, existing.column(f, "obs", "condition_name")))
        index = {g: i for i, g in enumerate(existing.column(f, "var", "gene_id"))}
        return np.asarray([[index[g] for g in f[f"uns/top_non_dropout_de_20/{full[p]}"].asstr()[:]]
                           for p in conditions])


def validation_scores(prediction, target, de):
    error = (prediction - target) ** 2
    return dict(val_mse=float(error.mean()), val_top20_de_mse=float(np.take_along_axis(error, de, axis=1).mean()))


def assert_locked():
    record = read_json(HERE / "experiment.json")
    if not record.get("selection_locked"):
        raise ValueError("Test evaluation blocked: configurations not locked")
    if digest(HERE / "selected_configs.csv") != record["selected_configs_sha256"]:
        raise ValueError("Selected configurations changed")
    if digest(HERE / "validation_trials.csv") != record["validation_trials_sha256"]:
        raise ValueError("Validation search changed")
    for relative, expected in record["selected_checkpoints"].items():
        if digest(HERE / relative) != expected:
            raise ValueError("Selected checkpoint changed")


def source_snapshot(seeds):
    paths = {existing.DATA / "perturb_processed.h5ad", LEGACY / "report_results/per_condition_metrics.csv",
             LEGACY / "report_results/comparison_each_seed.csv"}
    for seed in seeds:
        cache = LEGACY / f"cache/seed{seed}"
        manifest = read_json(cache / "manifest.json")
        for relative, expected in manifest["fit_file_hashes"].items():
            if digest(cache / relative) != expected:
                raise ValueError("Stale training features")
        if digest(BASE / manifest["checkpoint"]) != manifest["checkpoint_sha256"]:
            raise ValueError("Original GEARS checkpoint changed")
        paths.update(cache / name for name in ["manifest.json", "train.npz", "val.npz", "test.npz", "embeddings.npz"])
        paths.update([BASE / manifest["checkpoint"], BASE / manifest["test_baseline_source"],
            existing.DATA / f"splits/norman_simulation_{seed}_0.75.pkl"])
        mlp = LEGACY / f"results/mlp/seed{seed}"
        old_mlp = read_json(mlp / "run_info.json")
        if old_mlp["fit_file_hashes"] != manifest["fit_file_hashes"]:
            raise ValueError("Reused MLP uses a different training cache")
        if digest(mlp / "checkpoint.pt") != old_mlp["checkpoint_sha256"]:
            raise ValueError("Reused MLP checkpoint changed")
        paths.update([mlp / "run_info.json", mlp / "checkpoint.pt", mlp / "condition_means.npz"])
    paths.update(LEGACY / name for name in ["common.py", "models.py", "evaluate.py"])
    return {str(p.resolve()): digest(p) for p in sorted(paths)}


def verify_sources(hashes):
    for path, expected in hashes.items():
        if digest(path) != expected:
            raise ValueError(f"Read-only source changed: {path}")
