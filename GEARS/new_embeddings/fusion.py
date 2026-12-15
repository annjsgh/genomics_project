"""Read-only adapters for existing caches and split-specific external features."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
LEGACY = BASE / "additive_residual"
# Reuse existing heads, fitting grids and evaluation conventions without editing them.
sys.path.insert(0, str(LEGACY))
import common as legacy_common
import models as legacy_models
import train as legacy_train
import evaluate as legacy_eval
sys.path.pop(0)

FUSIONS = {"gears_genept_depmap": ("genept", "depmap"),
           "gears_genept": ("genept",), "gears_depmap": ("depmap",)}
METHODS = ["set_transformer", "mlp", "kernel_ridge", "ridge"]
NEURAL = {"set_transformer", "mlp"}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def dump(path, value):
    legacy_common.dump(path, value)


def preprocessing_root(dimensions):
    return HERE / "process_embeddings/results" / f"pca_{dimensions}"


def external_features(seed, dimensions):
    root = preprocessing_root(dimensions)
    run = read_json(root / "run_manifest.json")
    info = read_json(root / f"seed{seed}/manifest.json")
    split_path = legacy_common.DATA / f"splits/norman_simulation_{seed}_0.75.pkl"
    if not run["k562_excluded"] or info["split_sha256"] != digest(split_path):
        raise ValueError("Stale split or K562 was not excluded during preprocessing")
    if info["n_components"] != dimensions or info["seed"] != seed:
        raise ValueError("Preprocessing dimension/split mismatch")
    train_genes = {g for c in legacy_common.split_for(seed)["train"]
                   for g in c.split("+") if g != "ctrl"}
    if set(info["train_genes"]) != train_genes:
        raise ValueError("PCA preprocessing used different training genes")
    result = {}
    for name in ["genept", "depmap"]:
        data = legacy_common.load_npz(root / f"seed{seed}/{name}_{dimensions}.npz")
        genes, available = data["genes"], data["available"]
        if len(set(genes)) != len(genes) or data["embeddings"].shape != (len(genes), dimensions):
            raise ValueError("Malformed external embeddings")
        if not np.isfinite(data["embeddings"]).all() or np.any(data["embeddings"][~available] != 0):
            raise ValueError("Invalid or incorrectly masked external embeddings")
        expected = train_genes & set(genes[available])
        if set(data["fit_genes"]) != expected or set(genes[data["train_mask"]]) != train_genes:
            raise ValueError("PCA fit included non-training genes or omitted available training genes")
        if info["source_sha256"][name] != run["sources"][name]["sha256"]:
            raise ValueError("Inconsistent external source hashes")
        if name == "depmap" and "ACH-000551" in data["cell_lines"]:
            raise ValueError("K562 present in DepMap features")
        result[name] = data
    np.testing.assert_array_equal(result["genept"]["genes"], result["depmap"]["genes"])
    return result


def fused_tokens(data, external, fusion):
    if fusion not in FUSIONS:
        raise ValueError(f"Unknown fusion: {fusion}")
    pairs = [p.split("+") for p in data["conditions"]]
    if any(len(p) != 2 or "ctrl" in p for p in pairs):
        raise ValueError("Fusion expects double perturbations only")
    parts = [data["pair_embeddings"].astype(np.float64)]
    for name in FUSIONS[fusion]:
        view = external[name]
        index = {g: i for i, g in enumerate(view["genes"])}
        rows = np.array([[index[g] for g in pair] for pair in pairs])
        parts.extend([view["embeddings"][rows], view["available"][rows, None].astype(np.float64)])
    result = np.concatenate(parts, axis=2)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite fused features")
    return result


class FusionHead(nn.Module):
    def __init__(self, method, input_dim, n_genes, hidden_dim=64):
        super().__init__()
        self.projection = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.GELU())
        self.residual = legacy_models.neural_model(method, n_genes, hidden_dim)

    def forward(self, tokens):
        return self.residual(self.projection(tokens))


def predicted_residual(root, tokens, device):
    info = read_json(root / "run_info.json")
    if info["method"] not in NEURAL:
        return legacy_eval.predicted_residual(root, tokens, device)
    checkpoint = torch.load(root / "checkpoint.pt", weights_only=True, map_location="cpu")
    model = FusionHead(checkpoint["method"], checkpoint["input_dim"], checkpoint["n_genes"]).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    x = (tokens - np.asarray(checkpoint["input_mean"])) / np.asarray(checkpoint["input_scale"])
    with torch.no_grad():
        prediction = model(torch.as_tensor(x, dtype=torch.float32, device=device)).cpu().numpy()
    if not np.isfinite(prediction).all():
        raise ValueError("Nonfinite neural residual")
    return prediction.astype(np.float64)


def result_root(experiment, fusion, method, seed):
    return experiment / "results" / fusion / method / f"seed{seed}"


def assert_all_fitted(experiment):
    config = read_json(experiment / "experiment.json")["config"]
    for seed in config["seeds"]:
        manifest = read_json(LEGACY / f"cache/seed{seed}/manifest.json")
        for fusion in config["fusions"]:
            for method in config["methods"]:
                root = result_root(experiment, fusion, method, seed)
                if not (root / "run_info.json").is_file():
                    raise ValueError(f"Test evaluation blocked: fit missing for {fusion}/{method}/seed{seed}")
                info = read_json(root / "run_info.json")
                if info["status"] not in ["trained", "complete"] or info["test_labels_accessed_during_fit"]:
                    raise ValueError("Incomplete fit or test-label leakage")
                if info["fit_file_hashes"] != manifest["fit_file_hashes"]:
                    raise ValueError("Stale training cache")
                if digest(root / info["checkpoint"]) != info["checkpoint_sha256"]:
                    raise ValueError("Selected checkpoint changed before evaluation")


def arguments():
    parser = argparse.ArgumentParser(description="Frozen GEARS + external-embedding residual experiments")
    parser.add_argument("--n-components", type=int, default=32)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--fusions", nargs="+", choices=FUSIONS, default=list(FUSIONS))
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=.001)
    parser.add_argument("--train-seed", type=int, default=0)
    parser.add_argument("--run-name", help="Separate experiment directory; default pca_<n-components>")
    parser.add_argument("--resume", action="store_true", help="Resume the same config; reuse completed fits")
    args = parser.parse_args()
    if min(args.n_components, args.epochs, args.patience, args.batch_size) <= 0 or args.lr <= 0:
        parser.error("Dimensions and training parameters must be positive")
    if args.run_name and (Path(args.run_name).name != args.run_name or args.run_name in [".", ".."]):
        parser.error("--run-name must be a single directory name")
    if any(len(set(values)) != len(values) for values in [args.seeds, args.fusions, args.methods]):
        parser.error("Seeds, fusions and methods must not contain duplicates")
    return args
