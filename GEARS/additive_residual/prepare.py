"""Extend existing Additive+GEARS caches and extract frozen pre-sum GEARS tokens."""
import argparse
import pickle
import sys

import anndata as ad
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from common import BASE, DATA, HERE, HYBRID, digest, dump, identifiers, is_pair, split_for

sys.path.insert(0, str(BASE))
from additive.additive_baseline import additive_prediction, expression_mean, training_singles
from additive_withgreas_baseline.additive_withgears_baseline import (
    data_vocabulary, first_position_weights, forward_single, predict_singles,
)
from gears.model import GEARS_Model
sys.path.insert(0, str(HERE))


def pre_sum_embeddings(model):
    """Exactly pert_emb -> GO GNN, before summation and pert_fuse."""
    model.eval().requires_grad_(False)
    before = {name: value.detach().clone() for name, value in model.state_dict().items()}
    with torch.no_grad():
        layer = model.pert_emb
        ids = torch.arange(model.num_perts, device=model.args["device"])
        # Embedding(max_norm) normalizes a clone, so frozen parameters stay intact.
        tokens = F.embedding(ids, layer.weight.detach().clone(), layer.padding_idx, layer.max_norm,
                             layer.norm_type, layer.scale_grad_by_freq, layer.sparse)
        for i, gnn in enumerate(model.sim_layers):
            tokens = gnn(tokens, model.G_sim, model.G_sim_weight)
            if i < model.num_layers - 1:
                tokens = tokens.relu()
    for name, value in model.state_dict().items():
        if not torch.equal(value, before[name]):
            raise AssertionError(f"Frozen parameter changed: {name}")
    return tokens.detach().cpu().numpy()


def verify_embeddings(model, tokens, control):
    """Check against a hook in the unchanged GEARS forward, then restore weights."""
    state = {name: value.detach().clone() for name, value in model.state_dict().items()}
    captured = []
    layer = model.sim_layers[-1] if len(model.sim_layers) else model.pert_emb
    hook = layer.register_forward_hook(lambda module, inputs, output: captured.append(output.detach().cpu().numpy()))
    try:
        forward_single(model, 0, control, 2)
        np.testing.assert_allclose(tokens, captured[-1], atol=1e-6, rtol=1e-5)
    finally:
        hook.remove()
        model.load_state_dict(state)


def extend_predictions(conditions, available, mean, fallback, control, weights):
    """Compose cached components by calling the original Additive function."""
    predictions = []
    for p in conditions:
        components = []
        for gene in p.split("+"):
            labels = available[gene]
            if labels:
                components.append(mean(labels))
            else:
                first, later = fallback[gene]
                components.append(weights[p] * first + (1 - weights[p]) * later)
        predictions.append(additive_prediction(*components, control))
    return np.asarray(predictions)


def prepare_seed(seed, adata, labels, genes, mean, device):
    root = HERE / "cache" / f"seed{seed}"
    root.mkdir(parents=True, exist_ok=True)
    split = split_for(seed)
    pairs = {s: [p for p in split[s] if is_pair(p)] for s in ["train", "val", "test"]}
    if any(not p for p in pairs.values()):
        raise ValueError("Every partition needs double-perturbation conditions")
    original = BASE / "results/norman" / f"gears_seed{seed}"
    weights_file = original / "checkpoint/model.pt"
    checkpoint_hash = digest(weights_file)
    with (original / "checkpoint/config.pkl").open("rb") as f:
        config = pickle.load(f)
    import json
    run = json.loads((original / "run_info.json").read_text(encoding="utf-8"))
    if run["seed"] != seed or run["split"] != "simulation" or run["default_pert_graph"]:
        raise ValueError("Checkpoint/split mismatch")
    pert_names, counts = data_vocabulary(genes)
    if config["num_genes"] != len(genes) or config["num_perts"] != len(pert_names):
        raise ValueError("Checkpoint vocabulary mismatch")
    config["device"] = device
    model = GEARS_Model(config).to(device)
    model.load_state_dict(torch.load(weights_file, map_location="cpu", weights_only=True))
    model.eval().requires_grad_(False)
    baseline = HYBRID / "results" / f"additive_gears_seed{seed}" / "condition_means.npz"
    # Test truth_mean is intentionally never accessed during cache preparation.
    with np.load(baseline) as z:
        np.testing.assert_array_equal(z["gene_names"], genes)
        rows = {p: i for i, p in enumerate(z["conditions"])}
        if set(rows) != set(split["test"]):
            raise ValueError("Existing hybrid prediction cache uses a different test split")
        saved_control = z["control_mean"].copy()
        metric_control = z["metric_control_mean"].copy()
        test_base = z["pred_mean"][[rows[p] for p in pairs["test"]]].copy()
    control = mean(["ctrl"])
    np.testing.assert_array_equal(control, saved_control)
    tokens = pre_sum_embeddings(model)
    verify_embeddings(model, tokens, control)
    node = {g: i for i, g in enumerate(pert_names)}
    used_genes = sorted({g for ps in pairs.values() for p in ps for g in p.split("+")})
    if not set(used_genes).issubset(node):
        raise ValueError("Pair gene missing from GEARS perturbation vocabulary")
    np.savez_compressed(root / "embeddings.npz", gene_names=np.asarray(pert_names), embeddings=tokens)
    fit_genes = sorted({g for s in ["train", "val"] for p in pairs[s] for g in p.split("+")})
    available = {g: training_singles(g, set(split["train"])) for g in fit_genes}
    missing = [g for g in fit_genes if not available[g]]
    first, later = predict_singles(model, missing, node, control, int(run["batch_size"]))
    fallback = {g: (first[i], later[i]) for i, g in enumerate(missing)}
    manifest_rows = []
    for partition in ["train", "val", "test"]:
        conditions = pairs[partition]
        pair_tokens = np.asarray([[tokens[node[g]] for g in p.split("+")] for p in conditions])
        data = dict(conditions=np.asarray(conditions), pair_embeddings=pair_tokens,
                    gene_names=np.asarray(genes, dtype=str), control_mean=control, metric_control_mean=metric_control)
        if partition == "test":
            data["base_prediction"] = test_base
            if "truth_mean" in data or "residual" in data:
                raise AssertionError("Test targets must not enter fitting caches")
        else:
            weights = first_position_weights(split[partition], counts, int(run["batch_size"]))
            data["base_prediction"] = extend_predictions(conditions, available, mean, fallback, control, weights)
            data["truth_mean"] = np.asarray([mean([p]) for p in conditions])
            data["residual"] = data["truth_mean"] - data["base_prediction"]
        np.savez_compressed(root / f"{partition}.npz", **data)
        for p in conditions:
            manifest_rows.append(dict(seed=seed, partition=partition, condition=p,
                single_a_training_conditions=";".join(training_singles(p.split("+")[0], set(split["train"]))),
                single_b_training_conditions=";".join(training_singles(p.split("+")[1], set(split["train"])))))
    pd.DataFrame(manifest_rows).to_csv(root / "split_manifest.csv", index=False)
    if digest(weights_file) != checkpoint_hash:
        raise AssertionError("Original GEARS checkpoint was modified")
    dump(root / "manifest.json", dict(seed=seed, checkpoint=str(weights_file.relative_to(BASE)),
        checkpoint_sha256=checkpoint_hash, base_model="additive_gears (observed singles + GEARS fallback)",
        test_baseline_source=str(baseline.relative_to(BASE)), test_baseline_sha256=digest(baseline),
        baseline_api=["training_singles", "expression_mean", "predict_singles", "additive_prediction"],
        embedding_stage="GEARS pert_emb -> GO sim_layers, before sum and pert_fuse",
        embedding_dim=int(tokens.shape[1]), frozen_gears=True, external_embeddings=False,
        counts={s: len(v) for s, v in pairs.items()}, split_conditions={s: split[s] for s in split},
        fit_file_hashes={name: digest(root / name) for name in ["train.npz", "val.npz", "embeddings.npz"]},
        test_features_sha256=digest(root / "test.npz"), test_labels_in_fit_cache=False,
        baseline_extension="existing APIs; train/val only; deterministic original-size batch contexts",
        hyperparameter_selection="validation residual MSE only; no test expressions"))
    print(f"Prepared seed {seed}: { {s:len(p) for s,p in pairs.items()} }", flush=True)
    del model
    if device.startswith("cuda"):
        torch.cuda.empty_cache()


def prepare(seeds, device):
    torch.set_num_threads(4)
    labels, genes = identifiers()
    adata = ad.read_h5ad(DATA / "perturb_processed.h5ad", backed="r")
    cache = {}
    try:
        def mean(conditions):
            key = tuple(sorted(conditions))
            if key not in cache:
                cache[key] = expression_mean(adata, labels, list(key))
            return cache[key]
        for seed in seeds:
            prepare_seed(seed, adata, labels, genes, mean, device)
    finally:
        adata.file.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(1, 6)))
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    prepare(args.seeds, args.device)
