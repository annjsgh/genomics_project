"""Seed-1 frozen GEARS + train-condition-mean Set Transformer adapters.

All checkpoints, caches, logs and plots stay under this directory. Existing
GEARS sources, data, splits and results are read only. No downloads are used.
"""
import argparse
import copy
import hashlib
import json
import pickle
import random
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy import sparse
import torch
from torch_geometric.data import Data, Batch

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE))
from gears.model import GEARS_Model
from GEARS.interim_try.test_trans.models import build_model

METHODS = {
    "residual_sum": "Retain GEARS summation and pert_fuse; add a zero-initialized single-layer SAB residual for single and double perturbations.",
    "interaction_only": "Retain the original path but apply SAB residuals only to double perturbations; single-gene predictions remain unchanged.",
    "output_lowrank": "Freeze GEARS; use SAB to encode perturbation sets and correct expression through a low-rank basis of training residuals.",
    "sum_mlp": "No-attention ablation: apply an MLP per token then sum, retaining the same zero-initialized residual location and adaptation target.",
}
ORIGINAL = BASE / "results/norman/gears_seed1"
DATA = BASE / "demo/data"


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def load_inputs(device):
    with (ORIGINAL / "checkpoint/config.pkl").open("rb") as f:
        config = pickle.load(f)
    config["device"] = device
    state = torch.load(ORIGINAL / "checkpoint/model.pt", map_location=device,
                       weights_only=True)
    with (DATA / "norman/splits/norman_simulation_1_0.75.pkl").open("rb") as f:
        splits = pickle.load(f)
    with (DATA / "norman/splits/norman_simulation_1_0.75_subgroup.pkl").open("rb") as f:
        subgroup = pickle.load(f)
    with (DATA / "gene2go_all.pkl").open("rb") as f:
        gene2go = pickle.load(f)

    # Only X and metadata are loaded: avoid the large, unused counts layer.
    with h5py.File(DATA / "norman/perturb_processed.h5ad", "r") as f:
        def column(group, name):
            ds = f[f"{group}/{name}"]
            if "categories" in ds.attrs:
                return f[ds.attrs["categories"]].asstr()[:][ds[:]]
            return ds.asstr()[:]
        labels = column("obs", "condition")
        full_labels = column("obs", "condition_name")
        gene_names = column("var", "gene_name")
        gene_ids = column("var", "gene_id")
        X = sparse.csr_matrix((f["X/data"][:], f["X/indices"][:], f["X/indptr"][:]),
                              shape=tuple(f["X"].attrs["shape"]))
        conditions = np.array(sorted(set().union(*map(set, splits.values()))))
        means = np.stack([np.asarray(X[labels == p].mean(0)).ravel() for p in conditions])
        full_of = dict(zip(labels, full_labels))
        id_of = {g: i for i, g in enumerate(gene_ids)}
        de, non_dropout = [], []
        for p in conditions:
            if p == "ctrl":
                de.append(np.zeros(20, dtype=int))
                non_dropout.append(np.zeros(20, dtype=int))
            else:
                full = full_of[p]
                de.append([id_of[g] for g in f[f"uns/rank_genes_groups_cov_all/{full}"].asstr()[:20]])
                non_dropout.append([id_of[g] for g in f[f"uns/top_non_dropout_de_20/{full}"].asstr()[:]])
    # Same sorted perturbation vocabulary as PertData(default_pert_graph=False).
    targets = {g for p in set(labels) for g in p.split("+") if g != "ctrl"}
    pert_names = sorted((set(gene_names) | targets) & set(gene2go))
    assert len(pert_names) == config["num_perts"], "Perturbation vocabulary mismatch"
    idx = {g: i for i, g in enumerate(pert_names)}
    pert_idx = [[idx[g] for g in p.split("+") if g != "ctrl"] or [-1] for p in conditions]
    ctrl = means[list(conditions).index("ctrl")]
    category = {p: k for k, ps in subgroup["test_subgroup"].items() for p in ps}
    # GEARS' unshifted coexpression edges give the first graph a distinct context.
    # Recover the exact fraction of first-position cells in each test condition.
    batch_size = json.loads((ORIGINAL / "run_info.json").read_text())["batch_size"]
    counts = {p: int(np.sum(labels == p)) for p in conditions}
    first_weight = np.full(len(conditions), 1 / batch_size, dtype=np.float32)
    offset = 0
    for p in splits["test"]:
        n = counts[p]
        first_count = (offset + n - 1) // batch_size - (offset - 1) // batch_size
        first_weight[list(conditions).index(p)] = first_count / n
        offset += n
    return config, state, splits, dict(conditions=conditions, means=means,
        de=np.asarray(de), non_dropout=np.asarray(non_dropout), pert_idx=pert_idx,
        ctrl=ctrl, gene_names=gene_names, pert_names=pert_names, category=category,
        first_weight=first_weight, original_batch_size=batch_size, counts=counts)


def make_batch(indices, data, device, prefix=True):
    # In eval mode x enters only through the final additive skip connection.
    # A leading dummy keeps all real conditions in the same graph context.
    if prefix:
        indices = [list(data["conditions"]).index("ctrl"), *indices]
    graphs = [Data(x=torch.from_numpy(data["ctrl"].copy()).view(-1, 1),
                   pert_idx=data["pert_idx"][int(i)]) for i in indices]
    return Batch.from_data_list(graphs).to(device)


@torch.no_grad()
def predict(model, indices, data, device, batch_size=32, first=False):
    model.eval()
    if first:
        batch_size = 1
    return np.concatenate([model(make_batch(indices[j:j + batch_size], data, device,
                                           prefix=not first))[0 if first else 1:].cpu().numpy()
                           for j in range(0, len(indices), batch_size)])


def predict_expected(model, indices, data, device):
    first = predict(model, indices, data, device, first=True)
    later = predict(model, indices, data, device)
    weights = data["first_weight"][indices, None]
    return weights * first + (1 - weights) * later


def de_mse(pred, truth, de):
    return float(np.mean((np.take_along_axis(pred, de, 1) -
                          np.take_along_axis(truth, de, 1)) ** 2))


def corr(a, b):
    if np.std(a) == 0 or np.std(b) == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def metrics_table(pred, truth, indices, data, method):
    records = []
    for p, t, i in zip(pred, truth, indices):
        condition = data["conditions"][i]
        d, nd, ctrl = data["de"][i], data["non_dropout"][i], data["ctrl"]
        records.append(dict(dataset="norman", model=method, seed=1,
            category=data["category"].get(condition, "other"), condition=condition,
            mse=float(np.mean((p - t) ** 2)), pearson=corr(p, t),
            mse_de=float(np.mean((p[d] - t[d]) ** 2)), pearson_de=corr(p[d], t[d]),
            pearson_delta=corr(p - ctrl, t - ctrl),
            mse_top20_de_non_dropout=float(np.mean((p[nd] - t[nd]) ** 2)),
            pearson_delta_top20_de_non_dropout=corr(p[nd] - ctrl[nd], t[nd] - ctrl[nd])))
    return pd.DataFrame(records)


def save_test(run_dir, method, predicted, truth, test_idx, data):
    table = metrics_table(predicted, truth, test_idx, data, method)
    table.to_csv(run_dir / "per_condition_metrics.csv", index=False)
    table.groupby("category").mean(numeric_only=True).to_csv(run_dir / "subgroup_metrics.csv")
    np.savez_compressed(run_dir / "condition_means.npz", conditions=data["conditions"][test_idx],
                        pred_mean=predicted, truth_mean=truth, gene_names=data["gene_names"])
    return {m: float(table[m].mean()) for m in
            ["mse", "mse_de", "pearson", "pearson_de", "mse_top20_de_non_dropout", "pearson_delta"]}


def fit(method, config, state, data, train_idx, val_idx, baseline_pred, args):
    start = time.perf_counter()
    run_dir = HERE / "results" / method
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    np.random.seed(0)
    random.seed(0)
    # SVD basis is fitted ONLY to the training residuals. No validation/test labels.
    basis = None
    if method == "output_lowrank":
        residual = data["means"][train_idx] - baseline_pred[train_idx]
        _, _, vt = np.linalg.svd(residual, full_matrices=False)
        basis = torch.tensor(vt[:16].copy(), dtype=torch.float32, device=args.device)
    model = build_model(config, state, method, basis=basis).to(args.device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    baseline_val = de_mse(data["baseline_expected"][val_idx], data["means"][val_idx], data["de"][val_idx])
    best_val, best_epoch = baseline_val, 0
    best_state = copy.deepcopy(model.state_dict())
    initial_pred = predict_expected(model, val_idx, data, args.device)
    np.testing.assert_allclose(initial_pred, data["baseline_expected"][val_idx], rtol=1e-5, atol=2e-5)
    history = [dict(epoch=0, train_loss=np.nan, val_mse_de=baseline_val,
                    best_epoch=0, lr=args.lr)]
    # Prebuild tiny condition-mean batches, avoiding repeated PyG collation.
    rng = np.random.default_rng(0)
    for epoch in range(1, args.epochs + 1):
        model.train()  # The model keeps its frozen backbone/BatchNorm in eval mode.
        permutation = rng.permutation(train_idx)
        total_loss = 0.0
        for offset in range(0, len(permutation), 32):
            ids = permutation[offset:offset + 32]
            batch = make_batch(ids, data, args.device)
            target = torch.as_tensor(data["means"][ids], device=args.device)
            original = torch.as_tensor(baseline_pred[ids], device=args.device)
            de = torch.as_tensor(data["de"][ids], dtype=torch.long, device=args.device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(batch)[1:]  # Exclude the dummy control graph.
            # Explicitly changed objective for this adapter experiment:
            # condition-weighted whole-gene MSE + training DE MSE + residual penalty.
            loss = ((pred - target).square().mean() +
                    (pred.gather(1, de) - target.gather(1, de)).square().mean() +
                    args.penalty * (pred - original).square().mean())
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite loss in {method} epoch {epoch}")
            if loss.requires_grad:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
            total_loss += loss.item() * len(ids)
        val_pred = predict_expected(model, val_idx, data, args.device)
        val = de_mse(val_pred, data["means"][val_idx], data["de"][val_idx])
        if val < best_val:
            best_val, best_epoch = val, epoch
            best_state = copy.deepcopy(model.state_dict())
        history.append(dict(epoch=epoch, train_loss=total_loss / len(train_idx),
                            val_mse_de=val, best_epoch=best_epoch,
                            lr=optimizer.param_groups[0]["lr"]))
        scheduler.step()
        pd.DataFrame(history).to_csv(run_dir / "training_history.csv", index=False)
        if epoch % 5 == 0 or epoch == 1:
            print(f"{method} epoch={epoch} train={history[-1]['train_loss']:.6f} "
                  f"val_DE={val:.6f} best={best_val:.6f}@{best_epoch}", flush=True)
        if epoch >= 15 and epoch - best_epoch >= args.patience:
            break
    model.load_state_dict(best_state)
    torch.save(dict(state_dict=best_state, config=config, method=method,
                    basis=basis, pert_names=data["pert_names"], gene_names=data["gene_names"]),
               run_dir / "checkpoint.pt")
    improvement = 100 * (baseline_val - best_val) / baseline_val
    info = dict(method=method, status="trained", split_seed=1, train_seed=0,
                best_val_mse_de=best_val, baseline_val_mse_de=baseline_val,
                best_epoch=best_epoch, epochs_run=epoch,
                validation_improvement_pct=improvement,
                elapsed_seconds=time.perf_counter() - start,
                trainable_parameters=sum(p.numel() for p in trainable),
                frozen_pretrained_backbone=True, batch_size=32, lr=args.lr,
                weight_decay=0.01, residual_penalty=args.penalty,
                objective="train-condition mean all-gene MSE + train DE MSE + residual L2",
                validation_protocol="mean control; first/later graph contexts mixed at 1/32; 31 held-out conditions",
                test_batch_size_recovered=data["original_batch_size"],
                checkpoint_sha256=hashlib.sha256((ORIGINAL / "checkpoint/model.pt").read_bytes()).hexdigest())
    dump(run_dir / "run_info.json", info)
    (run_dir / "LOG.md").write_text(
        f"# {method}\n\n{METHODS[method]}\n\n"
        f"- split seed1；adapter initialization seed0；frozen original GEARS seed1 checkpoint。\n"
        f"- Fit training condition means；All-gene MSE + training DE MSE + {args.penalty} × residual L2。"
        "This differs from original GEARS single-cell quartic-error training, so effects cannot be attributed to architecture alone.\n"
        f"- Trainable parameters {info['trainable_parameters']:,}；at most {args.epochs} epochs，"
        f"patience={args.patience}；actual {epoch} epochs。\n"
        f"- Initial predictions match original GEARS numerically; epoch0 is also a selection candidate.\n"
        f"- Validation DE MSE：{baseline_val:.8f} → {best_val:.8f}"
        f"（improvement {improvement:.2f}%），best epoch {best_epoch}。\n"
        f"- Elapsed {info['elapsed_seconds']:.1f} seconds。\n"
        "- No test data select methods, epochs, weights, or hyperparameters.\n", encoding="utf-8")
    with (run_dir / "LOG.md").open("a", encoding="utf-8") as f:
        f.write("- Batch-position correction: prefix training batches with dummy control to use later positions; mix first/later positions during validation;"
                "Weight test residuals exactly by original condition order, cell counts, and actual batch_size=32.\n")
    return model.eval(), info, run_dir


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", nargs="+", choices=list(METHODS), default=list(METHODS))
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--penalty", type=float, default=1.0)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(0)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this experiment")
    config, state, splits, data = load_inputs(args.device)
    non_control = data["conditions"] != "ctrl"
    indices = {s: np.flatnonzero(np.isin(data["conditions"], ps) & non_control)
               for s, ps in splits.items()}
    assert not (set(splits["train"]) & set(splits["val"]))
    assert not (set(splits["train"]) & set(splits["test"]))
    assert not (set(splits["val"]) & set(splits["test"]))
    base = GEARS_Model(config).to(args.device)
    base.load_state_dict(state)
    base.eval()
    baseline_pred = predict(base, np.arange(len(data["conditions"])), data, args.device)
    data["baseline_expected"] = predict_expected(base, np.arange(len(data["conditions"])), data, args.device)
    print(f"Train={len(indices['train'])}, val={len(indices['val'])}, test={len(indices['test'])}", flush=True)
    (HERE / "results").mkdir(exist_ok=True)
    dump(HERE / "protocol.json", dict(split_seed=1, adapter_init_seed=0,
        planned_methods=list(METHODS), invocation_methods=args.methods,
        selection="minimum validation DE MSE, including epoch0",
        test_protocol="same original saved control pairing: original pred_mean + adapter delta",
        args=vars(args)))
    trained = []
    for method in args.methods:
        model, info, run_dir = fit(method, config, state, data, indices["train"],
                                   indices["val"], baseline_pred, args)
        trained.append((model.cpu(), info, run_dir))
        torch.cuda.empty_cache()

    # Test labels enter evaluation only AFTER every adaptation and selection ends.
    test_idx = indices["test"]
    original = np.load(ORIGINAL / "condition_means.npz")
    np.testing.assert_array_equal(original["gene_names"], data["gene_names"])
    rows = {p: i for i, p in enumerate(original["conditions"])}
    order = [rows[p] for p in data["conditions"][test_idx]]
    reference = original["pred_mean"][order]
    truth = original["truth_mean"][order]
    np.testing.assert_allclose(truth, data["means"][test_idx], atol=1e-5, rtol=1e-5)
    baseline_dir = HERE / "results/baseline"
    baseline_dir.mkdir(exist_ok=True)
    overall = save_test(baseline_dir, "baseline", reference, truth, test_idx, data)
    # Ensure condition-mean evaluation reproduces the original official metrics.
    historical = pd.read_csv(ORIGINAL / "per_condition_metrics.csv").set_index("condition")
    paired = pd.read_csv(baseline_dir / "per_condition_metrics.csv").set_index("condition")
    for metric in ["mse_de", "mse_top20_de_non_dropout"]:
        np.testing.assert_allclose(paired[metric], historical.loc[paired.index, metric], atol=1e-6, rtol=1e-4)
    dump(baseline_dir / "run_info.json", dict(method="baseline", status="complete",
        best_val_mse_de=de_mse(data["baseline_expected"][indices["val"]], data["means"][indices["val"]],
                              data["de"][indices["val"]]), overall_test_metrics=overall))
    for model, info, run_dir in trained:
        model.to(args.device)
        expected = predict_expected(model, test_idx, data, args.device)
        paired_prediction = reference + (expected - data["baseline_expected"][test_idx])
        overall = save_test(run_dir, info["method"], paired_prediction, truth, test_idx, data)
        info.update(status="complete", overall_test_metrics=overall)
        dump(run_dir / "run_info.json", info)
        with (run_dir / "LOG.md").open("a", encoding="utf-8") as f:
            f.write(f"- Test DE MSE：{overall['mse_de']:.8f}；"
                    f"Top20 non-dropout DE MSE：{overall['mse_top20_de_non_dropout']:.8f}。\n")
            f.write(f"- Test all-gene MSE：{overall['mse']:.8f}；Original GEARS："
                    f"{float(paired['mse'].mean()):.8f}；"
                    f"change {(overall['mse'] / float(paired['mse'].mean()) - 1) * 100:+.2f}%"
                    "（positive means worse）。\n")
        model.cpu()
    from GEARS.interim_try.test_trans.compare import main as compare
    compare()


if __name__ == "__main__":
    main()
