"""Shared condition-mean training and paired evaluation for the two adapters."""
import copy
import hashlib
import json
import pickle
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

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
from GEARS.interim_try.trans_frozen.backbone import build_model

METHODS = {
    "residual_sum": "原求和 + 单层 SAB 零初始化残差，冻结 GEARS。",
    "sum_mlp": "原求和 + 逐 token MLP 求和残差，冻结 GEARS；不使用 attention。",
}
DATA = BASE / "demo/data"


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def load_inputs(seed, device):
    ORIGINAL = BASE / f"results/norman/gears_seed{seed}"
    with (ORIGINAL / "checkpoint/config.pkl").open("rb") as f:
        config = pickle.load(f)
    config["device"] = device
    state = torch.load(ORIGINAL / "checkpoint/model.pt", map_location=device,
                       weights_only=True)
    with (DATA / f"norman/splits/norman_simulation_{seed}_0.75.pkl").open("rb") as f:
        splits = pickle.load(f)
    with (DATA / f"norman/splits/norman_simulation_{seed}_0.75_subgroup.pkl").open("rb") as f:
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
        first_weight=first_weight, original_batch_size=batch_size, counts=counts,
        seed=seed, original=ORIGINAL)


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
        records.append(dict(dataset="norman", model=method, seed=data["seed"],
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


def fit(method, adapter_class, config, state, data, train_idx, val_idx, baseline_pred, args):
    start = time.perf_counter()
    run_dir = HERE / method / f"seed{data['seed']}"
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    np.random.seed(0)
    random.seed(0)
    model = build_model(config, state, adapter_class)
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
                    pert_names=data["pert_names"], gene_names=data["gene_names"]),
               run_dir / "checkpoint.pt")
    improvement = 100 * (baseline_val - best_val) / baseline_val
    info = dict(method=method, status="trained", split_seed=data["seed"], train_seed=0,
                best_val_mse_de=best_val, baseline_val_mse_de=baseline_val,
                best_epoch=best_epoch, epochs_run=epoch,
                validation_improvement_pct=improvement,
                elapsed_seconds=time.perf_counter() - start,
                trainable_parameters=sum(p.numel() for p in trainable),
                frozen_pretrained_backbone=True, batch_size=32, lr=args.lr,
                weight_decay=0.01, residual_penalty=args.penalty,
                objective="train-condition mean all-gene MSE + train DE MSE + residual L2",
                validation_protocol=f"mean control; first/later mixture 1/{data['original_batch_size']}; validation conditions={len(val_idx)}",
                test_batch_size_recovered=data["original_batch_size"],
                checkpoint_sha256=hashlib.sha256((data["original"] / "checkpoint/model.pt").read_bytes()).hexdigest())
    dump(run_dir / "run_info.json", info)
    (run_dir / "LOG.md").write_text(
        f"# {method}\n\n{METHODS[method]}\n\n"
        f"- 划分 seed{data['seed']}；适配器初始化 seed0；冻结对应 seed 的 GEARS checkpoint。\n"
        f"- 训练条件均值拟合；全基因 MSE + 训练 DE MSE + {args.penalty} × 残差 L2。"
        "与原 GEARS 单细胞四次误差训练不同，不能单独归因于结构。\n"
        f"- 可训练参数 {info['trainable_parameters']:,}；最多 {args.epochs} epochs，"
        f"patience={args.patience}；实际 {epoch} epochs。\n"
        f"- 初始预测通过与原 GEARS 数值一致性检查；epoch0 也参与选择。\n"
        f"- 验证 DE MSE：{baseline_val:.8f} → {best_val:.8f}"
        f"（改善 {improvement:.2f}%），最佳 epoch {best_epoch}。\n"
        f"- 耗时 {info['elapsed_seconds']:.1f} 秒。\n"
        "- 未使用测试集选择方法、epoch、权重或超参数。\n", encoding="utf-8")
    with (run_dir / "LOG.md").open("a", encoding="utf-8") as f:
        f.write("- batch 位置校正：训练以 dummy control 前缀统一后续位置；验证混合首位/后续位；"
                "测试依据原条件顺序、细胞数及实际 GEARS batch_size 精确加权残差。\n")
    return model.eval(), info, run_dir


def run(method, adapter_class, seed):
    args = SimpleNamespace(device="cuda:0", epochs=80, patience=15,
                           lr=1e-3, penalty=1.0)
    torch.set_num_threads(4)
    torch.manual_seed(0)
    config, state, splits, data = load_inputs(seed, args.device)
    indices = {s: np.flatnonzero(np.isin(data["conditions"], ps) &
                                 (data["conditions"] != "ctrl"))
               for s, ps in splits.items()}
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        assert not set(splits[a]) & set(splits[b])
    baseline = GEARS_Model(config).to(args.device)
    baseline.load_state_dict(state)
    baseline.eval()
    all_idx = np.arange(len(data["conditions"]))
    baseline_pred = predict(baseline, all_idx, data, args.device)
    data["baseline_expected"] = predict_expected(baseline, all_idx, data, args.device)
    print(f"{method} seed{seed}: train={len(indices['train'])}, "
          f"val={len(indices['val'])}, test={len(indices['test'])}", flush=True)
    model, info, run_dir = fit(method, adapter_class, config, state, data,
                               indices["train"], indices["val"], baseline_pred, args)

    # Evaluate only after validation has selected the adapter checkpoint.
    test_idx = indices["test"]
    with np.load(data["original"] / "condition_means.npz") as original:
        np.testing.assert_array_equal(original["gene_names"], data["gene_names"])
        rows = {p: i for i, p in enumerate(original["conditions"])}
        assert set(rows) == set(data["conditions"][test_idx])
        order = [rows[p] for p in data["conditions"][test_idx]]
        reference = original["pred_mean"][order]
        truth = original["truth_mean"][order]
    np.testing.assert_allclose(truth, data["means"][test_idx], atol=1e-5, rtol=1e-5)
    historical = pd.read_csv(data["original"] / "per_condition_metrics.csv").set_index("condition")
    reconstructed = metrics_table(reference, truth, test_idx, data, "gears").set_index("condition")
    for metric in ["mse", "mse_de", "mse_top20_de_non_dropout"]:
        np.testing.assert_allclose(reconstructed[metric], historical.loc[reconstructed.index, metric],
                                   atol=1e-6, rtol=1e-4)
    expected = predict_expected(model, test_idx, data, args.device)
    pred = reference + expected - data["baseline_expected"][test_idx]
    overall = save_test(run_dir, method, pred, truth, test_idx, data)
    info.update(status="complete", overall_test_metrics=overall)
    dump(run_dir / "run_info.json", info)
    with (run_dir / "LOG.md").open("a", encoding="utf-8") as f:
        for metric, value in overall.items():
            f.write(f"- test {metric}: {value:.8f}; GEARS: {historical[metric].mean():.8f}\n")
    print(pd.Series(overall).to_string(), flush=True)

