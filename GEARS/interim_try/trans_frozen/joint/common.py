"""Single-cell joint training with the original GEARS loss and matched settings."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import pickle
import random
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch_geometric.loader import DataLoader

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
DATA = BASE / "demo/data"
sys.path.insert(0, str(BASE))
from gears import GEARS, PertData
from gears.inference import evaluate, compute_metrics, deeper_analysis, non_dropout_analysis
from gears.utils import loss_fct
from GEARS.interim_try.trans_frozen.joint.backbone import JointGEARS

METHODS = {
    "baseline": "Original GEARS trained from scratch under the matched protocol.",
    "residual_sum": "Original summation + single-layer SAB residual; train GEARS and the added module jointly.",
    "sum_mlp": "Original summation + summed per-token MLP residual; train GEARS and the added module jointly.",
}
METRICS = ["mse", "pearson", "mse_de", "pearson_de", "pearson_delta",
           "mse_top20_de_non_dropout", "pearson_delta_top20_de_non_dropout",
           "frac_opposite_direction_top20_non_dropout", "frac_sigma_below_1_non_dropout"]


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=range(1, 6), required=True)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    return args


def write_info(path, info):
    path.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")


def load_context(seed, device):
    # Reuse the existing train-derived graphs and cached cell/control pairings.
    # No trained model.pt is loaded. Each group initializes all weights afresh.
    original = BASE / f"results/norman/gears_seed{seed}"
    required = [DATA / "gene2go_all.pkl", DATA / "norman/perturb_processed.h5ad",
                DATA / "norman/data_pyg/cell_graphs.pkl",
                DATA / f"norman/splits/norman_simulation_{seed}_0.75.pkl",
                DATA / f"norman/splits/norman_simulation_{seed}_0.75_subgroup.pkl",
                original / "checkpoint/config.pkl", original / "condition_means.npz"]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(f"Required local input not found: {path}")
    with (original / "checkpoint/config.pkl").open("rb") as f:
        config = pickle.load(f)
    for name in ["G_go", "G_go_weight", "G_coexpress", "G_coexpress_weight"]:
        if config.get(name) is None:
            raise ValueError(f"Missing cached graph: {name}")
    pert = PertData(str(DATA), default_pert_graph=False)
    pert.load(data_path=str(DATA / "norman"))
    pert.prepare_split(split="simulation", seed=seed)
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        if set(pert.set2conditions[a]) & set(pert.set2conditions[b]):
            raise ValueError(f"Overlapping {a}/{b} conditions")
    pert.get_dataloader(batch_size=32, test_batch_size=32)
    # Own generator ensures identical minibatches despite extra adapter parameters.
    pert.dataloader = {
        "train_loader": DataLoader(pert.dataloader["train_loader"].dataset,
            batch_size=32, shuffle=True, drop_last=True,
            generator=torch.Generator().manual_seed(0)),
        "val_loader": DataLoader(pert.dataloader["val_loader"].dataset,
            batch_size=32, shuffle=False),
        "test_loader": DataLoader(pert.dataloader["test_loader"].dataset,
            batch_size=32, shuffle=False),
    }
    trainer = GEARS(pert, device=device, weight_bias_track=False)
    with np.load(original / "condition_means.npz") as old:
        np.testing.assert_array_equal(old["gene_names"], np.asarray(trainer.gene_list))
    if trainer.num_perts != config["num_perts"]:
        raise ValueError("Perturbation vocabulary mismatch")
    for name in ["device", "num_genes", "num_perts"]:
        config.pop(name, None)
    torch.manual_seed(0)
    trainer.model_initialize(**config)
    return trainer


def fit(trainer, model, run_dir, epochs):
    """All groups use Adam, the original single-cell loss and 15 epochs by default."""
    model.to(trainer.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)
    history, best_state = [], None
    best_val, best_epoch = np.inf, 0
    for epoch in range(1, epochs + 1):
        model.train()  # Backbone + adapter + BatchNorm all participate in training.
        loss_sum, n_batches = 0.0, 0
        for step, batch in enumerate(trainer.dataloader["train_loader"], 1):
            batch = batch.to(trainer.device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(batch)
            loss = loss_fct(pred, batch.y, batch.pert, ctrl=trainer.ctrl_expression,
                            dict_filter=trainer.dict_filter,
                            direction_lambda=trainer.config["direction_lambda"])
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite training loss at epoch {epoch}, step {step}")
            loss.backward()
            torch.nn.utils.clip_grad_value_(model.parameters(), clip_value=1.0)
            optimizer.step()
            loss_sum += float(loss.item())
            n_batches += 1
            if step == 1 or step % 100 == 0:
                print(f"epoch={epoch} step={step} loss={loss.item():.6f}", flush=True)
        if n_batches == 0:
            raise ValueError("Empty training loader")
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step()
        # Official metrics average predicted/true expression per condition.
        val_result = evaluate(trainer.dataloader["val_loader"], model, False, trainer.device)
        val, _ = compute_metrics(val_result)
        del val_result
        if not np.isfinite(val["mse_de"]):
            raise RuntimeError("Nonfinite validation DE MSE")
        if val["mse_de"] < best_val:
            best_val, best_epoch = float(val["mse_de"]), epoch
            best_state = deepcopy(model.state_dict())
        history.append(dict(epoch=epoch, lr=lr, train_loss=loss_sum / n_batches,
                            val_mse=float(val["mse"]), val_mse_de=float(val["mse_de"]),
                            val_pearson=float(val["pearson"]),
                            val_pearson_de=float(val["pearson_de"]), best_epoch=best_epoch))
        pd.DataFrame(history).to_csv(run_dir / "training_history.csv", index=False)
        print(f"epoch={epoch} val_DE_MSE={val['mse_de']:.6f} "
              f"best={best_val:.6f}@{best_epoch}", flush=True)
    model.load_state_dict(best_state)
    model.eval()
    return best_val, best_epoch


def save_metrics(trainer, model, run_dir, method, seed):
    result = evaluate(trainer.dataloader["test_loader"], model, False, trainer.device)
    overall, per_pert = compute_metrics(result)
    deep = deeper_analysis(trainer.adata, result)
    non_dropout = non_dropout_analysis(trainer.adata, result)
    categories = {p: group for group, ps in trainer.subgroup["test_subgroup"].items() for p in ps}
    rows = []
    for p, values in per_pert.items():
        row = dict(dataset="norman", model=method, seed=seed,
                   category=categories.get(p, "other"), condition=p)
        row.update(values)
        row.update(deep.get(p, {}))
        row.update(non_dropout.get(p, {}))
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(run_dir / "per_condition_metrics.csv", index=False)
    groups = []
    for group, subset in table.groupby("category"):
        row = dict(dataset="norman", model=method, seed=seed,
                   category=group, n_conditions=len(subset))
        row.update({m: float(subset[m].mean()) for m in METRICS})
        groups.append(row)
    pd.DataFrame(groups).to_csv(run_dir / "subgroup_metrics.csv", index=False)
    conditions = np.unique(result["pert_cat"])
    np.savez_compressed(run_dir / "condition_means.npz", conditions=conditions,
        gene_names=np.asarray(trainer.gene_list, dtype=str),
        pred_mean=np.stack([result["pred"][result["pert_cat"] == p].mean(0) for p in conditions]),
        truth_mean=np.stack([result["truth"][result["pert_cat"] == p].mean(0) for p in conditions]))
    return {m: float(table[m].mean()) for m in METRICS}


def run(method, adapter_class, args):
    torch.set_num_threads(4)
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    run_dir = HERE / method / f"seed{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    trainer = load_context(args.seed, args.device)
    model = trainer.model
    if adapter_class is not None:
        torch.manual_seed(0)
        model = JointGEARS(trainer.config, adapter_class).to(args.device)
    assert all(p.requires_grad for p in model.parameters())
    info = dict(status="training", dataset="norman", model=method, seed=args.seed,
        train_seed=0, split="simulation", initialization="random_from_scratch",
        frozen_backbone=False, epochs=args.epochs, hidden_size=64,
        batch_size=32, test_batch_size=32, lr=1e-3, weight_decay=5e-4,
        optimizer="Adam", scheduler="StepLR(step_size=1, gamma=0.5)",
        objective="original GEARS loss_fct: single-cell fourth-power error + direction term",
        direction_lambda=float(trainer.config["direction_lambda"]),
        selection="minimum validation mse_de after each epoch; no early stopping",
        validation_order="fixed; identical across all three groups",
        graph_source=str(BASE / f"results/norman/gears_seed{args.seed}/checkpoint/config.pkl"),
        device=args.device, torch_version=torch.__version__)
    write_info(run_dir / "run_info.json", info)
    print(f"{method} | split seed{args.seed} | jointly trainable parameters "
          f"{sum(p.numel() for p in model.parameters()):,}", flush=True)
    start = time.perf_counter()
    best_val, best_epoch = fit(trainer, model, run_dir, args.epochs)
    trainer.best_model = model
    trainer.save_model(str(run_dir / "checkpoint"))
    overall = save_metrics(trainer, model, run_dir, method, args.seed)
    info.update(status="complete", best_epoch=best_epoch, best_val_mse_de=best_val,
                elapsed_seconds=time.perf_counter() - start, overall_test_metrics=overall)
    write_info(run_dir / "run_info.json", info)
    (run_dir / "LOG.md").write_text(
        f"# {method} / seed{args.seed}\n\n{METHODS[method]}\n\n"
        "- Initialize with seed0; read the current simulation split, cached cell/control pairings, and graphs.\n"
        "- Do not load pretrained weights or freeze parameters; train BatchNorm normally.\n"
        f"- Original GEARS single-cell loss; Adam lr=0.001, weight_decay=0.0005; halve the learning rate each epoch;"
        f"training {args.epochs} epochs, selecting the best model by validation DE MSE.\n"
        f"- best epoch={best_epoch}，Validation DE MSE={best_val:.8f}。\n"
        + "\n".join(f"- Test {m}: {v:.8f}" for m, v in overall.items()) + "\n",
        encoding="utf-8")
    print(pd.Series(overall).to_string(), flush=True)
