"""Fit residual heads using train/validation caches only. Test labels are not read."""
import argparse
import copy
import json
import pickle
import time

import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from common import HERE, METHODS, digest, dump, training_data
from models import neural_model, pair_features

NEURAL = {"set_transformer", "mlp", "bilinear"}


def mse(a, b):
    return float(np.mean((np.asarray(a, dtype=np.float64) - b) ** 2))


def fit_neural(method, train, val, args, root):
    torch.manual_seed(args.train_seed)
    rng = np.random.default_rng(args.train_seed)
    tokens = train["pair_embeddings"].astype(np.float64)
    mean, scale = tokens.mean(axis=(0, 1)), tokens.std(axis=(0, 1))
    scale[scale < 1e-8] = 1.0
    x = torch.as_tensor((tokens - mean) / scale, dtype=torch.float32, device=args.device)
    v = torch.as_tensor((val["pair_embeddings"] - mean) / scale, dtype=torch.float32, device=args.device)
    y = torch.as_tensor(train["residual"], dtype=torch.float32, device=args.device)
    model = neural_model(method, y.shape[1], x.shape[2]).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    best_score = mse(np.zeros_like(val["residual"]), val["residual"])
    best_state, best_epoch = copy.deepcopy(model.state_dict()), 0
    started = time.perf_counter()
    history = [dict(epoch=0, train_residual_mse=mse(np.zeros_like(train["residual"]), train["residual"]),
                    val_residual_mse=best_score, best_epoch=0, lr=args.lr, epoch_seconds=0.0)]
    lines = []
    for epoch in range(1, args.epochs + 1):
        tick = time.perf_counter()
        model.train()
        permutation = rng.permutation(len(x))
        for offset in range(0, len(x), args.batch_size):
            ids = permutation[offset:offset + args.batch_size]
            optimizer.zero_grad(set_to_none=True)
            loss = (model(x[ids]) - y[ids]).square().mean()
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite residual training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            pred_train = model(x).cpu().numpy().astype(np.float64)
            pred_val = model(v).cpu().numpy().astype(np.float64)
        score = mse(pred_val, val["residual"])
        if score < best_score:
            best_score, best_epoch = score, epoch
            best_state = copy.deepcopy(model.state_dict())
        elapsed = time.perf_counter() - tick
        history.append(dict(epoch=epoch, train_residual_mse=mse(pred_train, train["residual"]),
            val_residual_mse=score, best_epoch=best_epoch, lr=optimizer.param_groups[0]["lr"], epoch_seconds=elapsed))
        line = (f"{method} epoch={epoch} train={history[-1]['train_residual_mse']:.8f} "
                f"val={score:.8f} best={best_score:.8f}@{best_epoch} seconds={elapsed:.3f}")
        print(line, flush=True)
        lines.append(line)
        pd.DataFrame(history).to_csv(root / "training_history.csv", index=False)
        (root / "train.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
        scheduler.step()
        if epoch >= 15 and epoch - best_epoch >= args.patience:
            break
    checkpoint = dict(method=method, state_dict={k: v.cpu() for k, v in best_state.items()},
        n_genes=int(y.shape[1]), dim=int(x.shape[2]), input_mean=mean.tolist(), input_scale=scale.tolist())
    torch.save(checkpoint, root / "checkpoint.pt")
    return dict(best_epoch=best_epoch, best_val_residual_mse=best_score, epochs_run=epoch,
                trainable_parameters=sum(p.numel() for p in model.parameters()),
                elapsed_seconds=time.perf_counter() - started, checkpoint="checkpoint.pt")


def fit_classical(method, train, val, root):
    started = time.perf_counter()
    x, v = pair_features(train["pair_embeddings"]), pair_features(val["pair_embeddings"])
    y, target_val = train["residual"], val["residual"]
    best = dict(estimator=None, method=method, n_genes=y.shape[1], constant=None)
    best_score = mse(np.zeros_like(target_val), target_val)
    best_candidate = "zero"
    history = [dict(candidate="zero", train_residual_mse=mse(np.zeros_like(y), y), val_residual_mse=best_score)]
    if method == "ridge":
        candidates = [(f"alpha={alpha}", make_pipeline(StandardScaler(), Ridge(alpha=alpha, solver="cholesky")))
                      for alpha in [.001, .01, .1, 1., 10., 100., 1000.]]
    elif method == "kernel_ridge":
        candidates = [(f"alpha={alpha},gamma={gamma}", make_pipeline(StandardScaler(),
            KernelRidge(alpha=alpha, kernel="rbf", gamma=gamma)))
            for alpha in [.01, .1, 1., 10.] for gamma in [.1 / x.shape[1], 1 / x.shape[1], 10 / x.shape[1]]]
    else:
        candidates = [("training_mean", None)]
    for name, estimator in candidates:
        tick = time.perf_counter()
        if estimator is None:
            constant = y.mean(axis=0)
            p, q = np.broadcast_to(constant, y.shape), np.broadcast_to(constant, target_val.shape)
        else:
            estimator.fit(x, y)
            p, q = estimator.predict(x), estimator.predict(v)
            constant = None
        score = mse(q, target_val)
        history.append(dict(candidate=name, train_residual_mse=mse(p, y), val_residual_mse=score,
                            fit_seconds=time.perf_counter() - tick))
        if score < best_score:
            best_score, best_candidate = score, name
            best = dict(method=method, estimator=estimator, n_genes=y.shape[1], constant=constant)
    with (root / "checkpoint.pkl").open("wb") as f:
        pickle.dump(best, f)
    pd.DataFrame(history).to_csv(root / "training_history.csv", index=False)
    (root / "train.log").write_text(pd.DataFrame(history).to_string(index=False) + "\n", encoding="utf-8")
    return dict(best_candidate=best_candidate, best_val_residual_mse=best_score,
        candidates_tried=len(history), elapsed_seconds=time.perf_counter() - started,
        checkpoint="checkpoint.pkl", sklearn_version=sklearn.__version__)


def fit(seed, method, args):
    root = HERE / "results" / method / f"seed{seed}"
    root.mkdir(parents=True, exist_ok=True)
    train, val, manifest = training_data(seed)
    if method in NEURAL:
        info = fit_neural(method, train, val, args, root)
    else:
        with threadpool_limits(limits=4):
            info = fit_classical(method, train, val, root)
    info.update(status="trained", method=method, seed=seed, train_seed=args.train_seed,
        n_train_pairs=len(train["conditions"]), n_val_pairs=len(val["conditions"]),
        train_conditions=train["conditions"].tolist(), val_conditions=val["conditions"].tolist(),
        base_model=manifest["base_model"], frozen_gears=True, external_embeddings=False,
        selection="minimum validation all-gene residual MSE; zero residual included",
        objective="MSE(predicted residual, true expression minus cached Additive+GEARS prediction)",
        test_labels_accessed_during_fit=False, lr=args.lr, batch_size=args.batch_size, max_epochs=args.epochs,
        patience=args.patience, fit_file_hashes=manifest["fit_file_hashes"],
        checkpoint_sha256=digest(root / info["checkpoint"]))
    if method in NEURAL:
        info.update(optimizer="AdamW", weight_decay=.01, scheduler="CosineAnnealingLR",
                    input_standardization="training tokens only; shared across the two positions")
    elif method in ["ridge", "kernel_ridge"]:
        info["input_standardization"] = "StandardScaler fitted on training symmetric pair features only"
    dump(root / "run_info.json", info)
    (root / "LOG.md").write_text(
        f"# {method}, split {seed}\n\n"
        f"- Train/validation pairs: {info['n_train_pairs']}/{info['n_val_pairs']}.\n"
        "- Frozen GEARS pre-sum tokens; only new residual model fitted.\n"
        "- Training target: observed mean minus cached Additive+GEARS prediction.\n"
        "- Loss and checkpoint selection: all-gene residual MSE; no DE loss.\n"
        f"- Best validation residual MSE: {info['best_val_residual_mse']:.10f}.\n"
        "- Zero residual is a candidate; test labels not loaded during fitting.\n"
        f"- Elapsed: {info['elapsed_seconds']:.3f} seconds.\n", encoding="utf-8")
    print(f"FIT DONE seed={seed} method={method} val={info['best_val_residual_mse']:.8f}", flush=True)
    return info


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(1, 6)))
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=.001)
    parser.add_argument("--train-seed", type=int, default=0)
    return parser.parse_args()


if __name__ == "__main__":
    args = arguments()
    torch.set_num_threads(4)
    if min(args.epochs, args.patience, args.batch_size) <= 0 or args.lr <= 0:
        raise ValueError("Training parameters must be positive")
    for seed in args.seeds:
        for method in args.methods:
            fit(seed, method, args)
