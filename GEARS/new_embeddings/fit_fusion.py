"""Fit only residual modules, using the existing train/validation residual targets."""
import copy
import time

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from fusion import (FusionHead, NEURAL, digest, dump, fused_tokens, legacy_train,
                    read_json, result_root)


def fit_neural(method, train, val, args, root):
    torch.manual_seed(args.train_seed)
    torch.cuda.manual_seed_all(args.train_seed)
    rng = np.random.default_rng(args.train_seed)
    tokens = train["pair_embeddings"]
    mean, scale = tokens.mean(axis=(0, 1)), tokens.std(axis=(0, 1))
    scale[scale < 1e-8] = 1.0
    x = torch.as_tensor((tokens - mean) / scale, dtype=torch.float32, device=args.device)
    v = torch.as_tensor((val["pair_embeddings"] - mean) / scale, dtype=torch.float32, device=args.device)
    y = torch.as_tensor(train["residual"], dtype=torch.float32, device=args.device)
    model = FusionHead(method, x.shape[2], y.shape[1]).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    mse = legacy_train.mse
    best_score = mse(np.zeros_like(val["residual"]), val["residual"])
    best_state, best_epoch = copy.deepcopy(model.state_dict()), 0
    history = [dict(epoch=0, train_residual_mse=mse(np.zeros_like(train["residual"]), train["residual"]),
                    val_residual_mse=best_score, best_epoch=0, lr=args.lr, epoch_seconds=0.0)]
    started = time.perf_counter()
    with (root / "train.log").open("w", encoding="utf-8", buffering=1) as log:
        for epoch in range(1, args.epochs + 1):
            tick = time.perf_counter()
            model.train()
            order = rng.permutation(len(x))
            for offset in range(0, len(x), args.batch_size):
                ids = order[offset:offset + args.batch_size]
                optimizer.zero_grad(set_to_none=True)
                loss = (model(x[ids]) - y[ids]).square().mean()
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite residual loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            model.eval()
            with torch.no_grad():
                p = model(x).cpu().numpy().astype(np.float64)
                q = model(v).cpu().numpy().astype(np.float64)
            score = mse(q, val["residual"])
            if score < best_score:
                best_score, best_epoch, best_state = score, epoch, copy.deepcopy(model.state_dict())
            elapsed = time.perf_counter() - tick
            history.append(dict(epoch=epoch, train_residual_mse=mse(p, train["residual"]),
                val_residual_mse=score, best_epoch=best_epoch,
                lr=optimizer.param_groups[0]["lr"], epoch_seconds=elapsed))
            line = f"epoch={epoch} train={history[-1]['train_residual_mse']:.8f} val={score:.8f} best={best_score:.8f}@{best_epoch} seconds={elapsed:.3f}"
            print(f"{root.parent.parent.name}/{method}/{root.name} {line}", flush=True)
            log.write(line + "\n")
            pd.DataFrame(history).to_csv(root / "training_history.csv", index=False)
            scheduler.step()
            if epoch >= 15 and epoch - best_epoch >= args.patience:
                break
    checkpoint = dict(method=method, input_dim=x.shape[2], n_genes=y.shape[1], hidden_dim=64,
        input_mean=mean.tolist(), input_scale=scale.tolist(),
        state_dict={k: value.cpu() for k, value in best_state.items()})
    torch.save(checkpoint, root / "checkpoint.pt")
    return dict(checkpoint="checkpoint.pt", best_epoch=best_epoch, epochs_run=epoch,
        best_val_residual_mse=best_score, elapsed_seconds=time.perf_counter() - started,
        trainable_parameters=sum(p.numel() for p in model.parameters()))


def fit(experiment, seed, fusion, method, train, val, manifest, external, args):
    root = result_root(experiment, fusion, method, seed)
    if args.resume and (root / "run_info.json").is_file():
        info = read_json(root / "run_info.json")
        if info["status"] in ["trained", "complete"]:
            if digest(root / info["checkpoint"]) != info["checkpoint_sha256"]:
                raise ValueError("Cannot resume a changed checkpoint")
            print(f"REUSE FIT {fusion}/{method}/seed{seed}", flush=True)
            return
    root.mkdir(parents=True, exist_ok=True)
    t = dict(train, pair_embeddings=fused_tokens(train, external, fusion))
    v = dict(val, pair_embeddings=fused_tokens(val, external, fusion))
    if method in NEURAL:
        info = fit_neural(method, t, v, args, root)
    else:
        with threadpool_limits(limits=4):
            info = legacy_train.fit_classical(method, t, v, root)
    info.update(status="trained", seed=seed, fusion=fusion, method=method,
        input_dim=t["pair_embeddings"].shape[2], hidden_dim=64 if method in NEURAL else None,
        n_components=args.n_components, train_seed=args.train_seed,
        n_train_pairs=len(t["conditions"]), n_val_pairs=len(v["conditions"]),
        train_conditions=t["conditions"].tolist(), val_conditions=v["conditions"].tolist(),
        frozen_gears=True, external_embeddings=True, baseline_retrained=False,
        base_model=manifest["base_model"], fit_file_hashes=manifest["fit_file_hashes"],
        objective="all-gene MSE on truth minus existing Additive+GEARS prediction",
        selection="minimum validation all-gene residual MSE; zero correction included",
        test_labels_accessed_during_fit=False,
        checkpoint_sha256=digest(root / info["checkpoint"]), lr=args.lr, max_epochs=args.epochs,
        patience=args.patience, batch_size=args.batch_size)
    dump(root / "run_info.json", info)
    (root / "LOG.md").write_text(f"# {fusion} / {method} / seed{seed}\n\n"
        f"- Train/validation pairs: {len(t['conditions'])}/{len(v['conditions'])}.\n"
        f"- Fused token dimension: {info['input_dim']}; PCA: {args.n_components} per external view.\n"
        "- Existing Additive+GEARS predictions and residual targets reused unchanged.\n"
        "- Only residual parameters fitted; test labels unavailable during fitting.\n"
        f"- Best validation residual MSE: {info['best_val_residual_mse']:.10f}.\n"
        f"- Elapsed: {info['elapsed_seconds']:.3f} seconds.\n", encoding="utf-8")
    print(f"FIT DONE {fusion}/{method}/seed{seed}: val={info['best_val_residual_mse']:.8f}", flush=True)
