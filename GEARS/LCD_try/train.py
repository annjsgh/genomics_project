"""Supervised latent-residual fitting with output shrinkage and validation early stop."""
import sys
sys.dont_write_bytecode = True
import copy
import itertools
import time

import numpy as np
import pandas as pd
import torch

from shared import HERE, digest, dump, fit_scaling, inputs, model_for, predict, read_json, validation_scores


def configurations():
    configs = []
    for family in ["mlp_state", "iterative_residual"]:
        for latent, steps, eta, penalty, lr in itertools.product(
                [32, 64], [1] if family == "mlp_state" else [2, 3], [.25, .5, 1.], [0., .01, .1], [.0003, .001]):
            config = dict(family=family, latent_dim=latent, steps=steps, eta=eta,
                          lambda_residual=penalty, lr=lr)
            config["config_id"] = f"z{latent}_t{steps}_eta{eta:g}_reg{penalty:g}_lr{lr:g}"
            configs.append(config)
    return configs


def fit(seed, config, train, val, manifest, de, args):
    root = HERE / "trials" / config["family"] / config["config_id"] / f"seed{seed}"
    info_path = root / "run_info.json"
    if info_path.exists():
        info = read_json(info_path)
        if digest(root / "checkpoint.pt") != info["checkpoint_sha256"]:
            raise ValueError("Trial checkpoint changed")
        return info["validation_row"]
    root.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.train_seed)
    torch.cuda.manual_seed_all(args.train_seed)
    rng = np.random.default_rng(args.train_seed)
    scaling = fit_scaling(train)
    x, tokens = inputs(train, scaling, args.device)
    vx, vt = inputs(val, scaling, args.device)
    y = torch.as_tensor(train["residual"], dtype=torch.float32, device=args.device)
    model = model_for(config, y.shape[1]).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    def mse(a,b):
        return float(np.mean((a-b)**2))
    best = mse(np.zeros_like(val["residual"]), val["residual"])
    best_epoch, best_state = 0, copy.deepcopy(model.state_dict())
    history = [dict(epoch=0, train_residual_mse=mse(np.zeros_like(train["residual"]),train["residual"]),
        val_residual_mse=best, residual_amplitude=0., train_objective=mse(np.zeros_like(train["residual"]),train["residual"]),
        best_epoch=0, lr=config["lr"], epoch_seconds=0.)]
    started = time.perf_counter()
    with (root / "train.log").open("w",encoding="utf-8",buffering=1) as log:
        for epoch in range(1,args.epochs+1):
            tick = time.perf_counter()
            model.train()
            order = rng.permutation(len(x))
            for offset in range(0,len(x),args.batch_size):
                ids = order[offset:offset+args.batch_size]
                optimizer.zero_grad(set_to_none=True)
                pred = model(x[ids], tokens[ids])
                loss = (pred-y[ids]).square().mean() + config["lambda_residual"]*pred.square().mean()
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite training loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                optimizer.step()
            model.eval()
            with torch.no_grad():
                p = model(x,tokens).cpu().numpy().astype(np.float64)
                q = model(vx,vt).cpu().numpy().astype(np.float64)
            score = mse(q,val["residual"])
            if score < best:
                best,best_epoch,best_state = score,epoch,copy.deepcopy(model.state_dict())
            train_mse, amplitude = mse(p,train["residual"]), float(np.mean(p*p))
            elapsed=time.perf_counter()-tick
            history.append(dict(epoch=epoch,train_residual_mse=train_mse,val_residual_mse=score,
                residual_amplitude=amplitude,train_objective=train_mse+config["lambda_residual"]*amplitude,
                best_epoch=best_epoch,lr=optimizer.param_groups[0]["lr"],epoch_seconds=elapsed))
            log.write(f"epoch={epoch} train={train_mse:.9f} val={score:.9f} amplitude={amplitude:.9f} best={best:.9f}@{best_epoch} seconds={elapsed:.4f}\n")
            pd.DataFrame(history).to_csv(root / "training_history.csv",index=False)
            scheduler.step()
            if epoch >= 20 and epoch-best_epoch >= args.patience:
                break
    cp = dict(config=config,n_genes=int(y.shape[1]),scaling=scaling,
              state_dict={k:v.cpu() for k,v in best_state.items()})
    torch.save(cp,root / "checkpoint.pt")
    scores=validation_scores(predict(root,val,args.device),val["residual"],de)
    np.testing.assert_allclose(scores["val_mse"],best,rtol=1e-6,atol=1e-10)
    row=dict(seed=seed,**config,**scores,best_epoch=best_epoch,epochs_run=epoch,
        elapsed_seconds=time.perf_counter()-started,checkpoint_root=str(root.relative_to(HERE)),
        trainable_parameters=sum(p.numel() for p in model.parameters()))
    dump(info_path,dict(config=config,status="trained",validation_row=row,
        frozen_gears=True,external_embeddings=False,test_labels_accessed_during_fit=False,
        fit_file_hashes=manifest["fit_file_hashes"],checkpoint_sha256=digest(root/"checkpoint.pt"),
        checkpoint_selection="validation all-gene residual MSE; zero correction included",
        n_train_pairs=len(train["conditions"]),n_val_pairs=len(val["conditions"])))
    (root / "LOG.md").write_text(
        f"# {config['family']} {config['config_id']}, split {seed}\n\n"
        f"Train/validation pairs: {len(train['conditions'])}/{len(val['conditions'])}.\n\n"
        "Target: unchanged cached true expression minus Additive+GEARS prediction.\n"
        "Only encoder, symmetric interaction projection, shared update MLP and decoder are trained.\n"
        f"Best epoch: {best_epoch}; validation MSE: {scores['val_mse']:.10f}; validation Top20 DE MSE: {scores['val_top20_de_mse']:.10f}.\n",
        encoding="utf-8")
    return row
