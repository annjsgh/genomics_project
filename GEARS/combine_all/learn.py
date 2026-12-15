"""Residual MLP on frozen state/external inputs, with the original MSE protocol."""
import copy
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from experiment_data import lcd, classical


class ResidualMLP(nn.Module):
    def __init__(self, dimension, n_genes):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(dimension,64),nn.GELU(),nn.Linear(64,64),nn.GELU())
        self.head = nn.Linear(64,n_genes)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        return self.head(self.body(x))


def predict(root, x, device="cpu"):
    info = lcd.read_json(root / "run_info.json")
    if info["method"] == "kernel_ridge":
        return classical.predict(root,x)
    cp = torch.load(root / "checkpoint.pt",weights_only=True,map_location="cpu")
    model = ResidualMLP(cp["input_dim"],cp["n_genes"]).to(device)
    model.load_state_dict(cp["state_dict"])
    model.eval()
    values = (x-np.asarray(cp["input_mean"]))/np.asarray(cp["input_scale"])
    with torch.no_grad():
        result = model(torch.as_tensor(values,dtype=torch.float32,device=device)).cpu().numpy().astype(np.float64)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite residual prediction")
    return result


def fit_mlp(root,x,y,vx,vy,args):
    torch.manual_seed(args.train_seed)
    torch.cuda.manual_seed_all(args.train_seed)
    rng=np.random.default_rng(args.train_seed)
    mean,scale=x.mean(axis=0),x.std(axis=0)
    scale[scale<1e-8]=1
    tx=torch.as_tensor((x-mean)/scale,dtype=torch.float32,device=args.device)
    tv=torch.as_tensor((vx-mean)/scale,dtype=torch.float32,device=args.device)
    target=torch.as_tensor(y,dtype=torch.float32,device=args.device)
    model=ResidualMLP(x.shape[1],y.shape[1]).to(args.device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.01)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=args.epochs)
    mse=lambda a,b:float(np.mean((a-b)**2))
    best=mse(np.zeros_like(vy),vy)
    best_epoch,best_state=0,copy.deepcopy(model.state_dict())
    history=[dict(epoch=0,train_residual_mse=mse(np.zeros_like(y),y),val_residual_mse=best,
                  residual_amplitude=0.,train_objective=mse(np.zeros_like(y),y),best_epoch=0,epoch_seconds=0.)]
    started=time.perf_counter()
    with (root/"train.log").open("w",encoding="utf-8",buffering=1) as log:
        for epoch in range(1,args.epochs+1):
            tick=time.perf_counter()
            model.train()
            order=rng.permutation(len(tx))
            for offset in range(0,len(tx),args.batch_size):
                ids=order[offset:offset+args.batch_size]
                optimizer.zero_grad(set_to_none=True)
                p=model(tx[ids])
                loss=(p-target[ids]).square().mean()+args.lambda_residual*p.square().mean()
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite residual loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                optimizer.step()
            model.eval()
            with torch.no_grad():
                p=model(tx).cpu().numpy().astype(np.float64)
                q=model(tv).cpu().numpy().astype(np.float64)
            score=mse(q,vy)
            if score<best:
                best,best_epoch,best_state=score,epoch,copy.deepcopy(model.state_dict())
            train_mse,amplitude=mse(p,y),float(np.mean(p*p))
            seconds=time.perf_counter()-tick
            history.append(dict(epoch=epoch,train_residual_mse=train_mse,val_residual_mse=score,
                residual_amplitude=amplitude,train_objective=train_mse+args.lambda_residual*amplitude,
                best_epoch=best_epoch,epoch_seconds=seconds))
            log.write(f"epoch={epoch} train={train_mse:.9f} val={score:.9f} best={best:.9f}@{best_epoch} seconds={seconds:.4f}\n")
            pd.DataFrame(history).to_csv(root/"training_history.csv",index=False)
            scheduler.step()
            if epoch>=20 and epoch-best_epoch>=args.patience:
                break
    torch.save(dict(input_dim=x.shape[1],n_genes=y.shape[1],input_mean=mean.tolist(),input_scale=scale.tolist(),
                    state_dict={k:v.cpu() for k,v in best_state.items()}),root/"checkpoint.pt")
    return dict(method="mlp",checkpoint="checkpoint.pt",best_val_residual_mse=best,best_epoch=best_epoch,
        epochs_run=epoch,input_dim=x.shape[1],elapsed_seconds=time.perf_counter()-started,
        trainable_parameters=sum(p.numel() for p in model.parameters()),
        selection="validation all-gene residual MSE; zero checkpoint included")
