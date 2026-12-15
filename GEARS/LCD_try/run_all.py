"""Precommit search, fit train/val only, lock choices, then evaluate and plot."""
import sys
sys.dont_write_bytecode = True
import argparse

import pandas as pd
import torch

from shared import (HERE, assert_locked, digest, dump, read_json, source_snapshot,
                    training_data, val_de_indices, verify_sources)
from train import configurations, fit


def select(trials):
    selected=[]
    tie=["latent_dim","steps","eta","lambda_residual","lr"]
    for (seed,family),frame in trials.groupby(["seed","family"]):
        for criterion,model in [("val_top20_de_mse",family),
                                ("val_mse","mlp_state_allgene" if family=="mlp_state" else "iterative_allgene")]:
            row=frame.sort_values([criterion]+tie,kind="stable").iloc[0].to_dict()
            selected.append(dict(row,model=model,selection=criterion))
        fixed=frame.loc[frame.latent_dim.eq(32)&frame.steps.eq(1 if family=="mlp_state" else 3)
                        &frame.eta.eq(.5)&frame.lambda_residual.eq(.01)&frame.lr.eq(.001)]
        if len(fixed)!=1:
            raise ValueError("Paired fixed ablation missing")
        selected.append(dict(fixed.iloc[0].to_dict(),
            model="mlp_state_fixed" if family=="mlp_state" else "iterative_fixed",selection="prespecified_fixed"))
    return pd.DataFrame(selected)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--device",default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs",type=int,default=160)
    parser.add_argument("--patience",type=int,default=20)
    parser.add_argument("--batch-size",type=int,default=32)
    parser.add_argument("--train-seed",type=int,default=0)
    args=parser.parse_args()
    if min(args.epochs,args.patience,args.batch_size)<=0:
        raise ValueError("Training arguments must be positive")
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    configs=configurations()
    seeds=[1,2,3,4,5]
    config=dict(seeds=seeds,training=vars(args).copy(),search=configs)
    config["training"].pop("resume")
    record_path=HERE/"experiment.json"
    if record_path.exists():
        if not args.resume:
            raise FileExistsError("Existing experiment; use --resume")
        record=read_json(record_path)
        if record["config"]!=config:
            raise ValueError("Resume requires identical grid and training configuration")
        verify_sources(record["input_hashes"])
    else:
        record=dict(config=config,input_hashes=source_snapshot(seeds),selection_locked=False,
            pca=False,external_embeddings=False,baseline="existing Additive+GEARS observed singles with GEARS fallback",
            checkpoint_selection="minimum validation unregularized all-gene residual MSE; zero checkpoint included",
            hyperparameter_selection="within-split validation Top20 DE MSE; all-gene alternative separately reported")
        dump(record_path,record)
        pd.DataFrame(configs).to_csv(HERE/"search_grid.csv",index=False)
    rows=[]
    for seed in seeds:
        train,val,manifest=training_data(seed)
        de=val_de_indices(val["conditions"])
        for candidate in configs:
            row=fit(seed,candidate,train,val,manifest,de,args)
            rows.append(row)
            pd.DataFrame(rows).to_csv(HERE/"validation_trials.csv",index=False)
            print(f"FIT {len(rows)}/{len(configs)*len(seeds)} seed{seed} {candidate['family']} "
                  f"{candidate['config_id']} val={row['val_mse']:.7f} val_DE={row['val_top20_de_mse']:.6f}",flush=True)
    chosen=select(pd.DataFrame(rows))
    chosen.to_csv(HERE/"selected_configs.csv",index=False)
    hashes={}
    for relative in chosen.checkpoint_root.unique():
        root=HERE/relative
        info=read_json(root/"run_info.json")
        if info["test_labels_accessed_during_fit"] or digest(root/"checkpoint.pt")!=info["checkpoint_sha256"]:
            raise ValueError("Fit audit failed")
        hashes[str((root/"checkpoint.pt").relative_to(HERE))]=info["checkpoint_sha256"]
    verify_sources(record["input_hashes"])
    record.update(selection_locked=True,n_trials=len(rows),selected_checkpoints=hashes,
        selected_configs_sha256=digest(HERE/"selected_configs.csv"),
        validation_trials_sha256=digest(HERE/"validation_trials.csv"))
    dump(record_path,record)
    assert_locked()
    print(f"LOCKED {len(chosen)} model selections after {len(rows)} train/val fits",flush=True)
    from evaluate_latent import evaluate
    evaluate(args.device)
    from report import report
    report()
    verify_sources(record["input_hashes"])
    dump(HERE/"report_results/protocol_audit.json",dict(n_trials=len(rows),n_selected=len(chosen),
        selection_locked_before_test=True,test_targets_used_for_selection=False,frozen_gears=True,
        original_sources_unchanged=True,external_embeddings=False,baseline_retrained=False,
        state_uses_cached_additive_prediction_and_training_control_only=True))
    print("DONE:",HERE/"report_results",flush=True)


if __name__=="__main__":
    main()
