"""Frozen state feature comparison with original classical grids and unchanged splits."""
import sys
sys.dont_write_bytecode = True
import argparse

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from features import (HERE, SEEDS, METHODS, VIEWS, ALPHAS, GAMMA_FACTORS, assert_locked,
                      encoder_for, extract, lcd, snapshot)
from readouts import fit, predict


def evaluate():
    assert_locked()
    records=[]
    for seed in SEEDS:
        bundle=encoder_for(seed)
        data,truth,category=lcd.existing_eval.test_data(seed)
        features=extract(data,bundle)
        out=HERE/"features"/f"seed{seed}"
        np.savez_compressed(out/"test.npz",conditions=data["conditions"],**features)
        nd=lcd.existing_eval.metric_metadata() if seed==SEEDS[0] else nd
        for method in METHODS:
            for view in VIEWS:
                model=f"{method}_{view}"
                root=HERE/"results"/model/f"seed{seed}"
                with threadpool_limits(limits=4):
                    residual=predict(root,features[view])
                prediction=data["base_prediction"]+residual
                rows=[dict(model=model,seed=seed,condition=p,category=category[p],
                    **lcd.existing_eval.score(prediction[i],truth[i],data["metric_control_mean"],nd[p]))
                    for i,p in enumerate(data["conditions"])]
                records.extend(rows)
                scores=pd.DataFrame(rows)
                scores.to_csv(root/"per_condition_metrics.csv",index=False)
                scores.groupby("category")[lcd.existing_eval.SCORES].mean().join(
                    scores.groupby("category").size().rename("n_conditions")).to_csv(root/"subgroup_metrics.csv")
                np.savez_compressed(root/"condition_means.npz",conditions=data["conditions"],
                    gene_names=data["gene_names"],base_prediction=data["base_prediction"],
                    pred_mean=prediction,predicted_residual=residual,truth_mean=truth,
                    control_mean=data["metric_control_mean"])
                lcd.dump(root/"evaluation.json",dict(status="complete",n_test_pairs=len(scores),
                    selection_locked_before_test=True,test_metrics=scores[lcd.existing_eval.SCORES].mean().to_dict()))
        print(f"TEST seed{seed}: four frozen-feature readouts; {len(truth)} test doubles",flush=True)
    # Previously computed references are read only after all current decisions are locked.
    old=pd.read_csv(lcd.LEGACY/"report_results/per_condition_metrics.csv")
    keep=["additive_gears","residual_mlp","residual_ridge","residual_kernel_ridge"]
    records.extend(old.loc[old.model.isin(keep)].to_dict("records"))
    parent=pd.read_csv(HERE.parent/"report_results/per_condition_metrics.csv")
    records.extend(parent.loc[parent.model.isin(["mlp_state","iterative_residual"])].to_dict("records"))
    output=HERE/"report_results"
    output.mkdir(exist_ok=True)
    pd.DataFrame(records)[["model","seed","condition","category"]+lcd.existing_eval.SCORES].to_csv(
        output/"per_condition_metrics.csv",index=False)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(4)
    config=dict(seeds=SEEDS,methods=METHODS,views=VIEWS,alpha_grids=ALPHAS,
        rbf_gamma_factors=GAMMA_FACTORS,reference_encoder="existing LCD mlp_state main selection per split",
        features="state=[z0,p_AB]; pair=[p_AB]; both frozen encoder and interaction projection",
        head_selection="validation all-gene residual MSE; identical original Ridge/RBF grids; zero allowed",
        target="unchanged cached truth_mean minus Additive+GEARS base_prediction",
        no_pca=True,encoder_retrained=False,external_embeddings=False)
    path=HERE/"experiment.json"
    if path.exists():
        if not args.resume:
            raise FileExistsError("Experiment exists; use --resume")
        record=lcd.read_json(path)
        if record["config"]!=config:
            raise ValueError("Resume requires identical configuration")
        lcd.verify_sources(record["source_hashes"])
    else:
        record=dict(config=config,selection_locked=False,source_hashes=snapshot())
        lcd.dump(path,record)
    selected=[]
    locked={}
    for seed in SEEDS:
        train,val,manifest=lcd.training_data(seed)
        bundle=encoder_for(seed)
        de=lcd.val_de_indices(val["conditions"])
        tx,vx=extract(train,bundle),extract(val,bundle)
        feature_dir=HERE/"features"/f"seed{seed}"
        feature_dir.mkdir(parents=True,exist_ok=True)
        for part,data,features in [("train",train,tx),("val",val,vx)]:
            feature_path=feature_dir/f"{part}.npz"
            np.savez_compressed(feature_path,conditions=data["conditions"],**features)
            locked[str(feature_path.relative_to(HERE))]=lcd.digest(feature_path)
        lcd.dump(feature_dir/"source.json",{k:v for k,v in bundle.items() if k!="model"})
        locked[str((feature_dir/"source.json").relative_to(HERE))]=lcd.digest(feature_dir/"source.json")
        for method in METHODS:
            for view in VIEWS:
                model=f"{method}_{view}"
                root=HERE/"results"/model/f"seed{seed}"
                with threadpool_limits(limits=4):
                    info=fit(root,method,tx[view],train["residual"],vx[view],val["residual"],de)
                info.update(seed=seed,model=model,view=view,source_encoder=bundle["checkpoint"],
                    source_encoder_sha256=bundle["checkpoint_sha256"],latent_dim=bundle["config"]["latent_dim"],
                    fit_file_hashes=manifest["fit_file_hashes"],n_train_pairs=len(train["conditions"]),
                    n_val_pairs=len(val["conditions"]))
                lcd.dump(root/"run_info.json",info)
                selected.append(dict(model=model,seed=seed,view=view,method=method,
                    latent_dim=info["latent_dim"],input_dim=info["input_dim"],
                    best_candidate=info["best_candidate"],val_mse=info["best_val_residual_mse"],
                    source_encoder=info["source_encoder"],elapsed_seconds=info["elapsed_seconds"]))
                for name in ["checkpoint.pkl","run_info.json","training_history.csv"]:
                    locked[str((root/name).relative_to(HERE))]=lcd.digest(root/name)
                print(f"FIT {model}/seed{seed}: {info['best_candidate']}; val={info['best_val_residual_mse']:.8f}",flush=True)
    output=HERE/"report_results"
    output.mkdir(exist_ok=True)
    pd.DataFrame(selected).to_csv(output/"selection_summary.csv",index=False)
    locked[str((output/"selection_summary.csv").relative_to(HERE))]=lcd.digest(output/"selection_summary.csv")
    lcd.verify_sources(record["source_hashes"])
    record.update(selection_locked=True,n_readouts=len(selected),locked_artifacts=locked)
    lcd.dump(path,record)
    evaluate()
    from results import report
    report()
    lcd.verify_sources(record["source_hashes"])
    lcd.dump(output/"protocol_audit.json",dict(n_readouts=20,n_candidates_including_zero=210,
        same_five_original_splits=True,frozen_gears=True,frozen_encoder_and_interaction_projection=True,
        unchanged_original_classical_parameter_grids=True,selection_uses_validation_all_gene_mse=True,
        seen2_test_not_used_for_selection=True,all_readouts_locked_before_test=True,
        original_data_checkpoints_and_results_unchanged=True))
    print("DONE:",output,flush=True)


if __name__=="__main__":
    main()
