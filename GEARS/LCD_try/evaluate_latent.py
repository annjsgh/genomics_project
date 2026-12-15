"""Evaluate selected latent models only after global validation decisions are locked."""
import sys
sys.dont_write_bytecode = True
import numpy as np
import pandas as pd

from shared import HERE, LEGACY, assert_locked, dump, existing_eval, predict, read_json


def evaluate(device="cpu"):
    assert_locked()
    selected=pd.read_csv(HERE/"selected_configs.csv")
    nd=existing_eval.metric_metadata()
    records=[]
    for seed in read_json(HERE/"experiment.json")["config"]["seeds"]:
        data,truth,categories=existing_eval.test_data(seed)
        computed={}
        for _,choice in selected.loc[selected.seed.eq(seed)].iterrows():
            if choice.checkpoint_root not in computed:
                residual=predict(HERE/choice.checkpoint_root,data,device)
                if residual.shape!=truth.shape:
                    raise ValueError("Residual expression shape mismatch")
                computed[choice.checkpoint_root]=residual
            residual=computed[choice.checkpoint_root]
            prediction=data["base_prediction"]+residual
            rows=[dict(model=choice.model,seed=seed,condition=p,category=categories[p],
                **existing_eval.score(prediction[i],truth[i],data["metric_control_mean"],nd[p]))
                for i,p in enumerate(data["conditions"])]
            records.extend(rows)
            output=HERE/"results"/choice.model/f"seed{seed}"
            output.mkdir(parents=True,exist_ok=True)
            pd.DataFrame(rows).to_csv(output/"per_condition_metrics.csv",index=False)
            pd.DataFrame(rows).groupby("category")[existing_eval.SCORES].mean().join(
                pd.DataFrame(rows).groupby("category").size().rename("n_conditions")).to_csv(output/"subgroup_metrics.csv")
            np.savez_compressed(output/"condition_means.npz",conditions=data["conditions"],
                gene_names=data["gene_names"],pred_mean=prediction,truth_mean=truth,
                base_prediction=data["base_prediction"],predicted_residual=residual,
                control_mean=data["metric_control_mean"])
            dump(output/"run_info.json",dict(selection=choice.to_dict(),status="complete",
                checkpoint_root=choice.checkpoint_root,selection_locked_before_test=True,
                test_labels_accessed_during_fit=False,test_metrics=pd.DataFrame(rows)[existing_eval.SCORES].mean().to_dict()))
            (output/"LOG.md").write_text(f"# {choice.model}, seed {seed}\n\n"
                f"Selected checkpoint: {choice.checkpoint_root}.\n\n"
                f"Test pairs: {len(rows)}; Top20 DE MSE: {pd.DataFrame(rows).mse_top20_de_non_dropout.mean():.8f}.\n",
                encoding="utf-8")
        print(f"TEST seed{seed}: {len(computed)} distinct selected models, {len(truth)} pairs",flush=True)
    # Import the previous baseline/MLP metrics only after selection is locked.
    previous=pd.read_csv(LEGACY/"report_results/per_condition_metrics.csv")
    reused=previous.loc[previous.model.isin(["additive_gears","residual_mlp"])]
    records.extend(reused.to_dict("records"))
    output=HERE/"report_results"
    output.mkdir(exist_ok=True)
    pd.DataFrame(records)[["model","seed","condition","category"]+existing_eval.SCORES].to_csv(
        output/"per_condition_metrics.csv",index=False)
    selected.to_csv(output/"selection_summary.csv",index=False)
