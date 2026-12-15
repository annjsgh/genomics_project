"""Recheck all search artifacts, normalization, selected predictions and read-only inputs."""
import sys
sys.dont_write_bytecode=True
import numpy as np
import pandas as pd
import torch

from shared import (HERE, assert_locked, digest, existing, fit_scaling, inputs, model_for,
                    predict, read_json, training_data, verify_sources, dump)
from run_all import select


def verify():
    torch.set_num_threads(4)
    assert_locked()
    record=read_json(HERE/"experiment.json")
    trials=pd.read_csv(HERE/"validation_trials.csv")
    chosen=pd.read_csv(HERE/"selected_configs.csv")
    expected=select(trials)
    columns=["model","seed","config_id","selection"]
    pd.testing.assert_frame_equal(chosen[columns],expected[columns],check_dtype=False)
    assert len(trials)==540 and not trials.duplicated(["seed","family","config_id"]).any()
    for _,trial in trials.iterrows():
        root=HERE/trial.checkpoint_root
        info=read_json(root/"run_info.json")
        assert info["frozen_gears"] and not info["external_embeddings"] and not info["test_labels_accessed_during_fit"]
        assert digest(root/"checkpoint.pt")==info["checkpoint_sha256"]
        history=pd.read_csv(root/"training_history.csv")
        np.testing.assert_allclose(history.val_residual_mse.min(),trial.val_mse,rtol=1e-6,atol=1e-10)
        np.testing.assert_allclose(history.train_objective,
            history.train_residual_mse+trial.lambda_residual*history.residual_amplitude,atol=1e-12)
    verified=0
    for seed in record["config"]["seeds"]:
        train,_,manifest=training_data(seed)
        expected_scaling=fit_scaling(train)
        test=existing.load_npz(HERE.parent/f"additive_residual/cache/seed{seed}/test.npz")
        assert "truth_mean" not in test and "residual" not in test
        outputs={}
        for _,choice in chosen.loc[chosen.seed.eq(seed)].iterrows():
            root=HERE/choice.checkpoint_root
            cp=torch.load(root/"checkpoint.pt",weights_only=True,map_location="cpu")
            assert cp["scaling"]==expected_scaling
            if choice.checkpoint_root not in outputs:
                p=predict(root,test,"cpu")
                swapped=dict(test,pair_embeddings=test["pair_embeddings"][:,::-1].copy())
                q=predict(root,swapped,"cpu")
                np.testing.assert_allclose(p,q,rtol=2e-5,atol=2e-6)
                if choice.best_epoch==0:
                    np.testing.assert_array_equal(p,np.zeros_like(p))
                # eta=0 must imply zero output even with trained decoder parameters.
                altered=dict(cp["config"],eta=0.)
                model=model_for(altered,cp["n_genes"])
                model.load_state_dict(cp["state_dict"])
                model.eval()
                with torch.no_grad():
                    z=model(*inputs(test,cp["scaling"],"cpu"))
                torch.testing.assert_close(z,torch.zeros_like(z),rtol=0,atol=0)
                outputs[choice.checkpoint_root]=p
            output=HERE/"results"/choice.model/f"seed{seed}"
            with np.load(output/"condition_means.npz",allow_pickle=False) as saved:
                np.testing.assert_array_equal(saved["conditions"],test["conditions"])
                np.testing.assert_array_equal(saved["base_prediction"],test["base_prediction"])
                np.testing.assert_array_equal(saved["pred_mean"],saved["base_prediction"]+saved["predicted_residual"])
                np.testing.assert_allclose(saved["predicted_residual"],outputs[choice.checkpoint_root],rtol=2e-5,atol=2e-6)
            verified+=1
        print(f"PASS seed{seed}: train-only scaling, latent zero-change property, exchange symmetry, saved predictions",flush=True)
    each=pd.read_csv(HERE/"report_results/comparison_each_seed.csv")
    for _,frame in each.groupby(["scope","seed"]):
        assert frame.n_conditions.nunique()==1
    old=pd.read_csv(HERE.parent/"additive_residual/report_results/comparison_each_seed.csv")
    for name in ["additive_gears","residual_mlp"]:
        current=each.loc[each.model.eq(name)].merge(old.loc[old.model.eq(name)],
            on=["scope","seed","model"],suffixes=("","_old"),validate="one_to_one")
        for metric in ["mse","mse_top20_de_non_dropout","pearson_delta","r2_delta",
                       "pearson_delta_top20_de_non_dropout","r2_delta_top20_de_non_dropout"]:
            np.testing.assert_allclose(current[metric],current[metric+"_old"],rtol=1e-12,atol=1e-12)
    verify_sources(record["input_hashes"])
    dump(HERE/"report_results/verification.json",dict(n_trial_checkpoints_verified=len(trials),
        n_selected_predictions_verified=verified,selection_reproduced_using_validation_only=True,
        baseline_and_old_mlp_metrics_unchanged=True,train_only_scaling_verified=True,
        zero_latent_change_gives_zero_residual=True,original_inputs_unchanged=True,
        exchange_symmetry_and_saved_predictions_verified=True))
    print("PASS: all experiment artifacts and original sources verified",flush=True)


if __name__=="__main__":
    verify()
