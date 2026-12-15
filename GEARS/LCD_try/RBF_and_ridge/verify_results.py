"""Audit frozen inputs, chosen classical readouts and identical evaluation scopes."""
import sys
sys.dont_write_bytecode=True
import pickle

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from features import HERE, LCD, SEEDS, METHODS, VIEWS, assert_locked, encoder_for, extract, lcd
from readouts import predict


def verify():
    torch.set_num_threads(4)
    assert_locked()
    verified=0
    candidates=0
    for seed in SEEDS:
        train,val,manifest=lcd.training_data(seed)
        bundle=encoder_for(seed)
        feature_dir=HERE/"features"/f"seed{seed}"
        source=lcd.read_json(feature_dir/"source.json")
        if source["checkpoint_sha256"]!=bundle["checkpoint_sha256"]:
            raise ValueError("Frozen feature source changed")
        for name,data in [("train",train),("val",val)]:
            expected=extract(data,bundle)
            with np.load(feature_dir/f"{name}.npz",allow_pickle=False) as saved:
                np.testing.assert_array_equal(saved["conditions"],data["conditions"])
                for view in VIEWS:
                    np.testing.assert_array_equal(saved[view],expected[view])
        test=lcd.existing.load_npz(lcd.LEGACY/f"cache/seed{seed}/test.npz")
        assert "truth_mean" not in test and "residual" not in test
        tx=extract(test,bundle)
        swapped=extract(dict(test,pair_embeddings=test["pair_embeddings"][:,::-1].copy()),bundle)
        for view in VIEWS:
            np.testing.assert_array_equal(tx[view],swapped[view])
        for method in METHODS:
            for view in VIEWS:
                model=f"{method}_{view}"
                root=HERE/"results"/model/f"seed{seed}"
                info=lcd.read_json(root/"run_info.json")
                assert info["fit_file_hashes"]==manifest["fit_file_hashes"]
                assert info["frozen_gears"] and info["frozen_encoder"] and info["frozen_interaction_projection"]
                assert not info["test_labels_accessed_during_fit"]
                history=pd.read_csv(root/"training_history.csv")
                assert len(history)==(8 if method=="ridge" else 13)
                candidates+=len(history)
                np.testing.assert_allclose(history.val_residual_mse.min(),info["best_val_residual_mse"],atol=1e-12)
                with (root/"checkpoint.pkl").open("rb") as f:
                    checkpoint=pickle.load(f)
                if checkpoint["estimator"] is not None:
                    features=extract(train,bundle)[view]
                    np.testing.assert_allclose(checkpoint["estimator"][0].mean_,features.mean(axis=0),atol=1e-12)
                with threadpool_limits(limits=4):
                    residual=predict(root,tx[view])
                with np.load(root/"condition_means.npz",allow_pickle=False) as saved:
                    np.testing.assert_array_equal(saved["conditions"],test["conditions"])
                    np.testing.assert_array_equal(saved["base_prediction"],test["base_prediction"])
                    np.testing.assert_array_equal(saved["predicted_residual"],residual)
                    np.testing.assert_array_equal(saved["pred_mean"],saved["base_prediction"]+residual)
                verified+=1
        print(f"PASS seed{seed}: identical frozen features, training-only scaler, validation selection, four saved readouts",flush=True)
    out=HERE/"report_results"
    each=pd.read_csv(out/"comparison_each_seed.csv")
    summary=pd.read_csv(out/"comparison_summary.csv")
    assert each.complete.all() and summary.n_seeds.eq(5).all()
    assert len(summary)==50 and len(each)==250
    for _,frame in each.groupby(["scope","seed"]):
        assert frame.n_conditions.nunique()==1
    focus=each.loc[each.scope.eq("combo_seen2")]
    assert focus.groupby("seed").n_conditions.first().tolist()==[19,16,19,18,18]
    original=pd.read_csv(lcd.LEGACY/"report_results/comparison_each_seed.csv")
    parent=pd.read_csv(LCD/"report_results/comparison_each_seed.csv")
    for names,source in [(["additive_gears","residual_mlp","residual_ridge","residual_kernel_ridge"],original),
                         (["mlp_state","iterative_residual"],parent)]:
        combined=each.loc[each.model.isin(names)].merge(source.loc[source.model.isin(names)],
            on=["model","seed","scope"],suffixes=("","_old"),validate="one_to_one")
        assert len(combined)==len(names)*25
        for metric in lcd.existing_eval.SCORES:
            np.testing.assert_allclose(combined[metric],combined[metric+"_old"],atol=1e-12,rtol=1e-12)
    lcd.verify_sources(lcd.read_json(HERE/"experiment.json")["source_hashes"])
    lcd.dump(out/"verification.json",dict(n_readouts_verified=verified,n_candidates_including_zero=candidates,
        frozen_features_identical_to_mlp_state_inputs=True,gene_exchange_invariance_verified=True,
        readout_scaler_fitted_on_training_only=True,selection_reproduced_from_validation_mse=True,
        original_data_checkpoints_and_results_unchanged=True,all_reused_metrics_unchanged=True,
        focus_seen2_counts=[19,16,19,18,18]))
    print("PASS: all readouts, matching references, 2/2 Seen counts and original source hashes",flush=True)


if __name__=="__main__":
    verify()
