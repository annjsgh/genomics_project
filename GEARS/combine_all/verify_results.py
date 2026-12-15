"""Reproduce frozen features, predictions, validation choices and matched reports."""
import sys
sys.dont_write_bytecode = True
import argparse
import pickle

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from experiment_data import HERE, LCD, SEEDS, METHODS, FUSIONS, frozen, classical, lcd
from experiment_data import assert_locked, external_features, extract
from learn import predict


def verify(run):
    torch.set_num_threads(4)
    assert_locked(run)
    record = lcd.read_json(run/"experiment.json")
    config = record["config"]
    count = 0
    reused = 0
    for seed in SEEDS:
        train,val,manifest = lcd.training_data(seed)
        bundle = frozen.encoder_for(seed)
        views = external_features(seed,config["genept_dim"],config["depmap_dim"])
        matrices = {}
        for name,data in [("train",train),("val",val)]:
            matrices[name] = extract(data,bundle,views)
            with np.load(run/f"features/seed{seed}/{name}.npz",allow_pickle=False) as saved:
                np.testing.assert_array_equal(saved["conditions"],data["conditions"])
                for fusion in ["state_only",*FUSIONS]:
                    np.testing.assert_array_equal(saved[fusion],matrices[name][fusion])
        test = lcd.existing.load_npz(lcd.LEGACY/f"cache/seed{seed}/test.npz")
        assert "truth_mean" not in test and "residual" not in test
        tx = extract(test,bundle,views)
        swapped = dict(test,pair_embeddings=test["pair_embeddings"][:,::-1].copy(),
            conditions=np.array(["+".join(p.split("+")[::-1]) for p in test["conditions"]]))
        reverse = extract(swapped,bundle,views)
        for fusion in tx:
            np.testing.assert_array_equal(tx[fusion],reverse[fusion])
        for fusion in ["state_only",*FUSIONS]:
            for method in METHODS:
                model = f"{method}__{fusion}"
                root = run/f"results/{model}/seed{seed}"
                info = lcd.read_json(root/"run_info.json")
                assert info["fit_file_hashes"]==manifest["fit_file_hashes"]
                assert info["source_encoder_sha256"]==bundle["checkpoint_sha256"]
                assert info["frozen_gears"] and info["frozen_encoder"] and info["frozen_interaction_projection"]
                assert not info["test_labels_accessed_during_fit"]
                history = pd.read_csv(root/"training_history.csv")
                np.testing.assert_allclose(history.val_residual_mse.min(),info["best_val_residual_mse"],atol=1e-12)
                x = matrices["train"][fusion]
                if method=="kernel_ridge":
                    assert len(history)==13
                    with (root/"checkpoint.pkl").open("rb") as stream:
                        cp = pickle.load(stream)
                    if cp["estimator"] is not None:
                        np.testing.assert_allclose(cp["estimator"][0].mean_,x.mean(axis=0),atol=1e-12)
                        np.testing.assert_allclose(cp["estimator"][0].var_,x.var(axis=0),atol=1e-12)
                    if fusion=="state_only":
                        old_root = LCD/f"RBF_and_ridge/results/kernel_ridge_state/seed{seed}"
                        assert lcd.digest(root/"checkpoint.pkl")==lcd.digest(old_root/"checkpoint.pkl")
                        reused += 1
                else:
                    cp = torch.load(root/"checkpoint.pt",map_location="cpu",weights_only=True)
                    scale = x.std(axis=0)
                    scale[scale<1e-8] = 1
                    np.testing.assert_array_equal(cp["input_mean"],x.mean(axis=0))
                    np.testing.assert_array_equal(cp["input_scale"],scale)
                    assert history.iloc[0].epoch==0
                    assert int(history.loc[history.val_residual_mse.idxmin(),"epoch"])==info["best_epoch"]
                with threadpool_limits(limits=4):
                    residual = predict(root,tx[fusion])
                    val_prediction = predict(root,matrices["val"][fusion])
                np.testing.assert_allclose(np.mean((val_prediction-val["residual"])**2),
                    info["best_val_residual_mse"],rtol=1e-6,atol=1e-10)
                with np.load(root/"condition_means.npz",allow_pickle=False) as saved:
                    np.testing.assert_array_equal(saved["conditions"],test["conditions"])
                    np.testing.assert_array_equal(saved["base_prediction"],test["base_prediction"])
                    np.testing.assert_array_equal(saved["predicted_residual"],residual)
                    np.testing.assert_array_equal(saved["pred_mean"],test["base_prediction"]+residual)
                if method=="kernel_ridge" and fusion=="state_only":
                    with np.load(old_root/"condition_means.npz",allow_pickle=False) as saved:
                        np.testing.assert_array_equal(saved["predicted_residual"],residual)
                count += 1
        print(f"PASS seed{seed}: frozen features, train-only scaling, validation selection and eight restored predictions",flush=True)
    out = run/"report_results"
    each = pd.read_csv(out/"comparison_each_seed.csv")
    summary = pd.read_csv(out/"comparison_summary.csv")
    assert each.complete.all() and summary.n_seeds.eq(5).all()
    assert len(each)==450 and len(summary)==90
    assert each.groupby(["scope","seed"]).n_conditions.nunique().eq(1).all()
    focus = each.loc[each.scope.eq("combo_seen2")]
    assert focus.groupby("seed").n_conditions.first().tolist()==[19,16,19,18,18]
    previous = pd.read_csv(LCD/"RBF_and_ridge/report_results/comparison_each_seed.csv")
    matched = each.loc[each.model.eq("kernel_ridge__state_only")].merge(
        previous.loc[previous.model.eq("kernel_ridge_state")],on=["seed","scope"],validate="one_to_one",suffixes=("","_old"))
    for metric in lcd.existing_eval.SCORES:
        np.testing.assert_allclose(matched[metric],matched[metric+"_old"],atol=1e-12,rtol=1e-12)
    lcd.verify_sources(record["source_hashes"])
    lcd.dump(out/"verification.json",dict(n_readouts_verified=count,newly_fitted_readouts=count-reused,
        reused_rbf_state_checkpoints=reused,unchanged_five_original_splits=True,
        frozen_gears_encoder_and_projection=True,k562_excluded=True,external_pca_fitted_on_training_genes_only=True,
        all_model_selection_uses_validation_mse=True,all_readouts_locked_before_test=True,
        feature_extraction_independent_of_truth_and_gene_order=True,restored_predictions_match_saved_results=True,
        source_data_checkpoints_and_old_results_unchanged=True,matched_rbf_state_metrics_unchanged=True,
        focus_seen2_counts=[19,16,19,18,18]))
    print("PASS: all 40 readouts and original source hashes",flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name",default="pca_g32_d32")
    args = parser.parse_args()
    if args.run_name in [".",".."] or "/" in args.run_name or "\\" in args.run_name:
        raise ValueError("Run name must be a single directory name")
    verify(HERE/"experiments"/args.run_name)
