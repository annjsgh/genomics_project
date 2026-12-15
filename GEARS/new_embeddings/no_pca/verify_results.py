"""Verify native dimensions, train-only transformations and restored predictions."""
import pickle
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from run_all import HERE, fusion, external, check_sources


def main():
    experiment = HERE / "experiment"
    fusion.assert_all_fitted(experiment)
    count = 0
    torch.set_num_threads(4)
    for seed in range(1,6):
        train, val, manifest = fusion.legacy_common.training_data(seed)
        views = external(experiment, seed)
        for name, dim in [("genept",1536),("depmap",1360)]:
            view = views[name]
            assert view["embeddings"].shape == (102, dim)
            assert np.isfinite(view["embeddings"]).all()
            assert np.all(view["embeddings"][~view["available"]] == 0)
            np.testing.assert_array_equal(view["fit_genes"], view["genes"][view["train_mask"] & view["available"]])
            with (experiment / f"features/seed{seed}/{name}_preprocessor.pkl").open("rb") as f:
                saved = pickle.load(f)
            assert not any(type(step).__name__ == "PCA" for step in saved["pipeline"])
            if name == "depmap":
                assert "ACH-000551" not in view["cell_lines"]
                mask = view["train_mask"] & view["available"]
                np.testing.assert_allclose(view["embeddings"][mask].mean(axis=0), 0, atol=1e-12)
            else:
                np.testing.assert_allclose(np.linalg.norm(view["embeddings"][view["available"]],axis=1),1,atol=1e-12)
        test = fusion.legacy_common.load_npz(fusion.LEGACY / f"cache/seed{seed}/test.npz")
        for feature_set in fusion.FUSIONS:
            tokens = fusion.fused_tokens(test, views, feature_set)
            for method in fusion.METHODS:
                root = fusion.result_root(experiment,feature_set,method,seed)
                info = fusion.read_json(root / "run_info.json")
                assert not info["pca"] and not info["test_labels_accessed_during_fit"]
                assert info["selection_locked_before_test"] and info["input_dim"] == tokens.shape[2]
                with threadpool_limits(limits=2):
                    predicted = fusion.predicted_residual(root,tokens,"cpu")
                    swapped = fusion.predicted_residual(root,tokens[:,::-1].copy(),"cpu")
                np.testing.assert_allclose(predicted,swapped,rtol=2e-5,atol=2e-6)
                with np.load(root / "condition_means.npz",allow_pickle=False) as z:
                    np.testing.assert_array_equal(z["base_prediction"],test["base_prediction"])
                    np.testing.assert_array_equal(z["pred_mean"],z["base_prediction"]+z["predicted_residual"])
                    np.testing.assert_allclose(z["predicted_residual"],predicted,rtol=2e-5,atol=2e-6)
                count += 1
        print(f"PASS seed{seed}: native dimensions, training normalization, all twelve selected predictions",flush=True)
    data = pd.read_csv(experiment / "report_results/comparison_each_seed.csv")
    assert data.complete.all()
    for _, part in data.groupby(["scope","seed"]):
        assert part.n_conditions.nunique()==1
    record=fusion.read_json(experiment / "experiment.json")
    check_sources(record["input_hashes"])
    fusion.dump(experiment / "report_results/verification.json",dict(verified_models=count,pca=False,
        native_dimensions_verified=True,restored_predictions_and_exchange_symmetry_verified=True,
        preprocessing_training_only=True,original_sources_unchanged=True))


if __name__ == "__main__":
    main()
