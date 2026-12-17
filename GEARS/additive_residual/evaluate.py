"""Final test evaluation, called only after every requested fit is locked."""
import argparse
import json
import pickle
import sys

import h5py
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import r2_score

from common import BASE, DATA, HERE, HYBRID, METHODS, column, digest, dump, load_npz
from models import neural_residual, pair_features

sys.path.append(str(BASE))
from GEARS.interim_try.report_results.build_results import correlation

SCORES = ["mse", "mse_top20_de_non_dropout", "pearson_delta", "r2_delta",
          "pearson_delta_top20_de_non_dropout", "r2_delta_top20_de_non_dropout"]


def metric_metadata():
    with h5py.File(DATA / "perturb_processed.h5ad", "r") as f:
        conditions = column(f, "obs", "condition")
        full = dict(zip(conditions, column(f, "obs", "condition_name")))
        ids = column(f, "var", "gene_id")
        index = {g: i for i, g in enumerate(ids)}
        nd = {p: np.array([index[g] for g in f[f"uns/top_non_dropout_de_20/{name}"].asstr()[:]])
              for p, name in full.items() if p != "ctrl"}
        return nd


def score(pred, truth, control, nd):
    dp, dt = pred - control, truth - control
    return dict(mse=float(np.mean((pred - truth) ** 2)),
        mse_top20_de_non_dropout=float(np.mean((pred[nd] - truth[nd]) ** 2)),
        pearson_delta=correlation(dp, dt), r2_delta=float(r2_score(dt, dp)),
        pearson_delta_top20_de_non_dropout=correlation(dp[nd], dt[nd]),
        r2_delta_top20_de_non_dropout=float(r2_score(dt[nd], dp[nd])))


def assert_all_fitted(seeds, methods):
    for seed in seeds:
        manifest = json.loads((HERE / "cache" / f"seed{seed}/manifest.json").read_text(encoding="utf-8"))
        for method in methods:
            root = HERE / "results" / method / f"seed{seed}"
            path = root / "run_info.json"
            if not path.exists():
                raise ValueError(f"Test evaluation blocked: fit missing for {method}/seed{seed}")
            info = json.loads(path.read_text(encoding="utf-8"))
            if info["status"] not in ["trained", "complete"] or info["fit_file_hashes"] != manifest["fit_file_hashes"]:
                raise ValueError("Fit is incomplete or uses a stale cache")
            if info["test_labels_accessed_during_fit"]:
                raise ValueError("Fitting used test labels")
            if digest(root / info["checkpoint"]) != info["checkpoint_sha256"]:
                raise ValueError("Selected residual checkpoint changed before testing")


def predicted_residual(root, tokens, device):
    info = json.loads((root / "run_info.json").read_text(encoding="utf-8"))
    if info["checkpoint"].endswith(".pt"):
        checkpoint = torch.load(root / info["checkpoint"], map_location="cpu", weights_only=True)
        result = neural_residual(checkpoint, tokens, device)
    else:
        with (root / info["checkpoint"]).open("rb") as f:
            checkpoint = pickle.load(f)
        if checkpoint["estimator"] is not None:
            result = checkpoint["estimator"].predict(pair_features(tokens))
        elif checkpoint["constant"] is not None:
            result = np.broadcast_to(checkpoint["constant"], (len(tokens), checkpoint["n_genes"])).copy()
        else:
            result = np.zeros((len(tokens), checkpoint["n_genes"]))
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite residual prediction")
    return np.asarray(result, dtype=np.float64)


def test_data(seed):
    cache = HERE / "cache" / f"seed{seed}"
    manifest = json.loads((cache / "manifest.json").read_text(encoding="utf-8"))
    if digest(cache / "test.npz") != manifest["test_features_sha256"]:
        raise ValueError("Test features changed after preparation")
    source = BASE / manifest["test_baseline_source"]
    if digest(source) != manifest["test_baseline_sha256"]:
        raise ValueError("Existing Additive+GEARS baseline cache changed")
    features = load_npz(cache / "test.npz")
    with np.load(source) as z:
        index = {p: i for i, p in enumerate(z["conditions"])}
        order = [index[p] for p in features["conditions"]]
        np.testing.assert_array_equal(z["pred_mean"][order], features["base_prediction"])
        truth = z["truth_mean"][order].astype(np.float64)
    table = pd.read_csv(HYBRID / "results" / f"additive_gears_seed{seed}/per_condition_metrics.csv")
    category = table.set_index("condition").category.to_dict()
    return features, truth, category


def evaluate(seeds, methods, device):
    # Global barrier: do not open any test expression before all selected fits exist.
    assert_all_fitted(seeds, methods)
    nd = metric_metadata()
    for seed in seeds:
        features, truth, category = test_data(seed)
        true_residual = truth - features["base_prediction"]
        for method in methods:
            root = HERE / "results" / method / f"seed{seed}"
            residual = predicted_residual(root, features["pair_embeddings"], device)
            if residual.shape != truth.shape:
                raise ValueError("Residual/expression dimensions differ")
            prediction = features["base_prediction"] + residual
            records = []
            for i, p in enumerate(features["conditions"]):
                records.append(dict(model="residual_" + method, seed=seed, condition=p, category=category[p],
                    **score(prediction[i], truth[i], features["metric_control_mean"], nd[p]),
                    residual_mse=float(np.mean((residual[i] - true_residual[i]) ** 2)),
                    residual_pearson=correlation(residual[i], true_residual[i]),
                    residual_r2=float(r2_score(true_residual[i], residual[i]))))
            metrics = pd.DataFrame(records)
            np.testing.assert_allclose(metrics.mse, metrics.residual_mse, atol=1e-12, rtol=1e-12)
            metrics.to_csv(root / "per_condition_metrics.csv", index=False)
            metrics.groupby("category")[SCORES + ["residual_mse", "residual_pearson", "residual_r2"]].mean().join(
                metrics.groupby("category").size().rename("n_conditions")).to_csv(root / "subgroup_metrics.csv")
            np.savez_compressed(root / "condition_means.npz", conditions=features["conditions"],
                gene_names=features["gene_names"], pred_mean=prediction, truth_mean=truth,
                base_prediction=features["base_prediction"], predicted_residual=residual,
                true_residual=true_residual, control_mean=features["metric_control_mean"])
            info = json.loads((root / "run_info.json").read_text(encoding="utf-8"))
            info.update(status="complete", n_test_pairs=len(metrics), selection_locked_before_test=True,
                        test_labels_accessed_during_evaluation=True, test_metrics=metrics[SCORES].mean().to_dict())
            dump(root / "run_info.json", info)
            with (root / "LOG.md").open("a", encoding="utf-8") as f:
                f.write(f"\n- Final test pairs: {len(metrics)}; Top-20 DE MSE: {metrics[SCORES[1]].mean():.8f}.\n")
            print(f"TEST seed={seed} method={method} DE_MSE={metrics[SCORES[1]].mean():.6f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(1, 6)))
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    evaluate(args.seeds, args.methods, args.device)
