"""Observed-single Additive with GEARS fallback only for missing training singles."""
import argparse
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import r2_score
from torch_geometric.data import Batch, Data

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE))
from additive.additive_baseline import evaluate_means, expression_mean, training_singles
from gears.model import GEARS_Model
from no_chang.no_change_baseline import save_json, summarize
from GEARS.interim_try.report_results.build_results import METRICS, correlation, load_run, metadata

DATA = BASE / "demo/data/norman"
SOURCE = BASE / "no_chang/report_results"
MODEL = "additive_gears"
PRIMARY = "mse_top20_de_non_dropout"


def data_vocabulary(genes):
    with h5py.File(DATA / "perturb_processed.h5ad", "r") as f:
        column = f["obs/condition"]
        labels = f[column.attrs["categories"]].asstr()[:][column[:]]
    conditions, counts = np.unique(labels, return_counts=True)
    targets = {g for p in conditions for g in p.split("+") if g != "ctrl"}
    with (DATA.parent / "gene2go_all.pkl").open("rb") as f:
        gene2go = pickle.load(f)
    # Same vocabulary and ordering as PertData(default_pert_graph=False).
    names = sorted((set(genes) | targets) & set(gene2go))
    return names, dict(zip(conditions, counts))


def first_position_weights(test_conditions, counts, batch_size):
    weights, offset = {}, 0
    for condition in test_conditions:
        n = int(counts[condition])
        n_first = (offset + n - 1) // batch_size - (offset - 1) // batch_size
        weights[condition] = n_first / n
        offset += n
    return weights


@torch.inference_mode()
def forward_single(model, node, control, n_graphs):
    x = torch.as_tensor(control, dtype=torch.float32).reshape(-1, 1)
    batch = Batch.from_data_list([Data(x=x, pert_idx=[node]) for _ in range(n_graphs)])
    prediction = model(batch.to(model.args["device"])).cpu().numpy().astype(np.float64)
    if prediction.shape != (n_graphs, len(control)) or not np.isfinite(prediction).all():
        raise ValueError("Invalid single-gene predictions")
    return prediction


def predict_singles(model, targets, node_map, control, batch_size):
    if not targets:
        return np.empty((0, len(control))), np.empty((0, len(control)))
    first, later = [], []
    for i, gene in enumerate(targets):
        # The unchanged GEARS coexpression graph treats batch position 0 differently.
        # All subsequent positions are equivalent in eval mode; x is the final skip.
        prediction = forward_single(model, node_map[gene], control, 2)
        first.append(prediction[0])
        later.append(prediction[1])
        if (i + 1) % 25 == 0 or i + 1 == len(targets):
            print(f"  Single genes: {i + 1}/{len(targets)}", flush=True)
    first, later = np.asarray(first), np.asarray(later)
    # Check the two-context reconstruction against a real original-size batch.
    native = forward_single(model, node_map[targets[0]], control, batch_size)
    reconstructed = first[0] / batch_size + (1 - 1 / batch_size) * later[0]
    np.testing.assert_allclose(reconstructed, native.mean(axis=0), atol=2e-5, rtol=1e-5)
    return first, later


def run_seed(seed, meta, pert_names, counts, mean_expression, device):
    start = time.perf_counter()
    genes, metric_control, non_dropout, de, truth_means = meta
    split_file = DATA / f"splits/norman_simulation_{seed}_0.75.pkl"
    with split_file.open("rb") as f:
        split = pickle.load(f)
    train, val, test = (set(split[key]) for key in ["train", "val", "test"])
    if (train & val or train & test or val & test or "ctrl" not in train
            or "ctrl" in val | test):
        raise ValueError(f"Invalid split: seed {seed}")
    original = BASE / "results/norman" / f"gears_seed{seed}"
    info = json.loads((original / "run_info.json").read_text(encoding="utf-8"))
    if info["seed"] != seed or info["split"] != "simulation" or info["default_pert_graph"]:
        raise ValueError("Checkpoint does not match the requested split/vocabulary")
    batch_size = int(info["batch_size"])
    if batch_size < 2:
        raise ValueError("Expected the original evaluation batch size >= 2")
    with (original / "checkpoint/config.pkl").open("rb") as f:
        config = pickle.load(f)
    if config["num_perts"] != len(pert_names) or config["num_genes"] != len(genes):
        raise ValueError("Checkpoint vocabulary mismatch")
    if config["no_perturb"] or config["uncertainty"]:
        raise ValueError("Expected a standard GEARS checkpoint")
    config["device"] = device
    with split_file.with_name(split_file.stem + "_subgroup.pkl").open("rb") as f:
        groups = pickle.load(f)["test_subgroup"]
    category = {p: name for name, conditions in groups.items() for p in conditions}
    with np.load(original / "condition_means.npz") as saved:
        np.testing.assert_array_equal(saved["gene_names"], genes)
        if set(saved["conditions"]) != test:
            raise ValueError("Different saved GEARS test conditions")
        conditions = saved["conditions"].astype(str)
        truth = saved["truth_mean"].astype(np.float64)
        direct_prediction = saved["pred_mean"].astype(np.float64)
    with np.load(BASE / "no_chang/results" / f"no_change_seed{seed}/condition_means.npz") as saved:
        np.testing.assert_array_equal(saved["control_mean"], metric_control)
    control = mean_expression(["ctrl"])
    np.testing.assert_allclose(control, metric_control, atol=1e-5, rtol=1e-5)
    all_targets = sorted({g for p in conditions for g in p.split("+") if g != "ctrl"})
    observed_conditions = {g: training_singles(g, train) for g in all_targets}
    observed = {g: mean_expression(labels) for g, labels in observed_conditions.items() if labels}
    targets = [g for g in all_targets if g not in observed]
    # Match the original Additive arithmetic/targets exactly on its available subset.
    with np.load(BASE / "results/norman" / f"additive_seed{seed}/condition_means.npz") as saved:
        np.testing.assert_array_equal(saved["gene_names"], genes)
        np.testing.assert_array_equal(saved["control_mean"], control)
        additive_pred = dict(zip(saved["conditions"], saved["pred_mean"]))
        additive_truth = dict(zip(saved["conditions"], saved["truth_mean"]))
    node_map = {gene: i for i, gene in enumerate(pert_names)}
    if not set(targets).issubset(node_map):
        raise ValueError("A test target is missing from the GEARS perturbation graph")
    torch.manual_seed(0)
    model = GEARS_Model(config).to(device)
    weights_file = original / "checkpoint/model.pt"
    state = torch.load(weights_file, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    print(f"Seed {seed}: {len(observed)} observed genes, {len(targets)} GEARS fallback genes", flush=True)
    first, later = predict_singles(model, targets, node_map, control, batch_size)
    lookup = {gene: i for i, gene in enumerate(targets)}
    position_weight = first_position_weights(split["test"], counts, batch_size)
    predictions, coverage, records = [], [], []
    for i, condition in enumerate(conditions):
        pair = [g for g in condition.split("+") if g != "ctrl"]
        if len(pair) not in [1, 2]:
            raise ValueError(f"Expected single/double perturbation: {condition}")
        w = position_weight[condition]
        singles = [observed[g] if g in observed else
                   w * first[lookup[g]] + (1 - w) * later[lookup[g]] for g in pair]
        pred = np.sum(singles, axis=0) - (len(pair) - 1) * control
        if condition in additive_pred:
            np.testing.assert_array_equal(pred, additive_pred[condition])
            truth[i] = additive_truth[condition]
        np.testing.assert_allclose(truth[i], truth_means[condition], atol=1e-5, rtol=1e-5)
        d, nd = de[condition], non_dropout[condition]
        scores = evaluate_means(pred, truth[i], metric_control, d, nd)
        scores.update(pearson_delta_top20_de=correlation(pred[d] - metric_control[d], truth[i, d] - metric_control[d]),
                      r2_delta_top20_de=float(r2_score(truth[i, d] - metric_control[d], pred[d] - metric_control[d])))
        records.append(dict(dataset="norman", model=MODEL, seed=seed,
                            condition=condition, category=category[condition], **scores))
        n_seen = sum(bool(training_singles(g, train)) for g in pair)
        coverage.append(dict(condition=condition, category=category[condition], n_targets=len(pair),
                             n_training_singles=n_seen, additive_eligible=len(pair) == n_seen == 2,
                             single_a_source="training_mean" if pair[0] in observed else "gears",
                             single_b_source=("training_mean" if pair[1] in observed else "gears") if len(pair) == 2 else "",
                             single_a_training_conditions=";".join(observed_conditions[pair[0]]),
                             single_b_training_conditions=";".join(observed_conditions[pair[1]]) if len(pair) == 2 else "",
                             first_position_weight=w))
        predictions.append(pred)
    predictions = np.asarray(predictions)
    # For singles, independently match the historical model after removing its
    # sampled-control offset. No test single-gene expression enters prediction.
    with np.load(BASE / "results/norman" / f"no_perturb_seed{seed}/condition_means.npz") as saved:
        np.testing.assert_array_equal(saved["conditions"], conditions)
        single_mask = np.array([row["n_targets"] == 1 and row["n_training_singles"] == 0 for row in coverage])
        expected = direct_prediction[single_mask] - saved["pred_mean"][single_mask] + control
    if single_mask.any():
        np.testing.assert_allclose(predictions[single_mask], expected, atol=3e-5, rtol=1e-4)
    table = pd.DataFrame(records)
    path = HERE / "results" / f"{MODEL}_seed{seed}"
    path.mkdir(parents=True, exist_ok=True)
    table.to_csv(path / "per_condition_metrics.csv", index=False)
    pd.DataFrame(coverage).to_csv(path / "coverage.csv", index=False)
    metrics = list(scores)
    np.savez_compressed(path / "condition_means.npz", conditions=conditions, gene_names=np.asarray(genes, dtype=str),
                        pred_mean=predictions, truth_mean=truth, control_mean=control,
                        metric_control_mean=metric_control)
    observed_genes = sorted(observed)
    np.savez_compressed(path / "training_single_means.npz", target_genes=np.asarray(observed_genes),
                        gene_names=np.asarray(genes, dtype=str),
                        means=np.asarray([observed[g] for g in observed_genes]))
    np.savez_compressed(path / "single_predictions.npz", target_genes=np.asarray(targets),
                        gene_names=np.asarray(genes, dtype=str), pert_names=np.asarray(pert_names),
                        pred_first=first, pred_later=later,
                        pred_mean=first / batch_size + (1 - 1 / batch_size) * later,
                        control_mean=control)
    save_json(path / "run_info.json", dict(
        dataset="norman", model=MODEL, seed=seed, split="simulation", epochs=0,
        checkpoint_epochs=info["epochs"], device=device, checkpoint=str(weights_file.relative_to(BASE)),
        checkpoint_sha256=hashlib.sha256(weights_file.read_bytes()).hexdigest(),
        formula="single(A) + single(B) - mean(training ctrl)",
        single_policy="training-condition mean when available; GEARS prediction only when missing",
        observed_single_expression_used=True, observed_single_source="final training split only",
        single_test_policy="training single mean if available, otherwise GEARS_single(A)",
        control_reference="mean of all training ctrl cells", n_control_cells=int(counts["ctrl"]),
        actual_test_batch_size=batch_size, position_policy="original test-condition order and exact first-position fractions",
        single_cache_pred_mean="nominal 1/batch_size mixture; test predictions use condition-specific fractions",
        n_observed_single_genes=len(observed), n_gears_fallback_genes=len(targets),
        n_test_conditions=len(table), n_test_pairs=sum(row["n_targets"] == 2 for row in coverage),
        n_additive_eligible=sum(row["additive_eligible"] for row in coverage),
        top20_list="uns/top_non_dropout_de_20", undefined_pearson=0.0,
        elapsed_seconds=time.perf_counter() - start,
        historical_single_check_max_abs=float(np.abs(predictions[single_mask] - expected).max()) if single_mask.any() else None))
    canonical = load_run(path, MODEL, seed, meta).set_index("condition")
    table.loc[:, METRICS] = canonical.loc[table.condition, METRICS].to_numpy()
    table.to_csv(path / "per_condition_metrics.csv", index=False)
    table.groupby("category")[metrics].mean().join(
        table.groupby("category").size().rename("n_conditions")).to_csv(path / "subgroup_metrics.csv")
    del model, state
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return table, path


def comparison_report(tables, paths):
    report = HERE / "report_results"
    report.mkdir(parents=True, exist_ok=True)
    read = lambda filename: pd.read_csv(SOURCE / filename, float_precision="round_trip")
    original = read("recomputed_per_condition.csv")
    updated = pd.concat(tables, ignore_index=True)
    source_models = set(original.model)
    if MODEL in source_models:
        raise ValueError("The comparison source already contains the new baseline")
    seed_rows = []
    for seed, frame in updated.groupby("seed"):
        for scope, reference_model in [("full_test", "gears"), ("matched_baselines", "additive")]:
            reference = original.loc[original.model.eq(reference_model) & original.seed.eq(seed)]
            subset = frame.loc[frame.condition.isin(reference.condition)]
            if set(subset.condition) != set(reference.condition):
                raise ValueError(f"Different paired test conditions: {scope}/{seed}")
            np.testing.assert_array_equal(subset.set_index("condition").loc[reference.condition, "category"], reference.category)
            if scope == "matched_baselines":
                coverage = pd.read_csv(HERE / "results" / f"{MODEL}_seed{seed}/coverage.csv")
                if set(coverage.loc[coverage.additive_eligible, "condition"]) != set(reference.condition):
                    raise ValueError("Additive subset differs from training-single availability")
                np.testing.assert_allclose(subset.set_index("condition").loc[reference.condition, METRICS],
                                           reference[METRICS], atol=1e-14, rtol=1e-14)
            seed_rows.append(dict(scope=scope, model=MODEL, seed=seed, n_conditions=len(subset),
                                  **subset[METRICS].mean().to_dict()))
    conditions = pd.concat([original, updated[original.columns]], ignore_index=True)
    seeds = pd.concat([read("metrics_by_seed.csv"), pd.DataFrame(seed_rows)], ignore_index=True)
    grouped = updated.groupby(["model", "seed", "category"])
    category_new = grouped[METRICS].mean().join(grouped.size().rename("n_conditions")).reset_index()
    categories = pd.concat([read("category_metrics_by_seed.csv"), category_new], ignore_index=True)
    # Appending the baseline must not change any existing model's raw metrics.
    pd.testing.assert_frame_equal(conditions.loc[conditions.model.isin(source_models)].reset_index(drop=True), original)
    overall = seeds.loc[seeds.scope.isin(["full_test", "matched_baselines"]),
                        ["scope", "model", "seed", "n_conditions", PRIMARY]].assign(category="all")
    normalized = pd.concat([overall, categories.assign(scope="test_category")[overall.columns]], ignore_index=True)
    keys = ["scope", "seed", "category"]
    reference = normalized.loc[normalized.model.eq("no_change"), keys + [PRIMARY, "n_conditions"]].rename(
        columns={PRIMARY: "no_change_mse", "n_conditions": "reference_n_conditions"})
    normalized = normalized.merge(reference, on=keys, how="left", validate="many_to_one")
    if (not normalized.n_conditions.eq(normalized.reference_n_conditions).all()
            or not np.isfinite(normalized[[PRIMARY, "no_change_mse"]]).all().all()
            or not normalized.no_change_mse.gt(0).all()):
        raise ValueError("Invalid paired mean-control No-change normalization")
    normalized["normalized_mse"] = normalized[PRIMARY] / normalized.no_change_mse
    normalized = normalized.drop(columns="reference_n_conditions")
    for filename, frame in [("recomputed_per_condition.csv", conditions), ("metrics_by_seed.csv", seeds),
                            ("category_metrics_by_seed.csv", categories), ("normalized_mse_by_seed.csv", normalized)]:
        frame.to_csv(report / filename, index=False)
    summarize(seeds, ["scope", "model"]).to_csv(report / "metrics_summary.csv")
    summarize(categories, ["model", "category"]).to_csv(report / "category_metrics_summary.csv")
    normalized.groupby(["scope", "model", "category"]).agg(
        n_seeds=("seed", "nunique"), normalized_mse_mean=("normalized_mse", "mean"),
        normalized_mse_sd=("normalized_mse", "std")).to_csv(report / "normalized_mse_summary.csv")
    info = json.loads((SOURCE / "report_inputs.json").read_text(encoding="utf-8"))
    info["sources"].extend(dict(model=MODEL, seed=int(frame.seed.iloc[0]),
                                path=str(path.relative_to(BASE.parent)), n_conditions=len(frame))
                           for frame, path in zip(tables, paths))
    info.update(comparison_source=str(SOURCE.relative_to(BASE.parent)),
                new_baseline=MODEL, single_policy="training mean when available; GEARS only for missing singles",
                input_policy="append hybrid Additive + GEARS only; all previous results unchanged")
    save_json(report / "report_inputs.json", info)
    return seeds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    meta = metadata()
    pert_names, counts = data_vocabulary(meta[0])
    tables, paths = [], []
    adata = ad.read_h5ad(DATA / "perturb_processed.h5ad", backed="r")
    try:
        labels = np.asarray(adata.obs.condition).astype(str)
        cache = {}

        def mean_expression(conditions):
            key = tuple(sorted(conditions))
            if key not in cache:
                cache[key] = expression_mean(adata, labels, list(key))
            return cache[key]

        for seed in range(1, 6):
            table, path = run_seed(seed, meta, pert_names, counts, mean_expression, args.device)
            tables.append(table)
            paths.append(path)
    finally:
        adata.file.close()
    seeds = comparison_report(tables, paths)
    print(seeds.loc[seeds.model.eq(MODEL), ["scope", "seed", "n_conditions", PRIMARY]].to_string(index=False))


if __name__ == "__main__":
    main()
