"""All-GEARS additive: predict every single gene, then combine additively."""
import argparse
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import r2_score

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE))
from additive.additive_baseline import evaluate_means
from additive_withgreas_baseline.additive_withgears_baseline import (
    data_vocabulary, first_position_weights, predict_singles,
)
from gears.model import GEARS_Model
from no_chang.no_change_baseline import save_json, summarize
from GEARS.interim_try.report_results.build_results import METRICS, correlation, load_run, metadata

DATA = BASE / "demo/data/norman"
SOURCE = BASE / "additive_withgreas_baseline/report_results"
MODEL = "allgears_additive"
PRIMARY = "mse_top20_de_non_dropout"


def run_seed(seed, meta, pert_names, counts, device):
    start = time.perf_counter()
    genes, metric_control, non_dropout, de, truth_means = meta
    with (DATA / f"splits/norman_simulation_{seed}_0.75.pkl").open("rb") as f:
        split = pickle.load(f)
    train, val, test = (set(split[key]) for key in ["train", "val", "test"])
    if train & val or train & test or val & test or "ctrl" not in train or "ctrl" in val | test:
        raise ValueError(f"Invalid split: seed {seed}")
    original = BASE / "results/norman" / f"gears_seed{seed}"
    info = json.loads((original / "run_info.json").read_text(encoding="utf-8"))
    if info["seed"] != seed or info["split"] != "simulation" or info["default_pert_graph"]:
        raise ValueError("Checkpoint split/vocabulary mismatch")
    batch_size = int(info["batch_size"])
    with (original / "checkpoint/config.pkl").open("rb") as f:
        config = pickle.load(f)
    if (config["num_genes"] != len(genes) or config["num_perts"] != len(pert_names)
            or config["no_perturb"] or config["uncertainty"] or batch_size < 2):
        raise ValueError("Expected the original standard GEARS checkpoint")
    config["device"] = device
    # Reuse the comparison targets/control exactly; no observed single means are read.
    paired = BASE / "additive_withgreas_baseline/results" / f"additive_gears_seed{seed}"
    with np.load(paired / "condition_means.npz") as saved:
        np.testing.assert_array_equal(saved["gene_names"], genes)
        np.testing.assert_array_equal(saved["metric_control_mean"], metric_control)
        conditions = saved["conditions"].astype(str)
        truth = saved["truth_mean"].astype(np.float64)
        control = saved["control_mean"].astype(np.float64)
    if set(conditions) != test:
        raise ValueError("Different full-test conditions")
    np.testing.assert_allclose(control, metric_control, atol=1e-5, rtol=1e-5)
    with (DATA / f"splits/norman_simulation_{seed}_0.75_subgroup.pkl").open("rb") as f:
        groups = pickle.load(f)["test_subgroup"]
    category = {p: name for name, conditions in groups.items() for p in conditions}
    targets = sorted({g for p in conditions for g in p.split("+") if g != "ctrl"})
    node_map = {gene: i for i, gene in enumerate(pert_names)}
    if not set(targets).issubset(node_map):
        raise ValueError("A target is missing from the GEARS perturbation graph")
    torch.manual_seed(0)
    model = GEARS_Model(config).to(device)
    weights_file = original / "checkpoint/model.pt"
    model.load_state_dict(torch.load(weights_file, map_location="cpu", weights_only=True))
    model.eval()
    print(f"Seed {seed}: predict all {len(targets)} target genes with GEARS", flush=True)
    first, later = predict_singles(model, targets, node_map, control, batch_size)
    lookup = {gene: i for i, gene in enumerate(targets)}
    position = first_position_weights(split["test"], counts, batch_size)
    records, predictions, coverage = [], [], []
    for i, condition in enumerate(conditions):
        targets_in_condition = [g for g in condition.split("+") if g != "ctrl"]
        if len(targets_in_condition) not in [1, 2]:
            raise ValueError(f"Expected single/double perturbation: {condition}")
        ids = [lookup[g] for g in targets_in_condition]
        w = position[condition]
        singles = w * first[ids] + (1 - w) * later[ids]
        pred = singles.sum(axis=0) - (len(ids) - 1) * control
        np.testing.assert_allclose(truth[i], truth_means[condition], atol=1e-5, rtol=1e-5)
        d, nd = de[condition], non_dropout[condition]
        scores = evaluate_means(pred, truth[i], metric_control, d, nd)
        scores.update(pearson_delta_top20_de=correlation(pred[d] - metric_control[d], truth[i, d] - metric_control[d]),
                      r2_delta_top20_de=float(r2_score(truth[i, d] - metric_control[d], pred[d] - metric_control[d])))
        records.append(dict(dataset="norman", model=MODEL, seed=seed, condition=condition,
                            category=category[condition], **scores))
        coverage.append(dict(condition=condition, category=category[condition], n_targets=len(ids),
                             single_a_source="gears", single_b_source="gears" if len(ids) == 2 else "",
                             first_position_weight=w))
        predictions.append(pred)
    path = HERE / "results" / f"{MODEL}_seed{seed}"
    path.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(records)
    table.to_csv(path / "per_condition_metrics.csv", index=False)
    pd.DataFrame(coverage).to_csv(path / "coverage.csv", index=False)
    np.savez_compressed(path / "condition_means.npz", conditions=conditions,
                        gene_names=np.asarray(genes, dtype=str), pred_mean=np.asarray(predictions),
                        truth_mean=truth, control_mean=control, metric_control_mean=metric_control)
    np.savez_compressed(path / "single_predictions.npz", target_genes=np.asarray(targets),
                        gene_names=np.asarray(genes, dtype=str), pert_names=np.asarray(pert_names),
                        pred_first=first, pred_later=later,
                        pred_mean=first / batch_size + (1 - 1 / batch_size) * later,
                        control_mean=control)
    canonical = load_run(path, MODEL, seed, meta).set_index("condition")
    table.loc[:, METRICS] = canonical.loc[table.condition, METRICS].to_numpy()
    table.to_csv(path / "per_condition_metrics.csv", index=False)
    table.groupby("category")[list(scores)].mean().join(
        table.groupby("category").size().rename("n_conditions")).to_csv(path / "subgroup_metrics.csv")
    save_json(path / "run_info.json", dict(
        dataset="norman", model=MODEL, seed=seed, split="simulation", epochs=0,
        checkpoint_epochs=info["epochs"], device=device, checkpoint=str(weights_file.relative_to(BASE)),
        checkpoint_sha256=hashlib.sha256(weights_file.read_bytes()).hexdigest(),
        formula="GEARS_single(A) + GEARS_single(B) - mean(training ctrl)",
        observed_single_expression_used=False, single_policy="GEARS for every target, seen or unseen",
        single_test_policy="GEARS_single(A)", n_single_genes=len(targets), n_test_conditions=len(table),
        n_control_cells=int(counts["ctrl"]), actual_test_batch_size=batch_size,
        control_reference="mean of all training ctrl cells",
        position_policy="original test-condition order and exact first-position fractions",
        top20_list="uns/top_non_dropout_de_20", undefined_pearson=0.0,
        aggregation="equal condition weights; equal split weights; sample SD",
        elapsed_seconds=time.perf_counter() - start))
    del model
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return table, path


def comparison_report(tables, paths):
    report = HERE / "report_results"
    report.mkdir(parents=True, exist_ok=True)
    read = lambda name: pd.read_csv(SOURCE / name, float_precision="round_trip")
    original = read("recomputed_per_condition.csv")
    updated = pd.concat(tables, ignore_index=True)
    if MODEL in set(original.model):
        raise ValueError("Comparison source already contains the new baseline")
    rows = []
    for seed, frame in updated.groupby("seed"):
        reference = original.loc[original.model.eq("gears") & original.seed.eq(seed)]
        if set(frame.condition) != set(reference.condition):
            raise ValueError("Full-test coverage differs from the other baselines")
        np.testing.assert_array_equal(frame.set_index("condition").loc[reference.condition, "category"], reference.category)
        rows.append(dict(scope="full_test", model=MODEL, seed=seed, n_conditions=len(frame),
                         **frame[METRICS].mean().to_dict()))
    conditions = pd.concat([original, updated[original.columns]], ignore_index=True)
    seeds = pd.concat([read("metrics_by_seed.csv"), pd.DataFrame(rows)], ignore_index=True)
    grouped = updated.groupby(["model", "seed", "category"])
    categories = pd.concat([read("category_metrics_by_seed.csv"), grouped[METRICS].mean().join(
        grouped.size().rename("n_conditions")).reset_index()], ignore_index=True)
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
    for name, frame in [("recomputed_per_condition.csv", conditions), ("metrics_by_seed.csv", seeds),
                        ("category_metrics_by_seed.csv", categories), ("normalized_mse_by_seed.csv", normalized)]:
        frame.to_csv(report / name, index=False)
    summarize(seeds, ["scope", "model"]).to_csv(report / "metrics_summary.csv")
    summarize(categories, ["model", "category"]).to_csv(report / "category_metrics_summary.csv")
    normalized.groupby(["scope", "model", "category"]).agg(
        n_seeds=("seed", "nunique"), normalized_mse_mean=("normalized_mse", "mean"),
        normalized_mse_sd=("normalized_mse", "std")).to_csv(report / "normalized_mse_summary.csv")
    info = json.loads((SOURCE / "report_inputs.json").read_text(encoding="utf-8"))
    info["sources"].extend(dict(model=MODEL, seed=int(frame.seed.iloc[0]),
                                path=str(path.relative_to(BASE.parent)), n_conditions=len(frame))
                           for frame, path in zip(tables, paths))
    info.pop("single_policy", None)
    info.update(new_baseline=MODEL, comparison_source=str(SOURCE.relative_to(BASE.parent)),
                single_policies={"additive_gears": "training mean, GEARS fallback only when missing",
                                 MODEL: "GEARS for every target, seen or unseen"},
                input_policy="append all-GEARS additive full-test baseline only; previous results unchanged")
    save_json(report / "report_inputs.json", info)
    return seeds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    meta = metadata()
    pert_names, counts = data_vocabulary(meta[0])
    outputs = [run_seed(seed, meta, pert_names, counts, args.device) for seed in range(1, 6)]
    tables, paths = zip(*outputs)
    seeds = comparison_report(tables, paths)
    print(seeds.loc[seeds.model.eq(MODEL), ["scope", "seed", "n_conditions", PRIMARY]].to_string(index=False))


if __name__ == "__main__":
    main()
