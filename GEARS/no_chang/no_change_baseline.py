"""Mean-training-control No-change, with the existing baseline evaluation protocol."""
import json
import pickle
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE))
from additive.additive_baseline import evaluate_means
from GEARS.interim_try.report_results.build_results import METRICS, load_run, metadata

DATA = BASE / "demo/data/norman"
SOURCE = BASE / "report_results"
REPORT = HERE / "report_results"
SEEDS = range(1, 6)
PRIMARY = "mse_top20_de_non_dropout"


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def calculate(seed, meta, n_control):
    genes, control, non_dropout, de, truth_means = meta
    split_path = DATA / f"splits/norman_simulation_{seed}_0.75.pkl"
    with split_path.open("rb") as f:
        split = {key: set(value) for key, value in pickle.load(f).items()}
    if ("ctrl" not in split["train"] or "ctrl" in split["val"] | split["test"]
            or split["train"] & split["val"] or split["train"] & split["test"]
            or split["val"] & split["test"]):
        raise ValueError(f"Invalid training-control split: seed {seed}")
    # Splits assign whole conditions: every ctrl cell belongs to training.
    with split_path.with_name(split_path.stem + "_subgroup.pkl").open("rb") as f:
        groups = pickle.load(f)["test_subgroup"]
    category = {p: name for name, conditions in groups.items() for p in conditions}
    conditions = sorted(split["test"])
    truth_path = BASE / "results/norman" / f"gears_seed{seed}" / "condition_means.npz"
    with np.load(truth_path) as saved:
        np.testing.assert_array_equal(saved["gene_names"], genes)
        if set(saved["conditions"]) != set(conditions):
            raise ValueError(f"Different GEARS test conditions: seed {seed}")
        saved_truth = dict(zip(saved["conditions"], saved["truth_mean"]))
    records, truths = [], []
    for condition in conditions:
        # Reuse exactly the original test targets, including float32 averaging.
        truth = saved_truth[condition].astype(np.float64)
        np.testing.assert_allclose(truth, truth_means[condition], atol=1e-5, rtol=1e-5)
        d, nd = de[condition], non_dropout[condition]
        scores = evaluate_means(control, truth, control, d, nd)
        scores.update(pearson_delta_top20_de=0.0,
                      r2_delta_top20_de=float(r2_score(truth[d] - control[d], np.zeros(len(d)))))
        records.append(dict(dataset="norman", model="no_change", seed=seed,
                            condition=condition, category=category[condition], **scores))
        truths.append(truth)
    table = pd.DataFrame(records)
    metric_names = list(scores)
    path = HERE / "results" / f"no_change_seed{seed}"
    path.mkdir(parents=True, exist_ok=True)
    table.to_csv(path / "per_condition_metrics.csv", index=False)
    subgroup = table.groupby("category")[metric_names].mean()
    subgroup["n_conditions"] = table.groupby("category").size()
    subgroup.insert(0, "seed", seed)
    subgroup.insert(0, "model", "no_change")
    subgroup.insert(0, "dataset", "norman")
    subgroup.to_csv(path / "subgroup_metrics.csv")
    np.savez_compressed(path / "condition_means.npz", conditions=np.asarray(conditions),
                        gene_names=np.asarray(genes, dtype=str), control_mean=control,
                        pred_mean=np.broadcast_to(control, (len(conditions), len(genes))),
                        truth_mean=np.asarray(truths))
    save_json(path / "run_info.json", dict(
        dataset="norman", model="no_change", seed=seed, split="simulation", epochs=0,
        prediction="mean expression of all training ctrl cells", n_control_cells=n_control,
        split_file=str(split_path.relative_to(BASE)), n_test_conditions=len(table),
        truth_source=str(truth_path.relative_to(BASE)),
        top20_list="uns/top_non_dropout_de_20",
        undefined_pearson=0.0, delta_reference="same training-control mean",
        aggregation="equal condition weights; equal split weights; sample SD",
        overall_test_metrics={key: float(table[key].mean()) for key in metric_names}))
    # Independently use the existing report evaluator to check the saved outputs.
    load_run(path, "no_change", seed, meta)
    print(f"Seed {seed}: {n_control} training controls, {len(table)} test conditions", flush=True)
    return table


def replace_no_change(original, replacement, keys):
    result = original.copy()
    mask = result.model.eq("no_change")
    before = result.loc[mask].set_index(keys)
    after = replacement.set_index(keys)
    if (before.index.has_duplicates or after.index.has_duplicates
            or set(before.index) != set(after.index)):
        raise ValueError(f"Different evaluation conditions/scopes: {keys}")
    after = after.loc[before.index]
    for column in ["n_conditions", "category"]:
        if column in before.columns:
            np.testing.assert_array_equal(before[column], after[column])
    result.loc[mask, METRICS] = after[METRICS].to_numpy()
    pd.testing.assert_frame_equal(result.loc[~mask], original.loc[~mask])
    return result


def summarize(frame, keys):
    result = frame.groupby(keys)[METRICS].agg(["mean", "std"])
    result.columns = [f"{metric}_{stat}" for metric, stat in result.columns]
    return result.join(frame.groupby(keys).seed.nunique().rename("n_seeds"))


def comparison_report(corrected):
    read = lambda name: pd.read_csv(SOURCE / name, float_precision="round_trip")
    original = read("recomputed_per_condition.csv")
    conditions = replace_no_change(original, corrected, ["model", "seed", "condition"])
    rows = []
    for seed, frame in corrected.groupby("seed"):
        eligible = set(original.loc[original.model.eq("additive") & original.seed.eq(seed), "condition"])
        for scope, subset in [("full_test", frame),
                              ("matched_baselines", frame.loc[frame.condition.isin(eligible)])]:
            if subset.empty or (scope == "matched_baselines" and set(subset.condition) != eligible):
                raise ValueError(f"Missing matched conditions for seed {seed}")
            rows.append(dict(scope=scope, model="no_change", seed=seed, n_conditions=len(subset),
                             **subset[METRICS].mean().to_dict()))
    seeds = replace_no_change(read("metrics_by_seed.csv"), pd.DataFrame(rows), ["scope", "model", "seed"])
    grouped = corrected.groupby(["model", "seed", "category"])
    updates = grouped[METRICS].mean().join(grouped.size().rename("n_conditions")).reset_index()
    categories = replace_no_change(read("category_metrics_by_seed.csv"), updates, ["model", "seed", "category"])

    overall = seeds.loc[seeds.scope.isin(["full_test", "matched_baselines"]),
                        ["scope", "model", "seed", "n_conditions", PRIMARY]].copy()
    overall["category"] = "all"
    category_rows = categories.assign(scope="test_category")
    normalized = pd.concat([overall, category_rows[overall.columns]], ignore_index=True)
    keys = ["scope", "seed", "category"]
    reference = normalized.loc[normalized.model.eq("no_change"), keys + [PRIMARY, "n_conditions"]].rename(
        columns={PRIMARY: "no_change_mse", "n_conditions": "reference_n_conditions"})
    normalized = normalized.merge(reference, on=keys, how="left", validate="many_to_one")
    if (not normalized.n_conditions.eq(normalized.reference_n_conditions).all()
            or not np.isfinite(normalized[[PRIMARY, "no_change_mse"]]).all().all()
            or not normalized.no_change_mse.gt(0).all()):
        raise ValueError("Normalization requires matching conditions and a positive denominator")
    normalized["normalized_mse"] = normalized[PRIMARY] / normalized.no_change_mse
    normalized = normalized.drop(columns="reference_n_conditions")

    REPORT.mkdir(parents=True, exist_ok=True)
    for filename, table in [("recomputed_per_condition.csv", conditions), ("metrics_by_seed.csv", seeds),
                            ("category_metrics_by_seed.csv", categories), ("normalized_mse_by_seed.csv", normalized)]:
        table.to_csv(REPORT / filename, index=False)
    summarize(seeds, ["scope", "model"]).to_csv(REPORT / "metrics_summary.csv")
    summarize(categories, ["model", "category"]).to_csv(REPORT / "category_metrics_summary.csv")
    normalized.groupby(["scope", "model", "category"]).agg(
        n_seeds=("seed", "nunique"), normalized_mse_mean=("normalized_mse", "mean"),
        normalized_mse_sd=("normalized_mse", "std")).to_csv(REPORT / "normalized_mse_summary.csv")
    info = json.loads((SOURCE / "report_inputs.json").read_text(encoding="utf-8"))
    for source in info["sources"]:
        if source["model"] == "no_change":
            source["path"] = str((HERE / "results" / f"no_change_seed{source['seed']}").relative_to(BASE.parent))
    info.update(no_change_prediction="mean of all training ctrl cells; no random pairing",
                undefined_pearson=0.0, source_report=str(SOURCE.relative_to(BASE.parent)),
                input_policy="only No-change raw metrics changed; other models unchanged; normalization recomputed")
    save_json(REPORT / "report_inputs.json", info)
    return seeds


def main():
    with h5py.File(DATA / "perturb_processed.h5ad", "r") as f:
        condition = f["obs/condition"]
        labels = f[condition.attrs["categories"]].asstr()[:][condition[:]]
        n_control = int(np.count_nonzero(labels == "ctrl"))
    if n_control == 0:
        raise ValueError("No training control cells")
    meta = metadata()
    if not np.isfinite(meta[1]).all():
        raise ValueError("Nonfinite control mean")
    corrected = pd.concat([calculate(seed, meta, n_control) for seed in SEEDS], ignore_index=True)
    seeds = comparison_report(corrected)
    print(seeds.loc[seeds.model.eq("no_change"), ["scope", "seed", "n_conditions", PRIMARY]].to_string(index=False))
    print(f"Plot-ready results: {REPORT}")


if __name__ == "__main__":
    main()
