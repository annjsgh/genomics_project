"""Evaluate locked fits and compare with previously saved baseline/reference metrics."""
import numpy as np
import pandas as pd

from fusion import (LEGACY, assert_all_fitted, dump, external_features, fused_tokens,
                    legacy_common, legacy_eval, predicted_residual, read_json, result_root)

SCORES = legacy_eval.SCORES
FUSION_NAMES = {"gears_genept_depmap": "GEARS + GenePT + DepMap",
                "gears_genept": "GEARS + GenePT", "gears_depmap": "GEARS + DepMap"}
METHOD_NAMES = {"set_transformer": "SAB + PMA", "mlp": "MLP",
                "kernel_ridge": "RBF Kernel Ridge", "ridge": "Ridge"}
BASELINES = {"additive_gears": "Additive + GEARS", "residual_mean_residual": "Mean Residual"}


def evaluate(experiment):
    # This barrier runs before opening test truth, DE indices or old test metrics.
    assert_all_fitted(experiment)
    config = read_json(experiment / "experiment.json")["config"]
    nd = legacy_eval.metric_metadata()
    for seed in config["seeds"]:
        data, truth, categories = legacy_eval.test_data(seed)
        external = external_features(seed, config["n_components"])
        for fusion in config["fusions"]:
            tokens = fused_tokens(data, external, fusion)
            for method in config["methods"]:
                root = result_root(experiment, fusion, method, seed)
                residual = predicted_residual(root, tokens, config["device"])
                if residual.shape != truth.shape:
                    raise ValueError("Residual output dimension differs from expression dimension")
                prediction = data["base_prediction"] + residual
                records = [dict(model=f"{fusion}__{method}", seed=seed, condition=p, category=categories[p],
                    **legacy_eval.score(prediction[i], truth[i], data["metric_control_mean"], nd[p]))
                    for i, p in enumerate(data["conditions"])]
                metrics = pd.DataFrame(records)
                metrics.to_csv(root / "per_condition_metrics.csv", index=False)
                metrics.groupby("category")[SCORES].mean().join(
                    metrics.groupby("category").size().rename("n_conditions")).to_csv(root / "subgroup_metrics.csv")
                np.savez_compressed(root / "condition_means.npz", conditions=data["conditions"],
                    gene_names=data["gene_names"], pred_mean=prediction, truth_mean=truth,
                    base_prediction=data["base_prediction"], predicted_residual=residual,
                    control_mean=data["metric_control_mean"])
                info = read_json(root / "run_info.json")
                info.update(status="complete", n_test_pairs=len(metrics), selection_locked_before_test=True,
                    test_labels_accessed_during_evaluation=True, test_metrics=metrics[SCORES].mean().to_dict())
                dump(root / "run_info.json", info)
                print(f"TEST {fusion}/{method}/seed{seed}: DE_MSE={metrics[SCORES[1]].mean():.6f}", flush=True)


def catalog(config):
    records = [dict(model=model, label=label, kind="reused_baseline", fusion="", method="")
               for model, label in BASELINES.items()]
    records.extend(dict(model="residual_" + method, label="GEARS only / " + METHOD_NAMES[method],
                        kind="reused_gears_residual", fusion="gears_only", method=method)
                   for method in config["methods"])
    records.extend(dict(model=f"{fusion}__{method}", label=f"{FUSION_NAMES[fusion]} / {METHOD_NAMES[method]}",
                        kind="new_fusion_residual", fusion=fusion, method=method)
                   for fusion in config["fusions"] for method in config["methods"])
    return pd.DataFrame(records)


def report(experiment):
    assert_all_fitted(experiment)
    config = read_json(experiment / "experiment.json")["config"]
    output = experiment / "report_results"
    output.mkdir(exist_ok=True)
    models = catalog(config)
    old = pd.read_csv(LEGACY / "report_results/per_condition_metrics.csv")
    reused = models.loc[models.kind.ne("new_fusion_residual"), "model"]
    frames = [old.loc[old.model.isin(reused) & old.seed.isin(config["seeds"]),
                      ["model", "seed", "condition", "category"] + SCORES]]
    counts, selections, scopes_by_seed = [], [], {}
    for seed in config["seeds"]:
        features, _, categories = legacy_eval.test_data(seed)
        pairs = set(features["conditions"])
        eligible = set(old.loc[old.model.eq("additive") & old.seed.eq(seed), "condition"])
        scopes = {"all_test_pairs": pairs, "additive_subset": eligible,
                  **{c: {p for p in pairs if categories[p] == c} for c in legacy_common.CATEGORIES}}
        scopes_by_seed[seed] = scopes
        counts.append(dict(seed=seed, **{scope: len(cs) for scope, cs in scopes.items()}))
        for fusion in config["fusions"]:
            for method in config["methods"]:
                root = result_root(experiment, fusion, method, seed)
                info = read_json(root / "run_info.json")
                if info["status"] != "complete" or not info["selection_locked_before_test"]:
                    raise ValueError("Results were not evaluated after selection was locked")
                frames.append(pd.read_csv(root / "per_condition_metrics.csv"))
                selections.append(dict(seed=seed, fusion=fusion, method=method,
                    best_val_residual_mse=info["best_val_residual_mse"],
                    best_epoch=info.get("best_epoch"), best_candidate=info.get("best_candidate"),
                    elapsed_seconds=info["elapsed_seconds"], input_dim=info["input_dim"]))
    conditions = pd.concat(frames, ignore_index=True)
    if conditions.duplicated(["model", "seed", "condition"]).any():
        raise ValueError("Duplicate evaluation records")
    rows = []
    for model in models.model:
        for seed in config["seeds"]:
            frame = conditions.loc[conditions.model.eq(model) & conditions.seed.eq(seed)]
            if set(frame.condition) != scopes_by_seed[seed]["all_test_pairs"]:
                raise ValueError(f"Incomparable test conditions for {model}/seed{seed}")
            for scope, expected in scopes_by_seed[seed].items():
                selected = frame.loc[frame.condition.isin(expected)]
                rows.append(dict(model=model, seed=seed, scope=scope, complete=bool(expected),
                    n_conditions=len(selected), n_expected=len(expected),
                    **{m: float(selected[m].mean()) if expected else np.nan for m in SCORES}))
    each = pd.DataFrame(rows)
    # Reuse the existing mean-Control denominator for compatibility with prior bar charts.
    previous = pd.read_csv(LEGACY / "report_results/comparison_each_seed.csv")
    denom = previous.loc[previous.model.eq("no_change"),
                         ["scope", "seed", "mse_top20_de_non_dropout"]].rename(
                         columns={"mse_top20_de_non_dropout": "no_change_mse"})
    each = each.merge(denom, on=["scope", "seed"], validate="many_to_one")
    if not each.no_change_mse.gt(0).all():
        raise ValueError("Missing mean-Control normalization denominator")
    each["normalized_mse"] = each.mse_top20_de_non_dropout / each.no_change_mse
    summary = each.groupby(["scope", "model"])[SCORES + ["normalized_mse"]].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary = summary.join(each.groupby(["scope", "model"]).agg(n_seeds=("complete", "sum"),
        n_conditions_min=("n_conditions", "min"), n_conditions_max=("n_conditions", "max")))
    summary = summary.reset_index().merge(models, on="model", validate="many_to_one")
    # Existing baseline/reference numbers must be reused without numerical changes.
    check = each.loc[each.model.isin(reused)].merge(previous, on=["scope", "model", "seed"],
                                                  suffixes=("", "_old"), validate="one_to_one")
    for metric in SCORES:
        np.testing.assert_allclose(check[metric], check[metric + "_old"], rtol=1e-12, atol=1e-12)
    conditions.to_csv(output / "per_condition_metrics.csv", index=False)
    each.to_csv(output / "comparison_each_seed.csv", index=False)
    summary.to_csv(output / "comparison_summary.csv", index=False)
    models.to_csv(output / "method_catalog.csv", index=False)
    pd.DataFrame(counts).to_csv(output / "split_counts.csv", index=False)
    pd.DataFrame(selections).to_csv(output / "selection_summary.csv", index=False)
    text = ["# GenePT / DepMap fusion residual experiments", "",
        "Three fusions × four methods × five splits, using existing Additive + GEARS as the base.",
        "Reuse Additive + GEARS, Mean Residual, and four GEARS-only residual methods without retraining.",
        "Tables show mean ± sample SD across split-level condition averages. Pearson / R² use changes from training Control means.",
        f"PCA dimensions are fixed per view at {config['n_components']}，No tuning uses these test results.", ""]
    ordered = models.model.tolist()
    for scope, title in [("all_test_pairs", "All test doubles"), ("additive_subset", "Additive-eligible subset")]:
        frame = summary.loc[summary.scope.eq(scope)].set_index("model").loc[ordered]
        text += [f"## {title}", "", "| Method | Top20 DE MSE | All-gene MSE | Top20 DE Pearson | Top20 DE R² |",
                 "|---|---:|---:|---:|---:|"]
        for _, row in frame.iterrows():
            values = [f"{row[m + '_mean']:.5f} ± {row[m + '_std']:.5f}"
                      for m in [SCORES[1], SCORES[0], SCORES[4], SCORES[5]]]
            text.append("| " + " | ".join([row.label] + values) + " |")
        text.append("")
    text += ["CSV files in this directory contain all Seen groups, all-gene Pearson/R², and per-split/condition data.",
             "Genes missing external embeddings retain zero vectors and availability flags without reducing evaluation coverage.",
             "For pairs missing training singles, predicted residuals may also correct base single-gene prediction errors."]
    (output / "results_summary_zh.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    print(summary.loc[summary.scope.eq("all_test_pairs"),
          ["label", "mse_top20_de_non_dropout_mean", "mse_mean"]].to_string(index=False), flush=True)
