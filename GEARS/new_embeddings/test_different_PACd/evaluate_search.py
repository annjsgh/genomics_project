"""Final evaluation of validation-selected dimensions; no test-ranked hyperparameters."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from search_core import (PARENT, OBJECTIVES, assert_locked, fusion, sliced_views)
from evaluate_fusion import FUSION_NAMES, METHOD_NAMES

SCORES = fusion.legacy_eval.SCORES


def evaluate_and_report(run):
    assert_locked(run)
    config = fusion.read_json(run / "search.json")["config"]
    selected = pd.read_csv(run / "selected_configs.csv", keep_default_na=False)
    nd = fusion.legacy_eval.metric_metadata()
    records, scope_sets = [], {}
    old = pd.read_csv(fusion.LEGACY / "report_results/per_condition_metrics.csv")
    fixed = pd.read_csv(PARENT / "experiments/pca_32/report_results/per_condition_metrics.csv")
    for seed in config["seeds"]:
        data, truth, categories = fusion.legacy_eval.test_data(seed)
        all_pairs = set(data["conditions"])
        eligible = set(old.loc[old.seed.eq(seed) & old.model.eq("additive"), "condition"])
        scope_sets[seed] = dict(all_test_pairs=all_pairs, additive_subset=eligible,
            **{c: {p for p in all_pairs if categories[p] == c} for c in fusion.legacy_common.CATEGORIES})
        computed = {}
        for _, choice in selected.loc[selected.seed.eq(seed)].iterrows():
            model = choice.model
            key = (choice.source_kind, choice.checkpoint_root, choice.baseline_model)
            if key not in computed:
                if choice.source_kind == "baseline":
                    if choice.baseline_model == "additive_gears":
                        residual = np.zeros_like(data["base_prediction"])
                    else:
                        residual = fusion.legacy_eval.predicted_residual(
                            fusion.LEGACY / f"results/mean_residual/seed{seed}", data["pair_embeddings"], "cpu")
                else:
                    views = sliced_views(run, seed, int(choice.genept_dim), int(choice.depmap_dim))
                    tokens = fusion.fused_tokens(data, views, choice.fusion)
                    with threadpool_limits(limits=4):
                        residual = fusion.predicted_residual(run / choice.checkpoint_root, tokens, config["device"])
                prediction = data["base_prediction"] + residual
                computed[key] = (residual, prediction)
            residual, prediction = computed[key]
            rows = [dict(model=model, seed=seed, condition=p, category=categories[p],
                    **fusion.legacy_eval.score(prediction[i], truth[i], data["metric_control_mean"], nd[p]))
                    for i, p in enumerate(data["conditions"])]
            records.extend(rows)
            output = run / "selected_results" / model / f"seed{seed}"
            output.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows).to_csv(output / "per_condition_metrics.csv", index=False)
            np.savez_compressed(output / "condition_means.npz", conditions=data["conditions"],
                gene_names=data["gene_names"], pred_mean=prediction, truth_mean=truth,
                base_prediction=data["base_prediction"], predicted_residual=residual,
                control_mean=data["metric_control_mean"])
            fusion.dump(output / "run_info.json", dict(selection=choice.to_dict(),
                dimension_selection_used_test=False, baseline_retrained=False,
                test_evaluation_after_selection_lock=True))
        print(f"TEST COMPLETE seed{seed}: {len(computed)} unique selected models, {len(all_pairs)} pairs", flush=True)
    models = []
    for model in selected.model.unique():
        choice = selected.loc[selected.model.eq(model)].iloc[0]
        if choice.selection == "best_model_including_baselines":
            label = "Validation-selected best model"
        else:
            label = FUSION_NAMES[choice.fusion] + " / " + METHOD_NAMES[choice.method]
        models.append(dict(model=model, label=label, kind="validation_selected",
                           objective=choice.objective, fusion=choice.fusion, method=choice.method))
    reused = {"additive_gears": "Additive + GEARS", "residual_mean_residual": "Mean Residual"}
    reused.update({"residual_" + m: "GEARS only / " + METHOD_NAMES[m] for m in config["methods"]})
    for source_id, label in reused.items():
        frame = old.loc[old.model.eq(source_id) & old.seed.isin(config["seeds"])].copy()
        model = source_id if source_id in ["additive_gears", "residual_mean_residual"] else "gears_only__" + source_id[9:]
        frame["model"] = model
        records.extend(frame.to_dict("records"))
        models.append(dict(model=model, label=label, kind="reused_reference", objective="", fusion="", method=""))
    for feature_set in config.get("fusions", list(fusion.FUSIONS)):
        for method in config["methods"]:
            source_id = f"{feature_set}__{method}"
            frame = fixed.loc[fixed.model.eq(source_id) & fixed.seed.isin(config["seeds"])].copy()
            model = "fixed32__" + source_id
            frame["model"] = model
            records.extend(frame.to_dict("records"))
            models.append(dict(model=model, label="Fixed 32 / " + FUSION_NAMES[feature_set] + " / " + METHOD_NAMES[method],
                               kind="reused_fixed_32", objective="", fusion=feature_set, method=method))
    conditions = pd.DataFrame(records)[["model", "seed", "condition", "category"] + SCORES]
    if conditions.duplicated(["model", "seed", "condition"]).any():
        raise ValueError("Duplicate test evaluation records")
    rows = []
    for model in pd.DataFrame(models).model:
        for seed in config["seeds"]:
            frame = conditions.loc[conditions.model.eq(model) & conditions.seed.eq(seed)]
            if set(frame.condition) != scope_sets[seed]["all_test_pairs"]:
                raise ValueError(f"Evaluation conditions differ: {model}/seed{seed}")
            for scope, expected in scope_sets[seed].items():
                part = frame.loc[frame.condition.isin(expected)]
                rows.append(dict(model=model, seed=seed, scope=scope, n_conditions=len(part),
                    n_expected=len(expected), complete=bool(expected),
                    **{m: float(part[m].mean()) if expected else np.nan for m in SCORES}))
    each = pd.DataFrame(rows)
    previous = pd.read_csv(fusion.LEGACY / "report_results/comparison_each_seed.csv")
    denom = previous.loc[previous.model.eq("no_change"), ["scope", "seed", "mse_top20_de_non_dropout"]].rename(
        columns={"mse_top20_de_non_dropout": "no_change_mse"})
    each = each.merge(denom, on=["scope", "seed"], validate="many_to_one")
    if not each.no_change_mse.gt(0).all():
        raise ValueError("Invalid mean-Control normalization denominator")
    each["normalized_mse"] = each.mse_top20_de_non_dropout / each.no_change_mse
    summary = each.groupby(["scope", "model"])[SCORES + ["normalized_mse"]].agg(["mean", "std"])
    summary.columns = [f"{m}_{stat}" for m, stat in summary.columns]
    summary = summary.join(each.groupby(["scope", "model"]).agg(n_seeds=("complete", "sum"),
        n_conditions_min=("n_conditions", "min"), n_conditions_max=("n_conditions", "max"))).reset_index()
    catalog = pd.DataFrame(models)
    summary = summary.merge(catalog, on="model", validate="many_to_one")
    output = run / "report_results"
    output.mkdir(exist_ok=True)
    conditions.to_csv(output / "per_condition_metrics.csv", index=False)
    each.to_csv(output / "comparison_each_seed.csv", index=False)
    summary.to_csv(output / "comparison_summary.csv", index=False)
    catalog.to_csv(output / "method_catalog.csv", index=False)
    pd.DataFrame([dict(seed=s, **{name: len(cs) for name, cs in scopes.items()})
                  for s, scopes in scope_sets.items()]).to_csv(output / "split_counts.csv", index=False)
    trials = pd.read_csv(run / "validation_trials.csv")
    ranks = trials.groupby(["fusion", "method", "genept_dim", "depmap_dim"])[
        ["val_mse", "val_top20_de_mse", "val_mse_ratio", "val_top20_de_mse_ratio"]].agg(["mean", "std"])
    ranks.columns = [f"{m}_{s}" for m, s in ranks.columns]
    ranks.reset_index().to_csv(output / "validation_landscape.csv", index=False)
    write_summary(run, summary, catalog, selected)


def write_summary(run, summary, catalog, selected):
    record = fusion.read_json(run / "search.json")
    config = record["config"]
    text = ["# PCA dimension search results", "",
        f"GenePT dimensions：{config['genept_dims']}；DepMap dimensions：{config['depmap_dims']}。",
        f"Total {record['n_trials']} fusion/method/split trials, including {record['n_reused_fixed_32']} reused existing 32-dimensional models.",
        "Training, early stopping, and Ridge/RBF regularization selection continue to use validation all-gene residual MSE.",
        "Within each split, select PCA dimensions separately by validation all-gene MSE and Top20 DE MSE, reporting both prespecified rules.",
        "Validation-best selection also allows Additive + GEARS and Mean Residual; neither baseline is retrained.",
        "Evaluate tests only after locking all dimension/model choices. Do not use test results to select dimensions or extend the search.",
        "DepMap has 64 available training genes in seed2, limiting centered PCA to 63 effective dimensions. No artificial 64th component is added.",
        "Tables show mean ± sample SD across five splits. Pearson/R² use changes from training Control means.", ""]
    for objective, title in [("all_gene", "Dimensions selected by validation all-gene MSE"), ("top20_de", "Dimensions selected by validation Top20 DE MSE")]:
        text += [f"## {title}：All test doubles", "",
                 "| Method | Top20 DE MSE | All-gene MSE | Top20 DE Pearson | Top20 DE R² |",
                 "|---|---:|---:|---:|---:|"]
        models = catalog.loc[catalog.kind.eq("reused_reference") | catalog.objective.eq(objective), "model"]
        frame = summary.loc[summary.scope.eq("all_test_pairs")].set_index("model").loc[models]
        for _, row in frame.iterrows():
            values = [f"{row[m + '_mean']:.5f} ± {row[m + '_std']:.5f}"
                      for m in [SCORES[1], SCORES[0], SCORES[4], SCORES[5]]]
            text.append("| " + " | ".join([row.label] + values) + " |")
        text.append("")
    text += ["## Selected dimensions by split", "", "GenePT / DepMap；0 means the view is unused; baselines use 0/0。", "",
             "| Validation selection rule | Fusion/method | seed1 | seed2 | seed3 | seed4 | seed5 |",
             "|---|---|---|---|---|---|---|"]
    for (objective, model), frame in selected.groupby(["objective", "model"], sort=False):
        name = catalog.set_index("model").loc[model, "label"]
        dims = frame.set_index("seed")
        values = [f"{int(dims.loc[s, 'genept_dim'])}/{int(dims.loc[s, 'depmap_dim'])}" if s in dims.index else "—"
                  for s in [1, 2, 3, 4, 5]]
        text.append("| " + " | ".join([objective, name] + values) + " |")
    text += ["", "See comparison_summary.csv / comparison_each_seed.csv for the Additive subset, three Seen groups, fixed32 controls, and all per-split metrics.",
             "validation_landscape.csv describes the validation search surface and does not share optimal dimensions across splits.",
             "Concatenated tokens also include frozen 64-dimensional GEARS embeddings and one availability flag per external view.",
             "Inputs, preprocessing, training settings, and architectures match existing fusion experiments. PCA is always fitted only on training genes from the corresponding split."]
    (run / "report_results/results_summary_zh.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    shown = summary.loc[summary.scope.eq("all_test_pairs") & summary.objective.eq("top20_de"),
                        ["label", "mse_top20_de_non_dropout_mean", "mse_mean"]]
    print(shown.to_string(index=False), flush=True)
