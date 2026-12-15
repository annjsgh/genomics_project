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
    text = ["# PCA 维度搜索结果", "",
        f"GenePT 维度：{config['genept_dims']}；DepMap 维度：{config['depmap_dims']}。",
        f"共 {record['n_trials']} 个组合/方法/划分试验，其中 {record['n_reused_fixed_32']} 个复用已有 32 维模型。",
        "模型训练、早停及 Ridge/RBF 正则选择继续使用验证集全基因残差 MSE。",
        "在每个划分内部，另分别按验证集全基因 MSE 和 Top20 DE MSE 选择 PCA 维度；两种预先定义的规则分别报告。",
        "验证最优模型还允许选择 Additive + GEARS 或 Mean Residual；两条基线均未重新训练。",
        "所有维度/模型选择锁定后才评估测试集，不按测试结果挑选维度或继续追加搜索。",
        "DepMap 中 seed2 的可用训练基因数为 64，因此中心化 PCA 的有效上限为 63；未填充虚假的第 64 维。",
        "表中均为五个划分的均值 ± 样本标准差，Pearson/R² 基于相对训练 Control 均值的变化。", ""]
    for objective, title in [("all_gene", "按验证集全基因 MSE 选择维度"), ("top20_de", "按验证集 Top20 DE MSE 选择维度")]:
        text += [f"## {title}：全部测试双扰动", "",
                 "| 方法 | Top20 DE MSE | 全基因 MSE | Top20 DE Pearson | Top20 DE R² |",
                 "|---|---:|---:|---:|---:|"]
        models = catalog.loc[catalog.kind.eq("reused_reference") | catalog.objective.eq(objective), "model"]
        frame = summary.loc[summary.scope.eq("all_test_pairs")].set_index("model").loc[models]
        for _, row in frame.iterrows():
            values = [f"{row[m + '_mean']:.5f} ± {row[m + '_std']:.5f}"
                      for m in [SCORES[1], SCORES[0], SCORES[4], SCORES[5]]]
            text.append("| " + " | ".join([row.label] + values) + " |")
        text.append("")
    text += ["## 各划分选中的维度", "", "GenePT / DepMap；0 表示未使用该路，基线为 0/0。", "",
             "| 验证选择规则 | 融合/方法 | seed1 | seed2 | seed3 | seed4 | seed5 |",
             "|---|---|---|---|---|---|---|"]
    for (objective, model), frame in selected.groupby(["objective", "model"], sort=False):
        name = catalog.set_index("model").loc[model, "label"]
        dims = frame.set_index("seed")
        values = [f"{int(dims.loc[s, 'genept_dim'])}/{int(dims.loc[s, 'depmap_dim'])}" if s in dims.index else "—"
                  for s in [1, 2, 3, 4, 5]]
        text.append("| " + " | ".join([objective, name] + values) + " |")
    text += ["", "Additive 子集、三种 Seen 分组、固定 32 维对照及全部逐划分指标见 comparison_summary.csv / comparison_each_seed.csv。",
             "validation_landscape.csv 是描述性的验证集搜索面，不用于跨划分共享最优维度。",
             "实际拼接 token 还包含冻结 GEARS 的 64 维及每路 1 个可用性标记。",
             "输入、预处理、训练配置和模型结构保持与已有融合实验一致；PCA 始终仅在对应划分训练基因上拟合。"]
    (run / "report_results/results_summary_zh.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    shown = summary.loc[summary.scope.eq("all_test_pairs") & summary.objective.eq("top20_de"),
                        ["label", "mse_top20_de_non_dropout_mean", "mse_mean"]]
    print(shown.to_string(index=False), flush=True)
