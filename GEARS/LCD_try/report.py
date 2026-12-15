"""Summarize locked LCD-inspired residual results; no fitting or test-label reads."""
import argparse
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
os.environ["MPLCONFIGDIR"] = str(Path(__file__).resolve().parent / "matplotlib_cache")

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
LEGACY = HERE.parent / "additive_residual/report_results"
METRICS = ["mse", "mse_top20_de_non_dropout", "pearson_delta", "r2_delta",
           "pearson_delta_top20_de_non_dropout", "r2_delta_top20_de_non_dropout"]
MAIN = ["additive_gears", "residual_mlp", "mlp_state", "iterative_residual"]
NAMES = {
    "additive_gears": "Additive + GEARS",
    "residual_mlp": "Existing MLP residual",
    "mlp_state": "MLP + additive state (val Top20)",
    "iterative_residual": "Iterative residual (val Top20)",
    "mlp_state_allgene": "MLP + additive state (val all-gene)",
    "iterative_allgene": "Iterative residual (val all-gene)",
    "mlp_state_fixed": "MLP + additive state (fixed)",
    "iterative_fixed": "Iterative residual (fixed)",
}
TICKS = ["Additive +\nGEARS", "Existing MLP\nresidual", "MLP +\nadditive state", "Iterative\nresidual"]
COLORS = ["#24988C", "#D59B47", "#9467BD", "#557CAD"]
SCOPES = {"all_test_pairs": "All test doubles", "additive_subset": "Additive-eligible test doubles",
          "combo_seen2": "2/2 Seen", "combo_seen1": "1/2 Seen", "combo_seen0": "0/2 Seen"}


def validate(conditions):
    required = {"model", "seed", "condition", "category", *METRICS}
    if not required.issubset(conditions):
        raise ValueError(f"Missing metric columns: {sorted(required - set(conditions))}")
    if conditions.empty or conditions.duplicated(["model", "seed", "condition"]).any():
        raise ValueError("Empty or duplicate per-condition metrics")
    if not np.isfinite(conditions[METRICS].to_numpy()).all():
        raise ValueError("Nonfinite evaluation metrics")
    if not set(MAIN).issubset(conditions.model):
        raise ValueError("Expected Additive, existing MLP, state MLP and iterative methods")
    for name in conditions.condition:
        pair = name.split("+")
        if len(pair) != 2 or "ctrl" in pair:
            raise ValueError(f"Expected test doubles only: {name}")
    if not set(conditions.category).issubset({"combo_seen2", "combo_seen1", "combo_seen0"}):
        raise ValueError("Unexpected Seen categories")


def aggregate(conditions):
    validate(conditions)
    old = pd.read_csv(LEGACY / "per_condition_metrics.csv")
    legacy_each = pd.read_csv(LEGACY / "comparison_each_seed.csv")
    models = MAIN + [m for m in NAMES if m not in MAIN and m in set(conditions.model)]
    models += sorted(set(conditions.model) - set(models))
    seeds = sorted(conditions.seed.unique())
    rows, counts = [], []
    for seed in seeds:
        reference = conditions.loc[conditions.seed.eq(seed) & conditions.model.eq("additive_gears")]
        expected = set(reference.condition)
        historical = old.loc[old.seed.eq(seed) & old.model.eq("additive_gears")]
        if expected != set(historical.condition):
            raise ValueError(f"Test-double split changed: seed {seed}")
        category = reference.set_index("condition").category.to_dict()
        subset = set(old.loc[old.seed.eq(seed) & old.model.eq("additive"), "condition"])
        if not subset.issubset(expected):
            raise ValueError("Additive subset is not contained in the test doubles")
        scopes = {"all_test_pairs": expected, "additive_subset": subset,
                  **{c: {p for p in expected if category[p] == c} for c in SCOPES if c.startswith("combo_")}}
        counts.append(dict(seed=seed, **{scope: len(pairs) for scope, pairs in scopes.items()}))
        for model in models:
            frame = conditions.loc[conditions.seed.eq(seed) & conditions.model.eq(model)]
            if set(frame.condition) != expected or frame.set_index("condition").category.to_dict() != category:
                raise ValueError(f"Methods use different conditions/categories: {model}/seed{seed}")
            if model in ["additive_gears", "residual_mlp"]:
                saved = old.loc[old.seed.eq(seed) & old.model.eq(model)].set_index("condition")
                aligned = frame.set_index("condition").reindex(saved.index)
                np.testing.assert_allclose(aligned[METRICS], saved[METRICS], atol=1e-12, rtol=1e-12)
            for scope, pairs in scopes.items():
                part = frame.loc[frame.condition.isin(pairs)]
                complete = bool(pairs) and set(part.condition) == pairs
                rows.append(dict(scope=scope, model=model, seed=seed, complete=complete,
                    n_conditions=len(part), n_expected=len(pairs),
                    **{m: float(part[m].mean()) if complete else np.nan for m in METRICS}))
    each = pd.DataFrame(rows)
    denominator = legacy_each.loc[legacy_each.model.eq("no_change"),
        ["scope", "seed", "mse_top20_de_non_dropout"]].rename(
        columns={"mse_top20_de_non_dropout": "no_change_mse"})
    each = each.merge(denominator, on=["scope", "seed"], validate="many_to_one", how="left")
    if not each.no_change_mse.gt(0).all():
        raise ValueError("Missing/nonpositive matched mean-Control denominator")
    each["normalized_mse"] = each.mse_top20_de_non_dropout / each.no_change_mse
    metrics = METRICS + ["normalized_mse"]
    summary = each.groupby(["scope", "model"])[metrics].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary = summary.join(each.groupby(["scope", "model"]).agg(
        n_seeds=("complete", "sum"), n_seeds_available=("seed", "nunique"),
        n_conditions_min=("n_conditions", "min"), n_conditions_max=("n_conditions", "max")))
    summary = summary.reset_index()
    summary["label"] = summary.model.map(NAMES).fillna(summary.model)
    return each, summary, pd.DataFrame(counts), models, seeds


def plot(summary, output):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    metrics = [("normalized_mse", "Normalized top-20 DE MSE"), ("mse", "All-gene MSE"),
               ("pearson_delta_top20_de_non_dropout", "Top20 DE Pearson r"),
               ("r2_delta_top20_de_non_dropout", "Top20 DE R\u00b2")]
    output.mkdir(exist_ok=True)
    for scope, label in SCOPES.items():
        frame = summary.loc[summary.scope.eq(scope)].set_index("model").reindex(MAIN)
        if frame.n_seeds.isna().any() or not frame.n_seeds.gt(0).all():
            continue
        fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
        for ax, (metric, ylabel) in zip(axes.flat, metrics):
            means = frame[metric + "_mean"].to_numpy()
            sd = frame[metric + "_std"].fillna(0).to_numpy()
            ax.bar(range(len(MAIN)), means, yerr=sd, color=COLORS, width=.65, capsize=3)
            ax.set_xticks(range(len(MAIN)), TICKS, fontsize=8)
            ax.set_ylabel(ylabel)
            ax.set_axisbelow(True)
            ax.grid(axis="y", alpha=.15)
            if metric == "normalized_mse":
                ax.axhline(1, color="#6685CA", linestyle="--", linewidth=1)
                ax.set_ylim(bottom=0)
            elif metric == "mse":
                ax.set_ylim(bottom=0)
            else:
                ax.axhline(0, color="#555555", linewidth=.6)
        fig.suptitle(f"Norman | {label} | mean \u00b1 sample SD")
        for suffix in ["png", "pdf"]:
            fig.savefig(output / f"{scope}.{suffix}", dpi=260, bbox_inches="tight")
        plt.close(fig)


def write_markdown(summary, counts, models, seeds, output):
    indexed = summary.set_index(["scope", "model"])
    def mean(scope, model, metric="mse_top20_de_non_dropout"):
        return float(indexed.loc[(scope, model), metric + "_mean"])
    base, mlp, state, iterative = [mean("all_test_pairs", model) for model in MAIN]
    overall_finding = ("两种新增结构的整体 Top20 DE MSE 均未优于加性基础预测，也未超过原有 MLP residual。"
        if min(state, iterative) >= base and min(state, iterative) >= mlp else
        "新增结构的整体效果需结合下列分组和对照比较，不能只看单个划分或局部子集。")
    lines = ["# 迭代式潜在交互残差实验", "", "## 结果概览", "",
        f"{overall_finding} 全部测试双扰动的 Top20 DE MSE：Additive + GEARS 为 {base:.6f}，"
        f"原有 MLP residual 为 {mlp:.6f}，MLP + additive state 为 {state:.6f}，Iterative residual 为 {iterative:.6f}。",
        f"全基因 MSE 分别为 {mean('all_test_pairs', 'additive_gears', 'mse'):.6f}、"
        f"{mean('all_test_pairs', 'residual_mlp', 'mse'):.6f}、"
        f"{mean('all_test_pairs', 'mlp_state', 'mse'):.6f}、"
        f"{mean('all_test_pairs', 'iterative_residual', 'mse'):.6f}；新增结构虽低于加性基础预测，仍未超过原有 MLP。", "",
        f"改善主要出现在已见基因或单扰动观测齐全的组合：2/2 Seen 的基础预测、原 MLP、state MLP、迭代模型的 Top20 DE MSE "
        f"分别为 {mean('combo_seen2', 'additive_gears'):.6f}、{mean('combo_seen2', 'residual_mlp'):.6f}、"
        f"{mean('combo_seen2', 'mlp_state'):.6f}、{mean('combo_seen2', 'iterative_residual'):.6f}。"
        f"Additive 可用子集上对应为 {mean('additive_subset', 'additive_gears'):.6f}、"
        f"{mean('additive_subset', 'residual_mlp'):.6f}、{mean('additive_subset', 'mlp_state'):.6f}、"
        f"{mean('additive_subset', 'iterative_residual'):.6f}。",
        f"未见基因组合的表现下降：1/2 Seen 中迭代模型为 {mean('combo_seen1', 'iterative_residual'):.6f}，"
        f"基础预测为 {mean('combo_seen1', 'additive_gears'):.6f}；0/2 Seen 中为 "
        f"{mean('combo_seen0', 'iterative_residual'):.6f} 对 {mean('combo_seen0', 'additive_gears'):.6f}。"
        "这些结果体现了已见与未见基因之间的效果差异，局部子集改善没有转化为整体提升。", ""]
    if {"mlp_state_fixed", "iterative_fixed"}.issubset(models):
        lines += [f"迭代模型的整体 Top20 DE MSE 略低于无迭代 state MLP（{iterative:.6f} 对 {state:.6f}）。"
            f"预设固定配置中，迭代与无迭代对应 {mean('all_test_pairs', 'iterative_fixed'):.6f} 和 "
            f"{mean('all_test_pairs', 'mlp_state_fixed'):.6f}。"
            "固定 eta 下由一次更新改为三次更新，也同时改变了有效更新时长，因此这组对照尚不足以单独确认迭代机制的增益。"
            "以上为已锁定方案的描述性测试比较，没有据此作统计显著性或因果证明。", ""]
    lines += ["## 实验与评价设置", "",
        "基础预测为已有 Additive + GEARS，GEARS 参数冻结，不使用 GenePT 或 DepMap。",
        "Additive + GEARS 与 Existing MLP residual 直接复用已有结果。",
        "主方法的候选 checkpoint 按验证集全基因残差 MSE 早停，再在各划分内部按验证 Top20 DE MSE 选择配置。",
        "`val all-gene` 行使用同一候选池按验证全基因 MSE 选配置；`fixed` 行是预先定义的配对消融。",
        "所有模型和超参数仅依赖本划分训练/验证数据，测试结果只用于最终评价。",
        "本模型是 LCD 启发的确定性迭代潜在交互网络；不包含扩散加噪、去噪训练或因果识别保证。",
        f"表中数值是 {len(seeds)} 个划分的均值 ± 样本标准差；每个划分内先对扰动条件等权平均。",
        "Pearson 和 R² 均基于相对训练 Control 均值的表达变化；DE 与全基因版本全部保存在 CSV。",
        "归一化 Top20 MSE 为同一划分、同一双扰动范围的模型 MSE / No-change MSE，后者使用训练 Control 平均表达。", ""]
    table_metrics = [("mse_top20_de_non_dropout", "Top20 DE MSE"), ("mse", "全基因 MSE"),
                     ("pearson_delta_top20_de_non_dropout", "Top20 DE Pearson"),
                     ("r2_delta_top20_de_non_dropout", "Top20 DE R²")]
    for scope, title in SCOPES.items():
        frame = summary.loc[summary.scope.eq(scope)].set_index("model").reindex(models)
        lines += [f"## {title}", "", "| 方法 | " + " | ".join(label for _, label in table_metrics) + " |",
                  "|---|" + "---:|" * len(table_metrics)]
        for model, row in frame.iterrows():
            values = [f"{row[metric + '_mean']:.5f} ± {row[metric + '_std']:.5f}"
                      if row.n_seeds > 0 else "—" for metric, _ in table_metrics]
            lines.append("| " + " | ".join([NAMES.get(model, model)] + values) + " |")
        lines.append("")
    overall = summary.loc[summary.scope.eq("all_test_pairs")].set_index("model")
    baseline = overall.loc["additive_gears", "mse_top20_de_non_dropout_mean"]
    lines += ["## 相对加性基础预测的 Top20 DE 变化", "",
              "下表描述已锁定模型的测试结果，不据此重新选超参数。改善比例为 1 − 方法均值 / 基础预测均值。", "",
              "| 方法 | Top20 DE MSE 相对改善 |", "|---|---:|"]
    for model in models:
        if model != "additive_gears":
            improvement = 100 * (1 - overall.loc[model, "mse_top20_de_non_dropout_mean"] / baseline)
            lines.append(f"| {NAMES.get(model, model)} | {improvement:.2f}% |")
    lines += ["", "## 划分与测试条件数", "", "| seed | Train pairs | Validation pairs | Test pairs | Additive subset | 2/2 Seen | 1/2 Seen | 0/2 Seen |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    split = pd.read_csv(LEGACY / "split_counts.csv").set_index("seed")
    for _, row in counts.iterrows():
        seed = int(row.seed)
        values = [seed, int(split.loc[seed, "train"]), int(split.loc[seed, "val"]),
                  *[int(row[s]) for s in SCOPES]]
        # SCOPES order: all pairs, subset, seen2, seen1, seen0.
        lines.append("| " + " | ".join(map(str, values)) + " |")
    lines += ["", "Seen 分类沿用 GEARS 官方划分；2/2 Seen 不等同于两个训练单扰动观测都齐全。",
        "在缺少单扰动观测时，残差也可能修正 GEARS 单基因基础预测误差，不能全部解释为真实生物学非加性。",
        "`comparison_each_seed.csv` 与 `comparison_summary.csv` 保留全基因 MSE/Pearson/R² 及 Top20 DE 指标；`selection_summary.csv` 记录每个划分的验证选择。",
        "主图只显示四种主方法；全部选择规则与配对固定消融均保留在表格及 CSV 中。"]
    (output / "results_summary_zh.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def report(root=HERE):
    root = Path(root).resolve()
    if root != HERE and not root.is_relative_to(HERE):
        raise ValueError("All report outputs must remain inside LCD_try")
    output = root / "report_results"
    conditions = pd.read_csv(output / "per_condition_metrics.csv")
    each, summary, counts, models, seeds = aggregate(conditions)
    each.to_csv(output / "comparison_each_seed.csv", index=False)
    summary.to_csv(output / "comparison_summary.csv", index=False)
    counts.to_csv(output / "split_counts.csv", index=False)
    pd.DataFrame([dict(model=m, label=NAMES.get(m, m),
        kind="reused_reference" if m in ["additive_gears", "residual_mlp"] else "new_residual",
        main=m in MAIN) for m in models]).to_csv(output / "method_catalog.csv", index=False)
    write_markdown(summary, counts, models, seeds, output)
    plot(summary, output / "figures")
    print(summary.loc[summary.scope.eq("all_test_pairs"),
        ["label", "mse_top20_de_non_dropout_mean", "mse_mean", "pearson_delta_top20_de_non_dropout_mean",
         "r2_delta_top20_de_non_dropout_mean"]].to_string(index=False), flush=True)
    return each, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE)
    report(parser.parse_args().root)
