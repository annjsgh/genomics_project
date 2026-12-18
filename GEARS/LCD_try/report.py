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
    overall_finding = ("Neither new architecture improves overall Top20 DE MSE over the additive base or the existing MLP residual."
        if min(state, iterative) >= base and min(state, iterative) >= mlp else
        "Assess overall performance using the subgroup and control comparisons below, not a single split or local subset.")
    lines = ["# Iterative latent-interaction residual experiments", "", "## Results overview", "",
        f"{overall_finding} Top20 DE MSE on all test doubles: Additive + GEARS {base:.6f}，"
        f"existing MLP residual {mlp:.6f}，MLP + additive state {state:.6f}，Iterative residual {iterative:.6f}。",
        f"All-gene MSE values are respectively {mean('all_test_pairs', 'additive_gears', 'mse'):.6f}、"
        f"{mean('all_test_pairs', 'residual_mlp', 'mse'):.6f}、"
        f"{mean('all_test_pairs', 'mlp_state', 'mse'):.6f}、"
        f"{mean('all_test_pairs', 'iterative_residual', 'mse'):.6f}；The new architectures improve on the additive base but not the existing MLP.", "",
        f"Gains mainly occur for seen genes or pairs with both singles observed. On 2/2 Seen, Top20 DE MSE for the base, existing MLP, state MLP, and iterative model is "
        f"respectively {mean('combo_seen2', 'additive_gears'):.6f}、{mean('combo_seen2', 'residual_mlp'):.6f}、"
        f"{mean('combo_seen2', 'mlp_state'):.6f}、{mean('combo_seen2', 'iterative_residual'):.6f}。"
        f"On the Additive-eligible subset, corresponding scores are {mean('additive_subset', 'additive_gears'):.6f}、"
        f"{mean('additive_subset', 'residual_mlp'):.6f}、{mean('additive_subset', 'mlp_state'):.6f}、"
        f"{mean('additive_subset', 'iterative_residual'):.6f}。",
        f"Performance declines for unseen genes: on 1/2 Seen, the iterative model scores {mean('combo_seen1', 'iterative_residual'):.6f}，"
        f"the base scores {mean('combo_seen1', 'additive_gears'):.6f}；on 0/2 Seen the scores are "
        f"{mean('combo_seen0', 'iterative_residual'):.6f} vs {mean('combo_seen0', 'additive_gears'):.6f}。"
        "These results show different behavior for seen and unseen genes; subset gains do not translate into overall improvement.", ""]
    if {"mlp_state_fixed", "iterative_fixed"}.issubset(models):
        lines += [f"Overall Top20 DE MSE is slightly lower for the iterative model than the noniterative state MLP（{iterative:.6f} vs {state:.6f}）。"
            f"Under prespecified fixed configurations, iterative and noniterative scores are {mean('all_test_pairs', 'iterative_fixed'):.6f} and "
            f"{mean('all_test_pairs', 'mlp_state_fixed'):.6f}。"
            "At fixed eta, changing one update to three also changes effective update duration. This control therefore does not isolate the benefit of iteration itself."
            "These are descriptive test comparisons of locked configurations, not statistical significance or causal claims.", ""]
    lines += ["## Experiment and evaluation settings", "",
        "The base is existing Additive + GEARS with frozen GEARS parameters and no GenePT or DepMap.",
        "Reuse existing Additive + GEARS and Existing MLP residual results.",
        "Candidate checkpoints use validation all-gene residual MSE for early stopping. Select main configurations within each split by validation Top20 DE MSE.",
        "The `val all-gene` rows select from the same pool by validation all-gene MSE; `fixed` rows are prespecified paired ablations.",
        "Models and hyperparameters use only the split's training/validation data. Test results are for final evaluation only.",
        "This is an LCD-inspired deterministic iterative latent-interaction network, without diffusion noise, denoising training, or causal-identification guarantees.",
        f"Table values summarize {len(seeds)} splits, reported as mean ± sample SD after equal averaging over conditions within each split.",
        "Pearson and R² use changes from training Control means. Both DE and all-gene versions are retained in CSV files.",
        "Normalized Top20 MSE is model MSE / No-change MSE for the same split and double-perturbation scope, with No-change using training Control mean expression.", ""]
    table_metrics = [("mse_top20_de_non_dropout", "Top20 DE MSE"), ("mse", "All-gene MSE"),
                     ("pearson_delta_top20_de_non_dropout", "Top20 DE Pearson"),
                     ("r2_delta_top20_de_non_dropout", "Top20 DE R²")]
    for scope, title in SCOPES.items():
        frame = summary.loc[summary.scope.eq(scope)].set_index("model").reindex(models)
        lines += [f"## {title}", "", "| Method | " + " | ".join(label for _, label in table_metrics) + " |",
                  "|---|" + "---:|" * len(table_metrics)]
        for model, row in frame.iterrows():
            values = [f"{row[metric + '_mean']:.5f} ± {row[metric + '_std']:.5f}"
                      if row.n_seeds > 0 else "—" for metric, _ in table_metrics]
            lines.append("| " + " | ".join([NAMES.get(model, model)] + values) + " |")
        lines.append("")
    overall = summary.loc[summary.scope.eq("all_test_pairs")].set_index("model")
    baseline = overall.loc["additive_gears", "mse_top20_de_non_dropout_mean"]
    lines += ["## Top20 DE changes relative to the additive base", "",
              "The table describes test results for locked models without reselecting hyperparameters. Relative improvement is 1 − method mean / base mean.", "",
              "| Method | Relative Top20 DE MSE improvement |", "|---|---:|"]
    for model in models:
        if model != "additive_gears":
            improvement = 100 * (1 - overall.loc[model, "mse_top20_de_non_dropout_mean"] / baseline)
            lines.append(f"| {NAMES.get(model, model)} | {improvement:.2f}% |")
    lines += ["", "## Split and test-condition counts", "", "| seed | Train pairs | Validation pairs | Test pairs | Additive subset | 2/2 Seen | 1/2 Seen | 0/2 Seen |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    split = pd.read_csv(LEGACY / "split_counts.csv").set_index("seed")
    for _, row in counts.iterrows():
        seed = int(row.seed)
        values = [seed, int(split.loc[seed, "train"]), int(split.loc[seed, "val"]),
                  *[int(row[s]) for s in SCOPES]]
        # SCOPES order: all pairs, subset, seen2, seen1, seen0.
        lines.append("| " + " | ".join(map(str, values)) + " |")
    lines += ["", "Seen groups follow official GEARS splits. 2/2 Seen does not imply both single perturbations were measured in training.",
        "When singles are missing, residuals may also correct GEARS single-gene prediction errors and cannot all be interpreted as biological non-additivity.",
        "`comparison_each_seed.csv` and `comparison_summary.csv` retain all-gene MSE/Pearson/R² and Top20 DE metrics; `selection_summary.csv` records validation selection for each split.",
        "Main plots show four primary methods. Tables and CSV files retain all selection rules and paired fixed ablations."]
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
