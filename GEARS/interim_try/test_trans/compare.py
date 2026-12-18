"""Compare completed seed-1 experiments, without choosing models on the test set."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
METRIC = "mse_top20_de_non_dropout"
GROUPS = ["combo_seen0", "combo_seen1", "combo_seen2", "unseen_single"]
SET_METHODS = {"residual_sum", "interaction_only", "output_lowrank"}
BASELINE_NAME = "Saved GEARS (paired)"


def read_run(path, name, historical=False):
    metrics = path / "per_condition_metrics.csv"
    if not metrics.exists():
        return None
    info_path = path / "run_info.json"
    info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}
    if info.get("status") not in (None, "complete", "completed"):
        return None
    frame = pd.read_csv(metrics)
    if frame["condition"].duplicated().any():
        raise ValueError(f"Repeated condition in {metrics}")
    if "seed" in frame and set(frame.seed) != {1}:
        raise ValueError(f"Expected only seed 1 in {metrics}")
    return {"path": path, "name": name, "historical": historical,
            "info": info, "metrics": frame.set_index("condition")}


def main():
    historical = HERE.parent / "results/norman"
    runs = [read_run(historical / "gears_seed1", "Historical GEARS", True),
            read_run(historical / "failed_set_transformer/set_transformer_seed1",
                     "Previous Set Transformer", True)]
    root = HERE / "results"
    if root.exists():
        for path in sorted(root.iterdir()):
            if path.is_dir():
                runs.append(read_run(path, BASELINE_NAME if path.name == "baseline"
                                     else path.name))
    runs = [run for run in runs if run is not None]
    if not runs:
        raise FileNotFoundError("No completed metrics found")
    baseline = next((r for r in runs if r["name"] == BASELINE_NAME), runs[0])
    rows, groups = [], []
    for run in runs:
        frame, info = run["metrics"], run["info"]
        shared = baseline["metrics"].index.intersection(frame.index)
        if len(shared) == 0:
            raise ValueError(f"No shared conditions with baseline: {run['name']}")
        row = {"method": run["name"], "historical": run["historical"],
               "n_conditions": len(frame), "n_paired_conditions": len(shared),
               "condition_set_matches_baseline": set(frame.index) == set(baseline["metrics"].index),
               "best_val_mse_de": info.get("best_val_mse_de", np.nan),
               "best_epoch": info.get("best_epoch", np.nan),
               "elapsed_seconds": info.get("elapsed_seconds", np.nan)}
        for metric in ["mse", "mse_de", "pearson_de", METRIC, "pearson_delta"]:
            if metric in frame:
                row[metric] = frame[metric].mean()
        if METRIC in frame and METRIC in baseline["metrics"]:
            reference = baseline["metrics"].loc[shared, METRIC].mean()
            value = frame.loc[shared, METRIC].mean()
            row["paired_primary_improvement_pct"] = 100 * (reference - value) / reference
        rows.append(row)
        for category in GROUPS:
            subset = frame[frame.category == category]
            group = {"method": run["name"], "category": category, "n_conditions": len(subset)}
            for metric in [METRIC, "mse_de", "mse", "pearson_delta"]:
                if metric in subset:
                    group[metric] = subset[metric].mean()
            groups.append(group)
    comparison = pd.DataFrame(rows)
    subgroup = pd.DataFrame(groups)
    comparison.to_csv(HERE / "comparison.csv", index=False)
    subgroup.to_csv(HERE / "subgroup_comparison.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    if METRIC in subgroup:
        values = subgroup.pivot(index="category", columns="method", values=METRIC)
        values.reindex(GROUPS).plot.bar(ax=axes[0], rot=15)
        axes[0].set(title="Top-20 non-dropout DE MSE by subgroup", ylabel="MSE (lower is better)", xlabel="")
        axes[0].legend(fontsize=7)
    else:
        axes[0].text(.5, .5, "Non-dropout metric unavailable", ha="center")
    if "mse_de" in comparison:
        colors = ["#999999" if x else "#377eb8" for x in comparison.historical]
        axes[1].bar(np.arange(len(comparison)), comparison.mse_de, color=colors)
        axes[1].set_xticks(np.arange(len(comparison)), comparison.method, rotation=25, ha="right")
    axes[1].set(title="Overall top-20 DE MSE", ylabel="MSE (equal weight per condition)")
    if "mse" in comparison:
        colors = ["#999999" if x else "#377eb8" for x in comparison.historical]
        axes[2].bar(np.arange(len(comparison)), comparison.mse, color=colors)
        axes[2].set_xticks(np.arange(len(comparison)), comparison.method,
                          rotation=35, ha="right", fontsize=8)
    axes[2].set(title="Full-gene MSE: check the trade-off", ylabel="MSE (lower is better)")
    fig.suptitle("Norman simulation split, seed 1; historical runs shown separately")
    fig.tight_layout()
    fig.savefig(HERE / "comparison.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    curves = 0
    for run in runs:
        # Old model curves used a different objective; keep only new adapters.
        if run["name"] not in SET_METHODS | {"sum_mlp"}:
            continue
        history = run["path"] / "training_history.csv"
        if history.exists():
            data = pd.read_csv(history)
            if "val_mse_de" in data:
                ax.plot(data["epoch"] if "epoch" in data else np.arange(1, len(data) + 1),
                        data.val_mse_de, label=run["name"])
                curves += 1
    if curves:
        ax.set(xlabel="Epoch", ylabel="Validation top-20 DE MSE",
               title="Frozen-backbone adapters: condition-mean validation")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(HERE / "validation_curves.png", dpi=180)
    plt.close(fig)

    candidates = [row for row in rows if row["method"] in SET_METHODS
                  and pd.notna(row["best_val_mse_de"])]
    chosen = min(candidates, key=lambda row: row["best_val_mse_de"]) if candidates else None
    all_candidates = [row for row in rows if row["method"] in SET_METHODS | {"sum_mlp"}
                      and pd.notna(row["best_val_mse_de"])]
    overall_best = min(all_candidates, key=lambda row: row["best_val_mse_de"]) if all_candidates else None
    base_row = next(row for row in rows if row["method"] == baseline["name"])
    ablation = next((row for row in rows if row["method"] == "sum_mlp"), None)
    lines = ["# Exploratory Set Transformer results", "",
             "Use Norman simulation seed1 only. These exploratory results do not establish consistent gains across splits.",
             "Recommend among residual_sum, interaction_only, and output_lowrank only by minimum validation DE MSE, without using test metrics.",
             "Saved GEARS (paired) uses saved test-condition means from the original checkpoint as a matched reference without retraining; metrics are recomputed by the current code.",
             "The three new methods and sum_mlp freeze original GEARS and fit residuals on training condition means using all-gene MSE, training DE MSE, and a residual penalty, unlike the original single-cell target.",
             "The primary metric is equally condition-weighted Top-20 non-dropout DE MSE; lower is better.", ""]
    if chosen:
        fullgene_change = 100 * (chosen["mse"] - base_row["mse"]) / base_row["mse"]
        lines += [f"Recommend **{chosen['method']}**：validation DE MSE is {chosen['best_val_mse_de']:.6f}；"
                  f"Test primary metric is {chosen[METRIC]:.6f}，improvement relative to the matched baseline is {chosen['paired_primary_improvement_pct']:.2f}%。"]
        if fullgene_change > 0:
            lines += [f"There is a tradeoff: all-gene test MSE increases from {base_row['mse']:.6f} to {chosen['mse']:.6f}"
                      f"（increase {fullgene_change:.2f}%），so not all metrics improve."]
        lines += [""]
    if overall_best:
        lines += [f"Including the no-attention ablation, the overall validation-selected best method is **{overall_best['method']}**"
                  f"（Validation DE MSE {overall_best['best_val_mse_de']:.6f}）。", ""]
    lines += ["| Method | Validation DE MSE | Test DE MSE | Test non-dropout DE MSE | Test all-gene MSE | Primary-metric improvement |",
              "|---|---:|---:|---:|---:|---:|"]
    def fmt(value):
        return f"{value:.6f}" if pd.notna(value) else "—"
    for row in rows:
        improvement = row.get("paired_primary_improvement_pct", np.nan)
        pct = f"{improvement:+.2f}%" if pd.notna(improvement) else "—"
        lines.append(f"| {row['method']} | {fmt(row['best_val_mse_de'])} | "
                     f"{fmt(row.get('mse_de', np.nan))} | {fmt(row.get(METRIC, np.nan))} | "
                     f"{fmt(row.get('mse', np.nan))} | {pct} |")
    lines += ["", "`sum_mlp` is a no-attention ablation with the same frozen backbone and condition-mean target, separating attention from target changes."]
    if chosen and ablation:
        lines += [f"No-attention ablation validation DE MSE is {ablation['best_val_mse_de']:.6f}，"
                  f"Test primary metric is {ablation.get(METRIC, np.nan):.6f}。"]
        if ablation["best_val_mse_de"] <= chosen["best_val_mse_de"]:
            lines += ["The no-attention ablation performs at least as well on validation as the recommended Set Transformer, so these results do not establish an additional attention benefit."]
        else:
            lines += ["The recommended Set Transformer outperforms this ablation on validation, but one split cannot establish consistent attention gains."]
    lines += ["Improvements over the original model combine frozen pretrained checkpoints and changed residual targets, and cannot all be attributed to Set Transformer."]
    lines += ["", f"Improvement uses **{baseline['name']}** as the reference，computed on shared test conditions; positive values indicate lower MSE.",
              "Summary：`comparison.csv`；Groups：`subgroup_comparison.csv`；Comparison plot：`comparison.png`。",
              "See each experiment directory and log for training settings, method descriptions, and per-epoch results.", ""]
    (HERE / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    print(comparison.to_string(index=False))


if __name__ == "__main__":
    main()
