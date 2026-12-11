"""Save paired overall/subgroup metrics and mean/std across the five splits."""
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
METRICS = ["mse", "pearson", "mse_de", "pearson_de", "pearson_delta",
           "mse_top20_de_non_dropout", "pearson_delta_top20_de_non_dropout"]


def main():
    rows = []
    for seed in range(1, 6):
        baseline = pd.read_csv(HERE.parent / f"results/norman/gears_seed{seed}/per_condition_metrics.csv")
        frames = {"gears": baseline}
        for method in ["residual_sum", "sum_mlp"]:
            frame = pd.read_csv(HERE / method / f"seed{seed}/per_condition_metrics.csv")
            assert set(frame.condition) == set(baseline.condition)
            expected = baseline.set_index("condition").loc[frame.condition, "category"].to_numpy()
            assert (frame.category.to_numpy() == expected).all()
            frames[method] = frame
        for method, frame in frames.items():
            for category in ["all", *sorted(baseline.category.unique())]:
                selected = frame if category == "all" else frame[frame.category == category]
                row = dict(seed=seed, model=method, category=category, n_conditions=len(selected))
                row.update({m: float(selected[m].mean()) for m in METRICS})
                rows.append(row)
    result = pd.DataFrame(rows)
    reference = result[result.model == "gears"].set_index(["seed", "category"])
    metric = "mse_top20_de_non_dropout"
    result["non_dropout_mse_improvement_pct"] = [
        100 * (1 - row[metric] / reference.loc[(row["seed"], row["category"]), metric])
        for row in rows]
    result.to_csv(HERE / "comparison_each_seed.csv", index=False)
    summary = result.groupby(["model", "category"])[METRICS + ["non_dropout_mse_improvement_pct"]].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary.to_csv(HERE / "comparison_summary.csv")
    print(result[result.category == "all"].to_string(index=False))


if __name__ == "__main__":
    main()
