"""Compare joint-training runs against matched and historical GEARS baselines."""
from pathlib import Path
import json
import pandas as pd

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
METRICS = ["mse", "pearson", "mse_de", "pearson_de", "pearson_delta",
           "mse_top20_de_non_dropout", "pearson_delta_top20_de_non_dropout",
           "frac_opposite_direction_top20_non_dropout", "frac_sigma_below_1_non_dropout"]


def main():
    rows = []
    for seed in range(1, 6):
        frames = {"historical_gears": pd.read_csv(
            BASE / f"results/norman/gears_seed{seed}/per_condition_metrics.csv")}
        settings = []
        for method in ["baseline", "residual_sum", "sum_mlp"]:
            folder = HERE / method / f"seed{seed}"
            info = json.loads((folder / "run_info.json").read_text(encoding="utf-8"))
            if info["status"] != "complete":
                raise ValueError(f"Incomplete run: {folder}")
            settings.append(tuple(info[k] for k in ["seed", "train_seed", "epochs", "batch_size",
                "lr", "weight_decay", "optimizer", "scheduler", "objective", "direction_lambda"]))
            frames[method] = pd.read_csv(folder / "per_condition_metrics.csv")
        if len(set(settings)) != 1:
            raise ValueError(f"Training settings differ across methods for seed{seed}")
        baseline = frames["baseline"]
        for method, frame in frames.items():
            assert set(frame.condition) == set(baseline.condition)
            assert not frame.condition.duplicated().any()
            groups = baseline.set_index("condition").loc[frame.condition, "category"].to_numpy()
            assert (frame.category.to_numpy() == groups).all()
            for category in ["all", *sorted(baseline.category.unique())]:
                selected = frame if category == "all" else frame[frame.category == category]
                row = dict(seed=seed, model=method, category=category, n_conditions=len(selected))
                row.update({m: float(selected[m].mean()) for m in METRICS})
                rows.append(row)
    result = pd.DataFrame(rows)
    reference = result[result.model == "baseline"].set_index(["seed", "category"])
    metric = "mse_top20_de_non_dropout"
    result["non_dropout_mse_improvement_vs_retrained_gears_pct"] = [
        100 * (1 - row[metric] / reference.loc[(row["seed"], row["category"]), metric])
        for row in rows]
    result.to_csv(HERE / "comparison_each_seed.csv", index=False)
    summary = result.groupby(["model", "category"])[METRICS + [
        "non_dropout_mse_improvement_vs_retrained_gears_pct"]].agg(["mean", "std"])
    summary.columns = [f"{m}_{stat}" for m, stat in summary.columns]
    summary.to_csv(HERE / "comparison_summary.csv")
    print(result[result.category == "all"].to_string(index=False))


if __name__ == "__main__":
    main()
