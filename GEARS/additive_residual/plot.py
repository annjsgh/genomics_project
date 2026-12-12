"""Bar charts from the complete comparison table, without changing any metrics."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import HERE


def plot(summary):
    # Imported here so report.py can also call this function without a circular import.
    from report import NAMES, ORDER
    output = HERE / "report_results"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False})
    metrics = [("mse_top20_de_non_dropout", "Top-20 DE MSE"), ("mse", "All-gene MSE"),
               ("pearson_delta_top20_de_non_dropout", "DE Pearson (change from Control)"),
               ("r2_delta_top20_de_non_dropout", "DE R² (change from Control)")]
    for scope, title in [("all_test_pairs", "All test pairs"), ("additive_subset", "Additive-eligible subset"),
                         ("combo_seen2", "2/2 Seen"), ("combo_seen1", "1/2 Seen"), ("combo_seen0", "0/2 Seen")]:
        frame = summary.loc[summary.scope.eq(scope)].set_index("model").reindex(ORDER)
        frame = frame.loc[frame.n_seeds.gt(0)]
        labels = [NAMES[m] + (" [1 split]" if row.n_seeds == 1 else "") for m, row in frame.iterrows()]
        colors = ["#557CAD" if m.startswith("residual_") else "#24988C" if m == "additive_gears"
                  else "#C54459" if m == "gears" else "#AAAAAA" for m in frame.index]
        fig, axes = plt.subplots(2, 2, figsize=(16, 14), layout="constrained")
        for ax, (metric, xlabel) in zip(axes.flat, metrics):
            mean = frame[metric + "_mean"].to_numpy()
            sd = frame[metric + "_std"].fillna(0).to_numpy()
            ax.barh(np.arange(len(frame)), mean, xerr=sd, height=.7, capsize=2, color=colors)
            ax.set_yticks(range(len(frame)), labels, fontsize=7)
            ax.invert_yaxis()
            ax.set_xlabel(xlabel)
            ax.axvline(0, color="#555555", linewidth=.6)
            ax.set_axisbelow(True)
            ax.grid(axis="x", alpha=.15)
            if "mse" in metric:
                ax.set_xlim(left=0)
        fig.suptitle(f"Norman | {title} | mean ± sample SD")
        for suffix in ["png", "pdf"]:
            fig.savefig(output / f"{scope}.{suffix}", dpi=240, bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    plot(pd.read_csv(HERE / "report_results/comparison_summary.csv"))
