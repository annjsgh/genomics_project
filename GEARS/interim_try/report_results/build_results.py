"""Recompute report metrics from saved predictions without retraining models."""
import json
from pathlib import Path
import pickle

import h5py
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import r2_score

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ROOT = BASE.parent
RESULTS = BASE / "results/norman"
DATA = BASE / "demo/data/norman"
METRICS = ["mse", "mse_de", "mse_top20_de_non_dropout", "pearson_delta_top20_de",
           "r2_delta_top20_de", "pearson_delta_top20_de_non_dropout",
           "r2_delta_top20_de_non_dropout"]
NAMES = {
    "gears": "Original GEARS", "no_change": "No-change", "additive": "Additive",
    "frozen_sab": "Frozen SAB", "frozen_mlp": "Frozen MLP", "replacement_sab": "Replacement SAB",
    "joint_gears": "GEARS", "joint_sab": "Joint SAB", "joint_mlp": "Joint MLP",
}


def metadata():
    with h5py.File(DATA / "perturb_processed.h5ad", "r") as f:
        def column(group, name):
            ds = f[f"{group}/{name}"]
            if "categories" in ds.attrs:
                return f[ds.attrs["categories"]].asstr()[:][ds[:]]
            return ds.asstr()[:]
        condition = column("obs", "condition")
        full = column("obs", "condition_name")
        genes, ids = column("var", "gene_name"), column("var", "gene_id")
        X = sparse.csr_matrix((f["X/data"][:], f["X/indices"][:], f["X/indptr"][:]),
                              shape=tuple(f["X"].attrs["shape"]))
        # Match GEARS' sparse float32 mean, then use float64 for the new R² scores.
        ctrl = np.asarray(X[condition == "ctrl"].mean(0)).ravel().astype(np.float64)
        id_to_idx = dict(zip(ids, range(len(ids))))
        full_of = dict(zip(condition, full))
        nd, de = {}, {}
        for p in set(condition) - {"ctrl"}:
            nd[p] = [id_to_idx[g] for g in f[f"uns/top_non_dropout_de_20/{full_of[p]}"].asstr()[:]]
            de[p] = [id_to_idx[g] for g in f[f"uns/rank_genes_groups_cov_all/{full_of[p]}"].asstr()[:20]]
        truth_means = {p: np.asarray(X[condition == p].mean(0)).ravel() for p in nd}
    return genes, ctrl, nd, de, truth_means


def correlation(pred, truth):
    # Follow the existing implementation's convention for undefined Pearson.
    if np.ptp(pred) == 0 or np.ptp(truth) == 0:
        return 0.0
    return float(np.corrcoef(pred, truth)[0, 1])


def load_run(path, model, seed, meta):
    genes, ctrl, nd, de, truth_means = meta
    table = pd.read_csv(path / "per_condition_metrics.csv").set_index("condition")
    if table.index.duplicated().any():
        raise ValueError(f"Duplicate conditions: {path}")
    if not table["seed"].eq(seed).all():
        raise ValueError(f"Incorrect saved seed labels: {path}")
    rows = []
    # Local trans outputs store gene names as an object array.
    with np.load(path / "condition_means.npz", allow_pickle=True) as saved:
        np.testing.assert_array_equal(saved["gene_names"], genes)
        conditions = saved["conditions"].astype(str)
        if len(set(conditions)) != len(conditions) or set(conditions) != set(table.index):
            raise ValueError(f"Condition mismatch: {path}")
        for p, pred, truth in zip(conditions, saved["pred_mean"], saved["truth_mean"]):
            pred, truth = np.asarray(pred, dtype=np.float64), np.asarray(truth, dtype=np.float64)
            np.testing.assert_allclose(truth, truth_means[p], atol=1e-5, rtol=1e-5,
                                       err_msg=f"True mean differs from dataset: {path}/{p}")
            if not (np.isfinite(pred).all() and np.isfinite(truth).all()):
                raise ValueError(f"Nonfinite saved expression: {path}/{p}")
            d, n = de[p], nd[p]
            dp, dt = pred - ctrl, truth - ctrl
            if np.ptp(dt[n]) == 0 or np.ptp(dt[d]) == 0:
                raise ValueError(f"Undefined top-DE R²: {path}/{p}")
            row = dict(model=model, seed=seed, condition=p, category=table.loc[p, "category"],
                mse=float(np.mean((pred - truth) ** 2)),
                mse_de=float(np.mean((pred[d] - truth[d]) ** 2)),
                mse_top20_de_non_dropout=float(np.mean((pred[n] - truth[n]) ** 2)),
                pearson_delta_top20_de=correlation(dp[d], dt[d]),
                r2_delta_top20_de=float(r2_score(dt[d], dp[d])),
                pearson_delta_top20_de_non_dropout=correlation(dp[n], dt[n]),
                r2_delta_top20_de_non_dropout=float(r2_score(dt[n], dp[n])))
            for key in ["mse", "mse_de", "mse_top20_de_non_dropout",
                        "pearson_delta_top20_de_non_dropout"]:
                np.testing.assert_allclose(row[key], table.loc[p, key], atol=2e-6, rtol=2e-4,
                                           err_msg=f"{model} seed{seed} {p} {key}")
            if "r2_delta_top20_de_non_dropout" in table:
                np.testing.assert_allclose(row["r2_delta_top20_de_non_dropout"],
                    table.loc[p, "r2_delta_top20_de_non_dropout"], atol=1e-5, rtol=1e-4)
            rows.append(row)
    return pd.DataFrame(rows)


def complete_joint():
    """Freeze the set of complete inputs once at the start of this snapshot."""
    completed, status = {}, []
    for model, folder in [("joint_gears", "baseline"), ("joint_sab", "residual_sum"),
                          ("joint_mlp", "sum_mlp")]:
        completed[model] = []
        for seed in range(1, 6):
            path = BASE / "trans/joint" / folder / f"seed{seed}"
            info = json.loads((path / "run_info.json").read_text(encoding="utf-8")) if (path / "run_info.json").exists() else {}
            done = (info.get("status") == "complete" and
                    (path / "per_condition_metrics.csv").is_file() and
                    (path / "condition_means.npz").is_file())
            status.append(dict(model=model, seed=seed, status=info.get("status", "not_started"),
                               included=done, path=str(path.relative_to(ROOT))))
            if done:
                completed[model].append(seed)
    return completed, status


def check_pairs(left, right):
    if set(left.condition) != set(right.condition):
        raise ValueError("Paired evaluation has different test conditions")
    a, b = left.set_index("condition"), right.set_index("condition")
    if not a.category.equals(b.loc[a.index, "category"]):
        raise ValueError("Paired category mismatch")


def build():
    completed, status = complete_joint()
    meta = metadata()
    frames, sources = [], []
    def add(path, model, seed):
        frame = load_run(path, model, seed, meta)
        frames.append(frame)
        sources.append(dict(model=model, seed=seed, path=str(path.relative_to(ROOT)),
                            n_conditions=len(frame)))
    for seed in range(1, 6):
        for model, folder in [("gears", "gears"), ("no_change", "no_perturb"), ("additive", "additive")]:
            add(RESULTS / f"{folder}_seed{seed}", model, seed)
        for model, folder in [("frozen_sab", "residual_sum"), ("frozen_mlp", "sum_mlp")]:
            add(BASE / "trans" / folder / f"seed{seed}", model, seed)
        with (DATA / f"splits/norman_simulation_{seed}_0.75.pkl").open("rb") as f:
            split = pickle.load(f)
        assert "ctrl" in split["train"]
        original_conditions = set(frames[-5].condition)
        assert original_conditions == set(split["test"]) - {"ctrl"}
    add(RESULTS / "failed_set_transformer/set_transformer_seed1", "replacement_sab", 1)
    for model, folder in [("joint_gears", "baseline"), ("joint_sab", "residual_sum"), ("joint_mlp", "sum_mlp")]:
        for seed in completed[model]:
            add(BASE / "trans/joint" / folder / f"seed{seed}", model, seed)
    conditions = pd.concat(frames, ignore_index=True)
    conditions.to_csv(HERE / "recomputed_per_condition.csv", index=False)
    pd.DataFrame(status).to_csv(HERE / "joint_run_status.csv", index=False)

    by_seed = []
    def aggregate(scope, model, seed, frame):
        row = dict(scope=scope, model=model, seed=seed, n_conditions=len(frame))
        row.update({metric: float(frame[metric].mean()) for metric in METRICS})
        by_seed.append(row)
    for (model, seed), frame in conditions.groupby(["model", "seed"]):
        if model != "additive":
            aggregate("full_test", model, seed, frame)
    coverage = []
    for seed in range(1, 6):
        additive = conditions[(conditions.model == "additive") & (conditions.seed == seed)]
        eligible = set(additive.condition)
        # Independently check both training singles and held-out combination status.
        with (DATA / f"splits/norman_simulation_{seed}_0.75.pkl").open("rb") as f:
            split = pickle.load(f)
        valid = set()
        train = set(split["train"])
        for p in split["test"]:
            genes = p.split("+")
            if len(genes) == 2 and "ctrl" not in genes and all(
                    f"{g}+ctrl" in train or f"ctrl+{g}" in train for g in genes):
                valid.add(p)
        assert valid == eligible
        coverage.append(dict(seed=seed, n_eligible=len(eligible)))
        for model in ["no_change", "gears", "additive", "joint_gears", "joint_sab", "joint_mlp",
                      "frozen_sab", "frozen_mlp", "replacement_sab"]:
            selected = conditions[(conditions.model == model) & (conditions.seed == seed)
                                  & conditions.condition.isin(eligible)]
            if selected.empty:
                continue  # A joint run may still be incomplete in an earlier snapshot.
            check_pairs(additive, selected)
            aggregate("matched_baselines", model, seed, selected)
        for model in ["no_change", "frozen_sab", "frozen_mlp"]:
            check_pairs(conditions[(conditions.model == "gears") & (conditions.seed == seed)],
                        conditions[(conditions.model == model) & (conditions.seed == seed)])
    joint_pairs = {}
    for model in ["joint_sab", "joint_mlp"]:
        seeds = sorted(set(completed["joint_gears"]) & set(completed[model]))
        joint_pairs[model] = seeds
        for seed in seeds:
            control = conditions[(conditions.model == "joint_gears") & (conditions.seed == seed)]
            frame = conditions[(conditions.model == model) & (conditions.seed == seed)]
            check_pairs(control, frame)
            for name, selected in [("joint_gears", control), (model, frame)]:
                aggregate(f"{model}_paired", name, seed, selected)
    common = sorted(set(completed["joint_gears"]) & set(completed["joint_sab"]) & set(completed["joint_mlp"]))
    for model in ["joint_gears", "joint_sab", "joint_mlp"]:
        for seed in common:
            aggregate("joint_common", model, seed,
                      conditions[(conditions.model == model) & (conditions.seed == seed)])
    seeds = pd.DataFrame(by_seed)
    seeds.to_csv(HERE / "metrics_by_seed.csv", index=False)
    summary = seeds.groupby(["scope", "model"])[METRICS].agg(["mean", "std"])
    summary.columns = [f"{m}_{stat}" for m, stat in summary.columns]
    summary = summary.join(seeds.groupby(["scope", "model"]).seed.nunique().rename("n_seeds"))
    summary.to_csv(HERE / "metrics_summary.csv")
    # Additive is incomplete within combo_seen2; do not label its subset mean
    # as a complete-category score. Its eligible results remain in matched_baselines.
    complete_categories = conditions[conditions.model != "additive"]
    category_by_seed = complete_categories.groupby(["model", "seed", "category"])[METRICS].mean()
    category_by_seed = category_by_seed.join(
        complete_categories.groupby(["model", "seed", "category"]).size().rename("n_conditions"))
    category_by_seed.to_csv(HERE / "category_metrics_by_seed.csv")
    category_stats = category_by_seed.reset_index().groupby(["model", "category"])[METRICS].agg(["mean", "std"])
    category_stats.columns = [f"{metric}_{stat}" for metric, stat in category_stats.columns]
    category_stats = category_stats.join(
        category_by_seed.reset_index().groupby(["model", "category"]).seed.nunique().rename("n_seeds"))
    category_stats.to_csv(HERE / "category_metrics_summary.csv")
    joint = conditions[conditions.model.isin(["joint_gears", "joint_sab", "joint_mlp"])]
    by_category = joint.groupby(["model", "seed", "category"])[METRICS].mean()
    by_category = by_category.join(joint.groupby(["model", "seed", "category"]).size().rename("n_conditions"))
    by_category.to_csv(HERE / "joint_by_category_and_seed.csv")
    category_summary = by_category.reset_index().groupby(["model", "category"])[METRICS].agg(["mean", "std"])
    category_summary.columns = [f"{metric}_{stat}" for metric, stat in category_summary.columns]
    category_summary.to_csv(HERE / "joint_category_summary.csv")
    info = dict(sources=sources, joint_completed=completed, joint_paired_seeds=joint_pairs,
                joint_common_seeds=common, additive_coverage=coverage,
                top20_list="uns/top_non_dropout_de_20", primary_metric="mse_top20_de_non_dropout",
                delta_reference="mean of all ctrl cells (ctrl is in training for every split)",
                r2_definition="sklearn r2_score(true_delta, predicted_delta) across genes per condition; not Pearson squared",
                aggregation="equal condition weights within seed, equal seed weights across splits; sample SD",
                normalized_mse_definition="per-seed mean Top20 DE MSE divided by No-change on the same conditions; then mean and sample SD across seeds",
                input_policy="only status=complete and saved predictions; no retraining, no changed existing results")
    (HERE / "report_inputs.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(summary[["n_seeds", "mse_mean", "mse_top20_de_non_dropout_mean",
                   "pearson_delta_top20_de_non_dropout_mean", "r2_delta_top20_de_non_dropout_mean"]].to_string())
    return seeds, summary, info


def changes(seeds, info):
    rows = []
    full = seeds[seeds.scope == "full_test"].set_index(["model", "seed"])
    for model in ["frozen_sab", "frozen_mlp", "replacement_sab"]:
        for seed in full.loc[model].index:
            for metric in ["mse", "mse_top20_de_non_dropout"]:
                rows.append(dict(group="frozen" if model != "replacement_sab" else "replacement",
                    model=model, seed=seed, metric=metric,
                    ratio=float(full.loc[(model, seed), metric] / full.loc[("gears", seed), metric])))
    for model, valid_seeds in info["joint_paired_seeds"].items():
        for seed in valid_seeds:
            for metric in ["mse", "mse_top20_de_non_dropout"]:
                rows.append(dict(group="joint", model=model, seed=seed, metric=metric,
                    ratio=float(full.loc[(model, seed), metric] / full.loc[("joint_gears", seed), metric])))
    ratios = pd.DataFrame(rows)
    ratios["improvement_pct"] = 100 * (1 - ratios.ratio)
    ratios.to_csv(HERE / "paired_changes_by_seed.csv", index=False)
    return ratios


def baseline_display(seeds):
    """Show both scopes; incomplete full-test Additive metrics stay missing."""
    rows = []
    for seed in range(1, 6):
        total = int(seeds.loc[(seeds.scope == "full_test") & (seeds.model == "gears")
                             & (seeds.seed == seed), "n_conditions"].iloc[0])
        available = int(seeds.loc[(seeds.scope == "matched_baselines") & (seeds.model == "additive")
                                 & (seeds.seed == seed), "n_conditions"].iloc[0])
        for scope in ["full_test", "matched_baselines"]:
            for model in ["no_change", "gears", "additive"]:
                if scope == "full_test" and model == "additive":
                    # A subset mean is not an estimate for the complete test set.
                    rows.append(dict(scope=scope, model=model, seed=seed,
                        n_conditions=total, n_available=available,
                        **{metric: np.nan for metric in METRICS}))
                else:
                    selected = seeds.loc[(seeds.scope == scope) & (seeds.model == model)
                                         & (seeds.seed == seed)].iloc[0].to_dict()
                    selected["n_available"] = selected["n_conditions"]
                    rows.append(selected)
    display = pd.DataFrame(rows)
    display.to_csv(HERE / "baseline_display_by_seed.csv", index=False)
    return display


def normalized_mse(seeds):
    """Normalize only after averaging the identical conditions within each split."""
    metric = "mse_top20_de_non_dropout"
    overall = seeds.loc[seeds.scope.isin(["full_test", "matched_baselines"]),
                        ["scope", "model", "seed", "n_conditions", metric]].copy()
    overall["category"] = "all"
    categories = pd.read_csv(HERE / "category_metrics_by_seed.csv")
    categories["scope"] = "test_category"
    rows = pd.concat([overall, categories[overall.columns]], ignore_index=True)
    keys = ["scope", "seed", "category"]
    reference = rows.loc[rows.model == "no_change", keys + [metric, "n_conditions"]].rename(
        columns={metric: "no_change_mse", "n_conditions": "reference_n_conditions"})
    rows = rows.merge(reference, on=keys, how="left", validate="many_to_one")
    if not (rows.n_conditions.eq(rows.reference_n_conditions).all()
            and np.isfinite(rows[metric]).all()
            and np.isfinite(rows.no_change_mse).all()
            and rows.no_change_mse.gt(0).all()):
        raise ValueError("No-change normalization requires the same conditions and a positive denominator")
    rows["normalized_mse"] = rows[metric] / rows.no_change_mse
    rows = rows.drop(columns="reference_n_conditions")
    rows.to_csv(HERE / "normalized_mse_by_seed.csv", index=False)
    summary = rows.groupby(["scope", "model", "category"]).agg(
        n_seeds=("seed", "nunique"), normalized_mse_mean=("normalized_mse", "mean"),
        normalized_mse_sd=("normalized_mse", "std"))
    summary.to_csv(HERE / "normalized_mse_summary.csv")
    return rows


def plot(normalized):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 7), sharey="row")
    colors = {"gears": "#C54459", "joint_gears": "#8D3543", "additive": "#24988C",
              "joint_sab": "#557CAD", "joint_mlp": "#D59B47",
              "frozen_sab": "#557CAD", "frozen_mlp": "#D59B47"}
    labels = NAMES
    category_order = ["combo_seen2", "combo_seen1", "combo_seen0"]
    groups = [(["joint_gears", "joint_sab", "joint_mlp"], list(range(1, 6)), "Joint residual", "A", "C"),
              (["gears", "frozen_sab", "frozen_mlp"], list(range(1, 6)), "Frozen residual", "B", "D")]

    def values_for(scope, model, valid_seeds, category="all"):
        selected = normalized.loc[(normalized.scope == scope) & (normalized.model == model)
                                  & normalized.seed.isin(valid_seeds) & (normalized.category == category)]
        if sorted(selected.seed) != valid_seeds:
            raise ValueError(f"Missing normalized comparison: {scope}/{model}/{category}")
        return selected.normalized_mse.to_numpy()

    def point(ax, x, values, color, label=None):
        ax.errorbar(x, values.mean(), yerr=values.std(ddof=1) if len(values) > 1 else None,
                    fmt="o", color=color, markersize=4.5, capsize=3, linewidth=1.1, label=label)

    for col, (models, valid_seeds, title, top_letter, bottom_letter) in enumerate(groups):
        top, bottom = axes[:, col]
        for ax in [top, bottom]:
            ax.axhline(1, color="#6685CA", linestyle="--", linewidth=1)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#EEEEEE", linewidth=.6)
        offsets = np.linspace(-.24, .24, len(models))
        for offset, model in zip(offsets, models):
            for x, category in enumerate(category_order):
                point(top, x + offset, values_for("test_category", model, valid_seeds, category),
                      colors[model], labels[model] if x == 0 else None)
        top.set_xticks(range(3), ["0 unseen of 2", "1 unseen of 2", "2 unseen of 2"], fontsize=9)
        top.set_xlim(-.55, 2.55)
        top.set_title(f"{top_letter}  {title}: all test doubles", fontsize=11, loc="left")
        top.legend(fontsize=8, frameon=False, loc="upper left", ncol=2,
                   handletextpad=.3, columnspacing=.8)

        matched_models = [models[0], "additive", *models[1:]]
        for x, model in enumerate(matched_models):
            point(bottom, x, values_for("matched_baselines", model, valid_seeds), colors[model])
        short_labels = {"gears": "Original\nGEARS", "joint_gears": "GEARS", "additive": "Additive",
                        "joint_sab": "Joint\nSAB",
                        "joint_mlp": "Joint\nMLP", "frozen_sab": "Frozen\nSAB", "frozen_mlp": "Frozen\nMLP"}
        bottom.set_xticks(range(len(matched_models)), [short_labels[m] for m in matched_models], fontsize=9)
        bottom.set_xlim(-.55, len(matched_models) - .45)
        seed_text = "seeds 1–5"
        bottom.set_title(f"{bottom_letter}  {title}: Additive-eligible subset", fontsize=10, loc="left")
        bottom.set_xlabel(seed_text, fontsize=9)
        top.text(.98, .97, seed_text, transform=top.transAxes, ha="right", va="top", fontsize=8)

    for row_index, row in enumerate(axes):
        ymax = max(1.3 if row_index == 0 else 1.12,
                   max(ax.get_ylim()[1] for ax in row) * 1.06)
        for ax in row:
            ax.set_ylim(0, ymax)
        row[0].set_ylabel("Normalized MSE of top-20 DE genes\n(model / No-change; lower is better)")
    axes[0, 1].text(2.48, 1.015, "No-change = 1", ha="right", color="#6685CA", fontsize=8)
    fig.suptitle("Norman | Normalized top-20 DE MSE | mean ± sample SD", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, .95), h_pad=2.3, w_pad=1.6)
    fig.savefig(HERE / "preliminary_results_combined.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def report(seeds, summary, ratios, info):
    primary = "mse_top20_de_non_dropout"
    pearson = "pearson_delta_top20_de_non_dropout"
    r2 = "r2_delta_top20_de_non_dropout"

    def mean(scope, model, metric):
        return float(summary.loc[(scope, model), metric + "_mean"])

    def full(model, metric):
        return mean("full_test", model, metric)

    def seed_value(model, seed, metric):
        return float(seeds.loc[(seeds.scope == "full_test") & (seeds.model == model)
                               & (seeds.seed == seed), metric].iloc[0])

    def improvement(model):
        return float(ratios.loc[(ratios.model == model) & (ratios.metric == primary),
                               "improvement_pct"].mean())

    def evaluation_table(number, title, models):
        lines.extend(["", f"**表{number} {title}：MSE 与 Top20 DE 基因表达变化的 Pearson 相关系数、决定系数 $R^2$**", "",
            "| 评价范围 | 方法 | 全基因 MSE ↓ | Top20 DE MSE ↓ | Pearson 相关系数 $r$ ↑ | 决定系数 $R^2$ ↑ |",
            "|---|---|---:|---:|---:|---:|"])
        for scope, label in [("full_test", "全部测试条件"), ("matched_baselines", "Additive 可用子集")]:
            for model, name in models:
                lines.append(f"| {label} | {name} | {mean(scope, model, 'mse'):.5f} | "
                             f"{mean(scope, model, primary):.4f} | {mean(scope, model, pearson):.4f} | "
                             f"{mean(scope, model, r2):.4f} |")

    if not all(info["joint_completed"][m] == list(range(1, 6))
               for m in ["joint_gears", "joint_sab", "joint_mlp"]):
        raise ValueError("This complete-results report requires all five joint splits")

    lines = ["# 初步结果分析", "",
        "使用 Norman 的现有 simulation 划分。基线、联合训练与冻结适配均采用 seed1–5。"
        "指标先按条件平均表达计算，再对条件、划分依次等权平均。Top20 DE 使用数据中的 top_non_dropout_de_20 列表。"
        "对这20个基因，以扰动平均表达减去训练对照均值得到表达变化，计算 **Pearson 相关系数 $r$** 和 **决定系数 $R^2$**；"
        "$R^2$ 不是 Pearson 的平方。表格均保留原始 MSE，归一化仅用于图1。", "",
        "## 1. 三种基线的表现", "",
        f"在全部测试条件上，Original GEARS 的平均 Top20 DE MSE 为 **{full('gears', primary):.4f}**，"
        f"低于 No-change 的 **{full('no_change', primary):.4f}**，说明扰动信息有助于减少关键基因的预测误差。", "",
        "Additive 仅适用于训练集中同时存在两个对应单扰动的测试组合，五个划分的可用组合数为 "
        + "、".join(str(x["n_eligible"]) for x in info["additive_coverage"])
        + "。表1同时展示完整测试集与这一可用子集；Additive 无法覆盖完整测试集，相关单元格留空。", "",
        "**表1 三种基线：Top20 DE MSE、表达变化的 Pearson 相关系数与决定系数 $R^2$**", "",
        "| 评价范围 | 方法 | Top20 DE MSE ↓ | Pearson 相关系数 $r$ ↑ | 决定系数 $R^2$ ↑ |",
        "|---|---|---:|---:|---:|"]
    for scope, label in [("full_test", "全部测试条件"), ("matched_baselines", "Additive 可用子集")]:
        for model, name in [("gears", "Original GEARS"), ("no_change", "No-change"), ("additive", "Additive")]:
            if scope == "full_test" and model == "additive":
                lines.append(f"| {label} | {name} |  |  |  |")
            else:
                lines.append(f"| {label} | {name} | {mean(scope, model, primary):.4f} | "
                             f"{mean(scope, model, pearson):.4f} | {mean(scope, model, r2):.4f} |")
    lines += ["",
        "在相同可用子集上，Additive 的 MSE 最低，Pearson 相关系数和 $R^2$ 最高。"
        "这说明部分已见单扰动的组合可以用加性效应较好地预测，但结论不能推广到缺少训练单扰动的测试条件。", "",
        "## 2. 新方法及与基线的比较", "",
        "图1参照所给 GEARS Fig.2 的点图形式，将 Top20 DE MSE 除以 **同一 seed、同一评价范围的 No-change MSE**，"
        "再计算划分间的均值与样本标准差。No-change 的归一化值固定为1，越低越好：", "",
        r"\[",
        r"\widetilde{\mathrm{MSE}}_{s,c}^{(m)}"
        r"=\frac{\mathrm{MSE}_{s,c}^{(m)}}{\mathrm{MSE}_{s,c}^{(\mathrm{No\text{-}change})}}.",
        r"\]", "",
        "图1A–B沿用代码的 combo_seen2、combo_seen1、combo_seen0 分类，分别对应双扰动中0、1、2个未见基因；"
        "图1C–D使用相同的 Additive 可用子集，分别比较残差方法与基线。Additive 不覆盖完整类别，故不在图1A–B中绘制。", "",
        "### 2.1 用 Set Transformer 替代求和", "",
        "以两层 SAB 和 PMA 替代扰动 embedding 的直接求和，保留 GEARS 后续结构并联合训练。"
        f"在已有实验中，Top20 DE MSE 从 Original GEARS 的 {seed_value('gears', 1, primary):.4f} "
        f"升至 {seed_value('replacement_sab', 1, primary):.4f}，Pearson 相关系数从 "
        f"{seed_value('gears', 1, pearson):.4f} 降至 {seed_value('replacement_sab', 1, pearson):.4f}，"
        f"$R^2$ 从 {seed_value('gears', 1, r2):.4f} 降至 {seed_value('replacement_sab', 1, r2):.4f}。"
        f"全基因 MSE 虽从 {seed_value('gears', 1, 'mse'):.5f} 降至 {seed_value('replacement_sab', 1, 'mse'):.5f}，"
        "主要 DE 指标仍变差。", "",
        "### 2.2 保留求和的残差联合训练（不冻结）", "",
        "保留原求和，加上单层 SAB 的求和池化残差；MLP 对照对各基因独立变换后求和，不使用 attention。"
        "GEARS 主体与新增模块从随机初始化共同训练，三组均训练15轮并使用原 GEARS 单细胞损失。"
        "以 GEARS（同流程对照）检验新增结构的作用；表2和图1A、C展示结果。"]
    evaluation_table(2, "联合训练", [("joint_gears", "GEARS（同流程对照）"),
                                   ("joint_sab", "联合 SAB 残差"), ("joint_mlp", "联合 MLP 残差")])
    sab_pairs = ratios[(ratios.model == "joint_sab") & (ratios.metric == primary)]
    mlp_pairs = ratios[(ratios.model == "joint_mlp") & (ratios.metric == primary)]
    lines += ["",
        f"按各划分相对 GEARS（同流程对照）的变化率再平均，SAB 和 MLP 的 DE MSE 分别升高 "
        f"**{abs(improvement('joint_sab')):.1f}%** 和 **{abs(improvement('joint_mlp')):.1f}%**，"
        f"仅 {int(sab_pairs.improvement_pct.gt(0).sum())}/5 和 {int(mlp_pairs.improvement_pct.gt(0).sum())}/5 个划分改善。"
        "SAB 仅在 combo_seen2 类别上略有改善；MLP 的 Pearson 相关系数提高，但 DE MSE 和 $R^2$ 变差。"
        "在 Additive 可用子集上，两者的 DE MSE 均低于 No-change，但高于 GEARS（同流程对照）和 Additive。"
        "联合训练没有带来稳定的 DE 误差改善。", "",
        "### 2.3 冻结 GEARS 的残差适配", "",
        "沿用求和加 SAB 或 MLP 残差结构，固定已有 GEARS，仅训练新增模块。"
        "与联合训练不同，此处拟合条件平均表达，并使用全基因 MSE、DE MSE 和残差惩罚组成的损失。"
        "表3和图1B、D展示与基线的比较。"]
    evaluation_table(3, "冻结适配", [("gears", "Original GEARS"),
                                   ("frozen_sab", "冻结 SAB 残差"), ("frozen_mlp", "冻结 MLP 残差")])
    lines += ["",
        f"按各划分相对 Original GEARS 的改善率再平均，SAB 和 MLP 的 DE MSE 分别降低 "
        f"**{improvement('frozen_sab'):.1f}%** 和 **{improvement('frozen_mlp'):.1f}%**。"
        "在 Additive 可用子集上，两者的 DE MSE 低于 Original GEARS 和 No-change，但仍高于 Additive。"
        "MLP 的 DE MSE 略好，SAB 没有表现出一致优势。两者的 $R^2$ 略升，Pearson 相关系数未提高，"
        "全基因 MSE 反而增大，因此不能称为整体性能全面提升。由于拟合目标与损失也有变化，收益不能全部归因于新增结构。", "",
        "![图1：残差方法与基线的归一化 Top20 DE MSE 比较](GEARS/report_results/preliminary_results_combined.png)", "",
        "**图1使用图片：GEARS/report_results/preliminary_results_combined.png。** "
        "**A、C：残差联合训练；B、D：冻结残差适配。** "
        "A–B使用完整的三类双扰动测试条件，横轴0/1/2 unseen分别对应 combo_seen2/1/0；单基因条件不混入。"
        "C–D只使用 Additive 可用子集，该子集仅是 combo_seen2 的一部分。"
        "各面板均使用 seed1–5，点为均值，误差线为样本标准差。"
        "蓝色虚线为 No-change = 1。图中 GEARS 指 GEARS（同流程对照），Original GEARS 指原复现结果。"
        "完整测试集表格包含单基因条件，因此其数值与图1A–B的双扰动分组不同。"
        "Pearson 相关系数及 $R^2$ 见表1–3；首次替代实验的这两项指标见2.1节。", "",
        "目前没有一致证据表明 attention 优于简单 MLP；上述实验尚未接入 DepMap 或 GenePT，外部表示能否改善结果仍待验证。", "",
        "计算依据：[逐条件指标](GEARS/report_results/recomputed_per_condition.csv)、"
        "[各划分原始指标](GEARS/report_results/metrics_by_seed.csv)、"
        "[各划分归一化指标](GEARS/report_results/normalized_mse_by_seed.csv)、"
        "[归一化均值与标准差](GEARS/report_results/normalized_mse_summary.csv)。"
        "原始结果路径见[输入记录](GEARS/report_results/report_inputs.json)；"
        "计算与绘图脚本为[build_results.py](GEARS/report_results/build_results.py)。", ""]
    # Retain the complete-category raw-MSE export; Additive remains missing.
    category_summary = pd.read_csv(HERE / "category_metrics_summary.csv").set_index(["model", "category"])
    display_rows = []
    for model in ["gears", "no_change", "additive", "joint_gears", "joint_sab", "joint_mlp",
                  "frozen_sab", "frozen_mlp"]:
        values = {c: (float(category_summary.loc[(model, c), primary + "_mean"])
                      if model != "additive" else np.nan)
                  for c in ["combo_seen2", "combo_seen1", "combo_seen0", "unseen_single"]}
        display_rows.append(dict(model=model, method=NAMES[model], **values))
    pd.DataFrame(display_rows).to_csv(HERE / "category_mse_display.csv", index=False)
    (ROOT / "preliminary_results_zh.md").write_text("\n".join(lines), encoding="utf-8")

if __name__ == "__main__":
    by_seed, summary, info = build()
    ratios = changes(by_seed, info)
    baseline_display(by_seed)
    normalized = normalized_mse(by_seed)
    plot(normalized)
    report(by_seed, summary, ratios, info)
