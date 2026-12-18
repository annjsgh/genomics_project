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
        lines.extend(["", f"**Table{number} {title}：MSE, Pearson correlation, and coefficient of determination $R^2$ for Top20 DE expression changes**", "",
            "| Evaluation scope | Method | All-gene MSE ↓ | Top20 DE MSE ↓ | Pearson correlation coefficient $r$ ↑ | Coefficient of determination $R^2$ ↑ |",
            "|---|---|---:|---:|---:|---:|"])
        for scope, label in [("full_test", "All test conditions"), ("matched_baselines", "Additive-eligible subset")]:
            for model, name in models:
                lines.append(f"| {label} | {name} | {mean(scope, model, 'mse'):.5f} | "
                             f"{mean(scope, model, primary):.4f} | {mean(scope, model, pearson):.4f} | "
                             f"{mean(scope, model, r2):.4f} |")

    if not all(info["joint_completed"][m] == list(range(1, 6))
               for m in ["joint_gears", "joint_sab", "joint_mlp"]):
        raise ValueError("This complete-results report requires all five joint splits")

    lines = ["# Preliminary results analysis", "",
        "Use existing Norman simulation splits. Baselines, joint training, and frozen adaptation all use seeds 1–5."
        "Compute metrics on condition-mean expression, then average equally over conditions and splits. Top20 DE uses the dataset's top_non_dropout_de_20 list."
        "For these 20 genes, subtract the training Control mean from perturbation means to compute expression changes and calculate **Pearson correlation coefficient $r$** and **Coefficient of determination $R^2$**；"
        "$R^2$ is not squared Pearson. Tables retain raw MSE; normalization is used only in Figure 1.", "",
        "## 1. Performance of the three baselines", "",
        f"On all test conditions, Original GEARS mean Top20 DE MSE is **{full('gears', primary):.4f}**，"
        f"lower than No-change at **{full('no_change', primary):.4f}**，Perturbation information therefore helps reduce prediction error for key genes.", "",
        "Additive applies only to test pairs with both corresponding singles in training. Eligible pair counts across five splits are "
        + "、".join(str(x["n_eligible"]) for x in info["additive_coverage"])
        + "。Table 1 shows both the full test set and eligible subset. Additive lacks full-test coverage, so those cells remain blank.", "",
        "**Table1 Three baselines: Top20 DE MSE, expression-change Pearson correlation, and coefficient of determination $R^2$**", "",
        "| Evaluation scope | Method | Top20 DE MSE ↓ | Pearson correlation coefficient $r$ ↑ | Coefficient of determination $R^2$ ↑ |",
        "|---|---|---:|---:|---:|"]
    for scope, label in [("full_test", "All test conditions"), ("matched_baselines", "Additive-eligible subset")]:
        for model, name in [("gears", "Original GEARS"), ("no_change", "No-change"), ("additive", "Additive")]:
            if scope == "full_test" and model == "additive":
                lines.append(f"| {label} | {name} |  |  |  |")
            else:
                lines.append(f"| {label} | {name} | {mean(scope, model, primary):.4f} | "
                             f"{mean(scope, model, pearson):.4f} | {mean(scope, model, r2):.4f} |")
    lines += ["",
        "On the matched eligible subset, Additive has the lowest MSE and highest Pearson correlation and $R^2$."
        "Some combinations of observed singles are well predicted by additive effects, but this does not generalize to test conditions missing training singles.", "",
        "## 2. New methods and baseline comparisons", "",
        "Figure 1 follows the GEARS Fig.2 dot-plot format, dividing Top20 DE MSE by **No-change MSE from the same seed and evaluation scope**,"
        "then computing the mean and sample SD across splits. Normalized No-change equals 1; lower is better:", "",
        r"\[",
        r"\widetilde{\mathrm{MSE}}_{s,c}^{(m)}"
        r"=\frac{\mathrm{MSE}_{s,c}^{(m)}}{\mathrm{MSE}_{s,c}^{(\mathrm{No\text{-}change})}}.",
        r"\]", "",
        "Figure 1A–B uses combo_seen2, combo_seen1, and combo_seen0, corresponding to 0, 1, and 2 unseen genes in double perturbations;"
        "Figure 1C–D compares residual methods and baselines on the same Additive-eligible subset. Additive lacks complete group coverage and is therefore omitted from Figure 1A–B.", "",
        "### 2.1 Replace summation with Set Transformer", "",
        "Replace direct perturbation-embedding summation with two SAB layers and PMA, retaining downstream GEARS and training jointly."
        f"In the existing experiment, Top20 DE MSE changes from Original GEARS at {seed_value('gears', 1, primary):.4f} "
        f"to {seed_value('replacement_sab', 1, primary):.4f}，Pearson correlation changes from "
        f"{seed_value('gears', 1, pearson):.4f} to {seed_value('replacement_sab', 1, pearson):.4f}，"
        f"$R^2$ changes from {seed_value('gears', 1, r2):.4f} to {seed_value('replacement_sab', 1, r2):.4f}。"
        f"Although all-gene MSE changes from {seed_value('gears', 1, 'mse'):.5f} to {seed_value('replacement_sab', 1, 'mse'):.5f}，"
        "the primary DE metrics worsen.", "",
        "### 2.2 Joint residual training with summation retained (unfrozen)", "",
        "Retain original summation and add a sum-pooled single-layer SAB residual. The MLP control independently transforms each gene then sums, without attention."
        "Train the GEARS backbone and added modules jointly from random initialization. All three groups use 15 epochs and the original GEARS single-cell loss."
        "Use matched-protocol GEARS to assess the added architecture. Table 2 and Figure 1A,C show the results."]
    evaluation_table(2, "Joint training", [("joint_gears", "GEARS (matched protocol)"),
                                   ("joint_sab", "Joint SAB residual"), ("joint_mlp", "Joint MLP residual")])
    sab_pairs = ratios[(ratios.model == "joint_sab") & (ratios.metric == primary)]
    mlp_pairs = ratios[(ratios.model == "joint_mlp") & (ratios.metric == primary)]
    lines += ["",
        f"Averaging per-split relative changes against matched-protocol GEARS, SAB and MLP DE MSE increase respectively by "
        f"**{abs(improvement('joint_sab')):.1f}%** and **{abs(improvement('joint_mlp')):.1f}%**，"
        f"only {int(sab_pairs.improvement_pct.gt(0).sum())}/5 and {int(mlp_pairs.improvement_pct.gt(0).sum())}/5 splits improve。"
        "SAB improves slightly only in combo_seen2. MLP improves Pearson correlation but worsens DE MSE and $R^2$."
        "On the Additive-eligible subset, both have lower DE MSE than No-change but higher DE MSE than matched-protocol GEARS and Additive."
        "Joint training does not consistently improve DE prediction error.", "",
        "### 2.3 Residual adaptation with frozen GEARS", "",
        "Retain summation plus SAB or MLP residuals, freeze existing GEARS, and train only added modules."
        "Unlike joint training, this fits condition-mean expression with all-gene MSE, DE MSE, and a residual penalty."
        "Table 3 and Figure 1B,D show baseline comparisons."]
    evaluation_table(3, "Frozen adaptation", [("gears", "Original GEARS"),
                                   ("frozen_sab", "Frozen SAB residual"), ("frozen_mlp", "Frozen MLP residual")])
    lines += ["",
        f"Averaging per-split relative improvements against Original GEARS, SAB and MLP DE MSE decrease respectively by "
        f"**{improvement('frozen_sab'):.1f}%** and **{improvement('frozen_mlp'):.1f}%**。"
        "On the Additive-eligible subset, both have lower DE MSE than Original GEARS and No-change, but higher DE MSE than Additive."
        "MLP has slightly better DE MSE; SAB shows no consistent advantage. Both slightly improve $R^2$ without improving Pearson correlation,"
        "while all-gene MSE increases, so performance does not improve across all metrics. Since targets and losses also change, gains cannot be attributed solely to the added architecture.", "",
        "![Figure1：Normalized Top20 DE MSE for residual methods and baselines](GEARS/report_results/preliminary_results_combined.png)", "",
        "**Figure 1 image: GEARS/report_results/preliminary_results_combined.png。** "
        "**A、C：Joint residual training；B、D：Frozen residual adaptation。** "
        "A–B use complete test-double groups. The x-axis labels 0/1/2 unseen correspond to combo_seen2/1/0, excluding singles."
        "C–D use only the Additive-eligible subset, which is part of combo_seen2."
        "All panels use seeds 1–5. Points show means and error bars show sample SD."
        "The blue dashed line marks No-change = 1. GEARS denotes the matched-protocol control; Original GEARS denotes the original reproduction."
        "Full-test tables include single-gene conditions, so their values differ from the double-only groups in Figure 1A–B."
        "Tables 1–3 report Pearson correlation and $R^2$. Section 2.1 reports these metrics for the initial replacement experiment.", "",
        "There is no consistent evidence that attention outperforms a simple MLP. These experiments do not yet use DepMap or GenePT; potential gains from external representations remain untested here.", "",
        "Calculated from: [Per-condition metrics](GEARS/report_results/recomputed_per_condition.csv)、"
        "[Raw metrics by split](GEARS/report_results/metrics_by_seed.csv)、"
        "[Normalized metrics by split](GEARS/report_results/normalized_mse_by_seed.csv)、"
        "[Normalized means and SDs](GEARS/report_results/normalized_mse_summary.csv)。"
        "Original result paths are recorded in[Input records](GEARS/report_results/report_inputs.json)；"
        "Calculation and plotting script: [build_results.py](GEARS/report_results/build_results.py)。", ""]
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
