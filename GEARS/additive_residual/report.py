"""Compare all valid historical experiments and new residual heads on paired doubles."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from common import BASE, CATEGORIES, HERE, HISTORY, METHODS, digest, dump, is_pair
from evaluate import SCORES, assert_all_fitted, metric_metadata, score, test_data

REPORT = HERE / "report_results"
NAMES = {
    "gears": "Original GEARS", "no_change": "No-change (mean Control)",
    "additive": "Additive (observed singles)", "additive_gears": "Additive + GEARS",
    "allgears_additive": "All-GEARS additive", "replacement_sab": "GEARS sum replacement (SAB/PMA)",
    "frozen_sab": "GEARS frozen SAB hidden residual", "frozen_mlp": "GEARS frozen MLP hidden residual",
    "joint_gears": "GEARS matched joint-training control", "joint_sab": "GEARS joint SAB hidden residual",
    "joint_mlp": "GEARS joint MLP hidden residual", "explore_interaction_only": "GEARS interaction-only",
    "explore_output_lowrank": "GEARS output-lowrank",
    "residual_set_transformer": "Additive + SAB/PMA residual", "residual_mlp": "Additive + MLP residual",
    "residual_ridge": "Additive + Ridge residual", "residual_bilinear": "Additive + Bilinear residual",
    "residual_kernel_ridge": "Additive + RBF Kernel Ridge residual",
    "residual_mean_residual": "Additive + mean residual",
}
ORDER = ["gears", "no_change", "additive", "additive_gears", "allgears_additive",
         *["residual_" + m for m in METHODS], "replacement_sab", "joint_gears", "joint_sab", "joint_mlp",
         "frozen_sab", "frozen_mlp", "explore_interaction_only", "explore_output_lowrank"]


def resolve_source(relative):
    normalized = str(relative).replace("\\", "/")
    path = BASE.parent / normalized
    if not path.exists():
        normalized = normalized.replace("GEARS/trans/", "GEARS/interim_try/trans_frozen/")
        normalized = normalized.replace("GEARS/test_trans/", "GEARS/interim_try/test_trans/")
        path = BASE.parent / normalized
    return path


def catalog():
    inputs = json.loads((HISTORY / "report_inputs.json").read_text(encoding="utf-8"))
    sources = []
    for item in inputs["sources"]:
        sources.append(dict(model=item["model"], seed=item["seed"], path=resolve_source(item["path"]),
                            kind="historical", alias_of=""))
    for method in ["interaction_only", "output_lowrank"]:
        sources.append(dict(model="explore_" + method, seed=1,
            path=BASE / "interim_try/test_trans/results" / method, kind="historical_seed1", alias_of=""))
    for method in METHODS:
        for seed in range(1, 6):
            sources.append(dict(model="residual_" + method, seed=seed,
                path=HERE / "results" / method / f"seed{seed}", kind="new_residual", alias_of=""))
    aliases = [dict(model="explore_residual_sum", seed=1, path=BASE / "interim_try/test_trans/results/residual_sum",
                    kind="duplicate_method", alias_of="frozen_sab"),
               dict(model="explore_sum_mlp", seed=1, path=BASE / "interim_try/test_trans/results/sum_mlp",
                    kind="duplicate_method", alias_of="frozen_mlp"),
               dict(model="explore_saved_gears", seed=1, path=BASE / "interim_try/test_trans/results/baseline",
                    kind="duplicate_method", alias_of="gears")]
    return sources, aliases


def collect():
    assert_all_fitted(range(1, 6), METHODS)
    nd = metric_metadata()
    references = {seed: test_data(seed) for seed in range(1, 6)}
    sources, aliases = catalog()
    records, catalog_rows = [], []
    for item in sources:
        path, model, seed = item["path"], item["model"], item["seed"]
        available = (path / "condition_means.npz").is_file()
        catalog_rows.append({**item, "path": str(path.relative_to(BASE.parent)),
                             "status": "included" if available else "missing"})
        if not available:
            continue
        if item["kind"] == "new_residual":
            run = json.loads((path / "run_info.json").read_text(encoding="utf-8"))
            if run["status"] != "complete":
                raise ValueError("New residual experiment has not been evaluated")
        features, truth, category = references[seed]
        index = {p: i for i, p in enumerate(features["conditions"])}
        with np.load(path / "condition_means.npz", allow_pickle=True) as z:
            np.testing.assert_array_equal(z["gene_names"].astype(str), features["gene_names"])
            if len(set(z["conditions"])) != len(z["conditions"]):
                raise ValueError("Duplicate source predictions")
            for p, pred, saved_truth in zip(z["conditions"].astype(str), z["pred_mean"], z["truth_mean"]):
                if not is_pair(p):
                    continue
                if p not in index:
                    raise ValueError("Historical prediction not in this test split")
                i = index[p]
                np.testing.assert_allclose(saved_truth, truth[i], atol=1e-5, rtol=1e-5)
                pred = np.asarray(pred, dtype=np.float64)
                if not np.isfinite(pred).all():
                    raise ValueError("Nonfinite saved predictions")
                records.append(dict(model=model, seed=seed, condition=p, category=category[p],
                    **score(pred, truth[i], features["metric_control_mean"], nd[p])))
    for item in aliases:
        catalog_rows.append({**item, "path": str(item["path"].relative_to(BASE.parent)),
                             "status": "alias_of_existing_method"})
    archived = BASE / "interim_try/test_trans/results_batch_approximation"
    if archived.exists():
        catalog_rows.append(dict(model="archived_batch_approximation", seed=1,
            path=str(archived.relative_to(BASE.parent)), kind="archived", alias_of="",
            status="excluded: archived approximate batch protocol"))
    return pd.DataFrame(records), pd.DataFrame(catalog_rows), references


def aggregate(conditions, references):
    rows = []
    for (model, seed), frame in conditions.groupby(["model", "seed"]):
        features, _, category = references[seed]
        all_pairs = set(features["conditions"])
        eligible = set(conditions.loc[conditions.model.eq("additive") & conditions.seed.eq(seed), "condition"])
        scopes = {"all_test_pairs": all_pairs, "additive_subset": eligible,
                  **{c: {p for p in all_pairs if category[p] == c} for c in CATEGORIES}}
        for scope, expected in scopes.items():
            selected = frame.loc[frame.condition.isin(expected)]
            complete = bool(expected) and set(selected.condition) == expected
            rows.append(dict(scope=scope, model=model, seed=seed, complete=complete,
                n_conditions=len(selected), n_expected=len(expected),
                **{m: float(selected[m].mean()) if complete else np.nan for m in SCORES}))
    seeds = pd.DataFrame(rows)
    reference = seeds.loc[seeds.model.eq("no_change"), ["scope", "seed", "mse_top20_de_non_dropout"]].rename(
        columns={"mse_top20_de_non_dropout": "no_change_mse"})
    seeds = seeds.merge(reference, on=["scope", "seed"], validate="many_to_one")
    if not seeds.no_change_mse.gt(0).all():
        raise ValueError("Missing mean-control No-change reference")
    seeds["normalized_mse"] = seeds.mse_top20_de_non_dropout / seeds.no_change_mse
    metric_columns = SCORES + ["normalized_mse"]
    summary = seeds.groupby(["scope", "model"])[metric_columns].agg(["mean", "std"])
    summary.columns = [f"{m}_{stat}" for m, stat in summary.columns]
    summary = summary.join(seeds.groupby(["scope", "model"]).agg(
        n_seeds=("complete", "sum"), n_seeds_available=("seed", "nunique"),
        n_conditions_min=("n_conditions", "min"), n_conditions_max=("n_conditions", "max")))
    return seeds, summary.reset_index()


def selection_and_audit():
    selections, counts = [], []
    for seed in range(1, 6):
        manifest = json.loads((HERE / "cache" / f"seed{seed}/manifest.json").read_text(encoding="utf-8"))
        if digest(BASE / manifest["checkpoint"]) != manifest["checkpoint_sha256"]:
            raise ValueError("Original GEARS checkpoint changed")
        counts.append(dict(seed=seed, **manifest["counts"]))
        for method in METHODS:
            path = HERE / "results" / method / f"seed{seed}"
            info = json.loads((path / "run_info.json").read_text(encoding="utf-8"))
            if info["test_labels_accessed_during_fit"] or not info["selection_locked_before_test"]:
                raise ValueError("Fitting protocol violation")
            selections.append(dict(seed=seed, method=method, best_epoch=info.get("best_epoch"),
                best_candidate=info.get("best_candidate"), best_val_residual_mse=info["best_val_residual_mse"],
                zero_selected=info.get("best_epoch") == 0 or info.get("best_candidate") == "zero",
                elapsed_seconds=info["elapsed_seconds"], checkpoint_sha256=info["checkpoint_sha256"]))
    return pd.DataFrame(selections), pd.DataFrame(counts)


def markdown(frame):
    def fmt(value):
        return "-" if pd.isna(value) else str(value)
    lines = ["| " + " | ".join(map(str, frame.columns)) + " |",
             "| " + " | ".join(["---"] * len(frame.columns)) + " |"]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in frame.itertuples(index=False, name=None)]
    return "\n".join(lines)


def display_table(summary, scope):
    selected = summary.loc[summary.scope.eq(scope)].set_index("model").reindex(ORDER)
    rows = []
    for model, row in selected.iterrows():
        if pd.isna(row.n_seeds_available):
            continue
        output = {"Method": NAMES[model], "Complete splits": int(row.n_seeds)}
        for m, label, precision in [("mse_top20_de_non_dropout", "Top20 DE MSE", 4), ("mse", "All-gene MSE", 5),
            ("pearson_delta", "All-gene Δ Pearson", 4), ("r2_delta", "All-gene Δ R²", 4),
            ("pearson_delta_top20_de_non_dropout", "DE Δ Pearson", 4),
            ("r2_delta_top20_de_non_dropout", "DE Δ R²", 4)]:
            value, sd = row[m + "_mean"], row[m + "_std"]
            output[label] = "-" if pd.isna(value) else f"{value:.{precision}f}" + (f" ± {sd:.{precision}f}" if pd.notna(sd) else "")
        rows.append(output)
    return pd.DataFrame(rows)


def write_report(summary, selections, counts, catalog_rows):
    values = summary.set_index(["scope", "model"])
    def de(scope, model):
        return values.loc[(scope, model), "mse_top20_de_non_dropout_mean"]
    lines = ["# Non-additive residual experiments on Additive + GEARS", "",
        "All new models use frozen pre-sum GEARS perturbation embeddings without GenePT/DepMap. Targets are observed double-perturbation means minus cached Additive + GEARS predictions.", "",
        "All models, regularization candidates, and epoch 0 are selected by validation residual MSE. Test labels are accessed only after all fitting. Hyperparameters and included methods are not changed based on test results.", "",
        "## Main observations", "",
        f"- On all test doubles, hybrid additive baseline Top20 DE MSE is {de('all_test_pairs', 'additive_gears'):.4f}；"
        f"RBF Kernel Ridge is {de('all_test_pairs', 'residual_kernel_ridge'):.4f}，Ridge is {de('all_test_pairs', 'residual_ridge'):.4f}。", "",
        f"- On the original Additive-eligible subset, Additive scores {de('additive_subset', 'additive'):.4f}；"
        f"RBF Kernel Ridge after residual correction scores {de('additive_subset', 'residual_kernel_ridge'):.4f}。", "",
        f"- SAB/PMA DE MSE on all test doubles is {de('all_test_pairs', 'residual_set_transformer'):.4f}，"
        "It does not outperform the hybrid additive baseline; this does not establish an advantage of attention over simpler models.", "",
        "- Gains differ across Seen groups. In particular, 0/2 Seen has only 3–12 test pairs per split. The means and SDs below are descriptive, not significance tests.", "",
        "## Evaluation protocol", "",
        "These comparisons use double perturbations only, excluding unseen_single. They cannot be directly compared with older full_test averages that include singles. All methods use matched double-perturbation truth, training Control, and DE lists; older files are unchanged.", "",
        "Top20 DE uses top_non_dropout_de_20. Pearson and R² measure changes from training Control; R² is not squared Pearson. Compute each condition separately, then average equally over conditions and splits. ± denotes sample SD across splits.", "",
        "2/2 Seen, 1/2 Seen, and 0/2 Seen use official combo_seen2/1/0 groups, not counts of available training singles. Original Additive covers only its strict eligible subset. Incomplete overall/group scores are marked -, never replaced by partial-cohort means.", "",
        "Historical replacement, interaction-only, and output-lowrank runs have seed1 only. Complete split counts are shown without implying five-split conclusions. Duplicate early methods are aliases in method_catalog.csv. Archived incorrect batch approximations are excluded from valid comparisons.", "",
        "## Training, validation, and test double-pair counts for new models", "", markdown(counts), "",
        "## All valid methods: all test doubles", "", markdown(display_table(summary, "all_test_pairs")), ""]
    for scope, title in [("combo_seen2", "2/2 Seen"), ("combo_seen1", "1/2 Seen"),
                         ("combo_seen0", "0/2 Seen"), ("additive_subset", "Original Additive-eligible subset")]:
        lines.extend([f"## {title}", "", markdown(display_table(summary, scope)), ""])
    zero = selections.groupby("method").zero_selected.sum().to_dict()
    lines.extend(["## Validation selection and limitations", "",
        "Splits selecting zero residual: " + "；".join(f"{m}: {int(zero[m])}/5" for m in METHODS) + "。", "",
        "Each split has only 32–40 training pairs. Corrections that fail validation may fall back to Additive + GEARS. All fallbacks and candidates remain in training histories. Historical latent residuals and current expression residuals have different targets, so differences cannot be attributed solely to attention.", "",
        "For pairs lacking training singles, residuals also contain GEARS single-gene prediction error. The target is therefore an expression correction relative to Additive + GEARS, directly corresponding to biological non-additivity only when both singles are observed.", "",
        "## Outputs", "", "- comparison_each_seed.csv：Per-split/group coverage and all six metrics.",
        "- comparison_summary.csv：Split means, SDs, and valid split counts.",
        "- per_condition_metrics.csv：Per-double-perturbation evaluation for all valid methods.",
        "- selection_summary.csv / split_counts.csv / method_catalog.csv：Selection, sample counts, and source records.",
        "- protocol_audit.json：Frozen-weight, cache, and test-isolation checks.", ""])
    missing = catalog_rows.loc[catalog_rows.status.eq("missing")]
    if not missing.empty:
        lines.extend(["## Missing historical inputs", "", markdown(missing[["model", "seed", "path"]]), ""])
    (HERE / "results_summary_zh.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    REPORT.mkdir(parents=True, exist_ok=True)
    conditions, catalog_rows, references = collect()
    if conditions.duplicated(["model", "seed", "condition"]).any():
        raise ValueError("Duplicate evaluation records")
    seeds, summary = aggregate(conditions, references)
    selections, counts = selection_and_audit()
    for name, frame in [("per_condition_metrics.csv", conditions), ("comparison_each_seed.csv", seeds),
        ("comparison_summary.csv", summary), ("method_catalog.csv", catalog_rows),
        ("selection_summary.csv", selections), ("split_counts.csv", counts)]:
        frame.to_csv(REPORT / name, index=False)
    dump(REPORT / "protocol_audit.json", dict(frozen_gears_checkpoint_hashes_verified=True,
        train_val_test_condition_disjoint=True, test_labels_in_fit_cache=False,
        all_fits_locked_before_testing=True, base_model="Additive + GEARS (hybrid), not all-GEARS",
        pair_order_invariance="tested for all neural models and classical features",
        validation_selection="all-gene residual MSE", external_embeddings=False,
        matched_truth_policy="shared original Additive+GEARS cache for every compared method",
        incomplete_additive_groups="missing, never zero or a partial-group estimate"))
    write_report(summary, selections, counts, catalog_rows)
    from plot import plot
    plot(summary)
    print(summary.loc[summary.scope.eq("all_test_pairs"),
        ["model", "n_seeds", "mse_mean", "mse_top20_de_non_dropout_mean"]].to_string(index=False))


if __name__ == "__main__":
    main()
