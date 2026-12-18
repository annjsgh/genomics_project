"""One test-double evaluation source for the Markdown and both report notebooks.

Read saved predictions only. Do not train, select models, or overwrite experiment files.
"""
from __future__ import annotations

import hashlib
import json
import pickle
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "make_fig/unified_results"
SEEDS = (1, 2, 3, 4, 5)
RAW = "mse_top20_de_non_dropout"
NMSE = "normalized_mse"
PEARSON = "pearson_delta_top20_de_non_dropout"
R2 = "r2_delta_top20_de_non_dropout"
METRICS = (RAW, NMSE, PEARSON, R2)
SCOPES = ("all_test_pairs", "combo_seen2", "combo_seen1", "combo_seen0", "additive_subset")
GI_CLASSES = ("Synergy", "Suppression", "Potentiation", "Neomorphism",
              "Redundancy", "Epistasis", "Additive", "Unannotated")
GI_GROUPS = ("All", *GI_CLASSES, "Known_nonadditive", "Without_labeled_Additive")
HEADS = ("set_transformer", "mlp", "ridge", "kernel_ridge")
FUSIONS = ("gears_genept_depmap", "gears_genept", "gears_depmap")
HEAD_LABELS = {"set_transformer": "SAB + PMA", "mlp": "MLP", "ridge": "Ridge",
               "kernel_ridge": "RBF Kernel Ridge", "bilinear": "Bilinear",
               "mean_residual": "Mean Residual"}
FUSION_LABELS = {"gears_genept_depmap": "GenePT + DepMap", "gears_genept": "GenePT",
                 "gears_depmap": "DepMap"}
TOL, MIN_NORM = 1e-6, 1e-8


@dataclass(frozen=True)
class Experiment:
    model: str
    label: str
    family: str
    directory: str
    partial: bool = False
    canonical: str = ""


def catalog():
    rows = []

    def add(model, label, family, directory, partial=False, canonical=""):
        rows.append(Experiment(model, label, family, directory, partial, canonical))

    for model, label, directory, partial in [
        ("gears", "GEARS direct", "results/norman/gears_seed{seed}", False),
        ("no_change", "No-change", "no_chang/results/no_change_seed{seed}", False),
        ("additive", "Additive", "results/norman/additive_seed{seed}", True),
        ("additive_gears", "Additive + GEARS",
         "additive_withgreas_baseline/results/additive_gears_seed{seed}", False),
        ("allgears_additive", "All-GEARS additive",
         "allgears_additive_baseline/results/allgears_additive_seed{seed}", False),
    ]:
        add(model, label, "baseline", directory, partial)
    for head in (*HEADS[:3], "bilinear", "kernel_ridge", "mean_residual"):
        add("residual_" + head, "GEARS-only / " + HEAD_LABELS[head], "residual",
            f"additive_residual/results/{head}/seed{{seed}}")
    for fusion in FUSIONS:
        for head in HEADS:
            suffix = f"{fusion}/{head}/seed{{seed}}"
            label = FUSION_LABELS[fusion] + " / " + HEAD_LABELS[head]
            add(f"{fusion}__{head}", label + " [PCA32]", "pca32",
                "new_embeddings/experiments/pca_32/results/" + suffix)
            add(f"no_pca__{fusion}__{head}", label + " [no PCA]", "no_pca",
                "new_embeddings/no_pca/experiment/results/" + suffix)
    for objective in ("top20_de", "all_gene"):
        for fusion in FUSIONS:
            for head in HEADS:
                model = f"{objective}__{fusion}__{head}"
                add(model, FUSION_LABELS[fusion] + " / " + HEAD_LABELS[head]
                    + f" [PCA selected: {objective}]", "pca_search",
                    f"new_embeddings/test_different_PACd/grid_search/selected_results/{model}/seed{{seed}}")
        model = objective + "__validation_best"
        add(model, f"Across-method validation selection [{objective}]", "pca_search",
            f"new_embeddings/test_different_PACd/grid_search/selected_results/{model}/seed{{seed}}")
    for model, label in [
        ("mlp_state", "Joint State MLP [val Top20]"),
        ("iterative_residual", "Iterative Residual [val Top20]"),
        ("mlp_state_allgene", "Joint State MLP [val all-gene]"),
        ("iterative_allgene", "Iterative Residual [val all-gene]"),
        ("mlp_state_fixed", "Joint State MLP [fixed]"),
        ("iterative_fixed", "Iterative Residual [fixed]"),
    ]:
        add("lcd__" + model, label, "state", f"LCD_try/results/{model}/seed{{seed}}")
    for model, label in [
        ("ridge_pair", "Ridge | frozen pair"), ("ridge_state", "Ridge + State"),
        ("kernel_ridge_pair", "RBF | frozen pair"), ("kernel_ridge_state", "RBF + State"),
    ]:
        add("frozen__" + model, label, "frozen_state",
            f"LCD_try/RBF_and_ridge/results/{model}/seed{{seed}}")
    for head in ("kernel_ridge", "mlp"):
        for fusion in ("state_only", "genept_depmap", "genept", "depmap"):
            label = ("RBF" if head == "kernel_ridge" else "MLP") + " + frozen State"
            if fusion != "state_only":
                label += " + " + {"genept": "GenePT", "depmap": "DepMap",
                                   "genept_depmap": "GenePT + DepMap"}[fusion]
            model = f"state_fusion__{head}__{fusion}"
            alias = "frozen__kernel_ridge_state" if head == "kernel_ridge" and fusion == "state_only" else ""
            add(model, label, "state_fusion",
                f"combine_all/experiments/pca_g32_d32/results/{head}__{fusion}/seed{{seed}}",
                canonical=alias)
    return rows


CATALOG = catalog()
EXPERIMENTS = {e.model: e for e in CATALOG}
ALIASES = {e.model: e.canonical for e in CATALOG if e.canonical}
for _fusion in FUSIONS:
    for _head in HEADS:
        ALIASES[f"fixed32__{_fusion}__{_head}"] = f"{_fusion}__{_head}"
for _head in HEADS:
    ALIASES["gears_only__" + _head] = "residual_" + _head

REPRESENTATIVE_MODELS = [
    "gears", "no_change", "allgears_additive", "additive_gears",
    "residual_mean_residual", "residual_set_transformer", "residual_mlp", "residual_ridge",
    "residual_bilinear", "residual_kernel_ridge",
    "gears_genept__kernel_ridge", "gears_genept_depmap__kernel_ridge",
    "top20_de__gears_genept__kernel_ridge", "top20_de__gears_genept_depmap__kernel_ridge",
    "top20_de__gears_genept_depmap__ridge", "no_pca__gears_genept__kernel_ridge",
    "no_pca__gears_depmap__ridge", "gears_genept_depmap__mlp",
    "top20_de__gears_genept_depmap__mlp", "lcd__mlp_state", "lcd__iterative_residual",
    "lcd__mlp_state_fixed", "lcd__iterative_fixed", "frozen__ridge_pair", "frozen__ridge_state",
    "frozen__kernel_ridge_pair", "frozen__kernel_ridge_state",
    "state_fusion__mlp__state_only", "state_fusion__mlp__genept",
    "state_fusion__mlp__depmap", "state_fusion__mlp__genept_depmap",
    "state_fusion__kernel_ridge__genept", "state_fusion__kernel_ridge__depmap",
    "state_fusion__kernel_ridge__genept_depmap",
]


def resolve(model):
    return ALIASES.get(model, model)


def pair_key(value):
    genes = str(value).split("+")
    if len(genes) != 2 or "ctrl" in genes or genes[0] == genes[1]:
        return None
    return "+".join(sorted(genes))


def column(handle, name):
    node = handle[name]
    if isinstance(node, h5py.Group):
        codes = node["codes"][:]
        if (codes < 0).any():
            raise ValueError(f"Missing categories in {name}")
        return node["categories"].asstr()[:][codes]
    if "categories" in node.attrs:
        return handle[node.attrs["categories"]].asstr()[:][node[:]]
    return node.asstr()[:]


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def inputs():
    paths = [Path(__file__), ROOT / "demo/data/norman/perturb_processed.h5ad",
             ROOT / "eda/gi_data/pair_gi_annotations.csv"]
    for seed in SEEDS:
        base = ROOT / "demo/data/norman/splits" / f"norman_simulation_{seed}_0.75.pkl"
        paths += [base, base.with_name(base.stem + "_subgroup.pkl")]
        ref = ROOT / f"additive_withgreas_baseline/results/additive_gears_seed{seed}"
        paths += [ref / "training_single_means.npz", ref / "coverage.csv"]
        paths += [ROOT / e.directory.format(seed=seed) / "condition_means.npz" for e in CATALOG]
    return sorted(set(paths))


def signature():
    return [{"path": str(p.relative_to(ROOT)), "size": p.stat().st_size,
             "mtime_ns": p.stat().st_mtime_ns} for p in inputs()]


def metric_metadata():
    with h5py.File(ROOT / "demo/data/norman/perturb_processed.h5ad", "r") as f:
        gene_names, gene_ids = column(f, "var/gene_name"), column(f, "var/gene_id")
        if len(set(gene_names)) != len(gene_names) or len(set(gene_ids)) != len(gene_ids):
            raise ValueError("Duplicate expression gene identifiers")
        index = {g: i for i, g in enumerate(gene_ids)}
        names = dict(zip(column(f, "obs/condition"), column(f, "obs/condition_name")))
        de = {}
        for condition, name in names.items():
            pair = pair_key(condition)
            if pair is None:
                continue
            ids = f[f"uns/top_non_dropout_de_20/{name}"].asstr()[:]
            if len(ids) != 20 or len(set(ids)) != 20:
                raise ValueError(f"Expected exactly 20 non-dropout DE genes: {condition}")
            positions = np.array([index[g] for g in ids], dtype=int)
            if pair in de:
                np.testing.assert_array_equal(de[pair], positions)
            de[pair] = positions
    return gene_names, de


def gi_labels():
    f = pd.read_csv(ROOT / "eda/gi_data/pair_gi_annotations.csv")
    f["pair"] = f["pair"].map(pair_key)
    f = f[["pair", "GI_type"]].drop_duplicates()
    if f.pair.isna().any() or f.pair.duplicated().any():
        raise ValueError("Invalid or conflicting GI annotations")
    f["GI"] = f.GI_type.replace({
        "SYNERGY_SIMILAR_PHENO": "Synergy", "SYNERGY_DISSIMILAR_PHENO": "Synergy",
        "SUPPRESSOR": "Suppression", "POTENTIATION": "Potentiation", "NEOMORPHIC": "Neomorphism",
        "REDUNDANT": "Redundancy", "EPISTASIS": "Epistasis", "ADDITIVE": "Additive",
    })
    if not set(f.GI) <= set(GI_CLASSES):
        raise ValueError("Unexpected GI annotation")
    return f.set_index("pair").GI.to_dict()


def read_predictions(path, genes, expected, truth, partial=False):
    with np.load(path, allow_pickle=False) as z:
        source_genes = z["gene_names"].astype(str)
        if len(source_genes) != len(genes) or set(source_genes) != set(genes):
            raise ValueError(f"Different gene set: {path}")
        order = pd.Index(source_genes).get_indexer(genes)
        raw_pairs = [pair_key(p) for p in z["conditions"].astype(str)]
        rows = {p: i for i, p in enumerate(raw_pairs) if p is not None}
        if len(rows) != sum(p is not None for p in raw_pairs):
            raise ValueError(f"Duplicate double conditions: {path}")
        if set(rows) != set(expected):
            raise ValueError(f"Different {'additive subset' if partial else 'test doubles'}: {path}")
        pairs = sorted(rows)
        ids = [rows[p] for p in pairs]
        pred = z["pred_mean"][np.ix_(ids, order)].astype(np.float64)
        saved_truth = z["truth_mean"][np.ix_(ids, order)].astype(np.float64)
    target = np.array([truth[p] for p in pairs])
    if not np.isfinite(pred).all() or not np.isfinite(saved_truth).all():
        raise ValueError(f"Nonfinite expression: {path}")
    np.testing.assert_allclose(saved_truth, target, rtol=1e-5, atol=2e-5,
                               err_msg=f"Different test truth: {path}")
    return pairs, pred, float(np.max(np.abs(saved_truth - target)))


def top20_scores(pred, target, control, de_indices):
    ids = np.arange(len(pred))[:, None]
    p, t = pred[ids, de_indices], target[ids, de_indices]
    raw = np.mean((p - t) ** 2, axis=1)
    dp, dt = p - control[de_indices], t - control[de_indices]
    x, y = dp - dp.mean(axis=1, keepdims=True), dt - dt.mean(axis=1, keepdims=True)
    norm = np.sqrt(np.sum(x*x, axis=1) * np.sum(y*y, axis=1))
    r = np.divide(np.sum(x*y, axis=1), norm, out=np.zeros(len(p)), where=norm > 0)
    residual, total = np.sum((dp-dt)**2, axis=1), np.sum(y*y, axis=1)
    r2 = np.divide(residual, total, out=np.zeros(len(p)), where=total > 0)
    r2 = np.where(total > 0, 1-r2, np.where(residual == 0, 1.0, 0.0))
    return raw, r, r2


def reference_for(seed, genes, de, annotations):
    split_path = ROOT / f"demo/data/norman/splits/norman_simulation_{seed}_0.75.pkl"
    with split_path.open("rb") as f:
        split = pickle.load(f)
    if "ctrl" not in split["train"] or "ctrl" in split["val"] or "ctrl" in split["test"]:
        raise ValueError("Control must be a training condition")
    partitions = [{p for c in split[k] if (p := pair_key(c)) is not None}
                  for k in ("train", "val", "test")]
    if any(partitions[i] & partitions[j] for i in range(3) for j in range(i+1, 3)):
        raise ValueError("Double conditions overlap between partitions")
    pairs = sorted(partitions[2])
    with split_path.with_name(split_path.stem + "_subgroup.pkl").open("rb") as f:
        groups = pickle.load(f)["test_subgroup"]
    scopes = {"all_test_pairs": set(pairs)}
    for scope in ("combo_seen2", "combo_seen1", "combo_seen0"):
        scopes[scope] = {pair_key(p) for p in groups[scope]}
    seen = [scopes[s] for s in ("combo_seen2", "combo_seen1", "combo_seen0")]
    if set.union(*seen) != set(pairs) or any(seen[i] & seen[j] for i in range(3) for j in range(i+1, 3)):
        raise ValueError("Official Seen groups do not partition test doubles")
    train_singles = {g for c in split["train"] if len(c.split("+")) == 2 and "ctrl" in c.split("+")
                     for g in c.split("+") if g != "ctrl"}
    scopes["additive_subset"] = {p for p in pairs if set(p.split("+")) <= train_singles}
    ref = ROOT / f"additive_withgreas_baseline/results/additive_gears_seed{seed}"
    with np.load(ref / "condition_means.npz", allow_pickle=False) as z:
        np.testing.assert_array_equal(z["gene_names"].astype(str), genes)
        lookup = {pair_key(p): i for i, p in enumerate(z["conditions"].astype(str)) if pair_key(p)}
        if set(lookup) != set(pairs):
            raise ValueError("Reference double cohort differs")
        truth = {p: z["truth_mean"][lookup[p]].astype(np.float64) for p in pairs}
        metric_control = z["metric_control_mean"].astype(np.float64)
        construction_control = z["control_mean"].astype(np.float64)
    with np.load(ref / "training_single_means.npz", allow_pickle=False) as z:
        np.testing.assert_array_equal(z["gene_names"].astype(str), genes)
        singles = dict(zip(z["target_genes"].astype(str), z["means"].astype(np.float64)))
    if not set(singles) <= train_singles:
        raise ValueError("Single-perturbation reference contains non-training genes")
    coverage = pd.read_csv(ref / "coverage.csv")
    eligible = set(coverage.loc[coverage.n_targets.eq(2) & coverage.n_training_singles.eq(2), "condition"].map(pair_key))
    if eligible != scopes["additive_subset"]:
        raise ValueError("Saved and split-derived additive eligibility differ")
    if not scopes["additive_subset"] <= scopes["combo_seen2"]:
        raise ValueError("Observed-single subset is not within official Seen2")
    indices = np.array([de[p] for p in pairs])
    target = np.array([truth[p] for p in pairs])
    nc, _, _ = top20_scores(np.broadcast_to(metric_control, target.shape), target, metric_control, indices)
    nchange = dict(zip(pairs, nc))
    if not np.isfinite(target).all() or not np.isfinite(nc).all() or not (nc > 0).all():
        raise ValueError("Invalid common truth or No-change reference")
    biology = {}
    for p in pairs:
        if p not in eligible or annotations.get(p) not in ("Synergy", "Suppression"):
            continue
        a, b = p.split("+")
        denominator = float(np.linalg.norm(singles[a] + singles[b] - 2*construction_control))
        if not np.isfinite(denominator):
            raise ValueError("Invalid additive amplitude reference")
        biology[p] = {"denominator": denominator, "valid": denominator > MIN_NORM,
                      "s_true": float(np.linalg.norm(truth[p]-construction_control) / denominator)
                      if denominator > MIN_NORM else np.nan}
    return dict(pairs=pairs, truth=truth, control=metric_control, construction_control=construction_control,
                scopes=scopes, nc=nchange, biology=biology)


def aggregate(per_condition, references, annotations):
    rows, recovery = [], []
    grouped = {(m, int(s)): f.set_index("pair") for (m, s), f in per_condition.groupby(["model", "seed"])}
    for seed, ref in references.items():
        for scope in SCOPES:
            scope_pairs = ref["scopes"][scope]
            for gi in GI_GROUPS:
                if gi == "All":
                    expected = scope_pairs
                elif gi == "Known_nonadditive":
                    expected = {p for p in scope_pairs if annotations.get(p) not in (None, "Additive")}
                elif gi == "Without_labeled_Additive":
                    expected = {p for p in scope_pairs if annotations.get(p) != "Additive"}
                else:
                    expected = {p for p in scope_pairs if annotations.get(p, "Unannotated") == gi}
                denominator = float(np.mean([ref["nc"][p] for p in sorted(expected)])) if expected else np.nan
                for model in (e.model for e in CATALOG if not e.canonical):
                    frame = grouped[(model, seed)]
                    available = sorted(set(frame.index) & expected)
                    complete = bool(expected) and len(available) == len(expected)
                    record = dict(model=model, seed=seed, scope=scope, GI=gi, complete=complete,
                                  n_conditions=len(available), n_expected=len(expected), no_change_mse=denominator)
                    for metric in (RAW, PEARSON, R2):
                        record[metric] = float(frame.loc[available, metric].mean()) if complete else np.nan
                    record[NMSE] = record[RAW] / denominator if complete else np.nan
                    rows.append(record)
            for gi, sign in (("Synergy", 1), ("Suppression", -1)):
                candidates = sorted(p for p in scope_pairs if p in ref["biology"] and annotations[p] == gi)
                expected = [p for p in candidates if ref["biology"][p]["valid"]]
                observed = 100*float(np.mean([sign*(ref["biology"][p]["s_true"]-1) > TOL for p in expected])) if expected else np.nan
                for model in [*(e.model for e in CATALOG if not e.canonical), "observed_reference"]:
                    if model == "observed_reference":
                        scores = np.array([ref["biology"][p]["s_true"] for p in expected])
                    else:
                        frame = grouped[(model, seed)]
                        if not set(expected) <= set(frame.index):
                            raise ValueError(f"Unpaired amplitude cohort: {model}/{seed}")
                        scores = frame.loc[expected, "s_pred"].to_numpy()
                    if not np.isfinite(scores).all():
                        raise ValueError("Invalid amplitude scores")
                    hits = int(np.sum(sign*(scores-1) > TOL))
                    recovery.append(dict(model=model, seed=seed, scope=scope, GI=gi, n_pairs=len(expected),
                                         excluded=len(candidates)-len(expected), hits=hits,
                                         recovery_pct=100*hits/len(expected) if expected else np.nan,
                                         observed_pct=observed))
    return pd.DataFrame(rows), pd.DataFrame(recovery)


def summarize(each_seed):
    g = each_seed.groupby(["scope", "GI", "model"], sort=False)
    result = g[list(METRICS)].agg(["mean", "std", "count"])
    result.columns = [f"{name}_{stat}" for name, stat in result.columns]
    result = result.join(g.agg(n_conditions_min=("n_conditions", "min"),
                               n_conditions_max=("n_conditions", "max"),
                               n_expected_min=("n_expected", "min"), n_expected_max=("n_expected", "max")))
    return result.reset_index()


def build_reports(force=False):
    manifest_path = OUT / "protocol.json"
    sig = signature()
    if not force and manifest_path.exists():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        if old.get("input_signature") == sig and all((OUT / n).exists() and digest(OUT / n) == h
                                                     for n, h in old.get("output_hashes", {}).items()):
            return
    genes, de = metric_metadata()
    annotations = gi_labels()
    references = {s: reference_for(s, genes, de, annotations) for s in SEEDS}
    records, source_audit, alias_audit = [], [], []
    for seed, ref in references.items():
        for e in CATALOG:
            if e.canonical:
                continue
            path = ROOT / e.directory.format(seed=seed) / "condition_means.npz"
            expected = ref["scopes"]["additive_subset"] if e.partial else ref["pairs"]
            pairs, pred, truth_difference = read_predictions(path, genes, expected, ref["truth"], e.partial)
            target = np.array([ref["truth"][p] for p in pairs])
            if e.model == "no_change":
                np.testing.assert_array_equal(pred, np.broadcast_to(ref["control"], pred.shape))
            indices = np.array([de[p] for p in pairs])
            raw, r, r2 = top20_scores(pred, target, ref["control"], indices)
            for i, p in enumerate(pairs):
                bio = ref["biology"].get(p)
                s_pred = float(np.linalg.norm(pred[i]-ref["construction_control"]) / bio["denominator"]) if bio and bio["valid"] else np.nan
                records.append(dict(model=e.model, seed=seed, pair=p, GI=annotations.get(p, "Unannotated"),
                                    **{RAW: raw[i], PEARSON: r[i], R2: r2[i]},
                                    no_change_pair_mse=ref["nc"][p], s_pred=s_pred))
            source_audit.append(dict(model=e.model, seed=seed, source=str(path.relative_to(ROOT)),
                                     sha256=digest(path), n_pairs=len(pairs), max_saved_truth_difference=truth_difference))
            # An explicitly reused model must be identical, not merely similarly named.
            for alias in (a for a in CATALOG if a.canonical == e.model):
                alias_path = ROOT / alias.directory.format(seed=seed) / "condition_means.npz"
                ap, prediction, _ = read_predictions(alias_path, genes, expected, ref["truth"])
                if ap != pairs:
                    raise ValueError("Alias cohort differs")
                np.testing.assert_array_equal(prediction, pred)
                alias_audit.append(dict(alias=alias.model, canonical=e.model, seed=seed,
                                        source=str(alias_path.relative_to(ROOT)), sha256=digest(alias_path)))
        print(f"Unified evaluation: split {seed}, {len(ref['pairs'])} test doubles", flush=True)
    per_condition = pd.DataFrame(records)
    each_seed, recovery = aggregate(per_condition, references, annotations)
    summary = summarize(each_seed)
    ss = recovery.groupby(["scope", "GI", "model"], sort=False).agg(
        recovery_mean_pct=("recovery_pct", "mean"), recovery_sd_pct=("recovery_pct", "std"),
        valid_splits=("recovery_pct", "count"), n_pairs_min=("n_pairs", "min"),
        n_pairs_max=("n_pairs", "max"), excluded_occurrences=("excluded", "sum"),
        observed_mean_pct=("observed_pct", "mean")).reset_index()
    no_change = each_seed[each_seed.model.eq("no_change") & each_seed.complete]
    np.testing.assert_array_equal(no_change[NMSE].to_numpy(), np.ones(len(no_change)))
    counts = pd.DataFrame([dict(seed=s, scope=g, n_pairs=len(ref["scopes"][g]))
                           for s, ref in references.items() for g in SCOPES])
    tables = {"per_condition_metrics.csv": per_condition, "metrics_each_seed.csv": each_seed,
              "metrics_summary.csv": summary, "recovery_each_seed.csv": recovery,
              "recovery_summary.csv": ss, "scope_counts.csv": counts,
              "source_audit.csv": pd.DataFrame(source_audit), "alias_audit.csv": pd.DataFrame(alias_audit),
              "methods.csv": pd.DataFrame([e.__dict__ for e in CATALOG])}
    OUT.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame.to_csv(OUT / name, index=False, float_format="%.17g")
    protocol = dict(
        version="unified-top20-test-doubles-v1", seeds=list(SEEDS), input_signature=sig,
        top20="uns/top_non_dropout_de_20 -> var/gene_id -> common gene_names axis; exactly 20 genes",
        test_scope="official held-out double conditions only; A+B and B+A canonicalized",
        seen_scope="official _subgroup.pkl; never inferred from observed-single availability",
        raw_mse="mean squared expression error on the condition-specific 20 genes",
        normalization="within each split and exact (scope, GI) cohort: mean model raw MSE / mean No-change raw MSE",
        aggregation="equal conditions within a split, then equal valid splits; sample SD ddof=1",
        truth="common hybrid reference truth_mean; saved model truth used only for tolerance check",
        no_change="saved training metric-Control mean; original predictions are not overwritten",
        biological_score="separate all-expression-gene amplitude ratio on strict training-observed-single test subset; no MSE normalization",
        amplitude_control="common hybrid construction Control, preserving original amplitude definition",
        selection="original locked configurations retained; no retraining or test-based selection",
        missing="empty groups NaN; incomplete model cohorts NaN, never silently intersect methods",
        aliases=ALIASES,
        output_hashes={name: digest(OUT / name) for name in tables})
    manifest_path.write_text(json.dumps(protocol, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")


class Report:
    def __init__(self):
        read = lambda name: pd.read_csv(OUT / name, float_precision="round_trip")
        self.per_condition = read("per_condition_metrics.csv")
        self.each_seed = read("metrics_each_seed.csv")
        self.summary = read("metrics_summary.csv")
        self.recovery_each_seed = read("recovery_each_seed.csv")
        self.recovery_summary = read("recovery_summary.csv")
        self.counts = read("scope_counts.csv")
        self.protocol = json.loads((OUT / "protocol.json").read_text(encoding="utf-8"))

    def values(self, models, scope="all_test_pairs", gi="All", metric=NMSE):
        if scope not in SCOPES or gi not in GI_GROUPS or metric not in METRICS:
            raise ValueError("Unknown scope, GI group, or Top20 metric")
        frames = []
        for model in models:
            f = self.each_seed.loc[self.each_seed.model.eq(resolve(model)) & self.each_seed.scope.eq(scope)
                                   & self.each_seed.GI.eq(gi)].copy()
            if len(f) != len(SEEDS) or f.seed.duplicated().any():
                raise ValueError(f"Missing or duplicate canonical results: {model}")
            if ((f.n_expected > 0) & ~f.complete).any():
                raise ValueError(f"Incomplete model cohort cannot be compared: {model}/{scope}/{gi}")
            f["model"] = model
            frames.append(f)
        return pd.concat(frames).pivot(index="seed", columns="model", values=metric).reindex(index=SEEDS, columns=models)

    def row(self, model, scope="all_test_pairs", gi="All"):
        f = self.summary.loc[self.summary.model.eq(resolve(model)) & self.summary.scope.eq(scope)
                             & self.summary.GI.eq(gi)]
        if len(f) != 1:
            raise ValueError(f"Non-unique canonical summary: {model}/{scope}/{gi}")
        return f.iloc[0]

    def label(self, model):
        return EXPERIMENTS.get(model, EXPERIMENTS.get(resolve(model))).label

    def recovery(self, models, scope="all_test_pairs"):
        frames = []
        for model in [*models, "observed_reference"]:
            f = self.recovery_each_seed.loc[self.recovery_each_seed.model.eq(resolve(model))
                                            & self.recovery_each_seed.scope.eq(scope)].copy()
            if len(f) != len(SEEDS)*2:
                raise ValueError("Missing amplitude recovery records")
            f["model"] = model
            frames.append(f)
        return pd.concat(frames, ignore_index=True)


def load_report(force=False):
    build_reports(force=force)
    report = Report()
    write_markdown(report)
    return report


def write_markdown(report):
    """Render every displayed MSE from the same serialized canonical summary."""
    lines = ["# Experiments under a unified evaluation protocol", "", "## 1. Evaluation protocol and baselines", "",
             "All MSE values below are **normalized Top20 DE MSE (nMSE; lower is better)**, reported as mean ± sample SD across five splits. No-change equals 1 in every nonempty evaluation cohort. Raw Top20 MSE is retained only in explicitly named fields of the [unified statistics](GEARS/make_fig/unified_results/metrics_summary.csv).", "",
             "Only official held-out double perturbations are evaluated. Test-double counts are 71, 80, 74, 74, 77. Official 2/2 Seen counts are 19, 16, 19, 18, 18. Strict Additive-eligible subset counts are 15, 15, 9, 12, 13; this subset does not replace 2/2 Seen.", "",
             "Raw MSE uses the same 20 genes from `top_non_dropout_de_20` for each pair. Average equally over pairs within each split and scope, divide by the matched No-change mean raw MSE, then average equally across splits and compute sample SD. This is neither the mean of per-pair ratios nor a ratio of cross-split means.", "",
             "Both report notebooks and this document share saved predictions, common ground truth, and unified statistics. Original validation-based PCA selection is preserved. All final scores below use test Top20 nMSE, without retraining or test-based configuration selection.", ""]

    def value(model, scope):
        r = report.row(model, scope)
        if r[NMSE + "_count"] == 0:
            return "—"
        return f"{r[NMSE + '_mean']:.5f} ± {r[NMSE + '_std']:.5f}"

    def table(rows, additive=False):
        lines.append("| Method | All test doubles nMSE | 2/2 Seen nMSE |" + (" Additive-eligible subset nMSE |" if additive else ""))
        lines.append("|---|---:|---:|" + ("---:|" if additive else ""))
        for label, model in rows:
            row = f"| {label.replace(chr(124), chr(92)+chr(124))} | {value(model, 'all_test_pairs')} | {value(model, 'combo_seen2')} |"
            if additive:
                row += f" {value(model, 'additive_subset')} |"
            lines.append(row)
        lines.append("")

    def mean(model, scope="all_test_pairs"):
        return report.row(model, scope)[NMSE + "_mean"]

    def improvement(new, old, scope="all_test_pairs"):
        return 100 * (1 - mean(new, scope) / mean(old, scope))

    table([(EXPERIMENTS[m].label, m) for m in
           ("gears", "no_change", "additive", "additive_gears", "allgears_additive")], additive=True)
    lines += ["Observed Additive has complete coverage only where both single perturbations were measured in training. Missing overall scores remain “—”; partial coverage is not reported as a full-cohort result.", "",
              "## 2. GEARS-only expression residuals", "",
              "Freeze GEARS and learn expression corrections to Additive + GEARS predictions.", ""]
    table([(HEAD_LABELS[h] + " residual" if h != "mean_residual" else "Mean Residual", "residual_"+h)
           for h in ("set_transformer", "mlp", "ridge", "bilinear", "kernel_ridge", "mean_residual")])
    lines += [f"RBF residual learning reduces overall nMSE relative to the common additive baseline by approximately **{improvement('residual_kernel_ridge', 'additive_gears'):.2f}%**。Percentages use normalized means rather than improvements in raw MSE.", "",
              "## 3. External representations with fixed PCA32", "",
              "Retain GEARS representations and compare GenePT, DepMap, and both, using 32 dimensions per external view.", ""]
    table([(FUSION_LABELS[f]+" / "+HEAD_LABELS[h], f"{f}__{h}") for f in FUSIONS for h in HEADS])
    lines += ["## 4. Validation-selected PCA dimensions", "",
              "The two column groups denote validation-based dimension selection rules. Final evaluation always uses test Top20 nMSE, not all-gene test MSE. Across-method validation selection is retained as a separate method.", "",
              "| Method | Validation Top20 selection: all test doubles | Validation Top20 selection: 2/2 Seen | Validation all-gene selection: all test doubles | Validation all-gene selection: 2/2 Seen |",
              "|---|---:|---:|---:|---:|"]
    combinations = [(FUSION_LABELS[f]+" / "+HEAD_LABELS[h], f"{f}__{h}") for f in FUSIONS for h in HEADS]
    combinations.append(("Validation selection across dimensions, fusions, and methods", "validation_best"))
    for label, suffix in combinations:
        lines.append("| "+label+" | "+" | ".join(value(f"{obj}__{suffix}", scope)
                     for obj in ("top20_de", "all_gene") for scope in ("all_test_pairs", "combo_seen2"))+" |")
    lines += ["", f"Dual-view Ridge with validation-Top20-selected dimensions has a lower overall mean nMSE than GEARS-only RBF by approximately {improvement('top20_de__gears_genept_depmap__ridge', 'residual_kernel_ridge'):.3f}%。This describes the listed method means, not an across-method automatic selection procedure or a significance claim.", "",
              "## 5. No PCA", "",
              "GenePT uses 1536 dimensions and DepMap uses 1360 dimensions after excluding K562. Evaluation rules are unchanged.", ""]
    table([(FUSION_LABELS[f]+" / "+HEAD_LABELS[h], f"no_pca__{f}__{h}") for f in FUSIONS for h in HEADS])
    lines += ["## 6. Additive State and Iterative Residual", "",
              "Compare a one-step state model, shared-parameter iteration, and fixed configurations while preserving original validation selection.", ""]
    table([(EXPERIMENTS["lcd__"+m].label, "lcd__"+m) for m in
           ("mlp_state", "iterative_residual", "mlp_state_allgene", "iterative_allgene", "mlp_state_fixed", "iterative_fixed")])
    lines += ["Interpret subgroup gains and overall results separately. Training, inputs, and selection differ across stages, so this table alone cannot establish component-level causal effects.", "",
              "## 7. Ridge / RBF with frozen State", ""]
    table([(EXPERIMENTS["frozen__"+m].label, "frozen__"+m) for m in
           ("ridge_pair", "ridge_state", "kernel_ridge_pair", "kernel_ridge_state")])
    lines += [f"RBF + State on the strict Additive-eligible subset has nMSE {value('frozen__kernel_ridge_state', 'additive_subset')}，with corresponding Additive nMSE {value('additive', 'additive_subset')}。These subset results should not be mixed with all-test or complete 2/2 Seen results.", "",
              "## 8. State + GenePT / DepMap", "",
              "Each external view has 32 dimensions and is compared with a matched model without external inputs. The RBF state-only configuration reuses the frozen model from Section 7, sharing its scores without retraining.", ""]
    table([(EXPERIMENTS[f"state_fusion__{h}__{f}"].label, f"state_fusion__{h}__{f}")
           for f in ("state_only", "genept_depmap", "genept", "depmap") for h in ("kernel_ridge", "mlp")])
    lines += [f"Dual external features reduce overall nMSE relative to the matched state-only MLP by approximately **{improvement('state_fusion__mlp__genept_depmap', 'state_fusion__mlp__state_only'):.2f}%**。All comparisons use the same statistical definition. See the separate column for changes in 2/2 Seen.", "",
              "Class-specific MSE also uses official test doubles only. Each class uses the matched No-change denominator within each split. Empty classes remain missing rather than zero. Synergy/suppression amplitude recovery is a separate metric without MSE normalization.", ""]
    target = ROOT.parent / "all_experiment.md"
    content = "\n".join(lines)
    if not target.exists() or target.read_text(encoding="utf-8") != content:
        target.write_text(content, encoding="utf-8")


if __name__ == "__main__":
    load_report(force=True)
