"""Run frozen-GEARS residual experiments with native-dimensional external features."""
import argparse
import contextlib
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer, StandardScaler
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
sys.path.insert(0, str(PARENT))
sys.path.insert(0, str(PARENT / "test_different_PACd"))
import fusion
import fit_fusion
import evaluate_fusion
from process_embeddings import preprocess_embeddings as prep
from compact_ridge import compact_checkpoint

METRICS = ["mse_top20_de_non_dropout", "pearson_delta_top20_de_non_dropout", "r2_delta_top20_de_non_dropout"]


def source_paths(args):
    record = fusion.read_json(PARENT / "experiments/pca_32/experiment.json")
    paths = [Path(p) for p in record["input_hashes"]]
    paths.extend([PARENT / "fusion.py", PARENT / "fit_fusion.py", PARENT / "evaluate_fusion.py",
                  PARENT / "process_embeddings/preprocess_embeddings.py",
                  PARENT / "test_different_PACd/compact_ridge.py"])
    paths.extend(PARENT / relative for relative in [
        "experiments/pca_32/report_results/comparison_each_seed.csv",
        "test_different_PACd/grid_search/report_results/comparison_each_seed.csv"])
    for p in paths:
        if str(p) in record["input_hashes"] and fusion.digest(p) != record["input_hashes"][str(p)]:
            raise ValueError(f"Existing experiment input changed: {p}")
    return {str(p.resolve()): fusion.digest(p) for p in paths}


def check_sources(hashes):
    for path, expected in hashes.items():
        if fusion.digest(path) != expected:
            raise ValueError(f"Original input changed: {path}")


def prepare(experiment, args):
    root = experiment / "features"
    if (root / "manifest.json").exists():
        saved = fusion.read_json(root / "manifest.json")
        for relative, expected in saved["hashes"].items():
            if fusion.digest(experiment / relative) != expected:
                raise ValueError("No-PCA features changed")
        return
    info = fusion.read_json(fusion.preprocessing_root(32) / "run_manifest.json")
    splits = {s: fusion.legacy_common.split_for(s) for s in args.seeds}
    genes = np.array(sorted(set().union(*(prep.condition_genes(cs) for split in splits.values() for cs in split.values()))))
    gp, gp_ok, _ = prep.read_genept(Path(info["sources"]["genept"]["path"]), genes)
    dp, dp_ok, _, cell_lines = prep.read_depmap(Path(info["sources"]["depmap"]["path"]), genes)
    assert "ACH-000551" not in cell_lines
    root.mkdir(exist_ok=True)
    rows = []
    for seed, split in splits.items():
        out = root / f"seed{seed}"
        out.mkdir(exist_ok=True)
        train = np.isin(genes, sorted(prep.condition_genes(split["train"])))
        for name, raw, available in [("genept", gp, gp_ok), ("depmap", dp, dp_ok)]:
            pipeline = (make_pipeline(Normalizer(norm="l2")) if name == "genept" else
                        make_pipeline(SimpleImputer(strategy="mean", keep_empty_features=True), StandardScaler()))
            pipeline.fit(raw[train & available])
            embeddings = np.zeros_like(raw)
            embeddings[available] = pipeline.transform(raw[available])
            assert embeddings.shape == raw.shape and np.isfinite(embeddings).all()
            assert np.all(embeddings[~available] == 0)
            if name == "genept":
                np.testing.assert_allclose(np.linalg.norm(embeddings[available], axis=1), 1, atol=1e-12)
            else:
                np.testing.assert_allclose(embeddings[train & available].mean(axis=0), 0, atol=1e-12)
            package = dict(genes=genes, embeddings=embeddings, available=available,
                           train_mask=train, fit_genes=genes[train & available])
            if name == "depmap":
                package["cell_lines"] = cell_lines
            np.savez_compressed(out / f"{name}.npz", **package)
            with (out / f"{name}_preprocessor.pkl").open("xb") as f:
                pickle.dump(dict(pipeline=pipeline, fit_genes=genes[train & available]), f)
            rows.append(dict(seed=seed, view=name, dimension=raw.shape[1], n_available=int(available.sum()),
                             n_fit_genes=int((train & available).sum()), pca=False))
    pd.DataFrame(rows).to_csv(root / "summary.csv", index=False)
    fusion.dump(root / "manifest.json", dict(k562_excluded=True, pca=False,
        hashes={str(p.relative_to(experiment)): fusion.digest(p) for p in root.rglob("*") if p.is_file()}))


def external(experiment, seed):
    return {name: fusion.legacy_common.load_npz(experiment / f"features/seed{seed}/{name}.npz")
            for name in ["genept", "depmap"]}


def report(experiment):
    output = experiment / "report_results"
    with (experiment / "report.log").open("w", encoding="utf-8") as log, contextlib.redirect_stdout(log):
        evaluate_fusion.report(experiment)
    own = pd.read_csv(output / "comparison_each_seed.csv")
    names = pd.read_csv(output / "method_catalog.csv")
    mapping = {m: "no_pca__" + m for m in own.model.unique() if m.startswith("gears_")}
    own["model"] = own.model.replace(mapping)
    names["model"] = names.model.replace(mapping)
    names.loc[names.kind.eq("new_fusion_residual"), "label"] += " / No PCA"
    parts = [own]
    for prefix, path in [("fixed32__", PARENT / "experiments/pca_32/report_results/comparison_each_seed.csv"),
                         ("", PARENT / "test_different_PACd/grid_search/report_results/comparison_each_seed.csv")]:
        data = pd.read_csv(path)
        mask = data.model.str.startswith("gears_") if prefix else (
            data.model.str.startswith("top20_de__gears_") & ~data.model.str.endswith("validation_best"))
        data = data.loc[mask & data.seed.isin(own.seed.unique())].copy()
        catalog = pd.read_csv(path.parent / "method_catalog.csv")
        catalog = catalog.loc[catalog.model.isin(data.model.unique())].copy()
        catalog["model"] = prefix + catalog.model
        catalog["label"] += " / " + ("Fixed32" if prefix else "Validation-selected PCA")
        names = pd.concat([names, catalog], ignore_index=True)
        data["model"] = prefix + data.model
        parts.append(data)
    columns = ["scope", "model", "seed", "complete", "n_conditions", "n_expected"] + METRICS + ["no_change_mse", "normalized_mse"]
    each = pd.concat([p[columns] for p in parts], ignore_index=True)
    assert not each.duplicated(["scope", "model", "seed"]).any()
    assert each.complete.all()
    for _, frame in each.groupby(["scope", "seed"]):
        assert frame.n_conditions.nunique() == 1
    summary = each.groupby(["scope", "model"])[METRICS + ["normalized_mse"]].agg(["mean", "std"])
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    summary = summary.join(each.groupby(["scope", "model"]).agg(n_seeds=("seed", "nunique"))).reset_index()
    each.to_csv(output / "comparison_each_seed.csv", index=False)
    summary.to_csv(output / "comparison_summary.csv", index=False)
    names.to_csv(output / "method_catalog.csv", index=False)
    per_condition = pd.read_csv(output / "per_condition_metrics.csv")
    per_condition["model"] = per_condition.model.replace(mapping)
    per_condition[["model", "seed", "condition", "category"] + METRICS].to_csv(
        output / "per_condition_metrics.csv", index=False)
    frame = summary.loc[summary.scope.eq("all_test_pairs")].set_index("model")
    lines = ["# Fusion residual experiments without PCA", "", "GenePT retains 1536 dimensions with L2 normalization. DepMap retains 1360 dimensions after excluding K562, with imputation and standardization fitted on training genes only.",
        "Freeze GEARS and retain the existing base predictions, residual targets, five splits, losses, models, and validation selection. Reuse both baselines. Neural branches keep the trainable 64-dimensional input projection.",
        "PCA-search controls use validation-Top20-DE-selected dimensions. Tables evaluate test doubles consistently. Pearson/R² use Top20 DE changes from training Control means.",
        "Values are mean +/- sample SD across five splits. Model selection uses neither test truth nor test metrics.", "",
        "| Features / Method | No PCA Top20 DE MSE | Fixed32 MSE | Searched PCA MSE | No PCA Pearson | No PCA R2 |",
        "|---|---:|---:|---:|---:|---:|"]
    def value(model, metric):
        row = frame.loc[model]
        return f"{row[metric+'_mean']:.5f} +/- {row[metric+'_std']:.5f}"
    for feature_set in fusion.FUSIONS:
        for method in fusion.METHODS[:]:
            stem = f"{feature_set}__{method}"
            lines.append("| " + " | ".join([stem,
                value("no_pca__"+stem, METRICS[0]), value("fixed32__"+stem, METRICS[0]),
                value("top20_de__"+stem, METRICS[0]), value("no_pca__"+stem, METRICS[1]),
                value("no_pca__"+stem, METRICS[2])]) + " |")
    lines += ["", "## Reused references", "", "| Reference | Top20 DE MSE | Pearson | R2 |", "|---|---:|---:|---:|"]
    for model in ["additive_gears", "residual_mean_residual", "residual_kernel_ridge"]:
        lines.append("| " + " | ".join([model] + [value(model, m) for m in METRICS]) + " |")
    (output / "results_summary_zh.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print(frame.loc[frame.index.str.startswith("no_pca__"), [m+"_mean" for m in METRICS]].to_string(), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    args = SimpleNamespace(**vars(args), seeds=[1, 2, 3, 4, 5], methods=fusion.METHODS,
        fusions=list(fusion.FUSIONS), n_components=None, epochs=80, patience=15, batch_size=32, lr=.001, train_seed=0)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    experiment = HERE / "experiment"
    config = {k:v for k,v in vars(args).items() if k != "resume"}
    if experiment.exists():
        if not args.resume:
            raise FileExistsError("Experiment exists; use --resume")
        record = fusion.read_json(experiment / "experiment.json")
        assert record["config"] == config
        check_sources(record["input_hashes"])
    else:
        hashes = source_paths(args)
        experiment.mkdir()
        record = dict(config=config, input_hashes=hashes, pca=False)
        fusion.dump(experiment / "experiment.json", record)
    prepare(experiment, args)
    for seed in args.seeds:
        train, val, manifest = fusion.legacy_common.training_data(seed)
        views = external(experiment, seed)
        for feature_set in args.fusions:
            for method in args.methods:
                with (experiment / "fit_console.log").open("a", encoding="utf-8") as log, contextlib.redirect_stdout(log):
                    fit_fusion.fit(experiment, seed, feature_set, method, train, val, manifest, views, args)
                root = fusion.result_root(experiment, feature_set, method, seed)
                info = fusion.read_json(root / "run_info.json")
                if method == "ridge":
                    with threadpool_limits(limits=2):
                        compact_checkpoint(root,
                            fusion.legacy_models.pair_features(fusion.fused_tokens(train, views, feature_set)),
                            train["residual"], fusion.legacy_models.pair_features(fusion.fused_tokens(val, views, feature_set)))
                info.update(pca=False, checkpoint_sha256=fusion.digest(root / info["checkpoint"]),
                    feature_dimensions={name:views[name]["embeddings"].shape[1] for name in fusion.FUSIONS[feature_set]})
                fusion.dump(root / "run_info.json", info)
                text = (root / "LOG.md").read_text(encoding="utf-8").replace("PCA: None per external view", "no PCA; native external dimensions")
                (root / "LOG.md").write_text(text, encoding="utf-8")
                print(f"FIT {seed} {feature_set} {method}: val={info['best_val_residual_mse']:.8f}", flush=True)
    fusion.assert_all_fitted(experiment)
    check_sources(record["input_hashes"])
    evaluate_fusion.external_features = lambda seed, dimensions: external(experiment, seed)
    evaluate_fusion.evaluate(experiment)
    report(experiment)
    check_sources(record["input_hashes"])
    fusion.dump(experiment / "report_results/protocol_audit.json", dict(n_new_fits=60, pca=False,
        genept_dim=1536, depmap_dim=1360, k562_excluded=True, preprocessing_fit_on_training_genes_only=True,
        all_fits_locked_before_test=True, test_labels_used_during_fit=False, baselines_retrained=False,
        original_data_models_and_results_unchanged=True))
    print("DONE:",experiment / "report_results",flush=True)


if __name__ == "__main__":
    main()
