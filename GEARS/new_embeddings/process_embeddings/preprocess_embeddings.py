# .\genomic_proenv\Scripts\python.exe GEARS/new_embeddings/process_embeddings/preprocess_embeddings.py --n-components 16
"""Split-specific GenePT/DepMap preprocessing; read no Norman expression labels."""
import argparse
import hashlib
import json
import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer, StandardScaler
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
K562 = "ACH-000551"


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def condition_genes(conditions):
    return {g for condition in conditions for g in condition.split("+") if g != "ctrl"}


def read_split(path):
    with path.open("rb") as f:
        split = pickle.load(f)
    if set(split) != {"train", "val", "test"}:
        raise ValueError(f"Unexpected split partitions: {path}")
    sets = {part: set(conditions) for part, conditions in split.items()}
    pairs = {part: {tuple(sorted(c.split("+"))) for c in cs} for part, cs in sets.items()}
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        if pairs[a] & pairs[b]:
            raise ValueError(f"Overlapping conditions, including reversed gene pairs: {path}")
    if "ctrl" not in sets["train"] or "ctrl" in sets["val"] | sets["test"]:
        raise ValueError(f"Control must belong to training only: {path}")
    return split


def read_genept(path, genes):
    with path.open("rb") as f:
        source = pickle.load(f)
    available = np.array([g in source for g in genes], dtype=bool)
    if not available.any():
        raise ValueError("No target genes matched GenePT")
    vectors = [np.asarray(source[g], dtype=np.float64) for g in genes[available]]
    if any(v.ndim != 1 or v.shape != vectors[0].shape for v in vectors):
        raise ValueError("Inconsistent GenePT vector dimensions")
    x = np.zeros((len(genes), len(vectors[0])), dtype=np.float64)
    x[available] = np.stack(vectors)
    if not np.isfinite(x).all() or np.any(np.linalg.norm(x[available], axis=1) == 0):
        raise ValueError("Matched GenePT vectors must be finite and nonzero")
    return x, available, np.where(available, "", "gene_not_found")


def read_depmap(path, genes):
    header = pd.read_csv(path, nrows=0).columns.tolist()
    symbols = [re.sub(r" \(\d+\)$", "", c) for c in header[1:]]
    if len(set(symbols)) != len(symbols):
        raise ValueError("Duplicate DepMap gene symbols; resolve explicitly before preprocessing")
    columns = dict(zip(symbols, header[1:]))
    matched = [g for g in genes if g in columns]
    if not matched:
        raise ValueError("No target genes matched DepMap")
    frame = pd.read_csv(path, usecols=[header[0]] + [columns[g] for g in matched], index_col=0)
    cell_lines = np.asarray(frame.index.astype(str).str.strip(), dtype=str)
    if K562 in cell_lines:
        raise ValueError(f"DepMap still contains K562 ({K562}); use the filtered CSV")
    if len(set(cell_lines)) != len(cell_lines) or np.any(cell_lines == ""):
        raise ValueError("Empty or duplicate DepMap cell-line identifiers")
    x = np.full((len(genes), len(cell_lines)), np.nan, dtype=np.float64)
    for i, gene in enumerate(genes):
        if gene in columns:
            x[i] = frame[columns[gene]].to_numpy(dtype=np.float64)
    x[~np.isfinite(x)] = np.nan
    available = np.isfinite(x).any(axis=1)
    reasons = np.array(["" if ok else "all_scores_missing" if g in columns else "gene_not_found"
                        for g, ok in zip(genes, available)])
    return x, available, reasons, cell_lines


def fit_view(name, x, available, genes, train_mask, dimensions, root, cell_lines=None):
    fit_mask = train_mask & available
    pca = PCA(n_components=dimensions, svd_solver="full", whiten=False)
    if name == "genept":
        pipeline = make_pipeline(Normalizer(norm="l2"), pca)
    else:
        pipeline = make_pipeline(SimpleImputer(strategy="mean", keep_empty_features=True),
                                 StandardScaler(), pca)
    pipeline.fit(x[fit_mask])
    embeddings = np.zeros((len(genes), dimensions), dtype=np.float64)
    embeddings[available] = pipeline.transform(x[available])
    if not np.isfinite(embeddings).all():
        raise ValueError(f"Nonfinite {name} output")
    package = dict(genes=genes, embeddings=embeddings, available=available,
                   train_mask=train_mask, fit_genes=genes[fit_mask])
    if cell_lines is not None:
        package["cell_lines"] = cell_lines
    np.savez_compressed(root / f"{name}_{dimensions}.npz", **package)
    with (root / f"{name}_preprocessor.pkl").open("xb") as f:
        pickle.dump(dict(pipeline=pipeline, fit_genes=genes[fit_mask],
                         cell_lines=cell_lines, sklearn_version=sklearn.__version__), f)
    return dict(view=name, n_genes=len(genes), n_available=int(available.sum()),
                n_missing=int((~available).sum()), n_fit_genes=int(fit_mask.sum()),
                input_dim=x.shape[1], output_dim=dimensions,
                explained_variance_ratio_sum=float(pca.explained_variance_ratio_.sum()),
                explained_variance_ratio=pca.explained_variance_ratio_.tolist(),
                fit_genes=genes[fit_mask].tolist(), missing_genes=genes[~available].tolist(),
                missing_input_scores=int(np.isnan(x[available]).sum()),
                all_missing_training_features=int(np.isnan(x[fit_mask]).all(axis=0).sum()))


def run(args):
    if args.n_components < 1 or len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Use a positive PCA dimension and distinct split seeds")
    root = args.output_dir.resolve() / f"pca_{args.n_components}"
    if root.exists():
        raise FileExistsError(f"Results already exist: {root}; choose another --output-dir")
    paths = {"genept": args.genept_path.resolve(strict=True),
             "depmap": args.depmap_path.resolve(strict=True)}
    paths.update({f"split_seed{seed}": (args.split_dir / f"norman_simulation_{seed}_0.75.pkl")
                  .resolve(strict=True) for seed in args.seeds})
    hashes = {name: sha256(path) for name, path in paths.items()}
    splits = {seed: read_split(paths[f"split_seed{seed}"]) for seed in args.seeds}
    genes = np.array(sorted(set().union(*(condition_genes(cs)
                     for split in splits.values() for cs in split.values()))))
    print(f"Loading external features for {len(genes)} perturbation genes", flush=True)
    gp_x, gp_ok, gp_reasons = read_genept(paths["genept"], genes)
    dp_x, dp_ok, dp_reasons, cell_lines = read_depmap(paths["depmap"], genes)
    train_masks = {seed: np.isin(genes, sorted(condition_genes(split["train"])))
                   for seed, split in splits.items()}
    for seed, mask in train_masks.items():
        for name, x, available in [("genept", gp_x, gp_ok), ("depmap", dp_x, dp_ok)]:
            maximum = min(int((mask & available).sum()) - 1, x.shape[1])
            if args.n_components > maximum:
                raise ValueError(f"seed{seed} {name}: --n-components must be <= {maximum}; "
                                 "PCA is fitted on matched training genes only")
    root.mkdir(parents=True, exist_ok=False)
    summary = []
    for seed, train_mask in train_masks.items():
        out = root / f"seed{seed}"
        out.mkdir()
        with threadpool_limits(limits=1):
            views = [fit_view("genept", gp_x, gp_ok, genes, train_mask, args.n_components, out),
                     fit_view("depmap", dp_x, dp_ok, genes, train_mask, args.n_components, out, cell_lines)]
        pd.DataFrame(dict(gene=genes, in_train=train_mask, genept_available=gp_ok,
                          depmap_available=dp_ok, genept_missing_reason=gp_reasons,
                          depmap_missing_reason=dp_reasons)).to_csv(out / "gene_coverage.csv", index=False)
        write_json(out / "manifest.json", dict(seed=seed, n_components=args.n_components,
                   train_genes=genes[train_mask].tolist(), split_sha256=hashes[f"split_seed{seed}"],
                   source_sha256={name: hashes[name] for name in ["genept", "depmap"]}, views=views))
        for view in views:
            summary.append(dict(seed=seed, **{key: value for key, value in view.items()
                           if not isinstance(value, list)}))
        print(f"seed{seed}: GenePT {views[0]['n_fit_genes']} fit genes, "
              f"DepMap {views[1]['n_fit_genes']} fit genes -> {args.n_components} dimensions each", flush=True)
    for name, path in paths.items():
        if sha256(path) != hashes[name]:
            raise RuntimeError(f"Input changed during processing: {path}")
    pd.DataFrame(summary).to_csv(root / "summary.csv", index=False)
    write_json(root / "run_manifest.json", dict(n_components=args.n_components, seeds=args.seeds,
        sources={name: dict(path=str(path), sha256=hashes[name]) for name, path in paths.items()},
        source_files_unchanged=True, target_gene_scope="union of original GEARS split condition names",
        fit_scope="available genes occurring in training conditions, including singles and pairs",
        genept_pipeline="per-gene L2 normalization -> PCA (centered, no whitening)",
        depmap_pipeline="gene-by-cell-line matrix; per-cell-line training-gene mean imputation "
                        "(all-missing training column -> 0) -> StandardScaler -> PCA (no whitening)",
        missing_gene_policy="zero final embedding plus available=False; never drop conditions",
        gene_matching="exact symbols; strip DepMap Entrez suffix only; no inferred aliases",
        k562_model_id=K562, k562_excluded=bool(K562 not in cell_lines),
        n_depmap_cell_lines=len(cell_lines), normalized_genept_input_dim=gp_x.shape[1],
        norman_expression_labels_read=False, models_trained=False,
        versions=dict(numpy=np.__version__, pandas=pd.__version__, sklearn=sklearn.__version__)))
    print(pd.DataFrame(summary).drop(columns=["missing_input_scores", "all_missing_training_features"])
          .to_string(index=False), flush=True)
    print(f"Saved: {root}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-components", type=int, default=32, help="PCA dimensions per view")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--genept-path", type=Path, default=BASE / "embeddings/GenePT_emebdding_v2/"
                        "GenePT_emebdding_v2/GenePT_gene_embedding_ada_text.pickle")
    parser.add_argument("--depmap-path", type=Path,
                        default=BASE / "embeddings/DepMap/CRISPRGeneEffect_without_K562.csv")
    parser.add_argument("--split-dir", type=Path, default=BASE / "demo/data/norman/splits")
    parser.add_argument("--output-dir", type=Path, default=HERE / "results",
                        help="Results root; each PCA dimension gets a separate pca_<dimension> folder")
    run(parser.parse_args())
