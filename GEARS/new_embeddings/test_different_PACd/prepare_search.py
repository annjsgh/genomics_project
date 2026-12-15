"""Fit each view once at maximum dimension, then use exact full-SVD PCA prefixes."""
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from search_core import fusion, prep


def prepare(run, args):
    if (run / "features/manifest.json").is_file():
        meta = fusion.read_json(run / "features/manifest.json")
        for relative, expected in meta["file_hashes"].items():
            if fusion.digest(run / relative) != expected:
                raise ValueError(f"Prepared features changed: {relative}")
        return
    old = fusion.read_json(fusion.preprocessing_root(32) / "run_manifest.json")
    splits = {seed: fusion.legacy_common.split_for(seed) for seed in args.seeds}
    genes = np.array(sorted(set().union(*(prep.condition_genes(cs)
                     for split in splits.values() for cs in split.values()))))
    gp_x, gp_ok, gp_reasons = prep.read_genept(Path(old["sources"]["genept"]["path"]), genes)
    dp_x, dp_ok, dp_reasons, cell_lines = prep.read_depmap(Path(old["sources"]["depmap"]["path"]), genes)
    summary, limits = [], []
    for seed, split in splits.items():
        train = np.isin(genes, sorted(prep.condition_genes(split["train"])))
        for view, raw, available, requested in [("genept", gp_x, gp_ok, args.genept_dims),
                                                ("depmap", dp_x, dp_ok, args.depmap_dims)]:
            maximum = min(int((train & available).sum()) - 1, raw.shape[1])
            limits.append(dict(seed=seed, view=view, n_fit_genes=int((train & available).sum()),
                               max_effective_pca_dim=maximum))
            if max(requested) > maximum:
                raise ValueError(f"seed{seed} {view}: requested {max(requested)}, effective PCA limit {maximum}")
    root = run / "features"
    root.mkdir(exist_ok=True)
    pd.DataFrame(limits).to_csv(root / "dimension_limits.csv", index=False)
    for seed, split in splits.items():
        output = root / f"seed{seed}"
        output.mkdir(exist_ok=True)
        train = np.isin(genes, sorted(prep.condition_genes(split["train"])))
        for name, raw, available, dims in [("genept", gp_x, gp_ok, args.genept_dims),
                                           ("depmap", dp_x, dp_ok, args.depmap_dims)]:
            # Reuse the original imputation/scaling conventions; no new prediction logic.
            target = output / f"{name}_preprocessor.pkl"
            if target.exists():
                raise ValueError(f"Incomplete preparation already exists: {target}; use a new --run-name")
            with threadpool_limits(limits=1):
                info = prep.fit_view(name, raw, available, genes, train, max(dims), output,
                                     cell_lines if name == "depmap" else None)
            generated = output / f"{name}_{max(dims)}.npz"
            data = fusion.legacy_common.load_npz(generated)
            generated.rename(output / f"{name}.npz")
            # Prefixes reproduce independently fitted lower-dimensional full-SVD PCA.
            original = fusion.legacy_common.load_npz(fusion.preprocessing_root(32) / f"seed{seed}/{name}_32.npz")
            np.testing.assert_array_equal(genes, original["genes"])
            n = min(32, max(dims))
            np.testing.assert_allclose(data["embeddings"][:, :n], original["embeddings"][:, :n], atol=1e-11, rtol=1e-10)
            summary.append(dict(seed=seed, **{k: v for k, v in info.items() if not isinstance(v, list)}))
        pd.DataFrame(dict(gene=genes, in_train=train, genept_available=gp_ok, depmap_available=dp_ok,
                          genept_missing_reason=gp_reasons, depmap_missing_reason=dp_reasons)).to_csv(
                          output / "gene_coverage.csv", index=False)
        print(f"PREPARED seed{seed}: GenePT {max(args.genept_dims)}, DepMap {max(args.depmap_dims)} dimensions", flush=True)
    pd.DataFrame(summary).to_csv(root / "summary.csv", index=False)
    files = [p for p in root.rglob("*") if p.is_file()]
    fusion.dump(root / "manifest.json", dict(k562_excluded="ACH-000551" not in cell_lines,
        n_cell_lines=len(cell_lines), fit_scope="available training genes only", pca_solver="full",
        prefix_equivalence_to_original_32_verified=True,
        file_hashes={str(p.relative_to(run)): fusion.digest(p) for p in files}))
