# Fusion residual experiments without PCA

Run from the project root:

```powershell
.\genomic_proenv\Scripts\python.exe -u GEARS/new_embeddings/no_pca/run_all.py
# Resume the same configuration by adding --resume.
.\genomic_proenv\Scripts\python.exe GEARS/new_embeddings/no_pca/verify_results.py
```

Three fusions × SAB+PMA, MLP, Ridge, RBF Kernel Ridge × five existing splits give 60 experiments.

- GenePT retains 1536 original dimensions with per-gene L2 normalization.
- DepMap excludes K562 and retains 1360 cell-line features. Imputation and standardization fit available training genes only.
- Missing genes retain zero vectors and availability flags without dropping test pairs. Token dimensions are 2962 for both views, 1601 for GenePT, and 1425 for DepMap, including frozen 64-dimensional GEARS and availability flags.
- No PCA is used, but neural branches retain the trainable `Linear(input_dim,64)+GELU` projection. Only residual modules are trained.
- Reuse existing Additive+GEARS caches, losses, validation all-gene residual MSE selection, regularization grids, and zero-correction candidates from fixed-dimension experiments.
- Reuse both baselines and GEARS-only results. Lock all 60 models before accessing test truth.

Original inputs and results remain unchanged. Ridge uses equivalent compact checkpoints with predictions verified before/after conversion.

`experiment/features/` stores features and preprocessors; `results/` stores checkpoints, histories, predictions, and condition metrics; `report_results/` contains five-split summaries, Additive and Seen groups, and fixed32/validation-selected PCA references. Main tables evaluate test doubles only. Pearson/R² use changes from training Control.
