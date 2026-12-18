# Independent GenePT / DepMap PCA dimension search

Run from the project root:

```powershell
.\genomic_proenv\Scripts\python.exe GEARS/new_embeddings/test_different_PACd/test_protocol.py
.\genomic_proenv\Scripts\python.exe -u GEARS/new_embeddings/test_different_PACd/run_search.py
.\genomic_proenv\Scripts\python.exe GEARS/new_embeddings/test_different_PACd/verify_results.py
```

Search GenePT dimensions `4,8,16,24,32,48,64` and DepMap dimensions `4,8,16,24,32,48,63`: 49 dual-view and 7 configurations per single view, four methods, and five splits, totaling 1260 trials. Reuse fixed32 models with identical training configurations; fit other residual candidates. Do not retrain Additive + GEARS or Mean Residual.

DepMap seed2 has only 64 available training genes, limiting centered PCA to 63 effective dimensions. The search therefore uses maximum dimensions 64/63, not artificial 64/64. Invalid requested dimensions raise an error without fitting test genes or padding components.

## Fixed settings

Reuse additive predictions and train/val residual caches with frozen pre-sum GEARS 64-dimensional tokens. GenePT uses L2 normalization. DepMap excludes K562 and uses training-gene imputation and standardization. Fit centered full-SVD PCA on matched training genes within each split, then use the first d components. The first 32 components match existing PCA32 features. Views may use different dimensions. Missing genes retain zero vectors and availability flags. Token dimension is `64 + GenePT_dim + DepMap_dim + number_of_views`.

Reuse SAB+PMA, MLP, Ridge, and RBF implementations. Neural branches retain the shared 64-dimensional input projection. Training loss, early stopping, and Ridge/RBF candidate selection use validation all-gene residual MSE, including zero correction. Settings: epochs80, patience15, AdamW lr0.001/weight_decay0.01, batch32, initialization seed0.

## Validation selection

1. `all_gene`: select dimensions within each split/fusion/method by validation all-gene residual MSE.
2. `top20_de`: select dimensions in the same scope by validation Top20 non-dropout DE residual MSE, using validation DE indices only. Adding the base gives the same expression MSE.

Each rule also reports `validation_best`, selected across dimensions, fusions, methods, and both baselines by that split's validation error. This is a deployment-style choice, not a test-selected best model. Ties prefer smaller external dimensions, then fixed configuration order. No split borrows another split's validation labels.

Lock all fits and selections with SHA256 before accessing test truth. Evaluate only selected models, without test rankings for the full grid. Reports include all test doubles, Additive subset, and 2/2, 1/2, 0/2 Seen, with all-gene/Top20 DE MSE and change Pearson/R². Summaries use five-split means and sample SD.

## Options and outputs

```powershell
# Independent custom grid.
.\genomic_proenv\Scripts\python.exe GEARS/new_embeddings/test_different_PACd/run_search.py --genept-dims 8 16 32 64 --depmap-dims 8 16 32 63 --run-name custom_grid
# Resume identical settings.
.\genomic_proenv\Scripts\python.exe GEARS/new_embeddings/test_different_PACd/run_search.py --resume
```

The default `grid_search/` contains:

- `search.json`, `dimension_grid.csv`: prespecified settings, dimensions, hashes, and selection lock.
- `features/`: maximum-dimensional PCA features, preprocessors, effective limits, and missing-gene records.
- `trials/`, `validation_trials.csv`: checkpoints, epoch histories, timing, and validation results without test metrics.
- `baseline_validation.csv`: existing baseline validation scores without refitting.
- `selected_configs.csv`, `selected_results/`: locked choices, final predictions, and condition metrics.
- `report_results/`: matched comparisons, Seen groups, fixed32 controls, validation landscape, reports, and protocol audit.

Compact Ridge checkpoints use equivalent `X_centered.T @ dual` predictions, checked on train/val before conversion. Keep `compact_ridge.py` available for pickle loading. Conversion records are in `ridge_storage_conversion.csv`. `validation_landscape.csv` describes cross-split validation averages only; it does not select shared optimal dimensions. Original data, preprocessors, GEARS checkpoints, baselines, and notebooks remain unchanged.
