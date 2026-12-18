# Set Transformer: seed1 experiments

This directory contains model extensions, training scripts, checkpoints, logs, and comparison plots. Original GEARS code and historical results are retained.

Run from the project root using existing data and CUDA:

```powershell
.\genomic_proenv\Scripts\python.exe GEARS/interim_try/test_trans/run_experiments.py
.\genomic_proenv\Scripts\python.exe GEARS/interim_try/test_trans/compare.py
```

## Models and training

- `residual_sum`: retain summation and `pert_fuse`, adding a zero-initialized single-layer SAB residual.
- `interaction_only`: apply that residual to double perturbations only; preserve single-gene predictions.
- `output_lowrank`: freeze GEARS and use SAB to predict 16-dimensional SVD coefficients of training residuals for output correction.
- `sum_mlp`: no-attention ablation using a per-token MLP and summation at the same residual location.

The first three are Set Transformer candidates; the fourth is a no-attention control. All reuse the GEARS seed1 checkpoint, freeze original weights and BatchNorm, and initialize adapters with seed0. The original simulation seed1 split has 138 non-control training conditions, 31 validation conditions, and 107 test conditions. Fit equally weighted training condition means with all-gene MSE + training DE MSE + residual L2, rather than the original GEARS single-cell quartic-error objective.

Use AdamW with lr=0.001, weight_decay=0.01, cosine scheduling, at most 80 epochs, and early stopping with patience=15 after at least 15 epochs. Select checkpoints by validation DE MSE, including epoch0 (the original model). Test metrics do not select hyperparameters. Only adapters are trained; this is not training a Set Transformer from scratch. Timing excludes data loading and final evaluation.

## Matched comparisons

In evaluation mode, Control expression enters the original model only at the output. Adapter-induced prediction differences therefore do not depend on sampled Control cells. Add these differences to original saved prediction means to preserve the original pairing.

Existing GEARS coexpression edges cover only the first sample in each batch. Compute first-position and later-position contexts separately and weight differences by the original condition order and cell counts. Original `get_dataloader()` uses `batch_size=32`, ignoring `test_batch_size`. Prefix training batches with dummy Control; mix validation contexts with weights 1/32 and 31/32.

Reconstructed baseline conditions match original `mse_de` and `mse_top20_de_non_dropout`; zero-initialized adapters reproduce original predictions. Perturbation vocabulary follows `PertData(default_pert_graph=False)`, with gene order checked. SVD uses training residuals only.

`results_batch_approximation/` archives the initial uncorrected batch approximation and is **excluded from final comparisons**. Use `results/`, `RESULTS.md`, `comparison.csv`, and `comparison.png`. Method settings and histories are in `results/<method>/LOG.md`.

These seed1-only results are exploratory. Improvements combine residual adaptation and a changed training target, and cannot all be attributed to attention.
