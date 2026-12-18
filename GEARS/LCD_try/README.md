# Iterative Latent Interaction Model

Run from the project root:

```powershell
.\genomic_proenv\Scripts\python.exe GEARS/LCD_try/test_models.py
.\genomic_proenv\Scripts\python.exe GEARS/LCD_try/test_protocol.py
.\genomic_proenv\Scripts\python.exe -u GEARS/LCD_try/run_all.py
.\genomic_proenv\Scripts\python.exe GEARS/LCD_try/verify_results.py
```

Resume the same configuration with `run_all.py --resume`. Use `--device` for CPU/CUDA; CUDA is the default when available. Artifacts are stored here. Existing data, GEARS, additive baselines, historical results, and notebooks are read only; input hashes are checked.

## Base and latent state

Reuse **Additive + GEARS**: use observed training-single means when available and GEARS single predictions otherwise. Read existing caches without reimplementing additive construction or single inference. This is not All-GEARS additive. GEARS remains frozen; no GenePT or DepMap is included.

Let `b_AB` be the cached additive prediction, `c` the training Control mean, and `state_scale` the training additive-delta RMS:

```text
u = (b_AB - c) / state_scale
z0 = Encoder(u)
p_AB = InteractionProjection([eA + eB, eA * eB, abs(eA - eB)])
z(t+1) = z(t) + eta * UpdateMLP([z(t), p_AB])
residual_hat = Decoder(zT - z0)
expression_hat = b_AB + residual_hat
```

Encoder is `Linear(5045,d)+GELU`; interaction projection is `Linear(192,d)+GELU`; the shared update is `Linear(2d,64)+GELU+Linear(64,d)`. Decoder is bias-free `Linear(d,5045)` with zero-initialized weights. Zero latent displacement always gives zero correction. Train only these new modules.

The state uses one training RMS to preserve relative gene amplitudes and the zero-change origin. GEARS tokens use training-token means/SDs. Both scaling steps fit training data only. This LCD-inspired deterministic module has no diffusion noise, score matching, or causal-identification guarantee.

| Model | Meaning |
|---|---|
| `additive_gears` | Reused additive prediction, zero correction |
| `residual_mlp` | Reused GEARS-only symmetric-feature MLP residual |
| `mlp_state` | One state-conditioned update `eta*f(z0,p)`, without recursion |
| `iterative_residual` | Two or three shared nonlinear state updates |

One-step and iterative models share the same module designs and parameter counts for the same latent dimension. Fixed controls use latent_dim32, eta0.5, lambda0.01, lr0.001, with one versus three steps. At fixed eta, more steps also increase total update duration, so this compares complete iterative schemes.

## Training and selection

Reuse `truth_mean - base_prediction` from existing residual caches:

```text
loss = mean((predicted_residual - target_residual)^2)
       + lambda_residual * mean(predicted_residual^2)
```

Use AdamW weight_decay0.01, batch32, initialization seed0, cosine scheduling, gradient clipping1, at most160 epochs, minimum20 epochs, and patience20. Log train MSE, amplitude penalty, objective, validation MSE, learning rate, and duration each epoch. Select checkpoints by **unregularized validation all-gene residual MSE**, including the zero-correction epoch0.

Prespecified grid: latent_dim `[32,64]`, eta `[0.25,0.5,1]`, lambda `[0,0.01,0.1]`, lr `[0.0003,0.001]`. There are 36 one-step and 72 iterative configurations (2/3 steps), totaling 540 fits across five splits. The grid is stored in `search_grid.csv` and `experiment.json`.

Select main configurations by each split's own validation Top20 non-dropout DE MSE. Only validation DE indices are read. Alternative `mlp_state_allgene` / `iterative_allgene` configurations use validation all-gene MSE. Ties use fixed dimension, step, eta, regularization, and learning-rate order. Fixed paired ablations are also retained.

Training and selection access train/val only. Lock selection CSVs and checkpoint hashes before reading test truth. Test expression does not enter inputs, scaling, losses, early stopping, or selection. Candidate trials contain validation metrics, not test rankings.

Training/validation/test double-pair counts are `39/18/71, 37/11/80, 32/22/74, 40/14/74, 32/19/77`. Reports include all test doubles, Additive eligibility, and official 2/2, 1/2, 0/2 Seen groups. Retain all-gene and Top20 DE MSE, and Pearson/R² changes from training Control. Average conditions equally within splits, then splits equally, with sample SD.

## Outputs

- `trials/<family>/<config>/seed*/`: checkpoints, epoch logs, histories, and validation metrics.
- `validation_trials.csv`: all validation results.
- `selected_configs.csv`: main, all-gene-selected, and fixed paired choices per split.
- `results/<model>/seed*/`: locked test predictions and condition/group metrics.
- `report_results/`: summaries, reports, plots, and protocol checks.

The original MLP did not receive this 540-trial search budget; main comparisons combine architecture and tuning changes. Fixed controls provide supplementary evidence. For unseen genes, residuals may also correct GEARS single-prediction errors, so they are not all biological synergy/suppression.
