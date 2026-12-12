# mean_residual, split 5

- Train/validation pairs: 32/19.
- Frozen GEARS pre-sum tokens; only new residual model fitted.
- Training target: observed mean minus cached Additive+GEARS prediction.
- Loss and checkpoint selection: all-gene residual MSE; no DE loss.
- Best validation residual MSE: 0.0030877693.
- Zero residual is a candidate; test labels not loaded during fitting.
- Elapsed: 0.005 seconds.

- Final test pairs: 77; Top-20 DE MSE: 0.28696617.
