# set_transformer, split 3

- Train/validation pairs: 32/22.
- Frozen GEARS pre-sum tokens; only new residual model fitted.
- Training target: observed mean minus cached Additive+GEARS prediction.
- Loss and checkpoint selection: all-gene residual MSE; no DE loss.
- Best validation residual MSE: 0.0036599062.
- Zero residual is a candidate; test labels not loaded during fitting.
- Elapsed: 0.162 seconds.

- Final test pairs: 74; Top-20 DE MSE: 0.17388538.
