# set_transformer, split 2

- Train/validation pairs: 37/11.
- Frozen GEARS pre-sum tokens; only new residual model fitted.
- Training target: observed mean minus cached Additive+GEARS prediction.
- Loss and checkpoint selection: all-gene residual MSE; no DE loss.
- Best validation residual MSE: 0.0045359268.
- Zero residual is a candidate; test labels not loaded during fitting.
- Elapsed: 0.407 seconds.

- Final test pairs: 80; Top-20 DE MSE: 0.24484102.
