# set_transformer, split 1

- Train/validation pairs: 39/18.
- Frozen GEARS pre-sum tokens; only new residual model fitted.
- Training target: observed mean minus cached Additive+GEARS prediction.
- Loss and checkpoint selection: all-gene residual MSE; no DE loss.
- Best validation residual MSE: 0.0025757007.
- Zero residual is a candidate; test labels not loaded during fitting.
- Elapsed: 0.591 seconds.

- Final test pairs: 71; Top-20 DE MSE: 0.18741980.
