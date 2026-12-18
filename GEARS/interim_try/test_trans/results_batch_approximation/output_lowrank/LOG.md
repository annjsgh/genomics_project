# output_lowrank

Freeze GEARS; use SAB to encode perturbation sets and correct expression through a low-rank basis of training residuals.

- split seed1；adapter initialization seed0；frozen original GEARS seed1 checkpoint。
- Fit training condition means；All-gene MSE + training DE MSE + 1.0 × residual L2。This differs from original GEARS single-cell quartic-error training, so effects cannot be attributed to architecture alone.
- Trainable parameters 26,256；at most 80 epochs，patience=15；actual 29 epochs。
- Initial predictions match original GEARS numerically; epoch0 is also a selection candidate.
- Validation DE MSE：0.22336473 → 0.20750287（improvement 7.10%），best epoch 14。
- Elapsed 3.5 seconds。
- No test data select methods, epochs, weights, or hyperparameters.
- Test DE MSE：0.15495844；Top20 non-dropout DE MSE：0.18985235。
