# residual_sum

Retain GEARS summation and pert_fuse; add a zero-initialized single-layer SAB residual for single and double perturbations.

- split seed1；adapter initialization seed0；frozen original GEARS seed1 checkpoint。
- Fit training condition means；All-gene MSE + training DE MSE + 1.0 × residual L2。This differs from original GEARS single-cell quartic-error training, so effects cannot be attributed to architecture alone.
- Trainable parameters 29,376；at most 80 epochs，patience=15；actual 26 epochs。
- Initial predictions match original GEARS numerically; epoch0 is also a selection candidate.
- Validation DE MSE：0.22336473 → 0.18876113（improvement 15.49%），best epoch 11。
- Elapsed 7.2 seconds。
- No test data select methods, epochs, weights, or hyperparameters.
- Test DE MSE：0.15392242；Top20 non-dropout DE MSE：0.18906325。
