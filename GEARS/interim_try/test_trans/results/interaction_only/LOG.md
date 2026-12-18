# interaction_only

Retain the original path but apply SAB residuals only to double perturbations; single-gene predictions remain unchanged.

- split seed1；adapter initialization seed0；frozen original GEARS seed1 checkpoint。
- Fit training condition means；All-gene MSE + training DE MSE + 1.0 × residual L2。This differs from original GEARS single-cell quartic-error training, so effects cannot be attributed to architecture alone.
- Trainable parameters 29,376；at most 80 epochs，patience=15；actual 61 epochs。
- Initial predictions match original GEARS numerically; epoch0 is also a selection candidate.
- Validation DE MSE：0.22336477 → 0.19803093（improvement 11.34%），best epoch 46。
- Elapsed 24.6 seconds。
- No test data select methods, epochs, weights, or hyperparameters.
- Batch-position correction: prefix training batches with dummy control to use later positions; mix first/later positions during validation;Weight test residuals exactly by original condition order, cell counts, and actual batch_size=32.
- Test DE MSE：0.16105186；Top20 non-dropout DE MSE：0.19540840。
- Test all-gene MSE：0.00488197；Original GEARS：0.00458886；change +6.39%（positive means worse）。
