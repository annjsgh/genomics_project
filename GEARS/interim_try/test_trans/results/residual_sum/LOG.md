# residual_sum

Retain GEARS summation and pert_fuse; add a zero-initialized single-layer SAB residual for single and double perturbations.

- split seed1；adapter initialization seed0；frozen original GEARS seed1 checkpoint。
- Fit training condition means；All-gene MSE + training DE MSE + 1.0 × residual L2。This differs from original GEARS single-cell quartic-error training, so effects cannot be attributed to architecture alone.
- Trainable parameters 29,376；at most 80 epochs，patience=15；actual 26 epochs。
- Initial predictions match original GEARS numerically; epoch0 is also a selection candidate.
- Validation DE MSE：0.22336477 → 0.18896708（improvement 15.40%），best epoch 11。
- Elapsed 10.7 seconds。
- No test data select methods, epochs, weights, or hyperparameters.
- Batch-position correction: prefix training batches with dummy control to use later positions; mix first/later positions during validation;Weight test residuals exactly by original condition order, cell counts, and actual batch_size=32.
- Test DE MSE：0.15401413；Top20 non-dropout DE MSE：0.18924301。
- Test all-gene MSE：0.00501852；Original GEARS：0.00458886；change +9.36%（positive means worse）。
