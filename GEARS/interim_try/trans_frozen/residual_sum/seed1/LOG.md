# residual_sum

Original summation + zero-initialized single-layer SAB residual, with frozen GEARS.

- split seed1；adapter initialization seed0；frozen GEARS checkpoint from the corresponding seed。
- Fit training condition means；All-gene MSE + training DE MSE + 1.0 × residual L2。This differs from original GEARS single-cell quartic-error training, so effects cannot be attributed to architecture alone.
- Trainable parameters 29,376；at most 80 epochs，patience=15；actual 26 epochs。
- Initial predictions match original GEARS numerically; epoch0 is also a selection candidate.
- Validation DE MSE：0.22336477 → 0.18896708（improvement 15.40%），best epoch 11。
- Elapsed 11.1 seconds。
- No test data select methods, epochs, weights, or hyperparameters.
- Batch-position correction: prefix training batches with dummy control to use later positions; mix first/later positions during validation;Weight test residuals exactly by original condition order, cell counts, and actual GEARS batch_size.
- test mse: 0.00501852; GEARS: 0.00458886
- test mse_de: 0.15401412; GEARS: 0.17536138
- test pearson: 0.98612938; GEARS: 0.98720311
- test pearson_de: 0.87992368; GEARS: 0.87509670
- test mse_top20_de_non_dropout: 0.18924299; GEARS: 0.21363852
- test pearson_delta: 0.59073929; GEARS: 0.58330831
