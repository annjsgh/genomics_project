# residual_sum

Original summation + zero-initialized single-layer SAB residual, with frozen GEARS.

- split seed2；adapter initialization seed0；frozen GEARS checkpoint from the corresponding seed。
- Fit training condition means；All-gene MSE + training DE MSE + 1.0 × residual L2。This differs from original GEARS single-cell quartic-error training, so effects cannot be attributed to architecture alone.
- Trainable parameters 29,376；at most 80 epochs，patience=15；actual 19 epochs。
- Initial predictions match original GEARS numerically; epoch0 is also a selection candidate.
- Validation DE MSE：0.10221672 → 0.09278866（improvement 9.22%），best epoch 4。
- Elapsed 7.1 seconds。
- No test data select methods, epochs, weights, or hyperparameters.
- Batch-position correction: prefix training batches with dummy control to use later positions; mix first/later positions during validation;Weight test residuals exactly by original condition order, cell counts, and actual GEARS batch_size.
- test mse: 0.00648098; GEARS: 0.00472301
- test mse_de: 0.22325414; GEARS: 0.25458861
- test pearson: 0.98227921; GEARS: 0.98661323
- test pearson_de: 0.89357152; GEARS: 0.89138989
- test mse_top20_de_non_dropout: 0.24628450; GEARS: 0.28157008
- test pearson_delta: 0.53755374; GEARS: 0.53368456
