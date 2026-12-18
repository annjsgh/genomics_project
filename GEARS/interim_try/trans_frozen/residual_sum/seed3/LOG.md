# residual_sum

Original summation + zero-initialized single-layer SAB residual, with frozen GEARS.

- split seed3；adapter initialization seed0；frozen GEARS checkpoint from the corresponding seed。
- Fit training condition means；All-gene MSE + training DE MSE + 1.0 × residual L2。This differs from original GEARS single-cell quartic-error training, so effects cannot be attributed to architecture alone.
- Trainable parameters 29,376；at most 80 epochs，patience=15；actual 30 epochs。
- Initial predictions match original GEARS numerically; epoch0 is also a selection candidate.
- Validation DE MSE：0.12099108 → 0.10685857（improvement 11.68%），best epoch 15。
- Elapsed 14.0 seconds。
- No test data select methods, epochs, weights, or hyperparameters.
- Batch-position correction: prefix training batches with dummy control to use later positions; mix first/later positions during validation;Weight test residuals exactly by original condition order, cell counts, and actual GEARS batch_size.
- test mse: 0.00616723; GEARS: 0.00450636
- test mse_de: 0.17478409; GEARS: 0.19809063
- test pearson: 0.98330936; GEARS: 0.98734400
- test pearson_de: 0.88150392; GEARS: 0.88059433
- test mse_top20_de_non_dropout: 0.19607343; GEARS: 0.22419214
- test pearson_delta: 0.53682024; GEARS: 0.54662167
