# residual_sum

Original summation + zero-initialized single-layer SAB residual, with frozen GEARS.

- split seed5；adapter initialization seed0；frozen GEARS checkpoint from the corresponding seed。
- Fit training condition means；All-gene MSE + training DE MSE + 1.0 × residual L2。This differs from original GEARS single-cell quartic-error training, so effects cannot be attributed to architecture alone.
- Trainable parameters 29,376；at most 80 epochs，patience=15；actual 27 epochs。
- Initial predictions match original GEARS numerically; epoch0 is also a selection candidate.
- Validation DE MSE：0.18904355 → 0.14205696（improvement 24.85%），best epoch 12。
- Elapsed 11.0 seconds。
- No test data select methods, epochs, weights, or hyperparameters.
- Batch-position correction: prefix training batches with dummy control to use later positions; mix first/later positions during validation;Weight test residuals exactly by original condition order, cell counts, and actual GEARS batch_size.
- test mse: 0.00620685; GEARS: 0.00515599
- test mse_de: 0.24999223; GEARS: 0.29642963
- test pearson: 0.98257268; GEARS: 0.98511385
- test pearson_de: 0.86794242; GEARS: 0.86112015
- test mse_top20_de_non_dropout: 0.29017672; GEARS: 0.34263588
- test pearson_delta: 0.54073844; GEARS: 0.52683058
