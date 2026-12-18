# sum_mlp

Original summation + summed per-token MLP residual, with frozen GEARS and no attention.

- split seed5；adapter initialization seed0；frozen GEARS checkpoint from the corresponding seed。
- Fit training condition means；All-gene MSE + training DE MSE + 1.0 × residual L2。This differs from original GEARS single-cell quartic-error training, so effects cannot be attributed to architecture alone.
- Trainable parameters 12,608；at most 80 epochs，patience=15；actual 48 epochs。
- Initial predictions match original GEARS numerically; epoch0 is also a selection candidate.
- Validation DE MSE：0.18904355 → 0.14450589（improvement 23.56%），best epoch 33。
- Elapsed 19.1 seconds。
- No test data select methods, epochs, weights, or hyperparameters.
- Batch-position correction: prefix training batches with dummy control to use later positions; mix first/later positions during validation;Weight test residuals exactly by original condition order, cell counts, and actual GEARS batch_size.
- test mse: 0.00633023; GEARS: 0.00515599
- test mse_de: 0.25602876; GEARS: 0.29642963
- test pearson: 0.98228895; GEARS: 0.98511385
- test pearson_de: 0.86910422; GEARS: 0.86112015
- test mse_top20_de_non_dropout: 0.29342027; GEARS: 0.34263588
- test pearson_delta: 0.53588413; GEARS: 0.52683058
