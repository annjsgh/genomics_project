# sum_mlp

Original summation + summed per-token MLP residual, with frozen GEARS and no attention.

- split seed1；adapter initialization seed0；frozen GEARS checkpoint from the corresponding seed。
- Fit training condition means；All-gene MSE + training DE MSE + 1.0 × residual L2。This differs from original GEARS single-cell quartic-error training, so effects cannot be attributed to architecture alone.
- Trainable parameters 12,608；at most 80 epochs，patience=15；actual 26 epochs。
- Initial predictions match original GEARS numerically; epoch0 is also a selection candidate.
- Validation DE MSE：0.22336477 → 0.18818012（improvement 15.75%），best epoch 11。
- Elapsed 10.7 seconds。
- No test data select methods, epochs, weights, or hyperparameters.
- Batch-position correction: prefix training batches with dummy control to use later positions; mix first/later positions during validation;Weight test residuals exactly by original condition order, cell counts, and actual GEARS batch_size.
- test mse: 0.00497197; GEARS: 0.00458886
- test mse_de: 0.15330746; GEARS: 0.17536138
- test pearson: 0.98622741; GEARS: 0.98720311
- test pearson_de: 0.88026005; GEARS: 0.87509670
- test mse_top20_de_non_dropout: 0.18917080; GEARS: 0.21363852
- test pearson_delta: 0.59351923; GEARS: 0.58330831
