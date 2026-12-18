# sum_mlp

Original summation + summed per-token MLP residual, with frozen GEARS and no attention.

- split seed4；adapter initialization seed0；frozen GEARS checkpoint from the corresponding seed。
- Fit training condition means；All-gene MSE + training DE MSE + 1.0 × residual L2。This differs from original GEARS single-cell quartic-error training, so effects cannot be attributed to architecture alone.
- Trainable parameters 12,608；at most 80 epochs，patience=15；actual 28 epochs。
- Initial predictions match original GEARS numerically; epoch0 is also a selection candidate.
- Validation DE MSE：0.12346411 → 0.11288228（improvement 8.57%），best epoch 13。
- Elapsed 11.0 seconds。
- No test data select methods, epochs, weights, or hyperparameters.
- Batch-position correction: prefix training batches with dummy control to use later positions; mix first/later positions during validation;Weight test residuals exactly by original condition order, cell counts, and actual GEARS batch_size.
- test mse: 0.00550224; GEARS: 0.00418537
- test mse_de: 0.12903140; GEARS: 0.14710415
- test pearson: 0.98507987; GEARS: 0.98844090
- test pearson_de: 0.87762287; GEARS: 0.87525233
- test mse_top20_de_non_dropout: 0.15243031; GEARS: 0.17255351
- test pearson_delta: 0.55274433; GEARS: 0.54253824
