# sum_mlp

No-attention ablation: apply an MLP per token then sum, retaining the same zero-initialized residual location and adaptation target.

- split seed1；adapter initialization seed0；frozen original GEARS seed1 checkpoint。
- Fit training condition means；All-gene MSE + training DE MSE + 1.0 × residual L2。This differs from original GEARS single-cell quartic-error training, so effects cannot be attributed to architecture alone.
- Trainable parameters 12,608；at most 80 epochs，patience=15；actual 26 epochs。
- Initial predictions match original GEARS numerically; epoch0 is also a selection candidate.
- Validation DE MSE：0.22336477 → 0.18818009（improvement 15.75%），best epoch 11。
- Elapsed 10.5 seconds。
- No test data select methods, epochs, weights, or hyperparameters.
- Batch-position correction: prefix training batches with dummy control to use later positions; mix first/later positions during validation;Weight test residuals exactly by original condition order, cell counts, and actual batch_size=32.
- Test DE MSE：0.15330747；Top20 non-dropout DE MSE：0.18917080。
- Test all-gene MSE：0.00497197；Original GEARS：0.00458886；change +8.35%（positive means worse）。
