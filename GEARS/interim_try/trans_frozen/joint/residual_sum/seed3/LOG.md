# residual_sum / seed3

Original summation + single-layer SAB residual; train GEARS and the added module jointly.

- Initialize with seed0; read the current simulation split, cached cell/control pairings, and graphs.
- Do not load pretrained weights or freeze parameters; train BatchNorm normally.
- Original GEARS single-cell loss; Adam lr=0.001, weight_decay=0.0005; halve the learning rate each epoch;training 15 epochs, selecting the best model by validation DE MSE.
- best epoch=4，Validation DE MSE=0.11884252。
- Test mse: 0.00511161
- Test pearson: 0.98583344
- Test mse_de: 0.20483896
- Test pearson_de: 0.87865768
- Test pearson_delta: 0.52283445
- Test mse_top20_de_non_dropout: 0.22996689
- Test pearson_delta_top20_de_non_dropout: 0.70205445
- Test frac_opposite_direction_top20_non_dropout: 0.17614679
- Test frac_sigma_below_1_non_dropout: 0.80917431
