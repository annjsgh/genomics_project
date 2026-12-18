# sum_mlp / seed1

Original summation + summed per-token MLP residual; train GEARS and the added module jointly.

- Initialize with seed0; read the current simulation split, cached cell/control pairings, and graphs.
- Do not load pretrained weights or freeze parameters; train BatchNorm normally.
- Original GEARS single-cell loss; Adam lr=0.001, weight_decay=0.0005; halve the learning rate each epoch;training 15 epochs, selecting the best model by validation DE MSE.
- best epoch=1，Validation DE MSE=0.22006592。
- Test mse: 0.00559979
- Test pearson: 0.98375551
- Test mse_de: 0.18641979
- Test pearson_de: 0.86954080
- Test pearson_delta: 0.51498286
- Test mse_top20_de_non_dropout: 0.22718763
- Test pearson_delta_top20_de_non_dropout: 0.70269244
- Test frac_opposite_direction_top20_non_dropout: 0.16028037
- Test frac_sigma_below_1_non_dropout: 0.82897196
