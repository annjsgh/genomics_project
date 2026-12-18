# sum_mlp / seed2

Original summation + summed per-token MLP residual; train GEARS and the added module jointly.

- Initialize with seed0; read the current simulation split, cached cell/control pairings, and graphs.
- Do not load pretrained weights or freeze parameters; train BatchNorm normally.
- Original GEARS single-cell loss; Adam lr=0.001, weight_decay=0.0005; halve the learning rate each epoch;training 15 epochs, selecting the best model by validation DE MSE.
- best epoch=13，Validation DE MSE=0.10140077。
- Test mse: 0.00509056
- Test pearson: 0.98577332
- Test mse_de: 0.25184712
- Test pearson_de: 0.89383103
- Test pearson_delta: 0.52938398
- Test mse_top20_de_non_dropout: 0.27582023
- Test pearson_delta_top20_de_non_dropout: 0.68815036
- Test frac_opposite_direction_top20_non_dropout: 0.17435897
- Test frac_sigma_below_1_non_dropout: 0.80854701
