# residual_sum / seed5

Original summation + single-layer SAB residual; train GEARS and the added module jointly.

- Initialize with seed0; read the current simulation split, cached cell/control pairings, and graphs.
- Do not load pretrained weights or freeze parameters; train BatchNorm normally.
- Original GEARS single-cell loss; Adam lr=0.001, weight_decay=0.0005; halve the learning rate each epoch;training 15 epochs, selecting the best model by validation DE MSE.
- best epoch=13，Validation DE MSE=0.18146972。
- Test mse: 0.00515149
- Test pearson: 0.98514780
- Test mse_de: 0.28957751
- Test pearson_de: 0.86305063
- Test pearson_delta: 0.53151477
- Test mse_top20_de_non_dropout: 0.33312318
- Test pearson_delta_top20_de_non_dropout: 0.69734299
- Test frac_opposite_direction_top20_non_dropout: 0.17094017
- Test frac_sigma_below_1_non_dropout: 0.78547009
