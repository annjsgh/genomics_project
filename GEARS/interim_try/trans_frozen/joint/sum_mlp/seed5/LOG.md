# sum_mlp / seed5

Original summation + summed per-token MLP residual; train GEARS and the added module jointly.

- Initialize with seed0; read the current simulation split, cached cell/control pairings, and graphs.
- Do not load pretrained weights or freeze parameters; train BatchNorm normally.
- Original GEARS single-cell loss; Adam lr=0.001, weight_decay=0.0005; halve the learning rate each epoch;training 15 epochs, selecting the best model by validation DE MSE.
- best epoch=7，Validation DE MSE=0.18565215。
- Test mse: 0.00504901
- Test pearson: 0.98544879
- Test mse_de: 0.29396531
- Test pearson_de: 0.86395141
- Test pearson_delta: 0.52696749
- Test mse_top20_de_non_dropout: 0.33616623
- Test pearson_delta_top20_de_non_dropout: 0.70250345
- Test frac_opposite_direction_top20_non_dropout: 0.17008547
- Test frac_sigma_below_1_non_dropout: 0.78760684
