# residual_sum / seed1

Original summation + single-layer SAB residual; train GEARS and the added module jointly.

- Initialize with seed0; read the current simulation split, cached cell/control pairings, and graphs.
- Do not load pretrained weights or freeze parameters; train BatchNorm normally.
- Original GEARS single-cell loss; Adam lr=0.001, weight_decay=0.0005; halve the learning rate each epoch;training 15 epochs, selecting the best model by validation DE MSE.
- best epoch=5，Validation DE MSE=0.21276252。
- Test mse: 0.00435947
- Test pearson: 0.98758956
- Test mse_de: 0.17713693
- Test pearson_de: 0.87193909
- Test pearson_delta: 0.56505808
- Test mse_top20_de_non_dropout: 0.21886556
- Test pearson_delta_top20_de_non_dropout: 0.71517048
- Test frac_opposite_direction_top20_non_dropout: 0.15747664
- Test frac_sigma_below_1_non_dropout: 0.85420561
