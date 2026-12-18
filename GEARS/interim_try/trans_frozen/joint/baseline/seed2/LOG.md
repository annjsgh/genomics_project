# baseline / seed2

Original GEARS trained from scratch under the matched protocol.

- Initialize with seed0; read the current simulation split, cached cell/control pairings, and graphs.
- Do not load pretrained weights or freeze parameters; train BatchNorm normally.
- Original GEARS single-cell loss; Adam lr=0.001, weight_decay=0.0005; halve the learning rate each epoch;training 15 epochs, selecting the best model by validation DE MSE.
- best epoch=13，Validation DE MSE=0.09728379。
- Test mse: 0.00544990
- Test pearson: 0.98493907
- Test mse_de: 0.24934697
- Test pearson_de: 0.89398797
- Test pearson_delta: 0.52515938
- Test mse_top20_de_non_dropout: 0.27281171
- Test pearson_delta_top20_de_non_dropout: 0.68071209
- Test frac_opposite_direction_top20_non_dropout: 0.18076923
- Test frac_sigma_below_1_non_dropout: 0.80128205
