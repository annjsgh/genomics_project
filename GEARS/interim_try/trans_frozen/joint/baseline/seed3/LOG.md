# baseline / seed3

Original GEARS trained from scratch under the matched protocol.

- Initialize with seed0; read the current simulation split, cached cell/control pairings, and graphs.
- Do not load pretrained weights or freeze parameters; train BatchNorm normally.
- Original GEARS single-cell loss; Adam lr=0.001, weight_decay=0.0005; halve the learning rate each epoch;training 15 epochs, selecting the best model by validation DE MSE.
- best epoch=4，Validation DE MSE=0.11987142。
- Test mse: 0.00474887
- Test pearson: 0.98660382
- Test mse_de: 0.19603845
- Test pearson_de: 0.87775295
- Test pearson_delta: 0.50912711
- Test mse_top20_de_non_dropout: 0.22448574
- Test pearson_delta_top20_de_non_dropout: 0.67421752
- Test frac_opposite_direction_top20_non_dropout: 0.18486239
- Test frac_sigma_below_1_non_dropout: 0.81238532
