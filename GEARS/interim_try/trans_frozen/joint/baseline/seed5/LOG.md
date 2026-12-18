# baseline / seed5

Original GEARS trained from scratch under the matched protocol.

- Initialize with seed0; read the current simulation split, cached cell/control pairings, and graphs.
- Do not load pretrained weights or freeze parameters; train BatchNorm normally.
- Original GEARS single-cell loss; Adam lr=0.001, weight_decay=0.0005; halve the learning rate each epoch;training 15 epochs, selecting the best model by validation DE MSE.
- best epoch=15，Validation DE MSE=0.18921322。
- Test mse: 0.00521068
- Test pearson: 0.98502278
- Test mse_de: 0.29427397
- Test pearson_de: 0.86288537
- Test pearson_delta: 0.52508349
- Test mse_top20_de_non_dropout: 0.33755422
- Test pearson_delta_top20_de_non_dropout: 0.70121567
- Test frac_opposite_direction_top20_non_dropout: 0.17435897
- Test frac_sigma_below_1_non_dropout: 0.78547009
