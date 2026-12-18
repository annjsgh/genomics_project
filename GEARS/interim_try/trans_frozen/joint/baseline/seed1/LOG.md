# baseline / seed1

Original GEARS trained from scratch under the matched protocol.

- Initialize with seed0; read the current simulation split, cached cell/control pairings, and graphs.
- Do not load pretrained weights or freeze parameters; train BatchNorm normally.
- Original GEARS single-cell loss; Adam lr=0.001, weight_decay=0.0005; halve the learning rate each epoch;training 15 epochs, selecting the best model by validation DE MSE.
- best epoch=9，Validation DE MSE=0.19805251。
- Test mse: 0.00439873
- Test pearson: 0.98748714
- Test mse_de: 0.16961667
- Test pearson_de: 0.87204747
- Test pearson_delta: 0.57561604
- Test mse_top20_de_non_dropout: 0.21157400
- Test pearson_delta_top20_de_non_dropout: 0.71999327
- Test frac_opposite_direction_top20_non_dropout: 0.14766355
- Test frac_sigma_below_1_non_dropout: 0.85654206
