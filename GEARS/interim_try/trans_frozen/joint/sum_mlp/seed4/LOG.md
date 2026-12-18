# sum_mlp / seed4

Original summation + summed per-token MLP residual; train GEARS and the added module jointly.

- Initialize with seed0; read the current simulation split, cached cell/control pairings, and graphs.
- Do not load pretrained weights or freeze parameters; train BatchNorm normally.
- Original GEARS single-cell loss; Adam lr=0.001, weight_decay=0.0005; halve the learning rate each epoch;training 15 epochs, selecting the best model by validation DE MSE.
- best epoch=5，Validation DE MSE=0.12702569。
- Test mse: 0.00372486
- Test pearson: 0.98946447
- Test mse_de: 0.15425785
- Test pearson_de: 0.87584645
- Test pearson_delta: 0.54804224
- Test mse_top20_de_non_dropout: 0.17904177
- Test pearson_delta_top20_de_non_dropout: 0.73561438
- Test frac_opposite_direction_top20_non_dropout: 0.15765766
- Test frac_sigma_below_1_non_dropout: 0.86126126
