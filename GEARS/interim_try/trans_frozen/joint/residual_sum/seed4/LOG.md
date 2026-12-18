# residual_sum / seed4

Original summation + single-layer SAB residual; train GEARS and the added module jointly.

- Initialize with seed0; read the current simulation split, cached cell/control pairings, and graphs.
- Do not load pretrained weights or freeze parameters; train BatchNorm normally.
- Original GEARS single-cell loss; Adam lr=0.001, weight_decay=0.0005; halve the learning rate each epoch;training 15 epochs, selecting the best model by validation DE MSE.
- best epoch=2，Validation DE MSE=0.11446404。
- Test mse: 0.00707976
- Test pearson: 0.98098556
- Test mse_de: 0.15105461
- Test pearson_de: 0.87236205
- Test pearson_delta: 0.48895446
- Test mse_top20_de_non_dropout: 0.17253916
- Test pearson_delta_top20_de_non_dropout: 0.66954482
- Test frac_opposite_direction_top20_non_dropout: 0.21531532
- Test frac_sigma_below_1_non_dropout: 0.82657658
