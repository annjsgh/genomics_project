# baseline / seed3

原 GEARS，同流程从头训练。

- 随机初始化 seed0；读取当前 seed 的 simulation 划分、缓存细胞/对照配对和图。
- 不加载预训练权重，不冻结任何参数；BatchNorm 正常训练。
- 原 GEARS 单细胞损失；Adam lr=0.001、weight_decay=0.0005；每轮学习率减半；训练 15 轮，按验证 DE MSE 选最佳模型。
- 最佳 epoch=4，验证 DE MSE=0.11987142。
- Test mse: 0.00474887
- Test pearson: 0.98660382
- Test mse_de: 0.19603845
- Test pearson_de: 0.87775295
- Test pearson_delta: 0.50912711
- Test mse_top20_de_non_dropout: 0.22448574
- Test pearson_delta_top20_de_non_dropout: 0.67421752
- Test frac_opposite_direction_top20_non_dropout: 0.18486239
- Test frac_sigma_below_1_non_dropout: 0.81238532
