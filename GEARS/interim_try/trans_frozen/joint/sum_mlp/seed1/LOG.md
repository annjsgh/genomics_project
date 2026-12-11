# sum_mlp / seed1

原求和 + 逐 token MLP 求和残差；GEARS 与新增模块共同训练。

- 随机初始化 seed0；读取当前 seed 的 simulation 划分、缓存细胞/对照配对和图。
- 不加载预训练权重，不冻结任何参数；BatchNorm 正常训练。
- 原 GEARS 单细胞损失；Adam lr=0.001、weight_decay=0.0005；每轮学习率减半；训练 15 轮，按验证 DE MSE 选最佳模型。
- 最佳 epoch=1，验证 DE MSE=0.22006592。
- Test mse: 0.00559979
- Test pearson: 0.98375551
- Test mse_de: 0.18641979
- Test pearson_de: 0.86954080
- Test pearson_delta: 0.51498286
- Test mse_top20_de_non_dropout: 0.22718763
- Test pearson_delta_top20_de_non_dropout: 0.70269244
- Test frac_opposite_direction_top20_non_dropout: 0.16028037
- Test frac_sigma_below_1_non_dropout: 0.82897196
