# baseline / seed2

原 GEARS，同流程从头训练。

- 随机初始化 seed0；读取当前 seed 的 simulation 划分、缓存细胞/对照配对和图。
- 不加载预训练权重，不冻结任何参数；BatchNorm 正常训练。
- 原 GEARS 单细胞损失；Adam lr=0.001、weight_decay=0.0005；每轮学习率减半；训练 15 轮，按验证 DE MSE 选最佳模型。
- 最佳 epoch=13，验证 DE MSE=0.09728379。
- Test mse: 0.00544990
- Test pearson: 0.98493907
- Test mse_de: 0.24934697
- Test pearson_de: 0.89398797
- Test pearson_delta: 0.52515938
- Test mse_top20_de_non_dropout: 0.27281171
- Test pearson_delta_top20_de_non_dropout: 0.68071209
- Test frac_opposite_direction_top20_non_dropout: 0.18076923
- Test frac_sigma_below_1_non_dropout: 0.80128205
