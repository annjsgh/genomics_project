# baseline / seed1

原 GEARS，同流程从头训练。

- 随机初始化 seed0；读取当前 seed 的 simulation 划分、缓存细胞/对照配对和图。
- 不加载预训练权重，不冻结任何参数；BatchNorm 正常训练。
- 原 GEARS 单细胞损失；Adam lr=0.001、weight_decay=0.0005；每轮学习率减半；训练 15 轮，按验证 DE MSE 选最佳模型。
- 最佳 epoch=9，验证 DE MSE=0.19805251。
- Test mse: 0.00439873
- Test pearson: 0.98748714
- Test mse_de: 0.16961667
- Test pearson_de: 0.87204747
- Test pearson_delta: 0.57561604
- Test mse_top20_de_non_dropout: 0.21157400
- Test pearson_delta_top20_de_non_dropout: 0.71999327
- Test frac_opposite_direction_top20_non_dropout: 0.14766355
- Test frac_sigma_below_1_non_dropout: 0.85654206
