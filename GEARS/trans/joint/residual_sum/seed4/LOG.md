# residual_sum / seed4

原求和 + 单层 SAB 残差；GEARS 与新增模块共同训练。

- 随机初始化 seed0；读取当前 seed 的 simulation 划分、缓存细胞/对照配对和图。
- 不加载预训练权重，不冻结任何参数；BatchNorm 正常训练。
- 原 GEARS 单细胞损失；Adam lr=0.001、weight_decay=0.0005；每轮学习率减半；训练 15 轮，按验证 DE MSE 选最佳模型。
- 最佳 epoch=2，验证 DE MSE=0.11446404。
- Test mse: 0.00707976
- Test pearson: 0.98098556
- Test mse_de: 0.15105461
- Test pearson_de: 0.87236205
- Test pearson_delta: 0.48895446
- Test mse_top20_de_non_dropout: 0.17253916
- Test pearson_delta_top20_de_non_dropout: 0.66954482
- Test frac_opposite_direction_top20_non_dropout: 0.21531532
- Test frac_sigma_below_1_non_dropout: 0.82657658
