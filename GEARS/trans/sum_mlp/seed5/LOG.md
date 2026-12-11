# sum_mlp

原求和 + 逐 token MLP 求和残差，冻结 GEARS；不使用 attention。

- 划分 seed5；适配器初始化 seed0；冻结对应 seed 的 GEARS checkpoint。
- 训练条件均值拟合；全基因 MSE + 训练 DE MSE + 1.0 × 残差 L2。与原 GEARS 单细胞四次误差训练不同，不能单独归因于结构。
- 可训练参数 12,608；最多 80 epochs，patience=15；实际 48 epochs。
- 初始预测通过与原 GEARS 数值一致性检查；epoch0 也参与选择。
- 验证 DE MSE：0.18904355 → 0.14450589（改善 23.56%），最佳 epoch 33。
- 耗时 19.1 秒。
- 未使用测试集选择方法、epoch、权重或超参数。
- batch 位置校正：训练以 dummy control 前缀统一后续位置；验证混合首位/后续位；测试依据原条件顺序、细胞数及实际 GEARS batch_size 精确加权残差。
- test mse: 0.00633023; GEARS: 0.00515599
- test mse_de: 0.25602876; GEARS: 0.29642963
- test pearson: 0.98228895; GEARS: 0.98511385
- test pearson_de: 0.86910422; GEARS: 0.86112015
- test mse_top20_de_non_dropout: 0.29342027; GEARS: 0.34263588
- test pearson_delta: 0.53588413; GEARS: 0.52683058
