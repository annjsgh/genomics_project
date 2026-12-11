# residual_sum

原求和 + 单层 SAB 零初始化残差，冻结 GEARS。

- 划分 seed4；适配器初始化 seed0；冻结对应 seed 的 GEARS checkpoint。
- 训练条件均值拟合；全基因 MSE + 训练 DE MSE + 1.0 × 残差 L2。与原 GEARS 单细胞四次误差训练不同，不能单独归因于结构。
- 可训练参数 29,376；最多 80 epochs，patience=15；实际 36 epochs。
- 初始预测通过与原 GEARS 数值一致性检查；epoch0 也参与选择。
- 验证 DE MSE：0.12346411 → 0.11139967（改善 9.77%），最佳 epoch 21。
- 耗时 15.9 秒。
- 未使用测试集选择方法、epoch、权重或超参数。
- batch 位置校正：训练以 dummy control 前缀统一后续位置；验证混合首位/后续位；测试依据原条件顺序、细胞数及实际 GEARS batch_size 精确加权残差。
- test mse: 0.00487967; GEARS: 0.00418537
- test mse_de: 0.12786639; GEARS: 0.14710415
- test pearson: 0.98661880; GEARS: 0.98844090
- test pearson_de: 0.87764073; GEARS: 0.87525233
- test mse_top20_de_non_dropout: 0.15160354; GEARS: 0.17255351
- test pearson_delta: 0.56232007; GEARS: 0.54253824
