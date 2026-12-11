# residual_sum

保留 GEARS 求和及 pert_fuse；增加单层 SAB 的零初始化残差，单/双基因均启用。

- 划分 seed1；适配器初始化 seed0；冻结原 GEARS seed1 checkpoint。
- 训练条件均值拟合；全基因 MSE + 训练 DE MSE + 1.0 × 残差 L2。与原 GEARS 单细胞四次误差训练不同，不能单独归因于结构。
- 可训练参数 29,376；最多 80 epochs，patience=15；实际 26 epochs。
- 初始预测通过与原 GEARS 数值一致性检查；epoch0 也参与选择。
- 验证 DE MSE：0.22336473 → 0.18876113（改善 15.49%），最佳 epoch 11。
- 耗时 7.2 秒。
- 未使用测试集选择方法、epoch、权重或超参数。
- 测试 DE MSE：0.15392242；Top20 non-dropout DE MSE：0.18906325。
