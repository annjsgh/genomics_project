# output_lowrank

冻结 GEARS；SAB 编码扰动集合，以训练集残差的低秩基底校正最终表达。

- 划分 seed1；适配器初始化 seed0；冻结原 GEARS seed1 checkpoint。
- 训练条件均值拟合；全基因 MSE + 训练 DE MSE + 1.0 × 残差 L2。与原 GEARS 单细胞四次误差训练不同，不能单独归因于结构。
- 可训练参数 26,256；最多 80 epochs，patience=15；实际 29 epochs。
- 初始预测通过与原 GEARS 数值一致性检查；epoch0 也参与选择。
- 验证 DE MSE：0.22336477 → 0.20750287（改善 7.10%），最佳 epoch 14。
- 耗时 7.3 秒。
- 未使用测试集选择方法、epoch、权重或超参数。
- batch 位置校正：训练以 dummy control 前缀统一后续位置；验证混合首位/后续位；测试依据原条件顺序、细胞数及实际 batch_size=32 精确加权残差。
- 测试 DE MSE：0.15495845；Top20 non-dropout DE MSE：0.18985237。
- 测试全基因 MSE：0.00468229；原 GEARS：0.00458886；变化 +2.04%（正值为变差）。
