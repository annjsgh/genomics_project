# Set Transformer 探索结果

仅使用 Norman simulation seed1；结果用于方法探索，不能据此认定跨划分稳定提升。
在 residual_sum、interaction_only、output_lowrank 三个 Set Transformer 方法中，仅按最低验证 DE MSE 推荐方法；测试指标不参与选择。
Saved GEARS (paired) 使用原 checkpoint 保存的测试条件均值作为配对参照，并非本次重新训练；其指标按当前代码重新计算。
三个新方法及 sum_mlp 均冻结原 GEARS，在训练条件均值上拟合残差，目标包含全基因 MSE、训练 DE MSE 和残差惩罚；不同于原模型的单细胞训练目标。
主指标为各条件等权的 Top-20 non-dropout DE MSE，越低越好。

推荐 **residual_sum**：验证 DE MSE 为 0.188967；测试主指标为 0.189243，较配对基线改善 11.42%。
存在权衡：全基因测试 MSE 从 0.004589 增至 0.005019（升高 9.36%），因此不能表述为所有指标均提升。

若将无注意力消融也纳入候选，按验证集选择的整体最佳方法为 **sum_mlp**（验证 DE MSE 0.188180）。

| 方法 | 验证 DE MSE | 测试 DE MSE | 测试 non-dropout DE MSE | 测试全基因 MSE | 主指标改善 |
|---|---:|---:|---:|---:|---:|
| Historical GEARS | — | 0.175361 | 0.213639 | 0.004589 | +0.00% |
| Previous Set Transformer | — | 0.208558 | 0.265341 | 0.004339 | -24.20% |
| Saved GEARS (paired) | 0.223365 | 0.175361 | 0.213639 | 0.004589 | +0.00% |
| interaction_only | 0.198031 | 0.161052 | 0.195408 | 0.004882 | +8.53% |
| output_lowrank | 0.207503 | 0.154958 | 0.189852 | 0.004682 | +11.13% |
| residual_sum | 0.188967 | 0.154014 | 0.189243 | 0.005019 | +11.42% |
| sum_mlp | 0.188180 | 0.153307 | 0.189171 | 0.004972 | +11.45% |

`sum_mlp` 是无注意力消融，保留相同冻结骨干及条件均值目标，用于区分注意力结构与训练目标改变的作用。
无注意力消融验证 DE MSE 为 0.188180，测试主指标为 0.189171。
无注意力消融的验证表现不差于推荐 Set Transformer；当前结果不能证明注意力本身带来额外收益。
相对原模型的改善同时涉及冻结预训练 checkpoint 和改变残差学习目标，不能全部归因于 Set Transformer。

改善率以 **Saved GEARS (paired)** 为参照，在双方共同测试条件上计算；正值表示 MSE 降低。
汇总：`comparison.csv`；分组：`subgroup_comparison.csv`；对比图：`comparison.png`。
各方法的训练配置、方法说明和逐轮结果见对应实验目录及实验日志。
