# Set Transformer seed1 实验

本目录包含模型扩展、训练脚本、checkpoint、各方法日志和比较图；原 GEARS 源码及历史结果不修改。

运行（项目根目录，使用已有本地数据及 CUDA）：

```powershell
.\genomic_proenv\Scripts\python.exe GEARS/test_trans/run_experiments.py
.\genomic_proenv\Scripts\python.exe GEARS/test_trans/compare.py
```

## 方法与训练

- `residual_sum`：保留原求和及 `pert_fuse`，加入单层 SAB 的零初始化残差。
- `interaction_only`：只对双基因集合增加上述残差，单基因预测保持原值。
- `output_lowrank`：冻结原 GEARS，SAB 预测训练残差的 16 维 SVD 系数并校正输出。
- `sum_mlp`（消融）：不用 attention，用逐 token MLP 与求和学习同位置残差，用于检查改善是否必须依赖 attention。

前三种为 Set Transformer 候选，第四种为无 attention 对照。所有方法复用原 GEARS seed1 checkpoint；原参数及 BatchNorm 冻结，新增模块初始化 seed0。使用原 simulation seed1 划分：138 个非对照训练条件、31 个验证条件、107 个测试条件。按条件等权拟合训练均值，目标为全基因 MSE + 训练 DE MSE + 残差 L2；这与原 GEARS 单细胞四次误差目标不同。

AdamW，lr=0.001，weight_decay=0.01，cosine schedule 最多 80 epochs；至少 15 epochs 后以 patience=15 早停。epoch0 为原模型，按验证 DE MSE 选择 checkpoint，不根据测试指标调整超参数。仅适配器训练，不等于从头训练 Set Transformer。训练时间不含加载数据和最终评价。

## 比较的准确性

原模型 eval 时控制表达只在输出相加，因此新增模块带来的预测差值与随机控制细胞配对无关。最终用原保存的预测均值加上该差值，保留原配对。

现有 GEARS 的 coexpression 图边只覆盖每个 batch 的第一个样本；首位和后续位有不同上下文。本目录不修改原实现，而是分别计算两类上下文，并按原测试条件顺序与细胞数加权差值。原 `get_dataloader()` 实际使用 `batch_size=32`，忽略 `test_batch_size`。训练均值批次加 dummy control 前缀；验证按 1/32 与 31/32 混合两种位置。

基线重建逐条件通过原 `mse_de` 和 `mse_top20_de_non_dropout` 的数值一致性检查；每种方法也检查零初始化与原 GEARS 预测一致。扰动词表重建方式与原 `PertData(default_pert_graph=False)` 一致，并核对基因顺序。SVD 只使用训练残差。

`results_batch_approximation/` 是首轮未校正 batch 位置的探索记录，保留作审计，**不纳入最终比较**。正式结果为 `results/`。最终以 `RESULTS.md`、`comparison.csv` 和 `comparison.png` 为准；各方法介绍、结果及超参数在 `results/<method>/LOG.md`。

仅验证 seed1；改善属于此划分下的初步证据。无 attention 消融用于区分残差适配/训练目标与 attention 的贡献，不能将相对历史 GEARS 的全部改善归因于 Set Transformer。
