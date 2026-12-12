# Additive + GEARS fallback

在项目根目录运行：

```powershell
.\genomic_proenv\Scripts\python.exe GEARS/additive_withgreas_baseline/additive_withgears_baseline.py
```

可选 `--device cpu` 或 `--device cuda:0`。使用现有五个 split 对应的 GEARS checkpoint，不重新训练。

## 预测规则

对每个基因分别判断最终训练集中是否有 `gene+ctrl` 或 `ctrl+gene`：

- 有：只用这些训练单扰动细胞的平均表达；两个方向都在训练集时合并对应细胞计算均值。
- 无：才使用该 split 的 GEARS 单基因预测。

双扰动统一计算 `single(A) + single(B) - mean(training Control)`。完整测试集中的单扰动按同一规则选取单基因表达，不额外加减 Control。预测不会使用验证/测试单扰动的真实表达。

因此，原 Additive subset 上两个基因都使用训练均值，**预测和评价指标与原 Additive 相同**。脚本独立计算训练均值后核对原 Additive 的预测；该子集沿用原 Additive 的真实条件均值，避免浮点求和顺序影响一致性。其他条件沿用原 GEARS 保存的测试真值。

## 与现有 baseline 相同的设置

- Norman simulation seed 1–5，每个 split 使用自己的已训练 GEARS checkpoint。
- 均值计算复用原 Additive 的 `expression_mean()`；Control 只来自训练集。
- 原基因顺序、DE 列表与官方测试分组；Top-20 指 `top_non_dropout_de_20`。
- 复用现有条件均值评价及变化 Pearson/R²，未定义 Pearson 记 0；条件、划分等权，误差条为划分间样本标准差。
- 统一报告沿用已有训练 Control 参考的数值精度；预测均值与原 Additive 使用同一计算过程。
- `full_test` 包含全部测试条件；`matched_baselines` 与原 Additive subset 完全相同，另输出各官方类别指标。
- 归一化分母为同一 split、同一范围的新版均值对照 No-change。

仅对缺少训练单扰动的基因运行 GEARS。回退预测保留原模型的 batch 首位/后续位置行为，并按原测试条件顺序、细胞数及 batch size 计算权重；原模型和图结构均不修改。

## 输出

- `results/additive_gears_seed*/`：逐条件、分组指标和条件预测。
- `coverage.csv`：逐条件的训练单扰动可用性、每个基因的来源（`training_mean` / `gears`）及所用训练条件。
- `training_single_means.npz`：实际使用的训练单扰动均值。
- `single_predictions.npz`：仅保存缺失基因的 GEARS 回退预测；实际测试条件使用 `coverage.csv` 的位置权重。
- `report_results/`：在现有均值对照版比较结果中追加模型 `additive_gears`；原模型指标不变。

绘图目录使用 `BASE / "additive_withgreas_baseline/report_results"`，图表名称为 `Additive + GEARS`。
