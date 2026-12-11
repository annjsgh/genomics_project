# 初步结果分析

使用 Norman 的现有 simulation 划分。基线、联合训练与冻结适配均采用 seed1–5。指标先按条件平均表达计算，再对条件、划分依次等权平均。Top20 DE 使用数据中的 top_non_dropout_de_20 列表。对这20个基因，以扰动平均表达减去训练对照均值得到表达变化，计算 **Pearson 相关系数 $r$** 和 **决定系数 $R^2$**；$R^2$ 不是 Pearson 的平方。表格均保留原始 MSE，归一化仅用于图1。

## 1. 三种基线的表现

Additive 仅适用于训练集中同时存在两个对应单扰动的测试组合，表1同时展示完整测试集与这一可用子集；Additive 无法覆盖完整测试集，相关单元格留空。

**表1 三种基线：Top20 DE MSE、表达变化的 Pearson 相关系数与决定系数 $R^2$**

| 评价范围 | 方法 | Top20 DE MSE ↓ | Pearson 相关系数 $r$ ↑ | 决定系数 $R^2$ ↑ |
|---|---|---:|---:|---:|
| 全部测试 | Original GEARS | 0.2469 | 0.7195 | 0.3430 |
| 全部测试 | No-change | 0.5616 | 0.0026 | -0.2370 |
| 全部测试 | Additive | - | - | - |
| Additive 可用子集 | Original GEARS | 0.1380 | 0.8921 | 0.6799 |
| Additive 可用子集 | No-change | 0.6730 | 0.0716 | -0.1901 |
| Additive 可用子集 | Additive | 0.0506 | 0.9773 | 0.8968 |

可以看出，在全部测试条件上，Original GEARS 的平均 Top20 DE MSE 为 **0.2469**，低于 No-change 的 **0.5616**，说明扰动信息有助于减少关键基因的预测误差。在相同可用子集上，Additive 的 MSE 最低，Pearson 相关系数和 $R^2$ 最高。这说明部分已见单扰动的组合可以用加性效应较好地预测。

## 2. 新方法及与基线的比较

参考了GEARS论文中Fig.2 的点图形式与处理，将 Top20 DE MSE 除以同一 seed、同一评价范围的 No-change MSE，再计算划分间的均值与样本标准差，No-change 的归一化值固定为1，越低越好。

### 2.1 用 Set Transformer 替代求和

以两层 SAB 和 PMA 替代扰动 embedding 的直接求和，保留 GEARS 后续结构并联合训练。在已有实验中，Top20 DE MSE 从 Original GEARS 的 0.2136 升至 0.2653，Pearson 相关系数从 0.7573 降至 0.6947，$R^2$ 从 0.3930 降至 0.2831。全基因 MSE 虽从 0.00459 降至 0.00434，主要 DE 指标仍变差。

### 2.2 保留求和的残差联合训练（不冻结）

保留原求和，加上单层 SAB 的求和池化残差；MLP 对照对各基因独立变换后求和，不使用 attention。GEARS 主体与新增模块从随机初始化共同训练，三组均训练15轮并使用原 GEARS 单细胞损失。以 GEARS（同流程对照）检验新增结构的作用；表2和图1A、C展示结果。

**表2 联合训练：MSE 与 Top20 DE 基因表达变化的 Pearson 相关系数、决定系数 $R^2$**

| 评价范围 | 方法 | 全基因 MSE ↓ | Top20 DE MSE ↓ | Pearson 相关系数 $r$ ↑ | 决定系数 $R^2$ ↑ |
|---|---|---:|---:|---:|---:|
| 全部测试 | GEARS | 0.00491 | 0.2436 | 0.6941 | 0.3411 |
| 全部测试 | 联合 SAB 残差 | 0.00540 | 0.2446 | 0.6948 | 0.3264 |
| 全部测试 | 联合 MLP 残差 | 0.00492 | 0.2528 | 0.7056 | 0.3277 |
| Additive 可用子集 | GEARS | 0.00500 | 0.1482 | 0.8620 | 0.6463 |
| Additive 可用子集 | 联合 SAB 残差 | 0.00560 | 0.1496 | 0.8640 | 0.6455 |
| Additive 可用子集 | 联合 MLP 残差 | 0.00515 | 0.1500 | 0.8753 | 0.6419 |

按各划分相对 GEARS的变化率再平均，SAB 和 MLP 的 DE MSE 分别升高 **0.7%** 和 **4.4%**，仅 2/5 和 1/5 个划分改善。SAB 仅在 combo_seen2 类别上略有改善，MLP 的 Pearson 相关系数提高，但 DE MSE 和 $R^2$ 变差。在 Additive 可用子集上，两者的 DE MSE 均低于 No-change，但高于 GEARS和 Additive。这种方法并没有能带来稳定的 DE 误差改善。

### 2.3 冻结 GEARS 的残差适配

拟合条件平均表达，并使用全基因 MSE、DE MSE 和残差惩罚组成的损失。表3和图1B、D展示与基线的比较。

**表3 冻结适配：MSE 与 Top20 DE 基因表达变化的 Pearson 相关系数、决定系数 $R^2$**

| 评价范围 | 方法 | 全基因 MSE ↓ | Top20 DE MSE ↓ | Pearson 相关系数 $r$ ↑ | 决定系数 $R^2$ ↑ |
|---|---|---:|---:|---:|---:|
| 全部测试 | Original GEARS | 0.00463 | 0.2469 | 0.7195 | 0.3430 |
| 全部测试 | 冻结 SAB 残差 | 0.00575 | 0.2147 | 0.7179 | 0.3672 |
| 全部测试 | 冻结 MLP 残差 | 0.00586 | 0.2138 | 0.7169 | 0.3661 |
| Additive 可用子集 | Original GEARS | 0.00438 | 0.1380 | 0.8921 | 0.6799 |
| Additive 可用子集 | 冻结 SAB 残差 | 0.00588 | 0.1045 | 0.8902 | 0.7330 |
| Additive 可用子集 | 冻结 MLP 残差 | 0.00598 | 0.1015 | 0.8873 | 0.7355 |

按各划分相对 Original GEARS 的改善率再平均，SAB 和 MLP 的 DE MSE 分别降低 **12.8%** 和 **13.2%**。在 Additive 可用子集上，两者的 DE MSE 低于 Original GEARS 和 No-change，但仍高于 Additive。MLP 的 DE MSE 略好，SAB 没有表现出一致优势。两者的 $R^2$ 略升，Pearson 相关系数未提高，全基因 MSE 反而增大。并且由于拟合目标与损失也有变化，收益应该也不能全部归因于新增结构。

![图1：残差方法与基线的归一化 Top20 DE MSE 比较](GEARS/report_results/preliminary_results_combined.png)

**图1使用图片：GEARS/report_results/preliminary_results_combined.png。** **A、C：残差联合训练；B、D：冻结残差适配。** A–B使用完整的三类双扰动测试条件，横轴0/1/2 unseen分别对应 combo_seen2/1/0；单基因条件不混入。C–D只使用 Additive 可用子集，该子集仅是 combo_seen2 的一部分。各面板均使用 seed1–5，点为均值，误差线为样本标准差。蓝色虚线为 No-change = 1。图中 GEARS 指 GEARS（同流程对照），Original GEARS 指原复现结果。完整测试集表格包含单基因条件，因此其数值与图1A–B的双扰动分组不同。Pearson 相关系数及 $R^2$ 见表1–3；首次替代实验的这两项指标见2.1节。

目前没有一致证据表明 attention 优于简单 MLP；上述实验尚未接入 DepMap 或 GenePT，外部表示能否改善结果仍待验证。

计算依据：[逐条件指标](GEARS/report_results/recomputed_per_condition.csv)、[各划分原始指标](GEARS/report_results/metrics_by_seed.csv)、[各划分归一化指标](GEARS/report_results/normalized_mse_by_seed.csv)、[归一化均值与标准差](GEARS/report_results/normalized_mse_summary.csv)。原始结果路径见[输入记录](GEARS/report_results/report_inputs.json)；计算与绘图脚本为[build_results.py](GEARS/report_results/build_results.py)。
