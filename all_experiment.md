# 后续实验汇总

## 1. 信息

baseline: 0.19072

以下汇总从残差模型开始做过的实验。结果统一为 Top20 DE MSE，越低越好；除标注仅 seed1 的实验外，均为五个数据划分的平均值。2/2 Seen 指两个基因均已见的测试组合。

后续表达残差实验以 Additive + GEARS 为基础预测，其全部测试双基因 MSE 为 **0.19072**，2/2 Seen MSE 为 **0.08381**。

## 2. GEARS-only 表达残差

冻结 GEARS，用基因 embedding 预测相对加性基线的表达修正，共比较六种残差方法。

| 方法 | 全部测试双基因 MSE | 2/2 Seen MSE |
|---|---:|---:|
| SAB + PMA 残差 | 0.20372 | 0.07795 |
| MLP 残差 | 0.18871 | 0.07280 |
| Ridge 残差 | 0.18500 | 0.06986 |
| Bilinear 残差 | 0.19059 | 0.08147 |
| RBF Kernel Ridge 残差 | 0.18230 | 0.06748 |
| Mean Residual | 0.18743 | 0.08165 |

RBF 最好，全部双基因 MSE 相对加性基线降低约 **4.42%**；SAB + PMA 没有超过简单模型。

## 3. 加入 GenePT / DepMap：固定 PCA 32 维

保留 GEARS 特征，分别加入 GenePT、DepMap 或两者，各路外部特征降至 32 维；DepMap 排除 K562。

| 方法 | 全部测试双基因 MSE | 2/2 Seen MSE |
|---|---:|---:|
| GenePT + DepMap / SAB + PMA | 0.19159 | 0.08038 |
| GenePT + DepMap / MLP | 0.19027 | 0.07191 |
| GenePT + DepMap / Ridge | 0.18632 | 0.06923 |
| GenePT + DepMap / RBF Kernel Ridge | 0.18759 | 0.06691 |
| GenePT / SAB + PMA | 0.19092 | 0.07622 |
| GenePT / MLP | 0.19139 | 0.07251 |
| GenePT / Ridge | 0.18422 | 0.06818 |
| GenePT / RBF Kernel Ridge | 0.18373 | 0.06602 |
| DepMap / SAB + PMA | 0.19189 | 0.07862 |
| DepMap / MLP | 0.18982 | 0.07072 |
| DepMap / Ridge | 0.18865 | 0.07140 |
| DepMap / RBF Kernel Ridge | 0.19063 | 0.06976 |

本组全部双基因 MSE 最低为 GenePT + RBF 的 **0.18373**，未超过 GEARS-only RBF 的 0.18230。

## 4. 搜索 PCA 维度

分别搜索 GenePT 和 DepMap 的维度，比较按验证 Top20 DE MSE 与验证全基因 MSE 选维度。表中两种规则最终都报告测试 Top20 DE MSE。

| 方法 | Top20 选维度：全部双基因 | Top20 选维度：2/2 Seen | 全基因选维度：全部双基因 | 全基因选维度：2/2 Seen |
|---|---:|---:|---:|---:|
| GenePT + DepMap / SAB + PMA | 0.18934 | 0.06752 | 0.19225 | 0.07039 |
| GenePT + DepMap / MLP | 0.18552 | 0.06472 | 0.18614 | 0.06514 |
| GenePT + DepMap / Ridge | 0.18185 | 0.06740 | 0.18343 | 0.06774 |
| GenePT + DepMap / RBF Kernel Ridge | 0.18435 | 0.06580 | 0.18571 | 0.06627 |
| GenePT / SAB + PMA | 0.18964 | 0.06759 | 0.20142 | 0.07392 |
| GenePT / MLP | 0.18863 | 0.06964 | 0.19122 | 0.07080 |
| GenePT / Ridge | 0.18442 | 0.06728 | 0.18462 | 0.06808 |
| GenePT / RBF Kernel Ridge | 0.18219 | 0.06621 | 0.18224 | 0.06646 |
| DepMap / SAB + PMA | 0.19445 | 0.07278 | 0.19188 | 0.07268 |
| DepMap / MLP | 0.18684 | 0.06836 | 0.18692 | 0.06843 |
| DepMap / Ridge | 0.18445 | 0.06897 | 0.18451 | 0.06903 |
| DepMap / RBF Kernel Ridge | 0.18506 | 0.06687 | 0.18495 | 0.06714 |
| 跨维度／融合／方法验证选择 | 0.18600 | 0.06547 | 0.18740 | 0.06598 |

GenePT + DepMap + Ridge 按验证 Top20 选维度后，全部双基因 MSE 为 **0.18185**，是已完成方案中最低的平均值，略低于 GEARS-only RBF 的 0.18230。

## 5. 取消 PCA

直接使用 GenePT 1536 维和 DepMap 1360 维，重复三种外部特征组合与四种残差方法。

| 方法 | 全部测试双基因 MSE | 2/2 Seen MSE |
|---|---:|---:|
| GenePT + DepMap / SAB + PMA | 0.19788 | 0.07255 |
| GenePT + DepMap / MLP | 0.19227 | 0.07448 |
| GenePT + DepMap / Ridge | 0.18924 | 0.07526 |
| GenePT + DepMap / RBF Kernel Ridge | 0.18982 | 0.06763 |
| GenePT / SAB + PMA | 0.19443 | 0.07402 |
| GenePT / MLP | 0.19297 | 0.07286 |
| GenePT / Ridge | 0.18915 | 0.06809 |
| GenePT / RBF Kernel Ridge | 0.18986 | 0.06744 |
| DepMap / SAB + PMA | 0.19109 | 0.07308 |
| DepMap / MLP | 0.19012 | 0.08012 |
| DepMap / Ridge | 0.18883 | 0.07566 |
| DepMap / RBF Kernel Ridge | 0.18971 | 0.06951 |

本组最低为 DepMap + Ridge 的 **0.18883**，整体没有超过 PCA 方案。

## 6. Additive State 与迭代残差

将加性预测编码为 State，与基因对特征一起预测残差；比较一步 MLP 和 2–3 步共享参数迭代，并保留固定配置对照。

| 方法 | 全部测试双基因 MSE | 2/2 Seen MSE |
|---|---:|---:|
| MLP + State（验证 Top20 选配置） | 0.19474 | 0.06720 |
| Iterative Residual（验证 Top20 选配置） | 0.19326 | 0.06940 |
| MLP + State（验证全基因选配置） | 0.19655 | 0.06807 |
| Iterative Residual（验证全基因选配置） | 0.19547 | 0.06755 |
| MLP + State（固定配置） | 0.20280 | 0.06850 |
| Iterative Residual（固定配置） | 0.19412 | 0.06776 |

MLP + State 在 2/2 Seen 上将原 MLP 的 0.07280 降至 **0.06720**，但全部双基因 MSE 升至 0.19474；迭代结构没有带来一致优势。

## 7. 冻结 State 后使用 Ridge / RBF

冻结上一阶段的编码器和基因对投影，用 Ridge / RBF 比较加入 State 与只用基因对投影的效果。

| 方法 | 全部测试双基因 MSE | 2/2 Seen MSE |
|---|---:|---:|
| Ridge + 冻结 p_AB（不输入 State） | 0.18413 | 0.06920 |
| Ridge + State | 0.19194 | 0.06811 |
| RBF + 冻结 p_AB（不输入 State） | 0.18476 | 0.06862 |
| RBF + State | 0.18751 | 0.06388 |

RBF + State 的 2/2 Seen MSE 为 **0.06388**，是目前该范围最低的平均值；Additive 可用子集 MSE 为 **0.02802**，原 Additive 为 0.05060。全部双基因 MSE 0.18751，仍高于 GEARS-only RBF 的 0.18230。

## 8. State + GenePT / DepMap

在冻结 State 的基础上加入各 32 维的外部特征，比较 MLP 与 RBF，并设置同结构、不加外部特征的对照。

| 方法 | 全部测试双基因 MSE | 2/2 Seen MSE |
|---|---:|---:|
| RBF Kernel Ridge + State / 不加外部特征 | 0.18751 | 0.06388 |
| MLP + State / 不加外部特征 | 0.19185 | 0.07069 |
| RBF Kernel Ridge + State / GenePT + DepMap | 0.19216 | 0.06708 |
| MLP + State / GenePT + DepMap | 0.18777 | 0.07213 |
| RBF Kernel Ridge + State / GenePT | 0.19054 | 0.06604 |
| MLP + State / GenePT | 0.18885 | 0.06970 |
| RBF Kernel Ridge + State / DepMap | 0.19527 | 0.06839 |
| MLP + State / DepMap | 0.18955 | 0.07470 |

MLP + State + GenePT + DepMap 的全部双基因 MSE 为 **0.18777**，相对同结构、不加外部特征的 MLP 对照降低 **2.13%**，五个划分均改善；2/2 Seen 则从 0.07069 升至 0.07213。RBF 加入外部特征后没有改善这两个范围的平均 MSE。
