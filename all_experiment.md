# 全部实验分类与结果汇总

范围：当前项目中已保存的 GEARS、加性基线、残差分支、GenePT/DepMap 融合、PCA 维度搜索、无 PCA、潜在状态及组合实验。

本文由现有配置、逐划分指标和汇总 CSV 整理，未重新训练或改动实验。下文保留效果较差的方案、单划分探索、重复方法和被排除的旧协议记录。大规模搜索中未入选的候选只有验证结果；它们不具有独立的最终测试成绩。

## 1. 总结

- **全部测试双基因组合**：在已保存、经验证集选择后评估的方案中，GenePT + DepMap + Ridge 残差（搜索 PCA 维度、按验证 Top20 DE MSE 选维度）的平均 Top20 DE MSE 为 **0.18185**；原 GEARS-only RBF 残差为 **0.18230**。差距很小，且搜索预算不同。
- **2/2 Seen**：RBF Kernel Ridge + Additive State 为 **0.06388**；不加 State 的原 RBF 残差为 **0.06748**；Additive + GEARS 为 **0.08381**。
- **Additive 可用子集**：RBF + State 为 **0.02802**；原 Additive 为 **0.05060**。该子集不能代替所有 2/2 Seen 组合。
- **最新组合实验**：MLP + State + GenePT + DepMap（两路各32维）在全部测试双基因上的 MSE 为 **0.18777**，相对同结构、不加外部特征的 MLP + State（0.19185）降低 **2.13%**，五个划分均降低；在 2/2 Seen 上则从0.07069升至0.07213。
- **取消 PCA**没有在全部测试双基因上超过原 GEARS-only RBF 残差或搜索后的 PCA 方案；本组最小平均 MSE 为 DepMap + Ridge 的 **0.18883**。
- **Attention 和迭代结构没有表现出一致优势**。已见基因子集的改善、全部测试双基因的改善及单个指标的改善，需要分别表述。

以上是对已完成测试结果的描述，不是按测试集重新选择维度或重训模型的规则，也未作统计显著性结论。

## 2. 统一评价口径

### 2.1 数据与划分

- 数据：Norman，表达维度为5,045；外部特征对齐的扰动基因集合为102个。
- 使用原有 simulation seed 1–5 划分；数据文件为 [perturb_processed.h5ad](GEARS/demo/data/norman/perturb_processed.h5ad)，划分在 [splits/](GEARS/demo/data/norman/splits/)。
- 后续表达残差模型只用训练双扰动均值拟合；验证双扰动用于早停和选择。训练单扰动均值只来自训练集。
- 下表中的 n 是**扰动条件／基因组合数，不是细胞数**；五个划分不是五个训练初始化。新分支通常固定初始化 seed0。

| 划分 | 训练双基因 | 验证双基因 | 测试双基因 | 2/2 Seen | 1/2 Seen | 0/2 Seen | Additive 子集 | 旧 full_test |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 39 | 18 | 71 | 19 | 43 | 9 | 15 | 107 |
| 2 | 37 | 11 | 80 | 16 | 52 | 12 | 15 | 117 |
| 3 | 32 | 22 | 74 | 19 | 51 | 4 | 9 | 109 |
| 4 | 40 | 14 | 74 | 18 | 52 | 4 | 12 | 111 |
| 5 | 32 | 19 | 77 | 18 | 56 | 3 | 13 | 117 |

### 2.2 五种正式测试范围

| 范围 | 含义 | 注意事项 |
|---|---|---|
| `all_test_pairs` | 全部测试双基因组合，当前主比较范围 | 不包含单基因测试扰动 |
| `combo_seen2` | 2/2 Seen，即官方分类中两个基因均为已见 | 不保证两个真实单扰动都在最终训练集中 |
| `combo_seen1` | 1/2 Seen，即一个已见、一个未见 | 每个划分独立评价 |
| `combo_seen0` | 0/2 Seen，即两个均未见 | 每个划分只有3–12个组合，误差条通常较大 |
| `additive_subset` | 两个基因的单扰动观测均可从训练集获得 | 等同旧报表的 `matched_baselines`，是严格匹配的小子集 |

旧 `full_test` 同时包括单基因和双基因。它与 `all_test_pairs` 的条件范围不同，不能直接对照数值。例如 Additive + GEARS 的0.20845是旧 full_test，0.19072是全部测试双基因，二者不是重复运行造成的差异。

### 2.3 指标与平均方式

1. 主指标 **Top20 DE MSE** 使用 `top_non_dropout_de_20`，对应字段 `mse_top20_de_non_dropout`。本文表中未特别说明的 MSE 均为该指标的**原始值**，越低越好。
2. Δr 和 ΔR² 使用同一Top20基因集上相对**训练 Control 平均表达**的变化；先在每个条件内跨基因计算，再对条件平均。R²不是 Pearson 的平方。未定义 Pearson 沿用原协议记0，因此均值 No-change 的 Δr 为0。
3. 每个划分内按条件等权，之后五个划分等权；“±”为划分间样本标准差（ddof=1）。仅 seed1 的结果没有五划分标准差。
4. 归一化图中的 MSE 为：同一划分、同一测试范围的模型 MSE / 均值 No-change MSE，然后再对划分求均值和标准差。不能用两个总均值之比替代。
5. 本文主表保留 Top20 MSE、Pearson、R²。全基因指标另存于原始 CSV（已计算的实验不需要重新训练），不能将全基因 r/R²与Top20版本混列；无 PCA 的汇总表仅列Top20指标。
6. 当前正式结果不使用随机单个 Control 作为 No-change；五个原划分均把ctrl条件放在训练集，因此这里全体ctrl细胞均值就是训练Control均值。原 GEARS 自身的训练配对／历史推理过程并未因此改写。

## 3. 实验分类与工作量

| 类别 | 核心问题 | 已完成范围 | 主目录 |
|---|---|---|---|
| 原始模型与求和替换 | GEARS 基准与 Set Transformer 替换求和 | GEARS五划分；替换版本仅seed1 | [results/norman/](GEARS/results/norman/) |
| GEARS 隐藏层残差 | 保留求和，增加 SAB 或 MLP；冻结与联合训练 | 两种冻结方法×五划分；联合训练三组×五划分；另有seed1探索 | [interim_try/](GEARS/interim_try/) |
| 加性基线 | 均值 No-change、观测 Additive、缺失回退、全GEARS加性 | 五划分；Additive覆盖受限 | [additive/](GEARS/additive/)、[no_chang/](GEARS/no_chang/)、[additive_withgreas_baseline/](GEARS/additive_withgreas_baseline/)、[allgears_additive_baseline/](GEARS/allgears_additive_baseline/) |
| GEARS-only 表达残差 | 用加性预测作为基础，直接预测表达修正 | 六方法×五划分，共30个拟合／选择任务；含均值估计 | [additive_residual/](GEARS/additive_residual/) |
| 外部特征预处理 | 排除K562；按训练基因处理GenePT/DepMap | 五划分预处理；默认每路32维 | [eda/process_data/](GEARS/eda/process_data/)、[process_embeddings/](GEARS/new_embeddings/process_embeddings/) |
| 固定32维融合 | 三种融合×四种方法 | 60个新分支实验 | [experiments/pca_32/](GEARS/new_embeddings/experiments/pca_32/) |
| PCA维度搜索 | 两路维度独立，分验证规则选择 | 1,260个候选任务，其中1,200个新拟合、60个复用 | [test_different_PACd/](GEARS/new_embeddings/test_different_PACd/) |
| 无PCA融合 | 原始1536/1360维是否更好 | 三种融合×四方法×五划分，共60个 | [no_pca/](GEARS/new_embeddings/no_pca/) |
| 潜在交互模型 | 加性状态，一次更新与2–3次共享更新 | 108配置×五划分，共540次新训练 | [LCD_try/](GEARS/LCD_try/) |
| 冻结State经典模型 | Ridge/RBF是否能利用加性状态 | 两种方法×两种输入×五划分，共20个 | [RBF_and_ridge/](GEARS/LCD_try/RBF_and_ridge/) |
| State与外部特征组合 | 外部特征是否补充已学到的State表示 | 六种组合×五划分，加五个MLP对照，共35次新拟合；复用五个RBF对照 | [combine_all/](GEARS/combine_all/) |

工作量是每阶段的执行／复用口径，不能将各表中的历史对照重复计为新训练。Ridge/RBF每个任务内部还有正则化候选；它们不等于额外的数据划分。

## 4. 原始模型及加性基线

### 4.1 预测规则

令 c 为训练 Control 均值，s_A 为基因A的单扰动预测。

| 方法 | 预测规则 | 适用范围／是否新增训练 |
|---|---|---|
| Original GEARS | 原模型直接预测A+B | 原已保存checkpoint；五划分运行记录均为15 epochs、hidden64、batch32 |
| No-change | 预测 c | 全部条件；无需训练 |
| Additive | 训练真实单扰动均值 x_A + x_B − c | 仅两个训练单扰动均存在的组合 |
| Additive + GEARS | 各基因有训练单扰动则用真实均值，否则回退到对应划分GEARS；再算 s_A+s_B−c | 覆盖全部测试双基因；复用GEARS |
| All-GEARS additive | 无论训练单扰动是否存在，都用GEARS单基因预测；再相加减c | 覆盖全部测试双基因；复用GEARS |

**实际保存的 Original GEARS 不是20 epochs实验。** 20 epochs是早期讨论及 tutorial 中的运行示例；当前五个 [run_info.json](GEARS/results/norman/gears_seed1/run_info.json) 均记载15 epochs。这里整理的是本项目已完成结果，不将其表述成已严格复现论文全部设置。

Additive 子集上，Additive 与 Additive + GEARS 按定义使用相同的两个训练均值，预测和指标相同；这不代表GEARS回退没有作用，而是该子集没有调用回退。没有覆盖完整范围的 Additive 指标记“—”，不报告部分条件均值冒充总体成绩。

### 4.2 当前统一口径的结果

| 方法 | 全部双基因 MSE | 2/2 Seen MSE | Additive 子集 MSE | 全部双基因 Δr | 全部双基因 ΔR² |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original GEARS | 0.24729 ± 0.06833 | 0.16448 ± 0.02988 | 0.13795 ± 0.01645 | 0.78980 ± 0.01566 | 0.45643 ± 0.08504 |
| No-change（训练 Control 均值） | 0.66754 ± 0.05824 | 0.64671 ± 0.08693 | 0.67735 ± 0.15254 | 0.00000 ± 0.00000 | -0.26317 ± 0.05173 |
| Additive（训练单扰动均值） | — | — | 0.05060 ± 0.01091 | — | — |
| Additive + GEARS | 0.19072 ± 0.06456 | 0.08381 ± 0.02558 | 0.05060 ± 0.01091 | 0.85441 ± 0.01666 | 0.59337 ± 0.09378 |
| All-GEARS additive | 0.22622 ± 0.06445 | 0.13617 ± 0.02586 | 0.10543 ± 0.01811 | 0.81836 ± 0.01239 | 0.50650 ± 0.08680 |

来源：[统一基线与残差汇总](GEARS/additive_residual/report_results/comparison_summary.csv)。例如原 Additive 子集MSE约0.05060，明显低于 Original GEARS 在同子集的0.13795，说明先构造强加性基础预测是必要的。

### 4.3 旧 full_test 结果对照

这些数字保留用于解释旧图／旧表，后续模型主比较使用 test doubles。

| 方法 | 旧 full_test Top20 MSE | 旧 full_test Δr | 旧 full_test ΔR² |
| --- | ---: | ---: | ---: |
| Original GEARS | 0.24692 ± 0.06618 | 0.71954 ± 0.02376 | 0.34302 ± 0.08985 |
| No-change（训练 Control 均值） | 0.56118 ± 0.06104 | 0.00000 ± 0.00000 | -0.23376 ± 0.04782 |
| Additive + GEARS | 0.20845 ± 0.06242 | 0.76917 ± 0.01786 | 0.43734 ± 0.08582 |
| All-GEARS additive | 0.23230 ± 0.06269 | 0.74496 ± 0.01945 | 0.37902 ± 0.08638 |

No-change 已由旧随机Control版本更新为训练Control均值版本。实现和新结果位于 [no_chang/](GEARS/no_chang/)；原文件未覆盖。旧随机版保存在 [原 report_results](GEARS/report_results/)，只供历史追溯，不作为当前归一化分母。当前 [allgears_additive_baseline/report_results](GEARS/allgears_additive_baseline/report_results/) 汇集了均值No-change及两个扩展加性基线。

## 5. 早期 GEARS 结构改造：隐藏层残差

### 5.1 尝试过的结构与训练方式

| 结构 | 实现／训练方式 | 与后续表达残差的区别 |
|---|---|---|
| 求和替换 SAB/PMA | 用Set Transformer替代原组合操作，2层、4 heads；从头训练15 epochs；仅seed1 | 基础预测仍是修改后的GEARS |
| Frozen SAB hidden residual | 保留原求和与pert_fuse，增加单层SAB的零初始化隐藏残差；冻结GEARS及BN | 训练目标是条件均值全基因MSE + 训练DE MSE + 残差L2 |
| Frozen MLP hidden residual | 同位置增加逐token MLP并求和，作为无attention对照 | 与Frozen SAB共享训练／推理协议 |
| Joint GEARS control / SAB / MLP | 三组从随机权重开始训练，GEARS与新增模块一起更新 | 使用原单细胞四次误差与方向项，而非表达残差MSE |
| Interaction-only | 仅对双扰动激活隐藏残差；仅seed1 | 不对单扰动增加残差 |
| Output-lowrank | 冻结GEARS，SAB预测训练输出残差的16维SVD系数；仅seed1 | SVD只拟合训练残差，不是GenePT/DepMap PCA |

冻结版本：AdamW lr0.001、weight_decay0.01、最多80 epochs、至少15轮、patience15、cosine schedule，epoch0为候选，按验证DE MSE选checkpoint。Joint三组：hidden64、batch32、初始化seed0、Adam lr0.001/weight_decay0.0005、StepLR每轮乘0.5、15 epochs、无早停，按验证DE MSE选checkpoint。不能把冻结与联合训练的差异全部归因于attention。

### 5.2 统一 test doubles 后的正式结果

| 方法 | 划分数 | 全部双基因 MSE | 2/2 Seen MSE | Additive 子集 MSE | 全部双基因 Δr | 全部双基因 ΔR² |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original GEARS | 5 | 0.24729 ± 0.06833 | 0.16448 ± 0.02988 | 0.13795 ± 0.01645 | 0.78980 ± 0.01566 | 0.45643 ± 0.08504 |
| GEARS 联合训练对照 | 5 | 0.24632 ± 0.06506 | 0.17264 ± 0.03469 | 0.14825 ± 0.02333 | 0.77000 ± 0.01691 | 0.45150 ± 0.07605 |
| GEARS + joint SAB 隐藏残差 | 5 | 0.24672 ± 0.06012 | 0.17036 ± 0.02703 | 0.14962 ± 0.01573 | 0.76772 ± 0.02805 | 0.43620 ± 0.05516 |
| GEARS + joint MLP 隐藏残差 | 5 | 0.25599 ± 0.06016 | 0.17471 ± 0.03210 | 0.15001 ± 0.01947 | 0.78056 ± 0.02360 | 0.43191 ± 0.07819 |
| GEARS + frozen SAB 隐藏残差 | 5 | 0.20865 ± 0.05355 | 0.12760 ± 0.02414 | 0.10452 ± 0.01561 | 0.78542 ± 0.01713 | 0.50747 ± 0.06102 |
| GEARS + frozen MLP 隐藏残差 | 5 | 0.20803 ± 0.05441 | 0.12710 ± 0.02270 | 0.10149 ± 0.01606 | 0.78362 ± 0.01084 | 0.50270 ± 0.05688 |
| GEARS 求和替换 SAB/PMA（仅 seed1） | 1 | 0.27578 | 0.25655 | 0.22594 | 0.76988 | 0.35693 |
| Interaction-only（仅 seed1） | 1 | 0.18662 | 0.14801 | 0.10051 | 0.79608 | 0.50480 |
| Output-lowrank（仅 seed1） | 1 | 0.18223 | 0.15600 | 0.11818 | 0.83627 | 0.55011 |

五划分冻结SAB/MLP优于原GEARS的全部双基因MSE，但仍明显弱于观测单扰动优先的加性基线及后续表达残差。仅seed1的 Interaction-only／Output-lowrank 不可按表中较小数值与五划分均值直接排名。

### 5.3 seed1 探索、重复与无效记录

[最初 seed1 探索](GEARS/interim_try/test_trans/RESULTS.md) 的范围是107个全部测试条件，保存的 GEARS 配对基准为0.213639；residual_sum 为0.189243，sum_mlp为0.189171，interaction_only为0.195408，output_lowrank为0.189852。它们是旧 full_test 数值，不是上表的双基因数值。

- `test_trans/results/residual_sum` 与后续 `trans_frozen/residual_sum/seed1` 为相同方法的原型／扩展记录；`sum_mlp` 同理，不重复计为新的方法。
- `results/baseline` 是保存的GEARS配对参照。
- `results_batch_approximation/` 为未正确处理原GEARS batch首位／后续位置差异的早期近似协议，已归档，**不纳入有效结果比较**。
- 当前推理保持原GEARS的batch行为，按原条件顺序及细胞数计算位置权重，未在本轮顺便修复模型结构。

完整别名与排除记录见 [method_catalog.csv](GEARS/additive_residual/report_results/method_catalog.csv)。早期README中仍有迁移前的 `GEARS/trans`／`GEARS/test_trans` 路径；当前实际目录是 `GEARS/interim_try/trans_frozen`／`GEARS/interim_try/test_trans`。

## 6. GEARS-only 表达残差：additive_residual

### 6.1 共同目标与输入

```text
b_AB = 已有 Additive + GEARS 预测
r_AB = 真实双扰动平均表达 − b_AB
最终预测 = b_AB + ResidualHead(e_A, e_B)
```

e_A/e_B 为对应划分GEARS在 `pert_emb → GO sim_layers` 后、求和与pert_fuse前的64维token。冻结GEARS，模型输出5,045维表达修正；直接复用加性逻辑及缓存，不重复实现另一套加性公式。

| 分支 | 方法 | 候选／关键设置 |
|---|---|---|
| SAB + PMA | 单个SAB + 单个PMA，4 heads、1个pooling seed、64维 | 零初始化输出，交换基因顺序不变 |
| MLP | 对称特征 [a+b, abs(a−b), a*b]，两层64维隐藏层 | 零初始化输出 |
| Ridge | 同一对称特征，训练集StandardScaler，多输出Ridge | alpha = 0.001, 0.01, 0.1, 1, 10, 100, 1000 |
| Bilinear | 16维低秩对称双线性项，投影至表达空间 | 零初始化输出 |
| RBF Kernel Ridge | 同一对称特征、训练集StandardScaler、RBF核 | alpha = 0.01, 0.1, 1, 10；gamma = 0.1/d, 1/d, 10/d |
| Mean Residual | 训练双扰动残差的逐基因均值 | 不依赖embedding；与零残差在验证集比较 |

神经分支最多80 epochs、至少15轮、patience15、batch32、AdamW lr0.001/weight_decay0.01、cosine schedule、初始化seed0。损失及选择为**验证全基因残差MSE**，不用测试Top20选择。所有方法含零残差候选；SAB/PMA在2/5划分、Mean Residual在2/5划分回退为零。

### 6.2 六种方法结果

| 方法 | 全部双基因 MSE | 2/2 Seen MSE | Additive 子集 MSE | 全部双基因 Δr | 全部双基因 ΔR² |
| --- | ---: | ---: | ---: | ---: | ---: |
| Additive + GEARS | 0.19072 ± 0.06456 | 0.08381 ± 0.02558 | 0.05060 ± 0.01091 | 0.85441 ± 0.01666 | 0.59337 ± 0.09378 |
| SAB + PMA 残差 | 0.20372 ± 0.07424 | 0.07795 ± 0.03162 | 0.04049 ± 0.01835 | 0.83896 ± 0.02763 | 0.58007 ± 0.09524 |
| MLP 残差 | 0.18871 ± 0.06781 | 0.07280 ± 0.02920 | 0.03787 ± 0.01325 | 0.85702 ± 0.01740 | 0.60779 ± 0.08993 |
| Ridge 残差 | 0.18500 ± 0.06926 | 0.06986 ± 0.03010 | 0.03185 ± 0.01508 | 0.85904 ± 0.01527 | 0.61793 ± 0.09106 |
| Bilinear 残差 | 0.19059 ± 0.06389 | 0.08147 ± 0.02649 | 0.04719 ± 0.01280 | 0.85473 ± 0.01721 | 0.59589 ± 0.09106 |
| RBF Kernel Ridge 残差 | 0.18230 ± 0.06916 | 0.06748 ± 0.02907 | 0.03121 ± 0.01339 | 0.85883 ± 0.01706 | 0.62200 ± 0.09176 |
| Mean Residual | 0.18743 ± 0.06585 | 0.08165 ± 0.02284 | 0.04706 ± 0.00858 | 0.85650 ± 0.01656 | 0.60179 ± 0.09544 |

RBF残差在全部双基因上从0.19072降到0.18230，约降低4.42%；Mean Residual为0.18743，说明部分收益可由与基因身份无关的平均修正获得。Attention未超过简单经典模型。

Mean Residual在相同划分、基础预测、训练残差定义和零回退规则下不随embedding／PCA维度改变。后续固定PCA、维度搜索、无PCA实验直接复用它；不能把相同成绩算成新的训练提升。

来源：[comparison_summary.csv](GEARS/additive_residual/report_results/comparison_summary.csv)、[selection_summary.csv](GEARS/additive_residual/report_results/selection_summary.csv)、[逐条件结果](GEARS/additive_residual/report_results/per_condition_metrics.csv)。

## 7. GenePT 与 DepMap：数据处理

### 7.1 排除K562

代码：[exclude_k562.py](GEARS/eda/process_data/exclude_k562.py)。从DepMap按ModelID `ACH-000551` 删除K562行，原始 [CRISPRGeneEffect.csv](GEARS/embeddings/DepMap/CRISPRGeneEffect.csv) 保留；新文件为 [CRISPRGeneEffect_without_K562.csv](GEARS/embeddings/DepMap/CRISPRGeneEffect_without_K562.csv)。

[处理记录](GEARS/embeddings/DepMap/CRISPRGeneEffect_without_K562.processing.json) 显示：1361行细胞系变为1360行，18,434个基因列不变；该步骤只删行，没有在此填补、标准化或降维。

### 7.2 按划分预处理

代码：[preprocess_embeddings.py](GEARS/new_embeddings/process_embeddings/preprocess_embeddings.py)，默认结果：[pca_32/](GEARS/new_embeddings/process_embeddings/results/pca_32/)。

| 特征 | 原始输入维度 | 预处理流程 | 缺失情况 |
|---|---:|---|---|
| GenePT | 1536 | 每基因L2归一化 → 中心化PCA，不whitening | 102/102基因匹配 |
| DepMap | 1360个排除K562后的细胞系 | 按训练基因拟合每列均值填补 → StandardScaler → PCA，不whitening | 97/102基因匹配 |

GenePT文件为 [GenePT_gene_embedding_ada_text.pickle](GEARS/embeddings/GenePT_emebdding_v2/GenePT_emebdding_v2/GenePT_gene_embedding_ada_text.pickle)。DepMap缺失基因为 C19orf26、C3orf72、ELMSAN1、NCL、SAMD1；缺失输出置零并保留available标记，不删除对应组合。

PCA／填补／标准化只拟合各划分训练条件涉及的可用基因。每划分GenePT拟合68个基因；DepMap依次为66、64、65、65、67个。两路各32维时，解释方差比例分别约78.49%–79.62%、82.77%–88.03%。未用Norman真实表达拟合外部特征。

“新增embeddings”指增加同一基因的特征来源，**没有改变原划分，也没有把测试基因重新划成训练基因**。详情见 [预处理汇总](GEARS/new_embeddings/process_embeddings/results/pca_32/summary.csv) 和 [run_manifest.json](GEARS/new_embeddings/process_embeddings/results/pca_32/run_manifest.json)。

## 8. 固定 PCA 32维融合：new_embeddings

### 8.1 三种融合与四种分支

所有配置都保留GEARS64维token，添加外部embedding及每路1个available标记：

| 融合 | 每个基因token维度 | 方法 |
|---|---:|---|
| GEARS + GenePT32 + DepMap32 | 130 | SAB+PMA、MLP、Ridge、RBF Kernel Ridge |
| GEARS + GenePT32 | 97 | 同上 |
| GEARS + DepMap32 | 97 | 同上 |

神经方法先用共享 `Linear(input_dim,64)+GELU` 投影，再接原SAB/PMA或MLP；经典方法对完整token构造对称特征。基础预测、残差目标、80轮/15早停、batch32、lr0.001、seed0及Ridge/RBF网格沿用第6节。外部输入适配投影也是新训练的部分，GEARS仍冻结。

### 8.2 全部12种结果

| 方法 | 全部双基因 MSE | 2/2 Seen MSE | Additive 子集 MSE | 全部双基因 Δr | 全部双基因 ΔR² |
| --- | ---: | ---: | ---: | ---: | ---: |
| GenePT + DepMap / SAB + PMA | 0.19159 ± 0.06930 | 0.08038 ± 0.02942 | 0.04551 ± 0.01458 | 0.85399 ± 0.01740 | 0.59479 ± 0.09781 |
| GenePT + DepMap / MLP | 0.19027 ± 0.07134 | 0.07191 ± 0.02683 | 0.03781 ± 0.01673 | 0.85615 ± 0.01892 | 0.60841 ± 0.09345 |
| GenePT + DepMap / Ridge | 0.18632 ± 0.07404 | 0.06923 ± 0.02841 | 0.03089 ± 0.01246 | 0.85757 ± 0.02229 | 0.61388 ± 0.10018 |
| GenePT + DepMap / RBF Kernel Ridge | 0.18759 ± 0.07537 | 0.06691 ± 0.02928 | 0.02928 ± 0.01154 | 0.85631 ± 0.02299 | 0.61476 ± 0.10209 |
| GenePT / SAB + PMA | 0.19092 ± 0.07585 | 0.07622 ± 0.02395 | 0.04051 ± 0.01011 | 0.85315 ± 0.02261 | 0.59999 ± 0.10226 |
| GenePT / MLP | 0.19139 ± 0.07217 | 0.07251 ± 0.02834 | 0.03822 ± 0.01461 | 0.85562 ± 0.01897 | 0.60758 ± 0.09484 |
| GenePT / Ridge | 0.18422 ± 0.06966 | 0.06818 ± 0.03109 | 0.03135 ± 0.01485 | 0.86005 ± 0.01796 | 0.62050 ± 0.09258 |
| GenePT / RBF Kernel Ridge | 0.18373 ± 0.07064 | 0.06602 ± 0.03120 | 0.02950 ± 0.01350 | 0.85877 ± 0.01833 | 0.62328 ± 0.09325 |
| DepMap / SAB + PMA | 0.19189 ± 0.06839 | 0.07862 ± 0.02685 | 0.04263 ± 0.01132 | 0.85054 ± 0.01498 | 0.59403 ± 0.09221 |
| DepMap / MLP | 0.18982 ± 0.07129 | 0.07072 ± 0.02757 | 0.03474 ± 0.00992 | 0.85739 ± 0.01736 | 0.61068 ± 0.09384 |
| DepMap / Ridge | 0.18865 ± 0.07479 | 0.07140 ± 0.02749 | 0.03207 ± 0.01275 | 0.85622 ± 0.02112 | 0.60699 ± 0.09807 |
| DepMap / RBF Kernel Ridge | 0.19063 ± 0.07990 | 0.06976 ± 0.02868 | 0.03104 ± 0.01007 | 0.85449 ± 0.02434 | 0.60853 ± 0.10862 |

固定32维的最小整体MSE来自 GenePT + RBF（0.18373），未超过原GEARS-only RBF（0.18230）；GenePT + Ridge（0.18422）则略低于原GEARS-only Ridge（0.18500）。不能将“未超过最强对照”表述成“所有方法都没有改善”。

来源：[固定32维汇总](GEARS/new_embeddings/experiments/pca_32/report_results/comparison_summary.csv)、[实验配置](GEARS/new_embeddings/experiments/pca_32/experiment.json)。两条基线Additive + GEARS、Mean Residual未重训。

## 9. 独立 PCA 维度搜索：test_different_PACd

### 9.1 网格、执行量与选择层次

- GenePT候选维度：**4、8、16、24、32、48、64**。
- DepMap候选维度：**4、8、16、24、32、48、63**。
- 两路融合49个维度组合；GenePT单路7个、DepMap单路7个。四种方法×五划分，共 **(49+7+7)×4×5=1260** 个候选任务，其中60个直接复用固定32维模型，1200个新拟合。
- DepMap seed2只有64个可用训练基因，中心化PCA有效上限为63，所以使用64/63而非人为补出第64维。full SVD拟合最大有效维度后取前d维；前32维与既有预处理结果一致。
- **内部checkpoint／alpha/gamma** 仍按验证全基因残差MSE选择；随后分别用以下两种规则，在每个划分内部选择PCA维度。规则名称不是测试时的评价基因范围。

| 选择规则 | 实际含义 |
|---|---|
| `all_gene` | 每融合／方法按本划分验证全基因残差MSE选维度 |
| `top20_de` | 同一候选池按本划分验证Top20 DE残差MSE选维度 |
| `validation_best` | 在各融合、方法、维度以及Additive + GEARS／Mean Residual中按同一验证规则选择，允许各划分选到不同方法 |

选中配置共130行，即两规则×（12种融合/方法+1种跨方法规则）×五划分；不意味着有130个额外训练。全部候选完成、配置锁定后才测试。未入选候选只有验证结果，保存在 [validation_trials.csv](GEARS/new_embeddings/test_different_PACd/grid_search/validation_trials.csv)；原始checkpoint/日志在 [trials/](GEARS/new_embeddings/test_different_PACd/grid_search/trials/)。因此trials目录较大，不只是最终选中模型。

### 9.2 按验证Top20选择PCA维度的测试结果

| 方法 | 全部双基因 MSE | 2/2 Seen MSE | Additive 子集 MSE | 全部双基因 Δr | 全部双基因 ΔR² |
| --- | ---: | ---: | ---: | ---: | ---: |
| GenePT + DepMap / SAB + PMA | 0.18934 ± 0.07182 | 0.06752 ± 0.02981 | 0.03346 ± 0.01195 | 0.85132 ± 0.02128 | 0.60750 ± 0.09308 |
| GenePT + DepMap / MLP | 0.18552 ± 0.06967 | 0.06472 ± 0.03009 | 0.03012 ± 0.01102 | 0.85967 ± 0.01757 | 0.61783 ± 0.09452 |
| GenePT + DepMap / Ridge | 0.18185 ± 0.06764 | 0.06740 ± 0.02922 | 0.03085 ± 0.01177 | 0.86005 ± 0.01768 | 0.62157 ± 0.08856 |
| GenePT + DepMap / RBF Kernel Ridge | 0.18435 ± 0.07096 | 0.06580 ± 0.02950 | 0.02918 ± 0.01125 | 0.85786 ± 0.01968 | 0.62154 ± 0.09375 |
| GenePT / SAB + PMA | 0.18964 ± 0.06654 | 0.06759 ± 0.03025 | 0.03335 ± 0.01496 | 0.84464 ± 0.02449 | 0.60769 ± 0.08118 |
| GenePT / MLP | 0.18863 ± 0.07124 | 0.06964 ± 0.02800 | 0.03343 ± 0.01205 | 0.85760 ± 0.01870 | 0.61416 ± 0.09532 |
| GenePT / Ridge | 0.18442 ± 0.07050 | 0.06728 ± 0.03191 | 0.03063 ± 0.01590 | 0.85931 ± 0.01837 | 0.61917 ± 0.09468 |
| GenePT / RBF Kernel Ridge | 0.18219 ± 0.06831 | 0.06621 ± 0.02984 | 0.03062 ± 0.01375 | 0.85930 ± 0.01857 | 0.62482 ± 0.09017 |
| DepMap / SAB + PMA | 0.19445 ± 0.07110 | 0.07278 ± 0.03361 | 0.03717 ± 0.01432 | 0.85027 ± 0.02170 | 0.59959 ± 0.09875 |
| DepMap / MLP | 0.18684 ± 0.06924 | 0.06836 ± 0.02913 | 0.03290 ± 0.01211 | 0.85848 ± 0.01677 | 0.61388 ± 0.09202 |
| DepMap / Ridge | 0.18445 ± 0.06929 | 0.06897 ± 0.02837 | 0.03076 ± 0.01206 | 0.85868 ± 0.01691 | 0.61486 ± 0.08860 |
| DepMap / RBF Kernel Ridge | 0.18506 ± 0.07153 | 0.06687 ± 0.02872 | 0.02950 ± 0.01123 | 0.85782 ± 0.01885 | 0.61867 ± 0.09555 |
| 跨维度／融合／方法验证选择 | 0.18600 ± 0.06714 | 0.06547 ± 0.02997 | 0.03022 ± 0.01087 | 0.85519 ± 0.02052 | 0.61405 ± 0.09121 |

### 9.3 按验证全基因选择PCA维度的测试结果

| 方法 | 全部双基因 MSE | 2/2 Seen MSE | Additive 子集 MSE | 全部双基因 Δr | 全部双基因 ΔR² |
| --- | ---: | ---: | ---: | ---: | ---: |
| GenePT + DepMap / SAB + PMA | 0.19225 ± 0.07258 | 0.07039 ± 0.03217 | 0.03610 ± 0.01370 | 0.84906 ± 0.01912 | 0.60283 ± 0.09158 |
| GenePT + DepMap / MLP | 0.18614 ± 0.07253 | 0.06514 ± 0.03001 | 0.02860 ± 0.00972 | 0.85781 ± 0.01898 | 0.61660 ± 0.09757 |
| GenePT + DepMap / Ridge | 0.18343 ± 0.06924 | 0.06774 ± 0.02960 | 0.02991 ± 0.01267 | 0.85941 ± 0.01743 | 0.61939 ± 0.09115 |
| GenePT + DepMap / RBF Kernel Ridge | 0.18571 ± 0.07201 | 0.06627 ± 0.02973 | 0.02957 ± 0.01232 | 0.85727 ± 0.02037 | 0.61875 ± 0.09492 |
| GenePT / SAB + PMA | 0.20142 ± 0.07607 | 0.07392 ± 0.03363 | 0.03944 ± 0.01586 | 0.84070 ± 0.02795 | 0.58792 ± 0.10511 |
| GenePT / MLP | 0.19122 ± 0.07171 | 0.07080 ± 0.02682 | 0.03460 ± 0.01126 | 0.85682 ± 0.01913 | 0.61079 ± 0.09508 |
| GenePT / Ridge | 0.18462 ± 0.07011 | 0.06808 ± 0.03151 | 0.03164 ± 0.01560 | 0.85946 ± 0.01856 | 0.61917 ± 0.09450 |
| GenePT / RBF Kernel Ridge | 0.18224 ± 0.06804 | 0.06646 ± 0.03020 | 0.03066 ± 0.01375 | 0.85868 ± 0.01767 | 0.62458 ± 0.08973 |
| DepMap / SAB + PMA | 0.19188 ± 0.07048 | 0.07268 ± 0.03115 | 0.03686 ± 0.01315 | 0.85560 ± 0.01946 | 0.60456 ± 0.10055 |
| DepMap / MLP | 0.18692 ± 0.06922 | 0.06843 ± 0.02923 | 0.03296 ± 0.01215 | 0.85822 ± 0.01690 | 0.61269 ± 0.09242 |
| DepMap / Ridge | 0.18451 ± 0.06927 | 0.06903 ± 0.02845 | 0.03082 ± 0.01208 | 0.85864 ± 0.01692 | 0.61473 ± 0.08864 |
| DepMap / RBF Kernel Ridge | 0.18495 ± 0.07150 | 0.06714 ± 0.02850 | 0.02997 ± 0.01187 | 0.85662 ± 0.01995 | 0.61724 ± 0.09532 |
| 跨维度／融合／方法验证选择 | 0.18740 ± 0.07309 | 0.06598 ± 0.02859 | 0.02898 ± 0.00928 | 0.85363 ± 0.02120 | 0.61278 ± 0.09794 |

上述每行仍同时报告测试Top20 MSE、Top20 Δr、Top20 ΔR²；`all_gene`行出现Top20指标是正常的：**选模型的指标与最终报告的指标是两件事**。

### 9.4 各划分实际选中的维度

GP/DM表示GenePT维度/DepMap维度；“—”表示未使用该路，“基线”表示没有选外部embedding模型。

**按验证Top20选择：**

| 配置／方法 | seed1：GP/DM | seed2：GP/DM | seed3：GP/DM | seed4：GP/DM | seed5：GP/DM |
| --- | ---: | ---: | ---: | ---: | ---: |
| GP + DM / set_transformer | 24/63 | 4/48 | 48/63 | 32/63 | 48/63 |
| GP + DM / mlp | 16/32 | 64/32 | 4/8 | 16/48 | 24/63 |
| GP + DM / ridge | 8/8 | 64/63 | 16/63 | 24/16 | 24/4 |
| GP + DM / kernel_ridge | 8/48 | 24/24 | 4/63 | 32/16 | 32/16 |
| GP / set_transformer | 16/— | 64/— | 64/— | 16/— | 8/— |
| GP / mlp | 32/— | 48/— | 4/— | 48/— | 48/— |
| GP / ridge | 8/— | 64/— | 16/— | 24/— | 48/— |
| GP / kernel_ridge | 64/— | 64/— | 8/— | 24/— | 16/— |
| DM / set_transformer | —/24 | —/24 | —/63 | —/8 | —/48 |
| DM / mlp | —/63 | —/48 | —/32 | —/16 | —/63 |
| DM / ridge | —/8 | —/63 | —/63 | —/63 | —/63 |
| DM / kernel_ridge | —/48 | —/24 | —/63 | —/63 | —/63 |
| 跨方法验证选择 | 基线 | 4/48 | 4/8 | 16/48 | 24/4 |

**按验证全基因选择：**

| 配置／方法 | seed1：GP/DM | seed2：GP/DM | seed3：GP/DM | seed4：GP/DM | seed5：GP/DM |
| --- | ---: | ---: | ---: | ---: | ---: |
| GP + DM / set_transformer | 24/8 | 4/48 | 8/16 | 24/8 | 8/16 |
| GP + DM / mlp | 24/4 | 64/32 | 16/63 | 64/48 | 48/4 |
| GP + DM / ridge | 24/16 | 64/63 | 24/63 | 48/63 | 16/63 |
| GP + DM / kernel_ridge | 16/8 | 24/24 | 24/4 | 48/63 | 16/63 |
| GP / set_transformer | 24/— | 64/— | 4/— | 48/— | 32/— |
| GP / mlp | 16/— | 24/— | 4/— | 32/— | 24/— |
| GP / ridge | 24/— | 64/— | 24/— | 48/— | 48/— |
| GP / kernel_ridge | 24/— | 64/— | 24/— | 48/— | 16/— |
| DM / set_transformer | —/8 | —/48 | —/63 | —/8 | —/32 |
| DM / mlp | —/16 | —/48 | —/32 | —/16 | —/63 |
| DM / ridge | —/16 | —/63 | —/63 | —/63 | —/63 |
| DM / kernel_ridge | —/16 | —/63 | —/4 | —/63 | —/63 |
| 跨方法验证选择 | 24/4 | 4/48 | 16/63 | 64/48 | 48/4 |

“之前直接加入embeddings后MSE为0.18185”的结果对应 **GenePT + DepMap + Ridge，验证Top20选维度**，五划分依次是 **8/8、64/63、16/63、24/16、24/4**，并不是一套统一维度。相对原Ridge的0.18500约降低1.70%，相对原RBF的0.18230只低约0.25%；两种参照的含义不同。

固定32维对照、每个种子的结果、最终选中模型及验证搜索面分别见 [comparison_summary.csv](GEARS/new_embeddings/test_different_PACd/grid_search/report_results/comparison_summary.csv)、[comparison_each_seed.csv](GEARS/new_embeddings/test_different_PACd/grid_search/report_results/comparison_each_seed.csv)、[selected_configs.csv](GEARS/new_embeddings/test_different_PACd/grid_search/selected_configs.csv)、[validation_landscape.csv](GEARS/new_embeddings/test_different_PACd/grid_search/report_results/validation_landscape.csv)。跨划分平均搜索面只用于描述，不用于代替各划分独立选参。

## 10. 不使用 PCA：no_pca

GenePT保留1536维，DepMap保留排除K562后的1360维。GenePT继续L2归一化；DepMap填补和标准化继续只拟合训练基因。三个token维度依次为2962（双路）、1601（GenePT）、1425（DepMap），包含GEARS64维和available标记。

“不使用PCA”不等于网络内部没有映射：神经方法仍有原来的可训练64维共享输入投影。其余损失、训练、零残差候选、早停及经典网格保持固定32维实验设置，新增60个实验。

| 方法 | 全部双基因 MSE | 2/2 Seen MSE | Additive 子集 MSE | 全部双基因 Δr | 全部双基因 ΔR² |
| --- | ---: | ---: | ---: | ---: | ---: |
| GenePT + DepMap / SAB + PMA | 0.19788 ± 0.07632 | 0.07255 ± 0.03003 | 0.03921 ± 0.01785 | 0.83761 ± 0.03692 | 0.59376 ± 0.09851 |
| GenePT + DepMap / MLP | 0.19227 ± 0.07556 | 0.07448 ± 0.02790 | 0.04119 ± 0.01417 | 0.85158 ± 0.01953 | 0.59979 ± 0.08961 |
| GenePT + DepMap / Ridge | 0.18924 ± 0.07328 | 0.07526 ± 0.02496 | 0.04225 ± 0.01784 | 0.85097 ± 0.01879 | 0.59793 ± 0.08262 |
| GenePT + DepMap / RBF Kernel Ridge | 0.18982 ± 0.07759 | 0.06763 ± 0.02923 | 0.03115 ± 0.00822 | 0.85308 ± 0.02250 | 0.61044 ± 0.09996 |
| GenePT / SAB + PMA | 0.19443 ± 0.07722 | 0.07402 ± 0.02670 | 0.04041 ± 0.01687 | 0.84828 ± 0.02746 | 0.59608 ± 0.10153 |
| GenePT / MLP | 0.19297 ± 0.07848 | 0.07286 ± 0.03012 | 0.03787 ± 0.01527 | 0.85115 ± 0.02672 | 0.60371 ± 0.10536 |
| GenePT / Ridge | 0.18915 ± 0.07690 | 0.06809 ± 0.03099 | 0.03123 ± 0.00954 | 0.85410 ± 0.02337 | 0.61275 ± 0.09717 |
| GenePT / RBF Kernel Ridge | 0.18986 ± 0.07656 | 0.06744 ± 0.03059 | 0.03203 ± 0.01225 | 0.85417 ± 0.02285 | 0.61126 ± 0.09839 |
| DepMap / SAB + PMA | 0.19109 ± 0.06893 | 0.07308 ± 0.03164 | 0.04034 ± 0.01742 | 0.85098 ± 0.01984 | 0.60120 ± 0.09494 |
| DepMap / MLP | 0.19012 ± 0.06709 | 0.08012 ± 0.02079 | 0.04642 ± 0.01257 | 0.85191 ± 0.01355 | 0.59232 ± 0.07692 |
| DepMap / Ridge | 0.18883 ± 0.06596 | 0.07566 ± 0.02388 | 0.04258 ± 0.01728 | 0.85254 ± 0.01393 | 0.58590 ± 0.05970 |
| DepMap / RBF Kernel Ridge | 0.18971 ± 0.07359 | 0.06951 ± 0.03002 | 0.03376 ± 0.01237 | 0.85301 ± 0.02084 | 0.60717 ± 0.09626 |

DepMap + Ridge 的整体MSE最低，为0.18883，仍高于固定32维组最小的0.18373和PCA搜索方案的0.18185。个别配置相对各自固定32维对照改善，例如DepMap的SAB和RBF；不能据此说所有无PCA配置都变差，但没有出现整体最强成绩的突破。

结果：[no_pca/experiment/report_results/](GEARS/new_embeddings/no_pca/experiment/report_results/)、[恢复预测与对称性复核](GEARS/new_embeddings/no_pca/experiment/report_results/verification.json)。此目录中的fixed32、top20_de等行是复用对照，不是无PCA新训练。

## 11. Additive State 与迭代潜在交互：LCD_try

### 11.1 模型定义

```text
delta_add = (b_AB − training_control_mean) / training_RMS
z0 = Encoder(delta_add)
p_AB = Projection([e_A+e_B, e_A*e_B, abs(e_A−e_B)])
z(t+1) = z(t) + eta * UpdateMLP([z(t), p_AB])
residual_hat = Decoder(zT − z0)
最终预测 = b_AB + residual_hat
```

Encoder为Linear(5045,d)+GELU；交互投影为Linear(192,d)+GELU；更新MLP为Linear(2d,64)+GELU+Linear(64,d)；Decoder为无偏置Linear(d,5045)，零初始化。GEARS冻结，**本阶段Encoder、交互投影、更新MLP和Decoder一起训练**，没有GenePT/DepMap。

MLP + State是一次计算 eta*f(z0,p_AB) 后解码的无迭代对照；Iterative Residual执行2或3次共享参数更新。本模型受LCD启发，但没有实现扩散加噪／去噪、score matching或因果识别。

### 11.2 搜索、固定消融与实际配置

潜在维度32/64；eta=0.25/0.5/1；残差幅度正则lambda=0/0.01/0.1；lr=0.0003/0.001。一步模型36配置、2/3步迭代模型72配置，共540次新训练。

MSE + lambda*预测残差平方均值；AdamW weight_decay0.01、batch32、cosine schedule、clip1、初始化seed0；最多160轮、至少20轮、patience20。checkpoint按验证全基因残差MSE早停，含epoch0；主配置按验证Top20 MSE选择，另保留验证全基因选择。固定对照统一d32、eta0.5、lambda0.01、lr0.001，对比1步与3步。

| 划分 | 主MLP + State：d/T/eta/lambda/lr | 主Iterative：d/T/eta/lambda/lr |
| --- | ---: | ---: |
| 1 | 32/1/0.25/0/0.0003 | 32/2/0.5/0/0.0003 |
| 2 | 64/1/1/0/0.001 | 64/2/1/0/0.001 |
| 3 | 32/1/1/0.1/0.0003 | 64/3/0.5/0.1/0.001 |
| 4 | 64/1/0.5/0.01/0.001 | 32/2/0.25/0/0.001 |
| 5 | 32/1/1/0/0.001 | 64/3/1/0.01/0.001 |

### 11.3 所有选择规则和固定对照的结果

| 方法 | 全部双基因 MSE | 2/2 Seen MSE | Additive 子集 MSE | 全部双基因 Δr | 全部双基因 ΔR² |
| --- | ---: | ---: | ---: | ---: | ---: |
| Additive + GEARS | 0.19072 ± 0.06456 | 0.08381 ± 0.02558 | 0.05060 ± 0.01091 | 0.85441 ± 0.01666 | 0.59337 ± 0.09378 |
| MLP 残差 | 0.18871 ± 0.06781 | 0.07280 ± 0.02920 | 0.03787 ± 0.01325 | 0.85702 ± 0.01740 | 0.60779 ± 0.08993 |
| MLP + State（验证 Top20 选配置） | 0.19474 ± 0.06740 | 0.06720 ± 0.02965 | 0.03101 ± 0.01212 | 0.84967 ± 0.02438 | 0.60727 ± 0.08497 |
| Iterative Residual（验证 Top20 选配置） | 0.19326 ± 0.06122 | 0.06940 ± 0.03119 | 0.03254 ± 0.01458 | 0.85026 ± 0.01649 | 0.60674 ± 0.07809 |
| MLP + State（验证全基因选配置） | 0.19655 ± 0.06581 | 0.06807 ± 0.02916 | 0.03180 ± 0.01229 | 0.85024 ± 0.01876 | 0.60465 ± 0.08380 |
| Iterative Residual（验证全基因选配置） | 0.19547 ± 0.06848 | 0.06755 ± 0.02962 | 0.03118 ± 0.01003 | 0.85017 ± 0.02142 | 0.60687 ± 0.08808 |
| MLP + State（固定配置） | 0.20280 ± 0.07343 | 0.06850 ± 0.02901 | 0.03287 ± 0.01518 | 0.84249 ± 0.02637 | 0.59355 ± 0.08930 |
| Iterative Residual（固定配置） | 0.19412 ± 0.06658 | 0.06776 ± 0.02895 | 0.03169 ± 0.01182 | 0.85038 ± 0.02358 | 0.60819 ± 0.08725 |

相对原MLP残差，主MLP + State在2/2 Seen从0.07280降至0.06720（约7.69%），但全部双基因从0.18871升至0.19474。主迭代模型在整体上略好于主State MLP，却未超过加性基线或原MLP；固定对照也不能单独隔离“迭代次数”与“累计更新幅度”的作用。

旧MLP残差没有540候选的调参预算，主结果的差异同时涉及结构和选择流程。1/2、0/2 Seen结果在第14节；所有候选及最终选择见 [validation_trials.csv](GEARS/LCD_try/validation_trials.csv)、[selected_configs.csv](GEARS/LCD_try/selected_configs.csv)，指标见 [comparison_summary.csv](GEARS/LCD_try/report_results/comparison_summary.csv)。

## 12. 冻结 State 的 Ridge / RBF：RBF_and_ridge

复用上阶段各划分主MLP + State选中checkpoint的Encoder和交互投影，**全部冻结，不重新训练Encoder**。z0与p_AB各为d维，五划分d依次32、64、32、64、32。

- `state`输入为 [z0,p_AB]，宽度2d。
- `pair`输入只有同一个冻结交互投影p_AB，宽度d。它与原GEARS-only模型直接使用原始token对称特征的结构不同。
- Ridge/RBF的训练集StandardScaler、alpha/gamma网格及验证全基因MSE选择沿用第6节，并含零残差。
- 两种方法×两个输入×五划分=20个readout；内部含零候选共210个验证候选。

| 方法 | 全部双基因 MSE | 2/2 Seen MSE | Additive 子集 MSE | 全部双基因 Δr | 全部双基因 ΔR² |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ridge 残差 | 0.18500 ± 0.06926 | 0.06986 ± 0.03010 | 0.03185 ± 0.01508 | 0.85904 ± 0.01527 | 0.61793 ± 0.09106 |
| RBF Kernel Ridge 残差 | 0.18230 ± 0.06916 | 0.06748 ± 0.02907 | 0.03121 ± 0.01339 | 0.85883 ± 0.01706 | 0.62200 ± 0.09176 |
| MLP + State（验证 Top20 选配置） | 0.19474 ± 0.06740 | 0.06720 ± 0.02965 | 0.03101 ± 0.01212 | 0.84967 ± 0.02438 | 0.60727 ± 0.08497 |
| Ridge + 冻结 p_AB（不输入 State） | 0.18413 ± 0.06919 | 0.06920 ± 0.02814 | 0.03146 ± 0.01125 | 0.85949 ± 0.01829 | 0.61780 ± 0.09226 |
| Ridge + State | 0.19194 ± 0.07066 | 0.06811 ± 0.02823 | 0.03144 ± 0.01344 | 0.85267 ± 0.02238 | 0.60938 ± 0.09087 |
| RBF + 冻结 p_AB（不输入 State） | 0.18476 ± 0.07046 | 0.06862 ± 0.02910 | 0.03180 ± 0.01219 | 0.85887 ± 0.01913 | 0.61692 ± 0.09438 |
| RBF + State | 0.18751 ± 0.07212 | 0.06388 ± 0.02856 | 0.02802 ± 0.01097 | 0.85555 ± 0.02232 | 0.61640 ± 0.09416 |

2/2 Seen上，RBF + State为0.06388，相对原RBF的0.06748降低约5.34%，相对原联合训练State MLP的0.06720降低约4.94%；相对同一冻结p_AB、去掉State的RBF（0.06862）降低约6.92%。但在全部双基因上0.18751高于原RBF的0.18230。局部提升没有转化为整体最优。

结果：[comparison_summary.csv](GEARS/LCD_try/RBF_and_ridge/report_results/comparison_summary.csv)、[2/2 Seen逐种子结果](GEARS/LCD_try/RBF_and_ridge/report_results/focus_seen2_each_seed.csv)、[配对变化](GEARS/LCD_try/RBF_and_ridge/report_results/paired_seen2_comparisons.csv)、[20模型复核](GEARS/LCD_try/RBF_and_ridge/report_results/verification.json)。

## 13. State + 新embeddings组合：combine_all

### 13.1 输入与公平对照

本轮GenePT、DepMap各32维，保留两路独立维度参数接口；**尚未在含State的新结构上进行PCA维度网格搜索，也没有在此测试无PCA**。

复用第12节冻结的 [z0,p_AB]，对每路外部embedding加available标记，并构建两个基因的sum/product/abs-difference特征后拼接。因此每路外部特征增加3×(32+1)=99维；基础State输入64/128维，单路总宽163/227维、双路262/326维。所有输入标准化只拟合训练组合。

- RBF沿用原网格及验证全基因MSE选择；不加外部特征的5个RBF + State checkpoint直接复用，复核预测逐元素一致。
- MLP为拼接输入 → 64 GELU → 64 GELU → 5045维零初始化输出。GEARS、Encoder、交互投影全冻结，只训练新readout；160轮上限、20轮patience、至少20轮、lr0.001、weight_decay0.01、幅度正则0.01、batch32、seed0。
- 另训练5个同结构“不加外部特征”的MLP对照，隔离外部输入的贡献。它**不是**第11节Encoder一起训练的 `mlp_state`。
- 共35次新拟合（30个融合分支+5个MLP对照），加5个复用RBF对照，共40个最终readout。全部锁定后统一测试。

### 13.2 全部测试双基因

| 方法 | Top20 DE MSE | Top20 DE Δr | Top20 DE ΔR² |
| --- | ---: | ---: | ---: |
| RBF Kernel Ridge + State / 不加外部特征 | 0.18751 ± 0.07212 | 0.85555 ± 0.02232 | 0.61640 ± 0.09416 |
| MLP + State / 不加外部特征 | 0.19185 ± 0.06840 | 0.85434 ± 0.01824 | 0.60523 ± 0.09229 |
| RBF Kernel Ridge + State / GenePT + DepMap | 0.19216 ± 0.07631 | 0.85323 ± 0.02422 | 0.60807 ± 0.10137 |
| MLP + State / GenePT + DepMap | 0.18777 ± 0.06962 | 0.85595 ± 0.01816 | 0.60677 ± 0.09313 |
| RBF Kernel Ridge + State / GenePT | 0.19054 ± 0.07318 | 0.85532 ± 0.02100 | 0.61305 ± 0.09629 |
| MLP + State / GenePT | 0.18885 ± 0.06781 | 0.85509 ± 0.01907 | 0.60692 ± 0.09135 |
| RBF Kernel Ridge + State / DepMap | 0.19527 ± 0.07948 | 0.84958 ± 0.02780 | 0.60139 ± 0.10614 |
| MLP + State / DepMap | 0.18955 ± 0.06876 | 0.85204 ± 0.01704 | 0.60012 ± 0.08973 |

### 13.3 2/2 Seen

| 方法 | Top20 DE MSE | Top20 DE Δr | Top20 DE ΔR² |
| --- | ---: | ---: | ---: |
| RBF Kernel Ridge + State / 不加外部特征 | 0.06388 ± 0.02856 | 0.95134 ± 0.03074 | 0.83590 ± 0.11676 |
| MLP + State / 不加外部特征 | 0.07069 ± 0.02535 | 0.94970 ± 0.02879 | 0.82311 ± 0.10506 |
| RBF Kernel Ridge + State / GenePT + DepMap | 0.06708 ± 0.02982 | 0.95206 ± 0.03096 | 0.83325 ± 0.11561 |
| MLP + State / GenePT + DepMap | 0.07213 ± 0.02280 | 0.95029 ± 0.02984 | 0.81961 ± 0.10519 |
| RBF Kernel Ridge + State / GenePT | 0.06604 ± 0.03191 | 0.95265 ± 0.03049 | 0.83601 ± 0.11683 |
| MLP + State / GenePT | 0.06970 ± 0.02521 | 0.95039 ± 0.02973 | 0.81641 ± 0.10370 |
| RBF Kernel Ridge + State / DepMap | 0.06839 ± 0.02930 | 0.95106 ± 0.03059 | 0.82947 ± 0.11705 |
| MLP + State / DepMap | 0.07470 ± 0.02189 | 0.94934 ± 0.02910 | 0.81422 ± 0.10379 |

### 13.4 相对本轮同结构、无外部特征对照的变化

改善率 = 100×(1−新模型MSE/对照MSE)，正值表示MSE降低；数值基于未四舍五入的均值。

| 新增特征／分支 | 全部双基因改善率 | 改善划分 | 2/2 Seen改善率 | 改善划分 |
| --- | ---: | ---: | ---: | ---: |
| GenePT + DepMap / RBF Kernel Ridge | -2.48% | 2/5 | -5.01% | 1/5 |
| GenePT + DepMap / MLP | 2.13% | 5/5 | -2.04% | 3/5 |
| GenePT / RBF Kernel Ridge | -1.62% | 3/5 | -3.39% | 3/5 |
| GenePT / MLP | 1.57% | 3/5 | 1.41% | 3/5 |
| DepMap / RBF Kernel Ridge | -4.14% | 2/5 | -7.06% | 0/5 |
| DepMap / MLP | 1.20% | 4/5 | -5.67% | 2/5 |

**MLP + 两路embeddings + State确实改善了全部测试双基因的平均Top20 MSE**：相对本轮同结构对照降低2.13%，相对原联合训练State MLP降低3.58%，相对旧固定32维双路MLP、不加State降低1.32%。但2/2 Seen未优于这三个对应对照；全部双基因的Δr和ΔR²也并非都优于旧无State双路MLP。因此结论应限定指标和范围。

本轮RBF加入任一种外部特征后，两个主范围的平均MSE均高于不加外部特征的RBF + State；没有超过0.06388的2/2 Seen结果。MLP + GenePT单路在2/2 Seen相对本轮同结构对照降低1.41%，但仍高于原联合训练State MLP的0.06720。

结果：[comparison_summary.csv](GEARS/combine_all/experiments/pca_g32_d32/report_results/comparison_summary.csv)、[paired_comparisons.csv](GEARS/combine_all/experiments/pca_g32_d32/report_results/paired_comparisons.csv)、[逐划分选择](GEARS/combine_all/experiments/pca_g32_d32/report_results/selection_summary.csv)、[柱状图](GEARS/combine_all/experiments/pca_g32_d32/report_results/figures/)、[40模型复核](GEARS/combine_all/experiments/pca_g32_d32/report_results/verification.json)。

## 14. 所有方法的 Seen 分组补充

以下只列Top20 DE MSE。第4–13节同时给出全部双基因、Additive子集和总体Top20相关性；各分组的完整Pearson/R²及已有的全基因指标在对应源CSV。单划分探索独立标注，原Additive覆盖不全的类别不填部分均值。

### 14.1 基线、历史结构和GEARS-only表达残差

| 方法 | 2/2 Seen | 1/2 Seen | 0/2 Seen |
| --- | ---: | ---: | ---: |
| Original GEARS | 0.16448 ± 0.02988 | 0.25793 ± 0.07493 | 0.41031 ± 0.25931 |
| No-change（训练 Control 均值） | 0.64671 ± 0.08693 | 0.66879 ± 0.07677 | 0.75160 ± 0.27237 |
| Additive（训练单扰动均值） | — | — | — |
| Additive + GEARS | 0.08381 ± 0.02558 | 0.20400 ± 0.07806 | 0.39509 ± 0.22950 |
| All-GEARS additive | 0.13617 ± 0.02586 | 0.23787 ± 0.07277 | 0.39509 ± 0.22950 |
| GEARS 联合训练对照 | 0.17264 ± 0.03469 | 0.25429 ± 0.07248 | 0.38928 ± 0.23579 |
| GEARS + joint SAB 隐藏残差 | 0.17036 ± 0.02703 | 0.25564 ± 0.06709 | 0.39686 ± 0.24314 |
| GEARS + joint MLP 隐藏残差 | 0.17471 ± 0.03210 | 0.26584 ± 0.06790 | 0.41766 ± 0.22940 |
| GEARS + frozen SAB 隐藏残差 | 0.12760 ± 0.02414 | 0.22013 ± 0.05607 | 0.36124 ± 0.24467 |
| GEARS + frozen MLP 隐藏残差 | 0.12710 ± 0.02270 | 0.22012 ± 0.05952 | 0.34666 ± 0.22937 |
| GEARS 求和替换 SAB/PMA（仅 seed1） | 0.25655 | 0.29250 | 0.23650 |
| Interaction-only（仅 seed1） | 0.14801 | 0.21312 | 0.14149 |
| Output-lowrank（仅 seed1） | 0.15600 | 0.20019 | 0.15176 |
| SAB + PMA 残差 | 0.07795 ± 0.03162 | 0.22124 ± 0.08332 | 0.42106 ± 0.25749 |
| MLP 残差 | 0.07280 ± 0.02920 | 0.20336 ± 0.07852 | 0.41170 ± 0.25996 |
| Ridge 残差 | 0.06986 ± 0.03010 | 0.20098 ± 0.07879 | 0.39645 ± 0.26602 |
| Bilinear 残差 | 0.08147 ± 0.02649 | 0.20498 ± 0.07580 | 0.39321 ± 0.23001 |
| RBF Kernel Ridge 残差 | 0.06748 ± 0.02907 | 0.19809 ± 0.07995 | 0.39254 ± 0.26039 |
| Mean Residual | 0.08165 ± 0.02284 | 0.20040 ± 0.07836 | 0.38994 ± 0.23562 |

### 14.2 固定32维融合

| 方法 | 2/2 Seen | 1/2 Seen | 0/2 Seen |
| --- | ---: | ---: | ---: |
| GenePT + DepMap / SAB + PMA | 0.08038 ± 0.02942 | 0.20600 ± 0.08308 | 0.40017 ± 0.23430 |
| GenePT + DepMap / MLP | 0.07191 ± 0.02683 | 0.20610 ± 0.08183 | 0.41761 ± 0.28070 |
| GenePT + DepMap / Ridge | 0.06923 ± 0.02841 | 0.20165 ± 0.08577 | 0.40736 ± 0.27611 |
| GenePT + DepMap / RBF Kernel Ridge | 0.06691 ± 0.02928 | 0.20460 ± 0.08610 | 0.40730 ± 0.27645 |
| GenePT / SAB + PMA | 0.07622 ± 0.02395 | 0.20466 ± 0.08913 | 0.42591 ± 0.29041 |
| GenePT / MLP | 0.07251 ± 0.02834 | 0.20734 ± 0.08210 | 0.41741 ± 0.27592 |
| GenePT / Ridge | 0.06818 ± 0.03109 | 0.20033 ± 0.07971 | 0.40005 ± 0.27133 |
| GenePT / RBF Kernel Ridge | 0.06602 ± 0.03120 | 0.20044 ± 0.07985 | 0.40123 ± 0.27135 |
| DepMap / SAB + PMA | 0.07862 ± 0.02685 | 0.20657 ± 0.08347 | 0.40708 ± 0.23665 |
| DepMap / MLP | 0.07072 ± 0.02757 | 0.20618 ± 0.08191 | 0.40988 ± 0.25584 |
| DepMap / Ridge | 0.07140 ± 0.02749 | 0.20397 ± 0.08734 | 0.40970 ± 0.27100 |
| DepMap / RBF Kernel Ridge | 0.06976 ± 0.02868 | 0.20724 ± 0.09164 | 0.41504 ± 0.28169 |

### 14.3 PCA搜索：验证Top20选维度

| 方法 | 2/2 Seen | 1/2 Seen | 0/2 Seen |
| --- | ---: | ---: | ---: |
| GenePT + DepMap / SAB + PMA | 0.06752 ± 0.02981 | 0.20442 ± 0.07899 | 0.44126 ± 0.30930 |
| GenePT + DepMap / MLP | 0.06472 ± 0.03009 | 0.20188 ± 0.08026 | 0.40919 ± 0.26056 |
| GenePT + DepMap / Ridge | 0.06740 ± 0.02922 | 0.19616 ± 0.07651 | 0.40559 ± 0.28177 |
| GenePT + DepMap / RBF Kernel Ridge | 0.06580 ± 0.02950 | 0.20017 ± 0.07930 | 0.40625 ± 0.27622 |
| GenePT / SAB + PMA | 0.06759 ± 0.03025 | 0.20462 ± 0.07225 | 0.43325 ± 0.27799 |
| GenePT / MLP | 0.06964 ± 0.02800 | 0.20397 ± 0.08197 | 0.42087 ± 0.27510 |
| GenePT / Ridge | 0.06728 ± 0.03191 | 0.20063 ± 0.08089 | 0.39749 ± 0.26947 |
| GenePT / RBF Kernel Ridge | 0.06621 ± 0.02984 | 0.19764 ± 0.07708 | 0.40156 ± 0.27561 |
| DepMap / SAB + PMA | 0.07278 ± 0.03361 | 0.21062 ± 0.07937 | 0.41439 ± 0.26449 |
| DepMap / MLP | 0.06836 ± 0.02913 | 0.20235 ± 0.08109 | 0.40836 ± 0.25606 |
| DepMap / Ridge | 0.06897 ± 0.02837 | 0.19960 ± 0.08029 | 0.39847 ± 0.25822 |
| DepMap / RBF Kernel Ridge | 0.06687 ± 0.02872 | 0.20160 ± 0.08188 | 0.39845 ± 0.25960 |
| 跨维度／融合／方法验证选择 | 0.06547 ± 0.02997 | 0.20276 ± 0.07574 | 0.41300 ± 0.27307 |

### 14.4 PCA搜索：验证全基因选维度

| 方法 | 2/2 Seen | 1/2 Seen | 0/2 Seen |
| --- | ---: | ---: | ---: |
| GenePT + DepMap / SAB + PMA | 0.07039 ± 0.03217 | 0.20857 ± 0.08191 | 0.42403 ± 0.27168 |
| GenePT + DepMap / MLP | 0.06514 ± 0.03001 | 0.20176 ± 0.08379 | 0.41900 ± 0.26745 |
| GenePT + DepMap / Ridge | 0.06774 ± 0.02960 | 0.19832 ± 0.07974 | 0.40244 ± 0.26698 |
| GenePT + DepMap / RBF Kernel Ridge | 0.06627 ± 0.02973 | 0.20206 ± 0.08120 | 0.40324 ± 0.27061 |
| GenePT / SAB + PMA | 0.07392 ± 0.03363 | 0.21614 ± 0.08639 | 0.45335 ± 0.27480 |
| GenePT / MLP | 0.07080 ± 0.02682 | 0.20773 ± 0.08254 | 0.41604 ± 0.26682 |
| GenePT / Ridge | 0.06808 ± 0.03151 | 0.20043 ± 0.08103 | 0.39988 ± 0.26628 |
| GenePT / RBF Kernel Ridge | 0.06646 ± 0.03020 | 0.19740 ± 0.07700 | 0.40419 ± 0.27199 |
| DepMap / SAB + PMA | 0.07268 ± 0.03115 | 0.20948 ± 0.08230 | 0.39750 ± 0.24728 |
| DepMap / MLP | 0.06843 ± 0.02923 | 0.20214 ± 0.08110 | 0.40984 ± 0.25439 |
| DepMap / Ridge | 0.06903 ± 0.02845 | 0.19964 ± 0.08028 | 0.39855 ± 0.25813 |
| DepMap / RBF Kernel Ridge | 0.06714 ± 0.02850 | 0.20087 ± 0.08169 | 0.39885 ± 0.26174 |
| 跨维度／融合／方法验证选择 | 0.06598 ± 0.02859 | 0.20350 ± 0.08372 | 0.41874 ± 0.26733 |

### 14.5 无PCA融合

| 方法 | 2/2 Seen | 1/2 Seen | 0/2 Seen |
| --- | ---: | ---: | ---: |
| GenePT + DepMap / SAB + PMA | 0.07255 ± 0.03003 | 0.21056 ± 0.08148 | 0.44192 ± 0.28552 |
| GenePT + DepMap / MLP | 0.07448 ± 0.02790 | 0.20741 ± 0.08560 | 0.42803 ± 0.30434 |
| GenePT + DepMap / Ridge | 0.07526 ± 0.02496 | 0.20227 ± 0.08468 | 0.43191 ± 0.30869 |
| GenePT + DepMap / RBF Kernel Ridge | 0.06763 ± 0.02923 | 0.20442 ± 0.08648 | 0.43704 ± 0.31019 |
| GenePT / SAB + PMA | 0.07402 ± 0.02670 | 0.20820 ± 0.08904 | 0.45421 ± 0.31035 |
| GenePT / MLP | 0.07286 ± 0.03012 | 0.20801 ± 0.08904 | 0.43840 ± 0.30355 |
| GenePT / Ridge | 0.06809 ± 0.03099 | 0.20324 ± 0.08641 | 0.43795 ± 0.30743 |
| GenePT / RBF Kernel Ridge | 0.06744 ± 0.03059 | 0.20473 ± 0.08567 | 0.43550 ± 0.30292 |
| DepMap / SAB + PMA | 0.07308 ± 0.03164 | 0.20575 ± 0.07903 | 0.40982 ± 0.25709 |
| DepMap / MLP | 0.08012 ± 0.02079 | 0.20399 ± 0.07932 | 0.40305 ± 0.25509 |
| DepMap / Ridge | 0.07566 ± 0.02388 | 0.20325 ± 0.07633 | 0.41100 ± 0.28528 |
| DepMap / RBF Kernel Ridge | 0.06951 ± 0.03002 | 0.20437 ± 0.08233 | 0.42514 ± 0.29455 |

### 14.6 State与迭代模型

| 方法 | 2/2 Seen | 1/2 Seen | 0/2 Seen |
| --- | ---: | ---: | ---: |
| Additive + GEARS | 0.08381 ± 0.02558 | 0.20400 ± 0.07806 | 0.39509 ± 0.22950 |
| MLP 残差 | 0.07280 ± 0.02920 | 0.20336 ± 0.07852 | 0.41170 ± 0.25996 |
| MLP + State（验证 Top20 选配置） | 0.06720 ± 0.02965 | 0.21000 ± 0.07733 | 0.46621 ± 0.31958 |
| Iterative Residual（验证 Top20 选配置） | 0.06940 ± 0.03119 | 0.20763 ± 0.07275 | 0.45539 ± 0.27183 |
| MLP + State（验证全基因选配置） | 0.06807 ± 0.02916 | 0.21350 ± 0.07420 | 0.45043 ± 0.28708 |
| Iterative Residual（验证全基因选配置） | 0.06755 ± 0.02962 | 0.21297 ± 0.07766 | 0.43978 ± 0.28671 |
| MLP + State（固定配置） | 0.06850 ± 0.02901 | 0.21985 ± 0.08229 | 0.48238 ± 0.34265 |
| Iterative Residual（固定配置） | 0.06776 ± 0.02895 | 0.21002 ± 0.07597 | 0.45224 ± 0.30407 |

### 14.7 冻结State经典模型

| 方法 | 2/2 Seen | 1/2 Seen | 0/2 Seen |
| --- | ---: | ---: | ---: |
| Ridge + 冻结 p_AB（不输入 State） | 0.06920 ± 0.02814 | 0.19913 ± 0.07949 | 0.40078 ± 0.25272 |
| Ridge + State | 0.06811 ± 0.02823 | 0.20696 ± 0.08040 | 0.45117 ± 0.31431 |
| RBF + 冻结 p_AB（不输入 State） | 0.06862 ± 0.02910 | 0.20042 ± 0.08166 | 0.40147 ± 0.25658 |
| RBF + State | 0.06388 ± 0.02856 | 0.20370 ± 0.08357 | 0.42761 ± 0.28361 |

### 14.8 State与外部embedding组合

| 方法 | 2/2 Seen | 1/2 Seen | 0/2 Seen |
| --- | ---: | ---: | ---: |
| RBF Kernel Ridge + State / 不加外部特征 | 0.06388 ± 0.02856 | 0.20370 ± 0.08357 | 0.42761 ± 0.28361 |
| MLP + State / 不加外部特征 | 0.07069 ± 0.02535 | 0.20736 ± 0.08008 | 0.43259 ± 0.27159 |
| RBF Kernel Ridge + State / GenePT + DepMap | 0.06708 ± 0.02982 | 0.20829 ± 0.08627 | 0.43623 ± 0.29768 |
| MLP + State / GenePT + DepMap | 0.07213 ± 0.02280 | 0.20153 ± 0.08207 | 0.42265 ± 0.27067 |
| RBF Kernel Ridge + State / GenePT | 0.06604 ± 0.03191 | 0.20711 ± 0.08230 | 0.43168 ± 0.29461 |
| MLP + State / GenePT | 0.06970 ± 0.02521 | 0.20457 ± 0.07752 | 0.41798 ± 0.26771 |
| RBF Kernel Ridge + State / DepMap | 0.06839 ± 0.02930 | 0.21155 ± 0.09054 | 0.44781 ± 0.31254 |
| MLP + State / DepMap | 0.07470 ± 0.02189 | 0.20311 ± 0.08106 | 0.42497 ± 0.27575 |

0/2 Seen中，历史Frozen MLP的平均MSE约0.34666，低于很多后续表达残差方案；但其整体、Additive子集和其他指标并不占优，且0/2 Seen样本数很小。不能将该局部最低值作为所有未见基因场景的稳健结论。

## 15. 尚未完成的分析与结论边界

- 目前主任务是**条件平均表达预测**，并未系统报告单细胞分布质量。
- 尚未完成按Norman原始定义的synergy／suppression交互分类恢复评估；表达MSE降低不能替代该结果。
- 这些后续模型的目标是相对Additive + GEARS的修正。缺少训练真实单扰动时，残差还包含GEARS单基因预测误差；不能把每项修正都当作纯生物学非加性。
- PCA维度搜索、LCD结构搜索与固定配置模型的预算不同；跨阶段最佳均值之差不能单独解释为某一结构组件的因果贡献。
- 本文按已锁定方案汇总测试成绩；不根据这些测试成绩继续为同一测试集挑维度。若继续研究，应预先指定验证选择规则，保持测试隔离。
- 当前没有统计显著性检验或置信区间；样本标准差不是显著性结论。尤其0.18185与0.18230这样的小差异，只能描述为平均值略低。

## 16. 查结果、复核和运行入口

### 16.1 主要代码入口

下表只记录入口，不在本次整理中执行。已有目录的覆盖／恢复规则以各脚本为准；大规模搜索已有完成结果时应使用其 `--resume` 接口。

| 实验 | 运行入口 | 结果所在位置 |
|---|---|---|
| GEARS原始示例 | [model_tutorial.ipynb](GEARS/demo/model_tutorial.ipynb) | [results/norman/](GEARS/results/norman/)；实际15轮参数见各run_info |
| 观测Additive | [additive_baseline.py](GEARS/additive/additive_baseline.py) | [additive结果](GEARS/results/norman/additive_seed1/)及[比较](GEARS/additive/comparison_summary.csv) |
| 均值No-change | [no_change_baseline.py](GEARS/no_chang/no_change_baseline.py) | [no_chang/report_results/](GEARS/no_chang/report_results/) |
| Additive + GEARS | [additive_withgears_baseline.py](GEARS/additive_withgreas_baseline/additive_withgears_baseline.py) | [report_results/](GEARS/additive_withgreas_baseline/report_results/) |
| 全GEARS加性 | [allgears_additive_baseline.py](GEARS/allgears_additive_baseline/allgears_additive_baseline.py) | [report_results/](GEARS/allgears_additive_baseline/report_results/) |
| seed1隐藏残差探索 | [run_experiments.py](GEARS/interim_try/test_trans/run_experiments.py) | [comparison.csv](GEARS/interim_try/test_trans/comparison.csv) |
| 五划分冻结隐藏残差 | [run_all.py](GEARS/interim_try/trans_frozen/run_all.py) | [comparison_summary.csv](GEARS/interim_try/trans_frozen/comparison_summary.csv) |
| 五划分联合训练 | [run_all.py](GEARS/interim_try/trans_frozen/joint/run_all.py) | [comparison_summary.csv](GEARS/interim_try/trans_frozen/joint/comparison_summary.csv) |
| GEARS-only表达残差 | [run_all.py](GEARS/additive_residual/run_all.py) | [report_results/](GEARS/additive_residual/report_results/) |
| K562排除 | [exclude_k562.py](GEARS/eda/process_data/exclude_k562.py) | 原DepMap旁的without_K562文件与processing.json |
| 外部特征预处理 | [preprocess_embeddings.py](GEARS/new_embeddings/process_embeddings/preprocess_embeddings.py) | [process_embeddings/results/](GEARS/new_embeddings/process_embeddings/results/) |
| 固定PCA融合 | [run_all.py](GEARS/new_embeddings/run_all.py) | [experiments/pca_32/](GEARS/new_embeddings/experiments/pca_32/) |
| 独立PCA搜索 | [run_search.py](GEARS/new_embeddings/test_different_PACd/run_search.py) | [grid_search/](GEARS/new_embeddings/test_different_PACd/grid_search/) |
| 无PCA融合 | [run_all.py](GEARS/new_embeddings/no_pca/run_all.py) | [experiment/](GEARS/new_embeddings/no_pca/experiment/) |
| LCD启发State/迭代模型 | [run_all.py](GEARS/LCD_try/run_all.py) | [report_results/](GEARS/LCD_try/report_results/) |
| 冻结State经典模型 | [run_all.py](GEARS/LCD_try/RBF_and_ridge/run_all.py) | [report_results/](GEARS/LCD_try/RBF_and_ridge/report_results/) |
| State + 外部特征 | [run_all.py](GEARS/combine_all/run_all.py) | [pca_g32_d32/](GEARS/combine_all/experiments/pca_g32_d32/) |

这些入口不是彼此完全独立的数据准备流程：后面的实验依赖前面的加性缓存、GEARS token、预处理结果及选中Encoder。应保留checkpoint与manifest引用关系。

### 16.2 文件含义及复用规则

| 文件／目录 | 含义 |
|---|---|
| `comparison_summary.csv` | 各方法、各scope的五划分均值与样本标准差；本文件数值的主要来源 |
| `comparison_each_seed.csv` | 逐划分成绩和条件数；配对比较应从这里按seed对齐 |
| `per_condition_metrics.csv` | 每个组合的成绩，用于重新筛选测试双基因、Seen分组及匹配子集 |
| `selected_configs.csv`／`selection_summary.csv` | 已锁定的验证选择；按seed查看维度、方法和checkpoint |
| `validation_trials.csv` | 全部搜索候选的验证成绩，包含未入选候选；不是全部候选的测试榜单 |
| `training_history.csv`／`train.log` | 逐epoch或经典候选的训练、验证误差与耗时 |
| `condition_means.npz` | 选中模型的条件均值预测；保存字段依阶段不同 |
| `experiment.json`／`search.json`／`manifest.json` | 配置、来源、哈希、选择锁等记录 |
| `protocol_audit.json`／`verification.json` | 当时完成的协议／恢复预测复核，不等于本次重新运行训练或所有审计 |
| `trials/` | 大搜索的候选checkpoint与日志，通常是占空间最多的部分；不等同最终选中模型目录 |

后续融合目录会带入Additive、Mean Residual、旧GEARS-only、fixed32或旧State模型作为参考。同一模型的复用行不能算成新增实验；`historical32__...`、`fixed32__...`、`gears_only__...` 等前缀用于追溯来源。

主要绘图入口为 [report_bar_charts.ipynb](GEARS/make_fig/report_bar_charts.ipynb)；本次只整理根目录 `all_experiment.md`，未改动该notebook及其Markdown。图通常展示归一化Top20 MSE，表中原始MSE与图上数值不同属于正常情况。各新阶段自己的 `report_results/figures/` 也保存了对应柱状图。

### 16.3 已保存的复核记录

| 阶段 | 已保存的检查 |
|---|---|
| GEARS-only表达残差 | 冻结checkpoint哈希、训练/验证/测试隔离、零残差、交换不变性、相同真值与覆盖规则：[protocol_audit](GEARS/additive_residual/report_results/protocol_audit.json) |
| 固定32融合 | 训练范围PCA、基因对齐与缺失、K562排除、锁定后测试：[protocol_audit](GEARS/new_embeddings/experiments/pca_32/report_results/protocol_audit.json) |
| PCA搜索 | 1260候选完成、1200新拟合/60复用、130选择锁定、原来源不变：[protocol_audit](GEARS/new_embeddings/test_different_PACd/grid_search/report_results/protocol_audit.json) |
| 无PCA | 60模型恢复预测、原始维度、训练预处理、交换不变性：[verification](GEARS/new_embeddings/no_pca/experiment/report_results/verification.json) |
| LCD启发模型 | 540候选、30个选择项、冻结GEARS、测试隔离：[protocol_audit](GEARS/LCD_try/report_results/protocol_audit.json) |
| 冻结State经典模型 | 20模型、210内部候选、缩放仅拟合训练、原引用指标一致：[verification](GEARS/LCD_try/RBF_and_ridge/report_results/verification.json) |
| State + 外部特征 | 40模型、35新拟合/5复用、冻结GEARS/Encoder/投影、K562排除、同一划分及恢复预测：[verification](GEARS/combine_all/experiments/pca_g32_d32/report_results/verification.json) |
