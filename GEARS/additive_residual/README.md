# Additive + GEARS 的非加性残差预测

## 一键运行

在项目根目录，使用现有环境：

```powershell
.\genomic_proenv\Scripts\python.exe GEARS/additive_residual/run_all.py
```

执行顺序为：补齐缓存并提取冻结 embedding → 所有划分/方法拟合 → 锁定验证选择 → 最终测试 → 全部历史方法与新方法统一比较。原有代码、checkpoint、基线结果和绘图文件均不修改。所有新增代码与产物位于本目录。

分阶段运行：

```powershell
.\genomic_proenv\Scripts\python.exe GEARS/additive_residual/prepare.py
.\genomic_proenv\Scripts\python.exe GEARS/additive_residual/train.py
.\genomic_proenv\Scripts\python.exe GEARS/additive_residual/test_protocol.py
.\genomic_proenv\Scripts\python.exe GEARS/additive_residual/evaluate.py
.\genomic_proenv\Scripts\python.exe GEARS/additive_residual/report.py
```

训练可指定 `--seeds 1`、`--methods mlp ridge`、`--device cpu`、`--epochs 80`、`--patience 15`、`--batch-size 32`、`--lr 0.001`、`--train-seed 0`。默认使用五个划分与六种方法。`evaluate.py` 支持相同的 `--seeds`、`--methods`、`--device`；每个指定组合必须先完成拟合，才允许打开测试标签。正式汇总 `report.py` 要求默认六种方法在五个划分上均完成。

## 基础预测与训练目标

本次基础模型是 **Additive + GEARS 混合基线**，不是 All-GEARS additive：训练中有单扰动时用训练表达均值，缺失时才回退到 GEARS 单基因预测。

对组合 A+B，已有基础预测记为 `b_AB`，训练目标为：

```text
r_AB = mean_expression_AB - cached_b_AB
predicted_expression_AB = cached_b_AB + residual_branch(e_A, e_B)
```

残差模型输出 5,045 维表达修正，损失仅为全基因残差 MSE；不使用 DE 加权损失。Ridge/Kernel Ridge 的正则化通过验证集选择，神经网络使用 AdamW 权重衰减。

现有混合基线只保存了测试预测，因此：

- 测试基础预测直接读取 `additive_withgreas_baseline/results/additive_gears_seed*/condition_means.npz`，逐元素检查一致。
- 训练和验证缓存调用已有 `training_singles()`、`expression_mean()`、`predict_singles()` 和 `additive_prediction()`，不另写加性预测公式。
- 单扰动输入只来自最终训练集；验证单扰动真实表达不用于基础预测。验证双扰动真实均值只用于验证残差目标。
- 原 GEARS 的 batch 首位/后续位置机制保持不变，缓存扩展采用现有实际 batch size 与确定性的条件顺序权重。测试仍使用原先保存的预测。

## GEARS embedding 与冻结

提取位置为原模型 `pert_emb → GO sim_layers` 的输出，位于多扰动求和与 `pert_fuse` 之前。每个组合输入形状为 `[2, 64]`，不是表达基因 embedding，也不是求和后的隐藏向量。

使用对应 split 的原始 GEARS checkpoint，所有 GEARS 参数 `requires_grad=False`，只缓存 token。特征提取与未修改 GEARS forward 的 hook 对照，并检查原 checkpoint SHA256 未改变。`Embedding(max_norm)` 在副本上计算，避免特征提取修改冻结权重。残差训练不加载 GEARS 参数，优化器中只有新增分支。

本次不使用 GenePT 或 DepMap。

## 六种方法

| 方法 | 结构/拟合 | 验证选择 |
|---|---|---|
| Set Transformer | 1 个 SAB + 1 个 PMA，64 维、4 heads、1 个 pooling seed，线性输出表达残差 | 最小验证残差 MSE 的 epoch |
| MLP | 对称特征 `e_A+e_B, abs(e_A-e_B), e_A*e_B`，两层 64 维隐藏层 | 同上 |
| Ridge | 相同对称特征，训练集 StandardScaler，多输出 Ridge | alpha ∈ 0.001–1000 的七个预设值 |
| Bilinear | 16 维低秩对称双线性项，再投影到表达维度 | 最小验证残差 MSE 的 epoch |
| RBF Kernel Ridge | 对称特征、训练集 StandardScaler、RBF kernel | 4 个 alpha × 3 个 gamma 的预设网格 |
| Mean residual | 训练组合残差的逐基因均值，不用 attention | 与零残差比较，作为简单校正对照 |

所有方法都对交换 A/B 保持不变。神经分支输出头零初始化，epoch 0 等于纯混合基线；所有方法都允许验证集选择零残差。默认初始化 seed0，最大 80 epochs、至少 15 epochs、patience15、AdamW lr0.001/weight_decay0.01、cosine schedule、batch32。各 epoch 实时打印耗时，并保存训练与验证残差 MSE。

输入标准化只拟合训练 token/特征。所有模型、epoch、alpha/gamma 都只看验证残差 MSE；测试 Top20 DE MSE 不参与任何选择。

## 防止测试泄漏

- `cache/seed*/train.npz`、`val.npz` 含对应分区的真实均值、基础预测和残差。
- `cache/seed*/test.npz` **不含** `truth_mean` 或 `residual`，只有预测、基因身份及 token。
- `train.py` 的缓存加载 API 只暴露 train/val；不会调用测试加载函数或读取测试 DE 信息。
- `evaluate.py` 在确认所有请求的方法、划分和 checkpoint 都已锁定后，才打开测试真值。
- checkpoint、基础预测及训练缓存均有哈希校验；split 校验同时检查条件和 A+B/B+A 是否跨集合重叠。
- 九项协议测试覆盖上述隔离、训练标准化、交换不变性、零残差回退和冻结文件检查。

## 评价与历史方法比较

主报告只评价双扰动，按原官方 `combo_seen2/1/0` 报告 **2/2 Seen、1/2 Seen、0/2 Seen**；另外报告全部测试双扰动和原 Additive 可用子集。官方 Seen 类别不等于最终训练单扰动是否存在。

每个范围报告：

- 全基因 MSE、Top20 non-dropout DE MSE；
- 全基因变化 Pearson/R²、Top20 DE 变化 Pearson/R²；
- 完整划分数、各划分可用/期望条件数及样本标准差。

Pearson/R² 均基于相对训练 Control 的变化，R² 不是 Pearson 的平方；未定义 Pearson 沿用记 0 的现有约定。条件、划分等权。评价阶段统一使用混合基线缓存中的真实表达与 Control 参考计算所有方法，避免真值均值的浮点求和差异；旧结果文件不改动。

比较包含 Original GEARS、均值 No-change、原始 Additive、混合 Additive + GEARS、All-GEARS additive、既有冻结/联合隐藏残差、求和替换、interaction-only、output-lowrank 以及六种新残差分支。重复的早期方法列为别名，归档的错误 batch 近似只登记、不参与有效比较。单划分探索明确注明为 seed1，缺失输入会列出原因，不冒充五划分实验。

**原始 Additive 没有覆盖完整测试组合或完整 Seen 类别时，整体指标标为空缺。** 只能在严格匹配的 Additive subset 上比较，不能把部分可用条件当作整类结果。

对于缺失训练单扰动的组合，残差还包含 GEARS 单基因预测误差，因此不能把所有修正都解释为生物学非加性。这次不计算 Norman synergy/suppression 分类。

## 文件

```text
common.py / prepare.py       数据隔离、原 API 缓存扩展与冻结 token
models.py / train.py         新增分支、验证选择、日志和 checkpoint
evaluate.py                 锁定模型后的最终评价
report.py / plot.py          历史与新方法统一表格、柱状图及中文报告
run_all.py                   依次运行整个流程
test_protocol.py            科学计算和隔离检查
cache/seed*/                数据、特征及 manifest
results/<method>/seed*/      checkpoint、training_history.csv、train.log、LOG.md、预测和指标
report_results/              全部方法逐条件、逐划分、分组汇总及图表
results_summary_zh.md        中文实验结果，含全部有效方法
```

同一 `results/<method>/seed*/` 重跑会更新该实验产物；拟合后需重新运行最终评价和汇总。默认全流程不对测试性能进行自动调参或筛选。
