# Genomics Project — 项目任务清单

## Phase 1：数据准备与 GEARS 复现

**来源：原 Proposal**

- [ ] 配置运行 GEARS 所需的环境和依赖。
- [ ] 获取 GEARS 提供的 Norman Perturb-seq 处理后数据集。
- [ ] 完成模型运行所需的数据准备和预处理。
- [ ] 复现原始 GEARS 模型，建立主要 baseline。

## Phase 2：数据划分与实验设置

**来源：原 Proposal + 老师直接建议**

- [ ] 设置 held-out perturbation combinations，用于测试模型对未见双基因扰动组合的预测能力。
- [ ] 使用多个 random splits 重复实验（老师建议）。
- [ ] 确保不同模型使用相同的数据划分和评价指标。

## Phase 3：实现 Baseline

**来源：原 Proposal + 老师直接建议**

- [ ] **Original GEARS**：复现原始模型（原 Proposal）。
- [ ] **Additive baseline**：使用训练集中单基因扰动的表达变化之和预测双基因扰动效果（老师建议）：

  $$\Delta\hat{x}_{A+B}=\Delta x_A+\Delta x_B$$

- [ ] **No-change baseline**：预测扰动不会引起基因表达变化，即 $\Delta\hat{x}_{A+B}=0$（老师建议）。
- [ ] 阅读 Ahlmann-Eltze、Huber 和 Anders（2025）的论文，了解 GEARS 与简单线性 baseline 的比较（老师提供的参考论文）。

## Phase 4：Set Transformer 模型修改

**来源：原 Proposal**

- [ ] 理解 GEARS 原有的 perturbation embedding composition。
- [ ] 实现 Set Transformer composition module，替换原来的 summation。
- [ ] 将 Set Transformer 整合到 GEARS 模型中。
- [ ] 训练并评价 **Configuration 1：Set Transformer + Original GEARS embeddings**。

## Phase 5：引入 DepMap 和 GenePT Embeddings

**来源：原 Proposal**

- [ ] 获取预计算的 DepMap gene dependency profiles。
- [ ] 获取基于 NCBI 和 UniProt 描述的 GenePT embeddings。
- [ ] 将外部 embeddings 与 Norman 数据集中的扰动目标基因匹配。
- [ ] 检查 gene coverage。
- [ ] 实现 embedding fusion：concatenation + learned projection。
- [ ] 训练并评价：
  - [ ] **Configuration 2**：Sum + GEARS/DepMap。
  - [ ] **Configuration 4**：Sum + GEARS/GenePT。

## Phase 6：组合 Set Transformer 与外部 Embeddings

**来源：原 Proposal**

- [ ] 将 Set Transformer 与 DepMap embeddings 结合。
- [ ] 将 Set Transformer 与 GenePT embeddings 结合。
- [ ] 训练并评价：
  - [ ] **Configuration 3**：Set Transformer + GEARS/DepMap。
  - [ ] **Configuration 5**：Set Transformer + GEARS/GenePT。

## Phase 7：模型评价与结果比较

**来源：原 Proposal + 老师直接建议**

- [ ] 对六种 GEARS-based configurations 及 Additive、No-change baselines 进行比较。
- [ ] 在多个 random splits 上评价模型表现（老师建议）。
- [ ] 计算表达变化的评价指标（原 Proposal）：
  - [ ] Mean Squared Error（MSE）。
  - [ ] Pearson correlation。
  - [ ] $R^2$。
- [ ] 针对 top differentially expressed genes，额外计算表达变化的 Pearson 和 $R^2$（老师建议）。
- [ ] 评价非加性效应的预测能力（原 Proposal）：
  - [ ] 计算实验观测的 non-additive residual。
  - [ ] 计算模型预测的 non-additive residual。
  - [ ] 比较预测值与观测值。

  $$r_{A+B}=\Delta x_{A+B}-(\Delta x_A+\Delta x_B)$$

- [ ] 比较 Set Transformer、外部 gene embeddings 以及两者结合带来的性能变化。

## Phase 8：报告准备

### Interim Report

**来源：原 Proposal**

- [ ] 复现 Original GEARS。
- [ ] 完成初步 Set Transformer 修改。
- [ ] 获取 DepMap 和 GenePT embeddings。
- [ ] 完成必要的预处理。

### Final Report

**依据原 Proposal 的研究内容及老师建议整理**

- [ ] 整理六种 GEARS-based configurations 与两个简单 baseline 的实验结果。
- [ ] 展示多个 random splits 下的模型表现。
- [ ] 报告整体表达变化预测性能。
- [ ] 报告 top differentially expressed genes 上的 Pearson 和 $R^2$。
- [ ] 分析 non-additive residual 的预测效果。
- [ ] 比较 Set Transformer、DepMap、GenePT 及其组合的效果。
- [ ] 讨论模型能否优于 GEARS、Additive baseline 和 No-change baseline。
