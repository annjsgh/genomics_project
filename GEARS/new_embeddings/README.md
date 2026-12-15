# GEARS + GenePT / DepMap 融合残差预测

在项目根目录运行全部 60 个实验并汇总：

```powershell
.\genomic_proenv\Scripts\python.exe GEARS/new_embeddings/test_protocol.py
.\genomic_proenv\Scripts\python.exe GEARS/new_embeddings/run_all.py
```

默认使用 `process_embeddings/results/pca_32/` 中已经按各划分训练基因拟合的 PCA 结果。所有新增代码、日志、checkpoint、预测与汇总保存在本目录；原有缓存、权重和实验结果只读。

## 融合与方法

| 配置 | 每个基因的输入 |
|---|---|
| `gears_genept_depmap` | GEARS 64 + GenePT 32 + 可用标记 1 + DepMap 32 + 可用标记 1 = 130 维 |
| `gears_genept` | GEARS 64 + GenePT 32 + 可用标记 1 = 97 维 |
| `gears_depmap` | GEARS 64 + DepMap 32 + 可用标记 1 = 97 维 |

每个组合为两个基因 token。GEARS 使用原始模型求和前的冻结 perturbation embedding；GenePT 和 DepMap 按基因名连接到正确 token。缺失外部特征保留零向量及可用标记，不删除组合；DepMap 只使用排除 K562 后的数据。

- **SAB + PMA**：训练 token 标准化后，共享 `Linear(input_dim,64) + GELU` 投影，再复用现有 1 个 SAB + 1 个 PMA（4 heads）和 5045 维输出头。
- **MLP**：相同的 64 维共享投影，再构建 `[a+b, abs(a-b), a*b]`，复用两层 64 维 MLP 和输出头。投影层属于新增可训练模块。
- **Ridge**：对完整拼接 token 构建同样的对称组合特征，使用训练组合拟合 StandardScaler；复用现有 alpha 网格 `.001, .01, .1, 1, 10, 100, 1000`。
- **RBF Kernel Ridge**：相同组合特征和标准化，复用现有 4 个 alpha × 3 个 gamma 网格；gamma 为 `.1/d, 1/d, 10/d`，d 为组合特征维度。

所有方法交换 A/B 后预测不变。神经网络输出头零初始化；所有方法允许验证集选择零修正。

训练目标直接使用 `additive_residual/cache/seed*/train.npz` 和 `val.npz` 中已有的 `residual`，基础预测为已有 **Additive + GEARS**。最终预测为基础预测加预测残差。仅更新残差模块；不重新计算加性预测、不重新训练 GEARS。损失和模型选择均为全基因残差 MSE，测试 DE 指标不参与选择。

训练设置沿用现有残差实验：五个划分、初始化 seed 0、最大 80 epochs、patience 15、至少 15 epochs、AdamW lr 0.001 / weight decay 0.01、cosine scheduler、batch 32。每轮输出实时耗时，保存训练/验证损失及模型选择记录。

## 基线与评价

**Additive + GEARS、Mean Residual** 直接复用原有结果，不重新训练；另附四种原有 GEARS-only 残差方法作为参考，便于判断融合贡献。GEARS-only 方法没有本次新增的输入投影层，因此该比较同时包含外部输入和输入适配结构的变化。

主报告仅比较测试双扰动：全部测试组合、原 Additive 可用子集、2/2 Seen、1/2 Seen、0/2 Seen。保持相同条件范围及训练 Control 均值，分别输出全基因和 Top20 non-dropout DE 的 MSE、Pearson、R²。Pearson/R² 均基于相对 Control 的表达变化；MSE 表格为原始值。另保留按旧 No-change MSE 归一化的 `normalized_mse` 以兼容既有绘图。

全部指定组合、方法与划分的模型锁定后才打开测试真值和 DE 元数据。运行前后对原始输入、PCA 结果、GEARS checkpoint、原有基线及参考结果进行哈希校验。`test_protocol.py` 检查训练加载隔离、基因对齐、缺失标记、交换不变性、零初始化、测试解锁屏障及原 Mean Residual 定义。

## 参数与产物

```powershell
# 需要先用 process_embeddings/preprocess_embeddings.py 生成对应维度。
.\genomic_proenv\Scripts\python.exe GEARS/new_embeddings/run_all.py --n-components 16

# 小规模实验，独立保存；完成的同配置实验可加 --resume 继续。
.\genomic_proenv\Scripts\python.exe GEARS/new_embeddings/run_all.py --seeds 1 --methods ridge kernel_ridge --run-name ridge_seed1
```

可指定 `--fusions`、`--methods`、`--device`、`--epochs`、`--patience`、`--batch-size`、`--lr`、`--train-seed`。默认输出 `experiments/pca_32/`；同一目录禁止无条件覆盖。维度及其他超参数只使用验证集选择。

输出包括：

- `experiment.json`：运行配置及只读输入哈希。
- `results/<fusion>/<method>/seed*/`：checkpoint、`run_info.json`、`LOG.md`、`train.log`、`training_history.csv`、预测 NPZ、逐条件和 Seen 分组指标。
- `report_results/`：逐条件、逐划分与均值/样本标准差汇总，方法目录、划分条件数、验证选择记录、协议审计、中文结果报告。

本次不修改原绘图 notebook；CSV 保留原有指标名，后续可直接用于作图。
