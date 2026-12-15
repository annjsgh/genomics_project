# 独立搜索 GenePT / DepMap PCA 维度

代码与全部新增结果位于本目录。运行（项目根目录）：

```powershell
.\genomic_proenv\Scripts\python.exe GEARS/new_embeddings/test_different_PACd/test_protocol.py
.\genomic_proenv\Scripts\python.exe -u GEARS/new_embeddings/test_different_PACd/run_search.py
.\genomic_proenv\Scripts\python.exe GEARS/new_embeddings/test_different_PACd/verify_results.py
```

默认 GenePT 维度为 `4, 8, 16, 24, 32, 48, 64`，DepMap 为 `4, 8, 16, 24, 32, 48, 63`。测试 49 个双路维度组合及各 7 个单路配置，沿用三种融合、四种方法、五个划分，共 1260 个候选试验。相同训练配置的已有固定 32 维模型直接复用，其余候选重新拟合残差模块。Additive + GEARS、Mean Residual 不重新训练。

DepMap 在 seed2 只有 64 个可用训练基因，因此中心化 PCA 的有效维度最多为 63；64/64 无法在五个划分中保持有效，实际试验使用 64/63。超过任一划分有效上限的维度会直接报错，不用测试基因拟合或补零凑维度。

## 保持不变的设置

使用已有 Additive + GEARS 预测与 train/val 残差缓存；冻结 GEARS 原始参数，使用其求和前 64 维 token。GenePT 先 L2 归一化；DepMap 只读取排除 K562 后的数据，按训练基因做缺失填补、标准化；PCA 均仅在各划分可用训练基因上拟合。

PCA 使用 full SVD，各路每划分拟合最大维度后，取前 d 个主成分。已检查其前 32 维与既有 32 维结果一致。两路可以独立取不同 d，缺失基因保留零向量及可用标记。实际 token 维度为 `64 + GenePT维度 + DepMap维度 + 使用路数`。

复用现有 SAB+PMA、MLP、Ridge、RBF Kernel Ridge 实现和训练设置；神经分支共享 64 维输入投影。训练损失、神经网络早停和 Ridge/RBF 候选选择继续使用验证全基因残差 MSE，零残差仍可被选中。epochs80、patience15、AdamW lr0.001/weight_decay0.01、batch32、初始化seed0；不改变损失或学习率来追逐测试表现。

## 验证选择与最终评价

预先定义两种 PCA 选择规则，分别输出结果：

1. `all_gene`：在每个划分、每个融合/方法内部，按验证全基因残差 MSE 选择维度。
2. `top20_de`：相同范围内，按验证 Top20 non-dropout DE 残差 MSE 选择维度；只读取验证条件对应的 DE 索引，不用测试 DE 信息。残差 MSE 等于加回基础预测后的表达 MSE。

每种规则另给出一个 `validation_best`：在所有维度、融合、方法及两条基线中按该划分验证误差选择。它是部署式选择结果，不是用测试集挑选的最优模型。并列优先较低的外部维度，再按固定顺序打破平局。每个划分只用自己的验证集选择，不用其他划分的验证标签替本划分挑维度。

全部候选训练和维度选择锁定、保存 SHA256 后，才读取测试真值。只对锁定的模型做最终测试，不导出按测试误差排名的全维度候选表。报告全部测试双扰动、Additive subset、2/2 Seen、1/2 Seen、0/2 Seen 的全基因/Top20 DE MSE、变化 Pearson/R²；均值与样本标准差基于五个划分。参考包括两条基线、原 GEARS-only 方法及固定 32 维融合结果。

## 参数与目录

```powershell
# 自定义非对称网格，独立保存。
.\genomic_proenv\Scripts\python.exe GEARS/new_embeddings/test_different_PACd/run_search.py --genept-dims 8 16 32 64 --depmap-dims 8 16 32 63 --run-name custom_grid

# 继续同一配置；不会覆盖原有实验目录中的数据。
.\genomic_proenv\Scripts\python.exe GEARS/new_embeddings/test_different_PACd/run_search.py --resume
```

默认结果目录 `grid_search/`：

- `search.json`：预先固定的网格、训练配置、输入哈希及选择锁。
- `dimension_grid.csv`：每个配置的两路维度、拼接外部维度及实际 token 维度。
- `features/`：最大维度 PCA 特征、预处理器、各划分有效维度上限及缺失基因记录。
- `trials/`：每个候选的 checkpoint、逐轮耗时/损失、训练日志、验证误差；不含测试指标。
- `validation_trials.csv`：全部候选验证结果和训练选择记录。
- `baseline_validation.csv`：两条既有基线的验证误差，无重新拟合。
- `selected_configs.csv`：各划分按两种规则锁定的维度/方法。
- `selected_results/`：锁定模型的最终预测和逐条件指标。
- `report_results/`：统一对照表、Seen 分组、固定 32 维对照、验证搜索面、中文报告和协议审计。

Ridge checkpoint 支持等价的紧凑表示 `X_centered.T @ dual`，预测接口不变。转换时逐个核验训练/验证预测与原模型一致，避免保存大量高维稠密系数；手动批次的空间及误差记录见 `ridge_storage_conversion.csv`。`compact_ridge.py` 必须保留在本目录，供 pickle 自动加载。

`validation_landscape.csv` 的跨划分平均仅描述验证搜索面，不参与各划分独立的维度选择。原始数据、既有预处理结果、GEARS checkpoint、基线结果和 notebook 均不修改。
