# 不使用 PCA 的融合残差实验

在项目根目录运行：

```powershell
.\genomic_proenv\Scripts\python.exe -u GEARS/new_embeddings/no_pca/run_all.py
# 同一配置断点继续：加 --resume
.\genomic_proenv\Scripts\python.exe GEARS/new_embeddings/no_pca/verify_results.py
```

三种融合 × SAB+PMA、MLP、Ridge、RBF Kernel Ridge × 五个原有划分，共 60 个新实验。

- GenePT 保留原始 **1536 维**，逐基因 L2 归一化。
- DepMap 使用排除 K562 的原文件，保留 **1360 维**细胞系特征；按各划分可用训练基因拟合缺失值填补和标准化。
- 缺失基因保留零向量和可用性标记，不删除测试组合。每个基因输入维度：双路 2962、GenePT 单路 1601、DepMap 单路 1425，均包含冻结 GEARS 的 64 维和可用标记。
- 不使用 PCA。神经分支仍使用已有的可训练 `Linear(input_dim,64)+GELU` 输入投影；因此“不降维”指取消 PCA，网络结构沿用之前的方案。
- 仅训练新增残差模块；直接使用已有 Additive+GEARS 的 train/val/test 缓存，训练损失和模型选择均沿用验证集全基因残差 MSE。训练参数、正则网格、零残差候选与前面的固定维度实验相同。
- 两条基线及既有 GEARS-only 残差结果直接复用。所有 60 个模型完成并锁定后再打开测试真值。

全部代码和新结果在本目录。原始输入、旧结果、原模型及绘图 notebook 均保持不变。Ridge 使用等价紧凑 checkpoint，并核对转换前后预测。

输出 `experiment/`：`features/` 保存无 PCA 特征和预处理器；`results/` 保存 checkpoint、逐轮日志、预测及逐条件指标；`report_results/` 包含五个划分、Additive subset、三种 Seen 分类的 Top20 DE MSE、Pearson、R²，以及固定32维和验证集搜索维度的参照结果。主表仅评价测试双扰动，Pearson/R² 基于相对训练 Control 的变化。
