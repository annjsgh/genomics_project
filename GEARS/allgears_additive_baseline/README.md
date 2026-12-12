# All-GEARS additive

运行：

```powershell
.\genomic_proenv\Scripts\python.exe GEARS/allgears_additive_baseline/allgears_additive_baseline.py
```

无论基因是否在训练集中有单扰动数据，都用该 split 的 GEARS 预测。双扰动为 `GEARS_single(A) + GEARS_single(B) - mean(training Control)`；单扰动直接用 `GEARS_single(A)`。不读取或使用真实单扰动均值。

与现有基线相同：Norman simulation seed 1–5、对应 checkpoint、训练 Control 均值、原测试条件/真值、DE 列表、变化 Pearson/R²、条件与 split 等权、样本标准差，以及新版 No-change 归一化分母。复用混合基线的推理工具以保持原 GEARS batch 位置权重；不修改或重新训练 GEARS。

模型名为 `allgears_additive`。本次只增加 `full_test` 比较，包含全部测试条件（单扰动和双扰动），不增加 Additive subset 比较。

- `results/allgears_additive_seed*/`：预测、单基因缓存、指标、数据来源及运行设置。
- `report_results/`：以 `additive_withgreas_baseline/report_results/` 为来源保留全部已有结果，再追加本基线。
- 绘图目录：`BASE / "allgears_additive_baseline/report_results"`。
- 图中 `All-GEARS additive` 表示全部单扰动都由 GEARS 预测；`Additive + GEARS` 仍表示训练均值优先、缺失时才回退的混合基线。
