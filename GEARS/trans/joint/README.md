# 联合训练版本

本目录与上一级冻结适配器版本独立，所有新结果写在本目录中。

- `baseline/`：原 GEARS，按相同流程重新训练。
- `residual_sum/`：求和 + 单层 SAB（4 heads）残差，缩放0.1，输出头零初始化。
- `sum_mlp/`：求和 + 逐 token MLP 求和残差，无 attention；缩放0.1，输出头零初始化。

三组均从随机权重开始，GEARS 主体与新增模块全部参与优化，BatchNorm 正常更新。不加载已有 `model.pt`。复用已有各 seed 的图配置、细胞/对照配对及 simulation 划分；新增模块初始化不改变 GEARS 主体的初始权重或训练数据顺序。

统一设置：单细胞训练，直接调用原 `loss_fct`（四次误差 + 方向项），无条件均值拟合、无残差惩罚。hidden_size=64、batch_size=32、Adam lr=0.001、weight_decay=0.0005、StepLR 每轮乘0.5，默认15轮，无早停。初始化 seed0，划分 seed1–5。每轮仅按验证 DE MSE 选择 checkpoint，训练完成后评价测试集。三组验证顺序固定一致；原始 GEARS 的图计算方式保持一致，不作结构修复。

项目根目录运行三组 × seed1–5（依次执行，耗时明显长于冻结版本）：

```powershell
.\genomic_proenv\Scripts\python.exe GEARS/trans/joint/run_all.py
```

单独运行某组某个划分：

```powershell
$env:PYTHONHASHSEED = '0'
.\genomic_proenv\Scripts\python.exe GEARS/trans/joint/residual_sum/train.py --seed 1
.\genomic_proenv\Scripts\python.exe GEARS/trans/joint/sum_mlp/train.py --seed 1
.\genomic_proenv\Scripts\python.exe GEARS/trans/joint/baseline/train.py --seed 1
```

可用 `--epochs` 和 `--device` 指定轮数、设备；三组正式比较必须使用相同设置。

每组的 `seed{seed}/` 保存 checkpoint、训练历史、日志、逐条件/分组指标及预测均值。完整运行后自动生成 `comparison_each_seed.csv` 和 `comparison_summary.csv`（五个划分的均值、样本标准差）；也可全部完成后单独运行 `compare.py`。

比较包含全基因 MSE/Pearson、DE MSE/Pearson、表达变化相关性、non-dropout DE 指标，按条件等权。`baseline` 是当前统一流程的主要对照，`historical_gears` 是现有结果的参考；改善率以当前重新训练的 GEARS 为分母。

三组 seed1–5 的完整15轮训练均已完成。逐划分及五划分汇总见本目录的 `comparison_each_seed.csv`、`comparison_summary.csv`；补算的表达变化 $R^2$ 与中文分析见项目根目录的 `preliminary_results_zh.md`。
