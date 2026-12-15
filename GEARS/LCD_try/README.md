# Iterative Latent Interaction Model

在项目根目录执行：

```powershell
.\genomic_proenv\Scripts\python.exe GEARS/LCD_try/test_models.py
.\genomic_proenv\Scripts\python.exe GEARS/LCD_try/test_protocol.py
.\genomic_proenv\Scripts\python.exe -u GEARS/LCD_try/run_all.py
.\genomic_proenv\Scripts\python.exe GEARS/LCD_try/verify_results.py
```

同配置断点继续使用 `run_all.py --resume`。`--device` 可指定 CPU/CUDA；默认使用 CUDA（可用时）。模型、代码、日志、checkpoint、预测、报告、图片及 Matplotlib 缓存全部在本目录。原始数据、GEARS、加性基线、旧结果和 notebook 均只读；运行前后核验输入哈希。

## 基础预测与潜在状态

基础预测继续使用已有 **Additive + GEARS**：训练中有单基因观测时用其均值，否则用 GEARS 单基因预测。直接读取现有缓存，不重新实现加性公式或单基因推理，也不使用 All-GEARS additive。GEARS 参数不进入新模型，不引入 GenePT 或 DepMap。

令 `b_AB` 为缓存加性预测，`c` 为训练 Control 均值：

```text
delta_add = b_AB - c
z0 = Encoder(delta_add)
p_AB = InteractionProjection([eA + eB, eA * eB, abs(eA - eB)])
z(t+1) = z(t) + eta * UpdateMLP([z(t), p_AB])
residual_hat = Decoder(zT - z0)
expression_hat = b_AB + residual_hat
```

Encoder 为 `Linear(5045,d)+GELU`；交互投影为 `Linear(192,d)+GELU`；更新网络为 `Linear(2d,64)+GELU+Linear(64,d)`，所有步共享同一组参数。Decoder 为无偏置 `Linear(d,5045)`，权重零初始化。`zT-z0=0` 时输出始终严格为零。只训练上述新模块。

状态输入除以训练双扰动加性变化的单一 RMS，保留相对基因幅度及零变化原点；GEARS token 按训练 token 均值/标准差处理。两组缩放参数都只拟合训练集，验证/测试仅变换。

这是受 LCD 启发的确定性潜在交互模块。未实现扩散噪声过程、score matching 或因果识别；预测改进不能单独证明因果结构恢复。

## 四种主要比较

| 模型 | 含义 |
|---|---|
| `additive_gears` | 复用已有加性预测，零残差 |
| `residual_mlp` | 复用原有仅输入 GEARS 对称特征的 MLP Residual |
| `mlp_state` | 新增加性状态，单次计算 `eta*f(z0,p)`，无递归更新 |
| `iterative_residual` | 新增加性状态，执行2或3次共享参数非线性更新 |

单步与迭代模型的 Encoder、交互投影、更新 MLP、Decoder 完全相同；相同 latent_dim 下参数量一致。另保存 `mlp_state_fixed` / `iterative_fixed` 配对对照，固定潜在维度32、eta0.5、lambda0.01、lr0.001，比较一步与三步。固定 eta 时，步数也影响累计更新时长，因此该对照评价的是完整迭代方案。

## 训练、调参与防止泄漏

训练目标严格复用 `additive_residual/cache/seed*/train.npz` 中的 `truth_mean - base_prediction`。

```text
loss = mean((predicted_residual - target_residual)^2)
       + lambda_residual * mean(predicted_residual^2)
```

AdamW weight_decay0.01、batch32、初始化seed0、Cosine学习率调度、梯度裁剪1。最多160 epochs，至少20 epochs，patience20。每轮保存训练MSE、幅度正则项、总损失、验证MSE、学习率及耗时。Early Stopping 按**不含正则项的验证全基因残差MSE**，epoch0零修正为候选。

预先固定网格：潜在维度 `[32,64]`、eta `[0.25,0.5,1]`、lambda `[0,0.01,0.1]`、lr `[0.0003,0.001]`。单步36个配置，迭代另含2/3步共72个配置；五个划分合计540个新训练。所有配置记录在 `search_grid.csv` / `experiment.json`。

主结果在各划分自己的验证集上，按验证 Top20 non-dropout DE MSE 选择配置。只读取该划分验证条件的DE索引，不读取测试DE信息。补充 `mlp_state_allgene` / `iterative_allgene` 使用验证全基因MSE选择配置。并列按固定维度、步数、步长、正则及学习率顺序打破平局。两种选择规则分别报告。

训练和选择只访问 train/val；全部候选完成并锁定选择CSV及checkpoint哈希后，才允许读取测试真值。测试表达不参与输入、缩放、损失、early stopping或超参数选择。540个候选只保存验证指标，不按测试误差对候选排名。

沿用原五个划分，训练/验证/测试双扰动数分别为：`39/18/71、37/11/80、32/22/74、40/14/74、32/19/77`。报告全部测试双扰动、Additive可用子集及官方2/2、1/2、0/2 Seen分类。Pearson/R² 均基于相对训练Control的变化，同时保存全基因和Top20 DE版本；MSE也同时保存两种范围。先按条件平均，再按五个划分计算均值及样本标准差。

## 产物

- `trials/<family>/<config>/seed*/`：每个候选的 checkpoint、逐轮日志、训练历史、验证指标和实验说明。
- `validation_trials.csv`：全部候选的验证结果。
- `selected_configs.csv`：每划分主方案、全基因验证选择方案及固定配对对照。
- `results/<model>/seed*/`：锁定方案的测试预测、逐条件指标、Seen分组和选择信息。
- `report_results/`：汇总CSV、中文结果报告、各范围柱状图、协议审计及复核结果。

原 MLP 没有本次540候选的搜索预算，主方法比较同时包含模型与调参流程的变化；配对固定参数对照用于补充判断。未见基因条件的残差还可能包含 GEARS 单基因预测误差的修正，不能将所有残差都解释为生物学协同/抑制。
