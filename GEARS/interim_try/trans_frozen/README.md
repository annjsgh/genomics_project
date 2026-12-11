# 两组残差适配实验

- `residual_sum/`：原求和 + 单层 SAB（Set Transformer）零初始化残差。
- `sum_mlp/`：原求和 + 逐 token MLP、求和池化的零初始化残差，无 attention。
- `backbone.py`、`common.py`：两组共用的冻结 GEARS、数据加载、训练与评价，独立于 `test_trans`。

在项目根目录连续运行 seed1–5，两种方法依次执行：

```powershell
.\genomic_proenv\Scripts\python.exe GEARS/trans/run_all.py
```

单独运行某组某个划分：

```powershell
.\genomic_proenv\Scripts\python.exe GEARS/trans/residual_sum/train.py --seed 1
.\genomic_proenv\Scripts\python.exe GEARS/trans/sum_mlp/train.py --seed 1
```

每组读取对应 `results/norman/gears_seed{seed}` checkpoint 和现有 simulation 划分，不复用 seed1 权重训练其他划分。GEARS 参数及 BatchNorm 冻结；适配器初始化 seed0。训练条件等权均值目标为：全基因 MSE + 训练 DE MSE + 残差 L2。AdamW lr=0.001、weight_decay=0.01、cosine schedule 最多80 epochs，至少15轮后 patience=15；epoch0 也参与验证 DE MSE 最优选择。与原 GEARS 从头训练的单细胞目标不同。

测试采用原 GEARS 保存的控制细胞配对；按原 batch 首位/后续位置比例重建适配器差值，保留此前验证过的比较方式。原数据、GEARS 源码、历史结果均不修改。

每组 `seed1/` 至 `seed5/` 保存 checkpoint、训练历史、日志、逐条件/分组指标及条件预测均值。全部跑完自动生成：

- `comparison_each_seed.csv`：GEARS 和两组方法的各 seed 整体/分组指标。
- `comparison_summary.csv`：五个划分的等权均值和样本标准差。

比较指标：全基因 MSE/Pearson、Top20 DE MSE/Pearson、表达变化 Pearson、Top20 non-dropout DE MSE/表达变化 Pearson；按扰动条件等权。主指标改善率正值表示相对对应 seed 的 GEARS MSE 降低。



 seed        model category  n_conditions      mse  pearson   mse_de  pearson_de  pearson_delta  mse_top20_de_non_dropout  pearson_delta_top20_de_non_dropout  non_dropout_mse_improvement_pct
    1        gears      all           107 0.004589 0.987203 0.175361    0.875097       0.583308                  0.213639    0.757294                         0.000000
    1 residual_sum      all           107 0.005019 0.986129 0.154014    0.879924       0.590739                  0.189243    0.750655                        11.419068
    1      sum_mlp      all           107 0.004972 0.986227 0.153307    0.880260       0.593519                  0.189171    0.750747                        11.452859
    2        gears      all           117 0.004723 0.986613 0.254589    0.891390       0.533685                  0.281570    0.696312                         0.000000
    2 residual_sum      all           117 0.006481 0.982279 0.223254    0.893572       0.537554                  0.246284    0.698403                        12.531722
    2      sum_mlp      all           117 0.006060 0.983368 0.222176    0.896443       0.542499                  0.243956    0.702558                        13.358791
    3        gears      all           109 0.004506 0.987344 0.198091    0.880594       0.546622                  0.224192    0.709076                         0.000000
    3 residual_sum      all           109 0.006167 0.983309 0.174784    0.881504       0.536820                  0.196073    0.704334                        12.542236
    3      sum_mlp      all           109 0.006433 0.982661 0.169572    0.881954       0.546440                  0.189917    0.708000                        15.288110
    4        gears      all           111 0.004185 0.988441 0.147104    0.875252       0.542538                  0.172554    0.726879                         0.000000
    4 residual_sum      all           111 0.004880 0.986619 0.127866    0.877641       0.562320                  0.151604    0.729059                        12.141146
    4      sum_mlp      all           111 0.005502 0.985080 0.129031    0.877623       0.552744                  0.152430    0.716784                        11.662005
    5        gears      all           117 0.005156 0.985114 0.296430    0.861120       0.526831                  0.342636    0.708126                         0.000000
    5 residual_sum      all           117 0.006207 0.982573 0.249992    0.867942       0.540738                  0.290177    0.706981                        15.310469
    5      sum_mlp      all           117 0.006330 0.982289 0.256029    0.869104       0.535884                  0.293420    0.706246                        14.363821