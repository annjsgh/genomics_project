# Frozen residual adaptation

- `residual_sum/`: original summation plus a zero-initialized single-layer SAB residual.
- `sum_mlp/`: original summation plus a zero-initialized, sum-pooled per-token MLP residual without attention.
- `backbone.py` and `common.py`: shared frozen GEARS, data loading, training, and evaluation, independent of `test_trans`.

Run both methods sequentially for seeds 1–5 from the project root:

```powershell
.\genomic_proenv\Scripts\python.exe GEARS/interim_try/trans_frozen/run_all.py
.\genomic_proenv\Scripts\python.exe GEARS/interim_try/trans_frozen/residual_sum/train.py --seed 1
.\genomic_proenv\Scripts\python.exe GEARS/interim_try/trans_frozen/sum_mlp/train.py --seed 1
```

Each split reads its corresponding `results/norman/gears_seed{seed}` checkpoint and simulation split; seed1 weights are not reused for other splits. Freeze GEARS and BatchNorm; initialize adapters with seed0. Fit equally weighted training condition means using all-gene MSE + training DE MSE + residual L2. Use AdamW lr=0.001, weight_decay=0.01, cosine scheduling, at most 80 epochs, and patience=15 after at least 15 epochs. Select by validation DE MSE, including epoch0. This differs from original GEARS single-cell training.

Preserve saved GEARS Control-cell pairings and reconstruct adapter differences using original batch-position proportions. Original data and historical results remain unchanged.

Each method's `seed1/` to `seed5/` folders contain checkpoints, training histories, logs, condition/group metrics, and mean predictions. Completed runs generate `comparison_each_seed.csv` and `comparison_summary.csv`, with equal split weights and sample SD.

Metrics include all-gene MSE/Pearson, Top20 DE MSE/Pearson, expression-change Pearson, and Top20 non-dropout DE MSE/change Pearson. Conditions are equally weighted. Positive primary-metric improvement means lower MSE than the corresponding GEARS seed.

```text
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
```
