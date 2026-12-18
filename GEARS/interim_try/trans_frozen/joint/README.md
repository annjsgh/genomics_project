# Joint training

This directory is independent of frozen adaptation in the parent directory.

- `baseline/`: original GEARS retrained under the matched protocol.
- `residual_sum/`: summation plus a single-layer SAB residual (4 heads), scaled by 0.1 with a zero-initialized output head.
- `sum_mlp/`: summation plus a summed per-token MLP residual without attention, also scaled by 0.1 with a zero-initialized output head.

All groups start from random weights and jointly optimize GEARS and added modules, including BatchNorm. No pretrained `model.pt` is loaded. Reuse existing graph configurations, cell/Control pairings, and simulation splits. Adapter initialization preserves the backbone's initial weights and training-data order.

Use original `loss_fct` single-cell training (quartic error + direction term), without condition-mean fitting or residual penalties. Settings: hidden_size=64, batch_size=32, Adam lr=0.001, weight_decay=0.0005, StepLR factor 0.5 per epoch, 15 epochs by default, no early stopping, initialization seed0, and split seeds 1–5. Select checkpoints by validation DE MSE, then evaluate tests. Validation order and original GEARS graph computation are matched across groups.

Run from the project root:

```powershell
.\genomic_proenv\Scripts\python.exe GEARS/interim_try/trans_frozen/joint/run_all.py
```

For one method and split:

```powershell
$env:PYTHONHASHSEED = '0'
.\genomic_proenv\Scripts\python.exe GEARS/interim_try/trans_frozen/joint/residual_sum/train.py --seed 1
.\genomic_proenv\Scripts\python.exe GEARS/interim_try/trans_frozen/joint/sum_mlp/train.py --seed 1
.\genomic_proenv\Scripts\python.exe GEARS/interim_try/trans_frozen/joint/baseline/train.py --seed 1
```

`--epochs` and `--device` are configurable; use identical settings across groups. Each `seed{seed}/` stores checkpoints, histories, logs, condition/group metrics, and mean predictions. Completed runs produce `comparison_each_seed.csv` and `comparison_summary.csv`; `compare.py` can also be run after training.

Metrics are equally weighted over conditions. `baseline` is the primary matched control; `historical_gears` is an existing-result reference. Improvements use the newly trained GEARS baseline as denominator. All three groups completed 15 epochs for seeds 1–5; per-split and pooled summaries are in the comparison CSV files.
