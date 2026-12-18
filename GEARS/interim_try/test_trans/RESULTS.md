# Exploratory Set Transformer results

Use Norman simulation seed1 only. These exploratory results do not establish consistent gains across splits.
Recommend among residual_sum, interaction_only, and output_lowrank only by minimum validation DE MSE, without using test metrics.
Saved GEARS (paired) uses saved test-condition means from the original checkpoint as a matched reference without retraining; metrics are recomputed by the current code.
The three new methods and sum_mlp freeze original GEARS and fit residuals on training condition means using all-gene MSE, training DE MSE, and a residual penalty, unlike the original single-cell target.
The primary metric is equally condition-weighted Top-20 non-dropout DE MSE; lower is better.

Recommend **residual_sum**：validation DE MSE is 0.188967；Test primary metric is 0.189243，improvement relative to the matched baseline is 11.42%。
There is a tradeoff: all-gene test MSE increases from 0.004589 to 0.005019（increase 9.36%），so not all metrics improve.

Including the no-attention ablation, the overall validation-selected best method is **sum_mlp**（Validation DE MSE 0.188180）。

| Method | Validation DE MSE | Test DE MSE | Test non-dropout DE MSE | Test all-gene MSE | Primary-metric improvement |
|---|---:|---:|---:|---:|---:|
| Historical GEARS | — | 0.175361 | 0.213639 | 0.004589 | +0.00% |
| Previous Set Transformer | — | 0.208558 | 0.265341 | 0.004339 | -24.20% |
| Saved GEARS (paired) | 0.223365 | 0.175361 | 0.213639 | 0.004589 | +0.00% |
| interaction_only | 0.198031 | 0.161052 | 0.195408 | 0.004882 | +8.53% |
| output_lowrank | 0.207503 | 0.154958 | 0.189852 | 0.004682 | +11.13% |
| residual_sum | 0.188967 | 0.154014 | 0.189243 | 0.005019 | +11.42% |
| sum_mlp | 0.188180 | 0.153307 | 0.189171 | 0.004972 | +11.45% |

`sum_mlp` is a no-attention ablation with the same frozen backbone and condition-mean target, separating attention from target changes.
No-attention ablation validation DE MSE is 0.188180，Test primary metric is 0.189171。
The no-attention ablation performs at least as well on validation as the recommended Set Transformer, so these results do not establish an additional attention benefit.
Improvements over the original model combine frozen pretrained checkpoints and changed residual targets, and cannot all be attributed to Set Transformer.

Improvement uses **Saved GEARS (paired)** as the reference，computed on shared test conditions; positive values indicate lower MSE.
Summary：`comparison.csv`；Groups：`subgroup_comparison.csv`；Comparison plot：`comparison.png`。
See each experiment directory and log for training settings, method descriptions, and per-epoch results.
