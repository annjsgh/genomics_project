# Iterative latent-interaction residual experiments

## Results overview

Neither new architecture improves overall Top20 DE MSE over the additive base or the existing MLP residual. Top20 DE MSE on all test doubles: Additive + GEARS 0.190718，existing MLP residual 0.188715，MLP + additive state 0.194745，Iterative residual 0.193265。
All-gene MSE values are respectively 0.003909、0.003683、0.003766、0.003751；The new architectures improve on the additive base but not the existing MLP.

Gains mainly occur for seen genes or pairs with both singles observed. On 2/2 Seen, Top20 DE MSE for the base, existing MLP, state MLP, and iterative model are respectively 0.083813、0.072799、0.067199、0.069401。On the Additive-eligible subset, corresponding scores are 0.050596、0.037872、0.031008、0.032544。
Performance declines for unseen genes: on 1/2 Seen, the iterative model scores 0.207626，the base scores 0.204004；on 0/2 Seen the scores are 0.455390 vs 0.395087。These results show different behavior for seen and unseen genes; subset gains do not translate into overall improvement.

Overall Top20 DE MSE is slightly lower for the iterative model than the noniterative state MLP（0.193265 vs 0.194745）。Under prespecified fixed configurations, iterative and noniterative scores are 0.194115 and 0.202801。At fixed eta, changing one update to three also changes effective update duration. This control therefore does not isolate the benefit of iteration itself. These are descriptive test comparisons of locked configurations, not statistical significance or causal claims.

## Experiment and evaluation settings

The base is existing Additive + GEARS with frozen GEARS parameters and no GenePT or DepMap.
Reuse existing Additive + GEARS and Existing MLP residual results.
Candidate checkpoints use validation all-gene residual MSE for early stopping. Select main configurations within each split by validation Top20 DE MSE.
The `val all-gene` rows select from the same pool by validation all-gene MSE; `fixed` rows are prespecified paired ablations.
Models and hyperparameters use only the split's training/validation data. Test results are for final evaluation only.
This is an LCD-inspired deterministic iterative latent-interaction network, without diffusion noise, denoising training, or causal-identification guarantees.
Table values summarize 5 splits, reported as mean ± sample SD after equal averaging over conditions within each split.
Pearson and R² use changes from training Control means. Both DE and all-gene versions are retained in CSV files.
Normalized Top20 MSE is model MSE / No-change MSE for the same split and double-perturbation scope, with No-change using training Control mean expression.

## All test doubles

| Method | Top20 DE MSE | All-gene MSE | Top20 DE Pearson | Top20 DE R² |
|---|---:|---:|---:|---:|
| Additive + GEARS | 0.19072 ± 0.06456 | 0.00391 ± 0.00071 | 0.85441 ± 0.01666 | 0.59337 ± 0.09378 |
| Existing MLP residual | 0.18871 ± 0.06781 | 0.00368 ± 0.00055 | 0.85702 ± 0.01740 | 0.60779 ± 0.08993 |
| MLP + additive state (val Top20) | 0.19474 ± 0.06740 | 0.00377 ± 0.00065 | 0.84967 ± 0.02438 | 0.60727 ± 0.08497 |
| Iterative residual (val Top20) | 0.19326 ± 0.06122 | 0.00375 ± 0.00060 | 0.85026 ± 0.01649 | 0.60674 ± 0.07809 |
| MLP + additive state (val all-gene) | 0.19655 ± 0.06581 | 0.00372 ± 0.00057 | 0.85024 ± 0.01876 | 0.60465 ± 0.08380 |
| Iterative residual (val all-gene) | 0.19547 ± 0.06848 | 0.00372 ± 0.00067 | 0.85017 ± 0.02142 | 0.60687 ± 0.08808 |
| MLP + additive state (fixed) | 0.20280 ± 0.07343 | 0.00381 ± 0.00069 | 0.84249 ± 0.02637 | 0.59355 ± 0.08930 |
| Iterative residual (fixed) | 0.19412 ± 0.06658 | 0.00373 ± 0.00061 | 0.85038 ± 0.02358 | 0.60819 ± 0.08725 |

## Additive-eligible test doubles

| Method | Top20 DE MSE | All-gene MSE | Top20 DE Pearson | Top20 DE R² |
|---|---:|---:|---:|---:|
| Additive + GEARS | 0.05060 ± 0.01091 | 0.00173 ± 0.00053 | 0.97729 ± 0.00663 | 0.89679 ± 0.01393 |
| Existing MLP residual | 0.03787 ± 0.01325 | 0.00152 ± 0.00058 | 0.97915 ± 0.00647 | 0.92745 ± 0.01449 |
| MLP + additive state (val Top20) | 0.03101 ± 0.01212 | 0.00137 ± 0.00050 | 0.98093 ± 0.00492 | 0.94229 ± 0.00752 |
| Iterative residual (val Top20) | 0.03254 ± 0.01458 | 0.00146 ± 0.00062 | 0.98001 ± 0.00404 | 0.94015 ± 0.01135 |
| MLP + additive state (val all-gene) | 0.03180 ± 0.01229 | 0.00136 ± 0.00050 | 0.98027 ± 0.00448 | 0.94031 ± 0.00560 |
| Iterative residual (val all-gene) | 0.03118 ± 0.01003 | 0.00138 ± 0.00047 | 0.98147 ± 0.00356 | 0.94198 ± 0.00656 |
| MLP + additive state (fixed) | 0.03287 ± 0.01518 | 0.00143 ± 0.00064 | 0.98140 ± 0.00425 | 0.93712 ± 0.01551 |
| Iterative residual (fixed) | 0.03169 ± 0.01182 | 0.00140 ± 0.00052 | 0.98173 ± 0.00401 | 0.94110 ± 0.00745 |

## 2/2 Seen

| Method | Top20 DE MSE | All-gene MSE | Top20 DE Pearson | Top20 DE R² |
|---|---:|---:|---:|---:|
| Additive + GEARS | 0.08381 ± 0.02558 | 0.00234 ± 0.00071 | 0.94561 ± 0.03006 | 0.78447 ± 0.12319 |
| Existing MLP residual | 0.07280 ± 0.02920 | 0.00209 ± 0.00081 | 0.94899 ± 0.03321 | 0.81941 ± 0.12209 |
| MLP + additive state (val Top20) | 0.06720 ± 0.02965 | 0.00203 ± 0.00076 | 0.94889 ± 0.02943 | 0.83323 ± 0.11201 |
| Iterative residual (val Top20) | 0.06940 ± 0.03119 | 0.00206 ± 0.00082 | 0.94711 ± 0.02982 | 0.82956 ± 0.11468 |
| MLP + additive state (val all-gene) | 0.06807 ± 0.02916 | 0.00200 ± 0.00076 | 0.94878 ± 0.02910 | 0.83096 ± 0.11206 |
| Iterative residual (val all-gene) | 0.06755 ± 0.02962 | 0.00198 ± 0.00074 | 0.94983 ± 0.03054 | 0.83303 ± 0.11549 |
| MLP + additive state (fixed) | 0.06850 ± 0.02901 | 0.00205 ± 0.00082 | 0.94839 ± 0.02951 | 0.82837 ± 0.11344 |
| Iterative residual (fixed) | 0.06776 ± 0.02895 | 0.00202 ± 0.00075 | 0.94964 ± 0.03053 | 0.83230 ± 0.11407 |

## 1/2 Seen

| Method | Top20 DE MSE | All-gene MSE | Top20 DE Pearson | Top20 DE R² |
|---|---:|---:|---:|---:|
| Additive + GEARS | 0.20400 ± 0.07806 | 0.00418 ± 0.00089 | 0.83325 ± 0.02891 | 0.56208 ± 0.12563 |
| Existing MLP residual | 0.20336 ± 0.07852 | 0.00393 ± 0.00063 | 0.83621 ± 0.02861 | 0.57297 ± 0.12338 |
| MLP + additive state (val Top20) | 0.21000 ± 0.07733 | 0.00403 ± 0.00076 | 0.83139 ± 0.03096 | 0.57246 ± 0.11810 |
| Iterative residual (val Top20) | 0.20763 ± 0.07275 | 0.00400 ± 0.00074 | 0.83086 ± 0.02617 | 0.57310 ± 0.11100 |
| MLP + additive state (val all-gene) | 0.21350 ± 0.07420 | 0.00400 ± 0.00070 | 0.83000 ± 0.02512 | 0.56871 ± 0.11436 |
| Iterative residual (val all-gene) | 0.21297 ± 0.07766 | 0.00399 ± 0.00077 | 0.82895 ± 0.02746 | 0.56974 ± 0.11819 |
| MLP + additive state (fixed) | 0.21985 ± 0.08229 | 0.00409 ± 0.00080 | 0.82404 ± 0.03151 | 0.55752 ± 0.12206 |
| Iterative residual (fixed) | 0.21002 ± 0.07597 | 0.00401 ± 0.00073 | 0.83066 ± 0.03070 | 0.57271 ± 0.11823 |

## 0/2 Seen

| Method | Top20 DE MSE | All-gene MSE | Top20 DE Pearson | Top20 DE R² |
|---|---:|---:|---:|---:|
| Additive + GEARS | 0.39509 ± 0.22950 | 0.00662 ± 0.00335 | 0.78861 ± 0.12775 | 0.36019 ± 0.27858 |
| Existing MLP residual | 0.41170 ± 0.25996 | 0.00658 ± 0.00352 | 0.77306 ± 0.11850 | 0.34328 ± 0.28496 |
| MLP + additive state (val Top20) | 0.46621 ± 0.31958 | 0.00738 ± 0.00500 | 0.69031 ± 0.20883 | 0.28682 ± 0.26670 |
| Iterative residual (val Top20) | 0.45539 ± 0.27183 | 0.00722 ± 0.00437 | 0.72571 ± 0.13353 | 0.28720 ± 0.24492 |
| MLP + additive state (val all-gene) | 0.45043 ± 0.28708 | 0.00710 ± 0.00451 | 0.72673 ± 0.14102 | 0.29700 ± 0.25489 |
| Iterative residual (val all-gene) | 0.43978 ± 0.28671 | 0.00719 ± 0.00487 | 0.73611 ± 0.14267 | 0.31454 ± 0.26648 |
| MLP + additive state (fixed) | 0.48238 ± 0.34265 | 0.00753 ± 0.00543 | 0.66503 ± 0.22830 | 0.25725 ± 0.27835 |
| Iterative residual (fixed) | 0.45224 ± 0.30407 | 0.00706 ± 0.00440 | 0.71257 ± 0.17850 | 0.30242 ± 0.26732 |

## Top20 DE changes relative to the additive base

The table describes test results for locked models without reselecting hyperparameters. Relative improvement is 1 − method mean / base mean.

| Method | Relative Top20 DE MSE improvement |
|---|---:|
| Existing MLP residual | 1.05% |
| MLP + additive state (val Top20) | -2.11% |
| Iterative residual (val Top20) | -1.34% |
| MLP + additive state (val all-gene) | -3.06% |
| Iterative residual (val all-gene) | -2.49% |
| MLP + additive state (fixed) | -6.34% |
| Iterative residual (fixed) | -1.78% |

## Split and test-condition counts

| seed | Train pairs | Validation pairs | Test pairs | Additive subset | 2/2 Seen | 1/2 Seen | 0/2 Seen |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 39 | 18 | 71 | 15 | 19 | 43 | 9 |
| 2 | 37 | 11 | 80 | 15 | 16 | 52 | 12 |
| 3 | 32 | 22 | 74 | 9 | 19 | 51 | 4 |
| 4 | 40 | 14 | 74 | 12 | 18 | 52 | 4 |
| 5 | 32 | 19 | 77 | 13 | 18 | 56 | 3 |

Seen groups follow official GEARS splits. 2/2 Seen does not imply both single perturbations were measured in training.
When singles are missing, residuals may also correct GEARS single-gene prediction errors and cannot all be interpreted as biological non-additivity.
`comparison_each_seed.csv` and `comparison_summary.csv` retain all-gene MSE/Pearson/R² and Top20 DE metrics; `selection_summary.csv` records validation selection for each split.
Main plots show four primary methods. Tables and CSV files retain all selection rules and paired fixed ablations.
