# Experiments under a unified evaluation protocol

## 1. Evaluation protocol and baselines

All MSE values below are **normalized Top20 DE MSE (nMSE; lower is better)**, reported as mean ± sample SD across five splits. No-change equals 1 in every nonempty evaluation cohort. Raw Top20 MSE is retained only in explicitly named fields of the [unified statistics](GEARS/make_fig/unified_results/metrics_summary.csv).

Only official held-out double perturbations are evaluated. Test-double counts are 71, 80, 74, 74, 77. Official 2/2 Seen counts are 19, 16, 19, 18, 18. Strict Additive-eligible subset counts are 15, 15, 9, 12, 13; this subset does not replace 2/2 Seen.

Raw MSE uses the same 20 genes from `top_non_dropout_de_20` for each pair. Average equally over pairs within each split and scope, divide by the matched No-change mean raw MSE, then average equally across splits and compute sample SD. This is neither the mean of per-pair ratios nor a ratio of cross-split means.

Both report notebooks and this document share saved predictions, common ground truth, and unified statistics. Original validation-based PCA selection is preserved. All final scores below use test Top20 nMSE, without retraining or test-based configuration selection.

| Method | All test doubles nMSE | 2/2 Seen nMSE | Additive-eligible subset nMSE |
|---|---:|---:|---:|
| GEARS direct | 0.36606 ± 0.07018 | 0.25466 ± 0.03829 | 0.20814 ± 0.03271 |
| No-change | 1.00000 ± 0.00000 | 1.00000 ± 0.00000 | 1.00000 ± 0.00000 |
| Additive | — | — | 0.07505 ± 0.00639 |
| Additive + GEARS | 0.28074 ± 0.07160 | 0.12907 ± 0.03524 | 0.07505 ± 0.00639 |
| All-GEARS additive | 0.33448 ± 0.06742 | 0.21053 ± 0.03098 | 0.15951 ± 0.03530 |

Observed Additive has complete coverage only where both single perturbations were measured in training. Missing overall scores remain “—”; partial coverage is not reported as a full-cohort result.

## 2. GEARS-only expression residuals

Freeze GEARS and learn expression corrections to Additive + GEARS predictions.

| Method | All test doubles nMSE | 2/2 Seen nMSE |
|---|---:|---:|
| SAB + PMA residual | 0.29966 ± 0.08706 | 0.11913 ± 0.04402 |
| MLP residual | 0.27754 ± 0.07685 | 0.11107 ± 0.04014 |
| Ridge residual | 0.27185 ± 0.08025 | 0.10590 ± 0.03888 |
| Bilinear residual | 0.28063 ± 0.07140 | 0.12510 ± 0.03551 |
| RBF Kernel Ridge residual | 0.26780 ± 0.07989 | 0.10240 ± 0.03794 |
| Mean Residual | 0.27572 ± 0.07373 | 0.12571 ± 0.03021 |

RBF residual learning reduces overall nMSE relative to the common additive baseline by approximately **4.61%**。Percentages use normalized means rather than improvements in raw MSE.

## 3. External representations with fixed PCA32

Retain GEARS representations and compare GenePT, DepMap, and both, using 32 dimensions per external view.

| Method | All test doubles nMSE | 2/2 Seen nMSE |
|---|---:|---:|
| GenePT + DepMap / SAB + PMA | 0.28156 ± 0.07857 | 0.12329 ± 0.04089 |
| GenePT + DepMap / MLP | 0.27960 ± 0.08196 | 0.10963 ± 0.03451 |
| GenePT + DepMap / Ridge | 0.27340 ± 0.08619 | 0.10512 ± 0.03623 |
| GenePT + DepMap / RBF Kernel Ridge | 0.27522 ± 0.08879 | 0.10166 ± 0.03934 |
| GenePT / SAB + PMA | 0.28006 ± 0.08710 | 0.11703 ± 0.03166 |
| GenePT / MLP | 0.28120 ± 0.08310 | 0.11061 ± 0.03811 |
| GenePT / Ridge | 0.27063 ± 0.08083 | 0.10313 ± 0.04061 |
| GenePT / RBF Kernel Ridge | 0.26983 ± 0.08281 | 0.09994 ± 0.04192 |
| DepMap / SAB + PMA | 0.28216 ± 0.07638 | 0.12096 ± 0.03745 |
| DepMap / MLP | 0.27887 ± 0.08227 | 0.10797 ± 0.03733 |
| DepMap / Ridge | 0.27687 ± 0.08656 | 0.10868 ± 0.03509 |
| DepMap / RBF Kernel Ridge | 0.27939 ± 0.09397 | 0.10651 ± 0.03994 |

## 4. Validation-selected PCA dimensions

The two column groups denote validation-based dimension selection rules. Final evaluation always uses test Top20 nMSE, not all-gene test MSE. Across-method validation selection is retained as a separate method.

| Method | Validation Top20 selection: all test doubles | Validation Top20 selection: 2/2 Seen | Validation all-gene selection: all test doubles | Validation all-gene selection: 2/2 Seen |
|---|---:|---:|---:|---:|
| GenePT + DepMap / SAB + PMA | 0.27814 ± 0.08310 | 0.10272 ± 0.04108 | 0.28246 ± 0.08346 | 0.10713 ± 0.04524 |
| GenePT + DepMap / MLP | 0.27256 ± 0.08028 | 0.09853 ± 0.04254 | 0.27325 ± 0.08401 | 0.09913 ± 0.04223 |
| GenePT + DepMap / Ridge | 0.26725 ± 0.07831 | 0.10215 ± 0.03745 | 0.26948 ± 0.07996 | 0.10264 ± 0.03810 |
| GenePT + DepMap / RBF Kernel Ridge | 0.27081 ± 0.08402 | 0.09983 ± 0.03932 | 0.27277 ± 0.08497 | 0.10049 ± 0.03942 |
| GenePT / SAB + PMA | 0.27923 ± 0.07747 | 0.10268 ± 0.04092 | 0.29578 ± 0.08859 | 0.11291 ± 0.04850 |
| GenePT / MLP | 0.27710 ± 0.08221 | 0.10606 ± 0.03700 | 0.28099 ± 0.08265 | 0.10802 ± 0.03536 |
| GenePT / Ridge | 0.27085 ± 0.08208 | 0.10158 ± 0.04154 | 0.27120 ± 0.08138 | 0.10286 ± 0.04083 |
| GenePT / RBF Kernel Ridge | 0.26772 ± 0.07966 | 0.10031 ± 0.03917 | 0.26784 ± 0.07919 | 0.10060 ± 0.03943 |
| DepMap / SAB + PMA | 0.28589 ± 0.08255 | 0.11092 ± 0.04812 | 0.28197 ± 0.08040 | 0.11087 ± 0.04356 |
| DepMap / MLP | 0.27455 ± 0.07939 | 0.10398 ± 0.03928 | 0.27466 ± 0.07935 | 0.10410 ± 0.03947 |
| DepMap / Ridge | 0.27103 ± 0.07980 | 0.10477 ± 0.03640 | 0.27111 ± 0.07976 | 0.10487 ± 0.03656 |
| DepMap / RBF Kernel Ridge | 0.27180 ± 0.08376 | 0.10162 ± 0.03823 | 0.27163 ± 0.08370 | 0.10207 ± 0.03781 |
| Validation selection across dimensions, fusions, and methods | 0.27355 ± 0.07770 | 0.09975 ± 0.04201 | 0.27513 ± 0.08523 | 0.10058 ± 0.03979 |

Dual-view Ridge with validation-Top20-selected dimensions has a lower overall mean nMSE than GEARS-only RBF by approximately 0.205%。This describes the listed method means, not an across-method automatic selection procedure or a significance claim.

## 5. No PCA

GenePT uses 1536 dimensions and DepMap uses 1360 dimensions after excluding K562. Evaluation rules are unchanged.

| Method | All test doubles nMSE | 2/2 Seen nMSE |
|---|---:|---:|
| GenePT + DepMap / SAB + PMA | 0.29087 ± 0.09250 | 0.11047 ± 0.04067 |
| GenePT + DepMap / MLP | 0.28224 ± 0.08643 | 0.11389 ± 0.03818 |
| GenePT + DepMap / Ridge | 0.27793 ± 0.08334 | 0.11523 ± 0.03156 |
| GenePT + DepMap / RBF Kernel Ridge | 0.27840 ± 0.09139 | 0.10305 ± 0.04059 |
| GenePT / SAB + PMA | 0.28527 ± 0.08856 | 0.11307 ± 0.03471 |
| GenePT / MLP | 0.28290 ± 0.09111 | 0.11121 ± 0.04203 |
| GenePT / Ridge | 0.27747 ± 0.09022 | 0.10337 ± 0.04231 |
| GenePT / RBF Kernel Ridge | 0.27854 ± 0.09003 | 0.10239 ± 0.04179 |
| DepMap / SAB + PMA | 0.28098 ± 0.07881 | 0.11123 ± 0.04361 |
| DepMap / MLP | 0.27976 ± 0.07429 | 0.12344 ± 0.02703 |
| DepMap / Ridge | 0.27810 ± 0.07267 | 0.11591 ± 0.02959 |
| DepMap / RBF Kernel Ridge | 0.27860 ± 0.08598 | 0.10566 ± 0.04051 |

## 6. Additive State and Iterative Residual

Compare a one-step state model, shared-parameter iteration, and fixed configurations while preserving original validation selection.

| Method | All test doubles nMSE | 2/2 Seen nMSE |
|---|---:|---:|
| Joint State MLP [val Top20] | 0.28665 ± 0.07467 | 0.10180 ± 0.03860 |
| Iterative Residual [val Top20] | 0.28499 ± 0.06626 | 0.10502 ± 0.04051 |
| Joint State MLP [val all-gene] | 0.28959 ± 0.07395 | 0.10310 ± 0.03692 |
| Iterative Residual [val all-gene] | 0.28770 ± 0.07815 | 0.10223 ± 0.03750 |
| Joint State MLP [fixed] | 0.29832 ± 0.08363 | 0.10394 ± 0.03783 |
| Iterative Residual [fixed] | 0.28576 ± 0.07442 | 0.10270 ± 0.03690 |

Interpret subgroup gains and overall results separately. Training, inputs, and selection differ across stages, so this table alone cannot establish component-level causal effects.

## 7. Ridge / RBF with frozen State

| Method | All test doubles nMSE | 2/2 Seen nMSE |
|---|---:|---:|
| Ridge \| frozen pair | 0.27058 ± 0.07989 | 0.10540 ± 0.03781 |
| Ridge + State | 0.28210 ± 0.08042 | 0.10332 ± 0.03550 |
| RBF \| frozen pair | 0.27136 ± 0.08116 | 0.10439 ± 0.03924 |
| RBF + State | 0.27541 ± 0.08235 | 0.09718 ± 0.03952 |

RBF + State on the strict Additive-eligible subset has nMSE 0.04036 ± 0.00736，with corresponding Additive nMSE 0.07505 ± 0.00639。These subset results should not be mixed with all-test or complete 2/2 Seen results.

## 8. State + GenePT / DepMap

Each external view has 32 dimensions and is compared with a matched model without external inputs. The RBF state-only configuration reuses the frozen model from Section 7, sharing its scores without retraining.

| Method | All test doubles nMSE | 2/2 Seen nMSE |
|---|---:|---:|
| RBF + frozen State | 0.27541 ± 0.08235 | 0.09718 ± 0.03952 |
| MLP + frozen State | 0.28218 ± 0.07664 | 0.10790 ± 0.03229 |
| RBF + frozen State + GenePT + DepMap | 0.28201 ± 0.08916 | 0.10175 ± 0.03972 |
| MLP + frozen State + GenePT + DepMap | 0.27589 ± 0.07889 | 0.11052 ± 0.02841 |
| RBF + frozen State + GenePT | 0.27983 ± 0.08495 | 0.09984 ± 0.04299 |
| MLP + frozen State + GenePT | 0.27775 ± 0.07736 | 0.10620 ± 0.03107 |
| RBF + frozen State + DepMap | 0.28644 ± 0.09251 | 0.10396 ± 0.03937 |
| MLP + frozen State + DepMap | 0.27864 ± 0.07724 | 0.11464 ± 0.02696 |

Dual external features reduce overall nMSE relative to the matched state-only MLP by approximately **2.23%**。All comparisons use the same statistical definition. See the separate column for changes in 2/2 Seen.

Class-specific MSE also uses official test doubles only. Each class uses the matched No-change denominator within each split. Empty classes remain missing rather than zero. Synergy/suppression amplitude recovery is a separate metric without MSE normalization.



# Data processing and statistical definitions

1. **Unit and test scope.** Each unit is a double-gene pair, scored using predicted and observed mean expression. Pairs have equal weight. Final performance excludes training, validation, single perturbations, and Control conditions.

   | Scope | seed1 | seed2 | seed3 | seed4 | seed5 |
   |---|---:|---:|---:|---:|---:|
   | All test doubles | 71 | 80 | 74 | 74 | 77 |
   | Official 2/2 Seen | 19 | 16 | 19 | 18 | 18 |
   | Strict Additive-eligible subset | 15 | 15 | 9 | 12 | 13 |

   Official 2/2 Seen follows the subgroup files. Strict Additive eligibility additionally requires both singles to be measured in training and is reported separately.

2. **Common truth and Top20 genes.** Align gene names, gene order, and pair identities, treating A+B and B+A as identical. All methods use common observed mean expression to avoid saved-file precision differences. Each pair uses the same 20 genes from `top_non_dropout_de_20`, without method-specific selection or all-gene MSE.

3. **MSE and normalization order.** For model m, split s, and pair p:

\[
   e_{m,s,p}=\frac{1}{20}\sum_{g\in D_p}
   (\hat{x}_{m,s,p,g}-x_{s,p,g})^2
   \]

Within the specified pair cohort C of the split:

\[
   \mathrm{nMSE}_{m,s,C}
   =
   \frac{\operatorname{mean}_{p\in C}e_{m,s,p}}
   {\operatorname{mean}_{p\in C}e_{\mathrm{No\text{-}change},s,p}}
   \]

   Numerator and denominator use the same split, scope, and pairs. No-change uses the saved training Control mean; its nMSE equals 1 in each nonempty cohort. Average split nMSE equally across splits; ± is sample SD with ddof=1. This is neither a mean of per-pair ratios nor a ratio of cross-split means.

4. **Class strata and missingness.** Match existing pair annotations, merge both Synergy subtypes, and map SUPPRESSOR to Suppression. Unannotated means no matching annotation, not Additive. Each class uses its own matched No-change denominator, so class nMSE values cannot be averaged directly into the overall score. Log heatmap colors affect display only. Empty classes remain NaN, valid splits are averaged, and incomplete methods do not shrink the shared cohort. Observed Additive is fully reported only on its strict eligible subset.

5. **Other metrics and configurations.** Pearson and R² use the same Top20 genes and changes from common Control, averaged equally over pairs and then splits. Neither is divided by No-change MSE; R² is not squared Pearson. Original training and validation selection are retained. `all_gene` in a configuration name denotes its validation rule; final test MSE still uses Top20. Reused models share verified identical predictions and statistics.

6. **Synergy/Suppression recovery.** Independently of MSE, evaluate annotated Synergy/Suppression pairs from the strict Additive-eligible test subset using all 5,045 expression genes:

\[
   S_{AB}=
   \frac{\|\hat{x}_{AB}-c\|_2}
   {\|x_A+x_B-2c\|_2}
   \]

   All methods share observed training singles and additive-construction Control c. Synergy requires S>1+10^{-6}; Suppression requires S<1-10^{-6}. Exclude additive norms at most 10^{-8}. Calculate within-split success rates, then average equally over nonempty splits. This is not No-change MSE normalization or classification Accuracy. Suppression has only three valid splits; plots report sample counts.

Verified examples:

| Method | All test doubles nMSE | 2/2 Seen nMSE |
|---|---:|---:|
| GEARS-only RBF residual | 0.26780 ± 0.07989 | 0.10240 ± 0.03794 |
| MLP + State + GenePT + DepMap | 0.27589 ± 0.07889 | 0.11052 ± 0.02841 |

The former 0.18230 is raw Top20 MSE and corresponds to normalized 0.26780. This changes the reporting unit, not model training or predictions. Checks cover 78 independent methods and 29,016 pair predictions; shared notebook means and SDs agree exactly.
