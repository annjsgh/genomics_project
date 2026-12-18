# GenePT / DepMap fusion residual experiments

Three fusions × four methods × five splits, using existing Additive + GEARS as the base.
Reuse Additive + GEARS, Mean Residual, and four GEARS-only residual methods without retraining.
Tables show mean ± sample SD across split-level condition averages. Pearson / R² use changes from training Control means.
PCA dimensions are fixed per view at 32，No tuning uses these test results.

## All test doubles

| Method | Top20 DE MSE | All-gene MSE | Top20 DE Pearson | Top20 DE R² |
|---|---:|---:|---:|---:|
| Additive + GEARS | 0.19072 ± 0.06456 | 0.00391 ± 0.00071 | 0.85441 ± 0.01666 | 0.59337 ± 0.09378 |
| Mean Residual | 0.18743 ± 0.06585 | 0.00383 ± 0.00068 | 0.85650 ± 0.01656 | 0.60179 ± 0.09544 |
| GEARS only / SAB + PMA | 0.20372 ± 0.07424 | 0.00413 ± 0.00065 | 0.83896 ± 0.02763 | 0.58007 ± 0.09524 |
| GEARS only / MLP | 0.18871 ± 0.06781 | 0.00368 ± 0.00055 | 0.85702 ± 0.01740 | 0.60779 ± 0.08993 |
| GEARS only / RBF Kernel Ridge | 0.18230 ± 0.06916 | 0.00371 ± 0.00055 | 0.85883 ± 0.01706 | 0.62200 ± 0.09176 |
| GEARS only / Ridge | 0.18500 ± 0.06926 | 0.00369 ± 0.00054 | 0.85904 ± 0.01527 | 0.61793 ± 0.09106 |
| GEARS + GenePT + DepMap / SAB + PMA | 0.19159 ± 0.06930 | 0.00403 ± 0.00067 | 0.85399 ± 0.01740 | 0.59479 ± 0.09781 |
| GEARS + GenePT + DepMap / MLP | 0.19027 ± 0.07134 | 0.00371 ± 0.00058 | 0.85615 ± 0.01892 | 0.60841 ± 0.09345 |
| GEARS + GenePT + DepMap / RBF Kernel Ridge | 0.18759 ± 0.07537 | 0.00370 ± 0.00062 | 0.85631 ± 0.02299 | 0.61476 ± 0.10209 |
| GEARS + GenePT + DepMap / Ridge | 0.18632 ± 0.07404 | 0.00367 ± 0.00056 | 0.85757 ± 0.02229 | 0.61388 ± 0.10018 |
| GEARS + GenePT / SAB + PMA | 0.19092 ± 0.07585 | 0.00396 ± 0.00066 | 0.85315 ± 0.02261 | 0.59999 ± 0.10226 |
| GEARS + GenePT / MLP | 0.19139 ± 0.07217 | 0.00371 ± 0.00058 | 0.85562 ± 0.01897 | 0.60758 ± 0.09484 |
| GEARS + GenePT / RBF Kernel Ridge | 0.18373 ± 0.07064 | 0.00368 ± 0.00059 | 0.85877 ± 0.01833 | 0.62328 ± 0.09325 |
| GEARS + GenePT / Ridge | 0.18422 ± 0.06966 | 0.00364 ± 0.00059 | 0.86005 ± 0.01796 | 0.62050 ± 0.09258 |
| GEARS + DepMap / SAB + PMA | 0.19189 ± 0.06839 | 0.00400 ± 0.00071 | 0.85054 ± 0.01498 | 0.59403 ± 0.09221 |
| GEARS + DepMap / MLP | 0.18982 ± 0.07129 | 0.00369 ± 0.00059 | 0.85739 ± 0.01736 | 0.61068 ± 0.09384 |
| GEARS + DepMap / RBF Kernel Ridge | 0.19063 ± 0.07990 | 0.00375 ± 0.00058 | 0.85449 ± 0.02434 | 0.60853 ± 0.10862 |
| GEARS + DepMap / Ridge | 0.18865 ± 0.07479 | 0.00372 ± 0.00047 | 0.85622 ± 0.02112 | 0.60699 ± 0.09807 |

## Additive-eligible subset

| Method | Top20 DE MSE | All-gene MSE | Top20 DE Pearson | Top20 DE R² |
|---|---:|---:|---:|---:|
| Additive + GEARS | 0.05060 ± 0.01091 | 0.00173 ± 0.00053 | 0.97729 ± 0.00663 | 0.89679 ± 0.01393 |
| Mean Residual | 0.04706 ± 0.00858 | 0.00172 ± 0.00046 | 0.97813 ± 0.00615 | 0.90360 ± 0.01833 |
| GEARS only / SAB + PMA | 0.04049 ± 0.01835 | 0.00161 ± 0.00061 | 0.97999 ± 0.00390 | 0.92120 ± 0.02007 |
| GEARS only / MLP | 0.03787 ± 0.01325 | 0.00152 ± 0.00058 | 0.97915 ± 0.00647 | 0.92745 ± 0.01449 |
| GEARS only / RBF Kernel Ridge | 0.03121 ± 0.01339 | 0.00131 ± 0.00054 | 0.98362 ± 0.00329 | 0.94213 ± 0.00687 |
| GEARS only / Ridge | 0.03185 ± 0.01508 | 0.00135 ± 0.00053 | 0.98211 ± 0.00294 | 0.94106 ± 0.00879 |
| GEARS + GenePT + DepMap / SAB + PMA | 0.04551 ± 0.01458 | 0.00171 ± 0.00054 | 0.97907 ± 0.00546 | 0.90943 ± 0.01637 |
| GEARS + GenePT + DepMap / MLP | 0.03781 ± 0.01673 | 0.00147 ± 0.00063 | 0.98098 ± 0.00491 | 0.92814 ± 0.01742 |
| GEARS + GenePT + DepMap / RBF Kernel Ridge | 0.02928 ± 0.01154 | 0.00133 ± 0.00053 | 0.98400 ± 0.00309 | 0.94407 ± 0.00874 |
| GEARS + GenePT + DepMap / Ridge | 0.03089 ± 0.01246 | 0.00134 ± 0.00048 | 0.98268 ± 0.00305 | 0.94156 ± 0.00766 |
| GEARS + GenePT / SAB + PMA | 0.04051 ± 0.01011 | 0.00167 ± 0.00040 | 0.97874 ± 0.00570 | 0.91805 ± 0.00920 |
| GEARS + GenePT / MLP | 0.03822 ± 0.01461 | 0.00146 ± 0.00060 | 0.97956 ± 0.00581 | 0.92524 ± 0.01375 |
| GEARS + GenePT / RBF Kernel Ridge | 0.02950 ± 0.01350 | 0.00126 ± 0.00055 | 0.98444 ± 0.00316 | 0.94506 ± 0.01073 |
| GEARS + GenePT / Ridge | 0.03135 ± 0.01485 | 0.00131 ± 0.00054 | 0.98281 ± 0.00326 | 0.94320 ± 0.01110 |
| GEARS + DepMap / SAB + PMA | 0.04263 ± 0.01132 | 0.00163 ± 0.00038 | 0.97912 ± 0.00490 | 0.91275 ± 0.01536 |
| GEARS + DepMap / MLP | 0.03474 ± 0.00992 | 0.00142 ± 0.00049 | 0.98001 ± 0.00482 | 0.93450 ± 0.00589 |
| GEARS + DepMap / RBF Kernel Ridge | 0.03104 ± 0.01007 | 0.00135 ± 0.00052 | 0.98357 ± 0.00296 | 0.94066 ± 0.00524 |
| GEARS + DepMap / Ridge | 0.03207 ± 0.01275 | 0.00136 ± 0.00048 | 0.98213 ± 0.00309 | 0.93926 ± 0.00815 |

CSV files in this directory contain all Seen groups, all-gene Pearson/R², and per-split/condition data.
Genes missing external embeddings retain zero vectors and availability flags without reducing evaluation coverage.
For pairs missing training singles, predicted residuals may also correct base single-gene prediction errors.
