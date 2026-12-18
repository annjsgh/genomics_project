# PCA dimension search results

GenePT dimensions：[4, 8, 16, 24, 32, 48, 64]；DepMap dimensions：[4, 8, 16, 24, 32, 48, 63]。
Total 1260 fusion/method/split trials, including 60 reused existing 32-dimensional models.
Training, early stopping, and Ridge/RBF regularization selection continue to use validation all-gene residual MSE.
Within each split, select PCA dimensions separately by validation all-gene MSE and Top20 DE MSE, reporting both prespecified rules.
Validation-best selection also allows Additive + GEARS and Mean Residual; neither baseline is retrained.
Evaluate tests only after locking all dimension/model choices. Do not use test results to select dimensions or extend the search.
DepMap has 64 available training genes in seed2, limiting centered PCA to 63 effective dimensions. No artificial 64th component is added.
Tables show mean ± sample SD across five splits. Pearson/R² use changes from training Control means.

## Dimensions selected by validation all-gene MSE：All test doubles

| Method | Top20 DE MSE | All-gene MSE | Top20 DE Pearson | Top20 DE R² |
|---|---:|---:|---:|---:|
| GEARS + DepMap / RBF Kernel Ridge | 0.18495 ± 0.07150 | 0.00369 ± 0.00057 | 0.85662 ± 0.01995 | 0.61724 ± 0.09532 |
| GEARS + DepMap / MLP | 0.18692 ± 0.06922 | 0.00362 ± 0.00056 | 0.85822 ± 0.01690 | 0.61269 ± 0.09242 |
| GEARS + DepMap / Ridge | 0.18451 ± 0.06927 | 0.00368 ± 0.00049 | 0.85864 ± 0.01692 | 0.61473 ± 0.08864 |
| GEARS + DepMap / SAB + PMA | 0.19188 ± 0.07048 | 0.00396 ± 0.00064 | 0.85560 ± 0.01946 | 0.60456 ± 0.10055 |
| GEARS + GenePT / RBF Kernel Ridge | 0.18224 ± 0.06804 | 0.00367 ± 0.00059 | 0.85868 ± 0.01767 | 0.62458 ± 0.08973 |
| GEARS + GenePT / MLP | 0.19122 ± 0.07171 | 0.00370 ± 0.00056 | 0.85682 ± 0.01913 | 0.61079 ± 0.09508 |
| GEARS + GenePT / Ridge | 0.18462 ± 0.07011 | 0.00364 ± 0.00058 | 0.85946 ± 0.01856 | 0.61917 ± 0.09450 |
| GEARS + GenePT / SAB + PMA | 0.20142 ± 0.07607 | 0.00409 ± 0.00068 | 0.84070 ± 0.02795 | 0.58792 ± 0.10511 |
| GEARS + GenePT + DepMap / RBF Kernel Ridge | 0.18571 ± 0.07201 | 0.00369 ± 0.00059 | 0.85727 ± 0.02037 | 0.61875 ± 0.09492 |
| GEARS + GenePT + DepMap / MLP | 0.18614 ± 0.07253 | 0.00361 ± 0.00059 | 0.85781 ± 0.01898 | 0.61660 ± 0.09757 |
| GEARS + GenePT + DepMap / Ridge | 0.18343 ± 0.06924 | 0.00363 ± 0.00055 | 0.85941 ± 0.01743 | 0.61939 ± 0.09115 |
| GEARS + GenePT + DepMap / SAB + PMA | 0.19225 ± 0.07258 | 0.00404 ± 0.00057 | 0.84906 ± 0.01912 | 0.60283 ± 0.09158 |
| Validation-selected best model | 0.18740 ± 0.07309 | 0.00371 ± 0.00060 | 0.85363 ± 0.02120 | 0.61278 ± 0.09794 |
| Additive + GEARS | 0.19072 ± 0.06456 | 0.00391 ± 0.00071 | 0.85441 ± 0.01666 | 0.59337 ± 0.09378 |
| Mean Residual | 0.18743 ± 0.06585 | 0.00383 ± 0.00068 | 0.85650 ± 0.01656 | 0.60179 ± 0.09544 |
| GEARS only / SAB + PMA | 0.20372 ± 0.07424 | 0.00413 ± 0.00065 | 0.83896 ± 0.02763 | 0.58007 ± 0.09524 |
| GEARS only / MLP | 0.18871 ± 0.06781 | 0.00368 ± 0.00055 | 0.85702 ± 0.01740 | 0.60779 ± 0.08993 |
| GEARS only / RBF Kernel Ridge | 0.18230 ± 0.06916 | 0.00371 ± 0.00055 | 0.85883 ± 0.01706 | 0.62200 ± 0.09176 |
| GEARS only / Ridge | 0.18500 ± 0.06926 | 0.00369 ± 0.00054 | 0.85904 ± 0.01527 | 0.61793 ± 0.09106 |

## Dimensions selected by validation Top20 DE MSE：All test doubles

| Method | Top20 DE MSE | All-gene MSE | Top20 DE Pearson | Top20 DE R² |
|---|---:|---:|---:|---:|
| GEARS + DepMap / RBF Kernel Ridge | 0.18506 ± 0.07153 | 0.00372 ± 0.00058 | 0.85782 ± 0.01885 | 0.61867 ± 0.09555 |
| GEARS + DepMap / MLP | 0.18684 ± 0.06924 | 0.00366 ± 0.00061 | 0.85848 ± 0.01677 | 0.61388 ± 0.09202 |
| GEARS + DepMap / Ridge | 0.18445 ± 0.06929 | 0.00368 ± 0.00049 | 0.85868 ± 0.01691 | 0.61486 ± 0.08860 |
| GEARS + DepMap / SAB + PMA | 0.19445 ± 0.07110 | 0.00402 ± 0.00064 | 0.85027 ± 0.02170 | 0.59959 ± 0.09875 |
| GEARS + GenePT / RBF Kernel Ridge | 0.18219 ± 0.06831 | 0.00369 ± 0.00061 | 0.85930 ± 0.01857 | 0.62482 ± 0.09017 |
| GEARS + GenePT / MLP | 0.18863 ± 0.07124 | 0.00367 ± 0.00057 | 0.85760 ± 0.01870 | 0.61416 ± 0.09532 |
| GEARS + GenePT / Ridge | 0.18442 ± 0.07050 | 0.00365 ± 0.00058 | 0.85931 ± 0.01837 | 0.61917 ± 0.09468 |
| GEARS + GenePT / SAB + PMA | 0.18964 ± 0.06654 | 0.00401 ± 0.00062 | 0.84464 ± 0.02449 | 0.60769 ± 0.08118 |
| GEARS + GenePT + DepMap / RBF Kernel Ridge | 0.18435 ± 0.07096 | 0.00372 ± 0.00061 | 0.85786 ± 0.01968 | 0.62154 ± 0.09375 |
| GEARS + GenePT + DepMap / MLP | 0.18552 ± 0.06967 | 0.00368 ± 0.00058 | 0.85967 ± 0.01757 | 0.61783 ± 0.09452 |
| GEARS + GenePT + DepMap / Ridge | 0.18185 ± 0.06764 | 0.00369 ± 0.00057 | 0.86005 ± 0.01768 | 0.62157 ± 0.08856 |
| GEARS + GenePT + DepMap / SAB + PMA | 0.18934 ± 0.07182 | 0.00403 ± 0.00060 | 0.85132 ± 0.02128 | 0.60750 ± 0.09308 |
| Validation-selected best model | 0.18600 ± 0.06714 | 0.00392 ± 0.00073 | 0.85519 ± 0.02052 | 0.61405 ± 0.09121 |
| Additive + GEARS | 0.19072 ± 0.06456 | 0.00391 ± 0.00071 | 0.85441 ± 0.01666 | 0.59337 ± 0.09378 |
| Mean Residual | 0.18743 ± 0.06585 | 0.00383 ± 0.00068 | 0.85650 ± 0.01656 | 0.60179 ± 0.09544 |
| GEARS only / SAB + PMA | 0.20372 ± 0.07424 | 0.00413 ± 0.00065 | 0.83896 ± 0.02763 | 0.58007 ± 0.09524 |
| GEARS only / MLP | 0.18871 ± 0.06781 | 0.00368 ± 0.00055 | 0.85702 ± 0.01740 | 0.60779 ± 0.08993 |
| GEARS only / RBF Kernel Ridge | 0.18230 ± 0.06916 | 0.00371 ± 0.00055 | 0.85883 ± 0.01706 | 0.62200 ± 0.09176 |
| GEARS only / Ridge | 0.18500 ± 0.06926 | 0.00369 ± 0.00054 | 0.85904 ± 0.01527 | 0.61793 ± 0.09106 |

## Selected dimensions by split

GenePT / DepMap；0 means the view is unused; baselines use 0/0。

| Validation selection rule | Fusion/method | seed1 | seed2 | seed3 | seed4 | seed5 |
|---|---|---|---|---|---|---|
| all_gene | GEARS + DepMap / RBF Kernel Ridge | 0/16 | 0/63 | 0/4 | 0/63 | 0/63 |
| all_gene | GEARS + DepMap / MLP | 0/16 | 0/48 | 0/32 | 0/16 | 0/63 |
| all_gene | GEARS + DepMap / Ridge | 0/16 | 0/63 | 0/63 | 0/63 | 0/63 |
| all_gene | GEARS + DepMap / SAB + PMA | 0/8 | 0/48 | 0/63 | 0/8 | 0/32 |
| all_gene | GEARS + GenePT / RBF Kernel Ridge | 24/0 | 64/0 | 24/0 | 48/0 | 16/0 |
| all_gene | GEARS + GenePT / MLP | 16/0 | 24/0 | 4/0 | 32/0 | 24/0 |
| all_gene | GEARS + GenePT / Ridge | 24/0 | 64/0 | 24/0 | 48/0 | 48/0 |
| all_gene | GEARS + GenePT / SAB + PMA | 24/0 | 64/0 | 4/0 | 48/0 | 32/0 |
| all_gene | GEARS + GenePT + DepMap / RBF Kernel Ridge | 16/8 | 24/24 | 24/4 | 48/63 | 16/63 |
| all_gene | GEARS + GenePT + DepMap / MLP | 24/4 | 64/32 | 16/63 | 64/48 | 48/4 |
| all_gene | GEARS + GenePT + DepMap / Ridge | 24/16 | 64/63 | 24/63 | 48/63 | 16/63 |
| all_gene | GEARS + GenePT + DepMap / SAB + PMA | 24/8 | 4/48 | 8/16 | 24/8 | 8/16 |
| all_gene | Validation-selected best model | 24/4 | 4/48 | 16/63 | 64/48 | 48/4 |
| top20_de | GEARS + DepMap / RBF Kernel Ridge | 0/48 | 0/24 | 0/63 | 0/63 | 0/63 |
| top20_de | GEARS + DepMap / MLP | 0/63 | 0/48 | 0/32 | 0/16 | 0/63 |
| top20_de | GEARS + DepMap / Ridge | 0/8 | 0/63 | 0/63 | 0/63 | 0/63 |
| top20_de | GEARS + DepMap / SAB + PMA | 0/24 | 0/24 | 0/63 | 0/8 | 0/48 |
| top20_de | GEARS + GenePT / RBF Kernel Ridge | 64/0 | 64/0 | 8/0 | 24/0 | 16/0 |
| top20_de | GEARS + GenePT / MLP | 32/0 | 48/0 | 4/0 | 48/0 | 48/0 |
| top20_de | GEARS + GenePT / Ridge | 8/0 | 64/0 | 16/0 | 24/0 | 48/0 |
| top20_de | GEARS + GenePT / SAB + PMA | 16/0 | 64/0 | 64/0 | 16/0 | 8/0 |
| top20_de | GEARS + GenePT + DepMap / RBF Kernel Ridge | 8/48 | 24/24 | 4/63 | 32/16 | 32/16 |
| top20_de | GEARS + GenePT + DepMap / MLP | 16/32 | 64/32 | 4/8 | 16/48 | 24/63 |
| top20_de | GEARS + GenePT + DepMap / Ridge | 8/8 | 64/63 | 16/63 | 24/16 | 24/4 |
| top20_de | GEARS + GenePT + DepMap / SAB + PMA | 24/63 | 4/48 | 48/63 | 32/63 | 48/63 |
| top20_de | Validation-selected best model | 0/0 | 4/48 | 4/8 | 16/48 | 24/4 |

See comparison_summary.csv / comparison_each_seed.csv for the Additive subset, three Seen groups, fixed32 controls, and all per-split metrics.
validation_landscape.csv describes the validation search surface and does not share optimal dimensions across splits.
Concatenated tokens also include frozen 64-dimensional GEARS embeddings and one availability flag per external view.
Inputs, preprocessing, training settings, and architectures match existing fusion experiments. PCA is always fitted only on training genes from the corresponding split.
