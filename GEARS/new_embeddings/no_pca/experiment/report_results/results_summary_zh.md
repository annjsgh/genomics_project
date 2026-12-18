# Fusion residual experiments without PCA

GenePT retains 1536 dimensions with L2 normalization. DepMap retains 1360 dimensions after excluding K562, with imputation and standardization fitted on training genes only.
Freeze GEARS and retain the existing base predictions, residual targets, five splits, losses, models, and validation selection. Reuse both baselines. Neural branches keep the trainable 64-dimensional input projection.
PCA-search controls use validation-Top20-DE-selected dimensions. Tables evaluate test doubles consistently. Pearson/R² use Top20 DE changes from training Control means.
Values are mean +/- sample SD across five splits. Model selection uses neither test truth nor test metrics.

| Features / Method | No PCA Top20 DE MSE | Fixed32 MSE | Searched PCA MSE | No PCA Pearson | No PCA R2 |
|---|---:|---:|---:|---:|---:|
| gears_genept_depmap__set_transformer | 0.19788 +/- 0.07632 | 0.19159 +/- 0.06930 | 0.18934 +/- 0.07182 | 0.83761 +/- 0.03692 | 0.59376 +/- 0.09851 |
| gears_genept_depmap__mlp | 0.19227 +/- 0.07556 | 0.19027 +/- 0.07134 | 0.18552 +/- 0.06967 | 0.85158 +/- 0.01953 | 0.59979 +/- 0.08961 |
| gears_genept_depmap__kernel_ridge | 0.18982 +/- 0.07759 | 0.18759 +/- 0.07537 | 0.18435 +/- 0.07096 | 0.85308 +/- 0.02250 | 0.61044 +/- 0.09996 |
| gears_genept_depmap__ridge | 0.18924 +/- 0.07328 | 0.18632 +/- 0.07404 | 0.18185 +/- 0.06764 | 0.85097 +/- 0.01879 | 0.59793 +/- 0.08262 |
| gears_genept__set_transformer | 0.19443 +/- 0.07722 | 0.19092 +/- 0.07585 | 0.18964 +/- 0.06654 | 0.84828 +/- 0.02746 | 0.59608 +/- 0.10153 |
| gears_genept__mlp | 0.19297 +/- 0.07848 | 0.19139 +/- 0.07217 | 0.18863 +/- 0.07124 | 0.85115 +/- 0.02672 | 0.60371 +/- 0.10536 |
| gears_genept__kernel_ridge | 0.18986 +/- 0.07656 | 0.18373 +/- 0.07064 | 0.18219 +/- 0.06831 | 0.85417 +/- 0.02285 | 0.61126 +/- 0.09839 |
| gears_genept__ridge | 0.18915 +/- 0.07690 | 0.18422 +/- 0.06966 | 0.18442 +/- 0.07050 | 0.85410 +/- 0.02337 | 0.61275 +/- 0.09717 |
| gears_depmap__set_transformer | 0.19109 +/- 0.06893 | 0.19189 +/- 0.06839 | 0.19445 +/- 0.07110 | 0.85098 +/- 0.01984 | 0.60120 +/- 0.09494 |
| gears_depmap__mlp | 0.19012 +/- 0.06709 | 0.18982 +/- 0.07129 | 0.18684 +/- 0.06924 | 0.85191 +/- 0.01355 | 0.59232 +/- 0.07692 |
| gears_depmap__kernel_ridge | 0.18971 +/- 0.07359 | 0.19063 +/- 0.07990 | 0.18506 +/- 0.07153 | 0.85301 +/- 0.02084 | 0.60717 +/- 0.09626 |
| gears_depmap__ridge | 0.18883 +/- 0.06596 | 0.18865 +/- 0.07479 | 0.18445 +/- 0.06929 | 0.85254 +/- 0.01393 | 0.58590 +/- 0.05970 |

## Reused references

| Reference | Top20 DE MSE | Pearson | R2 |
|---|---:|---:|---:|
| additive_gears | 0.19072 +/- 0.06456 | 0.85441 +/- 0.01666 | 0.59337 +/- 0.09378 |
| residual_mean_residual | 0.18743 +/- 0.06585 | 0.85650 +/- 0.01656 | 0.60179 +/- 0.09544 |
| residual_kernel_ridge | 0.18230 +/- 0.06916 | 0.85883 +/- 0.01706 | 0.62200 +/- 0.09176 |
