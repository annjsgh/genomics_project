# Predicting Combinatorial Perturbation Responses through Residual Learning and Multi-Source Gene Representations

This project uses the Norman combinatorial Perturb-seq dataset to predict mean expression after double-gene perturbations. We construct Additive + GEARS predictions using a frozen GEARS model and learn expression residuals, then compare the effects of external gene representations, expression state, and iterative updates.

## Experiments

- **Residual learning**: compare Mean Residual, Ridge, RBF Kernel Ridge, Bilinear, MLP, and Set Transformer.
- **External gene representations**: incorporate GenePT and DepMap, comparing fixed PCA32, validation-selected dimensions, and no PCA.
- **Expression state and iterative learning**: compare Joint State MLP, Iterative Residual, Ridge/RBF with frozen State, and external feature fusion.
- **Interaction-class analysis**: report prediction errors by interaction class and amplitude trend recovery rates for Synergy/Suppression.

## Data and Evaluation

The experimental dataset contains **89,357 cells, 5,045 expression genes, 102 perturbation targets, and 128 double-gene combinations**. We use GEARS simulation splits with seeds 1–5. Final evaluation includes only test double-gene combinations, with the official 2/2 Seen subgroup reported separately.

The primary metric is **Normalized Top-20 DE MSE; lower is better**. Each pair is scored on the same 20 non-dropout DE genes across methods. Scores are averaged equally over pairs within the same split, scope, and class, then divided by the corresponding mean No-change MSE. Results are averaged equally across five splits, with error bars showing sample standard deviation (ddof=1). No-change equals 1.

The GEARS-only RBF residual model achieves an overall nMSE of **0.26780 ± 0.07989**, approximately **4.61%** lower than Additive + GEARS. Gains from external representations and more complex architectures depend on the model and evaluation subgroup. See the [experiment summary](all_experiment.md) for full results.

Synergy/Suppression recovery uses a separate response-amplitude definition and evaluates only test pairs with both single perturbations measured in training. It is not equivalent to GI classification accuracy.

## Main Entry Points

| Path | Contents |
|---|---|
| [all_experiment.md](all_experiment.md) | Experiment results summary |
| [GEARS/eda/norman_with_SS.ipynb](GEARS/eda/norman_with_SS.ipynb) | Exploratory data analysis and interaction-class statistics |
| [GEARS/make_fig/the_final_figs4report.ipynb](GEARS/make_fig/the_final_figs4report.ipynb) | Paper Figures 2–4 |
| [GEARS/make_fig/report_bar_charts.ipynb](GEARS/make_fig/report_bar_charts.ipynb) | Baseline and experiment comparisons |
| [GEARS/make_fig/report_result_withss.ipynb](GEARS/make_fig/report_result_withss.ipynb) | Class-specific errors and amplitude trend recovery |
| [GEARS/make_fig/unified_results/](GEARS/make_fig/unified_results/) | Shared unified evaluation statistics |
| [processed_data/README.md](processed_data/README.md) | Processed data documentation and loading examples |

Experiment code is located in `GEARS/additive_residual/`, `GEARS/new_embeddings/`, `GEARS/LCD_try/`, and `GEARS/combine_all/`.

## Usage

Plotting requires NumPy, pandas, Matplotlib, and Jupyter. Open the corresponding notebook and run its cells in order to read existing statistics without retraining.

When using the [processed data package](processed_data/processed_data.zip), extract it and set `RESULTS_DIR` in the plotting cells to its `evaluation/unified_results` directory. The package excludes residual training caches and model weights. Model dependencies are listed in [GEARS/requirements.txt](GEARS/requirements.txt).

## Sources and Project Contributions

The Norman dataset, GEARS model and official code, GenePT, and DepMap are prior work. This project contributes additive baseline extensions, residual prediction, external representation processing and fusion, State/iterative experiments, and unified evaluation analysis.

- [Norman et al., Science (2019)](https://doi.org/10.1126/science.aax4438)
- [GEARS](https://github.com/snap-stanford/GEARS)
- [GenePT](https://github.com/yiqunchen/GenePT)
- [DepMap](https://depmap.org/portal/)
