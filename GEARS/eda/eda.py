"""Minimal EDA for the local Norman dataset. Run: python GEARS/eda/eda.py"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Save figures without opening GUI windows.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse


HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "demo/data/norman/perturb_processed.h5ad"
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)

# 1. Load the data and preview five cells with their condition labels.
# X is the supplied processed expression matrix; counts contains count values.
adata = sc.read_h5ad(DATA)
print(f"Cells: {adata.n_obs:,}; genes: {adata.n_vars:,}; "
      f"conditions: {adata.obs['condition'].nunique()}")

# Choose five highly expressed genes so the preview is not mostly zeros.
gene_idx = np.argsort(np.asarray(adata.X.mean(axis=0)).ravel())[-5:][::-1]
values = adata.X[:5, gene_idx]
if sparse.issparse(values):
    values = values.toarray()
preview = pd.DataFrame(values, index=adata.obs_names[:5],
                       columns=adata.var['gene_name'].iloc[gene_idx].to_numpy())
preview.insert(0, "condition", adata.obs['condition'].iloc[:5].to_numpy())
print("\nFive cells: condition and processed expression")
print(preview.round(3).to_string())
preview.to_csv(OUT / "cell_preview.csv")

# 2. Label distribution: include every observed perturbation condition.
label_counts = adata.obs['condition'].value_counts()
label_counts = label_counts[label_counts > 0]
label_counts.to_csv(OUT / "condition_counts.csv", header=["n_cells"])
# fig, ax = plt.subplots(figsize=(32, 6))
# label_counts.plot.bar(ax=ax, width=0.9, color="steelblue")
# ax.set(xlabel="Perturbation condition", ylabel="Number of cells",
#        title="Cells per condition")
# ax.tick_params(axis="x", labelsize=5)
# fig.tight_layout()
# fig.savefig(OUT / "label_distribution.png", dpi=200)
# plt.close(fig)

fig, ax = plt.subplots(figsize=(6, 4))

ax.hist(
    label_counts.values,
    bins=30,
    color="steelblue",
    edgecolor="white"
)

ax.set(
    xlabel="Number of cells per condition",
    ylabel="Number of conditions",
    title="Distribution of perturbation conditions"
)

fig.tight_layout()
fig.savefig(OUT / "label_distribution_compact.png", dpi=200)
plt.close(fig)

# 3. Feature distribution: number of genes with count > 0 in each cell.
# These are genes retained in this file, not all genes in the original assay.
counts = adata.layers['counts']
if sparse.issparse(counts):
    n_genes = np.asarray((counts > 0).sum(axis=1)).ravel()
else:
    n_genes = np.count_nonzero(counts > 0, axis=1)
pd.Series(n_genes, index=adata.obs_names, name="n_genes_detected").to_csv(
    OUT / "genes_per_cell.csv")
print("\nDetected genes per cell:")
print(pd.Series(n_genes).describe().round(1).to_string())
fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(n_genes, bins=50, color="steelblue", edgecolor="white")
ax.set(xlabel="Detected genes per cell (count > 0)", ylabel="Number of cells",
       title="Distribution of detected genes")
fig.tight_layout()
fig.savefig(OUT / "feature_distribution.png", dpi=200)
plt.close(fig)


# 4. Condition-mean PCA
# Each point represents the mean expression profile of one
# perturbation condition, rather than one individual cell.

# Classify each condition as Control, Single, or Double.
conditions = adata.obs["condition"].astype(str)

condition_names = conditions.unique()

condition_types = {}
for condition in condition_names:
    n_targets = sum(
        gene != "ctrl"
        for gene in condition.split("+")
    )

    if n_targets == 0:
        condition_types[condition] = "Control"
    elif n_targets == 1:
        condition_types[condition] = "Single"
    elif n_targets == 2:
        condition_types[condition] = "Double"
    else:
        raise ValueError(f"Unexpected condition: {condition}")

# Compute the mean expression vector for each condition.
# Use the supplied processed expression matrix (adata.X).
mean_expressions = []
n_cells_per_condition = []

for condition in condition_names:
    mask = (conditions.to_numpy() == condition)
    X_condition = adata.X[mask]

    mean_expression = np.asarray(
        X_condition.mean(axis=0)
    ).ravel()

    mean_expressions.append(mean_expression)
    n_cells_per_condition.append(mask.sum())

mean_expressions = np.vstack(mean_expressions)

print("Condition-mean expression matrix:", mean_expressions.shape)
print("Number of conditions:", len(condition_names))

# PCA on condition-level mean expression profiles.
# Each condition receives equal weight.
from sklearn.decomposition import PCA

pca = PCA(n_components=2, svd_solver="full")
pc = pca.fit_transform(mean_expressions)
variance = pca.explained_variance_ratio_ * 100

# Prepare plotting metadata.
plot_df = pd.DataFrame({
    "condition": condition_names,
    "type": [condition_types[c] for c in condition_names],
    "n_cells": n_cells_per_condition,
    "PC1": pc[:, 0],
    "PC2": pc[:, 1]
})

colors = {
    "Control": "#666666",
    "Single": "#377eb8",
    "Double": "#e41a1c"
}

# Plot condition-level PCA.
fig, ax = plt.subplots(figsize=(7, 5))

for label in ["Control", "Single", "Double"]:
    subset = plot_df[plot_df["type"] == label]

    ax.scatter(
        subset["PC1"],
        subset["PC2"],
        color=colors[label],
        label=f"{label} (n={len(subset)})",
        s=24,
        alpha=0.75,
        linewidths=0
    )

# Highlight a few conditions farthest from the PCA center.
# These are exploratory labels, not confirmed biological outliers.
distances = np.sqrt(pc[:, 0]**2 + pc[:, 1]**2)
top_indices = np.argsort(distances)[-5:]

for idx in top_indices:
    ax.annotate(
        condition_names[idx],
        (pc[idx, 0], pc[idx, 1]),
        xytext=(5, 5),
        textcoords="offset points",
        fontsize=7
    )

ax.set(
    xlabel=f"PC1 ({variance[0]:.2f}%)",
    ylabel=f"PC2 ({variance[1]:.2f}%)",
    title="PCA of mean expression by perturbation condition"
)

ax.legend(title="Perturbation type", fontsize=9)
fig.tight_layout()

fig.savefig(
    OUT / "condition_mean_pca.png",
    dpi=200,
    bbox_inches="tight"
)
plt.close(fig)

# Save PCA coordinates for further analysis.
plot_df.to_csv(OUT / "condition_mean_pca.csv", index=False)

print(f"\nPC1/PC2 explained variance: {variance.round(2)}%")
print(f"Outputs saved to: {OUT}")
