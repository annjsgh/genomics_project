"""DepMap embedding EDA: print and save one table; no model changes."""
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

BASE = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent

# Read observed condition labels without loading the expression matrix.
with h5py.File(BASE / "demo/data/norman/perturb_processed.h5ad", "r") as f:
    codes = np.unique(f["obs/condition"][:])
    conditions = f["obs/__categories/condition"].asstr()[:][codes[codes >= 0]]
genes = sorted({g for c in conditions for g in c.split("+") if g != "ctrl"})

# The source is cell lines × genes; each gene embedding contains scores across cell lines.
data = pd.read_csv(BASE / "embeddings/DepMap/CRISPRGeneEffect.csv", index_col=0)
data.columns = data.columns.str.replace(r" \(\d+\)$", "", regex=True)
if data.columns.duplicated().any():
    raise ValueError("Duplicate DepMap gene symbols need to be resolved first")
matched = sorted(set(genes) & set(data.columns))
missing = sorted(set(genes) - set(matched))
x = data[matched].T.to_numpy(dtype=np.float32)
if not len(matched):
    raise ValueError("No Norman perturbation genes matched DepMap")

# For this EDA, impute NaN/Inf using each gene's mean across other cell lines; use 0 for entirely missing genes.
invalid = ~np.isfinite(x)
valid_count = (~invalid).sum(axis=1, keepdims=True)
mean = np.divide(np.where(invalid, 0, x).sum(axis=1, keepdims=True),
                 valid_count, out=np.zeros((len(matched), 1), dtype=np.float32),
                 where=valid_count > 0)
clean = np.where(invalid, mean, x)

# Check projection dimensions only; randomly initialized projections have no predictive meaning before model training.
torch.manual_seed(0)
with torch.no_grad():
    projected = torch.nn.Linear(clean.shape[1], 64)(torch.from_numpy(clean))

table = pd.DataFrame({"Metric": [
    "Norman perturbation genes", "DepMap genes", "Matched genes", "Coverage (%)",
    "Unmatched genes", "Input dimension (cell lines)", "Projection (untrained)",
    "NaN scores (matched genes)", "Inf scores (matched genes)",
    "All-nonfinite matched genes", "Imputation", "Nonfinite scores after imputation",
    "Projection output shape", "Intervention limitation",
], "Value": [
    len(genes), data.shape[1], len(matched), round(100 * len(matched) / len(genes), 2),
    ", ".join(missing) or "None", x.shape[1], f"Linear({x.shape[1]}, 64)",
    int(np.isnan(x).sum()), int(np.isinf(x).sum()), int((valid_count == 0).sum()),
    "Within-gene mean across cell lines; all missing -> 0",
    int((~np.isfinite(clean)).sum()), str(tuple(projected.shape)),
    "Norman: CRISPRa; DepMap: CRISPR knockout (report limitation)",
]})
print(table.to_string(index=False))
table.to_csv(OUT / "depmap_eda.csv", index=False)
