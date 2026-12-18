"""GenePT embedding EDA: print and save one table; no model changes."""
from pathlib import Path
import pickle

import h5py
import numpy as np
import pandas as pd
import torch

BASE = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent

# Count observed perturbation targets only, excluding ctrl.
with h5py.File(BASE / "demo/data/norman/perturb_processed.h5ad", "r") as f:
    codes = np.unique(f["obs/condition"][:])
    conditions = f["obs/__categories/condition"].asstr()[:][codes[codes >= 0]]
genes = sorted({g for c in conditions for g in c.split("+") if g != "ctrl"})

path = (BASE / "embeddings/GenePT_emebdding_v2/GenePT_emebdding_v2"
        / "GenePT_gene_embedding_ada_text.pickle")
with path.open("rb") as f:
    embeddings = pickle.load(f)
matched = sorted(set(genes) & set(embeddings))
missing = sorted(set(genes) - set(matched))
if not matched:
    raise ValueError("No Norman perturbation genes matched GenePT")
dimensions = sorted({len(v) for v in embeddings.values()})
if len(dimensions) != 1:
    raise ValueError(f"Inconsistent GenePT dimensions: {dimensions}")
x = np.asarray([embeddings[g] for g in matched], dtype=np.float32)
invalid = ~np.isfinite(x)

# Validate before projection; do not treat missing vectors as matched genes.
output_shape = "Skipped: nonfinite input"
if not invalid.any():
    torch.manual_seed(0)
    with torch.no_grad():
        projected = torch.nn.Linear(x.shape[1], 64)(torch.from_numpy(x))
    output_shape = str(tuple(projected.shape))

table = pd.DataFrame({"Metric": [
    "Norman perturbation genes", "GenePT genes", "Matched genes", "Coverage (%)",
    "Unmatched genes", "Input dimension", "Projection (untrained)",
    "NaN values (matched genes)", "Inf values (matched genes)",
    "Matched genes with nonfinite values", "Projection output shape",
], "Value": [
    len(genes), len(embeddings), len(matched), round(100 * len(matched) / len(genes), 2),
    ", ".join(missing) or "None", dimensions[0], f"Linear({dimensions[0]}, 64)",
    int(np.isnan(x).sum()), int(np.isinf(x).sum()), int(invalid.any(axis=1).sum()),
    output_shape,
]})
print(table.to_string(index=False))
table.to_csv(OUT / "genept_eda.csv", index=False)
