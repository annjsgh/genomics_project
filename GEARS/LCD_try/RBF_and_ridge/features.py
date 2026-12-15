"""Frozen, unchanged LCD MLP-state inputs for classical residual readouts."""
import sys
sys.dont_write_bytecode = True
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
LCD = HERE.parent
sys.path.insert(0, str(LCD))
import shared as lcd
from interaction_models import symmetric_features
sys.path.pop(0)
os.environ["MPLCONFIGDIR"] = str(HERE / "matplotlib_cache")

SEEDS = [1, 2, 3, 4, 5]
METHODS = ["ridge", "kernel_ridge"]
VIEWS = ["state", "pair"]
ALPHAS = {"ridge": [.001, .01, .1, 1., 10., 100., 1000.],
          "kernel_ridge": [.01, .1, 1., 10.]}
GAMMA_FACTORS = [.1, 1., 10.]


def encoder_for(seed):
    lcd.assert_locked()
    rows = pd.read_csv(LCD / "selected_configs.csv")
    row = rows.loc[rows.seed.eq(seed) & rows.model.eq("mlp_state")]
    if len(row) != 1:
        raise ValueError("Expected one existing main MLP-state encoder per split")
    row = row.iloc[0]
    root = LCD / row.checkpoint_root
    info = lcd.read_json(root / "run_info.json")
    if lcd.digest(root / "checkpoint.pt") != info["checkpoint_sha256"]:
        raise ValueError("Existing MLP-state checkpoint changed")
    cp = torch.load(root / "checkpoint.pt", map_location="cpu", weights_only=True)
    if cp["config"]["family"] != "mlp_state" or cp["config"]["steps"] != 1:
        raise ValueError("Expected the noniterative state encoder")
    train, _, manifest = lcd.training_data(seed)
    if cp["scaling"] != lcd.fit_scaling(train) or info["fit_file_hashes"] != manifest["fit_file_hashes"]:
        raise ValueError("Encoder scaling or training split changed")
    model = lcd.model_for(cp["config"], cp["n_genes"])
    model.load_state_dict(cp["state_dict"])
    model.requires_grad_(False)
    model.eval()
    return dict(model=model, scaling=cp["scaling"], checkpoint=str(root / "checkpoint.pt"),
                checkpoint_sha256=info["checkpoint_sha256"], config=cp["config"])


def extract(data, bundle):
    # These are exactly the inputs of the existing state model's update MLP.
    x, tokens = lcd.inputs(data, bundle["scaling"], "cpu")
    with torch.no_grad():
        z0 = bundle["model"].encoder(x)
        pair = bundle["model"].interaction(symmetric_features(tokens))
    pair = pair.numpy().astype(np.float64)
    state = np.concatenate([z0.numpy().astype(np.float64), pair], axis=1)
    if not np.isfinite(state).all():
        raise ValueError("Nonfinite frozen features")
    return dict(state=state, pair=pair)


def snapshot():
    hashes = lcd.source_snapshot(SEEDS)
    paths = [LCD / "experiment.json", LCD / "selected_configs.csv", LCD / "validation_trials.csv",
             LCD / "report_results/per_condition_metrics.csv", LCD / "shared.py", LCD / "interaction_models.py"]
    for seed in SEEDS:
        bundle = encoder_for(seed)
        paths.extend([Path(bundle["checkpoint"]), Path(bundle["checkpoint"]).with_name("run_info.json")])
        for method in METHODS:
            root = lcd.LEGACY / "results" / method / f"seed{seed}"
            info = lcd.read_json(root / "run_info.json")
            manifest = lcd.read_json(lcd.LEGACY / f"cache/seed{seed}/manifest.json")
            if info["fit_file_hashes"] != manifest["fit_file_hashes"] or lcd.digest(root / info["checkpoint"]) != info["checkpoint_sha256"]:
                raise ValueError("Original Ridge/RBF reference is stale")
            paths.extend([root / "run_info.json", root / info["checkpoint"]])
    hashes.update({str(p.resolve()): lcd.digest(p) for p in paths})
    return hashes


def assert_locked(root=HERE):
    info = lcd.read_json(root / "experiment.json")
    if not info.get("selection_locked"):
        raise ValueError("Test evaluation blocked: all readouts must be locked")
    for name, expected in info["locked_artifacts"].items():
        if lcd.digest(root / name) != expected:
            raise ValueError(f"Locked artifact changed: {name}")
