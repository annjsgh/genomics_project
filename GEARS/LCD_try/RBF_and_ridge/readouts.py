"""Same classical grids and validation-MSE selection as the original residual baselines."""
import pickle
import time

import numpy as np
import pandas as pd
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import ALPHAS, GAMMA_FACTORS, lcd


def candidates(method, dimension):
    if method == "ridge":
        return [dict(alpha=a) for a in ALPHAS[method]]
    return [dict(alpha=a, gamma=g / dimension) for a in ALPHAS[method] for g in GAMMA_FACTORS]


def predict(root, features):
    with (root / "checkpoint.pkl").open("rb") as f:
        cp = pickle.load(f)
    result = (np.zeros((len(features), cp["n_genes"]), dtype=np.float64) if cp["estimator"] is None
              else cp["estimator"].predict(features))
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite residual prediction")
    return result


def fit(root, method, x, y, vx, vy, de):
    if (root / "run_info.json").exists():
        info = lcd.read_json(root / "run_info.json")
        if lcd.digest(root / "checkpoint.pkl") != info["checkpoint_sha256"]:
            raise ValueError("Saved readout changed")
        return info
    root.mkdir(parents=True, exist_ok=True)
    mse = lambda a, b: float(np.mean((a - b) ** 2))
    best = mse(np.zeros_like(vy), vy)
    selected, estimator = "zero", None
    history = [dict(candidate="zero", train_residual_mse=mse(np.zeros_like(y), y),
                    val_residual_mse=best, val_top20_de_mse=float(np.take_along_axis(vy**2, de, axis=1).mean()),
                    fit_seconds=0.)]
    started = time.perf_counter()
    for params in candidates(method, x.shape[1]):
        tick = time.perf_counter()
        model = make_pipeline(StandardScaler(), Ridge(solver="cholesky", **params) if method == "ridge"
                              else KernelRidge(kernel="rbf", **params))
        model.fit(x, y)
        p, q = model.predict(x), model.predict(vx)
        score = mse(q, vy)
        name = ",".join(f"{k}={v:g}" for k,v in params.items())
        history.append(dict(candidate=name, train_residual_mse=mse(p, y), val_residual_mse=score,
            val_top20_de_mse=float(np.take_along_axis((q-vy)**2, de, axis=1).mean()),
            fit_seconds=time.perf_counter()-tick, **params))
        if score < best:
            best, selected, estimator = score, name, model
    with (root / "checkpoint.pkl").open("xb") as f:
        pickle.dump(dict(estimator=estimator, n_genes=y.shape[1], input_dim=x.shape[1]), f)
    pd.DataFrame(history).to_csv(root / "training_history.csv", index=False)
    (root / "train.log").write_text(pd.DataFrame(history).to_string(index=False)+"\n", encoding="utf-8")
    info = dict(status="trained", method=method, best_candidate=selected,
        best_val_residual_mse=best, candidates_tried=len(history), input_dim=x.shape[1],
        checkpoint_sha256=lcd.digest(root / "checkpoint.pkl"), elapsed_seconds=time.perf_counter()-started,
        selection="minimum validation all-gene residual MSE; zero correction included",
        test_labels_accessed_during_fit=False, frozen_gears=True, frozen_encoder=True,
        frozen_interaction_projection=True, no_encoder_retraining=True)
    lcd.dump(root / "run_info.json", info)
    return info
