"""Store the fitted Ridge predictor as X_centered.T @ dual rather than dense coefficients."""
import pickle

import numpy as np
from scipy.linalg import solve


class CompactRidge:
    def __init__(self, scaler, basis, dual, intercept):
        self.scaler, self.basis, self.dual, self.intercept = scaler, basis, dual, intercept

    def predict(self, x):
        return (self.scaler.transform(x) @ self.basis.T) @ self.dual + self.intercept


def compact_checkpoint(root, x, y, validation_x):
    path = root / "checkpoint.pkl"
    with path.open("rb") as f:
        checkpoint = pickle.load(f)
    model = checkpoint["estimator"]
    if model is None or isinstance(model, CompactRidge):
        return None
    scaler, ridge = model[0], model[1]
    scaled = scaler.transform(x)
    basis = scaled - scaled.mean(axis=0)
    kernel = basis @ basis.T
    kernel.flat[::len(kernel) + 1] += ridge.alpha
    dual = solve(kernel, y - y.mean(axis=0), assume_a="pos")
    compact = CompactRidge(scaler, basis, dual, ridge.intercept_)
    error = 0.0
    for inputs in [x, validation_x]:
        expected, actual = model.predict(inputs), compact.predict(inputs)
        np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-11)
        error = max(error, float(np.max(np.abs(actual - expected))))
    previous_size = path.stat().st_size
    checkpoint["estimator"] = compact
    temporary = root / "checkpoint.compact.tmp"
    with temporary.open("xb") as f:
        pickle.dump(checkpoint, f)
    temporary.replace(path)
    return dict(old_bytes=previous_size, new_bytes=path.stat().st_size, max_prediction_error=error)


if __name__ == "__main__":
    import argparse
    import pandas as pd
    from threadpoolctl import threadpool_limits
    from search_core import HERE, fusion, sliced_views
    # Keep pickle references independent of whether this file is the entry point.
    from compact_ridge import compact_checkpoint as convert
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", default="grid_search")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
    args = parser.parse_args()
    run = HERE / args.run_name
    logs = []
    for seed in args.seeds:
        train, val, _ = fusion.legacy_common.training_data(seed)
        for path in sorted((run / "trials").glob(f"*/*/ridge/seed{seed}/run_info.json")):
            if fusion.read_json(run / "search.json")["selection_locked"]:
                raise ValueError("Storage conversion must finish before selection is locked")
            info = fusion.read_json(path)
            if "validation_row" not in info:
                continue
            view = sliced_views(run, seed, info["genept_dim"], info["depmap_dim"])
            x = fusion.legacy_models.pair_features(fusion.fused_tokens(train, view, info["fusion"]))
            v = fusion.legacy_models.pair_features(fusion.fused_tokens(val, view, info["fusion"]))
            with threadpool_limits(limits=1):
                result = convert(path.parent, x, train["residual"], v)
            if result:
                info.update(compact_ridge=True, checkpoint_sha256=fusion.digest(path.parent / "checkpoint.pkl"))
                fusion.dump(path, info)
                logs.append(dict(path=str(path.parent.relative_to(run)), **result))
        print(f"Storage conversion complete: seed{seed}", flush=True)
    pd.DataFrame(logs).to_csv(run / "ridge_storage_conversion.csv", index=False)
    print(f"Converted {len(logs)} checkpoints; saved {sum(r['old_bytes']-r['new_bytes'] for r in logs)/1024**3:.2f} GB", flush=True)
