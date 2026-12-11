"""Check trained adapters against actual per-cell batched GEARS computations."""
import json
import numpy as np
import torch

from GEARS.interim_try.test_trans.run_experiments import (HERE, GEARS_Model, build_model, load_inputs,
                             make_batch, predict, METHODS)


def main():
    torch.set_num_threads(4)
    device = "cuda:0"
    config, state, splits, data = load_inputs(device)
    baseline = GEARS_Model(config).to(device)
    baseline.load_state_dict(state)
    baseline.eval()
    # Nontrivial blocks cross batch boundaries; include single and double targets.
    candidates = [list(data["conditions"]).index(p) for p in splits["train"] if p != "ctrl"]
    ids = [candidates[0]] * 6 + [candidates[1]] * 5 + [candidates[2]] * 3
    unique = np.array(list(dict.fromkeys(ids)))
    batch_size = 4
    result = {}
    for method in METHODS:
        path = HERE / "results" / method / "checkpoint.pt"
        if not path.exists():
            continue
        saved = torch.load(path, map_location=device, weights_only=False)
        saved["config"]["device"] = device
        model = build_model(saved["config"], saved["state_dict"], method,
                            basis=saved["basis"]).eval()
        actual = []
        with torch.no_grad():
            for j in range(0, len(ids), batch_size):
                batch = make_batch(ids[j:j + batch_size], data, device, prefix=False)
                # Unequal basal inputs test that control pairing cancels in deltas.
                batch.x += torch.linspace(-0.1, 0.1, batch.x.numel(), device=device).reshape_as(batch.x)
                actual.extend((model(batch) - baseline(batch)).cpu().numpy())
        actual = np.asarray(actual)
        first = predict(model, unique, data, device, first=True) - predict(baseline, unique, data, device, first=True)
        later = predict(model, unique, data, device) - predict(baseline, unique, data, device)
        reconstructed = []
        observed = []
        for k, i in enumerate(unique):
            positions = np.flatnonzero(np.asarray(ids) == i)
            weight = np.mean(positions % batch_size == 0)
            reconstructed.append(weight * first[k] + (1 - weight) * later[k])
            observed.append(actual[positions].mean(0))
        error = float(np.max(np.abs(np.asarray(reconstructed) - np.asarray(observed))))
        np.testing.assert_allclose(reconstructed, observed, atol=3e-6, rtol=1e-4)
        frozen = all(not p.requires_grad for name, p in model.named_parameters()
                     if not name.startswith("adapter."))
        assert frozen
        model.train()
        assert not any(m.training for m in model.modules()
                       if isinstance(m, torch.nn.BatchNorm1d))
        model.eval()
        # Token permutation invariance must also hold after training.
        test_batch = make_batch(unique, data, device)
        with torch.no_grad():
            before = model(test_batch).cpu().numpy()
            test_batch.pert_idx = [list(reversed(p)) for p in test_batch.pert_idx]
            after = model(test_batch).cpu().numpy()
        np.testing.assert_allclose(before, after, atol=3e-6, rtol=1e-5)
        result[method] = dict(passed=True, paired_delta_max_error=error,
                              permutation_max_error=float(np.max(np.abs(before - after))),
                              frozen_backbone=True, frozen_batchnorm=True)
    (HERE / "verification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
