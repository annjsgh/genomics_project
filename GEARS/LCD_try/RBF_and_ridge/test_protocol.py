"""Verify identical frozen MLP-state inputs and unchanged selection conventions."""
import sys
sys.dont_write_bytecode=True
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import features
import readouts
import run_all


class ReadoutProtocolTests(unittest.TestCase):
    def test_features_match_exact_mlp_update_inputs_and_are_frozen(self):
        for seed in features.SEEDS:
            train,val,_=features.lcd.training_data(seed)
            bundle=features.encoder_for(seed)
            captured=[]
            hook=bundle["model"].update.register_forward_pre_hook(
                lambda module,args:captured.append(args[0].detach().cpu().numpy().astype(np.float64)))
            with torch.no_grad():
                bundle["model"](*features.lcd.inputs(val,bundle["scaling"],"cpu"))
            hook.remove()
            x=features.extract(val,bundle)
            self.assertEqual(len(captured),1)
            np.testing.assert_array_equal(x["state"],captured[0])
            np.testing.assert_array_equal(x["pair"],captured[0][:,bundle["config"]["latent_dim"]:])
            self.assertFalse(any(p.requires_grad for p in bundle["model"].parameters()))
            self.assertFalse(bundle["model"].training)

    def test_features_ignore_truth_and_preserve_gene_exchange(self):
        train,_,_=features.lcd.training_data(1)
        bundle=features.encoder_for(1)
        original=features.extract(train,bundle)
        altered=dict(train,truth_mean=np.full_like(train["truth_mean"],1e8),
                     residual=np.full_like(train["residual"],-1e8),
                     pair_embeddings=train["pair_embeddings"][:,::-1].copy())
        actual=features.extract(altered,bundle)
        for view in features.VIEWS:
            np.testing.assert_array_equal(original[view],actual[view])

    def test_training_loader_never_opens_test_features_or_truth(self):
        actual=features.lcd.existing.load_npz
        def guarded(path):
            self.assertIn(Path(path).name,["train.npz","val.npz"])
            return actual(path)
        with patch.object(features.lcd.existing,"load_npz",side_effect=guarded):
            features.encoder_for(1)
            features.lcd.training_data(1)

    def test_original_regularization_grids(self):
        self.assertEqual([p["alpha"] for p in readouts.candidates("ridge",64)],
                         [.001,.01,.1,1.,10.,100.,1000.])
        grid=readouts.candidates("kernel_ridge",64)
        self.assertEqual(len(grid),12)
        self.assertEqual(sorted(set(p["alpha"] for p in grid)),[.01,.1,1.,10.])
        np.testing.assert_allclose(sorted(set(p["gamma"]*64 for p in grid)),[.1,1.,10.])

    def test_zero_correction_is_selected_by_validation(self):
        x=np.arange(24,dtype=float).reshape(6,4)
        y=np.ones((6,3))
        de=np.tile(np.arange(3),(2,1))
        for method in features.METHODS:
            with tempfile.TemporaryDirectory(dir=features.HERE) as tmp:
                root=Path(tmp)/method
                info=readouts.fit(root,method,x,y,x[:2],-y[:2],de)
                self.assertEqual(info["best_candidate"],"zero")
                np.testing.assert_array_equal(readouts.predict(root,x),np.zeros_like(y))

    def test_readout_scaler_fits_only_training_rows(self):
        rng=np.random.default_rng(3)
        x=rng.normal(size=(12,4))
        weights=rng.normal(size=(4,3))
        y=x@weights
        vx=x[:3]+10
        vy=vx@weights
        with tempfile.TemporaryDirectory(dir=features.HERE) as tmp:
            root=Path(tmp)/"ridge"
            readouts.fit(root,"ridge",x,y,vx,vy,np.tile(np.arange(3),(3,1)))
            with (root/"checkpoint.pkl").open("rb") as f:
                cp=pickle.load(f)
            self.assertIsNotNone(cp["estimator"])
            np.testing.assert_array_equal(cp["estimator"][0].mean_,x.mean(axis=0))

    def test_unlocked_readouts_cannot_open_test_truth(self):
        with tempfile.TemporaryDirectory(dir=features.HERE) as tmp:
            root=Path(tmp)
            features.lcd.dump(root/"experiment.json",dict(selection_locked=False))
            with patch.object(run_all,"assert_locked",side_effect=lambda:features.assert_locked(root)), \
                    patch.object(features.lcd.existing_eval,"test_data") as truth:
                with self.assertRaisesRegex(ValueError,"blocked"):
                    run_all.evaluate()
                truth.assert_not_called()


if __name__=="__main__":
    torch.set_num_threads(4)
    unittest.main(verbosity=2)
