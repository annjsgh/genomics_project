"""Checks for symmetric fusion, preserved additive state and leakage-free inputs."""
import sys
sys.dont_write_bytecode = True
import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiment_data import HERE, SEEDS, FUSIONS, frozen, classical, lcd
from experiment_data import assert_locked, external_features, extract, pair_features
from learn import ResidualMLP


class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        cls.train, cls.val, _ = lcd.training_data(1)
        cls.bundle = frozen.encoder_for(1)
        cls.views = external_features(1,32,32)

    def test_state_is_previous_exact_input(self):
        actual = extract(self.train,self.bundle,self.views)
        np.testing.assert_array_equal(actual["state_only"],frozen.extract(self.train,self.bundle)["state"])
        for fusion,modalities in FUSIONS.items():
            self.assertEqual(actual[fusion].shape[1],actual["state_only"].shape[1]+99*len(modalities))

    def test_gene_exchange_invariance(self):
        swapped = dict(self.train,pair_embeddings=self.train["pair_embeddings"][:,::-1].copy(),
                       conditions=np.array(["+".join(p.split("+")[::-1]) for p in self.train["conditions"]]))
        x,y = extract(self.train,self.bundle,self.views),extract(swapped,self.bundle,self.views)
        for view in x:
            np.testing.assert_array_equal(x[view],y[view])

    def test_no_truth_or_residual_in_inputs(self):
        altered = dict(self.train,truth_mean=np.full_like(self.train["truth_mean"],1e9),
                       residual=np.full_like(self.train["residual"],-1e9))
        x,y = extract(self.train,self.bundle,self.views),extract(altered,self.bundle,self.views)
        for view in x:
            np.testing.assert_array_equal(x[view],y[view])

    def test_train_only_external_fit_all_splits(self):
        for seed in SEEDS:
            views = external_features(seed,32,32)
            self.assertNotIn("ACH-000551",views["depmap"]["cell_lines"])
            self.assertTrue(np.all(views["depmap"]["embeddings"][~views["depmap"]["available"]]==0))

    def test_independent_pca_dimensions(self):
        views = external_features(1,16,8)
        self.assertEqual(views["genept"]["embeddings"].shape[1],16)
        self.assertEqual(views["depmap"]["embeddings"].shape[1],8)
        self.assertEqual(extract(self.train,self.bundle,views)["genept_depmap"].shape[1],64+3*(17+9))

    def test_missingness_flag_is_preserved(self):
        tokens = np.array([[[0.,0.,0.],[2.,3.,1.]]])
        np.testing.assert_array_equal(pair_features(tokens),[[2,3,1,0,0,0,2,3,1]])

    def test_zero_mlp_output_and_original_rbf_grid(self):
        model = ResidualMLP(7,11)
        np.testing.assert_array_equal(model(torch.ones(3,7)).detach().numpy(),np.zeros((3,11)))
        params = classical.candidates("kernel_ridge",100)
        self.assertEqual(len(params),12)
        self.assertEqual({p["alpha"] for p in params},{.01,.1,1.,10.})
        self.assertEqual({p["gamma"] for p in params},{.001,.01,.1})

    def test_test_access_guard_and_original_split(self):
        with patch.object(lcd,"read_json",return_value={"selection_locked":False}):
            with self.assertRaisesRegex(ValueError,"Test evaluation blocked"):
                assert_locked(HERE)
        self.assertFalse(set(self.train["conditions"])&set(self.val["conditions"]))
        test = lcd.existing.load_npz(lcd.LEGACY/"cache/seed1/test.npz")
        self.assertNotIn("truth_mean",test)
        self.assertNotIn("residual",test)
        self.assertFalse(set(test["conditions"])&set(self.train["conditions"]))


if __name__=="__main__":
    unittest.main(verbosity=2)
