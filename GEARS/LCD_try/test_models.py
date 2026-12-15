"""Structural checks for symmetric latent interaction residual predictors."""
import unittest

import torch

from interaction_models import LatentInteraction, symmetric_features


class LatentInteractionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.delta = torch.randn(5, 19)
        self.tokens = torch.randn(5, 2, 64)

    def test_zero_initialization_shapes_and_parameter_scope(self):
        for latent_dim in [32, 64]:
            for iterative in [False, True]:
                model = LatentInteraction(19, latent_dim=latent_dim, iterative=iterative)
                prediction = model(self.delta, self.tokens)
                self.assertEqual(prediction.shape, self.delta.shape)
                torch.testing.assert_close(prediction, torch.zeros_like(prediction), atol=0, rtol=0)
                self.assertIsNone(model.decoder.bias)
                self.assertEqual(set(name.split('.')[0] for name, _ in model.named_parameters()),
                                 {'encoder', 'interaction', 'update', 'decoder'})

    def test_nonzero_heads_and_features_are_exchange_invariant(self):
        torch.testing.assert_close(symmetric_features(self.tokens), symmetric_features(self.tokens.flip(1)),
                                   atol=0, rtol=0)
        for steps in [2, 3]:
            for iterative in [False, True]:
                model = LatentInteraction(19, steps=steps, iterative=iterative).eval()
                with torch.no_grad():
                    model.decoder.weight.normal_()
                    a, b = model(self.delta, self.tokens), model(self.delta, self.tokens.flip(1))
                self.assertGreater(a.abs().sum().item(), 0)
                torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-6)

    def test_zero_displacement_always_gives_zero_residual(self):
        for iterative in [False, True]:
            model = LatentInteraction(19, eta=0, iterative=iterative)
            with torch.no_grad():
                model.decoder.weight.normal_()
            output = model(self.delta, self.tokens)
            torch.testing.assert_close(output, torch.zeros_like(output), atol=0, rtol=0)

    def test_recurrence_uses_one_shared_update_module(self):
        for steps in [2, 3]:
            model = LatentInteraction(19, steps=steps, eta=.5)
            calls = []
            hook = model.update.register_forward_hook(lambda module, args, out: calls.append(id(module)))
            change = model.latent_change(self.delta, self.tokens)
            hook.remove()
            self.assertEqual(calls, [id(model.update)] * steps)
            z0 = model.encoder(self.delta)
            pair = model.interaction(symmetric_features(self.tokens))
            z = z0
            for _ in range(steps):
                z = z + .5 * model.update(torch.cat([z, pair], dim=-1))
            torch.testing.assert_close(change, z - z0, atol=0, rtol=0)

    def test_state_ablation_is_one_pass_without_recurrence(self):
        model = LatentInteraction(19, steps=3, eta=1., iterative=False)
        calls = []
        hook = model.update.register_forward_hook(lambda module, args, out: calls.append(1))
        change = model.latent_change(self.delta, self.tokens)
        hook.remove()
        self.assertEqual(len(calls), 1)
        z0 = model.encoder(self.delta)
        pair = model.interaction(symmetric_features(self.tokens))
        torch.testing.assert_close(change, model.update(torch.cat([z0, pair], dim=-1)), atol=0, rtol=0)

    def test_encoder_and_update_receive_gradients_after_decoder_warmup(self):
        for iterative in [False, True]:
            torch.manual_seed(17)
            model = LatentInteraction(19, iterative=iterative)
            optimizer = torch.optim.SGD(model.parameters(), lr=.1)
            target = torch.randn_like(self.delta)
            loss = (model(self.delta, self.tokens) - target).square().mean()
            loss.backward()
            self.assertGreater(model.decoder.weight.grad.abs().sum().item(), 0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            (model(self.delta, self.tokens) - target).square().mean().backward()
            for module in [model.encoder, model.interaction, model.update, model.decoder]:
                gradient = sum(p.grad.abs().sum().item() for p in module.parameters() if p.grad is not None)
                self.assertGreater(gradient, 0)

    def test_invalid_dimensions_and_shapes_fail_explicitly(self):
        with self.assertRaises(ValueError):
            LatentInteraction(19, steps=0)
        with self.assertRaises(ValueError):
            LatentInteraction(19, eta=float('inf'))
        with self.assertRaises(ValueError):
            symmetric_features(torch.zeros(5, 3, 64))
        with self.assertRaises(ValueError):
            LatentInteraction(19)(torch.zeros(5, 20), self.tokens)
        with self.assertRaises(ValueError):
            LatentInteraction(19)(self.delta, torch.zeros(5, 2, 63))


if __name__ == '__main__':
    torch.set_num_threads(4)
    unittest.main(verbosity=2)
