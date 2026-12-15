"""Small latent interaction heads; GEARS is used only through frozen input tokens."""
import math

import torch
from torch import nn


def symmetric_features(tokens):
    """Permutation-invariant features for two pre-sum perturbation embeddings."""
    if tokens.ndim != 3 or tokens.shape[1] != 2:
        raise ValueError("Expected tokens with shape [batch, 2, token_dim]")
    a, b = tokens[:, 0], tokens[:, 1]
    return torch.cat([a + b, a * b, (a - b).abs()], dim=-1)


class LatentInteraction(nn.Module):
    """Decode an iterative latent displacement, or a one-pass state-conditioned update.

    Inputs should be normalized with statistics fitted on the training partition.
    The bias-free decoder guarantees zero expression correction for zero latent
    displacement throughout training, not only at initialization.
    """

    def __init__(self, n_genes, token_dim=64, latent_dim=32, steps=2, eta=.5,
                 hidden_dim=64, dropout=0., iterative=True):
        super().__init__()
        if min(n_genes, token_dim, latent_dim, hidden_dim) < 1:
            raise ValueError("Model dimensions must be positive")
        if not isinstance(steps, int) or steps < 1:
            raise ValueError("steps must be a positive integer")
        if not math.isfinite(eta) or eta < 0:
            raise ValueError("eta must be finite and nonnegative")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must lie in [0, 1)")
        self.n_genes, self.token_dim, self.latent_dim = n_genes, token_dim, latent_dim
        self.steps, self.eta, self.iterative = steps, eta, iterative
        self.encoder = nn.Sequential(nn.Linear(n_genes, latent_dim), nn.GELU())
        self.interaction = nn.Sequential(nn.Linear(3 * token_dim, latent_dim), nn.GELU())
        self.update = nn.Sequential(nn.Linear(2 * latent_dim, hidden_dim), nn.GELU(),
                                    nn.Dropout(dropout), nn.Linear(hidden_dim, latent_dim))
        self.decoder = nn.Linear(latent_dim, n_genes, bias=False)
        nn.init.zeros_(self.decoder.weight)

    def latent_change(self, additive_delta, tokens):
        if additive_delta.ndim != 2 or additive_delta.shape[1] != self.n_genes:
            raise ValueError("Expected additive_delta with shape [batch, n_genes]")
        if tokens.shape != (len(additive_delta), 2, self.token_dim):
            raise ValueError("Expected tokens with shape [batch, 2, token_dim]")
        z0 = self.encoder(additive_delta)
        pair = self.interaction(symmetric_features(tokens))
        if not self.iterative:
            return self.eta * self.update(torch.cat([z0, pair], dim=-1))
        z = z0
        for _ in range(self.steps):
            z = z + self.eta * self.update(torch.cat([z, pair], dim=-1))
        return z - z0

    def forward(self, additive_delta, tokens):
        return self.decoder(self.latent_change(additive_delta, tokens))
