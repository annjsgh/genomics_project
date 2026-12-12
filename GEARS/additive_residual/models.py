"""Small permutation-invariant residual heads; no GEARS parameters are present."""
import numpy as np
import torch
from torch import nn


def pair_features(tokens):
    a, b = tokens[:, 0], tokens[:, 1]
    return np.concatenate([a + b, np.abs(a - b), a * b], axis=1)


class MAB(nn.Module):
    def __init__(self, dim=64, heads=4):
        super().__init__()
        self.attention = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))

    def forward(self, query, key):
        attended, _ = self.attention(query, key, key, need_weights=False)
        z = self.norm1(query + attended)
        return self.norm2(z + self.ff(z))


class SetTransformer(nn.Module):
    def __init__(self, genes, dim=64):
        super().__init__()
        self.sab, self.pma = MAB(dim), MAB(dim)
        self.seed = nn.Parameter(torch.randn(1, 1, dim) * .02)
        self.head = nn.Linear(dim, genes)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, tokens):
        z = self.sab(tokens, tokens)
        return self.head(self.pma(self.seed.expand(len(z), -1, -1), z).squeeze(1))


class PairMLP(nn.Module):
    def __init__(self, genes, dim=64):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(dim * 3, dim), nn.GELU(), nn.Linear(dim, dim), nn.GELU())
        self.head = nn.Linear(dim, genes)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, tokens):
        a, b = tokens[:, 0], tokens[:, 1]
        return self.head(self.body(torch.cat([a + b, (a - b).abs(), a * b], dim=1)))


class Bilinear(nn.Module):
    def __init__(self, genes, dim=64, rank=16):
        super().__init__()
        self.left, self.right = nn.Linear(dim, rank, bias=False), nn.Linear(dim, rank, bias=False)
        self.head = nn.Linear(rank, genes)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, tokens):
        a, b = tokens[:, 0], tokens[:, 1]
        z = (self.left(a) * self.right(b) + self.left(b) * self.right(a)) / 2
        return self.head(z)


def neural_model(method, genes, dim=64):
    return {"set_transformer": SetTransformer, "mlp": PairMLP, "bilinear": Bilinear}[method](genes, dim)


def neural_residual(checkpoint, tokens, device):
    model = neural_model(checkpoint["method"], checkpoint["n_genes"], checkpoint["dim"]).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    standardized = (tokens - checkpoint["input_mean"]) / checkpoint["input_scale"]
    with torch.no_grad():
        return model(torch.as_tensor(standardized, dtype=torch.float32, device=device)).cpu().numpy().astype(np.float64)
