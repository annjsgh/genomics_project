"""residual_sum residual adapter."""
import torch
from torch import nn

class Adapter(nn.Module):
    """One SAB, sum pooling and a zero-initialized residual readout."""

    def __init__(self, hidden_size=64):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size)
        self.attention = nn.MultiheadAttention(hidden_size, 4, dropout=0,
                                               batch_first=True)
        self.norm2 = nn.LayerNorm(hidden_size)
        self.feed_forward = nn.Sequential(nn.Linear(hidden_size, hidden_size),
                                          nn.GELU(),
                                          nn.Linear(hidden_size, hidden_size))
        self.readout = nn.Linear(hidden_size, hidden_size)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def forward(self, tokens, padding_mask):
        # Every supplied set has at least one target. Controls bypass this module.
        z = tokens
        normalized = self.norm1(tokens)
        attended, _ = self.attention(normalized, normalized, normalized,
                                     key_padding_mask=padding_mask,
                                     need_weights=False)
        z = z + attended
        z = z + self.feed_forward(self.norm2(z))
        pooled = z.masked_fill(padding_mask.unsqueeze(-1), 0).sum(dim=1)
        return 0.1 * self.readout(pooled)
