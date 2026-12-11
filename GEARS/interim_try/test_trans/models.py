"""Frozen GEARS extensions; all new paths start with an exactly zero residual."""
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from gears.model import GEARS_Model


class SetEncoder(nn.Module):
    """SAB + sum pooling, or tokenwise FFN + sum pooling for the ablation."""

    def __init__(self, hidden_size=64, output_size=64, use_attention=True):
        super().__init__()
        self.use_attention = use_attention
        if use_attention:
            self.norm1 = nn.LayerNorm(hidden_size)
            self.attention = nn.MultiheadAttention(hidden_size, 4, dropout=0,
                                                   batch_first=True)
        self.norm2 = nn.LayerNorm(hidden_size)
        self.feed_forward = nn.Sequential(nn.Linear(hidden_size, hidden_size),
                                          nn.GELU(),
                                          nn.Linear(hidden_size, hidden_size))
        self.readout = nn.Linear(hidden_size, output_size)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def forward(self, tokens, padding_mask):
        # Every supplied set has at least one target. Controls bypass this module.
        z = tokens
        if self.use_attention:
            normalized = self.norm1(tokens)
            attended, _ = self.attention(normalized, normalized, normalized,
                                         key_padding_mask=padding_mask,
                                         need_weights=False)
            z = z + attended
        z = z + self.feed_forward(self.norm2(z))
        pooled = z.masked_fill(padding_mask.unsqueeze(-1), 0).sum(dim=1)
        return 0.1 * self.readout(pooled)


class FrozenSetGEARS(GEARS_Model):
    """Keep the checkpoint's BN statistics and train only the Set adapter."""

    def __init__(self, config, method, basis=None):
        if method not in {"residual_sum", "interaction_only", "output_lowrank", "sum_mlp"}:
            raise ValueError(f"Unknown Set Transformer method: {method}")
        if config.get("uncertainty", False) or config.get("no_perturb", False):
            raise ValueError("These experiments require the standard GEARS model")
        super().__init__(config)
        self.method = method
        output_size = config["hidden_size"]
        if method == "output_lowrank":
            if basis is None:
                raise ValueError("output_lowrank requires a training-only basis")
            basis = torch.as_tensor(basis, dtype=torch.float32)
            if basis.ndim != 2 or basis.shape[1] != self.num_genes:
                raise ValueError("basis must have shape (rank, num_genes)")
            if not torch.isfinite(basis).all():
                raise ValueError("Nonfinite values in output basis")
            self.register_buffer("output_basis", basis)
            output_size = basis.shape[0]
        self.adapter = SetEncoder(config["hidden_size"], output_size,
                                  use_attention=method != "sum_mlp")
        for parameter in self.parameters():
            parameter.requires_grad_(False)
        for parameter in self.adapter.parameters():
            parameter.requires_grad_(True)
        self.train(False)

    def train(self, mode=True):
        # Calling train() must never update pretrained BatchNorm statistics.
        super().train(False)
        self.adapter.train(mode)
        self.training = mode
        return self

    def trainable_parameters(self):
        return (p for p in self.parameters() if p.requires_grad)

    def _adapter_delta(self, token_sets):
        lengths = torch.tensor([len(t) for t in token_sets],
                               device=token_sets[0].device)
        tokens = pad_sequence(token_sets, batch_first=True)
        mask = torch.arange(tokens.shape[1], device=tokens.device)[None] >= lengths[:, None]
        delta = self.adapter(tokens, mask)
        if self.method == "interaction_only":
            delta = delta * (lengths >= 2).to(delta.dtype).unsqueeze(1)
        return delta

    def forward(self, data):
        # Local copy of the GEARS forward: only target composition/output changes.
        x, pert_idx = data.x, data.pert_idx
        num_graphs = len(data.batch.unique())
        gene_ids = torch.arange(self.num_genes, device=x.device).repeat(num_graphs)
        emb = self.gene_emb(gene_ids)
        emb = self.bn_emb(emb)
        base_emb = self.emb_trans(emb)
        pos_emb = self.emb_pos(gene_ids)
        for idx, layer in enumerate(self.layers_emb_pos):
            pos_emb = layer(pos_emb, self.G_coexpress, self.G_coexpress_weight)
            if idx < len(self.layers_emb_pos) - 1:
                pos_emb = pos_emb.relu()
        base_emb = self.emb_trans_v2(base_emb + 0.2 * pos_emb)

        pert_global_emb = self.pert_emb(torch.arange(self.num_perts, device=x.device))
        for idx, layer in enumerate(self.sim_layers):
            pert_global_emb = layer(pert_global_emb, self.G_sim, self.G_sim_weight)
            if idx < self.num_layers - 1:
                pert_global_emb = pert_global_emb.relu()

        base_emb = base_emb.reshape(num_graphs, self.num_genes, -1)
        pert_track, tokens_by_cell = {}, {}
        for cell_idx, targets in enumerate(pert_idx):
            for target in targets:
                target = int(target)
                if target == -1:
                    continue
                token = pert_global_emb[target]
                if cell_idx in pert_track:
                    pert_track[cell_idx] = pert_track[cell_idx] + token
                    tokens_by_cell[cell_idx].append(token)
                else:
                    pert_track[cell_idx] = token
                    tokens_by_cell[cell_idx] = [token]

        output_delta = None
        active_cells = list(pert_track)
        if active_cells:
            token_sets = [torch.stack(tokens_by_cell[j]) for j in active_cells]
            delta = self._adapter_delta(token_sets)
            summed = torch.stack(list(pert_track.values()))
            if self.method == "output_lowrank":
                output_delta = delta @ self.output_basis
            else:
                summed = summed + delta
            # Retain even the original singleton duplication convention.
            fused = self.pert_fuse(summed.repeat(2, 1) if len(active_cells) == 1 else summed)
            for idx, cell_idx in enumerate(active_cells):
                base_emb[cell_idx] = base_emb[cell_idx] + fused[idx]

        base_emb = base_emb.reshape(num_graphs * self.num_genes, -1)
        base_emb = self.bn_pert_base(base_emb)
        base_emb = self.transform(base_emb)
        out = self.recovery_w(base_emb)
        out = out.reshape(num_graphs, self.num_genes, -1)
        out = out.unsqueeze(-1) * self.indv_w1
        out = torch.sum(out, axis=2) + self.indv_b1
        cross_gene_embed = self.cross_gene_state(
            out.reshape(num_graphs, self.num_genes, -1).squeeze(2))
        cross_gene_embed = cross_gene_embed.repeat(1, self.num_genes)
        cross_gene_embed = cross_gene_embed.reshape(num_graphs, self.num_genes, -1)
        cross_gene_out = torch.cat([out, cross_gene_embed], 2) * self.indv_w2
        out = torch.sum(cross_gene_out, axis=2) + self.indv_b2
        out = out.reshape(num_graphs * self.num_genes, -1) + x.reshape(-1, 1)
        out = torch.stack(torch.split(torch.flatten(out), self.num_genes))
        if output_delta is not None:
            # Scatter only onto perturbed cells; controls receive exact zero.
            correction = torch.zeros_like(out)
            correction[active_cells] = output_delta
            out = out + correction
        return out


def build_model(config, state_dict, method, basis=None):
    """Load baseline weights and return an adapter-only trainable model."""
    model = FrozenSetGEARS(config, method, basis)
    incompatible = model.load_state_dict(state_dict, strict=False)
    unexpected_missing = [key for key in incompatible.missing_keys
                          if not key.startswith("adapter.") and key != "output_basis"]
    if unexpected_missing or incompatible.unexpected_keys:
        raise ValueError(f"Baseline checkpoint mismatch: missing={unexpected_missing}, "
                         f"unexpected={incompatible.unexpected_keys}")
    return model.to(config["device"])
