"""Jointly trainable GEARS plus a sum-preserving residual branch."""
import torch
from torch.nn.utils.rnn import pad_sequence
from gears.model import GEARS_Model

class JointGEARS(GEARS_Model):
    """Train the GEARS backbone and residual adapter together from scratch."""

    def __init__(self, config, adapter_class):
        if config.get("uncertainty", False) or config.get("no_perturb", False):
            raise ValueError("Standard GEARS configuration required")
        super().__init__(config)
        # Extra adapter initialization must not change the backbone RNG sequence.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(0)
            self.adapter = adapter_class(config["hidden_size"])

    def _adapter_delta(self, token_sets):
        lengths = torch.tensor([len(t) for t in token_sets],
                               device=token_sets[0].device)
        tokens = pad_sequence(token_sets, batch_first=True)
        mask = torch.arange(tokens.shape[1], device=tokens.device)[None] >= lengths[:, None]
        return self.adapter(tokens, mask)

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

        active_cells = list(pert_track)
        if active_cells:
            token_sets = [torch.stack(tokens_by_cell[j]) for j in active_cells]
            delta = self._adapter_delta(token_sets)
            summed = torch.stack(list(pert_track.values()))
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
        return out

