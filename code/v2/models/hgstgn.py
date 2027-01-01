"""HG-STGN: hazard-gated spatio-temporal graph network for county-day outage prediction.

Task: for every county i and target day t, predict P(major outage on local day t)
using only information available at the issue time (18:00 local on day t-1).

Inputs for a batch of B target days over all N counties
    x_hist   [B, N, L, p]  history blocks. Block k is the 24 h window ending at
                           issue_time(t) - 24 h * (L-1-k); the last block ends at the
                           issue time. Built by the pipeline, checked by its leakage test.
    x_fcst   [B, N, q]     day-ahead hazard signals valid for day t and issued before the
                           cutoff (NWS watches/warnings/advisories by hazard family,
                           SPC Day 2 risk, WPC Day 2 excessive-rain risk, optional NWP)
    x_static [N, r] or [B, N, r]  county attributes (customers, density, SVI, lines, ...)
    x_cal    [B, c]        calendar features of day t (shared by all counties)
    base_logit [B, N]      optional: out-of-fold logit of the best boosted-tree baseline
                           (stacked variant HG-STGN+B)

Architecture (each part maps to a drawback of prior work; see PLAN.md section 3)
    1. temporal encoder   GRU over the L history blocks           (use_temporal)
    2. input encoders     MLPs for hazard signals, static, calendar
    3. node fusion        linear + LayerNorm
    4. spatial layers     K residual GraphSAGE-mean or GAT layers over the county
                          adjacency graph                          (n_gnn_layers, gnn_type)
    5. hazard gate        softmax over M experts, computed from the county's own and
                          its neighbours' hazard signals only, so routing is by
                          weather type                             (use_gate, n_experts)
    6. experts            M small MLPs, each returns a logit and a magnitude
    7. outputs            logit = sum_m g_m * logit_m (+ alpha * base_logit)
                          magnitude = sum_m g_m * mag_m (aux target, log1p customer-hours share)

Ablation switches set a part off without changing the rest, so every row of the
ablation table is the same code path with one flag flipped.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .graph import edge_softmax, in_degree, neighbor_mean


@dataclass
class HGSTGNConfig:
    n_hist_feat: int
    n_fcst_feat: int
    n_static_feat: int
    n_cal_feat: int = 4
    hist_len: int = 14
    d_model: int = 64
    gru_layers: int = 1
    n_gnn_layers: int = 2
    gnn_type: str = "sage"          # "sage" or "gat"
    n_experts: int = 4
    gate_temperature: float = 1.0
    gate_uses_neighbors: bool = True
    gate_noise: float = 0.0          # std of Gaussian noise on gate logits while training (Shazeer et al. 2017)
    use_temporal: bool = True
    use_graph: bool = True
    use_gate: bool = True
    use_fcst: bool = True            # False = history and static only (value of warnings)
    use_aux_magnitude: bool = True
    use_baseline_logit: bool = False  # stacked variant HG-STGN+B
    dropout: float = 0.1

    def to_dict(self) -> dict:
        return asdict(self)


def _mlp(d_in: int, d_out: int, dropout: float, hidden: Optional[int] = None) -> nn.Sequential:
    h = hidden or d_out
    return nn.Sequential(nn.Linear(d_in, h), nn.GELU(), nn.Dropout(dropout), nn.Linear(h, d_out))


class SAGELayer(nn.Module):
    """z' = z + Dropout(GELU(LN(W_self z + W_nb mean_{j in N(i)} z_j)))."""

    def __init__(self, d: int, dropout: float):
        super().__init__()
        self.w_self = nn.Linear(d, d)
        self.w_nb = nn.Linear(d, d, bias=False)
        self.norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)

    def forward(self, z, edge_index, deg):
        m = neighbor_mean(z, edge_index, deg)
        return z + self.drop(F.gelu(self.norm(self.w_self(z) + self.w_nb(m))))


class GATLayer(nn.Module):
    """Single-head graph attention with a residual connection (Velickovic et al. 2018 style)."""

    def __init__(self, d: int, dropout: float):
        super().__init__()
        self.w = nn.Linear(d, d, bias=False)
        self.a_src = nn.Parameter(torch.randn(d) * 0.1)
        self.a_dst = nn.Parameter(torch.randn(d) * 0.1)
        self.w_self = nn.Linear(d, d)
        self.norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)

    def forward(self, z, edge_index, deg):
        src, dst = edge_index
        h = self.w(z)                                   # [B, N, d]
        s = F.leaky_relu((h * self.a_src).sum(-1)[:, src] + (h * self.a_dst).sum(-1)[:, dst], 0.2)  # [B, E]
        att = edge_softmax(s, dst, z.shape[1])         # [B, E]
        msg = h[:, src, :] * att.unsqueeze(-1)
        agg = msg.new_zeros(h.shape)                    # msg dtype: under autocast h is half, att float32
        agg.index_add_(1, dst, msg)
        return z + self.drop(F.gelu(self.norm(self.w_self(z) + agg)))


class HGSTGN(nn.Module):
    def __init__(self, cfg: HGSTGNConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        # 1. temporal encoder
        self.hist_proj = nn.Linear(cfg.n_hist_feat, d)
        if cfg.use_temporal:
            self.gru = nn.GRU(d, d, num_layers=cfg.gru_layers, batch_first=True,
                              dropout=cfg.dropout if cfg.gru_layers > 1 else 0.0)
        else:
            self.last_block = _mlp(d, d, cfg.dropout)
        # 2. input encoders
        self.fcst_enc = _mlp(cfg.n_fcst_feat, d, cfg.dropout) if cfg.use_fcst else None
        self.static_enc = _mlp(cfg.n_static_feat, d, cfg.dropout)
        self.cal_enc = _mlp(cfg.n_cal_feat, d // 4, cfg.dropout)
        # 3. fusion
        n_parts = 2 + (1 if cfg.use_fcst else 0)
        d_in = n_parts * d + d // 4 + (1 if cfg.use_baseline_logit else 0)
        self.fuse = nn.Sequential(nn.Linear(d_in, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(cfg.dropout))
        # 4. spatial layers
        layer = SAGELayer if cfg.gnn_type == "sage" else GATLayer
        self.gnn = nn.ModuleList([layer(d, cfg.dropout) for _ in range(cfg.n_gnn_layers)]) if cfg.use_graph else nn.ModuleList()
        # 5. gate
        m = cfg.n_experts if cfg.use_gate else 1
        self.n_experts = m
        if cfg.use_gate:
            g_in = cfg.n_fcst_feat * (2 if (cfg.gate_uses_neighbors and cfg.use_graph) else 1)
            if not cfg.use_fcst:      # no hazard signals: gate falls back to the fused node state
                g_in = d
            self.gate = nn.Sequential(nn.Linear(g_in, d), nn.GELU(), nn.Linear(d, m))
            nn.init.zeros_(self.gate[-1].weight)
            nn.init.zeros_(self.gate[-1].bias)
        # 6. experts: each returns (logit, magnitude)
        self.experts = nn.ModuleList([_mlp(d, 2, cfg.dropout, hidden=d) for _ in range(m)])
        # 7. stacked residual weight
        if cfg.use_baseline_logit:
            self.alpha = nn.Parameter(torch.tensor(1.0))

    # --- helpers ---------------------------------------------------------------
    def _encode_history(self, x_hist):
        b, n, l, p = x_hist.shape
        h = self.hist_proj(x_hist.reshape(b * n, l, p))            # [B*N, L, d]
        if self.cfg.use_temporal:
            _, hn = self.gru(h)                                     # hn [layers, B*N, d]
            out = hn[-1]
        else:
            out = self.last_block(h[:, -1, :])
        return out.view(b, n, -1)

    def forward(self, x_hist, x_fcst, x_static, x_cal, edge_index, deg=None, base_logit=None):
        cfg = self.cfg
        b, n = x_hist.shape[:2]
        if deg is None:
            deg = in_degree(edge_index, n)
        if x_static.dim() == 2:
            x_static = x_static.unsqueeze(0).expand(b, -1, -1)
        parts = [self._encode_history(x_hist), self.static_enc(x_static)]
        if cfg.use_fcst:
            parts.append(self.fcst_enc(x_fcst))
        parts.append(self.cal_enc(x_cal).unsqueeze(1).expand(-1, n, -1))
        if cfg.use_baseline_logit:
            if base_logit is None:
                raise ValueError("use_baseline_logit=True needs base_logit")
            parts.append(base_logit.unsqueeze(-1))
        z = self.fuse(torch.cat(parts, dim=-1))                      # [B, N, d]
        for layer in self.gnn:
            z = layer(z, edge_index, deg)

        if cfg.use_gate:
            if cfg.use_fcst:
                g_in = x_fcst
                if cfg.gate_uses_neighbors and cfg.use_graph:
                    g_in = torch.cat([x_fcst, neighbor_mean(x_fcst, edge_index, deg)], dim=-1)
            else:
                g_in = z
            g_logit = self.gate(g_in)
            if self.training and cfg.gate_noise > 0:
                g_logit = g_logit + cfg.gate_noise * torch.randn_like(g_logit)
            gates = torch.softmax(g_logit / cfg.gate_temperature, dim=-1)   # [B, N, M]
        else:
            gates = torch.ones(b, n, 1, device=z.device, dtype=z.dtype)

        out = torch.stack([e(z) for e in self.experts], dim=-2)     # [B, N, M, 2]
        logit = (gates * out[..., 0]).sum(-1)
        magnitude = (gates * out[..., 1]).sum(-1)
        if cfg.use_baseline_logit:
            logit = logit + self.alpha * base_logit
        # hazard activity per county-day, used to compute the balance loss on stormy county-days only
        activity = x_fcst.abs().amax(-1) if cfg.use_fcst else torch.zeros(b, n, device=z.device, dtype=z.dtype)
        return {"logit": logit, "magnitude": magnitude, "gates": gates, "activity": activity}


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
