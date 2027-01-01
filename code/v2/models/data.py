"""Day-cube data access for HG-STGN.

The pipeline (Claude Code, stage C3 of prompts/CC_V2_DELTA_RUN.md) writes these arrays
for all counties (axis 0, fixed county order = graph node order) and all days (axis 1):

    hist   float32 [N, T, p]   hist[:, t] = features of the 24 h block that ENDS at the
                               issue time for target day t (18:00 local on day t-1).
                               So hist[:, t-k] is the block ending 24*k hours earlier.
    fcst   float32 [N, T, q]   hazard signals for target day t, issued before the cutoff
    static float32 [N, r]
    cal    float32 [T, c]
    y      float32 [N, T]      label of target day t (0/1)
    ymag   float32 [N, T]      log1p(customer-hours out / customers) on day t
    mask   bool    [N, T]      True where the label is valid and the county-day is in scope
    base_logit float32 [N, T]  optional, out-of-fold boosted-tree logit (stacked variant)

The leakage test in the pipeline must prove that nothing in hist[:, t] or fcst[:, t]
uses information after the issue time of day t.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import torch


@dataclass
class DayCubes:
    hist: np.ndarray
    fcst: np.ndarray
    static: np.ndarray
    cal: np.ndarray
    y: np.ndarray
    ymag: np.ndarray
    mask: np.ndarray
    base_logit: Optional[np.ndarray] = None

    def check(self) -> None:
        n, t, _ = self.hist.shape
        assert self.fcst.shape[:2] == (n, t), "fcst shape"
        assert self.static.shape[0] == n, "static shape"
        assert self.cal.shape[0] == t, "cal shape"
        for name in ("y", "ymag", "mask"):
            assert getattr(self, name).shape == (n, t), name
        if self.base_logit is not None:
            assert self.base_logit.shape == (n, t), "base_logit shape"
        assert np.isfinite(self.hist).all() and np.isfinite(self.fcst).all() and np.isfinite(self.static).all()


class DayBatcher:
    """Turns a list of target-day indices into model batches. Each batch holds whole days
    (all counties), because the graph layers need every node of a day at once."""

    def __init__(self, cubes: DayCubes, days: Sequence[int], hist_len: int, device="cpu"):
        cubes.check()
        self.c = cubes
        self.L = hist_len
        self.days = np.array([d for d in days if d >= hist_len - 1], dtype=np.int64)
        self.device = device
        self.static = torch.as_tensor(cubes.static, device=device)

    def __len__(self):
        return len(self.days)

    def batch(self, day_idx: np.ndarray) -> dict:
        c, L = self.c, self.L
        win = day_idx[:, None] + np.arange(-L + 1, 1)[None, :]          # [B, L]
        hist = c.hist[:, win, :].transpose(1, 0, 2, 3)                  # [B, N, L, p]
        out = {
            "x_hist": torch.as_tensor(np.ascontiguousarray(hist), device=self.device),
            "x_fcst": torch.as_tensor(np.ascontiguousarray(c.fcst[:, day_idx, :].transpose(1, 0, 2)), device=self.device),
            "x_static": self.static,
            "x_cal": torch.as_tensor(c.cal[day_idx], device=self.device),
            "y": torch.as_tensor(c.y[:, day_idx].T, device=self.device),
            "ymag": torch.as_tensor(c.ymag[:, day_idx].T, device=self.device),
            "mask": torch.as_tensor(c.mask[:, day_idx].T, device=self.device),
        }
        if c.base_logit is not None:
            out["base_logit"] = torch.as_tensor(c.base_logit[:, day_idx].T, device=self.device)
        return out

    def iterate(self, batch_days: int, shuffle: bool, rng: Optional[np.random.Generator] = None):
        order = self.days.copy()
        if shuffle:
            (rng or np.random.default_rng(0)).shuffle(order)
        for i in range(0, len(order), batch_days):
            yield self.batch(order[i:i + batch_days])
