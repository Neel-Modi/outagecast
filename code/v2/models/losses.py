"""Losses for HG-STGN. Every loss takes a mask so counties or days without a valid
label (coverage gaps, excluded counties, Dec 31) never contribute."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def _masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask.to(x.dtype)
    return (x * m).sum() / m.sum().clamp(min=1.0)


def focal_bce_with_logits(logit, y, mask, gamma: float = 2.0, alpha: float = 0.25):
    """Focal loss (Lin et al. 2017). alpha weights the positive class. gamma=0, alpha=None gives plain BCE."""
    bce = F.binary_cross_entropy_with_logits(logit, y, reduction="none")
    p = torch.sigmoid(logit)
    p_t = p * y + (1 - p) * (1 - y)
    loss = bce * (1 - p_t).pow(gamma)
    if alpha is not None:
        loss = loss * (alpha * y + (1 - alpha) * (1 - y))
    return _masked_mean(loss, mask)


def weighted_bce_with_logits(logit, y, mask, pos_weight: float = 1.0):
    w = torch.tensor(pos_weight, device=logit.device, dtype=logit.dtype)
    loss = F.binary_cross_entropy_with_logits(logit, y, reduction="none", pos_weight=w)
    return _masked_mean(loss, mask)


def magnitude_huber(pred, target, mask, delta: float = 1.0):
    """Auxiliary loss on log1p(customer-hours out / customers)."""
    return _masked_mean(F.huber_loss(pred, target, reduction="none", delta=delta), mask)


def load_balance(gates, mask):
    """Switch-Transformer style balance term (Fedus et al. 2022): M * sum_m f_m * P_m,
    with f_m the share of nodes routed (argmax) to expert m and P_m the mean gate weight.
    Equals 1 when routing is uniform; larger when one expert takes everything."""
    m = gates.shape[-1]
    if m == 1:
        return gates.new_zeros(())
    w = mask.to(gates.dtype).unsqueeze(-1)
    denom = w.sum().clamp(min=1.0)
    p = (gates * w).sum(dim=(0, 1)) / denom
    hard = F.one_hot(gates.argmax(-1), m).to(gates.dtype)
    f = (hard * w).sum(dim=(0, 1)) / denom
    return m * (f * p).sum()


def active_mask(activity, mask, quantile: float):
    """Mask of county-days whose hazard activity is in the top (1 - quantile) share of valid county-days
    in this batch. Calm days dominate the data, so balancing the gate over all days would mostly
    balance 'nothing is coming' routing."""
    if quantile <= 0:
        return mask
    vals = activity[mask]
    if vals.numel() == 0:
        return mask
    thr = torch.quantile(vals.float(), quantile)
    return mask & (activity >= thr)


def total_loss(out, y, y_mag, mask, cfg_loss: dict):
    """cfg_loss keys: kind ('focal' or 'wbce'), gamma, alpha, pos_weight, lambda_mag, lambda_bal,
    bal_quantile (balance the gate only over the most hazard-active county-days, default 0.9)."""
    if cfg_loss.get("kind", "focal") == "focal":
        l_cls = focal_bce_with_logits(out["logit"], y, mask, cfg_loss.get("gamma", 2.0), cfg_loss.get("alpha", 0.25))
    else:
        l_cls = weighted_bce_with_logits(out["logit"], y, mask, cfg_loss.get("pos_weight", 1.0))
    l_mag = magnitude_huber(out["magnitude"], y_mag, mask) if cfg_loss.get("lambda_mag", 0) > 0 else out["logit"].new_zeros(())
    if cfg_loss.get("lambda_bal", 0) > 0:
        bmask = active_mask(out.get("activity", torch.zeros_like(y)), mask.bool(), cfg_loss.get("bal_quantile", 0.9))
        l_bal = load_balance(out["gates"], bmask)
    else:
        l_bal = out["logit"].new_zeros(())
    total = l_cls + cfg_loss.get("lambda_mag", 0) * l_mag + cfg_loss.get("lambda_bal", 0) * l_bal
    return total, {"cls": l_cls.detach().item(), "mag": l_mag.detach().item(), "bal": l_bal.detach().item()}
