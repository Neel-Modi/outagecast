"""Reference training loop for HG-STGN (early stopping on validation PR-AUC)."""
from __future__ import annotations

import time
from typing import Optional

import numpy as np
import torch
from sklearn.metrics import average_precision_score

from .data import DayBatcher
from .graph import in_degree
from .losses import total_loss


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict(model, batcher: DayBatcher, edge_index, batch_days: int = 16) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Returns (prob, y, mask, gates) for every (day, county) in batcher order: arrays [D, N] and gates [D, N, M]."""
    model.eval()
    deg = in_degree(edge_index, batcher.c.hist.shape[0])
    probs, ys, masks, gates = [], [], [], []
    for b in batcher.iterate(batch_days, shuffle=False):
        out = model(b["x_hist"], b["x_fcst"], b["x_static"], b["x_cal"], edge_index, deg, b.get("base_logit"))
        probs.append(torch.sigmoid(out["logit"]).float().cpu().numpy())
        ys.append(b["y"].cpu().numpy())
        masks.append(b["mask"].cpu().numpy())
        gates.append(out["gates"].float().cpu().numpy())
    return np.concatenate(probs), np.concatenate(ys), np.concatenate(masks), np.concatenate(gates)


def pr_auc(prob, y, mask) -> float:
    m = mask.astype(bool)
    if y[m].sum() == 0:
        return float("nan")
    return float(average_precision_score(y[m], prob[m]))


def fit(model, train: DayBatcher, val: DayBatcher, edge_index, loss_cfg: dict, opt_cfg: dict,
        log=print, seed: int = 0, device: str = "cpu") -> dict:
    """opt_cfg keys: lr, weight_decay, epochs, batch_days, patience, grad_clip, amp (bool), keep_last (bool: train for
    exactly `epochs` and keep the last state; used when no untouched validation period exists, e.g. rolling origin)."""
    set_seed(seed)
    rng = np.random.default_rng(seed)
    loss_cfg = dict(loss_cfg)
    if not getattr(model.cfg, "use_aux_magnitude", True):
        loss_cfg["lambda_mag"] = 0.0
    if not getattr(model.cfg, "use_gate", True):
        loss_cfg["lambda_bal"] = 0.0
    model.to(device)
    edge_index = edge_index.to(device)
    deg = in_degree(edge_index, train.c.hist.shape[0])
    opt = torch.optim.AdamW(model.parameters(), lr=opt_cfg.get("lr", 1e-3), weight_decay=opt_cfg.get("weight_decay", 1e-4))
    epochs = opt_cfg.get("epochs", 30)
    steps_per_epoch = max(1, int(np.ceil(len(train) / opt_cfg.get("batch_days", 8))))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=opt_cfg.get("lr", 1e-3), total_steps=epochs * steps_per_epoch)
    use_amp = bool(opt_cfg.get("amp", False)) and device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    best, best_state, bad, hist = -1.0, None, 0, []
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        parts = []
        for b in train.iterate(opt_cfg.get("batch_days", 8), shuffle=True, rng=rng):
            with torch.autocast(device_type="cuda" if device.startswith("cuda") else "cpu", enabled=use_amp):
                out = model(b["x_hist"], b["x_fcst"], b["x_static"], b["x_cal"], edge_index, deg, b.get("base_logit"))
                loss, comp = total_loss(out, b["y"], b["ymag"], b["mask"], loss_cfg)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), opt_cfg.get("grad_clip", 1.0))
            scaler.step(opt)
            scaler.update()
            sched.step()
            parts.append(comp)
        p, y, m, _ = predict(model, val, edge_index)
        ap = pr_auc(p, y, m)
        rec = {"epoch": ep, "val_pr_auc": ap, "train_cls": float(np.mean([c["cls"] for c in parts])), "sec": round(time.time() - t0, 1)}
        hist.append(rec)
        log(rec)
        if ap > best:
            best, bad = ap, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= opt_cfg.get("patience", 5) and not opt_cfg.get("keep_last", False):
                break
    if best_state is not None and not opt_cfg.get("keep_last", False):
        model.load_state_dict(best_state)
    return {"best_val_pr_auc": best, "history": hist, "seconds": round(time.time() - t0, 1)}
