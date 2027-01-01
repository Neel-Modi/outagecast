"""Sanity demo for HG-STGN on SYNTHETIC data (not real outages; numbers here never go in a report).

It plants the two effects HG-STGN is built for, then checks the model and its ablations
can find them:
  * location error in the day-ahead hazard signal, so a county's neighbours' warnings
    carry information about its own risk (the graph should help);
  * hazard-specific vulnerability (wind and ice hit tree-covered counties, tropical storms
    hit coastal counties), so one model needs different behaviour per hazard (the gate
    should help).

usage: python code/v2/demo_synthetic.py [--epochs 12] [--out results_demo.json]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from v2.models.data import DayBatcher, DayCubes  # noqa: E402
from v2.models.graph import grid_graph  # noqa: E402
from v2.models.hgstgn import HGSTGN, HGSTGNConfig  # noqa: E402
from v2.models.trainer import fit, pr_auc, predict  # noqa: E402

ROWS, COLS, T, H, L = 20, 20, 600, 3, 7


def make_data(seed=0):
    rng = np.random.default_rng(seed)
    n = ROWS * COLS
    rr, cc = np.divmod(np.arange(n), COLS)
    trees = rng.random(n)                                   # static 1
    coast = (cc >= COLS - 4).astype(float) + 0.1 * rng.random(n)   # static 2: east edge is "coast"
    under = rng.random(n) * 0.5                             # static 3: undergrounding
    static = np.stack([trees, coast, under, rng.random(n)], 1).astype("float32")
    inten = np.zeros((n, T, H))
    fcst = np.zeros((n, T, H))
    for t in range(T):
        for h in range(H):
            if rng.random() < (0.25 if h == 0 else 0.10):
                r0, c0 = rng.integers(0, ROWS), rng.integers(0, COLS)
                if h == 2:
                    c0 = rng.integers(COLS - 6, COLS)       # tropical storms come from the coast
                rad = rng.uniform(1.5, 3.5)
                field = np.exp(-((rr - r0) ** 2 + (cc - c0) ** 2) / (2 * rad ** 2))
                inten[:, t, h] += field
                # forecast: right storm, displaced centre (location error), plus noise
                dr, dc = rng.integers(-2, 3), rng.integers(-2, 3)
                ff = np.exp(-((rr - r0 - dr) ** 2 + (cc - c0 - dc) ** 2) / (2 * rad ** 2))
                fcst[:, t, h] += ff
    fcst += 0.05 * rng.normal(size=fcst.shape)
    vuln = np.stack([1 + 2.5 * trees, 1 + 3.5 * trees * (under < 0.25), 1 + 4 * coast], 1)
    y = np.zeros((n, T))
    for t in range(T):
        prev = y[:, t - 1] if t > 0 else 0
        logit = -4.2 + (2.2 * inten[:, t, :] * vuln).sum(1) + 1.2 * prev - 2 * under
        y[:, t] = rng.random(n) < 1 / (1 + np.exp(-logit))
    hist = np.zeros((n, T, 3), "float32")
    hist[:, 1:, 0] = y[:, :-1]                                # yesterday's outage
    hist[:, 1:, 1] = fcst[:, :-1, :].sum(-1)                 # yesterday's warnings
    hist[:, :, 2] = rng.normal(size=(n, T)) * 0.1
    doy = np.arange(T) % 365
    cal = np.stack([np.sin(2 * np.pi * doy / 365), np.cos(2 * np.pi * doy / 365), (np.arange(T) % 7) / 6, np.zeros(T)], 1)
    cubes = DayCubes(hist=hist, fcst=fcst.astype("float32"), static=static, cal=cal.astype("float32"),
                     y=y.astype("float32"), ymag=(y * rng.random(y.shape)).astype("float32"), mask=np.ones_like(y, bool))
    return cubes


def flat_logreg(cubes, tr, te):
    def X(days):
        rows = []
        for t in days:
            rows.append(np.concatenate([cubes.fcst[:, t], cubes.static, cubes.hist[:, t]], 1))
        return np.concatenate(rows)
    ytr = np.concatenate([cubes.y[:, t] for t in tr])
    yte = np.concatenate([cubes.y[:, t] for t in te])
    lr = LogisticRegression(max_iter=2000).fit(X(tr), ytr)
    return float(average_precision_score(yte, lr.predict_proba(X(te))[:, 1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    cubes = make_data()
    ei = grid_graph(ROWS, COLS)
    days = np.arange(L - 1, T)
    tr, va, te = days[: int(0.6 * len(days))], days[int(0.6 * len(days)): int(0.8 * len(days))], days[int(0.8 * len(days)):]
    res = {"positive_rate": float(cubes.y.mean()), "logistic_regression_flat": flat_logreg(cubes, tr, te)}
    variants = {"HG-STGN full": {}, "no graph": {"use_graph": False}, "no gate": {"use_gate": False},
                "no temporal": {"use_temporal": False}}
    for name, kw in variants.items():
        torch.manual_seed(0)
        cfg = HGSTGNConfig(n_hist_feat=3, n_fcst_feat=H, n_static_feat=4, n_cal_feat=4, hist_len=L, d_model=32, n_experts=3, **kw)
        m = HGSTGN(cfg)
        fit(m, DayBatcher(cubes, tr, L), DayBatcher(cubes, va, L), ei,
            {"kind": "focal", "gamma": 1.0, "alpha": 0.5, "lambda_mag": 0.1, "lambda_bal": 0.1, "bal_quantile": 0.9},
            {"lr": 3e-3, "epochs": a.epochs, "batch_days": 8, "patience": 4}, log=lambda r: None)
        p, y, msk, g = predict(m, DayBatcher(cubes, te, L), ei)
        res[name] = pr_auc(p, y, msk)
        if name == "HG-STGN full":
            # which expert wins on days dominated by each hazard? (interpretability check)
            dom = cubes.fcst[:, te, :].transpose(1, 0, 2)            # [D, N, H]
            strong = dom.max(-1) > 0.5
            res["expert_by_hazard"] = {f"hazard_{h}": np.bincount(g[strong & (dom.argmax(-1) == h)].argmax(-1), minlength=3).tolist()
                                       for h in range(H)}
    print(json.dumps(res, indent=1))
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
