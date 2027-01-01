"""C5.3 deep tabular models: MLP and TabM (Gorishniy et al., ICLR 2025, pip `tabm`).

usage: python run_tabnn.py --model mlp|tabm [--fs local+nbr] [--seed 0]

Features are standardized with training statistics and clipped to [-8, 8]. Training uses every training row,
plain BCE, AdamW, batch 8,192, early stopping on validation average precision (patience 3 epochs). A small grid
(width x dropout x learning rate, 6 settings) is searched on validation AP; the best setting is the reported model.
"""
from __future__ import annotations

import argparse
import itertools
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evalkit as ek  # noqa: E402
from sklearn.metrics import average_precision_score  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"


class MLP(nn.Module):
    def __init__(self, d_in, width, dropout, depth=3):
        super().__init__()
        layers, d = [], d_in
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.BatchNorm1d(width), nn.ReLU(), nn.Dropout(dropout)]
            d = width
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def make_tabm(d_in, width, dropout):
    import tabm
    # tabm 0.0.3: TabM.make fills the remaining defaults (k=32 members, 3 blocks, arch "tabm"); output [B, k, d_out]
    m = tabm.TabM.make(n_num_features=d_in, d_out=1, d_block=width, dropout=dropout)

    class Wrap(nn.Module):           # TabM returns k predictions per row; the mean over the ensemble is the score
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, x):
            out = self.inner(x)
            return out.squeeze(-1).mean(-1) if out.dim() == 3 else out.squeeze(-1)

        def per_member(self, x):
            out = self.inner(x)
            return out.squeeze(-1) if out.dim() == 3 else out.view(len(x), 1)
    return Wrap(m)


@torch.no_grad()
def score(model, X, bs=65536):
    model.eval()
    return torch.cat([torch.sigmoid(model(X[i:i + bs])) for i in range(0, len(X), bs)]).float().cpu().numpy()


def train(kind, Xtr, ytr, Xv, yv, width, dropout, lr, seed, epochs=30, patience=3, bs=8192):
    if ek.SMOKE:
        epochs = 2
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = (MLP(Xtr.shape[1], width, dropout) if kind == "mlp" else make_tabm(Xtr.shape[1], width, dropout)).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    lossf = nn.BCEWithLogitsLoss()
    best, state, bad, hist = -1, None, 0, []
    g = torch.Generator(device="cpu").manual_seed(seed)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr), generator=g).to(DEV)
        for i in range(0, len(Xtr), bs):
            idx = perm[i:i + bs]
            if kind == "tabm" and hasattr(model, "per_member"):
                out = model.per_member(Xtr[idx])                       # train every member on the batch (TabM paper)
                loss = lossf(out, ytr[idx].unsqueeze(-1).expand_as(out))
            else:
                loss = lossf(model(Xtr[idx]), ytr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        ap = average_precision_score(yv, score(model, Xv))
        hist.append(ap)
        if ap > best:
            best, bad, state = ap, 0, {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(state)
    return model, best, hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["mlp", "tabm"], required=True)
    ap.add_argument("--fs", default="local+nbr")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    cols = ek.feature_sets()[a.fs]
    tr, val, test = (ek.load_split(s, columns=cols) for s in ("train", "val", "test"))
    X = tr[cols].to_numpy(np.float32)
    mu, sd = X.mean(0), X.std(0)
    sd[sd < 1e-6] = 1
    to = lambda d: torch.as_tensor(np.clip((d[cols].to_numpy(np.float32) - mu) / sd, -8, 8), device=DEV)
    Xtr, Xv, Xt = to(tr), to(val), to(test)
    ytr = torch.as_tensor(tr.y.values.astype(np.float32), device=DEV)
    grid = list(itertools.product([256, 512], [0.1, 0.3], [1e-3])) + [(512, 0.1, 3e-4), (1024, 0.2, 1e-3)]
    if ek.SMOKE:
        grid = grid[:1]
    t0 = time.time()
    best, log = None, []
    for w, dr, lr in grid:
        t1 = time.time()
        m, ap_v, hist = train(a.model, Xtr, ytr, Xv, val.y.values, w, dr, lr, a.seed)
        log.append({"width": w, "dropout": dr, "lr": lr, "val_ap": ap_v, "epochs": len(hist), "sec": round(time.time() - t1)})
        print(log[-1], flush=True)
        if best is None or ap_v > best[0]:
            best = (ap_v, (w, dr, lr), m)
    _, (w, dr, lr), m = best
    val["score"], test["score"] = score(m, Xv), score(m, Xt)
    note = "TabM via pip tabm" if a.model == "tabm" else "3-layer MLP"
    ek.finish(a.model, val, test, probabilistic=True, params={"width": w, "dropout": dr, "lr": lr, "features": a.fs,
              "n_features": len(cols), "grid": log, "note": note, "seed": a.seed}, fit_minutes=(time.time() - t0) / 60)


if __name__ == "__main__":
    main()
