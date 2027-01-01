"""C5.7 ensemble (weighted average of LightGBM and HG-STGN probabilities, weight chosen on validation AP) and the
model figures fig_pr_curves.pdf and fig_reliability.pdf.

usage: python run_ensemble.py ensemble | figs
LightGBM = the feature set with the higher validation AP (never chosen on test).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_curve

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evalkit as ek  # noqa: E402

FIG = os.path.join(ek.P["results"] if ek.SMOKE else ek.P["v2"], "figs")


def card(mid):
    p = os.path.join(ek.CARDS, f"{mid}.json")
    return json.load(open(p)) if os.path.exists(p) else None


def best_fs(model: str) -> str:
    """Model card id of the boosted model's better feature set by validation AP."""
    c = {fs: card(f"{model}__{fs}") for fs in ("local", "local_nbr")}
    c = {k: v for k, v in c.items() if v}
    return f"{model}__{max(c, key=lambda k: c[k]['val_pr_auc'])}"


def preds(mid, split):
    return pd.read_parquet(os.path.join(ek.PRED, f"{mid}_{split}.parquet"))


def ensemble(a):
    t0 = time.time()
    lg = best_fs("lgbm")
    v = preds(lg, "val").merge(preds("hgstgn", "val"), on=["fips", "day", "y"], suffixes=("_g", "_h"))
    t = preds(lg, "test").merge(preds("hgstgn", "test"), on=["fips", "day", "y"], suffixes=("_g", "_h"))
    if not ek.SMOKE:
        assert len(v) == len(preds("hgstgn", "val")) and len(t) == len(preds("hgstgn", "test")), "row sets differ"
    grid = np.round(np.arange(0, 1.0001, 0.05), 2)
    aps = [average_precision_score(v.y, w * v.score_g + (1 - w) * v.score_h) for w in grid]
    w = float(grid[int(np.argmax(aps))])
    v["score"] = w * v.score_g + (1 - w) * v.score_h
    t["score"] = w * t.score_g + (1 - w) * t.score_h
    ek.finish("ensemble", v, t, probabilistic=True, params={"w_lgbm": w, "lgbm_card": lg, "hgstgn_card": "hgstgn",
              "val_ap_by_w": dict(zip(map(float, grid), map(float, aps)))}, fit_minutes=(time.time() - t0) / 60)


def figs(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    os.makedirs(FIG, exist_ok=True)
    deep = max(("mlp", "tabm"), key=lambda m: (card(m) or {"val_pr_auc": -1})["val_pr_auc"])
    show = [("persistence", "Persistence"), ("climatology", "Climatology"), ("rf", "Random forest"),
            (best_fs("lgbm"), "LightGBM"), (deep, "TabM" if deep == "tabm" else "MLP"), ("hgstgn", "HG-STGN"),
            ("ensemble", "Ensemble")]
    colors = ["#999999", "#a6761d", "#66a61e", "#1b9e77", "#7570b3", "#d95f02", "#e7298a"]   # colorblind-safe set
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    base = None
    for (mid, lab), col in zip(show, colors):
        if not os.path.exists(os.path.join(ek.PRED, f"{mid}_test.parquet")):
            continue
        d = preds(mid, "test")
        p, r, _ = precision_recall_curve(d.y, d.score)
        ax.plot(r, p, lw=1.1, color=col, label=f"{lab} ({average_precision_score(d.y, d.score):.3f})")
        base = d.y.mean()
    if base is not None:
        ax.axhline(base, ls="--", lw=0.8, color="black", label=f"Base rate ({base:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=6.5, title="Test AP", title_fontsize=6.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_pr_curves.pdf"))
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    ax.plot([0, 1], [0, 1], ls="--", lw=0.8, color="black")
    for (mid, lab), col in (((best_fs("lgbm"), "LightGBM"), "#1b9e77"), (("hgstgn", "HG-STGN"), "#d95f02")):
        d = preds(mid, "test")
        bins = np.quantile(d.score, np.linspace(0, 1, 11))
        bins = np.unique(np.r_[0, bins[1:-1], 1])
        idx = np.clip(np.digitize(d.score, bins[1:-1]), 0, len(bins) - 2)
        g = d.assign(b=idx).groupby("b").agg(pred=("score", "mean"), obs=("y", "mean"))
        ax.plot(g.pred, g.obs, marker="o", ms=3, lw=1.1, color=col,
                label=f"{lab} (Brier {brier_score_loss(d.y, d.score.clip(0, 1)):.4f})")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Mean predicted probability (decile bins)")
    ax.set_ylabel("Observed rate")
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_reliability.pdf"))
    print("figs written", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["ensemble", "figs"])
    a = ap.parse_args()
    {"ensemble": ensemble, "figs": figs}[a.what](a)
