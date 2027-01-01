r"""Redraw three report figures from result files already pulled from Delta (final pass D2, D-029).

The Delta versions (C4 fig_eda.py, C6 run_c6.py) had overlapping tick labels and a legend on top of the data.
This script uses the same numbers, read from the result files below, and only changes the layout.
It needs no prediction files, so it runs on any machine with matplotlib and pandas.

usage (from the project folder):
    python code/v2/reports/make_figs_local.py --results results/v2 --out reports/generated/figs
reads:
    results/v2/eda/monthly_rate_by_region.csv   (C4 job 22950592)
    results/v2/metrics.json  keys by_hazard, gate_by_hazard  (C6 job 22950606, merged by make_metrics.py)
writes:
    fig_monthly_rate.pdf, fig_by_hazard.pdf, fig_gate.pdf
"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

DARK2 = {"Midwest": "#1b9e77", "Northeast": "#d95f02", "South": "#7570b3", "West": "#e7298a"}   # colorblind-safe
C_LGBM, C_HG = "#1b9e77", "#d95f02"
FAM = ["none", "wind", "winter_ice", "tropical", "flood", "heat", "cold", "fire", "convective"]
FAM_LABEL = {"none": "no\nproduct", "wind": "wind", "winter_ice": "winter\n/ice", "tropical": "tropical",
             "flood": "flood", "heat": "heat", "cold": "cold", "fire": "fire\nweather", "convective": "convect.\nwatch"}


def style():
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "ps.fonttype": 42})


def fig_monthly(results: str, out: str) -> None:
    """Small multiples, one panel per Census region with the other regions in light gray (verifier L7:
    four overlapping monthly lines with tiny legend swatches were hard to read)."""
    m = pd.read_csv(os.path.join(results, "eda", "monthly_rate_by_region.csv"), parse_dates=["month"])
    regs = ("South", "Northeast", "Midwest", "West")
    fig, axes = plt.subplots(2, 2, figsize=(3.5, 2.75), sharex=True, sharey=True)
    ymax = 100 * m.rate.max() * 1.05
    for ax, r in zip(axes.flat, regs):
        for (a, b), alpha in (((2022, 2023), 0.12), ((2024, 2025), 0.25)):
            ax.axvspan(pd.Timestamp(f"{a}-01-01"), pd.Timestamp(f"{b + 1}-01-01"), color="#999999", alpha=alpha, lw=0)
        for o in regs:
            if o != r:
                d = m[m.region == o]
                ax.plot(d.month, 100 * d.rate, lw=0.4, color="#c8c8c8")
        d = m[m.region == r]
        ax.plot(d.month, 100 * d.rate, lw=0.9, color=DARK2[r])
        ax.text(0.03, 0.95, r, transform=ax.transAxes, fontsize=7, va="top", color=DARK2[r], fontweight="bold")
        ax.set_xlim(pd.Timestamp("2017-01-01"), pd.Timestamp("2026-01-01"))
        ax.set_ylim(0, ymax)
        ax.set_xticks([pd.Timestamp(f"{y}-01-01") for y in (2017, 2019, 2021, 2023, 2025)])
        ax.set_xticklabels([f"'{str(y)[2:]}" for y in (2017, 2019, 2021, 2023, 2025)])
        ax.tick_params(labelsize=6.5)
    for ax in axes[0]:
        ax.text(pd.Timestamp("2023-01-01"), 1.01, "val", transform=ax.get_xaxis_transform(), fontsize=5.8, ha="center",
                va="bottom", color="#444444")
        ax.text(pd.Timestamp("2025-01-01"), 1.01, "test", transform=ax.get_xaxis_transform(), fontsize=5.8, ha="center",
                va="bottom", color="#444444")
    fig.supylabel("County-days with a major outage (%)", fontsize=7)
    fig.supxlabel("Year (monthly values)", fontsize=7)
    fig.tight_layout(pad=0.3, h_pad=0.6, w_pad=0.4)
    fig.savefig(os.path.join(out, "fig_monthly_rate.pdf"))
    plt.close(fig)


def fig_by_hazard(metrics: dict, out: str) -> None:
    bh = metrics["by_hazard"]
    fams = [f for f in FAM if f in bh]
    x = np.arange(len(fams))
    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    for off, key, col, lab in ((-0.19, "lgbm", C_LGBM, "LightGBM"), (0.19, "hgstgn", C_HG, "HG-STGN")):
        v = np.array([bh[f][key] for f in fams])
        err = np.vstack([v - np.array([bh[f][f"{key}_lo"] for f in fams]), np.array([bh[f][f"{key}_hi"] for f in fams]) - v])
        ax.bar(x + off, v, 0.38, color=col, label=lab, yerr=err, capsize=1.2, error_kw={"lw": 0.5})
    ax.set_xticks(x)
    ax.set_xticklabels([f"{FAM_LABEL[f]}\n{int(bh[f]['n_days_pos']):,}" for f in fams], fontsize=5.6)
    ax.set_ylabel("Test PR-AUC")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_by_hazard.pdf"))
    plt.close(fig)


def fig_gate(metrics: dict, out: str) -> None:
    g = metrics["gate_by_hazard"]
    fams = [f for f in FAM if f in g]
    w = np.array([g[f] for f in fams])
    fig, ax = plt.subplots(figsize=(3.5, 2.55))
    im = ax.imshow(w, cmap="viridis", aspect="auto", vmin=0, vmax=0.5)
    ax.set_yticks(range(len(fams)))
    ax.set_yticklabels([FAM_LABEL[f].replace("\n", " ").replace("winter /ice", "winter/ice") for f in fams], fontsize=6.5)
    ax.set_xticks(range(w.shape[1]))
    ax.set_xticklabels([f"E{i + 1}" for i in range(w.shape[1])], fontsize=7)
    ax.set_xlabel("Expert")
    for i in range(w.shape[0]):
        for j in range(w.shape[1]):
            ax.text(j, i, f"{w[i, j]:.2f}", ha="center", va="center", fontsize=5.8,
                    color="white" if w[i, j] < 0.3 else "black")
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    cb.set_label("Mean gate weight", fontsize=7)
    cb.ax.tick_params(labelsize=6)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_gate.pdf"))
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/v2")
    ap.add_argument("--out", default="reports/generated/figs")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    style()
    metrics = json.load(open(os.path.join(a.results, "metrics.json")))
    fig_monthly(a.results, a.out)
    fig_by_hazard(metrics, a.out)
    fig_gate(metrics, a.out)
    print("wrote fig_monthly_rate.pdf, fig_by_hazard.pdf, fig_gate.pdf to", a.out)


if __name__ == "__main__":
    main()
