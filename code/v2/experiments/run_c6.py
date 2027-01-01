"""C6 analyses that read saved predictions: error analysis by hazard, region, season and size, worst misses and false
alarms, gate weights by hazard, SHAP for LightGBM, and the robustness summaries. Writes results/analysis/*.csv and
results/analysis/c6_metrics.json (merged into metrics.json by make_metrics.py) and the figures fig_by_hazard.pdf,
fig_gate.pdf.

usage: python run_c6.py errors | gate | shap | robustness
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evalkit as ek  # noqa: E402
from run_ensemble import best_fs, card, preds  # noqa: E402

OUT = os.path.join(ek.P["results"], "analysis")
FIG = os.path.join(ek.P["results"] if ek.SMOKE else ek.P["v2"], "figs")
FAM = list(ek.CFG["hazards"]["families"])
REG = {"Northeast": ['23', '25', '33', '44', '50', '34', '36', '42'],
       "Midwest": ['17', '18', '26', '39', '55', '19', '20', '27', '29', '31', '38', '46'],
       "South": ['10', '11', '12', '13', '24', '37', '45', '51', '54', '01', '21', '28', '47', '05', '22', '40', '48']}


def region(f: pd.Series) -> pd.Series:
    out = pd.Series("West", index=f.index)
    for r, s in REG.items():
        out[f.str[:2].isin(s)] = r
    return out


def save_part(part: dict):
    p = os.path.join(OUT, "c6_metrics.json")
    m = json.load(open(p)) if os.path.exists(p) else {}
    m.update(part)
    json.dump(m, open(p, "w"), indent=1, default=float)


def dominant_family(df: pd.DataFrame) -> pd.Series:
    """Family with the highest day-ahead level for the county-day (ties: more hours of D covered, then config order);
    'none' when no product of any family was allowed."""
    lv = df[[f"lvl_{f}" for f in FAM]].to_numpy()
    hr = df[[f"hrs_{f}" for f in FAM]].to_numpy()
    key = lv * 100 + hr
    idx = key.argmax(1)
    out = np.array(FAM, dtype=object)[idx]
    out[lv.max(1) == 0] = "none"
    return pd.Series(out, index=df.index)


def test_frame() -> pd.DataFrame:
    cols = [f"{p}_{f}" for f in FAM for p in ("lvl", "hrs")] + ["st_log_mcc", "spc_d2"]
    t = ek.load_split("test", columns=cols)
    t["dom"] = dominant_family(t)
    t["region"] = region(t.fips)
    t["season"] = pd.to_datetime(t.day).dt.month.map({12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
                                                       6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"})
    mcc = np.exp(t.st_log_mcc)
    t["size_bin"] = pd.cut(mcc, [0, 5000, 20000, 100000, np.inf], labels=["<5k", "5k-20k", "20k-100k", "100k+"])
    lg = best_fs("lgbm")
    for mid, col in ((lg, "s_lgbm"), ("hgstgn", "s_hgstgn")):
        t = t.merge(preds(mid, "test")[["fips", "day", "score"]].rename(columns={"score": col}), on=["fips", "day"], how="left")
    return t


def ap_ci(d, col):
    if d.y.sum() == 0 or d.y.sum() == len(d):
        return np.nan, np.nan, np.nan
    lo, hi, _ = ek.bootstrap_ap(d[col].values.astype(np.float64), d.y.values, d.day.values, n=1000)
    return ek.ap_ties(d[col].values.astype(np.float64), d.y.values), lo, hi


def errors(a):
    os.makedirs(OUT, exist_ok=True)
    t = test_frame()
    rows, part = [], {}
    for g in ["none"] + FAM:
        d = t[t.dom == g]
        r = {"family": g, "county_days": len(d), "n_days_pos": int(d.y.sum()), "rate": float(d.y.mean()) if len(d) else np.nan}
        for m in ("lgbm", "hgstgn"):
            ap, lo, hi = ap_ci(d, f"s_{m}") if r["n_days_pos"] >= 20 else (np.nan, np.nan, np.nan)
            r.update({m: ap, f"{m}_lo": lo, f"{m}_hi": hi})
        rows.append(r)
    bh = pd.DataFrame(rows)
    bh.to_csv(os.path.join(OUT, "by_hazard.csv"), index=False)
    part["by_hazard"] = {r.family: {k: (None if pd.isna(v) else v) for k, v in r._asdict().items() if k != "family"}
                         for r in bh.itertuples(index=False)}
    for name in ("region", "season", "size_bin"):
        rr = []
        for g, d in t.groupby(name, observed=True):
            x = {name: g, "county_days": len(d), "positives": int(d.y.sum()), "rate": float(d.y.mean())}
            for m in ("lgbm", "hgstgn"):
                x[m] = ek.ap_ties(d[f"s_{m}"].values.astype(np.float64), d.y.values)
            rr.append(x)
        pd.DataFrame(rr).to_csv(os.path.join(OUT, f"by_{name}.csv"), index=False)
    # ten worst misses (positives with the lowest HG-STGN score, among the largest outages) and ten worst false alarms
    cd = pd.read_parquet(os.path.join(ek.P["processed"], "county_day.parquet"),
                         columns=["fips", "day", "peak", "peak_share", "cust_hours", "mcc", "run_h_5pct"])
    cd["day"] = pd.to_datetime(cd.day)
    t["day"] = pd.to_datetime(t.day)
    x = t.merge(cd, on=["fips", "day"], how="left")
    big = x[x.y == 1].sort_values("cust_hours", ascending=False).head(2000)
    big.sort_values("s_hgstgn").head(10).to_csv(os.path.join(OUT, "worst_misses.csv"), index=False)
    x[x.y == 0].sort_values("s_hgstgn", ascending=False).head(10).to_csv(os.path.join(OUT, "worst_false_alarms.csv"), index=False)
    save_part(part)
    fig_by_hazard(bh)
    print(bh.to_string(), flush=True)


def fig_by_hazard(bh):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    d = bh[bh.lgbm.notna()].reset_index(drop=True)
    x = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    for off, m, col, lab in ((-0.18, "lgbm", "#1b9e77", "LightGBM"), (0.18, "hgstgn", "#d95f02", "HG-STGN")):
        err = np.vstack([d[m] - d[f"{m}_lo"], d[f"{m}_hi"] - d[m]])
        ax.bar(x + off, d[m], 0.36, color=col, label=lab, yerr=err, capsize=1.5, error_kw={"lw": 0.6})
    ax.set_xticks(x)
    ax.set_xticklabels([f.replace("_", "/").replace("winter/ice", "winter") + f"\n({n:,})" for f, n in zip(d.family, d.n_days_pos)],
                       fontsize=6.5)
    ax.set_ylabel("Test average precision")
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_by_hazard.pdf"))


def gate(a):
    """Mean gate weight per expert by the county-day's dominant day-ahead hazard family (test years, seed 0)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    meta = json.load(open(os.path.join(ek.P["cubes"], "meta.json")))
    g = np.load(os.path.join(ek.P["models"], "graph", "hgstgn_test_gates.npy")).astype(np.float32)   # [D, N, M]
    mask = np.load(os.path.join(ek.P["cubes"], "mask.npy"))
    days = np.array(meta["days"])
    a0, b0 = meta["split_days"]["test"]
    td = np.nonzero((days >= a0) & (days <= b0))[0]
    hist_len = json.load(open(os.path.join(ek.P["models"], "graph", "best_hgstgn.json")))["hp"]["hist_len"]
    td = td[td >= hist_len - 1]
    t = test_frame()
    nidx = {f: i for i, f in enumerate(meta["nodes"])}
    pos = {days[i]: k for k, i in enumerate(td)}          # gates are stored in the order of the test days predicted
    di = pd.to_datetime(t.day).dt.strftime("%Y-%m-%d").map(pos).fillna(-1).astype(int)
    ok = di.values >= 0
    w = g[di.values[ok], t.fips.map(nidx).values[ok]]
    df = pd.DataFrame(w, columns=[f"e{i}" for i in range(w.shape[1])])
    df["dom"] = t.dom.values[ok]
    gm = df.groupby("dom").mean().reindex(["none"] + FAM).dropna()
    gm.to_csv(os.path.join(OUT, "gate_by_hazard.csv"))
    save_part({"gate_by_hazard": {k: [float(x) for x in v] for k, v in zip(gm.index, gm.values)}})
    plt.rcParams.update({"font.size": 8})
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    im = ax.imshow(gm.values, cmap="viridis", aspect="auto", vmin=0, vmax=1)
    ax.set_yticks(range(len(gm)))
    ax.set_yticklabels([s.replace("_", "/") for s in gm.index])
    ax.set_xticks(range(gm.shape[1]))
    ax.set_xticklabels([f"Expert {i + 1}" for i in range(gm.shape[1])])
    for i in range(gm.shape[0]):
        for j in range(gm.shape[1]):
            ax.text(j, i, f"{gm.values[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                    color="white" if gm.values[i, j] < 0.6 else "black")
    fig.colorbar(im, ax=ax, label="Mean gate weight")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_gate.pdf"))
    print(gm.to_string(), flush=True)


def shap_lgbm(a):
    import lightgbm as lgb
    import shap
    lg = best_fs("lgbm")
    m = lgb.Booster(model_file=os.path.join(ek.P["models"], "gbm", f"{lg}.txt"))
    # The booster was trained on numpy arrays, so feature_name() is Column_0..; take the names from the feature set
    # (same order as in run_gbm.py, where the card id is model__fs with '+' replaced by '_').
    cols = ek.feature_sets()[lg.split("__", 1)[1].replace("_", "+")]
    assert len(cols) == m.num_feature(), (len(cols), m.num_feature())
    t = ek.load_split("test", columns=cols)
    s = t.sample(50000, random_state=340)
    sv = shap.TreeExplainer(m).shap_values(s[cols].to_numpy(np.float32))
    sv = sv[1] if isinstance(sv, list) else sv
    imp = pd.DataFrame({"feature": cols, "mean_abs_shap": np.abs(sv).mean(0)}).sort_values("mean_abs_shap", ascending=False)
    imp.to_csv(os.path.join(OUT, "shap_lgbm.csv"), index=False)
    print(imp.head(20).to_string(), flush=True)


def robustness(a):
    """Collect the rolling-origin and region-holdout cards written by run_gbm/run_graph into the contract keys."""
    part = {"robustness": {"rolling": {"per_year": {}}, "region_holdout": {"per_region": {}}}}
    ro = part["robustness"]["rolling"]
    for y in (2022, 2023, 2024, 2025):
        cg, ch = card(f"roll{y}_lgbm"), card(f"roll{y}_hgstgn")
        if cg and ch:
            ro["per_year"][str(y)] = {"lgbm": cg["pr_auc"], "hgstgn": ch["pr_auc"]}
    if ro["per_year"]:
        v = ro["per_year"].values()
        ro.update(n_years=len(ro["per_year"]), hgstgn_min=min(x["hgstgn"] for x in v), hgstgn_max=max(x["hgstgn"] for x in v),
                  years_hgstgn_beats_lgbm=sum(x["hgstgn"] > x["lgbm"] for x in v))
    rh = part["robustness"]["region_holdout"]
    for r in ("Northeast", "Midwest", "South", "West"):
        cg, ch = card(f"loro_{r}_lgbm"), card(f"loro_{r}_hgstgn")
        if cg and ch:
            rh["per_region"][r] = {"lgbm": cg["pr_auc"], "hgstgn": ch["pr_auc"]}
    if rh["per_region"]:
        v = rh["per_region"].values()
        rh.update(hgstgn_min=min(x["hgstgn"] for x in v), hgstgn_max=max(x["hgstgn"] for x in v))
    for k in ("sens2015_lgbm", "sensbad_lgbm", "sens2015_hgstgn", "sensbad_hgstgn"):
        c = card(k)
        if c:
            part["robustness"][k] = c["pr_auc"]
    save_part(part)
    print(json.dumps(part, indent=1), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["errors", "gate", "shap", "robustness"])
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(FIG, exist_ok=True)
    {"errors": errors, "gate": gate, "shap": shap_lgbm, "robustness": robustness}[a.what](a)
