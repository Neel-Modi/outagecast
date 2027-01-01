"""C8.1: merge model cards, analysis results and compute totals into results/metrics.json (results contract).

usage: python make_metrics.py [--compute compute.json]
Boosted models: the feature set with the higher validation AP fills models.{lgbm,xgb,catboost} (never chosen on test).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evalkit as ek  # noqa: E402
from common import update_metrics  # noqa: E402

KEYS = ["pr_auc", "pr_auc_lo", "pr_auc_hi", "roc_auc", "brier", "p_at_1pct", "r_at_1pct", "f1", "threshold",
        "fit_minutes", "hardware", "val_pr_auc"]
LABEL_NAME = {"main": "HG-STGN", "hgstgn": "HG-STGN", "hgstgn_b": "HG-STGN+B", "ensemble": "HG-STGN + LightGBM ensemble"}


def card(mid):
    p = os.path.join(ek.CARDS, f"{mid}.json")
    return json.load(open(p)) if os.path.exists(p) else None


def pick(model):
    c = {fs: card(f"{model}__{fs}") for fs in ("local", "local_nbr")}
    c = {k: v for k, v in c.items() if v}
    if not c:
        return None, None
    k = max(c, key=lambda f: c[f]["val_pr_auc"])
    return c[k], c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compute", default=None)
    a = ap.parse_args()
    m = {"models": {}, "ablations": {}, "labels": {}, "oracle": {}, "summary": {}}
    for mid in ("persistence", "climatology", "avg30", "logreg", "dtree", "rf", "mlp", "tabm", "gru", "sage", "gat",
                "hgstgn", "hgstgn_b", "ensemble"):
        c = card(mid)
        if c:
            m["models"][mid] = {k: c.get(k) for k in KEYS} | {"params": {k: v for k, v in c["params"].items()
                                                                         if k not in ("grid", "seed_runs", "config", "val_ap_by_w")}}
    for model in ("lgbm", "xgb", "catboost"):
        c, both = pick(model)
        if c:
            m["models"][model] = {k: c.get(k) for k in KEYS} | {"params": {
                "features": c["params"]["features"], "chosen_by": "validation AP",
                "pr_auc_by_feature_set": {k: v["pr_auc"] for k, v in both.items()},
                "val_pr_auc_by_feature_set": {k: v["val_pr_auc"] for k, v in both.items()}}}
    for abl in ("full", "no_graph", "no_gate", "no_temporal", "no_fcst", "no_aux", "gat", "plus_b"):
        # abl_full and abl_plus_b are the same code path and config as hgstgn and hgstgn_b (same seeds): reused
        c = card(f"abl_{abl}") or (card("hgstgn") if abl == "full" else card("hgstgn_b") if abl == "plus_b" else None)
        if c:
            m["ablations"][abl] = {"pr_auc": c["pr_auc"], "pr_auc_lo": c["pr_auc_lo"], "pr_auc_hi": c["pr_auc_hi"],
                                   "seeds": c.get("seeds", 1), "pr_auc_sd": c.get("pr_auc_sd", 0.0)}
    for lab in ("main", "peak5", "t1", "t2"):
        g = card("lgbm__local_nbr") if lab == "main" else card(f"lgbm_{lab}__local_nbr")
        h = card("hgstgn") if lab == "main" else card(f"hgstgn_{lab}")
        d = {}
        if lab == "main":
            best, _ = pick("lgbm")
            g = best
        if g:
            d["lgbm_pr_auc"] = g["pr_auc"]
        if h:
            d["hgstgn_pr_auc"] = h["pr_auc"]
        if d:
            m["labels"][lab] = d
    og, oh, h = card("lgbm_oracle"), card("hgstgn_oracle"), card("hgstgn")
    if og:
        m["oracle"]["lgbm"] = {"pr_auc": og["pr_auc"]}
    if oh:
        m["oracle"]["hgstgn"] = {"pr_auc": oh["pr_auc"]}
        if h:
            m["oracle"]["gap_share"] = (oh["pr_auc"] - h["pr_auc"]) / oh["pr_auc"]
    c6 = os.path.join(ek.P["results"], "analysis", "c6_metrics.json")
    if os.path.exists(c6):
        m.update(json.load(open(c6)))
    hg, lg, pe = m["models"].get("hgstgn"), m["models"].get("lgbm"), m["models"].get("persistence")
    ours = {k: m["models"][k]["pr_auc"] for k in m["models"]}
    if ours:
        best = max(ours, key=lambda k: m["models"][k].get("val_pr_auc") or -1)     # best by validation, reported on test
        names = {"lgbm": "LightGBM", "xgb": "XGBoost", "catboost": "CatBoost", "hgstgn": "HG-STGN", "hgstgn_b": "HG-STGN+B",
                 "ensemble": "Ensemble", "tabm": "TabM", "mlp": "MLP", "rf": "Random forest"}
        m["summary"].update(best_model_label=names.get(best, best), best_model_id=best, best_pr_auc=ours[best],
                            best_chosen_by="validation AP")
    if hg and lg:
        m["summary"]["hgstgn_gain_over_lgbm"] = hg["pr_auc"] / lg["pr_auc"] - 1
    if hg and pe:
        m["summary"]["hgstgn_over_persistence"] = hg["pr_auc"] / pe["pr_auc"]
    if hg:
        c = card("hgstgn")
        m["summary"]["hgstgn_over_base_rate"] = hg["pr_auc"] / c["base_rate"]
        m.setdefault("compute", {})["hgstgn_params"] = c["params"].get("n_params")
    if a.compute and os.path.exists(a.compute):
        m.setdefault("compute", {}).update(json.load(open(a.compute)))
    # data.* feature and graph counts from the C3 outputs (cube dims p, q, r = per-block history, hazard, static)
    rf = os.path.join(ek.P["results"], "features")
    fs = json.load(open(os.path.join(rf, "feature_sets.json")))
    g = json.load(open(os.path.join(rf, "graph_stats.json")))
    tabs = [os.path.join(ek.P["features"], f"tabular_{s}.parquet") for s in ("pre", "train", "val", "test")]
    m["data"] = {"n_features_tabular": len(fs["local+nbr"]),
                 "n_hist_feat": sum(c.startswith("h_") and c.endswith("_b0") for c in fs["groups"]["hist"]),
                 "n_fcst_feat": len(fs["groups"]["fcst"]), "n_static_feat": len(fs["groups"]["static"]),
                 "graph_edges": g["undirected_edges"], "table_gb": round(sum(map(os.path.getsize, tabs)) / 1e9, 2)}
    out = update_metrics(os.path.join(ek.P["results"], "metrics.json"), m)
    print(json.dumps({k: (list(v) if isinstance(v, dict) else v) for k, v in out.items()}, indent=1, default=str))


if __name__ == "__main__":
    main()
