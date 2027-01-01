"""C5.1-2: non-learned baselines and the v1 learned baselines.

usage: python run_baselines.py simple            persistence, climatology, avg30
       python run_baselines.py logreg|dtree|rf    tuned on validation average precision

Non-learned scores are rankers, not probabilities. Their AP, ROC-AUC and top-1% numbers use the raw score. For Brier
and F1 they are mapped to probabilities with an isotonic fit on validation (monotone, so the ranking is unchanged);
this is stated in each model card (D-024). The learned baselines use the `local` feature set (no neighbour features),
as in v1, standardized with training statistics for logistic regression.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evalkit as ek  # noqa: E402

SEED = 340


def simple():
    from sklearn.isotonic import IsotonicRegression
    cols = ["h_max_b0", "clim", "avg30"]
    val, test = ek.load_split("val", columns=cols), ek.load_split("test", columns=cols)
    for mid, c, note in (("persistence", "h_max_b0", "max share out in the last 24 h block before the cutoff"),
                         ("climatology", "clim", "smoothed county-month rate, training years"),
                         ("avg30", "avg30", "mean share out over the 30 blocks before the cutoff (v1 ranker)")):
        t0 = time.time()
        v, t = val[["fips", "day", "y"]].copy(), test[["fips", "day", "y"]].copy()
        v["raw"], t["raw"] = val[c].values, test[c].values
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(v.raw, v.y)
        # ranking metrics on the raw score; Brier and F1 on the isotonic probability (same order, ties kept)
        v["score"], t["score"] = v.raw, t.raw
        m_rank = ek.evaluate(v, t, probabilistic=False)
        v["score"], t["score"] = iso.predict(v.raw), iso.predict(t.raw)
        m_prob = ek.evaluate(v, t, probabilistic=True)
        m = dict(m_rank)
        m.update(brier=m_prob["brier"], f1=m_prob["f1"], threshold=m_prob["threshold"])
        v["score"], t["score"] = v.raw, t.raw
        ek.save_preds(mid, "val", v)
        ek.save_preds(mid, "test", t)
        ek.save_card(mid, m, {"score": c, "note": note, "calibration": "isotonic on validation for Brier and F1"},
                     (time.time() - t0) / 60)


def learned(kind: str):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import average_precision_score as aps
    fs = ek.feature_sets()["local"]
    tr, val, test = (ek.load_split(s, columns=fs) for s in ("train", "val", "test"))
    X, Xv, Xt = (d[fs].to_numpy(np.float32) for d in (tr, val, test))
    y = tr.y.values
    t0 = time.time()
    trials = []
    if kind == "logreg":
        sc = StandardScaler().fit(X)
        X, Xv, Xt = (np.clip(sc.transform(a), -10, 10).astype(np.float32) for a in (X, Xv, Xt))
        grid = [{"C": c} for c in (0.001, 0.01, 0.1, 1.0)]
        make = lambda g: LogisticRegression(C=g["C"], class_weight="balanced", max_iter=300, solver="lbfgs")
    elif kind == "dtree":
        grid = [{"max_depth": d} for d in (4, 6, 8, 10, 12, 16)]
        make = lambda g: DecisionTreeClassifier(max_depth=g["max_depth"], min_samples_leaf=200, class_weight="balanced",
                                                random_state=SEED)
    else:
        grid = [{"min_samples_leaf": l, "max_features": f} for l, f in ((20, "sqrt"), (100, "sqrt"), (100, 0.3))]
        make = lambda g: RandomForestClassifier(n_estimators=300, max_samples=0.1, class_weight="balanced_subsample",
                                                n_jobs=-1, random_state=SEED, **g)
    best = None
    for g in grid:
        t1 = time.time()
        m = make(g).fit(X, y)
        ap = aps(val.y, m.predict_proba(Xv)[:, 1])
        trials.append({**g, "val_ap": ap, "sec": round(time.time() - t1, 1)})
        print(kind, trials[-1], flush=True)
        if best is None or ap > best[0]:
            best = (ap, g, m)
    _, g, m = best
    val["score"], test["score"] = m.predict_proba(Xv)[:, 1], m.predict_proba(Xt)[:, 1]
    # class weighting shifts the probabilities; Brier is reported on these raw outputs and noted
    ek.finish(kind, val, test, probabilistic=True, params={**g, "features": "local", "n_features": len(fs),
              "class_weight": "balanced", "grid": trials}, fit_minutes=(time.time() - t0) / 60)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["simple", "logreg", "dtree", "rf"])
    a = ap.parse_args()
    simple() if a.what == "simple" else learned(a.what)
