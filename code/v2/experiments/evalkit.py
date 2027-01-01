"""Shared C5/C6 evaluation: data loading, metrics, day-block bootstrap, thresholds, prediction files, model cards.

Every model writes
  v2/models/preds/{model_id}_{val,test}.parquet   (fips, day, y, score)
  v2/results/models/{model_id}.json               (metrics on test, val AP, threshold, config, fit time, job, commit)
make_metrics (C8) merges the model cards into results/metrics.json, so parallel jobs never write the same file.

Metric definitions (results contract): average precision (sklearn), ROC-AUC, Brier on probabilities, precision and
recall when the top 1% of test county-days by score are flagged, F1 at the threshold that maximizes F1 on validation.
95% intervals: 1,000 bootstrap resamples of whole test days (all counties of a resampled day move together).
"""
from __future__ import annotations

import json
import os
import socket
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_curve, roc_auc_score

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pipeline"))
from common import load_config  # noqa: E402

CFG = load_config()
P = dict(CFG["paths"])           # copy: smoke mode redirects outputs without touching CFG
P.setdefault("models", os.path.join(P["v2"], "models"))
SMOKE = os.environ.get("V2_SMOKE") == "1"      # smoke runs: about 10% of counties, outputs under v2/work/smoke
if SMOKE:
    P["results"] = os.path.join(P["work"], "smoke", "results")
    P["models"] = os.path.join(P["work"], "smoke", "models")
PRED = os.path.join(P["models"], "preds")
CARDS = os.path.join(P["results"], "models")
FS_PATH = os.path.join(CFG["paths"]["results"], "features", "feature_sets.json")


def feature_sets() -> dict:
    return json.load(open(FS_PATH))


def load_split(split: str, label: str = "main", columns=None, include_bad_mcc: bool = False, years=None) -> pd.DataFrame:
    """Rows of one split (in-scope main rows unless include_bad_mcc). `columns` = feature list (keys always added)."""
    import duckdb
    fs = feature_sets()
    cols = list(dict.fromkeys(fs["keys"] + (columns or [])))
    w = [f"split = '{split}'"] if split != "all" else ["TRUE"]
    if not include_bad_mcc:
        w.append("NOT bad_mcc")
    if years:
        w.append(f"year BETWEEN {years[0]} AND {years[1]}")
    if SMOKE:
        w.append("hash(fips) % 10 = 0")
    files = os.path.join(P["features"], "tabular_*.parquet")
    df = duckdb.connect().execute(f"SELECT {', '.join(cols)} FROM read_parquet('{files}') WHERE {' AND '.join(w)} "
                                  "ORDER BY fips, day").df()
    df["day"] = pd.to_datetime(df["day"]).astype("datetime64[ns]")     # one dtype in every prediction file and merge
    df["y"] = df[f"y_{label}"].astype("int8")
    for c in df.columns:
        if df[c].dtype == "float64":
            df[c] = df[c].astype("float32")
    return df


# ------------------------------------------------------------------------------------------------- metrics
def ap_ties(score: np.ndarray, y: np.ndarray, w: np.ndarray | None = None) -> float:
    """Average precision with sklearn's tie handling (one step per distinct score), optional row weights."""
    o = np.argsort(-score, kind="mergesort")
    s, yy = score[o], y[o].astype(np.float64)
    ww = np.ones_like(yy) if w is None else w[o].astype(np.float64)
    tp = np.cumsum(ww * yy)
    fp = np.cumsum(ww * (1 - yy))
    last = np.r_[np.nonzero(np.diff(s))[0], len(s) - 1]       # last index of each tie group
    tp, fp = tp[last], fp[last]
    if tp[-1] <= 0:
        return float("nan")
    prec = tp / np.maximum(tp + fp, 1e-12)
    rec = tp / tp[-1]
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def bootstrap_ap(score, y, day, n: int = 1000, seed: int = 0) -> tuple[float, float, np.ndarray]:
    """Day-block bootstrap: resample days with replacement; each row gets the count of its day as weight."""
    rng = np.random.default_rng(seed)
    days, inv = np.unique(day, return_inverse=True)
    o = np.argsort(-score, kind="mergesort")
    s, yy, ii = score[o], y[o].astype(np.float64), inv[o]
    last = np.r_[np.nonzero(np.diff(s))[0], len(s) - 1]
    out = np.empty(n)
    for b in range(n):
        cnt = np.bincount(rng.integers(0, len(days), len(days)), minlength=len(days)).astype(np.float64)
        w = cnt[ii]
        tp = np.cumsum(w * yy)[last]
        fp = np.cumsum(w * (1 - yy))[last]
        prec = tp / np.maximum(tp + fp, 1e-12)
        rec = tp / tp[-1]
        out[b] = np.sum(np.diff(np.r_[0.0, rec]) * prec)
    return float(np.quantile(out, 0.025)), float(np.quantile(out, 0.975)), out


def best_f1_threshold(score, y) -> tuple[float, float]:
    p, r, t = precision_recall_curve(y, score)
    f = 2 * p * r / np.maximum(p + r, 1e-12)
    i = int(np.nanargmax(f[:-1])) if len(t) else 0
    return float(t[i]) if len(t) else 0.5, float(f[i])


def top_k_pr(score, y, frac: float = 0.01) -> tuple[float, float]:
    k = max(1, int(round(frac * len(score))))
    idx = np.argpartition(-score, k - 1)[:k]
    tp = y[idx].sum()
    return float(tp / k), float(tp / max(y.sum(), 1))


def evaluate(val: pd.DataFrame, test: pd.DataFrame, probabilistic: bool, n_boot: int = 1000) -> dict:
    """val/test: DataFrames with y, score, day. Threshold from validation. Brier only for probabilities."""
    thr, f1v = best_f1_threshold(val.score.values, val.y.values)
    s, y = test.score.values.astype(np.float64), test.y.values.astype(np.int64)
    lo, hi, _ = bootstrap_ap(s, y, test.day.values, n=n_boot)
    pred = s >= thr
    tp = (pred & (y == 1)).sum()
    f1 = 2 * tp / max(pred.sum() + y.sum(), 1)
    p1, r1 = top_k_pr(s, y)
    m = {"pr_auc": float(average_precision_score(y, s)), "pr_auc_lo": lo, "pr_auc_hi": hi,
         "roc_auc": float(roc_auc_score(y, s)), "brier": float(brier_score_loss(y, np.clip(s, 0, 1))) if probabilistic else None,
         "p_at_1pct": p1, "r_at_1pct": r1, "f1": float(f1), "threshold": thr, "val_pr_auc": float(average_precision_score(val.y, val.score)),
         "val_f1_at_threshold": f1v, "test_rows": int(len(y)), "test_pos": int(y.sum()), "base_rate": float(y.mean())}
    return m


def commit() -> str:
    for f in ("COMMIT", "COMMIT_PARTIAL"):
        p = os.path.join(P["v2"], "code", f)
        if os.path.exists(p):
            return open(p).read().strip()
    return "unknown"


def hardware() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            return f"{torch.cuda.get_device_name(0)} x1, cpu x{os.environ.get('SLURM_CPUS_PER_TASK', '?')}"
    except Exception:
        pass
    return f"cpu x{os.environ.get('SLURM_CPUS_PER_TASK', os.cpu_count())}"


def save_preds(model_id: str, split: str, df: pd.DataFrame) -> None:
    os.makedirs(PRED, exist_ok=True)
    df[["fips", "day", "y", "score"]].assign(score=df.score.astype("float32"),
                                            day=pd.to_datetime(df.day).astype("datetime64[ns]")).to_parquet(
        os.path.join(PRED, f"{model_id}_{split}.parquet"), index=False)


def save_card(model_id: str, metrics: dict, params: dict, fit_minutes: float, extra: dict | None = None) -> dict:
    os.makedirs(CARDS, exist_ok=True)
    card = dict(metrics)
    card.update(fit_minutes=round(fit_minutes, 2), hardware=hardware(), params=params, model_id=model_id,
                job=os.environ.get("SLURM_JOB_ID"), node=socket.gethostname(), commit=commit(),
                created=time.strftime("%Y-%m-%dT%H:%M:%S"))
    if extra:
        card.update(extra)
    json.dump(card, open(os.path.join(CARDS, f"{model_id}.json"), "w"), indent=1, default=str)
    print("CARD", model_id, json.dumps({k: card[k] for k in ("pr_auc", "pr_auc_lo", "pr_auc_hi", "roc_auc", "val_pr_auc")}),
          flush=True)
    return card


def finish(model_id: str, val: pd.DataFrame, test: pd.DataFrame, probabilistic: bool, params: dict, fit_minutes: float,
           extra: dict | None = None) -> dict:
    save_preds(model_id, "val", val)
    save_preds(model_id, "test", test)
    return save_card(model_id, evaluate(val, test, probabilistic), params, fit_minutes, extra)


def finish_multi(model_id: str, vals: list, tests: list, params: dict, fit_minutes: float) -> dict:
    """Several seeds of one model. Point metrics = mean over seeds (seed-level values kept in the card). The 95%
    interval bootstraps whole test days and averages the seeds' AP inside each resample. Saved predictions are the
    seed-mean probability (used by the ensemble and the error analysis)."""
    per = [evaluate(v, t, probabilistic=True, n_boot=10) for v, t in zip(vals, tests)]
    keys = ["pr_auc", "roc_auc", "brier", "p_at_1pct", "r_at_1pct", "f1", "threshold", "val_pr_auc"]
    m = {k: float(np.mean([p[k] for p in per])) for k in keys}
    m["pr_auc_sd"] = float(np.std([p["pr_auc"] for p in per], ddof=1)) if len(per) > 1 else 0.0
    base = tests[0][["fips", "day", "y"]].reset_index(drop=True)
    for t in tests[1:]:
        assert (t.fips.values == base.fips.values).all() and (t.day.values == base.day.values).all()
    boots = np.array([bootstrap_ap(t.score.values.astype(np.float64), t.y.values, t.day.values, n=1000, seed=0)[2] for t in tests])
    mb = boots.mean(0)
    m.update(pr_auc_lo=float(np.quantile(mb, 0.025)), pr_auc_hi=float(np.quantile(mb, 0.975)), seeds=len(per),
             test_rows=per[0]["test_rows"], test_pos=per[0]["test_pos"], base_rate=per[0]["base_rate"])
    vmean = vals[0][["fips", "day", "y"]].copy()
    vmean["score"] = np.mean([v.score.values for v in vals], axis=0)
    tmean = base.copy()
    tmean["score"] = np.mean([t.score.values for t in tests], axis=0)
    save_preds(model_id, "val", vmean)
    save_preds(model_id, "test", tmean)
    for i, (v, t) in enumerate(zip(vals, tests)):
        save_preds(f"{model_id}_seed{i}", "test", t)
    return save_card(model_id, m, params, fit_minutes, extra={"seed_metrics": per,
                                                              "seed_mean_prob_pr_auc": float(average_precision_score(tmean.y, tmean.score))})
