"""C9 self-check: recompute headline numbers from saved files with code that does not share the evaluation kit,
and compare with results/metrics.json.

checks: test AP of HG-STGN, LightGBM, the ensemble and persistence (sklearn on saved predictions); test positive
rate and row count straight from processed/county_day.parquet; prediction files cover exactly the in-scope test rows.
usage: python verify_c9.py      writes results/verify/c9_check.json
"""
import json
import os
import sys

import duckdb
import pandas as pd
from sklearn.metrics import average_precision_score

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pipeline"))
from common import load_config  # noqa: E402

P = load_config()["paths"]
M = json.load(open(os.path.join(P["results"], "metrics.json")))
PRED = os.path.join(P["v2"], "models", "preds")
out = {"checks": []}


def check(name, recomputed, reported, tol=1e-6):
    ok = reported is not None and abs(recomputed - reported) <= tol
    out["checks"].append({"name": name, "recomputed": recomputed, "reported": reported, "ok": bool(ok)})
    print(("OK  " if ok else "BAD ") + name, recomputed, reported, flush=True)


con = duckdb.connect()
cd = os.path.join(P["processed"], "county_day.parquet")
n, pos = con.execute(f"SELECT count(*), sum(y_main::INT) FROM '{cd}' WHERE in_main AND year BETWEEN 2024 AND 2025").fetchone()
check("data.test.rate", pos / n, M["data"]["test"]["rate"], 1e-12)
check("data.test.rows", float(n), float(M["data"]["test"]["rows"]), 0)
lg = M["models"]["lgbm"]["params"]["features"].replace("+", "_")
for mid, card_id in (("hgstgn", "hgstgn"), ("lgbm", f"lgbm__{lg}"), ("ensemble", "ensemble"), ("persistence", "persistence")):
    f = os.path.join(PRED, f"{card_id}_test.parquet")
    if not os.path.exists(f):
        out["checks"].append({"name": f"models.{mid}.pr_auc", "ok": False, "note": "prediction file missing"})
        continue
    d = pd.read_parquet(f)
    if mid == "hgstgn":       # headline is the mean over seeds of per-seed AP
        seeds = sorted(x for x in os.listdir(PRED) if x.startswith("hgstgn_seed") and x.endswith("_test.parquet"))
        ap = sum(average_precision_score(pd.read_parquet(os.path.join(PRED, s)).y, pd.read_parquet(os.path.join(PRED, s)).score)
                 for s in seeds) / len(seeds)
    else:
        ap = average_precision_score(d.y, d.score)
    # 1e-7: metrics.json is scored on float64 scores, prediction files store float32 (evalkit), and the rounding
    # ties about 40k LightGBM scores, which moves AP by about 1e-8 (srun 23296018, 2026-10-28)
    check(f"models.{mid}.pr_auc", float(ap), M["models"][mid]["pr_auc"], 1e-7)
    check(f"rows.{mid}", float(len(d)), float(n), 0)
    check(f"positives.{mid}", float(d.y.sum()), float(pos), 0)
os.makedirs(os.path.join(P["results"], "verify"), exist_ok=True)
out["all_ok"] = all(c["ok"] for c in out["checks"])
json.dump(out, open(os.path.join(P["results"], "verify", "c9_check.json"), "w"), indent=1, default=float)
print("ALL OK" if out["all_ok"] else "SOME CHECKS FAILED", flush=True)
