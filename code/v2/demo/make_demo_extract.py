"""Build the compact data file for the final-presentation demo (OutageCast web app).

Reads the saved TEST-year predictions (2024-2025) of the final models, the label and a few
day-ahead hazard inputs for every county-day, and LightGBM SHAP contributions for the
county-days a user is most likely to click on. Writes one .npz in $V2/demo/.
Nothing here retrains or changes a model; it only reads files written by the C5/C6 jobs.

usage (on a compute node, env active): python make_demo_extract.py
"""
import glob, json, os, sys, time
import numpy as np, pandas as pd, duckdb

t0 = time.time()
V2 = f"/scratch/YOUR_ACCOUNT/{os.environ['USER']}/v2"
PRED = f"{V2}/models/preds"
FEAT = f"{V2}/features/tabular_*.parquet"
GBM = f"{V2}/models/gbm/lgbm__local_nbr.txt"
FS = json.load(open(f"{V2}/results/features/feature_sets.json")) if os.path.exists(f"{V2}/results/features/feature_sets.json") else None
OUT = os.environ.get("DEMO_OUT", f"{V2}/demo")   # ~/v2_demo when /work/hdd/YOUR_ACCOUNT is over quota (2026-11-30)
os.makedirs(OUT, exist_ok=True)
def log(*a): print(f"[{time.time()-t0:6.1f}s]", *a, flush=True)

log("pred files:", sorted(os.path.basename(p) for p in glob.glob(f"{PRED}/*_test.parquet")))
base = pd.read_parquet(f"{PRED}/ensemble_test.parquet")
base["day"] = pd.to_datetime(base["day"])
fips = np.array(sorted(base.fips.astype(str).str.zfill(5).unique()))
days = np.unique(pd.to_datetime(base.day).values.astype("datetime64[ns]").astype(np.int64))
D, N = len(days), len(fips)
FI, DI = pd.Index(fips), pd.Index(days)
log(f"grid D={D} days x N={N} counties; ensemble rows={len(base)} pos={int(base.y.sum())}")

def grid_idx(df):
    f = FI.get_indexer(df.fips.astype(str).str.zfill(5))
    d = DI.get_indexer(pd.to_datetime(df.day).values.astype("datetime64[ns]").astype(np.int64))
    ok = (f >= 0) & (d >= 0)
    return d[ok], f[ok], ok

out = {}
y = np.full((D, N), -1, np.int8)
r, c, ok = grid_idx(base); y[r, c] = base.y.values[ok]
out["y"] = y

MODELS = ["ensemble", "lgbm__local_nbr", "hgstgn", "xgb__local_nbr", "catboost__local_nbr", "tabm",
          "rf", "logreg", "persistence", "climatology"]
kept = []
for m in MODELS:
    p = f"{PRED}/{m}_test.parquet"
    if not os.path.exists(p):
        log("missing", m); continue
    d = pd.read_parquet(p)
    a = np.full((D, N), np.nan, np.float32)
    r, c, ok = grid_idx(d); a[r, c] = d.score.values[ok].astype(np.float32)
    yy = np.full((D, N), -1, np.int8); yy[r, c] = d.y.values[ok]
    agree = float((yy[y >= 0] == y[y >= 0]).mean())
    out[f"s_{m}"] = a.astype(np.float16) if m not in ("persistence", "climatology") else a
    kept.append(m); log(f"{m}: rows={len(d)} label agreement with ensemble grid={agree:.6f}")

# ---- labels, magnitude and a few day-ahead inputs (the things a forecaster would see at 18:00 on D-1)
FAM = ["wind", "winter_ice", "tropical", "flood", "heat", "cold", "fire", "convective"]
cols = ["fips", "day", "bad_mcc", "in_main", "y_main", "ymag", "data_issue", "spc_d2", "ero_d2",
        "h_max_b0", "avg30", "clim", "st_log_mcc", "st_lat", "st_lon"] + [f"lvl_{f}" for f in FAM]
con = duckdb.connect()
have = set(con.execute(f"SELECT * FROM read_parquet('{FEAT}') LIMIT 0").df().columns)
cols = [c for c in cols if c in have]
log("feature columns used:", cols)
F = con.execute(f"SELECT {', '.join(cols)} FROM read_parquet('{FEAT}') WHERE split='test'").df()
log("test feature rows (incl. bad-MCC):", len(F))
bad = sorted(F.loc[F.bad_mcc.astype(bool), "fips"].astype(str).str.zfill(5).unique().tolist()) if "bad_mcc" in F else []
r, c, ok = grid_idx(F)
for col, dt in [("ymag", np.float32), ("h_max_b0", np.float32), ("avg30", np.float32), ("clim", np.float32),
                ("spc_d2", np.uint8), ("ero_d2", np.uint8), ("data_issue", np.uint8)] + [(f"lvl_{f}", np.uint8) for f in FAM]:
    if col not in F: continue
    fill = np.nan if dt == np.float32 else 0
    a = np.full((D, N), fill, dt)
    v = F[col].values[ok]
    a[r, c] = np.nan_to_num(v.astype(np.float64), nan=(np.nan if dt == np.float32 else 0)).astype(dt)
    out[f"f_{col}"] = a
st = F.groupby(F.fips.astype(str).str.zfill(5))[["st_log_mcc", "st_lat", "st_lon"]].first()
st = st.reindex(fips)
out["mcc"] = np.round(np.expm1(st.st_log_mcc.values)).astype(np.float64) if "st_log_mcc" in st else np.zeros(N)
out["lat"], out["lon"] = st.st_lat.values.astype(np.float32), st.st_lon.values.astype(np.float32)
yf = np.full((D, N), -1, np.int8); yf[r, c] = F.y_main.values[ok].astype(np.int8)
log("label check features vs preds:", float((yf[y >= 0] == y[y >= 0]).mean()))

# ---- LightGBM SHAP (log-odds contributions) for: all observed outages, every county-day above the
#      validation F1 threshold of the ensemble, and the top 60 ensemble scores of each day.
import lightgbm as lgb
bst = lgb.Booster(model_file=GBM)
fn = bst.feature_name()
if fn and fn[0] == "Column_0":
    # trained on numpy arrays (run_gbm.py): names come from the feature set, as in run_c6.py shap_lgbm
    fn = FS["local+nbr"]
    assert len(fn) == bst.num_feature(), (len(fn), bst.num_feature())
log("GBM features:", len(fn))
ens = out["s_ensemble"].astype(np.float32)
sel = (y == 1)
thr = 0.26507052779197693
sel |= np.nan_to_num(ens) >= thr
top = np.argsort(-np.nan_to_num(ens, nan=-1), axis=1)[:, :60]
sel[np.repeat(np.arange(D), 60), top.ravel()] = True
sel &= (y >= 0)
rr, cc = np.nonzero(sel)
log("SHAP rows:", len(rr))
X = con.execute(f"SELECT fips, day, {', '.join(fn)} FROM read_parquet('{FEAT}') WHERE split='test'").df()
xr, xc, xok = grid_idx(X)
X = X.loc[xok].assign(r=xr, c=xc)
X = X.loc[sel[X.r.values, X.c.values]].reset_index(drop=True)
log("SHAP rows matched:", len(X))
contrib = bst.predict(X[fn].to_numpy(np.float32), pred_contrib=True)   # (n, F+1), last = bias
logit = bst.predict(X[fn].to_numpy(np.float32), raw_score=True)
log("SHAP additivity max error:", float(np.abs(contrib.sum(1) - logit).max()))
grp = {}
if FS:
    g = FS["groups"]
    for f in fn:
        grp[f] = ("neighbours" if f in FS.get("nbr", []) or f.startswith("nbr_") else
                  "forecast" if f in g.get("fcst", []) else
                  "outage_history" if f in g.get("hist", []) or f == "avg30" else
                  "climatology" if f == "clim" else
                  "county_profile" if f in g.get("static", []) else
                  "calendar" if f in g.get("cal", []) else "other")
else:
    for f in fn:
        grp[f] = ("neighbours" if f.startswith("nbr_") else "forecast" if f.startswith(("lvl_", "n_", "hrs_", "spc", "ero", "has_")) else
                  "outage_history" if f.startswith(("h_", "w3_", "w7_", "avg30")) else "climatology" if f == "clim" else
                  "county_profile" if f.startswith("st_") else "calendar" if f.startswith("cal_") else "other")
GN = ["forecast", "neighbours", "outage_history", "climatology", "county_profile", "calendar", "other"]
G = np.zeros((len(X), len(GN)), np.float32)
for j, f in enumerate(fn):
    G[:, GN.index(grp[f])] += contrib[:, j]
k = 6
topi = np.argsort(-np.abs(contrib[:, :-1]), axis=1)[:, :k]
topv = np.take_along_axis(contrib[:, :-1], topi, 1)
topx = np.take_along_axis(X[fn].to_numpy(np.float32), topi, 1)
out.update(shap_r=X.r.values.astype(np.int16), shap_c=X.c.values.astype(np.int16), shap_groups=G,
           shap_bias=contrib[:, -1].astype(np.float32), shap_logit=logit.astype(np.float32),
           shap_topi=topi.astype(np.int16), shap_topv=topv.astype(np.float32), shap_topx=topx.astype(np.float32))
# global mean |SHAP| per group on these rows (for the app's model page)
meta = dict(models=kept, days=[str(pd.Timestamp(int(d)).date()) for d in days], fips=fips.tolist(), bad_mcc_fips=bad,
            families=FAM, shap_group_names=GN, shap_feature_names=fn, ens_threshold=thr,
            feature_group=grp, created=time.strftime("%Y-%m-%dT%H:%M:%S"), source="make_demo_extract.py")
np.savez_compressed(f"{OUT}/demo_extract.npz", **out)
json.dump(meta, open(f"{OUT}/demo_meta.json", "w"))
log("wrote", f"{OUT}/demo_extract.npz", round(os.path.getsize(f"{OUT}/demo_extract.npz") / 1e6, 1), "MB")
print("RESULT: DEMO EXTRACT OK")
