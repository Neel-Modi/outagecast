"""C3.3-C3.7: climatology, calendar, neighbour aggregates, tabular tables and HG-STGN day cubes.

usage: python c3_build.py tabular | cubes
inputs : processed/county_day.parquet, features/{hist_eday,hazard_day,static,graph_edges}.parquet,
         results/hazards/outlook_share_choice.json
outputs: features/tabular_{pre,train,val,test}.parquet (every in-scope county-day, flags kept so the bad-MCC and
         2015-start sensitivity runs can filter), results/features/feature_sets.json,
         cubes/{hist,fcst,static,cal,y_main,y_peak5,y_t1,y_t2,ymag,mask,edge_index}.npy + cubes/meta.json

History in the tabular table: blocks 0, 1, 2 one by one (all 16 block features), then summaries of blocks 3-6 and
7-13. The cubes keep every block (the model reads hist[:, t-k]). avg30 = mean share out over the 30 blocks before
the cutoff (the v1 ranker). Climatology = smoothed county-month rate on training years, leave-one-year-out for
training rows, so a row never sees its own label (C3.3).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from c3_history import HIST_COLS  # noqa: E402
from common import load_config  # noqa: E402

CFG = load_config()
P = CFG["paths"]
F = P["features"]
RES = os.path.join(P["results"], "features")
FAMILIES = list(CFG["hazards"]["families"])
TR0, TR1 = CFG["split"]["train"]
CLIM_M = 30.0               # prior weight (county-days) toward the national month rate
NBR_COLS = [f"lvl_{f}" for f in FAMILIES] + ["spc_d2", "ero_d2", "h_max_b0", "h_ge5_b0", "h_ch_b0"]
WIN = {"w3_6": (3, 6), "w7_13": (7, 13)}
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def connect():
    import duckdb
    con = duckdb.connect()
    con.execute(f"SET temp_directory='{P['v2']}/tmp/duck'; SET preserve_insertion_order=false")
    return con


def outlook_cols() -> dict:
    return json.load(open(os.path.join(P["results"], "hazards", "outlook_share_choice.json")))


def build_base(con):
    """Every in-scope county x label day with labels, flags, history, hazards, calendar and climatology."""
    oc = outlook_cols()
    con.execute(f"CREATE OR REPLACE TABLE h AS SELECT * FROM '{F}/hist_eday.parquet'")
    # rolling summaries over the complete eday grid (one row per county and eday)
    win_sql = []
    for name, (k0, k1) in WIN.items():
        n = k1 - k0 + 1
        fr = f"OVER (PARTITION BY fips ORDER BY eday ROWS BETWEEN {n - 1} PRECEDING AND CURRENT ROW)"
        hz = " + ".join(f"h_n_{f}" for f in FAMILIES)
        win_sql += [f"max(h_max) {fr} AS {name}_max", f"sum(h_ch) {fr} AS {name}_ch", f"sum(h_ge1) {fr} AS {name}_ge1",
                    f"sum(h_ge5) {fr} AS {name}_ge5", f"avg(h_cov) {fr} AS {name}_cov", f"sum(h_spk) {fr} AS {name}_spk",
                    f"sum({hz}) {fr} AS {name}_hz"]
    con.execute(f"""CREATE OR REPLACE TABLE hw AS SELECT fips, eday, {', '.join(win_sql)},
        avg(h_mean) OVER (PARTITION BY fips ORDER BY eday ROWS BETWEEN 29 PRECEDING AND CURRENT ROW) AS avg30,
        count(*) OVER (PARTITION BY fips ORDER BY eday ROWS BETWEEN 29 PRECEDING AND CURRENT ROW) AS avg30_n FROM h""")
    blocks = []
    joins = []
    for k in range(3):
        blocks += [f"b{k}.{c} AS {c}_b{k}" for c in HIST_COLS]
        joins.append(f"LEFT JOIN h b{k} ON b{k}.fips = c.fips AND b{k}.eday = c.day - INTERVAL {k + 1} DAY")
    wsel = []
    for name, (k0, k1) in WIN.items():
        wsel += [f"{a}.{name}_{s} AS {name}_{s}" for a in (name,) for s in ("max", "ch", "ge1", "ge5", "cov", "spk", "hz")]
        joins.append(f"LEFT JOIN hw {name} ON {name}.fips = c.fips AND {name}.eday = c.day - INTERVAL {k0 + 1} DAY")   # window ends at its newest block
    joins.append("LEFT JOIN hw a30 ON a30.fips = c.fips AND a30.eday = c.day - INTERVAL 1 DAY")
    hzcols = [f"{p}_{f}" for f in FAMILIES for p in ("lvl", "n", "hrs")]
    con.execute(f"""CREATE OR REPLACE TABLE base AS SELECT c.fips, c.day, c.year, c.month, c.split, c.in_main, c.bad_mcc,
          c.y_main, c.y_peak5, c.y_t1, c.y_t2, ln(1 + c.cust_hours_share) AS ymag, c.data_issue,
          {', '.join(blocks)}, {', '.join(wsel)}, a30.avg30 AS avg30,
          {', '.join('z.' + x for x in hzcols)}, z.{oc['spc']} AS spc_d2, z.{oc['ero']} AS ero_d2, z.has_spc_d2, z.has_ero_d2
        FROM '{P['processed']}/county_day.parquet' c {' '.join(joins)}
        LEFT JOIN '{F}/hazard_day.parquet' z ON z.fips = c.fips AND z.day = c.day""")
    log("base", con.execute("SELECT count(*) FROM base").fetchone())


def add_climatology(con):
    """Smoothed county-month rate (main label) from training years. Training rows: leave-one-year-out."""
    con.execute(f"""CREATE OR REPLACE TABLE cy AS SELECT fips, month, year, sum(y_main::INT) AS pos, count(*) AS n
        FROM base WHERE year BETWEEN {TR0} AND {TR1} GROUP BY 1, 2, 3""")
    con.execute("CREATE OR REPLACE TABLE ny AS SELECT month, year, sum(pos) AS pos, sum(n) AS n FROM cy GROUP BY 1, 2")
    con.execute(f"""CREATE OR REPLACE TABLE clim AS
        WITH yrs AS (SELECT DISTINCT year FROM base),
        c AS (SELECT y.year AS tyear, cy.fips, cy.month, sum(cy.pos) AS pos, sum(cy.n) AS n
              FROM yrs y JOIN cy ON cy.year <> y.year OR y.year NOT BETWEEN {TR0} AND {TR1} GROUP BY 1, 2, 3),
        nm AS (SELECT y.year AS tyear, ny.month, sum(ny.pos) / sum(ny.n) AS p
               FROM yrs y JOIN ny ON ny.year <> y.year OR y.year NOT BETWEEN {TR0} AND {TR1} GROUP BY 1, 2)
        SELECT c.tyear AS year, c.fips, c.month, (c.pos + {CLIM_M} * nm.p) / (c.n + {CLIM_M}) AS clim
        FROM c JOIN nm ON nm.tyear = c.tyear AND nm.month = c.month""")
    con.execute("""CREATE OR REPLACE TABLE base2 AS SELECT b.*, coalesce(k.clim, 0) AS clim FROM base b
        LEFT JOIN clim k ON k.year = b.year AND k.fips = b.fips AND k.month = b.month""")


def calendar(days: pd.Series) -> pd.DataFrame:
    from pandas.tseries.holiday import USFederalHolidayCalendar
    d = pd.to_datetime(days)
    hol = USFederalHolidayCalendar().holidays(start=d.min(), end=d.max())
    doy = d.dt.dayofyear.values
    return pd.DataFrame({"cal_doy_sin": np.sin(2 * np.pi * doy / 365.25), "cal_doy_cos": np.cos(2 * np.pi * doy / 365.25),
                         "cal_dow": d.dt.dayofweek.values, "cal_holiday": d.isin(hol).astype("int8").values})


def cmd_tabular(a):
    os.makedirs(RES, exist_ok=True)
    con = connect()
    build_base(con)
    add_climatology(con)
    days = con.execute("SELECT DISTINCT day FROM base2 ORDER BY 1").df().day
    cal = calendar(days)
    cal.insert(0, "day", pd.to_datetime(days).values)
    con.register("cal_df", cal)
    con.execute(f"CREATE OR REPLACE TABLE st AS SELECT * FROM '{F}/static.parquet'")
    con.execute(f"CREATE OR REPLACE TABLE e AS SELECT * FROM '{F}/graph_edges.parquet'")
    nb = ", ".join(f"avg(t.{c}) AS nbr_mean_{c}, max(t.{c}) AS nbr_max_{c}" for c in NBR_COLS)
    con.execute(f"""CREATE OR REPLACE TABLE nbr AS SELECT e.src AS fips, t.day, {nb}
        FROM e JOIN (SELECT fips, day, {', '.join(NBR_COLS)} FROM base2) t
        ON t.fips = e.dst GROUP BY 1, 2""")
    log("neighbour aggregates")
    con.execute("""CREATE OR REPLACE TABLE tab AS SELECT b.*, s.* EXCLUDE (fips), k.* EXCLUDE (day), n.* EXCLUDE (fips, day)
        FROM base2 b LEFT JOIN st s ON s.fips = b.fips LEFT JOIN cal_df k ON k.day = b.day
        LEFT JOIN nbr n ON n.fips = b.fips AND n.day = b.day ORDER BY b.fips, b.day""")
    cols = [r[0] for r in con.execute("DESCRIBE tab").fetchall()]
    keys = ["fips", "day", "year", "month", "split", "in_main", "bad_mcc", "y_main", "y_peak5", "y_t1", "y_t2", "ymag",
            "data_issue"]
    nbr_cols = [c for c in cols if c.startswith("nbr_")]
    local = [c for c in cols if c not in keys and c not in nbr_cols]
    # nulls: neighbour aggregates of isolated counties and outlooks before their first issue -> 0 (flags exist)
    fill = ", ".join(f"coalesce({c}, 0) AS {c}" if c in nbr_cols or c in local else c for c in cols)
    for sp in ("pre", "train", "val", "test"):
        out = os.path.join(F, f"tabular_{sp}.parquet")
        con.execute(f"COPY (SELECT {fill} FROM tab WHERE split = '{sp}') TO '{out}' (FORMAT parquet, COMPRESSION zstd)")
        log("wrote", out, con.execute(f"SELECT count(*), sum(in_main::INT) FROM '{out}'").fetchone())
    groups = {"hist": [c for c in local if c.endswith(("_b0", "_b1", "_b2")) or c.startswith(("w3_6", "w7_13"))],
              "fcst": [c for c in local if c.startswith(("lvl_", "n_", "hrs_", "spc_", "ero_", "has_"))],
              "static": [c for c in local if c.startswith("st_")], "cal": [c for c in local if c.startswith("cal_")],
              "baseline_scores": ["h_max_b0", "clim", "avg30"]}
    fs = {"keys": keys, "local": local, "local+nbr": local + nbr_cols, "nbr": nbr_cols, "groups": groups}
    json.dump(fs, open(os.path.join(RES, "feature_sets.json"), "w"), indent=1)
    sz = sum(os.path.getsize(os.path.join(F, f"tabular_{s}.parquet")) for s in ("pre", "train", "val", "test"))
    log("FEATURES", json.dumps({"local": len(local), "local+nbr": len(local) + len(nbr_cols), "table_gb": sz / 1e9}))


# ------------------------------------------------------------------------------------------------- cubes
HIST_LOG = {"h_ch", "h_ge1", "h_ge5", "h_spk"} | {f"h_n_{f}" for f in FAMILIES}


def hist_transform(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for c in HIST_COLS:
        v = df[c].astype("float64")
        out[c] = np.log1p(v.clip(lower=0)) if c in HIST_LOG else v.clip(0, 2)
    return out


def fcst_cols() -> list[str]:
    return ([f"{p}_{f}" for f in FAMILIES for p in ("lvl", "n", "hrs")] + ["spc_d2", "ero_d2", "has_spc_d2", "has_ero_d2"])


def fcst_transform(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for c in fcst_cols():
        v = df[c].astype("float64")
        out[c] = np.log1p(v) if c.startswith("n_") else (v / 24.0 if c.startswith("hrs_") else v)
    return out


def cmd_cubes(a):
    con = connect()
    os.makedirs(P["cubes"], exist_ok=True)
    fs = json.load(open(os.path.join(RES, "feature_sets.json")))
    nodes = sorted(con.execute(f"SELECT DISTINCT fips FROM '{P['processed']}/county_day.parquet'").df().fips)
    nidx = {f: i for i, f in enumerate(nodes)}
    y0, y1 = CFG["years"]["first_label"], CFG["years"]["last"]
    days = pd.date_range(f"{y0}-01-01", f"{y1}-12-30", freq="D")       # every calendar day, Dec 31 included (mask 0)
    didx = {d: i for i, d in enumerate(days)}
    N, T = len(nodes), len(days)
    # history block 0 for every calendar day t (eday t-1), straight from hist_eday
    h = con.execute(f"""SELECT fips, eday + INTERVAL 1 DAY AS day, {', '.join(HIST_COLS)} FROM '{F}/hist_eday.parquet'
        WHERE eday + INTERVAL 1 DAY BETWEEN DATE '{days[0].date()}' AND DATE '{days[-1].date()}'""").df()
    hi = h.fips.map(nidx).values, pd.to_datetime(h.day).map(didx).values
    ht = hist_transform(h)
    tab = pd.concat([pd.read_parquet(os.path.join(F, f"tabular_{s}.parquet"),
                                     columns=fs["keys"] + fcst_cols())
                     for s in ("pre", "train", "val", "test")], ignore_index=True)
    ti = tab.fips.map(nidx).values, pd.to_datetime(tab.day).map(didx).values
    ft = fcst_transform(tab)
    train_mask = np.zeros((N, T), bool)
    tm = (tab.in_main & (tab.year >= TR0) & (tab.year <= TR1)).values
    train_mask[ti[0][tm], ti[1][tm]] = True
    meta = {"nodes": nodes, "days": [str(d.date()) for d in days], "hist_cols": HIST_COLS, "fcst_cols": fcst_cols()}
    stats = {}
    for name, frame, idx, cols in (("hist", ht, hi, HIST_COLS), ("fcst", ft, ti, fcst_cols())):
        arr = np.zeros((N, T, len(cols)), np.float32)
        arr[idx[0], idx[1], :] = frame[cols].values.astype(np.float32)
        sel = arr[train_mask]
        mu, sd = sel.mean(0), sel.std(0)
        sd[sd < 1e-6] = 1.0
        arr = (arr - mu) / sd
        np.save(os.path.join(P["cubes"], f"{name}.npy"), arr.astype(np.float32))
        stats[name] = {"mean": mu.tolist(), "std": sd.tolist()}
        log(name, arr.shape)
        del arr, sel
    st = pd.read_parquet(os.path.join(F, "static.parquet")).set_index("fips").loc[nodes]
    sv = st.values.astype(np.float64)
    smu, ssd = sv.mean(0), sv.std(0)
    ssd[ssd < 1e-9] = 1.0
    np.save(os.path.join(P["cubes"], "static.npy"), ((sv - smu) / ssd).astype(np.float32))
    stats["static"] = {"cols": list(st.columns), "mean": smu.tolist(), "std": ssd.tolist()}
    cal = calendar(pd.Series(days))
    calm = np.column_stack([cal.cal_doy_sin, cal.cal_doy_cos, np.eye(7)[cal.cal_dow.values], cal.cal_holiday]).astype(np.float32)
    np.save(os.path.join(P["cubes"], "cal.npy"), calm)
    meta["cal_cols"] = ["doy_sin", "doy_cos"] + [f"dow_{i}" for i in range(7)] + ["holiday"]
    for k in ("y_main", "y_peak5", "y_t1", "y_t2", "ymag"):
        arr = np.zeros((N, T), np.float32)
        arr[ti[0], ti[1]] = tab[k].astype(np.float32).values
        np.save(os.path.join(P["cubes"], f"{k}.npy"), arr)
    mask = np.zeros((N, T), bool)
    mm = tab.in_main.values
    mask[ti[0][mm], ti[1][mm]] = True
    np.save(os.path.join(P["cubes"], "mask.npy"), mask)
    mask_all = np.zeros((N, T), bool)                    # incl. bad-MCC counties and 2015-2016 (sensitivity runs)
    mask_all[ti[0], ti[1]] = True
    np.save(os.path.join(P["cubes"], "mask_all.npy"), mask_all)
    e = pd.read_parquet(os.path.join(F, "graph_edges.parquet"))
    ei = np.vstack([e.src.map(nidx).values, e.dst.map(nidx).values]).astype(np.int64)
    np.save(os.path.join(P["cubes"], "edge_index.npy"), ei)
    meta["split_days"] = {k: [str(days[(days.year >= CFG["split"][k][0]) & (days.year <= CFG["split"][k][1])][0].date()),
                              str(days[(days.year >= CFG["split"][k][0]) & (days.year <= CFG["split"][k][1])][-1].date())]
                          for k in ("train", "val", "test")}
    meta["stats"] = stats
    meta["transforms"] = {"hist_log1p": sorted(HIST_LOG), "hist_clip_0_2": [c for c in HIST_COLS if c not in HIST_LOG],
                          "fcst": "n_ log1p, hrs_ / 24, others as is", "standardize": "train years, in_main rows only"}
    json.dump(meta, open(os.path.join(P["cubes"], "meta.json"), "w"))
    log("CUBES", json.dumps({"N": N, "T": T, "p": len(HIST_COLS), "q": len(fcst_cols()), "r": sv.shape[1],
                             "c": calm.shape[1], "E": int(ei.shape[1]), "mask_rows": int(mask.sum())}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["tabular", "cubes"])
    a = ap.parse_args()
    {"tabular": cmd_tabular, "cubes": cmd_cubes}[a.cmd](a)
