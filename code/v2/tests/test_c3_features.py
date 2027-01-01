"""C3 leakage tests (Delta only: V2_DATA=1 and the C3 outputs present).

(a) 500 random rows: every history feature of blocks 0-2 and the window summaries, recomputed in plain Python from
    the cleaned 15-minute series using only snapshots stamped before the issue time, equals the tabular row.
(b) shift test: with the cutoff one hour later some features change; with it one hour earlier no snapshot at or
    after that earlier cutoff is used.
(c) climatology never includes the row's own year (recomputed for 100 training rows).
(d) cube slices equal the (transformed) tabular rows for 200 county-days.
Unit part (runs anywhere): eday mapping and block bounds around DST.
"""
import json
import os
import random
import sys
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "pipeline"))
import c3_history as hmod  # noqa: E402


def test_eday_and_block_bounds_dst():
    ts = pd.Series(pd.to_datetime(["2024-03-09 23:59", "2024-03-10 00:00", "2024-03-10 22:59", "2024-03-10 23:00"]))
    e = hmod.eday_of(ts, "America/Chicago")
    # 2024-03-09 23:59 UTC = 17:59 CST -> block ending 18:00 on 03-09; 00:00 UTC = 18:00 CST -> next block
    assert [str(x.date()) for x in e] == ["2024-03-09", "2024-03-10", "2024-03-10", "2024-03-11"]
    s, en = hmod.block_bounds(pd.Series(pd.to_datetime(["2024-03-10", "2024-07-01"])), "America/Chicago")
    assert s.iloc[0] == pd.Timestamp("2024-03-10 00:00") and en.iloc[0] == pd.Timestamp("2024-03-10 23:00")  # 23 h block
    assert en.iloc[1] - s.iloc[1] == pd.Timedelta(hours=24)


DATA = os.environ.get("V2_DATA") == "1" and os.path.exists(
    os.path.join(hmod.P["features"], "tabular_train.parquet")) and os.path.exists(os.path.join(hmod.P["cubes"], "meta.json"))
pytestmark_data = pytest.mark.skipif(not DATA, reason="Delta data test (V2_DATA=1 and C3 outputs)")
P = hmod.P
FAM = hmod.FAMILIES


def _sample(n, seed, split=None):
    import duckdb
    con = duckdb.connect()
    w = f"WHERE split = '{split}'" if split else "WHERE split IN ('train', 'val', 'test')"
    # half on rows with an outage in the last block, so the comparison is not dominated by zeros
    q = f"""(SELECT * FROM read_parquet('{P['features']}/tabular_*.parquet') {w} AND h_max_b0 > 0 USING SAMPLE {n // 2} ROWS (reservoir, {seed}))
        UNION ALL (SELECT * FROM read_parquet('{P['features']}/tabular_*.parquet') {w} USING SAMPLE {n - n // 2} ROWS (reservoir, {seed + 1}))"""
    return con.execute(q).df()


def _snap(fips, t0, t1):
    import duckdb
    con = duckdb.connect()
    ys = sorted({t0.year, t1.year})
    files = [os.path.join(P["processed"], "c1_parts", f"snap_{y}.parquet") for y in ys]
    return con.execute(f"""SELECT ts, cust, spike, dip FROM read_parquet({files}) WHERE fips = ? AND ts >= ? AND ts < ?
        ORDER BY ts""", [fips, t0, t1]).df()


def _feed(t0, t1):
    import duckdb
    files = [os.path.join(P["processed"], "c1_parts", f"feed_{y}.parquet") for y in sorted({t0.year, t1.year})]
    return set(duckdb.connect().execute(f"SELECT ts FROM read_parquet({files}) WHERE ts >= ? AND ts < ?", [t0, t1]).df().ts)


def hand_blocks(fips, day, zone, mcc, shift_h=0.0, k_max=14):
    """Plain-Python block features for blocks 0..k_max-1. Block k = [18:00 local on D-2-k, 18:00 local on D-1-k),
    every bound moved by shift_h hours. Returns (list of dicts, latest snapshot time used)."""
    tz = ZoneInfo(zone)
    d = pd.Timestamp(day).date()

    def cut(x):          # 18:00 local on date x, as naive UTC, shifted
        loc = datetime(x.year, x.month, x.day, hmod.HR, tzinfo=tz)
        return (loc.astimezone(timezone.utc) + timedelta(hours=shift_h)).replace(tzinfo=None)
    lo, hi = cut(d - timedelta(days=k_max + 1)), cut(d - timedelta(days=1))
    s = _snap(fips, lo, hi)
    feed = _feed(lo, hi)
    used = s.ts.max() if len(s) else None
    out = []
    for k in range(k_max):
        b0, b1 = cut(d - timedelta(days=2 + k)), cut(d - timedelta(days=1 + k))
        x = s[(s.ts >= b0) & (s.ts < b1)]
        ok = x[x.cust.notna() & ~x.spike & ~x.dip]
        slots = int((b1 - b0).total_seconds() // 900)
        nf = sum(1 for t in feed if b0 <= t < b1)
        out.append({"h_max": (ok.cust.max() if len(ok) else 0.0) / mcc, "h_mean": ok.cust.sum() / (mcc * slots),
                    "h_ch": ok.cust.sum() * 0.25 / mcc, "h_ge1": (ok.cust >= 0.01 * mcc).sum() * 0.25,
                    "h_ge5": (ok.cust >= 0.05 * mcc).sum() * 0.25, "h_cov": nf / slots,
                    "h_spk": int((x.spike | x.dip).sum()), "h_blank": int(x.cust.isna().sum()) / max(nf, 1)})
    return out, used


@pytestmark_data
def test_a_history_500_rows():
    cd = pd.read_parquet(os.path.join(P["processed"], "county_day.parquet"), columns=["fips", "zone", "mcc"]).drop_duplicates("fips")
    zm = dict(zip(cd.fips, cd.zone))
    mm = dict(zip(cd.fips, cd.mcc))
    rows = _sample(500, 340)
    bad = []
    for r in rows.itertuples(index=False):
        hb, used = hand_blocks(r.fips, r.day, zm[r.fips], mm[r.fips])
        rd = r._asdict()
        for k in range(3):
            for c, v in hb[k].items():
                if abs(rd[f"{c}_b{k}"] - v) > 1e-4 * (1 + abs(v)):
                    bad.append((r.fips, r.day, f"{c}_b{k}", rd[f"{c}_b{k}"], v))
        for name, (k0, k1) in {"w3_6": (3, 6), "w7_13": (7, 13)}.items():
            blk = hb[k0:k1 + 1]
            exp = {"max": max(b["h_max"] for b in blk), "ch": sum(b["h_ch"] for b in blk),
                   "ge5": sum(b["h_ge5"] for b in blk), "cov": float(np.mean([b["h_cov"] for b in blk]))}
            for s, v in exp.items():
                if abs(rd[f"{name}_{s}"] - v) > 1e-4 * (1 + abs(v)):
                    bad.append((r.fips, r.day, f"{name}_{s}", rd[f"{name}_{s}"], v))
        cutoff = datetime(*pd.Timestamp(r.day).timetuple()[:3], hmod.HR, tzinfo=ZoneInfo(zm[r.fips])) - timedelta(days=1)
        if used is not None:
            assert used < cutoff.astimezone(timezone.utc).replace(tzinfo=None)
    assert not bad, bad[:10]


@pytestmark_data
def test_b_shift():
    cd = pd.read_parquet(os.path.join(P["processed"], "county_day.parquet"), columns=["fips", "zone", "mcc"]).drop_duplicates("fips")
    zm, mm = dict(zip(cd.fips, cd.zone)), dict(zip(cd.fips, cd.mcc))
    rows = _sample(60, 7)
    changed = 0
    for r in rows.itertuples(index=False):
        base, _ = hand_blocks(r.fips, r.day, zm[r.fips], mm[r.fips], k_max=1)
        later, _ = hand_blocks(r.fips, r.day, zm[r.fips], mm[r.fips], shift_h=1.0, k_max=1)
        earlier, used = hand_blocks(r.fips, r.day, zm[r.fips], mm[r.fips], shift_h=-1.0, k_max=1)
        changed += any(abs(base[0][c] - later[0][c]) > 1e-9 for c in base[0])
        cut = datetime(*pd.Timestamp(r.day).timetuple()[:3], hmod.HR, tzinfo=ZoneInfo(zm[r.fips])) - timedelta(days=1, hours=1)
        if used is not None:
            assert used < cut.astimezone(timezone.utc).replace(tzinfo=None)
    assert changed > 0


@pytestmark_data
def test_c_climatology_own_year():
    import duckdb
    con = duckdb.connect()
    rows = _sample(100, 11, split="train")
    cdp = os.path.join(P["processed"], "county_day.parquet")
    tr0, tr1 = hmod.CFG["split"]["train"]
    for r in rows.itertuples(index=False):
        pos, n = con.execute(f"""SELECT sum(y_main::INT), count(*) FROM '{cdp}' WHERE fips = ? AND month = ?
            AND year BETWEEN {tr0} AND {tr1} AND year <> ?""", [r.fips, r.month, r.year]).fetchone()
        p = con.execute(f"""SELECT sum(y_main::INT) / count(*) FROM '{cdp}' WHERE month = ? AND year BETWEEN {tr0} AND {tr1}
            AND year <> ?""", [r.month, r.year]).fetchone()[0]
        exp = (pos + 30.0 * p) / (n + 30.0)
        assert abs(r.clim - exp) < 1e-9, (r.fips, r.day, r.clim, exp)


@pytestmark_data
def test_d_cubes_match_tabular():
    import c3_build as b
    meta = json.load(open(os.path.join(P["cubes"], "meta.json")))
    nidx = {f: i for i, f in enumerate(meta["nodes"])}
    didx = {d: i for i, d in enumerate(meta["days"])}
    hist = np.load(os.path.join(P["cubes"], "hist.npy"), mmap_mode="r")
    fcst = np.load(os.path.join(P["cubes"], "fcst.npy"), mmap_mode="r")
    y = np.load(os.path.join(P["cubes"], "y_main.npy"), mmap_mode="r")
    mask = np.load(os.path.join(P["cubes"], "mask.npy"), mmap_mode="r")
    rows = _sample(200, 23)
    hs, fsd = meta["stats"]["hist"], meta["stats"]["fcst"]
    h0 = rows[[f"{c}_b0" for c in hmod.HIST_COLS]].copy()
    h0.columns = hmod.HIST_COLS
    ht = (b.hist_transform(h0)[hmod.HIST_COLS].values - np.array(hs["mean"])) / np.array(hs["std"])
    ft = (b.fcst_transform(rows)[b.fcst_cols()].values - np.array(fsd["mean"])) / np.array(fsd["std"])
    for i, r in enumerate(rows.itertuples(index=False)):
        n, t = nidx[r.fips], didx[str(pd.Timestamp(r.day).date())]
        np.testing.assert_allclose(hist[n, t], ht[i], rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(fcst[n, t], ft[i], rtol=1e-4, atol=1e-4)
        assert y[n, t] == float(r.y_main) and bool(mask[n, t]) == bool(r.in_main)
        # block k of day t is block 0 of day t-k (consecutive calendar days, Dec 31 kept in the cube)
        h1 = rows[[f"{c}_b1" for c in hmod.HIST_COLS]].iloc[[i]].copy()
        h1.columns = hmod.HIST_COLS
        e1 = (b.hist_transform(h1)[hmod.HIST_COLS].values[0] - np.array(hs["mean"])) / np.array(hs["std"])
        np.testing.assert_allclose(hist[n, t - 1], e1, rtol=1e-4, atol=1e-4)
