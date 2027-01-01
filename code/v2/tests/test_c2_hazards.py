"""C2 leakage tests.

Unit part (synthetic): the cutoff rule, the canary (a product issued one minute after the cutoff is ignored),
DST-correct cutoffs, outlook issuance choice.
Data part (V2_DATA=1, Delta): for 200 random county-days, rebuild the warning features from the raw D22 rows with
plain Python (only rows issued before the cutoff) and compare with features/hazard_day.parquet; real-data canary.
"""
import os
import random
import sys
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

duckdb = pytest.importorskip("duckdb")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "pipeline"))
import c2_hazards as c2  # noqa: E402


def _grid(fips="01001", zone="America/Chicago", days=(date(2024, 3, 10), date(2024, 7, 1))):
    it = c2.issue_times([zone], list(days))
    it["fips"] = fips
    return it


def test_issue_times_dst():
    it = _grid().set_index("day")
    # 2024-03-10 is spring-forward day: cutoff 18:00 CST on 03-09 = 00:00 UTC 03-10; day starts 06:00 UTC
    r = it.loc[pd.Timestamp("2024-03-10")]
    assert r.cutoff == pd.Timestamp("2024-03-10 00:00") and r.dstart == pd.Timestamp("2024-03-10 06:00")
    assert r.dend == pd.Timestamp("2024-03-11 05:00")              # 23-hour day
    r = it.loc[pd.Timestamp("2024-07-01")]
    assert r.cutoff == pd.Timestamp("2024-06-30 23:00") and r.dstart == pd.Timestamp("2024-07-01 05:00")
    ph = c2.issue_times(["America/Phoenix"], [date(2024, 7, 1)]).iloc[0]
    assert ph.cutoff == pd.Timestamp("2024-07-01 01:00")            # 18:00 MST, no DST


def _run(products):
    con = duckdb.connect()
    g = _grid(days=(date(2024, 7, 1),))
    con.register("g", g)
    con.register("p", pd.DataFrame(products))
    return c2.warning_features(con, "p", "g")


def _prod(fam="wind", level=3, iss="2024-06-30 20:00", exp="2024-07-01 12:00", etn=1):
    return {"fips": "01001", "family": fam, "level": level, "wfo": "BMX", "phenom": "HW", "sig": "W", "etn": etn,
            "init_iss": pd.Timestamp(iss), "init_exp": pd.Timestamp(exp)}


def test_allowed_product():
    w = _run([_prod()]).iloc[0]            # issued 15:00 CDT on D-1, valid into D
    assert w.lvl_wind == 3 and w.n_wind == 1 and w.hrs_wind == pytest.approx(7.0)   # 05:00 to 12:00 UTC


def test_canary_after_cutoff_ignored():
    # cutoff for 2024-07-01 in Chicago is 2024-06-30 23:00 UTC; one minute later must be ignored
    w = _run([_prod(iss="2024-06-30 23:01", etn=2)])
    assert len(w) == 0
    w = _run([_prod(iss="2024-06-30 22:59", etn=3)])
    assert len(w) == 1


def test_expiring_before_day_ignored():
    assert len(_run([_prod(iss="2024-06-30 12:00", exp="2024-07-01 05:00")])) == 0   # ends exactly at local midnight
    assert len(_run([_prod(iss="2024-06-30 12:00", exp="2024-07-01 05:15")])) == 1


def test_max_level_and_distinct_events():
    w = _run([_prod(level=1, etn=1), _prod(level=3, etn=2), _prod(level=3, etn=2)]).iloc[0]
    assert w.lvl_wind == 3 and w.n_wind == 2


def test_outlook_latest_issuance_before_cutoff():
    con = duckdb.connect()
    g = _grid(days=(date(2024, 7, 1),))
    con.register("grid", g)
    con.register("iss", pd.DataFrame({"kind": ["C", "C", "C"], "valid_day": [pd.Timestamp("2024-07-01")] * 3,
                                      "prodiss": pd.to_datetime(["2024-06-30 06:00", "2024-06-30 17:30", "2024-06-30 23:30"])}))
    con.register("oc", pd.DataFrame({"kind": ["C", "C", "C"], "fips": ["01001"] * 3,
                                     "prodiss": pd.to_datetime(["2024-06-30 06:00", "2024-06-30 17:30", "2024-06-30 23:30"]),
                                     "cat_a10": [2, 3, 6]}))
    o = c2.outlook_features(con, "grid", "C", "cat_a10").iloc[0]
    assert o.cat_c == 3 and o.has_c == 1          # the 23:30 UTC issuance is after the 23:00 UTC cutoff


# ---------------------------------------------------------------------------------------------- data part
DATA = os.environ.get("V2_DATA") == "1" and os.path.exists(os.path.join(c2.P["features"], "hazard_day.parquet"))


@pytest.mark.skipif(not DATA, reason="Delta data test (V2_DATA=1 and hazard_day.parquet)")
def test_rebuild_200_county_days_from_raw_rows():
    import pyogrio
    hz = pd.read_parquet(os.path.join(c2.P["features"], "hazard_day.parquet"))
    zmap = pd.read_parquet(os.path.join(c2.OUTP, "zone_county_map.parquet"))
    st = c2.land_states()
    zones = {z["fips"]: z["zone"] for z in c2.county_zone_table(c2.RAW)}
    allkeys = set(zmap[["NWS_UGC", "akey"]].itertuples(index=False, name=None))
    d3 = pd.DataFrame([r[:7] for r in c2.nws_zone_county(c2.RAW)], columns=["st", "zn", "cwa", "name", "stzone", "cname", "fips"])
    d3["ugc"] = d3.st + "Z" + d3.zn.str.zfill(3)
    rng = random.Random(340)
    # 100 county-days from each of two years (one file read per year keeps the test short); half of them on days with
    # an allowed product so the comparison is not dominated by zeros
    picks = []
    for y in (2019, 2024):
        sub = hz[(pd.to_datetime(hz.day).dt.year == y) & (pd.to_datetime(hz.day).dt.month <= 11)]
        pos = sub[sub[[f"lvl_{f}" for f in c2.FAMILIES]].max(axis=1) > 0]
        picks += [tuple(r) for r in pos.sample(50, random_state=rng.randrange(10**6))[["fips", "day"]].values]
        picks += [tuple(r) for r in sub.sample(50, random_state=rng.randrange(10**6))[["fips", "day"]].values]
    assert len(picks) == 200
    raw = {}
    for y in (2019, 2024):
        frames = []
        for yy in (y - 1, y):    # a product for early January can be issued in the previous year's file
            d = pyogrio.read_dataframe(c2.wwa_path(yy), columns=["WFO", "PHENOM", "SIG", "ETN", "GTYPE", "NWS_UGC",
                                                                  "AREA_KM2", "INIT_ISS", "INIT_EXP"], read_geometry=False)
            frames.append(d[(d.GTYPE == "C") & d.PHENOM.isin(c2.PH2FAM)])
        raw[y] = pd.concat(frames, ignore_index=True)
    bad = []
    for fips, day in picks:
        day = pd.Timestamp(day).date()
        tz = ZoneInfo(zones[fips])
        cut = datetime(day.year, day.month, day.day, tzinfo=tz) - timedelta(hours=24 - c2.CFG["issue_hour_local"])
        cut = cut.astimezone(timezone.utc).replace(tzinfo=None)
        ds = datetime(day.year, day.month, day.day, tzinfo=tz).astimezone(timezone.utc).replace(tzinfo=None)
        n = day + timedelta(days=1)
        de = datetime(n.year, n.month, n.day, tzinfo=tz).astimezone(timezone.utc).replace(tzinfo=None)
        r = raw[day.year]
        ab = {v: k for k, v in st.items()}[fips[:2]]
        mine = set(zmap[zmap.fips == fips][["NWS_UGC", "akey"]].itertuples(index=False, name=None))
        d3mine = set(d3[d3.fips == fips].ugc)
        exp = {f: [0, set(), 0.0] for f in c2.FAMILIES}
        for row in r[r.NWS_UGC.str[:2] == ab].itertuples(index=False):
            if row.NWS_UGC[2] == "C":
                if row.NWS_UGC[3:6] != fips[2:]:
                    continue
            else:
                key = (row.NWS_UGC, float(np.round(float(row.AREA_KM2), 2)))
                if key in allkeys:
                    if key not in mine:
                        continue
                elif row.NWS_UGC not in d3mine:     # zone key without geometry: pipeline falls back to D3 by code
                    continue
            iss = datetime.strptime(row.INIT_ISS, "%Y%m%d%H%M")
            ex = datetime.strptime(row.INIT_EXP, "%Y%m%d%H%M")
            if not (iss < cut and ex > ds) or ex - iss > timedelta(days=c2.MAX_VALID_DAYS):
                continue
            f = c2.PH2FAM[row.PHENOM]
            e = exp[f]
            e[0] = max(e[0], c2.H["sig_level"].get(row.SIG, 0))
            e[1].add((row.WFO, row.PHENOM, row.SIG, row.ETN))
            e[2] = max(e[2], (min(ex, de) - ds).total_seconds() / 3600)
        got = hz[(hz.fips == fips) & (pd.to_datetime(hz.day).dt.date == day)].iloc[0]
        for f, (lv, ev, hrs) in exp.items():
            if got[f"lvl_{f}"] != lv or got[f"n_{f}"] != len(ev) or abs(got[f"hrs_{f}"] - hrs) > 1e-3:
                bad.append((fips, day, f, (got[f"lvl_{f}"], got[f"n_{f}"], got[f"hrs_{f}"]), (lv, len(ev), hrs)))
    assert not bad, bad[:10]


@pytest.mark.skipif(not DATA, reason="Delta data test")
def test_real_canary():
    con = duckdb.connect()
    pr = pd.read_parquet(os.path.join(c2.OUTP, "nws_county_products.parquet"), filters=[("fips", "==", "48201")])
    g = c2.build_grid(days=[date(2024, 7, 8)])
    g = g[g.fips == "48201"]
    con.register("g", g)
    con.register("p", pr)
    before = c2.warning_features(con, "p", "g")
    fake = pr.iloc[:1].copy()
    fake["family"], fake["level"], fake["etn"] = "wind", 3, "99999"
    fake["init_iss"] = g.cutoff.iloc[0] + pd.Timedelta(minutes=1)
    fake["init_exp"] = g.dend.iloc[0]
    con.register("p2", pd.concat([pr, fake], ignore_index=True))
    after = c2.warning_features(con, "p2", "g")
    pd.testing.assert_frame_equal(before.reset_index(drop=True), after.reset_index(drop=True))
