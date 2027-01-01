"""C1 tests on the real data (Delta only; skipped unless V2_DATA=1 and the C1 outputs exist).

* hand calculation: for at least five county-days, an independent plain-Python implementation of the label rules,
  fed with raw rows pulled from the yearly CSV, must match processed/county_day.parquet
  (Hurricane Ian in Lee County FL, the 2024-07-09 Harris County TX spike, a 2018 day with blank values, more).
* row-count reconciliation between steps, determinism (benchmark run vs full run), time-zone checks on D45.
"""
import json
import os
import sys
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

if os.environ.get("V2_DATA") != "1":
    pytest.skip("data tests run on Delta only (set V2_DATA=1)", allow_module_level=True)
import duckdb  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "pipeline"))
from common import county_zone_table, load_config  # noqa: E402

CFG = load_config()
P = CFG["paths"]
CD_PATH = os.path.join(P["processed"], "county_day.parquet")
PARTS = os.path.join(P["processed"], "c1_parts")
if not os.path.exists(CD_PATH):
    pytest.skip("county_day.parquet not built yet", allow_module_level=True)
CON = duckdb.connect()
ZONES = {z["fips"]: z["zone"] for z in county_zone_table(P["raw"])}


def cd_row(fips, day):
    df = CON.execute(f"SELECT * FROM '{CD_PATH}' WHERE fips = ? AND day = ?", [fips, day]).df()
    assert len(df) == 1, (fips, day)
    return df.iloc[0]


# ------------------------------------------------------------ independent implementation (plain Python)
def hand_calc(fips: str, day: date, mcc: float) -> dict:
    zone = ZoneInfo(ZONES[fips])
    start = datetime(day.year, day.month, day.day, tzinfo=zone).astimezone(timezone.utc).replace(tzinfo=None)
    nxt = day + timedelta(days=1)
    end = datetime(nxt.year, nxt.month, nxt.day, tzinfo=zone).astimezone(timezone.utc).replace(tzinfo=None)
    f = os.path.join(P["raw"], "D1", f"eaglei_outages_{day.year}.csv")
    cols = CON.execute(f"DESCRIBE SELECT * FROM read_csv('{f}', all_varchar=true)").df().column_name.tolist()
    val = "customers_out" if "customers_out" in cols else "sum"
    lo = (start - timedelta(hours=1)).strftime("%Y-%m-%d %H:%M:%S")
    hi = (end + timedelta(hours=1)).strftime("%Y-%m-%d %H:%M:%S")
    raw = CON.execute(f"""SELECT run_start_time, "{val}" FROM read_csv('{f}', all_varchar=true)
        WHERE lpad(trim(fips_code), 5, '0') = ? AND run_start_time >= ? AND run_start_time < ?""", [fips, lo, hi]).fetchall()
    allts = CON.execute(f"""SELECT DISTINCT run_start_time FROM read_csv('{f}', all_varchar=true)
        WHERE run_start_time >= ? AND run_start_time < ?""", [lo, hi]).fetchall()

    def floor(s):
        t = datetime.strptime(s, "%Y-%m-%d %H:%M:%S")
        return t - timedelta(minutes=t.minute % 15, seconds=t.second)

    series = {}
    for s, v in raw:                    # floor, keep the larger value on a collision, blank = None
        t = floor(s)
        x = float(v) if v is not None and v.strip() != "" else None
        if t not in series or (x is not None and (series[t] is None or x > series[t])):
            series[t] = x
    feed = sorted({floor(s) for (s,) in allts})
    q = timedelta(minutes=15)
    nb = {t: x for t, x in series.items() if x is not None}
    q2 = 2 * q

    def is_spike(t, x):            # S05 rule, unless both 30-minute neighbours are >= 50% of the value (D-023)
        low = (x >= 1000 and (nb.get(t - q) is None or nb[t - q] < 0.05 * x)
               and (nb.get(t + q) is None or nb[t + q] < 0.05 * x))
        ctx = nb.get(t - q2) is not None and nb.get(t + q2) is not None and nb[t - q2] >= 0.5 * x and nb[t + q2] >= 0.5 * x
        return low and not ctx

    def is_dip(t, x):              # one-slot dropout (D-023)
        a, b = nb.get(t - q), nb.get(t + q)
        return a is not None and b is not None and a >= 1000 and b >= 1000 and x < 0.05 * a and x < 0.05 * b
    spike = {t: is_spike(t, x) or is_dip(t, x) for t, x in nb.items()}
    dips = {t for t, x in nb.items() if is_dip(t, x)}
    day_slots = [t for t in feed if start <= t < end]

    def longest(cond):
        best = cur = 0
        for t in day_slots:
            x = series.get(t, 0.0)              # absent row = 0 out
            if x is None or spike.get(t, False):
                continue                          # blank or spike: skip
            cur = cur + 1 if (x > 0 and cond(x)) else 0
            best = max(best, cur)
        return best * 0.25

    clean = [series[t] for t in day_slots if t in series and series[t] is not None and not spike[t]]
    return {"peak": max(clean, default=0.0), "cust_hours": sum(clean) * 0.25,
            "n_spikes": sum(spike.get(t, False) and t not in dips for t in day_slots),
            "n_dips": sum(t in dips for t in day_slots),
            "n_blank": sum(1 for t in day_slots if t in series and series[t] is None),
            "run_h_5pct": longest(lambda x: x >= 0.05 * mcc), "run_h_01pct": longest(lambda x: x >= 0.001 * mcc),
            "run_h_800_4pct": longest(lambda x: x > 800 and x > 0.04 * mcc), "n_feed_slots": len(day_slots),
            "raw_values": sorted((t, x) for t, x in series.items() if start <= t < end)}


def _cases():
    cases = [("12071", date(2022, 9, 28)), ("12071", date(2022, 9, 29)), ("48201", date(2024, 7, 8)),
             ("48201", date(2024, 7, 9))]
    # a 2018 county-day with blank snapshots and an outage, and a 2025 main-label positive (first by fips, day)
    r = CON.execute(f"""SELECT fips, day FROM '{CD_PATH}' WHERE year = 2018 AND n_blank > 0 AND run_h_01pct > 0
        AND NOT bad_mcc ORDER BY fips, day LIMIT 1""").fetchone()
    cases.append((r[0], r[1]))
    r = CON.execute(f"""SELECT fips, day FROM '{CD_PATH}' WHERE year = 2025 AND y_main AND NOT bad_mcc
        ORDER BY fips, day LIMIT 1""").fetchone()
    cases.append((r[0], r[1]))
    return cases


CASES = _cases()


@pytest.mark.parametrize("fips,day", CASES)
def test_hand_calculation(fips, day):
    r = cd_row(fips, day)
    h = hand_calc(fips, day, r.mcc)
    for k in ("peak", "cust_hours", "n_spikes", "n_dips", "n_blank", "run_h_5pct", "run_h_01pct", "run_h_800_4pct", "n_feed_slots"):
        assert abs(float(r[k]) - float(h[k])) < 1e-6, (fips, day, k, r[k], h[k])
    assert bool(r.y_main) == (h["run_h_5pct"] >= 1.0)
    assert bool(r.y_peak5) == (h["peak"] >= 0.05 * r.mcc)
    assert bool(r.y_t1) == (h["run_h_01pct"] >= 8)
    assert bool(r.y_t2) == (h["run_h_800_4pct"] >= 6)


def test_harris_beryl_case():
    """S05 called 1,328,310 at 2024-07-09 15:45 UTC the largest spike. The whole series shows a real outage near
    1.3 million with two one-slot dropouts to 3,161 around it (15:30 and 16:00 UTC): the dropouts are the glitch.
    D-023 keeps the value and skips the dropouts; the label is positive from the sustained outage either way."""
    r = cd_row("48201", date(2024, 7, 9))
    assert r.peak_raw == 1377643 and r.peak == 1377643 and bool(r.y_main) and r.run_h_5pct >= 8
    s = CON.execute(f"""SELECT ts, cust, spike, dip FROM '{PARTS}/snap_2024.parquet' WHERE fips = '48201'
        AND ts BETWEEN TIMESTAMP '2024-07-09 15:30' AND TIMESTAMP '2024-07-09 16:00' ORDER BY ts""").df()
    assert s.cust.tolist() == [3161, 1328310, 3161]
    assert s.spike.tolist() == [False, False, False] and s.dip.tolist() == [True, False, True]


def test_lee_ian_is_major():
    assert bool(cd_row("12071", date(2022, 9, 28)).y_main) and bool(cd_row("12071", date(2022, 9, 29)).y_main)


def test_reconciliation():
    st = pd.read_csv(os.path.join(P["results"], "labels", "c1_year_stats.csv"))
    assert (st.rows_raw - st.rows_bad_ts - st.rows_merged == st.keys_after_floor).all()
    assert (st.keys_after_floor - st.rows_no_zone == st.snap_rows).all()
    for _, s in st.iterrows():
        n = CON.execute(f"SELECT sum(n_rows) FROM '{PARTS}/cday_{s.year}.parquet'").fetchone()[0]
        assert n == s.snap_rows, s.year
    # grid: every in-scope county x every label day, no duplicates
    n, k = CON.execute(f"SELECT count(*), count(DISTINCT (fips, day)) FROM '{CD_PATH}'").fetchone()
    nc, nd = CON.execute(f"SELECT count(DISTINCT fips), count(DISTINCT day) FROM '{CD_PATH}'").fetchone()
    assert n == k == nc * nd
    assert CON.execute(f"SELECT count(*) FROM '{CD_PATH}' WHERE strftime(day, '%m-%d') = '12-31'").fetchone()[0] == 0
    assert CON.execute(f"SELECT count(*) FROM '{CD_PATH}' WHERE fips LIKE '09%' OR fips = '02261'").fetchone()[0] == 0


def test_label_nesting():
    assert CON.execute(f"SELECT count(*) FROM '{CD_PATH}' WHERE y_main AND NOT y_peak5").fetchone()[0] == 0


def test_determinism_bench_vs_full():
    b = json.load(open(os.path.join(P["results"], "benchmarks", "c1_engine_2024.json")))
    eng = b["choice"]
    q = "SELECT * FROM '{}' ORDER BY fips, day"
    a = CON.execute(q.format(os.path.join(P["work"], "c1_bench", eng, "cday_2024.parquet"))).df()
    c = CON.execute(q.format(os.path.join(PARTS, "cday_2024.parquet"))).df()
    pd.testing.assert_frame_equal(a, c)
    ha = pd.util.hash_pandas_object(a, index=False).sum()
    hc = pd.util.hash_pandas_object(c, index=False).sum()
    assert ha == hc


def test_time_zones_on_d45():
    assert all(z == "America/Phoenix" for f, z in ZONES.items() if f.startswith("04"))
    assert ZONES["18089"] == "America/Chicago"      # Lake County, Indiana (Chicago area, Central time)
    assert ZONES["18097"] == "America/New_York"     # Marion County, Indiana (Indianapolis, Eastern time)
    assert ZONES["15003"] == "Pacific/Honolulu"
    assert ZONES["02020"] == "America/Anchorage"
