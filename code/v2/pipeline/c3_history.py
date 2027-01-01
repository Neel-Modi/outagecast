"""C3.1 history features per county and "evening day" (the 24 h block that ends at 18:00 local).

Block e covers [18:00 local on e-1, 18:00 local on e). For target day D, block k (k = 0..13) is e = D-1-k, so block 0
ends exactly at the issue time (18:00 local on D-1) and a snapshot stamped at the cutoff itself is not used. On the
two DST change days a block is 23 or 25 hours long (local 18:00 to 18:00); expected-slot counts follow that (D-022).

usage: python c3_history.py        writes features/hist_eday.parquet (complete grid: every in-scope county x eday)
"""
from __future__ import annotations

import os
import sys
import time
from datetime import date, timedelta

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_config  # noqa: E402

CFG = load_config()
P = CFG["paths"]
PARTS = os.path.join(P["processed"], "c1_parts")
FAMILIES = list(CFG["hazards"]["families"])
HR = CFG["issue_hour_local"]
HIST_COLS = (["h_max", "h_mean", "h_ch", "h_ge1", "h_ge5", "h_cov", "h_spk", "h_blank"]
             + [f"h_n_{f}" for f in FAMILIES])
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def eday_of(ts_utc: pd.Series, zone: str) -> pd.Series:
    """Evening day of each UTC slot start: local date of (local time + (24 - HR) hours)."""
    loc = pd.to_datetime(ts_utc).dt.tz_localize("UTC").dt.tz_convert(zone).dt.tz_localize(None)
    return (loc + pd.Timedelta(hours=24 - HR)).dt.normalize()


def block_bounds(edays: pd.Series, zone: str) -> tuple[pd.Series, pd.Series]:
    """UTC start and end of block e: 18:00 local on e-1 and on e."""
    e = pd.to_datetime(edays)
    end = (e + pd.Timedelta(hours=HR)).dt.tz_localize(zone).dt.tz_convert("UTC").dt.tz_localize(None)
    start = (e - pd.Timedelta(days=1) + pd.Timedelta(hours=HR)).dt.tz_localize(zone).dt.tz_convert("UTC").dt.tz_localize(None)
    return start, end


def eday_range() -> pd.DatetimeIndex:
    # first eday needed: 30 blocks before the first label day (avg30 baseline needs 30); last: day before last label day
    first = date(CFG["years"]["first_label"], 1, 1) - timedelta(days=31)
    last = date(CFG["years"]["last"], 12, 30)
    return pd.date_range(first, last, freq="D")


def main():
    import duckdb
    cd = os.path.join(P["processed"], "county_day.parquet")
    con = duckdb.connect()
    con.execute(f"SET temp_directory='{P['v2']}/tmp/duck'; SET preserve_insertion_order=false")
    cty = con.execute(f"SELECT DISTINCT fips, zone, mcc FROM '{cd}' ORDER BY fips").df()
    zones = sorted(cty.zone.unique())
    edays = eday_range()
    # slot -> eday per zone, expected slots and feed slots per zone-eday
    feed = pd.concat([pd.read_parquet(os.path.join(PARTS, f"feed_{y}.parquet"))
                      for y in range(CFG["years"]["first_file"], CFG["years"]["last"] + 1)], ignore_index=True)
    em, zb = [], []
    for z in zones:
        em.append(pd.DataFrame({"ts": feed.ts.values, "zone": z, "eday": eday_of(feed.ts, z).values}))
        s, e = block_bounds(pd.Series(edays), z)
        zb.append(pd.DataFrame({"zone": z, "eday": edays, "bstart": s.values, "bend": e.values,
                                "slots_exp": ((e - s).dt.total_seconds() // 900).astype(int).values}))
    em = pd.concat(em, ignore_index=True)
    zb = pd.concat(zb, ignore_index=True)
    nfeed = em.groupby(["zone", "eday"]).size().rename("feed").reset_index()
    zb = zb.merge(nfeed, on=["zone", "eday"], how="left").fillna({"feed": 0})
    con.register("cty_df", cty)
    con.register("em_df", em)
    con.register("zb_df", zb)
    con.execute("CREATE TABLE cty AS SELECT * FROM cty_df")
    con.execute("CREATE TABLE em AS SELECT * FROM em_df")
    con.execute("CREATE TABLE zb AS SELECT zone, eday::DATE AS eday, bstart, bend, slots_exp, feed FROM zb_df")
    log("slot map", len(em), "zone-edays", len(zb))
    # partial aggregates per year file (an eday can span two files), then combined
    parts = []
    for y in range(CFG["years"]["first_file"], CFG["years"]["last"] + 1):
        con.execute(f"""CREATE OR REPLACE TABLE part_{y} AS
            SELECT s.fips, e.eday::DATE AS eday,
              max(s.cust) FILTER (WHERE NOT s.spike AND NOT s.dip) AS max_c, coalesce(sum(s.cust) FILTER (WHERE NOT s.spike AND NOT s.dip), 0) AS sum_c,
              count(*) FILTER (WHERE NOT s.spike AND NOT s.dip AND s.cust >= 0.01 * c.mcc) AS n_ge1,
              count(*) FILTER (WHERE NOT s.spike AND NOT s.dip AND s.cust >= 0.05 * c.mcc) AS n_ge5,
              count(*) FILTER (WHERE s.spike OR s.dip) AS n_spk, count(*) FILTER (WHERE s.cust IS NULL) AS n_blank
            FROM '{PARTS}/snap_{y}.parquet' s JOIN cty c USING (fips) JOIN em e ON e.ts = s.ts AND e.zone = c.zone
            GROUP BY 1, 2""")
        parts.append(f"part_{y}")
        log("year", y)
    con.execute("CREATE TABLE agg AS SELECT fips, eday, max(max_c) AS max_c, sum(sum_c) AS sum_c, sum(n_ge1) AS n_ge1, "
                "sum(n_ge5) AS n_ge5, sum(n_spk) AS n_spk, sum(n_blank) AS n_blank FROM ("
                + " UNION ALL ".join(f"SELECT * FROM {p}" for p in parts) + ") GROUP BY 1, 2")
    # hazard products active during the block (initial issue before block end, initial expiry after block start)
    con.execute(f"CREATE TABLE pr AS SELECT fips, family, wfo, phenom, sig, etn, init_iss, init_exp "
                f"FROM '{P['processed']}/nws_county_products.parquet' "
                f"WHERE init_exp > init_iss AND init_exp <= init_iss + INTERVAL 365 DAY")
    hz = ", ".join(f"count(DISTINCT (wfo, phenom, sig, etn)) FILTER (WHERE family = '{f}') AS h_n_{f}" for f in FAMILIES)
    con.execute(f"""CREATE TABLE hzb AS
        WITH cand AS (SELECT p.*, unnest(generate_series(CAST(p.init_iss AS DATE) - 1, CAST(p.init_exp AS DATE) + 2,
                      INTERVAL 1 DAY))::DATE AS eday FROM pr p)
        SELECT c.fips, c.eday, {hz} FROM cand c JOIN cty USING (fips) JOIN zb ON zb.zone = cty.zone AND zb.eday = c.eday
        WHERE c.init_iss < zb.bend AND c.init_exp > zb.bstart GROUP BY 1, 2""")
    log("hazard blocks")
    hzc = ", ".join(f"coalesce(h.h_n_{f}, 0)::SMALLINT AS h_n_{f}" for f in FAMILIES)
    out = os.path.join(P["features"], "hist_eday.parquet")
    con.execute(f"""COPY (
        SELECT c.fips, zb.eday,
          (coalesce(a.max_c, 0) / c.mcc)::FLOAT AS h_max,
          (coalesce(a.sum_c, 0) / (c.mcc * zb.slots_exp))::FLOAT AS h_mean,
          (coalesce(a.sum_c, 0) * 0.25 / c.mcc)::FLOAT AS h_ch,
          (coalesce(a.n_ge1, 0) * 0.25)::FLOAT AS h_ge1, (coalesce(a.n_ge5, 0) * 0.25)::FLOAT AS h_ge5,
          (zb.feed / zb.slots_exp)::FLOAT AS h_cov, coalesce(a.n_spk, 0)::SMALLINT AS h_spk,
          (coalesce(a.n_blank, 0) / greatest(zb.feed, 1))::FLOAT AS h_blank, {hzc}
        FROM cty c JOIN zb ON zb.zone = c.zone
        LEFT JOIN agg a ON a.fips = c.fips AND a.eday = zb.eday
        LEFT JOIN hzb h ON h.fips = c.fips AND h.eday = zb.eday
        ORDER BY c.fips, zb.eday) TO '{out}' (FORMAT parquet, COMPRESSION zstd)""")
    n = con.execute(f"SELECT count(*), count(DISTINCT fips), count(DISTINCT eday) FROM '{out}'").fetchone()
    log("wrote", out, n)


if __name__ == "__main__":
    main()
