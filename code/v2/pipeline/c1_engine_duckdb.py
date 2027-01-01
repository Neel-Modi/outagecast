"""C1 per-year EAGLE-I processing, DuckDB engine. Same output as c1_engine_polars.py (checked in the benchmark).

Rules (docs/05 Q2, Q5, Q6, L1; DECISIONS D-011, D-020):
  * value column: `customers_out`, or `sum` in 2023. A blank value is missing, an absent row is 0 out.
  * timestamps (UTC) floored to the 15-minute grid; if flooring makes two rows share a key, the larger value wins.
  * feed slot: a 15-minute timestamp present anywhere in the year's file. A slot missing from the whole national
    file means the feed was down; runs bridge it (it neither counts nor breaks a run).
  * one-interval spike: >= 1000 out and both 15-minute neighbours < 5% of it or missing (S05 rule), unless both
    30-minute neighbours are >= 50% of it (then the 15-minute neighbours are the glitch). Removed (D-023).
  * one-interval dip: both 15-minute neighbours >= 1000 and the value < 5% of each (feed dropout). Removed (D-023).
  * runs: longest stretch of consecutive feed slots meeting a condition inside one local day. A blank, spike or dip
    slot of that county is skipped (neither counts nor breaks); an absent or below-threshold slot breaks the run.
"""
from __future__ import annotations

import os

import duckdb
import pandas as pd

from common import local_day_table

RUN_CONDS = {  # column -> SQL condition on a cleaned snapshot (cust, mcc)
    "run_h_5pct": "cust >= 0.05 * mcc",
    "run_h_01pct": "cust >= 0.001 * mcc",
    "run_h_800_4pct": "cust > 800 AND cust > 0.04 * mcc",
}


def process_year(csv_path: str, year: int, counties: pd.DataFrame, out_dir: str, threads: int = 0,
                 spike_min: float = 1000, spike_ratio: float = 0.05, keep_ratio: float = 0.5,
                 tmp: str | None = None) -> dict:
    """counties: DataFrame fips, zone, mcc (every county with a known zone). Writes
    out_dir/snap_{year}.parquet, out_dir/cday_{year}.parquet, out_dir/feed_{year}.parquet; returns counts."""
    os.makedirs(out_dir, exist_ok=True)
    con = duckdb.connect()
    if threads:
        con.execute(f"SET threads={threads}")
    if tmp:
        con.execute(f"SET temp_directory='{tmp}'")
    con.execute("SET preserve_insertion_order=false; SET TimeZone='UTC'")
    cols = con.execute(f"DESCRIBE SELECT * FROM read_csv('{csv_path}', all_varchar=true, header=true)").df().column_name.tolist()
    val = "customers_out" if "customers_out" in cols else "sum"
    con.execute(f"""CREATE TEMP TABLE r AS SELECT lpad(trim(fips_code), 5, '0') AS fips,
        TRY_CAST(nullif(trim("{val}"), '') AS DOUBLE) AS cust, TRY_CAST(run_start_time AS TIMESTAMP) AS ts0
        FROM read_csv('{csv_path}', all_varchar=true, header=true)""")
    st = dict(zip(["rows_raw", "rows_bad_ts", "rows_blank", "rows_offgrid", "rows_negative"], con.execute(
        """SELECT count(*), sum((ts0 IS NULL)::INT), sum((cust IS NULL)::INT),
           sum((ts0 IS NOT NULL AND (epoch_us(ts0) % 900000000) <> 0)::INT), sum((cust < 0)::INT) FROM r""").fetchone()))
    # floor to 15 minutes (epoch arithmetic, so no bucket-origin question)
    con.execute("""CREATE TEMP TABLE s AS SELECT fips, make_timestamp((epoch_us(ts0) // 900000000) * 900000000) AS ts,
        max(cust) AS cust, count(*) AS n FROM r WHERE ts0 IS NOT NULL GROUP BY 1, 2""")
    con.execute("DROP TABLE r")
    st["keys_after_floor"], st["keys_collided"], st["rows_merged"] = con.execute(
        "SELECT count(*), sum((n > 1)::INT), sum(n - 1) FROM s").fetchone()
    con.execute("CREATE TEMP TABLE feed AS SELECT ts, row_number() OVER (ORDER BY ts) AS g FROM (SELECT DISTINCT ts FROM s)")
    st["feed_slots"] = con.execute("SELECT count(*) FROM feed").fetchone()[0]

    con.register("counties_df", counties[["fips", "zone", "mcc"]])
    con.execute("CREATE TEMP TABLE cty AS SELECT * FROM counties_df")
    feed_ts = [t.to_pydatetime() for t in con.execute("SELECT ts FROM feed ORDER BY ts").df().ts]
    ldm = pd.DataFrame(local_day_table(feed_ts, sorted(counties.zone.unique())), columns=["ts", "zone", "day"])
    ldm["day"] = pd.to_datetime(ldm["day"])
    con.register("ldm_df", ldm)
    con.execute("CREATE TEMP TABLE ldm AS SELECT ts::TIMESTAMP AS ts, zone, day::DATE AS day FROM ldm_df")
    st["rows_no_zone"] = con.execute("SELECT count(*) FROM s WHERE fips NOT IN (SELECT fips FROM cty)").fetchone()[0]

    # spikes on non-blank rows (S05 rule), then the cleaned snapshot table
    con.execute(f"""CREATE TEMP TABLE c AS
        WITH w AS (SELECT fips, ts, cust, lag(cust) OVER x AS pv, lag(ts) OVER x AS pt,
                          lead(cust) OVER x AS nv, lead(ts) OVER x AS nt,
                          lag(cust, 2) OVER x AS pv2, lag(ts, 2) OVER x AS pt2, lead(cust, 2) OVER x AS nv2, lead(ts, 2) OVER x AS nt2
                   FROM s WHERE cust IS NOT NULL WINDOW x AS (PARTITION BY fips ORDER BY ts)),
        sp AS (SELECT fips, ts, cust, (cust >= {spike_min}
                 AND (pt IS NULL OR pt <> ts - INTERVAL 15 MINUTE OR pv < {spike_ratio} * cust)
                 AND (nt IS NULL OR nt <> ts + INTERVAL 15 MINUTE OR nv < {spike_ratio} * cust)
                 AND NOT coalesce(pt2 = ts - INTERVAL 30 MINUTE AND nt2 = ts + INTERVAL 30 MINUTE
                                  AND pv2 >= {keep_ratio} * cust AND nv2 >= {keep_ratio} * cust, false)) AS spike,
               coalesce(pt = ts - INTERVAL 15 MINUTE AND nt = ts + INTERVAL 15 MINUTE AND pv >= {spike_min}
                        AND nv >= {spike_min} AND cust < {spike_ratio} * pv AND cust < {spike_ratio} * nv, false) AS dip FROM w
               UNION ALL SELECT fips, ts, NULL, false, false FROM s WHERE cust IS NULL)
        SELECT sp.fips, sp.ts, f.g, sp.cust, sp.spike, sp.dip, l.day, y.mcc
        FROM sp JOIN cty y USING (fips) JOIN feed f USING (ts) JOIN ldm l ON l.ts = sp.ts AND l.zone = y.zone""")
    con.execute("DROP TABLE s")
    st["spikes"], st["dips"] = con.execute("SELECT sum(spike::INT), sum(dip::INT) FROM c").fetchone()
    con.execute(f"""COPY (SELECT fips, ts, g, cust, spike, dip, day FROM c ORDER BY fips, ts)
        TO '{out_dir}/snap_{year}.parquet' (FORMAT parquet, COMPRESSION zstd)""")
    con.execute(f"COPY (SELECT ts, g FROM feed ORDER BY ts) TO '{out_dir}/feed_{year}.parquet' (FORMAT parquet)")

    # county-day aggregates
    con.execute("""CREATE TEMP TABLE base AS SELECT fips, day, count(*)::BIGINT AS n_rows, sum((cust IS NULL)::INT)::BIGINT AS n_blank,
        sum(spike::INT)::BIGINT AS n_spikes, sum(dip::INT)::BIGINT AS n_dips, max(cust) AS peak_raw,
        coalesce(max(cust) FILTER (WHERE NOT spike AND NOT dip), 0)::DOUBLE AS peak,
        (coalesce(sum(cust) FILTER (WHERE NOT spike AND NOT dip), 0) * 0.25)::DOUBLE AS cust_hours,
        coalesce(sum((NOT spike AND NOT dip AND cust > 0)::INT), 0)::BIGINT AS n_pos,
        (coalesce(sum((NOT spike AND NOT dip AND cust >= 0.01 * mcc)::INT), 0) * 0.25)::DOUBLE AS hours_ge_1pct,
        (coalesce(sum((NOT spike AND NOT dip AND cust >= 0.05 * mcc)::INT), 0) * 0.25)::DOUBLE AS hours_ge_5pct
        FROM c GROUP BY 1, 2""")
    # skip rows (blank or spike) shift the slot index so they neither count nor break a run
    con.execute("""CREATE TEMP TABLE u AS SELECT fips, day, g, cust, mcc, (cust IS NULL OR spike OR dip) AS skip,
        sum((cust IS NULL OR spike OR dip)::INT) OVER (PARTITION BY fips ORDER BY g ROWS UNBOUNDED PRECEDING) AS cskip
        FROM c WHERE cust IS NULL OR spike OR dip OR cust > 0""")
    sel, joins = [], []
    for i, (name, cond) in enumerate(RUN_CONDS.items()):
        con.execute(f"""CREATE TEMP TABLE run{i} AS SELECT fips, day, (max(n) * 0.25)::DOUBLE AS {name} FROM (
            SELECT fips, day, grp, count(*) AS n FROM (
              SELECT fips, day, (g - cskip) - row_number() OVER (PARTITION BY fips, day ORDER BY g) AS grp
              FROM u WHERE NOT skip AND {cond}) GROUP BY 1, 2, 3) GROUP BY 1, 2""")
        sel.append(f"coalesce(run{i}.{name}, 0)::DOUBLE AS {name}")
        joins.append(f"LEFT JOIN run{i} USING (fips, day)")
    con.execute(f"""COPY (SELECT b.*, {', '.join(sel)} FROM base b {' '.join(joins)} ORDER BY fips, day)
        TO '{out_dir}/cday_{year}.parquet' (FORMAT parquet, COMPRESSION zstd)""")
    st["county_days"] = con.execute(f"SELECT count(*) FROM '{out_dir}/cday_{year}.parquet'").fetchone()[0]
    st["snap_rows"] = con.execute("SELECT count(*) FROM c").fetchone()[0]
    con.close()
    return {k: (int(v) if v is not None else 0) for k, v in st.items()}
