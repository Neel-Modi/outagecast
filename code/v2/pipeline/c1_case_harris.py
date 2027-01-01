"""Known label-quality case: Harris County TX (48201), 2024-07-07 to 2024-07-12 (Hurricane Beryl period).
Writes the raw 15-minute series, an hourly summary and the county-day rows, so 08_RESULTS_V2.md can describe
what EAGLE-I shows. Nothing is changed by hand.

usage: python c1_case_harris.py
"""
import os
import sys

import duckdb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_config  # noqa: E402

P = load_config()["paths"]
OUT = os.path.join(P["results"], "labels")
os.makedirs(OUT, exist_ok=True)
con = duckdb.connect()
snap = os.path.join(P["processed"], "c1_parts", "snap_2024.parquet")
cd = os.path.join(P["processed"], "county_day.parquet")
con.execute(f"""COPY (SELECT ts AS ts_utc, timezone('America/Chicago', timezone('UTC', ts)) AS ts_local, cust, spike, dip
    FROM '{snap}' WHERE fips = '48201' AND ts >= TIMESTAMP '2024-07-07 05:00' AND ts < TIMESTAMP '2024-07-13 05:00'
    ORDER BY ts) TO '{OUT}/case_harris_beryl_15min.csv' (HEADER)""")
con.execute(f"""COPY (SELECT date_trunc('hour', timezone('America/Chicago', timezone('UTC', ts))) AS hour_local,
    count(*) AS snapshots, min(cust) AS min_out, max(cust) AS max_out_raw,
    max(cust) FILTER (WHERE NOT spike AND NOT dip) AS max_out_clean, sum(spike::INT) AS spikes, sum(dip::INT) AS dips
    FROM '{snap}' WHERE fips = '48201' AND ts >= TIMESTAMP '2024-07-07 05:00' AND ts < TIMESTAMP '2024-07-13 05:00'
    GROUP BY 1 ORDER BY 1) TO '{OUT}/case_harris_beryl_hourly.csv' (HEADER)""")
con.execute(f"""COPY (SELECT fips, day, mcc, n_feed_slots, n_rows, n_spikes, n_dips, peak_raw, peak, peak_share, run_h_5pct,
    cust_hours, y_main, y_peak5, y_t1, y_t2 FROM '{cd}' WHERE fips = '48201'
    AND day BETWEEN DATE '2024-07-05' AND DATE '2024-07-15' ORDER BY day) TO '{OUT}/case_harris_beryl_days.csv' (HEADER)""")
print(con.execute(f"SELECT * FROM read_csv('{OUT}/case_harris_beryl_days.csv')").df().to_string())
print(con.execute(f"SELECT * FROM read_csv('{OUT}/case_harris_beryl_hourly.csv')").df().to_string())
