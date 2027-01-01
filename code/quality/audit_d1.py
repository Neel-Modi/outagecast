"""S05 audit of D1 (EAGLE-I outages). Reads raw CSVs read-only, builds a working DuckDB
table in WORK, writes small result tables to OUT. Every number in docs/05 comes from here.

usage: python audit_d1.py --raw /scratch/YOUR_ACCOUNT/$USER/raw --work /scratch/YOUR_ACCOUNT/$USER/work --out /scratch/YOUR_ACCOUNT/$USER/results/quality
"""
import argparse
import glob
import os
import re
import sys
import time

import duckdb

sys.path.insert(0, os.path.dirname(__file__))
from geo import county_sets  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--raw", required=True)
ap.add_argument("--work", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--rebuild", action="store_true")
a = ap.parse_args()
os.makedirs(a.work, exist_ok=True)
os.makedirs(a.out, exist_ok=True)
con = duckdb.connect(os.path.join(a.work, "s05_d1.duckdb"))
con.execute(f"SET temp_directory='{a.work}/duck_tmp'; SET preserve_insertion_order=false")
T0 = time.time()


def out(name, sql):
    df = con.execute(sql).df()
    df.to_csv(os.path.join(a.out, name), index=False)
    print(f"[{time.time()-T0:6.0f}s] wrote {name} ({len(df)} rows)", flush=True)
    return df


files = sorted(glob.glob(os.path.join(a.raw, "D1", "eaglei_outages_*.csv")))
# 1. schema per file
rows = []
for f in files:
    y = int(re.search(r"(\d{4})", os.path.basename(f)).group(1))
    cols = con.execute(f"DESCRIBE SELECT * FROM read_csv('{f}', all_varchar=true, sample_size=-1)").df()
    rows.append((y, len(cols), "|".join(cols.column_name)))
con.execute("CREATE OR REPLACE TABLE d1_schema(year INT, n_cols INT, columns VARCHAR)")
con.executemany("INSERT INTO d1_schema VALUES (?,?,?)", rows)
out("D1_schema.csv", "SELECT * FROM d1_schema ORDER BY year")

# working table: every raw row, value column normalized, raw strings kept for the null checks
exists = con.execute("SELECT count(*) FROM information_schema.tables WHERE table_name='d1'").fetchone()[0]
if a.rebuild or not exists:
    parts = []
    for y, _, cols in rows:
        c = cols.split("|")
        val = "customers_out" if "customers_out" in c else "sum"
        tot = "total_customers" if "total_customers" in c else "NULL"
        f = os.path.join(a.raw, "D1", f"eaglei_outages_{y}.csv")
        parts.append(f"""SELECT {y} AS file_year, fips_code AS fips_raw, lpad(fips_code, 5, '0') AS fips,
            state, county, "{val}" AS cust_raw, TRY_CAST("{val}" AS DOUBLE) AS cust,
            run_start_time AS ts_raw, TRY_CAST(run_start_time AS TIMESTAMP) AS ts,
            TRY_CAST({tot} AS DOUBLE) AS total_customers
            FROM read_csv('{f}', all_varchar=true)""")
    con.execute("CREATE OR REPLACE TABLE d1 AS " + " UNION ALL ".join(parts))
    print(f"[{time.time()-T0:6.0f}s] built table d1", flush=True)

# MCC (modeled customers per county, fixed at 2022 per L1)
mcc_cols = con.execute(f"DESCRIBE SELECT * FROM read_csv('{a.raw}/D1/MCC.csv', all_varchar=true)").df().column_name.tolist()
print("MCC columns:", mcc_cols, flush=True)
fc = next(c for c in mcc_cols if "fips" in c.lower() or "county" in c.lower())
cc = next(c for c in mcc_cols if "customer" in c.lower())
con.execute(f"""CREATE OR REPLACE TABLE mcc AS SELECT lpad("{fc}", 5, '0') AS fips, TRY_CAST("{cc}" AS DOUBLE) AS mcc
    FROM read_csv('{a.raw}/D1/MCC.csv', all_varchar=true) WHERE regexp_matches("{fc}", '^[0-9]+$')""")

# 2. volume per year and month, 4. missing vs zero
out("D1_volume_year.csv", """SELECT file_year, count(*) AS rows, count(DISTINCT fips) AS counties,
    min(ts) AS first_ts, max(ts) AS last_ts,
    sum((cust_raw IS NULL OR trim(cust_raw)='')::INT) AS blank_value_rows,
    sum((cust IS NULL AND NOT (cust_raw IS NULL OR trim(cust_raw)=''))::INT) AS unparsable_value_rows,
    sum((cust = 0)::INT) AS zero_rows, sum((cust < 0)::INT) AS negative_rows,
    sum((ts IS NULL)::INT) AS bad_ts_rows, count(DISTINCT ts) AS distinct_ts,
    sum((year(ts) <> file_year)::INT) AS rows_outside_file_year,
    sum((minute(ts) % 15 <> 0 OR second(ts) <> 0)::INT) AS off_grid_ts_rows
    FROM d1 GROUP BY 1 ORDER BY 1""")
out("D1_volume_month.csv", """SELECT date_trunc('month', ts) AS month, count(*) AS rows, count(DISTINCT fips) AS counties,
    count(DISTINCT ts) AS distinct_ts FROM d1 WHERE ts IS NOT NULL GROUP BY 1 ORDER BY 1""")
# share of possible 15-min snapshots present per county-year (row = county has >= 1 customer out, per L1)
out("D1_presence_county_year.csv", """WITH c AS (SELECT file_year, fips, count(DISTINCT ts) AS n FROM d1 GROUP BY 1, 2),
    g AS (SELECT file_year, count(DISTINCT ts) AS grid FROM d1 GROUP BY 1)
    SELECT c.file_year, count(*) AS counties, g.grid AS distinct_ts_in_year,
      quantile_cont(n / g.grid, 0.1) AS p10_share, median(n / g.grid) AS median_share,
      quantile_cont(n / g.grid, 0.9) AS p90_share FROM c JOIN g USING (file_year) GROUP BY 1, 3 ORDER BY 1""")

# 3. coverage: customers (MCC) in counties that appear at least once per year
out("D1_coverage_mcc.csv", """WITH p AS (SELECT DISTINCT file_year, fips FROM d1)
    SELECT p.file_year, count(*) AS counties_present, sum(m.mcc) AS mcc_present,
      (SELECT sum(mcc) FROM mcc) AS mcc_total, sum(m.mcc) / (SELECT sum(mcc) FROM mcc) AS share_mcc_present,
      sum((m.fips IS NULL)::INT) AS counties_not_in_mcc
    FROM p LEFT JOIN mcc m USING (fips) GROUP BY 1 ORDER BY 1""")
con.execute(f"COPY (SELECT * FROM read_csv('{a.raw}/D1/coverage_history.csv', all_varchar=true)) TO '{a.out}/D1_coverage_history_copy.csv' (HEADER)")
con.execute(f"COPY (SELECT * FROM read_csv('{a.raw}/D1/DQI.csv', all_varchar=true)) TO '{a.out}/D1_DQI_copy.csv' (HEADER)")

# 5. duplicates
out("D1_duplicates.csv", """WITH k AS (SELECT file_year, fips, ts, count(*) AS n, count(DISTINCT cust) AS nv
      FROM d1 GROUP BY 1, 2, 3 HAVING count(*) > 1)
    SELECT file_year, count(*) AS dup_keys, sum(n - 1) AS extra_rows, sum((nv > 1)::INT) AS conflicting_keys
    FROM k GROUP BY 1 ORDER BY 1""")
out("D1_duplicates_examples.csv", """SELECT d.* FROM d1 d JOIN (SELECT fips, ts FROM d1 GROUP BY 1, 2
    HAVING count(DISTINCT cust) > 1 LIMIT 5) k USING (fips, ts) ORDER BY fips, ts""")

# 6. impossible / extreme values
out("D1_over_mcc.csv", """SELECT d.file_year, count(*) AS rows_over_mcc, count(DISTINCT d.fips) AS counties,
    max(d.cust / m.mcc) AS max_ratio FROM d1 d JOIN mcc m USING (fips) WHERE d.cust > m.mcc GROUP BY 1 ORDER BY 1""")
out("D1_over_mcc_examples.csv", """SELECT d.fips, d.state, d.county, d.ts, d.cust, m.mcc, d.cust / m.mcc AS ratio
    FROM d1 d JOIN mcc m USING (fips) WHERE d.cust > m.mcc ORDER BY ratio DESC LIMIT 20""")
# one-interval spikes: >= 1000 out, and both neighbours 15 min away below 5% of it (or missing)
con.execute("""CREATE OR REPLACE TEMP TABLE spk AS SELECT * FROM (
    SELECT fips, state, county, ts, cust,
      lag(cust) OVER w AS prev_v, lag(ts) OVER w AS prev_t, lead(cust) OVER w AS next_v, lead(ts) OVER w AS next_t
    FROM d1 WHERE cust IS NOT NULL WINDOW w AS (PARTITION BY fips ORDER BY ts))
    WHERE cust >= 1000
      AND (prev_t IS NULL OR prev_t < ts - INTERVAL 15 MINUTE OR prev_v < 0.05 * cust)
      AND (next_t IS NULL OR next_t > ts + INTERVAL 15 MINUTE OR next_v < 0.05 * cust)""")
out("D1_spikes.csv", "SELECT year(ts) AS year, count(*) AS one_interval_spikes, max(cust) AS max_spike FROM spk GROUP BY 1 ORDER BY 1")
out("D1_spikes_examples.csv", "SELECT * FROM spk ORDER BY cust DESC LIMIT 20")

# 8. keys: FIPS validity against TIGER vintages; special cases
sets = county_sets(a.raw)
for name, s in sets.items():
    con.execute(f"CREATE OR REPLACE TABLE ref_{name} AS SELECT unnest(?) AS fips", [sorted(s)])
out("D1_fips_validity.csv", "SELECT p.file_year, count(*) AS counties, "
    + ", ".join(f"sum((r{i}.fips IS NULL)::INT) AS not_in_{n}" for i, n in enumerate(sets))
    + " FROM (SELECT DISTINCT file_year, fips FROM d1) p "
    + " ".join(f"LEFT JOIN ref_{n} r{i} USING (fips)" for i, n in enumerate(sets))
    + " GROUP BY 1 ORDER BY 1")
out("D1_fips_invalid_examples.csv", """SELECT file_year, fips, any_value(state) AS state, any_value(county) AS county, count(*) AS rows
    FROM d1 WHERE fips NOT IN (SELECT fips FROM ref_tiger2020) AND fips NOT IN (SELECT fips FROM ref_tiger2024)
    GROUP BY 1, 2 ORDER BY 1, 2""")
out("D1_fips_special.csv", """SELECT file_year, fips, any_value(county) AS county, count(*) AS rows FROM d1
    WHERE fips LIKE '09%' OR fips IN ('02261','02063','02066','02270','02158','46113','46102','51515')
    GROUP BY 1, 2 ORDER BY 2, 1""")

# 7 and 9. time zone and known events: statewide simultaneous customers out per UTC hour
con.execute("""CREATE OR REPLACE TABLE state_ts AS SELECT substr(fips, 1, 2) AS st, ts, sum(cust) AS out
    FROM d1 WHERE ts IS NOT NULL AND cust IS NOT NULL GROUP BY 1, 2""")
EVENTS = {  # state FIPS, UTC window; sources for the event facts are cited in docs/05
    "ida_LA": ("22", "2021-08-28", "2021-09-03"),
    "uri_TX": ("48", "2021-02-13", "2021-02-21"),
    "ian_FL": ("12", "2022-09-27", "2022-10-03"),
    "irma_FL": ("12", "2017-09-08", "2017-09-18"),
}
q = " UNION ALL ".join(f"""SELECT '{k}' AS event, date_trunc('hour', ts) AS hour_utc, max(out) AS max_out
    FROM state_ts WHERE st='{s}' AND ts >= '{t0}' AND ts < '{t1}' GROUP BY 2""" for k, (s, t0, t1) in EVENTS.items())
out("D1_events_hourly.csv", f"SELECT * FROM ({q}) ORDER BY event, hour_utc")
out("D1_events_peak.csv", f"""SELECT event, max(max_out) AS peak_out, arg_max(hour_utc, max_out) AS peak_hour_utc,
    min(hour_utc) FILTER (WHERE max_out >= 0.5 * (SELECT max(max_out) FROM ({q}) z WHERE z.event = e.event)) AS first_hour_half_peak
    FROM ({q}) e GROUP BY 1 ORDER BY 1""")
# hour-of-day profile (UTC) of national customers out, all years: a UTC series should peak in US afternoon/evening (~20-02 UTC)
out("D1_hour_profile_utc.csv", """SELECT hour(ts) AS hour_utc, avg(n) AS mean_national_out FROM
    (SELECT ts, sum(out) AS n FROM state_ts GROUP BY 1) GROUP BY 1 ORDER BY 1""")
print(f"[{time.time()-T0:6.0f}s] D1 audit done", flush=True)
