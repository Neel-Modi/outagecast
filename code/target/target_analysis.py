"""S06 analyses: build a county x day summary of D1 and compare candidate targets, day definitions and splits.
Reads WORK/s05_d1.duckdb (read-only) and raw D45 (county time zones). Writes small tables to OUT.

usage: python target_analysis.py --raw RAW --work WORK --out OUT
"""
import argparse
import os
import sys
import time

import duckdb

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "quality"))
from geo import nws_counties  # noqa: E402

ap = argparse.ArgumentParser()
for k in ("--raw", "--work", "--out"):
    ap.add_argument(k, required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
T0 = time.time()
con = duckdb.connect(os.path.join(a.work, "s06_target.duckdb"))
con.execute(f"SET temp_directory='{a.work}/duck_tmp'; SET preserve_insertion_order=false")
con.execute(f"ATTACH '{a.work}/s05_d1.duckdb' AS s5 (READ_ONLY)")


def out(name, sql):
    df = con.execute(sql).df()
    df.to_csv(os.path.join(a.out, name), index=False)
    print(f"[{time.time()-T0:6.0f}s] wrote {name} ({len(df)} rows)", flush=True)
    return df


# NWS county time-zone letters (D45) -> IANA zone. Split counties ("CE" etc.) take the first letter.
TZ = {"E": "America/New_York", "C": "America/Chicago", "M": "America/Denver", "m": "America/Phoenix",
      "P": "America/Los_Angeles", "A": "America/Anchorage", "H": "Pacific/Honolulu", "h": "America/Adak",
      "V": "America/Puerto_Rico", "G": "Pacific/Guam", "J": "Pacific/Guam", "K": "Pacific/Pago_Pago",
      "S": "Pacific/Pago_Pago", "e": "America/New_York", "c": "America/Chicago"}
rows = [(r["FIPS"], r["TIME_ZONE"]) for r in nws_counties(a.raw) if r.get("FIPS")]
con.execute("CREATE OR REPLACE TABLE ctz(fips VARCHAR, tzcode VARCHAR)")
con.executemany("INSERT INTO ctz VALUES (?, ?)", rows)
con.execute("CREATE OR REPLACE TABLE tzmap(letter VARCHAR, zone VARCHAR)")
con.executemany("INSERT INTO tzmap VALUES (?, ?)", list(TZ.items()))
out("T_tz_codes.csv", """SELECT tzcode, count(*) AS counties, any_value(z.zone) AS zone_used
    FROM ctz LEFT JOIN tzmap z ON z.letter = substr(tzcode, 1, 1) GROUP BY 1 ORDER BY 2 DESC""")
# one zone per county (first listing wins); counties missing from D45 fall back to UTC and are counted
con.execute("""CREATE OR REPLACE TABLE czone AS SELECT fips, any_value(coalesce(z.zone, 'UTC')) AS zone
    FROM ctz LEFT JOIN tzmap z ON z.letter = substr(tzcode, 1, 1) GROUP BY 1""")

# cleaned snapshots: 1-second offsets floored to the 15-min grid, one-interval spikes flagged (S05 rule)
con.execute("""CREATE OR REPLACE TABLE snap AS
    WITH b AS (SELECT fips, time_bucket(INTERVAL 15 MINUTE, ts) AS ts, max(cust) AS cust
               FROM s5.d1 WHERE cust IS NOT NULL AND cust > 0 GROUP BY 1, 2),
    w AS (SELECT *, lag(cust) OVER x AS pv, lag(ts) OVER x AS pt, lead(cust) OVER x AS nv, lead(ts) OVER x AS nt
          FROM b WINDOW x AS (PARTITION BY fips ORDER BY ts))
    SELECT w.fips, w.ts, w.cust, m.mcc, coalesce(c.zone, 'UTC') AS zone,
      (w.cust >= 1000 AND (pt IS NULL OR pt < w.ts - INTERVAL 15 MINUTE OR pv < 0.05 * w.cust)
                      AND (nt IS NULL OR nt > w.ts + INTERVAL 15 MINUTE OR nv < 0.05 * w.cust)) AS spike
    FROM w LEFT JOIN s5.mcc m USING (fips) LEFT JOIN czone c USING (fips)""")
con.execute("UPDATE snap SET zone = 'UTC' WHERE zone IS NULL")
print(f"[{time.time()-T0:6.0f}s] snap built", flush=True)
con.execute("""CREATE OR REPLACE TABLE snap2 AS SELECT *, CAST(ts AS DATE) AS day_utc,
    CAST(timezone(zone, timezone('UTC', ts)) AS DATE) AS day_local FROM snap""")


def runs(cond, name, day):
    """Longest run (hours) of consecutive 15-min snapshots meeting cond, per county-day. Missing rows = 0 (L1)."""
    return f"""{name} AS (SELECT fips, d, max(n) * 0.25 AS hours FROM (
        SELECT fips, {day} AS d, grp, count(*) AS n FROM (
          SELECT fips, {day}, epoch(ts) // 900 - row_number() OVER (PARTITION BY fips, {day} ORDER BY ts) AS grp
          FROM snap2 WHERE NOT spike AND {cond}) GROUP BY 1, 2, 3) GROUP BY 1, 2)"""


for day in ("day_local", "day_utc"):
    con.execute(f"""CREATE OR REPLACE TABLE cd_{day} AS WITH
        base AS (SELECT fips, {day} AS d, any_value(mcc) AS mcc, max(cust) AS peak_raw,
                   max(cust) FILTER (WHERE NOT spike) AS peak, sum(cust) FILTER (WHERE NOT spike) * 0.25 AS cust_hours,
                   sum(spike::INT) AS n_spikes FROM snap2 GROUP BY 1, 2),
        {runs("cust >= 0.001 * mcc", "r01", day)},
        {runs("cust > 800 AND cust > 0.04 * mcc", "r800", day)}
        SELECT b.*, coalesce(r01.hours, 0) AS run_h_01pct, coalesce(r800.hours, 0) AS run_h_800_4pct
        FROM base b LEFT JOIN r01 USING (fips, d) LEFT JOIN r800 USING (fips, d)""")
    print(f"[{time.time()-T0:6.0f}s] county-day table {day}", flush=True)

LABELS = {
    "T1_LR02_0.1pct_8h": "run_h_01pct >= 8",
    "T2_LR16_800_4pct_6h": "run_h_800_4pct >= 6",
    "T3_peak_1pct": "peak >= 0.01 * mcc",
    "T4_peak_5pct": "peak >= 0.05 * mcc",
    "T5_peak_1000": "peak >= 1000",
    "T6_peak_10000": "peak >= 10000",
    "T7_peak_5pct_and_500": "peak >= 0.05 * mcc AND peak >= 500",
}
lab = ", ".join(f"coalesce(({c}), false) AS \"{k}\"" for k, c in LABELS.items())
con.execute(f"""CREATE OR REPLACE TABLE lab AS SELECT fips, d, year(d) AS year, month(d) AS month, mcc, peak, peak_raw,
    n_spikes, {lab} FROM cd_day_local WHERE d >= DATE '2015-01-01' AND d <= DATE '2025-12-30'""")
# denominator: every county in MCC x every day 2015-01-01..2025-12-30 (absent county-day = no outage, per L1)
con.execute("""CREATE OR REPLACE TABLE grid AS SELECT m.fips, d::DATE AS d FROM s5.mcc m,
    range(DATE '2015-01-01', DATE '2025-12-31', INTERVAL 1 DAY) t(d)""")
REG = """CASE WHEN substr(fips,1,2) IN ('09','23','25','33','44','50','34','36','42') THEN 'Northeast'
  WHEN substr(fips,1,2) IN ('17','18','26','39','55','19','20','27','29','31','38','46') THEN 'Midwest'
  WHEN substr(fips,1,2) IN ('10','11','12','13','24','37','45','51','54','01','21','28','47','05','22','40','48') THEN 'South'
  WHEN substr(fips,1,2) IN ('04','08','16','30','32','35','49','56','02','06','15','41','53') THEN 'West' ELSE 'Other' END"""
sums = ", ".join(f"sum(\"{k}\"::INT) AS \"{k}\"" for k in LABELS)
rates = ", ".join(f"sum(\"{k}\"::INT) / count(*) AS \"{k}\"" for k in LABELS)
con.execute(f"CREATE OR REPLACE VIEW cdfull AS SELECT g.fips, g.d, year(g.d) AS year, {REG} AS region, l.* EXCLUDE (fips, d, year) "
            "FROM grid g LEFT JOIN lab l USING (fips, d)")
out("T_positives_overall.csv", f"SELECT count(*) AS county_days, {sums} FROM cdfull")
out("T_rate_by_year.csv", f"SELECT year, count(*) AS county_days, {rates} FROM cdfull GROUP BY 1 ORDER BY 1")
out("T_rate_by_region.csv", f"SELECT region, count(*) AS county_days, {rates} FROM cdfull GROUP BY 1 ORDER BY 1")
out("T_rate_by_size.csv", f"""SELECT CASE WHEN m.mcc < 5000 THEN '1 <5k' WHEN m.mcc < 20000 THEN '2 5k-20k'
    WHEN m.mcc < 100000 THEN '3 20k-100k' ELSE '4 100k+' END AS mcc_bin, count(*) AS county_days, {rates}
    FROM cdfull f JOIN s5.mcc m USING (fips) GROUP BY 1 ORDER BY 1""")
# labels touched by known data issues: spikes on that day, peak over MCC, MCC suspicious (peak > 2x MCC ever)
con.execute("CREATE OR REPLACE TABLE badmcc AS SELECT fips FROM lab GROUP BY 1 HAVING max(peak) > 2 * any_value(mcc)")
issue = ", ".join(f"sum((\"{k}\" AND (n_spikes > 0 OR peak > mcc OR fips IN (SELECT fips FROM badmcc)))::INT) / "
                  f"nullif(sum(\"{k}\"::INT), 0) AS \"{k}\"" for k in LABELS)
out("T_share_positives_with_data_issue.csv", f"SELECT {issue} FROM lab")
out("T_badmcc_counties.csv", "SELECT b.fips, any_value(l.mcc) AS mcc, max(l.peak) AS max_peak FROM badmcc b JOIN lab l USING (fips) GROUP BY 1 ORDER BY 3 DESC")
# local vs UTC day: how many T1 and T4 labels differ
for k, c in (("T1", "run_h_01pct >= 8"), ("T4", "peak >= 0.05 * mcc")):
    out(f"T_local_vs_utc_{k}.csv", f"""SELECT sum((coalesce(l.p, false) AND NOT coalesce(u.p, false))::INT) AS only_local,
        sum((coalesce(u.p, false) AND NOT coalesce(l.p, false))::INT) AS only_utc,
        sum((coalesce(l.p, false) AND coalesce(u.p, false))::INT) AS both FROM
        (SELECT fips, d, {c} AS p FROM cd_day_local WHERE {c}) l FULL JOIN
        (SELECT fips, d, {c} AS p FROM cd_day_utc WHERE {c}) u USING (fips, d)""")
# split schemes: positives and counties per test period
out("T_split_fixed.csv", f"""SELECT CASE WHEN year <= 2021 THEN '1 train 2015-2021' WHEN year <= 2023 THEN '2 val 2022-2023'
    ELSE '3 test 2024-2025' END AS part, count(*) AS county_days, {sums}, {rates.replace('AS "', 'AS "rate_')} FROM cdfull GROUP BY 1 ORDER BY 1""")
out("T_split_rolling.csv", f"""SELECT year AS test_year, count(*) AS county_days, {sums} FROM cdfull WHERE year >= 2020 GROUP BY 1 ORDER BY 1""")
out("T_monthly_T1_T4.csv", """SELECT year, month(d) AS month, sum("T1_LR02_0.1pct_8h"::INT) AS t1, sum("T4_peak_5pct"::INT) AS t4,
    sum("T7_peak_5pct_and_500"::INT) AS t7 FROM cdfull GROUP BY 1, 2 ORDER BY 1, 2""")
print(f"[{time.time()-T0:6.0f}s] S06 analysis done", flush=True)
