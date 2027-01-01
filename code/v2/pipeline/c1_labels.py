"""C1 driver: EAGLE-I snapshots -> cleaned 15-minute series -> county x local-day table with the four labels.

usage (on Delta, v2 env, from code/v2/pipeline):
  python c1_labels.py year --engine duckdb --year 2024 --out DIR      one year, one engine (prints a JSON line)
  python c1_labels.py bench --year 2024                              polars vs DuckDB on one full year (S07 rule)
  python c1_labels.py all --engine auto                              every year 2014..2025 (auto = benchmark winner)
  python c1_labels.py assemble                                       grid, labels, flags, stats, metrics
Outputs: v2/processed/c1_parts/{snap,cday,feed}_{year}.parquet, v2/processed/county_day.parquet,
         v2/results/labels/*.csv, v2/results/benchmarks/c1_engine_{year}.{csv,json}, v2/results/metrics.json
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
import time
from datetime import date, timedelta

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import county_zone_table, load_config, read_mcc, scope_counties, update_metrics  # noqa: E402

CFG = load_config()
P = CFG["paths"]
PARTS = os.path.join(P["processed"], "c1_parts")
RES = P["results"]


def counties_frame() -> pd.DataFrame:
    """Every county with a known time zone and MCC > 0 (all states; scope is applied in `assemble`)."""
    zones = pd.DataFrame(county_zone_table(P["raw"]))
    mcc = read_mcc(P["raw"])
    df = zones[zones.zone.notna()].copy()
    df["mcc"] = df.fips.map(mcc)
    return df[df.mcc > 0].reset_index(drop=True)


def run_year(engine: str, year: int, out: str, threads: int = 0) -> dict:
    mod = __import__(f"c1_engine_{engine}")
    e = CFG["eaglei"]
    t0 = time.time()
    st = mod.process_year(os.path.join(P["raw"], "D1", f"eaglei_outages_{year}.csv"), year, counties_frame(), out,
                          threads=threads, spike_min=e["spike_min_customers"], spike_ratio=e["spike_neighbour_ratio"],
                          keep_ratio=e["spike_keep_ratio_30min"],
                          tmp=os.path.join(P["v2"], "tmp", "duck"))
    st.update(engine=engine, year=year, seconds=round(time.time() - t0, 1),
              maxrss_gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2, 2))
    return st


def cmd_year(a):
    st = run_year(a.engine, a.year, a.out)
    print("STATS " + json.dumps(st), flush=True)


def compare_cday(p1: str, p2: str) -> dict:
    a, b = pd.read_parquet(p1), pd.read_parquet(p2)
    out = {"rows_a": len(a), "rows_b": len(b)}
    if len(a) != len(b):
        out["equal"] = False
        return out
    a = a.sort_values(["fips", "day"]).reset_index(drop=True)
    b = b.sort_values(["fips", "day"]).reset_index(drop=True)[a.columns]
    a["day"], b["day"] = pd.to_datetime(a.day), pd.to_datetime(b.day)
    bad = []
    for c in a.columns:
        if c in ("fips", "day"):
            ok = (a[c] == b[c]).all()
        else:
            x, y = a[c].astype(float), b[c].astype(float)
            ok = (((x - y).abs() <= 1e-9 * (1 + x.abs())) | (x.isna() & y.isna())).all()
        if not ok:
            bad.append(c)
    out.update(equal=not bad, columns_differ=bad)
    return out


def cmd_bench(a):
    """Each engine runs in its own process (clean memory high-water mark), same year, same node."""
    rows = []
    for eng in ("polars", "duckdb"):
        out = os.path.join(P["work"], "c1_bench", eng)
        t0 = time.time()
        r = subprocess.run([sys.executable, __file__, "year", "--engine", eng, "--year", str(a.year), "--out", out],
                           capture_output=True, text=True)
        wall = time.time() - t0
        line = [x for x in r.stdout.splitlines() if x.startswith("STATS ")]
        if r.returncode != 0 or not line:
            print(r.stdout[-3000:], r.stderr[-3000:], flush=True)
            rows.append({"engine": eng, "ok": False, "wall_s": round(wall, 1)})
            continue
        st = json.loads(line[0][6:])
        st.update(ok=True, wall_s=round(wall, 1))
        rows.append(st)
        print(eng, json.dumps(st), flush=True)
    okr = [r for r in rows if r["ok"]]
    cmp = (compare_cday(os.path.join(P["work"], "c1_bench", "polars", f"cday_{a.year}.parquet"),
                        os.path.join(P["work"], "c1_bench", "duckdb", f"cday_{a.year}.parquet"))
           if len(okr) == 2 else {"equal": False, "note": "an engine failed"})
    choice = min(okr, key=lambda r: r["seconds"])["engine"] if okr else None
    res = {"year": a.year, "node": os.uname().nodename, "cpus": os.environ.get("SLURM_CPUS_PER_TASK"),
           "job": os.environ.get("SLURM_JOB_ID"), "engines": rows, "outputs_equal": cmp, "choice": choice,
           "rule": "faster wall time on steps 1-5 for one full year; outputs must match (S07 rule)"}
    os.makedirs(os.path.join(RES, "benchmarks"), exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(RES, "benchmarks", f"c1_engine_{a.year}.csv"), index=False)
    json.dump(res, open(os.path.join(RES, "benchmarks", f"c1_engine_{a.year}.json"), "w"), indent=1)
    print("BENCH " + json.dumps(res), flush=True)
    if not cmp.get("equal"):
        sys.exit("engines disagree; fix before the full run")


def cmd_all(a):
    eng = a.engine
    if eng == "auto":
        eng = json.load(open(os.path.join(RES, "benchmarks", f"c1_engine_{a.bench_year}.json")))["choice"]
    stats = []
    for y in range(CFG["years"]["first_file"], CFG["years"]["last"] + 1):
        st = run_year(eng, y, PARTS)
        print(json.dumps(st), flush=True)
        stats.append(st)
    os.makedirs(os.path.join(RES, "labels"), exist_ok=True)
    pd.DataFrame(stats).to_csv(os.path.join(RES, "labels", "c1_year_stats.csv"), index=False)


# ------------------------------------------------------------------ assemble
def label_days() -> list[date]:
    y0, y1 = CFG["years"]["first_label"], CFG["years"]["last"]
    md = CFG["scope"]["exclude_month_day"]
    d, out = date(y0, 1, 1), []
    while d <= date(y1, 12, 31):
        if d.strftime("%m-%d") != md:
            out.append(d)
        d += timedelta(days=1)
    return out


def cmd_assemble(a):
    import duckdb
    os.makedirs(os.path.join(RES, "labels"), exist_ok=True)
    zones = county_zone_table(P["raw"])
    mcc = read_mcc(P["raw"])
    keep, dropped = scope_counties(CFG, mcc, zones)
    pd.DataFrame(dropped).to_csv(os.path.join(RES, "labels", "excluded_counties.csv"), index=False)
    pd.DataFrame(zones).to_csv(os.path.join(RES, "labels", "county_time_zones.csv"), index=False)
    zmap = {z["fips"]: z["zone"] for z in zones}
    cty = pd.DataFrame({"fips": keep, "zone": [zmap[f] for f in keep], "mcc": [mcc[f] for f in keep]})
    days = label_days()
    dayf = pd.DataFrame({"day": pd.to_datetime(days)})

    # expected 15-minute slots per local day and feed slots actually present (national feed up), per zone
    feed = pd.concat([pd.read_parquet(os.path.join(PARTS, f"feed_{y}.parquet"))
                      for y in range(CFG["years"]["first_file"], CFG["years"]["last"] + 1)])
    fz = []
    for z in sorted(cty.zone.unique()):
        loc = pd.to_datetime(feed.ts).dt.tz_localize("UTC").dt.tz_convert(z)
        n = loc.dt.date.value_counts()
        dd = pd.Series(days)
        a0 = pd.to_datetime(dd).dt.tz_localize(z)
        a1 = pd.to_datetime(dd + timedelta(days=1)).dt.tz_localize(z)
        exp = ((a1.dt.tz_convert("UTC") - a0.dt.tz_convert("UTC")).dt.total_seconds() // 900).astype(int)
        fz.append(pd.DataFrame({"zone": z, "day": pd.to_datetime(days), "n_slots_expected": exp.values,
                                "n_feed_slots": [int(n.get(d, 0)) for d in days]}))
    fz = pd.concat(fz, ignore_index=True)

    con = duckdb.connect()
    con.execute(f"SET temp_directory='{P['v2']}/tmp/duck'; SET preserve_insertion_order=false")
    con.register("cty_df", cty)
    con.register("day_df", dayf)
    con.register("fz_df", fz)
    con.execute(f"CREATE TABLE cd AS SELECT * FROM read_parquet('{PARTS}/cday_*.parquet')")
    dup = con.execute("""SELECT count(*) FROM (SELECT fips, day FROM cd WHERE strftime(day, '%m-%d') <> '12-31'
        GROUP BY 1, 2 HAVING count(*) > 1)""").fetchone()[0]
    if dup:
        sys.exit(f"{dup} county-days appear in two yearly files")
    L = CFG["labels"]
    con.execute(f"""CREATE TABLE g AS
        SELECT c.fips, d.day::DATE AS day, year(d.day) AS year, month(d.day) AS month, substr(c.fips, 1, 2) AS state,
          c.zone, c.mcc, f.n_slots_expected, f.n_feed_slots,
          coalesce(x.n_rows, 0) AS n_rows, coalesce(x.n_blank, 0) AS n_blank, coalesce(x.n_spikes, 0) AS n_spikes,
          coalesce(x.n_dips, 0) AS n_dips,
          coalesce(x.n_pos, 0) AS n_pos, coalesce(x.peak_raw, 0) AS peak_raw, coalesce(x.peak, 0) AS peak,
          coalesce(x.peak, 0) / c.mcc AS peak_share, coalesce(x.cust_hours, 0) AS cust_hours,
          coalesce(x.cust_hours, 0) / c.mcc AS cust_hours_share,
          coalesce(x.hours_ge_1pct, 0) AS hours_ge_1pct, coalesce(x.hours_ge_5pct, 0) AS hours_ge_5pct,
          coalesce(x.run_h_5pct, 0) AS run_h_5pct, coalesce(x.run_h_01pct, 0) AS run_h_01pct,
          coalesce(x.run_h_800_4pct, 0) AS run_h_800_4pct
        FROM cty_df c CROSS JOIN day_df d
        JOIN fz_df f ON f.zone = c.zone AND f.day = d.day
        LEFT JOIN cd x ON x.fips = c.fips AND x.day = d.day::DATE""")
    con.execute(f"""CREATE TABLE b AS SELECT fips FROM g GROUP BY 1
        HAVING max(peak) > {CFG['eaglei']['bad_mcc_ratio']} * any_value(mcc)""")
    con.execute(f"""CREATE TABLE b_pre AS SELECT fips FROM g WHERE year < {CFG['split']['test'][0]} GROUP BY 1
        HAVING max(peak) > {CFG['eaglei']['bad_mcc_ratio']} * any_value(mcc)""")
    split_sql = ("CASE " + " ".join(f"WHEN year BETWEEN {CFG['split'][k][0]} AND {CFG['split'][k][1]} THEN '{k}'"
                                     for k in ("train", "val", "test")) + " ELSE 'pre' END")
    con.execute(f"""CREATE TABLE t AS SELECT g.*,
          run_h_5pct >= {L['main']['hours']} AS y_main,
          peak >= {L['peak5']['share']} * mcc AS y_peak5,
          run_h_01pct >= {L['t1']['hours']} AS y_t1,
          run_h_800_4pct >= {L['t2']['hours']} AS y_t2,
          fips IN (SELECT fips FROM b) AS bad_mcc, fips IN (SELECT fips FROM b_pre) AS bad_mcc_pre_test,
          (n_spikes > 0 OR n_dips > 0 OR peak > mcc OR fips IN (SELECT fips FROM b)) AS data_issue,
          (n_spikes > 0 OR peak > mcc OR fips IN (SELECT fips FROM b)) AS data_issue_s06,
          {split_sql} AS split,
          (fips NOT IN (SELECT fips FROM b) AND year >= {CFG['years']['model_start']}) AS in_main
        FROM g ORDER BY fips, day""")
    outp = os.path.join(P["processed"], "county_day.parquet")
    con.execute(f"COPY t TO '{outp}' (FORMAT parquet, COMPRESSION zstd)")
    print("wrote", outp, con.execute("SELECT count(*) FROM t").fetchone(), flush=True)

    def csv(name, sql):
        df = con.execute(sql).df()
        df.to_csv(os.path.join(RES, "labels", name), index=False)
        return df

    labs = ["main", "peak5", "t1", "t2"]
    agg = ", ".join(f"sum(y_{k}::INT) AS pos_{k}, avg(y_{k}::INT) AS rate_{k}" for k in labs)
    csv("label_rates_by_year.csv", f"SELECT year, count(*) AS county_days, {agg} FROM t WHERE NOT bad_mcc GROUP BY 1 ORDER BY 1")
    sp = csv("label_rates_by_split.csv", f"SELECT split, count(*) AS county_days, {agg} FROM t WHERE NOT bad_mcc GROUP BY 1 ORDER BY 1")
    csv("label_rates_by_year_incl_bad_mcc.csv", f"SELECT year, count(*) AS county_days, {agg} FROM t GROUP BY 1 ORDER BY 1")
    iss = ", ".join(f"sum((y_{k} AND data_issue_s06)::INT) / nullif(sum(y_{k}::INT), 0) AS issue_{k}, "
                    f"sum((y_{k} AND data_issue)::INT) / nullif(sum(y_{k}::INT), 0) AS issue_incl_dips_{k}" for k in labs)
    di = csv("label_data_issue_share.csv", f"""SELECT 'test' AS period, {iss} FROM t WHERE split = 'test'
        UNION ALL SELECT '2017-2025', {iss} FROM t WHERE year >= {CFG['years']['model_start']}
        UNION ALL SELECT '2015-2025', {iss} FROM t ORDER BY 1""")
    csv("coverage_by_year.csv", """SELECT year, count(*) AS county_days,
        avg(n_feed_slots / n_slots_expected) AS mean_feed_share,
        sum((n_feed_slots < 0.9 * n_slots_expected)::INT) AS county_days_feed_below_90pct,
        sum(n_blank) AS blank_snapshots, sum(n_spikes) AS spikes_removed,
        sum(n_dips) AS dips_removed FROM t GROUP BY 1 ORDER BY 1""")
    csv("low_feed_days.csv", """SELECT zone, day, n_slots_expected, n_feed_slots FROM fz_df
        WHERE n_feed_slots < 0.9 * n_slots_expected ORDER BY day, zone""")
    csv("bad_mcc_counties.csv", """SELECT fips, any_value(mcc) AS mcc, max(peak) AS max_peak,
        fips IN (SELECT fips FROM b_pre) AS also_bad_before_test FROM t WHERE bad_mcc GROUP BY 1 ORDER BY 3 DESC""")
    csv("label_overlap_test.csv", """SELECT y_main, y_peak5, y_t1, y_t2, count(*) AS n FROM t
        WHERE in_main AND split = 'test' GROUP BY ALL ORDER BY ALL""")

    # label gate (PLAN section 4): main rate per test year >= 0.5%
    ty = con.execute(f"""SELECT year, avg(y_main::INT) FROM t WHERE in_main AND split = 'test' GROUP BY 1 ORDER BY 1""").fetchall()
    gate = {"test_year_rates_main": {str(y): r for y, r in ty}, "threshold": 0.005,
            "passed": all(r >= 0.005 for _, r in ty)}
    gate["headline"] = "main" if gate["passed"] else "peak5"
    json.dump(gate, open(os.path.join(RES, "labels", "label_gate.json"), "w"), indent=1)

    def one(sql):
        return con.execute(sql).fetchone()

    m = {"data": {}, "labels": {}}
    n_cty, = one("SELECT count(DISTINCT fips) FROM t WHERE in_main")
    n_days, = one("SELECT count(DISTINCT day) FROM t WHERE in_main")
    n_rows, rate_all = one("SELECT count(*), avg(y_main::INT) FROM t WHERE in_main")
    m["data"].update(n_counties=n_cty, n_days=n_days, n_rows=n_rows, rate_all=rate_all,
                     bad_mcc_counties=one("SELECT count(*) FROM b")[0])
    for k in ("train", "val", "test"):
        r, p = one(f"SELECT count(*), sum(y_main::INT) FROM t WHERE in_main AND split = '{k}'")
        m["data"][k] = {"rows": r, "pos": p, "rate": p / r}
    m["data"]["spikes_removed"] = one(f"SELECT sum(n_spikes) FROM t WHERE year >= {CFG['years']['model_start']}")[0]
    m["data"]["dips_removed"] = one(f"SELECT sum(n_dips) FROM t WHERE year >= {CFG['years']['model_start']}")[0]
    for k in labs:
        r_t, p_t, iss_t = one(f"""SELECT avg(y_{k}::INT) FILTER (WHERE in_main), sum(y_{k}::INT) FILTER (WHERE in_main),
            sum((y_{k} AND data_issue_s06)::INT) / sum(y_{k}::INT) FROM t WHERE split = 'test'""")
        r_a, p_a = one(f"SELECT avg(y_{k}::INT), sum(y_{k}::INT) FROM t WHERE in_main")
        r_tr, = one(f"SELECT avg(y_{k}::INT) FROM t WHERE in_main AND split = 'train'")
        r_v, = one(f"SELECT avg(y_{k}::INT) FROM t WHERE in_main AND split = 'val'")
        m["labels"][k] = {"rate": r_t, "positives": p_t, "share_with_data_issue": iss_t, "rate_all": r_a,
                          "positives_all": p_a, "rate_train": r_tr, "rate_val": r_v}
    m["labels"]["_note"] = ("rate, positives, share_with_data_issue are test years 2024-2025 (contract default). "
                            "rate and positives use the main scope (bad-MCC counties out); share_with_data_issue uses "
                            "the S06 definition on all in-scope counties including bad-MCC ones. *_all = 2017-2025.")
    m["data"]["table_gb_county_day"] = round(os.path.getsize(outp) / 1e9, 3)
    m["meta"] = {"jobs": {"c1_assemble": os.environ.get("SLURM_JOB_ID")}, "label": gate["headline"]}
    update_metrics(os.path.join(RES, "metrics.json"), m)
    print("METRICS " + json.dumps(m, default=str), flush=True)
    print("GATE " + json.dumps(gate), flush=True)
    print(sp.to_string(), di.to_string(), sep="\n", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("year")
    s.add_argument("--engine", choices=["duckdb", "polars"], required=True)
    s.add_argument("--year", type=int, required=True)
    s.add_argument("--out", required=True)
    s = sub.add_parser("bench")
    s.add_argument("--year", type=int, default=2024)
    s = sub.add_parser("all")
    s.add_argument("--engine", default="auto")
    s.add_argument("--bench-year", type=int, default=2024)
    sub.add_parser("assemble")
    a = ap.parse_args()
    {"year": cmd_year, "bench": cmd_bench, "all": cmd_all, "assemble": cmd_assemble}[a.cmd](a)


if __name__ == "__main__":
    main()
