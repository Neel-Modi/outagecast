"""C4 EDA: fig_monthly_rate.pdf and the EDA tables the Data section needs (headline label, in-scope main rows).

usage: python fig_eda.py      (Delta, v2 env)
writes v2/figs/fig_monthly_rate.pdf, fig_rate_by_size.pdf, results/eda/*.csv
"""
import os
import sys

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "pipeline"))
from common import load_config  # noqa: E402

CFG = load_config()
P = CFG["paths"]
OUT = os.path.join(P["results"], "eda")
FIG = os.path.join(P["v2"], "figs")
os.makedirs(OUT, exist_ok=True)
os.makedirs(FIG, exist_ok=True)
CD = os.path.join(P["processed"], "county_day.parquet")
REG = """CASE WHEN state IN ('09','23','25','33','44','50','34','36','42') THEN 'Northeast'
  WHEN state IN ('17','18','26','39','55','19','20','27','29','31','38','46') THEN 'Midwest'
  WHEN state IN ('10','11','12','13','24','37','45','51','54','01','21','28','47','05','22','40','48') THEN 'South'
  ELSE 'West' END"""
SIZE = """CASE WHEN mcc < 5000 THEN '1 <5k' WHEN mcc < 20000 THEN '2 5k-20k' WHEN mcc < 100000 THEN '3 20k-100k'
  ELSE '4 100k+' END"""
con = duckdb.connect()
con.execute(f"CREATE TABLE t AS SELECT *, {REG} AS region, {SIZE} AS size_bin FROM '{CD}' WHERE in_main")


def save(name, sql):
    df = con.execute(sql).df()
    df.to_csv(os.path.join(OUT, name), index=False)
    return df


m = save("monthly_rate_by_region.csv", """SELECT date_trunc('month', day) AS month, region, count(*) AS county_days,
    sum(y_main::INT) AS positives, avg(y_main::INT) AS rate FROM t GROUP BY 1, 2 ORDER BY 1, 2""")
save("rate_by_year.csv", "SELECT year, count(*) AS county_days, sum(y_main::INT) AS positives, avg(y_main::INT) AS rate FROM t GROUP BY 1 ORDER BY 1")
save("rate_by_region.csv", "SELECT region, count(DISTINCT fips) AS counties, count(*) AS county_days, avg(y_main::INT) AS rate FROM t GROUP BY 1 ORDER BY 1")
sz = save("rate_by_size.csv", """SELECT size_bin, count(DISTINCT fips) AS counties, count(*) AS county_days,
    avg(y_main::INT) AS rate_main, avg(y_peak5::INT) AS rate_peak5, avg(y_t1::INT) AS rate_t1, avg(y_t2::INT) AS rate_t2
    FROM t GROUP BY 1 ORDER BY 1""")
save("rate_by_month.csv", "SELECT month, avg(y_main::INT) AS rate FROM t GROUP BY 1 ORDER BY 1")
save("largest_days.csv", """SELECT day, count(*) FILTER (WHERE y_main) AS counties_major, sum(cust_hours) AS customer_hours,
    max(peak) AS max_county_peak FROM t GROUP BY 1 ORDER BY 2 DESC LIMIT 25""")
save("largest_county_days.csv", """SELECT fips, day, mcc, peak, peak_share, run_h_5pct, cust_hours FROM t
    ORDER BY cust_hours DESC LIMIT 25""")
save("spatial_clustering.csv", """SELECT count(*) FILTER (WHERE n_major >= 10) AS days_with_10plus, count(*) AS days,
    avg(n_major) AS mean_counties_per_day, median(n_major) AS median_counties_per_day
    FROM (SELECT day, count(*) FILTER (WHERE y_main) AS n_major FROM t GROUP BY 1)""")

plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(3.5, 2.3))
colors = {"Midwest": "#1b9e77", "Northeast": "#d95f02", "South": "#7570b3", "West": "#e7298a"}   # Dark2, colorblind-safe
for r, d in m.groupby("region"):
    ax.plot(pd.to_datetime(d.month), 100 * d.rate, lw=0.9, color=colors[r], label=r)
for (a, b), lab in (((2017, 2021), "train"), ((2022, 2023), "val"), ((2024, 2025), "test")):
    ax.axvspan(pd.Timestamp(f"{a}-01-01"), pd.Timestamp(f"{b}-12-31"), color="#999999",
               alpha={"train": 0.0, "val": 0.12, "test": 0.25}[lab], lw=0)
    ax.text(pd.Timestamp(f"{a}-07-01"), 0.98, lab, transform=ax.get_xaxis_transform(), fontsize=7, va="top")
ax.set_ylabel("County-days with a major outage (%)")
ax.set_xlabel("Month")
ax.legend(frameon=False, ncol=4, fontsize=6.5, loc="upper left", bbox_to_anchor=(0, 0.92))
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig_monthly_rate.pdf"))

fig, ax = plt.subplots(figsize=(3.5, 2.0))
x = range(len(sz))
for i, (c, lab) in enumerate((("rate_main", "main"), ("rate_peak5", "peak5"), ("rate_t1", "t1"), ("rate_t2", "t2"))):
    ax.bar([v + (i - 1.5) * 0.2 for v in x], 100 * sz[c], 0.2, label=lab, color=["#1b9e77", "#d95f02", "#7570b3", "#e7298a"][i])
ax.set_xticks(list(x))
ax.set_xticklabels([s[2:] for s in sz.size_bin])
ax.set_xlabel("County size (modeled customers)")
ax.set_ylabel("Positive rate (%)")
ax.legend(frameon=False, ncol=4, fontsize=6.5)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig_rate_by_size.pdf"))
print("EDA done", os.listdir(OUT))
