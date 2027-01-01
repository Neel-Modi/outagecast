"""C1 per-year EAGLE-I processing, polars engine. Mirrors c1_engine_duckdb.py rule for rule (see its docstring);
the benchmark (c1_labels.py bench) checks that both write the same county-day table."""
from __future__ import annotations

import os

import pandas as pd
import polars as pl

from common import local_day_table

SLOT_US = 900_000_000  # 15 minutes in microseconds


def _run_conds():
    c, m = pl.col("cust"), pl.col("mcc")
    return {"run_h_5pct": c >= 0.05 * m, "run_h_01pct": c >= 0.001 * m, "run_h_800_4pct": (c > 800) & (c > 0.04 * m)}


def process_year(csv_path: str, year: int, counties: pd.DataFrame, out_dir: str, threads: int = 0,
                 spike_min: float = 1000, spike_ratio: float = 0.05, keep_ratio: float = 0.5,
                 tmp: str | None = None) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    head = pl.read_csv(csv_path, n_rows=1, infer_schema=False).columns
    val = "customers_out" if "customers_out" in head else "sum"
    r = pl.read_csv(csv_path, infer_schema=False, columns=["fips_code", val, "run_start_time"])
    r = r.select(
        pl.col("fips_code").str.strip_chars().str.pad_start(5, "0").alias("fips"),
        pl.col(val).str.strip_chars().cast(pl.Float64, strict=False).alias("cust"),
        pl.col("run_start_time").str.to_datetime("%Y-%m-%d %H:%M:%S", time_unit="us", strict=False).alias("ts0"),
    )
    st = r.select(
        pl.len().alias("rows_raw"), pl.col("ts0").is_null().sum().alias("rows_bad_ts"),
        pl.col("cust").is_null().sum().alias("rows_blank"),
        (pl.col("ts0").is_not_null() & (pl.col("ts0").dt.epoch("us") % SLOT_US != 0)).sum().alias("rows_offgrid"),
        (pl.col("cust") < 0).sum().alias("rows_negative"),
    ).row(0, named=True)
    s = (r.filter(pl.col("ts0").is_not_null())
         .with_columns(((pl.col("ts0").dt.epoch("us") // SLOT_US) * SLOT_US).cast(pl.Datetime("us")).alias("ts"))
         .group_by("fips", "ts").agg(pl.col("cust").max(), pl.len().alias("n")))
    del r
    st["keys_after_floor"] = s.height
    st["keys_collided"] = int((s["n"] > 1).sum())
    st["rows_merged"] = int((s["n"] - 1).sum())
    feed = s.select("ts").unique().sort("ts").with_columns(pl.int_range(1, pl.len() + 1, dtype=pl.Int64).alias("g"))
    st["feed_slots"] = feed.height

    cty = pl.from_pandas(counties[["fips", "zone", "mcc"]])
    ldm = pl.DataFrame(local_day_table(feed["ts"].to_list(), sorted(counties.zone.unique())),
                       schema={"ts": pl.Datetime("us"), "zone": pl.String, "day": pl.Date}, orient="row")
    st["rows_no_zone"] = int(s.join(cty, on="fips", how="anti").height)

    nb = s.filter(pl.col("cust").is_not_null()).sort("fips", "ts")
    one = pl.duration(minutes=15)
    pv, pt = pl.col("cust").shift(1).over("fips"), pl.col("ts").shift(1).over("fips")
    nv, nt = pl.col("cust").shift(-1).over("fips"), pl.col("ts").shift(-1).over("fips")
    pv2, pt2 = pl.col("cust").shift(2).over("fips"), pl.col("ts").shift(2).over("fips")
    nv2, nt2 = pl.col("cust").shift(-2).over("fips"), pl.col("ts").shift(-2).over("fips")
    two = pl.duration(minutes=30)
    c0 = pl.col("cust")
    prev_ok = pt.is_null() | (pt != pl.col("ts") - one) | (pv < spike_ratio * c0)
    next_ok = nt.is_null() | (nt != pl.col("ts") + one) | (nv < spike_ratio * c0)
    ctx_high = ((pt2 == pl.col("ts") - two) & (nt2 == pl.col("ts") + two) & (pv2 >= keep_ratio * c0)
                & (nv2 >= keep_ratio * c0)).fill_null(False)
    dip = ((pt == pl.col("ts") - one) & (nt == pl.col("ts") + one) & (pv >= spike_min) & (nv >= spike_min)
           & (c0 < spike_ratio * pv) & (c0 < spike_ratio * nv)).fill_null(False)
    nb = nb.with_columns(((c0 >= spike_min) & prev_ok & next_ok & ~ctx_high).fill_null(False).alias("spike"),
                         dip.alias("dip")).select("fips", "ts", "cust", "spike", "dip")
    bl = s.filter(pl.col("cust").is_null()).select("fips", "ts", "cust", pl.lit(False).alias("spike"),
                                                   pl.lit(False).alias("dip"))
    c = (pl.concat([nb, bl]).join(cty, on="fips").join(feed, on="ts").join(ldm, on=["ts", "zone"])
         .select("fips", "ts", "g", "cust", "spike", "dip", "day", "mcc"))
    del s, nb, bl
    st["spikes"] = int(c["spike"].sum())
    st["dips"] = int(c["dip"].sum())
    c.select("fips", "ts", "g", "cust", "spike", "dip", "day").sort("fips", "ts").write_parquet(
        f"{out_dir}/snap_{year}.parquet", compression="zstd")
    feed.write_parquet(f"{out_dir}/feed_{year}.parquet")

    ns = ~pl.col("spike") & ~pl.col("dip")
    base = c.group_by("fips", "day").agg(
        pl.len().cast(pl.Int64).alias("n_rows"), pl.col("cust").is_null().sum().cast(pl.Int64).alias("n_blank"),
        pl.col("spike").sum().cast(pl.Int64).alias("n_spikes"), pl.col("dip").sum().cast(pl.Int64).alias("n_dips"),
        pl.col("cust").max().alias("peak_raw"),
        pl.col("cust").filter(ns).max().fill_null(0).alias("peak"),
        (pl.col("cust").filter(ns).sum() * 0.25).alias("cust_hours"),
        (ns & (pl.col("cust") > 0)).sum().cast(pl.Int64).alias("n_pos"),
        ((ns & (pl.col("cust") >= 0.01 * pl.col("mcc"))).sum() * 0.25).alias("hours_ge_1pct"),
        ((ns & (pl.col("cust") >= 0.05 * pl.col("mcc"))).sum() * 0.25).alias("hours_ge_5pct"),
    )
    skip = pl.col("cust").is_null() | pl.col("spike") | pl.col("dip")
    u = (c.filter(skip | (pl.col("cust") > 0)).sort("fips", "g")
         .with_columns(skip.alias("skip"))
         .with_columns(pl.col("skip").cast(pl.Int64).cum_sum().over("fips").alias("cskip")))
    out = base
    for name, cond in _run_conds().items():
        q = (u.filter(~pl.col("skip") & cond).sort("fips", "day", "g")
             .with_columns((pl.col("g") - pl.col("cskip")
                            - pl.int_range(1, pl.len() + 1, dtype=pl.Int64).over("fips", "day")).alias("grp"))
             .group_by("fips", "day", "grp").agg(pl.len().alias("n"))
             .group_by("fips", "day").agg((pl.col("n").max() * 0.25).alias(name)))
        out = out.join(q, on=["fips", "day"], how="left").with_columns(pl.col(name).fill_null(0.0))
    out = out.sort("fips", "day")
    out.write_parquet(f"{out_dir}/cday_{year}.parquet", compression="zstd")
    st["county_days"] = out.height
    st["snap_rows"] = c.height
    return {k: int(v) if v is not None else 0 for k, v in st.items()}
