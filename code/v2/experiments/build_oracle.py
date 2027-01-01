"""C6.2 oracle inputs: information that only exists after day D (upper bound, never a headline).

* NOAA Storm Events (D2): events covering county-day D (county events by FIPS; zone events through the C2 zone map,
  D3 code as fallback), counted by group, plus the largest measured or estimated wind (knots). Dates are the local
  standard-time begin and end dates given by NCEI; spans longer than 5 days are capped.
* gridMET (D9): county mean and max of daily mean 10 m wind (vs), mean and max precipitation (pr), min of daily
  minimum and max of daily maximum temperature (tmmn, tmmx). Cells join a county by cell center. gridMET's day
  boundary is UNVERIFIED (docs/05 Q11); the file date is taken as local day D.

usage: python build_oracle.py
writes features/oracle_day.parquet, features/oracle_cols.json, cubes/fcst_oracle.npy, results/oracle/oracle_stats.json
"""
from __future__ import annotations

import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evalkit as ek  # noqa: E402
from geo import nws_counties, nws_zone_county  # noqa: E402

P, RAW = ek.P, ek.P["raw"]
OUT = os.path.join(P["results"], "oracle")
GROUPS = {"wind": ["Thunderstorm Wind", "High Wind", "Strong Wind"], "tornado": ["Tornado"], "hail": ["Hail"],
          "winter": ["Winter Storm", "Ice Storm", "Blizzard", "Heavy Snow", "Winter Weather", "Lake-Effect Snow", "Sleet"],
          "flood": ["Flash Flood", "Flood", "Coastal Flood", "Lakeshore Flood", "Heavy Rain"],
          "tropical": ["Hurricane", "Hurricane (Typhoon)", "Tropical Storm", "Tropical Depression", "Storm Surge/Tide"],
          "heat": ["Heat", "Excessive Heat"], "cold": ["Cold/Wind Chill", "Extreme Cold/Wind Chill", "Frost/Freeze"],
          "fire": ["Wildfire"]}
EV2G = {e: g for g, es in GROUPS.items() for e in es}


def storm_events(nodes: list[str]) -> pd.DataFrame:
    ab = {}
    for r in nws_counties(RAW):
        if r.get("STATE") and r.get("FIPS"):
            ab.setdefault(r["FIPS"][:2], r["STATE"])
    zmap = pd.read_parquet(os.path.join(P["processed"], "zone_county_map.parquet"))[["NWS_UGC", "fips"]].drop_duplicates()
    d3 = pd.DataFrame([r[:7] for r in nws_zone_county(RAW)], columns=["st", "zn", "cwa", "name", "stzone", "cname", "fips"])
    d3["NWS_UGC"] = d3.st + "Z" + d3.zn.str.zfill(3)
    z2c = pd.concat([zmap, d3[~d3.NWS_UGC.isin(zmap.NWS_UGC)][["NWS_UGC", "fips"]]]).drop_duplicates()
    rows, stats = [], {}
    for f in sorted(glob.glob(os.path.join(RAW, "D2", "StormEvents_details-ftp_v1.0_d20*.csv.gz"))):
        y = int(re.search(r"_d(\d{4})_c", os.path.basename(f)).group(1))   # "StormEvents_details" also contains "_d"
        if y < 2014 or y > 2025:
            continue
        e = pd.read_csv(f, dtype=str, usecols=["STATE_FIPS", "CZ_TYPE", "CZ_FIPS", "EVENT_TYPE", "BEGIN_YEARMONTH",
                                               "BEGIN_DAY", "END_YEARMONTH", "END_DAY", "MAGNITUDE", "MAGNITUDE_TYPE"])
        e = e[e.EVENT_TYPE.isin(EV2G)].copy()
        e["group"] = e.EVENT_TYPE.map(EV2G)
        e["st"] = e.STATE_FIPS.str.zfill(2)
        e["b"] = pd.to_datetime(e.BEGIN_YEARMONTH + e.BEGIN_DAY.str.zfill(2), format="%Y%m%d", errors="coerce")
        e["e"] = pd.to_datetime(e.END_YEARMONTH + e.END_DAY.str.zfill(2), format="%Y%m%d", errors="coerce")
        e = e[e.b.notna()]
        e["e"] = e.e.fillna(e.b).clip(upper=e.b + pd.Timedelta(days=4))
        e["mag"] = pd.to_numeric(e.MAGNITUDE, errors="coerce").where(e.group.eq("wind") & e.MAGNITUDE_TYPE.isin(["EG", "MG", "ES", "MS"]))
        c = e[e.CZ_TYPE == "C"].assign(fips=lambda d: d.st + d.CZ_FIPS.str.zfill(3))
        z = e[e.CZ_TYPE == "Z"].assign(NWS_UGC=lambda d: d.st.map(ab) + "Z" + d.CZ_FIPS.str.zfill(3)).merge(z2c, on="NWS_UGC")
        x = pd.concat([c, z], ignore_index=True)
        x = x[x.fips.isin(nodes)]
        n = (x.e - x.b).dt.days + 1
        x = x.loc[x.index.repeat(n)].copy()
        x["day"] = x.b + pd.to_timedelta(x.groupby(level=0).cumcount(), unit="D")
        rows.append(x[["fips", "day", "group", "mag"]])
        stats[y] = {"events_in_groups": int(len(e)), "county_rows": int(len(c)), "zone_rows_mapped": int(len(z))}
    se = pd.concat(rows, ignore_index=True)
    out = se.pivot_table(index=["fips", "day"], columns="group", values="mag", aggfunc="size", fill_value=0)
    out.columns = [f"or_se_n_{c}" for c in out.columns]
    out["or_se_max_wind_kt"] = se.groupby(["fips", "day"]).mag.max()
    out = out.fillna(0).reset_index()
    return out, stats


def gridmet(nodes: list[str]) -> pd.DataFrame:
    import geopandas as gpd
    import xarray as xr
    t = gpd.read_file(f"/vsizip/{RAW}/D42/tl_2020_us_county.zip")[["GEOID", "geometry"]]
    t = t[t.GEOID.isin(nodes)].to_crs("EPSG:4326")
    ds = xr.open_dataset(os.path.join(RAW, "D9", "pr_2020.nc"))
    lat, lon = ds["lat"].values, ds["lon"].values
    LON, LAT = np.meshgrid(lon, lat)
    pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(LON.ravel(), LAT.ravel()), crs="EPSG:4326")
    j = gpd.sjoin(pts, t, predicate="within", how="inner")
    cell, cty = j.index.values, j.GEOID.values
    o = np.argsort(cty, kind="mergesort")
    cell, cty = cell[o], cty[o]
    starts = np.r_[0, np.nonzero(cty[1:] != cty[:-1])[0] + 1]
    names = cty[starts]
    cnt = np.diff(np.r_[starts, len(cty)])
    frames = []
    var = {"pr": "precipitation_amount", "vs": "wind_speed", "tmmn": "air_temperature", "tmmx": "air_temperature"}
    for y in range(2015, 2026):
        cols = {}
        for v, vn in var.items():
            d = xr.open_dataset(os.path.join(RAW, "D9", f"{v}_{y}.nc"))
            name = vn if vn in d else list(d.data_vars)[0]
            arr = d[name].values.reshape(d[name].shape[0], -1)[:, cell].astype(np.float32)    # [days, cells in counties]
            days = pd.to_datetime(d["day"].values)
            fill = np.isnan(arr)
            if v in ("pr", "vs"):
                a0 = np.where(fill, 0, arr)
                cols[f"or_{v}_mean"] = (np.add.reduceat(a0, starts, axis=1) / np.maximum(np.add.reduceat((~fill).astype(np.int32), starts, axis=1), 1))
                cols[f"or_{v}_max"] = np.maximum.reduceat(np.where(fill, -np.inf, arr), starts, axis=1)
            elif v == "tmmn":
                cols["or_tmmn_min"] = np.minimum.reduceat(np.where(fill, np.inf, arr), starts, axis=1)
            else:
                cols["or_tmmx_max"] = np.maximum.reduceat(np.where(fill, -np.inf, arr), starts, axis=1)
        df = pd.DataFrame({"fips": np.tile(names, len(days)), "day": np.repeat(days, len(names))})
        for k, v in cols.items():
            df[k] = np.where(np.isfinite(v), v, np.nan).ravel()
        frames.append(df)
        print("gridmet", y, flush=True)
    g = pd.concat(frames, ignore_index=True)
    return g, {"cells_in_counties": int(len(cell)), "counties_with_cells": int(len(names)), "min_cells": int(cnt.min())}


def main():
    os.makedirs(OUT, exist_ok=True)
    meta = json.load(open(os.path.join(P["cubes"], "meta.json")))
    nodes = meta["nodes"]
    se, s1 = storm_events(nodes)
    gm, s2 = gridmet(nodes)
    o = gm.merge(se, on=["fips", "day"], how="left")
    sec = [c for c in o if c.startswith("or_se_")]
    o[sec] = o[sec].fillna(0)
    cols = [c for c in o if c.startswith("or_")]
    for c in cols:
        o[c] = o[c].fillna(o[c].median()).astype("float32")
    o.to_parquet(os.path.join(P["features"], "oracle_day.parquet"), index=False)
    json.dump(cols, open(os.path.join(P["features"], "oracle_cols.json"), "w"))
    # cube version, standardized with training-year in_main statistics
    nidx = {f: i for i, f in enumerate(nodes)}
    didx = {d: i for i, d in enumerate(meta["days"])}
    di = o.day.dt.strftime("%Y-%m-%d").map(didx)
    ok = di.notna().values
    arr = np.zeros((len(nodes), len(meta["days"]), len(cols)), np.float32)
    vals = o.loc[ok, cols].to_numpy(np.float32)
    for i, c in enumerate(cols):
        if c.startswith("or_se_n_") or c.startswith("or_pr"):
            vals[:, i] = np.log1p(np.clip(vals[:, i], 0, None))
    arr[o.fips.map(nidx).values[ok], di.values[ok].astype(int)] = vals
    mask = np.load(os.path.join(P["cubes"], "mask.npy"))
    days = np.array(meta["days"])
    tr = (days >= meta["split_days"]["train"][0]) & (days <= meta["split_days"]["train"][1])
    sel = arr[mask & tr[None, :]]
    mu, sd = sel.mean(0), sel.std(0)
    sd[sd < 1e-6] = 1
    np.save(os.path.join(P["cubes"], "fcst_oracle.npy"), ((arr - mu) / sd).astype(np.float32))
    json.dump({"storm_events": s1, "gridmet": s2, "cols": cols, "rows": len(o)}, open(os.path.join(OUT, "oracle_stats.json"), "w"),
              indent=1)
    print("ORACLE", len(o), cols, flush=True)


if __name__ == "__main__":
    main()
