"""C3.2 static county features and C3.5 county graph.

Vintages (D-022): MCC (EAGLE-I, 2022), population 2019 (D34, Census estimates vintage 2019), TIGER 2020 land area
and centroid (D42), SVI 2020 (D31), ACS 2019-2023 median year built and median household income (D32; reference
period before the test years, released Dec 2024), HIFLD transmission lines (D35, single snapshot of unknown date),
EIA-861 2023 service territory and ownership (D5). None of these uses outage labels.

usage: python c3_static.py static | graph
writes features/static.parquet, features/graph_edges.parquet, results/features/{static_*,graph_stats}.json/csv
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import zipfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import county_zone_table, load_config, read_mcc, scope_counties  # noqa: E402
from xlsx_lite import read_rows  # noqa: E402

CFG = load_config()
P = CFG["paths"]
RAW = P["raw"]
RES = os.path.join(P["results"], "features")
CRS = CFG["hazards"]["equal_area_crs"]
EIA_YEAR = 2023


def scope() -> list[str]:
    keep, _ = scope_counties(CFG, read_mcc(RAW), county_zone_table(RAW))
    return keep


def tiger():
    import geopandas as gpd
    g = gpd.read_file(f"/vsizip/{RAW}/D42/tl_2020_us_county.zip")[["GEOID", "NAME", "NAMELSAD", "ALAND", "AWATER", "INTPTLAT", "INTPTLON",
                                                                    "geometry"]]
    return g.rename(columns={"GEOID": "fips"})


def norm_name(s: str) -> str:
    s = s.lower().replace("&", "and")
    s = re.sub(r"\b(county|parish|borough|census area|city and borough|municipality|municipio)\b", "", s)
    s = s.replace("saint ", "st ").replace("st. ", "st ").replace("ste. ", "ste ")
    return re.sub(r"[^a-z0-9]", "", s)


def eia_shares(counties: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Per county: number of distribution utilities and the customer-weighted share served by cooperatives and by
    public power. A utility's customers in a state (Sales_Ult_Cust, bundled + delivery) are spread evenly over the
    counties it lists in that state (Service_Territory). County names are matched to FIPS within the state."""
    z = zipfile.ZipFile(os.path.join(RAW, "D5", f"f861{EIA_YEAR}.zip"))
    names = z.namelist()
    st = read_rows(z, next(n for n in names if n.startswith("Service_Territory")))
    hdr = st[0]
    st = pd.DataFrame([r + [None] * (len(hdr) - len(r)) for r in st[1:] if r], columns=hdr)
    st = st.rename(columns={"Utility Number": "uid", "State": "state", "County": "county"})[["uid", "state", "county"]]
    sales = read_rows(z, next(n for n in names if n.startswith("Sales_Ult_Cust_") and "CS" not in n))
    top, h = sales[0], sales[2]
    tot = max(i for i, v in enumerate(top) if v and str(v).strip().upper() == "TOTAL")
    cnt = next(i for i in range(tot, len(h)) if h[i] and "count" in str(h[i]).lower())
    rows = []
    for r in sales[3:]:
        if len(r) > cnt and r[1]:
            rows.append({"uid": r[1], "state": r[6], "service": r[4], "own": r[7], "cust": pd.to_numeric(r[cnt], errors="coerce")})
    sl = pd.DataFrame(rows)
    sl = sl[sl.service.isin(["Bundled", "Delivery"])]
    cust = sl.groupby(["uid", "state"]).agg(cust=("cust", "sum"), own=("own", "first")).reset_index()
    # county name -> fips within state (TIGER names, states by D45 postal codes)
    from geo import nws_counties
    ab = {}
    for r in nws_counties(RAW):
        if r.get("STATE") and r.get("FIPS"):
            ab.setdefault(r["STATE"], r["FIPS"][:2])
    nm = counties.assign(state_fips=counties.fips.str[:2], key=counties.NAMELSAD.map(norm_name))   # "Richmond city" vs "Richmond County"
    look = {(sf, k): f for sf, k, f in zip(nm.state_fips, nm.key, nm.fips)}
    st["fips"] = [look.get((ab.get(s), norm_name(str(c)))) for s, c in zip(st.state, st.county)]
    match = float(st.fips.notna().mean())
    st = st[st.fips.notna()].drop_duplicates(["uid", "state", "fips"])
    st["n_cty"] = st.groupby(["uid", "state"]).fips.transform("size")
    x = st.merge(cust, on=["uid", "state"], how="left")
    x["w"] = x.cust / x.n_cty
    pub = {"Municipal", "Political Subdivision", "State", "Federal", "Municipal Mktg Authority"}
    x["coop"] = x.own.eq("Cooperative")
    x["public"] = x.own.isin(pub)
    x = x[x.own.notna() & x.w.notna() & (x.own.isin(pub) | x.own.isin({"Cooperative", "Investor Owned"}))]
    g = x.groupby("fips")
    out = pd.DataFrame({"st_n_utils": g.uid.nunique(),
                        "st_share_coop": g.apply(lambda d: (d.w * d.coop).sum() / d.w.sum() if d.w.sum() > 0 else np.nan),
                        "st_share_public": g.apply(lambda d: (d.w * d.public).sum() / d.w.sum() if d.w.sum() > 0 else np.nan)})
    return out.reset_index(), {"eia_year": EIA_YEAR, "service_territory_rows_matched": match}


def acs_table(name: str, col: str) -> pd.Series:
    d = pd.read_csv(os.path.join(RAW, "D32", name), sep="|", dtype=str)
    d = d[d.GEO_ID.str.startswith("0500000US")]
    return pd.to_numeric(d.set_index(d.GEO_ID.str[-5:])[col], errors="coerce")


def cmd_static(a):
    import geopandas as gpd
    import shapely
    os.makedirs(RES, exist_ok=True)
    keep = scope()
    mcc = read_mcc(RAW)
    t = tiger()
    t = t[t.fips.isin(keep)].copy()
    df = pd.DataFrame({"fips": keep}).merge(pd.DataFrame(t.drop(columns="geometry")), on="fips", how="left")
    df["land_km2"] = df.ALAND.astype(float) / 1e6
    df["st_log_land_km2"] = np.log1p(df.land_km2)
    df["st_water_share"] = df.AWATER.astype(float) / (df.ALAND.astype(float) + df.AWATER.astype(float))
    df["st_lat"] = df.INTPTLAT.astype(float)
    df["st_lon"] = df.INTPTLON.astype(float)
    df["st_log_mcc"] = np.log(df.fips.map(mcc))
    df["st_log_cust_density"] = np.log1p(df.fips.map(mcc) / df.land_km2)
    pop = pd.read_csv(os.path.join(RAW, "D34", "co-est2019-alldata.csv"), dtype=str, encoding="latin-1")
    pop = pop[pop.SUMLEV == "050"]
    pop = pd.to_numeric(pop.set_index(pop.STATE + pop.COUNTY).POPESTIMATE2019, errors="coerce")
    df["st_log_pop"] = np.log1p(df.fips.map(pop))
    df["st_log_pop_density"] = np.log1p(df.fips.map(pop) / df.land_km2)
    svi = pd.read_csv(os.path.join(RAW, "D31", "SVI_2020_US_county.csv"), dtype={"FIPS": str})
    svi["FIPS"] = svi.FIPS.str.zfill(5)
    svi = svi.set_index("FIPS")
    for c in ["RPL_THEMES", "RPL_THEME1", "RPL_THEME2", "RPL_THEME3", "RPL_THEME4", "EP_POV150", "EP_AGE65", "EP_MOBILE",
              "EP_NOVEH", "EP_UNEMP"]:
        if c in svi:
            v = pd.to_numeric(svi[c], errors="coerce").where(lambda s: s > -999)
            df[f"st_svi_{c.lower()}"] = df.fips.map(v)
    df["st_med_year_built"] = df.fips.map(acs_table("acsdt5y2023-b25035.dat", "B25035_E001")).where(lambda s: s > 1000)
    df["st_log_med_income"] = np.log(df.fips.map(acs_table("acsdt5y2023-b19013.dat", "B19013_E001")).where(lambda s: s > 0))
    # transmission line km per 1,000 km2 of land, by voltage class (unknown or non-positive codes kept separately)
    # the mirror's GeoParquet "geo" metadata has crs: null; coordinates are lon/lat degrees (bbox -159.8 to 144.8,
    # 13.4 to 65.0, probe job 22805603), so WGS84 is set before projecting (D-025)
    tl = gpd.read_parquet(os.path.join(RAW, "D35", "transmission-lines.zstd.parquet"))
    if tl.crs is None:
        tl = tl.set_crs(4326)
    tl = tl.to_crs(CRS)
    v = pd.to_numeric(tl.VOLTAGE, errors="coerce")
    tl["vcls"] = np.select([v <= 0, v < 100, v < 230, v < 345], ["unk", "lt100", "100_229", "230_344"], "ge345")
    tl.loc[v.isna(), "vcls"] = "unk"
    tg = t.to_crs(CRS)[["fips", "geometry"]].reset_index(drop=True)
    j = gpd.sjoin(tl[["vcls", "geometry"]].reset_index(drop=True), tg, predicate="intersects", how="inner")
    j["km"] = shapely.length(shapely.intersection(j.geometry.values, tg.geometry.values[j.index_right.values])) / 1000
    km = j.groupby(["fips", "vcls"]).km.sum().unstack(fill_value=0)
    for c in ["lt100", "100_229", "230_344", "ge345", "unk"]:
        df[f"st_tx_{c}"] = df.fips.map(km[c] if c in km else pd.Series(dtype=float)).fillna(0) / df.land_km2 * 1000
    df["st_tx_all"] = df[[c for c in df if c.startswith("st_tx_")]].sum(axis=1)
    eia, est = eia_shares(t)
    df = df.merge(eia, on="fips", how="left")
    feats = [c for c in df if c.startswith("st_")]
    cov = df[feats].notna().mean().rename("non_missing_share")
    cov.to_csv(os.path.join(RES, "static_coverage.csv"))
    # missing values: state median, then national median (recorded); a missing flag only where > 1% missing
    for c in feats:
        if df[c].isna().mean() > 0.01:
            df[f"{c}_missing"] = df[c].isna().astype("int8")
        df[c] = df[c].fillna(df.groupby(df.fips.str[:2])[c].transform("median")).fillna(df[c].median())
    out = df[["fips"] + [c for c in df if c.startswith("st_")]]
    out.to_parquet(os.path.join(P["features"], "static.parquet"), index=False)
    est.update(n_counties=len(out), n_static_feat=out.shape[1] - 1, tx_lines=len(tl),
               tx_unknown_voltage=int((tl.vcls == "unk").sum()))
    json.dump(est, open(os.path.join(RES, "static_stats.json"), "w"), indent=1)
    print("STATIC", json.dumps(est), flush=True)
    print(cov.to_string(), flush=True)


def cmd_graph(a):
    import shapely
    os.makedirs(RES, exist_ok=True)
    keep = scope()
    t = tiger()
    t = t.set_index("fips").loc[keep].reset_index().to_crs(CRS)
    geoms = shapely.make_valid(t.geometry.values)
    tree = shapely.STRtree(geoms)
    left, right = tree.query(geoms, predicate="intersects")      # queen contiguity: share at least one point
    m = left != right
    e = pd.DataFrame({"src": t.fips.values[left[m]], "dst": t.fips.values[right[m]]})
    e = e.drop_duplicates().sort_values(["src", "dst"]).reset_index(drop=True)
    e.to_parquet(os.path.join(P["features"], "graph_edges.parquet"), index=False)
    deg = e.groupby("src").size().reindex(keep, fill_value=0)
    iso = deg[deg == 0].index.tolist()
    sym = len(e.merge(e.rename(columns={"src": "dst", "dst": "src"}), on=["src", "dst"])) == len(e)
    stats = {"nodes": len(keep), "directed_edges": len(e), "undirected_edges": len(e) // 2, "isolated_nodes": len(iso),
             "isolated": iso, "symmetric": sym, "mean_degree": float(deg.mean()), "max_degree": int(deg.max())}
    json.dump(stats, open(os.path.join(RES, "graph_stats.json"), "w"), indent=1)
    print("GRAPH", json.dumps(stats), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["static", "graph"])
    a = ap.parse_args()
    {"static": cmd_static, "graph": cmd_graph}[a.cmd](a)
