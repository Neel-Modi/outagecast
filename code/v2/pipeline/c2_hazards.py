"""C2: day-ahead hazard signals known at 18:00 local on D minus 1.

usage (Delta, v2 env, from code/v2/pipeline):
  python c2_hazards.py zones       zone polygons in the IEM warning files -> counties (area overlay), D3 cross-check
  python c2_hazards.py products    every county/zone warning row (2014-2025) -> county rows with family and level
  python c2_hazards.py outlooks    SPC Day 2 convective and WPC Day 2 excessive-rain polygons -> county categories
  python c2_hazards.py features    features/hazard_day.parquet (one row per in-scope county x label day)
  python c2_hazards.py stats       outlook area-share choice (validation), warning lift table and figure, metrics

Leakage rule (D-012, D-021). A warning row of D22 is used for target day D only if its INIT_ISS (time of the NWS
product that first put this UGC in the event; fixed for life, IEM VTEC FAQ) is before the cutoff (18:00 local on
D minus 1, per county) and its INIT_EXP (expiry at first issuance, also fixed) is after the start of local day D.
ISSUED, EXPIRED, UPDATED and STATUS are never used: they hold the event's last known state, which can be written
after the cutoff. An outlook is used only if PRODISS is before the cutoff and it is a Day 2 product valid for D.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import zipfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import county_zone_table, load_config, read_mcc, scope_counties, update_metrics  # noqa: E402
from geo import nws_counties, nws_zone_county  # noqa: E402

CFG = load_config()
P = CFG["paths"]
H = CFG["hazards"]
RAW = P["raw"]
OUTP = os.environ.get("C2_OUT", P["processed"])
RES = os.path.join(os.environ.get("C2_OUT", P["results"]), "hazards")
YEARS = range(CFG["years"]["first_file"], CFG["years"]["last"] + 1)
if os.environ.get("C2_YEARS"):            # smoke runs only, e.g. C2_YEARS=2024 with C2_OUT pointing to a scratch folder
    YEARS = [int(y) for y in os.environ["C2_YEARS"].split(",")]
FAMILIES = list(H["families"])
PH2FAM = {ph: fam for fam, phs in H["families"].items() for ph in phs}
T0 = time.time()
MAX_VALID_DAYS = 365


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def state_abbr_to_fips() -> dict[str, str]:
    m = {}
    for r in nws_counties(RAW):
        if r.get("STATE") and r.get("FIPS"):
            m.setdefault(r["STATE"], r["FIPS"][:2])
    return m


def land_states() -> dict[str, str]:
    """Postal code -> state FIPS for the 50 states and DC (marine and territory UGC prefixes drop out)."""
    keep = set(CFG["scope"]["state_fips"])
    return {k: v for k, v in state_abbr_to_fips().items() if v in keep}


def wwa_path(year: int) -> str:
    z = os.path.join(RAW, "D22", f"{year}_all.zip")
    shp = next(n for n in zipfile.ZipFile(z).namelist() if n.endswith(".shp"))
    return f"/vsizip/{z}/{shp}"


def counties_gdf():
    import geopandas as gpd
    g = gpd.read_file(f"/vsizip/{RAW}/D42/tl_2020_us_county.zip")[["GEOID", "geometry"]].rename(columns={"GEOID": "fips"})
    g = g[g.fips.str[:2].isin(CFG["scope"]["state_fips"])].to_crs(H["equal_area_crs"])
    g["county_km2"] = g.area / 1e6
    return g.reset_index(drop=True)


def scope_table() -> pd.DataFrame:
    zones = county_zone_table(RAW)
    mcc = read_mcc(RAW)
    keep, _ = scope_counties(CFG, mcc, zones)
    zmap = {z["fips"]: z["zone"] for z in zones}
    return pd.DataFrame({"fips": keep, "zone": [zmap[f] for f in keep]})


# ---------------------------------------------------------------------------------------------- zones
def cmd_zones(a):
    import geopandas as gpd
    import pyogrio
    import shapely
    os.makedirs(RES, exist_ok=True)
    st = land_states()
    parts = []
    for y in YEARS:
        g = pyogrio.read_dataframe(wwa_path(y), columns=["NWS_UGC", "GTYPE", "AREA_KM2"], where="GTYPE = 'C'")
        g = g[(g.NWS_UGC.str[2] == "Z") & g.NWS_UGC.str[:2].isin(st)]
        g["akey"] = pd.to_numeric(g.AREA_KM2, errors="coerce").round(2)
        n_rows = len(g)
        g = g.drop_duplicates(["NWS_UGC", "akey"])
        g["first_year"] = y
        parts.append(g[["NWS_UGC", "akey", "first_year", "geometry"]])
        log(y, "zone rows", n_rows, "unique (ugc, area)", len(g))
    z = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs=parts[0].crs)
    z = z.sort_values(["NWS_UGC", "akey", "first_year"]).drop_duplicates(["NWS_UGC", "akey"]).reset_index(drop=True)
    z["has_geom"] = ~(z.geometry.isna() | z.geometry.is_empty)
    zg = z[z.has_geom].to_crs(H["equal_area_crs"]).copy()
    zg["geometry"] = shapely.make_valid(zg.geometry.values)
    zg["zone_km2"] = zg.area / 1e6
    cty = counties_gdf()
    cty["geometry"] = shapely.make_valid(cty.geometry.values)
    j = gpd.sjoin(zg[["NWS_UGC", "akey", "zone_km2", "geometry"]], cty, predicate="intersects", how="inner")
    inter = shapely.intersection(j.geometry.values, cty.geometry.values[j.index_right.values])
    j["inter_km2"] = shapely.area(inter) / 1e6
    j["share_county"] = j.inter_km2 / j.county_km2
    j["share_zone"] = j.inter_km2 / j.zone_km2
    j = pd.DataFrame(j.drop(columns="geometry")).reset_index(drop=True)   # sjoin repeats left labels; idxmax needs unique
    keep = (j.share_county >= 0.10) | (j.share_zone >= 0.50)
    best = j.loc[j.groupby(["NWS_UGC", "akey"]).inter_km2.idxmax()]          # fallback: largest overlap
    m = pd.concat([j[keep], best]).drop_duplicates(["NWS_UGC", "akey", "fips"])
    m = m[m.inter_km2 > 0][["NWS_UGC", "akey", "fips", "share_county", "share_zone"]]
    m["method"] = "overlay"
    # zone keys without geometry: fall back to the current NWS zone-county file (D3)
    d3 = pd.DataFrame([r[:7] for r in nws_zone_county(RAW)], columns=["st", "zn", "cwa", "name", "stzone", "cname", "fips"])
    d3["ugc"] = d3.st + "Z" + d3.zn.str.zfill(3)
    nog = z[~z.has_geom][["NWS_UGC", "akey"]].merge(d3[["ugc", "fips"]], left_on="NWS_UGC", right_on="ugc").drop(columns="ugc")
    nog["share_county"], nog["share_zone"], nog["method"] = np.nan, np.nan, "d3_code"
    m = pd.concat([m, nog], ignore_index=True)
    m = m[m.fips.str[:2].isin(CFG["scope"]["state_fips"])]
    m.to_parquet(os.path.join(OUTP, "zone_county_map.parquet"), index=False)
    # cross-check with D3 for zone codes that D3 still lists (latest geometry of each code)
    latest = z[z.has_geom].sort_values("first_year").groupby("NWS_UGC").tail(1)[["NWS_UGC", "akey"]]
    mm = latest.merge(m, on=["NWS_UGC", "akey"]).groupby("NWS_UGC").fips.apply(frozenset)
    dd = d3.groupby("ugc").fips.apply(frozenset)
    both = mm.index.intersection(dd.index)
    exact = sum(mm[u] == dd[u] for u in both)
    jac = np.mean([len(mm[u] & dd[u]) / len(mm[u] | dd[u]) for u in both])
    stats = {"zone_keys": len(z), "zone_keys_with_geometry": int(z.has_geom.sum()),
             "zone_keys_mapped": int(m[["NWS_UGC", "akey"]].drop_duplicates().shape[0]),
             "pairs": len(m), "d3_codes_compared": len(both), "d3_exact_match": int(exact), "d3_mean_jaccard": float(jac)}
    json.dump(stats, open(os.path.join(RES, "zone_map_stats.json"), "w"), indent=1)
    log("ZONES", json.dumps(stats))


# ---------------------------------------------------------------------------------------------- products
def cmd_products(a):
    import pyogrio
    os.makedirs(RES, exist_ok=True)
    st = land_states()
    zmap = pd.read_parquet(os.path.join(OUTP, "zone_county_map.parquet"))
    d3 = pd.DataFrame([r[:7] for r in nws_zone_county(RAW)], columns=["st", "zn", "cwa", "name", "stzone", "cname", "fips"])
    d3["NWS_UGC"] = d3.st + "Z" + d3.zn.str.zfill(3)
    cols = ["WFO", "PHENOM", "SIG", "ETN", "GTYPE", "NWS_UGC", "AREA_KM2", "INIT_ISS", "INIT_EXP"]
    out, rep, phen = [], [], []
    for y in YEARS:
        d = pyogrio.read_dataframe(wwa_path(y), columns=cols, read_geometry=False)
        n_all = len(d)
        d = d[d.GTYPE == "C"]
        n_c = len(d)
        d = d[d.NWS_UGC.str[:2].isin(st)]
        n_land = len(d)
        phen.append(d.groupby(["PHENOM", "SIG"]).size().rename(str(y)))
        d = d[d.PHENOM.isin(PH2FAM)]
        n_fam = len(d)
        cty = d[d.NWS_UGC.str[2] == "C"].copy()
        cty["fips"] = cty.NWS_UGC.str[:2].map(st) + cty.NWS_UGC.str[3:6]
        cty["method"] = "county_ugc"
        zn = d[d.NWS_UGC.str[2] == "Z"].copy()
        zn["akey"] = pd.to_numeric(zn.AREA_KM2, errors="coerce").round(2)
        zj = zn.merge(zmap[["NWS_UGC", "akey", "fips", "method"]], on=["NWS_UGC", "akey"], how="left")
        miss = zj.fips.isna()
        zfb = zj[miss].drop(columns=["fips", "method"]).merge(d3[["NWS_UGC", "fips"]], on="NWS_UGC", how="left")
        zfb["method"] = np.where(zfb.fips.isna(), None, "d3_code_fallback")
        zj = pd.concat([zj[~miss], zfb], ignore_index=True)
        zone_rows = len(zn)
        zone_rows_matched = zj[zj.fips.notna()][["NWS_UGC", "akey", "WFO", "PHENOM", "SIG", "ETN", "INIT_ISS"]].drop_duplicates().shape[0]
        allc = pd.concat([cty.drop(columns=[c for c in ("akey",) if c in cty]), zj[zj.fips.notna()]], ignore_index=True)
        allc["init_iss"] = pd.to_datetime(allc.INIT_ISS, format="%Y%m%d%H%M")
        allc["init_exp"] = pd.to_datetime(allc.INIT_EXP, format="%Y%m%d%H%M")
        allc["family"] = allc.PHENOM.map(PH2FAM)
        allc["level"] = allc.SIG.map(H["sig_level"]).fillna(0).astype(int)
        allc = allc[["fips", "family", "PHENOM", "SIG", "level", "WFO", "ETN", "NWS_UGC", "init_iss", "init_exp", "method"]]
        allc.columns = [c.lower() for c in allc.columns]
        allc["file_year"] = y
        out.append(allc)
        rep.append({"year": y, "rows_all": n_all, "rows_county_zone": n_c, "rows_land": n_land, "rows_in_families": n_fam,
                    "county_ugc_rows": len(cty), "zone_ugc_rows": zone_rows, "zone_rows_matched": zone_rows_matched,
                    "zone_match_rate": zone_rows_matched / max(zone_rows, 1), "county_rows_out": len(allc)})
        log(json.dumps(rep[-1]))
    pr = pd.concat(out, ignore_index=True)
    n0 = len(pr)
    pr = pr.sort_values(["fips", "init_iss", "wfo", "phenom", "sig", "etn", "nws_ugc", "file_year"])
    pr = pr.drop_duplicates(["fips", "wfo", "phenom", "sig", "etn", "nws_ugc", "init_iss"]).reset_index(drop=True)
    pr.to_parquet(os.path.join(OUTP, "nws_county_products.parquet"), index=False)
    rep = pd.DataFrame(rep)
    rep.to_csv(os.path.join(RES, "warnings_by_year.csv"), index=False)
    pd.concat(phen, axis=1).fillna(0).astype(int).sort_index().to_csv(os.path.join(RES, "phenomena_land_by_year.csv"))
    tot = {"rows_land_in_families": int(rep.rows_in_families.sum()), "zone_rows": int(rep.zone_ugc_rows.sum()),
           "zone_rows_matched": int(rep.zone_rows_matched.sum()), "county_rows": int(n0), "county_rows_dedup": len(pr)}
    tot["zone_match_rate"] = tot["zone_rows_matched"] / tot["zone_rows"]
    dur = (pr.init_exp - pr.init_iss).dt.total_seconds() / 86400
    tot.update(rows_valid_over_max_days=int((dur > MAX_VALID_DAYS).sum()), rows_exp_not_after_iss=int((dur <= 0).sum()),
               valid_days_p50=float(dur.median()), valid_days_p99=float(dur.quantile(0.99)), valid_days_max=float(dur.max()))
    json.dump(tot, open(os.path.join(RES, "products_totals.json"), "w"), indent=1)
    log("PRODUCTS", json.dumps(tot))


# ---------------------------------------------------------------------------------------------- outlooks
def outlook_zip(kind: str, year: int) -> str | None:
    z = os.path.join(RAW, "D24", f"outlooks_{kind}_d2_{year}.zip")
    if os.path.getsize(z) < 1000:          # IEM "no results" body (2014 ERO, docs/04)
        return None
    shp = next(n for n in zipfile.ZipFile(z).namelist() if n.endswith(".shp"))
    return f"/vsizip/{z}/{shp}"


def cmd_outlooks(a):
    import geopandas as gpd
    import pyogrio
    import shapely
    os.makedirs(RES, exist_ok=True)
    cty_s = counties_gdf()
    cty_s["geometry"] = shapely.make_valid(shapely.simplify(cty_s.geometry.values, 200.0))
    shares = H["outlook_area_shares"]
    iss_all, cat_all = [], []
    for kind, catmap in (("C", H["spc_cat"]), ("E", H["ero_cat"])):
        for y in YEARS:
            p = outlook_zip(kind, y)
            if p is None:
                log(kind, y, "no file (source gap)")
                continue
            g = pyogrio.read_dataframe(p)
            g["prodiss"] = pd.to_datetime(g.PRODISS, format="%Y%m%d%H%M")
            g["valid_day"] = pd.to_datetime(g.ISSUE, format="%Y%m%d%H%M").dt.normalize()
            iss = g[["prodiss", "valid_day"]].drop_duplicates()
            iss["kind"] = kind
            iss_all.append(iss)
            g = g[(g.CATEGORY == "CATEGORICAL") & g.THRESHOLD.isin(catmap) & ~(g.geometry.isna() | g.geometry.is_empty)].copy()
            if g.empty:
                continue
            g["cat"] = g.THRESHOLD.map(catmap)
            g = g.to_crs(H["equal_area_crs"]).reset_index(drop=True)
            # outlook lines are drawn by hand at coarse scale; a 1 km simplification keeps county shares and bounds memory
            g["geometry"] = shapely.make_valid(shapely.simplify(g.geometry.values, 1000.0))
            js = []
            for i0 in range(0, len(g), 100):                    # chunks of 100 polygons
                j = gpd.sjoin(g.iloc[i0:i0 + 100][["prodiss", "valid_day", "cat", "geometry"]], cty_s,
                              predicate="intersects", how="inner")
                inter = shapely.intersection(j.geometry.values, cty_s.geometry.values[j.index_right.values])
                j["share"] = shapely.area(inter) / 1e6 / j.county_km2
                js.append(pd.DataFrame(j[["prodiss", "valid_day", "fips", "cat", "share"]]))
                del inter, j
            j = pd.concat(js, ignore_index=True)
            j = j.groupby(["prodiss", "valid_day", "fips", "cat"], as_index=False).share.sum()   # same category, split polygons
            rows = []
            for s in shares:
                col = f"cat_a{int(round(s * 100))}"
                k = (j[j.share > 0] if s == 0 else j[j.share >= s]).groupby(["prodiss", "valid_day", "fips"]).cat.max().rename(col)
                rows.append(k)
            c = pd.concat(rows, axis=1).fillna(0).astype(int).reset_index()
            c["kind"] = kind
            cat_all.append(c)
            log(kind, y, "issuances", len(iss), "county rows", len(c))
    pd.concat(iss_all, ignore_index=True).drop_duplicates().to_parquet(os.path.join(OUTP, "outlook_issuances.parquet"), index=False)
    pd.concat(cat_all, ignore_index=True).to_parquet(os.path.join(OUTP, "outlook_county_cats.parquet"), index=False)


# ---------------------------------------------------------------------------------------------- features
def issue_times(zones, days) -> pd.DataFrame:
    """Per (zone, local day D): cutoff = 18:00 local on D-1, dstart and dend = local midnights, all as naive UTC."""
    out = []
    dd = pd.to_datetime(pd.Series(days))
    hr = CFG["issue_hour_local"]
    for z in zones:
        dstart = dd.dt.tz_localize(z, nonexistent="shift_forward", ambiguous=True)
        dend = (dd + pd.Timedelta(days=1)).dt.tz_localize(z, nonexistent="shift_forward", ambiguous=True)
        cut = (dd - pd.Timedelta(days=1) + pd.Timedelta(hours=hr)).dt.tz_localize(z, nonexistent="shift_forward", ambiguous=True)
        out.append(pd.DataFrame({"zone": z, "day": dd.values,
                                 "cutoff": cut.dt.tz_convert("UTC").dt.tz_localize(None).values,
                                 "dstart": dstart.dt.tz_convert("UTC").dt.tz_localize(None).values,
                                 "dend": dend.dt.tz_convert("UTC").dt.tz_localize(None).values}))
    return pd.concat(out, ignore_index=True)


def warning_features(con, products: str, grid: str) -> pd.DataFrame:
    """products: table(fips, family, level, wfo, phenom, sig, etn, init_iss, init_exp);
    grid: table(fips, day, cutoff, dstart, dend). Returns one row per grid row that has at least one allowed product,
    with lvl_/n_/hrs_ columns per family. This is the only place the D22 leakage rule is applied."""
    sel = []
    for f in FAMILIES:
        sel += [f"coalesce(max(level) FILTER (WHERE family = '{f}'), 0) AS lvl_{f}",
                f"count(DISTINCT (wfo, phenom, sig, etn)) FILTER (WHERE family = '{f}') AS n_{f}",
                f"coalesce(max(hrs) FILTER (WHERE family = '{f}'), 0) AS hrs_{f}"]
    # candidate days: a superset of the local days whose window can meet the product (US zones are UTC-4 to UTC-10).
    # Rows whose initial validity is longer than MAX_VALID_DAYS are treated as bad records and skipped (counted in
    # the products step).
    return con.execute(f"""
        WITH cand AS (
          SELECT p.*, unnest(generate_series(CAST(p.init_iss AS DATE) - 1, CAST(p.init_exp AS DATE) + 1,
                 INTERVAL 1 DAY)) AS cday
          FROM {products} p WHERE p.init_exp > p.init_iss AND p.init_exp <= p.init_iss + INTERVAL {MAX_VALID_DAYS} DAY),
        allowed AS (
          SELECT g.fips, g.day, c.family, c.level, c.wfo, c.phenom, c.sig, c.etn,
                 date_diff('second', g.dstart, least(c.init_exp, g.dend)) / 3600.0 AS hrs
          FROM cand c JOIN {grid} g ON g.fips = c.fips AND CAST(g.day AS DATE) = CAST(c.cday AS DATE)
          WHERE c.init_iss < g.cutoff                      -- first issued for this UGC before 18:00 local on D-1
            AND c.init_exp > g.dstart)                     -- initial validity reaches into local day D
        SELECT fips, day, {', '.join(sel)} FROM allowed GROUP BY 1, 2""").df()


def outlook_features(con, grid: str, kind: str, col: str) -> pd.DataFrame:
    """Latest Day 2 issuance with PRODISS before the cutoff and valid for D; category for the county (0 if none).
    has_{kind} = 0 when no issuance at all was available (source gap)."""
    k = kind.lower()
    return con.execute(f"""
        WITH cand AS (SELECT g.fips, g.day, max(i.prodiss) AS prodiss FROM {grid} g
             JOIN iss i ON i.kind = '{kind}' AND i.valid_day = g.day AND i.prodiss < g.cutoff GROUP BY 1, 2)
        SELECT c.fips, c.day, 1 AS has_{k}, coalesce(o.{col}, 0) AS cat_{k}
        FROM cand c LEFT JOIN oc o ON o.kind = '{kind}' AND o.prodiss = c.prodiss AND o.fips = c.fips""").df()


def build_grid(days=None) -> pd.DataFrame:
    sc = scope_table()
    if days is None:
        from c1_labels import label_days
        days = label_days()
    it = issue_times(sorted(sc.zone.unique()), days)
    return sc.merge(it, on="zone")[["fips", "zone", "day", "cutoff", "dstart", "dend"]]


def cmd_features(a):
    import duckdb
    con = duckdb.connect()
    con.execute(f"SET temp_directory='{P['v2']}/tmp/duck'; SET preserve_insertion_order=false")
    grid = build_grid()
    con.register("grid_df", grid)
    con.execute("CREATE TABLE grid AS SELECT * FROM grid_df")
    con.execute(f"CREATE TABLE pr AS SELECT * FROM '{OUTP}/nws_county_products.parquet'")
    log("grid", len(grid))
    w = warning_features(con, "pr", "grid")
    log("warning feature rows", len(w))
    con.execute(f"CREATE TABLE iss AS SELECT * FROM '{OUTP}/outlook_issuances.parquet'")
    con.execute(f"CREATE TABLE oc AS SELECT * FROM '{OUTP}/outlook_county_cats.parquet'")
    con.register("w_df", w)
    parts = {}
    for s in H["outlook_area_shares"]:
        col = f"cat_a{int(round(s * 100))}"
        for kind in ("C", "E"):
            o = outlook_features(con, "grid", kind, col)
            parts[(kind, col)] = o
    base = grid[["fips", "day"]].copy()
    base = base.merge(w, on=["fips", "day"], how="left")
    for (kind, col), o in parts.items():
        k = "spc" if kind == "C" else "ero"
        o = o.rename(columns={f"cat_{kind.lower()}": f"{k}_d2_{col}", f"has_{kind.lower()}": f"has_{k}_d2"})
        keep = ["fips", "day", f"{k}_d2_{col}"] + ([f"has_{k}_d2"] if f"has_{k}_d2" not in base else [])
        base = base.merge(o[keep], on=["fips", "day"], how="left")
    for c in base.columns:
        if c not in ("fips", "day"):
            base[c] = base[c].fillna(0)
            base[c] = base[c].astype("float32") if c.startswith("hrs_") else base[c].astype("int16")
    base = base.sort_values(["fips", "day"]).reset_index(drop=True)
    os.makedirs(P["features"], exist_ok=True)
    base.to_parquet(os.path.join(P["features"], "hazard_day.parquet"), index=False)
    log("wrote hazard_day", base.shape)


# ---------------------------------------------------------------------------------------------- stats
def cmd_stats(a):
    import duckdb
    from sklearn.metrics import average_precision_score
    os.makedirs(RES, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"""CREATE TABLE t AS SELECT c.fips, c.day, c.year, c.split, c.y_main, h.* EXCLUDE (fips, day)
        FROM '{OUTP}/county_day.parquet' c JOIN '{P['features']}/hazard_day.parquet' h ON h.fips = c.fips AND h.day = c.day
        WHERE c.in_main""")
    m = {"data": {}}
    # outlook area share: pick by validation average precision of the category as a ranker (main label)
    val = con.execute("SELECT * FROM t WHERE split = 'val'").df()
    rows = []
    for k in ("spc", "ero"):
        for s in H["outlook_area_shares"]:
            col = f"{k}_d2_cat_a{int(round(s * 100))}"
            sub = val if k == "spc" else val[val[f"has_{k}_d2"] == 1]
            rows.append({"outlook": k, "share": s, "column": col, "val_ap": average_precision_score(sub.y_main, sub[col]),
                         "val_rate_cat_ge1": float((sub[col] >= 1).mean())})
    ch = pd.DataFrame(rows)
    ch.to_csv(os.path.join(RES, "outlook_share_choice.csv"), index=False)
    choice = {k: ch[ch.outlook == k].sort_values(["val_ap", "share"], ascending=[False, True]).iloc[0].column for k in ("spc", "ero")}
    json.dump(choice, open(os.path.join(RES, "outlook_share_choice.json"), "w"), indent=1)
    log("outlook choice", choice)
    # lift table on training years
    lifts = []
    for f in FAMILIES:
        d = con.execute(f"""SELECT lvl_{f} AS level, count(*) AS county_days, sum(y_main::INT) AS positives,
            avg(y_main::INT) AS rate FROM t WHERE split = 'train' GROUP BY 1 ORDER BY 1""").df()
        d.insert(0, "family", f)
        lifts.append(d)
    for k in ("spc", "ero"):
        d = con.execute(f"""SELECT {choice[k]} AS level, count(*) AS county_days, sum(y_main::INT) AS positives,
            avg(y_main::INT) AS rate FROM t WHERE split = 'train' {"AND has_ero_d2 = 1" if k == 'ero' else ''}
            GROUP BY 1 ORDER BY 1""").df()
        d.insert(0, "family", f"{k}_day2_outlook")
        lifts.append(d)
    lift = pd.concat(lifts, ignore_index=True)
    lift.to_csv(os.path.join(RES, "warning_lift_train.csv"), index=False)
    pw = " OR ".join(f"lvl_{f} >= 1" for f in H["power_relevant"])
    r_w, r_n, share = con.execute(f"""SELECT avg(y_main::INT) FILTER (WHERE {pw}), avg(y_main::INT) FILTER (WHERE NOT ({pw})),
        sum((y_main AND ({pw}))::INT) / sum(y_main::INT) FROM t WHERE split = 'train'""").fetchone()
    nwarn = json.load(open(os.path.join(RES, "products_totals.json")))
    zst = json.load(open(os.path.join(RES, "zone_map_stats.json")))
    m["data"].update(lift_any_warning=r_w / r_n, rate_given_warning=r_w, rate_given_no_warning=r_n,
                     share_major_with_warning=share, n_hazard_families=len(FAMILIES),
                     warning_records_used=nwarn["rows_land_in_families"], warning_zone_match_rate=nwarn["zone_match_rate"],
                     zone_map_d3_jaccard=zst["d3_mean_jaccard"])
    m["meta"] = {"jobs": {"c2": os.environ.get("SLURM_JOB_ID")}}
    update_metrics(os.path.join(P["results"], "metrics.json"), m)
    log("METRICS", json.dumps(m))
    fig_lift(lift)


def fig_lift(lift: pd.DataFrame):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    fams = FAMILIES
    names = {0: "none", 1: "advisory", 2: "watch", 3: "warning"}
    colors = ["#bdbdbd", "#6baed6", "#fd8d3c", "#a50f15"]   # grey, blue, orange, dark red (ordered severity)
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    w = 0.2
    x = np.arange(len(fams))
    for lv in range(4):
        vals, ns = [], []
        for f in fams:
            r = lift[(lift.family == f) & (lift.level == lv)]
            vals.append(100 * r.rate.iloc[0] if len(r) and r.county_days.iloc[0] >= 200 else np.nan)
        ax.bar(x + (lv - 1.5) * w, vals, w, color=colors[lv], label=names[lv])
    ax.set_xticks(x)
    ax.set_xticklabels([f.replace("_", "/").replace("winter/ice", "winter") for f in fams], rotation=35, ha="right")
    ax.set_ylabel("Major-outage rate on D (%)")
    ax.set_yscale("log")
    ax.legend(frameon=False, ncol=2, fontsize=7)
    fig.tight_layout()
    os.makedirs(os.path.join(P["v2"], "figs"), exist_ok=True)
    fig.savefig(os.path.join(P["v2"], "figs", "fig_warning_lift.pdf"))
    log("wrote fig_warning_lift.pdf (bars with fewer than 200 county-days left out)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["zones", "products", "outlooks", "features", "stats"])
    a = ap.parse_args()
    globals()[f"cmd_{a.cmd}"](a)


if __name__ == "__main__":
    main()
