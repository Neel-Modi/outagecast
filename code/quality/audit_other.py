"""S05 audit of every include source except D1. Small result tables go to OUT.
Run after audit_d1.py (it reads the EAGLE-I county set from WORK/s05_d1.duckdb, read-only).

usage: python audit_other.py --raw RAW --work WORK --out OUT
"""
import argparse
import collections
import glob
import io
import json
import os
import re
import sys
import time
import zipfile

import duckdb
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from geo import county_sets, dbf_from_zip, nws_counties, nws_zone_county, read_dbf  # noqa: E402

ap = argparse.ArgumentParser()
for k in ("--raw", "--work", "--out"):
    ap.add_argument(k, required=True)
a = ap.parse_args()
R, T0 = a.raw, time.time()
con = duckdb.connect()
VOL, KEYS, NOTES = [], [], []


def log(*m):
    print(f"[{time.time()-T0:6.0f}s]", *m, flush=True)


def vol(src, part, rows, ncols=None, **extra):
    VOL.append(dict(source=src, part=part, rows=rows, n_cols=ncols, **extra))


def note(src, check, value, detail=""):
    NOTES.append(dict(source=src, check=check, value=value, detail=str(detail)[:300]))


sets = county_sets(R)
T20, T24, T14 = sets["tiger2020"], sets["tiger2024"], sets["tiger2014"]
d1db = os.path.join(a.work, "s05_d1.duckdb")
EAG = set(r[0] for r in duckdb.connect(d1db, read_only=True).execute("SELECT DISTINCT fips FROM d1").fetchall())
nwsc = nws_counties(R)
ABBR2FIPS = {r["STATE"]: r["FIPS"][:2] for r in nwsc if r.get("FIPS")}
zc = nws_zone_county(R)
ZONES = {(r[0], r[1].zfill(3)) for r in zc if len(r) > 6}  # (state abbr, zone number)


def keys(src, part, fips_iter, ref=T20):
    s = {f for f in fips_iter if f}
    KEYS.append(dict(source=src, part=part, n_keys=len(s), in_tiger=len(s & ref),
                     share_in_tiger=round(len(s & ref) / max(len(s), 1), 4),
                     share_of_eaglei_counties=round(len(s & EAG) / max(len(EAG), 1), 4),
                     not_in_tiger_examples="|".join(sorted(s - ref)[:8])))


# ---------- geography keys
note("D45", "counties", len(nwsc))
note("D45", "TIME_ZONE values", dict(collections.Counter(r["TIME_ZONE"] for r in nwsc)))
note("D45", "FIPS not in TIGER2024", len({r["FIPS"] for r in nwsc} - T24), sorted({r["FIPS"] for r in nwsc} - T24)[:10])
note("D3", "zone-county rows", len(zc))
note("D3", "distinct zones", len(ZONES))
ct = pd.read_csv(f"{R}/D44/ct-town-to-planning-region.csv", dtype=str, encoding="utf-8-sig")
note("D44", "CT towns (expected 169)", len(ct))
for y, s in sets.items():
    note("D42", f"{y} counties", len(s), "CT 09xxx: " + ",".join(sorted(f for f in s if f.startswith("09"))))

# ---------- D2 Storm Events details
d2 = con.execute(f"""SELECT * FROM read_csv('{R}/D2/StormEvents_details-*.csv.gz', all_varchar=true,
    union_by_name=true, filename=true)""").df()
d2["year"] = d2["YEAR"].astype(int)
d2["begin"] = pd.to_datetime(d2["BEGIN_DATE_TIME"], format="%d-%b-%y %H:%M:%S", errors="coerce")
for y, g in d2.groupby("year"):
    vol("D2", y, len(g), d2.shape[1] - 3, event_id_dups=int(g["EVENT_ID"].duplicated().sum()),
        bad_begin_time=int(g["begin"].isna().sum()), cz_C=int((g.CZ_TYPE == "C").sum()),
        cz_Z=int((g.CZ_TYPE == "Z").sum()), cz_M=int((g.CZ_TYPE == "M").sum()),
        timezones="|".join(sorted(g.CZ_TIMEZONE.dropna().unique())))
    c = g[g.CZ_TYPE == "C"]
    keys("D2", f"{y} county events", c.STATE_FIPS.str.zfill(2) + c.CZ_FIPS.str.zfill(3))
    z = g[g.CZ_TYPE == "Z"]
    abbr = z.STATE_FIPS.str.zfill(2).map({v: k for k, v in ABBR2FIPS.items()})
    zk = list(zip(abbr, z.CZ_FIPS.str.zfill(3)))
    note("D2", f"{y} zone events matching D3 zones", round(sum(k in ZONES for k in zk) / max(len(zk), 1), 4), len(zk))
note("D2", "files per kind", d2["filename"].map(os.path.basename).str.extract(r"_c(\d{8})")[0].value_counts().to_dict())
log("D2 done")

# ---------- D22 IEM warnings (shapefile attribute tables)
for p in sorted(glob.glob(f"{R}/D22/*_all.zip")):
    y = int(os.path.basename(p)[:4])
    rows = dbf_from_zip(p)
    df = pd.DataFrame(rows, columns=["ISSUED", "EXPIRED", "INIT_ISS", "PHENOM", "SIG", "GTYPE", "NWS_UGC", "STATUS", "WFO"])
    iss = pd.to_datetime(df.ISSUED, format="%Y%m%d%H%M", errors="coerce")
    vol("D22", y, len(df), 25, bad_issued=int(iss.isna().sum()), outside_year=int((iss.dt.year != y).sum()),
        gtype_P=int((df.GTYPE == "P").sum()), gtype_C=int((df.GTYPE == "C").sum()),
        top_phenom="|".join(f"{k}:{v}" for k, v in df.PHENOM.value_counts().head(6).items()))
    u = df.NWS_UGC.dropna()
    cty = u[u.str[2] == "C"]
    keys("D22", f"{y} county UGCs", cty.str[:2].map(ABBR2FIPS).fillna("??") + cty.str[3:6])
    zz = u[u.str[2] == "Z"]
    note("D22", f"{y} zone UGCs matching D3", round(sum((s[:2], s[3:6]) in ZONES for s in zz) / max(len(zz), 1), 4), len(zz))
    del rows, df
    log("D22", y)

# ---------- D23 SPC watches by county
with zipfile.ZipFile(f"{R}/D23/watches_fips_2006-2025.zip") as z:
    for n in sorted(x for x in z.namelist() if x.endswith(".json") and not x.startswith("__MACOSX")):
        y = int(re.search(r"(\d{4})", n).group(1))
        if y < 2014:
            continue
        d = json.loads(z.read(n))
        vol("D23", y, len(d), None, svr=sum(v.get("SVR") or 0 for v in d.values()), tor=sum(v.get("TOR") or 0 for v in d.values()))
        keys("D23", y, d.keys())

# ---------- D24 outlooks
for p in sorted(glob.glob(f"{R}/D24/*.zip")):
    m = re.search(r"outlooks_(\w)_d(\d)_(\d{4})", p)
    try:
        df = pd.DataFrame(dbf_from_zip(p))
    except zipfile.BadZipFile:
        vol("D24", f"{m[1]} d{m[2]} {m[3]}", 0, None, note="NODATA at source")
        continue
    iss = pd.to_datetime(df.get("ISSUE"), format="%Y%m%d%H%M", errors="coerce")
    vol("D24", f"{m[1]} d{m[2]} {m[3]}", len(df), df.shape[1], bad_issue=int(iss.isna().sum()),
        issue_days=int(iss.dt.date.nunique()), categories="|".join(sorted(df.CATEGORY.unique())[:12]),
        thresholds="|".join(sorted(df.THRESHOLD.unique())[:12]))
log("D24 done")

# ---------- D9 gridMET
import netCDF4  # noqa: E402
for p in sorted(glob.glob(f"{R}/D9/*.nc")):
    with netCDF4.Dataset(p) as ds:
        v = [k for k in ds.variables if k not in ("lat", "lon", "day", "crs")][0]
        day = ds.variables["day"]
        days = netCDF4.num2date(day[[0, -1]], day.units)
        x = ds.variables[v][0]
        vol("D9", os.path.basename(p), len(day), None, var=v, units=getattr(ds.variables[v], "units", ""),
            first_day=str(days[0])[:10], last_day=str(days[1])[:10], day_units=day.units,
            missing_share_day1=round(float(getattr(x, "mask", False).mean()) if hasattr(x, "mask") else 0.0, 4))
log("D9 done")

# ---------- D10 nClimGrid county
names = {}
for r in dbf_from_zip(f"{R}/D42/tl_2020_us_county.zip"):
    names[(r["STATEFP"], r["NAME"].lower())] = r["GEOID"]
miss = 0
for p in sorted(glob.glob(f"{R}/D10/*-cty-scaled.csv")):
    df = pd.read_csv(p, header=None, dtype=str)
    vals = df.iloc[:, 6:].apply(pd.to_numeric, errors="coerce")
    vol("D10", os.path.basename(p), len(df), df.shape[1], counties=df[1].nunique(),
        missing_codes=int((vals <= -999).sum().sum()), nan_cells=int(vals.isna().sum().sum()))
    if os.path.basename(p) == "prcp-202401-cty-scaled.csv":
        st = df[2].str.split(":").str[0].map(ABBR2FIPS)
        nm = df[2].str.split(": ").str[1].str.lower().str.replace(r" (county|parish|borough|census area|city and borough|municipality)$", "", regex=True)
        geo = [names.get((s, n)) for s, n in zip(st, nm)]
        note("D10", "county name crosswalk exact-match rate (prcp 2024-01)", round(sum(g is not None for g in geo) / len(geo), 4),
             "unmatched e.g. " + "|".join(df[2][[g is None for g in geo]].head(8)))
        keys("D10", "2024-01 via name crosswalk", geo)
log("D10 done")

# ---------- D17 SPC storm reports
for p in sorted(glob.glob(f"{R}/D17/*.csv")):
    df = pd.read_csv(p, dtype=str)
    y = int(os.path.basename(p)[:4])
    headerless = df.columns[0] != "om"
    if headerless:  # 2014-2015 hail/wind files have no header row (S05 finding); use the 2016 layout
        names = "om,yr,mo,dy,date,time,tz,st,stf,stn,mag,inj,fat,loss,closs,slat,slon,elat,elon,len,wid,ns,sn,sg,f1,f2,f3,f4,mt".split(",")
        df = pd.read_csv(p, dtype=str, header=None)
        df.columns = names[:df.shape[1]]
    f1 = df.stf.str.zfill(2) + df.f1.str.zfill(3)
    vol("D17", os.path.basename(p), len(df), df.shape[1], headerless=headerless, tz=dict(df.tz.value_counts()),
        rows_other_year=int((df.yr.astype(int) != y).sum()), f1_zero=int((df.f1 == "0").sum()))
    keys("D17", os.path.basename(p), f1[df.f1 != "0"])

# ---------- D18 lightning tiles, D20 IBTrACS
for p in sorted(glob.glob(f"{R}/D18/*.csv.gz")):
    df = pd.read_csv(p, comment="#", dtype=str)
    vol("D18", os.path.basename(p), len(df), df.shape[1], columns="|".join(df.columns))
ib = pd.read_csv(f"{R}/D20/ibtracs.NA.list.v04r01.csv", skiprows=[1], dtype=str, keep_default_na=False)
ib["SEASON"] = ib.SEASON.astype(int)
r = ib[ib.SEASON >= 2014]
vol("D20", "2014+", len(r), ib.shape[1], storms=r.SID.nunique(), seasons=f"{r.SEASON.min()}-{r.SEASON.max()}",
    usa_wind_blank=int((r.USA_WIND.str.strip() == "").sum()))

# ---------- exposure and context
try:
    for p in sorted(glob.glob(f"{R}/D5/*.zip")):
        with zipfile.ZipFile(p) as z:
            n = next(x for x in z.namelist() if "service_territory" in x.lower() and x.lower().endswith(".xlsx"))
            df = pd.read_excel(io.BytesIO(z.read(n)), sheet_name=0, dtype=str)
        df.columns = [str(c).strip() for c in df.columns]
        sc = next(c for c in df.columns if c.lower() == "state")
        cc = next(c for c in df.columns if c.lower() == "county")
        nm = df[cc].str.lower().str.replace(r" (county|parish|borough|census area)$", "", regex=True)
        geo = [names.get((ABBR2FIPS.get(s), n)) for s, n in zip(df[sc], nm)]
        vol("D5", n, len(df), df.shape[1], name_match_rate=round(sum(g is not None for g in geo) / max(len(geo), 1), 4))
        keys("D5", n, geo)
except Exception as e:
    note("D5", "service territory parse", "FAILED", repr(e))
for p in sorted(glob.glob(f"{R}/D31/*.csv")):
    df = pd.read_csv(p, dtype=str, encoding="utf-8-sig")
    vol("D31", os.path.basename(p), len(df), df.shape[1], rpl_missing=int((df.RPL_THEMES.astype(float) < 0).sum()))
    keys("D31", os.path.basename(p), df.FIPS.str.zfill(5))
for p in sorted(glob.glob(f"{R}/D32/*.dat")):
    df = pd.read_csv(p, sep="|", dtype=str)
    c = df[df.GEO_ID.str.startswith("0500000US")]
    vol("D32", os.path.basename(p), len(df), df.shape[1], county_rows=len(c))
    keys("D32", os.path.basename(p), c.GEO_ID.str[-5:])
for p, ref in ((f"{R}/D34/co-est2019-alldata.csv", T14), (f"{R}/D34/co-est2024-alldata.csv", T24)):
    df = pd.read_csv(p, dtype=str, encoding="latin-1")
    c = df[df.SUMLEV == "050"]
    vol("D34", os.path.basename(p), len(df), df.shape[1], county_rows=len(c))
    keys("D34", os.path.basename(p), c.STATE + c.COUNTY, ref)
import pyarrow.parquet as pq  # noqa: E402
tl = pq.read_table(f"{R}/D35/transmission-lines.zstd.parquet").to_pandas()
vc = next((c for c in tl.columns if c.upper() == "VOLTAGE"), None)
vol("D35", "transmission lines", len(tl), tl.shape[1], columns="|".join(tl.columns[:20]),
    voltage_nonpositive=int((pd.to_numeric(tl[vc], errors="coerce") <= 0).sum()) if vc else None)
fe = pd.read_csv(f"{R}/D48/DisasterDeclarationsSummaries.csv", dtype=str)
fe["date"] = pd.to_datetime(fe.declarationDate, errors="coerce")
f = fe[(fe.date.dt.year >= 2014) & (fe.fipsCountyCode != "000")]
vol("D48", "2014+ county rows", len(f), fe.shape[1], dup_disaster_county=int(f.duplicated(["disasterNumber", "fipsStateCode", "fipsCountyCode"]).sum()),
    incident_types="|".join(f.incidentType.value_counts().head(8).index))
keys("D48", "2014+", f.fipsStateCode + f.fipsCountyCode)

pd.DataFrame(VOL).to_csv(f"{a.out}/OTHER_volume_schema.csv", index=False)
pd.DataFrame(KEYS).to_csv(f"{a.out}/OTHER_key_coverage.csv", index=False)
pd.DataFrame(NOTES).to_csv(f"{a.out}/OTHER_notes.csv", index=False)
log("other audit done", len(VOL), len(KEYS), len(NOTES))
