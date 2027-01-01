#!/usr/bin/env python3
"""S03 access tests: re-runnable checks for every include/maybe data source.

Usage:  python3 code/s03/access_tests.py results/s03
Writes: results/s03/access_tests.tsv   one row per check (HTTP status, bytes, notes)
        results/s03/size_summary.tsv    total bytes per source (sums over file lists)

Only uses curl (must be on PATH) and the Python standard library.
Run it from the workspace or from a Delta login node; it downloads at most a few MB.
"""
import csv, datetime, hashlib, os, re, subprocess, sys, urllib.parse

OUT = sys.argv[1] if len(sys.argv) > 1 else "results/s03"
os.makedirs(OUT, exist_ok=True)
NOW = lambda: datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
rows, sizes = [], []


def curl(args, timeout=90):
    r = subprocess.run(["curl", "-sS", "--max-time", str(timeout)] + args, capture_output=True)
    return r.stdout, r.stderr.decode(errors="replace").strip()


def head(sid, url, note="", follow=True):
    """HEAD request (following redirects unless follow=False); falls back to a 1-byte range GET."""
    out, err = curl(["-I"] + (["-L"] if follow else []) + [url], 40)
    txt = out.decode(errors="replace")
    codes = re.findall(r"^HTTP/\S+\s+(\d+)", txt, re.M)
    lens = re.findall(r"^content-length:\s*(\d+)", txt, re.M | re.I)
    code = codes[-1] if codes else "000"
    size = lens[-1] if lens else ""
    method = "curl -sIL"
    if code != "200" and follow:
        out, err2 = curl(["-L", "-r", "0-0", "-o", "/dev/null", "-w", "%{http_code}", url], 40)
        code, method, err = out.decode() or "000", "curl -sL -r 0-0", err or err2
    rows.append([NOW(), sid, method, url, code, size, (note + " " + err).strip()])
    return code, int(size or 0)


def s3_list(bucket, prefix, host=None):
    host = host or f"https://{bucket}.s3.amazonaws.com/"
    keys, tok = [], None
    while True:
        q = f"?list-type=2&max-keys=1000&prefix={urllib.parse.quote(prefix, safe='')}"
        if tok:
            q += f"&continuation-token={urllib.parse.quote(tok, safe='')}"
        x = curl([host + q], 90)[0].decode(errors="replace")
        keys += [(k, int(s)) for k, s in re.findall(r"<Key>([^<]+)</Key>.*?<Size>(\d+)</Size>", x, re.S)]
        m = re.search(r"<NextContinuationToken>([^<]+)", x)
        if not m:
            return keys
        tok = m.group(1)


def s3_check(sid, bucket, prefix, pattern=".", host=None, note=""):
    k = [(a, s) for a, s in s3_list(bucket, prefix, host) if re.search(pattern, a)]
    total = sum(s for _, s in k)
    rows.append([NOW(), sid, "S3 ListObjectsV2", f"s3://{bucket}/{prefix} [{pattern}]",
                 "200" if k else "EMPTY", total, f"{len(k)} objects. {note}".strip()])
    return k, total


def add_size(sid, nbytes, how):
    sizes.append([sid, nbytes, round(nbytes / 1e9, 3), how])


# ---------- D1 EAGLE-I (figshare) ----------
meta = curl(["https://api.figshare.com/v2/articles/24237376"])[0].decode()
import json
fig = json.loads(meta)
tot = sum(f["size"] for f in fig["files"])
rows.append([NOW(), "D1", "figshare API", "https://api.figshare.com/v2/articles/24237376", "200", tot,
             f"version {fig.get('version')}, modified {fig.get('modified_date')}, {len(fig['files'])} files, license {fig['license']['name']}"])
for f in fig["files"]:
    rows.append([NOW(), "D1-file", "figshare API", f["download_url"], "listed", f["size"], f"{f['name']} md5={f['computed_md5']}"])
add_size("D1", tot, "figshare API file sizes")
mcc = next(f for f in fig["files"] if f["name"] == "MCC.csv")
body = curl(["-L", mcc["download_url"]])[0]
ok = hashlib.md5(body).hexdigest() == mcc["computed_md5"]
rows.append([NOW(), "D1", "download + md5", mcc["download_url"], "200" if body else "000", len(body),
             f"MCC.csv md5 match={ok}; first line={body.splitlines()[0][:60]!r}"])
for name, fid in [("eaglei_outages_2014.csv", 42547717), ("eaglei_outages_2025.csv", 62164877)]:
    part = curl(["-L", "-r", "0-400", f"https://ndownloader.figshare.com/files/{fid}"])[0].decode(errors="replace")
    rows.append([NOW(), "D1", "range 0-400", f"https://ndownloader.figshare.com/files/{fid}", "206/200", len(part),
                 f"{name} header={part.splitlines()[0]!r} first={part.splitlines()[1]!r}"])

# ---------- D2 Storm Events ----------
SE = "https://www.ncei.noaa.gov/pub/data/swdi/stormevents/csvfiles/"
h = curl([SE])[0].decode(errors="replace")
se = re.findall(r'href="(StormEvents_(details|locations|fatalities)-ftp_v1\.0_d(\d{4})_c\d+\.csv\.gz)">.*?</td>\s*<td[^>]*>[^<]*</td>\s*<td[^>]*>(\d+)</td>', h, re.S)
se = [(n, k, int(y), int(s)) for n, k, y, s in se if int(y) >= 2014]
for n, k, y, s in se:
    rows.append([NOW(), "D2-file", "directory listing", SE + n, "listed", s, k])
add_size("D2", sum(s for *_, s in se), "NCEI directory listing, 2014-2026 details+locations+fatalities")
det24 = [n for n, k, y, s in se if k == "details" and y == 2024][0]
head("D2", SE + det24)
head("D2b", SE + "ugc_areas.csv", "UGC list with valid_from/valid_to")

# ---------- D3 / G: NWS geography ----------
for sid, u in [("D3", "https://www.weather.gov/source/gis/Shapefiles/County/bp16ap26.dbx"),
               ("D45", "https://www.weather.gov/source/gis/Shapefiles/County/c_16ap26.zip"),
               ("D45", "https://www.weather.gov/source/gis/Shapefiles/County/c_18mr25.zip"),
               ("D46", "https://www.weather.gov/source/gis/Shapefiles/WSOM/z_16ap26.zip")]:
    head(sid, u)

# ---------- D4 OE-417 ----------
head("D4", "https://www.oe.netl.doe.gov/OE417_annual_summary.aspx", "expected to fail from cloud workspace (proxy 502); retest on Delta")

# ---------- D5 EIA-861 ----------
t = 0
for y in range(2014, 2025):
    t += head("D5", f"https://www.eia.gov/electricity/data/eia861/archive/zip/f861{y}.zip")[1]
t += head("D5", "https://www.eia.gov/electricity/data/eia861/zip/f8612025.zip")[1]
add_size("D5", t, "HEAD content-length, 2014-2025 zips")

# ---------- D9 gridMET ----------
t = 0
for v in ["pr", "tmmx", "tmmn", "vs", "th", "rmax"]:
    for y in range(2014, 2027):
        t += head("D9", f"https://www.northwestknowledge.net/metdata/data/{v}_{y}.nc")[1]
add_size("D9", t, "HEAD content-length, 6 vars x 2014-2026")

# ---------- D10 nClimGrid-daily county averages ----------
t = n = 0
for y in range(2014, 2027):
    u = f"https://www.ncei.noaa.gov/data/nclimgrid-daily/access/averages/{y}/"
    x = curl([u])[0].decode(errors="replace")
    fs = re.findall(r'href="((?:prcp|tmax|tmin|tavg)-\d{6}-cty-scaled\.csv)"', x)
    n += len(fs)
    rows.append([NOW(), "D10", "directory listing", u, "200" if fs else "EMPTY", "", f"{len(fs)} county files"])
s = len(curl(["https://www.ncei.noaa.gov/data/nclimgrid-daily/access/averages/2024/prcp-202407-cty-scaled.csv"])[0])
rows.append([NOW(), "D10", "download", ".../averages/2024/prcp-202407-cty-scaled.csv", "200" if s else "000", s, "one county-month file"])
add_size("D10", n * s, f"{n} files x {s} bytes (one measured file; estimate)")

# ---------- D11 GHCN-Daily ----------
t = sum(head("D11", f"https://www.ncei.noaa.gov/pub/data/ghcn/daily/by_year/{y}.csv.gz")[1] for y in range(2014, 2027))
add_size("D11", t, "HEAD content-length 2014-2026")

# ---------- D12 GHCNh US, 2024 only (scale by 13 years for an estimate) ----------
_, t = s3_check("D12", "noaa-ghcnh-pds", "hourly/access/by-year/2024/parquet/GHCNh_US", note="US stations, 2024 parquet")
add_size("D12", t * 13, "2024 US parquet total x 13 years (estimate)")

# ---------- D14 ARCO ERA5 ----------
head("D14", "https://storage.googleapis.com/gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3/.zmetadata")
idx = int((datetime.datetime(2024, 7, 1) - datetime.datetime(1940, 1, 1)).total_seconds() // 3600)
c, s = head("D14", f"https://storage.googleapis.com/gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3/instantaneous_10m_wind_gust/{idx}.0.0", "one hourly global gust chunk")
hours = int((datetime.datetime(2026, 7, 1) - datetime.datetime(2014, 11, 1)).total_seconds() // 3600)
add_size("D14", s * hours, f"{s} bytes/hour chunk x {hours} hours, ONE variable (estimate)")

# ---------- D15 Open-Meteo ----------
head("D15", "https://archive-api.open-meteo.com/v1/archive?latitude=40.8&longitude=-77.86&start_date=2024-06-01&end_date=2024-06-02&daily=wind_gusts_10m_max")

# ---------- D17 SPC storm reports, D18 NLDN tiles, D20 IBTrACS ----------
t = sum(head("D17", f"https://www.spc.noaa.gov/wcm/data/{y}_{k}.csv")[1] for y in range(2014, 2026) for k in ["torn", "hail", "wind"])
add_size("D17", t, "HEAD 2014-2025 torn/hail/wind")
t = sum(head("D18", f"https://www.ncei.noaa.gov/pub/data/swdi/database-csv/v2/nldn-tiles-{y}.csv.gz")[1] for y in range(2014, 2026))
t += sum(head("D18", f"https://www.ncei.noaa.gov/pub/data/swdi/database-csv/v2/nldn-tiles-2026{m:02d}.csv.gz", "2026 is published as monthly files")[1] for m in range(1, 11))
add_size("D18", t, "HEAD 2014-2025 yearly + 2026 monthly files")
add_size("D20", head("D20", "https://www.ncei.noaa.gov/data/international-best-track-archive-for-climate-stewardship-ibtracs/v04r01/access/csv/ibtracs.NA.list.v04r01.csv")[1], "HEAD")

# ---------- D22 IEM warnings, D23 SPC watches, D24 outlooks ----------
t = sum(head("D22", f"https://mesonet.agron.iastate.edu/pickup/wwa/{y}_all.zip")[1] for y in range(2014, 2027))
add_size("D22", t, "HEAD 2014-2026 yearly all-events zips")
add_size("D23", head("D23", "https://www.spc.noaa.gov/wcm/data/watches_fips_2006-2025.zip")[1], "HEAD")
b = curl(["https://mesonet.agron.iastate.edu/cgi-bin/request/gis/outlooks.py?d=1&type=C&sts=2024-06-01T00:00Z&ets=2024-06-08T00:00Z"], 120)[0]
rows.append([NOW(), "D24", "GET one week day-1 convective", "https://mesonet.agron.iastate.edu/cgi-bin/request/gis/outlooks.py?d=1&type=C&sts=2024-06-01T00:00Z&ets=2024-06-08T00:00Z",
             "200" if b[:2] == b"PK" else "BAD", len(b), "zip shapefile"])
add_size("D24", len(b) * 52 * 13 * 4, "one week x 52 x 13 years x 4 products (day1-3 + ERO); rough estimate")

# ---------- D25 GEFSv12, D26 HRRR, D27 NDFD ----------
s3_check("D25", "noaa-gefs-retrospective", "GEFSv12/reforecast/2019/2019010100/c00/Days:1-10/gust", note="reforecast gust, one init")
s3_check("D25", "noaa-gefs-pds", "gefs.20210601/00/atmos/pgrb2sp25/gec00.t00z.pgrb2s.0p25.f024", note="v12 operational 0.25 deg")
for d in ["20140801", "20161001", "20190601", "20210601"]:
    k, _ = s3_check("D26", "noaa-hrrr-bdp-pds", f"hrrr.{d}/conus/hrrr.t12z.wrfsfcf", r"grib2$", note=f"12z sfc files on {d}")
s3_check("D27", "noaa-ndfd-pds", "wmo/wgust/2024/06/01/", note="NDFD gust, one day")

# ---------- exposure / context / geography ----------
for sid, u in [
    ("D31", "https://svi.cdc.gov/Documents/Data/2022/csv/states_counties/SVI_2022_US_county.csv"),
    ("D31", "https://svi.cdc.gov/Documents/Data/2020/csv/states_counties/SVI_2020_US_county.csv"),
    ("D32", "https://www2.census.gov/programs-surveys/acs/summary_file/2023/table-based-SF/data/5YRData/acsdt5y2023-b01003.dat"),
    ("D32", "https://www2.census.gov/programs-surveys/acs/summary_file/2023/table-based-SF/data/5YRData/acsdt5y2023-b25035.dat"),
    ("D32", "https://www2.census.gov/programs-surveys/acs/summary_file/2023/table-based-SF/data/5YRData/acsdt5y2023-b25034.dat"),
    ("D32", "https://www2.census.gov/programs-surveys/acs/summary_file/2023/table-based-SF/data/5YRData/acsdt5y2023-b19013.dat"),
    ("D32", "https://www2.census.gov/programs-surveys/acs/summary_file/2023/table-based-SF/documentation/Geos20235YR.txt"),
    ("D34", "https://www2.census.gov/programs-surveys/popest/datasets/2010-2019/counties/totals/co-est2019-alldata.csv"),
    ("D34", "https://www2.census.gov/programs-surveys/popest/datasets/2020-2024/counties/totals/co-est2024-alldata.csv"),
    ("D38", "https://data.fs.usda.gov/geodata/rastergateway/treecanopycover/docs/usfs_carto_CONUS_2016.zip"),
    ("D39", "https://hazards.fema.gov/nri/Content/StaticDocuments/DataDownload//NRI_Table_Counties/NRI_Table_Counties.zip"),
    ("D41", "https://ers.usda.gov/sites/default/files/_laserfiche/DataFiles/53251/Ruralurbancodes2023.csv"),
    ("D42", "https://www2.census.gov/geo/tiger/TIGER2014/COUNTY/tl_2014_us_county.zip"),
    ("D42", "https://www2.census.gov/geo/tiger/TIGER2020/COUNTY/tl_2020_us_county.zip"),
    ("D42", "https://www2.census.gov/geo/tiger/TIGER2024/COUNTY/tl_2024_us_county.zip"),
    ("D42", "https://www2.census.gov/geo/tiger/GENZ2024/shp/cb_2024_us_county_500k.zip"),
    ("D42", "https://www2.census.gov/geo/docs/maps-data/data/gazetteer/2024_Gazetteer/2024_Gaz_counties_national.zip"),
    ("D44", "https://raw.githubusercontent.com/CT-Data-Collaborative/ct-town-to-planning-region/main/ct-town-to-planning-region.csv"),
    ("D44", "https://raw.githubusercontent.com/CT-Data-Collaborative/2022-tract-crosswalk/main/2022tractcrosswalk.csv"),
    ("D48", "https://www.fema.gov/api/open/v2/DisasterDeclarationsSummaries.csv"),
    ("D37", "https://download.geofabrik.de/north-america/us-latest.osm.pbf"),
]:
    head(sid, u)
head("D32-api", "https://api.census.gov/data/2022/acs/acs5?get=NAME,B01003_001E&for=county:001&in=state:42", "302 to missing_key.html means an API key is now required", follow=False)
B = "https://s3.us-west-2.amazonaws.com/us-west-2.opendata.source.coop"
for sid, p in [("D35", "seerai/hifld/transmission-lines/"), ("D36", "seerai/hifld/electric-retail-service-territories/")]:
    k, t = s3_check(sid, "us-west-2.opendata.source.coop", p, r"\.parquet$", host=B + "/", note="HIFLD mirror (Source Cooperative)")
    add_size(sid, t, "S3 listing")

with open(os.path.join(OUT, "access_tests.tsv"), "w", newline="") as f:
    w = csv.writer(f, delimiter="\t")
    w.writerow(["checked_at_utc", "source_id", "method", "url_or_prefix", "status", "bytes", "notes"])
    w.writerows(rows)
with open(os.path.join(OUT, "size_summary.tsv"), "w", newline="") as f:
    w = csv.writer(f, delimiter="\t")
    w.writerow(["source_id", "bytes", "GB", "how"])
    w.writerows(sizes)
print(f"wrote {len(rows)} checks and {len(sizes)} size rows to {OUT}")
