#!/usr/bin/env python3
"""S03 content probes: small reads that back the key-mismatch and coverage findings in docs/03_DATA_CATALOG.md.

Usage:  python3 code/s03/probe_findings.py results/s03
Writes: results/s03/probe_findings.txt
Downloads about 100 MB in total (EAGLE-I 2014 file, Storm Events 2024 details, small byte ranges).
Needs: curl, pandas.
"""
import collections, csv, gzip, hashlib, io, os, re, subprocess, sys
import pandas as pd

OUT = sys.argv[1] if len(sys.argv) > 1 else "results/s03"
os.makedirs(OUT, exist_ok=True)
log = open(os.path.join(OUT, "probe_findings.txt"), "w")
def p(*a):
    print(*a); print(*a, file=log)
def get(url, rng=None):
    a = ["curl", "-sSL", "--max-time", "300"] + (["-r", rng] if rng else []) + [url]
    return subprocess.run(a, capture_output=True).stdout

FIG = "https://ndownloader.figshare.com/files/"
# 1. EAGLE-I 2014: full download, md5, parse
b = get(FIG + "42547717")
p("P1 eaglei_outages_2014.csv bytes", len(b), "md5", hashlib.md5(b).hexdigest(), "(published c7bfcf4b7fd26292f8d8801a26e8c52f)")
d = pd.read_csv(io.BytesIO(b), dtype={"fips_code": str})
p("P1 rows", len(d), "time range", d.run_start_time.min(), "to", d.run_start_time.max(),
  "| counties", d.fips_code.nunique(), "| rows with customers_out==0:", int((d.customers_out == 0).sum()))

# 1b. header of every yearly file (schema drift check)
import json
fig = json.loads(get("https://api.figshare.com/v2/articles/24237376"))
for f in sorted(fig["files"], key=lambda f: f["name"]):
    if f["name"].startswith("eaglei_outages_"):
        h = get(f["download_url"], "0-200").decode(errors="replace").splitlines()
        p("P1b", f["name"], "header:", h[0], "| row2:", h[1] if len(h) > 1 else "")

# 2. Connecticut codes in 2022, 2023, 2024, 2025 files (2 MB slice at byte 700,000,000)
for name, fid in [("2022", 42547897), ("2023", 44574907), ("2024", 53581661), ("2025", 62164877)]:
    s = get(FIG + str(fid), "700000000-702000000").decode(errors="replace").splitlines()[1:-1]
    ct = sorted({r.split(",")[0] for r in s if r.startswith("09")})
    times = [r.split(",")[4] for r in s if r.count(",") >= 4]
    p(f"P2 {name} slice rows={len(s)} times {min(times) if times else ''}..{max(times) if times else ''} CT codes={ct}")
# the 2024 file is sorted by county, so look for the Connecticut block by stepping through offsets
for off in range(90000000, 200000001, 10000000):
    s = get(FIG + "53581661", f"{off}-{off+300}").decode(errors="replace").splitlines()
    p(f"P2b 2024 offset {off}: {s[1] if len(s) > 1 else ''}")

# 3. MCC.csv county codes vs Census changes
m = get(FIG + "42547708").decode("utf-8-sig")
lines = m.splitlines()[1:]
p("P3 MCC last line:", lines[-1])
codes = {int(r.split(",")[0]) for r in lines if r.split(",")[0].isdigit()}
p("P3 MCC rows", len(codes), "| present:", {c: (c in codes) for c in [46113, 46102, 2270, 2158, 2261, 2063, 2066, 51515, 9001, 9110]},
  "| codes stored as integers (no leading zero):", "1001" in m)

# 4. Storm Events 2024 details
se = get("https://www.ncei.noaa.gov/pub/data/swdi/stormevents/csvfiles/StormEvents_details-ftp_v1.0_d2024_c20260728.csv.gz")
rows = list(csv.DictReader(io.StringIO(gzip.decompress(se).decode("latin-1"))))
cz = collections.Counter(r["CZ_TYPE"] for r in rows)
tz = collections.Counter(r["CZ_TIMEZONE"] for r in rows)
pw = sum(bool(re.search(r"power outage|without power|lost power|customers", r["EVENT_NARRATIVE"] + r["EPISODE_NARRATIVE"], re.I)) for r in rows)
ctc = collections.Counter(r["CZ_FIPS"] for r in rows if r["CZ_TYPE"] == "C" and r["STATE_FIPS"] == "9")
p("P4 StormEvents 2024 rows", len(rows), "| CZ_TYPE", dict(cz), "| CZ_TIMEZONE", dict(tz.most_common(8)))
p("P4 narratives mentioning power/customers", pw, f"({pw/len(rows):.1%})", "| CT county-type CZ_FIPS", dict(ctc))

# 5. nClimGrid county file uses which CT codes
n = get("https://www.ncei.noaa.gov/data/nclimgrid-daily/access/averages/2024/prcp-202407-cty-scaled.csv").decode()
L = [l.split(",") for l in n.splitlines()]
p("P5 nClimGrid 2024-07 county rows", len(L), "| code 09001 is", [x[2] for x in L if x[1] == "09001"],
  "| code 01001 is", [x[2] for x in L if x[1] == "01001"], "| rows whose name starts 'CT:'", sorted(x[1] + " " + x[2] for x in L if x[2].startswith("CT:")))

# 6. EIA-861 Service_Territory has names, not FIPS
z = get("https://www.eia.gov/electricity/data/eia861/archive/zip/f8612024.zip")
import zipfile
st = pd.read_excel(zipfile.ZipFile(io.BytesIO(z)).open("Service_Territory_2024.xlsx"), sheet_name="Counties_States")
p("P6 EIA-861 2024 Service_Territory Counties_States", st.shape, "columns", list(st.columns))

# 7. GEFSv12 reforecast years and the 2020 gap
x = get("https://noaa-gefs-retrospective.s3.amazonaws.com/?list-type=2&delimiter=/&prefix=GEFSv12/reforecast/2020/").decode()
p("P7 GEFSv12 reforecast/2020 sub-prefixes:", len(re.findall(r"<Prefix>GEFSv12/reforecast/2020/\d", x)))
for day in ("20200922", "20200923"):
    x = get(f"https://noaa-gefs-pds.s3.amazonaws.com/?list-type=2&delimiter=/&prefix=gefs.{day}/00/").decode()
    p("P7 GEFS ops", day, re.findall(r"<Prefix>([^<]+)", x))
idx = get("https://noaa-gefs-pds.s3.amazonaws.com/gefs.20170101/00/gec00.t00z.pgrb2af024.idx").decode()
p("P7 GEFS v11 2017-01-01 f024 has GUST:", "GUST" in idx)

# 8. HRRR 12z forecast length by date
for day in ("20140801", "20161001", "20190601", "20210601"):
    fh = []
    for _ in range(3):
        x = get(f"https://noaa-hrrr-bdp-pds.s3.amazonaws.com/?list-type=2&max-keys=1000&prefix=hrrr.{day}/conus/hrrr.t12z.wrfsfcf").decode()
        fh = sorted({int(h) for h in re.findall(r"wrfsfcf(\d+)\.grib2<", x)})
        if fh:
            break
    p(f"P8 HRRR {day} 12z sfc forecast hours {fh[0]}..{fh[-1]} ({len(fh)} files)")
log.close()
