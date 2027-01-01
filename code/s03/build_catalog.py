#!/usr/bin/env python3
"""Builds references/DATA_CATALOG.csv for S03. The facts in each row come from results/s03/access_tests.tsv,
results/s03/probe_findings.txt, results/s03/size_summary.tsv and the sources listed in references/SOURCES.md (S03 block).
Usage: python3 code/s03/build_catalog.py references/DATA_CATALOG.csv
"""
import csv, sys

COLS = ["id", "name", "owner", "url", "citation_or_doc_url", "access", "license", "temporal_coverage",
        "temporal_resolution", "spatial_unit", "update_lag", "approx_size", "format", "join_keys",
        "known_quality_issues", "used_by_prior_work", "relevance", "integration_cost", "access_test", "decision", "reason"]
T = "2026-10-09"
AT = "results/s03/access_tests.tsv"
PF = "results/s03/probe_findings.txt"
R = []
def row(*a):
    assert len(a) == len(COLS), (a[0], len(a))
    R.append(a)

# ---------------- Category 1: outage ground truth ----------------
row("D1", "EAGLE-I recorded electricity outages 2014-2025 (+ MCC.csv, DQI.csv, coverage_history.csv)", "ORNL / DOE CESER (figshare, Brelsford et al.)",
    "https://doi.org/10.6084/m9.figshare.24237376", "L1 https://doi.org/10.1038/s41597-024-03095-5", "open", "CC BY 4.0 (figshare API)",
    "2014-11-01 to 2025-12-31", "15 min snapshots (UTC)", "county (5-char FIPS string)", "yearly file; 2025 file added 2026-02-25 (figshare v4)",
    "11.64 GB (17 files; md5 published)", "CSV", "fips_code + run_start_time (UTC); MCC County_FIPS is integer without leading zero",
    "Schema drift: 2023 value column is named 'sum'; 2024 adds total_customers and is sorted by county not time; 2020 has empty customers_out cells; 2014 has no zero rows while 2024 has zeros (P1, P1b, P2b in " + PF + "). Connecticut uses old county FIPS through at least 2025-02-04 and planning-region FIPS (09110-09190) by 2025-07-04 (P2). MCC has 02261 (pre-2019 Valdez-Cordova) but 46102/02158 (post-2015 codes) (P3). Missing = zero or gap, no cause or duration, coverage 86% (2018) to 92% (2022) of customers, DQI only 2018-2022 (L1).",
    "L1, L5, L6", "F1-F7 (label for all)", "med",
    f"figshare API 200, 17 files listed; MCC.csv downloaded md5 match; eaglei_outages_2014.csv downloaded 78,056,250 B md5 c7bfcf4b... matches; byte-range reads of 2022-2025 files 206 ({AT}, {PF}, {T})",
    "include", "Only open county-level outage time series covering 2014 onward. Label source for every formulation.")
row("D4", "DOE-417 Electric Emergency Incident and Disturbance reports (annual summaries)", "DOE Office of Cybersecurity, Energy Security and Emergency Response",
    "https://www.oe.netl.doe.gov/OE417_annual_summary.aspx", "https://www.oe.netl.doe.gov/oe417.aspx", "open (web page)", "UNVERIFIED (US federal)",
    "2000 onward (page text)", "event", "event with affected area text (state / utility / region)", "UNVERIFIED",
    "small (PDF and Excel per year; size UNVERIFIED)", "PDF, XLS", "date + state; area field is free text (UNVERIFIED)",
    "Only events above reporting thresholds; field list not on the landing page (WebFetch, 2026-10-09).",
    "E3 (Climate Central used DOE OE-417 counts)", "validation of large events for F1/F2, context", "med",
    f"curl -sIL from cloud workspace: proxy 502 CONNECT refused ({AT}). WebFetch of the page worked but listed no file URLs. Retest from Delta in S04.",
    "maybe", "Useful to sanity-check that big EAGLE-I spikes match reported disturbances. Not a label (too coarse, threshold-based). Access not yet proven from a script.")
row("D5", "EIA Form 861 annual files (Reliability, Service_Territory, Utility_Data, Distribution_Systems)", "U.S. Energy Information Administration",
    "https://www.eia.gov/electricity/data/eia861/", "https://www.eia.gov/electricity/data/eia861/", "open", "UNVERIFIED (US federal)",
    "Reliability 2013 onward, Service territory 2001 onward (EIA page); final 2025 released 2026-10-07", "annual", "utility; service territory lists utility x state x county NAME",
    "about 10 months after year end (2025 final on 2026-10-07)", "57 MB (12 zips, 2014-2025)", "ZIP of XLSX",
    "utility number; county NAME + state abbreviation (no FIPS, needs name match) (P6)",
    "Service_Territory has county names, not FIPS (P6). Reliability (SAIDI/SAIFI) is utility-level; IEEE vs other standards mixed.",
    "", "exposure features for F1/F2 (utility type mix, coop share), F6 context", "med",
    f"HEAD 200 for all 12 zips; 2024 zip downloaded, 20 xlsx listed, Service_Territory sheet parsed 11,776 rows ({AT}, {PF}, {T})",
    "include", "Only open source that says which utilities (IOU, coop, muni) serve each county. Small.")
row("D6", "PowerOutage.us historical outage data", "PowerOutage.us (Bluefire Studios)", "https://poweroutage.us/products", "E4 https://doi.org/10.1038/s41467-023-38084-6",
    "paid (quote)", "commercial", "2017 onward (products page)", "10 min (products page)", "city / county (UNVERIFIED)", "n/a", "n/a", "n/a", "FIPS (UNVERIFIED)",
    "Pricing by quote only; no free academic access stated (WebFetch 2026-10-09).", "E4", "alternative label", "high", "not tested (paid)", "exclude",
    "Needs purchase and Neel's approval. EAGLE-I covers the same need for free.")
row("D7", "ODIN (Outage Data Initiative Nationwide)", "ORNL / DOE", "https://odin.ornl.gov/", "https://odin.ornl.gov/downloadables/ODIN_Webinar_Feb_2026.pdf",
    "request (email approval)", "UNVERIFIED", "near real time; no historical archive mentioned", "5-15 min", "utility outage areas, goal block group", "real time",
    "n/a", "API (CIM / MultiSpeak)", "UNVERIFIED", "About 155 utilities in 47 states, 47 million customers (Feb 2026 deck). No archive mentioned.",
    "", "none for 2014-2025 training", "high", "not tested (subscription by email, no account created)", "exclude",
    "No history to train on and needs an approved subscription.")
row("D8", "State public utility commission outage / reliability reports", "50 state PUCs", "various", "e.g. CPUC reports found in search", "open but scattered",
    "varies", "varies", "annual or per event", "utility", "varies", "n/a", "PDF mostly", "utility name", "No common format; mostly PDFs.", "", "context only", "high",
    "not tested", "exclude", "Fifty formats for little gain over D1 and D5.")

row("D51", "EAGLE-I Power Outage Data releases on ORNL NCCS / OSTI (e.g. '2024' record, OSTI 2500278)", "ORNL OLCF for DOE Office of Electricity",
    "https://www.osti.gov/biblio/2500278", "metadata DOI https://doi.org/10.13139/ORNLNCCS/1975203 (resolves to https://doi.ccs.ornl.gov/ui/doi/436)", "open (portal)", "UNVERIFIED",
    "per-year records (2024 seen; 2025 record OSTI 3012826 blocked by robots)", "15 min", "county FIPS", "yearly (UNVERIFIED)", "UNVERIFIED", "UNVERIFIED",
    "FIPS + timestamp; fields include total customers per county (OSTI page)", "Same fields as the figshare 2024 file (incl. total customers). Whether it differs from figshare D1 is UNVERIFIED.",
    "", "cross-check of D1; possible source for 2026 data later", "low",
    f"OSTI page read with WebFetch; DOI resolves via 302 to doi.ccs.ornl.gov ({T}, session). Files not downloaded.", "maybe",
    "Probably the upstream copy of D1. Only needed if figshare lags or a file fails its md5.")
row("D52", "INFORMS DMDA 2025 data challenge (Michigan county-hour outages + weather)", "INFORMS DMDA workshop", "https://sites.google.com/view/dmdaworkshop2025/data-challenge",
    "LR09 https://arxiv.org/abs/2511.01017", "registration (closed)", "not stated", "2023-04-01 to 2023-06-30 training", "hourly", "83 Michigan counties", "n/a", "UNVERIFIED",
    "NetCDF", "FIPS 26001-26165", "Outage counts from PowerOutage.us, not EAGLE-I; 109 weather variables (page).", "LR09 (S02)", "benchmark comparison only", "high",
    f"page read with WebFetch; data only by emailed link after registration, now closed ({T})", "exclude", "Closed, three months of one state, different outage source.")
row("D53", "IISE Energy Analytics Challenge 2026 dataset", "IISE Energy Systems Division", "https://www.iise.org/Details.aspx?id=54646", "", "registration (competition)", "not stated",
    "UNVERIFIED", "'high-resolution' (page)", "UNVERIFIED", "n/a", "UNVERIFIED", "UNVERIFIED", "UNVERIFIED", "Outage data from PowerOutage.us (page). Needs IISE ESD member on the team.", "",
    "benchmark comparison only", "high", f"page read with WebFetch ({T}); no data access", "exclude", "Competition-only access, PowerOutage.us data.")

# ---------------- Category 2: observed weather and hazards ----------------
row("D2", "NOAA NCEI Storm Events Database (details, locations, fatalities) + ugc_areas.csv", "NOAA NCEI", "https://www.ncei.noaa.gov/pub/data/swdi/stormevents/csvfiles/",
    "https://www.ncei.noaa.gov/stormevents/ ; Storm-Data-Bulk-csv-Format.pdf in the same folder", "open", "UNVERIFIED (US federal)",
    "1950 onward; 2014-2026 used (2026 file c20260918)", "event (begin/end time)", "county (CZ_TYPE=C) or NWS forecast zone (CZ_TYPE=Z)",
    "monthly-ish re-releases; files carry a creation date", "156 MB for 2014-2026", "CSV.gz", "STATE_FIPS + CZ_FIPS (C) or state + zone (Z) -> D3; CZ_TIMEZONE",
    "43% of 2024 rows are zone-based (30,083 of 69,801) so they need D3. Times are local standard time with a CZ_TIMEZONE tag (8 zone codes in 2024). Records are compiled after the event, so they are leakage for day-ahead features. Still uses old CT county codes in 2024 (P4). 7.0% of 2024 narratives mention power or customers (P4).",
    "L5 (NWS data), L6", "F4 trigger; oracle features and weather-day labels for F1/F2; error analysis", "med",
    f"listing 200; 2024 details downloaded (12,693,243 B) and parsed 69,801 rows ({AT}, {PF}, {T})", "include",
    "Standard hazard record used by prior work. Needed to tag weather-driven outage days and for error analysis.")
row("D9", "gridMET daily surface meteorology (pr, tmmx, tmmn, vs, th, rmax)", "Climatology Lab (Abatzoglou), U. Idaho / Northwest Knowledge Network",
    "https://www.northwestknowledge.net/metdata/data/", "https://www.climatologylab.org/gridmet.html (UNVERIFIED, not opened)", "open", "UNVERIFIED",
    "1979 onward; 2014-2026 tested (2026 file present)", "daily", "4 km grid, CONUS", "a few days (UNVERIFIED)", "7.87 GB (6 vars x 13 yrs)", "NetCDF",
    "lat/lon grid -> county zonal mean with D42 polygons", "Daily mean wind speed only (vs), no gust. Day boundary definition UNVERIFIED (check metadata in S05).", "",
    "oracle-weather variant of F1/F2, climatology features", "med", f"HEAD 200 with content-length for all 78 files ({AT}, {T})", "include",
    "Small, complete, gridded, covers the whole period. Gives the 'observed weather' upper-bound experiment.")
row("D10", "nClimGrid-Daily county area averages (prcp, tmax, tmin, tavg)", "NOAA NCEI", "https://www.ncei.noaa.gov/data/nclimgrid-daily/access/averages/",
    "https://www.ncei.noaa.gov/products/land-based-station/nclimgrid-daily", "open", "UNVERIFIED (US federal)", "1951 onward; 2014-2026-08 listed", "daily",
    "county (CONUS, 3,107 rows)", "2-3 days preliminary (product page)", "about 0.66 GB (608 county files, estimate)", "CSV (one row per county-month, 31 day columns)",
    "NCEI state code + county code + 'ST: Name' text. NOT FIPS: code 09001 is GA Appling County, CT counties are 06001-06015 (P5)",
    "County codes use NCEI's alphabetical state numbering, so a name-based crosswalk to FIPS is needed (P5). CONUS only. No wind.", "",
    "oracle and climatology features (precip, temperature) for F1/F2", "low", f"listing 200 for 2014-2026; one county-month file downloaded 1,093,490 B ({AT}, {PF}, {T})",
    "include", "Already aggregated to counties, so it is a cheap cross-check of the gridMET zonal means.")
row("D11", "GHCN-Daily by_year", "NOAA NCEI", "https://www.ncei.noaa.gov/pub/data/ghcn/daily/by_year/", "https://www.ncei.noaa.gov/products/land-based-station/global-historical-climatology-network-daily (UNVERIFIED, not opened)",
    "open", "UNVERIFIED (US federal)", "2014-2026 files present", "daily", "station (lat/lon)", "daily (UNVERIFIED)", "2.20 GB (13 files)", "CSV.gz",
    "station id -> lat/lon (ghcnd-stations.txt) -> county", "Station gaps; peak gust elements only at some stations (UNVERIFIED).", "",
    "validation of gridded weather", "med", f"HEAD 200 for 13 files ({AT}, {T})", "maybe", "Only needed if S05 finds gridMET wrong somewhere. Small enough to add later.")
row("D12", "GHCNh hourly station data (US stations)", "NOAA NCEI (AWS Open Data noaa-ghcnh-pds)", "s3://noaa-ghcnh-pds/hourly/access/by-year/",
    "https://www.ncei.noaa.gov/products/global-historical-climatology-network-hourly", "open", "UNVERIFIED (US federal)", "by-year folders to 2026", "hourly (sub-hourly obs)",
    "station", "UNVERIFIED", "about 41 GB for 13 years (2024 = 4,525 US files, 3.15 GB, x13 estimate)", "Parquet or PSV, one file per station-year",
    "station id -> lat/lon -> county", "Over 10 GB. Station coverage uneven in rural counties.", "", "oracle hourly gusts for F1/F5", "med",
    f"S3 listing 200, 4,525 US parquet objects for 2024 ({AT}, {T})", "maybe", "Real measured gusts, but large and only needed for the oracle variant or F5.")
row("D13", "ISD / Global Hourly (legacy)", "NOAA NCEI (now s3://noaa-global-hourly-pds)", "https://www.ncei.noaa.gov/data/global-hourly/access/",
    "same", "open", "UNVERIFIED", "to 2025 (2026 folder empty)", "hourly", "station", "n/a", "about 16.5 GB per year for US WMO blocks 72 and 74 (2024)", "CSV per station-year",
    "station id", "NCEI path now 301-redirects to AWS; 2026 prefix empty.", "", "same as D12", "med", f"301 -> AWS; S3 listing 2024/72* 1,925 files 15.47 GB ({T}, session listing)",
    "exclude", "GHCNh (D12) carries the same stations in a newer format and is still updated.")
row("D14", "ERA5 hourly reanalysis, ARCO Zarr copy (instantaneous_10m_wind_gust and others)", "ECMWF / Copernicus; Zarr copy by Google Research",
    "https://storage.googleapis.com/gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3", "zarr .zattrs (valid_time_stop 2026-06-30, ERA5T to 2026-10-02)",
    "open (anonymous HTTPS)", "Copernicus licence (UNVERIFIED in this session)", "1940 to 2026-06-30 final, ERA5T to 2026-10-02", "hourly", "0.25 deg global grid",
    "about 3 months final, days for ERA5T", "about 327 GB per variable for 2014-11 to 2026-06 (3.2 MB per hourly chunk)", "Zarr (one global hour per chunk)",
    "grid -> county weights", "Huge per variable because chunks are global. Must be streamed and reduced to county-day on Delta, never stored raw.",
    "", "oracle gust feature; possible training proxy for forecast gust", "high",
    f".zmetadata 200; one gust chunk 200, 3,200,956 B ({AT}, {T})", "maybe", "Best open gridded gust history, but only workable as a streamed Slurm job.")
row("D15", "Open-Meteo historical weather API", "Open-Meteo", "https://archive-api.open-meteo.com/v1/archive", "https://open-meteo.com/en/terms",
    "open API (free non-commercial)", "CC BY 4.0 (terms page)", "1940 onward (UNVERIFIED)", "hourly / daily", "point (lat/lon)", "days (UNVERIFIED)", "small (JSON per point)", "JSON",
    "county centroid lat/lon", "Limits 10,000 calls/day, 5,000/hour, 600/min, 300,000/month (terms page). Point values, not county means. Underlying model mix UNVERIFIED.",
    "L6", "quick oracle gust per county centroid", "low", f"GET 200 with daily wind_gusts_10m_max for one point ({AT}, {T})", "maybe",
    "Fast way to get a gust series per county if ERA5 streaming is too slow. Rate limits allow about 3,100 county calls per day.")
row("D16", "RTMA / URMA analyses", "NOAA NCEP (AWS noaa-rtma-pds, noaa-urma-pds)", "s3://noaa-rtma-pds/ ; s3://noaa-urma-pds/", "AWS Open Data registry (UNVERIFIED)",
    "open", "UNVERIFIED", "rtma2p5 from 2014-01-01, urma2p5 from 2014-01-28 (bucket listing)", "hourly", "2.5 km CONUS", "real time", "large (not sized)", "GRIB2",
    "grid", "Version changes over time (UNVERIFIED).", "", "oracle gust alternative", "high", f"S3 prefix listing 200 ({T}, session listing)", "exclude",
    "Same role as D14 with more files and more version changes. Kept as a fallback.")
row("D17", "SPC severe weather reports (tornado, hail, wind) yearly CSV + watches by county", "NOAA Storm Prediction Center", "https://www.spc.noaa.gov/wcm/",
    "https://www.spc.noaa.gov/wcm/ (format notes on page)", "open", "UNVERIFIED (US federal)", "1950/1955 onward; yearly files 2014-2025", "report (time, lat/lon)",
    "point + state", "yearly (2025 file present)", "44 MB (36 files)", "CSV", "lat/lon -> county; times in CST (tz=3 column)",
    "Wind reports mostly inferred from tree damage, so they cluster where trees and people are (SPC page). Hail threshold changed in 2010.", "",
    "oracle features and error analysis for F1/F2", "low", f"HEAD 200 for 36 files; 2024_wind.csv read ({AT}, {T})", "include",
    "Small, point-located damage reports. Tree damage is close to what breaks lines.")
row("D18", "NLDN lightning daily tile counts (0.1 deg) from NCEI SWDI", "NOAA NCEI (Vaisala NLDN counts)", "https://www.ncei.noaa.gov/pub/data/swdi/database-csv/v2/",
    "file header comment", "open", "UNVERIFIED", "2014-2025 yearly files, 2026 monthly files to 2026-10", "daily (UTC day)", "0.1 deg tile", "monthly in 2026",
    "160 MB", "CSV.gz", "tile center lat/lon -> county", "Counts only, UTC day. Vendor data, licence terms UNVERIFIED.", "", "oracle features for F1/F2", "low",
    f"HEAD 200 for 12 yearly + 10 monthly files; header read ({AT}, {T})", "include", "Cheap lightning signal for the whole period.")
row("D19", "GOES GLM lightning (L2 LCFA)", "NOAA (AWS noaa-goes16)", "s3://noaa-goes16/GLM-L2-LCFA/", "", "open", "UNVERIFIED", "2018 onward", "20 s files", "point events",
    "real time", "about 1.42 GB per day (2024 day 170)", "NetCDF", "lat/lon", "Starts 2018, very large.", "", "same as D18", "high", f"S3 listing 200 ({T}, session listing)", "exclude",
    "D18 gives daily lightning for 2014 onward at 1/10,000 of the size.")
row("D20", "IBTrACS North Atlantic + East Pacific best tracks (NA list)", "NOAA NCEI", "https://www.ncei.noaa.gov/data/international-best-track-archive-for-climate-stewardship-ibtracs/v04r01/access/csv/ibtracs.NA.list.v04r01.csv",
    "https://www.ncei.noaa.gov/products/international-best-track-archive (UNVERIFIED, not opened)", "open", "UNVERIFIED", "full record (2025 coverage UNVERIFIED)", "6-hourly (some 3-hourly)",
    "storm track point", "UNVERIFIED", "58 MB", "CSV", "time + lat/lon -> distance to county centroid", "Recent seasons may be provisional (UNVERIFIED).", "",
    "hurricane distance features, error analysis", "low", f"HEAD 200 ({AT}, {T})", "include", "Hurricanes drive the largest outages (E1).")
row("D21", "HURDAT2 Atlantic best track", "NOAA NHC", "https://www.nhc.noaa.gov/data/hurdat/hurdat2-1851-2024-040425.txt", "https://www.nhc.noaa.gov/data/hurdat/", "open",
    "UNVERIFIED", "1851-2024", "6-hourly", "track point", "annual", "7 MB", "TXT", "time + lat/lon", "Ends 2024 in the current file.", "", "same as D20", "low",
    f"HEAD 200 ({T}, session check)", "exclude", "IBTrACS NA already merges NHC best track data and is more recent.")

# ---------------- Category 3: weather known before the outage ----------------
row("D22", "IEM archive of NWS watches, warnings and advisories (VTEC), yearly zips", "Iowa Environmental Mesonet (Iowa State)", "https://mesonet.agron.iastate.edu/pickup/wwa/{YEAR}_all.zip",
    "https://mesonet.agron.iastate.edu/request/gis/watchwarn.phtml", "open", "UNVERIFIED", "county-based 1986 onward, all VTEC products 2005-11-12 onward (page)", "event (issue / expire, UTC)",
    "UGC (county Cxxx or zone Zxxx), plus polygons", "regenerated daily for the current year", "3.88 GB (13 yearly zips)", "ZIP shapefile; CSV via watchwarn.py",
    "ugc (e.g. PAZ011) -> D3 for zones or FIPS for C codes; utc_prodissue = when it was known",
    "Only the initial polygon of storm-based warnings is kept; CAN polygons removed 2024-04-10; early VTEC fields may be blank (page). UTC.", "L5 (NWS data)",
    "core day-ahead features for F1/F2/F4/F7", "med", f"HEAD 200 for 13 zips; zip central directory read; custom CSV request (PA, 2 days) returned 27 fields incl. ugc and utc_prodissue ({AT}, {T})",
    "include", "The one pre-event source with a timestamp of issue, full 2014-2026 coverage and county/zone keys.")
row("D23", "SPC watches by county FIPS 2006-2025", "NOAA SPC", "https://www.spc.noaa.gov/wcm/data/watches_fips_2006-2025.zip", "https://www.spc.noaa.gov/wcm/",
    "open", "UNVERIFIED (US federal)", "2006-2025", "watch", "county FIPS", "yearly", "1.5 MB", "ZIP of yearly JSON", "FIPS",
    "2026 not yet in file. Overlaps with D22 (watches are VTEC too).", "", "day-ahead features F1/F2", "low", f"HEAD 200 ({AT}); zip downloaded in session, 21 files listed ({T})",
    "include", "Tiny and already keyed by FIPS. Cross-check for D22.")
row("D24", "SPC convective outlooks (day 1-3) and WPC excessive rainfall outlooks via IEM", "NOAA SPC / WPC, archived by IEM", "https://mesonet.agron.iastate.edu/cgi-bin/request/gis/outlooks.py",
    "https://mesonet.agron.iastate.edu/request/gis/outlooks.phtml", "open", "UNVERIFIED", "convective 1987 onward, ERO 2015-11 onward (page)", "per issuance (ISSUE, EXPIRE, CYCLE)",
    "polygon (risk category)", "near real time", "about 0.15 GB (rough estimate from one week)", "ZIP shapefile", "polygon -> county overlay; ISSUE time",
    "About 99.9% complete in a 2021 check; pre-2019 month-crossing D3 date bug fixed Aug 2025; empty days omitted (page). Max 10 type-years per request.",
    "", "day-ahead features F1/F2/F7", "med", f"GET one week of day-1 outlooks 200, 54,526 B zip ({AT}, {T})", "include",
    "Day-1 to day-3 risk areas are the forecaster's own day-ahead severe weather call.")
row("D25", "GEFSv12 reforecast (2000-2019) + GEFSv12 operational (2020-09-23 onward)", "NOAA NCEP / PSL (AWS noaa-gefs-retrospective, noaa-gefs-pds)",
    "s3://noaa-gefs-retrospective/GEFSv12/reforecast/ ; s3://noaa-gefs-pds/", "Description_of_reforecast_data.pdf in the bucket (UNVERIFIED, not opened)", "open", "UNVERIFIED",
    "2000-01-01 to 2019-12-31 and 2020-09-23 onward. GAP 2020-01-01 to 2020-09-22 (only GEFS v11: 1 deg, no GUST) (P7)", "3-hourly leads, daily 00z init (reforecast)",
    "0.25 deg global", "real time (operational)", "about 30-60 GB for gust/precip/temp leads 24-48 h, control member, byte-range (estimate from .idx: 0.5 MB per gust field)",
    "GRIB2 + .idx (byte-range)", "grid -> county weights; init time + lead",
    "Reforecast and operational files differ in layout and resolution. 2020 gap needs a decision (drop, or use v11 without gust).", "",
    "forecast-time NWP features for F1/F2 (removes the oracle problem)", "high", f"S3 listing 200 for reforecast gust file (42.7 MB) and ops f024 (14.4 MB); .idx read ({AT}, {PF}, {T})",
    "maybe", "Recommended NWP source for later weeks: one model family over the whole period. Too heavy for Week 6.")
row("D26", "HRRR archive (AWS)", "NOAA NCEP / ESRL (AWS noaa-hrrr-bdp-pds)", "s3://noaa-hrrr-bdp-pds/", "https://home.chpc.utah.edu/~u0553130/Brian_Blaylock/hrrr_FAQ.html",
    "open", "UNVERIFIED", "2014-07-30 onward", "hourly; 12z run to f15 (2014), f18 (2016), f36 (2019), f48 (2021) (P8)", "3 km CONUS", "real time",
    "full 12z sfc files are 1.5-8.0 GB per day; byte-range subset about 90-250 GB for 2018-07-12 onward (estimate)", "GRIB2 + .idx", "grid -> county weights",
    "A full next local day from the 12z run is only covered from HRRRv3 (2018-07-12). Version changes v1-v4.", "", "day-ahead NWP features 2018 onward; F5 nowcast", "high",
    f"S3 listings 200 for 4 dates; .idx read for GUST, WIND max, APCP, FRZR ({AT}, {PF}, {T})", "maybe", "Sharper than GEFS but only covers day-ahead from mid-2018. Sensitivity check, not the main source.")
row("D27", "NDFD official NWS gridded forecasts (AWS, WMO-header GRIB2: wgust, qpf, iceaccum, ptstmwinds and more)", "NOAA NWS (AWS noaa-ndfd-pds)", "s3://noaa-ndfd-pds/wmo/",
    "AWS Open Data registry (UNVERIFIED)", "open", "UNVERIFIED", "2020-04 onward on AWS (wgust folder)", "hourly issuances", "2.5 km (UNVERIFIED)", "real time",
    "3.27 GB per day for all regions and issuances (wgust); one CONUS issuance per day is far smaller (UNVERIFIED)", "GRIB2", "grid -> county",
    "Starts 2020-04, so it misses 2014-2019.", "", "day-ahead official forecast features 2020 onward", "high", f"S3 listing 200, 228 wgust objects on 2024-06-01 ({AT}, {T})",
    "maybe", "Has ice accumulation and gust forecasts the public actually saw. Coverage too short to be the main source.")
row("D28", "GEFS v11 operational (2017-01 to 2020-09-22)", "NOAA NCEP (AWS noaa-gefs-pds)", "s3://noaa-gefs-pds/", "", "open", "UNVERIFIED", "2017-01-01 to 2020-09-22", "6-hourly",
    "1 deg", "n/a", "not sized", "GRIB2", "grid", "No GUST field in f024 (P7). Different model version.", "", "only to fill the 2020 gap", "high", f"S3 listing + .idx read 200 ({PF}, {T})",
    "exclude", "No gust and coarse. Mixing versions would put a model change inside the training data.")
row("D29", "GFS archive on AWS", "NOAA NCEP (AWS noaa-gfs-bdp-pds)", "s3://noaa-gfs-bdp-pds/", "", "open", "UNVERIFIED", "2021-01-01 onward on AWS (listing)", "hourly-3 hourly", "0.25 deg",
    "real time", "not sized", "GRIB2", "grid", "Starts 2021 on AWS.", "", "NWP alternative", "high", f"S3 listing 200 ({T}, session listing)", "exclude", "Shorter than GEFSv12 and no reforecast.")

# ---------------- Category 4: exposure and vulnerability ----------------
row("D31", "CDC/ATSDR Social Vulnerability Index, county (2020, 2022)", "CDC / ATSDR", "https://svi.cdc.gov/Documents/Data/2022/csv/states_counties/SVI_2022_US_county.csv",
    "https://www.atsdr.cdc.gov/place-health/php/svi/ (UNVERIFIED, not opened)", "open", "UNVERIFIED (US federal)", "2020 and 2022 editions tested (2018 URL pattern 404)", "edition (2-year)",
    "county FIPS", "n/a", "4.6 MB", "CSV", "FIPS (STCNTY)", "2022 edition uses CT planning regions (UNVERIFIED, check in S05).", "E4",
    "exposure features, equity analysis", "low", f"HEAD 200 for 2020 and 2022; header read ({AT}, {T})", "include", "Standard vulnerability index, used by E4.")
row("D32", "ACS 5-year Summary File tables B01003 (population), B25035 (median year built), B25034 (year built), B19013 (income) + Geos file", "U.S. Census Bureau",
    "https://www2.census.gov/programs-surveys/acs/summary_file/2023/table-based-SF/data/5YRData/", "https://www2.census.gov/programs-surveys/acs/summary_file/2023/table-based-SF/documentation/",
    "open (no key for summary files)", "UNVERIFIED (US federal)", "2019-2023 5-year (other vintages same layout, UNVERIFIED)", "5-year estimate", "all summary levels (county rows by GEO_ID)",
    "n/a", "189 MB for 4 tables + geos", "pipe-delimited .dat", "GEO_ID (0500000USssccc) -> FIPS",
    "The Census API now redirects to missing_key.html without a key (302), so the API path needs Neel to request a key (D32-api row in " + AT + ").", "L6 (ACS, housing age, income)",
    "exposure features (housing age is a line-damage proxy)", "low", f"HEAD 200 for 5 files; b25035 header read ({AT}, {T})", "include",
    "Same variables as L6 without needing an API key.")
row("D34", "Census population estimates, county totals (2010-2019 and 2020-2024 vintages)", "U.S. Census Bureau", "https://www2.census.gov/programs-surveys/popest/datasets/",
    "same", "open", "UNVERIFIED (US federal)", "2010-2024", "annual", "county FIPS", "annual", "5.4 MB", "CSV", "STATE + COUNTY", "Vintage boundaries differ (CT, AK).", "",
    "denominators, exposure", "low", f"HEAD 200 for both files ({AT}, {T})", "include", "Year-by-year population for normalizing outages.")
row("D35", "HIFLD Transmission Lines (mirror after HIFLD Open shutdown)", "DHS HIFLD, mirrored by SeerAI on Source Cooperative", "s3://us-west-2.opendata.source.coop/seerai/hifld/transmission-lines/",
    "https://source.coop/seerai/hifld", "open", "CC BY 4.0 (mirror page)", "single snapshot (date UNVERIFIED; HIFLD Open removed 2025-08-25 per mirror page)", "static", "line geometry",
    "none (frozen)", "44 MB", "Parquet (zstd)", "geometry -> county overlay (line km per county, voltage)", "Snapshot date unknown. Mirror, not the original publisher.", "",
    "static exposure for F1/F2/F6", "low", f"S3 listing 200; parquet footer range read 206 ({AT}, {T})", "include", "Only open national transmission line layer still reachable.")
row("D36", "HIFLD Electric Retail Service Territories (mirror)", "DHS HIFLD, mirrored by SeerAI", "s3://us-west-2.opendata.source.coop/seerai/hifld/electric-retail-service-territories/",
    "https://source.coop/seerai/hifld", "open", "CC BY 4.0 (mirror page)", "snapshot (UNVERIFIED)", "static", "polygon", "none", "58 MB", "Parquet", "geometry -> county overlay",
    "Overlaps D5 Service_Territory.", "", "utility mix per county", "low", f"S3 listing 200 ({AT}, {T})", "maybe", "Use only if D5 name matching fails.")
row("D37", "OpenStreetMap power infrastructure (Geofabrik US extract)", "OpenStreetMap contributors / Geofabrik", "https://download.geofabrik.de/north-america/us-latest.osm.pbf",
    "https://download.geofabrik.de/north-america.html", "open", "ODbL (UNVERIFIED in this session)", "current snapshot", "static", "points / lines", "daily extracts", "size UNVERIFIED (HEAD returned no length)",
    "PBF", "geometry -> county", "Volunteer mapping, uneven completeness.", "L6 (poles, towers, substations, lines)", "static exposure", "high",
    f"HEAD returned 200 then connection reset ({AT}, {T})", "maybe", "Used by L6. Substations are not in the HIFLD mirror. Large file; extract on Delta only if S06 wants it.")
row("D38", "Annual NLCD land cover and USFS Tree Canopy Cover (CONUS)", "USGS EROS / USDA Forest Service", "https://www.mrlc.gov/data ; https://data.fs.usda.gov/geodata/rastergateway/treecanopycover/",
    "https://www.sciencebase.gov/catalog/item/655ceb8ad34ee4b6e05cc51a", "open", "UNVERIFIED (US federal)", "NLCD 1985 onward (ver 1.2, June 2026); TCC 2008-2023 (page)", "annual", "30 m raster",
    "n/a", "several GB per year (UNVERIFIED)", "GeoTIFF", "raster -> county zonal stats", "Bulk links are behind JavaScript; AWS copy is requester-pays (USGS page).", "",
    "static exposure (tree cover near lines)", "high", f"guessed TCC zip 404; MRLC and ScienceBase pages 200 but no direct file URL found ({AT}, {T})", "maybe",
    "Tree canopy is a strong outage driver in theory, but no scriptable download found yet. S04 should try the MRLC viewer or AWS.")
row("D39", "FEMA National Risk Index, county table", "FEMA", "https://hazards.fema.gov/nri/data-resources", "same", "open (was)", "UNVERIFIED", "UNVERIFIED", "static", "county FIPS",
    "n/a", "UNVERIFIED", "CSV in ZIP", "FIPS", "Direct ZIP 403 without a browser agent, 301 to the FEMA RAPT page with one. Mirrors exist on Data Rescue Project (UNVERIFIED).", "",
    "static hazard exposure", "low", f"403 / 301 redirect ({AT}, {T})", "maybe", "Nice to have. Not reachable by script today.")
row("D40", "USGS 3DEP terrain", "USGS", "https://www.usgs.gov/3d-elevation-program (UNVERIFIED)", "", "open", "UNVERIFIED", "static", "static", "raster", "n/a", "large", "GeoTIFF",
    "raster -> county", "", "", "terrain exposure", "high", "not tested", "exclude", "Low expected value for a day-ahead county model. Revisit if S06 asks for it.")
row("D41", "USDA ERS Rural-Urban Continuum Codes 2023", "USDA ERS", "https://www.ers.usda.gov/data-products/rural-urban-continuum-codes", "", "open", "UNVERIFIED", "2023", "static",
    "county FIPS", "n/a", "small", "CSV/XLSX", "FIPS", "", "", "context features", "low", f"guessed file URL 404 ({AT}, {T})", "maybe", "Small and useful, but the file URL still needs finding.")

# ---------------- Category 5: geography keys ----------------
row("D3", "NWS public forecast zone to county correlation (bp16ap26.dbx)", "NOAA NWS", "https://www.weather.gov/source/gis/Shapefiles/County/bp16ap26.dbx", "https://www.weather.gov/gis/ZoneCounty",
    "open", "UNVERIFIED (US federal)", "current version effective 2026-04-16 (one earlier version bp18mr25 also posted)", "static per version", "zone x county", "a few times per year",
    "351 KB (4,875 lines)", "pipe-delimited text", "STATE+ZONE -> county FIPS", "Only the last versions are posted. Zones changed during 2014-2025, so old zone codes may not map (Storm Events ugc_areas.csv has valid_from / valid_to).",
    "L5 (NWS data)", "needed for D2 zone rows and D22 zone UGCs", "med", f"HEAD 200; downloaded and read ({AT}, {T})", "include", "Required join table.")
row("D42", "Census TIGER/Line county shapefiles (2014, 2020, 2024) + cartographic 500k 2024 + 2024 Gazetteer", "U.S. Census Bureau", "https://www2.census.gov/geo/tiger/",
    "https://www.census.gov/programs-surveys/geography/technical-documentation/county-changes.html", "open", "UNVERIFIED (US federal)", "2014, 2020, 2024 vintages", "annual vintage",
    "county polygon", "annual", "250 MB", "ZIP shapefile, TXT", "GEOID (FIPS)", "County changes 2013-2019: Bedford city VA 51515 -> 51019 (2013), Shannon SD 46113 -> 46102 and Wade Hampton AK 02270 -> 02158 (2015), Valdez-Cordova AK 02261 -> 02063 + 02066 (2019); CT planning regions (Census 2010s and 2020s change pages).",
    "", "zonal stats for gridded data, adjacency for spatial CV", "low", f"HEAD 200 for 5 files ({AT}, {T})", "include", "Polygons for every gridded source and for spatial blocking.")
row("D44", "Connecticut town / tract crosswalks to 2022 planning regions", "CT Data Collaborative (GitHub)", "https://github.com/CT-Data-Collaborative/ct-town-to-planning-region",
    "https://www.ctdata.org/blog/geographic-resources-for-connecticuts-new-county-equivalent-geography", "open", "UNVERIFIED", "2020 / 2022 geographies", "static", "town, tract",
    "n/a", "under 0.2 MB", "CSV", "town_fips_2020, ce_fips_2022", "Counties and planning regions do not nest, so mapping needs town- or tract-level weights.", "",
    "harmonize CT keys across D1 (2025), D2, D10, D31", "med", f"HEAD 200 for both CSVs; town file read ({AT}, {T})", "include", "Needed because EAGLE-I switches CT codes in 2025.")
row("D45", "NWS county shapefile with TIME_ZONE field (c_16ap26, c_18mr25)", "NOAA NWS", "https://www.weather.gov/source/gis/Shapefiles/County/", "https://www.weather.gov/gis/Counties",
    "open", "UNVERIFIED (US federal)", "versions effective 2025-03-18 and 2026-04-16", "static per version", "county (FIPS, with marine duplicates)", "a few times per year", "39 MB",
    "ZIP shapefile", "FIPS + TIME_ZONE letter code", "FIPS not unique per record; 9 counties split by a time zone carry two letters (page).", "",
    "UTC -> local day for labels; CWA (WFO) for grouping", "low", f"HEAD 200 for both zips ({AT}, {T})", "include", "Gives each county its time zone, which S06 needs for the local-day label.")
row("D46", "NWS public forecast zones shapefile (z_16ap26)", "NOAA NWS", "https://www.weather.gov/source/gis/Shapefiles/WSOM/z_16ap26.zip", "https://www.weather.gov/gis/PublicZones",
    "open", "UNVERIFIED (US federal)", "version effective 2026-04-16", "static per version", "zone polygon", "a few times per year", "26 MB", "ZIP shapefile", "STATE+ZONE",
    "Current zones only.", "", "area-weighting zone warnings to counties", "low", f"HEAD 200 ({AT}, {T})", "include", "Lets zone warnings be split by area where a zone spans counties.")

# ---------------- Category 6: context ----------------
row("D48", "OpenFEMA Disaster Declarations Summaries v2", "FEMA", "https://www.fema.gov/api/open/v2/DisasterDeclarationsSummaries.csv", "https://www.fema.gov/openfema-data-page/disaster-declarations-summaries-v2 (UNVERIFIED, not opened)",
    "open API, no key", "UNVERIFIED (US federal)", "1953 onward; newest row 2026-09-15 (test)", "declaration", "county (fipsStateCode + fipsCountyCode)", "days",
    "25 MB (70,457 rows)", "CSV / JSON", "FIPS + incident begin/end dates", "Declared after the event, so leakage for features. Statewide declarations use county code 000 (UNVERIFIED).", "",
    "context, event labeling, error analysis", "low", f"HEAD 200 ({AT}); full GET in session 200, 24,974,527 B, 70,458 lines ({T})", "include", "Free county-level record of which disasters were serious.")
row("D49", "HHS emPOWER de-identified dataset", "HHS ASPR", "https://empowerprogram.hhs.gov/de-identified-dataset.html", "E6", "open (map / monthly)", "UNVERIFIED",
    "current month (history UNVERIFIED)", "monthly", "state, county, ZIP", "monthly", "UNVERIFIED", "web map / download", "FIPS (UNVERIFIED)", "No bulk historical download link found on the page.", "",
    "impact framing only", "med", "page 200, no file links found (session)", "exclude", "Framing evidence (E5, E6), not a model input.")
row("D50", "NOAA billion-dollar weather and climate disasters", "NOAA NCEI", "https://www.ncei.noaa.gov/access/billions/", "", "open", "UNVERIFIED", "1980 onward (status UNVERIFIED)", "event",
    "state / national", "UNVERIFIED", "small", "web / CSV", "state", "Event list too coarse for county-days. Update status not confirmed (page shows no notice).", "", "framing only", "low", "page 200 (session)",
    "exclude", "Too coarse for the unit of analysis.")

with open(sys.argv[1] if len(sys.argv) > 1 else "references/DATA_CATALOG.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(COLS); w.writerows(R)
print(len(R), "rows;", {d: sum(r[19] == d for r in R) for d in ("include", "maybe", "exclude")})
