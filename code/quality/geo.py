"""County key reference sets for S05 checks, read straight from the raw zips (no GIS libraries)."""
import io
import os
import struct
import zipfile


def read_dbf(data):
    """Minimal dBASE III reader: returns list of dicts (all fields as stripped strings)."""
    n, hlen, rlen = struct.unpack("<xxxxIHH", data[:12])
    fields, pos = [], 32
    while data[pos] != 0x0D:
        name = data[pos:pos + 11].split(b"\0")[0].decode()
        fields.append((name, data[pos + 16]))
        pos += 32
    out = []
    for i in range(n):
        rec = data[hlen + i * rlen: hlen + (i + 1) * rlen]
        if rec[:1] == b"*":
            continue
        row, off = {}, 1
        for name, ln in fields:
            row[name] = rec[off:off + ln].decode("latin-1").strip()
            off += ln
        out.append(row)
    return out


def dbf_from_zip(path):
    with zipfile.ZipFile(path) as z:
        name = next(n for n in z.namelist() if n.lower().endswith(".dbf"))
        return read_dbf(z.read(name))


def county_sets(raw):
    """GEOID sets for TIGER 2014, 2020, 2024 county files (D42)."""
    sets = {}
    for y in (2014, 2020, 2024):
        rows = dbf_from_zip(os.path.join(raw, "D42", f"tl_{y}_us_county.zip"))
        sets[f"tiger{y}"] = {r["GEOID"] for r in rows}
    return sets


def nws_counties(raw, name="c_16ap26.zip"):
    """NWS county shapefile (D45) rows: FIPS, STATE, COUNTYNAME, TIME_ZONE, CWA ..."""
    return dbf_from_zip(os.path.join(raw, "D45", name))


def nws_zone_county(raw, name="bp16ap26.dbx"):
    """D3 zone-county correlation (pipe-delimited). Returns list of field lists."""
    with open(os.path.join(raw, "D3", name), encoding="latin-1") as f:
        return [line.rstrip("\n").split("|") for line in f if line.strip()]
