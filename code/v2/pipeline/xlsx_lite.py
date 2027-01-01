"""Minimal .xlsx reader (first worksheet or a named one) using only zipfile and xml. The v2 env has no openpyxl,
and the EIA-861 files only need cell values."""
from __future__ import annotations

import re
import zipfile
import xml.etree.ElementTree as ET

NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
      "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships"}


def _col(ref: str) -> int:
    n = 0
    for ch in re.match(r"[A-Z]+", ref).group(0):
        n = n * 26 + ord(ch) - 64
    return n - 1


def read_rows(z: zipfile.ZipFile, member: str | None = None, sheet: int = 0) -> list[list]:
    """Rows of one sheet as lists of strings (None for empty cells). `member` is an .xlsx inside an outer zip,
    or None when `z` is the .xlsx itself."""
    if member is not None:
        import io
        z = zipfile.ZipFile(io.BytesIO(z.read(member)))
    shared = []
    if "xl/sharedStrings.xml" in z.namelist():
        for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", NS):
            shared.append("".join(t.text or "" for t in si.iter(f"{{{NS['m']}}}t")))
    wb = ET.fromstring(z.read("xl/workbook.xml"))
    rid = wb.find("m:sheets", NS)[sheet].get(f"{{{NS['r']}}}id")
    rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
    target = next(r.get("Target") for r in rels if r.get("Id") == rid)
    path = "xl/" + target.lstrip("/").replace("xl/", "") if not target.startswith("/xl/") else target.lstrip("/")
    root = ET.fromstring(z.read(path))
    rows = []
    for row in root.iter(f"{{{NS['m']}}}row"):
        vals = {}
        for c in row.findall("m:c", NS):
            v = c.find("m:v", NS)
            t = c.get("t")
            if t == "inlineStr":
                txt = "".join(x.text or "" for x in c.iter(f"{{{NS['m']}}}t"))
            elif v is None:
                continue
            elif t == "s":
                txt = shared[int(v.text)]
            else:
                txt = v.text
            vals[_col(c.get("r"))] = txt
        if vals:
            rows.append([vals.get(i) for i in range(max(vals) + 1)])
        else:
            rows.append([])
    return rows
