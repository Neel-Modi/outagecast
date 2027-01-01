"""S04 downloader: reads sources.yaml, downloads to RAW/<source_id>/, verifies, writes MANIFEST.csv.

Re-running skips files already verified (same path, same size, parse OK). Partial
downloads (*.part) are resumed with curl -C -.

usage: python download.py --config sources.yaml --raw /scratch/YOUR_ACCOUNT/$USER/raw [--only D1,D2] [--rehash]
"""
import argparse
import csv
import gzip
import hashlib
import itertools
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

import yaml

COLS = ["source_id", "url", "local_path", "bytes", "sha256", "retrieved_at_utc", "http_status",
        "license", "version_or_update_date", "expected_bytes", "md5_published", "md5_ok",
        "parse_ok", "parse_info", "checked_at_utc"]
UA = {"User-Agent": "DS340W-Team15-research (Penn State; <user> on NCSA Delta)"}
LOCK = threading.Lock()


def now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(*a):
    with LOCK:
        print(now(), *a, flush=True)


def get_text(url):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read().decode("utf-8", "replace")


def year_range(src, cfg):
    lo, hi = src.get("years", cfg["years"])
    return list(range(lo, hi + 1))


def expand(template, src, cfg):
    """Fill {Y}, {Y1} and the 'expand' keys. Templates without {Y} are produced once."""
    keys = src.get("expand", {})
    combos = [dict(zip(keys, vals)) for vals in itertools.product(*keys.values())] or [{}]
    years = year_range(src, cfg) if "{Y" in template else [None]
    out = []
    for y in years:
        for c in combos:
            v = dict(c)
            if y is not None:
                v.update(Y=y, Y1=y + 1)
            out.append(v)
    return out


def tasks_for(src, cfg):
    """Return a list of dicts: url, name, expected_bytes, md5, version."""
    kind, out = src["kind"], []
    if kind == "urls":
        for tpl in src["urls"]:
            for v in expand(tpl, src, cfg):
                url = tpl.format(**v)
                name = src.get("name_template", "").format(**v) or os.path.basename(urllib.parse.urlparse(url).path)
                out.append(dict(url=url, name=name))
    elif kind == "figshare":
        art = json.loads(get_text(f"https://api.figshare.com/v2/articles/{src['article']}"))
        ver = f"figshare v{art.get('version')} modified {art.get('modified_date')}"
        for f in art["files"]:
            out.append(dict(url=f["download_url"], name=f["name"], expected_bytes=f["size"],
                            md5=f.get("computed_md5") or f.get("supplied_md5"), version=ver))
    elif kind == "listing":
        pages = {}
        for v in expand(src["index"] + src["regex"], src, cfg):
            idx = src["index"].format(**v)
            if idx not in pages:
                try:
                    pages[idx] = re.findall(r'href="([^"?/][^"]*)"', get_text(idx))
                except Exception as e:  # a missing year folder (e.g. future months) is logged, not fatal
                    log("WARN listing failed", idx, repr(e))
                    pages[idx] = []
            rx = re.compile(src["regex"].replace("{Y}", str(v.get("Y", ""))))
            for href in pages[idx]:
                base = os.path.basename(href)
                if rx.fullmatch(base):
                    out.append(dict(url=urllib.parse.urljoin(idx, href), name=base))
    else:
        raise ValueError(kind)
    seen, uniq = set(), []
    for t in out:
        if t["url"] not in seen:
            seen.add(t["url"])
            uniq.append(t)
    return uniq


def head(url):
    """Final-response status, Content-Length and Last-Modified (empty if the server gives none)."""
    p = subprocess.run(["curl", "-sIL", "-m", "60", "-A", UA["User-Agent"], url], capture_output=True, text=True)
    blocks = [b for b in p.stdout.replace("\r", "").split("\n\n") if b.startswith("HTTP")]
    if not blocks:
        return "", None, ""
    lines = blocks[-1].split("\n")
    status = lines[0].split()[1] if len(lines[0].split()) > 1 else ""
    hd = {l.split(":", 1)[0].lower(): l.split(":", 1)[1].strip() for l in lines[1:] if ":" in l}
    cl = hd.get("content-length")
    return status, int(cl) if cl and cl.isdigit() else None, hd.get("last-modified", "")


def file_hashes(path):
    sha, md5 = hashlib.sha256(), hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            sha.update(chunk)
            md5.update(chunk)
    return sha.hexdigest(), md5.hexdigest()


def count_lines(fh):
    n, last = 0, b""
    for chunk in iter(lambda: fh.read(8 << 20), b""):
        n += chunk.count(b"\n")
        last = chunk[-1:]
    return n, last


def parse_check(path):
    """Open the file the way later steps will and return (ok, info)."""
    low = path.lower()
    try:
        if low.endswith(".zip"):
            with zipfile.ZipFile(path) as z:
                bad = z.testzip()
                names = z.namelist()
            return bad is None, f"zip members={len(names)} first={names[:3]}" + (f" BAD={bad}" if bad else "")
        if low.endswith(".gz"):
            with gzip.open(path, "rb") as f:
                header = f.readline().decode("utf-8", "replace").strip()
                n, _ = count_lines(f)
            return n > 0, f"gz ok, data_lines={n} header_fields={len(header.split(','))} header={header[:120]}"
        if low.endswith(".nc"):
            import netCDF4
            with netCDF4.Dataset(path) as ds:
                dims = {k: len(v) for k, v in ds.dimensions.items()}
                return True, f"vars={list(ds.variables)} dims={dims}"
        if low.endswith(".parquet"):
            import pyarrow.parquet as pq
            md = pq.ParquetFile(path).metadata
            return md.num_rows > 0, f"rows={md.num_rows} cols={md.num_columns}"
        if low.endswith(".pdf"):
            with open(path, "rb") as f:
                return f.read(5) == b"%PDF-", "pdf header"
        if low.endswith(".csv") or "." not in os.path.basename(low)[-5:]:
            import polars as pl
            with open(path, "rb") as f:
                header = f.readline().decode("utf-8", "replace").strip()
            rows = pl.scan_csv(path, infer_schema=False, encoding="utf8-lossy").select(pl.len()).collect().item()
            return rows > 0, f"csv rows={rows} header={header[:160]}"
        with open(path, "rb") as f:  # .dbx .dat .txt .R and other text
            first = f.readline()
            n, last = count_lines(f)
        sep = "|" if b"|" in first else ","
        nl = last == b"\n"
        return n >= 0, f"text lines={n + 1} fields_line1={first.count(sep.encode()) + 1} ends_newline={nl}"
    except Exception as e:
        return False, f"PARSE ERROR {e!r}"[:300]


def download(task, src, raw, sems, rehash, old):
    sid, url = src["id"], task["url"]
    dest = os.path.join(raw, sid, task["name"])
    prev = old.get(dest)
    if prev and os.path.exists(dest) and prev["parse_ok"] in ("True", "NODATA") and str(os.path.getsize(dest)) == prev["bytes"]:
        if not rehash:
            return dict(prev, checked_at_utc=now()), "skip"
        sha, _ = file_hashes(dest)
        if sha == prev["sha256"]:
            return dict(prev, checked_at_utc=now()), "skip-rehashed"
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    host = urllib.parse.urlparse(url).hostname
    with sems.get(host, sems["*"]):
        status, clen, lastmod = head(url)
        part = dest + ".part"
        t0 = time.time()
        for attempt in range(3):
            p = subprocess.run(["curl", "-sSL", "--fail", "--retry", "5", "--retry-delay", "10", "-C", "-",
                                "-A", UA["User-Agent"], "-o", part, "-w", "%{http_code}", url],
                               capture_output=True, text=True)
            if p.returncode == 0:
                break
            if p.returncode == 33 or "416" in p.stdout:  # server refuses resume: start over
                os.remove(part)
            log("retry", sid, task["name"], "rc", p.returncode, p.stderr.strip()[:200])
            time.sleep(20)
        if p.returncode != 0:
            return None, f"FAIL curl rc={p.returncode} {p.stderr.strip()[:200]}"
        os.replace(part, dest)
    size = os.path.getsize(dest)
    expected = task.get("expected_bytes") or clen
    sha, md5 = file_hashes(dest)
    md5_ok = "" if not task.get("md5") else str(md5 == task["md5"])
    ok, info = parse_check(dest)
    if expected and size != expected:
        ok, info = False, f"SIZE MISMATCH got {size} expected {expected}; " + info
    if md5_ok == "False":
        ok = False
    elif not ok and size < 1000 and b"no results found" in open(dest, "rb").read():
        ok, info = "NODATA", "source returned: no results found (no data for this request)"

    row = dict(source_id=sid, url=url, local_path=dest, bytes=str(size), sha256=sha, retrieved_at_utc=now(),
               http_status=p.stdout.strip() or status, license=src.get("license", ""),
               version_or_update_date=task.get("version") or lastmod, expected_bytes=str(expected or ""),
               md5_published=task.get("md5") or "", md5_ok=md5_ok, parse_ok=str(ok), parse_info=info,
               checked_at_utc=now())
    return row, f"{'OK' if ok else 'BAD'} {size/1e6:.1f} MB in {time.time()-t0:.0f}s"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--only", default="")
    ap.add_argument("--rehash", action="store_true")
    ap.add_argument("--plan", action="store_true", help="list planned files and exit")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    mpath = os.path.join(a.raw, "MANIFEST.csv")
    old = {}
    if os.path.exists(mpath):
        old = {r["local_path"]: r for r in csv.DictReader(open(mpath))}
    sems = {"*": threading.Semaphore(cfg["max_parallel"])}
    sems.update({h: threading.Semaphore(n) for h, n in cfg.get("host_limits", {}).items()})
    only = set(filter(None, a.only.split(",")))
    jobs = []
    for src in cfg["sources"]:
        if only and src["id"] not in only:
            continue
        ts = tasks_for(src, cfg)
        log("planned", src["id"], len(ts), "files")
        jobs += [(t, src) for t in ts]
        if a.plan:
            for t in ts:
                print(src["id"], t["name"], t.get("expected_bytes", ""), t["url"])
    if a.plan:
        return
    rows, fails = dict(old), []
    with ThreadPoolExecutor(cfg["max_parallel"] + 2) as ex:
        futs = {ex.submit(download, t, s, a.raw, sems, a.rehash, old): (t, s) for t, s in jobs}
        for fu in as_completed(futs):
            t, s = futs[fu]
            try:
                row, msg = fu.result()
            except Exception as e:
                row, msg = None, f"FAIL {e!r}"
            log(s["id"], t["name"], msg)
            if row:
                rows[row["local_path"]] = row
                if row["parse_ok"] not in ("True", "NODATA"):
                    fails.append(row["local_path"])
            else:
                fails.append(t["url"])
            with LOCK:
                with open(mpath + ".tmp", "w", newline="") as f:
                    w = csv.DictWriter(f, COLS)
                    w.writeheader()
                    w.writerows(sorted(rows.values(), key=lambda r: r["local_path"]))
                os.replace(mpath + ".tmp", mpath)
    log("DONE files_in_manifest", len(rows), "failures", len(fails))
    for f in fails:
        log("FAILED", f)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
