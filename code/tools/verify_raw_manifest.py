"""v2 C0: recompute sha256 of every file in raw/MANIFEST.csv and compare (stdlib only).

Usage: python3 verify_raw_manifest.py MANIFEST.csv OUT.csv [workers]
Exit code 1 if any file is missing or differs.
"""
import csv
import hashlib
import sys
from concurrent.futures import ProcessPoolExecutor


def sha256(path):
    h = hashlib.sha256()
    try:
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 22), b""):
                h.update(chunk)
    except OSError as exc:
        return "MISSING:" + exc.__class__.__name__
    return h.hexdigest()


def main():
    manifest, out = sys.argv[1], sys.argv[2]
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    with open(manifest, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    paths = [r["local_path"] for r in rows]
    with ProcessPoolExecutor(workers) as ex:
        got = list(ex.map(sha256, paths, chunksize=4))
    bad = 0
    total_bytes = 0
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["local_path", "expected", "got", "match"])
        for r, g in zip(rows, got):
            ok = g == r["sha256"]
            bad += not ok
            total_bytes += int(r["bytes"]) if ok else 0
            w.writerow([r["local_path"], r["sha256"], g, ok])
    print(f"files={len(rows)} match={len(rows) - bad} mismatch={bad} bytes_matched={total_bytes}")
    print("RESULT:", "ALL MATCH" if bad == 0 else "MISMATCH")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
