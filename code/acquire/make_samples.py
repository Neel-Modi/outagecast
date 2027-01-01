"""S04 task 7: one small sample (<= 5 MB) per source into SAMPLES/<source_id>/.
Text files: first lines up to 5 MB (gz is decompressed). Files already <= 5 MB are copied.
Binary files over 5 MB (zip, nc, parquet) are skipped and listed.
usage: python make_samples.py --raw RAW --samples SAMPLES
"""
import argparse, gzip, os, shutil

LIMIT = 5 * 1024 * 1024
ap = argparse.ArgumentParser(); ap.add_argument("--raw"); ap.add_argument("--samples"); a = ap.parse_args()
for sid in sorted(os.listdir(a.raw)):
    d = os.path.join(a.raw, sid)
    if not os.path.isdir(d):
        continue
    files = sorted(f for f in os.listdir(d) if not f.endswith(".part"))
    # prefer the newest-year text file so the sample shows the current schema
    text = [f for f in files if f.endswith((".csv", ".csv.gz", ".dbx", ".dat", ".txt"))]
    pick = (text or files)[-1]
    os.makedirs(os.path.join(a.samples, sid), exist_ok=True)
    src = os.path.join(d, pick)
    dst = os.path.join(a.samples, sid, pick.replace(".gz", "") if pick.endswith(".gz") else pick)
    if os.path.getsize(src) <= LIMIT and not pick.endswith(".gz"):
        shutil.copyfile(src, dst); print(sid, "copied", pick); continue
    if pick in text:
        op = gzip.open if pick.endswith(".gz") else open
        n = 0
        with op(src, "rb") as fi, open(dst, "wb") as fo:
            for line in fi:
                if n + len(line) > LIMIT:
                    break
                fo.write(line); n += len(line)
        print(sid, "head", pick, n, "bytes"); continue
    print(sid, "SKIPPED (binary over 5 MB)", pick)
