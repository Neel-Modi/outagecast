"""C8.1 compute totals for the v2 run from sacct (jobs and sruns whose name starts with v2_, since 2026-10-10).

cpu_hours = sum over CPU-partition jobs of allocated cores x elapsed hours (what the cpu account is charged);
gpu_hours = sum over GPU-partition jobs of allocated GPUs x elapsed hours; pipeline_minutes = elapsed minutes of the
C1-C3 pipeline jobs (last successful run of each). Writes results/compute.json and results/compute_jobs.csv.
usage: python compute_usage.py
"""
import json
import os
import re
import subprocess
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pipeline"))
from common import load_config  # noqa: E402

P = load_config()["paths"]
txt = subprocess.run(["sacct", "-u", os.environ.get("USER", "<user>"), "-S", "2026-10-10", "-X", "--parsable2", "--noheader",
                      "--format=JobID,JobName,Partition,AllocCPUS,AllocTRES,ElapsedRaw,State,Start"],
                     capture_output=True, text=True).stdout
rows = []
for line in txt.strip().splitlines():
    jid, name, part, cpus, tres, el, state, start = line.split("|")
    if not name.startswith("v2_"):
        continue
    g = re.search(r"gres/gpu=(\d+)", tres)
    rows.append({"job": jid, "name": name, "partition": part, "cpus": int(cpus or 0), "gpus": int(g.group(1)) if g else 0,
                 "hours": int(el or 0) / 3600, "state": state, "start": start})
d = pd.DataFrame(rows)
d.to_csv(os.path.join(P["results"], "compute_jobs.csv"), index=False)
gpu = d.partition.str.startswith("gpu")
pipe = d[d.name.str.match(r"v2_c[123]_(all|prep|feat)") & d.state.eq("COMPLETED")].sort_values("start").groupby("name").tail(1)
out = {"cpu_hours": float((d.cpus * d.hours)[~gpu].sum()), "gpu_hours": float((d.gpus * d.hours)[gpu].sum()),
       "gpu_node_cpu_hours": float((d.cpus * d.hours)[gpu].sum()), "jobs": int(len(d)),
       "pipeline_minutes": float(pipe.hours.sum() * 60)}
json.dump(out, open(os.path.join(P["results"], "compute.json"), "w"), indent=1)
print(json.dumps(out))
