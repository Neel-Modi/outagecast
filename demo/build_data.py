"""Make the data files for the OutageCast demo page.

Input:  results/v2/demo/demo_extract.npz and demo_meta.json (made on Delta by code/v2/demo/make_demo_extract.py)
        results/v2/metrics.json (test results)
Output: demo_app/data/*.js

Each array is saved as raw bytes, gzipped and base64 encoded inside a small .js file.
That way the page can load it with a <script> tag and works when opened straight from disk.

usage: python build_data.py <folder with demo_extract.npz> <demo_app/data> <results/v2> <counties-albers-10m.json>
"""
import base64, gzip, json, os, sys
import numpy as np

src, out, results, atlas_path = sys.argv[1:5]
os.makedirs(out, exist_ok=True)
z = np.load(f"{src}/demo_extract.npz")
meta = json.load(open(f"{src}/demo_meta.json"))
days, fips = meta["days"], meta["fips"]


def save(name, arr):
    """write one numpy array as data/<name>.js"""
    b64 = base64.b64encode(gzip.compress(arr.tobytes(), 9, mtime=0)).decode()
    with open(f"{out}/{name}.js", "w") as f:
        f.write(f"window.OC=window.OC||{{}};window.OC[{json.dumps(name)}]={json.dumps(b64)};\n")


# label: 0 = not scored, 1 = no major outage, 2 = major outage
save("y", (z["y"].astype(np.int16) + 1).astype(np.uint8))

# forecast probabilities on a log scale, 16 bits (0 = missing)
LOGMIN = -5.0
def to_u16(p):
    p = p.astype(np.float64)
    q = np.zeros(p.shape, np.uint16)
    ok = np.isfinite(p)
    q[ok] = 1 + np.round((np.log10(np.clip(p[ok], 1e-5, 1)) - LOGMIN) / -LOGMIN * 65534).astype(np.uint16)
    return q

MODELS = [("ensemble", "Ensemble (LightGBM + HG-STGN)"), ("hgstgn", "HG-STGN (my graph model)"), ("lgbm__local_nbr", "LightGBM")]
for m, _ in MODELS:
    save("s_" + m, to_u16(z["s_" + m]))

# warnings known at 6 pm: highest level (0-3) of each of 8 hazard families, packed 2 bits each,
# plus the SPC storm outlook and WPC rain outlook categories in one byte
fams = meta["families"]
lv = np.zeros(z["y"].shape, np.uint16)
for k, f in enumerate(fams):
    lv |= np.minimum(z[f"f_lvl_{f}"], 3).astype(np.uint16) << (2 * k)
save("warn", lv)
save("outlook", ((np.minimum(z["f_spc_d2"], 15) << 4) | np.minimum(z["f_ero_d2"], 15)).astype(np.uint8))

# last-24-hour peak share out (0-250 = 0-100%) and hours out per customer on outage days
save("last24", np.round(np.clip(np.nan_to_num(z["f_h_max_b0"]), 0, 1) * 250).astype(np.uint8))
hours = np.where(z["y"] == 1, np.expm1(np.nan_to_num(z["f_ymag"])), 0)
save("hours", np.round(np.clip(hours, 0, 255) * 10).astype(np.uint16))   # tenths of an hour

# county names, states and customer counts
STATES = {"01":"AL","02":"AK","04":"AZ","05":"AR","06":"CA","08":"CO","10":"DE","11":"DC","12":"FL","13":"GA","15":"HI","16":"ID","17":"IL","18":"IN","19":"IA","20":"KS","21":"KY","22":"LA","23":"ME","24":"MD","25":"MA","26":"MI","27":"MN","28":"MS","29":"MO","30":"MT","31":"NE","32":"NV","33":"NH","34":"NJ","35":"NM","36":"NY","37":"NC","38":"ND","39":"OH","40":"OK","41":"OR","42":"PA","44":"RI","45":"SC","46":"SD","47":"TN","48":"TX","49":"UT","50":"VT","51":"VA","53":"WA","54":"WV","55":"WI","56":"WY"}
atlas = json.load(open(atlas_path))
names = {g["id"]: g["properties"]["name"] for g in atlas["objects"]["counties"]["geometries"]}
counties = [{"fips": f, "name": names.get(f, f), "state": STATES.get(f[:2], ""), "customers": int(z["mcc"][i])} for i, f in enumerate(fips)]

m = json.load(open(f"{results}/metrics.json"))
keep = ["persistence", "climatology", "logreg", "rf", "lgbm", "xgb", "catboost", "hgstgn", "ensemble"]
table = {k: {c: m["models"][k][c] for c in ["pr_auc", "roc_auc", "brier", "p_at_1pct", "r_at_1pct"]} for k in keep}
by_hazard = {k: v["hgstgn"] for k, v in m["by_hazard"].items()}
info = {"days": days, "counties": counties, "models": MODELS, "families": fams, "threshold": meta["ens_threshold"],
        "logmin": LOGMIN, "outages_per_day": (z["y"] == 1).sum(1).tolist(), "results": table, "by_hazard": by_hazard,
        "test": m["data"]["test"]}
with open(f"{out}/info.js", "w") as f:
    f.write("window.OC=window.OC||{};window.OC.info=" + json.dumps(info) + ";\n")
print("done:", sorted(os.listdir(out)))
