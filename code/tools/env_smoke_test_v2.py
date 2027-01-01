"""v2 C0 smoke test: import every package of the v2 env, print versions, optional CUDA matmul.

Usage: python env_smoke_test_v2.py [--cuda]
"""
import importlib
import platform
import sys
import time

PACKAGES = ["polars", "pyarrow", "duckdb", "pandas", "numpy", "scipy", "sklearn", "lightgbm",
            "xgboost", "catboost", "optuna", "shap", "geopandas", "pyogrio", "shapely", "netCDF4",
            "xarray", "yaml", "matplotlib", "pytest", "requests", "torch", "tabm"]

print("python", sys.version.split()[0], "on", platform.node())
failed = []
for name in PACKAGES:
    try:
        mod = importlib.import_module(name)
        print(f"{name:12s} {getattr(mod, '__version__', 'unknown')}")
    except Exception as exc:  # report every failure, not only the first
        failed.append(name)
        print(f"{name:12s} IMPORT FAILED: {exc!r}")

if "--cuda" in sys.argv and "torch" not in failed:
    import torch
    ok = torch.cuda.is_available()
    print("cuda available", ok, "torch cuda", torch.version.cuda)
    if ok:
        print("device", torch.cuda.get_device_name(0))
        a = torch.randn(4096, 4096, device="cuda")
        torch.cuda.synchronize()
        t0, n = time.time(), 0
        while time.time() - t0 < 10:
            a = (a @ a).tanh()
            n += 1
        torch.cuda.synchronize()
        tflops = n * 2 * 4096 ** 3 / (time.time() - t0) / 1e12
        print(f"matmul 4096: {n} iterations in 10 s, {tflops:.1f} TFLOP/s, finite={bool(torch.isfinite(a).all())}")
    else:
        failed.append("cuda")
print("RESULT:", "FAIL " + ",".join(failed) if failed else "ALL IMPORTS OK")
sys.exit(1 if failed else 0)
