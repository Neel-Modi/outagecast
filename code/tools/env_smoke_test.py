"""S00 smoke test: import every pipeline package and print its version."""
import importlib
import platform
import sys

PACKAGES = ["polars", "pyarrow", "pandas", "duckdb", "sklearn", "xgboost",
            "lightgbm", "matplotlib", "pytest", "requests"]

print("python", sys.version.split()[0], "on", platform.node())
failed = []
for name in PACKAGES:
    try:
        mod = importlib.import_module(name)
        print(f"{name:12s} {getattr(mod, '__version__', 'unknown')}")
    except Exception as exc:  # report every failure, not only the first
        failed.append(name)
        print(f"{name:12s} IMPORT FAILED: {exc!r}")
print("RESULT:", "FAIL " + ",".join(failed) if failed else "ALL IMPORTS OK")
sys.exit(1 if failed else 0)
