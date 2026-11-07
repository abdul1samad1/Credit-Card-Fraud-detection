"""Measures peak memory of loading both models and predicting 1000 rows (in a fresh process)."""
import json
import subprocess
import sys

from src import config

CODE = r"""
import json, sys, tracemalloc

def process_mb():
    # (current, peak) memory of this process in MB
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes
        names = ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
                 "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")
        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + \
                       [(n, ctypes.c_size_t) for n in names]
        k32, psapi = ctypes.windll.kernel32, ctypes.windll.psapi
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        c = PMC()
        c.cb = ctypes.sizeof(PMC)
        psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb)
        return c.WorkingSetSize / 1e6, c.PeakWorkingSetSize / 1e6
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 if sys.platform != "darwin" else 1e6)
    return peak, peak

import pandas as pd
from src import config, predict
from src.synthetic_data import generate_behavioural_data
before_current, before_peak = process_mb()          # after imports, before models
tracemalloc.start()
predict.load_track_b()
predict.load_track_a()
rows = generate_behavioural_data(n_samples=1000, suspicious_boost=0.3, seed=1)
out = predict.predict_track_b_batch(rows)           # includes explanations for the high-risk rows
sample = pd.read_csv(config.DATA_DIR / config.HOLDOUT_SAMPLE_FILE)
sample = pd.concat([sample] * 5, ignore_index=True)     # 1000 rows
out_a = predict.predict_track_a(sample)
_, trace_peak = tracemalloc.get_traced_memory()
after_current, after_peak = process_mb()
print(json.dumps({"rows_b": len(out), "rows_a": len(out_a),
                  "high_risk_b": int((out["prediction"] == "HIGH RISK").sum()),
                  "process_mb_before_models": round(before_current, 1),
                  "process_mb_after": round(after_current, 1),
                  "process_peak_mb": round(after_peak, 1),
                  "python_allocations_peak_mb": round(trace_peak / 1e6, 1)}))
"""


def test_peak_memory_of_loading_models_and_predicting_1000_rows():
    assert (config.DATA_DIR / config.HOLDOUT_SAMPLE_FILE).exists(), "run the Track A training first"
    proc = subprocess.run([sys.executable, "-c", CODE], cwd=config.PROJECT_ROOT, capture_output=True,
                          text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr
    result = json.loads(proc.stdout.strip().splitlines()[-1])
    print("\nMEMORY RESULT:", json.dumps(result))
    assert result["rows_b"] == 1000 and result["rows_a"] == 1000
    assert result["process_peak_mb"] < 1500                 # far below a 4 GB laptop's RAM
