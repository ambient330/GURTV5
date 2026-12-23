# SPDX-License-Identifier: GPL-2.0-only
"""C DORADE parser (libgurt) versus the Python reader, field by field.
Usage: python tests/test_dorade_native.py [file ...]   (default: every swp.* under $GURT_DORADE_DIR or argv)"""
import glob, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, ".."), os.path.join(HERE, "..", "gui")]
os.environ["GURT_NATIVE_DORADE"] = "0"          # _load_dorade below must be the Python reader
import gurt_core
from gurt_core import _load_dorade, RadarVolume, SweepData, sane_altitude_m
from readers.dorade_native import load_dorade_native


def same(a, b):
    a = np.asarray(a); b = np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b, equal_nan=a.dtype.kind == "f")


def compare(py, c):
    bad = []
    for k in ("radar_name", "scan_time", "latitude", "longitude", "altitude", "field_names"):
        if getattr(py, k) != getattr(c, k):
            bad.append(k)
    if py.instrument_parameters.keys() != c.instrument_parameters.keys():
        bad.append("instrument_parameter keys")
    else:
        for k in py.instrument_parameters:
            if not same(py.instrument_parameters[k]["data"], c.instrument_parameters[k]["data"]):
                bad.append("ip " + k)
    a, b = py.sweeps[0], c.sweeps[0]
    for k in ("radar_name", "scan_time", "fixed_angle", "scan_type"):
        if getattr(a, k) != getattr(b, k):
            bad.append("sweep." + k)
    for k in ("ranges", "azimuth", "elevation"):
        if not same(getattr(a, k), getattr(b, k)):
            bad.append(k)
    if (getattr(a, "ray_time", None) is None) != (getattr(b, "ray_time", None) is None) or \
            (getattr(a, "ray_time", None) is not None and not same(a.ray_time, b.ray_time)):
        bad.append("ray_time")
    pa, pb = getattr(a, "platform", None), getattr(b, "platform", None)
    if (pa is None) != (pb is None) or (pa is not None and any(not same(pa[k], pb[k]) for k in pa)):
        bad.append("platform")
    if list(a.fields) != list(b.fields):
        bad.append("field order")
    for k in a.fields:
        x, y = a.fields[k], b.fields[k]
        if not same(np.ma.getmaskarray(x), np.ma.getmaskarray(y)):
            bad.append("mask " + k)
        if not same(x.data, y.data):
            bad.append("data " + k)
    da, db = py._dorade_file, c._dorade_file
    for k in ("frequency", "nyquist_velocity", "_radd_prt1", "_radd_prt2", "_radd_prt3", "_radd_prt4", "_radd_prt5",
              "_radd_num_freq", "_radd_num_ipps", "sweep_mode", "fixed_angle"):
        if getattr(da, k, None) != getattr(db, k, None):
            bad.append("df." + k)
    return bad


def main(files):
    ok = fall = fail = 0
    tp = tc = 0.0
    rows = []
    for f in files:
        t = time.perf_counter(); py = _load_dorade(f); dp = time.perf_counter() - t
        t = time.perf_counter(); c = load_dorade_native(f, RadarVolume, SweepData, sane_altitude_m); dc = time.perf_counter() - t
        n = os.path.basename(f)[:60]
        if c is None:
            fall += 1; print("FALLBACK ", n); continue
        bad = compare(py, c)
        if bad:
            fail += 1; print("MISMATCH ", n, bad)
        else:
            ok += 1; tp += dp; tc += dc
            rows.append((n, os.path.getsize(f) / 1e6, dp, dc))
    for n, mb, dp, dc in rows[:6] + rows[-3:]:
        print("%-60s %5.1f MB  python %.2fs  C %.3fs  x%.0f" % (n, mb, dp, dc, dp / max(dc, 1e-9)))
    print("identical %d  fallback %d  MISMATCH %d" % (ok, fall, fail))
    if ok:
        print("total  python %.1fs  C %.2fs  speedup x%.1f" % (tp, tc, tp / max(tc, 1e-9)))
    return fail


if __name__ == "__main__":
    fs = sys.argv[1:] or sorted(glob.glob(os.environ.get("GURT_DORADE_DIR", "") + "/*swp.*"))
    if not fs:
        print("no files (give paths or set GURT_DORADE_DIR)"); sys.exit(0)
    sys.exit(1 if main(fs) else 0)
