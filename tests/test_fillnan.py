# SPDX-License-Identifier: GPL-2.0-only
"""fill_nan recipe step (neighborhood fill of empty gates). Run from GURTv4/:  python tests/test_fillnan.py"""
import os, subprocess, sys, tempfile, shutil
from datetime import datetime, timezone
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path[:0] = [ROOT, os.path.join(ROOT, "gui")]
from edit.fillnan import fill_nan

fails = 0
def check(name, ok, extra=""):
    global fails
    fails += 0 if ok else 1
    print(("PASS " if ok else "FAIL ") + name, extra if not ok else "")

rng = np.random.default_rng(3)
nr, ng = 40, 60
base = rng.normal(5, 3, (nr, ng)).astype("float32")
holes = rng.random((nr, ng)) < 0.15
a = np.ma.masked_array(base, mask=holes)

def brush_reference(arr):
    """The Gap Fill brush's rule (gui/brushes.py): 3 x 3 box clamped at the edges, the gate itself left out,
    needs >= 2 finite neighbors, median."""
    out = np.ma.filled(arr, np.nan).astype("float32")
    d = np.ma.filled(arr, np.nan)
    for r in range(nr):
        for g in range(ng):
            if np.isfinite(d[r, g]):
                continue
            r0, r1, g0, g1 = max(0, r - 1), min(nr, r + 2), max(0, g - 1), min(ng, g + 2)
            v = [d[i, j] for i in range(r0, r1) for j in range(g0, g1) if (i, j) != (r, g) and np.isfinite(d[i, j])]
            if len(v) >= 2:
                out[r, g] = np.median(v)
    return out

res, n = fill_nan(a, 1, 2, "median", 1, wrap=False)
ref = brush_reference(a)
check("one pass, no wrap equals the Gap Fill brush rule", np.array_equal(np.ma.filled(res, np.nan), ref, equal_nan=True))
check("count of filled gates", n == int(np.isfinite(ref[holes]).sum()) and n > 0)
check("valid gates are never changed", np.array_equal(np.ma.filled(res, 0)[~holes], base[~holes]))
check("input array untouched", np.ma.getmaskarray(a).sum() == holes.sum())

# a big hole: one pass fills only the rim, more passes work inward
d = np.full((30, 30), 10.0, "float32"); d[10:20, 10:20] = np.nan
r1, n1 = fill_nan(np.ma.masked_invalid(d), 1, 2, "median", 1, False)
r3, n3 = fill_nan(np.ma.masked_invalid(d), 1, 2, "median", 3, False)
r9, n9 = fill_nan(np.ma.masked_invalid(d), 1, 2, "median", 9, False)
check("more passes fill deeper into a hole", n1 < n3 < n9 and n9 == 100 and np.ma.getmaskarray(r9).sum() == 0, (n1, n3, n9))
check("filled value is the neighborhood value", np.allclose(np.ma.filled(r9, 0), 10.0))

# min_neighbors
d2 = np.full((9, 9), np.nan, "float32"); d2[4, 3] = 1.0; d2[4, 5] = 3.0
r_, n_ = fill_nan(np.ma.masked_invalid(d2), 1, 2, "median", 1, False)
r2_, n2_ = fill_nan(np.ma.masked_invalid(d2), 1, 3, "mean", 1, False)
check("needs min_neighbors valid gates", n_ >= 1 and np.ma.filled(r_, np.nan)[4, 4] == 2.0 and n2_ == 0)
r_m, _ = fill_nan(np.ma.masked_invalid(d2), 1, 2, "mean", 1, False)
check("mean option", np.ma.filled(r_m, np.nan)[4, 4] == 2.0)

# wrap across ray 0 / last ray
d3 = np.full((20, 10), np.nan, "float32"); d3[19, 4] = 7.0; d3[1, 4] = 9.0
rw, nw = fill_nan(np.ma.masked_invalid(d3), 1, 2, "median", 1, True)
rn, nn = fill_nan(np.ma.masked_invalid(d3), 1, 2, "median", 1, False)
check("wrap reaches across the 0 / 359 seam", np.ma.filled(rw, np.nan)[0, 4] == 8.0 and not np.isfinite(np.ma.filled(rn, np.nan)[0, 4]))

# through the recipe runner on a real (synthetic) file
from gurt_core import RadarVolume, SweepData, load_radar_file
from exporters import write_cfradial
v = RadarVolume(); v.radar_name = "T"; v.latitude, v.longitude, v.altitude = 35.0, -97.0, 300.0
v.scan_time = datetime(2015, 5, 6, 21, 0, 0, tzinfo=timezone.utc); v.field_names = ["VEL"]
v.instrument_parameters = {"nyquist_velocity": {"data": np.array([30.0], "float32")}}
s = SweepData(); n_, g_ = 120, 150
s.azimuth = (np.arange(n_) * 3.0).astype("float32"); s.elevation = np.full(n_, 0.5, "float32")
s.ranges = (150.0 + np.arange(g_) * 75.0).astype("float32"); s.fixed_angle = 0.5; s.scan_time = v.scan_time
s.instrument_parameters = dict(v.instrument_parameters)
vel = rng.normal(0, 4, (n_, g_)); msk = rng.random((n_, g_)) < 0.1
s.fields["VEL"] = np.ma.masked_array(vel, mask=msk); v.sweeps.append(s)
import json
with tempfile.TemporaryDirectory() as d:
    inp = os.path.join(d, "in"); os.makedirs(inp); write_cfradial(v, inp)
    rec = {"gurt_recipe": 1, "input": {"glob": "*", "recursive": False},
           "steps": [{"op": "fill_nan", "field": "VEL", "radius": 1, "n_passes": 2, "out": "VEL-fill"}],
           "output": {"format": "cfradial"}}
    rp = os.path.join(d, "r.json"); json.dump(rec, open(rp, "w"))
    p = subprocess.run([sys.executable, os.path.join(ROOT, "gurt_cli.py"), "run", rp, inp, "-o", os.path.join(d, "o")],
                       capture_output=True, text=True)
    outs = os.listdir(os.path.join(d, "o")) if os.path.isdir(os.path.join(d, "o")) else []
    ok = p.returncode == 0 and len(outs) == 1
    if ok:
        w = load_radar_file(os.path.join(d, "o", outs[0])).sweeps[0]
        before = np.ma.getmaskarray(w.fields["VEL"]).sum(); after = np.ma.getmaskarray(w.fields["VEL-fill"]).sum()
        ok = after < before * 0.1 and np.allclose(np.ma.filled(w.fields["VEL-fill"], 0)[~np.ma.getmaskarray(w.fields["VEL"])],
                                                  np.ma.filled(w.fields["VEL"], 0)[~np.ma.getmaskarray(w.fields["VEL"])], atol=0.02)
    check("recipe run fills most holes and leaves valid gates alone", ok, p.stdout[-300:] + p.stderr[-300:])
bad = subprocess.run([sys.executable, os.path.join(ROOT, "gurt_cli.py"), "validate", rp.replace("r.json", "x.json")], capture_output=True, text=True)
print("ALL PASSED" if not fails else f"{fails} FAILED"); sys.exit(1 if fails else 0)
