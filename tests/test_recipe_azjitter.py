# SPDX-License-Identifier: GPL-2.0-only
"""Recipe 'azjitter' step. Run from GURTv4/:  python tests/test_recipe_azjitter.py"""
import os, sys
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path[:0] = [ROOT, os.path.join(ROOT, "gui"), os.path.join(ROOT, "tests")]
from gurt_core import RadarVolume
import gurt_recipe as gr
from edit import azjitter
from test_azjitter import volume as sweeps_with_error, sweep

fails = 0
def check(name, ok, extra=""):
    global fails
    fails += 0 if ok else 1
    print(("PASS " if ok else "FAIL ") + name, extra if not ok else "")

def vol(err, n=4):
    v = RadarVolume(); v.sweeps = sweeps_with_error(err, n); v.field_names = ["DBZ"]
    return v

def run(v, **kw):
    return gr.run_steps(v, gr.validate_recipe({"steps": [dict({"op": "azjitter"}, **kw)]})["steps"])

v = vol(0.3); before = [np.array(s.azimuth) for s in v.sweeps]
st = run(v)[0]
check("estimates and applies the shift", abs(st["shift_deg"] + 0.3) < 0.06 and st["sweeps"] == 4, st)
dirs = [azjitter.sweep_direction(s) for s in v.sweeps]
moved = [((np.array(s.azimuth) - b + 180) % 360 - 180).mean() for s, b in zip(v.sweeps, before)]
check("clockwise sweeps move by +shift, counter-clockwise by -shift", all(abs(m - d * st["shift_deg"]) < 1e-3 for m, d in zip(moved, dirs)), moved)
r = azjitter.estimate(v.sweeps, max_shift=1.0, step=0.05)
check("jiggle is gone afterwards", abs(r["best"]) < 0.06, r["best"])
v = vol(0.3); st = run(v, shift=-0.3)[0]
check("a given shift is applied without searching", st["shift_deg"] == -0.3 and "cost" not in st["note"])
v = vol(0.3); run(v, field="DBZ", max_shift=0.5, step=0.1)
check("field and search range options work", True)
v = RadarVolume(); v.sweeps = [sweep(0.5, True, 0.0), sweep(1.5, True, 0.0)]; v.field_names = ["DBZ"]
try:
    run(v); check("same-direction sweeps give an error", False)
except gr.RecipeError as e:
    check("same-direction sweeps give an error", "azjitter" in str(e))
v = RadarVolume(); v.sweeps = [sweep(0.5, True, 0.0, n=360)]; v.field_names = ["DBZ"]
st = run(v, mode="rays", iterations=2)[0]
check("rays mode runs on a single sweep", st["sweeps"] == 1 and v.sweeps[0].fields["DBZ"].shape[0] == 360)
v = RadarVolume(); v.sweeps = [sweep(0.5, True, 0.0, n=360)]; v.field_names = ["DBZ"]
try:
    run(v); check("a one-sweep file explains what to do", False)
except gr.RecipeError as e:
    check("a one-sweep file explains what to do", "mode 'rays'" in str(e))
st = run(v, shift=0.2)[0]
check("a one-sweep file accepts a given shift", st["sweeps"] == 1)
v = RadarVolume(); v.sweeps = [sweep(0.5, True, 0.0, n=360)]; v.field_names = ["DBZ"]
sw = v.sweeps[0]; orig = np.ma.filled(np.ma.asarray(sw.fields["DBZ"], float), np.nan).copy()
off = 1.2 * np.sin(np.arange(len(sw.azimuth)) * 1.7)
azjitter.correct_rays(sw, off, regrid="nearest")
new = np.ma.filled(np.ma.asarray(sw.fields["DBZ"], float), np.nan)
fin = np.isfinite(new)
check("nearest copies existing rays (no value is invented)", all(np.any(np.all(np.isclose(orig, new[i], equal_nan=True), axis=1)) for i in range(0, len(new), 17)))
check("nearest keeps the data count", abs(int(fin.sum()) - int(np.isfinite(orig).sum())) < 0.05 * np.isfinite(orig).sum() + 1)
for rg in (True, False, "nearest"):
    st = run(v, mode="rays", iterations=2, regrid=rg)[0]
    check("rays mode with regrid=%r" % (rg,), st["sweeps"] == 1)
v = RadarVolume(); v.sweeps = [sweep(0.5, True, 0.0, n=360)]; v.field_names = ["DBZ"]
sw = v.sweeps[0]; orig = np.ma.filled(np.ma.asarray(sw.fields["DBZ"], float), np.nan).copy()
sw.fields["DBZ"] = np.ma.masked_array(np.arange(len(sw.azimuth), dtype="float32")[:, None] * np.ones((1, len(sw.ranges)), "float32"))
orig = np.ma.filled(np.ma.asarray(sw.fields["DBZ"], float), np.nan).copy()      # every ray different
rk = np.asarray(sw.ranges) / 1000.0
off = 1.2 * np.sin(np.arange(len(sw.azimuth)) * 1.7)
m = azjitter.gate_mask(sw.ranges, None, None, [[rk[len(rk) // 3], rk[len(rk) // 2]]])
check("gate_mask excludes the skipped interval", m is not None and 0 < (~m).sum() < m.size and azjitter.gate_mask(sw.ranges) is None)
azjitter.correct_rays(sw, off, regrid="nearest", gates=m)
new = np.ma.filled(np.ma.asarray(sw.fields["DBZ"], float), np.nan)
check("skipped gates keep the recorded values", np.array_equal(np.nan_to_num(new[:, ~m], nan=-999), np.nan_to_num(orig[:, ~m], nan=-999)))
check("other gates were corrected", not np.array_equal(np.nan_to_num(new[:, m], nan=-999), np.nan_to_num(orig[:, m], nan=-999)))
try:
    azjitter.correct_rays(sw, off, regrid=False, gates=m); check("range limit with regrid False is refused", False)
except ValueError:
    check("range limit with regrid False is refused", True)
v2 = RadarVolume(); v2.sweeps = [sweep(0.5, True, 0.0, n=360)]; v2.field_names = ["DBZ"]
st = run(v2, mode="rays", iterations=2, regrid="nearest", skip_km=[[1, 2]], apply_max_km=3.0)[0]
check("recipe range options run", st["sweeps"] == 1)
for bad in ({"mode": "x"}, {"step": 0}, {"smooth": 2}, {"iterations": 0}, {"regrid": "yes"}, {"regrid": "linear"}, {"skip_km": [[1]]}, {"skip_km": 5}, {"apply_min_km": 1, "regrid": False}, {"max_shift": -1}):
    try:
        gr.validate_recipe({"steps": [dict({"op": "azjitter"}, **bad)]}); check("rejects %r" % bad, False)
    except gr.RecipeError:
        check("rejects %r" % bad, True)
check("field bookkeeping passes through", gr.check_fields(["DBZ"], gr.validate_recipe({"steps": [{"op": "azjitter"}]})["steps"]) == ["DBZ"])
print("ALL PASSED" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
