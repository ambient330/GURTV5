# SPDX-License-Identifier: GPL-2.0-only
"""solo3-style ops: remove_ring / remove_surface / storm + aircraft motion / unfold fold cap + wind reference,
and their recipe steps. Run from GURTv4/:  GURT_NO_NATIVE=1 python tests/test_solo_ops.py"""
import os, sys
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path[:0] = [ROOT, os.path.join(ROOT, "gui")]
os.environ.setdefault("GURT_NO_NATIVE", "1")
from edit import solo_ops as so
from edit.unfold import unfold_field
import gurt_recipe as gr
from gurt_core import RadarVolume, SweepData

fails = 0
def check(name, ok, extra=""):
    global fails
    fails += 0 if ok else 1
    print(("PASS " if ok else "FAIL ") + name, extra if not ok else "")

nr, ng = 36, 80
ranges = np.arange(ng) * 250.0 + 250.0
az = np.arange(nr) * 10.0
el = np.full(nr, 0.5)
d = np.full((nr, ng), 10.0, "float32")
m = np.ma.masked_array(d.copy(), mask=np.zeros((nr, ng), bool))

# remove_ring
new, n = so.remove_ring(m, ranges, 5000, 8000)
cols = (ranges >= 5000) & (ranges <= 8000)
check("ring: exactly the band is removed", np.array_equal(np.ma.getmaskarray(new)[0], cols) and n == cols.sum() * nr)
check("ring: input untouched", not np.ma.getmaskarray(m).any())
new, n = so.remove_ring(m, ranges, 15000)
check("ring: open-ended to the last gate", np.ma.getmaskarray(new)[0, -1] and not np.ma.getmaskarray(new)[0, 0])
reg = np.zeros((nr, ng), bool); reg[:5] = True
new, n = so.remove_ring(m, ranges, 5000, 8000, region=reg)
check("ring: region limits it", np.ma.getmaskarray(new)[:5].any() and not np.ma.getmaskarray(new)[5:].any())

# storm motion: a uniform wind going toward 90 deg (from 270) seen as radial velocity, removed -> ~0
spd = 15.0
rv = so.radial_wind(az, el, 270.0, spd).astype("float32")
v = np.ma.masked_array(np.repeat(rv[:, None], ng, 1), mask=np.zeros((nr, ng), bool))
new, n = so.remove_storm_motion(v, az, el, 270.0, spd)
check("storm motion: uniform flow goes to zero", np.allclose(np.ma.filled(new, 9), 0.0, atol=1e-3))
check("storm motion: east-moving, beam to the east (az 90) sees +speed/cos(el)... removed", abs(rv[9] - spd * np.cos(np.radians(0.5))) < 1e-4)

# aircraft motion: result stays inside +/- Nyquist and is a shift mod 2*Nyquist
nq = 10.0
vv = np.ma.masked_array(np.linspace(-9, 9, nr * ng, dtype="float32").reshape(nr, ng), mask=np.zeros((nr, ng), bool))
new, n = so.remove_aircraft_motion(vv, nq, 25.0)
out = np.ma.filled(new, np.nan)
check("aircraft: stays within Nyquist", np.nanmax(np.abs(out)) <= nq + 1e-4)
check("aircraft: shift is 25 mod 20 = 5 refolded", np.allclose(((out - vv.data - 5.0 + nq) % (2 * nq)) - nq, 0, atol=1e-3))

# remove_surface
el_dn = np.full(nr, -20.0)
new, n = so.remove_surface(m, el_dn, ranges, 3000.0, 1.0, 0)
mk = np.ma.getmaskarray(new)[0]
first = int(np.argmax(mk))
exp = 3000.0 / np.sin(np.radians(20.5))                      # ~8.6 km slant range to the ground
check("surface: first deleted gate is at the ground intercept", mk[first:].all() and not mk[:first].any()
      and abs(ranges[first] - exp) < 400, f"{ranges[first]} vs {exp}")
new, n = so.remove_surface(m, el, ranges, 3000.0, 1.0, 0)
check("surface: upward beam untouched", n == 0)
new, n = so.remove_surface(m, el_dn, ranges, 0.0, 1.0, 0)
check("surface: ground radar (alt 0) is a no-op", n == 0)
new2, n2 = so.remove_surface(m, el_dn, ranges, 3000.0, 1.0, 4)
check("surface: gate_shift moves the cut outward", np.ma.getmaskarray(new2)[0].argmax() == first + 4)

# unfold fold cap
nq = 10.0
true = np.full((4, 30), 3.0, "float32")
fold = true.copy(); fold[:, 10:] -= 2 * nq * 2              # folded twice (-40 off)
arr = np.ma.masked_array(fold, mask=np.zeros((4, 30), bool))
full, n_all = unfold_field(arr, nq, 2, 0.8)
check("unfold: unlimited folds restores the field", np.allclose(np.ma.filled(full, 0), true, atol=1e-3), str(np.ma.filled(full, 0)[0, 8:14]))
cap1, n1 = unfold_field(arr, nq, 2, 0.8, max_pos_folds=1)
check("unfold: +fold cap of 1 stops short of a 2-fold fix", not np.allclose(np.ma.filled(cap1, 0), true, atol=1e-3))
cap2, n2 = unfold_field(arr, nq, 2, 0.8, max_pos_folds=2)
check("unfold: cap of 2 is enough", np.allclose(np.ma.filled(cap2, 0), true, atol=1e-3))
cap_neg, _ = unfold_field(arr, nq, 2, 0.8, max_neg_folds=1)
check("unfold: the negative cap does not limit +folds", np.allclose(np.ma.filled(cap_neg, 0), true, atol=1e-3))

# unfold against a uniform wind reference
az4 = np.array([0.0, 90.0, 180.0, 270.0]); el4 = np.zeros(4)
rvw = so.radial_wind(az4, el4, 270.0, 8.0)
truth = np.repeat(rvw[:, None].astype("float32"), 30, 1)
wr = truth.copy(); wr[:, 5:] += 2 * nq                          # entire tail folded
arr = np.ma.masked_array(wr, mask=np.zeros((4, 30), bool))
ref, rmap, gmap = so.wind_reference(arr.shape, az4, el4, 270.0, 8.0)
out, _ = unfold_field(arr, nq, 2, 0.8, ref, rmap, gmap)
check("unfold: wind reference restores a uniform flow", np.allclose(np.ma.filled(out, 0), truth, atol=1e-3))

# recipe level
vol = RadarVolume(); sw = SweepData()
sw.azimuth, sw.elevation, sw.ranges = az, el_dn.copy(), ranges
sw.fields = {"VEL": np.ma.masked_array(vv.data.copy(), mask=np.zeros((nr, ng), bool))}
vol.sweeps = [sw]; vol.field_names = ["VEL"]
rec = gr.validate_recipe(gr.new_recipe([
    {"op": "remove_ring", "field": "VEL", "start_km": 1, "end_km": 2, "out": "A"},
    {"op": "remove_surface", "field": "VEL", "altitude_m": 3000, "out": "B"},
    {"op": "remove_storm_motion", "field": "VEL", "from_deg": 270, "speed": 5, "out": "C"},
    {"op": "remove_aircraft_motion", "field": "VEL", "velocity": 25, "nyquist": 10, "out": "D"},
    {"op": "unfold", "field": "VEL", "reference": "wind", "wind_dir": 270, "wind_speed": 5,
     "max_pos_folds": 2, "nyquist": 10, "out": "E"}]))
stats = gr.run_steps(vol, rec["steps"])
check("recipe runs all new ops", [s["op"] for s in stats] == ["remove_ring", "remove_surface", "remove_storm_motion",
                                                               "remove_aircraft_motion", "unfold"] and all(k in sw.fields for k in "ABCDE"))
check("recipe ring removed gates", stats[0]["gates"] == int(((ranges >= 1000) & (ranges <= 2000)).sum()) * nr)
for bad, msg in [({"op": "remove_ring", "field": "V", "start_km": 5, "end_km": 2}, "before start"),
                 ({"op": "unfold", "field": "V", "reference": "wind"}, "wind_dir"),
                 ({"op": "remove_surface", "field": "V"}, "altitude_m"),
                 ({"op": "remove_storm_motion", "field": "V", "from_deg": 1}, "speed")]:
    try:
        gr.validate_recipe(gr.new_recipe([bad])); check("rejects " + msg, False)
    except gr.RecipeError as e:
        check("rejects " + msg, msg in str(e), str(e))
print("ALL PASSED" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
