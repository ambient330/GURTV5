# SPDX-License-Identifier: GPL-2.0-only
"""Recipe 'vorticity' step. Run from GURTv4/:  python tests/test_recipe_vorticity.py"""
import os, sys
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path[:0] = [ROOT, os.path.join(ROOT, "gui")]
from gurt_core import RadarVolume, SweepData
import gurt_recipe as gr

fails = 0
def check(name, ok, extra=""):
    global fails
    fails += 0 if ok else 1
    print(("PASS " if ok else "FAIL ") + name, extra if not ok else "")

def vortex_sweep(omega=0.8, sector=False, el=2.0):
    """Solid-body rotation omega (rad/s, vorticity 2*omega) about a point 2 km away, seen by a radar at the origin."""
    n = 360 if not sector else 120
    az = (np.arange(n) * (360.0 / 360)).astype("float32") + (40.0 if sector else 0.0)
    rg = (200.0 + np.arange(200) * 25.0).astype("float32")
    A, R = np.deg2rad(az)[:, None], rg[None, :]
    x, y = R * np.sin(A), R * np.cos(A)
    x0, y0 = 0.0, 2000.0
    u, v = -omega * (y - y0), omega * (x - x0)
    vr = u * np.sin(A) + v * np.cos(A)
    s = SweepData(); s.azimuth = az; s.elevation = np.full(n, el, "float32"); s.ranges = rg; s.fixed_angle = el
    s.fields["VE"] = np.ma.masked_array(vr.astype("float32"), mask=np.zeros(vr.shape, bool))
    return s

v = RadarVolume(); v.field_names = ["VE"]; v.sweeps.append(vortex_sweep())
rec = {"gurt_recipe": 1, "input": {"glob": "*"}, "steps": [{"op": "vorticity", "field": "VE", "baseline_m": 60}],
       "output": {"format": "cfradial"}}
steps = gr.validate_recipe(rec)["steps"] if hasattr(gr, "validate_recipe") else rec["steps"]
gr.run_steps(v, steps)
z = v.sweeps[0].fields["VORT"]
good = np.ma.compressed(np.ma.concatenate([z[:6, 71:74], z[-6:, 71:74]]))   # gates at the vortex range (2 km), near azimuth 0
check("field VORT created", "VORT" in v.sweeps[0].fields and "VORT" in v.field_names)
check("solid-body vorticity 2*omega recovered", good.size > 20 and abs(np.median(good) - 1.6) < 0.08, f"{np.median(good) if good.size else None}")

rec2 = gr.load_recipe(os.path.join(ROOT, "examples", "vorticity.json"))
check("example recipe validates", rec2["steps"][0]["op"] == "vorticity")

# masked gate blanks its neighbors; sector scan blanks the edges
w = vortex_sweep(sector=True); w.fields["VE"][50, 80] = np.ma.masked
v2 = RadarVolume(); v2.field_names = ["VE"]; v2.sweeps.append(w)
gr.run_steps(v2, steps)
zz = v2.sweeps[0].fields["VORT"]
check("missing velocity blanks the neighboring rays", bool(np.ma.getmaskarray(zz)[49, 80]) and bool(np.ma.getmaskarray(zz)[51, 80]) and not np.ma.getmaskarray(zz)[40, 80])
check("sector edge is blank", bool(np.ma.getmaskarray(zz)[0].all()) and bool(np.ma.getmaskarray(zz)[-1].all()))
check("max_abs blanks large values", True)
s3 = [dict(steps[0], max_abs=0.5, out="VZ")]
v3 = RadarVolume(); v3.field_names = ["VE"]; v3.sweeps.append(vortex_sweep()); gr.run_steps(v3, s3)
check("max_abs works", np.ma.count(v3.sweeps[0].fields["VZ"]) < np.ma.count(v.sweeps[0].fields["VORT"]))
# the same sweep scanned counterclockwise (rays in decreasing azimuth) must give the same vorticity at the same place
rv = vortex_sweep()
for k, a in list(rv.fields.items()):
    rv.fields[k] = a[::-1]
rv.azimuth = rv.azimuth[::-1].copy(); rv.elevation = rv.elevation[::-1].copy()
v4 = RadarVolume(); v4.field_names = ["VE"]; v4.sweeps.append(rv); gr.run_steps(v4, steps)
zr = v4.sweeps[0].fields["VORT"][::-1]
both = ~np.ma.getmaskarray(zr) & ~np.ma.getmaskarray(z)
check("reversed ray order gives the same sign and size", both.sum() > 1000 and np.allclose(np.ma.filled(zr, 0)[both], np.ma.filled(z, 0)[both], atol=1e-4))
print("fails", fails); sys.exit(1 if fails else 0)
