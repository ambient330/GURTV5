# SPDX-License-Identifier: GPL-2.0-only
"""Recipe 'overlap' step (sweeps that turn more than 360 degrees). Run from GURTv4/:  python tests/test_recipe_overlap.py"""
import os, sys
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path[:0] = [ROOT, os.path.join(ROOT, "gui")]
from gurt_core import RadarVolume, SweepData
import gurt_recipe as gr
from edit import overlap as ov

fails = 0
def check(name, ok, extra=""):
    global fails
    fails += 0 if ok else 1
    print(("PASS " if ok else "FAIL ") + name, extra if not ok else "")

def vol(total=440.0, step=0.8, start=16.0, direction=1):
    n = int(total / step) + 1
    az = (start + direction * step * np.arange(n)) % 360.0
    v = RadarVolume(); v.field_names = ["DBZ"]
    s = SweepData(); s.azimuth = az.astype("float32"); s.elevation = np.full(n, 2.0, "float32")
    s.ranges = np.arange(0, 3000, 30.0).astype("float32"); s.fixed_angle = 2.0
    s.fields["DBZ"] = np.ma.masked_array(np.tile(np.arange(n, dtype="float32")[:, None], (1, 100)), mask=np.zeros((n, 100), bool))
    s.range_folded = {"DBZ": np.zeros((n, 100), bool)}
    v.sweeps = [s]
    return v, n

def run(v, **kw):
    st = gr.validate_recipe({"steps": [dict({"op": "overlap"}, **kw)]})["steps"]
    return gr.run_steps(v, st)

v, n = vol()
cum, d = ov.rotation(v.sweeps[0].azimuth)
check("rotation adds up", abs(cum[-1] - 440.0) < 0.5 and d == 1, cum[-1])
run(v, mode="first")
s = v.sweeps[0]; cn = ov.rotation(s.azimuth)[0]
check("first keeps 360 degrees", cn[-1] <= 360.0 and cn[-1] > 359.0 - 0.8 and len(s.azimuth) < n, (len(s.azimuth), cn[-1]))
check("first keeps the earliest rays", s.fields["DBZ"][0, 0] == 0 and s.fields["DBZ"][-1, 0] == len(s.azimuth) - 1)
check("per-ray arrays follow", len(s.elevation) == len(s.azimuth) == s.fields["DBZ"].shape[0] == s.range_folded["DBZ"].shape[0])
v, n = vol(); run(v, mode="last")
s = v.sweeps[0]
check("last keeps the latest rays", s.fields["DBZ"][-1, 0] == n - 1 and s.fields["DBZ"][0, 0] > 0 and ov.rotation(s.azimuth)[0][-1] <= 360.5)
v, n = vol(); st = run(v, mode="split")
check("split makes a second sweep", len(v.sweeps) == 2 and len(v.sweeps[0].azimuth) + len(v.sweeps[1].azimuth) == n, [len(x.azimuth) for x in v.sweeps])
check("split second sweep holds the later rays", v.sweeps[1].fields["DBZ"][0, 0] == len(v.sweeps[0].azimuth) and v.sweeps[1].fixed_angle == 2.0)
v, n = vol(total=300.0); run(v, mode="first")
check("a sweep under 360 degrees is untouched", len(v.sweeps[0].azimuth) == n and len(v.sweeps) == 1)
v, n = vol(total=362.0); run(v, mode="first", margin_deg=5.0)
check("margin_deg tolerates a small overshoot", len(v.sweeps[0].azimuth) == n)
v, n = vol(direction=-1); run(v, mode="first")
check("counter-clockwise sweeps work", ov.rotation(v.sweeps[0].azimuth)[0][-1] <= 360.0 and len(v.sweeps[0].azimuth) < n)
for bad in ({"mode": "mean"}, {"margin_deg": -1}, {"margin_deg": 400}):
    try:
        gr.validate_recipe({"steps": [dict({"op": "overlap"}, **bad)]}); check("rejects %r" % bad, False)
    except gr.RecipeError:
        check("rejects %r" % bad, True)
check("works in a recipe with other steps", gr.check_fields(["DBZ"], gr.validate_recipe({"steps": [{"op": "overlap"}, {"op": "copy", "field": "DBZ", "out": "X"}]})["steps"]) == ["DBZ", "X"])
_fs = ["/x/cfrad.20130519_233137_AIR_v18_s%d.nc" % i for i in range(3)] + ["/x/cfrad.20130519_233137_AIR_v19_s0.nc", "/x/o.nc"]
check("cfradial per-sweep files grouped by volume", [len(x) for x in gr.group_inputs(_fs)] == [3, 1, 1])
print("ALL PASSED" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
