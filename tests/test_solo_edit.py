# SPDX-License-Identifier: GPL-2.0-only
"""gui/solo_edit.py logic (no Tk). Run from GURTv4/:  GURT_NO_NATIVE=1 python tests/test_solo_edit.py"""
import os, sys
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path[:0] = [ROOT, os.path.join(ROOT, "gui")]
os.environ.setdefault("GURT_NO_NATIVE", "1")
import solo_edit as se
import gurt_recipe as gr
from gurt_core import RadarVolume, SweepData

fails = 0
def check(name, ok, extra=""):
    global fails
    fails += 0 if ok else 1
    print(("PASS " if ok else "FAIL ") + name, extra if not ok else "")

nr, ng = 36, 60
sw = SweepData(); sw.azimuth = np.arange(nr) * 10.0; sw.elevation = np.full(nr, 0.5)
sw.ranges = np.arange(ng) * 250.0 + 250.0
sw.fields = {"VEL": np.ma.masked_array(np.full((nr, ng), 5.0, "float32"), mask=np.zeros((nr, ng), bool)),
             "DBZ": np.ma.masked_array(np.tile(np.linspace(-10, 50, ng, dtype="float32"), (nr, 1)), mask=np.zeros((nr, ng), bool))}
vol = RadarVolume(); vol.sweeps = [sw]; vol.field_names = ["VEL", "DBZ"]

p = se.parse_params("remove_ring", {"start_km": "3", "end_km": ""})
check("parse: optional blank -> None", p == {"start_km": 3.0, "end_km": None})
try:
    se.parse_params("remove_surface", {"altitude_m": "", "beamwidth": "1", "gate_shift": "0"}); ok = False
except ValueError as e:
    ok = "required" in str(e)
check("parse: missing required value is reported", ok)

new, n = se.compute(vol, sw, "VEL", "remove_ring", p)
gone = se.removed_mask(sw.fields["VEL"], new)
check("ring preview mask = removed gates", gone.sum() == n == (sw.ranges >= 3000).sum() * nr)

try:
    import tkinter  # noqa
    HAVE_TK = True
except ImportError:
    HAVE_TK = False
    print("SKIP boundary-region checks (needs tkinter via gui/brushes.py; run with python3.12 under xvfb)")
poly = [(-4, -4), (4, -4), (4, 4), (-4, 4)]                     # a 8 km square around the radar
if HAVE_TK:
    reg = se.region_mask(sw, poly)
    check("boundary region is a proper subset", 0 < reg.sum() < reg.size)
    new_b, nb = se.compute(vol, sw, "VEL", "remove_ring", {"start_km": 0.0, "end_km": None}, reg)
    check("edit inside boundary touches only region gates", nb == reg.sum() and not (se.removed_mask(sw.fields["VEL"], new_b) & ~reg).any())

    p = se.parse_params("gatefilter", {"by": "DBZ", "condition": "<", "value": "20", "value2": "0"})
    new_g, ng_ = se.compute(vol, sw, "VEL", "gatefilter", p)
    check("gatefilter preview count", ng_ == int((sw.fields["DBZ"].data[0] < 20).sum()) * nr)
    new_g2, ng2 = se.compute(vol, sw, "VEL", "gatefilter", p, reg)
    check("gatefilter respects the boundary", ng2 < ng_ and ng2 > 0)

p = se.parse_params("remove_storm_motion", {"from_deg": "270", "speed": "10"})
new_s, ns = se.compute(vol, sw, "VEL", "remove_storm_motion", p)
check("storm motion: nothing deleted, mean shift reported", se.removed_mask(sw.fields["VEL"], new_s).sum() == 0
      and abs(se.mean_shift(sw.fields["VEL"], new_s)) < 10.01)

# the GUI step equals the recipe step on the same data
for op, texts in [("remove_ring", {"start_km": "2", "end_km": "5"}),
                  ("remove_storm_motion", {"from_deg": "90", "speed": "7"}),
                  ("remove_aircraft_motion", {"velocity": "12", "nyquist": "10"})]:
    p = se.parse_params(op, texts)
    a, _ = se.compute(vol, sw, "VEL", op, p)
    step = gr.validate_recipe(gr.new_recipe([se.recipe_step(op, "VEL", p, "X")]))["steps"][0]
    b, _ = gr._apply_step(vol, sw, step)
    check(f"{op}: GUI result == recipe result", np.allclose(np.ma.filled(a, -999), np.ma.filled(b, -999), atol=1e-4))
p = se.parse_params("gatefilter", {"by": "DBZ", "condition": ">=", "value": "30", "value2": "0"})
step = gr.validate_recipe(gr.new_recipe([se.recipe_step("gatefilter", "VEL", p, None)]))["steps"][0]
a, _ = se.compute(vol, sw, "VEL", "gatefilter", p); b, _ = gr._apply_step(vol, sw, step)
check("gatefilter: GUI result == recipe result", np.array_equal(np.ma.getmaskarray(a), np.ma.getmaskarray(b)))
print("ALL PASSED" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
