# SPDX-License-Identifier: GPL-2.0-only
"""Multi-condition clutter mask (edit/clutter.py) and the clutter_mask recipe step.
Run from GURTv4/:  GURT_NO_NATIVE=1 python tests/test_clutter.py"""
import os, sys
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path[:0] = [ROOT, os.path.join(ROOT, "gui")]
os.environ.setdefault("GURT_NO_NATIVE", "1")
from edit import clutter as cl
import gurt_recipe as gr
from gurt_core import RadarVolume, SweepData

fails = 0
def check(name, ok, extra=""):
    global fails
    fails += 0 if ok else 1
    print(("PASS " if ok else "FAIL ") + name, extra if not ok else "")

nr, ng = 10, 8
vel = np.array([[0.2, 0.5, 5.0, -0.3, 8.0, 0.0, -0.9, 3.0]] * nr, "float32")
dbz = np.array([[40, 10, 50, 36, 20, 35, np.nan, 60]] * nr, "float32")
sw = SweepData(); sw.azimuth = np.arange(nr) * 36.0; sw.elevation = np.full(nr, 0.5); sw.ranges = np.arange(ng) * 250.0 + 250.0
sw.fields = {"VEL": np.ma.masked_array(vel.copy(), mask=np.zeros((nr, ng), bool)), "DBZ": np.ma.masked_invalid(dbz.copy())}
conds = [{"by": "VEL", "condition": "between", "value": -1, "value2": 1}, {"by": "DBZ", "condition": ">=", "value": 35}]

m = cl.clutter_mask(sw, conds, "and")
# gates 0 (0.2, 40) 3 (-0.3, 36) 5 (0.0, 35) match; gate 6 has |v|<1 but DBZ missing -> no match; gate 1 low dbz
check("AND = both tests", list(np.nonzero(m[0])[0]) == [0, 3, 5], str(np.nonzero(m[0])[0]))
check("missing test field never matches", not m[:, 6].any())
mo = cl.clutter_mask(sw, conds, "or")
check("OR = either test", list(np.nonzero(mo[0])[0]) == [0, 1, 2, 3, 5, 6, 7], str(np.nonzero(mo[0])[0]))
reg = np.zeros((nr, ng), bool); reg[:3] = True
check("region limits it", cl.clutter_mask(sw, conds, "and", reg)[3:].sum() == 0 and cl.clutter_mask(sw, conds, "and", reg)[:3].any())
new, n = cl.apply_mask(sw.fields["VEL"], m)
check("apply deletes exactly the masked gates, input untouched", n == 3 * nr and np.ma.getmaskarray(new).sum() == 3 * nr
      and not np.ma.getmaskarray(sw.fields["VEL"]).any())
check("'nan' test matches missing gates", cl.condition_mask(sw, {"by": "DBZ", "condition": "nan"})[:, 6].all())
for bad in ([], [{"by": "NOPE", "condition": ">", "value": 1}], [{"by": "VEL", "condition": "??"}]):
    try:
        cl.clutter_mask(sw, bad, "and"); check("rejects bad conditions", False)
    except ValueError:
        check("rejects bad conditions", True)
try:
    cl.clutter_mask(sw, conds, "xor"); check("rejects bad combine", False)
except ValueError:
    check("rejects bad combine", True)
c, t = cl.ground_clutter_preset(["VEL", "DBZ", "WIDTH"])
check("preset = solo3 example", t == ["VEL", "DBZ"] and c[0]["value2"] == 1.0 and c[1]["value"] == 35.0)
try:
    cl.ground_clutter_preset(["VEL"]); check("preset needs both fields", False)
except ValueError:
    check("preset needs both fields", True)

# recipe step, run on a volume; also checks the multi-field pattern (one step per target)
vol = RadarVolume(); vol.sweeps = [sw]; vol.field_names = ["VEL", "DBZ"]
rec = gr.validate_recipe(gr.new_recipe([
    {"op": "clutter_mask", "field": "VEL", "conditions": conds, "combine": "and", "out": "VEL_c"},
    {"op": "clutter_mask", "field": "DBZ", "conditions": conds, "combine": "and", "out": "DBZ_c"}]))
stats = gr.run_steps(vol, rec["steps"])
check("recipe: both targets cleaned identically", np.array_equal(np.ma.getmaskarray(sw.fields["VEL_c"])[:, :6], np.ma.getmaskarray(sw.fields["DBZ_c"])[:, :6])
      and [s["gates"] for s in stats][0] == 3 * nr)
check("recipe describes itself", "VEL between" in gr.describe_step(rec["steps"][0]) and "AND" in gr.describe_step(rec["steps"][0]))
for bad, msg in [({"op": "clutter_mask", "field": "VEL", "conditions": []}, "conditions"),
                 ({"op": "clutter_mask", "field": "VEL", "conditions": [{"by": "DBZ", "condition": "~"}]}, "condition 1"),
                 ({"op": "clutter_mask", "field": "VEL", "conditions": conds, "combine": "xor"}, "combine"),
                 ({"op": "clutter_mask", "field": "VEL", "conditions": [{"by": "DBZ", "condition": ">", "value": "x"}]}, "number")]:
    try:
        gr.validate_recipe(gr.new_recipe([bad])); check("rejects " + msg, False)
    except gr.RecipeError as e:
        check("rejects " + msg, msg in str(e), str(e))
try:
    gr.check_fields(["VEL"], gr.validate_recipe(gr.new_recipe([{"op": "clutter_mask", "field": "VEL", "conditions": conds}]))["steps"])
    check("field check sees a missing condition field", False)
except gr.RecipeError as e:
    check("field check sees a missing condition field", "DBZ" in str(e), str(e))
# multi-field in place: both fields cleaned from the ORIGINAL mask (tests on VEL still work after VEL is cleaned)
sw.fields = {"VEL": np.ma.masked_array(vel.copy(), mask=np.zeros((nr, ng), bool)), "DBZ": np.ma.masked_invalid(dbz.copy())}
rec = gr.validate_recipe(gr.new_recipe([{"op": "clutter_mask", "field": "VEL", "also": ["DBZ"], "conditions": conds}]))
gr.run_steps(vol, rec["steps"])
check("also: VEL and DBZ cleaned in place with the same mask", list(np.nonzero(np.ma.getmaskarray(sw.fields["VEL"])[0])[0]) == [0, 3, 5]
      and list(np.nonzero(np.ma.getmaskarray(sw.fields["DBZ"])[0])[0]) == [0, 3, 5, 6], str(np.nonzero(np.ma.getmaskarray(sw.fields["DBZ"])[0])[0]))
try:
    gr.validate_recipe(gr.new_recipe([{"op": "clutter_mask", "field": "VEL", "also": "DBZ", "conditions": conds}])); check("rejects bad also", False)
except gr.RecipeError:
    check("rejects bad also", True)
print("ALL PASSED" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
