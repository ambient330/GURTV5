"""Tests for region edits and suggested fixes (run: python3 tests/test_region_edit.py)."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import gurt_recipe as gr
from edit import region, suggest


class Obj:
    pass


def make():
    sw = Obj()
    sw.ranges = np.arange(500.0, 20000.0, 250.0)
    sw.azimuth = np.arange(0.0, 360.0, 1.0)
    sw.elevation = np.full(360, 0.5)
    sw.fixed_angle = 0.5
    sw.scan_type = "ppi"
    vel = np.tile(5 * np.sin(np.radians(sw.azimuth))[:, None], (1, sw.ranges.size)).astype("float32")
    truth = vel.copy()
    vel[100:106, 20:26] -= 30.0                                    # a folded block (Nyquist 15)
    far = vel.copy()
    sw.fields = {"VEL": np.ma.masked_invalid(vel)}
    vol = Obj()
    vol.sweeps = [sw]
    vol.field_names = ["VEL"]
    return vol, sw, truth


vol, sw, truth = make()
gx, gy = region.gate_xy(sw)
disc = region.region_mask(sw, {"disc": [6.0, -1.3, 1.0]})
assert disc.sum() > 10 and np.all(np.hypot(gx[disc] - 6.0, gy[disc] + 1.3) <= 1.0 + 1e-6)
poly = region.region_mask(sw, {"polygon": [[5, -3], [8, -3], [8, 1], [5, 1]]})
assert poly.sum() > 10 and np.all((gx[poly] >= 5) & (gx[poly] <= 8) & (gy[poly] >= -3) & (gy[poly] <= 1))
for bad in ({}, {"disc": [1, 2]}, {"disc": [0, 0, -1]}, {"polygon": [[0, 0], [1, 1]]}):
    try:
        region.check_region(bad)
        raise SystemExit(f"accepted bad region {bad}")
    except ValueError:
        pass
new, n = region.apply_region_edit(sw, sw.fields["VEL"], "delete", {"disc": [6.0, -1.3, 1.0]})
assert n > 0 and np.ma.getmaskarray(new)[disc].all() and not np.ma.getmaskarray(new)[~disc].any()
new, n = region.apply_region_edit(sw, sw.fields["VEL"], "unfold_center", {"disc": [6.0, -1.3, 2.0]}, nyquist=15.0, center=0.0)
assert n >= 36 and np.allclose(np.ma.filled(new, np.nan)[100:106, 20:26], truth[100:106, 20:26], atol=1e-3)
rec = gr.validate_recipe(gr.new_recipe([{"op": "region_edit", "field": "VEL", "mode": "unfold_local", "nyquist": 15.0,
                                         "region": {"disc": [6.0, -1.3, 2.0]}, "sweeps": "1"}]))
st = gr.run_steps(vol, rec["steps"])
assert st[0]["gates"] >= 36 and np.allclose(np.ma.filled(sw.fields["VEL"], np.nan)[100:106, 20:26], truth[100:106, 20:26], atol=1e-3)
assert "region_edit" in gr.describe_step(rec["steps"][0])
for bad in ({"mode": "nope"}, {"region": {"disc": [1, 2]}}):
    step = {"op": "region_edit", "field": "VEL", "mode": "delete", "region": {"disc": [0, 0, 1]}}
    step.update(bad)
    try:
        gr.validate_recipe(gr.new_recipe([step]))
        raise SystemExit(f"accepted bad step {bad}")
    except gr.RecipeError:
        pass
# --- suggestions find the folded block, and accepting one runs as a recipe step
vol, sw, truth = make()
sug = suggest.suggest_fixes(sw, "VEL", 15.0, kinds=("unfold",))        # the along-ray method
assert len(sug) == 1 and sug[0]["kind"] == "unfold" and sug[0]["gates"] == 36 and sug[0]["confidence"] > 0.8, sug
rec = gr.validate_recipe(gr.new_recipe([sug[0]["step"]]))
gr.run_steps(vol, rec["steps"])
assert np.allclose(np.ma.filled(sw.fields["VEL"], np.nan)[100:106, 20:26], truth[100:106, 20:26], atol=1e-3)
assert not suggest.suggest_fixes(sw, "VEL", 15.0, kinds=("unfold",))                                   # nothing left to suggest
# isolated speckle
dbz = np.full(sw.fields["VEL"].shape, 20.0, "float32")
m = np.ones(dbz.shape, bool)
m[10, 10] = False
m[200, 30] = False
sw.fields["DBZ"] = np.ma.masked_array(dbz, mask=m)
d = suggest.suggest_fixes(sw, "DBZ", None, kinds=("despeckle",), min_gates=1)
assert len(d) == 2 and all(x["kind"] == "despeckle" for x in d)
print("region_edit / suggest tests passed")
