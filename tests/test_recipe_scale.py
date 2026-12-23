# SPDX-License-Identifier: GPL-2.0-only
"""Recipe 'scale' step (sign flip of a velocity field). Run from GURTv4/:  python tests/test_recipe_scale.py"""
import os, sys, json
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

rng = np.random.default_rng(3)
def vol(nsw=3):
    v = RadarVolume(); v.field_names = ["VE-edit", "DBZ"]
    for k in range(nsw):
        s = SweepData(); n, g = 60, 80
        s.azimuth = (np.arange(n) * 6.0).astype("float32"); s.elevation = np.full(n, 1.0 + k, "float32")
        s.ranges = (100.0 + np.arange(g) * 50.0).astype("float32"); s.fixed_angle = 1.0 + k
        a = rng.uniform(-60, 60, (n, g)); a[5:9, 10:20] = 0.0
        s.fields["VE-edit"] = np.ma.masked_array(a.astype("float32"), mask=rng.random((n, g)) < 0.2)
        s.fields["DBZ"] = np.ma.masked_array(rng.uniform(0, 50, (n, g)).astype("float32"), mask=np.zeros((n, g), bool))
        v.sweeps.append(s)
    return v

# example recipe validates and is a pure sign flip
rec = gr.load_recipe(os.path.join(ROOT, "examples", "flip_sign.json"))
check("example recipe validates", rec["steps"][0]["op"] == "scale" and rec["steps"][0]["scale"] == -1)

v = vol(); before = [s.fields["VE-edit"].copy() for s in v.sweeps]
stats = gr.run_steps(v, rec["steps"])
check("runs on every sweep", stats[0]["sweeps"] == 3)
ok = True
for s, b in zip(v.sweeps, before):
    o = s.fields["VE-edit-flip"]
    ok &= np.array_equal(np.ma.getmaskarray(o), np.ma.getmaskarray(b))
    ok &= np.array_equal(np.ma.filled(o, 0), -np.ma.filled(b, 0))
    ok &= np.array_equal(np.ma.getdata(s.fields["VE-edit"]), np.ma.getdata(b))      # source untouched
    ok &= np.array_equal(np.ma.getmaskarray(s.fields["VE-edit"]), np.ma.getmaskarray(b))
check("exact sign flip, same mask, source untouched", ok)
check("new field registered", "VE-edit-flip" in v.field_names)

# in place, twice = identity
v = vol(); before = [s.fields["VE-edit"].copy() for s in v.sweeps]
st = [{"op": "scale", "field": "VE-edit", "scale": -1.0, "offset": 0.0, "out": None}] * 2
gr.run_steps(v, gr.validate_recipe({"steps": st})["steps"])
check("two flips restore the data", all(np.array_equal(np.ma.filled(s.fields["VE-edit"], 9), np.ma.filled(b, 9)) for s, b in zip(v.sweeps, before)))

# scale + offset
v = vol(1); b = v.sweeps[0].fields["VE-edit"].copy()
gr.run_steps(v, gr.validate_recipe({"steps": [{"op": "scale", "field": "VE-edit", "scale": 0.5, "offset": 2.0}]})["steps"])
check("scale and offset", np.allclose(np.ma.filled(v.sweeps[0].fields["VE-edit"], 0), np.ma.filled(b, 0) * 0.5 + np.where(np.ma.getmaskarray(b), 0, 2.0), atol=1e-5))

# validation
for bad in ({"scale": "x"}, {"scale": float("nan")}, {"offset": True}, {"bogus": 1}):
    try:
        gr.validate_recipe({"steps": [dict({"op": "scale", "field": "VE-edit"}, **bad)]}); check("rejects %r" % bad, False)
    except gr.RecipeError:
        check("rejects %r" % bad, True)
check("describe_step", "scale VE-edit" in gr.describe_step(gr.validate_recipe({"steps": [{"op": "scale", "field": "VE-edit", "scale": -1}]})["steps"][0]))
print("ALL PASSED" if not fails else "%d FAILED" % fails); sys.exit(1 if fails else 0)
