# SPDX-License-Identifier: GPL-2.0-only
"""unfold options: az_rays (azimuthal reference), shear_aware, protect windows, and the recipe step that carries them."""
import csv, os, sys, tempfile, types
import numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [ROOT, os.path.join(ROOT, "gui")]
import gurt_recipe as gr
from edit.unfold import unfold_field, protect_mask

fails = []
def check(name, ok, extra=""):
    print(("PASS " if ok else "FAIL ") + name + ((" - " + str(extra)) if extra and not ok else ""))
    if not ok:
        fails.append(name)

# smooth field with strong folding everywhere: plain along-ray BB has no seed and propagates errors
nr, ng, nq = 360, 200, 15.0
az = np.arange(nr, dtype=float)
true = 25 * np.sin(np.radians(az))[:, None] * np.ones((1, ng)) + 5 * np.sin(np.arange(ng) / 20.0)[None, :]
alias = ((true + nq) % (2 * nq)) - nq
mk = lambda: np.ma.masked_array(alias.astype("float32"))
bad = lambda kw: int((np.abs(np.ma.filled(unfold_field(mk(), nq, 2, 0.8, **kw)[0], np.nan) - true) > 1).sum())
b0, b1 = bad({}), bad({"az_rays": 2})
check("az_rays fixes what along-ray BB gets wrong", b1 == 0 and b0 > 1000, (b0, b1))
check("shear_aware keeps that", bad({"az_rays": 2, "shear_aware": True}) == 0)
check("defaults unchanged by the new arguments", np.array_equal(
    np.ma.filled(unfold_field(mk(), nq, 2, 0.8)[0], np.nan), np.ma.filled(unfold_field(mk(), nq, 2, 0.8, az_rays=0, shear_aware=False)[0], np.nan), equal_nan=True))

# protect: gates in the window are never changed, others still are
rng_m = np.arange(2000.0, 8000.0, 150.0)
sw = types.SimpleNamespace(azimuth=np.arange(0, 360, 6.0), ranges=rng_m)
al = np.ma.masked_array(np.random.RandomState(3).uniform(-14, 14, (60, rng_m.size)).astype("float32"))
al[10:20, 5:15] += 2 * nq                                   # a folded block
pm = protect_mask(sw, [(0.0, 5.0)], 1.5)
out, n = unfold_field(al.copy(), nq, 2, 0.8, az_rays=2, protect=pm)
same = np.ma.filled(out, np.nan)[pm] == np.ma.filled(al, np.nan)[pm]
check("protect mask is non-empty and not everything", 0 < pm.sum() < pm.size, int(pm.sum()))
check("protected gates unchanged", bool(np.all(same | np.isnan(np.ma.filled(al, np.nan)[pm]))))
out_free, n_free = unfold_field(al.copy(), nq, 2, 0.8, az_rays=2)
check("without protect more gates change", n_free >= n)

# recipe step
rec = gr.validate_recipe({"steps": [{"op": "unfold", "field": "VE", "az_rays": 2, "shear_aware": True}]})
st = rec["steps"][0]
check("recipe defaults", st["az_rays"] == 2 and st["shear_aware"] is True and st["radius"] == 2)
check("recipe default off", gr.validate_recipe({"steps": [{"op": "unfold", "field": "VE"}]})["steps"][0]["az_rays"] == 0)
for badstep in ({"az_rays": -1}, {"az_rays": 1.5}, {"shear_aware": "yes", "az_rays": 1}, {"shear_aware": True}):
    try:
        gr.validate_recipe({"steps": [dict({"op": "unfold", "field": "VE"}, **badstep)]}); check("rejects %s" % badstep, False)
    except gr.RecipeError:
        check("rejects %s" % badstep, True)
check("describe mentions az_rays", "az_rays=2" in gr.describe_step(st))
vol = types.SimpleNamespace(sweeps=[types.SimpleNamespace(azimuth=az, ranges=np.arange(ng) * 150.0 + 1000.0, elevation=np.full(nr, 0.5), fixed_angle=0.5,
                                                          fields={"VE": mk()}, scan_type="ppi", instrument_parameters={"nyquist_velocity": {"data": np.array([nq])}})],
                            field_names=["VE"], latitude=35.0, longitude=-97.0, source_path="a.nc", scan_time=None, instrument_parameters=None)
gr.run_steps(vol, rec["steps"])
check("recipe step unfolds with az_rays", int((np.abs(np.ma.filled(vol.sweeps[0].fields["VE"], np.nan) - true) > 1).sum()) == 0)

if "protect_track" in gr.OPS["unfold"][1]:
    cols = ["Track", "File", "Sweep", "Field", "UnixEpochTime(s)", "AzimuthAngle(deg)", "ElevationAng(deg)", "Range(m)",
            "GateLat(deg)", "GateLon(deg)", "TransSpeed(m/s)", "TransDirect(deg)"]
    with tempfile.TemporaryDirectory() as d:
        tp = os.path.join(d, "t.csv")
        with open(tp, "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(cols)
            w.writerow([1, "a.nc", 0, "VE", 1000, 90.0, 0.5, 3000.0, 35.0, -97.0, 0.0, 0.0])   # center 3 km east
        st2 = gr.validate_recipe({"steps": [{"op": "unfold", "field": "VE", "protect_track": tp, "protect_km": 1.0}]})["steps"][0]
        sw2 = types.SimpleNamespace(azimuth=az, ranges=np.arange(ng) * 150.0 + 1000.0, elevation=np.full(nr, 0.5), fixed_angle=0.5,
                                    fields={"VE": mk()}, scan_type="ppi", instrument_parameters={"nyquist_velocity": {"data": np.array([nq])}})
        vol2 = types.SimpleNamespace(sweeps=[sw2], field_names=["VE"], latitude=35.0, longitude=-97.0, source_path="a.nc", scan_time=None,
                                     instrument_parameters=None)
        before = np.ma.filled(sw2.fields["VE"], np.nan).copy()
        gr.run_steps(vol2, [st2])
        after = np.ma.filled(vol2.sweeps[0].fields["VE"], np.nan)
        pm2 = protect_mask(sw2, [(3.0, 0.0)], 1.0)
        check("protect_track window found and protected", pm2.sum() > 0 and np.array_equal(after[pm2], before[pm2], equal_nan=True), int(pm2.sum()))
        check("outside the window still unfolded", not np.array_equal(after[~pm2], before[~pm2], equal_nan=True))
        try:
            gr.validate_recipe({"steps": [{"op": "unfold", "field": "VE", "protect_km": -1}]}); check("rejects protect_km -1", False)
        except gr.RecipeError:
            check("rejects protect_km -1", True)

print("ALL PASS" if not fails else "FAILED: %s" % fails)
sys.exit(1 if fails else 0)
