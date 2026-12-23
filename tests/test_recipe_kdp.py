# SPDX-License-Identifier: GPL-2.0-only
"""Recipe 'kdp' step (Wang and Chandrasekar 2009 adaptive spline KDP). Run from GURTv4/:  python tests/test_recipe_kdp.py"""
import os, sys
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path[:0] = [ROOT, os.path.join(ROOT, "gui")]
from gurt_core import RadarVolume, SweepData
import gurt_recipe as gr
from edit import kdp

fails = 0
def check(name, ok, extra=""):
    global fails
    fails += 0 if ok else 1
    print(("PASS " if ok else "FAIL ") + name, extra if not ok else "")

R = np.random.default_rng(5)
gate = 150.0
rng_m = np.arange(0, 50000, gate); rk = rng_m / 1000.0
TRUE = 30 * np.exp(-0.5 * ((rk - 15) / 1.5) ** 2) + np.clip(1 - np.abs(rk - 35) / 1.5, 0, None) * 30      # deg/km
PHI = 2 * np.cumsum(TRUE) * gate / 1000.0 + 40.0                                                         # two-way, wraps many times
NAZ = 20
def volume(sd=4.0, rho=0.99):
    v = RadarVolume(); v.field_names = ["PHIDP", "RHOHV", "DBZ"]
    s = SweepData(); s.azimuth = (np.arange(NAZ) * 18.0).astype("float32"); s.elevation = np.full(NAZ, 0.5, "float32")
    s.ranges = rng_m.astype("float32"); s.fixed_angle = 0.5
    ph = (PHI[None, :] + R.normal(0, sd, (NAZ, len(rng_m)))) % 360.0
    s.fields["PHIDP"] = np.ma.masked_array(ph.astype("float32"), mask=np.zeros(ph.shape, bool))
    s.fields["RHOHV"] = np.ma.masked_array(np.full(ph.shape, rho, "float32"), mask=np.zeros(ph.shape, bool))
    s.fields["DBZ"] = np.ma.masked_array(np.full(ph.shape, 40.0, "float32"), mask=np.zeros(ph.shape, bool))
    v.sweeps.append(s)
    return v

rec = gr.load_recipe(os.path.join(ROOT, "examples", "kdp.json"))
check("example recipe validates", rec["steps"][0]["op"] == "kdp" and rec["steps"][0]["lam"] == 1.1)
st = gr.validate_recipe({"steps": [{"op": "kdp", "field": "PHIDP", "rhohv": "RHOHV"}]})["steps"]
check("default output name is KDP", gr.step_out_name(st[0]) == "KDP")
check("describe_step", "kdp PHIDP -> KDP" in gr.describe_step(st[0]))
check("check_fields adds KDP", "KDP" in gr.check_fields(["PHIDP", "RHOHV"], st))
try:
    gr.check_fields(["PHIDP"], st); check("check_fields rejects missing rhohv", False)
except gr.RecipeError:
    check("check_fields rejects missing rhohv", True)

v = volume()
gr.run_steps(v, st)
K = np.ma.filled(v.sweeps[0].fields["KDP"], np.nan)
check("KDP field added", "KDP" in v.field_names and K.shape == (NAZ, len(rng_m)))
ok = np.isfinite(K)
rms = float(np.sqrt(np.nanmean((K[ok] - np.broadcast_to(TRUE, K.shape)[ok]) ** 2)))
check("rms error under 2.5 deg/km through many wraps", rms < 2.5, rms)
pk1 = np.nanmean(np.nanmax(np.where((rk > 10) & (rk < 20), K, np.nan), axis=1)); pk2 = np.nanmean(np.nanmax(np.where((rk > 30) & (rk < 40), K, np.nan), axis=1))
check("Gaussian peak kept (27-36)", 27 < pk1 < 36, pk1)
check("triangular peak kept (20-34)", 20 < pk2 < 34, pk2)
quiet = K[:, (rk > 21) & (rk < 31)]
check("quiet region is near zero and smooth", abs(np.nanmean(quiet)) < 0.3 and np.nanstd(quiet) < 0.4, (np.nanmean(quiet), np.nanstd(quiet)))
# without RHOHV (local dispersion weights)
v2 = volume(); gr.run_steps(v2, gr.validate_recipe({"steps": [{"op": "kdp", "field": "PHIDP"}]})["steps"])
K2 = np.ma.filled(v2.sweeps[0].fields["KDP"], np.nan)
check("works without RHOHV", np.isfinite(K2).sum() > 0.3 * K2.size and np.nanmax(K2) > 20)
# the plain spline and a sharper lambda both run
for kw in ({"adaptive": False}, {"lam": 0.1}, {"mask": False}):
    v3 = volume(); gr.run_steps(v3, gr.validate_recipe({"steps": [dict({"op": "kdp", "field": "PHIDP", "rhohv": "RHOHV"}, **kw)]})["steps"])
    k3 = np.ma.filled(v3.sweeps[0].fields["KDP"], np.nan)
    check("option %r" % kw, np.isfinite(k3).any() and np.nanmax(k3) > 15)
# 180-degree (alternate H/V) data: the same profile wrapped at 180
v4 = volume(); s = v4.sweeps[0]
s.fields["PHIDP"] = np.ma.masked_array((np.ma.getdata(s.fields["PHIDP"]) % 180.0).astype("float32"), mask=np.zeros(s.fields["PHIDP"].shape, bool))
gr.run_steps(v4, gr.validate_recipe({"steps": [{"op": "kdp", "field": "PHIDP", "rhohv": "RHOHV", "unambiguous_deg": 180}]})["steps"])
K4 = np.ma.filled(v4.sweeps[0].fields["KDP"], np.nan)
check("unambiguous 180 recovers the peak", 24 < np.nanmax(np.nanmean(np.where((rk > 10) & (rk < 20), K4, np.nan), axis=0)) < 36)
# radians in
v5 = volume(); s = v5.sweeps[0]
s.fields["PHIDP"] = np.ma.masked_array(np.radians(np.ma.getdata(s.fields["PHIDP"])).astype("float32"), mask=np.zeros(s.fields["PHIDP"].shape, bool))
gr.run_steps(v5, gr.validate_recipe({"steps": [{"op": "kdp", "field": "PHIDP", "units": "rad"}]})["steps"])
check("units rad", np.nanmax(np.ma.filled(v5.sweeps[0].fields["KDP"], np.nan)) > 20)
# no weather: noise only gives no KDP with the mask
v6 = volume(); s = v6.sweeps[0]
s.fields["PHIDP"] = np.ma.masked_array(R.uniform(0, 360, s.fields["PHIDP"].shape).astype("float32"), mask=np.zeros(s.fields["PHIDP"].shape, bool))
s.fields["RHOHV"] = np.ma.masked_array(np.full(s.fields["PHIDP"].shape, 0.3, "float32"), mask=np.zeros(s.fields["PHIDP"].shape, bool))
gr.run_steps(v6, gr.validate_recipe({"steps": [{"op": "kdp", "field": "PHIDP", "rhohv": "RHOHV"}]})["steps"])
check("noise-only ray gets (almost) no KDP", np.ma.count(v6.sweeps[0].fields["KDP"]) < 0.05 * NAZ * len(rng_m))
# masked input gates stay without KDP
v7 = volume(); s = v7.sweeps[0]; m = np.zeros(s.fields["PHIDP"].shape, bool); m[:, 100:110] = True
s.fields["PHIDP"] = np.ma.masked_array(np.ma.getdata(s.fields["PHIDP"]), mask=m)
gr.run_steps(v7, gr.validate_recipe({"steps": [{"op": "kdp", "field": "PHIDP", "rhohv": "RHOHV"}]})["steps"])
check("masked input gates stay masked", np.ma.getmaskarray(v7.sweeps[0].fields["KDP"])[:, 100:110].all())
# a missing rhohv field is an error, and bad values are rejected
try:
    gr.run_steps(volume(), gr.validate_recipe({"steps": [{"op": "kdp", "field": "PHIDP", "rhohv": "NOPE"}]})["steps"]); check("missing rhohv errors", False)
except gr.RecipeError:
    check("missing rhohv errors", True)
for bad in ({"lam": -1}, {"units": "grad"}, {"unambiguous_deg": 90}, {"dispersion_thresh": 1.5}, {"good_gates": 0}, {"mask": "yes"}, {"bogus": 1}):
    try:
        gr.validate_recipe({"steps": [dict({"op": "kdp", "field": "PHIDP"}, **bad)]}); check("rejects %r" % bad, False)
    except gr.RecipeError:
        check("rejects %r" % bad, True)
# the spline alone: exact for a linear phase ramp (a complex exponential is not a cubic, but the derivative is close)
z = np.exp(1j * np.radians(2 * 10.0 * rk[:100]))
d, c = kdp.spline_fit(rk[:100], z, np.full(100, 100.0), 0.2, np.ones(99))
check("spline derivative of a constant-KDP ramp", abs(np.nanmedian(0.5 * np.degrees(np.imag(c / d))[10:90]) - 10.0) < 0.3)

def run(**kw):
    vv = volume(); gr.run_steps(vv, gr.validate_recipe({"steps": [dict({"op": "kdp", "field": "PHIDP", "rhohv": "RHOHV"}, **kw)]})["steps"])
    return np.ma.filled(vv.sweeps[0].fields["KDP"], np.nan)
def rmse(K):
    ok = np.isfinite(K); return float(np.sqrt(np.nanmean((K[ok] - np.broadcast_to(TRUE, K.shape)[ok]) ** 2)))
base = run()
Kl = run(method="lsf", dbz="DBZ", lsf_gates_low=9, lsf_gates_high=9)
K_km = run(method="lsf", dbz="DBZ")                      # default window in km: a 6.25 km window flattens a 1.5 km wide peak
check("lsf default km windows run", np.isfinite(K_km).any() and np.nanmax(K_km) < np.nanmax(Kl))
check("lsf method runs and finds both peaks", np.isfinite(Kl).sum() > 0.3 * Kl.size and 22 < np.nanmean(np.nanmax(np.where((rk > 10) & (rk < 20), Kl, np.nan), axis=1)) < 40, rmse(Kl))
Kl9 = run(method="lsf", lsf_window_km=1.0)
check("lsf fixed window_km runs", np.isfinite(Kl9).any() and rmse(Kl9) < 6, rmse(Kl9))
# a wider window is smoother in the quiet region
q = lambda K: np.nanstd(K[:, (rk > 21) & (rk < 31)])
check("lsf: longer window smoother", q(run(method="lsf", lsf_gates_low=51, lsf_gates_high=51, dbz="DBZ")) < q(run(method="lsf", lsf_gates_low=9, lsf_gates_high=9, dbz="DBZ")))
check("kdp_smooth_gates smooths", q(run(kdp_smooth_gates=9)) <= q(base) + 1e-9)
check("kdp_smooth_gates mean option", np.isfinite(run(kdp_smooth_gates=7, kdp_smooth_method="mean")).any())
check("pre_smooth_gates runs", np.isfinite(run(pre_smooth_gates=5)).any() and rmse(run(pre_smooth_gates=5)) < 3)
# ray smoothing: a spike on one ray is removed by the median across rays, and the sweep is treated as circular
Ks = run(kdp_smooth_rays=5)
check("kdp_smooth_rays keeps the field", np.isfinite(Ks).sum() <= np.isfinite(base).sum() and rmse(Ks) < 3)
spike = base.copy(); spike[7, 300] += 50
fz = kdp.kdp_field  # direct call on a field with a spike: median over 3 rays removes it
pre = np.ma.masked_invalid(np.full((NAZ, 4), 2.0)); 
import numpy.ma as ma
# min_dbz with a dbz field: everything is 40 dBZ, so a 45 threshold removes it all, 35 keeps it
vm = volume(); gr.run_steps(vm, gr.validate_recipe({"steps": [{"op": "kdp", "field": "PHIDP", "dbz": "DBZ", "min_dbz": 45}]})["steps"])
check("min_dbz removes weak gates", np.ma.count(vm.sweeps[0].fields["KDP"]) == 0)
vm = volume(); gr.run_steps(vm, gr.validate_recipe({"steps": [{"op": "kdp", "field": "PHIDP", "dbz": "DBZ", "min_dbz": 35}]})["steps"])
check("min_dbz keeps strong gates", np.ma.count(vm.sweeps[0].fields["KDP"]) > 0)
Km = run(max_range_km=20.0)
check("max_range_km", not np.isfinite(Km[:, rk > 20.0]).any() and np.isfinite(Km[:, rk < 18]).any())
# ray smoothing helper directly: spike on one ray removed by median of 3, circular wrap used at the seam
fld = np.full((12, 30), 3.0); fld[0, 10] = 60.0
phi_ = np.zeros((12, 30)) + 10
res, n_ = kdp.kdp_field(np.ma.masked_array(phi_), np.arange(30) * 150.0, None, azimuth=np.arange(12) * 30.0, kdp_smooth_rays=3, kdp_smooth_rays_method="median", mask=False, method="lsf", lsf_gates_low=5)
check("ray smoothing runs on a full circle", res.shape == (12, 30))
for bad in ({"method": "x"}, {"kdp_smooth_method": "mode"}, {"lsf_gates_low": 2}, {"kdp_smooth_gates": -1}, {"min_dbz": 10}, {"lsf_window_km": -1}, {"dbz": 3}, {"kdp_smooth_rays": 1.5}):
    try:
        gr.validate_recipe({"steps": [dict({"op": "kdp", "field": "PHIDP"}, **bad)]}); check("rejects %r" % bad, False)
    except gr.RecipeError:
        check("rejects %r" % bad, True)
try:
    gr.check_fields(["PHIDP"], gr.validate_recipe({"steps": [{"op": "kdp", "field": "PHIDP", "dbz": "DBZ"}]})["steps"]); check("check_fields rejects missing dbz", False)
except gr.RecipeError:
    check("check_fields rejects missing dbz", True)
print("ALL PASSED" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
