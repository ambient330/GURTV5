# SPDX-License-Identifier: GPL-2.0-only
"""Recipe 'attenuation' step (ZH and ZDR correction from PHIDP). Run from GURTv4/:  python tests/test_recipe_attenuation.py"""
import os, sys
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path[:0] = [ROOT, os.path.join(ROOT, "gui")]
from gurt_core import RadarVolume, SweepData
import gurt_recipe as gr
from edit import attenuation as at

fails = 0
def check(name, ok, extra=""):
    global fails
    fails += 0 if ok else 1
    print(("PASS " if ok else "FAIL ") + name, extra if not ok else "")

gate = 150.0
rng_m = np.arange(0, 40000, gate); rk = rng_m / 1000.0
A_TRUE, B, GAM = 0.254, 0.78, 0.139
def truth(two_cells=False):
    z = np.where((rk > 8) & (rk < 30), 20 + 30 * np.exp(-0.5 * ((rk - 18) / 4) ** 2), -5.0)
    if two_cells:
        z = np.where((rk > 8) & (rk < 20), 20 + 30 * np.exp(-0.5 * ((rk - 14) / 3) ** 2), np.where((rk > 24) & (rk < 36), 30 + 15 * np.exp(-0.5 * ((rk - 30) / 3) ** 2), -5.0))
    rain = z > 10
    A = 1.367e-4 * (10 ** (z / 10)) ** B * rain
    return z, A, rain
def volume(two_cells=False, noise=3.0, rho=0.99, seed=2):
    R = np.random.default_rng(seed)
    z, A, rain = truth(two_cells)
    K = A / A_TRUE
    phi = 2 * np.cumsum(K) * gate / 1000 + 30
    zm = z - 2 * np.cumsum(A) * gate / 1000
    zdr_true = np.where(rain, 0.0, np.nan)
    zdm = zdr_true - 2 * np.cumsum(GAM * A) * gate / 1000
    NAZ = 12
    v = RadarVolume(); v.field_names = ["DBZ", "ZDR", "PHIDP", "RHOHV", "KDP"]
    s = SweepData(); s.azimuth = (np.arange(NAZ) * 30.0).astype("float32"); s.elevation = np.full(NAZ, 0.5, "float32")
    s.ranges = rng_m.astype("float32"); s.fixed_angle = 0.5
    mk = lambda a, m=None: np.ma.masked_array(a.astype("float32"), mask=np.zeros(a.shape, bool) if m is None else m)
    ph = (phi[None, :] + R.normal(0, noise, (NAZ, len(rk)))) % 360.0
    rhoa = np.full(ph.shape, rho)
    if two_cells:                                   # a gap of noise between the cells ends the first one
        gap = (rk > 20.5) & (rk < 23.5)
        ph[:, gap] = R.uniform(0, 360, (NAZ, int(gap.sum()))); rhoa[:, gap] = 0.3
    s.fields["DBZ"] = mk(np.tile(zm, (NAZ, 1)))
    s.fields["ZDR"] = mk(np.tile(np.where(rain, zdm, 0.0), (NAZ, 1)))
    s.fields["PHIDP"] = mk(ph)
    s.fields["RHOHV"] = mk(rhoa)
    s.fields["KDP"] = mk(np.tile(K, (NAZ, 1)))
    v.sweeps.append(s)
    return v, z, rain, zdr_true
def run(v, **kw):
    kw.setdefault("despeckle", False)                # the accuracy tests below are about the correction itself
    st = gr.validate_recipe({"steps": [dict({"op": "attenuation", "field": "DBZ", "phidp": "PHIDP", "zdr": "ZDR", "rhohv": "RHOHV"}, **kw)]})["steps"]
    gr.run_steps(v, st)
    return st

v, z, rain, zd0 = volume()
st = run(v)
check("default output names", "DBZ_AC" in v.field_names and "ZDR_AC" in v.field_names and gr.step_out_name(st[0]) == "DBZ_AC")
zc = np.ma.filled(v.sweeps[0].fields["DBZ_AC"], np.nan); zraw = np.ma.filled(v.sweeps[0].fields["DBZ"], np.nan)
m = np.broadcast_to(rain, zc.shape)
e_raw = np.mean((zraw - z)[m]); e_cor = np.mean((zc - z)[m])
check("ZH bias removed (|bias| < 1 dB from -5.7)", e_raw < -4 and abs(e_cor) < 1.0, (e_raw, e_cor))
check("ZH 90th percentile error under 3 dB (raw about 6-10)", np.percentile(np.abs((zc - z)[m]), 90) < 3.0, np.percentile(np.abs((zc - z)[m]), 90))
zdc = np.ma.filled(v.sweeps[0].fields["ZDR_AC"], np.nan)
check("ZDR corrected toward the intrinsic 0 dB", np.abs(np.nanmean(zdc[m])) < 0.15, np.nanmean(zdc[m]))
check("gates outside rain unchanged", np.allclose(zc[~m], zraw[~m]) or np.nanmax(np.abs((zc - zraw)[~m & (rk[None, :] < 8)])) == 0)
# alpha estimate and extra outputs
v2, *_ = volume(); run(v2, alpha_out="ALPHA", gamma_out="GAMMA", pia_out="PIA")
al = np.ma.filled(v2.sweeps[0].fields["ALPHA"], np.nan); pia = np.ma.filled(v2.sweeps[0].fields["PIA"], np.nan)
check("extra fields registered", all(n in v2.field_names for n in ("ALPHA", "GAMMA", "PIA")))
check("alpha near the truth (0.254 +- 0.04)", abs(np.nanmedian(al) - A_TRUE) < 0.04, np.nanmedian(al))
check("PIA near the true path attenuation", abs(np.nanmax(pia) - 2 * np.sum(truth()[1]) * gate / 1000) < 2.0, np.nanmax(pia))
# fixed-coefficient methods
v3, *_ = volume(); run(v3, method="zphi", alpha=0.254, gamma=0.139, d=1.0)
z3 = np.ma.filled(v3.sweeps[0].fields["DBZ_AC"], np.nan)
check("zphi with the true alpha", abs(np.mean((z3 - z)[m])) < 0.8, np.mean((z3 - z)[m]))
v4, *_ = volume(); run(v4, method="kdp", kdp="KDP", alpha=0.254, alpha_dp=0.139 * 0.254)
z4 = np.ma.filled(v4.sweeps[0].fields["DBZ_AC"], np.nan)
check("kdp method with the true alpha", abs(np.mean((z4 - z)[m])) < 0.5, np.mean((z4 - z)[m]))
# a wrong fixed alpha gives a worse answer than the self-consistent search
v5, *_ = volume(); run(v5, method="zphi", alpha=0.15)
z5 = np.ma.filled(v5.sweeps[0].fields["DBZ_AC"], np.nan)
check("self-consistent beats a poor fixed alpha", abs(np.mean((z5 - z)[m])) > abs(e_cor), (np.mean((z5 - z)[m]), e_cor))
# without ZDR, bands and options
v6, *_ = volume()
st6 = gr.validate_recipe({"steps": [{"op": "attenuation", "field": "DBZ", "phidp": "PHIDP"}]})["steps"]; gr.run_steps(v6, st6)
check("works with only ZH and PHIDP", "DBZ_AC" in v6.field_names and "ZDR_AC" not in v6.field_names)
for band in ("C", "S"):
    vb, *_ = volume(); run(vb, band=band)
    check("band " + band + " runs", np.ma.count(vb.sweeps[0].fields["DBZ_AC"]) > 0)
# two cells: the second is corrected for the first's attenuation too (carry)
v7, z7, rain7, _ = volume(two_cells=True); run(v7)
zc7 = np.ma.filled(v7.sweeps[0].fields["DBZ_AC"], np.nan); m7 = np.broadcast_to(rain7, zc7.shape)
far = m7 & (rk[None, :] > 24)
zraw7 = np.ma.filled(v7.sweeps[0].fields["DBZ"], np.nan)
check("two cells corrected (far cell bias < 1.5 dB from about -10)", abs(np.mean((zc7 - z7)[far])) < 1.5 and np.mean((zraw7 - z7)[far]) < -6, (np.mean((zc7 - z7)[far]), np.mean((zraw7 - z7)[far])))
v8, z8, rain8, _ = volume(two_cells=True); run(v8, carry=False)
zc8 = np.ma.filled(v8.sweeps[0].fields["DBZ_AC"], np.nan)
check("without carry the far cell keeps the first cell's attenuation", np.mean((zc8 - z7)[far]) < np.mean((zc7 - z7)[far]) - 2.0, (np.mean((zc8 - z7)[far]), np.mean((zc7 - z7)[far])))
# noise-only phase: nothing to correct
v9, *_ = volume()
s9 = v9.sweeps[0]; R = np.random.default_rng(1)
s9.fields["PHIDP"] = np.ma.masked_array(R.uniform(0, 360, s9.fields["PHIDP"].shape).astype("float32"), mask=np.zeros(s9.fields["PHIDP"].shape, bool))
s9.fields["RHOHV"] = np.ma.masked_array(np.full(s9.fields["PHIDP"].shape, 0.3, "float32"), mask=np.zeros(s9.fields["PHIDP"].shape, bool))
run(v9)
check("no coherent phase -> nearly unchanged", np.nanmax(np.abs(np.ma.filled(v9.sweeps[0].fields["DBZ_AC"], np.nan) - np.ma.filled(v9.sweeps[0].fields["DBZ"], np.nan))) < 1.0)
# masked ZH gates stay masked
v10, *_ = volume(); s10 = v10.sweeps[0]; mk = np.zeros(s10.fields["DBZ"].shape, bool); mk[:, 100:110] = True
s10.fields["DBZ"] = np.ma.masked_array(np.ma.getdata(s10.fields["DBZ"]), mask=mk); run(v10)
check("masked ZH stays masked", np.ma.getmaskarray(v10.sweeps[0].fields["DBZ_AC"])[:, 100:110].all())
# check_fields and validation
check("check_fields adds outputs", set(["DBZ_AC", "ZDR_AC", "P"]) <= set(gr.check_fields(["DBZ", "ZDR", "PHIDP"], gr.validate_recipe({"steps": [{"op": "attenuation", "field": "DBZ", "zdr": "ZDR", "pia_out": "P"}]})["steps"])))
for fl in (["DBZ"], ["DBZ", "PHIDP"]):
    try:
        gr.check_fields(fl, gr.validate_recipe({"steps": [{"op": "attenuation", "field": "DBZ", "zdr": "ZDR"}]})["steps"]); check("check_fields rejects missing fields %r" % fl, False)
    except gr.RecipeError:
        check("check_fields rejects missing fields %r" % fl, True)
for bad in ({"method": "x"}, {"band": "K"}, {"alpha": -1}, {"alpha_min": 0.3, "alpha_max": 0.2}, {"n_alpha": 0}, {"carry": 1}, {"out_zdr": "X"}, {"method": "kdp"}, {"dispersion_thresh": 2}, {"bogus": 1}):
    try:
        gr.validate_recipe({"steps": [dict({"op": "attenuation", "field": "DBZ"}, **bad)]}); check("rejects %r" % bad, False)
    except gr.RecipeError:
        check("rejects %r" % bad, True)
# zphi profile integrates to the requested total
ds = np.r_[0.0, np.full(99, 0.15)]; zb = (10 ** (np.linspace(30, 45, 100) / 10)) ** 0.78
A = at.zphi_profile(zb, ds, 40.0, 0.254, 0.78)
check("zphi profile: 2 int A = alpha dPhi", abs(2 * np.sum(0.5 * (A[1:] + A[:-1]) * 0.15) - 0.254 * 40.0) < 0.2, 2 * np.sum(0.5 * (A[1:] + A[:-1]) * 0.15))

vd, zt, rn, _ = volume()
sd = vd.sweeps[0]; R = np.random.default_rng(9)
junk = np.zeros(sd.fields["DBZ"].shape, bool)
junk[:, 5:7] = False
# add isolated speckle gates in the clear-air part: a few strong, isolated ZH' values with coherent phase (they pass the cell test)
vals = np.ma.getdata(sd.fields["DBZ"]).copy(); spk = (R.random(vals.shape) < 0.08) & (rk[None, :] > 31)
vals[spk] = 25.0
clear = (rk[None, :] > 31) & ~spk                      # clear air is masked, as in real data; only the speckles are good
clear = np.broadcast_to(clear, vals.shape)
sd.fields["DBZ"] = np.ma.masked_array(vals, mask=clear)
vk, *_ = (volume(), )[0:1]
vv = vd
run(vv, despeckle=False)
n_off = np.ma.count(vv.sweeps[0].fields["DBZ_AC"])
vd2, *_ = volume(); s2 = vd2.sweeps[0]; s2.fields["DBZ"] = np.ma.masked_array(vals, mask=clear)
run(vd2, despeckle=True)
n_on = np.ma.count(vd2.sweeps[0].fields["DBZ_AC"])
check("despeckle removes isolated gates from DBZ_AC", n_on < n_off and spk.sum() > 20, (n_on, n_off))
check("ZDR_AC and extras follow the DBZ_AC removals", not (np.ma.getmaskarray(vd2.sweeps[0].fields["DBZ_AC"]) & ~np.ma.getmaskarray(vd2.sweeps[0].fields["ZDR_AC"])).any())
check("despeckle keeps the rain core", np.ma.count(vd2.sweeps[0].fields["DBZ_AC"][:, (rk > 10) & (rk < 28)]) > 0.95 * np.ma.count(vv.sweeps[0].fields["DBZ_AC"][:, (rk > 10) & (rk < 28)]))
st = gr.validate_recipe({"steps": [{"op": "attenuation", "field": "DBZ"}]})["steps"][0]
check("despeckle is on by default", st["despeckle"] is True and st["despeckle_radius"] == 2 and st["despeckle_min_good"] == 10)
for bad in ({"despeckle": 1}, {"despeckle_radius": 0}, {"despeckle_min_good": -1}):
    try:
        gr.validate_recipe({"steps": [dict({"op": "attenuation", "field": "DBZ"}, **bad)]}); check("rejects %r" % bad, False)
    except gr.RecipeError:
        check("rejects %r" % bad, True)

vw, zw, rw, _ = volume(); sw_ = vw.sweeps[0]
vals = np.ma.getdata(sw_.fields["DBZ"]).copy(); vals[:, (rk > 29.5) & (rk < 33)] = 4.0       # weak gates right behind the cell
sw_.fields["DBZ"] = np.ma.masked_array(vals, mask=np.zeros(vals.shape, bool))
run(vw, despeckle=False)
rim = np.ma.getmaskarray(vw.sweeps[0].fields["DBZ_AC"])[:, (rk > 30.5) & (rk < 33)]
check("weak gates behind > 3 dB of attenuation are deleted", rim.all())
vw2, *_ = volume(); sw2 = vw2.sweeps[0]; sw2.fields["DBZ"] = np.ma.masked_array(vals, mask=np.zeros(vals.shape, bool))
run(vw2, despeckle=False, weak_pia_db=None)
check("weak_pia_db null keeps them uncorrected", not np.ma.getmaskarray(vw2.sweeps[0].fields["DBZ_AC"])[:, (rk > 30.5) & (rk < 33)].any())
vw3, *_ = volume(); vals3 = vals.copy(); vals3[:, (rk > 1) & (rk < 4)] = 4.0; vw3.sweeps[0].fields["DBZ"] = np.ma.masked_array(vals3, mask=np.zeros(vals3.shape, bool))
run(vw3, despeckle=False)
check("weak gates with little attenuation in front are kept", not np.ma.getmaskarray(vw3.sweeps[0].fields["DBZ_AC"])[:, (rk > 1) & (rk < 4)].any())
try:
    gr.validate_recipe({"steps": [{"op": "attenuation", "field": "DBZ", "weak_pia_db": -1}]}); check("rejects negative weak_pia_db", False)
except gr.RecipeError:
    check("rejects negative weak_pia_db", True)
def noisy(sm):
    v, *_ = volume(noise=6.0)
    f = v.sweeps[0].fields["ZDR"]
    f = np.ma.masked_array(np.ma.getdata(f) + np.random.default_rng(5).normal(0, 0.6, f.shape).astype("float32"), mask=np.ma.getmaskarray(f))
    v.sweeps[0].fields["ZDR"] = f
    run(v, despeckle=False, smooth_rays=sm)
    return v, np.ma.filled((v.sweeps[0].fields["ZDR_AC"] - f).astype(float), np.nan)
vs1, c1 = noisy(0); vs2, c2 = noisy(5)
sel = (rk > 20) & (rk < 28)
sd1 = np.nanmean(np.nanstd(c1[:, sel], axis=0)); sd2 = np.nanmean(np.nanstd(c2[:, sel], axis=0))
check("smooth_rays reduces the ray-to-ray spread of the ZDR correction", sd2 < sd1, (sd1, sd2))
check("smooth_rays keeps the correction", abs(np.nanmean(c2[:, sel]) - np.nanmean(c1[:, sel])) < 0.3 and np.isfinite(c2[:, sel]).mean() > 0.9)
for bad in (1, 2, -1, 2.5):
    try:
        gr.validate_recipe({"steps": [{"op": "attenuation", "field": "DBZ", "smooth_rays": bad}]}); check("rejects smooth_rays %r" % bad, False)
    except gr.RecipeError:
        check("rejects smooth_rays %r" % bad, True)
print("ALL PASSED" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
