"""Tests for the qc recipe step and the synthesized RHI."""
import os, sys, types
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import gurt_recipe as gr
from edit import rhi
from edit.qc import qc_sweep
from gurt_core import SweepData, RadarVolume

fails = 0
def check(name, ok, info=""):
    global fails
    print(("PASS " if ok else "FAIL ") + name, "" if ok else info)
    fails += 0 if ok else 1

def sweep(el, nr=60, ng=200, seed=0):
    rng = np.random.default_rng(seed)
    sw = SweepData()
    sw.azimuth = np.arange(nr) * (360.0 / nr)
    sw.elevation = np.full(nr, el)
    sw.ranges = 500.0 + np.arange(ng) * 250.0
    sw.fixed_angle = el
    dbz = np.full((nr, ng), 30.0, "float32")
    rho = np.full((nr, ng), 0.98, "float32")
    sw.fields = {"DBZ": np.ma.masked_invalid(dbz), "RHOHV": np.ma.masked_invalid(rho),
                 "SNR": np.ma.masked_invalid(np.full((nr, ng), 20.0, "float32"))}
    return sw

def volume(els=(0.5, 1.5, 3.0, 6.0)):
    v = RadarVolume(); v.sweeps = [sweep(e, seed=i) for i, e in enumerate(els)]
    v.field_names = ["DBZ", "RHOHV", "SNR"]
    return v

sw = sweep(0.5)
sw.fields["RHOHV"][10:20, 50:80] = 0.4                      # a clutter / bird patch
sw.fields["SNR"][30, 100] = -5.0
sw.fields["DBZ"][40, 120] = np.nan                           # missing in the reference: must not be counted
r = qc_sweep(sw, despeckle=False)
check("rhohv patch flagged", r["by"]["rhohv"] == 300, r)
check("low snr flagged", r["by"]["snr"] == 1, r)
check("patch deleted from every field", all(np.ma.getmaskarray(sw.fields[f])[10:20, 50:80].all() for f in sw.fields))
check("good gates kept", not np.ma.getmaskarray(sw.fields["DBZ"])[0, 0])
check("sqi skipped and reported", "sqi" in r["skipped"], r)
sw = sweep(0.5); sw.fields["DBZ"][25, 25] = 30.0; sw.fields["DBZ"] = np.ma.masked_array(sw.fields["DBZ"])
m = np.ma.getmaskarray(sw.fields["DBZ"]).copy(); m[:] = True; m[25, 25] = False; m[25, 26] = False
sw.fields["DBZ"] = np.ma.masked_array(np.ma.getdata(sw.fields["DBZ"]), mask=m)
r = qc_sweep(sw, rhohv_min=None, snr_min=None)
check("despeckle removes isolated gates", r["by"]["despeckle"] == 2, r)
sw = sweep(0.5); sw.fields["RHOHV"][:] = 0.5
r = qc_sweep(sw, fields=["DBZ"], despeckle=False)
check("only selected fields are cleaned", np.ma.getmaskarray(sw.fields["DBZ"]).all() and not np.ma.getmaskarray(sw.fields["SNR"]).any())
v = volume(); v.sweeps[0].fields["RHOHV"][:5] = 0.2
rec = gr.validate_recipe({"steps": [{"op": "qc"}]})
st = gr.run_steps(v, rec["steps"])
check("recipe qc runs and reports", st[0]["gates"] >= 5 * 200 and "rhohv" in st[0]["qc"] and "removed" in st[0]["note"], st)
check("recipe keeps field bookkeeping", gr.check_fields(["DBZ", "RHOHV"], rec["steps"]) == ["DBZ", "RHOHV"])
for bad in ({"rhohv_min": "x"}, {"zdr_min": 3, "zdr_max": 1}, {"despeckle": 1}, {"fields": "DBZ"}):
    try:
        gr.validate_recipe({"steps": [dict({"op": "qc"}, **bad)]}); check("rejects %r" % bad, False)
    except gr.RecipeError:
        check("rejects %r" % bad, True)

s, h = rhi.beam_geometry([0.0, 10000.0, 100000.0], 0.0)
check("beam height at 100 km, 0 deg is about 588 m", abs(h[2] - 588.0) < 15 and h[0] == 0.0, h)
v = volume()
for sw in v.sweeps:                                           # reflectivity grows with beam height
    s_, h_ = rhi.beam_geometry(sw.ranges, sw.fixed_angle)
    sw.fields["DBZ"] = np.ma.masked_invalid(np.tile((h_ / 100.0).astype("float32"), (len(sw.azimuth), 1)))
r = rhi.synth_rhi(v, 90.0, "DBZ", dx_m=1000.0, dz_m=250.0, max_gap_km=6.0)
d = np.ma.filled(r["data"], np.nan)
ix = 30; col = d[:, ix]; z = r["z_km"] * 1000.0
okk = np.isfinite(col)
check("rhi has data", okk.sum() > 3, int(okk.sum()))
check("linear in height: value = z / 100", np.allclose(col[okk], z[okk] / 100.0, atol=0.6), (col[okk][:4], z[okk][:4]))
check("no extrapolation above the top beam", not np.isfinite(d[-1, 5]) or r["z_km"][-1] * 1000 <= rhi.beam_geometry(v.sweeps[-1].ranges, 6.0)[1].max())
r2 = rhi.synth_rhi(v, 90.0, "DBZ", dx_m=1000.0, max_gap_km=0.1)
check("max_gap leaves wide gaps empty", np.isfinite(np.ma.filled(r2["data"], np.nan)).sum() < okk.sum() + np.isfinite(d).sum() - okk.sum() and np.isfinite(np.ma.filled(r2["data"], np.nan)).sum() < np.isfinite(d).sum())
try:
    rhi.synth_rhi(volume(els=(1.0,)), 10.0, "DBZ"); check("one sweep rejected", False)
except ValueError:
    check("one sweep rejected", True)
sec = volume()
for sw in sec.sweeps:                                         # sector scan 0..90 deg only
    k = sw.azimuth <= 90
    sw.azimuth = sw.azimuth[k]; sw.elevation = sw.elevation[k]; sw.fields = {f: a[k] for f, a in sw.fields.items()}
try:
    rhi.synth_rhi(sec, 200.0, "DBZ"); check("sector scan not reaching the azimuth rejected", False)
except ValueError:
    check("sector scan not reaching the azimuth rejected", True)
import tempfile
td = tempfile.mkdtemp()
p = rhi.plot_rhi(r, os.path.join(td, "r.png")); rhi.save_csv(r, os.path.join(td, "r.csv"))
check("png and csv written", os.path.getsize(p) > 2000 and os.path.getsize(os.path.join(td, "r.csv")) > 100)

from edit.clutter_smart import smart_clutter_mask
def cs_sweep(rho=False):
    sw = sweep(0.5, nr=90, ng=200, seed=3)
    rng = np.random.default_rng(1)
    g = np.arange(200)[None, :] * np.ones((90, 1))
    vel = 0.6 * (g - 100) + rng.normal(0, 0.2, g.shape)           # wind field crossing zero at gate 100 (an isodop)
    dbz = 30 + rng.normal(0, 0.5, g.shape)
    vel[20:30, 150:170] = rng.normal(0, 0.2, (10, 20)); dbz[20:30, 150:170] = 50 + rng.normal(0, 8, (10, 20))   # clutter in moving air
    sw.fields = {"DBZ": np.ma.masked_invalid(dbz.astype("float32")), "VEL": np.ma.masked_invalid(vel.astype("float32"))}
    if rho:
        r = np.full(g.shape, 0.99); r[20:30, 150:170] = 0.6
        sw.fields["RHOHV"] = np.ma.masked_invalid(r.astype("float32"))
    return sw
sw = cs_sweep()
fl = lambda k: np.ma.filled(sw.fields[k].astype("float64"), np.nan)
m, d = smart_clutter_mask(fl("VEL"), fl("DBZ"), vel_max=1.0, dbz_min=10)
iso = np.zeros(m.shape, bool); iso[:, 99:102] = True
check("isodop weather is kept", d["candidates"][:, 99:102].mean() > 0.8 and not (m & iso).any(), int((m & iso).sum()))
check("clutter patch in moving air is deleted", m[20:30, 150:170].mean() > 0.9, m[20:30, 150:170].mean())
check("the classic test would have deleted the isodop", (d["candidates"] & iso).sum() > 200)
sw2 = cs_sweep(rho=True)
fl2 = lambda k: np.ma.filled(sw2.fields[k].astype("float64"), np.nan)
v2 = fl2("VEL"); v2[40:50, 96:104] = np.random.default_rng(5).normal(0, 0.2, (10, 8))   # clutter exactly on the isodop
r2 = fl2("RHOHV"); r2[40:50, 96:104] = 0.6
m2, _ = smart_clutter_mask(v2, fl2("DBZ"), r2)
check("dual-pol: low RHOHV deleted even on the isodop", m2[40:50, 96:104].mean() > 0.9, m2[40:50, 96:104].mean())
check("dual-pol: high RHOHV isodop kept", not m2[:, 98:103][np.arange(90) % 90 < 35].any())
v3 = volume(); v3.sweeps = [cs_sweep(rho=True)]; v3.field_names = list(v3.sweeps[0].fields)
rec = gr.validate_recipe({"steps": [{"op": "clutter_smart", "suffix": "_F"}]})
st = gr.run_steps(v3, rec["steps"])
check("recipe writes *_F fields and keeps the originals", "VEL_F" in v3.sweeps[0].fields and "DBZ_F" in v3.sweeps[0].fields
      and not np.ma.getmaskarray(v3.sweeps[0].fields["VEL"])[25, 160] and np.ma.getmaskarray(v3.sweeps[0].fields["VEL_F"])[25, 160], st)
check("recipe reports the counts", st[0]["gates"] > 100 and "candidate" in st[0]["note"], st)
v4 = volume()
try:
    gr.run_steps(v4, gr.validate_recipe({"steps": [{"op": "clutter_smart"}]})["steps"]); check("needs a velocity field", False)
except gr.RecipeError as e:
    check("needs a velocity field", "velocity" in str(e), str(e))
for bad in ({"undecided": "x"}, {"windows": [[9]]}, {"vel_max": 0}, {"suffix": ""}):
    try:
        gr.validate_recipe({"steps": [dict({"op": "clutter_smart"}, **bad)]}); check("rejects %r" % bad, False)
    except gr.RecipeError:
        check("rejects %r" % bad, True)

# a flat, near-zero, spiky patch (no crossing) is clutter; a smooth flat one is not touched
rng = np.random.default_rng(9)
vflat = rng.normal(0, 0.2, (90, 200)); vflat[:, :60] = 0.6 * (np.arange(60) - 30)[None, :] + 20  # moving air on the left
vflat[:, 140:] = 15.0 + rng.normal(0, 0.2, (90, 60))
zr = np.full((90, 200), 30.0) + rng.normal(0, 0.5, (90, 200)); zr[30:60, 80:120] = 45 + rng.normal(0, 10, (30, 40))
mf, _ = smart_clutter_mask(vflat, zr, vel_max=0.6, dbz_min=10)
check("flat near-zero spiky echo is deleted", mf[30:60, 80:120].mean() > 0.8, mf[30:60, 80:120].mean())
check("flat near-zero smooth echo is left alone", not mf[:, 62:78].any() or mf[0:25, 80:120].mean() < 0.2)

# lone near-zero gates scattered through smooth moving weather are weather, a solid patch is clutter
rng = np.random.default_rng(4)
vs = 8.0 + rng.normal(0, 0.5, (90, 200)); zs = 35 + rng.normal(0, 0.5, (90, 200))
for _ in range(60):
    vs[rng.integers(5, 85), rng.integers(5, 195)] = rng.normal(0, 0.2)
vs[40:55, 100:130] = rng.normal(0, 0.2, (15, 30)); zs[40:55, 100:130] = 45 + rng.normal(0, 8, (15, 30))
ms, ds = smart_clutter_mask(vs, zs, vel_max=0.6, dbz_min=10)
lone = ds["candidates"].copy(); lone[40:55, 100:130] = False
check("lone near-zero gates are kept", (ms & lone).sum() <= 0.1 * lone.sum(), (int((ms & lone).sum()), int(lone.sum())))
check("the solid clutter patch is still deleted", ms[40:55, 100:130].mean() > 0.8, ms[40:55, 100:130].mean())
m0, _ = smart_clutter_mask(vs, zs, vel_max=0.6, dbz_min=10, min_density=0)
check("min_density 0 restores the old behavior", (m0 & lone).sum() >= (ms & lone).sum())
print("ALL PASSED" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
