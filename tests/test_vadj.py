# SPDX-License-Identifier: GPL-2.0-only
"""VADJ / VG_ADJ: vadj_for_point, the vortex_adjust recipe op (CSV track matching) and DORADE output of the result."""
import csv, os, sys, tempfile, types
import numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [ROOT, os.path.join(ROOT, "gui")]
import dreader_detect as dd
import dreader_modes as dm
import gurt_recipe as gr

fails = []
def check(name, ok, extra=""):
    print(("PASS " if ok else "FAIL ") + name + ((" - " + str(extra)) if extra and not ok else ""))
    if not ok:
        fails.append(name)

az = np.arange(0.0, 360.0, 0.5); rng = np.arange(2.0, 40.0, 0.25)
X = np.outer(np.sin(np.radians(az)), rng); Y = np.outer(np.cos(np.radians(az)), rng)
def vortex(diam_m, vmax, xc=0.0, yc=20.0):
    dx, dy = X - xc, Y - yc
    r = np.hypot(dx, dy) * 1000.0; R = diam_m / 2.0
    vt = np.where(r < R, vmax * r / R, vmax * R / np.maximum(r, 1.0)); vt = np.where(r > 4 * R, 0.0, vt)
    return vt * (-dy * X + dx * Y) / np.maximum(np.hypot(dx, dy), 1e-6) / np.maximum(np.hypot(X, Y), 1e-6)
def sweep(V, t=1000.0, fixed=0.5):
    return types.SimpleNamespace(azimuth=az, ranges=rng * 1000.0, elevation=np.full(az.size, fixed), fixed_angle=fixed,
                                 fields={"VE": np.ma.masked_invalid(V)}, scan_time=None, ray_time=None, scan_type="ppi")

V = vortex(800, 50)
sw = sweep(V)
why = []
r = dd.vadj_for_point(sw, "VE", (0.0, 20.0), vp=0.0, vp_dir=0.0, beamwidth_deg=1.0, factor="w21", half_km=1.5)
check("result for a vortex", r is not None and set(r) >= {"vadj", "vg_adj", "ar", "vda", "diam_m"})
d_km = r["diam_m"] / 1000.0
check("w21 aspect factor", abs(r["ar"] - dm.aspect_ratio_correction_w21(1.0, 20.0, d_km)) < 1e-9)
r2 = dd.vadj_for_point(sw, "VE", (0.0, 20.0), factor="dreader")
check("dreader factor differs / is selectable", abs(r2["ar"] - dm.aspect_ratio_correction(1.0, 20.0, d_km)) < 1e-9)
ok = ~np.ma.getmaskarray(r["vadj"])
Vf = np.ma.filled(sw.fields["VE"], np.nan)
check("VADJ = V x ar inside the window", np.allclose(r["vadj"].data[ok], Vf[ok] * r["ar"], rtol=1e-5, atol=1e-5))
check("masked outside the window", ok.sum() > 0 and not ok[0, 0] and ok.sum() < Vf.size / 4)
check("VADJ keeps the sign", (r["vadj"].data[ok] < 0).any() and (r["vadj"].data[ok] > 0).any())
r_w = dd.vadj_for_point(sw, "VE", (0.0, 20.0), vp=0.0, method="w21", half_km=1.5)
check("w21, Vp = 0: VG_ADJ = |VADJ|", np.allclose(r_w["vg_adj"].data[ok], np.abs(r_w["vadj"].data[ok]), atol=1e-4))
r_a = dd.vadj_for_point(sw, "VE", (0.0, 20.0), vp=0.0, half_km=1.5)
check("alexander, Vp = 0: VG_ADJ = VADJ (signed)", np.allclose(r_a["vg_adj"].data[ok], r_a["vadj"].data[ok], atol=1e-4))
rv = dd.vadj_for_point(sw, "VE", (0.0, 20.0), vp=15.0, vp_dir=0.0, method="w21")
check("Vp adds up to Vp to VG_ADJ near the peak", 0 < (rv["vg_adj"].max() - np.abs(rv["vadj"]).max()) <= 15.0 + 1e-3,
      rv["vg_adj"].max() - np.abs(rv["vadj"]).max())
check("VG_ADJ never below |VADJ|", np.all(rv["vg_adj"].data[ok] >= np.abs(rv["vadj"].data[ok]) - 1e-4))
why = []
check("no vortex -> None + reason", dd.vadj_for_point(sw, "VE", (25.0, 5.0), why=why) is None and why, why)
rb = dd.vadj_for_point(sw, "VE", (0.0, 20.0), box_km=(-0.3, 0.3, 19.7, 20.3))
check("box_km overrides the window", (~np.ma.getmaskarray(rb["vadj"])).sum() < ok.sum())

tmp = tempfile.mkdtemp()
cols = ["Track", "File", "Sweep", "Field", "UnixEpochTime(s)", "AzimuthAngle(deg)", "ElevationAng(deg)", "Range(m)",
        "GateLat(deg)", "GateLon(deg)", "TransSpeed(m/s)", "TransDirect(deg)"]
tp = os.path.join(tmp, "tr.csv")
with open(tp, "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(cols)
    w.writerow([1, "/some/dir/scan1.nc", 0, "VE", 1000, 0.0, 0.5, 20000, 35.18, -97.0, 12.0, 90.0])
steps = [{"op": "vortex_adjust", "field": "VE", "track": tp}]
rec = gr.validate_recipe({"steps": steps, "output": {"format": "dorade", "compat": "standard", "fields": ["VE", "VADJ", "VG_ADJ"]}})
st = rec["steps"][0]
check("validated defaults", st["out"] == "VADJ" and st["out_ground"] == "VG_ADJ" and st["factor"] == "w21" and st["half_km"] == 1.5
      and st["vg_method"] == "alexander" and st["height_alpha"] == 0.0 and st["height_floor_m"] == 100.0)
check("describe", "vortex_adjust" in gr.describe_step(st) and "VG_ADJ" in gr.describe_step(st))
check("check_fields adds both", {"VADJ", "VG_ADJ"} <= set(gr.check_fields(["VE"], rec["steps"])))
for bad in ({"vg_method": "z"}, {"height_alpha": "a"}, {"height_alpha": 9}, {"height_floor_m": 0}, {"factor": "x"}, {"half_km": -1}, {"track_id": 1.5}, {"out_ground": 3}):
    try:
        gr.validate_recipe({"steps": [dict(steps[0], **bad)]}); check("rejects %s" % bad, False)
    except gr.RecipeError:
        check("rejects %s" % bad, True)
try:
    gr.validate_recipe({"steps": [{"op": "vortex_adjust", "field": "VE"}]}); check("track required", False)
except gr.RecipeError:
    check("track required", True)

lat0, lon0 = 35.0, -97.0
vol = types.SimpleNamespace(sweeps=[sweep(V, 1000.0), sweep(V, 1060.0, fixed=1.5)], field_names=["VE"],
                            latitude=lat0, longitude=lon0, source_path="/else/where/scan1.nc", scan_time=None)
stats = gr.run_steps(vol, rec["steps"])
check("matched by file name + sweep: 1 of 2", stats[0]["matched"] == 1 and stats[0]["sweeps"] == 2, stats)
a, b = vol.sweeps
check("sweep 0 has VADJ / VG_ADJ", "VADJ" in a.fields and "VG_ADJ" in a.fields and (~np.ma.getmaskarray(a.fields["VADJ"])).any())
check("sweep 1 (no entry) gets empty fields", "VADJ" in b.fields and np.ma.getmaskarray(b.fields["VADJ"]).all())
check("field_names updated", {"VADJ", "VG_ADJ"} <= set(vol.field_names))
check("Vp / direction from the CSV reach VG_ADJ", a.fields["VG_ADJ"].max() > np.abs(a.fields["VADJ"]).max() + 1.0)

# time + elevation fallback with a different file name: center from lat / lon
dist = 20.0 / 111.19
with open(tp, "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(cols)
    w.writerow([1, "other.nc", 7, "VE", 1010, 0.0, 0.5, 20000, lat0 + dist, lon0, 5.0, 0.0])
import time as _t; os.utime(tp, (_t.time() + 5, _t.time() + 5))
sw_t = sweep(V, 1000.0)
sw_t.scan_time = None
import datetime as _dt
sw_t.scan_time = _dt.datetime.fromtimestamp(1000.0, _dt.timezone.utc)
vol2 = types.SimpleNamespace(sweeps=[sw_t], field_names=["VE"], latitude=lat0, longitude=lon0, source_path="new.nc", scan_time=None)
stats = gr.run_steps(vol2, gr.validate_recipe({"steps": steps})["steps"])
check("fallback match by time + elevation", stats[0]["matched"] == 1, stats)
tmid = float(np.ma.getmaskarray(sw_t.fields["VADJ"]).all())
check("fallback produced data near the vortex", tmid == 0.0)

# end to end through the CLI: DORADE in, vortex_adjust, DORADE out
import shutil, subprocess
from datetime import datetime, timezone
from gurt_core import RadarVolume, SweepData, load_radar_file
from exporters import write_dorade
t0 = datetime(2015, 5, 6, 21, 13, 21, tzinfo=timezone.utc)
v = RadarVolume(); v.radar_name = "MWR_05XP"; v.latitude, v.longitude, v.altitude = lat0, lon0, 320.0
v.scan_time = t0; v.field_names = ["VU", "DZ"]
v.instrument_parameters = {"nyquist_velocity": {"data": np.array([60.0], "float32")}}
s0 = SweepData(); s0.azimuth = az.astype("float32"); s0.elevation = np.full(az.size, 0.5, "float32")
s0.ranges = (rng * 1000.0).astype("float32"); s0.fixed_angle = 0.5; s0.radar_name = v.radar_name; s0.scan_time = t0
s0.instrument_parameters = dict(v.instrument_parameters)
s0.fields["VU"] = np.ma.masked_array(V.astype("float32"), mask=np.zeros(V.shape, bool))
s0.fields["DZ"] = np.ma.masked_array(np.full(V.shape, 25.0, "float32"), mask=np.zeros(V.shape, bool))
v.sweeps.append(s0)
with tempfile.TemporaryDirectory() as d:
    inp, out = os.path.join(d, "in"), os.path.join(d, "out")
    os.makedirs(inp)
    for pth in write_dorade(v, os.path.join(d, "stage")):
        shutil.move(pth, inp)
    inf = sorted(os.listdir(inp))[0]
    tp2 = os.path.join(d, "t.csv")
    with open(tp2, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(cols)
        w.writerow([1, inf, 0, "VU", t0.timestamp(), 0.0, 0.5, 20000, 35.18, -97.0, 10.0, 90.0])
    rec2 = gr.new_recipe([{"op": "vortex_adjust", "field": "VU", "track": tp2, "half_km": 2.0, "vg_method": "w21"}])
    rec2["input"]["glob"] = "swp.*"
    rec2["output"] = {"format": "dorade", "compat": "standard"}
    rp = os.path.join(d, "r.json"); gr.save_recipe(rec2, rp)
    p = subprocess.run([sys.executable, os.path.join(ROOT, "gurt_cli.py"), "run", rp, inp, "-o", out],
                       capture_output=True, text=True, env=dict(os.environ, GURT_NO_NATIVE="1"))
    outs = sorted(os.listdir(out)) if os.path.isdir(out) else []
    check("CLI run + DORADE written", p.returncode == 0 and len(outs) >= 1, p.stdout[-500:] + p.stderr[-500:])
    if outs:
        vo = load_radar_file(os.path.join(out, outs[0]))
        so = vo.sweeps[0]
        check("DORADE output has VADJ and VG_ADJ", "VADJ" in so.fields and "VG_ADJ" in so.fields, list(so.fields))
        check("... and every original field (no output.fields given)", "DZ" in so.fields and any(k.startswith("V") and k not in ("VADJ", "VG_ADJ") for k in so.fields), list(so.fields))
        ok = ~np.ma.getmaskarray(so.fields["VADJ"])
        check("they hold data around the vortex only", 0 < ok.sum() < so.fields["VU"].size / 4, ok.sum())
        check("VG_ADJ >= |VADJ| after the DORADE round trip",
              np.all(so.fields["VG_ADJ"].data[ok] >= np.abs(so.fields["VADJ"].data[ok]) - 0.1))
# Alexander (2010) eq. 3.11 form: VG_ADJ = VADJ + Vp sin(beta - az) (weighted), signed
ra = dd.vadj_for_point(sw, "VE", (0.0, 20.0), vp=15.0, vp_dir=90.0, half_km=1.5)          # moving east
azg = np.radians(az)[:, None] * np.ones_like(Vf)
wgt = np.clip(np.abs(ra["vadj"].data) / ra["vda"], 0, 1)
exp = ra["vadj"].data + 15.0 * np.sin(np.radians(90.0) - azg) * wgt
okk = ~np.ma.getmaskarray(ra["vadj"])
check("alexander: VG_ADJ = VADJ + Vp sin(beta - az) x weight", np.allclose(ra["vg_adj"].data[okk], exp[okk], atol=1e-3))
check("alexander: signed (both signs present)", (ra["vg_adj"].data[okk] < 0).any() and (ra["vg_adj"].data[okk] > 0).any())
# the strongest side grows, the other shrinks, like the thesis' largest-magnitude pick
check("alexander: |peak| differs from |VADJ| peak by up to Vp", 0 < abs(np.abs(ra["vg_adj"].data[okk]).max() - np.abs(ra["vadj"].data[okk]).max()) <= 15.0 + 1e-3)

# height scale: off by default, 1 at/below the floor, (floor/z)^alpha above it
z = dd.beam_height_m(np.array([1000.0, 10000.0, 40000.0]), 0.5)
check("beam height ~ range x sin(el) + curvature", abs(z[0] - 1000 * np.sin(np.radians(0.5))) < 1.0 and z[2] > z[1] > z[0], list(z))
hf = dd.height_factor(np.array([20.0, 100.0, 400.0]), alpha=0.2, floor_m=100.0)
check("height factor: 1 at/below the floor, (floor/z)^alpha above", np.allclose(hf, [1.0, 1.0, (100 / 400.0) ** 0.2]), list(hf))
check("height factor: alpha 0 is off", np.all(dd.height_factor(np.array([20.0, 900.0]), 0.0) == 1.0))
r0 = dd.vadj_for_point(sw, "VE", (0.0, 20.0), vp=0.0, half_km=1.5)
rh = dd.vadj_for_point(sw, "VE", (0.0, 20.0), vp=0.0, half_km=1.5, height_alpha=0.2, height_floor_m=10.0)
zc = dd.beam_height_m(rng[None, :] * 1000.0, 0.5) * np.ones((az.size, 1))
m0 = ~np.ma.getmaskarray(r0["vadj"])
check("height scale lowers VG_ADJ above the floor, leaves VADJ alone",
      np.allclose(rh["vadj"].data[m0], r0["vadj"].data[m0]) and np.allclose(
          rh["vg_adj"].data[m0], r0["vg_adj"].data[m0] * (10.0 / np.maximum(zc[m0], 10.0)) ** 0.2, atol=1e-4))
check("height scale off when alpha = 0", np.allclose(r0["vg_adj"].data[m0], r0["vadj"].data[m0]))

# whole-sweep mode: correction full inside the window, fading to plain V / |V| far away
Vb = V + 10.0 * Y / np.maximum(np.hypot(X, Y), 1e-6)         # vortex in a 10 m/s background flow
sw = sweep(Vb); Vf = np.ma.filled(sw.fields["VE"], np.nan)
rw = dd.vadj_for_point(sw, "VE", (0.0, 20.0), vp=15.0, vp_dir=0.0, half_km=1.5, whole=True, taper_km=3.0, method="w21")
rbx = dd.vadj_for_point(sw, "VE", (0.0, 20.0), vp=15.0, vp_dir=0.0, half_km=1.5, method="w21")
r = dict(r, ar=rw["ar"])
fin = np.isfinite(Vf)
check("whole sweep keeps every gate with data", np.array_equal(~np.ma.getmaskarray(rw["vadj"]), fin))
inside = ~np.ma.getmaskarray(rbx["vadj"])
check("inside the window identical to the box result", np.allclose(rw["vadj"].data[inside], rbx["vadj"].data[inside], atol=1e-4)
      and np.allclose(rw["vg_adj"].data[inside], rbx["vg_adj"].data[inside], atol=1e-4))
xs, ys = X, Y
far = fin & (np.hypot(xs - 0.0, ys - 20.0) > 1.5 + 3.0 + 1.0)
check("far field is the plain velocity", np.allclose(rw["vadj"].data[far], Vf[far], atol=1e-5)
      and np.allclose(rw["vg_adj"].data[far], np.abs(Vf[far]), atol=1e-5))
rwa = dd.vadj_for_point(sw, "VE", (0.0, 20.0), vp=15.0, vp_dir=0.0, half_km=1.5, whole=True, taper_km=3.0)
check("alexander far field is the signed plain velocity", np.allclose(rwa["vg_adj"].data[far], Vf[far], atol=1e-5))
mid = fin & (np.hypot(np.maximum(np.abs(xs) - 1.5, 0), np.maximum(np.abs(ys - 20.0) - 1.5, 0)) > 1.0) & \
      (np.hypot(np.maximum(np.abs(xs) - 1.5, 0), np.maximum(np.abs(ys - 20.0) - 1.5, 0)) < 2.0) & (np.abs(Vf) > 1.0)
ratio = rw["vadj"].data[mid] / Vf[mid]
check("fades between the window and the far field", mid.sum() > 0 and np.all(ratio > 1.0 - 1e-6) and np.all(ratio < r["ar"] + 1e-6))
# recipe window='sweep' and unmatched sweeps keep plain velocity
stw = gr.validate_recipe({"steps": [dict(steps[0], window="sweep", vg_method="w21")]})["steps"]
check("window validated", stw[0]["window"] == "sweep" and "window=sweep" in gr.describe_step(stw[0]))
try:
    gr.validate_recipe({"steps": [dict(steps[0], window="all")]}); check("rejects bad window", False)
except gr.RecipeError:
    check("rejects bad window", True)
with open(tp, "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(cols)
    w.writerow([1, "scan1.nc", 0, "VE", 1000, 0.0, 0.5, 20000, 35.18, -97.0, 12.0, 90.0])
os.utime(tp, (_t.time() + 10, _t.time() + 10))
vol3 = types.SimpleNamespace(sweeps=[sweep(V, 1000.0), sweep(V, 1060.0, fixed=1.5)], field_names=["VE"],
                             latitude=lat0, longitude=lon0, source_path="scan1.nc", scan_time=None)
gr.run_steps(vol3, stw)
c0, c1 = vol3.sweeps
check("recipe whole-sweep: matched sweep covers everything", (~np.ma.getmaskarray(c0.fields["VADJ"])).sum() == fin.sum())
check("recipe whole-sweep: unmatched sweep = plain V and |V|",
      np.allclose(c1.fields["VADJ"].filled(0), np.ma.filled(c1.fields["VE"], 0)) and
      np.allclose(c1.fields["VG_ADJ"].filled(0), np.abs(np.ma.filled(c1.fields["VE"], 0))))

# a CSV whose translation columns are all 0 (no motion computed): derive it from the positions
with open(tp, "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(cols)
    for k in range(6):
        w.writerow([1, "C:\\data\\scan%d.nc" % k, 0, "VE", 1000 + 60 * k, 0.0, 0.5, 20000, 35.0 + 0.002 * k + 0.18, -97.0, 0.0, 0.0])
os.utime(tp, (_t.time() + 20, _t.time() + 20))
rows_ = gr._read_track(tp)
check("derives Vp from positions when the CSV has none", all(r.get("derived") and 3.0 < r["vp"] < 5.0 and abs(((r["dir"] + 180) % 360) - 180) < 5 for r in rows_),
      [(r["vp"], r["dir"]) for r in rows_])
check("backslash Windows paths match by file name", rows_[0]["file"] == "scan0.nc", rows_[0]["file"])
with open(tp, "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(cols)
    for k in range(6):
        w.writerow([1, "scan%d.nc" % k, 0, "VE", 1000 + 60 * k, 0.0, 0.5, 20000, 35.0 + 0.002 * k + 0.18, -97.0, 7.5, 45.0])
os.utime(tp, (_t.time() + 40, _t.time() + 40))
check("recorded motion is kept as is", all(not r.get("derived") and r["vp"] == 7.5 for r in gr._read_track(tp)))

# relative 'track' is found next to the recipe, and a missing file gives a clear message
import json as _j
dd_ = tempfile.mkdtemp()
open(os.path.join(dd_, "t.csv"), "w").write("x")
_j.dump({"steps": [{"op": "vortex_adjust", "field": "VE", "track": "t.csv"}]}, open(os.path.join(dd_, "r.json"), "w"))
here = os.getcwd(); os.chdir(tempfile.gettempdir())
check("relative track resolved next to the recipe", gr.load_recipe(os.path.join(dd_, "r.json"))["steps"][0]["track"] == os.path.join(dd_, "t.csv"))
os.chdir(here)
try:
    gr._read_track(os.path.join(dd_, "missing.csv")); check("missing track -> clear error", False)
except gr.RecipeError as e:
    check("missing track -> clear error", "Save CSV" in str(e))
# output.fields: '*' = every field in the file, listed names first
cv = types.SimpleNamespace(field_names=["DZ", "VU", "VADJ", "VG_ADJ"])
check("fields None -> all", gr.expand_output_fields(None, cv) is None)
check("explicit list kept", gr.expand_output_fields(["VU"], cv) == ["VU"])
check("'*' expands, named first", gr.expand_output_fields(["VG_ADJ", "*"], cv) == ["VG_ADJ", "DZ", "VU", "VADJ"])
check("'*' alone = every field", gr.expand_output_fields(["*"], cv) == ["DZ", "VU", "VADJ", "VG_ADJ"])
gr.validate_recipe({"steps": steps, "output": {"format": "dorade", "fields": ["VADJ", "*"]}})
print("FAILED: %s" % fails if fails else "ALL PASS")
sys.exit(1 if fails else 0)
