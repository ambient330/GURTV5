# SPDX-License-Identifier: GPL-2.0-only
"""Moving-radar velocity correction: per-ray platform motion from the file, a constant, a navigation CSV, or the
near-range clutter. Run from GURTv4/:  GURT_NO_NATIVE=1 python tests/test_platform_motion.py"""
import os, sys, tempfile, datetime
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path[:0] = [ROOT, os.path.join(ROOT, "gui")]
os.environ.setdefault("GURT_NO_NATIVE", "1")
from edit import platform_motion as pm
import gurt_recipe as gr
from gurt_core import RadarVolume, SweepData

fails = 0
def check(name, ok, extra=""):
    global fails
    fails += 0 if ok else 1
    print(("PASS " if ok else "FAIL ") + name, extra if not ok else "")

rng = np.random.default_rng(3)
nr, ng, nq = 360, 160, 25.0
az = (np.arange(nr) * 1.0) % 360.0
el = np.full(nr, 0.8)
ranges = 150.0 + np.arange(ng) * 60.0
wind = 8.0 * np.cos(np.radians(az - 40.0))[:, None] * np.ones((nr, ng))
clut = (ranges < 3000)[None, :] & (rng.random((nr, ng)) < 0.75)
truth = np.where(clut, 0.0, wind)
# the truck speeds up during the sweep: 10 -> 16 m/s toward 70 deg
sp = np.linspace(10, 16, nr); crs = np.radians(70.0)
ve, vn = sp * np.sin(crs), sp * np.cos(crs)
meas = pm.wrap(truth - pm.beam_component(az, el, ve, vn)[:, None], nq) + rng.normal(0, 0.2, truth.shape)

def mk(with_nav=True):
    sw = SweepData(); sw.azimuth, sw.elevation, sw.ranges = az.astype("f4"), el.astype("f4"), ranges.astype("f4")
    sw.fields["VEL"] = np.ma.masked_invalid(meas.astype("f4"))
    sw.scan_time = datetime.datetime(2022, 5, 5, 2, 17, 13)
    sw.ray_time = np.arange(nr) * 0.1
    if with_nav:
        sw.platform = {"ew": ve, "ns": vn, "vert": np.zeros(nr), "heading": np.full(nr, 70.0)}
    v = RadarVolume(); v.sweeps = [sw]; v.field_names = ["VEL"]
    v.instrument_parameters = {"nyquist_velocity": {"data": np.array([nq], "f4")}}
    return v, sw

def err(arr):
    return float(np.median(np.abs(pm.wrap(np.ma.filled(arr, 0) - truth, nq))))

# file navigation: per-ray motion, including the speed change
v, sw = mk()
r = gr.validate_recipe({"steps": [{"op": "remove_platform_motion", "field": "VEL", "out": "VC"}]})
gr.run_steps(v, r["steps"])
check("file source: corrected velocity matches the truth", err(sw.fields["VC"]) < 0.4, err(sw.fields["VC"]))
raw = float(np.median(np.abs(pm.wrap(meas - truth, nq))))
check("file source: the raw sweep was far off", raw > 5, raw)

# a constant velocity is only right on average when the truck changes speed (shows why per-ray matters)
v, sw = mk(False)
r = gr.validate_recipe({"steps": [{"op": "remove_platform_motion", "field": "VEL", "out": "VC", "source": "constant",
                                   "speed": 13.0, "course_deg": 70.0}]})
gr.run_steps(v, r["steps"])
e_const = err(sw.fields["VC"])
check("constant source: close but worse than per-ray", 0.4 < e_const < 4.0, e_const)

# no navigation in the file gives a helpful error
v, sw = mk(False)
try:
    gr.run_steps(v, gr.validate_recipe({"steps": [{"op": "remove_platform_motion", "field": "VEL"}]})["steps"])
    check("missing navigation is reported", False)
except gr.RecipeError as e:
    check("missing navigation is reported", "constant" in str(e) and "clutter" in str(e), str(e))

# navigation CSV (time + ve + vn at 1 Hz) interpolated to the ray times, with a time offset
t0 = sw.scan_time.replace(tzinfo=datetime.timezone.utc).timestamp()
with tempfile.TemporaryDirectory() as d:
    f = os.path.join(d, "nav.csv")
    tt = np.arange(-5, 45)
    spt = 10 + 6 * np.clip(tt / (nr * 0.1), 0, 1)
    with open(f, "w") as fh:
        fh.write("time,ve,vn\n")
        for t, s_ in zip(tt, spt):
            fh.write(f"{t0 + t},{s_ * np.sin(crs)},{s_ * np.cos(crs)}\n")
    v, sw = mk(False)
    gr.run_steps(v, gr.validate_recipe({"steps": [{"op": "remove_platform_motion", "field": "VEL", "out": "VC",
                                                   "source": "csv", "nav": f}]})["steps"])
    check("csv source: matches the truth", err(sw.fields["VC"]) < 0.5, err(sw.fields["VC"]))
    # speed + course and lat/lon variants parse
    f2 = os.path.join(d, "nav2.csv")
    with open(f2, "w") as fh:
        fh.write("epoch,speed,course\n")
        for t, s_ in zip(tt, spt):
            fh.write(f"{t0 + t},{s_},70\n")
    nv = pm.read_nav_csv(f2)
    check("csv speed+course -> ve/vn", abs(nv["ve"][10] - spt[10] * np.sin(crs)) < 1e-6)
    f3 = os.path.join(d, "nav3.csv")
    with open(f3, "w") as fh:
        fh.write("time,lat,lon\n")
        for t in range(0, 30):
            fh.write(f"{t0 + t},{35 + 10.0 * t * np.cos(crs) / 111132.0},{-97 + 10.0 * t * np.sin(crs) / (111320.0 * np.cos(np.radians(35)))}\n")
    nv3 = pm.read_nav_csv(f3)
    check("csv lat/lon -> velocity", abs(np.hypot(nv3["ve"][5], nv3["vn"][5]) - 10.0) < 0.1)
    # a navigation file that does not cover the sweep is refused
    f4 = os.path.join(d, "nav4.csv")
    with open(f4, "w") as fh:
        fh.write("time,ve,vn\n%f,1,1\n%f,1,1\n" % (t0 + 500, t0 + 600))
    try:
        v, sw = mk(False)
        gr.run_steps(v, gr.validate_recipe({"steps": [{"op": "remove_platform_motion", "field": "VEL", "source": "csv", "nav": f4}]})["steps"])
        check("nav not covering the sweep is refused", False)
    except gr.RecipeError as e:
        check("nav not covering the sweep is refused", "cover" in str(e), str(e))

# clutter source: estimated from the near-range ground echo (a constant speed, so the mean of 10..16)
v, sw = mk(False)
gr.run_steps(v, gr.validate_recipe({"steps": [{"op": "remove_platform_motion", "field": "VEL", "out": "VC", "source": "clutter"}]})["steps"])
check("clutter source: recovers the motion", err(sw.fields["VC"]) < 4.0, err(sw.fields["VC"]))
est = pm.estimate_platform_velocity(np.ma.masked_invalid(pm.wrap(truth - pm.beam_component(az, el, 9.0, -7.0)[:, None], nq)),
                                    nq, az, el, ranges)
check("clutter estimate: speed and course", abs(est["ve"] - 9.0) < 0.5 and abs(est["vn"] + 7.0) < 0.5, est)

# clutter check sees a navigation error and says how to fix it
good, _, _ = pm.correct_velocity(np.ma.masked_invalid(meas), nq, az, el, ve, vn)
bad, _, _ = pm.correct_velocity(np.ma.masked_invalid(meas), nq, az, el, ve + 3.0, vn)
cg = pm.clutter_check(good, nq, az, el, ranges)
cb = pm.clutter_check(bad, nq, az, el, ranges)
check("clutter check: good navigation sits at zero", cg["p_within_2"] > 0.9, cg)
check("clutter check: a 3 m/s error is found", cb["p_within_2"] < cg["p_within_2"] and abs(cb["residual_ve"] + 3.0) < 1.0, cb)

# scale / refold / vertical options, and validation
v, sw = mk(False)
for rf in (True, False):
    gr.run_steps(v, gr.validate_recipe({"steps": [{"op": "remove_platform_motion", "field": "VEL", "out": "R%d" % rf,
                                                   "source": "constant", "speed": 45.0, "course_deg": 90.0, "refold": rf}]})["steps"])
a_on, a_off = np.ma.filled(sw.fields["R1"], 0), np.ma.filled(sw.fields["R0"], 0)
check("refold keeps values inside +/- Nyquist", np.abs(a_on).max() <= nq + 1e-3, np.abs(a_on).max())
check("refold off leaves values outside +/- Nyquist", np.abs(a_off).max() > nq, np.abs(a_off).max())
for bad_step in ({"op": "remove_platform_motion", "field": "V", "source": "radar"},
                 {"op": "remove_platform_motion", "field": "V", "source": "csv"},
                 {"op": "remove_platform_motion", "field": "V", "speed": "fast"}):
    try:
        gr.validate_recipe({"steps": [bad_step]})
        check("bad step rejected: " + str(bad_step), False)
    except gr.RecipeError:
        check("bad step rejected: " + str(bad_step.get("source", bad_step.get("speed"))), True)

# the Solo dialog path
from gui import solo_edit as se
v, sw = mk()
p = se.parse_params("remove_platform_motion", {"source": "file", "speed": "0", "course_deg": "0", "nav": "", "time_offset_s": "0", "nyquist": ""})
new, n = se.compute(v, sw, "VEL", "remove_platform_motion", p)
check("solo: corrected", err(new) < 0.4 and n > 0 and "within 2 m/s" in se.LAST_INFO.get("text", ""), se.LAST_INFO)
st = se.recipe_step("remove_platform_motion", "VEL", p, "VC")
check("solo: recipe step is valid", gr.validate_recipe({"steps": [st]})["steps"][0]["source"] == "file", st)

# DORADE round trip: the navigation block is written per ray and read back as sw.platform
import tempfile as _tf
from exporters.dorade_lrose import write_dorade
from gurt_core import load_radar_file
v, sw = mk()
sw.sweep_number = 1
with _tf.TemporaryDirectory() as d:
    outs = write_dorade(v, d, include_asib=True, lrose_compat=False)
    v2 = load_radar_file(outs[0])
    pl = getattr(v2.sweeps[0], "platform", None)
    check("DORADE: per-ray platform velocity is read back", pl is not None and np.allclose(pl["ew"], ve, atol=1e-3)
          and np.allclose(pl["ns"], vn, atol=1e-3), None if pl is None else float(np.abs(pl["ew"] - ve).max()))
    v3, sw3 = mk(False)
    sw3.sweep_number = 1
    outs = write_dorade(v3, d + "/x" if os.makedirs(d + "/x") is None else d, include_asib=True, lrose_compat=False)
    v4 = load_radar_file(outs[0])
    check("DORADE: a fixed radar (zero velocities) has no platform", getattr(v4.sweeps[0], "platform", None) is None)

# a stationary radar: clutter already at 0 m/s in every direction -> detected, nothing removed (and no refolding)
stat = np.ma.masked_invalid(np.where(clut, 0.0, wind) + rng.normal(0, 0.3, truth.shape))
stat = np.ma.array(np.where(np.arange(ng)[None, :] > 120, stat + 70.0, stat))      # far gates beyond +/-Nyquist stay as they are
vS, swS = mk(False)
swS.fields["VEL"] = stat
gr.run_steps(vS, gr.validate_recipe({"steps": [{"op": "remove_platform_motion", "field": "VEL", "out": "S", "source": "clutter",
                                                "clutter_rmax_km": 1.5}]})["steps"])
check("stationary radar: detected and left untouched",
      np.allclose(np.ma.filled(swS.fields["S"], -999), np.ma.filled(stat, -999), atol=1e-3)
      and "stationary" in getattr(swS, "platform_note", ""), getattr(swS, "platform_note", None))
mc = pm.motion_check(stat, nq, az, el, ranges)
check("motion check: stationary", not mc["moving"] and mc["zero_share"] > 0.4, mc)
mc = pm.motion_check(np.ma.masked_invalid(meas), nq, az, el, ranges)
check("motion check: moving", mc["moving"] and mc["gain"] > 0.3, mc)
vM, swM = mk(False)
gr.run_steps(vM, gr.validate_recipe({"steps": [{"op": "remove_platform_motion", "field": "VEL", "out": "S", "source": "clutter",
                                                "clutter_rmax_km": 1.5, "check_motion": False}]})["steps"])
check("check_motion off: a correction is applied regardless", "STATIONARY" not in getattr(swM, "platform_note", ""))

# ---- borrowing between sweeps: a sweep without verifiable clutter takes the motion of a verified neighbor -------
def mk_vol(specs):
    """specs: [(seconds after start, kind, ve, vn)] kind = 'clutter' (ground echo near the radar + weather),
    'weather' (no ground echo) or 'noise'. A truck at (ve, vn) shows every stationary target shifted."""
    v = RadarVolume(); v.sweeps = []; v.field_names = ["VEL"]
    v.instrument_parameters = {"nyquist_velocity": {"data": np.array([nq], "f4")}}
    truths = []
    for t, kind, vx, vy in specs:
        w = SweepData(); w.azimuth, w.elevation, w.ranges = az.astype("f4"), el.astype("f4"), ranges.astype("f4")
        w.scan_time = datetime.datetime(2022, 5, 5, 2, 17, 13) + datetime.timedelta(seconds=t)
        w.ray_time = np.arange(nr) * 0.02
        if kind == "noise":
            tr = np.zeros((nr, ng)); m = rng.uniform(-nq, nq, (nr, ng))
        else:
            far = np.broadcast_to(ranges > 2500, (nr, ng))
            tr = np.where(far, wind, 0.0)
            # near-range weather is patchy (random value per 12-degree block and 400 m of range), not a smooth sine,
            # which would be indistinguishable from platform motion
            blk = rng.uniform(-18, 18, (31, 12))
            patch = blk[(az // 12).astype(int)[:, None], np.minimum((ranges // 400).astype(int), 11)[None, :]]
            if kind == "clutter":
                tr = np.where(~far & (rng.random((nr, ng)) < 0.8), 0.0, np.where(~far, patch, tr))
            else:
                tr = np.where(~far, patch, tr)
            m = pm.wrap(tr - pm.beam_component(az, el, vx, vy)[:, None], nq) + rng.normal(0, 0.3, tr.shape)
        w.fields["VEL"] = np.ma.masked_invalid(m.astype("f4"))
        v.sweeps.append(w); truths.append(tr)
    return v, truths

def run_clutter(v, **kw):
    st = {"op": "remove_platform_motion", "field": "VEL", "out": "C", "source": "clutter", "clutter_rmax_km": 1.5}
    st.update(kw)
    gr.run_steps(v, gr.validate_recipe({"steps": [st]})["steps"])

def errs(sw, tr):
    return float(np.median(np.abs(pm.wrap(np.ma.filled(sw.fields["C"], 0) - tr, nq))))

# a moving truck: sweeps 0 and 2 have only weather near the radar, sweep 1 has ground clutter -> both borrow from it
v, tr = mk_vol([(0, "weather", 11.0, -6.0), (8, "clutter", 11.0, -6.0), (16, "weather", 11.0, -6.0)])
cls = [pm.classify_sweep(w.fields["VEL"], nq, w.azimuth, w.elevation, w.ranges)["status"] for w in v.sweeps]
check("classify: clutter sweep is moving, weather-only sweeps are unverified", cls == ["unverified", "moving", "unverified"], cls)
run_clutter(v)
check("borrow: weather-only sweeps get the neighbor's motion",
      errs(v.sweeps[0], tr[0]) < 1.0 and errs(v.sweeps[2], tr[2]) < 1.0, (errs(v.sweeps[0], tr[0]), errs(v.sweeps[2], tr[2])))
check("borrow: the note says where it came from", "borrowed" in v.sweeps[0].platform_note and "8 s after" in v.sweeps[0].platform_note,
      v.sweeps[0].platform_note)

# noise-only sweeps (like the 00:27:37 case) next to a verified stationary sweep: untouched, and the note says it is borrowed
v, tr = mk_vol([(0, "noise", 0, 0), (8, "clutter", 0.0, 0.0)])
before = np.ma.filled(v.sweeps[0].fields["VEL"], -999).copy()
run_clutter(v)
check("stationary donor: the noise sweep is unchanged", np.allclose(np.ma.filled(v.sweeps[0].fields["C"], -999), before, atol=1e-3)
      and v.sweeps[1].platform_note.startswith("clutter spike"), v.sweeps[1].platform_note)
check("stationary donor: borrowed note", "borrowed" in v.sweeps[0].platform_note, v.sweeps[0].platform_note)

# verified sweeps on both sides: interpolated ray by ray in time (the truck speeds up 8 -> 14 m/s)
v, tr = mk_vol([(0, "clutter", 9.0, 0.0), (8, "weather", 11.0, 0.0), (16, "clutter", 13.0, 0.0)])
run_clutter(v)
check("interpolation between two verified sweeps", errs(v.sweeps[1], tr[1]) < 1.5 and "interpolated" in v.sweeps[1].platform_note,
      (errs(v.sweeps[1], tr[1]), v.sweeps[1].platform_note))

# neighbors that disagree (moving on one side, stationary on the other): refuse to guess
v, tr = mk_vol([(0, "clutter", 15.0, 0.0), (8, "weather", 7.0, 0.0), (16, "clutter", 0.0, 0.0)])
before = np.ma.filled(v.sweeps[1].fields["VEL"], -999).copy()
run_clutter(v)
check("disagreeing neighbors: nothing removed", np.allclose(np.ma.filled(v.sweeps[1].fields["C"], -999), before, atol=1e-3)
      and "disagree" in v.sweeps[1].platform_note, v.sweeps[1].platform_note)

# too far away in time: nothing borrowed; borrow switched off: nothing borrowed
v, tr = mk_vol([(0, "weather", 11.0, -6.0), (90, "clutter", 11.0, -6.0)])
run_clutter(v)
check("gap beyond borrow_max_gap_s: nothing removed", "nothing removed" in v.sweeps[0].platform_note and "30 s" in v.sweeps[0].platform_note,
      v.sweeps[0].platform_note)
v, tr = mk_vol([(0, "weather", 11.0, -6.0), (8, "clutter", 11.0, -6.0)])
run_clutter(v, borrow=False)
check("borrow off: nothing removed", "nothing removed" in v.sweeps[0].platform_note, v.sweeps[0].platform_note)

print("FAILS", fails)
sys.exit(1 if fails else 0)
