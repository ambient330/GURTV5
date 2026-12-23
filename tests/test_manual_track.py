# SPDX-License-Identifier: GPL-2.0-only
"""Manual vortex tracking: detect_at_point (click -> detection) and the DetectTool click / advance / stop flow."""
import os, sys, types
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "gui"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import dreader_detect as dd
import dreader_modes as dm

fails = []
def check(name, ok, extra=""):
    print(("PASS " if ok else "FAIL ") + name + ((" - " + str(extra)) if extra and not ok else ""))
    if not ok:
        fails.append(name)

az = np.arange(0.0, 360.0, 0.5); rng = np.arange(2.0, 40.0, 0.25)
X = np.outer(np.sin(np.radians(az)), rng); Y = np.outer(np.cos(np.radians(az)), rng)
def vortex(diam_m, vmax, xc=0.0, yc=20.0):
    dx, dy = X - xc, Y - yc
    r = np.hypot(dx, dy) * 1000.0
    R = diam_m / 2.0
    vt = np.where(r < R, vmax * r / R, vmax * R / np.maximum(r, 1.0))
    vt = np.where(r > 4 * R, 0.0, vt)
    return vt * (-dy * X + dx * Y) / np.maximum(np.hypot(dx, dy), 1e-6) / np.maximum(np.hypot(X, Y), 1e-6)
def sweep(V, t=1000.0):
    return types.SimpleNamespace(azimuth=az, ranges=rng * 1000.0, elevation=np.full(az.size, 0.5), fixed_angle=0.5,
                                 fields={"VEL": np.ma.masked_invalid(V)}, scan_time=None, ray_time=None,
                                 scan_type="ppi", start_time=t)

# 1. a click on the vortex gives a detection that equals the axisymmetric patch at that point
V = vortex(800, 50)
d = dd.detect_at_point(sweep(V), "VEL", (0.0, 20.0), 37.0, -88.0, file_id="f", sweep_index=0)
check("click -> detection", d is not None and d.get("manual") is True)
P = dd._prep(sweep(V), "VEL")
pt = dm.compute_dreader_patch(V, az, rng, (d["x_km"], d["y_km"]), 1.0, 1.0, 1.0, 0.0, 0.0)
check("click fit == axisymmetric patch", abs(d["fit_diam_m"] - pt["diam_km"] * 1000) < 1e-6 and abs(d["rmw_m"] - 500 * pt["diam_km"]) < 1e-6,
      f"{d['fit_diam_m']} vs {pt['diam_km'] * 1000}")
check("click near the true center", abs(d["x_km"]) < 0.3 and abs(d["y_km"] - 20.0) < 0.3, (d["x_km"], d["y_km"]))
need = ("file sweep field time azimuth elevation range_m hdist_m vdist_m lat lon x_km y_km init_min init_max delta_v "
        "diameter_m shear azshear seed box _ray _gate ext_min ext_max rmw_m fit_diam_m").split()
check("detection has the standard keys", all(k in d for k in need), [k for k in need if k not in d])
# no vortex under the click -> None with a reason
why = []
check("quiet area -> None", dd.detect_at_point(sweep(V), "VEL", (25.0, 5.0), 37.0, -88.0, why=why) is None and why, why)
why = []
check("outside range -> None", dd.detect_at_point(sweep(V), "VEL", (0.0, 0.5), 37.0, -88.0, why=why) is None and why, why)

# 2. five moving clicks -> track motion + Vgmax
dets = []
for k in range(5):
    dk = dd.detect_at_point(sweep(vortex(800, 50, xc=0.2 * k, yc=20.0), 1000.0 + 60 * k), "VEL", (0.2 * k, 20.0), 37.0, -88.0,
                            file_id="f%d" % k, sweep_index=0)
    dk["time"] = 1000.0 + 60 * k
    dets.append(dk)
dd.track_vortices(dets, list(range(5)))
dd.finalize_vgmax(dets, 1.0)
check("track speed ~3.3 m/s (0.2 km / 60 s)", 2.0 < dets[2]["trans_speed"] < 5.0, [d["trans_speed"] for d in dets])
check("vgmax computed", all("vgmax" in x and np.isfinite(x["vgmax"]) for x in dets))

# per-gate VGMAX field: formula, window, folded theta
dk = dets[2]
swk = sweep(vortex(800, 50, xc=0.4, yc=20.0))
box = (dk["x_km"] - 1.5, dk["x_km"] + 1.5, dk["y_km"] - 1.5, dk["y_km"] + 1.5)
F = dd.vgmax_field_for_sweep(swk, "VEL", dk, box)
check("VG_ADJ field shape + mask", F is not None and F.shape == swk.fields["VEL"].shape and np.ma.getmaskarray(F).any() and (~np.ma.getmaskarray(F)).any())
Vn = np.ma.filled(swk.fields["VEL"], np.nan)
ok = ~np.ma.getmaskarray(F)
check("VG_ADJ >= |V| x aspect inside the window", np.all(F.data[ok] >= np.abs(Vn[ok]) * dk["w21_ar"] - 1e-6))
check("VG_ADJ has no value outside the window", np.isfinite(Vn[~ok]).any() and not ok[0, 0])
mx = float(F.max())
check("VG_ADJ peak consistent with the detection's Vgmax", abs(mx - dk["vgmax"]) < 0.15 * dk["vgmax"] + 3.0, f"{mx:.1f} vs {dk['vgmax']:.1f}")
check("no finalized detection -> None", dd.vgmax_field_for_sweep(swk, "VEL", {"x_km": 0}, box) is None)

# 2b. one elevation, beam height drifting with range (a manual PPI track): the translation must still be computed
import copy
dz = []
for k in range(6):
    dk = dd.detect_at_point(sweep(vortex(800, 50, xc=0.0, yc=20.0 - 0.5 * k), 1000.0 + 60 * k), "VEL", (0.0, 20.0 - 0.5 * k),
                            37.0, -88.0, file_id="g%d" % k, sweep_index=0)
    dk["time"] = 1000.0 + 60 * k
    dk["vdist_m"] = 200.0 + 17.0 * k * (1 if k % 2 else -1)          # heights scattered like a real track
    dz.append(dk)
dd.track_vortices(dz, list(range(6)))
check("single-elevation track gets a translation speed", all(d["trans_speed"] > 3.0 for d in dz), [d["trans_speed"] for d in dz])

# 3. DetectTool flow (needs tkinter)
try:
    import tkinter  # noqa: F401
    import detect_overlay as DO
except Exception as e:
    print("SKIP DetectTool flow:", e)
else:
    class Var:
        def __init__(s, v=0): s.v = v
        def get(s): return s.v
        def set(s, v): s.v = v
    vols = {}
    for k in range(2):
        v = types.SimpleNamespace(latitude=37.0, longitude=-88.0, altitude=100.0, radar_name="T",
                                  sweeps=[sweep(vortex(800, 50, xc=0.2 * (2 * k + j)), 1000.0 + 60 * (2 * k + j)) for j in range(2)],
                                  field_names=["VEL"])
        vols["f%d" % k] = v
    class App:
        file_list = ["f0", "f1"]; file_index = 0
        cursor_var = Var(); file_var = Var("f0"); sweep_index = Var(0)
        _active_panel = None; panels = []
        def __init__(s): s.volume = vols["f0"]; s._load_fn = lambda p: vols[p]; s.loads = 0
        def _schedule_refresh(s): pass
        def _schedule_load(s): s.volume = vols[s.file_list[s.file_index]]; s.loads += 1
        def update_idletasks(s): pass
        def _invalidate_render_cache(s, **k): pass
        def after(s, *a, **k): pass
    app = App()
    tool = DO.DetectTool(app)
    tool.settings.update(same_sweep=0, fill_column=0)       # this test is about stepping up the tilts (the old way); test_same_sweep.py covers the new default
    tool._redraw_all = lambda: None
    shown = []
    tool._show_results = lambda title, errors=None: shown.append(title)
    tool._add_swath_field = lambda: None
    tool.manual_active = True
    tool._man_win = None
    tool._man_refresh = lambda msg=None: None
    panel = types.SimpleNamespace(current_field_info=lambda: ("VEL", None))
    tool.manual_click(panel, 0.0, 20.0)
    check("click 1 recorded and advanced to sweep 1", len(tool._man) == 1 and app.sweep_index.get() == 1)
    tool.manual_click(panel, 0.2, 20.0)
    check("click 2 advanced to next file", len(tool._man) == 2 and app.file_index == 1 and app.sweep_index.get() == 0 and app.loads == 1)
    tool.manual_click(panel, 0.4, 20.0)
    app.sweep_index.set(0)                     # back to the frame just clicked
    tool.manual_click(panel, 0.41, 20.0)       # same frame again replaces
    check("re-click on a frame replaces it", len(tool._man) == 3, len(tool._man))
    tool.manual_undo()
    check("undo drops the last click", len(tool._man) == 2)
    check("undo steps back to that frame", app.sweep_index.get() == 0 and app.file_index == 1)
    tool.manual_click(panel, 0.4, 20.0); tool.manual_click(panel, 0.6, 20.0)
    check("4 clicks", len(tool._man) == 4)
    tool.manual_stop()
    check("stop: tracked, one track of 4, flagged seed first", tool.tracked and tool.tracks == [[0, 1, 2, 3]] and tool.dets[0]["seed"])
    check("stop: vgmax present", all("vgmax" in d for d in tool.dets))
    check("stop: swath grid built", tool.swath_grid is not None and tool.swath.n_sweeps == 4, tool.swath and tool.swath.n_sweeps)
    vg = [sw for v in vols.values() for sw in v.sweeps if "VG_ADJ" in sw.fields and "VADJ" in sw.fields]
    check("stop: VADJ + VG_ADJ on every tracked sweep", len(vg) == 4, len(vg))
    check("stop: both in the volume field list", all("VG_ADJ" in v.field_names and "VADJ" in v.field_names for v in vols.values()))
    check("stop: results shown", shown and "manual" in shown[0])
    check("manual mode off", not tool.manual_active)

print("FAILED: %s" % fails if fails else "ALL PASS")
sys.exit(1 if fails else 0)
