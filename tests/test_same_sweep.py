# SPDX-License-Identifier: GPL-2.0-only
"""Vortex tracking at the same sweep of each file, with the other tilts filled in automatically (box and manual modes).
Needs tkinter; run with python3.12 under xvfb."""
import os, sys, types
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, ".."), os.path.join(HERE, "..", "gui")]
os.environ.setdefault("GURT_NO_NATIVE", "1")
try:
    import tkinter  # noqa
except ImportError:
    print("SKIP (needs tkinter)"); sys.exit(0)
import detect_overlay as DO

fails = []
def check(name, ok, extra=""):
    print(("PASS " if ok else "FAIL ") + name + ((" - " + str(extra)) if (not ok and extra != "") else ""))
    if not ok:
        fails.append(name)

az = np.arange(0.0, 360.0, 0.5); rng = np.arange(2.0, 40.0, 0.25)
X = np.outer(np.sin(np.radians(az)), rng); Y = np.outer(np.cos(np.radians(az)), rng)
def vortex(diam_m, vmax, xc, yc):
    dx, dy = X - xc, Y - yc
    r = np.hypot(dx, dy) * 1000.0; R = diam_m / 2.0
    vt = np.where(r < R, vmax * r / R, vmax * R / np.maximum(r, 1.0))
    vt = np.where(r > 4 * R, 0.0, vt)
    return vt * (-dy * X + dx * Y) / np.maximum(np.hypot(dx, dy), 1e-6) / np.maximum(np.hypot(X, Y), 1e-6)
def sweep(V, el, t):
    return types.SimpleNamespace(azimuth=az, ranges=rng * 1000.0, elevation=np.full(az.size, el), fixed_angle=el,
                                 fields={"VEL": np.ma.masked_invalid(V)}, scan_time=None, ray_time=None,
                                 scan_type="ppi", start_time=t)
ELS = (0.5, 1.5, 2.5, 3.5)
def volume(k, tops=4):
    """volume k: the vortex drifts east 0.15 km/min and leans 0.3 km east per tilt; only the lowest `tops` tilts have it."""
    t0 = 1000.0 + 120.0 * k
    sw = []
    for j, el in enumerate(ELS):
        xc = 0.3 * k * 0.5 + 0.3 * j
        V = vortex(700, 45, xc, 20.0) if j < tops else np.zeros_like(X)
        sw.append(sweep(V, el, t0 + 10.0 * j))
    return types.SimpleNamespace(latitude=37.0, longitude=-88.0, altitude=100.0, radar_name="T", sweeps=sw, field_names=["VEL"])
NF = 5
vols = {f"f{k}": volume(k) for k in range(NF)}

class Var:
    def __init__(s, v=0): s.v = v
    def get(s): return s.v
    def set(s, v): s.v = v
class App:
    file_list = [f"f{k}" for k in range(NF)]; file_index = 2
    cursor_var = Var(); file_var = Var("f2"); sweep_index = Var(1)
    _active_panel = None; panels = []
    def __init__(s): s.volume = vols["f2"]; s._load_fn = lambda p: vols[p]; s.loads = 0
    def _schedule_refresh(s): pass
    def _schedule_load(s): s.volume = vols[s.file_list[s.file_index]]; s.loads += 1
    def update_idletasks(s): pass
    def _invalidate_render_cache(s, **k): pass
    def after(s, *a, **k): pass
    def _hdr(s): pass

def make_tool(**st):
    app = App(); tool = DO.DetectTool(app)
    tool._redraw_all = lambda: None
    tool._show_results = lambda *a, **k: None
    tool._add_swath_field = lambda: None
    tool._add_vgmax_field = lambda: None
    tool.settings.update(st)
    tool.settings.update(min_azshear=0.005, mindeltav=20.0, maxdiam_m=3000.0)
    return app, tool

def run_box(**st):
    app, tool = make_tool(**st)
    tool._box_src = ("f2", 1)
    tool.user_box = (-3.0, 3.0, 17.0, 23.0)
    # center the box on the seed: the vortex on tilt 1 of volume 2 is at x = 0.3 + 0.3
    tool.user_box = (0.6 - 3.0, 0.6 + 3.0, 17.0, 23.0)
    tool._seed_and_track(None, tool.user_box)
    return tool

t = run_box(same_sweep=1, fill_column=0)
sw = sorted({d["sweep"] for d in t.dets})
check("same sweep, no fill: only the tracked tilt", sw == [1], sw)
check("same sweep, no fill: one detection per file", len(t.dets) == NF, len(t.dets))

t = run_box(same_sweep=1, fill_column=1)
by_file = {}
for d in t.dets:
    by_file.setdefault(d["file"], set()).add(d["sweep"])
check("fill: every tilt with a vortex in every file", all(v == {0, 1, 2, 3} for v in by_file.values()) and len(by_file) == NF, by_file)
check("fill: marked column_fill on the extra tilts only", sum(1 for d in t.dets if d.get("column_fill")) == NF * 3 and all(not d.get("column_fill") for d in t.dets if d["sweep"] == 1))
check("fill: heights rise with the tilt in each volume", all(
    [d["vdist_m"] for d in sorted((d for d in t.dets if d["file"] == f), key=lambda d: d["sweep"])] ==
    sorted(d["vdist_m"] for d in t.dets if d["file"] == f) for f in by_file))
xs = {d["sweep"]: d["x_km"] for d in t.dets if d["file"] == "f2"}
check("fill follows the lean (0.3 km east per tilt)", all(abs(xs[j] - xs[1] - 0.3 * (j - 1)) < 0.35 for j in (0, 2, 3)), xs)
check("note mentions the filled tilts", any("Other tilts" in n for n in t.notes), t.notes)
check("one track holding everything", len(t.tracks) == 1 and len(t.tracks[0]) == len(t.dets))

t = run_box(same_sweep=0, fill_column=1)
check("same sweep off: old behavior (every tilt walked, nothing filled)", all(not d.get("column_fill") for d in t.dets) and {d["sweep"] for d in t.dets} == {0, 1, 2, 3})

# a storm that only reaches tilt 2: the chain above the top stops, nothing invented
for k in range(NF):
    vols[f"f{k}"] = volume(k, tops=3)
t = run_box(same_sweep=1, fill_column=1)
check("storm top: no detections above the vortex", {d["sweep"] for d in t.dets} == {0, 1, 2}, sorted({d["sweep"] for d in t.dets}))
for k in range(NF):
    vols[f"f{k}"] = volume(k)

# other-tilt matching when a file has a different sweep order/count
class V2: pass
v_extra = volume(3)
v_extra.sweeps.insert(0, sweep(np.zeros_like(X), 0.5, v_extra.sweeps[0].start_time - 30))      # an extra low sweep: index shifts
vols["f3"] = v_extra
app, tool = make_tool(same_sweep=1, fill_column=0)
idx = tool._same_sweep_index(v_extra, 1, 1.5)
check("index shifted by an extra sweep: matched by elevation", abs(v_extra.sweeps[idx].fixed_angle - 1.5) < 1e-9, idx)
check("nothing near the seed elevation -> None", tool._same_sweep_index(volume(0), 1, 9.0) is None)
vols["f3"] = volume(3)

import time_height as th
tab = th.table(t.dets if False else run_box(same_sweep=1, fill_column=1).dets)
check("time-height table spans every tilt of every volume", len(tab["t"]) == NF * 4, len(tab["t"]))
check("time-height has several distinct heights per volume", len({round(z) for z in tab["z"]}) >= 4)

app, tool = make_tool(same_sweep=1, fill_column=1)
tool._man_win = None; tool._man_refresh = lambda msg=None: None
tool.manual_active = True
panel = types.SimpleNamespace(current_field_info=lambda: ("VEL", None))
app.file_index = 0; app.volume = vols["f0"]; app.sweep_index.set(1); app.file_var.set("f0")
for k in range(NF):
    x = 0.3 * k * 0.5 + 0.3
    tool.manual_click(panel, x, 20.0)
    check(f"manual click {k + 1}: advanced to the next file, same sweep", (app.file_index == min(k + 1, NF - 1)) and app.sweep_index.get() == 1, (app.file_index, app.sweep_index.get()))
check("manual: five clicks, one per file", len(tool._man) == NF, len(tool._man))
tool.manual_stop()
files_sw = {}
for d in tool.dets:
    files_sw.setdefault(d["file"], set()).add(d["sweep"])
check("manual stop fills the other tilts", all(v == {0, 1, 2, 3} for v in files_sw.values()) and len(files_sw) == NF, files_sw)
check("manual: clicks kept separate from the filled detections", len(tool._man) == NF and len(tool.dets) == NF * 4)
check("manual: only the first click is the seed", sum(1 for d in tool.dets if d.get("seed")) == 1 and tool.dets[[d.get("seed") for d in tool.dets].index(True)] in tool._man)

app, tool = make_tool(same_sweep=0, fill_column=0)
tool._man_win = None; tool._man_refresh = lambda msg=None: None
tool.manual_active = True
app.file_index = 0; app.volume = vols["f0"]; app.sweep_index.set(0)
tool.manual_click(panel, 0.0, 20.0)
check("manual, same sweep off: steps up to the next tilt as before", app.file_index == 0 and app.sweep_index.get() == 1)

print("FAILED: %s" % fails if fails else "ALL PASS")
sys.exit(1 if fails else 0)
