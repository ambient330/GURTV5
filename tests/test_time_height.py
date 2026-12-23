# SPDX-License-Identifier: GPL-2.0-only
"""Time-height / height-profile plots of couplet dV and axisymmetric vorticity (gui/time_height.py), including the
vortex-detection window path (needs tkinter; run with python3.12 under xvfb)."""
import csv, os, sys, tempfile, types
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, ".."), os.path.join(HERE, "..", "gui"), os.path.join(HERE, "..", "edit")]
os.environ.setdefault("GURT_NO_NATIVE", "1")
import matplotlib
matplotlib.use("Agg")
import dreader_detect as dd
import time_height as th

fails = []
def check(name, ok, extra=""):
    print(("PASS " if ok else "FAIL ") + name + ((" - " + str(extra)) if (not ok and not isinstance(extra, str)) or (not ok and extra) else ""))
    if not ok:
        fails.append(name)

# ── 1. the table, from real detections on synthetic vortices at several elevations ─────────────────
az = np.arange(0.0, 360.0, 0.5); rng = np.arange(2.0, 40.0, 0.25)
X = np.outer(np.sin(np.radians(az)), rng); Y = np.outer(np.cos(np.radians(az)), rng)
def vortex(diam_m, vmax, xc=0.0, yc=20.0):
    dx, dy = X - xc, Y - yc
    r = np.hypot(dx, dy) * 1000.0; R = diam_m / 2.0
    vt = np.where(r < R, vmax * r / R, vmax * R / np.maximum(r, 1.0))
    vt = np.where(r > 4 * R, 0.0, vt)
    return vt * (-dy * X + dx * Y) / np.maximum(np.hypot(dx, dy), 1e-6) / np.maximum(np.hypot(X, Y), 1e-6)
def sweep(V, el, t):
    return types.SimpleNamespace(azimuth=az, ranges=rng * 1000.0, elevation=np.full(az.size, el), fixed_angle=el,
                                 fields={"VEL": np.ma.masked_invalid(V)}, scan_time=None, ray_time=None,
                                 scan_type="ppi", start_time=t)
dets = []
T0 = 1527642000.0 + 3 * 60                           # 0103 UTC on some day
for vol in range(6):
    for j, el in enumerate((0.5, 2.0, 5.0)):
        d = dd.detect_at_point(sweep(vortex(600, 40 + 10 * vol - 5 * j), el, T0 + 60 * vol + 5 * j), "VEL", (0.0, 20.0), 37.0, -88.0)
        d["time"] = T0 + 60 * vol + 5 * j
        dets.append(d)
tab = th.table(dets)
check("one row per detection", len(tab["t"]) == 18, len(tab["t"]))
check("sorted by time", np.all(np.diff(tab["t"]) >= 0))
check("AVV = 2 dV / d", np.allclose(tab["avv"], 2 * tab["dv"] / tab["diam"]))
check("dV positive and equals the detection delta_v", np.allclose(tab["dv"], np.abs([d["delta_v"] for d in sorted(dets, key=lambda x: x['time'])])))
check("height is the detection's beam height", np.allclose(tab["z"], [d["vdist_m"] for d in sorted(dets, key=lambda x: x['time'])]))
check("height rises with elevation", tab["z"][2] > tab["z"][1] > tab["z"][0])
check("auto reference is the 5-min mark below the first point (0100)", tab["ref_label"] == "0100", tab["ref_label"])
check("minutes after the reference", abs(tab["tmin"][0] - 3.0) < 1e-6, tab["tmin"][0])
t2 = th.table(dets, radar_agl_m=100.0)
check("radar height is added", np.allclose(t2["z"] - tab["z"], 100.0))
check("explicit HHMM reference", th.parse_ref("0058", T0) == T0 - 5 * 60 and th.parse_ref("", T0) == th.default_ref(T0))
for bad in ("25:00", "abc", "0175"):
    try:
        th.parse_ref(bad, T0); ok = False
    except ValueError:
        ok = True
    check(f"bad reference {bad!r} rejected", ok)
check("bad detections are skipped", len(th.table([{"time": 1.0}, {"time": 2.0, "vdist_m": 5.0, "delta_v": np.nan, "diameter_m": 100.0},
                                                  {"time": 3.0, "vdist_m": 5.0, "delta_v": 10.0, "diameter_m": 0.0}])["t"]) == 0)
ts = th.table(dets, min_diam_m=1e9)
check("min diameter drops narrow couplets and counts them", len(ts["t"]) == 0 and ts["n_small"] == len(dets), ts["n_small"])
check("min diameter 0 keeps all", th.table(dets, min_diam_m=0.0)["n_small"] == 0)
check("empty input is fine", len(th.table([])["t"]) == 0 and len(th.table(None)["t"]) == 0)

lv = th.nice_levels(0.07, 2.8)
check("nice levels are round and inside the range", np.allclose(lv, np.arange(0.5, 3.0, 0.5)[: len(lv)]) and lv[0] > 0.07 and lv[-1] <= 2.8 + 1e-9, lv)
check("levels never negative", (th.nice_levels(-5.0, 10.0) > 0).all())
check("parse levels", np.allclose(th.parse_levels("40, 20;60"), [20, 40, 60]) and th.parse_levels("") is None)
try:
    th.parse_levels("a,b"); ok = False
except ValueError:
    ok = True
check("bad levels rejected", ok)

g_t, g_z = np.meshgrid(np.arange(0, 10.0), np.arange(0, 2000, 250.0))
tt, zz = g_t.ravel(), g_z.ravel()
tri = th.triangulate(tt, zz, 5.0, 1500.0)
check("regular grid triangulates in real units", tri is not None and np.isclose(tri.x.max(), 9.0) and np.isclose(tri.y.max(), 1750.0))
keep = (tt < 3) | (tt > 7)                                                # a 4-minute hole... make it 8 minutes
tri = th.triangulate(tt[keep], zz[keep], 2.0, 1500.0)
cx = tri.x[tri.get_masked_triangles()].mean(1)
check("triangles across a data gap are masked", tri is not None and not ((cx > 3.5) & (cx < 6.5)).any())
check("too few points -> None", th.triangulate(np.array([0.0, 1.0]), np.array([0.0, 1.0]), 5, 1500) is None)
check("collinear points -> None", th.triangulate(np.arange(5.0), np.arange(5.0) * 2, 5, 1500) is None)

def smooth_dets():
    out = []
    for vol in range(40):
        if 12 <= vol <= 15:
            continue
        for el in (0.5, 1, 2, 3, 4, 6, 8, 11):
            r = max(2500, 14000 - vol * 200); z = r * np.sin(np.radians(el))
            a = 1.6 * np.exp(-((vol - 22) / 6) ** 2 - (z / 700) ** 2) + 0.9 * np.exp(-((vol - 6) / 3) ** 2 - ((z - 1000) / 700) ** 2) + 0.1
            out.append({"time": T0 + vol * 60 + el * 3, "vdist_m": z, "delta_v": a * 60, "diameter_m": 120.0, "range_m": r, "elevation": el})
    return out
big = th.table(smooth_dets(), ref_unix=th.parse_ref("0100", T0))
def has_contours(ax):
    return len(ax.collections) > 0 and any(len(c.get_paths()) for c in ax.collections)
for style in ("Lines", "Filled"):
    fig = th.fig_time_height(big, (900, 700), {"style": style})
    axs = [a for a in fig.axes if a.get_title()]
    check(f"time-height {style}: two titled panels", len(axs) == 2 and "Velocity Difference" in axs[0].get_title() and "Vorticity" in axs[1].get_title())
    check(f"time-height {style}: contours drawn in real units", all(has_contours(a) for a in axs))
    check(f"time-height {style}: axes in minutes and meters", axs[0].get_xlim()[1] > 40 and 1000 < axs[0].get_ylim()[1] < 20000)
    check(f"time-height {style}: label names the reference", "0100 UTC" in axs[1].get_xlabel())
    buf = tempfile.NamedTemporaryFile(suffix=".png", delete=False); buf.close()
    fig.savefig(buf.name); check(f"time-height {style}: renders to a PNG", os.path.getsize(buf.name) > 5000); os.unlink(buf.name)
fig = th.fig_time_height(big, (900, 400), {"levels_avv": "0.5, 1.0"}, which=("avv",))
txt = [t.get_text() for t in fig.axes[0].texts]
check("single panel with chosen levels", len([a for a in fig.axes if a.get_title()]) == 1)
fig = th.fig_time_height(th.table([]), (600, 400))
check("empty table still draws (message, no crash)", len(fig.axes) == 2)
few = th.table(smooth_dets()[:2])
fig = th.fig_time_height(few, (600, 400))
check("two points: message instead of contours", any("at least three" in t.get_text() for a in fig.axes for t in a.texts))

fig = th.fig_profiles(big, (900, 760), {"period_min": 15})
a1, a2 = [a for a in fig.axes if a.get_title()]
labs = [t.get_text() for t in a1.get_legend().get_texts()]
check("profiles: one legend entry per period", len(labs) == 3 and labs[0].startswith("After 0103"), labs)
check("profiles: regression lines only on dV", len([l for l in a1.lines if l.get_color() == "black"]) == 3 and not [l for l in a2.lines if l.get_color() == "black"])
b, a = np.polyfit(big["z"][big["tmin"] < big["tmin"].min() + 15], big["dv"][big["tmin"] < big["tmin"].min() + 15], 1)
ln = [l for l in a1.lines if l.get_color() == "black"][0]
zs = np.array(ln.get_ydata()); xs = np.array(ln.get_xdata())
check("profiles: first line is the least-squares fit", np.allclose(xs, a + b * zs, atol=1e-6))

with tempfile.TemporaryDirectory() as d:
    p = os.path.join(d, "t.csv"); th.write_csv(tab, p)
    rows = list(csv.reader(open(p)))
    check("csv header + rows", len(rows) == 19 and rows[0][2] == "height_agl_m" and rows[0][1].endswith("0100"), rows[0])
    check("csv avv column", abs(float(rows[1][7]) - tab["avv"][0]) < 1e-3)

try:
    import tkinter as tk
    import detect_overlay as DO
    root = tk.Tk(); root.withdraw()
except Exception as e:
    print("SKIP window flow:", e)
else:
    class Var:
        def __init__(s, v=0): s.v = v
        def get(s): return s.v
        def set(s, v): s.v = v
    class App(tk.Tk):
        file_list = []; file_index = 0; volume = None; _load_fn = None
        _active_panel = None; panels = []
        def __init__(s):
            super().__init__(); s.withdraw(); s.cursor_var = Var(); s.file_var = Var(""); s.sweep_index = Var(0)
        def _schedule_refresh(s): pass
    root.destroy()
    app = App()
    tool = DO.DetectTool(app)
    tool._redraw_all = lambda: None
    wd = sorted(dets, key=lambda x: x['time'])
    dd.track_vortices(wd, list(range(len(wd))))
    if hasattr(dd, "finalize_vgmax"):
        dd.finalize_vgmax(wd, 1.0)
    tool.dets = wd
    tool.track_ids = [1] * len(tool.dets)
    tool.tracks = [list(range(len(tool.dets)))]; tool.tracked = True
    tool.show_time_height()
    app.update()
    check("window opens on the time-height plot", tool._win.winfo_exists() and tool._plot_var.get() == "Time-height")
    check("plot image was produced", tool._img is not None and tool._img.width() > 100)
    w1 = tool._img.width()
    tool._plot_var.set("Height profiles"); tool._replot()
    check("height profiles plot", tool._img is not None)
    tool._plot_var.set("Time-height")
    tool.th.update(style="Filled", ref="0100"); tool._replot()
    check("filled style plot", tool._img is not None)
    app._load_fn = lambda p: (_ for _ in ()).throw(IOError("no such file"))
    for nm in DO._DERIVED_PLOTS:
        tool._img = None; tool._plot_var.set(nm)
        try:
            tool._replot(); ok = tool._img is not None and tool._img.width() > 100
        except Exception as ex:
            import traceback; traceback.print_exc(); ok = False
        check("vortex window plot: " + nm, ok)
    tool._plot_var.set("Time-height")
    tool.th.update(bands="0,100,300", xs_panels=2, track_color="vgmax"); tool._replot()
    check("options for derived plots accepted", tool._img is not None)
    tool.th["ref"] = "99"; 
    import tkinter.messagebox as mb
    seen = []
    mb.showerror = lambda *a, **k: seen.append(a)
    tool._replot()
    check("a bad reference time reports an error and still plots", seen and tool._img is not None)
    tool.th["ref"] = ""
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "x.csv")
        import tkinter.filedialog as fd
        fd.asksaveasfilename = lambda **k: p
        tool._save_th_csv()
        check("save time-height CSV", os.path.exists(p) and len(open(p).read().splitlines()) == len(tool.dets) + 1)
    tool.dets, tool.tracks, tool.tracked = [], [], False
    seen.clear(); import tkinter.messagebox as mb2; mb2.showinfo = lambda *a, **k: seen.append(a)
    tool.show_time_height()
    check("no detections: a message, no window change", len(seen) == 1)
    app.destroy()

print("FAILED: %s" % fails if fails else "ALL PASS")
sys.exit(1 if fails else 0)
