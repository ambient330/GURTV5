"""Interactive RHI viewer (gui/rhi_window.py) with a made-up volume; needs a display (xvfb-run is enough).

    xvfb-run -a python tests/test_rhi_window.py
"""
import os
import sys
import tempfile
import types

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "gui"))
import tkinter as tk                                                  # noqa: E402

try:
    ROOT = tk.Tk()
except tk.TclError:
    print("no display: skipped")
    sys.exit(0)
from rhi_window import RhiTool                                         # noqa: E402
from edit.rhi import rhi_mesh, mesh_pick                               # noqa: E402


def volume():
    rng = np.random.default_rng(2)
    sweeps = []
    for el in (0.5, 1.5, 2.5, 4.0, 6.0, 9.0):
        s = types.SimpleNamespace(scan_type="ppi", azimuth=np.arange(0.0, 360.0, 1.0), elevation=np.full(360, el),
                                  ranges=np.arange(250.0, 60000.0, 250.0))
        rr = s.ranges[None, :] / 1000.0
        dbz = 45 - 0.6 * rr - 3 * el + 5 * rng.normal(size=(360, s.ranges.size))
        dbz[:, rr[0] > 50] = np.nan
        s.fields = {"DBZ": np.ma.masked_invalid(dbz), "VEL": np.ma.masked_invalid(rng.normal(0, 8, dbz.shape))}
        sweeps.append(s)
    return types.SimpleNamespace(sweeps=sweeps)


def style():
    import matplotlib
    cm = matplotlib.colormaps["turbo"]
    return dict(cmap=lambda f, n: cm,
                colorize=lambda c, v, lo, hi: np.asarray(c(np.clip(np.nan_to_num((np.asarray(v) - lo) / ((hi - lo) or 1.0)), 0, 1)), "float32"),
                defaults={"DBZ": ("Z", -10, 70, "turbo"), "VEL": ("V", -30, 30, "turbo")})


def main():
    # geometry: a gate on the 0.5 deg beam at 40 km range sits where the 4/3-earth model puts it
    m = rhi_mesh(volume(), 123.4, "DBZ")
    i = mesh_pick(m, 40.0, 0.6)
    assert i >= 0 and abs(m["elev"][i] - 0.5) < 1e-6, i
    assert mesh_pick(m, 40.0, 25.0) == -1                      # above the top beam
    # a wide gap stays empty: with fill 0.2 deg a point between the 0.5 and 1.5 deg beams is not covered
    m2 = rhi_mesh(volume(), 123.4, "DBZ", max_fill_deg=0.2)
    assert m2["verts"].shape[0] == m["verts"].shape[0]
    assert mesh_pick(m2, 30.0, 0.58) == -1 and mesh_pick(m, 30.0, 0.58) >= 0     # 30 km: the beams are 0.5 km apart
    # sector scan that does not reach the azimuth: error, not a crash
    v = volume()
    for s in v.sweeps:
        keep = np.arange(360) < 90
        s.azimuth, s.elevation = s.azimuth[keep], s.elevation[keep]
        s.fields = {k: a[keep] for k, a in s.fields.items()}
    try:
        rhi_mesh(v, 200.0, "DBZ")
        raise SystemExit("sector scan accepted")
    except ValueError:
        pass

    app = ROOT
    app.volume = volume()
    app.panels = []
    app.cursor_var = tk.StringVar()
    app.sweep_index = tk.IntVar(value=0)
    tool = RhiTool(app, style())
    tool.run_at(None, 10.0, 10.0)                              # click NE of the radar: azimuth 45
    import time
    for _ in range(10):                                         # the window draws after a short delay
        ROOT.update()
        time.sleep(0.05)
    w = tool.win
    assert abs(float(w.v_az.get()) - 45.0) < 1e-6, w.v_az.get()
    ROOT.update()
    assert w.mesh is not None and w._img is not None and w.mesh["azimuth"] == 45.0
    w.step(5.0)
    ROOT.update()
    assert abs(w.mesh["azimuth"] - 50.0) < 1e-6
    w.v_field.set("VEL")
    w._field_changed()
    ROOT.update()
    assert w.mesh["field"] == "VEL"
    # hover readout and zoom
    ax = w._ax
    px, py = ax.transData.transform((20.0, 0.5))
    ev = types.SimpleNamespace(x=px, y=w._size[1] - py, delta=120, state=0)
    w._on_motion(ev)
    assert "VEL" in w.v_status.get() or "no data" in w.v_status.get(), w.v_status.get()
    x0, x1 = ax.get_xlim()
    w._zoom(ev, 2.0)
    assert w._view is not None and (w._view[1] - w._view[0]) < (x1 - x0)
    w._reset_view()
    assert w._view is None
    # save an image
    out = os.path.join(tempfile.mkdtemp(), "rhi.png")
    fig = w._make_fig(900, 400, 100)
    fig.savefig(out)
    assert os.path.getsize(out) > 5000
    # a bad azimuth entry does not raise
    w.v_az.set("abc")
    w.step(1.0)
    w._close()
    print("ALL PASSED")


main()
