# SPDX-License-Identifier: GPL-2.0-only
"""OBAN plots and statistics (headless)."""
import os, sys
import numpy as np
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [H, os.path.join(H, "gui"), os.path.join(H, "tests")]
import matplotlib
matplotlib.use("Agg")
from edit import oban, oban_plots as op


def stack(nt=4):
    xs, ys = np.arange(0, 1.0, 0.02), np.arange(0, 0.8, 0.02)
    X, Y = np.meshgrid(xs, ys)
    z = np.stack([40 * np.exp(-((X - 0.3 - 0.05 * k) ** 2 + (Y - 0.4) ** 2) / 0.02) - 30 * np.exp(-((X - 0.5) ** 2 + (Y - 0.4) ** 2) / 0.02)
                  for k in range(nt)])
    z[0, :5, :5] = np.nan
    return {"time_s": np.arange(nt) * 2.0, "x_km": xs, "y_km": ys, "name": "VEL_OBAN", "z": z, "attrs": {}}


def test_stats():
    s = stack()
    r = op.stack_stats(s)
    assert len(r) == 4 and abs(r[1]["vmax"] - 40 * np.exp(-0.0025 / 0.02 * 0) ) < 41
    assert r[0]["couplet"] > 60 and abs(r[0]["vrot"] - r[0]["couplet"] / 2) < 1e-9
    assert r[2]["x_max"] > r[0]["x_max"] - 1e-9


def test_figures(tmp_path):
    s = stack(6)
    for f in (op.plot_map(s, 2, track=([0.3, 0.4], [0.4, 0.4])), op.plot_panels(s, ncols=3, title="x"), op.plot_series(s, extra={"raw": ([0, 2], [30, 31])}),
              op.plot_scatter(s["z"][0], s["z"][1]), op.plot_difference(s, s)):
        p = op.save_figure(f, str(tmp_path / "a.png"), dpi=60)
        assert os.path.getsize(p) > 3000
    out = op.make_plots(s, str(tmp_path / "pl"))
    assert len(out) == 4 and all(os.path.exists(p) for p in out)
    assert any(p.endswith("_swath.png") for p in out)
    sw, k = op.swath_field(s)
    assert sw.shape == s["z"].shape[1:]
    assert np.nanmax(np.abs(sw)) == np.nanmax(np.abs(s["z"]))
    assert os.path.getsize(op.save_figure(op.plot_swath(s), str(tmp_path / "sw.png"), dpi=60)) > 3000


def test_roundtrip_and_style(tmp_path):
    s = stack()
    g = (0, 0, 0.02, 0.02, len(s["x_km"]), len(s["y_km"]))
    p = oban.save_stack(str(tmp_path / "s.npz"), "VEL_OBAN", s["time_s"], s["z"], g, {"method": "barnes"})
    t = op.read_stack(p)
    assert t["name"] == "VEL_OBAN" and t["z"].shape == s["z"].shape and abs(t["x_km"][1] - 0.02) < 1e-9
    csvp = op.write_stats_csv(t, str(tmp_path / "st.csv"))
    assert len(open(csvp).read().splitlines()) == 5
    fig = op.plot_series(t)
    ax = fig.axes[0]
    assert ax.title.get_fontweight() == "bold" and ax.get_legend() is not None
    assert all(sp.get_edgecolor()[:3] == (0, 0, 0) for sp in ax.spines.values())
    lab, lo, hi, cm = op.field_look("VEL_OBAN")
    assert lo == -84 and hi == 84 or (lo, hi) == (-84.0, 84.0)
    assert op.field_look("VEL_OBAN", vlim=(-50, 50))[1:3] == (-50.0, 50.0)


def test_gif(tmp_path):
    from PIL import Image
    s = stack(5)
    p = op.make_gif(s, str(tmp_path / "a.gif"), fps=5, dpi=50)
    im = Image.open(p)
    assert im.n_frames == 5 and im.format == "GIF" and im.size == (380, 320)
    d = []
    for k in range(5):
        im.seek(k); d.append(im.info.get("duration"))
    assert d[0] == 200 and d[-1] == 1200
    im.seek(0); a0 = np.asarray(im.convert("RGB")); im.seek(3); a3 = np.asarray(im.convert("RGB"))
    assert np.abs(a0.astype(int) - a3.astype(int)).mean() > 0.5          # the frames differ
    try:
        op.make_gif(stack(1), str(tmp_path / "b.gif")); raise AssertionError
    except ValueError as e:
        assert "two times" in str(e)


def test_gif_frame_selection_and_long_stack(tmp_path):
    from edit import oban_plots as op
    t = np.arange(0, 2000.0, 0.5)
    idx, note = op.gif_indices(t)
    assert len(idx) == 200 and "evenly spaced" in note and idx[0] == 0 and idx[-1] == len(t) - 1
    idx, note = op.gif_indices(t, step_s=10.0)
    assert len(idx) == 200 and not note and abs(t[idx[1]] - t[idx[0]] - 10.0) < 1e-9
    idx, _ = op.gif_indices(t, step_s=10.0, t_from=100, t_to=200)
    assert len(idx) == 11 and t[idx[0]] == 100 and t[idx[-1]] == 200
    idx, note = op.gif_indices(t, max_frames=0)
    assert len(idx) == len(t) and not note
    nt = 60
    st = {"time_s": np.arange(nt) * 0.5, "x_km": np.arange(10) * 0.05, "y_km": np.arange(8) * 0.05, "name": "VEL_OBAN",
          "z": np.random.default_rng(0).normal(0, 10, (nt, 8, 10)), "attrs": {}}
    p = op.make_gif(st, os.path.join(str(tmp_path), "g.gif"), max_frames=12, progress=False)
    from PIL import Image
    assert Image.open(p).n_frames == 12


def test_vectors_geometry_and_map(tmp_path):
    from edit import vectors as vec
    kt = 0.514444
    # arrows: one per valid point, 60 m/s is 1.6 spacings long
    xs = np.arange(0, 2.0, 0.1); ys = np.arange(0, 1.0, 0.1)
    u = np.full((len(ys), len(xs)), 60.0); v = np.zeros_like(u); u[0, 0] = np.nan
    x, y, uu, vv = vec.subsample(xs, ys, u, v, 0.2)
    assert len(x) == len(uu) and np.all(np.isfinite(uu)) and abs(np.diff(np.unique(x))[0] - 0.2) < 1e-9
    seg = vec.arrow_segments(x[:1], y[:1], uu[:1], vv[:1], 0.2, 60.0)
    assert len(seg) == 3 and abs(np.hypot(*(seg[0, 1] - seg[0, 0])) - 0.32) < 1e-9
    # barbs: 15 kt = staff + one full + one half; 65 kt = staff + one flag (2 segments) + one full + one half; calm = nothing
    n = lambda kts: len(vec.barb_segments([0.0], [0.0], [-kts * kt], [0.0], 1.0))      # an easterly wind
    assert n(15) == 3 and n(65) == 1 + 2 + 1 + 1 and n(1) == 0 and n(5) == 2
    # a westerly wind: the staff reaches west (upwind) of the point
    sg = vec.barb_segments([0.0], [0.0], [20 * kt], [0.0], 1.0)
    assert sg[0, 1, 0] < 0 and abs(sg[0, 1, 1]) < 1e-12
    # on a map, with a track and without
    s = stack(); su = dict(s, name="U_OBAN", z=np.full_like(s["z"], 10.0)); sv = dict(s, name="V_OBAN", z=np.full_like(s["z"], -5.0))
    for style in ("arrow", "barb"):
        f = op.plot_map(s, 1, track=([0.3], [0.4]), vectors={"u": su, "v": sv, "style": style})
        assert len(f.axes[0].collections) >= 2
        assert os.path.getsize(op.save_figure(f, str(tmp_path / f"v_{style}.png"), dpi=60)) > 3000
    p = op.make_gif(s, str(tmp_path / "v.gif"), dpi=50, progress=False, vectors={"u": su, "v": sv})
    assert os.path.exists(p)


def test_stack_clock_time_from_attrs_or_file_names():
    from edit import vectors as vec
    import calendar
    t0 = calendar.timegm((2016, 5, 9, 22, 0, 23))
    names = "swp.1160509220023.RaXPol.0.-0.0_PPI_v001;swp.1160509220025.RaXPol.0.-0.0_SUR_v001"
    assert vec.stack_t0_unix({"source_files": names}) == t0
    assert vec.stack_t0_unix({"t0_unix": 123.0, "source_files": names}) == 123.0
    assert vec.stack_t0_unix({"t0_unix": -1.0, "source_files": names}) == t0
    assert vec.stack_t0_unix({"source_files": "scan_a.nc;scan_b.nc"}) is None and vec.stack_t0_unix({}) is None
    assert vec.clock_label(t0, 55.0) == "22:01:18.0Z" and vec.clock_label(None, 1.0) == ""
