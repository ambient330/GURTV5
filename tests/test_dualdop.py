# SPDX-License-Identifier: GPL-2.0-only
"""Dual-Doppler horizontal synthesis, and oban --radar2."""
import os, sys
import numpy as np
import pytest
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [H, os.path.join(H, "gui"), os.path.join(H, "tests")]
import gurt_cli
from edit import oban, dualdop
from exporters import write_cfradial
from test_oban import make_sweep
from test_oban_cli import _volume
from test_scan_tools import latlon_for


def _truth(X, Y, cx, cy, vmax=60.0, rc=150.0):
    dx, dy = X - cx, Y - cy
    r = np.hypot(dx, dy) + 1e-9
    vt = np.where(r < rc, vmax * r / rc, vmax * rc / r)
    return -vt * dy / r, vt * dx / r


def test_synthesis_recovers_uniform_and_masks_baseline():
    grid = (-1.0, 1.0, 0.1, 0.1, 21, 21)
    xs, ys = oban.grid_xy(grid)
    X, Y = np.meshgrid(xs, ys)
    o1, o2 = (0.0, -4.0), (5.0, -3.0)
    u0, v0 = 12.0, -7.0

    def vr(o):
        r = np.hypot(X - o[0], Y - o[1])
        return (u0 * (X - o[0]) + v0 * (Y - o[1])) / r
    r = dualdop.synthesize_horizontal(vr(o1), vr(o2), grid, o1, o2, 0.0, 0.0, min_bba=20.0, center=(0.0, 1.0), motion=(u0, v0))
    ok = np.isfinite(r["u"])
    assert ok.mean() > 0.9
    assert np.allclose(r["u"][ok], u0, atol=1e-6) and np.allclose(r["v"][ok], v0, atol=1e-6)
    assert np.nanmax(np.abs(r["vt"])) < 1e-6          # no wind relative to the motion
    # elevation: VR = cos(el) * the horizontal component
    e = dualdop.synthesize_horizontal(vr(o1) * np.cos(np.radians(10)), vr(o2) * np.cos(np.radians(10)), grid, o1, o2, 10.0, 10.0, 20.0)
    assert np.allclose(e["u"][ok], u0, atol=1e-5)
    # radars and the window on one line: no wind anywhere
    line = dualdop.synthesize_horizontal(vr(o1), vr(o1), grid, o1, (0.0, -2.0), 0.0, 0.0, 30.0)
    assert not np.isfinite(line["u"]).any()
    with pytest.raises(ValueError):
        dualdop.synthesize_horizontal(vr(o1), vr(o2), grid, o1, o2, min_bba=95.0)


def test_vorticity_and_divergence():
    xs = np.arange(-1.0, 1.0001, 0.02); ys = np.arange(-1.0, 1.0001, 0.02)
    X, Y = np.meshgrid(xs, ys)
    # solid-body rotation w = 0.8 1/s plus a uniform translation: vorticity 2w, divergence 0
    w = 0.4
    r = oban.wind_derivatives(-w * 1000 * Y + 9.0, w * 1000 * X - 4.0, xs, ys)
    assert np.allclose(r["vort"], 2 * w, atol=1e-9) and np.allclose(r["div"], 0.0, atol=1e-9)
    # pure outflow (a = 0.3 1/s): divergence 2a, vorticity 0
    a = 0.3
    r = oban.wind_derivatives(a * 1000 * X, a * 1000 * Y, xs, ys)
    assert np.allclose(r["div"], 2 * a, atol=1e-9) and np.allclose(r["vort"], 0.0, atol=1e-9)
    # a gap spreads only to its neighbors
    u = np.where((X > 0.5) & (X < 0.54), np.nan, -w * 1000 * Y); v = w * 1000 * X
    r = oban.wind_derivatives(u, v, xs, ys)
    assert np.isnan(r["vort"][50, np.argmin(abs(xs - 0.52))]) and np.isfinite(r["vort"][50, 10])
    with pytest.raises(ValueError):
        oban.wind_derivatives(u[:, :-1], v, xs, ys)


def test_origin_offset_places_gates():
    sw = make_sweep(900.0, 1500.0)
    x0, y0, v0, _, _ = oban.sweep_points(sw, "VEL")
    x1, y1, v1, _, _ = oban.sweep_points(sw, "VEL", origin_km=(3.0, -1.0))
    assert np.allclose(x1 - x0, 3.0) and np.allclose(y1 - y0, -1.0) and np.array_equal(v0, v1)


def _radar2_files(tmp, times, x2, y2, shift=0.0):
    os.makedirs(tmp, exist_ok=True)
    d = os.path.join(tmp, "r2"); os.makedirs(d, exist_ok=True)
    la, lo = latlon_for(x2, y2)
    for t in times:
        v = _volume(t + shift, 900.0 + 15.0 * t - 1000 * x2, 1500.0 - 1000 * y2)
        v.latitude, v.longitude = la, lo
        sub = os.path.join(tmp, f"q{int(t)}"); os.makedirs(sub)
        os.replace(write_cfradial(v, sub), os.path.join(d, f"scan_{int(t):03d}.nc"))
    return d


def test_cli_dual(tmp_path, capsys):
    from test_oban_cli import _files
    tmp = str(tmp_path)
    d1 = _files(tmp, [0.0, 7.0, 14.0])
    d2 = _radar2_files(tmp, [0.0, 7.0, 14.0], 3.0, 0.0)
    od = os.path.join(tmp, "o")
    args = ["oban", os.path.join(d1, "*.nc"), "--radar2", os.path.join(d2, "*.nc"), "--field", "VEL", "--center", "1.05,1.5",
            "--half-km", "0.4", "--dx", "30", "--kappa", "0.0097", "--motion", "15,0", "--step", "7", "-o", od]
    assert gurt_cli.main(args) == 0
    log = capsys.readouterr().out
    assert "second radar at" in log and "between-beam angle" in log
    for n in ("U_OBAN.npz", "V_OBAN.npz", "WSPD_OBAN.npz", "VT_OBAN.npz", "VRAD_OBAN.npz", "VEL_R2_OBAN.npz", "DUALDOP_geometry.npz"):
        assert n in os.listdir(od), n
    U = np.load(os.path.join(od, "U_OBAN.npz")); V = np.load(os.path.join(od, "V_OBAN.npz"))
    X, Y = np.meshgrid(U["x_km"], U["y_km"])
    tu, tv = _truth(1000 * X, 1000 * Y, 900.0, 1500.0)
    z = U["U_OBAN"][0]; w = V["V_OBAN"][0]
    near = np.isfinite(z) & (np.hypot(X - 0.9, Y - 1.5) < 0.3)
    assert near.sum() > 100
    # the Barnes analysis smooths the peak but the two components are recovered
    assert np.sqrt(np.mean((z[near] - tu[near]) ** 2 + (w[near] - tv[near]) ** 2)) < 12.0
    assert np.nanmax(np.hypot(z, w)) > 45.0
    # vorticity stacks: cyclonic (positive) in the core, and the same thing from obanplot --derive
    vort = np.load(os.path.join(od, "VORT_OBAN.npz"))["VORT_OBAN"][0]
    assert os.path.exists(os.path.join(od, "DIV_OBAN.npz")) and np.nanmax(vort) > 0.2 and np.nanmax(vort) > abs(np.nanmin(vort))
    pd_ = os.path.join(tmp, "pd")
    assert gurt_cli.main(["obanplot", os.path.join(od, "U_OBAN.npz"), "--derive", "vorticity", "--kind", "map", "-o", pd_]) == 0
    assert np.allclose(np.load(os.path.join(pd_, "VORT_OBAN.npz"))["VORT_OBAN"][0], vort, equal_nan=True, atol=1e-6)
    assert any(n.startswith("VORT_OBAN_map") for n in os.listdir(pd_))
    lone = os.path.join(tmp, "lone"); os.makedirs(lone)
    import shutil; shutil.copy(os.path.join(od, "VEL_R2_OBAN.npz"), lone)
    with pytest.raises(SystemExit) as e:
        gurt_cli.main(["obanplot", os.path.join(lone, "VEL_R2_OBAN.npz"), "--derive", "divergence", "-o", pd_])
    assert "not found" in str(e.value)
    # a second radar with one scan only (carried with --motion), and vectors drawn from the stacks
    d3 = _radar2_files(os.path.join(tmp, "x"), [7.0], 3.0, 0.0, shift=0.0)
    od3 = os.path.join(tmp, "o3")
    one = ["oban", os.path.join(d1, "*.nc"), "--radar2", os.path.join(d3, "*.nc"), "--field", "VEL", "--center", "1.05,1.5",
           "--half-km", "0.4", "--dx", "30", "--kappa", "0.0097", "--motion", "15,0", "--times", "7", "--plots", "-o", od3]
    assert gurt_cli.main(one) == 0
    assert any(n.startswith("WSPD_OBAN_map") for n in os.listdir(od3))
    assert np.nanmax(np.load(os.path.join(od3, "WSPD_OBAN.npz"))["WSPD_OBAN"]) > 45.0
    # explicit errors
    for bad, msg in ((["--retrieve", "tangential"], "--radar2 goes with"), (["--paper"], "not available")):
        with pytest.raises(SystemExit) as e:
            gurt_cli.main(args + bad)
        assert msg in str(e.value)
    with pytest.raises(SystemExit) as e:
        gurt_cli.main(["oban", os.path.join(d1, "*.nc"), "--field", "VEL", "--center", "1,1.5", "--half-km", "0.4", "--retrieve", "dual"])
    assert "--radar2" in str(e.value)
    with pytest.raises(SystemExit) as e:
        gurt_cli.main(args[:-6] + ["--times", "30", "-o", od])
    assert "outside the second radar" in str(e.value)
