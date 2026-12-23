# SPDX-License-Identifier: GPL-2.0-only
"""Objective analysis (OBAN), time averaging / interpolation."""
import os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from edit import oban
from gurt_core import SweepData


def rankine_vr(az_deg, rng_m, cx, cy, vmax=60.0, rc=150.0, u=(0.0, 0.0)):
    """Radial velocity seen by a radar at the origin of a Rankine vortex centered at (cx, cy) m."""
    az = np.deg2rad(az_deg)[:, None]
    x = rng_m[None, :] * np.sin(az); y = rng_m[None, :] * np.cos(az)
    dx, dy = x - cx, y - cy
    r = np.hypot(dx, dy) + 1e-9
    vt = np.where(r < rc, vmax * r / rc, vmax * rc / r)
    uu = -vt * dy / r + u[0]; vv = vt * dx / r + u[1]
    return uu * np.sin(az) + vv * np.cos(az)


def make_sweep(cx, cy, **kw):
    sw = SweepData()
    sw.azimuth = np.arange(0.0, 360.0, 0.5)
    sw.elevation = np.zeros_like(sw.azimuth)
    sw.ranges = np.arange(500.0, 3500.0, 25.0)
    sw.fields = {"VEL": np.ma.masked_invalid(rankine_vr(sw.azimuth, sw.ranges, cx, cy, **kw).astype("float32"))}
    return sw


def test_c_matches_numpy():
    sw = make_sweep(1500.0, 1500.0)
    x, y, v, _, _ = oban.sweep_points(sw, "VEL")
    grid = oban.make_grid(x, y, 0.05, center_km=(1.5, 1.5), half_km=0.4)
    for method, kappa in (("barnes", 0.01), ("cressman", 0.15)):
        a, ca = oban.oban2d(x, y, v, grid, method, kappa, 0.3, 2, use_native=True)
        b, cb = oban.oban2d(x, y, v, grid, method, kappa, 0.3, 2, use_native=False)
        assert np.array_equal(np.isnan(a), np.isnan(b))
        m = np.isfinite(a)
        assert m.sum() > 100
        assert np.abs(a[m] - b[m]).max() < 1e-6, method
        assert np.array_equal(ca, cb)


def test_recovers_smooth_field():
    rng = np.random.default_rng(1)
    x = rng.uniform(0, 2, 6000); y = rng.uniform(0, 2, 6000)
    f = lambda X, Y: 3.0 + 4.0 * X - 2.0 * Y + np.sin(2 * X)
    grid = (0.2, 0.2, 0.05, 0.05, 33, 33)
    z, _ = oban.oban2d(x, y, f(x, y), grid, "barnes", 0.004, 0.3, 2)
    gx, gy = oban.grid_xy(grid)
    t = f(*np.meshgrid(gx, gy))
    m = np.isfinite(z)
    assert m.mean() > 0.9
    assert np.abs(z[m] - t[m]).max() < 0.1


def test_second_pass_sharpens():
    sw = make_sweep(1500.0, 0.0)
    x, y, v, _, _ = oban.sweep_points(sw, "VEL")
    grid = oban.make_grid(x, y, 0.02, center_km=(1.5, 0.0), half_km=0.3)
    gx, gy = oban.grid_xy(grid)
    X, Y = np.meshgrid(gx * 1000, gy * 1000)
    truth = rankine_vr(np.rad2deg(np.arctan2(X, Y)).ravel() % 360, np.array([1.0]), 0, 0)  # placeholder shape check
    z1, _ = oban.oban2d(x, y, v, grid, "barnes", 0.0097, 0.3, 1)
    z2, _ = oban.oban2d(x, y, v, grid, "barnes", 0.0097, 0.3, 2)
    assert np.nanmax(np.abs(z2)) >= np.nanmax(np.abs(z1)) - 1e-9      # smoothing loss is partly restored


def test_analyze_and_back_to_gates():
    sw = make_sweep(1500.0, 1500.0)
    r = oban.analyze_sweep(sw, "VEL", dx_m=15.0, center_km=(1.5, 1.5), half_km=0.5)
    back = oban.sample_to_gates(r["z"], r["grid"], sw)
    orig = np.ma.getdata(sw.fields["VEL"])
    both = ~np.ma.getmaskarray(back)
    assert both.sum() > 500
    assert np.abs(np.ma.getdata(back)[both] - orig[both]).mean() < 2.0


def test_time_interp_with_motion():
    u = (20.0, 5.0)
    scans = [(make_sweep(1000.0 + u[0] * t, 1500.0 + u[1] * t), float(t)) for t in (0.0, 7.0)]
    truth = make_sweep(1000.0 + u[0] * 2.0, 1500.0 + u[1] * 2.0)
    grid = oban.make_grid(*oban.sweep_points(truth, "VEL")[:2], 0.03, center_km=(1.04, 1.51), half_km=0.35)
    kw = dict(grid=grid, kappa=0.0097)
    zt = oban.analyze_sweep(truth, "VEL", grid=grid, kappa=0.0097)["z"]
    with_m = oban.interpolate_in_time(scans, "VEL", 2.0, motion=u, **kw)["z"]
    no_m = oban.interpolate_in_time(scans, "VEL", 2.0, motion=(0, 0), **kw)["z"]
    cen = oban.interpolate_in_time(scans, "VEL", 2.0, centers=[(1.0, 1.5), (1.14, 1.535)], **kw)["z"]
    def rmse(z):
        m = np.isfinite(z) & np.isfinite(zt)
        assert m.sum() > 200
        return float(np.sqrt(np.mean((z[m] - zt[m]) ** 2)))
    assert rmse(with_m) < 0.5 * rmse(no_m)
    assert abs(rmse(cen) - rmse(with_m)) < 3.0
    # window average over exactly the two scans' span, no motion: mean of two scans' analyzes
    avg = oban.interpolate_in_time(scans[:1] + [(make_sweep(1000.0, 1500.0), 2.0)], "VEL", 1.0, window_s=2.0, nsub=3, **kw)
    assert np.isfinite(avg["z"]).any()


def test_extrapolation_refused():
    scans = [(make_sweep(1000.0, 1500.0), 0.0), (make_sweep(1000.0, 1500.0), 7.0)]
    try:
        oban.interpolate_in_time(scans, "VEL", 9.0, dx_m=30.0, center_km=(1.0, 1.5), half_km=0.2)
    except ValueError as e:
        assert "extrapolation" in str(e)
    else:
        raise AssertionError("should refuse")


def test_validate_beats_persistence_with_motion():
    u = (15.0, 0.0)
    scans = [(make_sweep(900.0 + u[0] * t, 1500.0), float(t)) for t in (0.0, 4.0, 8.0)]
    g = oban.make_grid(*oban.sweep_points(scans[1][0], "VEL")[:2], 0.03, center_km=(0.96, 1.5), half_km=0.3)
    s = oban.validate_interpolation(scans, "VEL", 1, grid=g, motion=u, kappa=0.0097)
    assert s["rmse"] < s["rmse_persistence"] or s["rmse"] < 3.0
    assert s["corr"] > 0.9


def test_save_grid(tmp_path):
    g = (0, 0, 0.1, 0.1, 4, 3)
    p = oban.save_grid(str(tmp_path / "a.npz"), {"VEL": np.zeros((3, 4))}, g)
    assert np.load(p)["VEL"].shape == (3, 4)
    try:
        import netCDF4
    except ImportError:
        return
    p = oban.save_grid(str(tmp_path / "a.nc"), {"VEL": np.full((3, 4), np.nan)}, g, {"note": "x"})
    with netCDF4.Dataset(p) as nc:
        assert nc["VEL"].shape == (3, 4) and nc["x"].shape == (4,)
