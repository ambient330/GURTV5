# SPDX-License-Identifier: GPL-2.0-only
"""Vortex-following interpolation, fixed footprint, single-radar wind estimate, max mean wind."""
import os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from edit import oban
from test_oban import make_sweep, rankine_vr


def _scans(u=10.0, gap=7.0, hole=False):
    out = []
    for i in range(2):
        sw = make_sweep(1500.0 + u * gap * i, 1500.0, u=(u, 0.0))
        if hole:                                     # a missing sector that is the same in every scan
            v = np.ma.array(sw.fields["VEL"])
            v[(sw.azimuth > 36) & (sw.azimuth < 52), :] = np.ma.masked
            sw.fields["VEL"] = v
        out.append((sw, gap * i))
    return out


def test_footprint_stays_put():
    scans = _scans(u=30.0, hole=True)
    kw = dict(dx_m=40.0, center_km=(1.6, 1.5), half_km=1.2, kappa=0.004)
    fixed = oban.interpolate_in_time(scans, "VEL", 3.5, motion=(30.0, 0.0), **kw)
    moving = oban.interpolate_in_time(scans, "VEL", 3.5, motion=(30.0, 0.0), fixed_footprint=False, **kw)
    ref = np.isfinite(oban.analyze_sweep(scans[0][0], "VEL", grid=fixed["grid"], kappa=0.004, **{"npass": 1})["z"])
    ok = np.isfinite(fixed["z"])
    assert ok.sum() > 100
    assert not (ok & ~ref).any()                     # nothing valid outside the real footprint
    assert (np.isfinite(moving["z"]) & ~ref).any()   # the old behavior slid it


def test_background_does_not_move_with_taper():
    scans = []
    for i in range(2):                               # a uniform 10 m/s wind plus a weak vortex that moves
        sw = make_sweep(1500.0 + 210.0 * i, 1500.0, vmax=1.0, u=(10.0, 0.0))
        scans.append((sw, 7.0 * i))
    cen = [(1.5, 1.5), (1.71, 1.5)]
    kw = dict(dx_m=40.0, center_km=(1.6, 1.5), half_km=1.2, kappa=0.004, fixed_footprint=False)
    whole = oban.interpolate_in_time(scans, "VEL", 3.5, motion=(30.0, 0.0), **kw)
    part = oban.interpolate_in_time(scans, "VEL", 3.5, motion=(30.0, 0.0), follow_km=0.25, track_centers=cen, **kw)
    still = oban.analyze_sweep(scans[0][0], "VEL", grid=whole["grid"], kappa=0.004)["z"]
    xs, ys = oban.grid_xy(whole["grid"])
    X, Y = np.meshgrid(xs, ys)
    far = (np.hypot(X - 1.6, Y - 1.5) > 0.9) & np.isfinite(part["z"]) & np.isfinite(still) & np.isfinite(whole["z"])
    assert far.sum() > 50
    ep = np.abs(part["z"][far] - still[far]).mean(); ew = np.abs(whole["z"][far] - still[far]).mean()
    assert ep < 0.5 * ew and ep < 0.02, (ep, ew)                   # background stays put; carrying everything moves it


def test_tangential_retrieval():
    az = np.arange(0.0, 360.0, 0.5); rng = np.arange(500.0, 3500.0, 25.0)
    vr = rankine_vr(az, rng, 1500.0, 1500.0, vmax=50.0, rc=150.0, u=(8.0, 3.0))
    sw = make_sweep(1500.0, 1500.0, vmax=50.0, u=(8.0, 3.0))
    x, y, v, _, _ = oban.sweep_points(sw, "VEL")
    grid = oban.make_grid(x, y, 0.03, center_km=(1.5, 1.5), half_km=0.5)
    z, _ = oban.oban2d(x, y, v, grid, "barnes", 0.002, 0.3, 2)
    r = oban.retrieve_tangential(z, grid, (1.5, 1.5), motion=(8.0, 3.0))
    xs, ys = oban.grid_xy(grid)
    X, Y = np.meshgrid(xs, ys)
    rr = np.hypot(X - 1.5, Y - 1.5) * 1000.0
    m = np.isfinite(r["vt"]) & (rr > 100) & (rr < 400)
    assert m.sum() > 100
    truth = np.where(rr < 150.0, 50.0 * rr / 150.0, 50.0 * 150.0 / np.maximum(rr, 1))
    assert np.abs(r["vt"][m] - truth[m]).mean() < 2.0
    peak = np.nanmax(r["speed"])
    assert 45.0 < peak < 62.0
    assert np.isnan(r["vt"][np.abs(r["aspect"]) < 0.3]).all()


def test_max_mean_wind():
    nt = 9
    grid = (0.0, 0.0, 0.1, 0.1, 5, 4)
    zs = np.zeros((nt, 4, 5)); zs[4, 2, 3] = 10.0; zs[3, 2, 3] = 6.0; zs[5, 2, 3] = 6.0
    t = np.arange(nt) * 1.0
    rows = {r["window_s"]: r for r in oban.max_mean_wind(zs, t, grid, windows=(2.0, 3.0, 20.0))}
    assert rows[0.0]["value"] == 10.0 and rows[0.0]["t_s"] == 4.0
    assert abs(rows[2.0]["value"] - (6 + 10 + 6) / 3) < 1e-9          # samples at 3, 4, 5
    assert abs(rows[3.0]["value"] - (6 + 10 + 6) / 3) < 1e-9 or rows[3.0]["value"] < 10.0
    assert 20.0 not in rows                                            # does not fit in the record
    assert abs(rows[2.0]["x_km"] - 0.3) < 1e-9 and abs(rows[2.0]["y_km"] - 0.2) < 1e-9


def test_auto_kappa_uses_range_of_the_window():
    import types
    from edit import oban
    rng = np.arange(1, 400) * 150.0
    az = np.arange(0, 360, 0.5)
    sw = types.SimpleNamespace(ranges=rng, azimuth=az)
    k_med = oban.auto_kappa(sw)                       # median range about 30 km
    k_near = oban.auto_kappa(sw, (-4.9, 4.5))         # vortex at 6.7 km: gate-limited
    assert k_near < k_med / 2 and abs(k_near - 5.052 * (2 * 0.15 / np.pi) ** 2) < 1e-9
    g = oban.make_grid(np.array([0.0]), np.array([0.0]), 0.06, (-4.9, 4.5), 3.0)
    assert oban.window_center(g, sw) == (-4.9 + 0.0, 4.5 + 0.0) or np.allclose(oban.window_center(g, sw), (-4.9, 4.5), atol=0.06)
    big = oban.make_grid(np.array([-30.0, 30.0]), np.array([-30.0, 30.0]), 0.5)
    assert oban.window_center(big, sw) is None
