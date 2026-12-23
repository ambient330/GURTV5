import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from edit import oban, vortexvar as vv


def _setup(vm=70.0, infl=0.2, rm=0.25):
    xs = np.arange(-6.3, 1.7, 0.06); ys = np.arange(1.0, 9.0, 0.06)
    grid = (xs[0], ys[0], 0.06, 0.06, len(xs), len(ys))
    X, Y = np.meshgrid(xs, ys); c = (-2.3, 5.0); mot = (8.6, 1.7)
    px, py = X - c[0], Y - c[1]; r = np.hypot(px, py) + 1e-9
    vt = np.where(r < rm, vm * r / rm, vm * rm / r); vr_ = -infl * vt
    u = -vt * py / r + vr_ * px / r + mot[0]; v = vt * px / r + vr_ * py / r + mot[1]
    rr = np.hypot(X, Y)
    return grid, X, Y, c, mot, rm, u, v, u * X / rr + v * Y / rr, r


def test_adjoints():
    rng = np.random.default_rng(0)
    f = rng.normal(size=(30, 40)); g = rng.normal(size=(30, 40))
    assert abs(np.vdot(vv._dx(f, 0.1), g) - np.vdot(f, vv._dxT(g, 0.1))) < 1e-9
    assert abs(np.vdot(vv._dy(f, 0.1), g) - np.vdot(f, vv._dyT(g, 0.1))) < 1e-9
    grid, X, Y, c, mot, rm, *_ = _setup()
    pol = vv._Polar(X, Y, c, rm, 0.04, 2.0, 1.0, 3.0)
    w = rng.normal(size=pol.n); h = rng.normal(size=X.shape)
    assert abs(np.vdot(pol.sqrt_b(w), h) - np.vdot(w, pol.sqrt_bT(h))) < 1e-8 * pol.n
    ring = (np.hypot(X - c[0], Y - c[1]) > 0.2) & (np.hypot(X - c[0], Y - c[1]) < 0.4)
    vs = np.array([pol.sqrt_b(rng.normal(size=pol.n)) for _ in range(50)])
    assert 0.7 < vs[:, ring].var() < 1.4           # the square root has unit variance


def test_recovers_a_vortex_and_fills_the_gap():
    grid, X, Y, c, mot, rm, u, v, VR, r = _setup()
    res = vv.retrieve_variational(VR, grid, c, mot)
    assert abs(res["rmw_km"] - rm) < 0.05
    ann = (r > 0.5 * rm) & (r < 2.5 * rm)
    err = np.hypot(res["u"] - u, res["v"] - v)
    assert np.sqrt(np.nanmean(err[ann] ** 2)) < 4.0
    assert 60 < np.nanmax(res["speed"]) < 90 and np.nanmax(res["vt"]) > 55
    # the line through the center along the beam: the tangential-only retrieval leaves most of it empty, this one fills it
    px, py = X - c[0], Y - c[1]
    bxc, byc = c[0] / np.hypot(*c), c[1] / np.hypot(*c)
    gap = (np.abs(-px * byc + py * bxc) < 0.12) & (r > 0.4 * rm) & (r < 2.5 * rm)
    tg = oban.retrieve_tangential(VR, grid, c, mot)
    assert np.isfinite(tg["speed"][gap]).mean() < 0.5 and np.isfinite(res["speed"][gap]).all()
    assert np.sqrt(np.nanmean(err[gap] ** 2)) < 10.0
    e_t = np.hypot(tg["u"] - u, tg["v"] - v)
    assert np.sqrt(np.nanmean(err[ann] ** 2)) < np.sqrt(np.nanmean(e_t[ann] ** 2))
    # inflow is present in the radial part (true -0.2 Vt)
    assert np.nanmin(res["vrad"]) < -3.0
    # a missing wedge of data does not break it
    V2 = VR.copy(); V2[(np.abs(px) < 0.3) & (py > 0)] = np.nan
    r2 = vv.retrieve_variational(V2, grid, c, mot)
    assert np.sqrt(np.nanmean(np.hypot(r2["u"] - u, r2["v"] - v)[ann] ** 2)) < 9.0


def test_errors_and_options():
    grid, X, Y, c, mot, rm, u, v, VR, r = _setup()
    try:
        vv.retrieve_variational(np.full_like(VR, np.nan), grid, c, mot)
        raise AssertionError("expected an error")
    except ValueError:
        pass
    res = vv.retrieve_variational(VR, grid, c, mot, rmw_km=0.3, radius_km=1.2, corr_phi=4.0, chi_ratio=0.3, sigma_obs=1.0)
    assert res["radius_km"] == 1.2 and res["rmw_km"] == 0.3 and np.isnan(res["u"][r > 1.3]).all()
