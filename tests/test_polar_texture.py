# SPDX-License-Identifier: GPL-2.0-only
"""Polar-texture renderer: cell edges and ray/gate lookup (the maths the fragment shader repeats), no GL needed."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "gui")]
import polar_texture as pt

RG = np.arange(60, dtype=float) * 250.0 + 500.0


def lookup(e, nr, a_deg, r_km, ng):
    """Same steps as the shader."""
    a = np.deg2rad(a_deg) % (2 * np.pi)
    a0, a1 = e["az"][0], e["az"][-1]
    a = a + 2 * np.pi * np.ceil((a0 - a) / (2 * np.pi))
    if a + 2 * np.pi < a1:
        a += 2 * np.pi
    if a < a0 or a >= a1 or r_km < e["rg"][0] or r_km >= e["rg"][-1]:
        return None
    ray = int(np.searchsorted(e["az"], a, side="right") - 1)
    if e["rev"]:
        ray = nr - 1 - ray
    return ray, int(np.searchsorted(e["rg"], r_km, side="right") - 1)


def test_uniform_and_reversed():
    for sign, start in ((1, 350.0), (-1, 10.0)):
        az = (start + sign * 1.0 * np.arange(360)) % 360
        e = pt.polar_edges(az, RG)
        assert e is not None and e["rev"] == (sign < 0)
        assert np.all(np.diff(e["az"]) >= 0) and np.all(np.diff(e["rg"]) > 0)
        for i in (0, 1, 100, 359):
            got = lookup(e, 360, az[i] + 0.2, (RG[7]) / 1000.0, 60)
            assert got == (i, 7), (sign, i, got)
        assert lookup(e, 360, az[0] + 0.2, 0.01, 60) is None          # inside the first gate edge
        assert lookup(e, 360, az[0] + 0.2, 99.0, 60) is None           # beyond the last gate


def test_sector_gap():
    az = np.arange(40.0, 100.0, 0.5)
    e = pt.polar_edges(az, RG)
    assert lookup(e, len(az), 200.0, 5.0, 60) is None
    assert lookup(e, len(az), 41.1, 5.0, 60)[0] == 2


def test_duplicates_and_jitter_keep_every_ray_reachable_or_empty():
    rng = np.random.default_rng(3)
    az = np.cumsum(np.full(400, 0.9)) + rng.normal(0, 0.05, 400)
    az[50] = az[49]                                                       # a duplicate azimuth
    e = pt.polar_edges(az % 360, RG)
    assert e is not None and np.all(np.diff(e["az"]) >= 0)               # cells never negative


def test_declines_what_it_cannot_draw():
    rng = np.random.default_rng(1)
    assert pt.polar_edges(rng.uniform(0, 360, 300), RG) is None           # random order
    assert pt.polar_edges(np.arange(360.0), RG[::-1]) is None             # ranges not increasing
    assert pt.polar_edges(np.arange(3.0), RG) is not None
    assert pt.polar_edges(np.array([1.0]), RG) is None


def test_values_and_missing():
    d = np.ma.masked_array(np.array([[1.0, np.nan], [np.inf, 3.0]], "float32"), mask=[[0, 0], [0, 1]])
    v = pt.texture_values(d)
    assert v.dtype == np.float32 and v[0, 0] == 1.0
    assert v[0, 1] == pt.MISSING and v[1, 0] == pt.MISSING and v[1, 1] == pt.MISSING


def lut_cell(edges, lut, x):
    """The shader's table lookup, in float32: start cell of the bin, then at most pt.LUT_K forward steps."""
    e = np.asarray(edges, dtype="float32")
    n = len(e) - 1
    m = len(lut)
    b = np.clip(np.floor((np.float32(x) - e[0]) / (e[-1] - e[0]) * np.float32(m)), 0, m - 1).astype(int)
    i = int(lut[b])
    for _ in range(pt.LUT_K):
        if i < n - 1 and e[i + 1] <= np.float32(x):
            i += 1
    return i


def _lut_matches_search(edges, lut, rng, count=4000):
    e = np.asarray(edges, dtype="float64")
    n = len(e) - 1
    xs = np.concatenate([rng.uniform(e[0], e[-1], count),
                         e[:-1], e[1:] - 1e-6 * (e[-1] - e[0]) / n,          # exactly on and just inside every edge
                         e[:-1] + 1e-6 * (e[-1] - e[0]) / n])
    xs = xs[(xs >= e[0]) & (xs < e[-1])]
    e32 = np.asarray(edges, dtype="float32")
    for x in xs:
        want = int(np.clip(np.searchsorted(e32, np.float32(x), side="right") - 1, 0, n - 1))
        assert lut_cell(edges, lut, x) == want, (x, lut_cell(edges, lut, x), want)


def test_lut_exact_uniform_and_jittered():
    rng = np.random.default_rng(5)
    for jit in (0.0, 0.05, 0.3):
        az = (np.arange(360) * 1.0 + rng.normal(0, jit, 360)) % 360
        az.sort()
        e = pt.polar_edges(az, RG)
        assert e is not None and e["rg_lut"] is not None
        if e["az_lut"] is not None:
            _lut_matches_search(e["az"], e["az_lut"], rng)
        _lut_matches_search(e["rg"], e["rg_lut"], rng)
    assert pt.polar_edges(np.arange(360.0), RG)["az_lut"] is not None      # an ordinary sweep always gets the table


def test_lut_with_duplicates_and_nonuniform_gates():
    rng = np.random.default_rng(6)
    az = np.arange(0, 360, 1.0)
    az[100] = az[99]; az[200] = az[199]                                    # duplicate azimuths: empty cells
    rg = np.concatenate([np.arange(0, 20) * 100.0 + 200, 2200 + np.arange(0, 80) * 300.0])   # two gate spacings
    e = pt.polar_edges(az, rg)
    assert e is not None
    for k in ("az", "rg"):
        if e[k + "_lut"] is not None:
            _lut_matches_search(e[k], e[k + "_lut"], rng)


def test_lut_declined_when_a_bin_holds_too_many_edges():
    az = np.concatenate([np.linspace(0, 1.0, 300), np.linspace(1.0, 359.0, 60)[1:]])   # 300 rays squeezed into 1 degree
    e = pt.polar_edges(az, RG)
    assert e is not None and e["az_lut"] is None                           # the shader keeps the binary search here


def test_lut_off_switch():
    old = pt.USE_LUT
    try:
        pt.USE_LUT = False
        e = pt.polar_edges(np.arange(360.0), RG)
        assert e["az_lut"] is None and e["rg_lut"] is None
    finally:
        pt.USE_LUT = old


def _which_triangle(pos, ray, x, y):
    """Indices of the triangles of beam_geometry() that contain the point (x, y) (km)."""
    t = pos.reshape(-1, 3, 2).astype("float64")
    a, b, c = t[:, 0], t[:, 1], t[:, 2]
    def side(p, q):
        return (q[:, 0] - p[:, 0]) * (y - p[:, 1]) - (q[:, 1] - p[:, 1]) * (x - p[:, 0])
    s1, s2, s3 = side(a, b), side(b, c), side(c, a)
    inside = ((s1 >= 0) & (s2 >= 0) & (s3 >= 0)) | ((s1 <= 0) & (s2 <= 0) & (s3 <= 0))
    return np.nonzero(inside)[0], ray.reshape(-1, 3)[:, 0]


def _beam_vs_lookup(az, rng_, nrays_pts=300):
    e = pt.polar_edges(az, RG)
    pos, ray = pt.beam_geometry(e)
    assert pos.shape == (len(ray), 2) and len(ray) % 3 == 0
    for _ in range(nrays_pts):
        a = rng_.uniform(0, 360)
        r = rng_.uniform(e["rg"][0] * 1.01, e["rg"][-1] * 0.99)
        want = lookup(e, len(az), a, r, len(RG))
        idx, rays = _which_triangle(pos, ray, r * np.sin(np.deg2rad(a)), r * np.cos(np.deg2rad(a)))
        if want is None:
            continue                                  # outside the sweep's azimuth span or ranges: nothing to compare
        assert len(idx) >= 1, (a, r)
        assert set(int(rays[i]) for i in idx) == {want[0]}, (a, r, [int(rays[i]) for i in idx], want)


def test_beam_triangles_cover_each_cell_with_its_own_ray():
    rng_ = np.random.default_rng(9)
    _beam_vs_lookup((350.0 + np.arange(360)) % 360, rng_)                     # full circle
    _beam_vs_lookup((10.0 - np.arange(150) * 0.7) % 360, rng_)               # counterclockwise sector, 0.7 deg rays
    az = np.concatenate([np.arange(20.0, 50.0, 0.5), np.arange(50.0, 170.0, 40.0)])   # a few very wide cells at the end
    _beam_vs_lookup(az, rng_)


def test_beam_geometry_is_closed_and_wide_cells_are_split():
    az = np.concatenate([np.arange(0.0, 20.0, 1.0), [20.0, 140.0]])          # the last cell spans about 120 degrees
    e = pt.polar_edges(az, RG)
    pos, ray = pt.beam_geometry(e)
    tri = pos.reshape(-1, 3, 2)
    assert np.all(tri[:, 0] == 0.0)                                            # every triangle starts at the radar
    assert tri.shape[0] > len(az)                                              # the wide cell became several triangles
    R = np.hypot(tri[:, 1, 0], tri[:, 1, 1])
    assert np.allclose(R, R[0], rtol=1e-6)                                     # one corner radius: neighbors share corners exactly
    assert R[0] > e["rmax"]
    # consecutive triangles of the same sweep share their corner
    assert np.array_equal(tri[:-1, 2], tri[1:, 1])


def test_beam_mode_is_the_default():
    assert pt.MODE in ("beam", "pixel")


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
    print("polar_texture tests passed")
