# SPDX-License-Identifier: GPL-2.0-only
"""View-aware rings and spokes."""
import math, os, sys
import numpy as np
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."), os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "gui")]
import ringgeom as g


def arc_len(arcs):
    return sum(b - a for a, b in arcs)


def brute(r, rect, center=(0, 0), n=20000):
    th = np.linspace(0, 2 * math.pi, n, endpoint=False)
    x, y = center[0] + r * np.cos(th), center[1] + r * np.sin(th)
    m = (x >= rect[0]) & (x <= rect[1]) & (y >= rect[2]) & (y <= rect[3])
    return m.mean() * 2 * math.pi


def test_arcs_match_brute_force():
    rng = np.random.default_rng(3)
    for _ in range(300):
        x0, y0 = rng.uniform(-30, 30, 2)
        w, h = rng.uniform(0.5, 40, 2)
        rect = (x0, x0 + w, y0, y0 + h)
        c = tuple(rng.uniform(-10, 10, 2))
        r = rng.uniform(0.2, 45)
        arcs = g.visible_arcs(r, rect, c)
        assert abs(arc_len(arcs) - brute(r, rect, c)) < 6e-3 * 2 * math.pi + 1e-3, (r, rect, c, arcs)


def test_whole_circle_and_none():
    assert g.visible_arcs(5, (-10, 10, -10, 10)) == [(0.0, 2 * math.pi)]
    assert g.visible_arcs(5, (20, 30, 20, 30)) == []
    assert g.visible_arcs(50, (-10, 10, -10, 10)) == []
    assert g.visible_arcs(5, (-1, 1, -1, 1)) == []


def test_segments_follow_arc_and_sag():
    rect = (99.9, 100.1, -0.1, 0.1)            # 200 m window on a 100 km ring
    arcs = g.visible_arcs(100.0, rect)
    kpp = 0.2 / 800
    seg = g.arc_segments(100.0, arcs, kpp)
    assert 2 <= len(seg) // 2 <= 60                     # not 361 chords of the whole ring
    r = np.hypot(seg[:, 0], seg[:, 1])
    assert np.allclose(r, 100.0, atol=1e-3)
    assert seg[:, 0].min() >= 99.9 - 1e-4 and seg[:, 0].max() <= 100.1 + 1e-4
    far = g.arc_segments(100.0, g.visible_arcs(100.0, (-150, 150, -150, 150)), 300 / 800)
    assert len(far) // 2 < 2500 and np.allclose(np.hypot(far[:, 0], far[:, 1]), 100.0, atol=1e-3)


def test_spokes_start_at_first_ring_and_clip():
    s = g.spoke_segments(90.0, 50.0, 150.0, (-200, 200, -200, 200))
    assert len(s) == 8
    r0 = np.hypot(s[0::2, 0], s[0::2, 1]); r1 = np.hypot(s[1::2, 0], s[1::2, 1])
    assert np.allclose(r0, 50.0, atol=1e-4) and np.allclose(r1, 150.0, atol=1e-4)
    s2 = g.spoke_segments(90.0, 50.0, 150.0, (60, 80, -5, 5))      # only the east spoke crosses the view
    assert len(s2) == 2 and abs(s2[0, 0] - 60) < 1e-4 and abs(s2[1, 0] - 80) < 1e-4


def test_labels():
    rect = (-10, 30, -20, 5)
    b = g.far_corner_bearing(rect)
    assert abs(b - (math.degrees(math.atan2(30, -20)) % 360)) < 1e-9     # lower-right corner is the farthest
    assert g.ring_label_text(2.0, 2.0) == "2.0" and g.ring_label_text(50.0, 50.0) == "50"
    lab = g.ring_labels([5, 10, 15, 20], b, rect, interval_km=5)
    assert lab and all(rect[0] <= x <= rect[1] and rect[2] <= y <= rect[3] for x, y, _ in lab)
    assert g.thin_every(1.0, 0.1) == 3 and g.thin_every(50.0, 0.1) == 1
    assert g.label_anchor(90.0) == ("right", "bottom") and g.label_anchor(225.0) == ("left", "top")
    e, w = g.azimuth_labels(90.0, 20.0, (-50, 50, -50, 50))
    assert [t for *_, t in e] == ["0", "90", "180"] and [t for *_, t in w] == ["270"]


def test_dashed_arcs_are_stable_under_pan():
    kpp = 0.01
    a = g.dashed_arc_segments(5.0, g.visible_arcs(5.0, (-6, 6, -6, 6)), kpp)
    b = g.dashed_arc_segments(5.0, g.visible_arcs(5.0, (-6, 6, -1, 6)), kpp)         # view panned: lower part cut away
    assert len(a) > 0 and len(b) > 0 and len(b) < len(a)
    assert np.allclose(np.hypot(a[:, 0], a[:, 1]), 5.0, atol=1e-3)
    key = lambda p: {(round(float(x), 3), round(float(y), 3)) for x, y in p[0::2, :2] if y > -0.9}
    assert key(a) == key(b)                                                               # same dashes where both show
    total = np.hypot(*(a[1::2, :2] - a[0::2, :2]).T).sum()
    assert 0.5 < total / (2 * math.pi * 5.0) < 0.7                                      # 7 of 12 px drawn


def test_styles_use_pixels_not_km():
    kpp = 0.02                                     # 36 px per km zoom, 150 km range: dashes must still be ~7 px
    arcs = g.visible_arcs(50.0, (40, 60, -5, 5))
    seg = g.styled_ring_segments(50.0, arcs, kpp, style="dashed")
    ln = np.hypot(*(seg[1::2, :2] - seg[0::2, :2]).T)
    assert ln.max() < 8 * kpp * 1.05
    sp = g.spoke_segments(90.0, 5.0, 100.0, (40, 60, -5, 5), km_per_px=kpp, style="dashed")
    L = np.hypot(*(sp[1::2, :2] - sp[0::2, :2]).T)
    assert len(L) > 40 and L.max() <= 7 * kpp * 1.01
    sp2 = g.spoke_segments(90.0, 5.0, 100.0, (30, 70, -5, 5), km_per_px=kpp, style="dashed")   # panned: same lattice
    key = lambda s: {round(float(x), 3) for x in s[0::2, 0] if 40.5 < x < 59.5}
    assert key(sp) == key(sp2)
