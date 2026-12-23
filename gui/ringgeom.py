# SPDX-License-Identifier: GPL-2.0-only
# GURT - Copyright (C) the GURT authors.
# This program is free software; you can redistribute it and/or modify it under
# the terms of the GNU General Public License version 2 as published by the
# Free Software Foundation. It is distributed WITHOUT ANY WARRANTY; see the
# file LICENSE for details.
"""GURT-view: View-aware range rings and azimuth spokes (pure numpy, no GUI).

The ideas come from the way SOLO3 (LROSE-solo3, UCAR BSD license, perusal/SoloSubFrame.cc) draws its overlay:
  * only the part of each ring that is inside the view is drawn (SOLO3 _RngRingArcs),
  * azimuth lines start at the first range ring instead of at the radar (SOLO3 _DrawAzimuthLines),
  * ring labels sit on one bearing - by default toward the view corner farthest from the center, so they stay
    on screen ("magic" range labels) - and are formatted with a decimal only when the interval is below 3 km,
  * azimuth labels sit at a chosen radius, on the outer side of each spoke.
This is a re-implementation (the arcs come from intersecting the circle with the four view edges), not a copy of
the SOLO3 source.  Because arcs are cut to the view, their facets can be sized in screen pixels, so a ring stays
round at any zoom.

Coordinates are km, x east / y north.  A "rect" is (x0, x1, y0, y1).  Bearings are degrees clockwise from north.
"""
import math

import numpy as np

TWO_PI = 2.0 * math.pi


def _inside(x, y, rect, eps=1e-9):
    x0, x1, y0, y1 = rect
    return (x0 - eps <= x <= x1 + eps) and (y0 - eps <= y <= y1 + eps)


def visible_arcs(r, rect, center=(0.0, 0.0)):
    """Arcs (a0, a1) in radians, counter-clockwise from +x, of the circle of radius r about `center` that lie
    inside `rect`.  a1 > a0 and a1 may exceed 2*pi (an arc across the +x axis).  A whole circle is (0, 2*pi)."""
    x0, x1, y0, y1 = rect
    cx, cy = center
    x0, x1, y0, y1 = x0 - cx, x1 - cx, y0 - cy, y1 - cy
    if r <= 0 or x1 <= x0 or y1 <= y0:
        return []
    # nearest / farthest point of the rect from the center
    nx = min(max(0.0, x0), x1) if x0 > 0 or x1 < 0 else 0.0
    ny = min(max(0.0, y0), y1) if y0 > 0 or y1 < 0 else 0.0
    if x0 > 0:
        nx = x0
    elif x1 < 0:
        nx = x1
    if y0 > 0:
        ny = y0
    elif y1 < 0:
        ny = y1
    far = max(math.hypot(x, y) for x in (x0, x1) for y in (y0, y1))
    if r < math.hypot(nx, ny) - 1e-9 or r > far + 1e-9:
        return []
    cuts = []
    for X in (x0, x1):
        if abs(X) <= r:
            a = math.acos(max(-1.0, min(1.0, X / r)))
            cuts += [a % TWO_PI, (-a) % TWO_PI]
    for Y in (y0, y1):
        if abs(Y) <= r:
            a = math.asin(max(-1.0, min(1.0, Y / r)))
            cuts += [a % TWO_PI, (math.pi - a) % TWO_PI]
    if not cuts:
        return [(0.0, TWO_PI)] if _inside(r, 0.0, (x0, x1, y0, y1)) else []
    cuts = sorted(set(round(c, 12) for c in cuts))
    pieces = []
    for i, a in enumerate(cuts):
        b = cuts[i + 1] if i + 1 < len(cuts) else cuts[0] + TWO_PI
        if b - a < 1e-12:
            continue
        m = 0.5 * (a + b)
        if _inside(r * math.cos(m), r * math.sin(m), (x0, x1, y0, y1), 1e-7):
            pieces.append([a, b])
    if not pieces:
        return []
    merged = [pieces[0]]
    for a, b in pieces[1:]:
        if abs(a - merged[-1][1]) < 1e-9:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    if len(merged) > 1 and abs(merged[-1][1] - (merged[0][0] + TWO_PI)) < 1e-9:     # join across the wrap
        merged[0][0] = merged[-1][0]
        merged.pop()
    if len(merged) == 1 and merged[0][1] - merged[0][0] > TWO_PI - 1e-9:
        return [(0.0, TWO_PI)]
    return [(a, b) for a, b in merged]


def arc_segments(r, arcs, km_per_px, center=(0.0, 0.0), sag_px=0.25, n_max=2500):
    """Start/end point pairs (2N, 3) float32 for the arcs, facets sized so the chord sags < sag_px pixels."""
    cx, cy = center
    out = []
    s = max(sag_px * km_per_px, 1e-12)
    dth = 2.0 * math.acos(max(0.0, 1.0 - s / r)) if s < r else math.pi / 4
    dth = max(dth, 1e-4)
    for a0, a1 in arcs:
        n = int(min(n_max, max(2, math.ceil((a1 - a0) / dth))))
        th = np.linspace(a0, a1, n + 1)
        x, y = cx + r * np.cos(th), cy + r * np.sin(th)
        pair = np.zeros((2 * n, 3), dtype="float32")
        pair[0::2, 0], pair[0::2, 1] = x[:-1], y[:-1]
        pair[1::2, 0], pair[1::2, 1] = x[1:], y[1:]
        out.append(pair)
    return np.vstack(out) if out else np.zeros((0, 3), dtype="float32")


def clip_segment(p, q, rect):
    """Liang-Barsky clip of the segment p->q to rect; returns (p', q') or None."""
    x0, x1, y0, y1 = rect
    dx, dy = q[0] - p[0], q[1] - p[1]
    t0, t1 = 0.0, 1.0
    for pp, qq in ((-dx, p[0] - x0), (dx, x1 - p[0]), (-dy, p[1] - y0), (dy, y1 - p[1])):
        if abs(pp) < 1e-15:
            if qq < 0:
                return None
        else:
            t = qq / pp
            if pp < 0:
                if t > t1:
                    return None
                t0 = max(t0, t)
            else:
                if t < t0:
                    return None
                t1 = min(t1, t)
    if t1 - t0 < 1e-12:
        return None
    return ((p[0] + t0 * dx, p[1] + t0 * dy), (p[0] + t1 * dx, p[1] + t1 * dy))


STYLE_PX = {"dashed": (7.0, 5.0), "dotted": (1.5, 4.5)}      # (dash, gap) in screen pixels


def spoke_segments(az_interval_deg, r_from, r_to, rect, center=(0.0, 0.0), km_per_px=None, style="solid"):
    """Azimuth lines every az_interval_deg from radius r_from to r_to (clipped to the view). Returns (2N, 3).
    With style 'dashed' / 'dotted' (and km_per_px) the pattern is in screen pixels, measured from r_from, so it
    does not crawl when the view moves."""
    cx, cy = center
    segs = []
    dash_px, gap_px = STYLE_PX.get(style, (0.0, 0.0)) if km_per_px else (0.0, 0.0)
    if az_interval_deg and az_interval_deg > 0:
        az = 0.0
        while az < 360.0 - 1e-9:
            a = math.radians(az)
            sx, sy = math.sin(a), math.cos(a)
            c = clip_segment((cx + r_from * sx, cy + r_from * sy), (cx + r_to * sx, cy + r_to * sy), rect)
            if c and dash_px > 0:
                s0 = math.hypot(c[0][0] - (cx + r_from * sx), c[0][1] - (cy + r_from * sy))
                s1 = s0 + math.hypot(c[1][0] - c[0][0], c[1][1] - c[0][1])
                per, dsh = (dash_px + gap_px) * km_per_px, dash_px * km_per_px
                k0, k1 = int(math.floor(s0 / per)), int(math.ceil(s1 / per))
                if k1 - k0 > 8000:
                    dash_ok = False
                else:
                    dash_ok = True
                    for k in range(k0, k1 + 1):
                        u0, u1 = max(k * per, s0), min(k * per + dsh, s1)
                        if u1 - u0 > 1e-9:
                            segs += [[cx + (r_from + u0) * sx, cy + (r_from + u0) * sy, 0.0],
                                     [cx + (r_from + u1) * sx, cy + (r_from + u1) * sy, 0.0]]
                if not dash_ok:
                    segs += [[c[0][0], c[0][1], 0.0], [c[1][0], c[1][1], 0.0]]
            elif c:
                segs += [[c[0][0], c[0][1], 0.0], [c[1][0], c[1][1], 0.0]]
            az += az_interval_deg
    return np.asarray(segs, dtype="float32").reshape(-1, 3)


def far_corner_bearing(rect, center=(0.0, 0.0)):
    """Bearing (deg clockwise from north) from `center` to the view corner farthest from it."""
    x0, x1, y0, y1 = rect
    best = max(((x, y) for x in (x0, x1) for y in (y0, y1)),
               key=lambda c: math.hypot(c[0] - center[0], c[1] - center[1]))
    return math.degrees(math.atan2(best[0] - center[0], best[1] - center[1])) % 360.0


def ring_label_text(r, interval_km):
    return f"{r:.1f}" if interval_km < 3 else f"{r:.0f}"


def thin_every(interval_km, km_per_px, min_px=26.0):
    """Label every n-th ring so labels are at least min_px apart on screen."""
    return max(1, int(math.ceil(min_px / max(interval_km / max(km_per_px, 1e-12), 1e-9))))


def ring_labels(radii, bearing_deg, rect, center=(0.0, 0.0), every=1, fmt=None, interval_km=None):
    """[(x, y, text)] of ring labels on one bearing; labels outside the view are dropped.
    Anchoring (SOLO3): a bearing on the east half puts the text to the left of its ring (anchor 'right')."""
    cx, cy = center
    a = math.radians(bearing_deg)
    out = []
    for i, r in enumerate(radii):
        if i % max(1, every):
            continue
        x, y = cx + r * math.sin(a), cy + r * math.cos(a)
        if _inside(x, y, rect):
            out.append((x, y, fmt(r) if fmt else ring_label_text(r, interval_km if interval_km else r)))
    return out


def label_anchor(bearing_deg):
    """vispy (anchor_x, anchor_y) for a ring label at this bearing (text sits inside the ring)."""
    ax = "right" if 0.0 < bearing_deg <= 180.0 else "left"
    ay = "top" if (bearing_deg > 90.0 and bearing_deg < 270.0) else "bottom"
    return ax, ay


def azimuth_labels(az_interval_deg, label_radius_km, rect, center=(0.0, 0.0)):
    """(east_side, west_side) lists of (x, y, 'az') for spoke labels at label_radius_km.  East-side labels
    (az <= 180) are right-anchored, west-side left-anchored, as in SOLO3."""
    east, west = [], []
    if not (az_interval_deg and az_interval_deg > 0 and label_radius_km and label_radius_km > 0):
        return east, west
    az = 0.0
    while az < 360.0 - 1e-9:
        a = math.radians(az)
        x, y = center[0] + label_radius_km * math.sin(a), center[1] + label_radius_km * math.cos(a)
        if _inside(x, y, rect):
            (east if az <= 180.0 else west).append((x, y, f"{az:.0f}"))
        az += az_interval_deg
    return east, west


def dashed_arc_segments(r, arcs, km_per_px, center=(0.0, 0.0), dash_px=7.0, gap_px=5.0, sag_px=0.25):
    """Like arc_segments, but dashed: dash and gap lengths are in screen pixels and the pattern is anchored to the
    angle 0 axis, so it does not crawl when the view is panned.  Returns (2N, 3) float32 start/end pairs."""
    cx, cy = center
    s = max(sag_px * km_per_px, 1e-12)
    dth = 2.0 * math.acos(max(0.0, 1.0 - s / r)) if s < r else math.pi / 4
    dth = max(dth, 1e-4)
    period = (dash_px + gap_px) * km_per_px / r
    dash = dash_px * km_per_px / r
    nseg = int(max(1, math.ceil(dash / dth)))
    out = []
    split = []
    for a0, a1 in arcs:                          # keep the dash lattice on [0, 2 pi) so the seam never moves
        if a1 > TWO_PI + 1e-12:
            split += [(a0, TWO_PI), (0.0, a1 - TWO_PI)]
        else:
            split.append((a0, a1))
    for a0, a1 in split:
        k0, k1 = int(math.floor(a0 / period)), int(math.ceil(a1 / period))
        if k1 - k0 > 6000:                      # absurdly fine at this zoom: draw it solid instead
            out.append(arc_segments(r, [(a0, a1)], km_per_px, center, sag_px))
            continue
        st = np.arange(k0, k1 + 1) * period
        en = st + dash
        st, en = np.maximum(st, a0), np.minimum(en, a1)
        ok = en - st > 1e-9
        st, en = st[ok], en[ok]
        if not len(st):
            continue
        th = st[:, None] + (en - st)[:, None] * np.linspace(0.0, 1.0, nseg + 1)[None, :]
        x, y = cx + r * np.cos(th), cy + r * np.sin(th)
        n = len(st) * nseg
        pair = np.zeros((2 * n, 3), dtype="float32")
        pair[0::2, 0], pair[0::2, 1] = x[:, :-1].ravel(), y[:, :-1].ravel()
        pair[1::2, 0], pair[1::2, 1] = x[:, 1:].ravel(), y[:, 1:].ravel()
        out.append(pair)
    return np.vstack(out) if out else np.zeros((0, 3), dtype="float32")


def styled_ring_segments(r, arcs, km_per_px, center=(0.0, 0.0), style="solid"):
    """Ring arcs in the given line style (solid / dashed / dotted), dash lengths in screen pixels."""
    if style in STYLE_PX:
        d, g = STYLE_PX[style]
        return dashed_arc_segments(r, arcs, km_per_px, center, d, g)
    return arc_segments(r, arcs, km_per_px, center)
