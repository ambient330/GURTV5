# SPDX-License-Identifier: GPL-2.0-only
# GURT - Copyright (C) the GURT authors.
# This program is free software; you can redistribute it and/or modify it under
# the terms of the GNU General Public License version 2 as published by the
# Free Software Foundation. It is distributed WITHOUT ANY WARRANTY; see the
# file LICENSE for details.
"""GURT-edit: Wind vectors (arrows / barbs) from gridded U, V, as plain line segments.

Used by the matplotlib plots (oban_plots) and by the PPI canvas overlay (gui/vector_overlay), so both draw the same
thing.  Everything is in km (x east, y north); U, V in m/s; barbs are labeled in knots (a pennant is 50 kt, a full
barb 10 kt, a half barb 5 kt).
"""
import numpy as np

MS_TO_KT = 1.0 / 0.514444


def subsample(xs, ys, u, v, spacing_km):
    """Every n-th grid point (n from the grid step and `spacing_km`) where U and V are valid.
    Returns x, y, u, v as 1-D arrays."""
    xs = np.asarray(xs, float); ys = np.asarray(ys, float)
    dx = float(np.median(np.abs(np.diff(xs)))) if len(xs) > 1 else 1.0
    dy = float(np.median(np.abs(np.diff(ys)))) if len(ys) > 1 else 1.0
    nx = max(1, int(round(spacing_km / dx))); ny = max(1, int(round(spacing_km / dy)))
    # start at a multiple of the step so the sample points do not jump when the window changes size
    ix = np.arange(nx // 2, len(xs), nx); iy = np.arange(ny // 2, len(ys), ny)
    X, Y = np.meshgrid(xs[ix], ys[iy])
    U = np.asarray(u, float)[np.ix_(iy, ix)]; V = np.asarray(v, float)[np.ix_(iy, ix)]
    ok = np.isfinite(U) & np.isfinite(V)
    return X[ok], Y[ok], U[ok], V[ok]


def auto_spacing(xs, ys, n_across=22):
    """A spacing that gives about `n_across` vectors across the longer side of the grid."""
    span = max(abs(float(xs[-1] - xs[0])), abs(float(ys[-1] - ys[0])), 1e-6)
    return span / n_across


def arrow_segments(x, y, u, v, spacing_km, ref_speed=60.0, head=0.28, min_speed=0.5):
    """Line segments (n, 2, 2) for arrows centered on (x, y): a `ref_speed` m/s wind is 1.6 spacings long.
    Calm points (< min_speed) are dropped."""
    x = np.asarray(x, float); y = np.asarray(y, float); u = np.asarray(u, float); v = np.asarray(v, float)
    sp = np.hypot(u, v)
    k = sp >= min_speed
    x, y, u, v, sp = x[k], y[k], u[k], v[k], sp[k]
    if x.size == 0:
        return np.zeros((0, 2, 2))
    L = 1.6 * spacing_km * sp / ref_speed                 # arrow length, km
    ex, ey = u / sp, v / sp                               # unit vector along the wind
    tail = np.column_stack([x - 0.5 * L * ex, y - 0.5 * L * ey])
    tip = np.column_stack([x + 0.5 * L * ex, y + 0.5 * L * ey])
    h = head * L
    ang = np.radians(25.0)
    segs = [np.stack([tail, tip], 1)]
    for s in (+1, -1):
        c, sn = np.cos(s * ang), np.sin(s * ang)
        bx = -(ex * c - ey * sn); by = -(ex * sn + ey * c)   # back along the shaft, rotated
        segs.append(np.stack([tip, tip + h[:, None] * np.column_stack([bx, by])], 1))
    return np.concatenate(segs, 0)


def barb_segments(x, y, u, v, spacing_km, min_kt=2.5):
    """Line segments (n, 2, 2) for standard wind barbs at (x, y).  The staff points toward where the wind comes from
    (the barb sits on the upwind end).  Speeds are rounded to 5 kt; flags are drawn as open triangles (3 segments)."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    u = np.asarray(u, float) * MS_TO_KT; v = np.asarray(v, float) * MS_TO_KT
    sp = np.hypot(u, v)
    segs = []
    L = 0.9 * spacing_km                                   # staff length
    step = 0.13 * L                                        # gap between barbs along the staff
    blen = 0.42 * L                                        # full-barb length
    for xi, yi, ui, vi, si in zip(x, y, u, v, sp):
        if si < min_kt:
            continue
        ex, ey = -ui / si, -vi / si                        # from the point toward the upwind end
        px, py = ey, -ex                                   # barbs on the north side of a westerly staff (northern hemisphere)
        o = np.array([xi, yi]); e = np.array([ex, ey]); p = np.array([px, py])
        n5 = int(round(si / 5.0))
        flags, n5 = divmod(n5, 10)
        fulls, half = divmod(n5, 2)
        segs.append([o, o + L * e])
        pos = L
        for _ in range(flags):
            a = o + pos * e
            b = a + blen * p + 0.0 * e
            c = o + (pos - step) * e
            segs.extend([[a, b], [b, c]])
            pos -= step * 1.2
        for _ in range(fulls):
            a = o + pos * e
            segs.append([a, a + blen * p - 0.35 * step * e])
            pos -= step
        if half:
            if pos >= L - 1e-9 and not flags and not fulls:
                pos -= step                                 # a lone half barb is set in from the end
            a = o + pos * e
            segs.append([a, a + 0.5 * blen * p - 0.18 * step * e])
    return np.array(segs, float).reshape(-1, 2, 2) if segs else np.zeros((0, 2, 2))


def vector_segments(style, x, y, u, v, spacing_km, ref_speed=60.0):
    if style == "barb":
        return barb_segments(x, y, u, v, spacing_km)
    return arrow_segments(x, y, u, v, spacing_km, ref_speed)


def stack_t0_unix(attrs):
    """Clock time (Unix seconds, UTC) of a stack's time zero, i.e. of the first scan it was made from: the stored
    `t0_unix` if the stack has one, else read from the first source file's name (DORADE swp.1YYMMDDhhmmss...), else None."""
    import calendar
    import re
    try:
        t0 = float((attrs or {}).get("t0_unix", -1.0))
        if t0 > 0:
            return t0
    except (TypeError, ValueError):
        pass
    src = str((attrs or {}).get("source_files", ""))
    for name in src.split(";"):
        m = re.search(r"swp\.1?(\d{2})(\d{2})(\d{2})(\d{2})(\d{2})(\d{2})", name)
        if m:
            yy, mo, dd, hh, mi, ss = (int(g) for g in m.groups())
            return float(calendar.timegm((2000 + yy, mo, dd, hh, mi, ss)))
        break                                              # only the first file defines time zero
    return None


def clock_label(t0_unix, t_s):
    """'22:01:18Z' for stack time t_s (a blank string when the clock time is unknown)."""
    import datetime
    if t0_unix is None:
        return ""
    return datetime.datetime.fromtimestamp(t0_unix + float(t_s), datetime.timezone.utc).strftime("%H:%M:%S.%f")[:-5] + "Z"
