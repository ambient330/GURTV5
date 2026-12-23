# SPDX-License-Identifier: GPL-2.0-only
# GURT - Copyright (C) the GURT authors.
# This program is free software; you can redistribute it and/or modify it under
# the terms of the GNU General Public License version 2 as published by the
# Free Software Foundation. It is distributed WITHOUT ANY WARRANTY; see the
# file LICENSE for details.
"""GURT-edit: Horizontal wind from two radars' radial velocities on one grid (2-D dual-Doppler synthesis).

Each radar measures the wind component along its beam.  On a nearly horizontal scan, with the beam unit vector
b_i = (x - x_i, y - y_i) / |...| (ground projection), the radial velocity corrected for elevation is
    VR_i / cos(el_i) = u b_ix + v b_iy          (vertical motion and fall speed neglected)
For two radars this is a 2 x 2 linear system with determinant  det = b_1 x b_2 = sin(BBA), BBA being the angle between
the two beams.  Solving it gives u and v directly:
    u = (VR_1c b_2y - VR_2c b_1y) / det ,   v = (VR_2c b_1x - VR_1c b_2x) / det
Near the baseline (BBA close to 0 or 180 degrees) the system is nearly singular and noise is amplified by about 1/sin(BBA)
(the standard result for dual-Doppler geometry), so grid points with BBA outside [min_bba, 180 - min_bba] are left
empty.  The two grids must be for the same instant (interpolate each radar to the common time first, with the vortex
motion; see oban.interpolate_in_time).
"""
import math

import numpy as np

from edit.oban import grid_xy


def beam_angle(X, Y, o1, o2):
    """Between-beam angle (degrees, 0..180) at the points (X, Y) km for radars at o1 and o2 (x, y km)."""
    ax, ay = X - o1[0], Y - o1[1]
    bx, by = X - o2[0], Y - o2[1]
    with np.errstate(invalid="ignore", divide="ignore"):
        c = (ax * bx + ay * by) / (np.hypot(ax, ay) * np.hypot(bx, by))
    return np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))


def vortex_components(u, v, grid, center, motion=(0.0, 0.0)):
    """Tangential (cyclonic positive) and radial (outflow positive) parts of the wind relative to the vortex: the
    ground-relative u, v minus `motion`, about `center` (x, y km).  Returns dict(vt, vrad)."""
    xs, ys = grid_xy(grid)
    X, Y = np.meshgrid(xs, ys)
    rx, ry = X - center[0], Y - center[1]
    rr = np.hypot(rx, ry)
    with np.errstate(invalid="ignore", divide="ignore"):
        us, vs = np.asarray(u, float) - motion[0], np.asarray(v, float) - motion[1]
        return {"vt": np.where(rr > 0, (-us * ry + vs * rx) / rr, np.nan),
                "vrad": np.where(rr > 0, (us * rx + vs * ry) / rr, np.nan)}


def synthesize_horizontal(vr1, vr2, grid, origin1=(0.0, 0.0), origin2=(0.0, 0.0), elev1_deg=0.0, elev2_deg=0.0,
                          min_bba=30.0, center=None, motion=(0.0, 0.0)):
    """u, v from the radial velocities `vr1`, `vr2` (m/s, 2-D arrays on `grid`, NaN where missing) of radars at
    `origin1` and `origin2` (km in the grid's frame).  Points with a between-beam angle outside
    [min_bba, 180 - min_bba] degrees, within 50 m of a radar, or where either input is missing are NaN.
    `center` (x, y km) adds the vortex-relative wind (the ground-relative wind minus `motion`): tangential `vt`
    (cyclonic positive) and radial `vrad` (outflow positive) about the center.
    Returns dict(u, v, speed, bba, err_gain, vt, vrad); err_gain = 1/sin(BBA) scales the radial-velocity error
    (an error s in each VR gives roughly s * sqrt(2) / sin(BBA) in the wind components)."""
    if not (0.0 < min_bba < 90.0):
        raise ValueError("min_bba must be between 0 and 90 degrees")
    xs, ys = grid_xy(grid)
    X, Y = np.meshgrid(xs, ys)
    vr1 = np.asarray(vr1, float); vr2 = np.asarray(vr2, float)
    if vr1.shape != X.shape or vr2.shape != X.shape:
        raise ValueError("the radial-velocity grids do not match the analysis grid")
    with np.errstate(invalid="ignore", divide="ignore"):
        r1 = np.hypot(X - origin1[0], Y - origin1[1]); r2 = np.hypot(X - origin2[0], Y - origin2[1])
        b1x, b1y = (X - origin1[0]) / r1, (Y - origin1[1]) / r1
        b2x, b2y = (X - origin2[0]) / r2, (Y - origin2[1]) / r2
        det = b1x * b2y - b1y * b2x
        c1 = vr1 / max(math.cos(math.radians(elev1_deg)), 1e-3)
        c2 = vr2 / max(math.cos(math.radians(elev2_deg)), 1e-3)
        ok = (np.abs(det) >= math.sin(math.radians(min_bba))) & (r1 > 0.05) & (r2 > 0.05) & np.isfinite(c1) & np.isfinite(c2)
        u = np.where(ok, (c1 * b2y - c2 * b1y) / det, np.nan)
        v = np.where(ok, (c2 * b1x - c1 * b2x) / det, np.nan)
        gain = np.where(ok, 1.0 / np.abs(det), np.nan)
    out = {"u": u, "v": v, "speed": np.hypot(u, v), "bba": beam_angle(X, Y, origin1, origin2), "err_gain": gain}
    if center is not None:
        out.update(vortex_components(u, v, grid, center, motion))
    return out
