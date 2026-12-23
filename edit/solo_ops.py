# SPDX-License-Identifier: GPL-2.0-only
# GURT - Copyright (C) the GURT authors.
# This program is free software; you can redistribute it and/or modify it under
# the terms of the GNU General Public License version 2 as published by the
# Free Software Foundation. It is distributed WITHOUT ANY WARRANTY; see the
"""GURT-edit: Editing operations modeled on the LROSE solo3 editor commands.

remove-ring, remove-surface, remove-storm-motion, remove-aircraft-motion, and a uniform-wind reference for unfolding.
Each function takes a masked (or NaN) 2-D field (rays x gates) and returns ``(new_masked_array, n_changed)`` without
touching the input. An optional boolean ``region`` (same shape) limits the edit to gates where it is True, which is
how the GUI applies an edit only inside a drawn boundary.
"""

import numpy as np

EARTH_RADIUS_KM = 6371.0


def _work(data):
    m = np.ma.getmaskarray(data)
    x = np.array(np.ma.getdata(data), dtype=np.float32, copy=True)
    x[m] = np.nan
    return x


def _finish(x, old):
    new = np.ma.masked_invalid(x)
    gone = np.isfinite(old) & ~np.isfinite(x)
    return new, gone


def _count_changed(old, x):
    both = np.isfinite(old) & np.isfinite(x)
    ch = (both & (np.abs(old - x) > 1e-6)) | (np.isfinite(old) != np.isfinite(x))
    return ch


def remove_ring(data, ranges_m, start_m, end_m=None, region=None):
    """solo3 remove-ring: delete every gate whose range is within [start_m, end_m] (end_m None = to the last gate)."""
    old = _work(data)
    x = old.copy()
    r = np.asarray(ranges_m, dtype=np.float64)
    hi = np.inf if end_m is None else float(end_m)
    lo = float(start_m)
    if lo > hi:
        lo, hi = hi, lo
    cols = (r >= lo) & (r <= hi)
    sel = np.broadcast_to(cols[None, :], x.shape)
    if region is not None:
        sel = sel & region
    x[sel] = np.nan
    new, gone = _finish(x, old)
    return new, int(gone.sum())


def surface_first_gate(elev_deg, max_range_m, alt_agl_m, beamwidth_deg, gate_shift=0, ranges_m=None, lat_deg=0.0):
    """Index of the first gate that sees the ground for one ray, following solo3's remove-surface; None when the
    ray never reaches the surface. Gates from this index outward are deleted (0 = the whole ray)."""
    bw = np.radians(beamwidth_deg)
    half = 0.5 * bw
    elev = np.radians(elev_deg)
    d = max_range_m * bw
    elev_limit = -0.0001
    only_two_trip = False
    if d >= alt_agl_m:
        d -= alt_agl_m
        elev_limit = np.arctan2(d, max_range_m)
        if elev > elev_limit:
            return None
        if d >= 0 and elev > -bw:
            only_two_trip = True
            g1 = 0
    if elev > elev_limit:
        return None
    if not only_two_trip:
        e = elev - half
        te = np.tan(e)
        if abs(np.sin(e)) < 1e-9 or abs(te) < 1e-9:
            return None
        earth = EARTH_RADIUS_KM * 1000.0
        rng1 = (-alt_agl_m / np.sin(e)) * (1.0 + alt_agl_m / (2.0 * earth * te * te))
        if rng1 > max_range_m or rng1 < 0:
            return None
        g1 = int(np.argmin(np.abs(np.asarray(ranges_m, dtype=np.float64) - rng1)))
    return max(0, g1 + int(gate_shift))


def remove_surface(data, elevation_deg, ranges_m, alt_agl_m, beamwidth_deg=1.0, gate_shift=0, region=None):
    """solo3 remove-surface (airborne / down-looking): for each ray whose beam reaches the ground, delete the gates from
    the surface intercept (beam center minus half the vertical beamwidth, earth-curvature corrected) outward.
    Needs the platform height above ground in meters; with alt <= 0 (a ground radar) nothing is deleted."""
    old = _work(data)
    x = old.copy()
    if not (alt_agl_m and alt_agl_m > 0):
        return np.ma.masked_invalid(x), 0
    r = np.asarray(ranges_m, dtype=np.float64)
    el = np.asarray(elevation_deg, dtype=np.float64)
    maxr = float(r[-1])
    for i in range(x.shape[0]):
        g1 = surface_first_gate(el[i], maxr, float(alt_agl_m), float(beamwidth_deg), gate_shift, r)
        if g1 is None or g1 >= x.shape[1]:
            continue
        if region is None:
            x[i, g1:] = np.nan
        else:
            seg = region[i, g1:]
            x[i, g1:][seg] = np.nan
    new, gone = _finish(x, old)
    return new, int(gone.sum())


def _angle_diff(a1, a2):
    d = a2 - a1
    d = np.where(d < -180.0, d + 360.0, d)
    return np.where(d > 180.0, d - 360.0, d)


def radial_wind(azimuth_deg, elevation_deg, wind_from_deg, speed):
    """Radial component (m/s, + away from the radar) of a uniform wind blowing FROM wind_from_deg, per ray."""
    toward = (float(wind_from_deg) + 180.0) % 360.0
    th = np.radians(_angle_diff(np.asarray(azimuth_deg, np.float64), toward))
    ce = np.cos(np.radians(np.asarray(elevation_deg, np.float64)))
    return float(speed) * np.cos(th) * ce


def remove_storm_motion(data, azimuth_deg, elevation_deg, motion_from_deg, speed, region=None):
    """solo3 remove-storm-motion: subtract the radial component of a uniform storm motion (direction it moves FROM,
    speed m/s) from every velocity: V' = V - speed * cos(angle between beam and motion) * cos(elevation).
    Velocity is taken as positive away from the radar. Note solo3 itself divides by cos(elevation) where this
    multiplies (its (V cosEl - s cosTheta) / cosEl); the two agree to cos^2(el), under 0.1% below 2 degrees
    elevation, and this form is the radial projection of a horizontal wind."""
    old = _work(data)
    x = old.copy()
    sub = radial_wind(azimuth_deg, elevation_deg, motion_from_deg, speed).astype(np.float32)[:, None]
    sel = np.isfinite(x) & np.ones_like(x, dtype=bool)
    if region is not None:
        sel = sel & region
    x = np.where(sel, x - sub, x)
    return np.ma.masked_invalid(x), int((sel & (np.abs(sub) > 0)).sum())


def remove_aircraft_motion(data, nyquist, ac_velocity, region=None):
    """solo3 remove-aircraft-motion: add the aircraft velocity, reduced modulo 2*Nyquist, to every velocity and
    refold into +/- Nyquist."""
    old = _work(data)
    x = old.copy()
    nq = float(nyquist)
    if not nq > 0:
        return np.ma.masked_invalid(x), 0
    adjust = float(np.fmod(ac_velocity, 2 * nq))
    if abs(adjust) > nq:
        adjust = adjust - 2 * nq if adjust > 0 else adjust + 2 * nq
    v = x + np.float32(adjust)
    v = np.where(v > nq, v - 2 * nq, np.where(v < -nq, v + 2 * nq, v)).astype(np.float32)
    sel = np.isfinite(x)
    if region is not None:
        sel = sel & region
    x = np.where(sel, v, x)
    return np.ma.masked_invalid(x), int((sel & (abs(adjust) > 0)).sum())


def wind_reference(shape, azimuth_deg, elevation_deg, wind_from_deg, speed):
    """A reference field for unfold_field(): the radial component of a uniform wind, constant along each ray,
    with identity ray / gate maps. Returns (ref_masked, ray_map, gate_map)."""
    nr, ng = shape
    rv = radial_wind(azimuth_deg, elevation_deg, wind_from_deg, speed).astype(np.float32)
    ref = np.ma.masked_invalid(np.repeat(rv[:, None], ng, axis=1))
    return ref, np.arange(nr, dtype=np.int32), np.arange(ng, dtype=np.int32)
