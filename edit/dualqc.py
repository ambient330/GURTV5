# SPDX-License-Identifier: GPL-2.0-only
# GURT - Copyright (C) the GURT authors.
# This program is free software; you can redistribute it and/or modify it under
# the terms of the GNU General Public License version 2 as published by the
# Free Software Foundation. It is distributed WITHOUT ANY WARRANTY; see the
# file LICENSE for details.
"""GURT-edit: Quality control for dual-Doppler series: scan pairing, a speed cap, a temporal despike and a peak-search radius.

Two radars give an exactly determined 2 x 2 system for (u, v), so there is no left-over redundancy to test a single
time for "disagreeing" radials. What can be tested is (a) how far each radar's real scans are from the target time,
(b) physically impossible speeds, and (c) values that jump from one time to the next and back.
"""
import numpy as np

WIND_KEYS = ("u", "v", "speed", "vt", "vrad")


def nearest_dt(t, scan_times):
    """Seconds from t to the nearest scan time."""
    return float(np.min(np.abs(np.asarray(scan_times, float) - float(t))))


def pair_targets(ts1, ts2, max_dt):
    """Radar-1 scan times that have a radar-2 scan within max_dt seconds (both lists in the same clock)."""
    return [float(t) for t in ts1 if nearest_dt(t, ts2) <= max_dt + 1e-9]


def keep_targets(targets, ts1, ts2, max_dt):
    """Target times with a real scan of each radar within max_dt seconds."""
    return [t for t in targets if nearest_dt(t, ts1) <= max_dt + 1e-9 and nearest_dt(t, ts2) <= max_dt + 1e-9]


def _blank(r, bad):
    for k in WIND_KEYS:
        if k in r and r[k] is not None:
            a = np.array(r[k], dtype=float)
            a[bad] = np.nan
            r[k] = a


def cap_speed(res, max_speed):
    """Blank every wind component where the speed exceeds max_speed (m/s). Returns the number of points blanked."""
    n = 0
    for r in res:
        bad = np.isfinite(r["speed"]) & (np.asarray(r["speed"]) > max_speed)
        n += int(bad.sum())
        if bad.any():
            _blank(r, bad)
    return n


def despike(res, thresh, nframes=5):
    """Blank points whose speed differs from the median of the speeds at the same point over `nframes` neighboring
    times (centered, shorter at the ends, NaN ignored) by more than `thresh` m/s. Needs at least 3 times.
    A spike lasting longer than about half of `nframes` frames is not removed. Returns the number of points blanked."""
    n = len(res)
    if n < 3 or nframes < 3:
        return 0
    sp = np.stack([np.asarray(r["speed"], float) for r in res])
    h = nframes // 2
    flagged = np.zeros(sp.shape, bool)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for i in range(n):
                lo, hi = max(0, i - h), min(n, i + h + 1)
                med = np.nanmedian(sp[lo:hi], axis=0)
                flagged[i] = np.isfinite(sp[i]) & np.isfinite(med) & (np.abs(sp[i] - med) > thresh)
    for i in range(n):
        if flagged[i].any():
            _blank(res[i], flagged[i])
    return int(flagged.sum())


def within_radius(z, grid_x_km, grid_y_km, center, radius_km):
    """Copy of the 2-D array z with NaN farther than radius_km from center (x, y km)."""
    X, Y = np.meshgrid(grid_x_km, grid_y_km)
    out = np.array(z, dtype=float)
    out[np.hypot(X - center[0], Y - center[1]) > radius_km] = np.nan
    return out
