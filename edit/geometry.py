# SPDX-License-Identifier: GPL-2.0-only
# GURT - Copyright (C) the GURT authors.
# This program is free software; you can redistribute it and/or modify it under
# the terms of the GNU General Public License version 2 as published by the
# Free Software Foundation. It is distributed WITHOUT ANY WARRANTY; see the
# file LICENSE for details.
import numpy as np

def rotate_sweep(sweep, deg: float) -> bool:
    if sweep.azimuth is None or deg == 0.0:
        return False
    sweep.azimuth = (np.asarray(sweep.azimuth, dtype="float64") + deg) % 360.0
    return True


def offset_elevations(sweep, deg: float) -> bool:
    if deg == 0.0:
        return False
    if sweep.elevation is not None:
        sweep.elevation = np.asarray(sweep.elevation, dtype="float64") + deg
    sweep.fixed_angle = float(sweep.fixed_angle) + deg
    return True


def estimate_fixed_angle(sweep) -> float:
    if sweep.elevation is None or len(np.atleast_1d(sweep.elevation)) == 0:
        raise ValueError("This sweep has no elevation data to estimate from.")
    elev = np.asarray(sweep.elevation, dtype="float64")
    valid = elev[np.isfinite(elev) & (elev > -90.0) & (elev < 90.0)]
    if valid.size == 0:
        raise ValueError("No valid elevation values found in this sweep.")
    new_fixed = float(np.median(valid))
    sweep.fixed_angle = new_fixed
    return new_fixed

def set_elevations(sweep, deg: float) -> bool:
    """Set every ray's elevation angle to *deg* (solo3: ``header-value elevation-angle is <deg> degrees``)."""
    if sweep.elevation is None:
        return False
    n = len(np.atleast_1d(sweep.elevation))
    sweep.elevation = np.full(n, float(deg), dtype="float64")
    return True


def set_fixed_angle(sweep, deg: float) -> bool:
    """Set the sweep's fixed angle (solo3: ``header-value fixed-angle is <deg> degrees``)."""
    sweep.fixed_angle = float(deg)
    return True


def current_gate_spacing(sweep):
    """(range to first gate m, gate spacing m) of a sweep, from its range array."""
    r = np.asarray(sweep.ranges, dtype="float64")
    if r.size == 0:
        return 0.0, 0.0
    dr = float(np.median(np.diff(r))) if r.size > 1 else 0.0
    return float(r[0]), dr


def set_gate_spacing(sweep, first_gate_m=None, spacing_m=None) -> bool:
    """Relabel the gate ranges as ``first_gate + i * spacing`` (meters).

    Same as solo3's ``header-value range-to-first-cell is <v> meters`` and
    ``header-value cell-spacing is <v> meters``: only the range labels change, the
    gate values are not resampled. ``None`` keeps the current value.
    """
    if sweep.ranges is None:
        return False
    r0, dr = current_gate_spacing(sweep)
    if first_gate_m is not None:
        r0 = float(first_gate_m)
    if spacing_m is not None:
        if not (spacing_m > 0):
            raise ValueError("Gate spacing must be positive.")
        dr = float(spacing_m)
    old = np.asarray(sweep.ranges)
    dtype = old.dtype if old.dtype.kind == "f" else np.float64
    sweep.ranges = (r0 + dr * np.arange(old.size, dtype="float64")).astype(dtype)
    return True
