# SPDX-License-Identifier: GPL-2.0-only
# GURT - Copyright (C) the GURT authors.
# This program is free software; you can redistribute it and/or modify it under
# the terms of the GNU General Public License version 2 as published by the
# Free Software Foundation. It is distributed WITHOUT ANY WARRANTY; see the
# file LICENSE for details.
"""GURT-edit: Region edits: an edit confined to a disc or polygon of the PPI, in km east / north of the radar.

This is what makes hand-drawn edits replayable.  A region is {"disc": [x_km, y_km, r_km]} or
{"polygon": [[x_km, y_km], ...]}.  Gates are chosen by their position, so the same region applied to another
sweep (or another volume from the same radar position) picks the gates at that place.

Modes (all numpy, no GUI):
  delete          mask every gate in the region
  unfold_center   fold gates in the region by multiples of 2*Nyquist toward a fixed center velocity
  unfold_local    run the sweep unfolder (radius, thresh) and keep its changes only inside the region
  unfold_regions  run the neighbor-region unfolder (edit/unfold_regions.py: jump, max_fold, min_support, min_region)
                  and keep its changes only inside the region
  despeckle_local run the despeckle filter (radius, min_good) and keep its changes only inside the region
"""
import math

import numpy as np

MODES = ("delete", "unfold_center", "unfold_local", "unfold_regions", "despeckle_local")


def _points_in_polygon(px, py, poly):
    """Even-odd ray casting, vectorized over the points."""
    inside = np.zeros(px.shape, dtype=bool)
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if yi != yj:
            cond = ((yi > py) != (yj > py)) & (px < (xj - xi) * (py - yi) / (yj - yi) + xi)
            inside ^= cond
        j = i
    return inside


def gate_xy(sweep):
    """(x_km, y_km) arrays of shape (nrays, ngates) for a PPI sweep."""
    rng = np.asarray(sweep.ranges, float) / 1000.0
    az = np.radians(np.asarray(sweep.azimuth, float))
    return np.outer(np.sin(az), rng), np.outer(np.cos(az), rng)


def region_mask(sweep, region):
    """Boolean (nrays, ngates) mask of the gates whose center lies in *region*."""
    gx, gy = gate_xy(sweep)
    out = np.zeros(gx.shape, dtype=bool)
    if "disc" in region:
        x0, y0, r = (float(v) for v in region["disc"])
        near = (np.abs(gx - x0) <= r) & (np.abs(gy - y0) <= r)
        out[near] = np.hypot(gx[near] - x0, gy[near] - y0) <= r
    elif "polygon" in region:
        poly = np.asarray(region["polygon"], float)
        if poly.shape[0] >= 3:
            near = ((gx >= poly[:, 0].min()) & (gx <= poly[:, 0].max()) &
                    (gy >= poly[:, 1].min()) & (gy <= poly[:, 1].max()))
            out[near] = _points_in_polygon(gx[near], gy[near], poly)
    else:
        raise ValueError("region needs 'disc' or 'polygon'")
    return out


def check_region(region):
    """Raise ValueError when *region* is not a valid disc / polygon dict."""
    if not isinstance(region, dict) or len(region) != 1:
        raise ValueError("region must be {'disc': [x_km, y_km, r_km]} or {'polygon': [[x, y], ...]}")
    if "disc" in region:
        d = region["disc"]
        if not (isinstance(d, (list, tuple)) and len(d) == 3 and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in d)):
            raise ValueError("region disc must be [x_km, y_km, radius_km]")
        if d[2] <= 0:
            raise ValueError("region disc radius must be positive")
    elif "polygon" in region:
        p = region["polygon"]
        if not (isinstance(p, (list, tuple)) and len(p) >= 3 and all(
                isinstance(q, (list, tuple)) and len(q) == 2 and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in q)
                for q in p)):
            raise ValueError("region polygon needs at least 3 [x_km, y_km] points")
    else:
        raise ValueError("region needs 'disc' or 'polygon'")


def apply_region_edit(sweep, data, mode, region, nyquist=None, center=0.0, radius=2, thresh=0.8, min_good=10,
                      jump=1.0, max_fold=1, min_support=0.7, min_region=4, passes=1):
    """Apply *mode* inside *region* of *sweep* to the masked array *data*.  Returns (new float32 masked array, n_changed)."""
    if mode not in MODES:
        raise ValueError(f"unknown region_edit mode {mode!r}")
    m = np.ma.asarray(data)
    mask_in = region_mask(sweep, region)
    old_mask = np.ma.getmaskarray(m)
    old = np.array(np.ma.getdata(m), dtype=np.float32)
    old[old_mask] = np.nan
    new = old.copy()
    if mode == "delete":
        new[mask_in] = np.nan
    elif mode == "unfold_center":
        if not nyquist or nyquist <= 0:
            raise ValueError("unfold_center needs a positive nyquist")
        fin = mask_in & np.isfinite(old)
        folds = np.round((old[fin] - float(center)) / (2.0 * nyquist))
        new[fin] = old[fin] - folds * 2.0 * nyquist
    elif mode == "unfold_local":
        if not nyquist or nyquist <= 0:
            raise ValueError("unfold_local needs a positive nyquist")
        from edit.unfold import unfold_field
        res, _n = unfold_field(m, nyquist, int(radius), float(thresh))
        r = np.array(np.ma.filled(res.astype("float32"), np.nan), dtype=np.float32)
        new[mask_in] = r[mask_in]
    elif mode == "unfold_regions":
        if not nyquist or nyquist <= 0:
            raise ValueError("unfold_regions needs a positive nyquist")
        from edit.unfold_regions import unfold_regions
        res, _info = unfold_regions(m, nyquist, jump=float(jump), max_fold=int(max_fold), min_support=float(min_support),
                                    min_region=int(min_region), azimuth=sweep.azimuth, passes=int(passes))
        r = np.array(np.ma.filled(res.astype("float32"), np.nan), dtype=np.float32)
        new[mask_in] = r[mask_in]
    elif mode == "despeckle_local":
        from edit.despeckle import despeckle_field
        res, _n, _p = despeckle_field(m, int(radius), int(min_good), 0, True)
        r = np.array(np.ma.filled(np.ma.asarray(res).astype("float32"), np.nan), dtype=np.float32)
        new[mask_in] = r[mask_in]
    changed = int(np.sum(~np.isclose(old, new, atol=1e-3, equal_nan=True)))
    return np.ma.masked_invalid(new), changed
