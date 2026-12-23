# SPDX-License-Identifier: GPL-2.0-only
# GURT - Copyright (C) the GURT authors.
# This program is free software; you can redistribute it and/or modify it under
# the terms of the GNU General Public License version 2 as published by the
# Free Software Foundation. It is distributed WITHOUT ANY WARRANTY; see the
# file LICENSE for details.
"""GURT-edit: Fill empty (NaN / masked) gates from their neighborhood.

This is the whole-sweep version of the Gap Fill brush's "Fill NaN / empty gates with neighborhood
estimate" option. Every empty gate takes the median (or mean) of the valid gates in the (2*radius+1)^2 box
around it, the gate itself left out. radius 1 is the brush's 3 x 3 box. A gate with fewer than
*min_neighbors* valid neighbors stays empty. Each pass reads only what the pass started with, so the order
of the gates does not matter; extra passes let a fill grow into a hole from its edges, one ring at a time.

It differs from edit.deglitch.gap_fill, which looks along the ray only."""
import numpy as np


def fill_nan(data, radius=1, min_neighbors=2, method="median", n_passes=1, wrap=True):
    """Returns (filled masked array, number of gates filled). data: 2-D [ray, gate]; the input is not changed."""
    a = np.ma.masked_invalid(np.ma.asanyarray(data)).astype("float32")
    vals = np.ma.filled(a, np.nan).astype("float32", copy=True)
    nr, ng = vals.shape
    r = int(radius)
    total = 0
    offs = [(dr, dg) for dr in range(-r, r + 1) for dg in range(-r, r + 1) if (dr, dg) != (0, 0)]
    mode = "wrap" if (wrap and nr >= 2 * r + 1) else "constant"
    for _ in range(max(int(n_passes), 1)):
        holes = np.argwhere(~np.isfinite(vals))
        if holes.size == 0:
            break
        P = np.pad(vals, ((r, r), (0, 0)), mode=mode, **({} if mode == "wrap" else {"constant_values": np.nan}))
        P = np.pad(P, ((0, 0), (r, r)), mode="constant", constant_values=np.nan)
        ri, gi = holes[:, 0] + r, holes[:, 1] + r
        nb = np.stack([P[ri + dr, gi + dg] for dr, dg in offs], axis=1)          # [holes, window - 1]
        cnt = np.isfinite(nb).sum(axis=1)
        ok = cnt >= max(int(min_neighbors), 1)
        if not ok.any():
            break
        with np.errstate(all="ignore"):
            est = np.nanmedian(nb[ok], axis=1) if method == "median" else np.nanmean(nb[ok], axis=1)
        new = vals.copy()                                                          # a pass reads only the old values
        new[holes[ok, 0], holes[ok, 1]] = est
        vals = new
        total += int(ok.sum())
    return np.ma.masked_invalid(vals), total
