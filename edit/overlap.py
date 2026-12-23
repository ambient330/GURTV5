# SPDX-License-Identifier: GPL-2.0-only
# GURT - Copyright (C) the GURT authors.
# This program is free software; you can redistribute it and/or modify it under
# the terms of the GNU General Public License version 2 as published by the
# Free Software Foundation. It is distributed WITHOUT ANY WARRANTY; see the
# file LICENSE for details.
"""GURT-edit: Sweeps that turn more than once ("ray doubling").

Some files hold a PPI whose antenna turned further than 360 degrees (the scan was started before the previous
rotation was written, or ended late), so the last rays lie over the first ones in azimuth. The overlapping rays are
real, separate looks at the same azimuths (usually minutes apart, the storm has moved), not copies, so there are three
ways to deal with them:

  first  keep the first 360 degrees of rotation, drop the later rays
  last   keep the last 360 degrees, drop the earlier rays
  split  keep the first 360 degrees as the sweep and move the surplus rays into a new sweep of their own,
         placed after it, so that nothing is lost

The rotation is measured by adding up the (signed, wrapped) azimuth steps in ray order in the direction the antenna
mostly turns. Written from this description; no code from other packages.
"""
import numpy as np


def rotation(azimuth):
    """Cumulative rotation (degrees, always increasing in the main turning direction) of every ray relative to the
    first one. Returns (cum, direction)."""
    az = np.asarray(azimuth, float)
    if az.size < 2:
        return np.zeros(az.size), 1
    d = (np.diff(az) + 180.0) % 360.0 - 180.0
    sgn = 1.0 if np.nansum(d) >= 0 else -1.0
    return np.r_[0.0, np.cumsum(np.nan_to_num(d) * sgn)], int(sgn)


def overlap_plan(azimuth, mode="first", margin_deg=0.0):
    """Index arrays (main, extra) for a sweep: rays to keep in the sweep, and (mode 'split') the surplus rays.
    The sweep is left alone (main = all rays, extra = empty) when it turns by no more than 360 + margin_deg."""
    cum, _ = rotation(azimuth)
    n = len(cum)
    allr = np.arange(n)
    total = float(cum[-1]) if n else 0.0
    lim = 360.0 + float(margin_deg)
    if total <= lim:
        return allr, allr[:0]
    if mode == "last":
        keep = cum >= total - 360.0 - float(margin_deg)
        return allr[keep], allr[:0]
    keep = cum <= lim
    if mode == "split":
        return allr[keep], allr[~keep]
    return allr[keep], allr[:0]


def _take(sw, idx, n):
    """A shallow copy of sweep *sw* holding only rays *idx* (every per-ray array and dict of per-ray arrays is cut)."""
    import copy
    new = copy.copy(sw)
    for k, v in list(vars(sw).items()):
        if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == n and k != "ranges":
            setattr(new, k, v[idx])
        elif isinstance(v, dict) and v:
            nd = {}
            for kk, vv in v.items():
                nd[kk] = vv[idx] if (isinstance(vv, np.ndarray) and vv.ndim >= 1 and vv.shape[0] == n) else vv
            setattr(new, k, nd)
    new.fields = {k: a[idx] for k, a in sw.fields.items()}
    return new


def apply_overlap(vol, mode="first", margin_deg=0.0, min_rays=3):
    """Apply the plan to every PPI sweep of *vol* in place. Returns (sweeps changed, rays removed or moved)."""
    out, changed, moved = [], 0, 0
    for sw in vol.sweeps:
        if getattr(sw, "scan_type", "ppi") == "rhi" or sw.azimuth is None:
            out.append(sw)
            continue
        n = len(sw.azimuth)
        main, extra = overlap_plan(sw.azimuth, mode, margin_deg)
        if len(main) == n:
            out.append(sw)
            continue
        changed += 1
        moved += n - len(main)
        out.append(_take(sw, main, n))
        if mode == "split" and len(extra) >= int(min_rays):
            out.append(_take(sw, extra, n))
    vol.sweeps = out
    return changed, moved
