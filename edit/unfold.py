# SPDX-License-Identifier: GPL-2.0-only
# GURT - Copyright (C) the GURT authors.
# This program is free software; you can redistribute it and/or modify it under
# the terms of the GNU General Public License version 2 as published by the
# Free Software Foundation. It is distributed WITHOUT ANY WARRANTY; see the
"""GURT-edit: DREADER unfold (dealias_parm): Bargen-Brown style along-ray unfolding.

For each good gate (ray by ray, range increasing, edited in place) the reference
is the median of the good gates among the previous ``radius + 1`` gates on the
same ray (already unfolded). A gate that differs from it by more than
``thresh * nyquist`` is stepped by +/-2*nyquist toward the reference for as long
as it stays on the same side; the closest value seen is kept. Gates with no
reference are left alone. With a reference sweep (``ref``) the reference is
taken from the matching gates of that sweep instead (falls back to the same-ray
rule when the reference has nothing there).

Two optional extras (off by default; libgurt's gurt_unfold_ex runs them, numba/Python as fallback):
``az_rays`` adds the same-range gates (gate-1..gate+1) of the previous ``az_rays`` rays to the reference, so a bad
fold no longer rides down a whole ray and gates with no along-ray reference still get one. ``shear_aware`` then
leaves a gate alone when it is continuous with EITHER the along-ray median OR the azimuthal median, so a real
couplet edge (continuous in one direction) is not mistaken for an alias; only a gate inconsistent with both is
unfolded, toward the combined median. ``protect`` is a boolean mask of gates that are never changed (they still
serve as reference), e.g. the window around a tracked vortex (``protect_mask``).

Arithmetic is float32 like the C original; libgurt (gurt_unfold) gives identical
results and is used when built.
"""

import os

import numpy as np

_FORCE_PY = bool(os.environ.get("GURT_FORCE_PY_UNFOLD"))

try:
    from numba import njit
except ImportError:                                  # pure Python fallback (slow)
    def njit(*a, **k):
        return a[0] if a and callable(a[0]) else (lambda f: f)


@njit(cache=True)
def _median_f(buf, n):
    v = np.sort(buf[:n])
    if n % 2 == 0:
        return np.float32((np.float64(v[n // 2 - 1]) + np.float64(v[n // 2])) / 2.0)
    return v[(n - 1) // 2]


@njit(cache=True)
def _unfold_core(data, nyq, radius, thresh, have_ref, ref, ray_map, gate_map, region, use_region,
                 max_pos, max_neg, az_rays, shear, protect, use_protect):
    nrays, ngates = data.shape
    rng = ref.shape[1]
    good = np.empty(2 * radius + 4, dtype=np.float32)
    azb = np.empty(3 * max(az_rays, 1) + 1, dtype=np.float32)
    ub = np.empty(2 * radius + 4 + 3 * max(az_rays, 1) + 1, dtype=np.float32)
    f_thresh = np.float32(thresh)
    two = np.float32(2.0)
    changed = 0
    for ray in range(nrays):
        nq = np.float32(nyq[ray])
        if not (nq > np.float32(0.0)) or not np.isfinite(nq):
            continue
        for gate in range(ngates):
            orig = data[ray, gate]
            if np.isnan(orig) or (use_region and not region[ray, gate]) or (use_protect and protect[ray, gate]):
                continue
            abort = False
            numgood = 0
            locvalue = np.float32(0.0)
            if have_ref:
                rr = ray_map[ray]
                rg = gate_map[gate]
                if rr < 0 or rg < 0:
                    abort = True
                else:
                    lg = rg
                    count = 0
                    while lg >= 0 and count <= radius:
                        if not np.isnan(ref[rr, lg]):
                            good[numgood] = ref[rr, lg]
                            numgood += 1
                        count += 1
                        lg -= 1
                    lg = rg + 1
                    count = 0
                    while lg < rng and count <= radius:
                        if not np.isnan(ref[rr, lg]):
                            good[numgood] = ref[rr, lg]
                            numgood += 1
                        count += 1
                        lg += 1
                    if numgood == 0:
                        while lg < rng and numgood == 0:
                            if not np.isnan(ref[rr, lg]):
                                good[numgood] = ref[rr, lg]
                                numgood += 1
                            lg += 1
                    if numgood == 0:
                        lg = rg - radius
                        while lg >= 0 and numgood == 0:
                            if not np.isnan(ref[rr, lg]):
                                good[numgood] = ref[rr, lg]
                                numgood += 1
                            lg -= 1
                    if numgood > 0:
                        locvalue = _median_f(good, numgood)
                    else:
                        abort = True
            if (not have_ref) or abort:
                lg = gate - 1
                count = 0
                numgood = 0
                while lg >= 0 and count <= radius:
                    v = data[ray, lg]
                    if not np.isnan(v):
                        good[numgood] = v
                        numgood += 1
                    count += 1
                    lg -= 1
                ray_ok = numgood > 0
                lv_ray = _median_f(good, numgood) if ray_ok else np.float32(0.0)
                locvalue = lv_ray
                abort = not ray_ok
                if az_rays > 0:                              # same-range gates of the previous rays
                    nz = 0
                    for k in range(1, az_rays + 1):
                        rr2 = ray - k
                        if rr2 < 0:
                            break
                        for g2 in range(gate - 1, gate + 2):
                            if g2 >= 0 and g2 < ngates:
                                v2 = data[rr2, g2]
                                if not np.isnan(v2):
                                    azb[nz] = v2
                                    nz += 1
                    if nz > 0:
                        lv_az = _median_f(azb, nz)
                        if ray_ok:
                            for q in range(numgood):
                                ub[q] = good[q]
                            for q in range(nz):
                                ub[numgood + q] = azb[q]
                            locvalue = _median_f(ub, numgood + nz)
                            if shear and (np.abs(orig - lv_ray) <= f_thresh * nq or np.abs(orig - lv_az) <= f_thresh * nq):
                                abort = True                 # continuous with a neighbor: leave it alone
                        else:
                            locvalue = lv_az
                            abort = False
            newvalue = orig
            mindiff = np.abs(newvalue - locvalue)
            if (not abort) and mindiff > f_thresh * nq:
                unf = 0
                prev = 0
                steps = 0
                nfold = 0
                while (not abort) and steps < 100000:
                    steps += 1
                    if unf == prev or prev == 0:
                        prev = unf
                        if newvalue < locvalue:
                            newvalue = newvalue + two * nq
                            unf = 1
                        else:
                            newvalue = newvalue - two * nq
                            unf = -1
                        nfold += 1
                        cap = max_pos if unf == 1 else max_neg
                        if cap > 0 and nfold > cap:
                            abort = True            # more folds than the limit allows: keep what we have
                        else:
                            newdiff = np.abs(newvalue - locvalue)
                            if newdiff < mindiff:
                                data[ray, gate] = newvalue
                                mindiff = newdiff
                    else:
                        abort = True
            if data[ray, gate] != orig:
                changed += 1
    return changed


def match_reference(az, ranges, ref_az, ref_ranges, az_tol=0.5):
    """Map each ray / gate of the current sweep to the ray / gate of the reference sweep
    (DREADER locate_closeray / locate_gate). Returns (ray_map, gate_map) with -1 = none."""
    az = np.asarray(az, float)
    ref_az = np.asarray(ref_az, float)
    d = np.abs(az[:, None] - ref_az[None, :])
    d = np.minimum(d, 360.0 - d)
    j = np.argmin(d, axis=1)
    ray_map = np.where(d[np.arange(len(az)), j] <= abs(az_tol), j, -1).astype(np.int32)
    ranges = np.asarray(ranges, float)
    ref_ranges = np.asarray(ref_ranges, float)
    if len(ref_ranges) > 1:
        spacing = abs(float(np.median(np.diff(ref_ranges))))
    else:
        spacing = 0.0
    k = np.clip(np.searchsorted(ref_ranges, ranges), 1, max(len(ref_ranges) - 1, 1))
    k0 = np.clip(k - 1, 0, len(ref_ranges) - 1)
    k1 = np.clip(k, 0, len(ref_ranges) - 1)
    pick = np.where(np.abs(ref_ranges[k0] - ranges) <= np.abs(ref_ranges[k1] - ranges), k0, k1)
    ok = np.abs(ref_ranges[pick] - ranges) < spacing
    gate_map = np.where(ok, pick, -1).astype(np.int32)
    return ray_map, gate_map


def protect_mask(sweep, centers_km, half_km):
    """Boolean (nrays x ngates) mask: gates within *half_km* of any (x_km, y_km) center (x east, y north, the viewer's
    PPI coordinates). Pass it as ``protect`` to unfold_field so a tracked vortex is left alone."""
    az = np.radians(np.asarray(sweep.azimuth, float))
    rk = np.asarray(sweep.ranges, float) / 1000.0
    x = np.outer(np.sin(az), rk)
    y = np.outer(np.cos(az), rk)
    m = np.zeros(x.shape, bool)
    for cx, cy in centers_km:
        m |= (x - cx) ** 2 + (y - cy) ** 2 <= float(half_km) ** 2
    return m


def unfold_field(data, nyquist, radius=2, thresh=0.8, ref=None, ray_map=None, gate_map=None,
                 region=None, max_pos_folds=0, max_neg_folds=0, az_rays=0, shear_aware=False, protect=None):
    """Unfold *data* (masked array, nrays x ngates). `nyquist`: scalar or per-ray.
    Optional reference sweep `ref` with `ray_map` / `gate_map` (see match_reference).
    ``max_pos_folds`` / ``max_neg_folds`` (solo3 BB-max-pos-folds / BB-max-neg-folds; 0 = unlimited) limit how many
    +2*Nyquist / -2*Nyquist steps a gate may take. ``az_rays`` / ``shear_aware`` / ``protect``: see the module
    docstring (all off by default). Returns (masked array, n_unfolded)."""
    from edit.native import native
    nat = native()
    extra = bool(max_pos_folds or max_neg_folds or az_rays or shear_aware or protect is not None)
    if nat is not None and not _FORCE_PY and (nat.has_unfold_ex() if extra else nat.has_unfold()):
        if extra:
            return nat.unfold(data, nyquist, radius, thresh, ref, ray_map, gate_map, region,
                              max_pos_folds, max_neg_folds, az_rays, shear_aware, protect)
        return nat.unfold(data, nyquist, radius, thresh, ref, ray_map, gate_map, region)
    m = np.ma.getmaskarray(data)
    x = np.array(np.ma.getdata(data), dtype=np.float32, copy=True)
    x[m] = np.nan
    nr, ng = x.shape
    nq = np.broadcast_to(np.asarray(nyquist, np.float64), (nr,)).copy()
    have_ref = ref is not None
    if have_ref:
        rm = np.ma.getmaskarray(ref)
        r = np.array(np.ma.getdata(ref), dtype=np.float32, copy=True)
        r[rm] = np.nan
        rmap = np.asarray(ray_map, np.int32)
        gmap = np.asarray(gate_map, np.int32)
    else:
        r = np.zeros((1, 1), np.float32)
        rmap = np.zeros(1, np.int32)
        gmap = np.zeros(1, np.int32)
    use_region = region is not None
    reg = np.asarray(region, bool) if use_region else np.zeros((1, 1), bool)
    use_protect = protect is not None
    prot = np.asarray(protect, bool) if use_protect else np.zeros((1, 1), bool)
    n = _unfold_core(x, nq, int(radius), float(thresh), have_ref, r, rmap, gmap, reg, use_region,
                      int(max_pos_folds), int(max_neg_folds), int(az_rays), bool(shear_aware), prot, use_protect)
    return np.ma.masked_invalid(x), int(n)
