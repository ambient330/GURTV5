# SPDX-License-Identifier: GPL-2.0-only
"""GURT-edit: Inferred vertical vorticity from one Doppler velocity sweep.

zeta ~ 2 dVr/dx: the velocity difference across the beam, over a cross-beam baseline of fixed length (default 50 m), doubled.
For a solid-body vortex whose center is in the plane of the scan this is the vertical vorticity; for a real
tornado it is an estimate that depends on the baseline and on how round the vortex is. The velocity should already be
dealiased. The number of rays either side of a gate changes with range so that the baseline stays constant."""
import numpy as np


def _wrap_deg(d):
    return (np.asarray(d, np.float64) + 180.0) % 360.0 - 180.0


def inferred_vorticity(v, azimuth, ranges, elevation=None, baseline_m=50.0, min_range_km=0.0, max_range_km=None,
                       max_abs=None, closed=None):
    """v: masked (ray, gate) velocity (m/s). Returns a float32 masked array of vorticity in 1/s (cyclonic positive). Works for
    either rotation direction of the antenna and for any ray order. A gate is masked when either of its two velocities is missing,
    when the baseline would reach past the ends of a sector scan, or when |zeta| exceeds max_abs."""
    m = np.ma.asarray(v)
    val = np.ma.filled(m.astype(np.float64), np.nan)
    nr, ng = val.shape
    az = np.asarray(azimuth, np.float64)
    rg = np.asarray(ranges, np.float64)
    el = np.deg2rad(np.asarray(elevation, np.float64)) if elevation is not None else np.zeros(nr)
    if el.shape != (nr,):
        el = np.full(nr, float(np.median(el)))
    if closed is None:
        step = np.abs(_wrap_deg(np.diff(az)))
        closed = bool(nr > 8 and abs(_wrap_deg(az[0] - az[-1])) <= 2.0 * max(float(np.median(step)), 1e-6))
    dphi_med = np.deg2rad(max(float(np.median(np.abs(_wrap_deg(np.diff(az))))), 1e-6)) if nr > 1 else 1.0
    gr_med = rg * float(np.cos(np.median(el)))
    nrays = np.maximum(1, np.rint(float(baseline_m) / (2.0 * np.maximum(gr_med, 1.0) * dphi_med)).astype(int))
    out = np.full((nr, ng), np.nan)
    idx = np.arange(nr)
    for n in np.unique(nrays):
        cols = np.where(nrays == n)[0]
        n = int(n)
        if closed:
            ia, ib = (idx + n) % nr, (idx - n) % nr
            okr = np.ones(nr, bool)
        else:
            ia, ib = idx + n, idx - n
            okr = (ia < nr) & (ib >= 0)
            ia, ib = np.clip(ia, 0, nr - 1), np.clip(ib, 0, nr - 1)
        dphi = np.deg2rad(_wrap_deg(az[ia] - az[ib]))      # signed: negative when the antenna turned counterclockwise
        dphi = np.where(okr & (dphi != 0), dphi, np.nan)
        dist = (rg[cols][None, :] * np.cos(el)[:, None]) * dphi[:, None]
        out[:, cols] = 2.0 * (val[ia][:, cols] - val[ib][:, cols]) / dist
    bad = ~np.isfinite(out)
    if min_range_km:
        bad[:, rg * 1.0 < float(min_range_km) * 1000.0] = True
    if max_range_km:
        bad[:, rg > float(max_range_km) * 1000.0] = True
    if max_abs:
        bad |= np.abs(np.nan_to_num(out)) > float(max_abs)
    return np.ma.masked_array(np.where(bad, 0.0, out).astype(np.float32), mask=bad)
