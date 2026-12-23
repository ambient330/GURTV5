# SPDX-License-Identifier: GPL-2.0-only
# GURT - Copyright (C) the GURT authors.
# This program is free software; you can redistribute it and/or modify it under
# the terms of the GNU General Public License version 2 as published by the
# Free Software Foundation. It is distributed WITHOUT ANY WARRANTY; see the
# file LICENSE for details.
"""GURT-edit: Specific differential phase (KDP) from the differential phase profile of each ray.

The method is that of Wang and Chandrasekar (2009, JTECH 26, 2565-2578). It differentiates the COMPLEX phase
exp(j k PHIDP) instead of the wrapped phase, so no unfolding is needed, with a cubic smoothing spline whose smoothness and
data-fit weights adapt along the ray:

1. Rain cells.  The dispersion D = |mean(exp(j k PHIDP))| over a few gates is near 1 where the phase is coherent. A cell
   starts after M_G consecutive gates with D above 0.98 and ends after M_B consecutive gates with D below it (and, when
   RHOHV is given, RHOHV below 0.9). Gates outside cells get no KDP.
2. Rough pass.  Inside a cell the complex profile is fitted with a plain cubic smoothing spline (small lambda) and a first
   KDP is taken from it.
3. Adaptive pass.  The spline minimizes
       sum_k  (4 q_k^2 h_k / 3) (|b_k|^2 + |b_k+1|^2 + Re(b_k conj(b_k+1)))  +  lambda sum_k w_k^2 |f_k - d_k|^2
   (the paper's eq. 28), where d are the smoothed values, b the half second derivatives and h the gate spacing. The
   smoothness weight q = 1 / (phase gradient of the rough pass, floored at 0.1 deg/km) lets steep KDP through, and
   w^-2 = 1 - |RHOHV| (eq. 32; without RHOHV, 1 - D^2 from a local window) relaxes the fit where the phase is noisy.
   lambda = lam x (gate spacing in km), lam about 1.1 (the paper tried 0.1 to 1.1).
4. KDP = 0.5 Im(c / d) / k, with c the spline's first-derivative coefficient at each gate (eq. 26), in deg/km. Values outside
   kdp_min..kdp_max (default -10 to 40, a sanity limit for noisy cell edges; None turns it off) are dropped.

Other options (all off by default except the spline itself):
  method 'lsf'      the operational estimate instead of the spline: unwrap PHIDP in the rain cell and take half the slope of a least
                    squares line over a window of gates (the WSR-88D way, Doviak and Zrnic 1993; Mishler et al. 2024, eq. 2). The window is
                    lsf_km_low (6.25 km) where ZH is at or below lsf_dbz (40 dBZ) and lsf_km_high (2.25 km) above it when a 'dbz' field is given (the
                    WSR-88D's 25 and 9 gates of 250 m), or a fixed lsf_window_km. lsf_gates_low / lsf_gates_high give the window in gates instead.
  pre_smooth_gates  running mean of the phase (the complex phase for the spline) over N gates before fitting.
  kdp_smooth_gates  running mean or median (kdp_smooth_method) of KDP along the ray over N gates after the estimate.
  kdp_smooth_rays   running mean or median of KDP across N neighboring rays (circular when the sweep closes), after everything else.
  min_dbz, max_range_km   no KDP where ZH is below min_dbz or beyond max_range_km.

Not included: the iterative removal of backscatter phase bumps (Hubbert and Bringi 1995). Rain cells and the dispersion
mask are the only quality control, so gates in hail or melting layers with a large delta_hv give biased KDP.
Needs scipy for long rays (a banded solve); without it a dense solve is used and is slow for rays over a few hundred gates.
"""
import math

import numpy as np


def _solve(A, rhs):
    """Solve the real sparse (or small dense) system A x = rhs for a complex right-hand side."""
    try:
        from scipy.sparse import csc_matrix
        from scipy.sparse.linalg import splu
        lu = splu(csc_matrix(A))
        return lu.solve(rhs.real) + 1j * lu.solve(rhs.imag)
    except ImportError:
        Ad = np.asarray(A.todense() if hasattr(A, "todense") else A)
        return np.linalg.solve(Ad, rhs)


def spline_fit(r, y, w2, lam, q2):
    """Weighted complex cubic smoothing spline, natural ends. r (M,) increasing nodes (km), y (M,) complex data, w2 (M,) data
    weights (w^2), q2 (M-1,) smoothness weights per interval (q^2), lam the data weight. Returns d (smoothed values) and
    the derivative c (per km) at every node."""
    import scipy.sparse as sp
    M = len(r)
    h = np.diff(r)
    n = M - 2
    # Q (n x M) and the tridiagonal M (n x n) of the spline continuity conditions M b = Q d
    k = np.arange(n)
    rows = np.r_[k, k, k]
    cols = np.r_[k, k + 1, k + 2]
    l = 3.0 / h
    vals = np.r_[l[:-1], -(l[:-1] + l[1:]), l[1:]]
    Q = sp.csr_matrix((vals, (rows, cols)), shape=(n, M))
    Mm = sp.diags([h[1:-1], 2.0 * (h[:-1] + h[1:]), h[1:-1]], [-1, 0, 1], shape=(n, n), format="csr")
    qh = q2 * h * (2.0 / 3.0)
    G = sp.diags([qh[1:-1], 2.0 * (qh[:-1] + qh[1:]), qh[1:-1]], [-1, 0, 1], shape=(n, n), format="csr")
    W = sp.diags(2.0 * lam * w2, 0, format="csr")
    # stationarity of lam sum w^2|y-d|^2 + b^H G b with M b = Q d (multipliers mu):
    #   2 lam W (d - y) - Q^T mu = 0 ;  2 G b + M mu = 0 ;  M b - Q d = 0
    Z = sp.csr_matrix
    K = sp.bmat([[W, None, -Q.T], [None, 2.0 * G, Mm], [-Q, Mm, None]], format="csc")
    rhs = np.r_[2.0 * lam * w2 * y, np.zeros(n, complex), np.zeros(n, complex)]
    x = _solve(K, rhs)
    d, b = x[:M], np.r_[0.0, x[M:M + n], 0.0]
    c = np.empty(M, complex)
    c[:-1] = (d[1:] - d[:-1]) / h - h * (2.0 * b[:-1] + b[1:]) / 3.0
    a_last = (b[-1] - b[-2]) / (3.0 * h[-1])
    c[-1] = c[-2] + 2.0 * b[-2] * h[-1] + 3.0 * a_last * h[-1] ** 2
    return d, c


def _runs(flag, need, value=True):
    """Index of the first gate of every run of >= need consecutive gates equal to value (greedy, non-overlapping use by caller)."""
    f = flag == value
    out, i, n = [], 0, len(f)
    while i < n:
        if f[i]:
            j = i
            while j < n and f[j]:
                j += 1
            if j - i >= need:
                out.append((i, j))
            i = j
        else:
            i += 1
    return out


def dispersion(z, n):
    """|mean| of the unit vectors z over a sliding window of n gates (NaN gates ignored, NaN where under half the window is valid)."""
    n = max(1, min(int(n), len(z)))
    ok = np.isfinite(z.real) & np.isfinite(z.imag)
    zz = np.where(ok, z, 0.0)
    k = np.ones(n)
    s = np.convolve(zz, k, "same")
    c = np.convolve(ok.astype(float), k, "same")
    with np.errstate(invalid="ignore", divide="ignore"):
        D = np.abs(s) / c
    D[c < 0.5 * n] = np.nan
    return D


def rain_cells(D, rho, good_gates, bad_gates, d_thresh, rho_thresh):
    """List of (start, stop) gate index pairs of rain cells along a ray (see the module docstring)."""
    n = len(D)
    cells, i = [], 0
    good = np.isfinite(D) & (D > d_thresh)
    if rho is None:
        bad = np.isfinite(D) & (D <= d_thresh) | ~np.isfinite(D)
    else:
        bad = (np.isfinite(D) & (D <= d_thresh) & ~(rho >= rho_thresh)) | ~np.isfinite(D)
    while i < n:
        st = None
        run = 0
        for j in range(i, n):
            if good[j]:
                run += 1
                if run >= good_gates:
                    st = j - good_gates + 1
                    break
            else:
                run = 0
        if st is None:
            break
        run, en = 0, n
        for j in range(st + good_gates, n):
            if bad[j]:
                run += 1
                if run >= bad_gates:
                    en = j - bad_gates + 1
                    break
            else:
                run = 0
        cells.append((st, en))
        i = en + bad_gates
    return cells


def _run_mean(x, n):
    """Running mean over n gates ignoring NaN; NaN where the whole window is NaN."""
    n = min(int(n), len(x))
    if n <= 1:
        return x
    ok = np.isfinite(x)
    k = np.ones(n)
    s = np.convolve(np.where(ok, x, 0.0), k, "same")
    c = np.convolve(ok.astype(float), k, "same")
    with np.errstate(invalid="ignore", divide="ignore"):
        out = s / c
    out[c == 0] = np.nan
    return out


def _run_filter(x, n, method):
    """Running mean or median of x over n gates (odd), NaN ignored."""
    n = int(n)
    if n <= 1:
        return x
    if n % 2 == 0:
        n += 1
    h = n // 2
    pad = np.pad(x, h, constant_values=np.nan)
    win = np.lib.stride_tricks.sliding_window_view(pad, n)
    ok = np.isfinite(win).any(axis=1)
    out = np.full(len(x), np.nan)
    if ok.any():
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                out[ok] = (np.nanmedian(win[ok], axis=1) if method == "median" else np.nanmean(win[ok], axis=1))
    return out


def lsf_slope(r_km, y, n_gates):
    """Slope of a least-squares line through y(r) over a window of n_gates[i] valid gates centered on each gate i (clipped at the
    ends). r_km, y are the valid gates only; n_gates is an integer array like y. Returns the slope per gate (unit of y per km)."""
    N = len(r_km)
    i = np.arange(N)
    h = np.maximum(np.asarray(n_gates, int) // 2, 1)
    lo, hi = np.maximum(i - h, 0), np.minimum(i + h, N - 1)
    def cs(a):
        return np.r_[0.0, np.cumsum(a)]
    Sr, Sy, Srr, Sry = cs(r_km), cs(y), cs(r_km * r_km), cs(r_km * y)
    n = (hi - lo + 1).astype(float)
    sr, sy = Sr[hi + 1] - Sr[lo], Sy[hi + 1] - Sy[lo]
    srr, sry = Srr[hi + 1] - Srr[lo], Sry[hi + 1] - Sry[lo]
    den = srr - sr * sr / n
    with np.errstate(invalid="ignore", divide="ignore"):
        sl = (sry - sr * sy / n) / den
    sl[(den <= 0) | (n < 3)] = np.nan
    return sl


def kdp_ray(rng_m, phidp_deg, rho=None, unamb_deg=360.0, lam=1.1, lam_rough=0.1, mask=True, disp_gates=5, d_thresh=0.98,
            good_gates=5, bad_gates=3, rho_thresh=0.9, min_gates=8, kdp_floor=0.1, adaptive=True, kdp_min=-10.0, kdp_max=40.0,
            method="spline", dbz=None, lsf_dbz=40.0, lsf_gates_low=None, lsf_gates_high=None, lsf_window_km=None,
            lsf_km_low=6.25, lsf_km_high=2.25,
            pre_smooth_gates=0, kdp_smooth_gates=0, kdp_smooth_method="median"):
    """KDP (deg/km) along one ray; NaN where there is none. phidp_deg may hold NaN. Returns an array like phidp_deg."""
    n = len(phidp_deg)
    out = np.full(n, np.nan)
    ok = np.isfinite(phidp_deg)
    if ok.sum() < max(min_gates, 4):
        return out
    kfac = 360.0 / float(unamb_deg)
    z = np.where(ok, np.exp(1j * np.radians(np.where(ok, phidp_deg, 0.0)) * kfac), np.nan + 0j)
    D = dispersion(z, int(disp_gates))
    cells = rain_cells(D, rho, int(good_gates), int(bad_gates), float(d_thresh), float(rho_thresh)) if mask else [(0, n)]
    rkm = np.asarray(rng_m, float) / 1000.0
    dr_km = float(np.median(np.diff(rkm[ok]))) if ok.sum() > 1 else 0.05
    dr_km = max(dr_km, 1e-4)
    for st, en in cells:
        idx = np.arange(st, en)
        idx = idx[ok[idx]]
        if len(idx) < max(min_gates, 4):
            continue
        r, y = rkm[idx], z[idx]
        if method == "lsf":
            ph = np.unwrap(np.radians(phidp_deg[idx]) * kfac) / kfac       # radians of PHIDP, unwrapped along the cell
            ph = np.degrees(_run_mean(ph, int(pre_smooth_gates)))
            def _g(km):
                return max(3, int(round(float(km) / dr_km)))
            lo_n = int(lsf_gates_low) if lsf_gates_low else _g(lsf_km_low)
            hi_n = int(lsf_gates_high) if lsf_gates_high else _g(lsf_km_high)
            if lsf_window_km:
                ng = np.full(len(idx), _g(lsf_window_km))
            elif dbz is not None:
                zz = dbz[idx]
                ng = np.where(np.isfinite(zz) & (zz > lsf_dbz), hi_n, lo_n)
            else:
                ng = np.full(len(idx), lo_n)
            kk = 0.5 * lsf_slope(r, ph, ng)
            if kdp_smooth_gates and int(kdp_smooth_gates) > 1:
                kk = _run_filter(kk, kdp_smooth_gates, kdp_smooth_method)
            if kdp_min is not None:
                kk[kk < kdp_min] = np.nan
            if kdp_max is not None:
                kk[kk > kdp_max] = np.nan
            out[idx] = kk
            continue
        if pre_smooth_gates and int(pre_smooth_gates) > 1:
            y = _run_mean(y.real, int(pre_smooth_gates)) + 1j * _run_mean(y.imag, int(pre_smooth_gates))
        d0, c0 = spline_fit(r, y, np.ones(len(idx)), lam_rough * dr_km, np.ones(len(idx) - 1))
        with np.errstate(invalid="ignore", divide="ignore"):
            g0 = np.imag(c0 / d0)                                    # rad/km of the unit-vector angle, rough
        if adaptive:
            floor = 2.0 * kfac * math.radians(kdp_floor)
            gabs = np.maximum(np.abs(np.nan_to_num(g0)), floor)
            q2 = (0.5 * (1.0 / gabs[:-1] + 1.0 / gabs[1:])) ** 2
            if rho is not None and np.isfinite(rho[idx]).any():
                rr = np.clip(np.where(np.isfinite(rho[idx]), np.abs(rho[idx]), 0.9), 0.0, 0.995)
                w2inv = np.maximum(1.0 - rr, 0.005)
            else:
                w2inv = np.maximum(1.0 - np.nan_to_num(D[idx], nan=0.5) ** 2, 0.005)
            w2 = 1.0 / w2inv
            pass
        else:
            q2 = np.ones(len(idx) - 1); w2 = np.ones(len(idx))
        d, c = spline_fit(r, y, w2, lam * dr_km, q2)
        with np.errstate(invalid="ignore", divide="ignore"):
            psi_rate = np.imag(c / d) / kfac                         # rad/km of PHIDP
        kk = 0.5 * np.degrees(psi_rate)                              # deg/km, one-way
        if kdp_smooth_gates and int(kdp_smooth_gates) > 1:
            kk = _run_filter(kk, kdp_smooth_gates, kdp_smooth_method)
        if kdp_min is not None:
            kk[kk < kdp_min] = np.nan
        if kdp_max is not None:
            kk[kk > kdp_max] = np.nan
        out[idx] = kk
    return out


def kdp_field(data, ranges_m, rho_data=None, dbz_data=None, azimuth=None, min_dbz=None, max_range_km=None,
              kdp_smooth_rays=0, kdp_smooth_rays_method="median", **kw):
    """KDP for a whole sweep (rays x gates). data: masked array of PHIDP in degrees; rho_data and dbz_data optional (same shape).
    min_dbz drops gates with ZH below it, max_range_km gates beyond it, and kdp_smooth_rays (odd N) smooths across neighboring rays
    (circular if the azimuths cover the circle). Other keywords go to kdp_ray. Returns a masked float32 array and the number of gates
    with a value."""
    arr = np.ma.filled(np.ma.asarray(data, dtype=float), np.nan)
    rho = None if rho_data is None else np.ma.filled(np.ma.asarray(rho_data, dtype=float), np.nan)
    dbz = None if dbz_data is None else np.ma.filled(np.ma.asarray(dbz_data, dtype=float), np.nan)
    ranges_m = np.asarray(ranges_m, float)
    if max_range_km:
        arr = arr.copy(); arr[:, ranges_m > float(max_range_km) * 1000.0] = np.nan
    if min_dbz is not None and dbz is not None:
        arr = np.where(np.isfinite(dbz) & (dbz >= float(min_dbz)), arr, np.nan)
    res = np.full(arr.shape, np.nan)
    for i in range(arr.shape[0]):
        res[i] = kdp_ray(ranges_m, arr[i], None if rho is None else rho[i], dbz=None if dbz is None else dbz[i], **kw)
    n = int(kdp_smooth_rays or 0)
    if n > 1:
        if n % 2 == 0:
            n += 1
        h = n // 2
        circ = False
        if azimuth is not None:
            az = np.sort(np.asarray(azimuth, float) % 360.0)
            gaps = np.diff(np.r_[az, az[0] + 360.0])
            circ = bool(gaps.max() <= 3.0 * np.median(gaps[gaps > 0]))
        order = np.argsort(np.asarray(azimuth, float) % 360.0) if azimuth is not None else np.arange(res.shape[0])
        rs = res[order]
        pad = (np.pad(rs, ((h, h), (0, 0)), mode="wrap") if circ else np.pad(rs, ((h, h), (0, 0)), mode="constant", constant_values=np.nan))
        win = np.lib.stride_tricks.sliding_window_view(pad, n, axis=0)           # (rays, gates, n)
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            sm = np.nanmedian(win, axis=2) if kdp_smooth_rays_method == "median" else np.nanmean(win, axis=2)
        sm[~np.isfinite(rs)] = np.nan                                            # only where the ray itself had KDP
        out = np.empty_like(res); out[order] = sm; res = out
    m = np.ma.masked_invalid(res).astype("float32")
    return m, int(np.ma.count(m))
