# SPDX-License-Identifier: GPL-2.0-only
# GURT - Copyright (C) the GURT authors.
# This program is free software; you can redistribute it and/or modify it under
# the terms of the GNU General Public License version 2 as published by the
# Free Software Foundation. It is distributed WITHOUT ANY WARRANTY; see the
# file LICENSE for details.
"""GURT-edit: Attenuation and differential-attenuation correction of reflectivity (ZH) and differential reflectivity (ZDR) from the
differential phase, for rain.

Quantities (Bringi et al. 1990; Bringi et al. 2001; Park et al. 2005; Gorgucci and Chandrasekar 2005; Snyder et al. 2010):
  A_H     one-way specific attenuation at H (dB/km), A_H = a ZH^b with ZH in mm^6/m^3 (b about 0.78 at X band)
  A_DP    specific differential attenuation = A_H - A_V = gamma A_H^d
  PHIDP   differential phase, which grows by 2 KDP dr, and A_H = alpha KDP (alpha in dB/deg)
  ZH  = ZH' + 2 int A_H ds ;  ZDR = ZDR' + 2 int A_DP ds     (primes = measured, ds in km)

Methods
  self_consistent  (default; Bringi et al. 2001, modified for X band by Park et al. 2005) in every rain cell the ZPHI profile of A_H
                   (Testud et al. 2000)
                       A_H(r) = ZH'(r)^b (10^(0.1 b alpha dPHI) - 1) / (I(r1,r0) + (10^(0.1 b alpha dPHI) - 1) I(r,r0)),
                       I(r,r0) = 0.46 b int_r^r0 ZH'^b ds
                   is built for a range of alpha and the alpha is kept whose reconstructed PHIDP profile 2 int A_H/alpha ds is closest (sum of
                   absolute differences) to the measured one. For ZDR, gamma follows from the constraint that the corrected ZDR at the far
                   end of the cell is  zdr_p x ZH(r0) [dBZ] - zdr_q  (0 dB with the defaults, Smyth and Illingworth 1998; Park et al. 2005 eq. 10-11).
  zphi             the same profile with a fixed alpha and gamma (Testud et al. 2000).
  kdp              A_H = alpha KDP and A_DP = alpha_dp KDP from a KDP field (Bringi et al. 1990), no reflectivity needed.

Rain cells are found from the phase coherence and RHOHV exactly as for the kdp step; attenuation accumulated in one cell is carried
into the gates behind it ('carry'). A cell ends at its last gate with ZH' of at least min_dbz (10 dBZ), so weak echo and noise behind the rain do not enter the phase change. Cells whose phase change is under min_dphi_deg get no correction. Gates with ZH' below min_dbz are never changed (noise and clear air are not boosted by the path loss behind a cell); min_dbz null corrects them too. Weak gates behind more than weak_pia_db (3 dB) of accumulated attenuation are deleted instead, because their signal is down at the noise floor and no correction can recover it; without this a rim of uncorrected weak gates is left along the far edge of a storm. Coefficients are those of the chosen band; the X and C values come from Park et al. (2005), Snyder et al. (2010) and Bringi et al.
(1990/2001), the S band ones are rough means of Bringi et al. (1990), so check them for your radar, and override alpha / gamma / b when you know better.

Hail, melting layers, large drops (non-Rayleigh scattering, backscatter phase) and partial beam blockage break the assumptions. Gates there
are corrected as if they were rain.
"""
import math

import numpy as np

from edit import kdp as _kdp

# alpha = A_H / KDP (dB per deg), b = exponent of A_H = a Z^b, gamma and d of A_DP = gamma A_H^d
BANDS = {
    "X": {"alpha": 0.254, "alpha_min": 0.139, "alpha_max": 0.335, "b": 0.78, "gamma": 0.139, "d": 1.134, "alpha_dp": 0.0483},
    "C": {"alpha": 0.08, "alpha_min": 0.05, "alpha_max": 0.11, "b": 0.80, "gamma": 0.29, "d": 1.0, "alpha_dp": 0.0157},
    "S": {"alpha": 0.016, "alpha_min": 0.008, "alpha_max": 0.024, "b": 0.78, "gamma": 0.23, "d": 1.0, "alpha_dp": 0.00367},
}


def _cum(f, ds):
    """Cumulative trapezoid integral of f over steps ds (ds[0] = 0)."""
    out = np.zeros(len(f))
    out[1:] = np.cumsum(0.5 * (f[1:] + f[:-1]) * ds[1:])
    return out


def zphi_profile(zlin_b, ds, dphi, alpha, b):
    """A_H profile (dB/km) over a cell from ZH'^b (zlin_b), gate steps ds (km), total phase change dphi (deg, two way) and alpha."""
    e = 10.0 ** (0.1 * b * alpha * dphi) - 1.0
    tot = _cum(zlin_b, ds)
    I_tot = 0.46 * b * tot[-1]
    I_r = 0.46 * b * (tot[-1] - tot)
    den = I_tot + e * I_r
    with np.errstate(invalid="ignore", divide="ignore"):
        A = zlin_b * e / den
    A[~np.isfinite(A)] = 0.0
    return A


def correct_ray(rng_m, z_db, phi_deg, zdr_db=None, rho=None, kdp_ray=None, method="self_consistent", alpha=None, alpha_min=None,
                alpha_max=None, n_alpha=40, b=None, gamma=None, d=None, alpha_dp=None, band="X", zdr_p=0.0, zdr_q=0.0,
                min_dphi_deg=5.0, min_dbz=10.0, phidp_smooth_gates=9, end_gates=5, max_pia_db=30.0, carry=True, unamb_deg=360.0,
                disp_gates=5, d_thresh=0.98, good_gates=5, bad_gates=3, rho_thresh=0.9, min_gates=8, fixed_alpha=None, fixed_gamma=None, fixed_dphi=None):
    """Corrections along one ray. fixed_alpha / fixed_gamma (per-gate arrays) replace the fitted cell alpha / gamma by their median over the cell. Returns dict of arrays (length of the ray): dz, ddr (dB added to ZH and ZDR), alpha, gamma (cell
    values repeated over the cell's gates, NaN elsewhere). Gates without data get 0."""
    n = len(z_db)
    P = BANDS[band]
    b = float(P["b"] if b is None else b)
    d = float(P["d"] if d is None else d)
    gam_fix = float(P["gamma"] if gamma is None else gamma)
    out = {"dz": np.zeros(n), "ddr": np.zeros(n), "alpha": np.full(n, np.nan), "gamma": np.full(n, np.nan), "dphi": np.full(n, np.nan)}
    rkm = np.asarray(rng_m, float) / 1000.0
    ok_phi = np.isfinite(phi_deg)
    if ok_phi.sum() < max(min_gates, 4):
        return out
    kfac = 360.0 / float(unamb_deg)
    z = np.where(ok_phi, np.exp(1j * np.radians(np.where(ok_phi, phi_deg, 0.0)) * kfac), np.nan + 0j)
    D = _kdp.dispersion(z, int(disp_gates))
    cells = _kdp.rain_cells(D, rho, int(good_gates), int(bad_gates), float(d_thresh), float(rho_thresh))
    a_lo = float(P["alpha_min"] if alpha_min is None else alpha_min)
    a_hi = float(P["alpha_max"] if alpha_max is None else alpha_max)
    a_fix = float(P["alpha"] if alpha is None else alpha)
    adp = float(P["alpha_dp"] if alpha_dp is None else alpha_dp)
    off_z = off_d = 0.0
    for st, en in cells:
        idx = np.arange(st, en)
        idx = idx[ok_phi[idx]]
        if min_dbz is not None:                                          # the rain ends at the last gate with echo above min_dbz
            strong = np.flatnonzero(np.isfinite(z_db[idx]) & (np.asarray(z_db, float)[idx] >= float(min_dbz)))
            if len(strong) < 2:
                continue
            idx = idx[strong[0]:strong[-1] + 1]
        if len(idx) < max(min_gates, 4):
            continue
        last = idx[-1]
        r = rkm[idx]
        ds = np.r_[0.0, np.diff(r)]
        if method == "kdp":
            kk = np.where(np.isfinite(kdp_ray[idx]), np.maximum(kdp_ray[idx], 0.0), 0.0)
            A = a_fix * kk
            Adp = adp * kk
            al, gm = a_fix, adp / a_fix if a_fix > 0 else np.nan
        else:
            ph = np.degrees(np.unwrap(np.radians(phi_deg[idx]) * kfac)) / kfac
            ph = _kdp._run_mean(ph, int(phidp_smooth_gates))
            ne = int(max(1, min(end_gates, len(ph) // 3)))
            ph = ph - np.nanmean(ph[:ne])
            ph[ph < 0] = 0.0
            phi = ph
            dphi = float(np.nanmean(ph[-ne:]))
            out["dphi"][idx] = dphi
            if fixed_dphi is not None:
                v = np.asarray(fixed_dphi, float)[idx]
                if np.isfinite(v).any() and np.isfinite(dphi):
                    dphi = float(np.nanmedian(v))
            if not np.isfinite(dphi) or dphi < float(min_dphi_deg):
                if carry:
                    out["dz"][last + 1:] = off_z; out["ddr"][last + 1:] = off_d
                out["dz"][idx] = off_z; out["ddr"][idx] = off_d
                continue
            zl = np.asarray(z_db, float)[idx] + off_z
            zok = np.isfinite(zl)
            zlin_b = np.where(zok, (10.0 ** (np.where(zok, zl, 0.0) / 10.0)) ** b, 0.0)
            if method == "zphi":
                al = a_fix
                A = zphi_profile(zlin_b, ds, dphi, al, b)
            else:
                best, al = np.inf, None
                fa = None
                if fixed_alpha is not None:
                    v = np.asarray(fixed_alpha, float)[idx]
                    fa = float(np.nanmedian(v)) if np.isfinite(v).any() else None
                for a in ([] if fa is not None else np.linspace(a_lo, a_hi, int(n_alpha))):
                    if a * dphi > float(max_pia_db):
                        continue
                    Ac = zphi_profile(zlin_b, ds, dphi, a, b)
                    err = float(np.sum(np.abs(2.0 * _cum(Ac, ds) / a - phi)))
                    if err < best:
                        best, al = err, a
                if fa is not None:
                    al = fa
                    if al * dphi > float(max_pia_db):                    # the neighbors' alpha with this ray's phase: keep within the cap
                        dphi = float(max_pia_db) / al
                if al is None:                                           # every alpha gives more than max_pia_db: use the smallest
                    al = a_lo
                A = zphi_profile(zlin_b, ds, dphi, al, b)
            Adp = None
        cumA = 2.0 * _cum(A, ds)
        tot = float(cumA[-1])
        out["dz"][idx] = off_z + cumA
        out["alpha"][idx] = al
        # differential attenuation
        if method == "kdp":
            cumD = 2.0 * _cum(Adp, ds)
            gm = adp / a_fix if a_fix > 0 else np.nan
        else:
            Ad1 = np.power(np.maximum(A, 0.0), d)
            gm = gam_fix
            if method == "self_consistent" and zdr_db is not None:
                zd = np.asarray(zdr_db, float)[idx] + off_d
                ne = int(max(1, end_gates))
                tail = np.flatnonzero(np.isfinite(zd) & zok)[-ne:]
                if len(tail) >= 1:
                    zc_end = float(np.median((zl + cumA)[tail]))
                    zd_end = float(np.median(zd[tail]))
                    target = float(zdr_p) * zc_end - float(zdr_q)
                    base = 2.0 * float(_cum(Ad1, ds)[-1])
                    if base > 1e-9:
                        gm = max(0.0, (target - zd_end) / base)
            if fixed_gamma is not None and method == "self_consistent":
                v = np.asarray(fixed_gamma, float)[idx]
                if np.isfinite(v).any():
                    gm = float(np.nanmedian(v))
            cumD = 2.0 * gm * _cum(Ad1, ds)
        out["ddr"][idx] = off_d + cumD
        out["gamma"][idx] = gm
        if carry:
            off_z += tot
            off_d += float(cumD[-1])
            out["dz"][last + 1:] = off_z
            out["ddr"][last + 1:] = off_d
    return out


def _ray_median(a, n, wrap):
    """Running nanmedian over n neighboring rays (axis 0) for every gate."""
    n = int(n)
    h = n // 2
    R = a.shape[0]
    if wrap:
        ext = np.concatenate([a[-h:], a, a[:h]], axis=0)
    else:
        ext = np.concatenate([np.full((h, a.shape[1]), np.nan), a, np.full((h, a.shape[1]), np.nan)], axis=0)
    st = np.stack([ext[k:k + R] for k in range(n)], axis=0)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return np.nanmedian(st, axis=0)


def attenuation_field(z, phidp, ranges_m, zdr=None, rho=None, kdp=None, weak_pia_db=3.0, smooth_rays=0, wrap=False, phidp_smooth_km=1.0, end_km=1.0, **kw):
    """Whole sweep. z, phidp (deg), zdr, rho, kdp: masked arrays (rays x gates). Returns masked float32 arrays: z_corr, zdr_corr (or None),
    pia (two-way dB added to ZH), alpha, gamma, and the number of gates changed."""
    gs = float(np.nanmedian(np.diff(np.asarray(ranges_m, float)))) / 1000.0 if len(ranges_m) > 1 else 0.0
    for k, km, dflt in (("phidp_smooth_gates", phidp_smooth_km, 9), ("end_gates", end_km, 5)):   # windows given in km unless set in gates
        if kw.get(k) is None:
            kw[k] = int(max(1, round(float(km) / gs))) if (km and gs > 0) else dflt
    Z = np.ma.filled(np.ma.asarray(z, dtype=float), np.nan)
    PH = np.ma.filled(np.ma.asarray(phidp, dtype=float), np.nan)
    ZD = None if zdr is None else np.ma.filled(np.ma.asarray(zdr, dtype=float), np.nan)
    RH = None if rho is None else np.ma.filled(np.ma.asarray(rho, dtype=float), np.nan)
    KD = None if kdp is None else np.ma.filled(np.ma.asarray(kdp, dtype=float), np.nan)
    shp = Z.shape
    dz = np.zeros(shp); dd = np.zeros(shp); al = np.full(shp, np.nan); gm = np.full(shp, np.nan); dp = np.full(shp, np.nan)
    for i in range(shp[0]):
        r = correct_ray(ranges_m, Z[i], PH[i], None if ZD is None else ZD[i], None if RH is None else RH[i],
                        None if KD is None else KD[i], **kw)
        dz[i], dd[i], al[i], gm[i], dp[i] = r["dz"], r["ddr"], r["alpha"], r["gamma"], r["dphi"]
    if int(smooth_rays or 0) >= 3 and kw.get("method", "self_consistent") == "self_consistent":
        # the alpha and gamma of a ray are fitted from that ray alone and are noisy: use their median over neighboring rays instead
        n_sm = int(smooth_rays) | 1
        sa = _ray_median(al, n_sm, wrap)
        sg = _ray_median(gm, n_sm, wrap)
        dz = np.zeros(shp); dd = np.zeros(shp); al2 = np.full(shp, np.nan); gm2 = np.full(shp, np.nan)
        for i in range(shp[0]):
            r = correct_ray(ranges_m, Z[i], PH[i], None if ZD is None else ZD[i], None if RH is None else RH[i],
                            None if KD is None else KD[i], fixed_alpha=sa[i], fixed_gamma=sg[i], **kw)
            dz[i], dd[i], al2[i], gm2[i] = r["dz"], r["ddr"], r["alpha"], r["gamma"]
        al, gm = al2, gm2
    min_dbz = kw.get("min_dbz", 10.0)
    drop = np.zeros(shp, bool)
    if min_dbz is not None:                                        # weak gates (noise, clear air) are not boosted by the path loss
        weak = ~(np.isfinite(Z) & (Z >= float(min_dbz)))
        if weak_pia_db is not None:                                # ... and behind a lot of attenuation they are no signal at all: drop them
            drop = weak & (dz > float(weak_pia_db))
        dz[weak] = 0.0
        dd[weak] = 0.0
    zc = np.ma.masked_invalid(np.where(drop, np.nan, Z + dz)).astype("float32")
    zdc = None if ZD is None else np.ma.masked_invalid(np.where(drop, np.nan, ZD + dd)).astype("float32")
    n = int(np.count_nonzero(np.isfinite(Z) & (dz > 0)))
    return zc, zdc, np.ma.masked_invalid(np.where(np.isfinite(Z) & ~drop, dz, np.nan)).astype("float32"), \
        np.ma.masked_invalid(np.where(drop, np.nan, al)).astype("float32"), np.ma.masked_invalid(np.where(drop, np.nan, gm)).astype("float32"), n
