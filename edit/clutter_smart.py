# SPDX-License-Identifier: GPL-2.0-only
# GURT - Copyright (C) the GURT authors.
# This program is free software; you can redistribute it and/or modify it under
# the terms of the GNU General Public License version 2 as published by the
# Free Software Foundation. It is distributed WITHOUT ANY WARRANTY; see the
# file LICENSE for details.
"""GURT-edit: Context-aware ground-clutter removal.

The classic test (radial velocity near zero AND reflectivity above a floor) also hits real weather where the velocity
passes through zero, the zero isodop. This module keeps that test only to pick *candidates*, then looks at the gates
around each candidate and deletes it only when the surroundings say it is not weather.

Single polarization: wind-field consistency.  The velocity of the neighboring gates that are NOT candidates (the
moving ones) is fitted with a plane, v = a + b*dx + c*dy, and extrapolated to the candidate. Weather that crosses zero
is smooth, so the plane predicts a value near zero there: the candidate agrees with its surroundings and is kept.
A clutter patch sitting in moving air disagrees (the plane predicts a clearly non-zero velocity where the gate reads
zero) and is deleted. The fit is tried on a small window first and then on larger ones, so an isodop band wider than the
small window is still recognized. Where there are too few moving gates at any scale (a big patch of stationary echo, or
echo at the edge of the data) the decision falls back on reflectivity texture: gates in rough (spiky) echo are deleted,
gates in smooth echo are kept (`undecided`: "texture", "keep" or "delete").

Dual polarization (a RHOHV field is present): the mean correlation coefficient around the candidate decides. At or above
rhohv_met it is weather and is kept, at or below rhohv_clutter it is clutter and is deleted; in between the single
polarization tests above decide.

Written from this description (the texture measure is the usual TDBZ clutter indicator); no code from other packages.
"""
import numpy as np


def _pad(a, ry, rg, wrap, fill=0.0):
    out = np.pad(a, ((0, 0), (rg, rg)), constant_values=fill)
    if ry:
        out = np.concatenate([out[-ry:], out, out[:ry]], axis=0) if wrap else np.pad(out, ((ry, ry), (0, 0)), constant_values=fill)
    return out


def _bs(p, ry, rg, h, w):
    """Window sums of an already padded array, aligned to the unpadded cells."""
    c = np.zeros((p.shape[0] + 1, p.shape[1] + 1))
    c[1:, 1:] = p.cumsum(0).cumsum(1)
    ky, kg = 2 * ry + 1, 2 * rg + 1
    return c[ky:ky + h, kg:kg + w] - c[:h, kg:kg + w] - c[ky:ky + h, :w] + c[:h, :w]


def box_sum(a, ry, rg, wrap=True):
    """Sum of *a* over the (2*ry+1) x (2*rg+1) window around every cell; rays wrap round when *wrap*."""
    a = np.asarray(a, "float64")
    return _bs(_pad(a, ry, rg, wrap), ry, rg, *a.shape)


def box_mean(a, ok, ry, rg, wrap=True):
    """Mean of *a* over the window counting only cells where *ok*; NaN where the window has no valid cell. Also returns the count."""
    s = box_sum(np.where(ok, a, 0.0), ry, rg, wrap)
    n = box_sum(ok.astype("float64"), ry, rg, wrap)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, s / np.maximum(n, 1), np.nan), n


def tdbz(z, ry=2, rg=3, wrap=True):
    """Reflectivity texture: window mean of the squared gate-to-gate dBZ differences (range and azimuth), dB^2."""
    z = np.asarray(z, "float64")
    dr = np.full(z.shape, np.nan)
    dr[:, 1:] = (z[:, 1:] - z[:, :-1]) ** 2
    da = np.full(z.shape, np.nan)
    da[1:] = (z[1:] - z[:-1]) ** 2
    if wrap:
        da[0] = (z[0] - z[-1]) ** 2
    r = np.where(np.isfinite(dr) & np.isfinite(da), 0.5 * (dr + da), np.where(np.isfinite(dr), dr, da))
    return box_mean(r, np.isfinite(r), ry, rg, wrap)[0]


def plane_predict(v, use, ry, rg, wrap=True, ridge=1e-3):
    """Fit v = a + b*dx + c*dy to the cells where *use* in the window around each cell and return the prediction at the
    cell (a), the number of cells used and the slopes b (per gate) and c (per ray)."""
    v = np.asarray(v, "float64")
    h, w = v.shape
    wt = _pad(use.astype("float64"), ry, rg, wrap)
    vv = _pad(np.where(use, v, 0.0), ry, rg, wrap)
    Y = np.arange(wt.shape[0], dtype="float64")[:, None] * np.ones((1, wt.shape[1]))
    X = np.ones((wt.shape[0], 1)) * np.arange(wt.shape[1], dtype="float64")[None, :]
    S = lambda a: _bs(a, ry, rg, h, w)
    S1, SX, SY = S(wt), S(wt * X), S(wt * Y)
    SXX, SXY, SYY = S(wt * X * X), S(wt * X * Y), S(wt * Y * Y)
    Sv, SvX, SvY = S(vv), S(vv * X), S(vv * Y)
    xc = (np.arange(w, dtype="float64") + rg)[None, :] * np.ones((h, 1))
    yc = (np.arange(h, dtype="float64") + ry)[:, None] * np.ones((1, w))
    Sdx, Sdy = SX - xc * S1, SY - yc * S1
    Sxx = SXX - 2 * xc * SX + xc * xc * S1
    Syy = SYY - 2 * yc * SY + yc * yc * S1
    Sxy = SXY - xc * SY - yc * SX + xc * yc * S1
    Sxv, Syv = SvX - xc * Sv, SvY - yc * Sv
    A = np.empty((h * w, 3, 3))
    A[:, 0, 0] = S1.ravel(); A[:, 0, 1] = A[:, 1, 0] = Sdx.ravel(); A[:, 0, 2] = A[:, 2, 0] = Sdy.ravel()
    A[:, 1, 1] = Sxx.ravel() + ridge; A[:, 1, 2] = A[:, 2, 1] = Sxy.ravel(); A[:, 2, 2] = Syy.ravel() + ridge
    b = np.stack([Sv.ravel(), Sxv.ravel(), Syv.ravel()], axis=1)
    ok = S1.ravel() >= 3
    out = np.full(h * w, np.nan)
    sx = np.full(h * w, np.nan)
    sy = np.full(h * w, np.nan)
    if ok.any():
        sol = np.linalg.solve(A[ok], b[ok][:, :, None])[:, :, 0]
        out[ok], sx[ok], sy[ok] = sol[:, 0], sol[:, 1], sol[:, 2]
    return out.reshape(h, w), S1, sx.reshape(h, w), sy.reshape(h, w)


def clutter_candidates(vel, dbz, vel_max=1.0, dbz_min=10.0):
    v = np.asarray(vel, "float64"); z = np.asarray(dbz, "float64")
    with np.errstate(invalid="ignore"):
        return np.isfinite(v) & np.isfinite(z) & (np.abs(v) <= vel_max) & (z >= dbz_min)


def smart_clutter_mask(vel, dbz, rhohv=None, vel_max=1.0, dbz_min=10.0, windows=((9, 15), (21, 41)), min_fit=12,
                       pred_tol=1.0, min_span=4.0, undecided="texture", tdbz_max=40.0, tdbz_veto=90.0, min_density=0.3, density_window=(5, 7), rhohv_met=0.95, rhohv_clutter=0.9,
                       fit_vel_max=None, wrap=True):
    """Boolean mask of the gates to delete, and a dict of diagnostics (candidates, pred, tdbz, rhohv, weather).

    windows: (rays, gates) sizes tried in turn; min_fit: moving gates needed in a window for the plane fit to count;
    pred_tol: a candidate whose surroundings predict |velocity| above this (m/s) is clutter. min_span: the fitted velocity must change by at least this much (m/s) across the window for the field to count as an isodop (a crossing); a flat near-zero field is judged by texture (tdbz_max). min_density: a candidate is deleted only when at least this fraction of the gates around it (density_window rays x gates) are candidates too, because clutter occurs in patches and an isolated near-zero gate among moving ones is weather. tdbz_veto: echo rougher than this (dB^2) is never accepted as weather."""
    v = np.asarray(vel, "float64"); z = np.asarray(dbz, "float64")
    cand = clutter_candidates(v, z, vel_max, dbz_min)
    fin = np.isfinite(v)
    if fit_vel_max is None:
        top = float(np.nanmax(np.abs(v))) if fin.any() else 0.0
        fit_vel_max = 0.8 * top if top > 5.0 else np.inf        # near the Nyquist limit the field may be folded
    use = fin & (np.abs(np.where(fin, v, 0.0)) > vel_max) & (np.abs(np.where(fin, v, 0.0)) <= fit_vel_max)
    pred = np.full(v.shape, np.nan)
    span = np.full(v.shape, np.nan)
    for ry_, rg_ in windows:
        p, n, sx, sy = plane_predict(v, use, int(ry_) // 2, int(rg_) // 2, wrap)
        take = cand & ~np.isfinite(pred) & (n >= min_fit)
        pred[take] = p[take]
        span[take] = (np.abs(sx) * (int(rg_) - 1) + np.abs(sy) * (int(ry_) - 1))[take]   # change of the fitted velocity across the window
    decided = np.isfinite(pred)
    tex = tdbz(z, 2, 3, wrap)
    sp_clutter = decided & (np.abs(pred) > pred_tol)
    # a field that is flat and near zero is no isodop (an isodop is a crossing): the texture has to speak for it
    flat = decided & ~sp_clutter & (span < min_span)
    sp_clutter = sp_clutter | (flat & np.isfinite(tex) & (tex > tdbz_max))
    sp_weather = decided & ~sp_clutter
    sp_clutter = sp_clutter | (sp_weather & np.isfinite(tex) & (tex > tdbz_veto))    # spiky echo is never accepted as weather
    if undecided == "texture":
        und_clutter = ~decided & np.isfinite(tex) & (tex > tdbz_max)
    elif undecided == "delete":
        und_clutter = ~decided
    else:
        und_clutter = np.zeros(v.shape, bool)
    clutter = sp_clutter | und_clutter
    rho_m = None
    if rhohv is not None:
        r = np.asarray(rhohv, "float64")
        rho_m, _ = box_mean(r, np.isfinite(r), 2, 3, wrap)
        met = np.isfinite(rho_m) & (rho_m >= rhohv_met)
        clu = np.isfinite(rho_m) & (rho_m <= rhohv_clutter)
        clutter = np.where(met, False, np.where(clu, True, clutter))
    if min_density:                      # clutter comes in patches: a lone near-zero gate among moving ones is weather
        dr, dg = int(density_window[0]) // 2, int(density_window[1]) // 2
        dens, _ = box_mean(cand.astype("float64"), fin, dr, dg, wrap)
        patch = np.isfinite(dens) & (dens >= min_density)
        clutter = clutter & patch
    mask = cand & clutter
    return mask, {"candidates": cand, "pred": pred, "span": span, "tdbz": tex, "rhohv": rho_m, "weather": cand & ~mask}


def apply_smart(vol, closed=None, fields=None, suffix=None, vel=None, dbz=None, rhohv=None, **kw):
    """Run the context-aware clutter filter on every PPI sweep of *vol*. The gates found are deleted from *fields*
    (default every field of the sweep), in place, or, with *suffix* (e.g. "_F"), written to new fields NAME+suffix
    and the originals are left alone. Returns {"sweeps", "candidates", "deleted"}."""
    from edit.qc import find_field, _delete_gates_safe
    rep = {"sweeps": 0, "candidates": 0, "deleted": 0}
    for sw in vol.sweeps:
        if getattr(sw, "scan_type", "ppi") == "rhi" or not sw.fields:
            continue
        names = list(sw.fields)
        vf, zf = find_field(names, "vel", vel), find_field(names, "dbz", dbz)
        if vf is None or zf is None:
            raise ValueError("clutter_smart needs a velocity field and a reflectivity field (name them with 'vel' and 'dbz')")
        rf = find_field(names, "rhohv", rhohv)
        fl = lambda k: np.ma.filled(np.ma.asarray(sw.fields[k]).astype("float64"), np.nan)
        wrap = bool(closed(sw)) if closed is not None else True
        mask, d = smart_clutter_mask(fl(vf), fl(zf), fl(rf) if rf else None, wrap=wrap, **kw)
        shape = mask.shape
        for f in (fields or names):
            if suffix and f.endswith(suffix) and not fields:
                continue                      # already a filtered copy
            if f not in sw.fields or np.ma.getdata(sw.fields[f]).shape != shape:
                continue
            new = _delete_gates_safe(sw.fields[f], mask)
            if suffix:
                sw.fields[f + suffix] = new
                if hasattr(vol, "field_names") and f + suffix not in vol.field_names:
                    vol.field_names.append(f + suffix)
            else:
                sw.fields[f] = new
        rep["sweeps"] += 1
        rep["candidates"] += int(d["candidates"].sum())
        rep["deleted"] += int(mask.sum())
    return rep
