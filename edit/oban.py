# SPDX-License-Identifier: GPL-2.0-only
# GURT - Copyright (C) the GURT authors.
# This program is free software; you can redistribute it and/or modify it under
# the terms of the GNU General Public License version 2 as published by the
# Free Software Foundation. It is distributed WITHOUT ANY WARRANTY; see the
# file LICENSE for details.
"""GURT-edit: Objective analysis (Cressman / multi-pass Barnes) of single-radar sweeps, and time averaging /
time interpolation of the analyzed fields.

This is the technique Snyder & Bluestein (2014, Wea. Forecasting) call "OBAN": each sweep of radial
velocity is analyzed onto a fine Cartesian grid with a two-pass Barnes scheme (kappa 0.0097 km^2, gamma 0.3,
15 m grid), and consecutive scans are averaged on that grid to estimate a short-period (2 s) mean VR.
It is a single-Doppler method: only the radial component is analyzed, no wind vector is retrieved.

Re-implemented from the published algorithms (Cressman 1959, Barnes 1964, Koch et al. 1983), in C
(libgurt, gurt_oban2d) with a pure numpy fallback.  Coordinates are kilometers east / north of the radar.
"""
import math
import numpy as np

MAX_CELLS = 4_000_000


def sweep_points(sw, field, min_range_km=0.0, max_range_km=None, origin_km=(0.0, 0.0)):
    """Valid gates of a sweep -> (x_km, y_km, value, ray_idx, gate_idx); x east, y north of the radar,
    along the (elevation-tilted) beam projected on the ground.  `origin_km` = where this radar is in the analysis
    frame (another radar's position, for a dual-Doppler analysis); the gates are placed relative to it."""
    data = np.ma.asarray(sw.fields[field], dtype=float)
    ok = ~np.ma.getmaskarray(data) & np.isfinite(np.ma.getdata(data))
    rng = np.asarray(sw.ranges, float) / 1000.0
    ok &= (rng >= min_range_km)[None, :]
    if max_range_km:
        ok &= (rng <= max_range_km)[None, :]
    ri, gi = np.nonzero(ok)
    az = np.deg2rad(np.asarray(sw.azimuth, float))[ri]
    el = np.deg2rad(np.asarray(sw.elevation, float))[ri] if sw.elevation is not None else 0.0
    gr = rng[gi] * np.cos(el)
    return (origin_km[0] + gr * np.sin(az), origin_km[1] + gr * np.cos(az),
            np.ma.getdata(data)[ri, gi].astype(float), ri, gi)


def auto_kappa(sw, center_km=None):
    """Barnes smoothing parameter (km^2) from the data spacing (Koch et al. 1983: kappa = 5.052 (2 d / pi)^2,
    d = the larger of the gate spacing and the beam spacing).  The beam spacing is taken at the range of `center_km`
    (x, y km from the radar: the middle of the analysis window) when given, else at the sweep's median range.  A vortex
    close to the radar needs far less smoothing than the sweep as a whole does."""
    rng = np.asarray(sw.ranges, float) / 1000.0
    dg = float(np.median(np.diff(rng))) if len(rng) > 1 else 0.025
    az = np.sort(np.asarray(sw.azimuth, float))
    daz = np.median(np.abs(np.diff(az))) if len(az) > 2 else 1.0
    r = float(np.hypot(*center_km)) if center_km is not None else float(np.median(rng))
    d = max(dg, r * math.radians(daz))
    return 5.052 * (2.0 * d / math.pi) ** 2


def window_center(grid, sw):
    """(x, y) km of the middle of an analysis grid if the grid is a window (smaller than the sweep's median range),
    else None (a whole-sweep grid)."""
    x0, y0, dx, dy, nx, ny = grid
    span = max(dx * (nx - 1), dy * (ny - 1))
    rng = np.asarray(sw.ranges, float) / 1000.0
    if span >= float(np.median(rng)):
        return None
    return (x0 + 0.5 * dx * (nx - 1), y0 + 0.5 * dy * (ny - 1))


def make_grid(x, y, dx_km, center_km=None, half_km=None, pad_km=0.0):
    """(x0, y0, dx, dy, nx, ny).  center_km + half_km = a square window; otherwise the bounding box of the points."""
    if center_km is not None and half_km:
        x_lo, x_hi = center_km[0] - half_km, center_km[0] + half_km
        y_lo, y_hi = center_km[1] - half_km, center_km[1] + half_km
    else:
        if len(x) == 0:
            raise ValueError("no valid gates to analyze")
        x_lo, x_hi, y_lo, y_hi = float(np.min(x)), float(np.max(x)), float(np.min(y)), float(np.max(y))
    x_lo -= pad_km; y_lo -= pad_km; x_hi += pad_km; y_hi += pad_km
    d = float(dx_km)
    nx = int(math.ceil((x_hi - x_lo) / d)) + 1
    ny = int(math.ceil((y_hi - y_lo) / d)) + 1
    if nx * ny > MAX_CELLS:
        raise ValueError(f"grid would have {nx}x{ny} = {nx * ny:,} cells; use a larger grid spacing or a smaller window "
                         f"(center_km / half_km)")
    return (x_lo, y_lo, d, d, nx, ny)


def grid_xy(grid):
    x0, y0, dx, dy, nx, ny = grid
    return x0 + dx * np.arange(nx), y0 + dy * np.arange(ny)


def _py_scatter(x, y, val, method, par, grid, sw, sv, cnt):
    x0, y0, dx, dy, nx, ny = grid
    cut2 = 7.0 * par if method == "barnes" else par * par
    rad = math.sqrt(cut2)
    ri, rj = int(math.ceil(rad / dx)), int(math.ceil(rad / dy))
    ci = np.floor((x - x0) / dx + 0.5).astype(np.int64)
    cj = np.floor((y - y0) / dy + 0.5).astype(np.int64)
    N = nx * ny
    for dj in range(-rj, rj + 1):
        j = cj + dj
        for di in range(-ri, ri + 1):
            i = ci + di
            m = (i >= 0) & (i < nx) & (j >= 0) & (j < ny)
            d2 = (x - (x0 + i * dx)) ** 2 + (y - (y0 + j * dy)) ** 2
            if method == "barnes":
                m &= d2 <= cut2
                w = np.exp(-d2 / par)
            else:
                m &= d2 < cut2
                w = (cut2 - d2) / (cut2 + d2)
            idx = (j * nx + i)[m]
            sw += np.bincount(idx, w[m], N)
            sv += np.bincount(idx, (w * val)[m], N)
            if cnt is not None:
                cnt += np.bincount(idx, minlength=N)


def _py_sample(g, grid, x, y):
    x0, y0, dx, dy, nx, ny = grid
    fx, fy = (x - x0) / dx, (y - y0) / dy
    i = np.floor(fx).astype(np.int64)
    j = np.floor(fy).astype(np.int64)
    i = np.where((i == nx - 1) & (fx == i), i - 1, i)
    j = np.where((j == ny - 1) & (fy == j), j - 1, j)
    ok = (i >= 0) & (j >= 0) & (i < nx - 1) & (j < ny - 1)
    i0, j0 = np.clip(i, 0, nx - 2), np.clip(j, 0, ny - 2)
    tx, ty = fx - i0, fy - j0
    a, b, c, d = g[j0, i0], g[j0, i0 + 1], g[j0 + 1, i0], g[j0 + 1, i0 + 1]
    v = (1 - ty) * ((1 - tx) * a + tx * b) + ty * ((1 - tx) * c + tx * d)
    return np.where(ok, v, np.nan)           # NaN corners propagate


def _py_oban2d(x, y, v, grid, method, hsp, gamma, npass, minsum, mincount):
    x0, y0, dx, dy, nx, ny = grid
    N = nx * ny
    use = np.isfinite(v) & np.isfinite(x) & np.isfinite(y)
    x, y, v = x[use], y[use], v[use]
    sw, sv, cnt = np.zeros(N), np.zeros(N), np.zeros(N, np.int64)
    _py_scatter(x, y, v, method, hsp, grid, sw, sv, cnt)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where((sw > 0) & (sw >= minsum) & (cnt >= mincount), sv / sw, np.nan).reshape(ny, nx)
    cnt1 = cnt.reshape(ny, nx).astype(np.int32)
    par = hsp
    for _ in range(2, npass + 1):
        par = par * gamma if method == "barnes" else par * math.sqrt(gamma)
        b = _py_sample(out, grid, x, y)
        keep = np.isfinite(b)
        x, y, v, b = x[keep], y[keep], v[keep], b[keep]
        sw, sv = np.zeros(N), np.zeros(N)
        _py_scatter(x, y, v - b, method, par, grid, sw, sv, None)
        with np.errstate(invalid="ignore", divide="ignore"):
            corr = np.where(sw > 0, sv / sw, 0.0).reshape(ny, nx)
        out = out + corr
    return out, cnt1


def oban2d(x, y, v, grid, method="barnes", kappa=0.0097, gamma=0.3, npass=2, minsum=0.1, mincount=1,
           use_native=True):
    """Analyze scattered (x, y, v) onto `grid` (see make_grid). Returns (field[ny, nx] with NaN where there is too
    little data, count[ny, nx]).  Barnes: `kappa` is the smoothing parameter (km^2); Cressman: `kappa` is the radius
    of influence (km).  Pass k > 1 uses kappa * gamma^(k-1) (Barnes) and corrects the analysis with the residuals."""
    method = str(method).lower()
    if method not in ("barnes", "cressman"):
        raise ValueError("method must be 'barnes' or 'cressman'")
    if kappa <= 0 or gamma <= 0 or npass < 1:
        raise ValueError("kappa and gamma must be > 0 and passes >= 1")
    x = np.asarray(x, float); y = np.asarray(y, float); v = np.asarray(v, float)
    if use_native:
        try:
            from edit.native import native
            nat = native()
            if nat is not None and nat.has_oban():
                return nat.oban2d(x, y, v, grid, method, kappa, gamma, npass, minsum, mincount)
        except Exception:
            pass
    return _py_oban2d(x, y, v, grid, method, kappa, gamma, npass, minsum, mincount)


def taper_weight(d, R):
    """1 for d <= R, raised-cosine fade to 0 at 2R."""
    d = np.asarray(d, float)
    t = np.clip((d - R) / max(R, 1e-9), 0.0, 1.0)
    return 0.5 * (1.0 + np.cos(np.pi * t))


def analyze_sweep(sw, field, grid=None, dx_m=None, method="barnes", kappa=None, gamma=0.3, npass=2,
                  minsum=0.1, mincount=1, min_range_km=0.0, max_range_km=None, shift_km=(0.0, 0.0),
                  center_km=None, half_km=None, taper=None, origin_km=(0.0, 0.0)):
    """Objective analysis of one sweep's `field`.  `shift_km` moves the gates (advection to a reference time).
    `taper` = (cx, cy, R) km: the shift is applied in full within R of (cx, cy) (the vortex center when the scan was
    taken) and fades out to nothing at 2R, so the background keeps its place and only the vortex region is carried.
    `origin_km`: this radar's (x, y) km in the analysis frame (default: the frame is centered on this radar).
    Returns dict(z, grid, count, kappa)."""
    x, y, v, _, _ = sweep_points(sw, field, min_range_km, max_range_km, origin_km)
    if taper is not None:
        wgt = taper_weight(np.hypot(x - taper[0], y - taper[1]), taper[2])
        x = x + shift_km[0] * wgt; y = y + shift_km[1] * wgt
    else:
        x = x + shift_km[0]; y = y + shift_km[1]
    if grid is None:
        if dx_m is None:
            rng = np.asarray(sw.ranges, float)
            dx_m = max(5.0, 0.6 * float(np.median(np.diff(rng)))) if len(rng) > 1 else 15.0
        grid = make_grid(x, y, dx_m / 1000.0, center_km, half_km)
    if kappa is None:
        wc = window_center(grid, sw)
        ak = auto_kappa(sw, None if wc is None else (wc[0] - origin_km[0], wc[1] - origin_km[1]))
        kappa = ak if method == "barnes" else 3.0 * ak ** 0.5
    z, cnt = oban2d(x, y, v, grid, method, kappa, gamma, npass, minsum, mincount)
    return {"z": z, "grid": grid, "count": cnt, "kappa": kappa}


def sample_to_gates(z, grid, sw):
    """Bilinear sample of an analyzed grid back onto a sweep's own gates -> masked (nrays, ngates) float32."""
    rng = np.asarray(sw.ranges, float) / 1000.0
    az = np.deg2rad(np.asarray(sw.azimuth, float))
    el = np.deg2rad(np.asarray(sw.elevation, float)) if sw.elevation is not None else np.zeros_like(az)
    gr = rng[None, :] * np.cos(el)[:, None]
    x = (gr * np.sin(az)[:, None]).ravel()
    y = (gr * np.cos(az)[:, None]).ravel()
    v = _py_sample(z, grid, x, y).reshape(len(az), len(rng))
    return np.ma.masked_invalid(v).astype("float32")


def _lin(a, b, w):
    return (1.0 - w) * a + w * b


def _shift_for(i, t, scans, motion, centers):
    """Km shift that carries scan i's gates to time t: constant motion (u, v in m/s), or, when `centers`
    (one (x, y) km per scan) is given, so that the vortex center lands where it is at t."""
    ti = scans[i][1]
    if centers is not None:
        ts = np.array([s[1] for s in scans], float)
        cx = np.interp(t, ts, [c[0] for c in centers])
        cy = np.interp(t, ts, [c[1] for c in centers])
        return (cx - centers[i][0], cy - centers[i][1])
    return (motion[0] * (t - ti) / 1000.0, motion[1] * (t - ti) / 1000.0)


_TIME_KW = ("follow_km", "track_centers", "fixed_footprint")


def _scan_center(i, scans, motion, centers, track_centers, center_km):
    """Where the vortex center was (km) when scan i was taken, or None when it is not known."""
    if track_centers is not None:
        return tuple(track_centers[i])
    if centers is not None:
        return tuple(centers[i])
    if center_km is not None:
        ts = [s[1] for s in scans]
        dt = scans[i][1] - float(np.mean(ts))
        return (center_km[0] + motion[0] * dt / 1000.0, center_km[1] + motion[1] * dt / 1000.0)
    return None


def interpolate_in_time(scans, field, t, grid=None, motion=(0.0, 0.0), centers=None, window_s=0.0, nsub=5,
                        require_both=True, follow_km=None, track_centers=None, fixed_footprint=True, **kw):
    """Analyzed `field` at time t (s, same clock as the scans) by linear interpolation in time between the two
    scans that bracket it, after carrying each scan's gates to t with the storm/vortex motion (frozen-field
    assumption).  scans = [(sweep, t_s), ...] sorted by time.
    follow_km: only gates within this radius of the vortex center are carried with the motion (a cosine fade over the
    next follow_km); the rest of the field stays put.  Needs the center: `track_centers` (one (x, y) km per scan),
    `centers`, or `center_km` (then moved with `motion`).  None = carry the whole field (the old behavior).
    fixed_footprint: keep the data footprint of the real scans (a cell is valid only where the bracketing scans really
    had data) instead of letting the edge of the sector slide with the motion.  With window_s > 0 the result is the mean of nsub
    instants spread over [t - window_s/2, t + window_s/2] (an N-second mean of the interpolated record); inside a
    pair of scans gap seconds apart that equals the interpolated value at the window midpoint, so a window shorter
    than the gap cannot be resolved better than that.  Returns dict(z, grid, count)."""
    ts = [s[1] for s in scans]
    if any(b <= a for a, b in zip(ts, ts[1:])):
        raise ValueError("scan times must be strictly increasing")
    if grid is None:
        x, y, _, _, _ = sweep_points(scans[0][0], field, kw.get("min_range_km", 0.0), kw.get("max_range_km"), kw.get("origin_km", (0.0, 0.0)))
        dxm = kw.get("dx_m")
        if dxm is None:
            rng = np.asarray(scans[0][0].ranges, float)
            dxm = max(5.0, 0.6 * float(np.median(np.diff(rng))))
        grid = make_grid(x, y, dxm / 1000.0, kw.get("center_km"), kw.get("half_km"))
    cache, cover = {}, {}
    akw0 = {k: v for k, v in kw.items() if k not in ("dx_m", "center_km", "half_km")}

    def an(i, tt):
        sh = _shift_for(i, tt, scans, motion, centers)
        key = (i, round(sh[0], 6), round(sh[1], 6))
        if key not in cache:
            tap = None
            if follow_km:
                c = _scan_center(i, scans, motion, centers, track_centers, kw.get("center_km"))
                if c is not None:
                    tap = (c[0], c[1], float(follow_km))
            cache[key] = analyze_sweep(scans[i][0], field, grid=grid, shift_km=sh, taper=tap, **akw0)
        return cache[key]

    def cov(i):
        if i not in cover:
            cover[i] = np.isfinite(analyze_sweep(scans[i][0], field, grid=grid, **{**akw0, "npass": 1})["z"])
        return cover[i]

    times = [t] if window_s <= 0 else list(np.linspace(t - window_s / 2.0, t + window_s / 2.0, max(2, int(nsub))))
    acc, n_ok = [], 0
    for tt in times:
        if tt < ts[0] - 1e-9 or tt > ts[-1] + 1e-9:
            raise ValueError(f"time {tt:.2f} s is outside the scans ({ts[0]:.2f} .. {ts[-1]:.2f} s); no extrapolation")
        j = int(np.searchsorted(ts, tt, side="right"))
        j = min(max(j, 1), len(ts) - 1)
        i = j - 1
        w = (tt - ts[i]) / (ts[j] - ts[i])
        a, b = an(i, tt), an(j, tt)
        za, zb = a["z"], b["z"]
        if w <= 1e-9:
            z = za.copy()
        elif w >= 1 - 1e-9:
            z = zb.copy()
        else:
            z = _lin(za, zb, w)                 # NaN if either scan has no data there
            if not require_both:
                z = np.where(np.isnan(z), np.where(w < 0.5, za, zb), z)
                z = np.where(np.isnan(z), np.where(w < 0.5, zb, za), z)
        if fixed_footprint:
            ci, cj = cov(i), cov(j)
            keep = ci if w <= 1e-9 else cj if w >= 1 - 1e-9 else (ci & cj if require_both else ci | cj)
            z = np.where(keep, z, np.nan)
        acc.append(z)
    with np.errstate(invalid="ignore"):
        zz = np.mean(np.stack(acc), axis=0)
    return {"z": zz, "grid": grid, "count": a["count"]}


def validate_interpolation(scans, field, k, grid=None, motion=(0.0, 0.0), centers=None, return_grids=False, **kw):
    """Leave-one-out test of the temporal interpolation: predict scan k from scans k-1 and k+1 and compare with
    the real scan k on the analysis grid. Also reports the persistence baseline (scan k-1 carried by `motion`).
    Returns dict(rmse, bias, corr, peak_true, peak_pred, rmse_persistence, n)."""
    if not (0 < k < len(scans) - 1):
        raise ValueError("need a scan before and after scan k")
    sub = [scans[k - 1], scans[k + 1]]
    cen = None if centers is None else [centers[k - 1], centers[k + 1]]
    t = scans[k][1]
    pred = interpolate_in_time(sub, field, t, grid=grid, motion=motion, centers=cen, **kw)
    g = pred["grid"]
    akw = {a: b for a, b in kw.items() if a not in ("dx_m", "center_km", "half_km") + _TIME_KW}
    true = analyze_sweep(scans[k][0], field, grid=g, **akw)["z"]
    base = analyze_sweep(scans[k - 1][0], field, grid=g, shift_km=_shift_for(0, t, [scans[k - 1], scans[k]], motion, None), **akw)["z"]
    m = np.isfinite(pred["z"]) & np.isfinite(true)
    if not m.any():
        raise ValueError("no overlapping valid grid points to compare")
    d = pred["z"][m] - true[m]
    mb = m & np.isfinite(base)
    out = {"n": int(m.sum()), "rmse": float(np.sqrt(np.mean(d ** 2))), "bias": float(np.mean(d)),
           "corr": float(np.corrcoef(pred["z"][m], true[m])[0, 1]) if m.sum() > 2 else float("nan"),
           "peak_true": float(np.nanmax(np.abs(true[m]))), "peak_pred": float(np.nanmax(np.abs(pred["z"][m]))),
           "rmse_persistence": float(np.sqrt(np.mean((base[mb] - true[mb]) ** 2))) if mb.any() else float("nan")}
    if return_grids:
        out.update({"pred": pred["z"], "true": true, "grid": g})
    return out


def scan_means(scans, field, n=2, max_gap=None, **kw):
    """The averaging of Snyder & Bluestein (2014): every scan is analyzed on the grid by itself (no motion, no shifting)
    and the analyzes of n consecutive scans are averaged (n = 2: the "2-s mean", n = 3: the "4-s mean" for scans 2 s
    apart).  A cell needs a value in every analysis.  Groups whose consecutive scans are more than max_gap seconds
    apart are skipped (a 2-s mean of scans 26 s apart is not a 2-s mean).  Returns dict(times (mean scan time of each group), zs, grid,
    singles (per-scan analyzes), raw (per scan: min, max gate value inside the grid), single_times)."""
    if n < 1 or n > len(scans):
        raise ValueError(f"cannot average {n} scan(s): there are {len(scans)}")
    first = analyze_sweep(scans[0][0], field, **kw)
    grid = first["grid"]
    akw = {k: v for k, v in kw.items() if k not in ("dx_m", "center_km", "half_km")}
    singles = [first["z"]] + [analyze_sweep(s, field, grid=grid, **akw)["z"] for s, _ in scans[1:]]
    xs, ys = grid_xy(grid)
    raw = []
    for s, _ in scans:
        x, y, v, _a, _b = sweep_points(s, field, kw.get("min_range_km") or 0.0, kw.get("max_range_km"))
        m = (x >= xs[0]) & (x <= xs[-1]) & (y >= ys[0]) & (y <= ys[-1])
        if m.any():
            j = int(np.argmax(np.where(m, v, -np.inf)))
            raw.append((float(v[m].min()), float(v[m].max()), float(x[j]), float(y[j])))
        else:
            raw.append((float("nan"),) * 4)
    tt = [t for _, t in scans]
    zs, times, skipped = [], [], 0
    for i in range(len(scans) - n + 1):
        if max_gap and n > 1 and any(tt[i + k + 1] - tt[i + k] > max_gap for k in range(n - 1)):
            skipped += 1
            continue
        zs.append(np.mean(np.stack(singles[i:i + n]), axis=0))      # NaN where any analysis is missing
        times.append(float(np.mean(tt[i:i + n])))
    if not zs:
        raise ValueError(f"no group of {n} scans lies within {max_gap:g} s of each other (scan times {', '.join(f'{t:g}' for t in tt)})")
    return {"skipped": skipped, "times": times, "zs": zs, "grid": grid, "singles": singles, "raw": raw, "single_times": tt}


def retrieve_tangential(vr, grid, center, motion=(0.0, 0.0), min_r_km=0.05, cos_min=0.3, elev_deg=0.0):
    """Wind estimate from ONE radar's radial velocity by assuming the flow about `center` (x, y km) is
    translation (`motion`, m/s) plus a purely tangential (cyclonic positive) vortex.  Along the beam
        VR / cos(elev) = (u_t, v_t) . b + Vt * (t . b)        (b = unit vector radar -> point, t = unit tangent)
    so Vt = (VR / cos(elev) - motion . b) / (t . b).  Where |t . b| < cos_min (the line through the radar and the center,
    where the beam is perpendicular to the flow) or the point is within min_r_km of the center the estimate is
    left empty.  Radial inflow/outflow is not included: it leaks into Vt where t . b is small.
    Returns dict(vt, u, v, speed, aspect) on the grid (NaN where not retrievable); speed is the ground-relative
    magnitude of translation + tangential wind."""
    xs, ys = grid_xy(grid)
    X, Y = np.meshgrid(xs, ys)
    rho = np.hypot(X, Y)
    with np.errstate(invalid="ignore", divide="ignore"):
        bx, by = X / rho, Y / rho
        rx, ry = X - center[0], Y - center[1]
        rr = np.hypot(rx, ry)
        tx, ty = -ry / rr, rx / rr
        A = tx * bx + ty * by
        vrc = np.asarray(vr, float) / max(math.cos(math.radians(elev_deg)), 1e-3) - (motion[0] * bx + motion[1] * by)
        ok = (np.abs(A) >= cos_min) & (rr >= min_r_km) & (rho > 0) & np.isfinite(vrc)
        vt = np.where(ok, vrc / A, np.nan)
    u = vt * tx + motion[0]
    v = vt * ty + motion[1]
    return {"vt": vt, "u": u, "v": v, "speed": np.hypot(u, v), "aspect": np.where(rho > 0, A, np.nan)}


def wind_derivatives(u, v, xs_km, ys_km):
    """Vertical vorticity  dv/dx - du/dy  and horizontal divergence  du/dx + dv/dy  (both in 1/s; cyclonic vorticity
    positive) of a wind field on a regular grid: u, v are (ny, nx) in m/s (NaN where missing), xs_km / ys_km the grid
    coordinates (x east, y north).  Centered differences inside the data, one-sided at the grid edge; a point next to a gap
    is left empty.  A uniform translation does not change either quantity, so ground-relative winds are fine.
    Returns dict(vort, div)."""
    u = np.asarray(u, float); v = np.asarray(v, float)
    xs = 1000.0 * np.asarray(xs_km, float); ys = 1000.0 * np.asarray(ys_km, float)
    if u.shape != (len(ys), len(xs)) or v.shape != u.shape:
        raise ValueError("u and v must be (ny, nx) arrays on the given grid")
    if len(xs) < 3 or len(ys) < 3:
        raise ValueError("the grid needs at least 3 points in each direction")
    with np.errstate(invalid="ignore"):
        du_dy, du_dx = np.gradient(u, ys, xs)
        dv_dy, dv_dx = np.gradient(v, ys, xs)
    return {"vort": dv_dx - du_dy, "div": du_dx + dv_dy}


def max_mean_wind(zs, times, grid, windows=(1.0, 2.0, 3.0, 5.0), use_abs=True):
    """Highest wind (or |VR|) anywhere on the grid, instantaneous and averaged over running windows of the
    interpolated time series.  zs (nt, ny, nx) at `times` (s).  A window of W seconds centered on t averages the
    samples with |s - t| <= W/2 (needs at least two, all valid at the cell; windows that do not fit inside the
    record are skipped), so the sampling must be finer than W (oban --step).
    Returns list of dict(window_s, t_s, value, x_km, y_km, n); window_s 0 is the instantaneous maximum."""
    zs = np.asarray(zs, float); times = np.asarray(times, float)
    xs, ys = grid_xy(grid)
    f = np.abs(zs) if use_abs else zs
    rows = []
    for W in [0.0] + [float(w) for w in windows if float(w) > 0]:
        best = None
        for i, t in enumerate(times):
            if W == 0:
                m, n = f[i], 1
            else:
                sel = np.nonzero(np.abs(times - t) <= W / 2 + 1e-6)[0]
                if len(sel) < 2 or t - W / 2 < times[0] - 1e-6 or t + W / 2 > times[-1] + 1e-6:
                    continue
                m, n = np.mean(f[sel], axis=0), len(sel)      # NaN wherever one sample is missing
            if not np.isfinite(m).any():
                continue
            j = np.unravel_index(np.nanargmax(np.where(np.isfinite(m), m, -np.inf)), m.shape)
            if best is None or m[j] > best["value"]:
                best = {"window_s": W, "t_s": float(t), "value": float(m[j]), "x_km": float(xs[j[1]]), "y_km": float(ys[j[0]]), "n": n}
        if best is not None:
            rows.append(best)
    return rows


def max_mean_series(zs, times, grid, window_s, use_abs=True):
    """Maximum over the grid of the running mean (window_s, centered) at every time: (times, value, x_km, y_km), NaN
    where the window does not fit in the record or has fewer than two samples (window 0 = instantaneous)."""
    zs = np.asarray(zs, float); times = np.asarray(times, float)
    xs, ys = grid_xy(grid)
    f = np.abs(zs) if use_abs else zs
    val = np.full(len(times), np.nan); px = np.full(len(times), np.nan); py = np.full(len(times), np.nan)
    for i, t in enumerate(times):
        if window_s <= 0:
            m = f[i]
        else:
            sel = np.nonzero(np.abs(times - t) <= window_s / 2 + 1e-6)[0]
            if len(sel) < 2 or t - window_s / 2 < times[0] - 1e-6 or t + window_s / 2 > times[-1] + 1e-6:
                continue
            m = np.mean(f[sel], axis=0)
        if np.isfinite(m).any():
            j = np.unravel_index(np.nanargmax(np.where(np.isfinite(m), m, -np.inf)), m.shape)
            val[i], px[i], py[i] = m[j], xs[j[1]], ys[j[0]]
    return times, val, px, py


def max_wind_by_time(zs, times, grid, use_abs=True):
    zs = np.asarray(zs, float)
    xs, ys = grid_xy(grid)
    out = []
    for i, t in enumerate(np.asarray(times, float)):
        a = np.abs(zs[i]) if use_abs else zs[i]
        if not np.isfinite(a).any():
            out.append({"t_s": float(t), "value": float("nan"), "x_km": float("nan"), "y_km": float("nan")})
            continue
        j = np.unravel_index(np.nanargmax(np.where(np.isfinite(a), a, -np.inf)), a.shape)
        out.append({"t_s": float(t), "value": float(a[j]), "x_km": float(xs[j[1]]), "y_km": float(ys[j[0]])})
    return out


def write_maxwind_csv(path, zs, times, grid, windows=(1.0, 2.0, 3.0, 5.0), use_abs=True):
    """CSV with the overall maxima per averaging window (rows 'window') and the maximum at each time (rows 'time')."""
    import csv
    summ = max_mean_wind(zs, times, grid, windows, use_abs)
    per = max_wind_by_time(zs, times, grid, use_abs)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Kind", "Window(s)", "Time(s)", "Max(m/s)", "x(km)", "y(km)", "Samples"])
        for r in summ:
            w.writerow(["window", f"{r['window_s']:g}", f"{r['t_s']:.3f}", f"{r['value']:.3f}", f"{r['x_km']:.4f}", f"{r['y_km']:.4f}", r["n"]])
        for r in per:
            w.writerow(["time", 0, f"{r['t_s']:.3f}", f"{r['value']:.3f}", f"{r['x_km']:.4f}", f"{r['y_km']:.4f}", 1])
    return summ, per


def save_grid(path, fields, grid, attrs=None):
    """Write analyzed grids ({name: 2-D array}) to .npz or .nc (netCDF4, when installed)."""
    xs, ys = grid_xy(grid)
    attrs = dict(attrs or {})
    if str(path).lower().endswith(".nc"):
        import netCDF4
        with netCDF4.Dataset(path, "w") as nc:
            nc.createDimension("y", len(ys)); nc.createDimension("x", len(xs))
            vx = nc.createVariable("x", "f8", ("x",)); vx[:] = xs; vx.units = "km"; vx.long_name = "km east of radar"
            vy = nc.createVariable("y", "f8", ("y",)); vy[:] = ys; vy.units = "km"; vy.long_name = "km north of radar"
            for k, a in fields.items():
                v = nc.createVariable(k, "f4", ("y", "x"), fill_value=np.float32(-9999.0))
                v[:] = np.ma.masked_invalid(np.asarray(a, float))
            for k, a in attrs.items():
                try:
                    setattr(nc, k, a)
                except Exception:
                    setattr(nc, k, str(a))
        return path
    np.savez_compressed(path, x_km=xs, y_km=ys, **{k: np.asarray(v, np.float32) for k, v in fields.items()},
                        **{"attr_" + k: np.asarray(v) for k, v in attrs.items()})
    return path


def save_stack(path, name, times, zs, grid, attrs=None):
    """Write a time stack (nt, ny, nx) of analyzed grids plus the times (s) to .npz or .nc."""
    zs = np.asarray(zs, np.float32)
    times = np.asarray(times, float)
    xs, ys = grid_xy(grid)
    attrs = dict(attrs or {})
    if str(path).lower().endswith(".nc"):
        import netCDF4
        with netCDF4.Dataset(path, "w") as nc:
            nc.createDimension("time", len(times)); nc.createDimension("y", len(ys)); nc.createDimension("x", len(xs))
            vt = nc.createVariable("time", "f8", ("time",)); vt[:] = times; vt.units = "seconds since first scan"
            vx = nc.createVariable("x", "f8", ("x",)); vx[:] = xs; vx.units = "km"
            vy = nc.createVariable("y", "f8", ("y",)); vy[:] = ys; vy.units = "km"
            v = nc.createVariable(name, "f4", ("time", "y", "x"), fill_value=np.float32(-9999.0))
            v[:] = np.ma.masked_invalid(zs)
            for k, a in attrs.items():
                setattr(nc, k, a if isinstance(a, (int, float, str)) else str(a))
        return path
    np.savez_compressed(path, time_s=times, x_km=xs, y_km=ys, **{name: zs}, **{"attr_" + k: np.asarray(v) for k, v in attrs.items()})
    return path
