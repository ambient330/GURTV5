# SPDX-License-Identifier: GPL-2.0-only
# GURT - Copyright (C) the GURT authors.
# This program is free software; you can redistribute it and/or modify it under
# the terms of the GNU General Public License version 2 as published by the
# Free Software Foundation. It is distributed WITHOUT ANY WARRANTY; see the
# file LICENSE for details.
"""GURT-edit: Sweep-to-sweep azimuth "jiggle" estimation and correction.

Antennas that scan back and forth (alternate sweeps clockwise and counter-clockwise) often carry an azimuth error
whose sign follows the rotation direction (lag in the angle read-out or in the time stamps), so a feature appears
at slightly different azimuths in adjacent sweeps.  For a trial shift d the azimuths of clockwise sweeps are moved by
+d and of counter-clockwise sweeps by -d; adjacent sweeps (different direction, similar elevation) are bilinearly
sampled on one polar grid on the ground and the cost is the area-weighted root-mean-square difference of the chosen
field.  The shift with the lowest cost (refined by a parabola through its neighbors) is the correction: add it to
clockwise sweeps and subtract it from counter-clockwise ones.  The cost loop is in C (libgurt, gurt_azjitter_pair)
with a numpy fallback.

Written from this description; no code from other packages.
"""
import math
import numpy as np

REFLECTIVITY = ("DBZ", "DZ", "REF", "ZH", "DBZH", "ZT", "CZ", "DBZ_F", "DBT")


def sweep_direction(sw):
    """+1 when azimuth increases along the sweep (clockwise), -1 when it decreases, 0 if it cannot be told."""
    az = np.asarray(sw.azimuth, float)
    if az.size < 3:
        return 0
    d = (np.diff(az) + 180.0) % 360.0 - 180.0
    d = d[np.isfinite(d) & (d != 0)]
    if d.size == 0:
        return 0
    s = float(np.median(d))
    return 1 if s > 0 else -1 if s < 0 else 0


def default_field(sweeps):
    names = set(sweeps[0].fields) if sweeps else set()
    for f in REFLECTIVITY:
        if f in names:
            return f
    return None


def _prep(sw, field):
    """(az sorted, ranges, elevation, data[nray, ngate] with NaN, direction) for one sweep."""
    az = np.asarray(sw.azimuth, float) % 360.0
    o = np.argsort(az, kind="stable")
    data = np.ma.filled(np.ma.asarray(sw.fields[field], dtype=np.float32), np.nan)[o]
    data = np.where(np.isfinite(data), data, np.nan).astype(np.float32)
    el = float(np.nanmean(np.asarray(sw.elevation, float))) if sw.elevation is not None else float(sw.fixed_angle or 0.0)
    return az[o], np.asarray(sw.ranges, float), el, data, sweep_direction(sw)


def _py_pair(a, b, shifts, r0, r1, dr, daz, maxgap):
    """numpy version of gurt_azjitter_pair."""
    nr = int(math.floor((r1 - r0) / dr)); nphi = int(math.floor(360.0 / daz + 0.5))
    phi = (np.arange(nphi) + 0.5) * daz
    rg = r0 + (np.arange(nr) + 0.5) * dr
    ss = np.zeros(len(shifts)); sw = np.zeros(len(shifts)); cn = np.zeros(len(shifts), np.int64)

    def sample(side, shift):
        az, rng, el, v, _ = side
        n = len(az)
        p = (phi - shift) % 360.0
        hi = np.searchsorted(az, p, side="left")
        b1 = np.where(hi >= n, 0, hi); a0 = np.where(hi == 0, n - 1, hi - 1)
        gap = (az[b1] - az[a0]) % 360.0
        if n == 1:
            gap = np.full_like(gap, 360.0)
        good = (gap > 0) & (gap <= maxgap)
        t = np.where(good, ((p - az[a0]) % 360.0) / np.where(gap > 0, gap, 1.0), 0.0)
        ng = len(rng); dg = (rng[-1] - rng[0]) / (ng - 1) if ng > 1 else 1.0
        fg = (rg / math.cos(math.radians(el)) - rng[0]) / dg
        inr = (fg >= 0) & (fg <= ng - 1)
        k = np.clip(np.floor(fg).astype(int), 0, max(ng - 2, 0)); u = np.where(ng > 1, fg - k, 0.0); k1 = np.minimum(k + 1, ng - 1)
        A = v[a0][:, k]; B = v[a0][:, k1]; Cc = v[b1][:, k]; D = v[b1][:, k1]
        T = t[:, None]; U = u[None, :]
        out = (1 - T) * ((1 - U) * A + U * B) + T * ((1 - U) * Cc + U * D)
        out[~good, :] = np.nan
        out[:, ~inr] = np.nan
        return out

    for s, d in enumerate(shifts):
        za = sample(a, a[4] * d); zb = sample(b, b[4] * d)
        ok = np.isfinite(za) & np.isfinite(zb)
        w = np.broadcast_to(rg[None, :], ok.shape)
        diff = np.where(ok, za - zb, 0.0)
        ss[s] = float(np.sum(diff * diff * w * ok)); sw[s] = float(np.sum(w * ok)); cn[s] = int(ok.sum())
    return ss, sw, cn


def pair_cost(a, b, shifts, r0, r1, dr, daz, maxgap, use_native=True):
    if use_native:
        try:
            from edit.native import native
            nat = native()
            if nat is not None and nat.has_azjitter():
                return nat.azjitter_pair(a, b, shifts, r0, r1, dr, daz, maxgap)
        except Exception:
            pass
    return _py_pair(a, b, shifts, r0, r1, dr, daz, maxgap)


def refine_minimum(shifts, cost):
    """Index-of-minimum with a parabolic refinement of the position (NaN costs are ignored)."""
    c = np.asarray(cost, float)
    if not np.isfinite(c).any():
        return float("nan"), -1
    i = int(np.nanargmin(c))
    if 0 < i < len(c) - 1 and np.isfinite(c[i - 1]) and np.isfinite(c[i + 1]):
        d = c[i - 1] - 2 * c[i] + c[i + 1]
        if d > 0:
            return float(shifts[i] + 0.5 * (c[i - 1] - c[i + 1]) / d * (shifts[1] - shifts[0])), i
    return float(shifts[i]), i


def estimate(sweeps, field=None, max_shift=1.0, step=0.05, min_range_km=1.0, max_range_km=None, dr_m=None,
             daz_deg=0.5, max_elev_gap=3.0, use_native=True):
    """Azimuth correction for a volume of PPI sweeps (a list of SweepData).  Returns dict(shifts, cost (RMS, field
    units), best (deg; add to clockwise sweeps, subtract from counter-clockwise), best_index, cost_zero, cost_best,
    pairs (list of (i, j, n_cells)), field, directions)."""
    sweeps = [s for s in sweeps if getattr(s, "scan_type", "ppi") == "ppi"]
    if len(sweeps) < 2:
        raise ValueError("need at least two PPI sweeps")
    field = field or default_field(sweeps)
    if field is None:
        raise ValueError("no reflectivity field found; give one (field=...)")
    for s in sweeps:
        if field not in s.fields:
            raise ValueError(f"a sweep has no field {field!r}")
    dirs = [sweep_direction(s) for s in sweeps]
    els = [float(np.nanmean(np.asarray(s.elevation, float))) if s.elevation is not None else float(s.fixed_angle or 0.0) for s in sweeps]
    order = sorted(range(len(sweeps)), key=lambda i: els[i])
    pairs = [(i, j) for i, j in zip(order, order[1:]) if dirs[i] and dirs[j] and dirs[i] != dirs[j] and abs(els[i] - els[j]) <= max_elev_gap]
    if not pairs:
        if len(set(d for d in dirs if d)) < 2:
            raise ValueError("all sweeps turn the same way, so a direction-dependent azimuth error cannot be estimated "
                             "(it needs clockwise and counter-clockwise sweeps)")
        raise ValueError(f"no adjacent sweeps of opposite direction within {max_elev_gap:g} degrees of elevation")
    shifts = np.round(np.arange(-max_shift, max_shift + step / 2, step), 6)
    prep = {}
    for i, j in pairs:
        for k in (i, j):
            if k not in prep:
                prep[k] = _prep(sweeps[k], field)
    gate = [float(np.median(np.diff(prep[k][1]))) for k in prep if len(prep[k][1]) > 1]
    dr = dr_m or max(50.0, max(gate) if gate else 50.0)
    ss = np.zeros(len(shifts)); sw = np.zeros(len(shifts)); used = []
    for i, j in pairs:
        a, b = prep[i], prep[j]
        rmax = min(a[1][-1] * math.cos(math.radians(a[2])), b[1][-1] * math.cos(math.radians(b[2])))
        r1 = min(rmax, max_range_km * 1000.0) if max_range_km else rmax
        r0 = max(min_range_km * 1000.0, a[1][0], b[1][0])
        if r1 - r0 < 2 * dr:
            continue
        maxgap = 3.0 * max(np.median(np.diff(a[0])) if len(a[0]) > 1 else 1.0, np.median(np.diff(b[0])) if len(b[0]) > 1 else 1.0, daz_deg)
        s1, w1, c1 = pair_cost(a, b, shifts, r0, r1, dr, daz_deg, maxgap, use_native)
        ss += s1; sw += w1; used.append((i, j, int(c1[len(c1) // 2])))
    if not used:
        raise ValueError("the sweeps do not overlap in range")
    with np.errstate(invalid="ignore", divide="ignore"):
        cost = np.where(sw > 0, np.sqrt(ss / sw), np.nan)
    best, ib = refine_minimum(shifts, cost)
    z = int(np.argmin(np.abs(shifts)))
    return {"shifts": shifts, "cost": cost, "best": best, "best_index": ib, "cost_zero": float(cost[z]),
            "cost_best": float(np.nanmin(cost)), "pairs": used, "field": field, "directions": dirs,
            "at_edge": bool(ib in (0, len(shifts) - 1))}


def apply_shift(sweeps, shift_deg):
    """Move the azimuth of every sweep by +shift (clockwise) or -shift (counter-clockwise), in place; returns the
    number of sweeps changed."""
    n = 0
    for s in sweeps:
        d = sweep_direction(s)
        if d:
            s.azimuth = (np.asarray(s.azimuth, float) + d * shift_deg) % 360.0
            n += 1
    return n


# Ray-to-ray jitter inside ONE sweep (works when every sweep turns the same way, or on a single sweep)
def _ray_order(sw):
    """Indices that put the rays in azimuth order along the rotation (handles the 360 wrap)."""
    az = np.asarray(sw.azimuth, float)
    d = sweep_direction(sw) or 1
    rel = ((az - az[0]) * d) % 360.0
    return np.argsort(rel, kind="stable")


def estimate_rays(sw, field=None, iterations=6, max_shift_rays=0.5, min_range_km=1.0, max_range_km=None, smooth=0.0, progress=None):
    """Per-ray azimuth error of a single full-circle PPI sweep, in degrees (index = ray as stored).

    Ray i really looked at azimuth az_i + e_i.  Its neighbors i-1 and i+1 (at their own true positions) give a local
    linear model of the field in azimuth, F(0) ~ reference and dF/daz ~ g, so the observed ray differs from the
    reference by e_i * g.  A least squares fit over the gates gives e_i; the neighbors' own offsets are folded in
    and the estimate is iterated (damped).  The shift is limited to +-max_shift_rays of the ray spacing.
    `smooth` (0..1) blends each estimate with its neighbors' mean to remove the slow part, which is not jitter."""
    field = field or default_field([sw])
    if field is None or field not in sw.fields:
        raise ValueError("no reflectivity field found; give one (field=...)")
    order = _ray_order(sw)
    az = np.asarray(sw.azimuth, float)[order]
    n = len(az)
    if n < 8:
        raise ValueError("too few rays")
    step = np.abs(((np.diff(np.r_[az, az[0] + 360.0 * (sweep_direction(sw) or 1)]) + 180.0) % 360.0) - 180.0)
    h = float(np.median(step))
    f = np.ma.filled(np.ma.asarray(sw.fields[field], float), np.nan)[order]
    rng = np.asarray(sw.ranges, float)
    sel = rng >= min_range_km * 1000.0
    if max_range_km:
        sel &= rng <= max_range_km * 1000.0
    f = f[:, sel]
    offs = (-2, -1, 1, 2)
    nb = [np.roll(f, -k, axis=0) for k in offs]       # nb[j][i] is ray i+offs[j]
    ok = np.isfinite(f)
    for x in nb:
        ok &= np.isfinite(x)
    f0 = np.where(ok, f, 0.0)
    nbz = np.stack([np.where(ok, x, 0.0) for x in nb])      # (4, n, gates)
    e = np.zeros(n)                                   # in ray spacings
    for _it in range(max(1, int(iterations))):
        new = np.zeros(n)
        for i in range(n):
            if progress and i % 30 == 0:
                progress(_it * n + i, max(1, int(iterations)) * n)
            if not ok[i].any():
                continue
            x = np.array([k + e[(i + k) % n] for k in offs])        # neighbor positions relative to ray i
            A = np.stack([np.ones(4), x, x * x], axis=1)             # local quadratic in azimuth
            P = np.linalg.pinv(A)                                    # (3, 4)
            coef = np.tensordot(P, nbz[:, i, :], axes=(1, 0))        # (3, gates): value, slope at ray i
            ref, g = coef[0], coef[1]
            den = float(np.sum(g * g * ok[i]))
            if den > 1e-9:
                new[i] = float(np.sum((f0[i] - ref) * g * ok[i])) / den
        new = np.clip(new, -max_shift_rays, max_shift_rays)
        e = 0.5 * e + 0.5 * new
    if smooth > 0:
        e = e - smooth * 0.5 * (np.roll(e, 1) + np.roll(e, -1))
    out = np.zeros(n)
    out[order] = e * h
    return out


def roughness(sw, field=None, min_range_km=1.0):
    """Mean absolute second difference of the field across rays (a measure of ray-to-ray ragged-ness; lower is smoother)."""
    field = field or default_field([sw])
    order = _ray_order(sw)
    f = np.ma.filled(np.ma.asarray(sw.fields[field], float), np.nan)[order]
    f = f[:, np.asarray(sw.ranges, float) >= min_range_km * 1000.0]
    d2 = f - 0.5 * (np.roll(f, 1, 0) + np.roll(f, -1, 0))
    return float(np.nanmean(np.abs(d2)))


def gate_mask(ranges_m, apply_min_km=None, apply_max_km=None, skip_km=None):
    """Boolean per gate: True where the correction is applied.  Gates outside [apply_min_km, apply_max_km] or inside any
    (lo, hi) of skip_km (kilometers) are False.  None when nothing is restricted."""
    if apply_min_km is None and apply_max_km is None and not skip_km:
        return None
    r = np.asarray(ranges_m, float) / 1000.0
    m = np.ones(r.shape, bool)
    if apply_min_km is not None:
        m &= r >= float(apply_min_km)
    if apply_max_km is not None:
        m &= r <= float(apply_max_km)
    for lo, hi in (skip_km or []):
        m &= ~((r >= float(min(lo, hi))) & (r <= float(max(lo, hi))))
    return m


def correct_rays(sw, offsets_deg, regrid=True, gates=None):
    """Apply per-ray offsets.  regrid=True resamples every field onto the nominal azimuths (linear in azimuth, between
    the two nearest rays); regrid="nearest" does the same but copies the nearest ray instead of blending two, so no
    value is invented or smoothed and no holes grow (velocity folds between neighboring rays stay intact); regrid=False
    just moves the stored azimuths by the offsets (fields untouched).  With "linear" (True), velocity-like fields are
    interpolated like the rest, so a fold between neighboring rays is not specially handled.
    gates: optional boolean per gate (see gate_mask); gates that are False keep the values as recorded, so the correction
    can be limited to a range interval (not possible with regrid=False, which only moves whole rays)."""
    if gates is not None:
        gates = np.asarray(gates, bool)
        if regrid is False:
            raise ValueError("a range limit needs the fields to be resampled (do not use --no-regrid / regrid false)")
        keep = {k: np.ma.array(a, copy=True) for k, a in sw.fields.items()}
        keep_rf = {k: np.array(v, copy=True) for k, v in (getattr(sw, "range_folded", None) or {}).items()}
        correct_rays(sw, offsets_deg, regrid)
        for k, a in sw.fields.items():
            if k in keep and keep[k].shape == a.shape and a.shape[1] == gates.size:
                a[:, ~gates] = keep[k][:, ~gates]
        for k, v in (getattr(sw, "range_folded", None) or {}).items():
            if k in keep_rf and keep_rf[k].shape == np.shape(v) and np.shape(v)[1] == gates.size:
                v[:, ~gates] = keep_rf[k][:, ~gates]
        return sw
    off = np.asarray(offsets_deg, float)
    az = np.asarray(sw.azimuth, float)
    if not regrid:
        sw.azimuth = (az + off) % 360.0
        return sw
    order = _ray_order(sw)
    d = sweep_direction(sw) or 1
    true = (az + off)[order]
    base = az[order][0]
    pos = ((true - base) * d) % 360.0                 # true position along the sweep
    nom = ((az[order] - base) * d) % 360.0
    srt = np.argsort(pos); pos_s = pos[srt]
    ext_pos = np.r_[pos_s - 360.0, pos_s, pos_s + 360.0]
    idx = np.r_[srt, srt, srt]
    i1n = np.clip(np.searchsorted(ext_pos, nom), 1, len(ext_pos) - 1)
    near = np.where((nom - ext_pos[i1n - 1]) < (ext_pos[i1n] - nom), idx[i1n - 1], idx[i1n])    # nearest source ray, in sorted order
    for k, rf in list(getattr(sw, "range_folded", {}).items()):                                   # range-fold flags follow the nearest ray
        rf = np.asarray(rf)
        if rf.ndim == 2 and rf.shape[0] == len(az):
            out_rf = np.zeros_like(rf); out_rf[order] = rf[order][near]
            sw.range_folded[k] = out_rf
    if regrid == "nearest":
        dist = np.abs(nom - pos[near])
        too_far = np.minimum(dist, 360.0 - dist) > 1.5 * np.median(np.diff(pos_s))   # a gap in the sweep stays a gap
        for k, a in list(sw.fields.items()):
            arr = np.ma.filled(np.ma.asarray(a, float), np.nan)[order]
            res = arr[near].copy()
            res[too_far] = np.nan
            back = np.empty_like(res); back[order] = res
            sw.fields[k] = np.ma.masked_invalid(back.astype(np.asarray(a).dtype if np.asarray(a).dtype.kind == "f" else "float32"))
        return sw
    for k, a in list(sw.fields.items()):
        arr = np.ma.filled(np.ma.asarray(a, float), np.nan)[order]
        v = arr[idx]
        i1 = np.clip(np.searchsorted(ext_pos, nom), 1, len(ext_pos) - 1)
        i0 = i1 - 1
        span = ext_pos[i1] - ext_pos[i0]
        t = np.where(span > 0, (nom - ext_pos[i0]) / np.where(span > 0, span, 1), 0.0)[:, None]
        res = (1 - t) * v[i0] + t * v[i1]
        res[(span > 3.0 * np.median(np.diff(pos_s)))] = np.nan
        out = np.full_like(arr, np.nan); out[:] = res
        back = np.empty_like(out); back[order] = out
        sw.fields[k] = np.ma.masked_invalid(back.astype(np.asarray(a).dtype if np.asarray(a).dtype.kind == "f" else "float32"))
    return sw


# Scan-to-scan azimuth wobble: a smooth, azimuth-dependent error that differs from one scan (frame) to the next
def _grid_az(sw, field):
    o = _ray_order(sw)
    az = np.asarray(sw.azimuth, float)[o]
    f = np.ma.filled(np.ma.asarray(sw.fields[field], float), np.nan)[o]
    return az, f


def _wrap_interp(az, f, x):
    """Linear interpolation of rays (sorted along one rotation) at azimuths x (deg), wrapping at 360; gaps -> NaN."""
    az = np.unwrap(np.radians(az))
    az = np.degrees(az)
    if az[-1] < az[0]:
        az = az[::-1]; f = f[::-1]
    n = len(az)
    ext = np.r_[az - 360.0, az, az + 360.0]
    xx = (np.asarray(x, float) - az[0]) % 360.0 + az[0]
    i = np.clip(np.searchsorted(ext, xx), 1, len(ext) - 1)
    span = ext[i] - ext[i - 1]
    t = ((xx - ext[i - 1]) / np.where(span > 0, span, 1)).astype(np.float32)[:, None]
    f = np.asarray(f)
    out = f[(i - 1) % n] * (1.0 - t)                 # rows are taken modulo n: no 3x copy of the whole sweep
    out += f[i % n] * t
    out[span > 3.0 * np.median(np.diff(az))] = np.nan
    return out


def sweep_seconds(sw):
    """Scan time of a sweep in seconds (datetime, numpy datetime or number), or None when it has none."""
    t = getattr(sw, "scan_time", None)
    if t is None:
        return None
    if hasattr(t, "timestamp"):
        try:
            return float(t.timestamp())
        except (OverflowError, OSError, ValueError):
            return None
    try:
        if isinstance(t, np.datetime64):
            return float(t.astype("datetime64[ms]").astype("int64")) / 1000.0
        return float(t)
    except (TypeError, ValueError):
        return None


def group_frames(sweeps, max_gap_s=45.0, elev_step=0.5):
    """Group sweeps into series of repeated scans: same elevation (rounded to elev_step degrees) and no time gap
    longer than max_gap_s.  Returns lists of indices into `sweeps` (two or more each), in time order."""
    keyed = {}
    for i, s in enumerate(sweeps):
        if getattr(s, "scan_type", "ppi") != "ppi":
            continue
        el = float(np.nanmedian(np.asarray(s.elevation, float)))
        keyed.setdefault(round(el / elev_step) * elev_step, []).append(i)
    groups = []
    for _, idx in sorted(keyed.items()):
        idx.sort(key=lambda i: (sweep_seconds(sweeps[i]) is None, sweep_seconds(sweeps[i]) or i))
        cur = [idx[0]]
        for i in idx[1:]:
            a, b = sweep_seconds(sweeps[cur[-1]]), sweep_seconds(sweeps[i])
            if a is not None and b is not None and b - a > max_gap_s:
                groups.append(cur); cur = [i]
            else:
                cur.append(i)
        groups.append(cur)
    return [g for g in groups if len(g) >= 2]


def estimate_frames(sweeps, field=None, window_deg=20.0, center_step=10.0, max_shift=1.5, step=0.05,
                    min_range_km=2.0, max_range_km=None, min_cells=1500, times=None, drift=None, skip=2,
                    az_res=0.1, gate_stride=1, progress=None, robust_scale=0.15, max_residual=0.4, max_error=2.0):
    """Per-azimuth azimuth error of each of several scans of the same elevation (frames), in degrees.

    Scans are compared in azimuth windows: the shift that makes scan l match scan k best is s = e_k - e_l (the
    true azimuth is the recorded one plus e), plus, when the scans are some time apart, the movement of the echoes
    themselves, mu * (t_l - t_k).  Pairs of scans up to `skip` steps apart are used.  All windows of one azimuth are
    solved together by least squares for the errors e_k and the echo drift mu (drift is fitted when there are at
    least 4 scans and `drift` is not False), with the errors forced to average zero, so the result is each scan's
    wobble relative to the average of the frames.  `times` (seconds, one per scan; default the sweeps' scan_time or
    the scan index) gives the spacing.  Weak windows are filled by interpolation around the circle.  Returns
    (offsets, centers, raw): offsets is a list of arrays with one value per ray of each sweep, raw the measured
    pair shifts (pairs x centers).  progress(done, total) is called after every azimuth window."""
    sweeps = [s for s in sweeps if getattr(s, "scan_type", "ppi") == "ppi"]
    if len(sweeps) < 2:
        raise ValueError("need at least two scans")
    field = field or default_field(sweeps)
    if field is None or any(field not in s.fields for s in sweeps):
        raise ValueError("no common reflectivity field found; give one (field=...)")
    n_s = len(sweeps)
    if times is None:
        times = [sweep_seconds(s) for s in sweeps]
        if any(t is None for t in times):
            times = list(range(n_s))
        if len(set(times)) < n_s:
            times = list(range(n_s))
    times = np.asarray(times, float)
    use_drift = (n_s >= 4) if drift is None else bool(drift) and n_s >= 4
    data = [_grid_az(s, field) for s in sweeps]
    nr = min(d[1].shape[1] for d in data)
    rng = np.asarray(sweeps[0].ranges, float)[:nr]
    sel = rng >= min_range_km * 1000.0
    if max_range_km:
        sel &= rng <= max_range_km * 1000.0
    sel = np.where(sel)[0][::max(1, int(gate_stride))]
    data = [(a, np.ascontiguousarray(f[:, :nr][:, sel], dtype=np.float32)) for a, f in data]    # only the gates used, once
    centers = np.arange(0.0, 360.0, center_step)
    shifts = np.round(np.arange(-max_shift, max_shift + step / 2, step), 6)
    n_c = len(centers)
    pairs = [(k, l) for k in range(n_s) for l in range(k + 1, min(n_s, k + 1 + max(1, int(skip))))]
    raw = np.full((len(pairs), n_c), np.nan)
    for ci, c in enumerate(centers):
        x = np.arange(c - window_deg / 2, c + window_deg / 2, az_res)
        nx = len(x)
        xs_all = (x[None, :] + shifts[:, None]).ravel()
        cache = {}
        def get(k, shifted):
            key = (k, shifted)
            if key not in cache:
                a, f = data[k]
                cache[key] = _wrap_interp(a, f, xs_all if shifted else x)
            return cache[key]
        for pi, (k, l) in enumerate(pairs):
            A = get(k, False)
            B = get(l, True).reshape(len(shifts), nx, -1)
            d = B - A[None]
            ok = np.isfinite(d)
            cnt = np.count_nonzero(ok.reshape(len(shifts), -1), axis=1)
            d[~ok] = 0.0
            ss = np.einsum("ijk,ijk->i", d, d, dtype=np.float64)
            cost = np.where(cnt >= min_cells, np.sqrt(ss / np.maximum(cnt, 1)), np.nan)
            if np.isfinite(cost).sum() > len(shifts) // 2:
                raw[pi, ci], _ = refine_minimum(shifts, cost)
        if progress:
            progress(ci + 1, n_c)
    err = np.full((n_s, n_c), np.nan)
    edge = max_shift - 1.5 * step                    # a minimum on the edge of the search range is not a real match
    for ci in range(n_c):
        rows, rhs = [], []
        for pi, (k, l) in enumerate(pairs):
            if np.isfinite(raw[pi, ci]) and abs(raw[pi, ci]) < edge:
                r = np.zeros(n_s + 1); r[k] = 1.0; r[l] = -1.0
                if use_drift:
                    r[n_s] = times[l] - times[k]
                rows.append(r); rhs.append(raw[pi, ci])
        if len(rows) < n_s - 1:
            continue
        r = np.zeros(n_s + 1); r[:n_s] = 1.0
        rows.append(r); rhs.append(0.0)
        M = np.array(rows); y = np.array(rhs)
        if not use_drift:
            M = M[:, :n_s]
        w = np.ones(len(y))
        for _ in range(8):                           # Huber reweighting: outlying pair shifts count less
            sw_ = np.sqrt(w)
            sol = np.linalg.lstsq(M * sw_[:, None], y * sw_, rcond=None)[0]
            res = y - M @ sol
            w = np.minimum(1.0, robust_scale / np.maximum(np.abs(res), 1e-9)); w[-1] = 1.0
        if np.sqrt(np.mean(res[:-1] ** 2)) > max_residual or np.max(np.abs(sol[:n_s])) > max_error:
            continue                                 # badly constrained window: filled in from its neighbors
        err[:, ci] = sol[:n_s]
    good = np.isfinite(err[0])
    if not good.any():
        raise ValueError("the scans do not overlap enough to compare")
    for k in range(n_s):
        err[k] = np.interp(centers, np.r_[centers[good] - 360, centers[good], centers[good] + 360],
                           np.r_[err[k, good], err[k, good], err[k, good]])
    offsets = []
    for s, e in zip(sweeps, err):
        az = np.asarray(s.azimuth, float)
        offsets.append(np.interp(az, np.r_[centers - 360, centers, centers + 360], np.r_[e, e, e]))
    return offsets, centers, raw
