# SPDX-License-Identifier: GPL-2.0-only
# GURT - Copyright (C) the GURT authors.
# This program is free software; you can redistribute it and/or modify it under
# the terms of the GNU General Public License version 2 as published by the
# Free Software Foundation. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License for details.
"""GURT-edit: Removing the motion of a moving platform (truck, ship, aircraft) from Doppler velocity.

The radar measures velocity relative to itself, so every stationary target (ground, buildings, trees) appears to move
toward it at the platform velocity's component along the beam. For a beam pointing at azimuth az (clockwise from
north, earth-relative) and elevation el, with platform velocity (ve, vn, vz) in m/s (east, north, up):

    V_platform_along_beam = (ve sin az + vn cos az) cos el + vz sin el

and the true radial velocity (positive away) is  V_true = V_measured + V_platform_along_beam, refolded into the
Nyquist interval. This assumes azimuth and elevation are already earth-relative ("ground oriented", as in DORADE
files written for a moving radar and in the usual mobile-radar processing).

Where the platform velocity comes from (per ray):
  file     the ASIB navigation block in the DORADE file (ew_velocity, ns_velocity, vert_velocity)
  constant a speed and a course (direction of travel, degrees clockwise from north)
  csv      a navigation CSV (time + ve/vn, or speed/course, or lat/lon), interpolated to each ray's time
  clutter  estimated from the near-range ground echo itself: the (ve, vn) that makes stationary clutter read zero
"""

import csv
import os

import numpy as np

SOURCES = ("file", "constant", "csv", "clutter")


def beam_component(az_deg, el_deg, ve, vn, vz=0.0):
    """The platform velocity (ve, vn, vz m/s) projected on each beam; arrays are per ray."""
    a = np.radians(np.asarray(az_deg, np.float64))
    e = np.radians(np.asarray(el_deg, np.float64))
    return (np.asarray(ve) * np.sin(a) + np.asarray(vn) * np.cos(a)) * np.cos(e) + np.asarray(vz) * np.sin(e)


def wrap(x, nyq):
    """Fold into [-nyq, nyq)."""
    n2 = 2.0 * float(nyq)
    return (x + nyq) % n2 - nyq


def correct_velocity(data, nyq, az_deg, el_deg, ve, vn, vz=0.0, scale=1.0, refold=True, region=None):
    """V' = V + scale * (platform velocity along each beam), refolded into +/- nyq. Returns (new masked, n, corr)
    where corr is the per-ray correction (m/s). data is rays x gates."""
    m = np.ma.getmaskarray(data)
    x = np.array(np.ma.getdata(data), dtype=np.float32, copy=True)
    x[m] = np.nan
    corr = float(scale) * beam_component(az_deg, el_deg, ve, vn, vz)
    if not np.any(np.abs(corr) > 1e-6):          # a stationary radar: nothing to remove, and no refolding either
        return np.ma.array(np.ma.getdata(data), mask=m, copy=True), 0, corr
    v = x + corr.astype(np.float32)[:, None]
    if refold and nyq and float(nyq) > 0:
        v = wrap(v, float(nyq)).astype(np.float32)
    sel = np.isfinite(x)
    if region is not None:
        sel = sel & region
    out = np.where(sel, v, x)
    return np.ma.masked_invalid(out), int(sel.sum()), corr


def constant_nav(nrays, speed, course_deg, vz=0.0):
    c = np.radians(float(course_deg))
    return (np.full(nrays, speed * np.sin(c)), np.full(nrays, speed * np.cos(c)), np.full(nrays, float(vz)))


_T = ("unixepochtime(s)", "unixepochtime", "epoch", "unix_time", "unix", "time_s", "time", "t")
_VE = ("ve", "ew_velocity", "east_velocity", "vel_east", "eastward_velocity", "ew", "u")
_VN = ("vn", "ns_velocity", "north_velocity", "vel_north", "northward_velocity", "ns", "v")
_VZ = ("vz", "vert_velocity", "vertical_velocity", "up_velocity", "w")
_SP = ("speed", "speed_ms", "speed(m/s)", "groundspeed", "ground_speed", "sog")
_CO = ("course", "heading", "track", "direction", "cog", "dir", "bearing")
_LA = ("lat", "latitude", "lat(deg)")
_LO = ("lon", "longitude", "lon(deg)", "lng")

_NAV_CACHE = {}


def _pick(cols, names):
    for n in names:
        if n in cols:
            return cols[n]
    return None


def read_nav_csv(path):
    """{"t", "ve", "vn", "vz"} (arrays sorted by time, Unix seconds) from a navigation CSV. Accepts east/north
    velocity columns, or speed + course, or latitude + longitude (velocity from position differences)."""
    if not os.path.isfile(path):
        raise ValueError(f"navigation file not found: {path!r}")
    key = (os.path.abspath(path), os.path.getmtime(path))
    if key in _NAV_CACHE:
        return _NAV_CACHE[key]
    with open(path, newline="") as fh:
        rd = csv.reader(fh)
        rows = [r for r in rd if r and any(c.strip() for c in r)]
    if len(rows) < 3:
        raise ValueError(f"navigation file {path!r} has fewer than 2 data rows")
    head = [h.strip().lower() for h in rows[0]]
    cols = {h: i for i, h in enumerate(head)}
    it = _pick(cols, _T)
    if it is None:
        raise ValueError(f"navigation file {path!r} needs a time column (one of: {', '.join(_T)}), in Unix seconds")

    def col(i):
        out = []
        for r in rows[1:]:
            try:
                out.append(float(r[i]))
            except (ValueError, IndexError):
                out.append(np.nan)
        return np.array(out, np.float64)

    t = col(it)
    ive, ivn, ivz = _pick(cols, _VE), _pick(cols, _VN), _pick(cols, _VZ)
    isp, ico = _pick(cols, _SP), _pick(cols, _CO)
    ila, ilo = _pick(cols, _LA), _pick(cols, _LO)
    vz = col(ivz) if ivz is not None else np.zeros_like(t)
    if ive is not None and ivn is not None:
        ve, vn = col(ive), col(ivn)
    elif isp is not None and ico is not None:
        sp, co = col(isp), np.radians(col(ico))
        ve, vn = sp * np.sin(co), sp * np.cos(co)
    elif ila is not None and ilo is not None:
        la, lo = col(ila), col(ilo)
        mlat = 111132.0
        mlon = 111320.0 * np.cos(np.radians(np.nanmean(la)))
        ok = np.isfinite(t) & np.isfinite(la) & np.isfinite(lo)
        order = np.argsort(t[ok])
        tt, xa, ya = t[ok][order], (lo[ok][order]) * mlon, (la[ok][order]) * mlat
        if len(tt) < 3:
            raise ValueError(f"navigation file {path!r} has too few valid positions")
        ve_ok = np.gradient(xa, tt)
        vn_ok = np.gradient(ya, tt)
        nav = {"t": tt, "ve": ve_ok, "vn": vn_ok, "vz": np.zeros_like(tt)}
        _NAV_CACHE.clear()
        _NAV_CACHE[key] = nav
        return nav
    else:
        raise ValueError(f"navigation file {path!r} needs velocity columns (ve/vn), speed + course, or lat + lon")
    ok = np.isfinite(t) & np.isfinite(ve) & np.isfinite(vn) & np.isfinite(vz)
    order = np.argsort(t[ok])
    nav = {"t": t[ok][order], "ve": ve[ok][order], "vn": vn[ok][order], "vz": vz[ok][order]}
    if len(nav["t"]) < 2:
        raise ValueError(f"navigation file {path!r} has fewer than 2 valid rows")
    _NAV_CACHE.clear()
    _NAV_CACHE[key] = nav
    return nav


def ray_epoch(sw):
    """Unix time of every ray of *sw* (None when the sweep has no scan time)."""
    from datetime import timezone
    st = getattr(sw, "scan_time", None)
    if st is None:
        return None
    if getattr(st, "tzinfo", None) is None:
        st = st.replace(tzinfo=timezone.utc)
    rt = getattr(sw, "ray_time", None)
    n = len(sw.azimuth)
    if rt is None or len(rt) != n:
        rt = np.zeros(n)          # no per-ray times: the whole sweep takes the start time
    return st.timestamp() + np.asarray(rt, np.float64)


def nav_at_rays(sw, nav, time_offset_s=0.0, tol_s=5.0):
    """(ve, vn, vz) per ray, interpolated from *nav* at each ray's time (+ time_offset_s)."""
    t = ray_epoch(sw)
    if t is None:
        raise ValueError("this sweep has no time, so a navigation file cannot be matched to its rays")
    t = t + float(time_offset_s)
    lo, hi = nav["t"][0], nav["t"][-1]
    if t.min() < lo - tol_s or t.max() > hi + tol_s:
        raise ValueError("the navigation file does not cover this sweep's time "
                         f"(sweep {t.min():.0f}-{t.max():.0f}, navigation {lo:.0f}-{hi:.0f} Unix s)")
    return tuple(np.interp(t, nav["t"], nav[k]) for k in ("ve", "vn", "vz"))


def _near_median(data, ranges, rmin_km, rmax_km, min_gates):
    r = np.asarray(ranges, np.float64) / 1000.0
    sel = (r >= rmin_km) & (r <= rmax_km)
    x = np.array(np.ma.filled(np.ma.asarray(data), np.nan), np.float64)[:, sel]
    n = np.isfinite(x).sum(axis=1)
    with np.errstate(all="ignore"):
        med = np.nanmedian(np.where(np.isfinite(x), x, np.nan), axis=1)
    med[n < min_gates] = np.nan
    return med, n


def estimate_platform_velocity(data, nyq, az_deg, el_deg, ranges, rmin_km=0.3, rmax_km=3.0, max_speed=40.0,
                               min_gates=3):
    """The (ve, vn) that makes the near-range echo read zero, assuming the nearest gates are stationary ground
    clutter. Fits the per-ray median velocity against the beam direction with a fold-aware (circular) cost, so
    aliased clutter still works. Returns a dict: ve, vn, speed, course_deg, quality (0-1, the share of near gates within about 1.5 m/s of zero),
    n_rays. a low quality (below about 0.3) means the near range is not mostly stationary echo."""
    az = np.asarray(az_deg, np.float64)
    el = np.asarray(el_deg, np.float64)
    med, n = _near_median(data, ranges, rmin_km, rmax_km, min_gates)
    ok = np.isfinite(med)
    if ok.sum() < 20:
        raise ValueError("not enough near-range gates to estimate the platform velocity from clutter "
                         f"(need 20 rays with {min_gates}+ gates within {rmin_km}-{rmax_km} km)")
    m, a, e = med[ok], np.radians(az[ok]), np.radians(el[ok])
    s, c, ce = np.sin(a) * np.cos(e), np.cos(a) * np.cos(e), np.cos(e)
    w = np.pi / float(nyq)

    def score(VE, VN):
        # concordance of (measured + projected) with zero, period 2*nyq; shapes (grid, rays) -> (grid,)
        r = m[None, :] + VE.reshape(-1, 1) * s[None, :] + VN.reshape(-1, 1) * c[None, :]
        return np.cos(w * r).mean(axis=1)

    g = np.arange(-max_speed, max_speed + 1e-9, 1.0)
    VE, VN = np.meshgrid(g, g, indexing="xy")
    sc = score(VE.ravel(), VN.ravel())
    k = int(np.argmax(sc))
    starts = [(float(VE.ravel()[k]), float(VN.ravel()[k]))]
    # a second starting point: robust least squares on the per-ray medians, valid when nothing is aliased
    Am = np.c_[-s, -c]
    wt = np.ones(len(m))
    for _ in range(25):
        cf, *_ = np.linalg.lstsq(Am * wt[:, None], m * wt, rcond=None)
        res = m - Am @ cf
        sg = 1.4826 * np.median(np.abs(res)) + 1e-6
        wt = np.sqrt(np.minimum(1.0, 1.5 * sg / np.maximum(np.abs(res), 1e-9)))
    if np.hypot(*cf) <= max_speed:
        starts.append((float(cf[0]), float(cf[1])))
    # refine on every near-range gate (a mode-seeking cost: gates that are not clutter barely pull on it)
    r_km = np.asarray(ranges, np.float64) / 1000.0
    cols = (r_km >= rmin_km) & (r_km <= rmax_km)
    X = np.array(np.ma.filled(np.ma.asarray(data), np.nan), np.float64)[np.where(ok)[0]][:, cols]
    rows = np.repeat(np.arange(X.shape[0]), X.shape[1]).reshape(X.shape)
    good = np.isfinite(X)
    gv, gs, gc = X[good], s[rows[good]], c[rows[good]]
    if len(gv) > 60000:
        keep = np.random.default_rng(0).choice(len(gv), 60000, replace=False)
        gv, gs, gc = gv[keep], gs[keep], gc[keep]
    n2 = 2.0 * float(nyq)
    cands = []
    for ve0, vn0 in starts:
        ve, vn, best = ve0, vn0, 0.0
        for step, sig in ((0.5, 3.0), (0.2, 2.0), (0.05, 1.5)):
            gg = np.arange(-6 * step, 6 * step + 1e-9, step)
            V1, V2 = np.meshgrid(ve + gg, vn + gg, indexing="xy")
            V1, V2 = V1.ravel(), V2.ravel()
            sc2 = np.empty(len(V1))
            for i, (a1, a2) in enumerate(zip(V1, V2)):
                r = (gv + a1 * gs + a2 * gc + float(nyq)) % n2 - float(nyq)
                sc2[i] = np.exp(-0.5 * (r / sig) ** 2).mean()
            k = int(np.argmax(sc2))
            ve, vn, best = float(V1[k]), float(V2[k]), float(sc2[k])
        cands.append((best, ve, vn))
    best, ve, vn = max(cands)
    speed = float(np.hypot(ve, vn))
    course = float(np.degrees(np.arctan2(ve, vn)) % 360.0)
    q = float(np.clip(best, 0.0, 1.0))      # share of near gates that sit within about 1.5 m/s of zero
    return {"ve": ve, "vn": vn, "speed": speed, "course_deg": course, "quality": q, "n_rays": int(ok.sum())}


def _zero_share(x, nyq, ranges, rmin_km, rmax_km, tol=1.5):
    r = np.asarray(ranges, np.float64) / 1000.0
    g = np.asarray(x, np.float64)[:, (r >= rmin_km) & (r <= rmax_km)]
    g = g[np.isfinite(g)]
    if g.size == 0:
        return float("nan")
    return float(np.mean(np.abs(wrap(g, nyq)) <= tol))


def motion_check(data, nyq, az_deg, el_deg, ranges, rmin_km=0.3, rmax_km=1.5, est=None):
    """Is the radar moving at all? Ground clutter reads 0 m/s whenever the radar is still, in every direction. So
    compare the share of near-range gates sitting within 1.5 m/s of zero as recorded with the share after removing
    the best-fit platform velocity, and look for the proof that the motion is real: a new sharp clutter spike at 0 m/s
    in the corrected data (see zero_spike). A fitted motion that does not pile clearly more gates onto zero (gain below
    0.06, less than 1.5x) or does not create that spike is not accepted. Returns a dict: moving (bool), zero_share,
    fitted_share, gain, speed, text. Calibrated on twelve sweeps (a stationary DOW3 sweep: gain 0.03; moving DOW7high
    and DOW3 sweeps: gain 0.09-0.26); on echo that is mostly weather, or with few near-range gates, it is a judgment."""
    x = np.array(np.ma.filled(np.ma.asarray(data), np.nan), np.float64)
    if est is None:
        est = estimate_platform_velocity(data, nyq, az_deg, el_deg, ranges, rmin_km, rmax_km)
    p0 = _zero_share(x, nyq, ranges, rmin_km, rmax_km)
    xc = wrap(x + beam_component(az_deg, el_deg, est["ve"], est["vn"])[:, None], nyq)
    p1 = _zero_share(xc, nyq, ranges, rmin_km, rmax_km)
    gain = p1 - p0
    # the proof of real motion: after removing it, stationary clutter piles up in a new sharp spike at 0 m/s.
    # (A false fit to weather echo moves the near-range values around without making a spike.)
    sp0 = zero_spike(x, nyq, ranges, rmin_km, rmax_km)
    sp1 = zero_spike(xc, nyq, ranges, rmin_km, rmax_km)
    new_spike = bool(sp1["excess"] - sp0["excess"] >= 300.0 and sp1["ratio"] >= 1.5 and sp1["ratio"] >= 1.2 * sp0["ratio"])
    moving = bool(est["speed"] >= 1.5 and gain >= 0.06 and p1 >= 1.5 * max(p0, 1e-9) and new_spike)
    txt = (f"near-range echo within 1.5 m/s of zero: {100 * p0:.0f}% as recorded, {100 * p1:.0f}% after a fitted "
           f"{est['speed']:.1f} m/s motion; zero-spike {sp0['ratio']:.1f}x before, {sp1['ratio']:.1f}x after; ")
    txt += ("the radar is moving" if moving else
            "the fitted motion barely helps, so the radar looks STATIONARY (clutter already sits near 0 m/s); no correction made")
    return {"moving": moving, "zero_share": p0, "fitted_share": p1, "gain": gain, "speed": est["speed"], "text": txt,
            "spike_before": sp0["ratio"], "spike_after": sp1["ratio"], "new_spike": new_spike}


def zero_spike(data, nyq, ranges, rmin_km=0.3, rmax_km=1.5):
    """Evidence that the near-range echo contains stationary clutter at 0 m/s: the count of gates within 0.5 m/s of
    zero against the average count in the 1 m/s bins 2.5-8.5 m/s either side. Returns {ratio, excess, n}. A still
    radar over real ground clutter gives a sharp spike (ratio of ten or more); a moving radar smears clutter out
    and pure noise is flat (ratio near 1)."""
    r = np.asarray(ranges, np.float64) / 1000.0
    g = np.asarray(np.ma.filled(np.ma.asarray(data), np.nan), np.float64)[:, (r >= rmin_km) & (r <= rmax_km)]
    g = wrap(g[np.isfinite(g)], nyq)
    hi = min(8.5, 0.8 * float(nyq))
    if g.size == 0 or hi <= 3.5:
        return {"ratio": 0.0, "excess": 0.0, "n": int(g.size)}
    a = np.abs(g)
    c0 = float(np.sum(a <= 0.5))
    nb = float(np.sum((a >= 2.5) & (a < hi))) / (2.0 * (hi - 2.5))      # per 1 m/s bin
    return {"ratio": c0 / max(nb, 1.0), "excess": c0 - nb, "n": int(g.size)}


SPIKE_RATIO, SPIKE_EXCESS = 8.0, 500.0


def classify_sweep(data, nyq, az_deg, el_deg, ranges, rmin_km=0.3, rmax_km=1.5):
    """What can this sweep's own echo prove about the platform motion?
      moving      a fitted motion clearly piles near-range gates onto zero          -> its own (ve, vn)
      stationary  a sharp spike of near-range echo at 0 m/s and no motion helps     -> (0, 0)
      unverified  neither (noise only, weather only, too little ground echo)        -> may borrow from a neighbor
    Returns {status, ve, vn, speed, quality, spike_ratio, spike_excess, text}."""
    try:
        est = estimate_with_spread(data, nyq, az_deg, el_deg, ranges, rmin_km, rmax_km)
    except ValueError as e:
        return {"status": "unverified", "ve": 0.0, "vn": 0.0, "speed": 0.0, "quality": 0.0, "spike_ratio": 0.0,
                "spike_excess": 0.0, "text": f"too little near-range echo to judge ({e})"}
    mc = motion_check(data, nyq, az_deg, el_deg, ranges, rmin_km, rmax_km, est=est)
    sp = zero_spike(data, nyq, ranges, rmin_km, rmax_km)
    strong = sp["ratio"] >= SPIKE_RATIO and sp["excess"] >= SPIKE_EXCESS
    base = {"speed": est["speed"], "quality": est["quality"], "spike_ratio": sp["ratio"], "spike_excess": sp["excess"]}
    if strong and not mc["moving"]:
        return dict(base, status="stationary", ve=0.0, vn=0.0,
                    text=f"clutter spike at 0 m/s ({sp['ratio']:.0f}x its surroundings): the radar is stationary")
    if mc["moving"] and not strong:
        return dict(base, status="moving", ve=est["ve"], vn=est["vn"],
                    text=f"{est['speed']:.1f} m/s toward {est['course_deg']:.0f} deg from near-range clutter "
                         f"(agreement {est['quality']:.2f})")
    why = ("too few near-range gates" if sp["n"] < 2000 else
           "an ambiguous clutter signature" if (strong and mc["moving"]) else "no clear clutter signature")
    return dict(base, status="unverified", ve=est["ve"], vn=est["vn"], text=f"{why} (zero-spike {sp['ratio']:.1f}x)")


def _mid_time(sw):
    t = ray_epoch(sw)
    return None if t is None else float(np.mean(t))


def volume_plan(sweeps, field, nyq_of, rmax_km=1.5, borrow=True, max_gap_s=30.0, max_disagree=5.0):
    """Decide the platform velocity of every sweep, borrowing where a sweep has no verifiable clutter of its own.
    A sweep that cannot prove its own motion takes the velocity of the nearest verified sweeps within *max_gap_s*
    seconds: linearly interpolated, ray by ray, when a verified sweep lies on each side (and they agree within
    *max_disagree* m/s), otherwise the one verified neighbor's velocity. With no verified neighbor in reach it is
    left alone. Returns a list (one per sweep, in order) of dicts: status (moving / stationary / borrowed /
    unverified), ve and vn (per-ray arrays), note."""
    info = []
    for sw in sweeps:
        data = sw.fields.get(field)
        if data is None:
            info.append(None)
            continue
        c = classify_sweep(data, nyq_of(sw), sw.azimuth, sw.elevation, sw.ranges, rmax_km=min(rmax_km, 1.5))
        c["t"] = _mid_time(sw)
        info.append(c)
    out = []
    for i, sw in enumerate(sweeps):
        c = info[i]
        n = len(sw.azimuth)
        if c is None:
            out.append(None)
            continue
        if c["status"] in ("moving", "stationary"):
            out.append({"status": c["status"], "ve": np.full(n, c["ve"]), "vn": np.full(n, c["vn"]), "note": c["text"]})
            continue
        res = {"status": "unverified", "ve": np.zeros(n), "vn": np.zeros(n),
               "note": "no verifiable clutter in this sweep: " + c["text"] + "; nothing removed"}
        if borrow and c["t"] is not None:
            donors = [(d["t"] - c["t"], j) for j, d in enumerate(info)
                      if d is not None and j != i and d["status"] in ("moving", "stationary") and d["t"] is not None
                      and abs(d["t"] - c["t"]) <= max_gap_s]
            before = max([d for d in donors if d[0] <= 0], default=None)
            after = min([d for d in donors if d[0] > 0], default=None)

            def label(j):
                dj = info[j]
                tt = ray_epoch(sweeps[j]).mean()
                from datetime import datetime, timezone
                return datetime.fromtimestamp(tt, timezone.utc).strftime("%H:%M:%S") + f" ({dj['status']})"
            if before and after:
                b, a = info[before[1]], info[after[1]]
                if np.hypot(a["ve"] - b["ve"], a["vn"] - b["vn"]) > max_disagree:
                    res["note"] = (f"no verifiable clutter here, and the neighboring sweeps {label(before[1])} and "
                                   f"{label(after[1])} disagree by more than {max_disagree:g} m/s; nothing removed")
                else:
                    tr = ray_epoch(sw)
                    w = np.clip((tr - b["t"]) / max(a["t"] - b["t"], 1e-6), 0.0, 1.0)
                    res = {"status": "borrowed", "ve": b["ve"] + (a["ve"] - b["ve"]) * w, "vn": b["vn"] + (a["vn"] - b["vn"]) * w,
                           "note": f"no verifiable clutter here; velocity interpolated between {label(before[1])} and {label(after[1])}"}
            elif before or after:
                dd = before or after
                d = info[dd[1]]
                res = {"status": "borrowed", "ve": np.full(n, d["ve"]), "vn": np.full(n, d["vn"]),
                       "note": f"no verifiable clutter here; velocity borrowed from the sweep at {label(dd[1])}, "
                               f"{abs(dd[0]):.0f} s {'before' if dd[0] <= 0 else 'after'}"}
            else:
                res["note"] += f" (no verified sweep within {max_gap_s:g} s to borrow from)"
        out.append(res)
    return out


def cached_plan(vol, field, nyq_of, rmax_km=1.5, borrow=True, max_gap_s=30.0):
    """volume_plan, remembered on the volume so that running the op sweep by sweep decides everything once."""
    key = (field, float(rmax_km), bool(borrow), float(max_gap_s), tuple(id(sw.fields.get(field)) for sw in vol.sweeps))
    cache = getattr(vol, "_pm_plans", None)
    if cache is None:
        cache = {}
        try:
            vol._pm_plans = cache
        except AttributeError:
            pass
    if key not in cache:
        cache.clear()
        cache[key] = volume_plan(vol.sweeps, field, nyq_of, rmax_km, borrow, max_gap_s)
    return cache[key]


def estimate_with_spread(data, nyq, az_deg, el_deg, ranges, rmin_km=0.3, rmax_km=3.0, max_speed=40.0):
    """estimate_platform_velocity at rmax, and the speed range found with the near range halved and doubled.
    A wide spread (several m/s) means the nearest gates are not mostly stationary: weather echo, not clutter, is
    pulling the estimate, and the result should be treated as rough."""
    est = estimate_platform_velocity(data, nyq, az_deg, el_deg, ranges, rmin_km, rmax_km, max_speed)
    sp = []
    for f in (0.5, 2.0):
        try:
            sp.append(estimate_platform_velocity(data, nyq, az_deg, el_deg, ranges, rmin_km, max(rmax_km * f, rmin_km + 0.3),
                                                 max_speed)["speed"])
        except ValueError:
            pass
    lo, hi = min(sp + [est["speed"]]), max(sp + [est["speed"]])
    est["speed_spread"] = float(hi - lo)
    return est


def clutter_check(data_corrected, nyq, az_deg, el_deg, ranges, rmin_km=0.3, rmax_km=3.0, min_gates=3):
    """How well do the near-range gates sit at zero after the correction? Returns a dict:
    median (m/s), p_within_2 (fraction of per-ray medians within 2 m/s of zero), residual_ve / residual_vn (the
    platform-velocity error left over, m/s: add it to the navigation to cancel it), n_rays."""
    med, n = _near_median(data_corrected, ranges, rmin_km, rmax_km, min_gates)
    ok = np.isfinite(med)
    if ok.sum() < 20:
        return {"n_rays": int(ok.sum()), "median": float("nan"), "p_within_2": float("nan"),
                "residual_ve": float("nan"), "residual_vn": float("nan")}
    est = estimate_platform_velocity(data_corrected, nyq, az_deg, el_deg, ranges, rmin_km, rmax_km,
                                     max_speed=10.0, min_gates=min_gates)
    return {"n_rays": int(ok.sum()), "median": float(np.median(med[ok])),
            "p_within_2": float(np.mean(np.abs(med[ok]) <= 2.0)),
            "residual_ve": est["ve"], "residual_vn": est["vn"]}


def platform_velocity(sw, data=None, nyq=None, source="file", speed=0.0, course_deg=0.0, nav=None,
                      time_offset_s=0.0, rmax_km=3.0, check_motion=True, plan=None):
    """Per-ray (ve, vn, vz) arrays and a short description for *sw*, from the chosen *source*."""
    n = len(sw.azimuth)
    if source == "file":
        pl = getattr(sw, "platform", None)
        if not pl:
            raise ValueError("this sweep has no navigation of its own (no ASIB block with velocities). Use "
                             "source 'constant' (speed + course), 'csv' (a navigation file) or 'clutter'")
        return pl["ew"], pl["ns"], pl["vert"], "velocity from the file's navigation block"
    if source == "constant":
        ve, vn, vz = constant_nav(n, float(speed), float(course_deg))
        return ve, vn, vz, f"constant {float(speed):.1f} m/s toward {float(course_deg):.0f} deg"
    if source == "csv":
        if not nav:
            raise ValueError("source 'csv' needs 'nav' (the navigation file path)")
        ve, vn, vz = nav_at_rays(sw, read_nav_csv(nav), time_offset_s)
        return ve, vn, vz, f"navigation file {os.path.basename(nav)}"
    if source == "clutter" and plan is not None:
        ve, vn = plan["ve"], plan["vn"]
        return ve, vn, np.zeros(n), plan["note"]
    if source == "clutter":
        if data is None or not nyq:
            raise ValueError("source 'clutter' needs the velocity field and a Nyquist velocity")
        est = estimate_with_spread(data, nyq, sw.azimuth, sw.elevation, sw.ranges, rmax_km=rmax_km)
        if check_motion:
            mc = motion_check(data, nyq, sw.azimuth, sw.elevation, sw.ranges, rmax_km=min(rmax_km, 1.5), est=est)
            if not mc["moving"]:
                ve, vn, vz = constant_nav(n, 0.0, 0.0)
                return ve, vn, vz, "stationary radar detected, nothing removed: " + mc["text"]
        ve, vn, vz = constant_nav(n, est["speed"], est["course_deg"])
        warn = (f"; WARNING the speed changes by {est['speed_spread']:.0f} m/s with the near-range limit, so weather echo is "
                "mixed in: treat as rough and prefer a navigation file") if est["speed_spread"] > 4.0 else ""
        return ve, vn, vz, (f"estimated from near-range clutter: {est['speed']:.1f} m/s toward "
                            f"{est['course_deg']:.0f} deg (agreement {est['quality']:.2f}){warn}")
    raise ValueError(f"unknown source {source!r}; use one of {', '.join(SOURCES)}")
