# SPDX-License-Identifier: GPL-2.0-only
# GURT - Copyright (C) the GURT authors.
# This program is free software; you can redistribute it and/or modify it under
# the terms of the GNU General Public License version 2 as published by the
# Free Software Foundation. It is distributed WITHOUT ANY WARRANTY; see the
# file LICENSE for details.
"""GURT-view: Derived plots for a tracked vortex, built from the detections and, for some, from the radar data again.

From the detection table alone (no files are read):
  lean            horizontal offset of the vortex from its lowest tilt against height (fig_lean)
  series          a quantity against time, one line per height band (fig_series)
  track           the path colored by a quantity, with translation speed and direction (fig_track)
  column          column-mean / maximum dV and vorticity per volume and the depth of strong vorticity (fig_column)
  size            couplet diameter and RMW as time-height plots (time_height.fig_time_height, which = ("diam", "rmw"))

From the radar data (compute_derived reads each file once and annotates the detections):
  profile         azimuthally averaged tangential and radial wind about the center, per tilt (fig_vt_profiles)
  xsection        a vertical slice through the vortex along the beam, per volume (fig_xsection)
  echo / dual-pol reflectivity hole depth and radius, and reflectivity, ZDR and rhohv at the center (fig_echo)
  methods         vorticity from 2 dV / d, from 2 Vt / RMW of the profile, and circulation (fig_methods)

Wind profile: for each ring of radius r about the center the Doppler velocity of the gates in the ring is fitted with
    Vr / cos(el) = Vt (t.b) + Vrad (r.b) + C
where b is the horizontal beam direction, t the counter-clockwise tangential and r the outward unit vector, and C a
constant that absorbs the uniform wind and the vortex translation along the beam (a wavenumber-0 fit in the spirit of
GBVTD, without its corrections). A ring is used when it has at least 8 gates covering at least 120 degrees. Cyclonic
vortices come out with positive Vt; an anticyclonic one is flipped so Vt is positive there too.
"""
import math
import types

import numpy as np

import time_height as th
from time_height import _FONT, _new_fig, _rc, _style_axes

# field names to look for, first match wins
Z_NAMES = ("DZ", "DBZ", "DBZH", "REF", "ZH", "DBZ_TOT", "DCZ", "CZ")
ZDR_NAMES = ("ZDR", "DR", "ZDRC", "ZDR_C")
RHO_NAMES = ("RHOHV", "RHO", "RH", "RHOHV_C", "PHV", "RHOHVC")

_EARTH43 = 4.0 / 3.0 * 6371000.0


def beam_height_m(rng_m, el_deg):
    """4/3-earth beam height above the radar (m)."""
    r = np.asarray(rng_m, dtype=np.float64)
    e = np.radians(np.asarray(el_deg, dtype=np.float64))
    return np.sqrt(r ** 2 + _EARTH43 ** 2 + 2.0 * _EARTH43 * r * np.sin(e)) - _EARTH43


_trapz = getattr(np, "trapezoid", None) or np.trapz

DEFAULTS = {"bands": "0,200,500,1000", "profile_rmax_m": "", "xs_field": "", "xs_panels": 6, "xs_halfwin_km": 1.5,
            "column_top_m": 1000.0, "track_color": "dv", "min_ring_gates": 8, "min_cover_deg": 120.0}


def _first_field(sweep, names):
    have = {str(k).upper(): k for k in sweep.fields}
    for n in names:
        if n in have:
            return have[n]
    return None


def center_km(d):
    """Radar-relative (x, y) in km of the vortex center: the couplet midpoint when the detection has one."""
    x = d.get("fit_x_km", d.get("x_km"))
    y = d.get("fit_y_km", d.get("y_km"))
    return float(x), float(y)


def _band_edges(text):
    try:
        e = sorted({float(x) for x in str(text).replace(";", ",").split(",") if x.strip()})
    except ValueError:
        e = []
    if len(e) < 2:
        e = [0.0, 200.0, 500.0, 1000.0]
    return e


def band_labels(edges):
    lab = [f"{edges[i]:g}–{edges[i + 1]:g} m" for i in range(len(edges) - 1)]
    lab.append(f">{edges[-1]:g} m")
    return lab


def _volume_groups(tab):
    """Row indices of each volume (file), volumes in time order."""
    g = {}
    for i, f in enumerate(tab["file"]):
        g.setdefault(f, []).append(i)
    return sorted(g.values(), key=lambda ix: float(np.min(tab["t"][ix])))


def lean_table(tab):
    """For every volume with at least two tilts: offsets (m east, m north) of each tilt's center from the lowest tilt's.
    Returns arrays t, z, dx, dy, vol (volume number), plus the mean lean per volume (m east and north per 100 m of height)."""
    t, z, dx, dy, vol = [], [], [], [], []
    lean = []
    for k, ix in enumerate(_volume_groups(tab)):
        ix = [i for i in ix if np.isfinite(tab["cx"][i]) and np.isfinite(tab["cy"][i])]
        if len(ix) < 2:
            continue
        j0 = min(ix, key=lambda i: tab["z"][i])
        for i in ix:
            t.append(tab["tmin"][i]); z.append(tab["z"][i])
            dx.append(1000.0 * (tab["cx"][i] - tab["cx"][j0])); dy.append(1000.0 * (tab["cy"][i] - tab["cy"][j0]))
            vol.append(k)
        zz = np.array([tab["z"][i] for i in ix]) - tab["z"][j0]
        if np.ptp(zz) > 50.0:
            ex = np.array([1000.0 * (tab["cx"][i] - tab["cx"][j0]) for i in ix])
            ny = np.array([1000.0 * (tab["cy"][i] - tab["cy"][j0]) for i in ix])
            lean.append((float(np.mean(tab["tmin"][ix])), 100.0 * float(np.polyfit(zz, ex, 1)[0]),
                         100.0 * float(np.polyfit(zz, ny, 1)[0])))
    return {"t": np.array(t), "z": np.array(z), "dx": np.array(dx), "dy": np.array(dy), "vol": np.array(vol, int),
            "lean": np.array(lean).reshape(-1, 3)}


def fig_lean(tab, size_px=(1100, 760), opts=None):
    """Lean with height: east and north offset of the center from the lowest tilt against height, one line per volume
    (colored by time), and the offsets seen from above."""
    import matplotlib
    lt = lean_table(tab)
    fig = _new_fig(size_px)
    with _rc():
        gs = fig.add_gridspec(2, 2, width_ratios=[1, 1], height_ratios=[1, 1], left=0.08, right=0.9, top=0.93, bottom=0.09,
                              wspace=0.28, hspace=0.32)
        ax_e, ax_n, ax_p = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[:, 1])
        if not len(lt["t"]):
            for ax in (ax_e, ax_n, ax_p):
                ax.text(0.5, 0.5, "needs volumes with at least two tilts", transform=ax.transAxes, ha="center", color="#777777")
            return fig
        norm = matplotlib.colors.Normalize(float(lt["t"].min()), float(lt["t"].max()) + 1e-9)
        cmap = matplotlib.colormaps["viridis"]
        for k in sorted(set(lt["vol"].tolist())):
            s = lt["vol"] == k
            o = np.argsort(lt["z"][s])
            c = cmap(norm(float(np.mean(lt["t"][s]))))
            ax_e.plot(lt["dx"][s][o], lt["z"][s][o], "-o", ms=3, lw=1.0, color=c)
            ax_n.plot(lt["dy"][s][o], lt["z"][s][o], "-o", ms=3, lw=1.0, color=c)
            ax_p.plot(lt["dx"][s][o], lt["dy"][s][o], "-", lw=0.8, color=c)
            sc = ax_p.scatter(lt["dx"][s][o], lt["dy"][s][o], c=lt["z"][s][o], cmap="magma_r", vmin=0, vmax=float(lt["z"].max()), s=14, zorder=3)
        for ax in (ax_e, ax_n):
            ax.axvline(0, color="#888888", lw=0.6)
            ax.set_ylim(bottom=0)
        ax_p.plot([0], [0], "k+", ms=10)
        ax_p.set_aspect("equal", adjustable="datalim")
        _style_axes(ax_e, "East offset from lowest tilt (m)", "Height AGL (m)")
        _style_axes(ax_n, "North offset from lowest tilt (m)", "Height AGL (m)")
        _style_axes(ax_p, "East offset (m)", "North offset (m)")
        ax_e.set_title("Lean with height", fontsize=11, **_FONT)
        ax_p.set_title("Seen from above (color = height)", fontsize=11, **_FONT)
        cb = fig.colorbar(sc, ax=ax_p, fraction=0.045, pad=0.02)
        cb.set_label("Height AGL (m)", fontsize=9)
        sm = matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap)
        cb2 = fig.colorbar(sm, ax=[ax_e, ax_n], fraction=0.03, pad=0.02, location="left") if False else None
        fig.text(0.02, 0.5, "line color: time (early = purple, late = yellow)", rotation=90, va="center", fontsize=8, color="#555555")
    return fig


def series_values(tab, q, edges):
    """Per volume and height band the mean of quantity q: returns {band label: (t_minutes, values)}."""
    lab = band_labels(edges)
    hi = list(edges[1:]) + [np.inf]
    out = {l: ([], []) for l in lab}
    for ix in _volume_groups(tab):
        for l, lo_, hi_ in zip(lab, edges, hi):
            sel = [i for i in ix if lo_ <= tab["z"][i] < hi_ and np.isfinite(tab[q][i])]
            if sel:
                out[l][0].append(float(np.mean(tab["tmin"][sel])))
                out[l][1].append(float(np.mean(tab[q][sel])))
    return out


def fig_series(tab, size_px=(1000, 820), opts=None, which=("dv", "avv", "vgmax")):
    """Quantities against time with one line per height band (mean of the tilts of a volume inside the band)."""
    o = dict(DEFAULTS); o.update(opts or {})
    edges = _band_edges(o["bands"])
    which = [q for q in which if np.isfinite(tab[q]).any()] or ["dv"]
    fig = _new_fig(size_px)
    cmap = ["#1f1f9e", "#2ca02c", "#ff7f0e", "#d62728", "#9467bd"]
    with _rc():
        axes = np.atleast_1d(fig.subplots(len(which), 1, sharex=True))
        for ax, q in zip(axes, which):
            ser = series_values(tab, q, edges)
            for j, (l, (tt, vv)) in enumerate(ser.items()):
                if tt:
                    ax.plot(tt, vv, "-o", ms=4, lw=1.3, color=cmap[j % len(cmap)], label=l)
            ax.set_title(th.QUANT[q][0], fontsize=10.5, **_FONT)
            ax.grid(color="#cccccc", lw=0.6)
            _style_axes(ax, "", th.QUANT[q][1])
            ax.legend(loc="best", ncol=3, frameon=False, prop={"family": _FONT["family"], "size": 8.5})
        _style_axes(axes[-1], f"Time after {tab['ref_label']} UTC (min)", th.QUANT[which[-1]][1])
        fig.subplots_adjust(left=0.1, right=0.97, top=0.95 if len(which) > 1 else 0.92, bottom=0.09, hspace=0.3)
    return fig


def track_table(tab):
    """One point per volume (its lowest tilt): time, position (km, radar relative), dV, Vgmax, and the translation speed
    and direction from the neighboring volumes' positions (centered differences; one-sided at the ends)."""
    pts = []
    for ix in _volume_groups(tab):
        ix = [i for i in ix if np.isfinite(tab["cx"][i]) and np.isfinite(tab["cy"][i])]
        if not ix:
            continue
        i = min(ix, key=lambda k: tab["z"][k])
        pts.append((float(tab["t"][i]), float(tab["tmin"][i]), float(tab["cx"][i]), float(tab["cy"][i]), float(tab["dv"][i]),
                    float(tab["vgmax"][i]), float(tab["avv"][i]), float(tab["z"][i])))
    a = np.array(pts, float).reshape(-1, 8)
    n = len(a)
    spd = np.full(n, np.nan); dire = np.full(n, np.nan)
    for k in range(n):
        lo, hi = max(k - 1, 0), min(k + 1, n - 1)
        dt = a[hi, 0] - a[lo, 0]
        if hi > lo and dt > 0:
            vx, vy = 1000.0 * (a[hi, 2] - a[lo, 2]) / dt, 1000.0 * (a[hi, 3] - a[lo, 3]) / dt
            spd[k] = math.hypot(vx, vy)
            dire[k] = math.degrees(math.atan2(vx, vy)) % 360.0          # direction the vortex moves toward
    return {"t": a[:, 0], "tmin": a[:, 1], "x": a[:, 2], "y": a[:, 3], "dv": a[:, 4], "vgmax": a[:, 5], "avv": a[:, 6],
            "z": a[:, 7], "speed": spd, "dir": dire}


def fig_track(tab, size_px=(1150, 700), opts=None):
    """Map of the lowest-tilt track colored by dV (or Vgmax / vorticity; opts['track_color']), with translation speed and
    direction against time."""
    o = dict(DEFAULTS); o.update(opts or {})
    tt = track_table(tab)
    q = o.get("track_color", "dv")
    if q not in ("dv", "vgmax", "avv") or not np.isfinite(tt[q]).any():
        q = "dv"
    fig = _new_fig(size_px)
    with _rc():
        gs = fig.add_gridspec(2, 2, width_ratios=[1.35, 1], left=0.07, right=0.97, top=0.93, bottom=0.09, wspace=0.28, hspace=0.35)
        ax_m, ax_s, ax_d = fig.add_subplot(gs[:, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])
        if len(tt["t"]) == 0:
            ax_m.text(0.5, 0.5, "no positions", transform=ax_m.transAxes, ha="center")
            return fig
        ax_m.plot(tt["x"], tt["y"], "-", color="#999999", lw=1.0, zorder=1)
        sc = ax_m.scatter(tt["x"], tt["y"], c=tt[q], cmap="turbo", s=60, zorder=3, edgecolor="black", linewidth=0.5)
        for k in range(len(tt["t"])):
            ax_m.annotate(f"{tt['tmin'][k]:.1f}", (tt["x"][k], tt["y"][k]), textcoords="offset points", xytext=(5, 6), fontsize=7)
        ax_m.plot([0], [0], marker="*", color="black", ms=12, ls="none", zorder=4)
        ax_m.annotate("radar", (0, 0), textcoords="offset points", xytext=(6, -12), fontsize=8)
        ax_m.set_aspect("equal", adjustable="datalim")
        _style_axes(ax_m, "East of radar (km)", "North of radar (km)")
        ax_m.set_title(f"Track of the lowest tilt (labels: minutes after {tab['ref_label']} UTC)", fontsize=10.5, **_FONT)
        cb = fig.colorbar(sc, ax=ax_m, fraction=0.04, pad=0.02)
        cb.set_label(th.QUANT[q][1], fontsize=9)
        ax_s.plot(tt["tmin"], tt["speed"], "-o", ms=4, color="#1f1f9e")
        ax_s.set_ylim(bottom=0)
        _style_axes(ax_s, "", "Translation speed (m/s)")
        ax_d.plot(tt["tmin"], tt["dir"], "-o", ms=4, color="#d62728")
        ax_d.set_ylim(0, 360); ax_d.set_yticks([0, 90, 180, 270, 360])
        _style_axes(ax_d, f"Time after {tab['ref_label']} UTC (min)", "Moving toward (deg from N)")
        for ax in (ax_s, ax_d):
            ax.grid(color="#cccccc", lw=0.6)
    return fig


def column_summary(tab, top_m=1000.0):
    """Per volume: column mean (trapezoid in height from the lowest tilt up to top_m, using only tilts below it) and maximum
    of dV and vorticity, the height of the dV maximum, and the depth over which vorticity stays at or above half of its
    maximum starting from the lowest tilt. Volumes with fewer than two tilts below top_m give NaN means."""
    rows = []
    for ix in _volume_groups(tab):
        ix = sorted(ix, key=lambda i: tab["z"][i])
        sel = [i for i in ix if tab["z"][i] <= top_m]
        z = np.array([tab["z"][i] for i in sel])
        def cmean(q):
            v = np.array([tab[q][i] for i in sel])
            ok = np.isfinite(v)
            if ok.sum() < 2 or np.ptp(z[ok]) < 1.0:
                return float("nan")
            zz, vv = z[ok], v[ok]
            return float(_trapz(vv, zz) / (zz[-1] - zz[0]))
        avv = np.array([tab["avv"][i] for i in ix]); zs = np.array([tab["z"][i] for i in ix])
        half = 0.5 * float(np.max(avv))
        depth = 0.0
        for a, zz_ in zip(avv, zs):
            if a >= half:
                depth = float(zz_)
            else:
                break
        i_max = ix[int(np.argmax([tab["dv"][i] for i in ix]))]
        rows.append({"tmin": float(np.mean(tab["tmin"][ix])), "dv_mean": cmean("dv"), "avv_mean": cmean("avv"),
                     "dv_max": float(np.max([tab["dv"][i] for i in ix])), "avv_max": float(np.max(avv)),
                     "z_dvmax": float(tab["z"][i_max]), "depth": depth, "n": len(ix)})
    return rows


def fig_column(tab, size_px=(1000, 820), opts=None):
    o = dict(DEFAULTS); o.update(opts or {})
    top = float(o.get("column_top_m", 1000.0) or 1000.0)
    rows = column_summary(tab, top)
    fig = _new_fig(size_px)
    with _rc():
        axes = fig.subplots(3, 1, sharex=True)
        t = [r["tmin"] for r in rows]
        axes[0].plot(t, [r["dv_mean"] for r in rows], "-o", ms=4, color="#1f1f9e", label=f"column mean, 0–{top:g} m")
        axes[0].plot(t, [r["dv_max"] for r in rows], "-s", ms=4, color="#d62728", label="maximum")
        _style_axes(axes[0], "", "$\\Delta$V (m/s)")
        axes[1].plot(t, [r["avv_mean"] for r in rows], "-o", ms=4, color="#1f1f9e", label=f"column mean, 0–{top:g} m")
        axes[1].plot(t, [r["avv_max"] for r in rows], "-s", ms=4, color="#d62728", label="maximum")
        _style_axes(axes[1], "", "Vorticity (s$^{-1}$)")
        axes[2].plot(t, [r["depth"] for r in rows], "-o", ms=4, color="#2ca02c", label="depth of vorticity ≥ half its maximum")
        axes[2].plot(t, [r["z_dvmax"] for r in rows], "-^", ms=4, color="#ff7f0e", label="height of the $\\Delta$V maximum")
        _style_axes(axes[2], f"Time after {tab['ref_label']} UTC (min)", "Height AGL (m)")
        for ax in axes:
            ax.grid(color="#cccccc", lw=0.6)
            ax.legend(loc="best", frameon=False, prop={"family": _FONT["family"], "size": 8.5})
        axes[0].set_title("Column summary per volume", fontsize=11, **_FONT)
        fig.subplots_adjust(left=0.1, right=0.97, top=0.94, bottom=0.09, hspace=0.18)
    return fig


def _window(P, center, rmax_m):
    """Gates of the sweep within rmax_m of the center: dx, dy (m east/north of the center), r (m), the horizontal beam
    direction (bx, by), cos(el) and the index arrays (ray rows, gate columns) of the selection."""
    xc, yc = center
    rkm = np.asarray(P.rng, float) / 1000.0
    R = rmax_m / 1000.0
    rc = math.hypot(xc, yc)
    gate_ok = np.abs(rkm - rc) <= R + 0.2
    azall = np.asarray(P.az, float) % 360.0
    if rc <= R:
        ray_ok = np.ones(len(azall), bool)
    else:
        lim = math.degrees(math.asin(min(1.0, (R + 0.3) / rc))) + 1.0
        bc = math.degrees(math.atan2(xc, yc)) % 360.0
        ray_ok = np.abs((azall - bc + 180.0) % 360.0 - 180.0) <= lim
    if gate_ok.sum() < 2 or ray_ok.sum() < 2:
        return None
    az = np.radians(azall[ray_ok])
    X = np.outer(np.sin(az), rkm[gate_ok]); Y = np.outer(np.cos(az), rkm[gate_ok])
    dx, dy = (X - xc) * 1000.0, (Y - yc) * 1000.0
    r = np.hypot(dx, dy)
    bx = np.broadcast_to(np.sin(az)[:, None], dx.shape); by = np.broadcast_to(np.cos(az)[:, None], dx.shape)
    cosel = np.broadcast_to(np.cos(np.radians(np.asarray(P.el, float)[ray_ok]))[:, None], dx.shape)
    return types.SimpleNamespace(dx=dx, dy=dy, r=r, bx=bx, by=by, cosel=cosel, ray_ok=ray_ok, gate_ok=gate_ok)


def ring_wind_profile(P, center_km_xy, rmax_m, dr_m, min_gates=8, min_cover_deg=120.0):
    """Tangential and radial wind about the center (see the module docstring). Returns dict r_m, vt, vrad, n, cover (all
    arrays, NaN where a ring is not usable) with cyclonic = positive Vt, and 'cyclonic' (bool)."""
    W = _window(P, center_km_xy, rmax_m)
    nb = max(1, int(math.ceil(rmax_m / dr_m)))
    r_c = (np.arange(nb) + 0.5) * dr_m
    out = {"r_m": r_c, "vt": np.full(nb, np.nan), "vrad": np.full(nb, np.nan), "n": np.zeros(nb, int), "cover": np.zeros(nb),
           "cyclonic": True}
    if W is None:
        return out
    V = np.asarray(P.V, float)[np.ix_(W.ray_ok, W.gate_ok)] / W.cosel
    m = np.isfinite(V) & (W.r <= rmax_m) & (W.r > 0.25 * dr_m)
    idx = np.minimum((W.r / dr_m).astype(int), nb - 1)
    for k in range(nb):
        s = m & (idx == k)
        n = int(s.sum())
        out["n"][k] = n
        if n < min_gates:
            continue
        dx, dy, r = W.dx[s], W.dy[s], W.r[s]
        phi = np.sort(np.degrees(np.arctan2(dy, dx)))
        gaps = np.diff(np.r_[phi, phi[0] + 360.0])
        cover = 360.0 - float(gaps.max())
        out["cover"][k] = cover
        if cover < min_cover_deg:
            continue
        bx, by = W.bx[s], W.by[s]
        a = (-dy * bx + dx * by) / r
        c = (dx * bx + dy * by) / r
        A3 = np.column_stack([a, c, np.ones(n)])
        v = V[s]
        if np.linalg.cond(A3) < 40.0:
            sol = np.linalg.lstsq(A3, v, rcond=None)[0]
            out["vt"][k], out["vrad"][k] = sol[0], sol[1]
        else:
            A2 = np.column_stack([a, np.ones(n)])
            if np.linalg.cond(A2) < 40.0:
                out["vt"][k] = np.linalg.lstsq(A2, v, rcond=None)[0][0]
    ok = np.isfinite(out["vt"])
    if ok.any():
        j = np.nanargmax(np.abs(out["vt"]))
        if out["vt"][j] < 0:
            out["vt"], out["vrad"] = -out["vt"], -out["vrad"]
            out["cyclonic"] = False
    return out


def ring_mean(P, center_km_xy, rmax_m, dr_m, min_gates=3):
    """Azimuthal mean (dB-domain for reflectivity-like fields) of a scalar field in rings about the center."""
    W = _window(P, center_km_xy, rmax_m)
    nb = max(1, int(math.ceil(rmax_m / dr_m)))
    r_c = (np.arange(nb) + 0.5) * dr_m
    mean = np.full(nb, np.nan); cnt = np.zeros(nb, int)
    if W is None:
        return r_c, mean, cnt
    V = np.asarray(P.V, float)[np.ix_(W.ray_ok, W.gate_ok)]
    m = np.isfinite(V) & (W.r <= rmax_m)
    idx = np.minimum((W.r / dr_m).astype(int), nb - 1)
    for k in range(nb):
        s = m & (idx == k)
        cnt[k] = int(s.sum())
        if cnt[k] >= min_gates:
            mean[k] = float(np.mean(V[s]))
    return r_c, mean, cnt


def profile_metrics(prof):
    """Peak Vt, its radius, solid-body vorticity 2 Vt / RMW, and the circulation 2 pi r Vt at twice that radius."""
    vt = prof["vt"]
    ok = np.isfinite(vt)
    out = {"vt_max": np.nan, "rmw_fit_m": np.nan, "zeta_fit": np.nan, "gamma2": np.nan, "edge": False}
    if not ok.any():
        return out
    j = int(np.nanargmax(vt))
    out["vt_max"], out["rmw_fit_m"] = float(vt[j]), float(prof["r_m"][j])
    out["zeta_fit"] = 2.0 * out["vt_max"] / out["rmw_fit_m"]
    out["edge"] = bool(j == len(vt) - 1)
    r2 = 2.0 * out["rmw_fit_m"]
    k = int(np.argmin(np.abs(prof["r_m"] - r2)))
    dr = float(prof["r_m"][1] - prof["r_m"][0]) if len(prof["r_m"]) > 1 else 1.0
    if ok[k] and abs(prof["r_m"][k] - r2) <= dr:
        out["gamma2"] = float(2.0 * math.pi * prof["r_m"][k] * vt[k])
    return out


def echo_metrics(r_m, zmean, rmw_m):
    """Echo-hole depth and radius from the azimuthally averaged reflectivity: center value = mean of rings inside half the
    RMW (at least the first ring), ring maximum = the largest ring mean between half the RMW and three RMW, depth =
    maximum - center, radius = where the profile reaches the center value + half the depth (interpolated)."""
    out = {"z_center_dbz": np.nan, "hole_depth_db": np.nan, "hole_radius_m": np.nan}
    ok = np.isfinite(zmean)
    if not ok.any() or not np.isfinite(rmw_m) or rmw_m <= 0:
        return out
    inner = ok & (r_m <= 0.5 * rmw_m)
    if not inner.any():                      # rings are sparse near the center: use the first finite rings inside the RMW
        cand = np.flatnonzero(ok & (r_m <= rmw_m))
        if not len(cand):
            return out
        inner = np.zeros_like(ok); inner[cand[:2]] = True
    zc = float(np.mean(zmean[inner]))
    outer = ok & (r_m >= 0.5 * rmw_m) & (r_m <= 3.0 * rmw_m)
    if not outer.any():
        return out
    jmax = int(np.flatnonzero(outer)[np.argmax(zmean[outer])])
    depth = float(zmean[jmax]) - zc
    out.update(z_center_dbz=zc, hole_depth_db=depth)
    if depth >= 3.0:
        half = zc + 0.5 * depth
        for k in range(1, jmax + 1):
            if ok[k] and ok[k - 1] and zmean[k] >= half > zmean[k - 1]:
                f = (half - zmean[k - 1]) / (zmean[k] - zmean[k - 1])
                out["hole_radius_m"] = float(r_m[k - 1] + f * (r_m[k] - r_m[k - 1]))
                break
        else:
            out["hole_radius_m"] = float(r_m[jmax]) if zmean[jmax] >= half else float("nan")
    return out


def xsection_for_volume(vol, dets, field, halfwin_km=1.5):
    """Beam-following vertical slice through the vortex: for each PPI tilt the ray nearest the vortex azimuth, gates within
    halfwin_km of the vortex's ground range. Returns a list of per-tilt dicts (el, g (ground range km), z (m), v, half (m),
    center (km, m) of the vortex on that tilt)."""
    import dreader_detect as dd
    by_sweep = {d["sweep"]: d for d in dets}
    anchor = min(dets, key=lambda d: d["vdist_m"])
    tilts = []
    for si, sw in enumerate(vol.sweeps):
        if getattr(sw, "scan_type", "ppi") == "rhi" or not sw.fields:
            continue
        fld = field if field in sw.fields else None
        if fld is None:
            continue
        d = by_sweep.get(si, anchor)
        xc, yc = center_km(d)
        az_c = math.degrees(math.atan2(xc, yc)) % 360.0
        r_c = math.hypot(xc, yc)
        P = dd._prep(sw, fld)
        if P is None:
            continue
        diff = np.abs((P.az - az_c + 180.0) % 360.0 - 180.0)
        k = int(np.argmin(diff))
        if diff[k] > 1.5 * max(P.med_gap, 0.1) + 0.5:
            continue
        el = float(P.el[k])
        rng = np.asarray(P.rng, float)
        g = rng * math.cos(math.radians(el)) / 1000.0
        sel = np.abs(g - r_c) <= halfwin_km
        if not sel.any():
            continue
        z = beam_height_m(rng[sel], el)
        tilts.append({"el": el, "g": g[sel], "z": z, "v": P.V[k, sel], "half": 0.5 * np.radians(1.0) * rng[sel],
                      "center": (r_c, float(beam_height_m(r_c * 1000.0 / max(math.cos(math.radians(el)), 1e-3), el)))})
    return tilts


class Derived:
    """Result of compute_derived: per-detection profile arrays (by id(det)), per-volume cross-sections, and notes."""
    def __init__(self):
        self.profiles, self.echo_profiles, self.xsec, self.notes = {}, {}, {}, []
        self.xs_field = ""


def compute_derived(dets, load, opts=None, progress=None):
    """Read each file once and annotate every detection with vt_max, rmw_fit_m, zeta_fit, gamma2, cover_deg and (when the
    fields exist) z_center_dbz, hole_depth_db, hole_radius_m, zdr_center, rhohv_center. Returns a Derived with the
    profiles and cross-section data. load(path) returns a volume."""
    o = dict(DEFAULTS); o.update(opts or {})
    der = Derived()
    groups = {}
    for d in dets:
        groups.setdefault(d["file"], []).append(d)
    files = sorted(groups, key=lambda f: min(float(d["time"]) for d in groups[f]))
    seen = {"z": 0, "zdr": 0, "rho": 0}
    for n, f in enumerate(files):
        if progress:
            progress(n, len(files))
        try:
            vol = load(f)
        except Exception as e:
            der.notes.append(f"{f}: could not be read again ({e})")
            continue
        import dreader_detect as dd
        for d in groups[f]:
            if d.get("_derived_done"):
                continue
            sw = vol.sweeps[d["sweep"]]
            P = dd._prep(sw, d["field"])
            if P is None:
                continue
            c = center_km(d)
            gs = float(np.median(np.diff(np.asarray(sw.ranges, float)))) if len(sw.ranges) > 1 else 50.0
            dr = max(gs, 20.0)
            rmax = float(o["profile_rmax_m"]) if str(o.get("profile_rmax_m", "")).strip() else float(np.clip(
                3.0 * float(d.get("rmw_m", 200.0) or 200.0), 300.0, 1500.0))
            prof = ring_wind_profile(P, c, rmax, dr, int(o["min_ring_gates"]), float(o["min_cover_deg"]))
            met = profile_metrics(prof)
            d.update(vt_max=met["vt_max"], rmw_fit_m=met["rmw_fit_m"], zeta_fit=met["zeta_fit"], gamma2=met["gamma2"],
                     cover_deg=float(np.nanmax(prof["cover"])) if len(prof["cover"]) else 0.0)
            der.profiles[id(d)] = prof
            rmw_use = met["rmw_fit_m"] if np.isfinite(met["rmw_fit_m"]) else float(d.get("rmw_m", np.nan))
            zf = _first_field(sw, Z_NAMES)
            if zf:
                Pz = dd._prep(sw, zf)
                if Pz is not None:
                    r_m, zm, _ = ring_mean(Pz, c, rmax, dr)
                    d.update(echo_metrics(r_m, zm, rmw_use))
                    der.echo_profiles[id(d)] = (r_m, zm)
                    seen["z"] += 1
            for names, keys, tag in ((ZDR_NAMES, "zdr_center", "zdr"), (RHO_NAMES, "rhohv_center", "rho")):
                ff = _first_field(sw, names)
                if ff:
                    Pq = dd._prep(sw, ff)
                    if Pq is not None:
                        r_m, qm, cnt = ring_mean(Pq, c, rmax, dr)
                        inside = np.isfinite(qm) & (r_m <= max(rmw_use if np.isfinite(rmw_use) else 0.0, dr))
                        d[keys] = float(np.mean(qm[inside])) if inside.any() else float("nan")
                        seen[tag] += 1
            d["_derived_done"] = True
        xf = str(o.get("xs_field", "")).strip() or groups[f][0]["field"]
        try:
            der.xsec[f] = {"t": float(np.mean([d["time"] for d in groups[f]])), "field": xf,
                           "tilts": xsection_for_volume(vol, groups[f], xf, float(o["xs_halfwin_km"]))}
        except Exception as e:
            der.notes.append(f"cross-section for {f}: {e}")
    if progress:
        progress(len(files), len(files))
    for tag, label in (("z", "reflectivity"), ("zdr", "ZDR"), ("rho", "correlation coefficient")):
        if not seen[tag]:
            der.notes.append(f"no {label} field in these files")
    return der


def derived_csv(dets, path):
    """Every detection with the table quantities and the derived values, one row each."""
    import csv
    cols = ["time", "file", "sweep", "elevation", "vdist_m", "range_m", "x_km", "y_km", "fit_x_km", "fit_y_km", "delta_v", "diameter_m",
            "rmw_m", "vgmax", "vt_max", "rmw_fit_m", "zeta_fit", "gamma2", "cover_deg", "z_center_dbz", "hole_depth_db", "hole_radius_m",
            "zdr_center", "rhohv_center", "column_fill"]
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols + ["avv_per_s"])
        for d in sorted(dets, key=lambda d: (d["time"], d["sweep"])):
            row = []
            for c in cols:
                v = d.get(c, "")
                row.append(f"{v:.4g}" if isinstance(v, float) else v)
            try:
                avv = 2.0 * abs(float(d["delta_v"])) / float(d["diameter_m"])
            except (KeyError, ValueError, ZeroDivisionError):
                avv = ""
            w.writerow(row + [f"{avv:.4g}" if avv != "" else ""])


def fig_vt_profiles(dets, der, tab, size_px=(1150, 640), opts=None):
    """Left: tangential wind against radius, lowest tilt of each volume (color = time). Right: every tilt of the volume with the
    strongest lowest-tilt wind (color = height)."""
    import matplotlib
    fig = _new_fig(size_px)
    with _rc():
        ax1, ax2 = fig.subplots(1, 2, sharey=True)
        by_file = {}
        for d in dets:
            if id(d) in der.profiles:
                by_file.setdefault(d["file"], []).append(d)
        if not by_file:
            ax1.text(0.5, 0.5, "no wind profiles (needs the radar data)", transform=ax1.transAxes, ha="center")
            return fig
        low = {f: min(ds, key=lambda d: d["vdist_m"]) for f, ds in by_file.items()}
        ts = [float(d["time"]) for d in low.values()]
        norm = matplotlib.colors.Normalize(min(ts), max(ts) + 1e-9)
        for f, d in sorted(low.items(), key=lambda kv: kv[1]["time"]):
            pr = der.profiles[id(d)]
            ok = np.isfinite(pr["vt"])
            if ok.any():
                ax1.plot(pr["r_m"][ok], pr["vt"][ok], "-o", ms=3, lw=1.1, color=matplotlib.colormaps["viridis"](norm(float(d["time"]))))
        sm = matplotlib.cm.ScalarMappable(norm=matplotlib.colors.Normalize(float((min(ts) - tab["ref"]) / 60.0), float((max(ts) - tab["ref"]) / 60.0)), cmap="viridis")
        cb = fig.colorbar(sm, ax=ax1, fraction=0.045, pad=0.02)
        cb.set_label(f"minutes after {tab['ref_label']} UTC", fontsize=9)
        best = max(low, key=lambda f: np.nan_to_num(low[f].get("vt_max", np.nan), nan=-1.0))
        zs = [d["vdist_m"] for d in by_file[best]]
        zn = matplotlib.colors.Normalize(0.0, max(zs) + 1e-9)
        for d in sorted(by_file[best], key=lambda d: d["vdist_m"]):
            pr = der.profiles[id(d)]
            ok = np.isfinite(pr["vt"])
            if ok.any():
                ax2.plot(pr["r_m"][ok], pr["vt"][ok], "-o", ms=3, lw=1.1, color=matplotlib.colormaps["magma_r"](zn(d["vdist_m"])))
        sm2 = matplotlib.cm.ScalarMappable(norm=zn, cmap="magma_r")
        cb2 = fig.colorbar(sm2, ax=ax2, fraction=0.045, pad=0.02)
        cb2.set_label("Height AGL (m)", fontsize=9)
        for ax in (ax1, ax2):
            ax.axhline(0, color="#888888", lw=0.6)
            ax.grid(color="#dddddd", lw=0.6)
        _style_axes(ax1, "Radius from the center (m)", "Tangential wind (m/s)")
        _style_axes(ax2, "Radius from the center (m)", "")
        ax1.set_title("Lowest tilt, every volume", fontsize=10.5, **_FONT)
        tt = time_label(best, by_file[best], tab)
        ax2.set_title(f"Every tilt, volume at {tt}", fontsize=10.5, **_FONT)
        fig.subplots_adjust(left=0.08, right=0.97, top=0.92, bottom=0.12, wspace=0.12)
    return fig


def time_label(f, ds, tab):
    t = float(np.mean([d["time"] for d in ds]))
    return f"{(t - tab['ref']) / 60.0:.1f} min"


def fig_xsection(der, tab, size_px=(1200, 800), opts=None):
    """Beam-following vertical slices through the vortex, up to xs_panels volumes spread over the track."""
    import matplotlib
    from matplotlib.collections import PolyCollection
    o = dict(DEFAULTS); o.update(opts or {})
    files = sorted(der.xsec, key=lambda f: der.xsec[f]["t"])
    files = [f for f in files if der.xsec[f]["tilts"]]
    fig = _new_fig(size_px)
    if not files:
        ax = fig.add_subplot(111); ax.text(0.5, 0.5, "no cross-sections (needs the radar data)", transform=ax.transAxes, ha="center")
        return fig
    n = int(max(1, min(int(o["xs_panels"]), len(files))))
    pick = [files[int(round(i))] for i in np.linspace(0, len(files) - 1, n)] if n > 1 else [files[0]]
    pick = list(dict.fromkeys(pick))
    fld = der.xsec[pick[0]]["field"]
    vel = fld.upper().startswith(("V", "VE", "VEL"))
    allv = np.concatenate([np.ravel(np.asarray(t["v"], float)) for f in pick for t in der.xsec[f]["tilts"]])
    allv = allv[np.isfinite(allv)]
    if vel:
        vmax = float(np.ceil(np.nanpercentile(np.abs(allv), 99) / 10.0) * 10.0) if allv.size else 30.0
        cmap, vmin, vmx = "RdBu_r", -vmax, vmax
    else:
        cmap = "turbo"
        vmin, vmx = (float(np.nanpercentile(allv, 1)), float(np.nanpercentile(allv, 99))) if allv.size else (0.0, 1.0)
    cols = 3 if len(pick) > 4 else 2 if len(pick) > 1 else 1
    rows = int(math.ceil(len(pick) / cols))
    with _rc():
        axs = np.atleast_1d(fig.subplots(rows, cols, sharey=True, squeeze=False)).ravel()
        pc = None
        for ax, f in zip(axs, pick):
            polys, vals = [], []
            for t in der.xsec[f]["tilts"]:
                g, z, h = t["g"], t["z"], t["half"]
                dg = float(np.median(np.diff(g))) / 2.0 if len(g) > 1 else 0.02
                for gi, zi, hi_, vi in zip(g, z, h, t["v"]):
                    if np.isfinite(vi):
                        polys.append([(gi - dg, zi - hi_), (gi + dg, zi - hi_), (gi + dg, zi + hi_), (gi - dg, zi + hi_)])
                        vals.append(vi)
            if polys:
                pc = PolyCollection(polys, array=np.array(vals), cmap=cmap, edgecolors="none")
                pc.set_clim(vmin, vmx)
                ax.add_collection(pc)
            cx = [t["center"][0] for t in der.xsec[f]["tilts"]]; cz = [t["center"][1] for t in der.xsec[f]["tilts"]]
            ax.plot(cx, cz, "k.-", lw=0.6, ms=3)
            allg = np.concatenate([t["g"] for t in der.xsec[f]["tilts"]]); allz = np.concatenate([t["z"] for t in der.xsec[f]["tilts"]])
            ax.set_xlim(float(allg.min()), float(allg.max())); ax.set_ylim(0.0, float(allz.max()) * 1.05)
            ax.set_title(f"{(der.xsec[f]['t'] - tab['ref']) / 60.0:.1f} min after {tab['ref_label']} UTC", fontsize=9.5, **_FONT)
            _style_axes(ax, "Ground range from the radar (km)", "Height AGL (m)")
        for ax in axs[len(pick):]:
            ax.axis("off")
        if pc is not None:
            cb = fig.colorbar(pc, ax=list(axs[:len(pick)]), fraction=0.025, pad=0.02)
            cb.set_label(f"{fld}", fontsize=9)
        fig.suptitle("Vertical slices along the beam through the vortex (black: the vortex center on each tilt)", fontsize=10.5, **_FONT)
        fig.subplots_adjust(left=0.07, right=0.88, top=0.9, bottom=0.09, hspace=0.45, wspace=0.12)
    return fig


def fig_echo(tab, der, size_px=(1100, 900), opts=None):
    """Echo-hole depth and radius as time-height plots, plus reflectivity, ZDR and correlation coefficient at the center
    against time (lowest tilt of each volume). Panels with no data say so."""
    fig = _new_fig(size_px)
    have = [q for q in ("hole_depth", "hole_r") if np.isfinite(tab[q]).sum() >= 3]
    ser = [q for q in ("zc", "zdr_c", "rho_c") if np.isfinite(tab[q]).any()]
    n = max(len(have), 0) + len(ser)
    if n == 0:
        ax = fig.add_subplot(111)
        ax.text(0.5, 0.5, "no reflectivity, ZDR or rhohv fields were found (or too few echo holes)\n" + "; ".join(der.notes),
                transform=ax.transAxes, ha="center", va="center", fontsize=10)
        return fig
    o = dict(th.DEFAULTS); o.update(opts or {})
    with _rc():
        axes = fig.subplots(n, 1)
        axes = np.atleast_1d(axes)
        i = 0
        for q in have:
            th._one_time_height(fig, axes[i], tab, q, o)
            _style_axes(axes[i], "", "Height AGL (m)")
            i += 1
        edges = _band_edges("0,200,500,1000")
        for q in ser:
            ax = axes[i]
            for j, (l, (tt, vv)) in enumerate(series_values(tab, q, edges[:3]).items()):
                if tt:
                    ax.plot(tt, vv, "-o", ms=4, lw=1.2, label=l, color=["#1f1f9e", "#2ca02c", "#ff7f0e"][j % 3])
            ax.set_title(th.QUANT[q][0], fontsize=10.5, **_FONT)
            ax.grid(color="#cccccc", lw=0.6)
            ax.legend(loc="best", ncol=3, frameon=False, prop={"family": _FONT["family"], "size": 8.5})
            _style_axes(ax, "", th.QUANT[q][1])
            i += 1
        _style_axes(axes[-1], f"Time after {tab['ref_label']} UTC (min)", axes[-1].get_ylabel())
        fig.subplots_adjust(left=0.1, right=0.97, top=0.95, bottom=0.07, hspace=0.45)
    return fig


def fig_methods(tab, size_px=(1100, 860), opts=None):
    """Vorticity from the couplet (2 dV / d) against vorticity from the wind profile (2 Vt / RMW), the same for the lowest
    tilt through time, and the circulation at twice the profile RMW."""
    fig = _new_fig(size_px)
    low = []
    for ix in _volume_groups(tab):
        i = min(ix, key=lambda k: tab["z"][k])
        low.append(i)
    low = np.array(low, int)
    with _rc():
        gs = fig.add_gridspec(2, 2, left=0.08, right=0.97, top=0.93, bottom=0.09, wspace=0.28, hspace=0.35)
        ax_s, ax_t, ax_g = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])
        ok = np.isfinite(tab["zeta"])
        if ok.any():
            sc = ax_s.scatter(tab["avv"][ok], tab["zeta"][ok], c=tab["z"][ok], cmap="magma_r", s=22)
            hi = float(max(np.nanmax(tab["avv"][ok]), np.nanmax(tab["zeta"][ok]))) * 1.05
            ax_s.plot([0, hi], [0, hi], "-", color="#888888", lw=0.8)
            ax_s.set_xlim(0, hi); ax_s.set_ylim(0, hi)
            fig.colorbar(sc, ax=ax_s, fraction=0.045, pad=0.02).set_label("Height AGL (m)", fontsize=8)
            ax_t.plot(tab["tmin"][low], tab["avv"][low], "-o", ms=4, color="#1f1f9e", label="2$\\Delta$V / d (couplet)")
            ax_t.plot(tab["tmin"][low], tab["zeta"][low], "-s", ms=4, color="#d62728", label="2Vt / RMW (wind profile)")
            ax_t.legend(frameon=False, prop={"family": _FONT["family"], "size": 8.5})
        else:
            for ax in (ax_s, ax_t):
                ax.text(0.5, 0.5, "no wind-profile vorticity (needs the radar data)", transform=ax.transAxes, ha="center", fontsize=9, color="#777777")
        okg = np.isfinite(tab["gamma2"])
        if okg.any():
            sg = ax_g.scatter(tab["tmin"][okg], tab["gamma2"][okg], c=tab["z"][okg], cmap="magma_r", s=24)
            fig.colorbar(sg, ax=ax_g, fraction=0.03, pad=0.01).set_label("Height AGL (m)", fontsize=8)
        else:
            ax_g.text(0.5, 0.5, "no circulation (needs rings that reach twice the RMW)", transform=ax_g.transAxes, ha="center", fontsize=9, color="#777777")
        _style_axes(ax_s, "2$\\Delta$V / d (s$^{-1}$)", "2Vt / RMW (s$^{-1}$)")
        ax_s.set_title("Every detection (gray line = 1:1)", fontsize=10, **_FONT)
        _style_axes(ax_t, f"Time after {tab['ref_label']} UTC (min)", "Lowest-tilt vorticity (s$^{-1}$)")
        ax_t.set_title("Lowest tilt through time", fontsize=10, **_FONT)
        _style_axes(ax_g, f"Time after {tab['ref_label']} UTC (min)", "Circulation at 2 RMW (m$^2$/s)")
        ax_g.set_title("Circulation, 2π r Vt at twice the profile RMW", fontsize=10, **_FONT)
        for ax in (ax_s, ax_t, ax_g):
            ax.grid(color="#dddddd", lw=0.6)
    return fig
