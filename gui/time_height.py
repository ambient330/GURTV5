# SPDX-License-Identifier: GPL-2.0-only
# GURT - Copyright (C) the GURT authors.
# This program is free software; you can redistribute it and/or modify it under
# the terms of the GNU General Public License version 2 as published by the
# Free Software Foundation. It is distributed WITHOUT ANY WARRANTY; see the
# file LICENSE for details.
"""GURT-view: Time-height plots of the strength of a tracked vortex couplet.

The quantities follow Alexander and Wurman (2005, MWR 133, 72-96), section 5:

  Delta-V   peak velocity difference across the couplet (m/s)        = det["delta_v"]
  d         distance between the peak inbound and outbound velocities (m) = det["diameter_m"]
  AVV       axisymmetric vertical vorticity across the couplet (1/s)  = 2 * Delta-V / d

Every detection is one point: its time, the height of the beam center above the radar (4/3 earth, from the detection)
plus an optional radar height above the ground, and the two quantities.  Fig. 17 of the paper is the point cloud
against height (one symbol and one regression line per time period); Fig. 18 is the same points contoured in
time and height.  Nothing here needs a display; the figures are plain matplotlib Figure objects.
"""
import math
from datetime import datetime, timezone

import numpy as np

_FONT = {"family": ["Times New Roman", "Times", "Liberation Serif", "DejaVu Serif"], "weight": "bold"}
QUANT = {
    "dv": ("Velocity Difference Across Couplet (m/s)", "Velocity Difference (m/s)", "{:g}"),
    "avv": ("Axisymmetric Vorticity Across Couplet (s$^{-1}$)", "Axisymmetric Vorticity (s$^{-1}$)", "{:g}"),
    # more quantities, filled in by vortex_derived (NaN where a detection has none)
    "diam": ("Couplet Diameter (m)", "Couplet Diameter (m)", "{:g}"),
    "rmw": ("Radius of Maximum Wind from the Couplet (m)", "RMW (m)", "{:g}"),
    "vgmax": ("Vgmax (m/s)", "Vgmax (m/s)", "{:g}"),
    "vt": ("Peak Tangential Wind from the Profile (m/s)", "Peak Tangential Wind (m/s)", "{:g}"),
    "rmwfit": ("Radius of Maximum Wind from the Profile (m)", "RMW from Profile (m)", "{:g}"),
    "zeta": ("Vorticity 2Vt/RMW (s$^{-1}$)", "Vorticity 2Vt/RMW (s$^{-1}$)", "{:g}"),
    "gamma2": ("Circulation at 2 RMW (m$^2$ s$^{-1}$)", "Circulation at 2 RMW (m$^2$/s)", "{:g}"),
    "hole_depth": ("Echo-Hole Depth (dB)", "Echo-Hole Depth (dB)", "{:g}"),
    "hole_r": ("Echo-Hole Radius (m)", "Echo-Hole Radius (m)", "{:g}"),
    "zc": ("Reflectivity at the Center (dBZ)", "Center Reflectivity (dBZ)", "{:g}"),
    "zdr_c": ("ZDR at the Center (dB)", "Center ZDR (dB)", "{:g}"),
    "rho_c": ("Correlation Coefficient at the Center", "Center $\\rho_{hv}$", "{:g}"),
}
# optional detection keys carried into the table as arrays (NaN when absent): table key -> detection key
EXTRA = {"vgmax": "vgmax", "vt": "vt_max", "rmwfit": "rmw_fit_m", "zeta": "zeta_fit", "gamma2": "gamma2",
         "hole_depth": "hole_depth_db", "hole_r": "hole_radius_m", "zc": "z_center_dbz", "zdr_c": "zdr_center",
         "rho_c": "rhohv_center"}
DEFAULTS = {"ref": "", "radar_agl_m": 0.0, "min_diam_m": 100.0, "style": "Lines", "max_gap_min": 5.0, "max_dz_m": 1500.0,
            "levels_dv": "", "levels_avv": "", "period_min": 15.0}


def _hhmm(t):
    d = datetime.fromtimestamp(float(t), timezone.utc)
    return f"{d.hour:02d}{d.minute:02d}"


def default_ref(t_first):
    """Unix time of the 5-minute mark at or before the first detection."""
    return math.floor(float(t_first) / 300.0) * 300.0


def parse_ref(text, t_first):
    """Reference time from 'HHMM' (UTC, same day as the first detection); blank gives default_ref. ValueError if bad."""
    s = str(text or "").strip().replace(":", "")
    if not s:
        return default_ref(t_first)
    if not (s.isdigit() and len(s) in (3, 4)):
        raise ValueError(f"reference time '{text}' should be HHMM in UTC, e.g. 0100")
    hh, mm = int(s) // 100, int(s) % 100
    if hh > 23 or mm > 59:
        raise ValueError(f"reference time '{text}' is not a valid HHMM")
    d0 = datetime.fromtimestamp(float(t_first), timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    ref = d0.timestamp() + hh * 3600.0 + mm * 60.0
    return ref - 86400.0 if ref > float(t_first) + 3600.0 else ref


def table(dets, ref_unix=None, radar_agl_m=0.0, min_diam_m=0.0):
    """Arrays for the plots from a list of detection dicts: t (unix s), tmin (min after the reference), z (m AGL),
    dv, diam, avv, rng_km, el.  Detections without a finite time, height, Delta-V or a positive diameter are skipped, and so are
    couplets narrower than min_diam_m (peaks only a gate or two apart are noise, and 2 dV / d blows up there); the count is
    returned as n_small.
    The rows are sorted by time. 'ref_unix' None uses default_ref of the first detection."""
    rows, meta, n_small = [], [], 0
    for d in dets or []:
        try:
            t = float(d["time"])
            z = float(d["vdist_m"]) + float(radar_agl_m)
            dv = float(d["delta_v"])
            diam = d.get("diameter_m")
            if diam is None or not np.isfinite(diam) or float(diam) <= 0:
                diam = d.get("fit_diam_m")
            diam = float(diam)
        except (KeyError, TypeError, ValueError):
            continue
        if not (np.isfinite(t) and np.isfinite(z) and np.isfinite(dv) and np.isfinite(diam)) or diam <= 0:
            continue
        if diam < float(min_diam_m or 0.0):
            n_small += 1
            continue
        rmw = d.get("rmw_m")
        rmw = float(rmw) if rmw is not None and np.isfinite(rmw) and float(rmw) > 0 else 0.5 * diam
        extra = []
        for key in EXTRA.values():
            try:
                extra.append(float(d.get(key, np.nan)))
            except (TypeError, ValueError):
                extra.append(np.nan)
        rows.append((t, z, abs(dv), diam, float(d.get("range_m", np.nan)) / 1000.0, float(d.get("elevation", np.nan)),
                     rmw, *extra))
        meta.append((str(d.get("file", "")), int(d.get("sweep", -1)), bool(d.get("column_fill", False)),
                     float(d.get("fit_x_km", d.get("x_km", np.nan))), float(d.get("fit_y_km", d.get("y_km", np.nan)))))
    order = sorted(range(len(rows)), key=lambda i: rows[i][0])
    rows = [rows[i] for i in order]
    meta = [meta[i] for i in order]
    a = np.array(rows, float).reshape(-1, 7 + len(EXTRA))
    t = a[:, 0]
    if ref_unix is None:
        ref_unix = default_ref(t[0]) if len(t) else 0.0
    out = {"t": t, "tmin": (t - ref_unix) / 60.0, "z": a[:, 1], "dv": a[:, 2], "diam": a[:, 3],
            "avv": 2.0 * a[:, 2] / a[:, 3], "rng_km": a[:, 4], "el": a[:, 5], "rmw": a[:, 6], "ref": float(ref_unix),
            "n_small": n_small, "ref_label": _hhmm(ref_unix),
            "file": np.array([m[0] for m in meta], dtype=object), "sweep": np.array([m[1] for m in meta], int),
            "column_fill": np.array([m[2] for m in meta], bool), "cx": np.array([m[3] for m in meta], float),
            "cy": np.array([m[4] for m in meta], float)}
    for j, k in enumerate(EXTRA):
        out[k] = a[:, 7 + j]
    return out


def write_csv(tab, path):
    import csv
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["time_utc", "min_after_ref_" + tab["ref_label"], "height_agl_m", "range_km", "elevation_deg",
                    "delta_v_ms", "couplet_diameter_m", "avv_per_s"])
        for i in range(len(tab["t"])):
            iso = datetime.fromtimestamp(tab["t"][i], timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
            w.writerow([iso, f"{tab['tmin'][i]:.3f}", f"{tab['z'][i]:.1f}", f"{tab['rng_km'][i]:.3f}",
                        f"{tab['el'][i]:.2f}", f"{tab['dv'][i]:.2f}", f"{tab['diam'][i]:.1f}", f"{tab['avv'][i]:.4f}"])


def nice_levels(lo, hi, n=8):
    """Round contour levels (steps 1, 2, 2.5, 5 x 10^k) between lo and hi, about n of them, never below zero."""
    lo, hi = max(0.0, float(lo)), float(hi)
    if not hi > lo:
        return np.array([hi])
    raw = (hi - lo) / max(n, 1)
    mag = 10.0 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    first = math.ceil(lo / step) * step
    nlev = int(math.floor((hi - first) / step + 1e-9)) + 1
    lev = first + step * np.arange(max(nlev, 0))
    return lev[lev > 0] if lev.size > 1 else lev


def parse_levels(text):
    """'20,40,60' -> array; blank -> None; ValueError when not numbers."""
    s = str(text or "").strip()
    if not s:
        return None
    v = np.array([float(x) for x in s.replace(";", ",").split(",") if x.strip()], float)
    return np.unique(v) if v.size else None


def _dedupe(t, z, v, dt=0.01, dz=1.0):
    """Average values that share (rounded) time and height so the triangulation never sees a duplicate point."""
    key = {}
    for i in range(len(t)):
        key.setdefault((round(t[i] / dt), round(z[i] / dz)), []).append(i)
    ids = list(key.values())
    return (np.array([np.mean(t[j]) for j in ids]), np.array([np.mean(z[j]) for j in ids]),
            np.array([np.mean(v[j]) for j in ids]))


def triangulate(t, z, max_gap_min, max_dz_m, time_scale_min=1.0, z_scale_m=250.0):
    """Delaunay triangulation in time-height with triangles that bridge a data gap masked out (longer than
    max_gap_min in time or max_dz_m in height), so contours do not span stretches with no observations.
    Returns a matplotlib Triangulation, or None when there are fewer than three usable, non-collinear points."""
    from matplotlib.tri import Triangulation
    if len(t) < 3:
        return None
    try:
        tri = Triangulation(np.asarray(t) / time_scale_min, np.asarray(z) / z_scale_m)
    except (RuntimeError, ValueError):
        return None
    tt = np.asarray(t)[tri.triangles]
    zz = np.asarray(z)[tri.triangles]
    mask = ((tt.max(1) - tt.min(1)) > max_gap_min) | ((zz.max(1) - zz.min(1)) > max_dz_m)
    if mask.all():
        return None
    # the triangles were chosen in scaled coordinates; the result is expressed in the real ones (minutes, meters)
    return Triangulation(np.asarray(t, float), np.asarray(z, float), triangles=tri.triangles, mask=mask)


def _new_fig(size_px):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    w, h = size_px
    fig = Figure(figsize=(w / 100.0, h / 100.0), dpi=100)
    fig.patch.set_facecolor("white")
    FigureCanvasAgg(fig)
    return fig


def _style_axes(ax, xlabel, ylabel):
    ax.set_xlabel(xlabel, fontsize=10, **_FONT)
    ax.set_ylabel(ylabel, fontsize=10, **_FONT)
    for sp in ax.spines.values():
        sp.set_color("black")
    ax.tick_params(axis="both", direction="out", length=4, width=1.0, labelsize=9)
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_fontfamily(_FONT["family"])
        lab.set_fontweight("bold")


def _zlim(tab):
    top = float(np.nanmax(tab["z"])) if len(tab["z"]) else 1000.0
    return 0.0, max(500.0, math.ceil(top * 1.04 / 500.0) * 500.0)


def fig_time_height(tab, size_px=(980, 700), opts=None, which=("dv", "avv")):
    """Fig. 18 of the paper: contours of Delta-V and/or AVV in time (minutes after the reference) and height AGL,
    with a dot at every observation.  opts: style 'Lines' (black, dashed for the lower half of the levels) or
    'Filled'; max_gap_min / max_dz_m (see triangulate); levels_dv / levels_avv ('' = automatic)."""
    o = dict(DEFAULTS)
    o.update(opts or {})
    fig = _new_fig(size_px)
    n = len(which)
    with _rc():
        axes = np.atleast_1d(fig.subplots(n, 1, sharex=True))
        for ax, q in zip(axes, which):
            _one_time_height(fig, ax, tab, q, o)
        _style_axes(axes[-1], f"Time after {tab['ref_label']} UTC (min)", "Height AGL (m)")
        for ax in axes[:-1]:
            _style_axes(ax, "", "Height AGL (m)")
            ax.tick_params(labelbottom=False)
        fig.subplots_adjust(left=0.08, right=0.97 if o["style"] != "Filled" else 0.9, top=0.94 if n == 2 else 0.93,
                            bottom=0.1 if n == 2 else 0.12, hspace=0.18)
    return fig


def _rc():
    import matplotlib
    return matplotlib.rc_context({"mathtext.fontset": "stix"})


def _one_time_height(fig, ax, tab, q, o):
    t, z, v = tab["tmin"], tab["z"], tab[q]
    fin = np.isfinite(v)
    t, z, v = t[fin], z[fin], v[fin]
    title = QUANT[q][0]
    ax.set_title(title, fontsize=11, pad=8, **_FONT)
    ax.set_ylim(*_zlim(tab))
    tall = tab["tmin"]
    if len(tall):
        ax.set_xlim(min(0.0, float(tall.min()) - 1.0), max(5.0, float(tall.max()) + 1.0))
    tt, zz, vv = _dedupe(t, z, v) if len(t) else (t, z, v)
    ax.plot(t, z, ls="none", marker=".", ms=3.0, color="black", zorder=5)
    tri = triangulate(tt, zz, float(o["max_gap_min"]), float(o["max_dz_m"]))
    if tri is None or not np.isfinite(vv).any():
        ax.text(0.5, 0.5, "need at least three observations that are close enough in time and height to contour",
                transform=ax.transAxes, ha="center", va="center", fontsize=9, color="#777777")
        return
    lv = parse_levels(o["levels_" + q]) if str(o.get("levels_" + q, "")).strip() else None
    if lv is None:
        lv = nice_levels(float(np.nanmin(vv)), float(np.nanmax(vv)))
    if o["style"] == "Filled":
        flv = np.concatenate([[min(float(np.nanmin(vv)), float(lv[0])) - 1e-9], lv, [max(float(np.nanmax(vv)), float(lv[-1])) + 1e-9]])
        cs = ax.tricontourf(tri, vv, levels=flv, cmap="turbo", zorder=1)
        cb = fig.colorbar(cs, ax=ax, pad=0.012, fraction=0.03)
        cb.ax.tick_params(labelsize=8)
        ax.tricontour(tri, vv, levels=lv, colors="black", linewidths=0.5, zorder=2)
        return
    thr = 0.5 * float(lv[-1])
    cs = ax.tricontour(tri, vv, levels=lv, colors="black", linewidths=0.9, zorder=2,
                       linestyles=["dashed" if x < thr else "solid" for x in lv])
    try:
        ax.clabel(cs, fontsize=7, fmt=QUANT[q][2].replace("{:", "%").replace("}", ""), inline=True)
    except Exception:
        pass


def fig_profiles(tab, size_px=(980, 760), opts=None, which=("dv", "avv")):
    """Fig. 17 of the paper: Delta-V and AVV against height AGL, one symbol color per time period
    ('After HHMM UTC', periods of period_min minutes from the first observation's period start), and for Delta-V a
    least-squares line per period (Delta-V as a linear function of height)."""
    o = dict(DEFAULTS)
    o.update(opts or {})
    fig = _new_fig(size_px)
    period = max(1.0, float(o["period_min"]))
    t = tab["tmin"]
    k = np.floor((t - (np.nanmin(t) if len(t) else 0.0)) / period).astype(int) if len(t) else np.array([], int)
    marks = [("s", "#1f1f9e"), ("^", "#d62728"), ("o", "#2ca02c"), ("D", "#ff7f0e"), ("v", "#9467bd"), ("P", "#17becf")]
    with _rc():
        axes = np.atleast_1d(fig.subplots(len(which), 1))
        zl = _zlim(tab)
        for ax, q in zip(axes, which):
            for j in sorted(set(k.tolist())):
                m = marks[j % len(marks)]
                sel = k == j
                t0 = tab["ref"] + (np.nanmin(t) + j * period) * 60.0
                ax.plot(tab[q][sel], tab["z"][sel], ls="none", marker=m[0], ms=4.5, color=m[1], mec="none",
                        label=f"After {_hhmm(t0)} UTC")
                if q == "dv" and sel.sum() >= 3 and np.ptp(tab["z"][sel]) > 1.0:
                    b, a = np.polyfit(tab["z"][sel], tab[q][sel], 1)
                    zs = np.array([tab["z"][sel].min(), tab["z"][sel].max()])
                    ax.plot(a + b * zs, zs, color="black", lw=1.6, zorder=6)
            ax.set_ylim(*zl)
            ax.set_xlim(left=0)
            ax.grid(axis="y", color="#888888", lw=0.6)
            ax.set_axisbelow(True)
            ax.set_title(QUANT[q][0].replace("Across Couplet", "Across Couplet vs. Height AGL"), fontsize=10.5, pad=24, **_FONT)
            ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=6, frameon=False,
                      prop={"family": _FONT["family"], "size": 8.5}, handletextpad=0.2, columnspacing=1.0)
            _style_axes(ax, QUANT[q][1], "Height AGL (m)")
        fig.subplots_adjust(left=0.09, right=0.97, top=0.9, bottom=0.08, hspace=0.42)
    return fig
