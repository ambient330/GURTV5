# SPDX-License-Identifier: GPL-2.0-only
# GURT - Copyright (C) the GURT authors.
# This program is free software; you can redistribute it and/or modify it under
# the terms of the GNU General Public License version 2 as published by the
# Free Software Foundation. It is distributed WITHOUT ANY WARRANTY; see the
# file LICENSE for details.
"""GURT-edit: Plots and statistics for objective-analysis output (the stacks `gurt_cli oban` writes), in the look of GURT's
other line plots: Times bold, boxed black axes with outward ticks, black horizontal rules, the legend centered above
the axes, red "^" data lines, bold colorbar label.  Colors and value ranges come from GURT's own field defaults
(Carbone42 for velocity, turbo for magnitudes) when the GUI module can be imported, otherwise from matplotlib.

  read_stack(path)                    .npz / .nc written by oban -> dict(time_s, x_km, y_km, name, z[nt, ny, nx], attrs)
  stack_stats(stack)                  per-time peak outbound / inbound / |V| / couplet and where they are
  plot_map(...), plot_panels(...), plot_series(...), plot_scatter(...), plot_difference(...)  -> matplotlib Figure
  save_figure(fig, path)              png / pdf / svg by extension
"""
import logging
import math
import os

import numpy as np

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

FONT = {"family": ["Times New Roman", "Times", "Liberation Serif", "DejaVu Serif"], "weight": "bold"}
RED = "#d62728"


def field_look(name, vlim=None, cmap=None):
    """(label, vmin, vmax, cmap) for a field name (an '_OBAN' suffix is ignored), from GURT's defaults."""
    base = str(name)
    for suf in ("_OBAN", "-OBAN"):
        if base.endswith(suf):
            base = base[: -len(suf)]
    label, lo, hi, cm = f"{base} (m/s)", -84.0, 84.0, "Carbone42"
    wind = {"WSPD": ("Wind speed (m/s)", 0.0, 80.0, "YlOrRd"), "VT": ("Tangential wind (m/s)", -80.0, 80.0, "Carbone42"),
            "U": ("Eastward wind (m/s)", -80.0, 80.0, "Carbone42"), "V": ("Northward wind (m/s)", -80.0, 80.0, "Carbone42"),
            "VORT": ("Vertical vorticity (1/s)", -1.0, 1.0, "Carbone42"), "DIV": ("Divergence (1/s)", -1.0, 1.0, "Carbone42")}
    if base in wind:
        label, lo, hi, cm = wind[base]
        if vlim:
            lo, hi = float(vlim[0]), float(vlim[1])
        import matplotlib.pyplot as plt
        return label, lo, hi, plt.get_cmap({"Carbone42": "RdBu_r"}.get(cmap or cm, cmap or cm)) if isinstance(cmap or cm, str) else (cmap or cm)
    try:
        from gurt_gui import FIELD_DEFAULTS, resolve_cmap          # the GUI module: needs vispy and tkinter
        d = FIELD_DEFAULTS.get(base)
        if d:
            label, lo, hi, cm = d[0], d[1], d[2], d[3]
        resolve = resolve_cmap
    except Exception:
        d = None
        import matplotlib.pyplot as plt
        resolve = lambda c: plt.get_cmap({"Carbone42": "RdBu_r"}.get(c, c)) if isinstance(c, str) else c
    if vlim:
        lo, hi = float(vlim[0]), float(vlim[1])
    return label, lo, hi, resolve(cmap or cm)


def _mpl():
    import matplotlib
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    return Figure, FigureCanvasAgg


def new_figure(w=9.0, h=4.6, dpi=100):
    Figure, Canvas = _mpl()
    fig = Figure(figsize=(w, h), dpi=dpi)
    fig.patch.set_facecolor("white")
    Canvas(fig)
    return fig


def style_axes(ax, xlabel=None, ylabel=None, title=None, hrules=False, legend=False, ncol=3, details=""):
    ax.set_facecolor("white")
    for sp in ax.spines.values():
        sp.set_color("black"); sp.set_linewidth(1.0)
    ax.grid(False)
    if hrules:
        ax.yaxis.grid(True, color="black", linewidth=0.8)
        ax.set_axisbelow(True)
    ax.tick_params(axis="both", direction="out", length=4, width=1.0, labelsize=8.5, colors="black")
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_fontfamily(FONT["family"]); lab.set_fontweight("bold")
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=9, **FONT)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9, **FONT)
    if legend:
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=ncol, frameon=False,
                  prop={"family": FONT["family"], "weight": "bold", "size": 9}, handlelength=1.8, columnspacing=2.5)
    if title:
        ax.set_title(title, fontsize=10.5, pad=24 if legend else 8, **FONT)
    if details:
        ax.text(0.99, 0.02, details, transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color="black",
                bbox=dict(facecolor="white", edgecolor="none", pad=1.5), **FONT)


def style_colorbar(cb, label):
    cb.set_label(label, fontsize=9, **FONT)
    cb.ax.tick_params(labelsize=8.5, direction="out", length=3, width=1.0)
    for lab in cb.ax.get_yticklabels():
        lab.set_fontfamily(FONT["family"]); lab.set_fontweight("bold")
    cb.outline.set_edgecolor("black")


def read_stack(path):
    """Read an oban output stack (.npz or .nc)."""
    if str(path).lower().endswith(".nc"):
        import netCDF4
        with netCDF4.Dataset(path) as nc:
            name = next(k for k, v in nc.variables.items() if v.ndim == 3)
            z = np.ma.filled(np.ma.asarray(nc[name][:], float), np.nan)
            return {"time_s": np.asarray(nc["time"][:], float), "x_km": np.asarray(nc["x"][:], float),
                    "y_km": np.asarray(nc["y"][:], float), "name": name, "z": z,
                    "attrs": {a: nc.getncattr(a) for a in nc.ncattrs()}}
    d = np.load(path, allow_pickle=False)
    name = next(k for k in d.files if d[k].ndim == 3)
    return {"time_s": d["time_s"], "x_km": d["x_km"], "y_km": d["y_km"], "name": name, "z": np.asarray(d[name], float),
            "attrs": {k[5:]: d[k].item() if d[k].ndim == 0 else d[k] for k in d.files if k.startswith("attr_")}}


def stack_stats(stack):
    """Per time: strongest outbound (max) and inbound (min) analyzed Vr, peak |Vr|, couplet (max - min) and
    (max - min)/2, with the positions of the two extremes (km east / north of the radar) and the valid area."""
    z, xs, ys, ts = stack["z"], stack["x_km"], stack["y_km"], stack["time_s"]
    dx = float(np.median(np.diff(xs))) if len(xs) > 1 else 0.0
    dy = float(np.median(np.diff(ys))) if len(ys) > 1 else 0.0
    rows = []
    for k, t in enumerate(ts):
        a = z[k]
        ok = np.isfinite(a)
        if not ok.any():
            rows.append({"time_s": float(t), "vmax": np.nan, "vmin": np.nan, "absmax": np.nan, "couplet": np.nan,
                         "vrot": np.nan, "x_max": np.nan, "y_max": np.nan, "x_min": np.nan, "y_min": np.nan,
                         "area_km2": 0.0})
            continue
        jm = np.unravel_index(np.nanargmax(np.where(ok, a, -np.inf)), a.shape)
        jn = np.unravel_index(np.nanargmin(np.where(ok, a, np.inf)), a.shape)
        vmax, vmin = float(a[jm]), float(a[jn])
        rows.append({"time_s": float(t), "vmax": vmax, "vmin": vmin, "absmax": max(abs(vmax), abs(vmin)),
                     "couplet": vmax - vmin, "vrot": 0.5 * (vmax - vmin), "x_max": float(xs[jm[1]]), "y_max": float(ys[jm[0]]),
                     "x_min": float(xs[jn[1]]), "y_min": float(ys[jn[0]]), "area_km2": float(ok.sum() * abs(dx * dy))})
    return rows


def write_stats_csv(stack, path):
    import csv
    rows = stack_stats(stack)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        cols = ["time_s", "vmax", "vmin", "absmax", "couplet", "vrot", "x_max", "y_max", "x_min", "y_min", "area_km2"]
        w.writerow(["Time(s)", "MaxOutbound(m/s)", "MaxInbound(m/s)", "PeakAbs(m/s)", "Couplet(m/s)", "Vrot=(max-min)/2(m/s)",
                    "xMax(km)", "yMax(km)", "xMin(km)", "yMin(km)", "ValidArea(km2)"])
        for r in rows:
            w.writerow([f"{r[c]:.4f}" if c != "time_s" else f"{r[c]:.3f}" for c in cols])
    return path


def _extent(stack):
    xs, ys = stack["x_km"], stack["y_km"]
    dx = float(np.median(np.diff(xs))) if len(xs) > 1 else 0.0
    dy = float(np.median(np.diff(ys))) if len(ys) > 1 else 0.0
    return [xs[0] - dx / 2, xs[-1] + dx / 2, ys[0] - dy / 2, ys[-1] + dy / 2]


def _show(ax, a, ext, cmap, lo, hi):
    return ax.imshow(np.ma.masked_invalid(a), origin="lower", extent=ext, cmap=cmap, vmin=lo, vmax=hi, aspect="equal",
                     interpolation="nearest")


def _tlabel(t, attrs=None):
    return f"t = {t:.1f} s"


def draw_vectors(ax, vectors, index, ext=None):
    """Wind vectors on a map axis.  `vectors` = dict(u=<stack of U>, v=<stack of V>, style='arrow'|'barb',
    spacing_km=None (auto, about 22 across), color='black', ref=60 (m/s for the arrow key), size=1 (scales the arrow / barb length))."""
    from edit import vectors as vec
    su, sv = vectors["u"], vectors["v"]
    if "time_s" in vectors:
        k = int(np.argmin(np.abs(np.asarray(su["time_s"], float) - float(vectors["time_s"]))))
    else:
        k = min(index, len(su["time_s"]) - 1)
    sp = vectors.get("spacing_km") or vec.auto_spacing(su["x_km"], su["y_km"])
    x, y, u, v = vec.subsample(su["x_km"], su["y_km"], su["z"][k], sv["z"][k], sp)
    style = vectors.get("style", "arrow")
    ref = float(vectors.get("ref", 60.0))
    size = float(vectors.get("size", 1.0))
    seg = vec.vector_segments(style, x, y, u, v, sp * size, ref)
    col = vectors.get("color", "black")
    if len(seg):
        from matplotlib.collections import LineCollection
        ax.add_collection(LineCollection(seg, colors="white", linewidths=2.6 * min(size, 1.0) ** 0.5, zorder=3, capstyle="round"))
        ax.add_collection(LineCollection(seg, colors=col, linewidths=1.1 * min(size, 1.0) ** 0.5, zorder=4, capstyle="round"))
    if ext is not None:
        ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3])
    note = ("barbs: knots (flag 50, bar 10, half 5)" if style == "barb" else f"arrow length: {ref:.0f} m/s = {1.6 * sp * size:.2f} km")
    ax.text(0.01, 0.01, note, transform=ax.transAxes, fontsize=7, ha="left", va="bottom", zorder=5,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.75))


def plot_map(stack, index=0, vlim=None, cmap=None, track=None, title=None, rings_km=None, vectors=None):
    """One analyzed grid as a map (km east / north of the radar) with a colorbar; `track` = (x_km[], y_km[]) is drawn
    as a white line with red triangles.  `vectors` (see draw_vectors) adds wind arrows or barbs from a U / V stack
    pair on the same grid, taken at this time."""
    label, lo, hi, cm = field_look(stack["name"], vlim, cmap)
    fig = new_figure(7.6, 6.4)
    ax = fig.subplots(1, 1)
    ext = _extent(stack)
    im = _show(ax, stack["z"][index], ext, cm, lo, hi)
    if track is not None and len(track[0]):
        ax.plot(track[0], track[1], color="white", linewidth=1.0, marker="^", markersize=3.5, markerfacecolor=RED,
                markeredgecolor="black", markeredgewidth=0.4)
        ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3])
    if vectors is not None:
        v2 = dict(vectors, time_s=float(stack["time_s"][index]))
        draw_vectors(ax, v2, index, ext)
    cb = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.045)
    style_colorbar(cb, label)
    style_axes(ax, "East of radar (km)", "North of radar (km)",
               title or f"Objective analysis of {stack['name'].replace('_OBAN', '')}, {_tlabel(stack['time_s'][index])}")
    fig.subplots_adjust(left=0.10, right=0.93, top=0.93, bottom=0.09)
    return fig


def plot_panels(stack, indices=None, ncols=3, vlim=None, cmap=None, title=None):
    """Several times side by side with one shared colorbar."""
    n = len(stack["time_s"])
    idx = list(range(n)) if indices is None else list(indices)
    if len(idx) > 12:
        idx = [idx[int(round(i))] for i in np.linspace(0, len(idx) - 1, 12)]
    label, lo, hi, cm = field_look(stack["name"], vlim, cmap)
    nc = min(ncols, len(idx)); nr = int(math.ceil(len(idx) / nc))
    ext = _extent(stack)
    asp = (ext[3] - ext[2]) / max(ext[1] - ext[0], 1e-9)
    fig = new_figure(3.3 * nc + 1.1, 3.3 * nr * max(asp, 0.5) + 1.0)
    axes = np.atleast_1d(fig.subplots(nr, nc, squeeze=False)).ravel()
    im = None
    for k, ax in zip(idx, axes):
        im = _show(ax, stack["z"][k], ext, cm, lo, hi)
        style_axes(ax, None, None, _tlabel(stack["time_s"][k]))
        ax.title.set_fontsize(9)
    for ax in axes[len(idx):]:
        ax.axis("off")
    for i, ax in enumerate(axes[: len(idx)]):
        if i % nc:
            ax.set_yticklabels([])
        if i < len(idx) - nc:
            ax.set_xticklabels([])
    fig.subplots_adjust(left=0.07, right=0.88, top=0.92 if not title else 0.88, bottom=0.08, wspace=0.08, hspace=0.18)
    cax = fig.add_axes([0.90, 0.12, 0.02, 0.76])
    style_colorbar(fig.colorbar(im, cax=cax), label)
    fig.text(0.47, 0.01, "East of radar (km)", ha="center", fontsize=9, **FONT)
    fig.text(0.012, 0.5, "North of radar (km)", va="center", rotation=90, fontsize=9, **FONT)
    if title:
        fig.suptitle(title, fontsize=10.5, **FONT)
    return fig


def plot_series(stack, title=None, extra=None):
    """Peak outbound / inbound analyzed Vr and the couplet against time, TURT-style (horizontal rules, legend above,
    red '^' for the couplet).  `extra` = optional {label: (times, values)} drawn dashed (e.g. the raw scan peaks)."""
    rows = stack_stats(stack)
    t = np.array([r["time_s"] for r in rows])
    fig = new_figure(9.0, 5.6)
    a1, a2 = fig.subplots(2, 1, sharex=True)
    a1.plot(t, [r["vmax"] for r in rows], color="black", marker="o", markersize=3.5, linewidth=1.2, label="Max outbound")
    a1.plot(t, [r["vmin"] for r in rows], color="#1f4fd8", marker="o", markersize=3.5, linewidth=1.2, label="Max inbound")
    for lab, (tt, vv) in (extra or {}).items():
        a1.plot(tt, vv, color="gray", linestyle="--", marker="s", markersize=3, linewidth=1.0, label=lab)
    a2.plot(t, [r["couplet"] for r in rows], color=RED, marker="^", markersize=4.5, linewidth=1.4, label="Couplet (max − min)")
    a2.plot(t, [r["absmax"] for r in rows], color="black", marker="v", markersize=4, linewidth=1.0, linestyle=":", label="Peak |Vr|")
    style_axes(a1, None, "Analyzed Vr (m/s)", title or f"Objective analysis of {stack['name'].replace('_OBAN', '')}",
               hrules=True, legend=True, ncol=3)
    style_axes(a2, "Time (s)", "Couplet / peak (m/s)", None, hrules=True, legend=True, ncol=2)
    a2.set_title("")
    fig.subplots_adjust(left=0.09, right=0.97, top=0.86, bottom=0.10, hspace=0.55)
    return fig


def plot_scatter(pred, true, title="Interpolated vs. observed", unit="m/s", lim=None):
    """Predicted against real analyzed values (grid points valid in both) with the 1:1 line and statistics."""
    p, q = np.asarray(pred, float).ravel(), np.asarray(true, float).ravel()
    m = np.isfinite(p) & np.isfinite(q)
    if not m.any():
        raise ValueError("no overlapping valid values to plot")
    p, q = p[m], q[m]
    d = p - q
    fig = new_figure(5.6, 5.4)
    ax = fig.subplots(1, 1)
    lo = lim[0] if lim else float(min(p.min(), q.min())); hi = lim[1] if lim else float(max(p.max(), q.max()))
    pad = 0.04 * (hi - lo)
    if len(p) > 20000:
        sel = np.random.default_rng(0).choice(len(p), 20000, replace=False)
        ps, qs = p[sel], q[sel]
    else:
        ps, qs = p, q
    ax.scatter(qs, ps, s=3, color="black", alpha=0.35, linewidths=0)
    ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=RED, linewidth=1.3)
    ax.set_xlim(lo - pad, hi + pad); ax.set_ylim(lo - pad, hi + pad); ax.set_aspect("equal")
    r = float(np.corrcoef(p, q)[0, 1]) if len(p) > 2 else float("nan")
    style_axes(ax, f"Observed ({unit})", f"Interpolated ({unit})", title, hrules=True,
               details=f"n = {len(p)}   RMSE {np.sqrt(np.mean(d ** 2)):.2f}   bias {np.mean(d):+.2f}   r {r:.3f}")
    fig.subplots_adjust(left=0.13, right=0.96, top=0.92, bottom=0.11)
    return fig


def plot_difference(stack_a, stack_b, index=0, vlim=None, title=None):
    """Map of A - B on the common grid (e.g. interpolated minus observed) with a symmetric diverging colorbar."""
    if stack_a["z"].shape[1:] != stack_b["z"].shape[1:]:
        raise ValueError("the two stacks are on different grids")
    d = stack_a["z"][index] - stack_b["z"][index]
    mx = float(np.nanmax(np.abs(d))) if np.isfinite(d).any() else 1.0
    lim = abs(vlim[1]) if vlim else max(mx, 1.0)
    fig = new_figure(7.6, 6.4)
    ax = fig.subplots(1, 1)
    im = _show(ax, d, _extent(stack_a), "RdBu_r", -lim, lim)
    style_colorbar(fig.colorbar(im, ax=ax, pad=0.02, fraction=0.045), "Difference (m/s)")
    style_axes(ax, "East of radar (km)", "North of radar (km)", title or "Difference")
    fig.subplots_adjust(left=0.10, right=0.93, top=0.93, bottom=0.09)
    return fig


def save_figure(fig, path, dpi=200):
    """Save by extension. If this build lacks the PDF / SVG writer (a packaged exe built without it), the plot is
    written as PNG next to it instead, with a note, and the PNG path is returned."""
    try:
        fig.savefig(path, dpi=dpi, facecolor="white")
    except ImportError:
        root, ext = os.path.splitext(str(path))
        if ext.lower() == ".png":
            raise
        alt = root + ".png"
        print(f"note: this build cannot write {ext} files; wrote {os.path.basename(alt)} instead")
        fig.savefig(alt, dpi=dpi, facecolor="white")
        return alt
    return path


def gif_indices(times, step_s=None, max_frames=200, t_from=None, t_to=None):
    """Which times of a stack go into a GIF: those inside [t_from, t_to], every step_s seconds if given (the nearest
    stored time to each), then thinned evenly to at most max_frames. Returns (indices, note or '')."""
    times = np.asarray(times, float)
    idx = np.nonzero((times >= (-np.inf if t_from is None else t_from)) & (times <= (np.inf if t_to is None else t_to)))[0]
    if len(idx) and step_s and step_s > 0:
        tg = np.arange(times[idx[0]], times[idx[-1]] + 1e-9, step_s)
        idx = np.unique([idx[int(np.argmin(np.abs(times[idx] - t)))] for t in tg])
    note = ""
    if max_frames and len(idx) > max_frames:
        keep = np.unique(np.round(np.linspace(0, len(idx) - 1, int(max_frames))).astype(int))
        note = f"{len(idx)} times in range; using {len(keep)} evenly spaced frames (change with --gif-step or --gif-max-frames)"
        idx = idx[keep]
    return [int(k) for k in idx], note


def make_gif(stack, path, vlim=None, cmap=None, track=None, fps=4.0, dpi=100, hold_last_s=1.0, indices=None,
             step_s=None, max_frames=200, t_from=None, t_to=None, progress=True, vectors=None):
    """Animated GIF of the analyzed field over time: one plot_map frame per time (same colors and range in every
    frame, so the colors are comparable), looping.  fps = frames per second; the last frame is held hold_last_s
    longer.  A long stack is thinned to `max_frames` frames (and/or every `step_s` seconds, within t_from..t_to)
    because every frame is a full figure.  Returns the path."""
    from PIL import Image
    if indices is None:
        idx, note = gif_indices(stack["time_s"], step_s, max_frames, t_from, t_to)
        if note and progress:
            print(note, flush=True)
    else:
        idx = list(indices)
    if len(idx) < 2:
        raise ValueError("a GIF needs at least two times in the stack (and in --gif-from/--gif-to)")
    pal = []
    for n, i in enumerate(idx):
        fig = plot_map(stack, i, vlim, cmap, track, vectors=vectors)
        fig.set_dpi(dpi)
        fig.canvas.draw()
        a = np.asarray(fig.canvas.buffer_rgba())
        pal.append(Image.fromarray(a[:, :, :3].copy()).convert("P", palette=Image.ADAPTIVE, colors=256))   # one at a time: RGB frames would not fit in memory
        fig.clear()
        if progress and (n + 1) % 20 == 0:
            print(f"  gif frame {n + 1}/{len(idx)}", flush=True)
    dur = max(20, int(round(1000.0 / max(fps, 0.1))))
    durs = [dur] * len(pal)
    durs[-1] += int(round(hold_last_s * 1000))
    pal[0].save(path, save_all=True, append_images=pal[1:], duration=durs, loop=0, optimize=False, disposal=1)
    return path


def read_maxwind_csv(path):
    """The CSV written by `oban` (`<field>_OBAN_maxwind.csv`) -> dict(t, v, x, y, peaks=[(window_s, t, value)])."""
    import csv
    T, W = [], []
    with open(path, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["Kind"] == "time":
                T.append((float(r["Time(s)"]), float(r["Max(m/s)"]), float(r["x(km)"]), float(r["y(km)"])))
            elif r["Kind"] == "window":
                W.append((float(r["Window(s)"]), float(r["Time(s)"]), float(r["Max(m/s)"])))
    if not T:
        raise ValueError(f"{path}: no 'time' rows; is this an oban maxwind CSV?")
    a = np.array(T)
    return {"t": a[:, 0], "v": a[:, 1], "x": a[:, 2], "y": a[:, 3], "peaks": W, "curves": {}}


def maxwind_from_stack(stack, windows=(1.0, 2.0, 3.0, 5.0)):
    """Same content as read_maxwind_csv, computed from a stack, with a curve for every averaging window."""
    from edit import oban
    grid = (float(stack["x_km"][0]), float(stack["y_km"][0]), float(np.median(np.diff(stack["x_km"]))),
            float(np.median(np.diff(stack["y_km"]))), len(stack["x_km"]), len(stack["y_km"]))
    t, v, x, y = oban.max_mean_series(stack["z"], stack["time_s"], grid, 0.0)
    curves = {}
    for w in windows:
        _, vw, _, _ = oban.max_mean_series(stack["z"], stack["time_s"], grid, float(w))
        if np.isfinite(vw).any():
            curves[f"{w:g}-s mean"] = vw
    peaks = [(0.0, float(t[np.nanargmax(v)]), float(np.nanmax(v)))] if np.isfinite(v).any() else []
    for w, vw in zip([float(k.split("-")[0]) for k in curves], curves.values()):
        peaks.append((w, float(t[np.nanargmax(vw)]), float(np.nanmax(vw))))
    return {"t": t, "v": v, "x": x, "y": y, "peaks": peaks, "curves": curves}


def swath_field(stack):
    """Per grid point, the value of largest magnitude over all times (signed for velocity, plain maximum for speed)."""
    z = np.asarray(stack["z"], float)
    mag = np.where(np.isfinite(z), np.abs(z), -1.0)
    k = np.argmax(mag, axis=0)
    out = np.take_along_axis(z, k[None], 0)[0]
    out[~np.isfinite(z).any(axis=0)] = np.nan
    return out, k


def plot_swath(stack, vlim=None, cmap=None, track=None, title=None):
    """All the analyzes of a stack on one map: at every grid point the value of largest magnitude over time (a peak-wind
    swath).  The strongest inbound and outbound point of each time is marked and numbered by time, so a set of 2-s means
    reads as one track."""
    label, lo, hi, cm = field_look(stack["name"], vlim, cmap)
    sw, _ = swath_field(stack)
    fig = new_figure(8.2, 6.4)
    ax = fig.subplots(1, 1)
    ext = _extent(stack)
    im = _show(ax, sw, ext, cm, lo, hi)
    rows = stack_stats(stack)
    for r in rows:
        if not np.isfinite(r["vmax"]):
            continue
        ax.plot(r["x_min"], r["y_min"], "o", color="#1f4fd8", markeredgecolor="white", markersize=4.5, markeredgewidth=0.6)
        ax.plot(r["x_max"], r["y_max"], "o", color="black", markeredgecolor="white", markersize=4.5, markeredgewidth=0.6)
        ax.annotate(f"{r['time_s']:.0f} s", (r["x_max"], r["y_max"]), fontsize=7, ha="left", va="bottom",
                    xytext=(5, 5), textcoords="offset points", color="black",
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.7))
    if track is not None and len(track[0]):
        ax.plot(track[0], track[1], color="white", linewidth=1.0, marker="^", markersize=3.5, markerfacecolor=RED,
                markeredgecolor="black", markeredgewidth=0.4)
    ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3])
    style_colorbar(fig.colorbar(im, ax=ax, pad=0.02, fraction=0.045), label + " (peak over time)")
    style_axes(ax, "East of radar (km)", "North of radar (km)",
               title or f"Peak swath of {stack['name'].replace('_OBAN', '')}, {len(rows)} analyzes, "
                        f"t = {stack['time_s'][0]:.0f}-{stack['time_s'][-1]:.0f} s")
    fig.subplots_adjust(left=0.10, right=0.93, top=0.93, bottom=0.09)
    return fig


def plot_maxwind(data, title="Maximum wind", ylabel="Maximum wind (m/s)"):
    """Maximum on the grid against time (instantaneous, and running means when `curves` is given) with a red '^' at
    the overall peak, and the position of that maximum underneath."""
    fig = new_figure(9.0, 6.4)
    a1, a2 = fig.subplots(2, 1, sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    t = data["t"]
    a1.plot(t, data["v"], color="black", lw=1.3, label="instantaneous")
    styles = ["--", "-.", ":", (0, (5, 1))]
    grays = ["0.25", "0.4", "0.5", "0.6"]
    for k, (lab, v) in enumerate(data.get("curves", {}).items()):
        a1.plot(t, v, color=grays[k % 4], lw=1.1, ls=styles[k % 4], label=lab)
    pk = [p for p in data["peaks"] if np.isfinite(p[2])]
    if pk:
        best = max(pk, key=lambda p: p[2])
        a1.plot([best[1]], [best[2]], "^", color="red", ms=7, label=f"peak {best[2]:.1f} m/s at t = {best[1]:.1f} s")
    ncol = min(3, 1 + len(data.get("curves", {})) + (1 if pk else 0))
    style_axes(a1, ylabel=ylabel, title=title, hrules=True, legend=True, ncol=ncol)
    a2.plot(t, data["x"], color="black", lw=1.1, label="x (km east)")
    a2.plot(t, data["y"], color="0.45", lw=1.1, ls="--", label="y (km north)")
    style_axes(a2, xlabel="Time (s)", ylabel="Position of max (km)", hrules=True, legend=True, ncol=2)
    return fig


def make_plots(stack, out_dir, kinds=("series", "panels", "map", "swath"), vlim=None, cmap=None, fmt="png", track=None, vectors=None):
    """The standard set for a stack, written to out_dir; returns the paths."""
    os.makedirs(out_dir, exist_ok=True)
    base = stack["name"]
    out = []
    for k in kinds:
        if k == "series" and len(stack["time_s"]) > 1:
            out.append(save_figure(plot_series(stack), os.path.join(out_dir, f"{base}_series.{fmt}")))
        elif k == "panels" and len(stack["time_s"]) > 1:
            out.append(save_figure(plot_panels(stack, vlim=vlim, cmap=cmap), os.path.join(out_dir, f"{base}_panels.{fmt}")))
        elif k == "gif":
            out.append(make_gif(stack, os.path.join(out_dir, f"{base}.gif"), vlim, cmap, track, vectors=vectors))
        elif k == "maxwind" and len(stack["time_s"]) > 1:
            wsp = base.startswith("WSPD")
            out.append(save_figure(plot_maxwind(maxwind_from_stack(stack), f"{base}: maximum on the grid vs. time",
                                                "Maximum wind speed (m/s)" if wsp else "Maximum |Vr| (m/s)"),
                                   os.path.join(out_dir, f"{base}_maxwind.{fmt}")))
        elif k == "swath" and len(stack["time_s"]) > 1:
            out.append(save_figure(plot_swath(stack, vlim, cmap, track), os.path.join(out_dir, f"{base}_swath.{fmt}")))
        elif k == "map":
            rows = stack_stats(stack)
            kbest = int(np.nanargmax([r["couplet"] if np.isfinite(r["couplet"]) else -1 for r in rows]))
            out.append(save_figure(plot_map(stack, kbest, vlim, cmap, track, vectors=vectors), os.path.join(out_dir, f"{base}_map_t{stack['time_s'][kbest]:.1f}s.{fmt}")))
    return out
