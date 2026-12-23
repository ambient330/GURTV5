# SPDX-License-Identifier: GPL-2.0-only
"""GURT-edit: Plots of a VAD profile (edit/vad.py): wind, components, divergence, deformation, harmonic amplitudes, fit quality.
Works on the rows vad.vad_profile returns, or on a VAD CSV written by vad.vad_to_csv (read_vad_csv)."""
import csv
import io

import numpy as np

_CSV_KEYS = {"Range(km)": "range_km", "NumSamp": "n", "NumRejected": "n_rej", "MaxGap(deg)": "max_gap_deg",
             "FitRMS(m/s)": "rms", "WindSpeed(m/s)": "speed", "WindFrom(deg)": "dir_from", "U(m/s)": "u",
             "V(m/s)": "v", "Divergence(1/s)": "div", "Deformation(1/s)": "deform",
             "DilatationAxis(deg)": "deform_axis", "MeanRadialVel(m/s)": "a0"}
C1, C2, C3, GRID = "#1f77b4", "#d55e00", "#009e73", "#dddddd"


def read_vad_csv(path):
    """Rows (list of dicts, same keys as vad.vad_profile) from a CSV written by vad.vad_to_csv."""
    rows = []
    with open(path, newline="") as fh:
        for rec in csv.DictReader(fh):
            r = {}
            for head, key in _CSV_KEYS.items():
                if head in rec and rec[head] not in (None, ""):
                    r[key] = float(rec[head])
            for k in ("n", "n_rej"):
                if k in r:
                    r[k] = int(r[k])
            amps = []
            k = 1
            while f"Amp{k}(m/s)" in rec:
                amps.append(float(rec[f"Amp{k}(m/s)"]))
                k += 1
            r["amp"] = amps
            if "range_km" not in r:
                raise ValueError("Not a VAD CSV (no Range(km) column).")
            rows.append(r)
    if not rows:
        raise ValueError("The CSV has no rows.")
    return rows


def _col(rows, key):
    return np.array([float(r.get(key, np.nan)) for r in rows])


def _break_wrap(x, y, period):
    """Insert NaN where y jumps by more than half a period, so a wrapping angle does not draw a line across the plot."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    jump = np.nonzero(np.abs(np.diff(y)) > period / 2.0)[0] + 1
    return np.insert(x, jump, np.nan), np.insert(y, jump, np.nan)


def _style(ax, ylabel, xlabel=None):
    ax.set_ylabel(ylabel, fontsize=9)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=9)
    ax.grid(True, color=GRID, lw=0.7)
    ax.tick_params(labelsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def vad_figure(rows, title="VAD analysis", size=(11.0, 8.6)):
    """Matplotlib Figure with six panels sharing the range axis."""
    from matplotlib.figure import Figure
    fig = Figure(figsize=size, dpi=100, facecolor="white")
    axs = fig.subplots(3, 2, sharex=True)
    r = _col(rows, "range_km")

    # 1 wind speed and the direction it blows from
    ax = axs[0, 0]
    ax.plot(r, _col(rows, "speed"), color=C1, lw=1.6)
    _style(ax, "Wind speed (m/s)")
    ax.yaxis.label.set_color(C1)
    tw = ax.twinx()
    x, y = _break_wrap(r, _col(rows, "dir_from"), 360.0)
    tw.plot(x, y, color=C2, lw=1.2, marker=".", ms=3)
    tw.set_ylim(0, 360)
    tw.set_yticks(range(0, 361, 90))
    tw.set_ylabel("Wind from (deg)", fontsize=9, color=C2)
    tw.tick_params(labelsize=8)
    ax.set_title("Mean wind on the ring", fontsize=10, loc="left")

    # 2 components
    ax = axs[0, 1]
    ax.plot(r, _col(rows, "u"), color=C1, lw=1.6, label="u (east)")
    ax.plot(r, _col(rows, "v"), color=C2, lw=1.6, label="v (north)")
    ax.axhline(0, color="#888888", lw=0.8)
    _style(ax, "Wind component (m/s)")
    ax.legend(fontsize=8, frameon=False)
    ax.set_title("Wind components", fontsize=10, loc="left")

    # 3 divergence
    ax = axs[1, 0]
    ax.plot(r, _col(rows, "div"), color=C1, lw=1.6)
    ax.axhline(0, color="#888888", lw=0.8)
    _style(ax, "Divergence (1/s)")
    ax.set_title("Divergence", fontsize=10, loc="left")

    # 4 deformation and axis of dilatation
    ax = axs[1, 1]
    ax.plot(r, _col(rows, "deform"), color=C1, lw=1.6)
    _style(ax, "Deformation (1/s)")
    ax.yaxis.label.set_color(C1)
    tw = ax.twinx()
    x, y = _break_wrap(r, _col(rows, "deform_axis"), 180.0)
    tw.plot(x, y, color=C2, lw=0, marker=".", ms=4)
    tw.set_ylim(0, 180)
    tw.set_yticks([0, 45, 90, 135, 180])
    tw.set_ylabel("Axis of dilatation (deg)", fontsize=9, color=C2)
    tw.tick_params(labelsize=8)
    ax.set_title("Deformation", fontsize=10, loc="left")

    # 5 harmonic amplitudes
    ax = axs[2, 0]
    nw = max((len(q.get("amp", [])) for q in rows), default=0)
    for k, col in zip(range(nw), (C1, C2, C3, "#cc79a7", "#e69f00", "#56b4e9")):
        ax.plot(r, [q["amp"][k] if k < len(q.get("amp", [])) else np.nan for q in rows], color=col, lw=1.4,
                label=f"k = {k + 1}")
    _style(ax, "Harmonic amplitude (m/s)", "Range (km)")
    ax.legend(fontsize=8, frameon=False, ncol=min(nw, 3))
    ax.set_title("Amplitude of each harmonic", fontsize=10, loc="left")

    # 6 fit quality
    ax = axs[2, 1]
    ax.plot(r, _col(rows, "rms"), color=C1, lw=1.6)
    _style(ax, "Fit RMS (m/s)", "Range (km)")
    ax.yaxis.label.set_color(C1)
    tw = ax.twinx()
    tw.plot(r, _col(rows, "max_gap_deg"), color=C2, lw=1.2, drawstyle="steps-mid")
    tw.set_ylabel("Largest azimuth gap (deg)", fontsize=9, color=C2)
    tw.tick_params(labelsize=8)
    ax.set_title("Fit quality", fontsize=10, loc="left")

    fig.suptitle(title, fontsize=12, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    return fig


def vad_png(rows, title="VAD analysis", size=(11.0, 8.6), dpi=100):
    """PNG bytes of vad_figure."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig = vad_figure(rows, title, size)
    FigureCanvasAgg(fig)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor="white")
    return buf.getvalue()
