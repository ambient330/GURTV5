# SPDX-License-Identifier: GPL-2.0-only
# GURT - Copyright (C) the GURT authors.
# This program is free software; you can redistribute it and/or modify it under
# the terms of the GNU General Public License version 2 as published by the
# Free Software Foundation. It is distributed WITHOUT ANY WARRANTY; see the
# file LICENSE for details.
"""GURT-view: The Taste Test widget: a read-only quantitative probe of the radar data.

Analysis > "Taste Test Widget…" opens the window.  While it is open, **Ctrl+click** on a PPI samples that spot:

  * the value of every field at the gate under the click (the fields on screen, or all with one tick),
  * statistics (n, mean, median, min, max, std, 10th / 90th percentile) over a disc of a chosen radius,
  * a profile along the ray and a profile across azimuth for one field.

Copy puts the table on the clipboard and Save CSV writes it.  The readout never edits data, but the two profile
plots are clickable: **double-click a bin** (a point in either profile) to force-unfold that gate.  The shift is
chosen from the surrounding gates (edit/force_unfold.py), or one fixed step up or down with the Direction box.
Each double-click is one undo step (Ctrl+Z) and, with recording on, one replayable Cookbook step.
The sampling functions are plain numpy so they can be tested without a window.
Scene frame: km, x east, y north, radar at the origin."""
import base64
import csv
import io
import math
import tkinter as tk
from tkinter import filedialog

import numpy as np


def locate(sweep, x_km, y_km):
    """Ray index, gate index, azimuth (deg) and range (km) of the gate under (x_km, y_km); None if outside."""
    r_km = math.hypot(x_km, y_km)
    az = (90.0 - math.degrees(math.atan2(y_km, x_km))) % 360.0
    rng = np.asarray(sweep.ranges, float) / 1000.0
    if rng.size == 0:
        return None
    step = float(np.median(np.diff(rng))) if rng.size > 1 else 0.25
    if r_km > rng[-1] + step or r_km < rng[0] - step:
        return None
    azs = np.asarray(sweep.azimuth, float)
    ai = int(np.argmin(np.abs((azs - az + 180.0) % 360.0 - 180.0)))
    ri = int(np.argmin(np.abs(rng - r_km)))
    return ai, ri, az, r_km


def point_value(sweep, name, ai, ri):
    try:
        v = float(sweep.fields[name][ai, ri])
    except Exception:
        return float("nan")
    return v if np.isfinite(v) else float("nan")


def ray_profile(sweep, name, ai):
    """(range km, values) along ray *ai*."""
    rng = np.asarray(sweep.ranges, float) / 1000.0
    return rng, np.asarray(sweep.fields[name][ai], float)


def az_profile_idx(sweep, name, ri, half_deg=15.0, az0=None):
    """Like az_profile, plus the ray index of every sample: (offsets, values, ray indices)."""
    azs = np.asarray(sweep.azimuth, float)
    d = (azs - (az0 if az0 is not None else azs[0]) + 180.0) % 360.0 - 180.0
    idx = np.nonzero(np.abs(d) <= half_deg)[0]
    idx = idx[np.argsort(d[idx])]
    return d[idx], np.asarray(sweep.fields[name], float)[idx, ri], idx


def nearest_sample(px, py, click_x, click_y, tol=14.0):
    """Index of the sample (pixel positions px, py) closest to the click, or None beyond tol pixels or without finite samples."""
    px, py = np.asarray(px, float), np.asarray(py, float)
    ok = np.isfinite(px) & np.isfinite(py)
    if not ok.any():
        return None
    d = np.where(ok, np.hypot(px - click_x, py - click_y), np.inf)
    i = int(np.argmin(d))
    return i if d[i] <= tol else None


def gate_polygon_km(sweep, ai, gi):
    """Four corners (x, y km) of gate (ai, gi), for recording the edit by position."""
    rng = np.asarray(sweep.ranges, float) / 1000.0
    azs = np.asarray(sweep.azimuth, float)
    dr = float(np.median(np.diff(rng))) if rng.size > 1 else 0.1
    nb = [azs[(ai - 1) % len(azs)], azs[(ai + 1) % len(azs)]]
    da = float(np.mean([abs((a - azs[ai] + 180.0) % 360.0 - 180.0) for a in nb])) if len(azs) > 2 else 1.0
    pts = []
    for r, a in ((rng[gi] - dr / 2, azs[ai] - da / 2), (rng[gi] + dr / 2, azs[ai] - da / 2),
                 (rng[gi] + dr / 2, azs[ai] + da / 2), (rng[gi] - dr / 2, azs[ai] + da / 2)):
        pts.append([round(float(r * math.sin(math.radians(a))), 3), round(float(r * math.cos(math.radians(a))), 3)])
    return pts


def az_profile(sweep, name, ri, half_deg=15.0, az0=None):
    """(azimuth offset deg, values) across azimuth at gate *ri*, within +/- half_deg of az0, sorted by azimuth."""
    azs = np.asarray(sweep.azimuth, float)
    d = (azs - (az0 if az0 is not None else azs[0]) + 180.0) % 360.0 - 180.0
    keep = np.abs(d) <= half_deg
    order = np.argsort(d[keep])
    return d[keep][order], np.asarray(sweep.fields[name], float)[keep, ri][order]


def region_stats(sweep, name, x_km, y_km, radius_km):
    """Statistics of the finite gates within *radius_km* of the point.  radius 0 gives just the gate value."""
    loc = locate(sweep, x_km, y_km)
    empty = {"n": 0, "mean": np.nan, "median": np.nan, "min": np.nan, "max": np.nan, "std": np.nan,
             "p10": np.nan, "p90": np.nan}
    if loc is None:
        return empty
    ai, ri, _az, r_km = loc
    if radius_km <= 0:
        v = point_value(sweep, name, ai, ri)
        return empty if not np.isfinite(v) else {"n": 1, "mean": v, "median": v, "min": v, "max": v,
                                                 "std": 0.0, "p10": v, "p90": v}
    rng = np.asarray(sweep.ranges, float) / 1000.0
    azs = np.asarray(sweep.azimuth, float)
    gi = np.where((rng >= r_km - radius_km) & (rng <= r_km + radius_km))[0]
    if gi.size == 0:
        return empty
    if r_km > radius_km:
        half = math.degrees(math.asin(min(1.0, radius_km / r_km))) + 1.5
        d = (azs - math.degrees(math.atan2(x_km, y_km)) + 180.0) % 360.0 - 180.0
        ki = np.where(np.abs(d) <= half)[0]
    else:
        ki = np.arange(azs.size)
    if ki.size == 0:
        return empty
    a = np.radians(azs[ki])[:, None]
    r = rng[gi][None, :]
    inside = np.hypot(r * np.sin(a) - x_km, r * np.cos(a) - y_km) <= radius_km
    vals = np.asarray(sweep.fields[name], float)[np.ix_(ki, gi)][inside]
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return empty
    return {"n": int(vals.size), "mean": float(vals.mean()), "median": float(np.median(vals)),
            "min": float(vals.min()), "max": float(vals.max()), "std": float(vals.std()),
            "p10": float(np.percentile(vals, 10)), "p90": float(np.percentile(vals, 90))}


_STAT_COLS = ("n", "mean", "median", "min", "max", "std", "p10", "p90")


def taste(sweep, names, x_km, y_km, radius_km=0.0):
    """Everything the widget shows for one click: location plus per-field value and region statistics."""
    loc = locate(sweep, x_km, y_km)
    if loc is None:
        return None
    ai, ri, az, r_km = loc
    rows = []
    for n in names:
        if n in sweep.fields:
            rows.append({"field": n, "value": point_value(sweep, n, ai, ri),
                         **region_stats(sweep, n, x_km, y_km, radius_km)})
    return {"x_km": x_km, "y_km": y_km, "az": az, "range_km": r_km, "ray": ai, "gate": ri,
            "radius_km": radius_km, "rows": rows}


def _fmt(v, n=2):
    if isinstance(v, (int, np.integer)):
        return str(v)
    return f"{v:.{n}f}" if np.isfinite(v) else "NaN"


def to_text(res):
    lines = [f"x {res['x_km']:+.2f} km E   y {res['y_km']:+.2f} km N   r {res['range_km']:.2f} km   "
             f"az {res['az']:.1f} deg   ray {res['ray']}  gate {res['gate']}"]
    if res["radius_km"] > 0:
        lines.append(f"region: disc of radius {res['radius_km']:g} km")
        lines.append(f"{'field':<8}{'gate':>9}" + "".join(f"{c:>9}" for c in _STAT_COLS))
        for r in res["rows"]:
            lines.append(f"{r['field']:<8}{_fmt(r['value']):>9}" + "".join(f"{_fmt(r[c]):>9}" for c in _STAT_COLS))
    else:
        for r in res["rows"]:
            lines.append(f"{r['field']:<8}{_fmt(r['value']):>9}")
    return "\n".join(lines)


def to_csv_rows(res):
    head = ["field", "value", "x_km", "y_km", "range_km", "az_deg", "radius_km"] + list(_STAT_COLS)
    rows = [head]
    for r in res["rows"]:
        rows.append([r["field"], r["value"], res["x_km"], res["y_km"], res["range_km"], res["az"],
                     res["radius_km"]] + [r[c] for c in _STAT_COLS])
    return rows


class TasteTest:
    def __init__(self, app):
        self.app = app
        self.win = None
        self.result = None
        self._pt = None            # (panel, x_km, y_km)
        self._hits = []            # clickable plot data from the last _plot()
        self._forced = []          # (sweep index, field, ray, gate) forced in this window
        self._status = None

    @property
    def is_open(self):
        return self.win is not None and bool(self.win.winfo_exists())

    def open(self):
        if self.is_open:
            self.win.lift()
            return
        w = self.win = tk.Toplevel(self.app)
        w.title("Taste Test")
        w.geometry("640x720")
        top = tk.Frame(w)
        top.pack(fill="x", padx=6, pady=4)
        tk.Label(top, text="Ctrl+click on the radar to taste a spot.", anchor="w").pack(side="left")
        opt = tk.Frame(w)
        opt.pack(fill="x", padx=6)
        self._all = tk.BooleanVar(value=False)
        tk.Checkbutton(opt, text="All fields in the file", variable=self._all, command=self.retaste).pack(side="left")
        tk.Label(opt, text="  Region radius (km, 0 = gate only):").pack(side="left")
        self._rad = tk.StringVar(value="0")
        e = tk.Entry(opt, textvariable=self._rad, width=6)
        e.pack(side="left")
        e.bind("<Return>", lambda _e: self.retaste())
        self._pf = tk.StringVar()
        bar = tk.Frame(w)
        bar.pack(fill="x", padx=6, pady=4)
        tk.Label(bar, text="Profile field:").pack(side="left")
        self._menu = tk.OptionMenu(bar, self._pf, "")
        self._menu.pack(side="left")
        tk.Label(bar, text="  Azimuth half-width (deg):").pack(side="left")
        self._hw = tk.StringVar(value="15")
        e2 = tk.Entry(bar, textvariable=self._hw, width=5)
        e2.pack(side="left")
        e2.bind("<Return>", lambda _e: self._plot())
        btn = tk.Frame(w)
        btn.pack(fill="x", padx=6)
        tk.Button(btn, text="Re-taste", command=self.retaste).pack(side="left", padx=2)
        tk.Button(btn, text="Copy", command=self._copy).pack(side="left", padx=2)
        tk.Button(btn, text="Save CSV…", command=self._save_csv).pack(side="left", padx=2)
        fu = tk.Frame(w)
        fu.pack(fill="x", padx=6, pady=(4, 0))
        tk.Label(fu, text="Double-click a bin in a plot to force-unfold it.   Nyquist (0 = auto):").pack(side="left")
        self._nyq = tk.StringVar(value="0")
        tk.Entry(fu, textvariable=self._nyq, width=6).pack(side="left")
        tk.Label(fu, text="  Direction:").pack(side="left")
        self._dir = tk.StringVar(value="auto")
        tk.OptionMenu(fu, self._dir, "auto", "+2N", "-2N").pack(side="left")
        tk.Label(fu, text="  Max steps:").pack(side="left")
        self._maxk = tk.StringVar(value="3")
        tk.Entry(fu, textvariable=self._maxk, width=3).pack(side="left")
        tk.Button(fu, text="Force-unfold selected bin", command=self._force_selected).pack(side="left", padx=(8, 0))
        tk.Button(fu, text="Undo last", command=self._undo_force).pack(side="left", padx=6)
        self._status = tk.Label(w, text="", anchor="w", fg="#444")
        self._status.pack(fill="x", padx=6)
        self._img_lbl = tk.Label(w)
        self._img_lbl.pack()
        self._img_lbl.bind("<Double-Button-1>", self._on_double)
        self._text = tk.Text(w, font=("Courier", 9), wrap="none", height=12)
        self._text.pack(fill="both", expand=True, padx=6, pady=4)
        self._text.insert("1.0", "Ctrl+click on the radar to taste a spot.")

    def _radius(self):
        try:
            return max(0.0, float(self._rad.get()))
        except ValueError:
            return 0.0

    def _names(self, sweep):
        if self._all.get():
            return list(sweep.fields)
        names = list(dict.fromkeys(p.field_combo.get() for p in self.app.panels))
        return [n for n in names if n and n in sweep.fields]

    def _sweep(self):
        v = self.app.volume
        si = self.app.sweep_index.get()
        return v.sweeps[si] if v is not None and 0 <= si < len(v.sweeps) else None

    def sample(self, panel, x_km, y_km):
        """Called by the canvas on Ctrl+click while the window is open."""
        self._pt = (panel, x_km, y_km)
        self.retaste()

    def retaste(self):
        if not self.is_open or self._pt is None:
            return
        sw = self._sweep()
        if sw is None or getattr(sw, "scan_type", "ppi") == "rhi":
            self._set_text("Taste Test works on PPI sweeps.")
            return
        _p, x, y = self._pt
        res = taste(sw, self._names(sw), x, y, self._radius())
        if res is None:
            self.result = None
            self._set_text("That spot is outside the sweep.")
            return
        self.result = res
        names = [r["field"] for r in res["rows"]]
        menu = self._menu["menu"]
        menu.delete(0, "end")
        for n in names:
            menu.add_command(label=n, command=lambda v=n: (self._pf.set(v), self._plot()))
        if self._pf.get() not in names and names:
            self._pf.set(names[0])
        self._set_text(to_text(res))
        self._plot()

    def _set_text(self, s):
        self._text.delete("1.0", "end")
        self._text.insert("1.0", s)

    def _plot(self):
        res, sw, fname = self.result, self._sweep(), self._pf.get()
        if res is None or sw is None or fname not in sw.fields:
            return
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        try:
            hw = max(1.0, float(self._hw.get()))
        except ValueError:
            hw = 15.0
        fig = Figure(figsize=(7.4, 4.2), dpi=80)
        FigureCanvasAgg(fig)
        a1, a2 = fig.subplots(1, 2)
        r, v = ray_profile(sw, fname, res["ray"])
        a1.plot(r, v, color="#1f4e9c", lw=1.2)
        a1.axvline(res["range_km"], color="#c0392b", lw=1.0)
        a1.set_xlabel("range (km)")
        a1.set_ylabel(fname)
        a1.set_title("along the ray", fontsize=9)
        a1.grid(alpha=0.3)
        d, v2, ridx = az_profile_idx(sw, fname, res["gate"], hw, res["az"])
        a2.plot(d, v2, color="#1f4e9c", lw=1.2, marker=".", ms=3)
        a2.axvline(0.0, color="#c0392b", lw=1.0)
        si = self.app.sweep_index.get()
        marks1 = [g for (s_, f_, a_, g) in self._forced if s_ == si and f_ == fname and a_ == res["ray"]]
        if marks1:
            a1.plot(r[marks1], v[marks1], "s", color="#e67e22", ms=6, mfc="none", mew=1.6)
        marks2 = [j for j, a_ in enumerate(ridx) if (si, fname, int(a_), res["gate"]) in set(self._forced)]
        if marks2:
            a2.plot(d[marks2], v2[marks2], "s", color="#e67e22", ms=6, mfc="none", mew=1.6)
        a2.set_xlabel("azimuth offset (deg)")
        a2.set_title("across azimuth", fontsize=9)
        a2.grid(alpha=0.3)
        fig.subplots_adjust(left=0.09, right=0.98, top=0.9, bottom=0.14, wspace=0.25)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", facecolor="white")
        H = fig.get_size_inches()[1] * fig.dpi
        self._hits = []
        for ax, xs, ys, kind, idx in ((a1, r, v, "gate", np.arange(len(r))), (a2, d, v2, "ray", ridx)):
            pts = ax.transData.transform(np.column_stack([xs, np.where(np.isfinite(ys), ys, np.nan)]))
            bb = ax.get_window_extent()
            self._hits.append({"kind": kind, "idx": np.asarray(idx), "px": pts[:, 0], "py": H - pts[:, 1],
                               "box": (bb.x0, H - bb.y1, bb.x1, H - bb.y0)})
        self._img = tk.PhotoImage(data=base64.b64encode(buf.getvalue()))
        self._img_lbl.configure(image=self._img)

    def _nyquist(self, sw, fname):
        """Typed value, else the Editor panel's, else the file's."""
        try:
            v = float(self._nyq.get())
        except ValueError:
            v = 0.0
        if v > 0:
            return v
        app = self.app
        for getter in (lambda: app._brush_nyquist.get(), lambda: app._stagger_short_nyq.get(),
                       lambda: app._stagger_fixed_nyq.get()):
            try:
                x = float(getter())
            except Exception:
                x = 0.0
            if x > 0:
                return x
        try:
            import gurt_recipe as gr
            x = gr._sweep_nyquist(app.volume, sw, None)
            return float(x) if x else 0.0
        except Exception:
            return 0.0

    def _say(self, msg):
        if self._status is not None:
            self._status.config(text=msg)

    def _on_double(self, event):
        res, sw, fname = self.result, self._sweep(), self._pf.get()
        if res is None or sw is None or fname not in sw.fields or not self._hits:
            return
        for hit in self._hits:
            x0, y0, x1, y1 = hit["box"]
            if x0 - 6 <= event.x <= x1 + 6 and y0 - 6 <= event.y <= y1 + 6:
                j = nearest_sample(hit["px"], hit["py"], event.x, event.y)
                if j is None:
                    self._say("No bin near that click.")
                    return
                ai, gi = (res["ray"], int(hit["idx"][j])) if hit["kind"] == "gate" else (int(hit["idx"][j]), res["gate"])
                self.force_unfold(sw, fname, ai, gi)
                return

    def force_unfold(self, sw, fname, ai, gi):
        """Force-unfold one gate of *fname* on the displayed sweep.  Returns True when the gate changed."""
        import brushes
        app = self.app
        panel = self._pt[0] if self._pt else (app._active_panel or app.panels[0])
        nyq = self._nyquist(sw, fname)
        if nyq <= 0:
            self._say("Enter a Nyquist velocity first (the file does not give one).")
            return False
        direction = {"auto": 0, "+2N": 1, "-2N": -1}.get(self._dir.get(), 0)
        try:
            maxk = max(1, int(float(self._maxk.get())))
        except ValueError:
            maxk = 3
        old = float(np.ma.filled(sw.fields[fname][ai, gi].astype("float32"), np.nan))
        opts = {"nyquist": nyq, "direction": direction, "max_steps": maxk}
        app._force_unfold_opts = opts
        panel._boundary_undo_pushed = False
        app._edit_log_extra = {"gate": [int(ai), int(gi)], "nyquist": nyq, "direction": direction}
        try:
            from gurt_gui import resolve_cmap
        except Exception:
            resolve_cmap = None
        ok = brushes._apply_edit_core(app, panel, sw, fname, sw.fields[fname], np.array([ai]), np.array([gi]),
                                      "force_unfold", resolve_cmap, "_boundary_undo_pushed")
        info = (opts.get("result") or {})
        if not ok:
            ref = (info.get("ref") or [float("nan")])[0]
            self._say(f"{fname} ray {ai} gate {gi}: {old:.1f} m/s already agrees with its surroundings"
                      + (f" (median {ref:.1f})" if np.isfinite(ref) else " (no valid neighbors)")
                      + ". Set Direction to +2N or -2N to force a step.")
            return False
        new = info["new"][0]
        k = info["k"][0]
        self._forced.append((app.sweep_index.get(), fname, int(ai), int(gi)))
        self._say(f"{fname} ray {ai} gate {gi}: {old:.1f} -> {new:.1f} m/s ({k:+d} x 2 Nyquist {2 * nyq:.1f}). Ctrl+Z undoes.")
        try:                                   # replayable by position: fold this spot toward the new value
            app._recipe_add({"op": "region_edit", "field": fname, "mode": "unfold_center",
                             "region": {"polygon": gate_polygon_km(sw, ai, gi)}, "nyquist": float(nyq),
                             "center": float(new), "sweeps": str(app.sweep_index.get() + 1)})
        except Exception:
            pass
        app._schedule_refresh()
        self.retaste()
        return True

    def _force_selected(self):
        """Force-unfold the bin selected by double-click on the radar (black box), in the profile field."""
        app = self.app
        sb = getattr(app, "_sel_bin", None)
        sw, fname = self._sweep(), self._pf.get()
        if sb is None or sb["sweep"] != app.sweep_index.get():
            self._say("Double-click a bin on the radar first (it gets a black box).")
            return
        if sw is None or fname not in sw.fields:
            self._say("Pick a field in the profile plots first (Ctrl+click or double-click a bin).")
            return
        self.force_unfold(sw, fname, sb["ray"], sb["gate"])

    def _undo_force(self):
        if not self._forced:
            self._say("Nothing forced in this window yet.")
            return
        self._forced.pop()
        try:
            self.app._undo_brush()
            try:                               # drop its recorded recipe step as well
                if self.app._recipe_steps and self.app._recipe_steps[-1].get("mode") == "unfold_center":
                    self.app._recipe_steps.pop()
                    self.app._cookbook.refresh()
            except Exception:
                pass
            self._say("Undid the last forced unfold.")
        except Exception as e:
            self._say(f"Could not undo: {e}")
        self.retaste()

    def _copy(self):
        if self.result:
            self.win.clipboard_clear()
            self.win.clipboard_append(to_text(self.result))

    def _save_csv(self):
        if not self.result:
            return
        dest = filedialog.asksaveasfilename(parent=self.win, title="Save Taste Test", defaultextension=".csv",
                                            filetypes=[("CSV", "*.csv")])
        if dest:
            with open(dest, "w", newline="") as fh:
                csv.writer(fh).writerows(to_csv_rows(self.result))
