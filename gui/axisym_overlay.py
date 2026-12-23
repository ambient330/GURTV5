# SPDX-License-Identifier: GPL-2.0-only
# GURT - Copyright (C) the GURT authors.
# This program is free software; you can redistribute it and/or modify it under
# the terms of the GNU General Public License version 2 as published by the
# Free Software Foundation. It is distributed WITHOUT ANY WARRANTY; see the
# file LICENSE for details.
"""GURT-view: Axisymmetric patch analysis (ported from TURT / DREADER) as a PPI overlay.

Workflow: Analysis > "Axisymmetric patch: pick center..." then click the
vortex on any PPI panel. A circular patch around the click is searched for the
strongest inbound / outbound pair of the panel's current velocity field, the
rings are centered midway between them, and the overlay shows

  * the min (blue) / max (red) points joined by a curved bar,
  * the thin circle through both points (centered on their midpoint),
  * dashed axisymmetric analysis rings, labeled with radius (km),

on every panel (they share one camera). A text window lists the patch results
(aspect-corrected velocities, F/EF equivalents, vorticity/divergence at
fractions of R ...) and the ring profile (Vt, Vr, circulation ...), which can
be saved to CSV.

All geometry is the app's scene frame: km, x east, y north, radar at the origin.
"""

import math
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np

import ringgeom
from vispy.scene import visuals

from dreader_modes import (compute_dreader_patch, compute_axisymmetric, axisym_to_csv)

MIN_C = "#2255ff"
MAX_C = "#ee1111"
LINE_C = (0.0, 0.0, 0.0, 1.0)
MAX_DRAWN_RINGS = 24


def _dashed_circle_legacy(cx, cy, r, n=96):
    """Segment pairs (2k, 3) for a dashed circle: alternate segments drawn."""
    th = np.linspace(0.0, 2.0 * math.pi, n + 1)
    x, y = cx + r * np.cos(th), cy + r * np.sin(th)
    segs = []
    for i in range(0, n, 2):
        segs.append([x[i], y[i], 0.0])
        segs.append([x[i + 1], y[i + 1], 0.0])
    return np.asarray(segs, dtype="float32")


# rating colors: F / EF 0 .. 5, taken from the usual EF table
EF_COLORS = ("#54F5BC", "#6CF600", "#F3F600", "#D69100", "#D30F00", "#9C0E80")
EF_TEXT = ("#000000", "#000000", "#000000", "#000000", "#FFFFFF", "#FFFFFF")
BELOW_COLOR = ("#E6E6E6", "#555555")                  # negative F / EF numbers: below the scale


def rating_index(v):
    """0..5 for a continuous F / EF number (3.7 -> 3, 6.0 -> 5), None below 0 or when not a number."""
    if v is None or v != v:
        return None
    if v < 0:
        return None
    return int(min(math.floor(v), 5))


def rating_cell(v, prefix):
    """(text, background, foreground) of a colored F / EF cell."""
    k = rating_index(v)
    if k is None:
        return (f"{v:.1f}  (<{prefix}0)" if v == v else "--", *BELOW_COLOR)
    return (f"{v:.1f}  ({prefix}{k})", EF_COLORS[k], EF_TEXT[k])


_FONT_FAMILY = None


def ui_font_family(root=None):
    """Family name for the results window. The canvas text is vispy's bundled Open Sans; register that file
    with Windows for this process if we can find it, then use whichever of the candidates Tk can see."""
    global _FONT_FAMILY
    if _FONT_FAMILY:
        return _FONT_FAMILY
    try:
        import glob, os, sys
        if sys.platform.startswith("win"):
            import ctypes, vispy
            base = os.path.dirname(vispy.__file__)
            for f in glob.glob(os.path.join(base, "**", "*pen*ans*egular*.ttf"), recursive=True)[:1]:
                ctypes.windll.gdi32.AddFontResourceExW(f, 0x10, 0)      # FR_PRIVATE
    except Exception:
        pass
    fam = "TkDefaultFont"
    try:
        import tkinter.font as tkfont
        have = {x.lower(): x for x in tkfont.families(root)}
        for c in ("Open Sans", "Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"):
            if c.lower() in have:
                fam = have[c.lower()]
                break
    except Exception:
        pass
    _FONT_FAMILY = fam
    return fam


def lower_tables(p, a):
    """(title, header, rows) blocks shown under the main table: fractions of mean radius and the ring listing."""
    def f(x):
        return f"{x:.2e}" if x == x else "--"
    out = [("Fractions of mean radius",
            ["R/Rm", "r (m)", "vort (1/s)", "div (1/s)", "stretch", "rV (m2/s)"],
            [[f"{lv['fraction']:.2f}", f"{lv['radius_km'] * 1000:.0f}", f(lv["vvort"]), f(lv["hdiv"]),
              f(lv["stretch"]), f(lv["angmom"])] for lv in p["levels"]])]
    if a:
        step = max(1, len(a["rings"]) // 30)
        out.append((f"Axisymmetric rings ({len(a['rings'])}, width {a['delta_km'] * 1000:.0f} m, "
                    f"{a.get('spacing', 'native')} spacing, {a.get('robust', 'none')} outlier handling): "
                    f"max |Vt| {abs(a['vt_max']):.1f} m/s at r = {a['r_vt_max_km'] * 1000:.0f} m",
                    ["r (km)", "width (m)", "n", "rej", "Vr", "Vt", "+/-Vt", "rms", "cover", "|V|", "circ (1e3)", "dp (hPa)"],
                    [[f"{q['radius_km']:.2f}", f"{q.get('width_km', a['delta_km']) * 1000:.0f}", f"{q['n']:d}", f"{q.get('n_rej', 0):d}",
                      f"{q['vr']:.1f}", f"{q['vt']:.1f}", f"{q.get('vt_se', float('nan')):.2f}",
                      f"{q.get('rms', float('nan')):.1f}", f"{q.get('cover', float('nan')):.2f}",
                      f"{q['vtot']:.1f}", f"{q['circ'] / 1e3:.1f}", f"{q['dp_pa'] / 100.0:.1f}"]
                     for q in a["rings"][::step]]))
    else:
        out.append(("Ring fit: too few valid samples around the couplet.", [], []))
    return out


LARGEST_HEAD = ("Doppler", "Corrected", "Ground", "Ground + corr.", "Wurman 2021")


def readout_rows(p):
    """The 14 rows of the results table, from Min to EF-scale. Each row is (label, cells, unit, note);
    cells is a list of strings (one value spanning the table, or four for the Doppler / corrected /
    ground / ground + corrected columns) or, for the F / EF rows, of (text, bg, fg) tuples. 'four' rows are
    flagged by len(cells) == 4."""
    mn, mx = p["min"], p["max"]
    Lg = p["largest"]
    keys = list(Lg)
    rows = [
        ("Min velocity", [f"{mn['v']:.1f}"], "m/s", f"az {mn['az']:.1f} deg, {mn['rng_km']:.2f} km"),
        ("Max velocity", [f"{mx['v']:.1f}"], "m/s", f"az {mx['az']:.1f} deg, {mx['rng_km']:.2f} km"),
        ("Maxima diameter", [f"{p['diam_km'] * 1000:.0f}"], "m", f"axis {p['axis_deg']:.0f} deg"),
        ("Mean maxima radius", [f"{p['mean_radius_km'] * 1000:.0f}"], "m", ""),
        ("Aspect correction", [f"{p['aspect_corr']:.3f}"], "", ""),
        ("Corrected min / max", [f"{p['min_adj']:.1f} / {p['max_adj']:.1f}"], "m/s", ""),
        ("Mean / asym / dV", [f"{p['v_mean']:.1f} / {p['v_asym']:.1f} / {p['delta_v']:.1f}"], "m/s", ""),
        ("Ground-rel min / max", [f"{p['min_ground']:.1f} / {p['max_ground']:.1f}"], "m/s",
         f"corrected {p['min_ground_adj']:.1f} / {p['max_ground_adj']:.1f}"),
        ("Circulation", [f"{p['circulation_m2s']:.3g}"], "m^2/s", ""),
        ("Pressure deficit", [f"{p['delta_p_pa'] / 100.0:.1f}"], "hPa", ""),
        ("Radius of max vorticity", [f"{p['max_vort_radius_km'] * 1000:.0f}"], "m", ""),
        ("Largest speed", [f"{Lg[k]:.0f}" for k in keys], "m/s", ""),
        ("F-scale", [rating_cell(p["fscale"][k], "F") for k in keys], "", "Fujita, from the speed"),
        ("EF-scale", [rating_cell(p["efscale"][k], "EF") for k in keys], "",
         "equivalent intensity, not a damage rating"),
    ]
    w = p.get("w21")
    if w:
        rows.insert(5, ("Wurman 2021 AR / Vp / theta", [f"{w['aspect_corr']:.3f} / {w['vp']:.1f} / {w['theta_deg']:.0f}"],
                        "- / m/s / deg", f"Vgmax {w['vgmax']:.1f} m/s = Vda {w['vda']:.1f} + Vp(1-cos), AR capped 1.086"))
    return rows

def _circle_strip(cx, cy, r, n=96):
    th = np.linspace(0.0, 2.0 * math.pi, n + 1)
    return np.column_stack([cx + r * np.cos(th), cy + r * np.sin(th),
                            np.zeros(n + 1)]).astype("float32")


def _bar(p1, p2, bulge=0.2, n=60):
    """Quadratic Bezier between p1 and p2 bowed toward screen-up (+y)."""
    p1, p2 = np.asarray(p1, float), np.asarray(p2, float)
    chord = p2 - p1
    length = float(np.hypot(*chord))
    mid = 0.5 * (p1 + p2)
    if length <= 0:
        return np.array([[*p1, 0.0], [*p2, 0.0]], dtype="float32")
    normal = np.array([-chord[1], chord[0]]) / length
    if normal[1] < 0:
        normal = -normal
    ctrl = mid + normal * bulge * length
    t = np.linspace(0.0, 1.0, n)[:, None]
    curve = (1 - t) ** 2 * p1 + 2 * (1 - t) * t * ctrl + t ** 2 * p2
    return np.column_stack([curve, np.zeros(n)]).astype("float32")


class _CanvasVisuals:
    """The vispy objects for one PPICanvas."""

    def __init__(self, scene, ppi=None):
        self.scene = scene
        self.ppi = ppi
        self._ov = None
        self._shown = False
        self.ring_lbl = None
        self.rings = visuals.Line(connect="segments", color=LINE_C, width=2.0, parent=scene)
        if ppi is not None and hasattr(ppi, "_view_hooks"):
            ppi._view_hooks.append(self.refresh_rings)
        self.couplet = visuals.Line(connect="strip", color=LINE_C, width=2.0, parent=scene)
        self.bar = visuals.Line(connect="strip", color=LINE_C, width=2.0, parent=scene)
        self.pts = visuals.Markers(parent=scene)
        self.texts = []
        self.hide()

    def refresh_rings(self):
        """Redraw the radius rings for the visible part of the canvas (SOLO3-style range-ring code, see
        ringgeom): arcs cut to the view with facets sized in pixels, solid lines, and
        radius labels on one bearing toward the far corner of the view, thinned so they stay readable."""
        ov = self._ov
        rings = ov.get("rings") if ov else None
        if not self._shown or not rings or self.ppi is None:
            return
        cx, cy, radii = rings
        rect = self.ppi._visible_rect()
        if rect is None:
            return
        w, _h = self.ppi._canvas_size()
        kpp = (rect[1] - rect[0]) / max(w, 1)
        segs = []
        for r in radii:
            arcs = ringgeom.visible_arcs(r, rect, (cx, cy))
            if arcs:
                segs.append(ringgeom.arc_segments(r, arcs, kpp, (cx, cy)))
        pts = np.vstack(segs) if segs else np.zeros((0, 3), "float32")
        if len(pts):
            self.rings.set_data(pos=pts)
            self.rings.visible = True
        else:
            self.rings.visible = False
        step = float(np.median(np.diff(radii))) if len(radii) > 1 else float(radii[0])
        bearing = ringgeom.far_corner_bearing(rect, (cx, cy))
        items = ringgeom.ring_labels(radii, bearing, rect, (cx, cy), every=ringgeom.thin_every(step, kpp, 24.0),
                                     fmt=lambda r: f"{r:.2f}".rstrip("0").rstrip("."))
        ax, ay = ringgeom.label_anchor(bearing)
        if self.ring_lbl is None:
            self.ring_lbl = visuals.Text("", pos=np.zeros((1, 3), "f4"), color=(0, 0, 0, 1), font_size=7,
                                         anchor_x=ax, anchor_y=ay, parent=self.scene)
        self.ring_lbl.anchors = (ax, ay)
        if items:
            self.ring_lbl.text = [s for _, _, s in items]
            self.ring_lbl.pos = np.array([[x, y, 0.0] for x, y, _ in items], dtype="float32")
            self.ring_lbl.visible = True
        else:
            self.ring_lbl.visible = False
        self.ppi._vcanvas.update()

    def hide(self):
        self._shown = False
        if self.ring_lbl is not None:
            self.ring_lbl.visible = False
        for v in (self.rings, self.couplet, self.bar, self.pts):
            v.visible = False
        for t in self.texts:
            t.visible = False

    def show(self):
        self._shown = True
        for v in (self.couplet, self.bar, self.pts):
            v.visible = True
        for t in self.texts:
            t.visible = True
        self.refresh_rings()

    def clear_texts(self):
        for t in self.texts:
            t.parent = None
        self.texts = []

    def draw_light(self, ov):
        """Cheap redraw during a drag: only the points, bar and couplet circle."""
        self.couplet.set_data(pos=ov["couplet"])
        self.bar.set_data(pos=ov["bar"])
        self.pts.set_data(pos=ov["points"],
                          face_color=[MIN_C, MAX_C], edge_color=[MIN_C, MAX_C], size=7)

    def draw(self, ov):
        """ov: dict from AxisymTool._overlay_geometry."""
        self.clear_texts()
        self._ov = ov
        self.couplet.set_data(pos=ov["couplet"])
        self.bar.set_data(pos=ov["bar"])
        self.pts.set_data(pos=ov["points"],
                          face_color=[MIN_C, MAX_C], edge_color=[MIN_C, MAX_C], size=7)
        for x, y, txt in ov["labels"]:
            self.texts.append(visuals.Text(txt, pos=[x, y, 0], color=(0, 0, 0, 1),
                                           font_size=7, anchor_x="center", anchor_y="center",
                                           parent=self.scene))
        self.show()


class AxisymTool:
    """Owns settings, the pick mode, the analysis, the overlay and the results window."""

    def __init__(self, app):
        self.app = app
        self.picking = False
        self.settings = {"radius_km": 1.0, "storm_speed": 0.0, "storm_dir": 0.0,
                         "beamwidth": 1.0, "air_density": 1.0,
                         "robust": "none", "spacing": "native", "min_cover": 0.0}
        self._visuals = {}          # id(ppi) -> _CanvasVisuals
        self._overlay = None
        self._drag = None           # 'min' / 'max' while a marker is being dragged
        self._drag_t = 0.0
        self._pts = None            # {'min': (x, y), 'max': (x, y)} scene km
        self._key = None            # (id(volume), sweep index) the overlay belongs to
        self.result = None
        self._win = None

    def begin_pick(self):
        if self.app.volume is None:
            messagebox.showinfo("Axisymmetric patch", "Open a radar file first.")
            return
        self.picking = True
        self.app.cursor_var.set(
            "Axisymmetric patch: click the vortex center on a velocity PPI  (Esc / right-click to cancel)")
        self.app.bind("<Escape>", self._cancel_pick, add="+")

    def _cancel_pick(self, *_):
        if self.picking:
            self.picking = False
            self.app.cursor_var.set("Hold Ctrl over the radar for the cursor readout")

    def run_at(self, panel, x_km, y_km):
        """Entry point from a PPI click (or the right-click menu)."""
        self.picking = False
        self.app.cursor_var.set("Hold Ctrl over the radar for the cursor readout")
        try:
            self._run(panel, float(x_km), float(y_km))
        except Exception:
            import traceback
            tb = traceback.format_exc()
            print(tb)
            messagebox.showerror("Axisymmetric patch", f"Analysis failed:\n\n{tb}")

    def clear(self):
        self._overlay = None
        for cv in self._visuals.values():
            cv.hide()
            cv.clear_texts()
        self.result = None
        self._key = None
        self._redraw_all()

    def sync_visibility(self, sweep_index):
        """Called after every refresh: hide the overlay if the sweep/volume changed."""
        if self._overlay is None:
            return
        key = (id(self.app.volume), int(sweep_index))
        for cv in self._visuals.values():
            if key == self._key:
                cv.show()
            else:
                cv.hide()
        self._redraw_all()

    def open_settings(self):
        win = tk.Toplevel(self.app)
        win.title("Axisymmetric patch settings")
        win.resizable(False, False)
        win.configure(bg="#1a1a2e")
        rows = [("Patch radius (km)", "radius_km"),
                ("Storm speed (m/s, 0 = none)", "storm_speed"),
                ("Storm motion toward (deg)", "storm_dir"),
                ("Radar beam width (deg)", "beamwidth"),
                ("Air density (kg/m^3)", "air_density")]
        vars_ = {}
        for i, (label, key) in enumerate(rows):
            tk.Label(win, text=label, bg="#1a1a2e", fg="white", anchor="w").grid(
                row=i, column=0, sticky="w", padx=10, pady=4)
            v = tk.StringVar(value=str(self.settings[key]))
            tk.Entry(win, textvariable=v, width=10, bg="#fff").grid(row=i, column=1, padx=10, pady=4)
            vars_[key] = v
        # ring-fit options (the patch itself does not use them)
        n0 = len(rows)
        tk.Label(win, text="Ring fit", bg="#1a1a2e", fg="#9fc5ff", anchor="w").grid(
            row=n0, column=0, columnspan=2, sticky="w", padx=10, pady=(8, 0))
        extra = [("Outlier handling", "robust", ("none", "trim", "huber")),
                 ("Ring spacing", "spacing", ("native", "resolution", "adaptive"))]
        for j, (label, key, vals) in enumerate(extra, start=n0 + 1):
            tk.Label(win, text=label, bg="#1a1a2e", fg="white", anchor="w").grid(row=j, column=0, sticky="w", padx=10, pady=4)
            v = tk.StringVar(value=str(self.settings[key]))
            ttk.Combobox(win, textvariable=v, values=vals, width=10, state="readonly").grid(row=j, column=1, padx=10, pady=4)
            vars_[key] = v
        j = n0 + 1 + len(extra)
        tk.Label(win, text="Drop rings covering less (0-1)", bg="#1a1a2e", fg="white", anchor="w").grid(
            row=j, column=0, sticky="w", padx=10, pady=4)
        v = tk.StringVar(value=str(self.settings["min_cover"]))
        tk.Entry(win, textvariable=v, width=10, bg="#fff").grid(row=j, column=1, padx=10, pady=4)
        vars_["min_cover"] = v
        rows = rows + [None] * (len(extra) + 2)

        def ok():
            for k, v in vars_.items():
                if k in ("robust", "spacing"):
                    self.settings[k] = v.get()
                    continue
                try:
                    self.settings[k] = float(v.get())
                except ValueError:
                    pass
            try:
                win.destroy()
            except Exception:      # window / app already closed
                pass
        tk.Button(win, text="OK", command=ok, width=8).grid(row=len(rows), column=0,
                                                            columnspan=2, pady=8)

    def _current_sweep_field(self, panel):
        app = self.app
        si = max(0, min(len(app.volume.sweeps) - 1, app.sweep_index.get()))
        sweep = app.volume.sweeps[si]
        fi = panel.current_field_info()
        if fi is None or fi[0] not in sweep.fields:
            raise ValueError("The clicked panel has no field in this sweep.")
        if getattr(sweep, "scan_type", "ppi") == "rhi":
            raise ValueError("Axisymmetric patch analysis needs a PPI sweep.")
        return si, sweep, fi[0]

    @staticmethod
    def _window(sweep, vel, xc, yc, half_km):
        """Crop to the rays/gates within half_km of (xc, yc)."""
        az = np.asarray(sweep.azimuth, float) % 360.0
        rng = np.asarray(sweep.ranges, float) / 1000.0
        rc = math.hypot(xc, yc)
        gate_ok = np.abs(rng - rc) <= half_km + 0.5
        if rc <= half_km:
            ray_ok = np.ones(len(az), bool)
        else:
            lim = math.degrees(math.asin(min(1.0, (half_km + 0.5) / rc))) + 1.0
            bc = math.degrees(math.atan2(xc, yc)) % 360.0
            ray_ok = np.abs((az - bc + 180.0) % 360.0 - 180.0) <= lim
        if gate_ok.sum() < 3 or ray_ok.sum() < 3:
            return None
        return vel[np.ix_(ray_ok, gate_ok)], az[ray_ok], rng[gate_ok]

    def _run(self, panel, xc, yc, extrema=None):
        app, st = self.app, self.settings
        si, sweep, fname = self._current_sweep_field(panel)
        vel_full = np.ma.filled(np.ma.asarray(sweep.fields[fname], float), np.nan)
        R = max(float(st["radius_km"]), 0.05)
        half = 7.5 * R
        if extrema is not None:
            half = max(half, 3.5 * math.hypot(extrema[1][0] - extrema[0][0],
                                              extrema[1][1] - extrema[0][1]))
        crop = self._window(sweep, vel_full, xc, yc, half)
        if crop is None:
            raise ValueError("Clicked point is outside the sweep's data.")
        vel, az, rng = crop

        patch = compute_dreader_patch(
            vel, az, rng, (xc, yc), R, beamwidth_deg=st["beamwidth"], numdiam=1.0,
            storm_speed_ms=st["storm_speed"], storm_dir_deg=st["storm_dir"],
            air_density=st["air_density"], extrema=extrema)
        if patch is None:
            messagebox.showinfo("Axisymmetric patch",
                                "No inbound/outbound velocity pair inside the patch circle "
                                f"(radius {R:g} km). Click closer to the couplet or increase "
                                "the patch radius in Settings.")
            return
        mid = (0.5 * (patch["min"]["x"] + patch["max"]["x"]),
               0.5 * (patch["min"]["y"] + patch["max"]["y"]))
        b = math.radians(st["storm_dir"])
        trans = ((st["storm_speed"] * math.sin(b), st["storm_speed"] * math.cos(b))
                 if st["storm_speed"] > 0 else None)
        elev = float(np.nanmedian(sweep.elevation)) if sweep.elevation is not None else 0.0
        # ring width = the COARSER of the angular and gate spacing so every ring holds enough gates
        rc = math.hypot(*mid)
        d_az = float(np.median(np.abs(np.diff(np.unwrap(np.radians(np.sort(az)))))))
        delta = max(rc * d_az, float(np.median(np.diff(rng))))
        axi = compute_axisymmetric(vel, az, rng, mid, elev_deg=elev, delta_km=delta,
                                   max_radius_km=3.0 * patch["diam_km"], translation=trans,
                                   air_density=st["air_density"], robust=st["robust"], spacing=st["spacing"],
                                   beamwidth_deg=st["beamwidth"], min_cover=st["min_cover"])

        self.result = {"patch": patch, "axisym": axi, "field": fname, "sweep": si,
                       "center_click": (xc, yc), "center": mid}
        self._overlay = self._overlay_geometry(patch, axi, mid)
        self._pts = {"min": (patch["min"]["x"], patch["min"]["y"]),
                     "max": (patch["max"]["x"], patch["max"]["y"])}
        self._panel = panel
        self._key = (id(app.volume), int(si))
        self._redraw_all()
        self._show_results(fname)

    @staticmethod
    def _overlay_geometry(patch, axi, mid):
        p_min = (patch["min"]["x"], patch["min"]["y"])
        p_max = (patch["max"]["x"], patch["max"]["y"])
        half = 0.5 * math.hypot(p_max[0] - p_min[0], p_max[1] - p_min[1])
        ring_info, labels = None, []
        if axi and axi.get("rings"):
            rings = axi["rings"]
            step = max(1, int(math.ceil(len(rings) / float(MAX_DRAWN_RINGS))))
            cx, cy = axi["center_km"]
            ring_info = (cx, cy, [q["radius_km"] for q in rings[::step]])
        return {
            "rings": ring_info,
            "labels": labels,
            "couplet": _circle_strip(mid[0], mid[1], half),
            "bar": _bar(p_min, p_max),
            "points": np.array([[*p_min, 0.0], [*p_max, 0.0]], dtype="float32"),
        }

    def hit_test(self, x_km, y_km, tol_km):
        """Which marker ('min'/'max') is within tol_km of the point, else None."""
        if self._pts is None or self._overlay is None or self._key != (
                id(self.app.volume), int(self.app.sweep_index.get())):
            return None
        best, bd = None, tol_km
        for k, (px, py) in self._pts.items():
            d = math.hypot(px - x_km, py - y_km)
            if d <= bd:
                best, bd = k, d
        return best

    def begin_drag(self, which):
        self._drag = which

    def drag_to(self, x_km, y_km):
        """Live preview while dragging (points, bar, couplet circle only)."""
        if self._drag is None:
            return
        import time
        now = time.monotonic()
        self._pts[self._drag] = (x_km, y_km)
        if now - self._drag_t < 0.03:
            return
        self._drag_t = now
        p1, p2 = self._pts["min"], self._pts["max"]
        mid = (0.5 * (p1[0] + p2[0]), 0.5 * (p1[1] + p2[1]))
        half = 0.5 * math.hypot(p2[0] - p1[0], p2[1] - p1[1])
        self._overlay["couplet"] = _circle_strip(mid[0], mid[1], half)
        self._overlay["bar"] = _bar(p1, p2)
        self._overlay["points"] = np.array([[*p1, 0.0], [*p2, 0.0]], dtype="float32")
        for panel in self.app.panels:
            cv = self._visuals.get(id(panel.ppi))
            if cv is not None:
                cv.draw_light(self._overlay)
                panel.ppi._vcanvas.update()

    def end_drag(self):
        """Mouse released: recompute everything with the user-placed points."""
        if self._drag is None:
            return
        self._drag = None
        p1, p2 = self._pts["min"], self._pts["max"]
        mid = (0.5 * (p1[0] + p2[0]), 0.5 * (p1[1] + p2[1]))
        try:
            self._run(self._panel, mid[0], mid[1], extrema=(p1, p2))
        except Exception:
            import traceback
            tb = traceback.format_exc()
            print(tb)
            messagebox.showerror("Axisymmetric patch", f"Analysis failed:\n\n{tb}")

    def _redraw_all(self):
        for panel in self.app.panels:
            ppi = panel.ppi
            cv = self._visuals.get(id(ppi))
            if cv is None:
                cv = self._visuals[id(ppi)] = _CanvasVisuals(ppi._view.scene, ppi)
            if self._overlay is not None and self._key == (id(self.app.volume),
                                                           int(self.app.sweep_index.get())):
                cv.draw(self._overlay)
            else:
                cv.hide()
            ppi._vcanvas.update()

    def _show_results(self, fname):
        r = self.result
        p, a = r["patch"], r["axisym"]
        head = [f"AXISYMMETRIC PATCH  (field {fname}, sweep {r['sweep']})",
                f"Click ({r['center_click'][0]:.2f}, {r['center_click'][1]:.2f}) km   "
                f"ring center ({r['center'][0]:.2f}, {r['center'][1]:.2f}) km"]
        blocks = lower_tables(p, a)
        fam = ui_font_family(self.app)
        self._fam = fam
        if self._win is None or not self._win.winfo_exists():
            self._win = tk.Toplevel(self.app)
            self._win.title("Axisymmetric patch results")
            self._win.geometry("980x740")
            bar = tk.Frame(self._win)
            bar.pack(fill="x")
            tk.Button(bar, text="Save ring profile CSV…", command=self._save_csv).pack(side="left", padx=6, pady=4)
            tk.Button(bar, text="Clear overlay", command=self.clear).pack(side="left", padx=6, pady=4)
            self._page = tk.Frame(self._win)               # fixed top part: header + color-coded table
            self._page.pack(fill="x")
            self._nb = ttk.Notebook(self._win)               # lists below scroll natively (no canvas redraw glitches)
            self._nb.pack(fill="both", expand=True, padx=8, pady=(8, 8))
        for w in self._page.winfo_children():
            w.destroy()
        for t in list(self._nb.tabs()):
            self._nb.forget(t)
        sty = ttk.Style(self._win)
        sty.configure("Axi.Treeview", font=(fam, 9), rowheight=20)
        sty.configure("Axi.Treeview.Heading", font=(fam, 9, "bold"))
        tk.Label(self._page, text="\n".join(head), justify="left", anchor="w",
                 font=(fam, 9, "bold")).pack(fill="x", padx=8, pady=(4, 4))
        tbl = tk.Frame(self._page, bg="#808080")
        tbl.pack(fill="x", padx=8, pady=2)
        self._build_table(tbl, readout_rows(p))
        for title, header, rows in blocks:
            fr = tk.Frame(self._nb)
            tk.Label(fr, text=title, anchor="w", font=(fam, 9, "bold")).pack(fill="x", padx=4, pady=(4, 2))
            if rows:
                tv = ttk.Treeview(fr, columns=list(range(len(header))), show="headings", style="Axi.Treeview")
                sb = ttk.Scrollbar(fr, orient="vertical", command=tv.yview)
                tv.configure(yscrollcommand=sb.set)
                for c, h in enumerate(header):
                    tv.heading(c, text=h)
                    tv.column(c, anchor="center", width=90, stretch=True)
                for row in rows:
                    tv.insert("", "end", values=row)
                sb.pack(side="right", fill="y")
                tv.pack(fill="both", expand=True)
            self._nb.add(fr, text="Fractions of mean radius" if header and header[0] == "R/Rm" else "Rings")
        self._win.lift()

    def _simple_table(self, parent, header, rows):
        fam = self._fam
        for c, h in enumerate(header):
            tk.Label(parent, text=h, bg="#D3D3D3", font=(fam, 9, "bold"), padx=6, pady=2).grid(
                row=0, column=c, sticky="nsew", padx=(0, 1), pady=(0, 1))
            parent.grid_columnconfigure(c, weight=1, uniform="c")
        for r, row in enumerate(rows, 1):
            for c, t in enumerate(row):
                tk.Label(parent, text=t, bg="#FFFFFF", font=(fam, 9), padx=6, pady=1).grid(
                    row=r, column=c, sticky="nsew", padx=(0, 1), pady=(0, 1))

    def _build_table(self, table, rows):
        """14-row table, Min to EF-scale. Single values span the four value columns; Largest speed, F-scale and
        EF-scale have a column each for Doppler / corrected / ground / ground + corrected; the F and EF cells are
        colored by rating."""
        fam = self._fam
        HEAD_BG, CELL_BG = "#D3D3D3", "#FFFFFF"
        fb = (fam, 9, "bold")
        fn = (fam, 9)

        def cell(r, c, text, bg=CELL_BG, fg="#000000", font=fn, span=1, anchor="center"):
            tk.Label(table, text=text, bg=bg, fg=fg, font=font, anchor=anchor, padx=6, pady=2).grid(
                row=r, column=c, columnspan=span, sticky="nsew", padx=(0, 1), pady=(0, 1))

        cell(0, 0, "Quantity", HEAD_BG, font=fb)
        NV = len(LARGEST_HEAD)
        cell(0, 1, "Value", HEAD_BG, font=fb, span=NV)
        cell(0, NV + 1, "Unit", HEAD_BG, font=fb)
        cell(0, NV + 2, "Note", HEAD_BG, font=fb, anchor="w")
        r = 1
        sub_done = False
        for label, cells, unit, note in rows:
            four = len(cells) > 1
            if four and not sub_done:
                cell(r, 0, "", HEAD_BG)
                for j, t in enumerate(LARGEST_HEAD):
                    cell(r, 1 + j, t, HEAD_BG, font=(fam, 8, "bold"))
                cell(r, NV + 1, "", HEAD_BG)
                cell(r, NV + 2, "", HEAD_BG)
                r += 1
                sub_done = True
            cell(r, 0, label, font=fb, anchor="w")
            if four:
                for j, c in enumerate(cells):
                    if isinstance(c, tuple):
                        cell(r, 1 + j, c[0], c[1], c[2], font=fb)
                    else:
                        cell(r, 1 + j, c)
            else:
                cell(r, 1, cells[0], span=NV)
            cell(r, NV + 1, unit)
            cell(r, NV + 2, note, anchor="w")
            r += 1
        table.grid_columnconfigure(0, weight=2)
        for c in range(1, NV + 1):
            table.grid_columnconfigure(c, weight=2, minsize=80)
        table.grid_columnconfigure(NV + 2, weight=3)

    def _save_csv(self):
        if not self.result or not self.result["axisym"]:
            return
        path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV", "*.csv")],
                                            title="Save axisymmetric ring profile")
        if path:
            axisym_to_csv(self.result["axisym"], path)
