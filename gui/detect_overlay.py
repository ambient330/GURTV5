# SPDX-License-Identifier: GPL-2.0-only
# GURT - Copyright (C) the GURT authors.
# This program is free software; you can redistribute it and/or modify it under
# the terms of the GNU General Public License version 2 as published by the
# Free Software Foundation. It is distributed WITHOUT ANY WARRANTY; see the
# file LICENSE for details.
"""GURT-view: DREADER vortex detection / isolation / tracking as a PPI overlay tool.

Analysis menu:
  Vortex tracking: draw search box...
        Drag a box around ONE vortex on any PPI panel. The strongest detection
        inside the box (located by azimuthal shear and/or the DREADER velocity
        difference, see Settings) is the seed. Every other sweep is searched only
        in a box that follows that vortex (last position advanced by its estimated
        motion), forward and backward through the loaded folder, so unrelated
        couplets never become part of the track.
  Re-run box tracking          -- same box and seed sweep, after changing Settings.
  Vortex detection: this sweep -- all couplets in the sweep (azimuthal-shear screened).
  Vortex detection + tracking (all vortices): folder
        DREADER's original detect -> isolate -> track over every sweep.
  Vortex detection / tracking settings

Detections that belong to the loaded file/sweep are drawn on every panel as a
circle (diameter = the detected couplet width) with the vortex number, and the
search box that produced them. The results window lists them and plots the tracks.

Scene frame: km, x east, y north, radar at the origin.
"""

import logging as _logging
_logging.getLogger("matplotlib.font_manager").setLevel(_logging.ERROR)   # a missing font in the fallback list is not an error
import base64
import io
import math
import os
import tkinter as tk
from datetime import datetime, timezone
from tkinter import filedialog, messagebox

import numpy as np
from vispy.scene import visuals

from dreader_detect import (detect_vortices, detect_in_box, detect_at_point, detect_from_gates, vadj_for_point, isolate_detections, track_vortices,
                            detections_to_csv, finalize_vgmax, BoxFollower, WindSwath, swath_to_csv, swath_to_ascii, swath_field_for_sweep, CRITERIA, latlon_to_xy_km, xy_km_to_latlon,
                            _unix as sweep_time)
from dreader_xsect import is_velocity_field
import time_height as _th
import vortex_derived as _vd

LINE_C = (0.0, 0.0, 0.0, 1.0)
_FONT = {"family": ["Times New Roman", "Times", "Liberation Serif", "DejaVu Serif"],
         "weight": "bold"}
_COLORS = ["red", "navy", "teal", "darkorange", "purple", "darkgreen", "brown", "magenta"]
TRACK_MODES = ["Path + points", "Points only", "Off"]


def _sane_alt(v):
    """Radar altitude in meters; 0 when the file holds a garbage value (see gurt_core.sane_altitude_m)."""
    try:
        from gurt_core import sane_altitude_m
        return sane_altitude_m(v)
    except Exception:
        return float(v) if isinstance(v, (int, float)) and -500.0 <= v <= 12000.0 else 0.0


def _rgba(name):
    from matplotlib.colors import to_rgba
    return to_rgba(name)

DEFAULTS = {
    "criterion": CRITERIA[0], "polarity": "Cyclonic", "min_azshear": 0.02, "azshear_radius_m": 500.0,
    "maxdiam_m": 2000.0, "mindeltav": 30.0, "extremapct": 90.0, "maxtors": 10,
    "follow_scale": 1.0, "max_misses": 4, "predict": 1, "track_after_seed": 1, "same_sweep": 1, "fill_column": 1,
    "maxtimediff": 600.0, "maxelevdiff": 2.0, "maxlatdiff": 0.03, "maxlondiff": 0.03,
    "mindetects": 3, "deltz": 0.0,
    "swath_smooth_m": 200.0, "swath_res_m": 100.0, "swath_min_ms": 20.0,
    "manual_half_km": 1.5, "manual_advance": 1, "manual_pick": "One click (center)", "track_field": "", "vgmax_field": 1, "adj_factor": "Wurman 2021", "adj_window": "Tracked window only", "adj_vg_method": "Alexander / DREADER (signed)",
    "adj_height_alpha": 0.0, "adj_height_floor_m": 100.0, "adj_taper_km": 3.0,
    "swath_product": "Vgmax (Wurman 2021)", "fit_radius_km": 1.0, "beamwidth": 1.0, "w21_fold": 1, "plot_smooth_s": 60.0,
}
SWATH_PRODUCTS = ["Vgmax (Wurman 2021)", "Velocity magnitude"]
MANUAL_PICKS = ["One click (center)", "Two clicks (inbound + outbound gate)"]
# (label, key, kind, options): kind in head / float / int / choice / bool
FIELDS = [
    ("TRACKED FIELD", None, "head", None),
    ("Field to track on (blank = the viewed field if it is a velocity)", "track_field", "str", None),
    ("DETECTION CRITERION", None, "head", None),
    ("Locate by", "criterion", "choice", list(CRITERIA)),
    ("Rotation sense", "polarity", "choice", ["Cyclonic", "Anticyclonic", "Either"]),
    ("Min azimuthal shear (1/s)", "min_azshear", "float", None),
    ("Azimuthal-shear window radius (m)", "azshear_radius_m", "float", None),
    ("Min velocity difference (m/s)", "mindeltav", "float", None),
    ("Max couplet diameter (m)", "maxdiam_m", "float", None),
    ("Extrema percentile (%)", "extremapct", "float", None),
    ("BOX TRACKING (one vortex)", None, "head", None),
    ("Track through folder after seeding", "track_after_seed", "bool", None),
    ("Next file at the same sweep (skip the other tilts while tracking)", "same_sweep", "bool", None),
    ("Then fill the other tilts of each volume automatically (for time-height plots)", "fill_column", "bool", None),
    ("Predict motion for the follow box", "predict", "bool", None),
    ("Follow-box size (x drawn box)", "follow_scale", "float", None),
    ("Max consecutive missed sweeps", "max_misses", "int", None),
    ("Max time gap to last detection (s)", "maxtimediff", "float", None),
    ("MANUAL MODE (click each frame)", None, "head", None),
    ("How each frame is picked", "manual_pick", "choice", MANUAL_PICKS),
    ("Swath half-width around each click (km)", "manual_half_km", "float", None),
    ("Advance to the next frame after each click", "manual_advance", "bool", None),
    ("WIND SWATH (box tracking)", None, "head", None),
    ("Also add VADJ / VG_ADJ fields to each tracked sweep", "vgmax_field", "bool", None),
    ("Aspect correction for VADJ / VG_ADJ", "adj_factor", "choice", ["Wurman 2021", "DREADER"]),
    ("VG_ADJ is built as", "adj_vg_method", "choice", ["Alexander / DREADER (signed)", "Wurman 2021 (magnitude)"]),
    ("Height scale: wind-speed profile exponent (0 = off)", "adj_height_alpha", "float", None),
    ("Height scale: gates at or below this beam height are left alone (m)", "adj_height_floor_m", "float", None),
    ("VADJ / VG_ADJ cover", "adj_window", "choice", ["Tracked window only", "Whole sweep (tapered)"]),
    ("Whole sweep: fade the correction out over (km)", "adj_taper_km", "float", None),
    ("Swath product", "swath_product", "choice", SWATH_PRODUCTS),
    ("RMW fit patch radius (km; same as the axisymmetric patch radius)", "fit_radius_km", "float", None),
    ("Radar beam width for the aspect correction (deg)", "beamwidth", "float", None),
    ("RMW / Vp plot: rolling-median window (s, 0 = raw)", "plot_smooth_s", "float", None),
    ("Vgmax: fold theta to 0-90 deg (off = formula literally)", "w21_fold", "bool", None),
    ("Velocity-magnitude smoothing (m)", "swath_smooth_m", "float", None),
    ("Swath grid resolution (m)", "swath_res_m", "float", None),
    ("Swath outline contour (m/s)", "swath_min_ms", "float", None),
    ("ALL-VORTICES MODE", None, "head", None),
    ("Max detections per sweep (0 = no limit)", "maxtors", "int", None),
    ("Isolation: max elevation difference (deg)", "maxelevdiff", "float", None),
    ("Isolation: max latitude difference (deg)", "maxlatdiff", "float", None),
    ("Isolation: max longitude difference (deg)", "maxlondiff", "float", None),
    ("Isolation: min detections per vortex", "mindetects", "int", None),
    ("Tracking layer depth (m, 0 = height quartiles)", "deltz", "float", None),
]


def _rect_segments(x0, x1, y0, y1):
    c = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    seg = []
    for i in range(4):
        a, b = c[i], c[(i + 1) % 4]
        seg += [[a[0], a[1], 0.0], [b[0], b[1], 0.0]]
    return np.asarray(seg, dtype="float32")


def _circle_segments(cx, cy, r, n=48):
    th = np.linspace(0.0, 2.0 * math.pi, n + 1)
    x, y = cx + r * np.cos(th), cy + r * np.sin(th)
    segs = []
    for i in range(n):
        segs.append([x[i], y[i], 0.0])
        segs.append([x[i + 1], y[i + 1], 0.0])
    return np.asarray(segs, dtype="float32")


class _CanvasVisuals:
    def __init__(self, scene):
        self.scene = scene
        self.circles = visuals.Line(connect="segments", color=LINE_C, width=2.0, parent=scene)
        self.rects = visuals.Line(connect="segments", color=LINE_C, width=2.0, parent=scene)
        self.pts = visuals.Markers(parent=scene)
        self.trk_line = visuals.Line(connect="segments", color=LINE_C, width=1.5, parent=scene)
        self.trk_pts = visuals.Markers(parent=scene)
        self.texts = []
        self.hide()

    def hide(self):
        self.circles.visible = False
        self.rects.visible = False
        self.pts.visible = False
        self.trk_line.visible = False
        self.trk_pts.visible = False
        for t in self.texts:
            t.visible = False

    def clear_texts(self):
        for t in self.texts:
            t.parent = None
        self.texts = []

    def draw(self, ov):
        self.clear_texts()
        self.hide()
        if ov["segments"] is not None:
            self.circles.set_data(pos=ov["segments"])
            self.pts.set_data(pos=ov["points"], face_color=[(1, 1, 0, 1)] * len(ov["points"]),
                              edge_color=[(0, 0, 0, 1)] * len(ov["points"]), size=7)
            for x, y, txt in ov["labels"]:
                self.texts.append(visuals.Text(txt, pos=[x, y, 0], color=(0, 0, 0, 1), font_size=7,
                                               bold=False, anchor_x="left", anchor_y="bottom",
                                               parent=self.scene))
            self.circles.visible = True
            self.pts.visible = True
        if ov["rects"] is not None:
            self.rects.set_data(pos=ov["rects"])
            self.rects.visible = True
        if ov.get("trk_points") is not None:
            if ov.get("trk_segments") is not None:
                self.trk_line.set_data(pos=ov["trk_segments"], color=ov["trk_seg_colors"])
                self.trk_line.visible = True
            self.trk_pts.set_data(pos=ov["trk_points"], face_color=ov["trk_face"],
                                  edge_color=[(0, 0, 0, 1)] * len(ov["trk_points"]),
                                  size=ov["trk_size"])
            self.trk_pts.visible = True


# plots in the vortex window built by vortex_derived (the first five need only the detection table, the rest read the radar files)
_DERIVED_PLOTS = ("Lean with height", "Size (diameter, RMW)", "Intensity by height band", "Track map", "Column summary",
                  "Wind profiles", "Cross-sections", "Echo hole and dual-pol", "Vorticity methods")
_DERIVED_NEEDS_DATA = ("Wind profiles", "Cross-sections", "Echo hole and dual-pol", "Vorticity methods")


class DetectTool:
    def __init__(self, app):
        self.app = app
        self.settings = dict(DEFAULTS)
        self.dets = []              # all detections (dicts), chronological
        self.track_ids = []         # per detection: vortex id (0 = none)
        self.tracks = []            # list of lists of detection indices
        self.tracked = False
        self.notes = []             # one-line messages for the results window
        self.th = dict(_th.DEFAULTS)
        self.th.update(_vd.DEFAULTS)
        self._der = None
        self._der_key = None    # time-height plot options
        self.track_mode = TRACK_MODES[0]   # how the track is mapped on the radar canvas
        # search box
        self.box_picking = False
        self._box_start = None
        self._box_panel = None
        self._preview = None
        self.user_box = None        # (x0, x1, y0, y1) km, radar-relative, on the seed sweep
        self._box_src = None        # (path, sweep index) the box was drawn on
        self._visuals = {}
        self._win = None
        self._img = None
        self.swath = None
        self.swath_grid = None
        self._visited = []
        self._swath_meta = {}
        self._resize_job = None
        self.manual_active = False
        self._man = []              # manual detections in click order
        self._man_pend = None       # first pick of a two-click frame: (path, sweep index, x_km, y_km)
        self._man_win = None
        self._man_status = None

    def open_settings(self):
        win = tk.Toplevel(self.app)
        win.title("Vortex detection / tracking settings")
        win.resizable(False, True)
        win.configure(bg="#1a1a2e")
        # the option list is long: scroll it, and keep the OK button pinned below so it can never be off-screen
        bar = tk.Frame(win, bg="#1a1a2e")
        bar.pack(side="bottom", fill="x")
        cv = tk.Canvas(win, bg="#1a1a2e", highlightthickness=0)
        sb = tk.Scrollbar(win, orient="vertical", command=cv.yview)
        cv.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        cv.pack(side="left", fill="both", expand=True)
        body = tk.Frame(cv, bg="#1a1a2e")
        cv.create_window((0, 0), window=body, anchor="nw")
        vars_ = {}
        row = 0
        for label, key, kind, opts in FIELDS:
            if kind == "head":
                tk.Label(body, text=label, bg="#1a1a2e", fg="#9fb4ff",
                         font=("TkDefaultFont", 9, "bold")).grid(row=row, column=0, columnspan=2,
                                                                sticky="w", padx=10, pady=(8, 2))
                row += 1
                continue
            tk.Label(body, text=label, bg="#1a1a2e", fg="white", anchor="w").grid(
                row=row, column=0, sticky="w", padx=10, pady=3)
            if kind == "choice":
                v = tk.StringVar(value=str(self.settings[key]))
                tk.OptionMenu(body, v, *opts).grid(row=row, column=1, sticky="ew", padx=10, pady=2)
            elif kind == "bool":
                v = tk.IntVar(value=int(bool(self.settings[key])))
                tk.Checkbutton(body, variable=v, bg="#1a1a2e", activebackground="#1a1a2e",
                               selectcolor="#333").grid(row=row, column=1, sticky="w", padx=10)
            else:
                v = tk.StringVar(value=str(self.settings[key]))
                tk.Entry(body, textvariable=v, width=11, bg="#fff").grid(row=row, column=1, padx=10, pady=3)
            vars_[key] = (v, kind)
            row += 1

        def ok():
            for k, (v, kind) in vars_.items():
                try:
                    if kind == "choice":
                        self.settings[k] = v.get()
                    elif kind == "bool":
                        self.settings[k] = int(v.get())
                    elif kind == "str":
                        self.settings[k] = v.get().strip()
                    elif kind == "int":
                        self.settings[k] = int(float(v.get()))
                    else:
                        self.settings[k] = float(v.get())
                except ValueError:
                    pass
            try:
                win.destroy()
            except Exception:      # window / app already closed
                pass
        tk.Button(bar, text="OK", command=ok, width=10).pack(pady=8)

        def fit():
            body.update_idletasks()
            cv.configure(scrollregion=(0, 0, body.winfo_reqwidth(), body.winfo_reqheight()))
            h = min(body.winfo_reqheight(), max(300, win.winfo_screenheight() - 160))
            cv.configure(width=body.winfo_reqwidth(), height=h)
        fit()

        def wheel(e):
            cv.yview_scroll(-1 if (getattr(e, "delta", 0) > 0 or getattr(e, "num", 0) == 4) else 1, "units")
        win.bind("<MouseWheel>", wheel)
        win.bind("<Button-4>", wheel)
        win.bind("<Button-5>", wheel)

    def _current_path(self):
        a = self.app
        try:
            return a.file_list[a.file_index]
        except Exception:
            return "current"

    def _pick_field(self, sweep, panel_field):
        want = str(self.settings.get("track_field", "") or "").strip()
        if want and want in sweep.fields:                      # explicit choice in the settings wins
            return want
        if panel_field in sweep.fields and is_velocity_field(panel_field):
            return panel_field
        for n in sweep.fields:
            if is_velocity_field(n):
                return n
        return None

    def _panel_field(self):
        p = self.app._active_panel or (self.app.panels[0] if self.app.panels else None)
        fi = p.current_field_info() if p is not None else None
        return fi[0] if fi else None

    def _box_kwargs(self):
        st = self.settings
        return dict(criterion=st["criterion"], polarity=st["polarity"],
                    min_azshear=st["min_azshear"], azshear_radius_m=st["azshear_radius_m"],
                    maxdiam_m=st["maxdiam_m"], mindeltav=st["mindeltav"],
                    extremapct=st["extremapct"])

    def _azshear_filter(self):
        st = self.settings
        if "AzShear" not in st["criterion"]:
            return None
        return {"min_azshear": st["min_azshear"], "polarity": st["polarity"],
                "radius_m": st["azshear_radius_m"]}

    def begin_box(self):
        if self.app.volume is None:
            messagebox.showinfo("Vortex tracking", "Open a radar file first.")
            return
        self.box_picking = True
        self._box_start = None
        self.app.cursor_var.set("Vortex tracking: drag a box around the vortex  (Esc / right-click to cancel)")
        self.app.bind("<Escape>", self.cancel_box, add="+")

    def cancel_box(self, *_):
        if self.box_picking or self._box_start is not None:
            self.box_picking = False
            self._box_start = None
            self._preview = None
            self.app.cursor_var.set("Hold Ctrl over the radar for the cursor readout")
            self._redraw_all()

    def box_press(self, panel, x, y):
        self._box_panel = panel
        self._box_start = (x, y)
        self._preview = (x, x, y, y)

    def box_drag(self, x, y):
        if self._box_start is None:
            return
        import time
        now = time.monotonic()
        if now - getattr(self, "_drag_t", 0.0) < 0.03:
            return
        self._drag_t = now
        x0, y0 = self._box_start
        self._preview = (min(x0, x), max(x0, x), min(y0, y), max(y0, y))
        self._redraw_all()

    def box_release(self):
        if self._box_start is None:
            return
        box = self._preview
        panel = self._box_panel
        self._box_start = None
        self._preview = None
        self.box_picking = False
        self.app.cursor_var.set("Hold Ctrl over the radar for the cursor readout")
        if box is None or (box[1] - box[0]) < 0.05 or (box[3] - box[2]) < 0.05:
            self._redraw_all()
            messagebox.showinfo("Vortex tracking", "The box is too small - drag a larger area.")
            return
        self.user_box = box
        self._box_src = (self._current_path(), int(self.app.sweep_index.get()))
        self._seed_and_track(panel, box)


    def manual_panel(self):
        """Open the manual-tracking control window (Start / Stop / Skip / Undo)."""
        if self.app.volume is None:
            messagebox.showinfo("Manual vortex tracking", "Open a radar file first.")
            return
        if self._man_win is not None:
            try:
                self._man_win.lift()
                return
            except Exception:
                self._man_win = None
        win = tk.Toplevel(self.app)
        win.title("Manual vortex tracking")
        win.transient(self.app)
        self._man_win = win
        self._man_status = tk.StringVar(value="Stopped.")
        tk.Label(win, textvariable=self._man_status, justify="left", anchor="w", width=56, wraplength=420).pack(
            padx=10, pady=(10, 4), fill="x")
        row = tk.Frame(win)
        row.pack(padx=10, pady=6)
        self._man_btns = {}
        for key, text, cmd in (("start", "Start", self.manual_start), ("stop", "Stop + analyze", self.manual_stop),
                               ("skip", "Skip frame", self.manual_skip), ("undo", "Undo last", self.manual_undo)):
            b = tk.Button(row, text=text, width=13, command=cmd)
            b.pack(side="left", padx=3)
            self._man_btns[key] = b
        tk.Label(win, justify="left", anchor="w", wraplength=420, fg="#555555",
                 text="Start, then left-click the vortex center on each frame (or, if Settings > How each frame is picked is "
                      "set to two clicks, the inbound gate and the outbound gate: the center is their midpoint and the RMW "
                      "half their separation). After a click the viewer moves to the "
                      "next sweep (then the next file). Skip frame moves on without a detection; Undo removes the last "
                      "one and steps back. Stop builds the track, Vgmax swath and plots.").pack(padx=10, pady=(0, 10))
        win.protocol("WM_DELETE_WINDOW", self._man_close)
        self._man_refresh()

    def _man_close(self):
        if self.manual_active and self._man and not messagebox.askyesno(
                "Manual vortex tracking", "Stop and analyze the clicks so far?\n(No = keep clicking.)"):
            return
        if self.manual_active:
            self.manual_stop()
        w, self._man_win = self._man_win, None
        if w is not None:
            w.destroy()

    def _man_refresh(self, msg=None):
        if self._man_win is None:
            return
        n = len(self._man)
        base = (f"Manual tracking ON - click the vortex center.  {n} detection(s)." if self.manual_active
                else f"Stopped.  {n} detection(s) from the last run." if n else "Stopped.")
        self._man_status.set(msg or base)
        st = {"start": "disabled" if self.manual_active else "normal",
              "stop": "normal" if self.manual_active else "disabled",
              "skip": "normal" if self.manual_active else "disabled",
              "undo": "normal" if self.manual_active and self._man else "disabled"}
        for k, b in self._man_btns.items():
            b.config(state=st[k])

    def manual_start(self):
        if self.app.volume is None:
            messagebox.showinfo("Manual vortex tracking", "Open a radar file first.")
            return
        self.manual_active = True
        self.box_picking = False
        self._man_pend = None
        self.app.bind("<Escape>", self.manual_cancel, add="+")
        self._man = []
        self.dets, self.track_ids, self.tracks, self.tracked = [], [], [], False
        self.swath = self.swath_grid = None
        self.user_box = self._box_src = None
        self.notes = []
        self.app.cursor_var.set("Manual vortex tracking: left-click the vortex center on each frame")
        self._man_refresh()
        self._redraw_all()

    def _man_sync(self):
        n = len(self._man)
        self.dets = list(self._man)
        self.track_ids = [1] * n
        self.tracks = [list(range(n))] if n else []
        self.tracked = False
        for i, d in enumerate(self.dets):
            d["seed"] = (i == 0)
        self._redraw_all()

    def manual_click(self, panel, x, y):
        app = self.app
        if app.volume is None:
            return
        path, si = self._current_path(), int(app.sweep_index.get())
        if "loading" in str(app.file_var.get()):
            self._man_refresh("The file is still loading - click again in a moment.")
            return
        sw = app.volume.sweeps[si]
        if getattr(sw, "scan_type", "ppi") == "rhi":
            self._man_refresh("This sweep is an RHI - manual tracking needs PPI sweeps.")
            return
        pf = panel.current_field_info() if panel is not None else None
        field = self._pick_field(sw, pf[0] if pf else None)
        if field is None:
            self._man_refresh("No velocity field in this sweep.")
            return
        why = []
        two = str(self.settings.get("manual_pick", "")).lower().startswith("two")
        if two:
            pend = self._man_pend
            if pend is None or (pend[0], pend[1]) != (path, si):      # first pick of this frame
                self._man_pend = (path, si, x, y)
                self._man_refresh("First gate picked - now click the other one (one inbound, one outbound). "
                                  "Right-click or Esc cancels the pick.")
                self._redraw_all()
                return
        try:
            if two:
                det = detect_from_gates(sw, field, (pend[2], pend[3]), (x, y), app.volume.latitude, app.volume.longitude,
                                        file_id=path, sweep_index=si, vol=app.volume, why=why)
                self._man_pend = None
                if det is not None:
                    det["pick_gates"] = True
            else:
                det = detect_at_point(sw, field, (x, y), app.volume.latitude, app.volume.longitude,
                                      radius_km=float(self.settings.get("fit_radius_km", 1.0) or 1.0),
                                      file_id=path, sweep_index=si, vol=app.volume, why=why)
        except Exception as e:
            import traceback
            print(traceback.format_exc())
            self._man_refresh(f"Detection failed: {e}")
            return
        if det is None:
            self._man_refresh("No vortex fit here: " + (why[0] if why else "unknown") + ".")
            return
        # one detection per frame: a second click on the same sweep replaces the first
        self._man = [d for d in self._man if not (d["file"] == path and d["sweep"] == si)]
        self._man.append(det)
        self._man_sync()
        self._man_refresh(f"{len(self._man)} detection(s).  Last: RMW {det['rmw_m']:.0f} m, "
                          f"dV {det['delta_v']:.0f} m/s.")
        if int(self.settings.get("manual_advance", 1)):
            self._man_advance()

    def _man_advance(self):
        """Move the viewer to the next PPI sweep of this file, else sweep 0 of the next file. With "same sweep" on (the default)
        it goes straight to the next file at the same sweep number instead."""
        app = self.app
        vol = app.volume
        si = int(app.sweep_index.get())
        same = bool(self.settings.get("same_sweep", 1))
        for j in (() if same else range(si + 1, len(vol.sweeps))):
            if getattr(vol.sweeps[j], "scan_type", "ppi") != "rhi" and vol.sweeps[j].fields:
                app.sweep_index.set(j)
                app._schedule_refresh()
                return True
        files = list(getattr(app, "file_list", []) or [])
        if files and app.file_index < len(files) - 1:
            app.sweep_index.set(si if same else 0)
            app.file_index += 1
            app._schedule_load()
            return True
        self._man_refresh(f"{len(self._man)} detection(s). That was the last frame - press Stop + analyze.")
        return False

    def manual_skip(self):
        if self.manual_active and self.app.volume is not None:
            self._man_pend = None
            self._man_advance()

    def manual_undo(self):
        if self.manual_active and self._man_pend is not None:        # take back a half-finished two-click frame first
            self._man_pend = None
            self._man_refresh("Pick canceled.")
            self._redraw_all()
            return
        if not (self.manual_active and self._man):
            return
        d = self._man.pop()
        self._man_sync()
        app = self.app
        files = list(getattr(app, "file_list", []) or [])
        if d["file"] != self._current_path() and d["file"] in files:
            app.file_index = files.index(d["file"])
            app.sweep_index.set(d["sweep"])
            app._schedule_load()
        else:
            app.sweep_index.set(d["sweep"])
            app._schedule_refresh()
        self._man_refresh()

    def manual_cancel(self, *_):
        if self.manual_active and self._man_pend is not None:
            self._man_pend = None
            self._man_refresh("Pick canceled.")
            self._redraw_all()
            return
        if self.manual_active:
            self.manual_active = False
            self.app.cursor_var.set("Hold Ctrl over the radar for the cursor readout")
            self._man_refresh()

    def manual_stop(self):
        """End manual mode: sort the clicks, track them, add the Vgmax swath and open the results."""
        app, st = self.app, self.settings
        self.manual_active = False
        app.cursor_var.set("Hold Ctrl over the radar for the cursor readout")
        dets = sorted(self._man, key=lambda d: (d["time"], d["sweep"]))
        self._man_refresh()
        if not dets:
            return
        clicks = list(dets)
        self.notes = []
        if st.get("same_sweep", 1) and st.get("fill_column", 1):
            app.cursor_var.set("Filling the other tilts of each volume…")
            app.update_idletasks()
            self.swath = None
            extra = self._man_fill(clicks)
            dets = sorted(clicks + extra, key=lambda d: (d["time"], d["sweep"]))
        track = list(range(len(dets)))
        track_vortices(dets, track, deltz=st["deltz"])
        self._finalize_w21(dets)
        self._man = list(clicks)
        self.dets, self.track_ids, self.tracks, self.tracked = dets, [1] * len(dets), [track], True
        for d in dets:
            d["seed"] = (d is clicks[0])
        self.notes = [f"Manual track: {len(clicks)} click(s), field {dets[0]['field']}, RMW fit radius "
                      f"{float(st.get('fit_radius_km', 1.0)):g} km (axisymmetric-patch rule)."] + self.notes
        if len(dets) > len(clicks):
            self.notes.append(f"Other tilts: {len(dets) - len(clicks)} detection(s) filled in automatically.")
        if len(clicks) < 4:
            self.notes.append("Fewer than 4 clicks: track motion (Vp) is not computed, so Vgmax has no translation term. "
                              "Click at least 4 frames.")
        self.swath, self.swath_grid, self._visited = None, None, []
        half = max(0.2, float(st.get("manual_half_km", 1.5) or 1.5))
        try:
            app.cursor_var.set("Building the wind swath…")
            app.update_idletasks()
            vc = (None, None)
            for d in dets:
                path = d["file"]
                if vc[0] != path:
                    vc = (path, app.volume if path == self._current_path() else app._load_fn(path))
                vol = vc[1]
                sw = vol.sweeps[d["sweep"]]
                if self.swath is None:
                    self.swath = WindSwath(dets[0]["lat"], dets[0]["lon"], st["swath_smooth_m"])
                    self._swath_meta = {"sensor": str(getattr(vol, "radar_name", "") or "Radar"),
                                        "alt": _sane_alt(getattr(vol, "altitude", 0.0) or 0.0),
                                        "radar_lat": float(vol.latitude), "radar_lon": float(vol.longitude),
                                        "unix": float(dets[0]["time"])}
                cx, cy = d["x_km"], d["y_km"]
                d["vg_box"] = (cx - half, cx + half, cy - half, cy + half)
                self.swath.add(sw, d["field"], (cx - half, cx + half, cy - half, cy + half),
                               vol.latitude, vol.longitude, det=d)
                if path not in self._visited:
                    self._visited.append(path)
            self.swath_grid = self._make_swath_grid()
            self._add_swath_field()
            self._add_vgmax_field()
        except Exception as e:
            import traceback
            print(traceback.format_exc())
            self.notes.append(f"Swath not built: {e}")
        finally:
            app.cursor_var.set("Hold Ctrl over the radar for the cursor readout")
        self._redraw_all()
        self._show_results(f"manual track ({len(dets)} detections)")

    def rerun_box(self):
        if self.user_box is None or self._box_src is None:
            messagebox.showinfo("Vortex tracking", "Draw a search box first.")
            return
        self._seed_and_track(None, self.user_box)

    def _seed_and_track(self, panel, box):
        app, st = self.app, self.settings
        path, si = self._box_src
        try:
            vol = app.volume if path == self._current_path() else app._load_fn(path)
            sw = vol.sweeps[si]
        except Exception as e:
            messagebox.showerror("Vortex tracking", f"Could not load the seed sweep:\n{e}")
            return
        if getattr(sw, "scan_type", "ppi") == "rhi":
            messagebox.showinfo("Vortex tracking", "Tracking needs PPI sweeps.")
            return
        if panel is not None:
            pf = panel.current_field_info()
            pfield = pf[0] if pf else None
        else:
            pfield = self._panel_field()
        field = self._pick_field(sw, pfield)
        if field is None:
            messagebox.showinfo("Vortex tracking", "No velocity field in the seed sweep.")
            return
        kw = self._box_kwargs()
        try:
            app.cursor_var.set("Searching the box…")
            app.update_idletasks()
            why = []
            self._sync_fit()
            seed = detect_in_box(sw, field, box, vol.latitude, vol.longitude,
                                 file_id=path, sweep_index=si, vol=vol, why=why, **kw)
        except Exception as e:
            import traceback
            print(traceback.format_exc())
            messagebox.showerror("Vortex tracking", f"Detection failed:\n\n{e}")
            return
        finally:
            app.cursor_var.set("Hold Ctrl over the radar for the cursor readout")
        if seed is None:
            self.dets, self.track_ids, self.tracks, self.tracked = [], [], [], False
            self._redraw_all()
            messagebox.showinfo(
                "Vortex tracking",
                "No vortex found in the box with the current criteria "
                f"({st['criterion']}, {st['polarity'].lower()}, azimuthal shear >= {st['min_azshear']:g} 1/s, "
                f"dV >= {st['mindeltav']:g} m/s).\n\n"
                + ("Why: " + why[0] + ".\n\n" if why else "")
                + f"Field searched: {field}. Drag a different box or relax the thresholds in Settings.")
            return
        seed["seed"] = True
        self.notes = [f"Seed: {os.path.basename(path)} sweep {si}, field {field}, "
                      f"criterion {st['criterion']} / {st['polarity'].lower()}."]
        dets = [seed]
        self.swath = WindSwath(seed["lat"], seed["lon"], st["swath_smooth_m"])
        self.swath.add(sw, field, box, vol.latitude, vol.longitude, det=seed)
        self._visited = [path]
        self._swath_meta = {"sensor": str(getattr(vol, "radar_name", "") or "Radar"),
                            "alt": _sane_alt(getattr(vol, "altitude", 0.0) or 0.0),
                            "radar_lat": float(vol.latitude), "radar_lon": float(vol.longitude),
                            "unix": float(seed["time"])}
        extra0 = []
        if st.get("same_sweep", 1) and st.get("fill_column", 1):
            extra0 = self._fill_volume(vol, path, seed, si, field, (0.0, 0.0), 0.5 * (box[1] - box[0]), 0.5 * (box[3] - box[2]))
        files = list(getattr(app, "file_list", []) or [])
        if st["track_after_seed"] and path in files:
            half_x, half_y = 0.5 * (box[1] - box[0]), 0.5 * (box[3] - box[2])
            fwd, why_f = self._walk(+1, files, files.index(path), vol, seed, si, field, half_x, half_y)
            bwd, why_b = self._walk(-1, files, files.index(path), vol, seed, si, field, half_x, half_y)
            dets = list(reversed(bwd)) + [seed] + fwd
            self.notes.append(f"Forward: {len(fwd)} detection(s), {why_f}.")
            self.notes.append(f"Backward: {len(bwd)} detection(s), {why_b}.")
        dets.extend(extra0)
        nfill = sum(1 for d in dets if d.get("column_fill"))
        if nfill:
            self.notes.append(f"Other tilts: {nfill} detection(s) filled in automatically around the tracked sweep.")
        dets.sort(key=lambda d: (d["time"], d["sweep"]))
        track = list(range(len(dets)))
        track_vortices(dets, track, deltz=st["deltz"])
        self._finalize_w21(dets)
        self.dets, self.track_ids = dets, [1] * len(dets)
        self.tracks, self.tracked = [track], True
        self.swath_grid = self._make_swath_grid()
        self._add_swath_field()
        self._add_vgmax_field()
        self._redraw_all()
        self._show_results(f"box track ({len(dets)} detections)")

    def _sync_fit(self):
        """Hand the RMW-fit patch radius to the detector (a module setting, like the W21 fold)."""
        import dreader_detect
        try:
            r = float(self.settings.get("fit_radius_km", 1.0))
        except (TypeError, ValueError):
            r = 1.0
        dreader_detect.FIT_RADIUS_KM = r if r > 0 else 1.0

    def _finalize_w21(self, dets):
        import dreader_modes
        dreader_modes.W21_FOLD_THETA = bool(self.settings.get("w21_fold", 1))
        finalize_vgmax(dets, float(self.settings.get("beamwidth", 1.0) or 1.0))

    def _swath_is_vgmax(self):
        return str(self.settings.get("swath_product", SWATH_PRODUCTS[0])).startswith("Vgmax")

    def _make_swath_grid(self):
        if not self.swath:
            return None
        return self.swath.grid(self.settings["swath_res_m"], "vgmax" if self._swath_is_vgmax() else "velmag")

    def _add_swath_field(self):
        """Put the swath on every visited volume as the plottable field VGMAX_SWATH (or VMAG_SWATH)."""
        app, name = self.app, ("VGMAX_SWATH" if self._swath_is_vgmax() else "VMAG_SWATH")
        if self.swath_grid is None:
            return
        n = 0
        for path in self._visited:
            try:
                vol = app.volume if path == self._current_path() else app._load_fn(path)
            except Exception:
                continue
            for sw in vol.sweeps:
                if getattr(sw, "scan_type", "ppi") == "rhi" or not sw.fields:
                    continue
                try:
                    sw.fields[name] = swath_field_for_sweep(sw, self.swath_grid, self.swath.ref,
                                                            vol.latitude, vol.longitude)
                    n += 1
                except Exception:
                    pass
            fn = getattr(vol, "field_names", None)
            if fn is not None and name not in fn:
                fn.append(name)
        if not n:
            return
        for panel in app.panels:
            vals = list(panel.field_combo["values"])
            if name not in vals:
                vals.append(name)
                panel.field_combo["values"] = vals
        self.notes.append(f"Field {name} added to {len(self._visited)} file(s): pick it in the field "
                          f"dropdown to plot the swath on the radar canvas.")
        app._invalidate_render_cache(field_name=name)
        app._schedule_refresh()

    def _add_vgmax_field(self):
        """VADJ and VG_ADJ on every tracked sweep: the tracked velocity field times the aspect-ratio correction (VADJ,
        signed) and the ground-relative version (VG_ADJ: Alexander's signed cross-beam translation term by default, or the Wurman 2021
        Vgmax magnitude, plus the optional beam-height scale),
        inside that detection's box (box tracking) or click window (manual). Same function as the recipe op
        vortex_adjust, so the two agree."""
        if not int(self.settings.get("vgmax_field", 1)):
            return
        app, st = self.app, self.settings
        names = ("VADJ", "VG_ADJ")
        half = max(0.2, float(st.get("manual_half_km", 1.5) or 1.5))
        factor = "dreader" if str(st.get("adj_factor", "")).lower().startswith("d") else "w21"
        whole = str(st.get("adj_window", "")).lower().startswith("whole")
        method = "w21" if str(st.get("adj_vg_method", "")).lower().startswith("w") else "alexander"
        n, files = 0, []
        for d in self.dets:
            if "vda" not in d:
                continue
            box = d.get("vg_box") or d.get("box")
            path = d["file"]
            try:
                vol = app.volume if path == self._current_path() else app._load_fn(path)
                sw = vol.sweeps[d["sweep"]]
                res = vadj_for_point(sw, d["field"], (d["x_km"], d["y_km"]), vp=d.get("vp", 0.0),
                                     fit_override=({"fit_diam_m": d["fit_diam_m"], "ext_min": d["ext_min"], "ext_max": d["ext_max"]}
                                                   if d.get("pick_gates") else None),
                                     vp_dir=d.get("trans_dir", 0.0) or 0.0,
                                     beamwidth_deg=float(st.get("beamwidth", 1.0) or 1.0), factor=factor,
                                     half_km=half, fit_radius_km=float(st.get("fit_radius_km", 1.0) or 1.0), box_km=box,
                                     whole=whole, taper_km=float(st.get("adj_taper_km", 3.0) or 3.0),
                                     method=method, height_alpha=float(st.get("adj_height_alpha", 0.0) or 0.0),
                                     height_floor_m=float(st.get("adj_height_floor_m", 100.0) or 100.0))
            except Exception:
                continue
            if res is None:
                continue
            sw.fields[names[0]], sw.fields[names[1]] = res["vadj"], res["vg_adj"]
            n += 1
            if path not in files:
                files.append(path)
            fn = getattr(vol, "field_names", None)
            for nm in names:
                if fn is not None and nm not in fn:
                    fn.append(nm)
        if not n:
            return
        for panel in app.panels:
            vals = list(panel.field_combo["values"])
            for nm in names:
                if nm not in vals:
                    vals.append(nm)
            panel.field_combo["values"] = vals
        self.notes.append(f"Fields VADJ (aspect-corrected velocity) and VG_ADJ (ground-relative, {method}) "
                          f"added to {n} tracked sweep(s) in {len(files)} file(s).")
        app._invalidate_render_cache(field_name=names[1])
        app._schedule_refresh()

    def _same_sweep_index(self, vol, seed_si, seed_el):
        """The sweep of *vol* that counts as 'the same sweep' as the seed's: the same index when its elevation still matches
        (within 0.3 deg), else the PPI sweep with the nearest fixed angle (within 0.5 deg), else None (skip this file)."""
        sweeps = vol.sweeps
        def el(i):
            return float(getattr(sweeps[i], "fixed_angle", 0.0) or 0.0)
        ppi = [i for i, sw in enumerate(sweeps) if getattr(sw, "scan_type", "ppi") != "rhi" and sw.fields]
        if seed_si in ppi and abs(el(seed_si) - seed_el) <= 0.3:
            return seed_si
        near = sorted((abs(el(i) - seed_el), i) for i in ppi)
        return near[0][1] if near and near[0][0] <= 0.5 else None

    def _fill_volume(self, vol, path, anchor, tracked_si, field, v, half_x, half_y):
        """(tracked_si None: no tilt of this volume is the tracked one, so every PPI tilt is searched, lowest first.)
        Detect the tracked vortex on every other PPI tilt of one volume, so a time-height plot gets a whole column
        without anyone tracking each tilt. The search box for a tilt is centered on the anchor detection moved by the
        track velocity *v* (km/s east, north) to that tilt's time, plus the offset found on the previous tilt, so a
        vortex that leans with height is followed up and down from the tracked tilt. A chain stops after max_misses
        tilts in a row without a detection. Returns detection dicts marked column_fill."""
        st = self.settings
        kw = self._box_kwargs()
        scale = float(st.get("follow_scale", 1.0) or 1.0)
        max_miss = int(st.get("max_misses", 4))
        tlim = float(st.get("maxtimediff", 600.0))
        cand = []
        for si, sw in enumerate(vol.sweeps):
            if si == tracked_si or getattr(sw, "scan_type", "ppi") == "rhi" or not sw.fields:
                continue
            cand.append((float(getattr(sw, "fixed_angle", 0.0) or 0.0), sweep_time(sw, vol, 0), si, sw))
        if tracked_si is None:                      # nothing matched the tracked sweep: work up from the lowest tilt
            base_el = min((c[0] for c in cand), default=0.0)
        else:
            base_el = float(getattr(vol.sweeps[tracked_si], "fixed_angle", 0.0) or 0.0)
        above = sorted([c for c in cand if c[0] >= base_el], key=lambda c: (c[0], c[1]))
        below = sorted([c for c in cand if c[0] < base_el], key=lambda c: (-c[0], c[1]))
        ref = (anchor["lat"], anchor["lon"])
        out = []
        for chain in (above, below):
            off, miss = (0.0, 0.0), 0
            for _el, t, si, sw in chain:
                dt = t - float(anchor["time"])
                if abs(dt) > tlim:
                    continue
                fld = field if field in sw.fields else self._pick_field(sw, None)
                if fld is None:
                    continue
                plat, plon = xy_km_to_latlon(v[0] * dt + off[0], v[1] * dt + off[1], *ref)
                cx, cy = latlon_to_xy_km(plat, plon, vol.latitude, vol.longitude)
                grow = 1.0 + 0.25 * miss
                hx, hy = half_x * scale * grow, half_y * scale * grow
                box = (cx - hx, cx + hx, cy - hy, cy + hy)
                det = detect_in_box(sw, fld, box, vol.latitude, vol.longitude, file_id=path, sweep_index=si, vol=vol, **kw)
                if det is None:
                    miss += 1
                    if miss > max_miss:
                        break
                    continue
                miss = 0
                det["column_fill"] = True
                out.append(det)
                if self.swath is not None:
                    self.swath.add(sw, fld, box, vol.latitude, vol.longitude, det=det)
                dx, dy = latlon_to_xy_km(det["lat"], det["lon"], *ref)
                off = (dx - v[0] * dt, dy - v[1] * dt)
        return out

    def _pseudo_anchor(self, fol, vol):
        """Where the follower expects the vortex at the first PPI sweep of *vol*, as an anchor for _fill_volume; None when
        that is further than maxtimediff from the last detection."""
        times = [sweep_time(sw, vol, 0) for sw in vol.sweeps if getattr(sw, "scan_type", "ppi") != "rhi" and sw.fields]
        if not times:
            return None
        t = min(times)
        last = fol.hist[-1]
        dt = t - float(last["time"])
        if abs(dt) > fol.maxtimediff:
            return None
        v = fol.v if fol.predict else (0.0, 0.0)
        ex, ey = fol._enu(last)
        lat, lon = xy_km_to_latlon(ex + v[0] * dt, ey + v[1] * dt, *fol.ref)
        return {"lat": lat, "lon": lon, "time": t}

    def _man_fill(self, clicks):
        """Fill the other tilts of every volume the manual clicks touch; returns the extra detections."""
        app, st = self.app, self.settings
        half = max(0.2, float(st.get("manual_half_km", 1.5) or 1.5))
        extra, cache = [], (None, None)
        for k, d in enumerate(clicks):
            lo, hi = clicks[max(k - 1, 0)], clicks[min(k + 1, len(clicks) - 1)]
            span = float(hi["time"]) - float(lo["time"])
            v = (0.0, 0.0)
            if abs(span) >= 20.0:
                (x0, y0), (x1, y1) = (latlon_to_xy_km(q["lat"], q["lon"], d["lat"], d["lon"]) for q in (lo, hi))
                v = ((x1 - x0) / span, (y1 - y0) / span)
            path = d["file"]
            try:
                if cache[0] != path:
                    cache = (path, app.volume if path == self._current_path() else app._load_fn(path))
                extra.extend(self._fill_volume(cache[1], path, d, d["sweep"], d["field"], v, half, half))
            except Exception as e:
                self.notes.append(f"{os.path.basename(path)}: other tilts not filled ({e})")
        return extra

    def _walk(self, sign, files, seed_fi, seed_vol, seed, seed_si, field, half_x, half_y):
        """Follow the seeded vortex forward (+1) or backward (-1) through the folder."""
        app, st = self.app, self.settings
        fol = BoxFollower(seed, half_x, half_y, predict=bool(st["predict"]),
                          scale=st["follow_scale"], max_misses=int(st["max_misses"]),
                          maxtimediff=st["maxtimediff"])
        kw = self._box_kwargs()
        same = bool(st.get("same_sweep", 1))
        fill = same and bool(st.get("fill_column", 1))
        seed_el = float(getattr(seed_vol.sweeps[seed_si], "fixed_angle", 0.0) or 0.0)
        seed_vt = sweep_time(seed_vol.sweeps[seed_si], seed_vol, 0)
        seed_key = (seed_vt, seed_si)
        out = []
        why = "end of folder"
        indices = range(seed_fi, len(files)) if sign > 0 else range(seed_fi, -1, -1)
        for fi in indices:
            path = files[fi]
            app.cursor_var.set(f"Tracking {'forward' if sign > 0 else 'backward'}: "
                               f"{fi + 1}/{len(files)} {os.path.basename(path)}…")
            app.update_idletasks()
            try:
                vol = seed_vol if fi == seed_fi else app._load_fn(path)
            except Exception as e:
                self.notes.append(f"{os.path.basename(path)}: {e}")
                continue
            if path not in self._visited:
                self._visited.append(path)
            sweeps = []
            want = self._same_sweep_index(vol, seed_si, seed_el) if same else None
            for si, sw in enumerate(vol.sweeps):
                if getattr(sw, "scan_type", "ppi") == "rhi":
                    continue
                if same and si != want:
                    continue
                key = (sweep_time(sw, vol, 0), si)
                if fi == seed_fi and ((sign > 0 and key <= seed_key) or (sign < 0 and key >= seed_key)):
                    continue
                sweeps.append((key, si, sw))
            sweeps.sort(key=lambda x: x[0], reverse=(sign < 0))
            got = False
            for key, si, sw in sweeps:
                fld = field if field in sw.fields else self._pick_field(sw, None)
                if fld is None:
                    continue
                box = fol.box_for(key[0], vol.latitude, vol.longitude)
                if box is None:
                    why = f"stopped: next sweep more than {st['maxtimediff']:.0f} s from the last detection"
                    app.cursor_var.set("Hold Ctrl over the radar for the cursor readout")
                    return out, why
                self._sync_fit()
                det = detect_in_box(sw, fld, box, vol.latitude, vol.longitude,
                                    file_id=path, sweep_index=si, vol=vol, **kw)
                if det is not None:
                    got = True
                    out.append(det)
                    fol.accept(det)
                    if self.swath is not None:
                        self.swath.add(sw, fld, box, vol.latitude, vol.longitude, det=det)
                    if fill:
                        out.extend(self._fill_volume(vol, path, det, si, fld, fol.v if fol.predict else (0.0, 0.0), half_x, half_y))
                elif fol.miss():
                    why = f"stopped: lost the vortex ({int(st['max_misses'])}+ sweeps in a row with no detection)"
                    app.cursor_var.set("Hold Ctrl over the radar for the cursor readout")
                    return out, why
            if fill and not got and fi != seed_fi:
                # this volume has no tilt matching the tracked one (or the vortex was missed there): look for it on the
                # other tilts around where the track says it should be
                anc = self._pseudo_anchor(fol, vol)
                if anc is not None:
                    extra = self._fill_volume(vol, path, anc, None, field, fol.v if fol.predict else (0.0, 0.0), half_x, half_y)
                    if extra:
                        out.extend(extra)
                        fol.accept(min(extra, key=lambda d: d["elevation"]))
        app.cursor_var.set("Hold Ctrl over the radar for the cursor readout")
        return out, why

    def run_sweep(self):
        app, st = self.app, self.settings
        if app.volume is None:
            messagebox.showinfo("Vortex detection", "Open a radar file first.")
            return
        si = max(0, min(len(app.volume.sweeps) - 1, app.sweep_index.get()))
        sw = app.volume.sweeps[si]
        if getattr(sw, "scan_type", "ppi") == "rhi":
            messagebox.showinfo("Vortex detection", "Detection needs a PPI sweep.")
            return
        field = self._pick_field(sw, self._panel_field())
        if field is None:
            messagebox.showinfo("Vortex detection", "No velocity field in this sweep.")
            return
        try:
            app.cursor_var.set("Detecting vortices…")
            app.update_idletasks()
            self._sync_fit()
            dets = detect_vortices(sw, field, app.volume.latitude, app.volume.longitude,
                                   maxdiam_m=st["maxdiam_m"], mindeltav=st["mindeltav"],
                                   extremapct=st["extremapct"], maxtors=int(st["maxtors"]),
                                   file_id=self._current_path(), sweep_index=si, vol=app.volume,
                                   azshear_filter=self._azshear_filter())
        except Exception as e:
            import traceback
            print(traceback.format_exc())
            messagebox.showerror("Vortex detection", f"Detection failed:\n\n{e}")
            return
        finally:
            app.cursor_var.set("Hold Ctrl over the radar for the cursor readout")
        self.dets = dets
        self.track_ids = [0] * len(dets)
        self.tracks = []
        self.tracked = False
        self.notes = []
        self._redraw_all()
        self._show_results(f"sweep {si}  ({field})")

    def run_folder(self):
        app, st = self.app, self.settings
        files = list(getattr(app, "file_list", []) or [])
        if not files or app._load_fn is None:
            messagebox.showinfo("Vortex tracking", "Open a folder of radar files first (Ctrl+D).")
            return
        if not messagebox.askokcancel(
                "Vortex detection + tracking (all vortices)",
                f"Run detection on every sweep of all {len(files)} file(s), then isolate and "
                "track every vortex found?\n\nTo follow a single vortex use 'Vortex tracking: draw "
                "search box…' instead - it avoids most false tracks."):
            return
        pfield = self._panel_field()
        dets, errors = [], []
        try:
            for i, path in enumerate(files):
                app.cursor_var.set(f"Detecting {i + 1}/{len(files)}: {os.path.basename(path)}…")
                app.update_idletasks()
                try:
                    vol = app._load_fn(path)
                    for si, sw in enumerate(vol.sweeps):
                        if getattr(sw, "scan_type", "ppi") == "rhi":
                            continue
                        field = self._pick_field(sw, pfield)
                        if field is None:
                            continue
                        self._sync_fit()
                        dets += detect_vortices(
                            sw, field, vol.latitude, vol.longitude,
                            maxdiam_m=st["maxdiam_m"], mindeltav=st["mindeltav"],
                            extremapct=st["extremapct"], maxtors=int(st["maxtors"]),
                            file_id=path, sweep_index=si, vol=vol,
                            azshear_filter=self._azshear_filter())
                except Exception as e:
                    errors.append(f"{os.path.basename(path)}: {e}")
            dets.sort(key=lambda d: (d["time"], d["sweep"]))
            app.cursor_var.set("Isolating and tracking…")
            app.update_idletasks()
            tracks = isolate_detections(dets, st["maxtimediff"], st["maxelevdiff"],
                                        st["maxlatdiff"], st["maxlondiff"], int(st["mindetects"]))
            for t in tracks:
                track_vortices(dets, t, deltz=st["deltz"])
            self._finalize_w21(dets)
        finally:
            app.cursor_var.set("Hold Ctrl over the radar for the cursor readout")
        ids = [0] * len(dets)
        for k, t in enumerate(tracks, 1):
            for i in t:
                ids[i] = k
        self.dets, self.track_ids, self.tracks, self.tracked = dets, ids, tracks, True
        self.notes = []
        self._redraw_all()
        self._show_results(f"folder ({len(files)} files)", errors)

    def clear(self):
        self.manual_active = False
        self._man_pend = None
        self._man = []
        self.dets, self.track_ids, self.tracks, self.tracked = [], [], [], False
        self.user_box = None
        self._box_src = None
        self._preview = None
        self.swath = self.swath_grid = None
        self._redraw_all()

    def sync_visibility(self, sweep_index):
        if self.dets or self._preview is not None:
            self._redraw_all()

    def _overlay_for_current(self):
        path = self._current_path()
        si = int(self.app.sweep_index.get())
        segs, pts, labels, rects = [], [], [], []
        for i, d in enumerate(self.dets):
            if d["sweep"] != si or d["file"] != path:
                continue
            segs.append(_circle_segments(d["x_km"], d["y_km"], 0.5 * d["diameter_m"] / 1000.0))
            pts.append([d["x_km"], d["y_km"], 0.0])
            tid = self.track_ids[i] if i < len(self.track_ids) else 0
            labels.append((d["x_km"], d["y_km"], f" {tid}" if tid > 0 else " ·"))
            if d.get("box"):
                rects.append(_rect_segments(*d["box"]))
        if self._preview is not None:
            rects.append(_rect_segments(*self._preview))
        ov = {"segments": np.vstack(segs) if segs else None,
              "points": np.array(pts, dtype="float32") if pts else None,
              "labels": labels,
              "rects": np.vstack(rects) if rects else None}
        ov.update(self._track_overlay())
        return ov

    def _track_overlay(self):
        """Every tracked detection (all sweeps) mapped into the loaded radar's frame.

        The seed is a large red marker; the other detections are small markers in
        their vortex's color, optionally joined by a path. Positions go through
        lat/lon, so they land correctly on whichever radar volume is displayed.
        """
        empty = {"trk_points": None, "trk_segments": None, "trk_seg_colors": None,
                 "trk_face": None, "trk_size": None}
        vol = self.app.volume
        pend = self._man_pend
        if pend is not None and not (vol is not None and pend[0] == self._current_path() and pend[1] == int(self.app.sweep_index.get())):
            pend = None
        if vol is None or (not self.dets and pend is None) or (self.track_mode == "Off" and pend is None):
            return empty
        pos, face, size, segs, seg_cols = [], [], [], [], []
        if pend is not None:                                   # first pick of a two-click frame
            pos.append([pend[2], pend[3], 0.0]); face.append((0.0, 1.0, 1.0, 1.0)); size.append(11)
        if self.track_mode == "Off":
            return {"trk_points": np.array(pos, dtype="float32"), "trk_segments": None, "trk_seg_colors": None,
                    "trk_face": face, "trk_size": np.array(size, dtype="float32")}
        groups = self.tracks if self.tracks else [[i for i, d in enumerate(self.dets)]]
        for k, idxs in enumerate(groups):
            col = _rgba(_COLORS[k % len(_COLORS)])
            prev = None
            for i in sorted(idxs, key=lambda j: self.dets[j]["time"]):
                d = self.dets[i]
                x, y = latlon_to_xy_km(d["lat"], d["lon"], vol.latitude, vol.longitude)
                pos.append([x, y, 0.0])
                if d.get("seed"):
                    face.append((1.0, 0.0, 0.0, 1.0))
                    size.append(13)
                else:
                    face.append((1.0, 1.0, 0.0, 1.0) if len(groups) == 1 else col)
                    size.append(6)
                if prev is not None and self.track_mode == "Path + points":
                    segs += [[prev[0], prev[1], 0.0], [x, y, 0.0]]
                    seg_cols += [col, col]
                prev = (x, y)
        if not pos:
            return empty
        return {"trk_points": np.array(pos, dtype="float32"),
                "trk_segments": np.array(segs, dtype="float32") if segs else None,
                "trk_seg_colors": np.array(seg_cols, dtype="float32") if segs else None,
                "trk_face": face, "trk_size": np.array(size, dtype="float32")}

    def set_track_mode(self, mode):
        self.track_mode = mode
        self._redraw_all()

    def _redraw_all(self):
        empty = {"segments": None, "points": None, "labels": [], "rects": None,
                 "trk_points": None}
        ov = self._overlay_for_current() if self.app.volume is not None else empty
        for panel in self.app.panels:
            ppi = panel.ppi
            cv = self._visuals.get(id(ppi))
            if cv is None:
                cv = self._visuals[id(ppi)] = _CanvasVisuals(ppi._view.scene)
            cv.draw(ov)
            ppi._vcanvas.update()

    @staticmethod
    def _hms(t):
        if not t:
            return "--:--:--"
        return datetime.fromtimestamp(t, tz=timezone.utc).strftime("%H:%M:%S")

    def _show_results(self, title, errors=None):
        fs = sorted({str(d.get("field", "")) for d in self.dets if d.get("field")})
        if fs:
            title = f"{title}  [tracked on {', '.join(fs)}]"
            pf = self._panel_field()
            if pf and pf not in fs:
                title += f"  (viewed field {pf} was not used; set 'Field to track on' in the settings)"
        if self._win is None or not self._win.winfo_exists():
            self._win = tk.Toplevel(self.app)
            self._win.title("Vortex detection")
            bar = tk.Frame(self._win)
            bar.pack(fill="x")
            tk.Button(bar, text="Save CSV…", command=self._save_csv).pack(side="left", padx=6, pady=4)
            tk.Button(bar, text="Clear overlay", command=self.clear).pack(side="left", padx=6, pady=4)
            tk.Label(bar, text="Radar track:").pack(side="left", padx=(14, 2))
            self._trk_var = tk.StringVar(value=self.track_mode)
            tk.OptionMenu(bar, self._trk_var, *TRACK_MODES,
                          command=self.set_track_mode).pack(side="left")
            tk.Label(bar, text="Plot:").pack(side="left", padx=(14, 2))
            self._plot_var = tk.StringVar(value="Tracks")
            tk.OptionMenu(bar, self._plot_var, "Tracks", "Wind swath", "Time-height", "Height profiles", *_DERIVED_PLOTS, "RMW / Vp / Vgmax",
                          command=lambda *_: self._replot()).pack(side="left")
            self._series_var = tk.StringVar(value="Longest track")
            tk.OptionMenu(bar, self._series_var, "Longest track", "All tracks",
                          command=lambda *_: self._replot()).pack(side="left")
            tk.Button(bar, text="Save swath CSV…", command=self._save_swath).pack(side="left", padx=6)
            tk.Button(bar, text="Time–height options…", command=self.th_options).pack(side="left", padx=6)
            tk.Button(bar, text="Save time–height CSV…", command=self._save_th_csv).pack(side="left", padx=6)
            tk.Button(bar, text="Save derived CSV…", command=self._save_derived_csv).pack(side="left", padx=6)
            tk.Button(bar, text="Export swath ASCII…", command=self._export_swath_ascii).pack(side="left", padx=6)
            tk.Button(bar, text="Export tormodel params…", command=self._export_tormodel).pack(side="left", padx=6)
            tk.Label(bar, text="Text readout:").pack(side="left", padx=(14, 2))
            self._readout_var = tk.StringVar(value="Hidden")
            tk.OptionMenu(bar, self._readout_var, "Hidden", "Shown",
                          command=lambda *_: self._apply_readout()).pack(side="left")
            self._img_lbl = tk.Label(self._win, bg="white", bd=0, highlightthickness=0)
            self._img_lbl.pack(fill="both", expand=True)
            self._img_lbl.bind("<Configure>", self._on_resize)
            self._win.geometry("1000x700")
            self._text = tk.Text(self._win, font=("Courier", 9), wrap="none", height=24)
            self._readout_shown = False
        self._trk_var.set(self.track_mode)
        self._win.title(f"Vortex detection — {title}")
        L = []
        st = self.settings
        L.append(f"VORTEX DETECTION  [{title}]   {len(self.dets)} detection(s)")
        L.append(f"criterion {st['criterion']} ({st['polarity'].lower()})   azshear >= {st['min_azshear']:g} 1/s "
                 f"(window {st['azshear_radius_m']:.0f} m)   dV >= {st['mindeltav']:.1f} m/s   "
                 f"maxdiam {st['maxdiam_m']:.0f} m   extrema {st['extremapct']:.0f}%")
        for note in self.notes:
            L.append("  " + note)
        L.append("")
        L.append(f"{'vtx':>4} {'time':>8} {'sw':>3} {'elev':>5} {'az':>7} {'range_km':>9} "
                 f"{'dV':>6} {'diam_m':>7} {'azshear':>8} {'min':>7} {'max':>7}"
                 + (f" {'spd':>5} {'dir':>5} {'incl':>5} {'RMW_m':>6} {'AR':>5} {'corr':>5} {'dVadj':>6} {'Vgmax':>6}" if self.tracked else ""))
        for i, d in enumerate(self.dets):
            tid = self.track_ids[i] if i < len(self.track_ids) else 0
            mark = "*" if d.get("seed") else " "
            azs = d.get("azshear", float("nan"))
            row = (f"{(str(tid) if tid > 0 else '-') + mark:>4} {self._hms(d['time']):>8} {d['sweep']:>3} "
                   f"{d['elevation']:>5.1f} {d['azimuth']:>7.2f} {d['range_m'] / 1000:>9.2f} "
                   f"{d['delta_v']:>6.1f} {d['diameter_m']:>7.0f} {'--' if azs != azs else f'{azs:.4f}':>8} "
                   f"{d['min_vel']:>7.1f} {d['max_vel']:>7.1f}")
            if self.tracked:
                inc = d.get("incl_deg", float("nan"))
                row += (f" {d.get('trans_speed', 0):>5.1f} {d.get('trans_dir', 0):>5.0f} "
                        f"{'--' if inc != inc else f'{inc:.1f}':>5}"
                        f" {d.get('rmw_m', float('nan')):>6.0f} {d.get('ar', float('nan')):>5.1f} {d.get('w21_ar', float('nan')):>5.3f}"
                        f" {d.get('dv_adj', float('nan')):>6.1f} {d.get('vgmax', float('nan')):>6.1f}")
            L.append(row)
        if self.tracked:
            L.append("")
            if any(d.get("seed") for d in self.dets):
                L.append(f"TRACK  (* = seed, the first detection in the search box)")
            else:
                L.append(f"TRACKS  ({len(self.tracks)} vortex/vortices)   isolation: dt<={st['maxtimediff']:.0f}s "
                         f"dEl<={st['maxelevdiff']:.1f} dLat<={st['maxlatdiff']:.3f} dLon<={st['maxlondiff']:.3f} "
                         f"min {st['mindetects']}")
            for k, t in enumerate(self.tracks, 1):
                obs = [self.dets[i] for i in t]
                sp = [o["trans_speed"] for o in obs if o["trans_speed"] > 0]
                dr = [o["trans_dir"] for o in obs if o["trans_speed"] > 0]
                inc = [o["incl_corr_deg"] for o in obs if o["incl_corr_deg"] == o["incl_corr_deg"]]
                mdir = (math.degrees(math.atan2(np.mean(np.sin(np.radians(dr))),
                                                np.mean(np.cos(np.radians(dr))))) % 360.0) if dr else float("nan")
                L.append(f"  #{k:<3} {len(obs):>3} detections  "
                         f"{self._hms(obs[0]['time'])} - {self._hms(obs[-1]['time'])}   "
                         f"max dV {max(o['delta_v'] for o in obs):.0f} m/s   "
                         + (f"motion {np.mean(sp):.1f} m/s toward {mdir:.0f} deg   " if sp else "motion n/a   ")
                         + (f"tilt {np.mean(inc):.1f} deg" if inc else ""))
        if errors:
            L.append("")
            L.append(f"Errors ({len(errors)}):")
            L += [f"  {e}" for e in errors[:8]]
        self._text.configure(state="normal")
        self._text.delete("1.0", "end")
        self._text.insert("1.0", "\n".join(L))
        self._text.configure(state="disabled")
        if self.swath_grid is None and self._plot_var.get() == "Wind swath":
            self._plot_var.set("Tracks")
        self._replot()
        self._apply_readout()
        self._win.lift()

    def _plot_px(self):
        try:
            w, h = int(self._img_lbl.winfo_width()), int(self._img_lbl.winfo_height())
        except Exception:
            w = h = 0
        if w < 50 or h < 50:
            w, h = 980, 640
        return w, h

    def _on_resize(self, ev):
        if self._img is None:
            return
        if self._resize_job is not None:
            self._win.after_cancel(self._resize_job)
        self._resize_job = self._win.after(150, self._replot)

    def _replot(self):
        self._resize_job = None
        try:
            if self._plot_var.get() in ("Time-height", "Height profiles", *_DERIVED_PLOTS) and self.dets:
                self._plot_th()
            elif self._plot_var.get() == "RMW / Vp / Vgmax" and self.dets and any("vgmax" in d for d in self.dets):
                self._plot_series()
            elif self._plot_var.get() == "Wind swath" and self.swath_grid is not None:
                self._plot_swath()
            elif self.tracked and self.tracks:
                self._plot_tracks()
            else:
                self._img = None
                self._img_lbl.configure(image="")
        except Exception:
            import traceback
            print(traceback.format_exc())
            self._img = None
            self._img_lbl.configure(image="")
        self._apply_readout()

    def _plot_swath(self):
        """Maximum smoothed |V| swath along the track, with an outline contour, TURT style."""
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        g = self.swath_grid
        M = g["M"]
        ny, nx = M.shape
        r = g["res_km"]
        wpx, hpx = self._plot_px()
        fig = Figure(figsize=(wpx / 100.0, hpx / 100.0), dpi=100)
        fig.patch.set_facecolor("white")
        FigureCanvasAgg(fig)
        ax = fig.subplots(1, 1)
        ext = [g["x0"], g["x0"] + nx * r, g["y0"], g["y0"] + ny * r]
        vmax = max(float(np.nanmax(M)), 1.0)
        im = ax.imshow(np.ma.masked_invalid(M), origin="lower", extent=ext, cmap="turbo",
                       vmin=0, vmax=max(120.0, vmax) if vmax > 100 else vmax, aspect="equal",
                       interpolation="nearest")
        lev = self.settings["swath_min_ms"]
        if np.isfinite(M).any() and np.nanmax(M) > lev:
            xs = g["x0"] + (np.arange(nx) + 0.5) * r
            ys = g["y0"] + (np.arange(ny) + 0.5) * r
            ax.contour(xs, ys, np.nan_to_num(M, nan=0.0), levels=[lev], colors="black", linewidths=1.0)
        ref = (self.swath.ref if self.swath else (0, 0))
        for k, t in enumerate(self.tracks, 1):
            ox = [latlon_to_xy_km(self.dets[i]["lat"], self.dets[i]["lon"], *ref) for i in t]
            ax.plot([p[0] for p in ox], [p[1] for p in ox], color="white", linewidth=0.9,
                    marker="^", markersize=3, markeredgecolor="black", markeredgewidth=0.4)
        cb = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.04)
        vg = self._swath_is_vgmax()
        cb.set_label("Vgmax, aspect + motion corrected (m/s)" if vg else "Smoothed Velocity Magnitude (m/s)",
                     fontsize=9, **_FONT)
        cb.ax.tick_params(labelsize=8.5)
        ax.set_xlabel("East of seed (km)", fontsize=9, **_FONT)
        ax.set_ylabel("North of seed (km)", fontsize=9, **_FONT)
        ax.set_title(f"Maximum {'Vgmax' if vg else 'Velocity Magnitude'} Swath ({self.swath.n_sweeps} sweeps, "
                     f"{self.settings['swath_smooth_m']:.0f} m smoothing)", fontsize=10.5, **_FONT)
        for sp in ax.spines.values():
            sp.set_color("black")
        ax.tick_params(axis="both", direction="out", length=4, width=1.0, labelsize=8.5)
        for lab in ax.get_xticklabels() + ax.get_yticklabels():
            lab.set_fontfamily(_FONT["family"])
            lab.set_fontweight("bold")
        fig.subplots_adjust(left=0.07, right=0.93, top=0.94, bottom=0.09)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", facecolor="white")
        self._img = tk.PhotoImage(data=base64.b64encode(buf.getvalue()))
        self._img_lbl.configure(image=self._img)

    def _export_swath_ascii(self):
        if self.swath_grid is None:
            messagebox.showinfo("Wind swath", "Run a box track first.")
            return
        meta = self._swath_meta
        win = tk.Toplevel(self._win)
        win.title("Export swath ASCII")
        win.transient(self._win)
        rows = [("Sensor (sn)", meta.get("sensor", "Radar")), ("Product (pr)", "vgmax" if self._swath_is_vgmax() else "vmax"), ("Unit (un)", "m/s"),
                ("Fill value (no data)", "0"),
                ("Track start, unix s (UT)", f"{meta.get('unix', 0):.0f}"),
                ("Origin height, m (ZG)", f"{meta.get('alt', 0.0):.2f}")]
        vars_ = []
        for i, (lab, dflt) in enumerate(rows):
            tk.Label(win, text=lab).grid(row=i, column=0, sticky="w", padx=8, pady=3)
            v = tk.StringVar(value=dflt)
            tk.Entry(win, textvariable=v, width=18).grid(row=i, column=1, padx=8, pady=3)
            vars_.append(v)
        tk.Label(win, text="Row order").grid(row=len(rows), column=0, sticky="w", padx=8, pady=3)
        order = tk.StringVar(value="North to south")
        tk.OptionMenu(win, order, "North to south", "South to north").grid(row=len(rows), column=1, sticky="w", padx=8)

        def go():
            try:
                fill, ut, zg = float(vars_[3].get()), float(vars_[4].get()), float(vars_[5].get())
            except ValueError:
                messagebox.showwarning("Export swath ASCII", "Fill, UT and height must be numbers.", parent=win)
                return
            path = filedialog.asksaveasfilename(parent=win, defaultextension=".txt",
                                                filetypes=[("Text", "*.txt")],
                                                initialfile="swath.velocity.txt", title="Export swath ASCII")
            if not path:
                return
            swath_to_ascii(self.swath_grid, self.swath.ref, path, ut, zg, vars_[0].get().strip() or "Radar",
                           vars_[1].get().strip() or "vgmax", vars_[2].get().strip() or "m/s", fill,
                           south_first=(order.get() == "South to north"))
            try:
                win.destroy()
            except Exception:      # window / app already closed
                pass

        bf = tk.Frame(win)
        bf.grid(row=len(rows) + 1, column=0, columnspan=2, pady=8)
        tk.Button(bf, text="Export", command=go).pack(side="left", padx=4)
        tk.Button(bf, text="Cancel", command=win.destroy).pack(side="left", padx=4)

    def _export_tormodel(self):
        """Write a tormodel parameter file (one observation per tracked detection) from the detections."""
        import tormodel as TM
        if not self.dets:
            messagebox.showinfo("tormodel parameters", "Run a box track or a detection first.")
            return
        meta = self._swath_meta or {}
        lat, lon, alt, name = (meta.get("radar_lat"), meta.get("radar_lon"), meta.get("alt", 0.0), meta.get("sensor"))
        if lat is None:                                   # detection runs: take the first detection's radar
            try:
                path = self.dets[0]["file"]
                vol = self.app.volume if path == self._current_path() else self.app._load_fn(path)
                lat, lon, alt = float(vol.latitude), float(vol.longitude), _sane_alt(getattr(vol, "altitude", 0.0) or 0.0)
                name = str(getattr(vol, "radar_name", "") or "Radar")
            except Exception as e:
                messagebox.showerror("tormodel parameters", f"Could not read the radar position:\n{e}")
                return
        ids = sorted({t for t in self.track_ids if t > 0}) or [0]
        win = tk.Toplevel(self._win or self.app)
        win.title("Export tormodel parameters")
        rows = [("Track id (of %s)" % ",".join(map(str, ids)), str(ids[0])),
                ("Radar name", (name or "Radar").replace(" ", "")[:8]),
                ("Grid spacing, m", "100"), ("Grid margin around the track, m (blank = auto)", ""),
                ("Tangential core exponent", "1.0"), ("Tangential decay exponent", "-0.6"),
                ("Radial wind / tangential wind (negative = inflow)", "0"),
                ("Radial core / decay exponents", "1.0 -0.6"),
                ("Minimum seconds between observations", "0"),
                ("Smooth track over +- seconds (0 = raw detections)", "60"),
                ("Cut the track at jumps faster than, m/s (0 = off)", "60"),
                ("Velocity error for the Vr fit, m/s", "2.0"),
                ("Vr fit: time coupling (0 = each scan alone)", "1.0")]
        v = []
        for i, (lab, dflt) in enumerate(rows):
            tk.Label(win, text=lab).grid(row=i, column=0, sticky="w", padx=8, pady=3)
            var = tk.StringVar(value=dflt)
            tk.Entry(win, textvariable=var, width=18).grid(row=i, column=1, padx=8, pady=3)
            v.append(var)
        match_vg = tk.BooleanVar(value=True)
        use_fit = tk.BooleanVar(value=True)
        tk.Checkbutton(win, variable=use_fit, justify="left", anchor="w",
                       text="Use the fitted RMW and the aspect-adjusted dV (Wurman 2021) for radius and max wind").grid(
            row=len(rows) + 2, column=0, columnspan=2, sticky="w", padx=8, pady=3)
        vrfit_on = tk.BooleanVar(value=False)
        tk.Checkbutton(win, variable=vrfit_on, justify="left", anchor="w",
                       text="Fit the radial wind (maxrad, corerad, decayrad) to the radar velocities\n"
                            "(variational: one cost over the whole track; overrides the radial values above)").grid(
            row=len(rows), column=0, columnspan=2, sticky="w", padx=8, pady=3)
        tk.Checkbutton(win, variable=match_vg, justify="left", anchor="w",
                       text="Make the model's peak wind equal the (smoothed) Vgmax: max tangential wind = Vgmax - track speed").grid(
            row=len(rows) + 4, column=0, columnspan=2, sticky="w", padx=8, pady=3)
        tk.Label(win, justify="left", text="Radius = fitted RMW (else half the couplet diameter); max tangential wind = half the (aspect-adjusted) delta-V.\n"
                 "Positions are azimuth / range from the seed radar, so a moving radar is handled.").grid(
            row=len(rows) + 1, column=0, columnspan=2, padx=8, pady=4)

        def go():
            try:
                tid = int(v[0].get())
                core_r, decay_r = (float(x) for x in v[7].get().split())
                text, info = TM.params_from_track(
                    self.dets, {"name": v[1].get().strip() or "Radar", "lat": lat, "lon": lon, "elev": alt},
                    res=float(v[2].get()), margin_m=float(v[3].get()) if v[3].get().strip() else None,
                    core_tan=float(v[4].get()), decay_tan=float(v[5].get()), radial_frac=float(v[6].get()),
                    core_rad=core_r, decay_rad=decay_r, min_spacing_s=float(v[8].get()),
                    smooth_s=float(v[9].get()), max_speed=float(v[10].get()),
                    track_ids=self.track_ids, track=tid if tid else None,
                    use_fit=bool(use_fit.get()), match_vgmax=bool(match_vg.get() and use_fit.get()))
            except (TM.TorError, ValueError) as e:
                messagebox.showerror("tormodel parameters", str(e), parent=win)
                return
            fit_msg = ""
            if vrfit_on.get():
                try:
                    import vrfit
                    cur = self._current_path()

                    def get_sweep(d):
                        vol = self.app.volume if d["file"] == cur else self.app._load_fn(d["file"])
                        return (vol.sweeps[int(d.get("sweep", 0))], float(vol.latitude), float(vol.longitude))
                    win.config(cursor="watch")
                    win.update_idletasks()
                    text, fi = vrfit.fit_params_text(text, self.dets, get_sweep, lat, lon, sigma=float(v[11].get()),
                                                     strength=float(v[12].get()))
                    win.config(cursor="")
                    lo_, hi_ = fi["maxrad_range"]
                    fit_msg = (f"\nVr fit: {fi['n_fit']} of {fi['n_obs']} scans had velocity data; misfit "
                               f"{fi['rms_before'] * float(v[11].get()):.1f} -> {fi['rms_after'] * float(v[11].get()):.1f} m/s rms; "
                               f"maxrad {lo_:.1f} to {hi_:.1f} m/s (negative = inflow).")
                except Exception as e:
                    win.config(cursor="")
                    messagebox.showerror("tormodel parameters", f"The Vr fit failed:\n{e}", parent=win)
                    return
            path = filedialog.asksaveasfilename(parent=win, defaultextension=".prm", initialfile="tormodel_params.txt",
                                                filetypes=[("Text", "*.txt *.prm"), ("All files", "*.*")],
                                                title="Save tormodel parameter file")
            if not path:
                return
            with open(path, "w", newline="\n") as fh:
                fh.write(text)
            messagebox.showinfo("tormodel parameters", f"Wrote {path}\n{info['n']} observations, grid {info['nx'] + 1} x "
                                f"{info['ny'] + 1} at {info['res']} m.\n{info['skipped']} detection(s) not used"
                                f" ({info.get('dropped', 0)} removed as off-track or after a jump).\n"
                                f"Fastest track motion: {info['raw_max_speed']:.0f} m/s raw -> {info['max_speed']:.0f} m/s "
                                "after smoothing."
                                + (f"\nMax wind matched to Vgmax on {info['vgmax_matched']} observations." if info.get("vgmax_matched") else ""),
                                parent=win)
            try:
                win.destroy()
            except Exception:      # window / app already closed
                pass

        bf = tk.Frame(win)
        bf.grid(row=len(rows) + 5, column=0, columnspan=2, pady=8)
        tk.Button(bf, text="Export", command=go).pack(side="left", padx=4)
        tk.Button(bf, text="Cancel", command=win.destroy).pack(side="left", padx=4)

    def _save_swath(self):
        if self.swath_grid is None:
            messagebox.showinfo("Wind swath", "Run a box track first.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV", "*.csv")],
                                            initialfile="vgmax_swath.csv" if self._swath_is_vgmax() else "velmag_swath.csv", title="Save swath grid")
        if path:
            swath_to_csv(self.swath_grid, self.swath.ref, path,
                         "Vgmax(m/s)" if self._swath_is_vgmax() else "VelMagMax(m/s)")

    def _apply_readout(self):
        """Plot fills the window; the text table sits under it when 'Shown' (or when there is no plot)."""
        want = self._readout_var.get() == "Shown" or self._img is None
        if want and not self._readout_shown:
            self._text.configure(height=14)
            self._text.pack(side="bottom", fill="x")
            self._readout_shown = True
        elif not want and self._readout_shown:
            self._text.pack_forget()
            self._readout_shown = False

    def _plot_tracks(self):
        """Track map + dV time series, in TURT's publication style."""
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        import matplotlib.ticker as mticker
        wpx, hpx = self._plot_px()
        fig = Figure(figsize=(wpx / 100.0, hpx / 100.0), dpi=100)
        fig.patch.set_facecolor("white")
        FigureCanvasAgg(fig)
        ax1, ax2 = fig.subplots(1, 2)
        lat0 = float(np.mean([d["lat"] for d in self.dets]))
        lon0 = float(np.mean([d["lon"] for d in self.dets]))
        kx = 111.32 * math.cos(math.radians(lat0))
        for k, t in enumerate(self.tracks, 1):
            obs = [self.dets[i] for i in t]
            c = _COLORS[(k - 1) % len(_COLORS)]
            x = [(o["lon"] - lon0) * kx for o in obs]
            y = [(o["lat"] - lat0) * 111.19 for o in obs]
            ax1.plot(x, y, color=c, marker="^", markersize=4, linewidth=1.0, label=f"Vortex {k}")
            tm = [(o["time"] - obs[0]["time"]) for o in obs]
            ax2.plot(tm, [o["delta_v"] for o in obs], color=c, marker="^", markersize=4,
                     linewidth=1.0, label=f"Vortex {k}")
        ax1.set_xlabel("East (km)", fontsize=9, **_FONT)
        ax1.set_ylabel("North (km)", fontsize=9, **_FONT)
        ax1.set_aspect("equal", adjustable="datalim")
        ax2.set_xlabel("Time Since First Detection (s)", fontsize=9, **_FONT)
        ax2.set_ylabel("Velocity Difference (m/s)", fontsize=9, **_FONT)
        for ax in (ax1, ax2):
            for sp in ax.spines.values():
                sp.set_color("black")
                sp.set_linewidth(1.0)
            ax.grid(False)
            ax.yaxis.grid(True, color="black", linewidth=0.8)
            ax.set_axisbelow(True)
            ax.tick_params(axis="both", direction="out", length=4, width=1.0, labelsize=8.5)
            for lab in ax.get_xticklabels() + ax.get_yticklabels():
                lab.set_fontfamily(_FONT["family"])
                lab.set_fontweight("bold")
            ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, frameon=False,
                      prop={"family": _FONT["family"], "weight": "bold", "size": 8},
                      handlelength=1.8, columnspacing=1.5)
        ax1.set_title("Vortex Tracks", fontsize=10.5, pad=24, **_FONT)
        ax2.set_title("Detected Velocity Difference", fontsize=10.5, pad=24, **_FONT)
        fig.subplots_adjust(left=0.08, right=0.97, top=0.80, bottom=0.14, wspace=0.28)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", facecolor="white")
        self._img = tk.PhotoImage(data=base64.b64encode(buf.getvalue()))
        self._img_lbl.configure(image=self._img)

    @staticmethod
    def _rolling_median(t, y, win_s):
        """Median of y over a centered time window (seconds); t sorted ascending. win_s <= 0 returns y unchanged."""
        t, y = np.asarray(t, float), np.asarray(y, float)
        if win_s <= 0 or t.size < 3:
            return y
        out = np.empty_like(y)
        lo = np.searchsorted(t, t - 0.5 * win_s, "left")
        hi = np.searchsorted(t, t + 0.5 * win_s, "right")
        for i in range(t.size):
            seg = y[lo[i]:hi[i]]
            seg = seg[np.isfinite(seg)]
            out[i] = np.median(seg) if seg.size else np.nan
        return out

    def _series_tracks(self):
        """Tracks to draw: the longest one (default) or all of them."""
        trs = [t for t in self.tracks if any("vgmax" in self.dets[i] for i in t)]
        if not trs:
            return []
        if getattr(self, "_series_var", None) is not None and self._series_var.get() == "All tracks":
            return trs
        return [max(trs, key=len)]

    def _plot_series(self):
        """Vgmax / dV on top; RMW, Vp and the aspect factor (AR) below, against UTC time (the layout of Wurman et al. 2021
        Fig. 2). Raw detections are faint dots; the lines are rolling medians over 'plot_smooth_s' seconds, so a single
        bad scan or a jittery track speed does not make the curves jump. Stretches where AR < 4 are shaded 'Poorly Resolved'."""
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch
        import matplotlib.dates as mdates
        win = float(self.settings.get("plot_smooth_s", 60.0) or 0.0)
        wpx, hpx = self._plot_px()
        fig = Figure(figsize=(wpx / 100.0, hpx / 100.0), dpi=100)
        fig.patch.set_facecolor("white")
        FigureCanvasAgg(fig)
        a1, a2 = fig.subplots(2, 1, sharex=True)
        a3, a4 = a2.twinx(), a2.twinx()
        a4.spines["right"].set_position(("outward", 56))
        cols = {"vg": "#c62828", "dv": "#1565c0", "rmw": "#2e7d32", "vp": "#6a3d9a", "ar": "#757575"}
        trs = self._series_tracks()
        poor_done = False
        for t in trs:
            obs = sorted((self.dets[i] for i in t if "vgmax" in self.dets[i]), key=lambda o: o["time"])
            if not obs:
                continue
            ts = np.array([o["time"] for o in obs], float)
            tm = mdates.date2num([datetime.fromtimestamp(x, timezone.utc).replace(tzinfo=None) for x in ts])
            ser = {k: np.array([o.get(k, np.nan) for o in obs], float) for k in ("vgmax", "dv_adj", "rmw_m", "vp", "ar")}
            for ax, key, col, mk in ((a1, "vgmax", cols["vg"], "o"), (a1, "dv_adj", cols["dv"], "o"),
                                     (a2, "rmw_m", cols["rmw"], "o"), (a3, "vp", cols["vp"], "o")):
                ax.plot(tm, ser[key], ls="none", marker=mk, ms=2.2, color=col, alpha=0.28, mec="none")
            sm = {k: self._rolling_median(ts, v, win) for k, v in ser.items()}
            a1.plot(tm, sm["vgmax"], color=cols["vg"], lw=1.8)
            a1.plot(tm, sm["dv_adj"], color=cols["dv"], lw=1.8, ls=(0, (5, 2)))
            a2.plot(tm, sm["rmw_m"], color=cols["rmw"], lw=1.8)
            a3.plot(tm, sm["vp"], color=cols["vp"], lw=1.6, ls=(0, (5, 2)))
            try:       # the translation speed tormodel uses: speed of the 60 s smoothed track (same smoothing as the export)
                import tormodel as _TM
                la, lo = np.array([o["lat"] for o in obs], float), np.array([o["lon"] for o in obs], float)
                px = (lo - lo[0]) * 111320.0 * math.cos(math.radians(float(la[0])))
                py = (la - la[0]) * 110574.0
                t0 = ts - ts[0]
                if len(ts) >= 4:
                    sx, sy = _TM._loess(t0, px, 60.0), _TM._loess(t0, py, 60.0)
                    a3.plot(tm, np.hypot(np.gradient(sx, t0), np.gradient(sy, t0)), color="black", lw=1.0, ls=(0, (1, 2)))
            except Exception:
                pass
            a4.plot(tm, sm["ar"], color=cols["ar"], lw=1.2, ls=":")
            poor = sm["ar"] < 4.0          # AR = 2 RMW / beam width below 4: not Tier 1 (Wurman et al. 2021a)
            for j in range(len(obs)):
                if poor[j]:
                    lo = tm[j] if j == 0 or not poor[j - 1] else 0.5 * (tm[j - 1] + tm[j])
                    hi = tm[j] if j == len(obs) - 1 or not poor[j + 1] else 0.5 * (tm[j] + tm[j + 1])
                    for ax in (a1, a2):
                        ax.axvspan(lo, hi, color="#cfd8dc", alpha=0.45, lw=0)
                    poor_done = True
        a4.axhline(4.0, color=cols["ar"], lw=0.6, ls=(0, (2, 3)))
        a4.set_ylim(0, None)
        a1.set_ylim(bottom=0)
        a2.set_ylim(bottom=0)
        a3.set_ylim(bottom=0)
        a1.set_ylabel("Velocity (m/s)", fontsize=9, **_FONT)
        a2.set_ylabel("RMW (m)", fontsize=9, color=cols["rmw"], **_FONT)
        a3.set_ylabel("Vp (m/s)", fontsize=9, color=cols["vp"], **_FONT)
        a4.set_ylabel("AR = 2RMW / beam width", fontsize=9, color=cols["ar"], **_FONT)
        a2.set_xlabel("Time (UTC)", fontsize=9, **_FONT)
        a2.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S"))
        for ax in (a1, a2, a3, a4):
            ax.tick_params(axis="both", direction="out", length=4, width=1.0, labelsize=8.5)
            for lab in ax.get_xticklabels() + ax.get_yticklabels():
                lab.set_fontfamily(_FONT["family"])
                lab.set_fontweight("bold")
        a1.tick_params(labelbottom=False)
        for ax in (a1, a2):
            ax.grid(True, color="#e0e0e0", lw=0.6)
            ax.set_axisbelow(True)
        fp = {"family": _FONT["family"], "weight": "bold", "size": 8}
        h1 = [Line2D([], [], color=cols["vg"], lw=1.8, label="Vgmax"),
              Line2D([], [], color=cols["dv"], lw=1.8, ls=(0, (5, 2)), label="dV (aspect-adjusted)")]
        if poor_done:
            h1.append(Patch(color="#cfd8dc", alpha=0.45, label="Poorly Resolved"))
        a1.legend(handles=h1, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, prop=fp)
        a2.legend(handles=[Line2D([], [], color=cols["rmw"], lw=1.8, label="RMW"),
                           Line2D([], [], color=cols["vp"], lw=1.6, ls=(0, (5, 2)), label="Vp"),
                           Line2D([], [], color="black", lw=1.0, ls=(0, (1, 2)), label="Track speed (tormodel)"),
                           Line2D([], [], color=cols["ar"], lw=1.0, ls=":", label="AR")],
                  loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=4, frameon=False, prop=fp)
        sm_txt = f"rolling median {win:.0f} s; dots = individual scans" if win > 0 else "individual scans"
        a1.set_title(("All tracks" if len(trs) > 1 else "Longest track") + f" ({sm_txt})",
                     fontsize=8, pad=24, color="#555555", **_FONT)
        fig.subplots_adjust(left=0.08, right=0.84, top=0.88, bottom=0.17, hspace=0.10)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", facecolor="white")
        self._img = tk.PhotoImage(data=base64.b64encode(buf.getvalue()))
        self._img_lbl.configure(image=self._img)

    def _th_dets(self):
        """Detections for the time-height plots: the longest track (or all tracks) when there are tracks, else all."""
        if self.tracks:
            sv = getattr(self, "_series_var", None)
            if sv is not None and sv.get() == "All tracks":
                idx = sorted({i for t in self.tracks for i in t})
            else:
                idx = list(max(self.tracks, key=len))
            return [self.dets[i] for i in idx]
        return list(self.dets)

    def _th_table(self):
        dets = self._th_dets()
        first = min((float(d["time"]) for d in dets if "time" in d), default=None)
        ref = None
        if first is not None:
            try:
                ref = _th.parse_ref(self.th.get("ref", ""), first)
            except ValueError as e:
                messagebox.showerror("Time\u2013height plots", str(e), parent=self._win)
                ref = _th.default_ref(first)
        return _th.table(dets, ref_unix=ref, radar_agl_m=float(self.th.get("radar_agl_m", 0.0) or 0.0),
                         min_diam_m=float(self.th.get("min_diam_m", 0.0) or 0.0))

    def _plot_th(self):
        wpx, hpx = self._plot_px()
        which = self._plot_var.get()
        if which in _DERIVED_NEEDS_DATA:
            self._ensure_derived()
        tab = self._th_table()
        px = (wpx, hpx)
        if which == "Height profiles":
            fig = _th.fig_profiles(tab, px, self.th)
        elif which == "Lean with height":
            fig = _vd.fig_lean(tab, px, self.th)
        elif which == "Size (diameter, RMW)":
            fig = _th.fig_time_height(tab, px, self.th, which=("diam", "rmw"))
        elif which == "Intensity by height band":
            fig = _vd.fig_series(tab, px, self.th)
        elif which == "Track map":
            fig = _vd.fig_track(tab, px, self.th)
        elif which == "Column summary":
            fig = _vd.fig_column(tab, px, self.th)
        elif which == "Wind profiles":
            fig = _vd.fig_vt_profiles(self._th_dets(), self._der, tab, px, self.th)
        elif which == "Cross-sections":
            fig = _vd.fig_xsection(self._der, tab, px, self.th)
        elif which == "Echo hole and dual-pol":
            fig = _vd.fig_echo(tab, self._der, px, self.th)
        elif which == "Vorticity methods":
            fig = _vd.fig_methods(tab, px, self.th)
        else:
            fig = _th.fig_time_height(tab, px, self.th)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", facecolor="white")
        self._img = tk.PhotoImage(data=base64.b64encode(buf.getvalue()))
        self._img_lbl.configure(image=self._img)

    def _ensure_derived(self):
        """Read the radar files again (once per set of detections and options) and annotate the detections with the wind-profile,
        echo-hole and dual-pol values and the cross-sections. Results are cached."""
        dets = self._th_dets()
        o = self.th
        key = (len(dets), min((d["time"] for d in dets), default=0), max((d["time"] for d in dets), default=0),
               str(o.get("profile_rmax_m")), str(o.get("xs_field")), str(o.get("xs_halfwin_km")))
        if self._der is not None and self._der_key == key:
            return self._der
        for d in dets:
            d.pop("_derived_done", None)
        win = self._win if (self._win is not None and self._win.winfo_exists()) else None
        if win is not None:
            win.configure(cursor="watch")
            win.update_idletasks()
        try:
            cur = self._current_path()
            load = lambda p: self.app.volume if p == cur else self.app._load_fn(p)
            self._der = _vd.compute_derived(dets, load, o)
        finally:
            if win is not None:
                win.configure(cursor="")
        self._der_key = key
        for n in self._der.notes[:3]:
            print("vortex_derived:", n)
        return self._der

    def _save_derived_csv(self):
        if not self.dets:
            return
        path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV", "*.csv")],
                                            initialfile="vortex_derived.csv", title="Save every detection with the derived values")
        if path:
            self._ensure_derived()
            _vd.derived_csv(self._th_dets(), path)

    def th_options(self):
        """Dialog for the time-height plots: reference time, radar height, contour style and gaps, levels, periods."""
        parent = self._win if (self._win is not None and self._win.winfo_exists()) else self.app
        win = tk.Toplevel(parent)
        win.title("Time\u2013height plot options")
        win.transient(parent)
        rows = [("Reference time (UTC HHMM, blank = automatic)", "ref"), ("Radar height above ground (m)", "radar_agl_m"),
                ("Smallest couplet diameter to plot (m)", "min_diam_m"),
                ("Contour style (Lines / Filled)", "style"), ("Longest time gap to contour across (min)", "max_gap_min"),
                ("Largest height gap to contour across (m)", "max_dz_m"),
                ("\u0394V contour levels (m/s, blank = automatic)", "levels_dv"),
                ("Vorticity contour levels (1/s, blank = automatic)", "levels_avv"),
                ("Height-profile period length (min)", "period_min"),
                ("Height bands for the intensity plot (m edges, comma separated)", "bands"),
                ("Column mean from the ground up to (m)", "column_top_m"),
                ("Track map color (dv / vgmax / avv)", "track_color"),
                ("Wind-profile radius limit (m, blank = 3 x RMW)", "profile_rmax_m"),
                ("Cross-section field (blank = the tracked field)", "xs_field"),
                ("Cross-section half width along the beam (km)", "xs_halfwin_km"),
                ("Cross-section panels (volumes shown)", "xs_panels")]
        vars_ = {}
        for r, (lab, key) in enumerate(rows):
            tk.Label(win, text=lab, anchor="w").grid(row=r, column=0, sticky="w", padx=8, pady=3)
            v = tk.StringVar(value=str(self.th.get(key, "")))
            vars_[key] = v
            tk.Entry(win, textvariable=v, width=18).grid(row=r, column=1, padx=8, pady=3)
        tk.Label(win, justify="left", fg="#555555",
                 text="\u0394V = peak outbound minus inbound velocity across the couplet; vorticity = 2\u0394V / (distance between the\n"
                      "peaks). One point per detection, at the beam-center height above the radar plus the radar height above\n"
                      "ground. Use the box tracker so every elevation of every volume is a point.").grid(
            row=len(rows), column=0, columnspan=2, padx=8, pady=4, sticky="w")

        def apply():
            try:
                new = dict(self.th)
                new["ref"] = vars_["ref"].get().strip()
                if new["ref"]:
                    _th.parse_ref(new["ref"], 0.0)
                for k in ("radar_agl_m", "min_diam_m", "max_gap_min", "max_dz_m", "period_min"):
                    new[k] = float(vars_[k].get())
                if new["max_gap_min"] <= 0 or new["max_dz_m"] <= 0 or new["period_min"] <= 0:
                    raise ValueError("gaps and the period length must be positive")
                st = vars_["style"].get().strip().capitalize()
                if st not in ("Lines", "Filled"):
                    raise ValueError("contour style must be Lines or Filled")
                new["style"] = st
                for k in ("column_top_m", "xs_halfwin_km", "xs_panels"):
                    new[k] = float(vars_[k].get())
                    if new[k] <= 0:
                        raise ValueError("the column height, cross-section width and panel count must be positive")
                new["xs_panels"] = int(new["xs_panels"])
                if vars_["track_color"].get().strip() not in ("dv", "vgmax", "avv"):
                    raise ValueError("track map color must be dv, vgmax or avv")
                for k in ("bands", "track_color", "xs_field"):
                    new[k] = vars_[k].get().strip()
                if vars_["profile_rmax_m"].get().strip():
                    float(vars_["profile_rmax_m"].get())
                new["profile_rmax_m"] = vars_["profile_rmax_m"].get().strip()
                for k in ("levels_dv", "levels_avv"):
                    _th.parse_levels(vars_[k].get())
                    new[k] = vars_[k].get().strip()
            except ValueError as e:
                messagebox.showerror("Time\u2013height plot options", str(e), parent=win)
                return
            self.th = new
            win.destroy()
            if self._win is not None and self._win.winfo_exists():
                self._replot()

        bar = tk.Frame(win)
        bar.grid(row=len(rows) + 1, column=0, columnspan=2, pady=6)
        tk.Button(bar, text="Apply", command=apply).pack(side="left", padx=6)
        tk.Button(bar, text="Cancel", command=win.destroy).pack(side="left", padx=6)

    def show_time_height(self):
        """Analysis menu: open the vortex window on the time-height plot of the current detections."""
        if not self.dets:
            messagebox.showinfo("Time\u2013height plots",
                                "There are no vortex detections yet. Track a vortex through a folder first (Analysis > Vortex tracking: "
                                "draw search box\u2026), then open this again.")
            return
        self._show_results("time\u2013height")
        self._plot_var.set("Time-height")
        self._replot()

    def _save_th_csv(self):
        if not self.dets:
            return
        path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV", "*.csv")],
                                            initialfile="couplet_time_height.csv", title="Save time\u2013height table")
        if path:
            _th.write_csv(self._th_table(), path)

    def _save_csv(self):
        if not self.dets:
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".csv", filetypes=[("CSV", "*.csv")],
            initialfile="vortex_detections.csv", title="Save detections / tracks")
        if path:
            detections_to_csv(self.dets, path, self.track_ids)
