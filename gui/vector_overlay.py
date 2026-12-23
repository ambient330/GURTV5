# SPDX-License-Identifier: GPL-2.0-only
# GURT - Copyright (C) the GURT authors.
# This program is free software; you can redistribute it and/or modify it under
# the terms of the GNU General Public License version 2 as published by the
# Free Software Foundation. It is distributed WITHOUT ANY WARRANTY; see the
# file LICENSE for details.
"""GURT-view: Wind vectors (arrows or barbs) on the PPI canvas.

Analysis > "Wind vectors on PPI: load U / V…" reads the U_OBAN and V_OBAN stacks written by
`gurt_cli oban --retrieve tangential` (the V file is found next to the U file) and draws them on every panel.
The vectors are for one time of the stack: "follow the sweep" picks the time nearest to the displayed sweep (stacks
written by this version carry the first scan's clock time; older stacks need a fixed time), or choose a time from the list.

Scene frame: km, x east, y north, radar at the origin, the same frame as the stacks.
"""
import logging as _logging
_logging.getLogger("matplotlib.font_manager").setLevel(_logging.ERROR)
import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
from vispy.scene import visuals

from edit import vectors as vec

BG, FG, ENTRY = "#1a1a2e", "white", "#ffffff"


def _rgba(color):
    try:
        from matplotlib.colors import to_rgba
        return to_rgba(color)
    except Exception:
        return (0.0, 0.0, 0.0, 1.0)


class _CanvasVectors:
    def __init__(self, scene):
        self.halo = visuals.Line(connect="segments", color=(1, 1, 1, 0.9), width=3.2, parent=scene)
        self.line = visuals.Line(connect="segments", color=(0, 0, 0, 1), width=1.4, parent=scene)
        self.hide()

    def hide(self):
        self.halo.visible = False
        self.line.visible = False

    def draw(self, seg, color):
        if len(seg) == 0:
            self.hide()
            return
        pos = np.zeros((2 * len(seg), 3), dtype="float32")
        pos[:, :2] = seg.reshape(-1, 2)
        pos[:, 2] = 0.5                                    # above the radar image, below nothing important
        self.halo.set_data(pos=pos)
        self.line.set_data(pos=pos, color=color)
        self.halo.visible = True
        self.line.visible = True


class VectorTool:
    def __init__(self, app):
        self.app = app
        self.u = None            # stack dicts (edit.oban_plots.read_stack)
        self.v = None
        self.path = None
        self.settings = {"style": "arrow", "spacing_km": 0.0, "color": "black", "ref": 60.0,
                         "follow": True, "time_s": None}
        self._visuals = {}
        self._win = None

    def load(self):
        from edit import oban_plots as op
        path = filedialog.askopenfilename(parent=self.app, title="U stack (U_OBAN.npz / .nc) written by oban --retrieve",
                                          filetypes=[("OBAN stack", "*.npz *.nc"), ("All files", "*.*")])
        if not path:
            return
        d, bn = os.path.split(path)
        vp = os.path.join(d, bn.replace("U_OBAN", "V_OBAN")) if "U_OBAN" in bn else None
        if vp is None or not os.path.exists(vp):
            vp = filedialog.askopenfilename(parent=self.app, title="V stack (V_OBAN)", initialdir=d,
                                            filetypes=[("OBAN stack", "*.npz *.nc"), ("All files", "*.*")])
            if not vp:
                return
        try:
            u, v = op.read_stack(path), op.read_stack(vp)
            if u["z"].shape != v["z"].shape:
                raise ValueError("the U and V stacks have different sizes")
        except Exception as e:
            messagebox.showerror("Wind vectors", f"Could not read the stacks:\n{e}", parent=self.app)
            return
        self.u, self.v, self.path = u, v, path
        self.settings["follow"] = vec.stack_t0_unix(u["attrs"]) is not None
        self.settings["time_s"] = float(u["time_s"][0])
        self._redraw_all()
        self.open_settings()

    def clear(self):
        self.u = self.v = self.path = None
        for cv in self._visuals.values():
            cv.hide()
        self._redraw_all()

    def _time_index(self):
        st = self.settings
        t = np.asarray(self.u["time_s"], float)
        if st["follow"]:
            t0 = vec.stack_t0_unix(self.u["attrs"])
            vol = self.app.volume
            if t0 is not None and vol is not None:
                si = max(0, min(len(vol.sweeps) - 1, self.app.sweep_index.get()))
                sc = vol.sweeps[si].scan_time
                if sc is not None:
                    if sc.tzinfo is None:
                        sc = sc.replace(tzinfo=__import__("datetime").timezone.utc)
                    return int(np.argmin(np.abs(t - (sc.timestamp() - t0))))
        return int(np.argmin(np.abs(t - float(st["time_s"] if st["time_s"] is not None else t[0]))))

    def sync_visibility(self, sweep_index):
        if self.u is None:
            return
        self._redraw_all()

    def _segments(self):
        st = self.settings
        k = self._time_index()
        sp = st["spacing_km"] or vec.auto_spacing(self.u["x_km"], self.u["y_km"])
        x, y, uu, vv = vec.subsample(self.u["x_km"], self.u["y_km"], self.u["z"][k], self.v["z"][k], sp)
        return vec.vector_segments(st["style"], x, y, uu, vv, sp, float(st["ref"])), k

    def _redraw_all(self):
        seg, k = (self._segments() if self.u is not None else (None, None))
        color = _rgba(self.settings["color"])
        for panel in self.app.panels:
            ppi = panel.ppi
            cv = self._visuals.get(id(ppi))
            if cv is None:
                cv = self._visuals[id(ppi)] = _CanvasVectors(ppi._view.scene)
            if seg is not None:
                cv.draw(seg, color)
            else:
                cv.hide()
            ppi._vcanvas.update()
        if seg is not None:
            try:
                t0 = vec.stack_t0_unix(self.u["attrs"])
                clk = vec.clock_label(t0, self.u["time_s"][k])
                msg = f"Wind vectors: stack time {self.u['time_s'][k]:.1f} s" + (f" ({clk})" if clk else "")
                vol = self.app.volume
                if t0 is not None and vol is not None:
                    si = max(0, min(len(vol.sweeps) - 1, self.app.sweep_index.get()))
                    sc = vol.sweeps[si].scan_time
                    if sc is not None:
                        if sc.tzinfo is None:
                            sc = sc.replace(tzinfo=__import__("datetime").timezone.utc)
                        dt = t0 + float(self.u["time_s"][k]) - sc.timestamp()
                        msg += f", sweep {sc.strftime('%H:%M:%S')}Z, difference {dt:+.1f} s"
                        if abs(dt) > 5.0 and self.settings["follow"]:
                            msg += "  (no stack time near this sweep)"
                self.app.cursor_var.set(msg)
            except Exception:
                pass

    def open_settings(self):
        if self.u is None:
            messagebox.showinfo("Wind vectors", "Load the U / V stacks first (Analysis > Wind vectors on PPI: load U / V…).",
                                parent=self.app)
            return
        if self._win is not None and self._win.winfo_exists():
            self._win.lift()
            return
        win = self._win = tk.Toplevel(self.app)
        win.title("Wind vectors")
        win.configure(bg=BG)
        win.resizable(False, False)
        st = self.settings
        style = tk.StringVar(value=st["style"])
        spacing = tk.StringVar(value=str(st["spacing_km"] or ""))
        color = tk.StringVar(value=st["color"])
        ref = tk.StringVar(value=str(st["ref"]))
        follow = tk.BooleanVar(value=bool(st["follow"]))
        t0 = vec.stack_t0_unix(self.u["attrs"])
        has_clock = t0 is not None
        times = [f"{t:.1f}" for t in self.u["time_s"]]
        tvar = tk.StringVar(value=f"{self.u['time_s'][self._time_index()]:.1f}")

        def lab(r, text):
            tk.Label(win, text=text, bg=BG, fg=FG, anchor="w").grid(row=r, column=0, sticky="w", padx=10, pady=4)
        lab(0, "Style")
        f = tk.Frame(win, bg=BG); f.grid(row=0, column=1, sticky="w", padx=10)
        for val, text in (("arrow", "Arrows"), ("barb", "Barbs (knots)")):
            tk.Radiobutton(f, text=text, variable=style, value=val, bg=BG, fg=FG, selectcolor="#444444",
                           activebackground=BG, activeforeground=FG).pack(side="left")
        lab(1, "Spacing (km, blank = auto)")
        tk.Entry(win, textvariable=spacing, width=10, bg=ENTRY).grid(row=1, column=1, sticky="w", padx=10)
        lab(2, "Color (name or #rrggbb)")
        tk.Entry(win, textvariable=color, width=10, bg=ENTRY).grid(row=2, column=1, sticky="w", padx=10)
        lab(3, "Arrows: m/s that is 1.6 spacings long")
        tk.Entry(win, textvariable=ref, width=10, bg=ENTRY).grid(row=3, column=1, sticky="w", padx=10)
        cb = tk.Checkbutton(win, text="Follow the displayed sweep's time" + ("" if has_clock else " (this stack has no clock time)"),
                            variable=follow, bg=BG, fg=FG, selectcolor="#444444", activebackground=BG, activeforeground=FG,
                            state="normal" if has_clock else "disabled")
        cb.grid(row=4, column=0, columnspan=2, sticky="w", padx=10, pady=4)
        lab(5, "Stack time (s) when not following")
        tbox = ttk.Combobox(win, textvariable=tvar, values=times, width=9, state="readonly")
        tbox.grid(row=5, column=1, sticky="w", padx=10)
        if has_clock:
            tk.Label(win, text=f"Stack time 0 = {vec.clock_label(t0, 0.0)};  last = {vec.clock_label(t0, self.u['time_s'][-1])}",
                     bg=BG, fg="#aaaaaa", anchor="w").grid(row=7, column=0, columnspan=2, sticky="w", padx=10, pady=(0, 6))

        def apply(*_):
            try:
                st["spacing_km"] = float(spacing.get()) if spacing.get().strip() else 0.0
                st["ref"] = float(ref.get())
            except ValueError:
                messagebox.showerror("Wind vectors", "Spacing and the arrow speed must be numbers.", parent=win)
                return
            st["style"] = style.get(); st["color"] = color.get().strip() or "black"
            st["follow"] = bool(follow.get()) and has_clock
            try:
                st["time_s"] = float(tvar.get())
            except ValueError:
                pass
            self._redraw_all()
        bf = tk.Frame(win, bg=BG); bf.grid(row=6, column=0, columnspan=2, pady=8)
        tk.Button(bf, text="Apply", command=apply, width=9).pack(side="left", padx=4)
        tk.Button(bf, text="Clear vectors", command=lambda: (self.clear(), win.destroy()), width=12).pack(side="left", padx=4)
        tk.Button(bf, text="Close", command=win.destroy, width=9).pack(side="left", padx=4)
        # only a pick from the list (not the variable being set while the window is built) turns "follow" off
        tbox.bind("<<ComboboxSelected>>", lambda _e: (follow.set(False), apply()))
        follow.trace_add("write", lambda *_: apply())
