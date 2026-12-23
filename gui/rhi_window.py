# SPDX-License-Identifier: GPL-2.0-only
# GURT - Copyright (C) the GURT authors.
# This program is free software; you can redistribute it and/or modify it under
# the terms of the GNU General Public License version 2 as published by the
# Free Software Foundation. It is distributed WITHOUT ANY WARRANTY; see the
# file LICENSE for details.
"""GURT-view: Interactive RHI viewer: a height-versus-range cut through the open volume, every gate drawn as a polygon
with the beam's true geometry (edit/rhi.py::rhi_mesh). Opened from the Analysis menu; the azimuth comes from
the slider, entry, arrow keys or a click on the PPI, and is drawn on the PPI as a magenta line."""
import base64
import io
import math
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
from vispy.scene import visuals

from edit.rhi import rhi_mesh, mesh_pick, synth_rhi, save_csv

LINE_C = (1.0, 0.0, 1.0, 1.0)
BG = "#1a1a2e"


class _PpiMark:
    def __init__(self, scene):
        self.line = visuals.Line(connect="strip", color=LINE_C, width=2.0, parent=scene)
        self.pt = visuals.Markers(parent=scene)
        self.hide()

    def hide(self):
        self.line.visible = False
        self.pt.visible = False

    def draw(self, line, pt):
        self.line.set_data(pos=line)
        self.line.visible = True
        if pt is not None:
            self.pt.set_data(pos=pt, face_color=[(1, 0, 1, 1)], edge_color=[(1, 1, 1, 1)], size=8)
            self.pt.visible = True
        else:
            self.pt.visible = False


class RhiTool:
    def __init__(self, app, style):
        """style: dict(cmap=_field_cmap, colorize=_colorize, defaults=FIELD_DEFAULTS)."""
        self.app = app
        self.style = style
        self.picking = False
        self.win = None
        self._marks = {}
        self._line = None
        self._pt = None

    def open(self, az=None):
        if self.app.volume is None:
            messagebox.showinfo("RHI viewer", "Open a radar file first.")
            return
        if self.win is None or not self.win.winfo_exists():
            self.win = _RhiWindow(self, az if az is not None else 0.0)
        elif az is not None:
            self.win.set_azimuth(az)
        self.win.lift()

    def begin_pick(self):
        if self.app.volume is None:
            messagebox.showinfo("RHI viewer", "Open a radar file first.")
            return
        self.picking = True
        self.app.cursor_var.set("RHI: click the PPI along the azimuth to cut  (Esc / right-click to cancel)")
        self.app.bind("<Escape>", self._cancel_pick, add="+")

    def _cancel_pick(self, *_):
        if self.picking:
            self.picking = False
            self.app.cursor_var.set("Hold Ctrl over the radar for the cursor readout")

    def run_at(self, panel, x_km, y_km):
        self.picking = False
        self.app.cursor_var.set("Hold Ctrl over the radar for the cursor readout")
        self.open(math.degrees(math.atan2(x_km, y_km)) % 360.0)

    def clear(self):
        self._line = self._pt = None
        for m in self._marks.values():
            m.hide()
        self._redraw_all()

    def sync_visibility(self, sweep_index):
        if self.win is not None and self.win.winfo_exists():
            self.win.volume_maybe_changed()
        self._redraw_all()

    def show_overlay(self, az, r_km, hover_km=None):
        a = math.radians(az)
        self._line = np.array([[0.0, 0.0, 0.0], [r_km * math.sin(a), r_km * math.cos(a), 0.0]], dtype="float32")
        self._pt = None if hover_km is None else np.array([[hover_km * math.sin(a), hover_km * math.cos(a), 0.0]], dtype="float32")
        self._redraw_all()

    def _redraw_all(self):
        for panel in self.app.panels:
            ppi = panel.ppi
            m = self._marks.get(id(ppi))
            if m is None:
                m = self._marks[id(ppi)] = _PpiMark(ppi._view.scene)
            if self._line is not None:
                m.draw(self._line, self._pt)
            else:
                m.hide()
            try:
                ppi._vcanvas.update()
            except Exception:
                pass


class _RhiWindow(tk.Toplevel):
    def __init__(self, tool, az):
        super().__init__(tool.app)
        self.tool, self.app = tool, tool.app
        self.title("RHI viewer")
        self.geometry("1100x640")
        self.configure(bg=BG)
        self.mesh = None
        self._vol_id = id(self.app.volume)
        self._view = None                       # (x0, x1, z0, z1) once zoomed or panned
        self._pend = None
        self._drag = None
        self._img = None
        self._ax = None
        self._size = (900, 420)
        self.v_az = tk.DoubleVar(value=float(az))
        self.v_field = tk.StringVar()
        self.v_vmin = tk.StringVar()
        self.v_vmax = tk.StringVar()
        self.v_rmax = tk.StringVar(value="")
        self.v_zmax = tk.StringVar(value="")
        self.v_width = tk.StringVar(value="0")
        self.v_fill = tk.StringVar(value="3.0")
        self.v_bw = tk.StringVar(value="1.0")
        self.v_lines = tk.BooleanVar(value=False)
        self.v_equal = tk.BooleanVar(value=False)
        self.v_status = tk.StringVar(value="")
        self._build()
        self._fill_fields()
        self.protocol("WM_DELETE_WINDOW", self._close)
        self.after(50, lambda: self.set_azimuth(az))

    def _build(self):
        def lab(parent, text):
            return tk.Label(parent, text=text, bg=BG, fg="white")

        def ent(parent, var, w=6):
            e = tk.Entry(parent, textvariable=var, width=w, bg="#fff")
            e.bind("<Return>", lambda _e: self._rebuild())
            e.bind("<FocusOut>", lambda _e: None)
            return e

        top = tk.Frame(self, bg=BG)
        top.pack(fill="x", padx=6, pady=(6, 0))
        lab(top, "Azimuth").pack(side="left")
        for txt, d in (("<<", -5.0), ("<", -0.5)):
            tk.Button(top, text=txt, width=3, command=lambda d=d: self.step(d)).pack(side="left", padx=1)
        e = tk.Entry(top, textvariable=self.v_az, width=8, bg="#fff")
        e.pack(side="left", padx=2)
        e.bind("<Return>", lambda _e: self.set_azimuth(self._num(self.v_az, 0.0)))
        for txt, d in ((">", 0.5), (">>", 5.0)):
            tk.Button(top, text=txt, width=3, command=lambda d=d: self.step(d)).pack(side="left", padx=1)
        self.scale = tk.Scale(top, from_=0, to=359.5, resolution=0.5, orient="horizontal", length=320, showvalue=False,
                              bg=BG, fg="white", highlightthickness=0, troughcolor="#333",
                              command=lambda v: self._slide(float(v)))
        self.scale.pack(side="left", padx=8)
        tk.Button(top, text="Pick on PPI", command=self.tool.begin_pick).pack(side="left", padx=4)
        tk.Button(top, text="Refresh", command=self._rebuild).pack(side="left", padx=4)

        bar = tk.Frame(self, bg=BG)
        bar.pack(fill="x", padx=6, pady=4)
        lab(bar, "Field").pack(side="left")
        self.cb = ttk.Combobox(bar, textvariable=self.v_field, width=12, state="readonly")
        self.cb.pack(side="left", padx=2)
        self.cb.bind("<<ComboboxSelected>>", lambda _e: self._field_changed())
        lab(bar, "min").pack(side="left", padx=(8, 0))
        ent(bar, self.v_vmin, 6).pack(side="left")
        lab(bar, "max").pack(side="left", padx=(4, 0))
        ent(bar, self.v_vmax, 6).pack(side="left")
        tk.Button(bar, text="Auto", command=self._auto_range).pack(side="left", padx=2)
        tk.Button(bar, text="PPI palette", command=self._use_panel_palette).pack(side="left", padx=2)
        lab(bar, "Max range km").pack(side="left", padx=(10, 0))
        ent(bar, self.v_rmax, 5).pack(side="left")
        lab(bar, "Max height km").pack(side="left", padx=(6, 0))
        ent(bar, self.v_zmax, 5).pack(side="left")
        lab(bar, "Avg width deg").pack(side="left", padx=(6, 0))
        ent(bar, self.v_width, 4).pack(side="left")

        bar2 = tk.Frame(self, bg=BG)
        bar2.pack(fill="x", padx=6)
        lab(bar2, "Fill gaps up to deg").pack(side="left")
        ent(bar2, self.v_fill, 4).pack(side="left")
        lab(bar2, "Beamwidth deg").pack(side="left", padx=(8, 0))
        ent(bar2, self.v_bw, 4).pack(side="left")
        for text, var in (("Beam center lines", self.v_lines), ("True aspect (1:1)", self.v_equal)):
            tk.Checkbutton(bar2, text=text, variable=var, command=self._redraw, bg=BG, fg="white",
                           selectcolor="#333", activebackground=BG, activeforeground="white").pack(side="left", padx=8)
        tk.Button(bar2, text="Reset view", command=self._reset_view).pack(side="left", padx=4)
        tk.Button(bar2, text="Save image…", command=self._save_image).pack(side="left", padx=4)
        tk.Button(bar2, text="Save CSV…", command=self._save_csv).pack(side="left", padx=4)

        self.cv = tk.Canvas(self, bg="white", highlightthickness=0, width=900, height=420)
        self.cv.pack(fill="both", expand=True, padx=6, pady=4)
        tk.Label(self, textvariable=self.v_status, bg=BG, fg="#9fd", anchor="w", font=("Courier", 9)).pack(fill="x", padx=6, pady=(0, 6))
        self.cv.bind("<Configure>", self._on_resize)
        self.cv.bind("<Motion>", self._on_motion)
        self.cv.bind("<ButtonPress-1>", self._on_press)
        self.cv.bind("<B1-Motion>", self._on_drag)
        self.cv.bind("<ButtonRelease-1>", lambda _e: setattr(self, "_drag", None))
        self.cv.bind("<Double-Button-1>", lambda _e: self._reset_view())
        self.cv.bind("<MouseWheel>", lambda e: self._zoom(e, 1.25 if e.delta > 0 else 0.8))
        self.cv.bind("<Button-4>", lambda e: self._zoom(e, 1.25))
        self.cv.bind("<Button-5>", lambda e: self._zoom(e, 0.8))
        self.cv.bind("<Enter>", lambda _e: self.cv.focus_set())
        self.cv.bind("<Leave>", lambda _e: self._hover_off())
        self.cv.bind("<Left>", lambda e: self.step(-5.0 if e.state & 1 else -0.5))
        self.cv.bind("<Right>", lambda e: self.step(5.0 if e.state & 1 else 0.5))

    @staticmethod
    def _num(var, default):
        try:
            return float(var.get())
        except (ValueError, tk.TclError):
            return default

    def _fill_fields(self):
        names = []
        for sw in self.app.volume.sweeps:
            for n in sw.fields:
                if n not in names:
                    names.append(n)
        self.cb["values"] = names
        if not self.v_field.get() or self.v_field.get() not in names:
            fi = self._panel_info()
            self.v_field.set(fi[0] if fi and fi[0] in names else (names[0] if names else ""))
            self._use_panel_palette(redraw=False)

    def _panel_info(self, field=None):
        panels = list(self.app.panels)
        act = getattr(self.app, "_active_panel", None)
        if act in panels:
            panels.remove(act)
            panels.insert(0, act)
        for p in panels:
            try:
                fi = p.current_field_info()
            except Exception:
                fi = None
            if fi and (field is None or fi[0] == field):
                return fi
        return None

    def _field_changed(self):
        self._use_panel_palette(redraw=False)
        self._rebuild()

    def _use_panel_palette(self, redraw=True):
        f = self.v_field.get()
        fi = self._panel_info(f)
        if fi:
            self.v_vmin.set(str(fi[2]))
            self.v_vmax.set(str(fi[3]))
            self._cmap_name = fi[4]
        else:
            d = self.tool.style["defaults"].get(f, (f, -50, 50, "Carbone42"))
            self.v_vmin.set(str(d[1]))
            self.v_vmax.set(str(d[2]))
            self._cmap_name = d[3]
        if redraw:
            self._redraw()

    def _auto_range(self):
        if self.mesh is None or not self.mesh["vals"].size:
            return
        v = self.mesh["vals"]
        lo, hi = float(np.nanpercentile(v, 2)), float(np.nanpercentile(v, 98))
        if self.v_field.get().upper().startswith(("VEL", "VE", "VC", "VM")) and not self.v_field.get().upper().startswith("VMAG"):
            m = max(abs(lo), abs(hi))
            lo, hi = -m, m
        self.v_vmin.set("%.4g" % lo)
        self.v_vmax.set("%.4g" % hi)
        self._redraw()

    def volume_maybe_changed(self):
        if id(self.app.volume) != self._vol_id and self.app.volume is not None:
            self._vol_id = id(self.app.volume)
            self.v_field.set("")
            self._fill_fields()
            self._view = None
            self._rebuild()

    def step(self, d):
        self.set_azimuth((self._num(self.v_az, 0.0) + d) % 360.0)

    def _slide(self, v):
        self.v_az.set(v)
        if self._pend is None:
            self._pend = self.after(40, lambda: (setattr(self, "_pend", None), self._rebuild()))

    def set_azimuth(self, az):
        self.v_az.set(round(float(az) % 360.0, 2))
        try:
            self.scale.set(float(self.v_az.get()))
        except tk.TclError:
            pass
        self._rebuild()

    def _rebuild(self):
        vol = self.app.volume
        if vol is None:
            return
        az = self._num(self.v_az, 0.0) % 360.0
        try:
            rmax = self._num(self.v_rmax, 0.0) or None
            self.mesh = rhi_mesh(vol, az, self.v_field.get(), width_deg=max(0.0, self._num(self.v_width, 0.0)),
                                 max_fill_deg=max(0.0, self._num(self.v_fill, 3.0)),
                                 beamwidth_deg=max(0.05, self._num(self.v_bw, 1.0)), max_range_km=rmax)
        except Exception as e:
            self.mesh = None
            self.v_status.set(f"No RHI at azimuth {az:.1f}: {e}")
            self._draw_message(f"No data along azimuth {az:.1f} deg for {self.v_field.get()}\n{e}")
            self.tool.show_overlay(az, 60.0)
            return
        self.tool.show_overlay(az, self.mesh["x_max_km"])
        n = len(self.mesh["beams"])
        self.v_status.set(f"azimuth {az:.1f}   {n} beam{'s' if n != 1 else ''}"
                          + ("  (a single sweep: one strip)" if n == 1 else ""))
        self._redraw()

    def _make_fig(self, W, H, dpi, mesh_only=False):
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.collections import PolyCollection
        m = self.mesh
        st = self.tool.style
        vmin, vmax = self._num(self.v_vmin, -50.0), self._num(self.v_vmax, 50.0)
        if vmax <= vmin:
            vmax = vmin + 1.0
        fig = Figure(figsize=(W / dpi, H / dpi), dpi=dpi)
        fig.patch.set_facecolor("white")
        FigureCanvasAgg(fig)
        ax = fig.add_axes([0.07, 0.13, 0.80, 0.78])
        cax = fig.add_axes([0.89, 0.13, 0.018, 0.78])
        cm = st["cmap"](self.v_field.get(), getattr(self, "_cmap_name", "Carbone42"))
        rgba = st["colorize"](cm, m["vals"], vmin, vmax)
        pc = PolyCollection(m["verts"], facecolors=rgba, edgecolors=rgba, linewidths=0.35, antialiaseds=False)
        pc.set_zorder(3)                      # data above the grid lines
        ax.add_collection(pc)
        if self.v_lines.get():
            for b in m["beams"]:
                ax.plot(b["s_km"], b["h_km"], color="0.25", lw=0.5)
                ax.text(b["s_km"][-1], b["h_km"][-1], " %.1f\u00b0" % b["el"], fontsize=7, color="0.2", clip_on=True)
        x1 = self._num(self.v_rmax, 0.0) or m["x_max_km"]
        z1 = self._num(self.v_zmax, 0.0) or m["z_max_km"] * 1.03
        x0, x1v, z0, z1v = self._view if self._view else (0.0, x1, 0.0, z1)
        ax.set_xlim(x0, x1v)
        ax.set_ylim(z0, z1v)
        if self.v_equal.get():
            ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("Ground range (km)")
        ax.set_ylabel("Height above radar (km)")
        els = [b["el"] for b in m["beams"]]
        ax.set_title("%s   RHI azimuth %.1f\u00b0   (%d beams, %.1f\u2013%.1f\u00b0)" % (
            self.v_field.get(), m["azimuth"], len(els), min(els), max(els)), fontsize=10)
        ax.grid(True, color="0.8", lw=0.4)
        grad = np.linspace(vmin, vmax, 256)
        cax.imshow(st["colorize"](cm, grad, vmin, vmax)[::-1][:, None, :], aspect="auto", extent=[0, 1, vmin, vmax])
        cax.set_xticks([])
        cax.yaxis.tick_right()
        cax.tick_params(labelsize=8)
        self._ax = ax
        return fig

    def _png_into_canvas(self, fig, W, H):
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=fig.dpi)
        self._img = tk.PhotoImage(data=base64.b64encode(buf.getvalue()))
        self.cv.delete("all")
        self.cv.create_image(0, 0, image=self._img, anchor="nw")

    def _draw_message(self, text):
        self._ax = None
        self.cv.delete("all")
        self.cv.create_text(20, 20, text=text, anchor="nw", fill="#333", font=("Helvetica", 11))

    def _redraw(self):
        if self.mesh is None:
            return
        W, H = self._size
        try:
            fig = self._make_fig(W, H, 100)
            self._png_into_canvas(fig, W, H)
        except Exception as e:
            import traceback
            print(traceback.format_exc())
            self.v_status.set(f"Draw failed: {e}")

    def _on_resize(self, e):
        if (e.width, e.height) != self._size and e.width > 100 and e.height > 100:
            self._size = (e.width, e.height)
            if getattr(self, "_rs", None):
                self.after_cancel(self._rs)
            self._rs = self.after(120, self._redraw)

    def _data(self, x, y):
        if self._ax is None:
            return None
        W, H = self._size
        try:
            return tuple(self._ax.transData.inverted().transform((x, H - y)))
        except Exception:
            return None

    def _on_motion(self, e):
        d = self._data(e.x, e.y)
        if d is None or self.mesh is None:
            return
        x, z = d
        ax = self._ax
        x0, x1 = ax.get_xlim()
        z0, z1 = ax.get_ylim()
        if not (x0 <= x <= x1 and z0 <= z <= z1):
            self._hover_off()
            return
        i = mesh_pick(self.mesh, x, z)
        f = self.v_field.get()
        if i >= 0:
            self.v_status.set("%s = %.2f   beam range %.2f km   ground %.1f km   height %.2f km   elevation %.2f\u00b0   azimuth %.1f"
                              % (f, self.mesh["vals"][i], self.mesh["rng_km"][i], x, z, self.mesh["elev"][i],
                                 self.mesh["beams"][int(self.mesh["beam"][i])]["az"]))
        else:
            self.v_status.set("no data   ground %.1f km   height %.2f km" % (x, z))
        self.tool.show_overlay(self.mesh["azimuth"], self.mesh["x_max_km"], hover_km=max(0.0, x))

    def _hover_off(self):
        if self.mesh is not None:
            self.tool.show_overlay(self.mesh["azimuth"], self.mesh["x_max_km"])

    def _on_press(self, e):
        d = self._data(e.x, e.y)
        if d is not None and self._ax is not None:
            self._drag = (e.x, e.y, self._ax.get_xlim(), self._ax.get_ylim())

    def _on_drag(self, e):
        if not self._drag or self._ax is None:
            return
        px, py, xl, yl = self._drag
        ax = self._ax
        bb = ax.get_window_extent()
        dx = -(e.x - px) / max(bb.width, 1) * (xl[1] - xl[0])
        dz = (e.y - py) / max(bb.height, 1) * (yl[1] - yl[0])
        self._view = (xl[0] + dx, xl[1] + dx, yl[0] + dz, yl[1] + dz)
        if getattr(self, "_dr", None) is None:
            self._dr = self.after(40, self._drag_redraw)

    def _drag_redraw(self):
        self._dr = None
        self._redraw()

    def _zoom(self, e, f):
        d = self._data(e.x, e.y)
        if d is None or self._ax is None:
            return
        x, z = d
        x0, x1 = self._ax.get_xlim()
        z0, z1 = self._ax.get_ylim()
        self._view = (x - (x - x0) / f, x + (x1 - x) / f, z - (z - z0) / f, z + (z1 - z) / f)
        self._redraw()

    def _reset_view(self):
        self._view = None
        self._redraw()

    def _save_image(self):
        if self.mesh is None:
            return
        p = filedialog.asksaveasfilename(parent=self, defaultextension=".png", initialfile="rhi_az%03d.png" % round(self.mesh["azimuth"]),
                                         filetypes=[("PNG", "*.png"), ("PDF", "*.pdf"), ("SVG", "*.svg")])
        if p:
            fig = self._make_fig(1400, 600, 130)
            fig.savefig(p, dpi=130)
            self.v_status.set("saved " + p)

    def _save_csv(self):
        if self.mesh is None:
            return
        p = filedialog.asksaveasfilename(parent=self, defaultextension=".csv", initialfile="rhi_az%03d.csv" % round(self.mesh["azimuth"]),
                                         filetypes=[("CSV", "*.csv")])
        if not p:
            return
        try:
            g = synth_rhi(self.app.volume, self.mesh["azimuth"], self.v_field.get(),
                          max_range_km=self._num(self.v_rmax, 0.0) or None, width_deg=max(0.0, self._num(self.v_width, 0.0)))
            save_csv(g, p)
            self.v_status.set("saved " + p + " (gridded 250 m)")
        except Exception as e:
            messagebox.showerror("RHI viewer", f"CSV failed:\n\n{e}", parent=self)

    def _close(self):
        self.tool.clear()
        self.destroy()
