# SPDX-License-Identifier: GPL-2.0-only
"""GURT-view: VAD analysis window (Analysis menu): harmonic fit of velocity around range rings centered on the radar.
The maths is in edit/vad.py (ported from DREADER's -vad mode)."""
import os
import sys
import tkinter as tk
import base64
from tkinter import filedialog, messagebox, ttk

import numpy as np

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
from edit import vad as V
from edit import vad_plot as VP


class VadTool:
    def __init__(self, app):
        self.app = app
        self.settings = {"rmin": 1.0, "rmax": 20.0, "step": 0.0, "waves": 3, "half": 0, "robust": "none", "gap": 120.0}
        self.rows = []
        self._title = "VAD analysis"
        self._win = None
        self._img = None
        self._after = None

    def open(self):
        app = self.app
        if app.volume is None:
            messagebox.showinfo("VAD analysis", "Open a radar file first.")
            return
        if self._win is not None and self._win.winfo_exists():
            self._win.lift()
            return
        w = self._win = tk.Toplevel(app)
        w.title("VAD analysis")
        w.geometry("1120x900")
        top = tk.Frame(w)
        top.pack(fill="x", padx=8, pady=6)
        vs = {}
        for i, (label, key, width) in enumerate([
                ("Range from (km)", "rmin", 7), ("to (km)", "rmax", 7), ("step (km, 0 = gate)", "step", 7),
                ("Harmonics (1-6)", "waves", 4), ("Extra gates each side", "half", 4), ("Largest gap (deg)", "gap", 5)]):
            tk.Label(top, text=label).grid(row=0, column=2 * i, sticky="e", padx=(8, 2))
            v = tk.StringVar(value=str(self.settings[key]))
            tk.Entry(top, textvariable=v, width=width).grid(row=0, column=2 * i + 1)
            vs[key] = v
        tk.Label(top, text="Outliers").grid(row=1, column=0, sticky="e", padx=(8, 2), pady=4)
        rob = tk.StringVar(value=self.settings["robust"])
        ttk.Combobox(top, textvariable=rob, values=("none", "trim", "huber"), width=8,
                     state="readonly").grid(row=1, column=1, pady=4)
        tk.Button(top, text="Run on the active panel's field", command=lambda: self._run(vs, rob)).grid(
            row=1, column=2, columnspan=4, padx=8)
        tk.Button(top, text="Save CSV…", command=self._save).grid(row=1, column=6, columnspan=2)
        tk.Button(top, text="Plot a VAD CSV…", command=self._load_csv).grid(row=1, column=8, columnspan=2)
        tk.Button(top, text="Save plot…", command=self._save_plot).grid(row=1, column=10, columnspan=2)
        self._info = tk.Label(w, anchor="w", justify="left", font=("TkDefaultFont", 9, "bold"))
        self._info.pack(fill="x", padx=8)
        cols = ["Range km", "n", "rej", "gap", "rms", "speed", "from", "div 1/s", "def 1/s", "axis"]
        nb = ttk.Notebook(w)
        nb.pack(fill="both", expand=True, padx=8, pady=6)
        self._nb = nb
        plots = tk.Frame(nb, bg="white")
        nb.add(plots, text="Plots")
        self._plot_lbl = tk.Label(plots, bg="white", text="Run the analysis, or load a VAD CSV, to see the plots.")
        self._plot_lbl.pack(fill="both", expand=True)
        plots.bind("<Configure>", self._on_resize)
        tab = tk.Frame(nb)
        nb.add(tab, text="Table")
        self._plots_frame = plots
        self._tv = ttk.Treeview(tab, columns=list(range(len(cols))), show="headings")
        for c, h in enumerate(cols):
            self._tv.heading(c, text=h)
            self._tv.column(c, anchor="center", width=85, stretch=True)
        sb = ttk.Scrollbar(tab, orient="vertical", command=self._tv.yview)
        self._tv.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self._tv.pack(fill="both", expand=True)

    def _field(self):
        app = self.app
        si = max(0, min(len(app.volume.sweeps) - 1, app.sweep_index.get()))
        sweep = app.volume.sweeps[si]
        panel = getattr(app, "_active_panel", None) or (app.panels[0] if app.panels else None)
        fi = panel.current_field_info() if panel is not None else None
        if fi is None or fi[0] not in sweep.fields:
            raise ValueError("The active panel has no field in this sweep.")
        if getattr(sweep, "scan_type", "ppi") == "rhi":
            raise ValueError("VAD analysis needs a PPI sweep.")
        return si, sweep, fi[0]

    def _run(self, vs, rob):
        try:
            for k, v in vs.items():
                self.settings[k] = float(v.get()) if k in ("rmin", "rmax", "step", "gap") else int(float(v.get()))
            self.settings["robust"] = rob.get()
            si, sweep, fname = self._field()
            st = self.settings
            vel = np.ma.filled(np.ma.asarray(sweep.fields[fname], float), np.nan)
            elev = float(np.nanmedian(sweep.elevation)) if sweep.elevation is not None else 0.0
            self.rows = V.vad_profile(vel, np.asarray(sweep.azimuth, float), np.asarray(sweep.ranges, float) / 1000.0,
                                      st["rmin"], st["rmax"], st["step"] or None, elev, st["waves"], st["half"],
                                      st["robust"], st["gap"])
        except Exception as e:
            messagebox.showerror("VAD analysis", str(e))
            return
        self._title = f"VAD analysis: field {fname}, sweep {si}, elevation {elev:.2f} deg"
        self._fill_table()
        self._info.config(text=(f"Field {fname}, sweep {si}, elevation {elev:.2f} deg: {len(self.rows)} rings fitted "
                                f"(rings with a hole over {st['gap']:.0f} deg or too few gates are skipped)."
                                if self.rows else "No ring could be fitted: too few valid gates, or the azimuth coverage has a hole wider than the largest gap allowed (sector scans need a bigger value and 1-2 harmonics)."))
        self._replot()

    def _fill_table(self):
        self._tv.delete(*self._tv.get_children())
        f = lambda x, p="{:.2f}": p.format(x) if x == x else "--"
        for r in self.rows:
            self._tv.insert("", "end", values=[
                f(r["range_km"]), r["n"], r["n_rej"], f(r["max_gap_deg"], "{:.0f}"), f(r["rms"]), f(r["speed"], "{:.1f}"),
                f(r["dir_from"], "{:.0f}"), f(r["div"], "{:.2e}"), f(r["deform"], "{:.2e}"), f(r["deform_axis"], "{:.0f}")])

    def _replot(self):
        """Draw the plots at the size of the Plots tab."""
        self._after = None
        if not self.rows:
            self._plot_lbl.config(image="", text="No ring could be fitted, so there is nothing to plot.")
            self._img = None
            return
        w = max(600, self._plots_frame.winfo_width() - 4)
        h = max(450, self._plots_frame.winfo_height() - 4)
        try:
            png = VP.vad_png(self.rows, self._title, size=(w / 100.0, h / 100.0), dpi=100)
            self._img = tk.PhotoImage(data=base64.b64encode(png))
            self._plot_lbl.config(image=self._img, text="")
        except Exception as e:                      # matplotlib missing or a plotting error
            self._plot_lbl.config(image="", text=f"Could not draw the plots: {e}")
            self._img = None

    def _on_resize(self, _e=None):
        if self._after is not None:
            self._plots_frame.after_cancel(self._after)
        if self.rows:
            self._after = self._plots_frame.after(250, self._replot)

    def _load_csv(self):
        p = filedialog.askopenfilename(filetypes=[("VAD CSV", "*.csv"), ("All files", "*.*")])
        if not p:
            return
        try:
            self.rows = VP.read_vad_csv(p)
        except Exception as e:
            messagebox.showerror("VAD analysis", f"Could not read {os.path.basename(p)}:\n{e}")
            return
        self._title = f"VAD analysis: {os.path.basename(p)}"
        self._info.config(text=f"{len(self.rows)} rings loaded from {os.path.basename(p)}.")
        self._fill_table()
        self._nb.select(0)
        self._replot()

    def _save_plot(self):
        if not self.rows:
            messagebox.showinfo("VAD analysis", "Run the analysis or load a CSV first.")
            return
        p = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG", "*.png")])
        if p:
            with open(p, "wb") as fh:
                fh.write(VP.vad_png(self.rows, self._title, size=(11.0, 8.6), dpi=150))

    def _save(self):
        if not self.rows:
            messagebox.showinfo("VAD analysis", "Run the analysis first.")
            return
        p = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV", "*.csv")])
        if p:
            V.vad_to_csv(self.rows, p)
