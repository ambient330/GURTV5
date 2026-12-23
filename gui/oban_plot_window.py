# SPDX-License-Identifier: GPL-2.0-only
# GURT - Copyright (C) the GURT authors.
# This program is free software; you can redistribute it and/or modify it under
# the terms of the GNU General Public License version 2 as published by the
# Free Software Foundation. It is distributed WITHOUT ANY WARRANTY; see the
# file LICENSE for details.
"""GURT-view: Window that plots a `gurt_cli oban` output stack (.npz / .nc) in GURT's plot style."""
import base64
import io
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np

BG, FG, ENTRY = "#2b2b2b", "#e0e0e0", "#3c3c3c"


class ObanPlotWindow:
    def __init__(self, parent, path=None):
        from edit import oban_plots as op
        self.op = op
        self.parent = parent
        if path is None:
            path = filedialog.askopenfilename(parent=parent, title="Open objective-analysis output",
                                              filetypes=[("OBAN stack", "*.npz *.nc"), ("All files", "*.*")])
            if not path:
                return
        try:
            self.stack = op.read_stack(path)
        except Exception as e:
            messagebox.showerror("Objective analysis plots", f"Could not read {path}:\n{e}", parent=parent)
            return
        self.path = path
        self.fig = None
        self.win = tk.Toplevel(parent)
        self.win.title(f"Objective analysis - {path}")
        self.win.configure(bg=BG)
        top = tk.Frame(self.win, bg=BG)
        top.pack(fill="x", padx=8, pady=6)
        self.kind = tk.StringVar(value="series" if len(self.stack["time_s"]) > 1 else "map")
        for k, lab in (("series", "Peaks vs. time"), ("panels", "Panels"), ("map", "Map")):
            tk.Radiobutton(top, text=lab, variable=self.kind, value=k, command=self.draw, bg=BG, fg=FG,
                           selectcolor="#444444", activebackground=BG, activeforeground=FG).pack(side="left", padx=4)
        tk.Label(top, text="Time (s):", bg=BG, fg=FG).pack(side="left", padx=(12, 2))
        self.tvar = tk.StringVar(value=f"{self.stack['time_s'][0]:.1f}")
        ttk.Combobox(top, textvariable=self.tvar, values=[f"{t:.1f}" for t in self.stack["time_s"]], width=8,
                     state="readonly").pack(side="left")
        self.tvar.trace_add("write", lambda *_: self.draw())
        tk.Label(top, text="Color range:", bg=BG, fg=FG).pack(side="left", padx=(12, 2))
        self.vl = tk.StringVar(value="")
        e = tk.Entry(top, textvariable=self.vl, width=10, bg=ENTRY, fg=FG, insertbackground=FG)
        e.pack(side="left")
        e.bind("<Return>", lambda _e: self.draw())
        tk.Label(top, text="(e.g. -60,60)", bg=BG, fg="#999999").pack(side="left", padx=4)
        tk.Button(top, text="Save plot…", command=self.save, bg=BG, fg=FG).pack(side="right", padx=4)
        tk.Button(top, text="Save GIF…", command=self.save_gif, bg=BG, fg=FG).pack(side="right", padx=4)
        tk.Button(top, text="Save stats CSV…", command=self.save_stats, bg=BG, fg=FG).pack(side="right", padx=4)
        self.img_lbl = tk.Label(self.win, bg="white")
        self.img_lbl.pack(padx=8, pady=(0, 8))
        self.draw()

    def _vlim(self):
        s = self.vl.get().strip()
        if not s:
            return None
        try:
            lo, hi = (float(v) for v in s.split(","))
            return (lo, hi)
        except ValueError:
            return None

    def draw(self):
        op, st = self.op, self.stack
        try:
            k = self.kind.get()
            if k == "series":
                if len(st["time_s"]) < 2:
                    raise ValueError("the stack has a single time; use Map")
                self.fig = op.plot_series(st)
            elif k == "panels":
                self.fig = op.plot_panels(st, vlim=self._vlim())
            else:
                i = int(np.argmin(np.abs(st["time_s"] - float(self.tvar.get()))))
                self.fig = op.plot_map(st, i, vlim=self._vlim())
            buf = io.BytesIO()
            self.fig.savefig(buf, format="png", dpi=100, facecolor="white")
            self._img = tk.PhotoImage(data=base64.b64encode(buf.getvalue()))
            self.img_lbl.configure(image=self._img, text="")
        except Exception as e:
            self.fig = None
            self.img_lbl.configure(image="", text=str(e), fg="black")

    def save(self):
        if self.fig is None:
            return
        out = filedialog.asksaveasfilename(parent=self.win, title="Save plot", defaultextension=".png",
                                           filetypes=[("PNG", "*.png"), ("PDF", "*.pdf"), ("SVG", "*.svg")])
        if out:
            self.op.save_figure(self.fig, out)

    def save_gif(self):
        if len(self.stack["time_s"]) < 2:
            messagebox.showinfo("Objective analysis plots", "A GIF needs at least two times.", parent=self.win)
            return
        out = filedialog.asksaveasfilename(parent=self.win, title="Save animated GIF", defaultextension=".gif",
                                           filetypes=[("GIF", "*.gif")])
        if not out:
            return
        try:
            self.win.config(cursor="watch"); self.win.update_idletasks()
            self.op.make_gif(self.stack, out, vlim=self._vlim())
        except Exception as e:
            messagebox.showerror("Objective analysis plots", str(e), parent=self.win)
        finally:
            self.win.config(cursor="")

    def save_stats(self):
        out = filedialog.asksaveasfilename(parent=self.win, title="Save statistics", defaultextension=".csv",
                                           filetypes=[("CSV", "*.csv")], initialfile="oban_stats.csv")
        if out:
            self.op.write_stats_csv(self.stack, out)
