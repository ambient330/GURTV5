# SPDX-License-Identifier: GPL-2.0-only
# GURT - Copyright (C) the GURT authors.
# This program is free software; you can redistribute it and/or modify it under
# the terms of the GNU General Public License version 2 as published by the
# Free Software Foundation. It is distributed WITHOUT ANY WARRANTY; see the
# file LICENSE for details.
"""GURT-view: gui/asce7_dialog.py - Analysis > Tornado loads (ASCE 7-22 Ch. 32)...: design pressures from a tornado speed."""
import tkinter as tk
from tkinter import ttk

import asce7_tornado as A7

FIELDS = [                                   # label, key, default, hint
    ("Tornado speed V_T (m/s)", "vt", "60", "3-s gust at 10 m"),
    ("Wall point height z (m)", "z", "10", ""),
    ("Mean roof height h (m)", "h", "10", ""),
    ("Ground elevation (m)", "elev", "0", "K_e = exp(-0.0000362 z)"),
    ("Gust-effect factor G_T", "gt", "0.85", "0.85 or Eq. 26.11-6"),
    ("Building length L along the wind (m)", "L", "", "with B: all surfaces, Fig. 27.3-1"),
    ("Building width B across the wind (m)", "B", "", ""),
    ("Roof angle theta (deg)", "theta", "0", ""),
    ("MWFRS Cp (blank = skip)", "cp", "", "single surface, Chapter 27"),
    ("C&C (GCp) (blank = skip)", "gcp", "", "Chapter 30"),
    ("Roof zone for C&C (1-3)", "zone", "1", "K_vT, Table 32.14-1"),
    ("Roof slope for C&C (deg)", "slope", "0", "K_vT, Table 32.14-1"),
    ("Force coefficient Cf (blank = skip)", "cf", "", "Chapter 29"),
    ("Projected area A (m2)", "area", "", ""),
    ("Basic wind speed V (m/s, optional)", "vbasic", "", "Figure 32.1-2 test"),
]


class Asce7Dialog(tk.Toplevel):
    def __init__(self, app):
        super().__init__(app)
        self.app = app
        self.title("Tornado loads - ASCE/SEI 7-22 Chapter 32")
        self.transient(app)
        self.v = {}
        f = ttk.Frame(self, padding=8)
        f.pack(fill="x")
        for r, (lab, key, dflt, hint) in enumerate(FIELDS):
            ttk.Label(f, text=lab).grid(row=r, column=0, sticky="w", pady=1)
            self.v[key] = tk.StringVar(value=dflt)
            ttk.Entry(f, textvariable=self.v[key], width=10).grid(row=r, column=1, padx=6)
            ttk.Label(f, text=hint, foreground="#666666").grid(row=r, column=2, sticky="w")
        r = len(FIELDS)
        self.enc = tk.StringVar(value="enclosed")
        ttk.Label(f, text="Enclosure").grid(row=r, column=0, sticky="w")
        ttk.Combobox(f, textvariable=self.enc, values=sorted(A7.GCPI), width=18, state="readonly").grid(
            row=r, column=1, columnspan=2, sticky="w", padx=6)
        self.surf = tk.StringVar(value="wall")
        ttk.Label(f, text="Cp / GCp surface").grid(row=r + 1, column=0, sticky="w")
        ttk.Combobox(f, textvariable=self.surf, values=("wall", "roof"), width=18, state="readonly").grid(
            row=r + 1, column=1, columnspan=2, sticky="w", padx=6)
        self.kd = tk.StringVar(value="cc_other")
        ttk.Label(f, text="K_dT for C&C").grid(row=r + 2, column=0, sticky="w")
        ttk.Combobox(f, textvariable=self.kd, values=("cc_essential", "cc_roof_zone1p", "cc_other"), width=18,
                     state="readonly").grid(row=r + 2, column=1, columnspan=2, sticky="w", padx=6)
        b = ttk.Frame(self, padding=(8, 0))
        b.pack(fill="x")
        ttk.Button(b, text="Use peak Vgmax from vortex run", command=self.use_vgmax).pack(side="left")
        ttk.Button(b, text="Compute", command=self.compute).pack(side="left", padx=8)
        self.out = tk.Text(self, width=120, height=22, font=("Courier", 9), wrap="none")
        self.out.pack(fill="both", expand=True, padx=8, pady=8)
        self.compute()

    def use_vgmax(self):
        dets = getattr(getattr(self.app, "_detect", None), "dets", None) or []
        vals = [d["vgmax"] for d in dets if "vgmax" in d]
        if not vals:
            self._show("No Vgmax values yet: run a vortex track (full release) first.")
            return
        self.v["vt"].set(f"{max(vals):.1f}")
        self.compute()
        self.out.insert("end", "\n  V_T was filled from the run's peak Vgmax (not 3-s averaged, not corrected for height).\n")

    def _show(self, text):
        self.out.delete("1.0", "end")
        self.out.insert("1.0", text)

    @staticmethod
    def _f(s):
        s = s.strip()
        return float(s) if s else None

    def compute(self):
        try:
            g = {k: self._f(var.get()) for k, var in self.v.items()}
            if g["vt"] is None:
                raise ValueError("V_T is required")
            ke = A7.ke_elevation(g["elev"] or 0.0)
            lines = A7.report(g["vt"], g["z"] or 10.0, g["h"] or 10.0, ke, g["gt"] or 0.85, self.enc.get(), "mwfrs",
                              self.kd.get(), g["cp"], self.surf.get(), g["gcp"], self.surf.get(), int(g["zone"] or 1),
                              g["slope"] or 0.0, g["cf"], g["area"], g["vbasic"], "C", 3, None, g["L"], g["B"],
                              g["theta"] or 0.0)
            self._show("\n".join(lines) + "\n")
        except Exception as e:
            self._show(f"Check the inputs: {e}\n")
