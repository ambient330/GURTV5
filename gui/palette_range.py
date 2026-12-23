# SPDX-License-Identifier: GPL-2.0-only
# GURT - Copyright (C) the GURT authors.
# This program is free software; you can redistribute it and/or modify it under
# the terms of the GNU General Public License version 2 as published by the
# Free Software Foundation. It is distributed WITHOUT ANY WARRANTY; see the
# file LICENSE for details.
"""GURT-view: Palette > Offset / Scaler / Autorange window (right-click menu on a panel).

The panel's color range is written as

    center = base_center + offset
    width  = base_width  * scaler
    vmin, vmax = center -/+ width / 2

where *base* is the panel's min / max when the window opened (or after Autorange).
Moving either slider, or typing a value and pressing Enter, updates the panel's
min / max live - the same values the Param & Colors dialog edits.
"""

import math
import tkinter as tk

import numpy as np

_BG = "#f0f0f0"
_FG = "black"


def autorange(values, symmetric=False, lo_pct=0.5, hi_pct=99.5):
    """(vmin, vmax) from the finite values of *values* (percentiles, so a few wild gates do not
    stretch the palette). *symmetric* gives -m..m (velocity-like fields). None if no data."""
    v = np.ma.filled(values, np.nan) if np.ma.isMaskedArray(values) else np.asarray(values)
    v = np.asarray(v, dtype="float64").ravel()
    v = v[np.isfinite(v)]
    if v.size == 0:
        return None
    if v.size > 400_000:                       # percentiles of a sample are plenty for a palette
        v = v[:: v.size // 200_000]
    lo, hi = np.percentile(v, [lo_pct, hi_pct])
    if symmetric:
        m = float(max(abs(lo), abs(hi))) or 1.0
        return -m, m
    if hi <= lo:
        hi = lo + 1.0
    return float(lo), float(hi)


class PaletteRangeWindow:
    """One small always-on-top window per panel (re-opening it lifts the existing one)."""

    _open = {}                                 # id(panel) -> PaletteRangeWindow

    @classmethod
    def show(cls, app, panel, x=None, y=None, defaults=None):
        w = cls._open.get(id(panel))
        if w is not None and w.win.winfo_exists():
            w._rebase()
            w.win.lift()
            return w
        w = cls(app, panel, x, y, defaults)
        cls._open[id(panel)] = w
        return w

    def __init__(self, app, panel, x=None, y=None, defaults=None):
        self.app, self.panel = app, panel
        self.defaults = defaults or {}       # FIELD_DEFAULTS: name -> (label, vmin, vmax, cmap)
        self._job = None
        win = self.win = tk.Toplevel(app)
        win.title("Palette")
        win.configure(bg=_BG)
        win.resizable(False, False)
        win.transient(app)
        win.protocol("WM_DELETE_WINDOW", self.close)
        if x is not None and y is not None:
            win.geometry(f"+{int(x)}+{int(y)}")

        self.offset_var = tk.StringVar(value="0.00")
        self.scaler_var = tk.StringVar(value="1.00")
        self.off_pos = tk.DoubleVar(value=0.0)      # slider position, data units
        self.sc_pos = tk.DoubleVar(value=0.0)       # slider position, log10(scaler)

        for c, title in ((0, "Offset"), (1, "Scaler")):
            tk.Label(win, text=title, bg=_BG, fg=_FG).grid(row=0, column=c, padx=14, pady=(8, 2))
        eo = tk.Entry(win, textvariable=self.offset_var, width=9, justify="center")
        es = tk.Entry(win, textvariable=self.scaler_var, width=9, justify="center")
        eo.grid(row=1, column=0, padx=14)
        es.grid(row=1, column=1, padx=14)
        eo.bind("<Return>", self._typed)
        es.bind("<Return>", self._typed)
        eo.bind("<FocusOut>", self._typed)
        es.bind("<FocusOut>", self._typed)

        self.off_scale = tk.Scale(win, variable=self.off_pos, orient="vertical", showvalue=False,
                                  length=190, bg=_BG, highlightthickness=0, troughcolor="#e0e0e0",
                                  command=self._slid)
        self.sc_scale = tk.Scale(win, variable=self.sc_pos, orient="vertical", showvalue=False,
                                 from_=1.0, to=-1.0, resolution=0.005, length=190, bg=_BG,
                                 highlightthickness=0, troughcolor="#e0e0e0", command=self._slid)
        self.off_scale.grid(row=2, column=0, pady=8)
        self.sc_scale.grid(row=2, column=1, pady=8)

        self.info = tk.StringVar(value="")
        tk.Label(win, textvariable=self.info, bg=_BG, fg="#555", font=("TkDefaultFont", 8)
                 ).grid(row=3, column=0, columnspan=2)
        bf = tk.Frame(win, bg=_BG)
        bf.grid(row=4, column=0, columnspan=2, pady=(2, 8))
        tk.Button(bf, text="Autorange", command=self.autorange).pack(side="left", padx=4)
        tk.Button(bf, text="Reset", command=self.reset).pack(side="left", padx=4)
        win.bind("<Escape>", lambda e: self.close())
        self._rebase()

    def _panel_range(self):
        fi = self.panel.current_field_info()
        if fi is None:
            return None
        return float(fi[2]), float(fi[3])

    def _rebase(self, vmin=None, vmax=None):
        """Make (vmin, vmax) - default: the panel's current range - the new zero-offset, x1 base."""
        if vmin is None:
            r = self._panel_range()
            if r is None:
                return
            vmin, vmax = r
        self.base_c = 0.5 * (vmin + vmax)
        self.base_w = (vmax - vmin) or 1.0
        span = abs(self.base_w)
        res = 10 ** math.floor(math.log10(span / 400.0)) if span > 0 else 0.01
        self.off_scale.configure(from_=span, to=-span, resolution=res)
        self.off_pos.set(0.0)
        self.sc_pos.set(0.0)
        self.offset_var.set("0.00")
        self.scaler_var.set("1.00")
        self._show_info(vmin, vmax)

    def _current(self):
        off = float(self.off_pos.get())
        sc = 10.0 ** float(self.sc_pos.get())
        c = self.base_c + off
        w = self.base_w * sc
        return off, sc, c - 0.5 * w, c + 0.5 * w

    def _show_info(self, vmin, vmax):
        fi = self.panel.current_field_info()
        name = fi[0] if fi else ""
        self.info.set(f"{name}  min {vmin:.4g}   max {vmax:.4g}")

    def _slid(self, *_):
        off, sc, vmin, vmax = self._current()
        self.offset_var.set(f"{off:.2f}")
        self.scaler_var.set(f"{sc:.2f}")
        self._push(vmin, vmax)

    def _typed(self, *_):
        try:
            off = float(self.offset_var.get())
            sc = float(self.scaler_var.get())
        except ValueError:
            return
        if sc <= 0:
            return
        span = abs(self.base_w)
        if abs(off) > span:                       # widen the slider so the typed value fits
            self.off_scale.configure(from_=abs(off), to=-abs(off))
        self.off_pos.set(off)
        self.sc_pos.set(max(-1.0, min(1.0, math.log10(sc))))
        c = self.base_c + off
        w = self.base_w * sc
        self._push(c - 0.5 * w, c + 0.5 * w)

    def _push(self, vmin, vmax):
        self.panel.vmin_var.set(f"{vmin:.6g}")
        self.panel.vmax_var.set(f"{vmax:.6g}")
        self._show_info(vmin, vmax)
        if self._job is not None:                 # throttle redraws while dragging
            try:
                self.win.after_cancel(self._job)
            except Exception:
                pass
        self._job = self.win.after(30, self._refresh)

    def _refresh(self):
        self._job = None
        try:
            self.app._schedule_refresh()
        except Exception:
            pass

    def autorange(self):
        app, panel = self.app, self.panel
        fi = panel.current_field_info()
        vol = getattr(app, "volume", None)
        if fi is None or vol is None:
            return
        try:
            sw = vol.sweeps[app.sweep_index.get()]
            data = sw.fields[fi[0]]
        except Exception:
            return
        dmin, dmax = fi[2], fi[3]
        d = self.defaults.get(fi[0])
        if d is not None:
            dmin, dmax = d[1], d[2]
        symmetric = dmin < 0 < dmax and abs(dmin + dmax) < 1e-6 * max(1.0, abs(dmax))
        r = autorange(data, symmetric=symmetric)
        if r is None:
            self.info.set("no valid data in this sweep")
            return
        self._rebase(*r)
        self._push(*r)

    def reset(self):
        self.off_pos.set(0.0)
        self.sc_pos.set(0.0)
        self._slid()

    def close(self):
        PaletteRangeWindow._open.pop(id(self.panel), None)
        try:
            self.win.destroy()
        except Exception:
            pass
