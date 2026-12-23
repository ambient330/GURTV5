#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
# GURT - Copyright (C) the GURT authors.
# This program is free software; you can redistribute it and/or modify it under
# the terms of the GNU General Public License version 2 as published by the
# Free Software Foundation. It is distributed WITHOUT ANY WARRANTY; see the
# file LICENSE for details.
"""GURT-edit
edit/gatefilter.py — pyart-style GateFilter for GURT-view.

Lets you pick a "filter field" (e.g. DBZ), a condition (e.g. "Equal to"),
and a value (e.g. 0), then masks out gates that match in one or more
"target fields" — exactly like building a pyart.filters.GateFilter and
calling gatefilter.exclude_equal('reflectivity', 0) then applying the
resulting mask to whichever fields you choose.

Both the math (GateFilter class) and the Tk dialog live here so
gurt_gui.py only needs a menu entry and a one-line callback.
"""

import numpy as np

DLG_BG    = "#e6e6e6"
DLG_FG    = "black"
DLG_ENTRY = "#ffffff"
DLG_ABG   = "#cfcfcf"


# GateFilter — pyart-style condition mask builder

class GateFilter:
    """Builds a boolean "excluded" mask (nrays x ngates) for one sweep,
    based on conditions evaluated against a chosen field — mirrors the
    common pyart.filters.GateFilter calls (exclude_equal, exclude_below,
    exclude_above, exclude_outside, ...).
    """

    def __init__(self, sweep):
        self.sweep = sweep
        shape = None
        for arr in sweep.fields.values():
            shape = arr.shape
            break
        if shape is None:
            raise ValueError("Sweep has no fields to build a GateFilter from.")
        self._excluded = np.zeros(shape, dtype=bool)

    def _values(self, field: str) -> np.ndarray:
        if field not in self.sweep.fields:
            raise ValueError(f"Field '{field}' not found in this sweep.")
        return np.ma.filled(self.sweep.fields[field], np.nan).astype("float64")

    @property
    def gate_excluded(self) -> np.ndarray:
        return self._excluded

    def exclude_equal(self, field: str, value: float, atol: float = 1e-6):
        v = self._values(field)
        self._excluded |= np.isclose(v, value, atol=atol, equal_nan=False)

    def exclude_not_equal(self, field: str, value: float, atol: float = 1e-6):
        v = self._values(field)
        self._excluded |= ~np.isclose(v, value, atol=atol, equal_nan=False) & np.isfinite(v)

    def exclude_below(self, field: str, value: float, inclusive: bool = False):
        v = self._values(field)
        self._excluded |= (v <= value) if inclusive else (v < value)

    def exclude_above(self, field: str, value: float, inclusive: bool = False):
        v = self._values(field)
        self._excluded |= (v >= value) if inclusive else (v > value)

    def exclude_inside(self, field: str, v1: float, v2: float):
        lo, hi = (v1, v2) if v1 <= v2 else (v2, v1)
        v = self._values(field)
        self._excluded |= (v >= lo) & (v <= hi)

    def exclude_outside(self, field: str, v1: float, v2: float):
        lo, hi = (v1, v2) if v1 <= v2 else (v2, v1)
        v = self._values(field)
        self._excluded |= (v < lo) | (v > hi)

    def exclude_invalid(self, field: str):
        """Exclude NaN / masked gates."""
        v = self._values(field)
        self._excluded |= ~np.isfinite(v)

    def apply(self, target_field: str) -> int:
        """Mask out (NaN-fill) every excluded gate in sweep.fields[target_field].

        Returns the number of gates newly masked."""
        if target_field not in self.sweep.fields:
            return 0
        data = self.sweep.fields[target_field]
        vals = np.ma.filled(data, np.nan).astype("float32", copy=True)
        n = int(np.count_nonzero(self._excluded & np.isfinite(vals)))
        vals[self._excluded] = np.nan
        self.sweep.fields[target_field] = np.ma.masked_invalid(vals)
        return n


# Condition labels shown in the dialog -> whether they need 1 or 2 values
CONDITIONS = {
    "Equal to (==)":            1,
    "Not equal to (!=)":        1,
    "Less than (<)":            1,
    "Less than or equal (<=)":  1,
    "Greater than (>)":         1,
    "Greater than or equal (>=)": 1,
    "Between (inclusive)":      2,
    "Outside range":            2,
    "Is NaN / missing":         0,
}


def build_filter(sweep, filter_field: str, condition: str,
                  value: float = 0.0, value2: float = 0.0) -> GateFilter:
    """Construct a GateFilter for *sweep* applying *condition* against
    *filter_field*. Raises ValueError on bad input."""
    gf = GateFilter(sweep)
    if condition == "Equal to (==)":
        gf.exclude_equal(filter_field, value)
    elif condition == "Not equal to (!=)":
        gf.exclude_not_equal(filter_field, value)
    elif condition == "Less than (<)":
        gf.exclude_below(filter_field, value, inclusive=False)
    elif condition == "Less than or equal (<=)":
        gf.exclude_below(filter_field, value, inclusive=True)
    elif condition == "Greater than (>)":
        gf.exclude_above(filter_field, value, inclusive=False)
    elif condition == "Greater than or equal (>=)":
        gf.exclude_above(filter_field, value, inclusive=True)
    elif condition == "Between (inclusive)":
        gf.exclude_inside(filter_field, value, value2)
    elif condition == "Outside range":
        gf.exclude_outside(filter_field, value, value2)
    elif condition == "Is NaN / missing":
        gf.exclude_invalid(filter_field)
    else:
        raise ValueError(f"Unknown condition: {condition}")
    return gf


def apply_gate_filter(sweep, filter_field: str, condition: str,
                      target_fields, value: float = 0.0, value2: float = 0.0) -> int:
    """Build the filter for *sweep* and apply it to every field in
    *target_fields*. Returns total number of gates masked (summed across
    target fields)."""
    gf = build_filter(sweep, filter_field, condition, value, value2)
    total = 0
    for tf in target_fields:
        total += gf.apply(tf)
    return total


# Compound conditions (AND/OR across possibly-different fields) — used by
# the GateFilter Brush (edit/brushes.py), which can combine several
# conditions like "DBZ < 20 or VEL == NaN" instead of just one.

def _condition_matches(sweep, field: str, condition: str,
                       value: float = 0.0, value2: float = 0.0) -> np.ndarray:
    """Boolean mask (same shape as the field) of gates satisfying
    *condition* against *field*'s values. This is the positive form of
    each test in CONDITIONS — unlike GateFilter.exclude_*, which always
    OR's everything it's given into one running mask, this returns a
    single condition's match mask so the caller can combine several of
    them with AND just as easily as OR."""
    if field not in sweep.fields:
        raise ValueError(f"Field '{field}' not found in this sweep.")
    v = np.ma.filled(sweep.fields[field], np.nan).astype("float64")

    if condition == "Equal to (==)":
        return np.isclose(v, value, atol=1e-6, equal_nan=False)
    elif condition == "Not equal to (!=)":
        return ~np.isclose(v, value, atol=1e-6, equal_nan=False) & np.isfinite(v)
    elif condition == "Less than (<)":
        return v < value
    elif condition == "Less than or equal (<=)":
        return v <= value
    elif condition == "Greater than (>)":
        return v > value
    elif condition == "Greater than or equal (>=)":
        return v >= value
    elif condition == "Between (inclusive)":
        lo, hi = (value, value2) if value <= value2 else (value2, value)
        return (v >= lo) & (v <= hi)
    elif condition == "Outside range":
        lo, hi = (value, value2) if value <= value2 else (value2, value)
        return (v < lo) | (v > hi)
    elif condition == "Is NaN / missing":
        return ~np.isfinite(v)
    else:
        raise ValueError(f"Unknown condition: {condition}")


def evaluate_conditions(sweep, conditions, combine: str = "or") -> np.ndarray:
    """Combine several per-field conditions into a single boolean
    "matches" mask.

    *conditions* is a list of dicts, each with keys "field", "condition",
    "value", "value2" ("value2" only matters for Between/Outside). The
    same *combine* ("and" or "or") applies across every condition in the
    list — e.g. [DBZ < 20, VEL is NaN] with combine="or" reproduces
    "DBZ < 20 or VEL == NaN"; the same two conditions with combine="and"
    reproduce a "DBZ < 20 and VEL > 90"-style compound expression (swap
    in a Greater-than condition on VEL for that one).

    Raises ValueError (propagated from _condition_matches) if a
    condition names a field this sweep doesn't have, or an unknown
    condition label. Raises ValueError if *conditions* is empty."""
    if not conditions:
        raise ValueError("Add at least one condition.")

    masks = [
        _condition_matches(sweep, c["field"], c["condition"],
                          c.get("value", 0.0), c.get("value2", 0.0))
        for c in conditions
    ]
    result = masks[0].copy()
    for m in masks[1:]:
        if combine == "and":
            result &= m
        else:
            result |= m
    return result


# GateFilterDialog — Tk UI (Edit ▸ Quality control ▸ GateFilter…)

class GateFilterDialog:
    """Pick a product to filter on, a condition, and which product(s) to
    mask the matching gates out of — then Apply.

    GURT is a Tk application; this dialog used to be written for Qt and failed
    with "object.__init__() takes exactly one argument" whenever PyQt5 was not
    installed. Calls back into the app via `app._do_gatefilter(filter_field,
    condition, target_fields, value, value2, scope)` so undo/refresh stay in
    gurt_gui.
    """

    def __init__(self, app):
        import tkinter as tk
        from tkinter import ttk, messagebox
        self.app = app
        self._tk, self._ttk, self._mb = tk, ttk, messagebox
        if getattr(app, "volume", None) is None:
            messagebox.showwarning("GateFilter", "No radar data loaded.", parent=app)
            return
        self.fields = list(app.volume.field_names)
        if not self.fields:
            messagebox.showwarning("GateFilter", "No fields available.", parent=app)
            return
        self._build()

    def _build(self):
        tk, ttk = self._tk, self._ttk
        win = self.win = tk.Toplevel(self.app)
        win.title("GateFilter")
        win.configure(bg=DLG_BG)
        win.resizable(False, False)
        win.transient(self.app)

        def label(text, r, c=0, **kw):
            tk.Label(win, text=text, bg=DLG_BG, fg=DLG_FG, **kw).grid(
                row=r, column=c, sticky="w", padx=8, pady=3)

        active = getattr(self.app, "_active_panel", None)
        try:
            cur = active.field_combo.get() if active is not None else None
        except Exception:
            cur = None
        default_field = cur if cur in self.fields else self.fields[0]

        label("Filter on product:", 0)
        self.filter_field = tk.StringVar(value=default_field)
        ttk.Combobox(win, textvariable=self.filter_field, values=self.fields,
                     state="readonly", width=14).grid(row=0, column=1, sticky="w", padx=8)

        label("Condition:", 1)
        self.condition = tk.StringVar(value="Equal to (==)")
        cb = ttk.Combobox(win, textvariable=self.condition, values=list(CONDITIONS.keys()),
                          state="readonly", width=24)
        cb.grid(row=1, column=1, sticky="w", padx=8)
        cb.bind("<<ComboboxSelected>>", self._refresh_value_state)

        label("Value:", 2)
        self.value = tk.StringVar(value="0.0")
        self.value_entry = tk.Entry(win, textvariable=self.value, width=10, bg=DLG_ENTRY)
        self.value_entry.grid(row=2, column=1, sticky="w", padx=8)

        label("Value 2 (between / outside):", 3)
        self.value2 = tk.StringVar(value="0.0")
        self.value2_entry = tk.Entry(win, textvariable=self.value2, width=10, bg=DLG_ENTRY)
        self.value2_entry.grid(row=3, column=1, sticky="w", padx=8)

        label("Mask out matching gates in:", 4)
        self.target_list = tk.Listbox(win, selectmode="multiple", exportselection=False,
                                      height=min(8, len(self.fields)), width=24, bg=DLG_ENTRY)
        for f in self.fields:
            self.target_list.insert("end", f)
        self.target_list.grid(row=5, column=0, columnspan=2, sticky="we", padx=8)
        # No default selection: which product(s) get masked is exactly what is
        # selected here, never implied by the "Filter on product" choice.

        tk.Label(win, text=("e.g. filter on DBZ, condition 'Equal to', value 0\n"
                            "-> masks gates where DBZ == 0, only in the product(s) selected above.\n"
                            "The filter-on product is never masked unless you select it too."),
                 bg=DLG_BG, fg="#6a6a9a", font=("TkDefaultFont", 8), justify="left").grid(
            row=6, column=0, columnspan=2, sticky="w", padx=8, pady=(4, 2))

        sf = tk.LabelFrame(win, text="Scope", bg=DLG_BG, fg=DLG_FG)
        sf.grid(row=7, column=0, columnspan=2, sticky="we", padx=8, pady=4)
        self.scope = tk.StringVar(value="sweep")
        for txt, val in (("Current sweep only", "sweep"), ("All sweeps in this volume", "volume")):
            tk.Radiobutton(sf, text=txt, variable=self.scope, value=val, bg=DLG_BG, fg=DLG_FG,
                           activebackground=DLG_BG).pack(anchor="w")

        bf = tk.Frame(win, bg=DLG_BG)
        bf.grid(row=8, column=0, columnspan=2, pady=(4, 8))
        tk.Button(bf, text="Apply", width=9, command=self._on_apply).pack(side="left", padx=6)
        tk.Button(bf, text="Close", width=9, command=win.destroy).pack(side="left", padx=6)
        win.bind("<Escape>", lambda e: win.destroy())
        self._refresh_value_state()
        win.grab_set()

    def _refresh_value_state(self, *_):
        n = CONDITIONS.get(self.condition.get(), 1)
        self.value_entry.configure(state="normal" if n >= 1 else "disabled")
        self.value2_entry.configure(state="normal" if n >= 2 else "disabled")

    def _on_apply(self):
        mb = self._mb
        filter_field = self.filter_field.get().strip()
        condition = self.condition.get()
        if not filter_field:
            mb.showwarning("GateFilter", "Choose a product to filter on.", parent=self.win)
            return
        n_vals = CONDITIONS.get(condition, 1)
        try:
            value = float(self.value.get()) if n_vals >= 1 else 0.0
            value2 = float(self.value2.get()) if n_vals >= 2 else 0.0
        except ValueError:
            mb.showwarning("GateFilter", "Value(s) must be numeric.", parent=self.win)
            return
        target_fields = [self.target_list.get(i) for i in self.target_list.curselection()]
        if not target_fields:
            mb.showwarning("GateFilter", "Choose at least one product to mask out gates in.",
                           parent=self.win)
            return
        scope = self.scope.get()
        if scope == "volume" and not mb.askyesno(
                "GateFilter", "Apply to all sweeps in this volume?\nThis cannot be undone with Ctrl+Z.",
                parent=self.win):
            return
        self.win.grab_release()
        self.win.destroy()
        self.app._do_gatefilter(filter_field, condition, target_fields, value, value2, scope)
