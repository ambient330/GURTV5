# SPDX-License-Identifier: GPL-2.0-only
# GURT - Copyright (C) the GURT authors.
# This program is free software; you can redistribute it and/or modify it under
# the terms of the GNU General Public License version 2 as published by the
# Free Software Foundation. It is distributed WITHOUT ANY WARRANTY; see the
# file LICENSE for details.
"""GURT-edit: Cookbooks and suggested fixes.

A **Cookbook** is the ordered list of steps from an editing session: the recipe steps the tools record, plus
hand-drawn boundary edits (recorded as ``region_edit`` steps) and any fixes accepted from *Suggest fixes*.  The
Cookbook window lists them, lets you switch a step off, move it, remove it, undo / redo, save the Cookbook as a
recipe file, load one, and *cook* the active steps on the open volume.  A saved Cookbook is an ordinary GURT recipe,
so ``gurt_cli.py run`` replays it over a folder.

**Suggest fixes** looks for spots where GURT's unfolder or despeckle filter would change the sweep, groups them
into small regions, and lists them with a confidence score.  Tick the ones you agree with and accept: each one is
applied like any edit (undoable) and recorded in the Cookbook.  Nothing is changed until you accept.
"""
import os
import tkinter as tk
from tkinter import filedialog, messagebox

import numpy as np


def active_steps(steps):
    """The steps that are switched on (a step with ``_off`` set is skipped), without the marker."""
    return [{k: v for k, v in s.items() if k != "_off"} for s in steps if not s.get("_off")]


def step_label(s):
    import gurt_recipe as gr
    clean = {k: v for k, v in s.items() if k != "_off"}
    try:
        return gr.describe_step(gr.validate_recipe(gr.new_recipe([clean]))["steps"][0])
    except Exception:
        return f"{clean.get('op', '?')} {clean.get('field', '')}"


class Cookbook:
    def __init__(self, app):
        self.app = app
        self.win = None

    @property
    def is_open(self):
        return self.win is not None and bool(self.win.winfo_exists())

    def open(self):
        if self.is_open:
            self.win.lift()
            self.refresh()
            return
        w = self.win = tk.Toplevel(self.app)
        w.geometry("760x460")
        tk.Label(w, anchor="w", justify="left", wraplength=730,
                 text="Steps from this session, in order. Double-click a step to switch it off or on. Hand-drawn "
                      "boundary edits (delete, unfold) are recorded here by position, so they replay on other sweeps "
                      "from the same radar.").pack(fill="x", padx=8, pady=(6, 2))
        body = tk.Frame(w)
        body.pack(fill="both", expand=True, padx=8, pady=4)
        sb = tk.Scrollbar(body)
        sb.pack(side="right", fill="y")
        self._lb = tk.Listbox(body, font=("Courier", 9), activestyle="none", selectmode="browse", yscrollcommand=sb.set)
        self._lb.pack(side="left", fill="both", expand=True)
        sb.config(command=self._lb.yview)
        self._lb.bind("<Double-Button-1>", lambda _e: self._toggle())
        row1 = tk.Frame(w)
        row1.pack(fill="x", padx=8)
        for text, cmd in (("Switch on/off", self._toggle), ("Move up", lambda: self._move(-1)),
                          ("Move down", lambda: self._move(1)), ("Remove", self._remove),
                          ("Undo", self.app._undo_brush), ("Redo", self.app._redo_brush)):
            tk.Button(row1, text=text, command=cmd).pack(side="left", padx=2, pady=2)
        row2 = tk.Frame(w)
        row2.pack(fill="x", padx=8, pady=(0, 6))
        for text, cmd in (("Suggest fixes…", self.app._suggest_fixes), ("Cook on this volume", self._cook),
                          ("Save Cookbook…", self.app._recipe_save), ("Load Cookbook…", self._load),
                          ("Clear", self._clear)):
            tk.Button(row2, text=text, command=cmd).pack(side="left", padx=2, pady=2)
        self._status = tk.Label(w, anchor="w", fg="#444")
        self._status.pack(fill="x", padx=8, pady=(0, 6))
        self.refresh()

    def refresh(self):
        if not self.is_open:
            return
        steps = self.app._recipe_steps
        sel = self._lb.curselection()
        self._lb.delete(0, "end")
        for i, s in enumerate(steps, 1):
            self._lb.insert("end", f"{'[ ]' if s.get('_off') else '[x]'} {i:>2}. {step_label(s)}")
        if sel and sel[0] < len(steps):
            self._lb.selection_set(sel[0])
        nloc = sum(1 for e in getattr(self.app, "_edit_log", []) if e.get("kind") in ("brush", "boundary", "boundary_all_sweeps"))
        n_on = sum(1 for s in steps if not s.get("_off"))
        self.win.title(f"GURT-edit — Cookbook ({n_on} of {len(steps)} steps on)")
        self._status.config(text=f"{len(steps)} step(s). {nloc} brush / boundary edit(s) this session; "
                                 "brush strokes and deglitch / gap-fill boundary edits are in the edit log only.")

    def _idx(self):
        s = self._lb.curselection()
        return s[0] if s else None

    def _toggle(self):
        i = self._idx()
        if i is None:
            return
        st = self.app._recipe_steps[i]
        if st.get("_off"):
            st.pop("_off")
        else:
            st["_off"] = True
        self.refresh()

    def _move(self, d):
        i = self._idx()
        steps = self.app._recipe_steps
        if i is None or not (0 <= i + d < len(steps)):
            return
        steps[i], steps[i + d] = steps[i + d], steps[i]
        self.refresh()
        self._lb.selection_set(i + d)

    def _remove(self):
        i = self._idx()
        if i is not None:
            self.app._recipe_steps.pop(i)
            self.refresh()

    def _clear(self):
        if self.app._recipe_steps and messagebox.askyesno("Cookbook", "Remove every step from the Cookbook?", parent=self.win):
            self.app._recipe_steps.clear()
            self.refresh()

    def _load(self):
        import gurt_recipe as gr
        path = filedialog.askopenfilename(parent=self.win, title="Load Cookbook (a GURT recipe)",
                                          filetypes=[("GURT recipe", "*.json"), ("All files", "*.*")])
        if not path:
            return
        try:
            rec = gr.validate_recipe(gr.load_recipe(path))
        except Exception as e:
            messagebox.showerror("Load Cookbook", str(e), parent=self.win)
            return
        replace = bool(self.app._recipe_steps) and messagebox.askyesno(
            "Load Cookbook", "Replace the current steps? (No adds the loaded steps to the end.)", parent=self.win)
        if replace:
            self.app._recipe_steps.clear()
        self.app._recipe_steps.extend(rec["steps"])
        self.refresh()

    def _cook(self):
        import gurt_recipe as gr
        app = self.app
        if app.volume is None:
            messagebox.showwarning("Cookbook", "No radar data loaded.", parent=self.win)
            return
        steps = active_steps(app._recipe_steps)
        if not steps:
            messagebox.showinfo("Cookbook", "No steps are switched on.", parent=self.win)
            return
        if not messagebox.askyesno("Cook on this volume",
                                   f"Run the {len(steps)} active step(s) on the open volume?\n\nSteps already applied in this "
                                   "session will be applied again. You can undo the result.", parent=self.win):
            return
        try:
            rec = gr.validate_recipe(gr.new_recipe(steps))
        except Exception as e:
            messagebox.showerror("Cookbook", str(e), parent=self.win)
            return
        fields = {s["field"] for s in rec["steps"] if s.get("field")}
        snaps = []
        for si, sw in enumerate(app.volume.sweeps):
            have = {f: sw.fields[f].copy() for f in fields if f in sw.fields}
            if have:
                snaps.append({"sweep_index": si, "fields": have})
        try:
            stats = gr.run_steps(app.volume, rec["steps"])
        except Exception as e:
            messagebox.showerror("Cookbook", f"A step failed, so the volume was left as the steps changed it so far:\n\n{e}",
                                 parent=self.win)
            stats = []
        app._push_undo_batch(snaps)
        for si in range(len(app.volume.sweeps)):
            try:
                app._invalidate_render_cache(sweep_index=si)
            except Exception:
                pass
        app._schedule_refresh()
        gates = sum(s.get("gates", 0) for s in stats)
        app.cursor_var.set(f"Cookbook: {len(stats)} step(s) cooked, {gates} gate(s) changed")


class SuggestDialog:
    """Lists suggested fixes for the current sweep and field; the user ticks and accepts."""
    def __init__(self, app):
        self.app = app
        self.win = None
        self.items = []
        self.on = []
        self.method = "regions"          # "regions" (neighbor regions) or "alongray" (Bargen-Brown)

    def open(self):
        app = self.app
        if app.volume is None:
            messagebox.showwarning("Suggest fixes", "No radar data loaded.")
            return
        panel = app._active_panel or (app.panels[0] if app.panels else None)
        fi = panel.current_field_info() if panel is not None else None
        si = app.sweep_index.get()
        if fi is None or not (0 <= si < len(app.volume.sweeps)):
            messagebox.showwarning("Suggest fixes", "Show a field first.")
            return
        sw = app.volume.sweeps[si]
        if getattr(sw, "scan_type", "ppi") == "rhi":
            messagebox.showinfo("Suggest fixes", "Suggested fixes work on PPI sweeps.")
            return
        self.field, self.si, self.sw = fi[0], si, sw
        from edit import suggest
        from dreader_xsect import is_velocity_field
        nyq = self._nyquist()
        vel = is_velocity_field(self.field) and bool(nyq)
        kinds = (("regions" if self.method == "regions" else "unfold", "despeckle") if vel else ("despeckle",))
        try:
            self.items = suggest.suggest_fixes(sw, self.field, nyq, kinds=kinds)
        except Exception as e:
            messagebox.showerror("Suggest fixes", str(e))
            return
        if not self.items:
            app.cursor_var.set(f"Suggest fixes: nothing to suggest for {self.field} in sweep {si + 1}")
            messagebox.showinfo("Suggest fixes", f"Nothing to suggest for {self.field} in sweep {si + 1}.")
            return
        self.on = [it["confidence"] >= 0.5 for it in self.items]
        self._build()

    def _nyquist(self):
        import gurt_recipe as gr
        try:
            return float(gr._sweep_nyquist(self.app.volume, self.sw, None))
        except Exception:
            pass
        try:
            v = float(self.app._brush_nyquist.get())
            return v if v > 0 else None
        except Exception:
            return None

    def _build(self):
        if self.win is not None and self.win.winfo_exists():
            self.win.destroy()
        w = self.win = tk.Toplevel(self.app)
        w.title(f"GURT-edit — Suggested fixes: {self.field}, sweep {self.si + 1}")
        w.geometry("780x440")
        tk.Label(w, anchor="w", justify="left", wraplength=750,
                 text="Each line is a small region where GURT's own filter would change the data. Confidence is how "
                      "much closer to its surroundings the change moves the gates (unfold) or how isolated they were "
                      "(speckle). Double-click to tick or untick, select a line and press Show to see it. Nothing "
                      "changes until you accept.").pack(fill="x", padx=8, pady=(6, 2))
        body = tk.Frame(w)
        body.pack(fill="both", expand=True, padx=8, pady=4)
        sb = tk.Scrollbar(body)
        sb.pack(side="right", fill="y")
        self._lb = tk.Listbox(body, font=("Courier", 9), activestyle="none", selectmode="browse", yscrollcommand=sb.set)
        self._lb.pack(side="left", fill="both", expand=True)
        sb.config(command=self._lb.yview)
        self._lb.bind("<Double-Button-1>", lambda _e: self._toggle())
        self._lb.bind("<<ListboxSelect>>", lambda _e: self._show())
        mrow = tk.Frame(w)
        mrow.pack(fill="x", padx=8)
        tk.Label(mrow, text="Unfold method:").pack(side="left")
        self._mvar = tk.StringVar(value=self.method)
        for text, val in (("Neighbor regions (2-D)", "regions"), ("Along the ray (Bargen-Brown)", "alongray")):
            tk.Radiobutton(mrow, text=text, value=val, variable=self._mvar, command=self._rescan).pack(side="left", padx=4)
        bar = tk.Frame(w)
        bar.pack(fill="x", padx=8, pady=(0, 6))
        for text, cmd in (("Show", self._show), ("Tick all", lambda: self._set_all(True)),
                          ("Untick all", lambda: self._set_all(False)), ("Accept ticked", self._accept),
                          ("Close", w.destroy)):
            tk.Button(bar, text=text, command=cmd).pack(side="left", padx=2)
        self._fill()

    def _rescan(self):
        self.method = self._mvar.get()
        win = self.win
        self.open()
        if win is not None and win.winfo_exists() and win is not self.win:
            win.destroy()

    def _fill(self):
        sel = self._lb.curselection()
        self._lb.delete(0, "end")
        for it, on in zip(self.items, self.on):
            x, y = it["center_km"]
            self._lb.insert("end", f"[{'x' if on else ' '}] {it['gates']:>4} gates  conf {it['confidence']:.2f}  "
                                   f"{it['label']:<22} at {x:+.1f} E {y:+.1f} N  r {it['radius_km']:.1f} km")
        if sel and sel[0] < len(self.items):
            self._lb.selection_set(sel[0])

    def _toggle(self):
        s = self._lb.curselection()
        if s:
            self.on[s[0]] = not self.on[s[0]]
            self._fill()

    def _set_all(self, v):
        self.on = [v] * len(self.items)
        self._fill()

    def _show(self):
        s = self._lb.curselection()
        if not s:
            return
        it = self.items[s[0]]
        x, y = it["center_km"]
        r = it["radius_km"]
        half = max(3.0 * r, 1.5)
        try:
            from vispy.geometry import Rect
            from vispy.visuals.transforms import STTransform
            for p in self.app.panels:
                p.ppi._view.camera.rect = Rect(x - half, y - half, 2 * half, 2 * half)
                p.ppi._brush_circle.transform = STTransform(scale=(r, r, 1), translate=(x, y, 0))
                p.ppi._brush_circle.visible = True
                p.ppi._vcanvas.update()
        except Exception:
            pass

    def _accept(self):
        import gurt_recipe as gr
        app = self.app
        chosen = [it for it, on in zip(self.items, self.on) if on]
        if not chosen:
            messagebox.showinfo("Suggest fixes", "Nothing is ticked.", parent=self.win)
            return
        if app.volume is None or self.si >= len(app.volume.sweeps) or app.volume.sweeps[self.si] is not self.sw:
            messagebox.showwarning("Suggest fixes", "The volume changed since these were found; run Suggest fixes again.",
                                   parent=self.win)
            return
        sw = self.sw
        app._push_undo_batch([{"sweep_index": self.si, "fields": {self.field: sw.fields[self.field].copy()}}])
        total = 0
        done = []
        for it in chosen:
            step = dict(it["step"])
            step["sweeps"] = str(self.si + 1)
            try:
                rec = gr.validate_recipe(gr.new_recipe([step]))
                st = gr.run_steps(app.volume, rec["steps"])
            except Exception as e:
                messagebox.showerror("Suggest fixes", str(e), parent=self.win)
                break
            total += st[0].get("gates", 0)
            done.append(it)
            app._recipe_add(step)
            app._log_edit("suggested_fix", self.field, mode=step["mode"], gates=st[0].get("gates", 0),
                          region=step["region"])
        try:
            app._invalidate_render_cache(sweep_index=self.si, field_name=self.field)
        except Exception:
            pass
        app._schedule_refresh()
        app.cursor_var.set(f"Suggest fixes: accepted {len(done)}, {total} gate(s) changed (Ctrl+Z undoes them all)")
        keep = [(it, on) for it, on in zip(self.items, self.on) if it not in done]
        self.items = [k[0] for k in keep]
        self.on = [k[1] for k in keep]
        if getattr(app, "_cookbook", None) is not None:
            app._cookbook.refresh()
        if self.items:
            self._fill()
        else:
            self.win.destroy()
