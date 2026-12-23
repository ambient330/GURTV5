# SPDX-License-Identifier: GPL-2.0-only
# GURT - Copyright (C) the GURT authors.
# This program is free software; you can redistribute it and/or modify it under
# the terms of the GNU General Public License version 2 as published by the
# Free Software Foundation. It is distributed WITHOUT ANY WARRANTY; see the
# file LICENSE for details.
"""GURT-edit: A compass-style dial for entering an azimuth correction in degrees (0 at the top, increasing clockwise).

Drag the handle round the circle, click anywhere on it, use the mouse wheel (1 degree; Shift = 0.1) or the
arrow keys (same steps). The dial value is 0 .. 360 (360 and 0 are the same direction); `signed()` gives the
same correction as -180 .. +180. The geometry helpers are plain functions so they can be tested without a display.
"""
import math


def wrap360(deg):
    """Degrees wrapped to [0, 360)."""
    return float(deg) % 360.0


def signed(deg):
    """Degrees wrapped to (-180, 180]."""
    d = wrap360(deg)
    return d - 360.0 if d > 180.0 else d


def angle_from_xy(dx, dy):
    """Compass angle in degrees (0 = up, clockwise) of the screen offset (dx right, dy down) from the center."""
    return math.degrees(math.atan2(dx, -dy)) % 360.0


def xy_from_angle(deg, r):
    """Screen offset (dx, dy) of a point at compass angle `deg` and distance r from the center."""
    a = math.radians(deg)
    return r * math.sin(a), -r * math.cos(a)


def snap(deg, step):
    """Round to the nearest multiple of `step` (step <= 0: no rounding), wrapped to [0, 360)."""
    if step and step > 0:
        deg = round(deg / step) * step
    return wrap360(deg)


def make_dial(parent, size=220, value=0.0, command=None, bg="#e6e6e6", fg="black", accent="#c03030", **kw):
    """Create an AzimuthDial (imports tkinter lazily so the helpers above work on a machine without Tk)."""
    return AzimuthDial(parent, size=size, value=value, command=command, bg=bg, fg=fg, accent=accent, **kw)


try:
    import tkinter as tk
except ImportError:          # no Tk on this machine: the helpers above still work
    tk = None


class AzimuthDial(tk.Canvas if tk else object):
    def __init__(self, parent, size=220, value=0.0, command=None, bg="#e6e6e6", fg="black", accent="#c03030", step=1.0):
        super().__init__(parent, width=size, height=size, bg=bg, highlightthickness=0, takefocus=1)
        self._size, self._fg, self._accent, self._bg = size, fg, accent, bg
        self._step = float(step)
        self._value = snap(value, 0.0)
        self._command = command
        self._cx = self._cy = size / 2.0
        self._r = size / 2.0 - 26
        self._drag = False
        self._draw_static()
        self._hand = self.create_line(0, 0, 0, 0, width=3, fill=accent, capstyle="round")
        self._knob = self.create_oval(0, 0, 0, 0, fill=accent, outline=fg, width=1)
        self._txt = self.create_text(self._cx, self._cy, text="", fill=fg, font=("TkDefaultFont", 13, "bold"))
        self._place()
        self.bind("<Button-1>", self._press)
        self.bind("<B1-Motion>", self._move)
        self.bind("<ButtonRelease-1>", self._release)
        self.bind("<MouseWheel>", self._wheel)                              # Windows / macOS
        self.bind("<Button-4>", lambda e: self._nudge(+1, e.state))         # X11 up
        self.bind("<Button-5>", lambda e: self._nudge(-1, e.state))         # X11 down
        for k, s in (("Right", 1), ("Up", 1), ("Left", -1), ("Down", -1)):
            self.bind(f"<{k}>", lambda e, s=s: self._nudge(s, e.state))

    def _draw_static(self):
        cx, cy, r, fg = self._cx, self._cy, self._r, self._fg
        self.create_oval(cx - r, cy - r, cx + r, cy + r, outline=fg, width=3)
        for d in range(0, 360, 10):
            major = d % 30 == 0
            x0, y0 = xy_from_angle(d, r)
            x1, y1 = xy_from_angle(d, r - (11 if major else 5))
            self.create_line(cx + x0, cy + y0, cx + x1, cy + y1, fill=fg, width=2 if major else 1)
            if major:
                tx, ty = xy_from_angle(d, r + 14)
                self.create_text(cx + tx, cy + ty, text=str(d if d else 360), fill=fg, font=("TkDefaultFont", 8))

    def _place(self):
        cx, cy, r = self._cx, self._cy, self._r
        hx, hy = xy_from_angle(self._value, r - 2)
        self.coords(self._hand, cx, cy, cx + hx, cy + hy)
        self.coords(self._knob, cx + hx - 7, cy + hy - 7, cx + hx + 7, cy + hy + 7)
        self.itemconfigure(self._txt, text=f"{self._value:g}°" if self._value else "0°")
        self.coords(self._txt, cx, cy + r * 0.45)

    def get(self):
        return self._value

    def signed(self):
        return signed(self._value)

    def set(self, deg, notify=False):
        self._value = wrap360(deg)
        self._place()
        if notify and self._command:
            self._command(self._value)

    def _from_event(self, e):
        d = angle_from_xy(e.x - self._cx, e.y - self._cy)
        fine = bool(e.state & 0x1)                                          # Shift: 0.1 degree
        self.set(snap(d, 0.1 if fine else self._step), notify=True)

    def _press(self, e):
        self.focus_set()
        self._drag = True
        self._from_event(e)

    def _move(self, e):
        if self._drag:
            self._from_event(e)

    def _release(self, e):
        self._drag = False

    def _nudge(self, sign, state):
        self.set(self._value + sign * (0.1 if state & 0x1 else self._step), notify=True)

    def _wheel(self, e):
        self._nudge(1 if e.delta > 0 else -1, e.state)
