# SPDX-License-Identifier: GPL-2.0-only
# GURT - Copyright (C) the GURT authors.
# This program is free software; you can redistribute it and/or modify it under
# the terms of the GNU General Public License version 2 as published by the
# Free Software Foundation. It is distributed WITHOUT ANY WARRANTY; see the
# file LICENSE for details.
"""GURT-view: CPU ("raster") drawing of PPI sweeps, after SoloII's design.

SoloII does not draw gates as shapes.  It keeps one image the size of the view, fills it on the CPU with a palette
index per pixel, and turns the indices into colors in a separate pass, so a new color map costs one pass over the image
and a pan or zoom costs a new fill.  This module does the same with two cached stages:

  1. cellmap   pixel -> sweep cell (ray * ngates + gate), or -1.  Depends only on the sweep geometry and the view, so
               it is rebuilt on pan / zoom / resize and not when the field, color map or limits change.  libgurt does it
               in C (gurt_ppi_cellmap); numpy does it where libgurt is missing.
  2. codes     one palette index per cell (1024 color bins plus missing / exceeded / emphasis), from the values and
               the style; the image is  palette[codes[cellmap]]  -- two gathers.

The cell rules are those of the GPU shader in polar_texture.py, so both draw the same picture.  Enabled with
GURT_RENDER=raster (the GPU texture shader stays the default).
"""
import time

import numpy as np

LUT_N = 1024
CODE_MISSING = LUT_N            # 1024
CODE_OVER = LUT_N + 1           # 1025
CODE_EMPH = LUT_N + 2           # 1026
CODE_NONE = LUT_N + 3           # 1027: no cell under the pixel (transparent)
MISSING = -1.0e30               # the value polar_texture.texture_values() stores for NaN / masked gates
TWO_PI = 2.0 * np.pi

STATS = {"backend": None, "cellmap_ms": None, "gather_ms": None, "codes_ms": None, "pixels": 0}


def _native():
    try:
        from edit.native import native
        gn = native()
        if gn is not None and gn.has_raster():
            return gn
    except Exception:
        pass
    return None


def cellmap_numpy(edges, x0, y0, px, w, h):
    """Same result as libgurt's gurt_ppi_cellmap, in numpy."""
    az = np.asarray(edges["az"], dtype="float64")
    rg = np.asarray(edges["rg"], dtype="float64")
    nr, ng = len(az) - 1, len(rg) - 1
    out = np.full((h, w), -1, dtype=np.int32)
    xs = x0 + (np.arange(w) + 0.5) * px
    ys = y0 - (np.arange(h) + 0.5) * px
    rsq = xs[None, :] ** 2 + ys[:, None] ** 2
    jj, ii = np.nonzero((rsq >= rg[0] ** 2) & (rsq < rg[-1] ** 2))
    if jj.size == 0:
        return out
    r = np.sqrt(rsq[jj, ii])
    a = np.arctan2(xs[ii], ys[jj])
    a = np.where(a < 0.0, a + TWO_PI, a)
    a0, a1 = az[0], az[-1]
    a = a + TWO_PI * np.ceil((a0 - a) / TWO_PI)
    a = np.where(a + TWO_PI < a1, a + TWO_PI, a)
    ok = (r >= rg[0]) & (r < rg[-1]) & (a >= a0) & (a < a1)
    ray = np.clip(np.searchsorted(az, a, side="right") - 1, 0, nr - 1)
    gate = np.clip(np.searchsorted(rg, r, side="right") - 1, 0, ng - 1)
    if edges["rev"]:
        ray = nr - 1 - ray
    cell = (ray * ng + gate).astype(np.int64)
    cell[~ok] = -1
    out[jj, ii] = cell.astype(np.int32)
    return out


def cellmap(edges, x0, y0, px, w, h):
    gn = _native()
    if gn is not None:
        try:
            return gn.ppi_cellmap(edges["az"], edges["rg"], edges["rev"], x0, y0, px, w, h), "C"
        except Exception:
            pass
    return cellmap_numpy(edges, x0, y0, px, w, h), "numpy"


def cell_codes(values, style):
    """uint16[nrays * ngates + 1] palette codes (the last entry is CODE_NONE, so a cellmap value of -1 lands on it)."""
    v = np.asarray(values, dtype="float32")
    vmin, vmax = np.float32(style["vmin"]), np.float32(style["vmax"])
    miss = v < np.float32(-1.0e29)
    t = np.clip((v - vmin) / (vmax - vmin), 0.0, 1.0).astype("float32")
    code = np.minimum(np.floor(t * np.float32(LUT_N)), LUT_N - 1).astype(np.uint16)
    if style.get("over") is not None:
        m = v > vmax
        if style.get("over_lo"):
            m |= v < vmin
        code[m] = CODE_OVER
    em = style.get("emph")
    if em is not None:
        code[(v >= np.float32(em["lo"])) & (v <= np.float32(em["hi"]))] = CODE_EMPH
    code[miss] = CODE_MISSING
    flat = np.empty(code.size + 1, dtype=np.uint16)
    flat[:-1] = code.ravel()
    flat[-1] = CODE_NONE
    return flat


def palette(style):
    """uint32[LUT_N + 4]: RGBA bytes of every code (little-endian view of uint8[.., 4])."""
    pal = np.zeros((LUT_N + 4, 4), dtype=np.uint8)

    def u8(c):
        return np.clip(np.rint(np.asarray(c, dtype="float64") * 255.0), 0, 255).astype(np.uint8)
    pal[:LUT_N] = u8(np.asarray(style["lut"], dtype="float64").reshape(-1, 4))
    pal[CODE_MISSING] = u8(style["missing"])
    if style.get("over") is not None:
        pal[CODE_OVER] = u8(style["over"])
    if style.get("emph") is not None:
        pal[CODE_EMPH] = u8(style["emph"]["rgba"])
    return np.ascontiguousarray(pal).view("<u4").ravel()


class RasterState:
    """One panel's raster drawing: sweep geometry, cell values and style in, an RGBA image of the view out."""

    def __init__(self):
        self.edges = None
        self.values = None
        self.style = None
        self._owned = False
        self._codes = None
        self._pal = None
        self._cm = None
        self._cm_key = None

    def set_edges(self, edges):
        if self.edges is None or edges["az"].tobytes() != self.edges["az"].tobytes() \
                or edges["rg"].tobytes() != self.edges["rg"].tobytes() or edges["rev"] != self.edges["rev"]:
            self._cm = self._cm_key = None
        self.edges = edges

    def set_values(self, values):
        self.values = values
        self._owned = False
        self._codes = None

    def set_style(self, style):
        self.style = style
        self._codes = None
        self._pal = None

    def patch(self, ray_idx, gate_idx, vals):
        """Brush edit: rewrite single cells (copies a shared array first) and their codes."""
        if self.values is None:
            return
        if not self._owned:
            self.values = self.values.copy()
            self._owned = True
        self.values[ray_idx, gate_idx] = vals
        self._codes = None

    def image(self, x0, y0, px, w, h):
        """uint8[h, w, 4] for the view whose left edge is x0 and top edge y0 (km), px km per pixel."""
        key = (round(x0, 9), round(y0, 9), round(px, 12), w, h)
        if self._cm is None or self._cm_key != key:
            t = time.perf_counter()
            self._cm, STATS["backend"] = cellmap(self.edges, x0, y0, px, w, h)
            STATS["cellmap_ms"] = 1000.0 * (time.perf_counter() - t)
            self._cm_key = key
        if self._codes is None:
            t = time.perf_counter()
            self._codes = cell_codes(self.values, self.style)
            STATS["codes_ms"] = 1000.0 * (time.perf_counter() - t)
        if self._pal is None:
            self._pal = palette(self.style)
        t = time.perf_counter()
        pix = self._codes[self._cm]                       # -1 picks the CODE_NONE entry
        rgba = self._pal[pix]
        STATS["gather_ms"] = 1000.0 * (time.perf_counter() - t)
        STATS["pixels"] = w * h
        return rgba.view(np.uint8).reshape(h, w, 4)
