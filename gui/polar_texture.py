# SPDX-License-Identifier: GPL-2.0-only
# GURT - Copyright (C) the GURT authors.
# This program is free software; you can redistribute it and/or modify it under
# the terms of the GNU General Public License version 2 as published by the
# Free Software Foundation. It is distributed WITHOUT ANY WARRANTY; see the
# file LICENSE for details.
"""GURT-view: Draw a PPI sweep from a texture instead of two triangles per gate.

The sweep's values go up once as a float texture (one row per ray, one column per gate).  Changing the color map, the
limits or the field then costs one palette upload, and a brush edit rewrites a few texels.

Two ways of drawing it (GURT_TEX_MODE):
  beam   (default)  one thin triangle per ray, from the radar out past the last gate, with its edges on the ray's two
                    azimuth edges.  The ray is known from the triangle, so the fragment shader only finds the gate from
                    the range and reads that texel.  Rays that are wider than 30 degrees are split into several triangles.
  pixel             one quad over the whole sweep; the shader turns every pixel back into (azimuth, range) and finds the
                    ray and the gate by lookup table or binary search over the cell edges.
Both use the same cell edges and draw the same picture.

polar_edges() returns None for sweeps the shader cannot draw (azimuths that are not monotonic, ranges that are not
increasing, or a texture bigger than MAX_TEX); the caller keeps using the mesh for those.
"""
import os

import numpy as np

from vispy.gloo import Texture2D, VertexBuffer
from vispy.visuals import Visual
from vispy.scene.visuals import create_visual_node

MAX_TEX = 8192
LUT_K = 4                          # a lookup-table start cell is corrected by at most this many forward steps
LUT_BINS_MAX = 8192
USE_LUT = os.environ.get("GURT_TEX_LUT", "1") != "0"      # GURT_TEX_LUT=0: always binary-search the edges
GL_INFO = {}                       # filled on the first draw: renderer / version / vendor strings
FAIL = {"reason": None}            # why the texture path was turned off, if it was
MISSING = np.float32(-1.0e30)      # stored in the data texture for NaN / masked / infinite gates
LUT_N = 1024                       # palette bins over vmin..vmax
MODE = "pixel" if os.environ.get("GURT_TEX_MODE", "beam").strip().lower() == "pixel" else "beam"
BEAM_CAP = np.pi / 6.0             # a triangle spans at most this much azimuth (30 degrees)

_VERT = """
varying vec2 v_km;
void main() {
    v_km = $a_pos;
    gl_Position = $transform(vec4($a_pos, 0.0, 1.0));
}
"""

# GLSL 1.20 / ES 1.00 compatible: constant loop bounds, no texelFetch, no integer textures.
_FRAG = """
varying vec2 v_km;
uniform sampler2D u_data;
uniform sampler2D u_az;
uniform sampler2D u_rg;
uniform sampler2D u_lut;
uniform sampler2D u_azl;
uniform sampler2D u_rgl;
uniform float u_azl_n;
uniform float u_rgl_n;
uniform float u_nr;
uniform float u_ng;
uniform float u_rev;
uniform float u_vmin;
uniform float u_vmax;
uniform vec4  u_missing;
uniform vec4  u_over;
uniform float u_over_on;
uniform float u_over_lo;
uniform vec4  u_emph;
uniform float u_emph_on;
uniform vec2  u_emph_rng;
uniform float u_opacity;

float edge(sampler2D t, float i, float n) {
    return texture2D(t, vec2((i + 0.5) / n, 0.5)).r;
}

// largest i in [0, n-1] with E[i] <= x, for increasing edges E[0..n]
float find_cell(sampler2D t, float n, float x) {
    float lo = 0.0;
    float hi = n;
    for (int k = 0; k < 16; k++) {
        if (hi - lo > 1.0) {
            float mid = floor((lo + hi) * 0.5);
            if (edge(t, mid, n + 1.0) <= x) lo = mid; else hi = mid;
        }
    }
    return lo;
}

// the same cell, from a table of start cells per bin of x plus at most 4 forward steps (exact: the table is only
// used when polar_edges() has checked that no bin holds more than 4 cell boundaries)
float find_cell_lut(sampler2D t, sampler2D l, float n, float m, float lo, float hi, float x) {
    float b = clamp(floor((x - lo) / (hi - lo) * m), 0.0, m - 1.0);
    float i = texture2D(l, vec2((b + 0.5) / m, 0.5)).r;
    for (int k = 0; k < 4; k++) {
        if (i < n - 1.0 && edge(t, i + 1.0, n + 1.0) <= x) i += 1.0;
    }
    return i;
}

void main() {
    float r = length(v_km);
    float rg0 = edge(u_rg, 0.0, u_ng + 1.0);
    float rg1 = edge(u_rg, u_ng, u_ng + 1.0);
    if (r < rg0 || r >= rg1) discard;

    float TWO_PI = 6.28318530717958647692;
    float a = atan(v_km.x, v_km.y);
    if (a < 0.0) a += TWO_PI;
    float a0 = edge(u_az, 0.0, u_nr + 1.0);
    float a1 = edge(u_az, u_nr, u_nr + 1.0);
    a += TWO_PI * ceil((a0 - a) / TWO_PI);
    if (a + TWO_PI < a1) a += TWO_PI;
    if (a < a0 || a >= a1) discard;

    float ray = (u_azl_n > 0.5) ? find_cell_lut(u_az, u_azl, u_nr, u_azl_n, a0, a1, a) : find_cell(u_az, u_nr, a);
    float gate = (u_rgl_n > 0.5) ? find_cell_lut(u_rg, u_rgl, u_ng, u_rgl_n, rg0, rg1, r) : find_cell(u_rg, u_ng, r);
    if (u_rev > 0.5) ray = u_nr - 1.0 - ray;

    float v = texture2D(u_data, vec2((gate + 0.5) / u_ng, (ray + 0.5) / u_nr)).r;
    vec4 c;
    if (v < -1.0e29) {
        c = u_missing;
    } else {
        float t = clamp((v - u_vmin) / (u_vmax - u_vmin), 0.0, 1.0);
        float idx = min(floor(t * 1024.0), 1023.0);
        c = texture2D(u_lut, vec2((idx + 0.5) / 1024.0, 0.5));
        if (u_over_on > 0.5 && (v > u_vmax || (u_over_lo > 0.5 && v < u_vmin))) c = u_over;
        if (u_emph_on > 0.5 && v >= u_emph_rng.x && v <= u_emph_rng.y) c = u_emph;
    }
    if (c.a <= 0.0) discard;
    gl_FragColor = vec4(c.rgb, c.a * u_opacity);
}
"""

_VERT_BEAM = """
varying vec2 v_km;
varying float v_ray;
void main() {
    v_km = $a_pos;
    v_ray = $a_ray;
    gl_Position = $transform(vec4($a_pos, 0.0, 1.0));
}
"""

_FRAG_BEAM = """
varying vec2 v_km;
varying float v_ray;
uniform sampler2D u_data;
uniform sampler2D u_rg;
uniform sampler2D u_lut;
uniform sampler2D u_rgl;
uniform float u_rgl_n;
uniform float u_nr;
uniform float u_ng;
uniform float u_vmin;
uniform float u_vmax;
uniform vec4  u_missing;
uniform vec4  u_over;
uniform float u_over_on;
uniform float u_over_lo;
uniform vec4  u_emph;
uniform float u_emph_on;
uniform vec2  u_emph_rng;
uniform float u_opacity;

float edge(sampler2D t, float i, float n) {
    return texture2D(t, vec2((i + 0.5) / n, 0.5)).r;
}

float find_cell(sampler2D t, float n, float x) {
    float lo = 0.0;
    float hi = n;
    for (int k = 0; k < 16; k++) {
        if (hi - lo > 1.0) {
            float mid = floor((lo + hi) * 0.5);
            if (edge(t, mid, n + 1.0) <= x) lo = mid; else hi = mid;
        }
    }
    return lo;
}

float find_cell_lut(sampler2D t, sampler2D l, float n, float m, float lo, float hi, float x) {
    float b = clamp(floor((x - lo) / (hi - lo) * m), 0.0, m - 1.0);
    float i = texture2D(l, vec2((b + 0.5) / m, 0.5)).r;
    for (int k = 0; k < 4; k++) {
        if (i < n - 1.0 && edge(t, i + 1.0, n + 1.0) <= x) i += 1.0;
    }
    return i;
}

void main() {
    float r = length(v_km);
    float rg0 = edge(u_rg, 0.0, u_ng + 1.0);
    float rg1 = edge(u_rg, u_ng, u_ng + 1.0);
    if (r < rg0 || r >= rg1) discard;
    float ray = floor(v_ray + 0.5);
    float gate = (u_rgl_n > 0.5) ? find_cell_lut(u_rg, u_rgl, u_ng, u_rgl_n, rg0, rg1, r) : find_cell(u_rg, u_ng, r);
    float v = texture2D(u_data, vec2((gate + 0.5) / u_ng, (ray + 0.5) / u_nr)).r;
    vec4 c;
    if (v < -1.0e29) {
        c = u_missing;
    } else {
        float t = clamp((v - u_vmin) / (u_vmax - u_vmin), 0.0, 1.0);
        float idx = min(floor(t * 1024.0), 1023.0);
        c = texture2D(u_lut, vec2((idx + 0.5) / 1024.0, 0.5));
        if (u_over_on > 0.5 && (v > u_vmax || (u_over_lo > 0.5 && v < u_vmin))) c = u_over;
        if (u_emph_on > 0.5 && v >= u_emph_rng.x && v <= u_emph_rng.y) c = u_emph;
    }
    if (c.a <= 0.0) discard;
    gl_FragColor = vec4(c.rgb, c.a * u_opacity);
}
"""


def polar_edges(azimuth_deg, ranges_m):
    """Cell edges for the shader, or None when it cannot draw this sweep.

    Returns dict(az=float32[nrays+1] radians non-decreasing, rg=float32[ngates+1] km increasing, rev=bool, rmax=float).
    The edges are those of gurt_gui._build_ppi_geometry (midpoints between neighbors, ends extended half a step).
    """
    az = np.asarray(azimuth_deg, dtype="float64")
    rg = np.asarray(ranges_m, dtype="float64")
    nr, ng = len(az), len(rg)
    if nr < 2 or ng < 2 or nr > MAX_TEX or ng > MAX_TEX:
        return None
    if not (np.all(np.isfinite(az)) and np.all(np.isfinite(rg))):
        return None
    u = np.unwrap(np.deg2rad(az))
    d = np.diff(u)
    nup, ndn = int((d > 0).sum()), int((d < 0).sum())
    rev = ndn > nup
    bad = (d <= 0).sum() if not rev else (d >= 0).sum()
    if bad > 0.10 * len(d):                      # too ragged: the mesh draws it
        return None
    e = np.empty(nr + 1)
    e[1:-1] = 0.5 * (u[:-1] + u[1:])
    e[0] = u[0] - 0.5 * d[0]
    e[-1] = u[-1] + 0.5 * d[-1]
    if rev:
        e = e[::-1]
    e = np.maximum.accumulate(e)                 # duplicate or jittered azimuths: empty cells, never negative ones
    if e[-1] - e[0] > 4.0 * np.pi:
        return None
    r_km = rg / 1000.0
    dr = np.diff(r_km)
    if not np.all(dr > 0):
        return None
    re = np.empty(ng + 1)
    re[1:-1] = 0.5 * (r_km[:-1] + r_km[1:])
    re[0] = max(0.0, r_km[0] - 0.5 * dr[0])
    re[-1] = r_km[-1] + 0.5 * dr[-1]
    az32, rg32 = e.astype("float32"), re.astype("float32")
    out = {"az": az32, "rg": rg32, "rev": bool(rev), "rmax": float(re[-1]), "az_lut": None, "rg_lut": None}
    if USE_LUT:
        out["az_lut"] = axis_lut(az32)
        out["rg_lut"] = axis_lut(rg32)
    return out


def axis_lut(edges, k=LUT_K):
    """Start cell per bin of x over [edges[0], edges[-1]] for the shader's lookup, or None when a bin could hold more
    than *k* cell boundaries (the shader then binary-searches).

    cell(x) = largest i with edges[i] <= x.  For x in bin b the answer lies in [i0[b], i1[b]], where i0 / i1 are the cells
    at the bin's ends widened by 1 % of a bin (room for the GPU's rounding); the shader starts at i0 and takes at most k
    forward steps, so the result is exact whenever i1 - i0 <= k.
    """
    e = np.asarray(edges, dtype="float64")
    n = len(e) - 1
    lo, hi = float(e[0]), float(e[-1])
    if n < 1 or not hi > lo:
        return None
    m = int(min(LUT_BINS_MAX, max(64, 4 * n)))
    w = (hi - lo) / m
    b = np.arange(m, dtype="float64")
    i0 = np.clip(np.searchsorted(e, lo + b * w - 0.01 * w, side="right") - 1, 0, n - 1)
    i1 = np.clip(np.searchsorted(e, lo + (b + 1.0) * w + 0.01 * w, side="right") - 1, 0, n - 1)
    if int((i1 - i0).max()) > k:
        return None
    return i0.astype("float32")


def beam_geometry(edges, cap=BEAM_CAP):
    """Triangles for the beam-by-beam drawing: (pos float32 (3n, 2) in km, ray float32 (3n,)).

    Ray i's cell lies between azimuth edges az[i] and az[i+1] (in the sorted order of the edges); its triangle has one corner at the
    radar and two on those edges, far enough out (rmax / cos(cap/2)) that the straight side stays beyond the last gate even
    for the widest piece.  A cell wider than *cap* is cut into equal pieces, every piece with the same ray number.  The
    corners of neighboring triangles are the same numbers, so the triangles meet without cracks or overlaps."""
    e = np.asarray(edges["az"], dtype="float64")
    nr = len(e) - 1
    rev = bool(edges["rev"])
    R = float(edges["rmax"]) / np.cos(cap / 2.0) * 1.001
    width = np.diff(e)
    nsub = np.where(width > 0, np.maximum(1, np.ceil(width / cap - 1e-9)), 0).astype(int)
    total = int(nsub.sum())
    pos = np.zeros((total, 3, 2), dtype="float64")
    ray = np.zeros(total, dtype="float64")
    k = 0
    for i in np.nonzero(nsub)[0]:
        m = int(nsub[i])
        a = e[i] + (e[i + 1] - e[i]) * (np.arange(m + 1) / m)
        a[-1] = e[i + 1]
        x, y = R * np.sin(a), R * np.cos(a)
        pos[k:k + m, 1, 0], pos[k:k + m, 1, 1] = x[:-1], y[:-1]
        pos[k:k + m, 2, 0], pos[k:k + m, 2, 1] = x[1:], y[1:]
        ray[k:k + m] = (nr - 1 - i) if rev else i
        k += m
    return (np.ascontiguousarray(pos.reshape(-1, 2), dtype="float32"),
            np.repeat(ray.astype("float32"), 3))


def texture_values(data):
    """float32 (nrays, ngates) with MISSING where a gate is NaN, infinite or masked."""
    v = np.ma.filled(np.ma.asarray(data, dtype="float32"), np.nan) if np.ma.isMaskedArray(data) \
        else np.asarray(data, dtype="float32")
    out = np.where(np.isfinite(v), v, MISSING).astype("float32", copy=False)
    return np.ascontiguousarray(out)


def _tex(arr, interp="nearest"):
    return Texture2D(arr, format="red", internalformat="r32f", interpolation=interp,
                     wrapping="clamp_to_edge")


class PolarSweepVisual(Visual):
    """The sweep, drawn beam by beam (one triangle per ray) or, with GURT_TEX_MODE=pixel, as one quad over its bounding
    square; the fragment shader does the rest."""

    def __init__(self, mode=None):
        self.mode = mode or MODE
        self._beam = self.mode == "beam"
        if self._beam:
            Visual.__init__(self, vcode=_VERT_BEAM, fcode=_FRAG_BEAM)
        else:
            Visual.__init__(self, vcode=_VERT, fcode=_FRAG)
        self._edges = None
        self._rmax = 1.0
        self._data = None
        self._current = None
        self._owned = False
        self._pos = VertexBuffer(np.zeros((4 if not self._beam else 3, 2), dtype="float32"))
        self.shared_program.vert["a_pos"] = self._pos
        if self._beam:
            self._rayb = VertexBuffer(np.zeros(3, dtype="float32"))
            self.shared_program.vert["a_ray"] = self._rayb
        self._draw_mode = "triangles" if self._beam else "triangle_strip"
        self.set_gl_state("translucent", depth_test=False, cull_face=False)
        p = self.shared_program
        p["u_opacity"] = 1.0
        for k in ("u_over_on", "u_over_lo", "u_emph_on") + (() if self._beam else ("u_rev",)):
            p[k] = 0.0
        for k in ("u_missing", "u_over", "u_emph"):
            p[k] = (0.0, 0.0, 0.0, 0.0)
        p["u_emph_rng"] = (0.0, 0.0)
        p["u_vmin"], p["u_vmax"] = -1.0, 1.0
        p["u_nr"] = p["u_ng"] = 1.0
        p["u_rgl_n"] = 0.0
        if not self._beam:
            p["u_azl_n"] = 0.0
        self._have = False

    # geometry: cell edges (from polar_edges); texture sizes follow the data
    def set_edges(self, edges):
        self._edges = edges
        p = self.shared_program
        p["u_rg"] = _tex(edges["rg"].reshape(1, -1))
        if not self._beam:
            p["u_az"] = _tex(edges["az"].reshape(1, -1))
            p["u_rev"] = 1.0 if edges["rev"] else 0.0
        for key, tex, cnt in (("az_lut", "u_azl", "u_azl_n"), ("rg_lut", "u_rgl", "u_rgl_n")):
            if self._beam and key == "az_lut":
                continue
            lut = edges.get(key)
            if lut is None:
                p[tex] = _tex(np.zeros((1, 1), dtype="float32"))
                p[cnt] = 0.0
            else:
                p[tex] = _tex(np.ascontiguousarray(lut, dtype="float32").reshape(1, -1))
                p[cnt] = float(len(lut))
        r = edges["rmax"]
        self._rmax = r
        if self._beam:
            pos, ray = beam_geometry(edges)
            self._pos.set_data(pos)
            self._rayb.set_data(ray)
        else:
            self._pos.set_data(np.array([[-r, -r], [r, -r], [-r, r], [r, r]], dtype="float32"))
        self._have = False

    def set_values(self, tex_values):
        """Upload a texture_values() array (shape nrays x ngates)."""
        nr, ng = tex_values.shape
        p = self.shared_program
        self._current = tex_values
        self._owned = False
        if self._data is not None and self._data.shape == tex_values.shape:
            self._data.set_data(tex_values)
        else:
            self._data = _tex(tex_values)
            p["u_data"] = self._data
        p["u_nr"], p["u_ng"] = float(nr), float(ng)
        self._have = True
        self.update()

    def patch_values(self, ray_idx, gate_idx, values):
        """Rewrite single texels (brush edits). Re-uploads the whole texture: a few MB, still far below a mesh rebuild."""
        if self._data is None:
            return
        if not self._owned:                      # the array may be shared with a render cache: copy before editing
            self._current = self._current.copy()
            self._owned = True
        self._current[ray_idx, gate_idx] = values
        self._data.set_data(self._current)
        self.update()

    def set_style(self, style):
        """style: dict from gurt_gui._tex_style()."""
        p = self.shared_program
        p["u_lut"] = _lut_tex(style["lut"])
        p["u_vmin"], p["u_vmax"] = float(style["vmin"]), float(style["vmax"])
        p["u_missing"] = tuple(float(x) for x in style["missing"])
        ov = style.get("over")
        p["u_over_on"] = 1.0 if ov is not None else 0.0
        p["u_over"] = tuple(float(x) for x in (ov if ov is not None else (0, 0, 0, 0)))
        p["u_over_lo"] = 1.0 if style.get("over_lo") else 0.0
        em = style.get("emph")
        p["u_emph_on"] = 1.0 if em is not None else 0.0
        if em is not None:
            p["u_emph"] = tuple(float(x) for x in em["rgba"])
            p["u_emph_rng"] = (float(em["lo"]), float(em["hi"]))
        self.update()

    def _prepare_transforms(self, view):
        view.view_program.vert["transform"] = view.transforms.get_transform()

    def _prepare_draw(self, view):
        if not GL_INFO:
            try:
                from vispy.gloo import gl
                for k, e in (("renderer", gl.GL_RENDERER), ("version", gl.GL_VERSION), ("vendor", gl.GL_VENDOR)):
                    GL_INFO[k] = str(gl.glGetParameter(e))
            except Exception as ex:
                GL_INFO["error"] = "%s: %s" % (type(ex).__name__, ex)
        return self._have and self._edges is not None


def _lut_tex(lut):
    arr = np.ascontiguousarray(lut, dtype="float32").reshape(1, -1, 4)
    return Texture2D(arr, format="rgba", internalformat="rgba32f", interpolation="nearest",
                     wrapping="clamp_to_edge")


PolarSweep = create_visual_node(PolarSweepVisual)      # the scene-graph node: PolarSweep(parent=view.scene)
