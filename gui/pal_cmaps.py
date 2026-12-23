# SPDX-License-Identifier: GPL-2.0-only
"""GURT-view: Colormaps from palette (.pal) files in the SolidColor format used by radar display software:

    Product: BR
    Units: DBZ
    SolidColor: <value> <r> <g> <b>        (0-255; the color holds from <value> up to the next entry)
    Color: <value> <r> <g> <b>             (same, but blended to the next entry)
    Color: <value> <r> <g> <b> <r> <g> <b> (blended from the first color at <value> to the second color at the next entry)
    Color4 / SolidColor4: the same with an alpha number after each color (alpha is ignored)

The palettes in gui/palettes/ are loaded at start-up and listed in the color menus under their display names.
Colors are looked up by data value, so the palette is only right when the field's Min/Max are the palette's own
range (cmap.pal_range); picking one of these in the color menu or the field dialog sets Min/Max to that range.
"""
import os

import numpy as np
from matplotlib import colors as mcolors

PAL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "palettes")
if not os.path.isdir(PAL_DIR) and getattr(__import__("sys"), "_MEIPASS", None):      # frozen build
    PAL_DIR = os.path.join(__import__("sys")._MEIPASS, "palettes")
RESOLUTION = 0.25          # data units per color entry in the built colormap

# file name -> name shown in the menus
PAL_FILES = {
    "PPIscope_reflectivity.pal": "PPIscope reflectivity",
    "PPIScope_Velocity.pal": "PPIScope Velocity",
    "carbone.pal": "carbone-z",
    "carbmap.pal": "oucarbone",
}


def parse_pal(text):
    """(entries, header): entries = sorted [(value, (r, g, b), blend, end_color or None)], header = dict of 'Product' / 'Units' / 'Step'."""
    header, entries = {}, []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or ":" not in line:
            continue
        key, _, rest = line.partition(":")
        key = key.strip()
        if key.lower() in ("solidcolor", "color", "solidcolor4", "color4"):
            nums = [float(x) for x in rest.split()]
            per = 4 if key.lower().endswith("4") else 3
            if len(nums) < 4 or line.startswith(";"):
                continue
            v, r, g, b = nums[:4]
            end = None
            if len(nums) >= 1 + per + 3:
                end = tuple(x / 255.0 for x in nums[1 + per:4 + per])
            entries.append((v, (r / 255.0, g / 255.0, b / 255.0), key.lower().startswith("color"), end))
        else:
            header[key] = rest.strip()
    if not entries:
        raise ValueError("palette has no SolidColor / Color entries")
    entries.sort(key=lambda e: e[0])
    return entries, header


def build_cmap(name, entries):
    """A ListedColormap over the palette's own value range, one entry per RESOLUTION data units, plus the range."""
    vals = np.array([e[0] for e in entries])
    lo, hi = float(vals[0]), float(vals[-1])
    if hi <= lo:
        raise ValueError("palette range is empty")
    n = max(2, int(round((hi - lo) / RESOLUTION)))
    cols = np.array([e[1] for e in entries])
    blend = [e[2] for e in entries]
    ends = [e[3] for e in entries]
    out = []
    for i in range(n):
        v = lo + (i + 0.5) * (hi - lo) / n
        k = int(np.searchsorted(vals, v, side="right") - 1)
        k = max(0, min(k, len(vals) - 1))
        if blend[k] and k + 1 < len(vals):
            f = (v - vals[k]) / (vals[k + 1] - vals[k])
            tgt = np.array(ends[k]) if ends[k] is not None else cols[k + 1]
            out.append(tuple(cols[k] * (1 - f) + tgt * f))
        else:
            out.append(tuple(cols[k]))
    cm = mcolors.ListedColormap(out, name=name)
    cm.pal_range = (lo, hi)
    cm.own_steps = True          # the palette already has its own color blocks: do not re-quantize it
    return cm


def load_pal_file(path, name):
    with open(path, encoding="utf-8", errors="replace") as fh:
        entries, _ = parse_pal(fh.read())
    return build_cmap(name, entries)


def load_builtin():
    """{display name: colormap} for the palettes shipped in gui/palettes/ (a missing / bad file is skipped)."""
    out = {}
    for fn, name in PAL_FILES.items():
        try:
            out[name] = load_pal_file(os.path.join(PAL_DIR, fn), name)
        except Exception:
            pass
    return out
