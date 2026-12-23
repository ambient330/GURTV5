# SPDX-License-Identifier: GPL-2.0-only
# GURT - Copyright (C) the GURT authors.
# This program is free software; you can redistribute it and/or modify it under
# the terms of the GNU General Public License version 2 as published by the
# Free Software Foundation. It is distributed WITHOUT ANY WARRANTY; see the
"""GURT-edit: Logic behind Edit > Auxiliary tools (no Tk): which parameters each op takes, how to compute it on one sweep
(optionally only inside a boundary polygon), and which gates a preview should mark."""

import numpy as np

# op -> (menu label, [(key, label, default text, kind)]) ; kind: "f" float, "i" int, "fo" optional float
OPS = {
    "remove_ring": ("Remove ring (range band)", [
        ("start_km", "Start range (km)", "0", "f"),
        ("end_km", "End range (km, blank = to the end)", "", "fo")]),
    "remove_surface": ("Remove surface (airborne)", [
        ("altitude_m", "Platform height above ground (m)", "", "f"),
        ("beamwidth", "Vertical beamwidth (deg)", "1.0", "f"),
        ("gate_shift", "Gate shift (+ = cut further out)", "0", "i")]),
    "remove_storm_motion": ("Remove storm motion", [
        ("from_deg", "Motion from direction (deg)", "270", "f"),
        ("speed", "Speed (m/s)", "10", "f")]),
    "remove_aircraft_motion": ("Remove aircraft motion", [
        ("velocity", "Aircraft velocity (m/s)", "", "f"),
        ("nyquist", "Nyquist override (m/s, blank = file)", "", "fo")]),
    "remove_platform_motion": ("Remove platform motion (moving radar)", [
        ("source", "Source: file / constant / csv / clutter", "file", "s"),
        ("speed", "Speed (m/s, constant)", "0", "f"),
        ("course_deg", "Course of travel (deg from north, constant)", "0", "f"),
        ("nav", "Navigation CSV (csv)", "", "s"),
        ("time_offset_s", "Navigation time offset (s)", "0", "f"),
        ("nyquist", "Nyquist override (m/s, blank = file)", "", "fo")]),
    "gatefilter": ("GateFilter mask", [
        ("by", "Filter on field", "", "s"),
        ("condition", "Condition", ">=", "s"),
        ("value", "Value", "0", "f"),
        ("value2", "Value 2 (between / outside)", "0", "f")]),
}
DELETING = ("remove_ring", "remove_surface", "gatefilter")     # ops that delete gates (the preview marks them)


def parse_params(op, texts):
    """{key: text} -> {key: typed value}; raises ValueError with a readable message."""
    out = {}
    for key, label, _d, kind in OPS[op][1]:
        t = str(texts.get(key, "")).strip()
        if kind == "s":
            out[key] = t
        elif kind == "fo":
            out[key] = float(t) if t else None
        elif kind == "i":
            out[key] = int(float(t)) if t else 0
        else:
            if not t:
                raise ValueError(f"{label} is required")
            out[key] = float(t)
    return out


def region_mask(sw, polygon_km):
    """Boolean (rays x gates) mask of the gates whose center is inside the polygon (None polygon = everywhere)."""
    if polygon_km is None:
        return None
    from brushes import boundary_gate_indices
    ai, gi = boundary_gate_indices(sw, polygon_km)
    m = np.zeros((len(sw.azimuth), len(sw.ranges)), dtype=bool)
    m[ai, gi] = True
    return m


LAST_INFO = {}     # a one-line note a value-changing op leaves for the preview (platform motion check)


def nyquist_of(vol, sw, override=None):
    if override:
        return float(override)
    import gurt_recipe as gr
    return gr._sweep_nyquist(vol, sw, None)


def compute(vol, sw, field, op, p, region=None):
    """Run *op* with parameters *p* on sweep *sw*'s *field*. Returns (new masked array, n_changed)."""
    from edit import solo_ops as so
    data = sw.fields[field]
    if op == "remove_ring":
        km = p["end_km"]
        return so.remove_ring(data, sw.ranges, p["start_km"] * 1000.0, None if km is None else km * 1000.0, region)
    if op == "remove_surface":
        return so.remove_surface(data, sw.elevation, sw.ranges, p["altitude_m"], p["beamwidth"], p["gate_shift"], region)
    if op == "remove_storm_motion":
        return so.remove_storm_motion(data, sw.azimuth, sw.elevation, p["from_deg"], p["speed"], region)
    if op == "remove_aircraft_motion":
        return so.remove_aircraft_motion(data, nyquist_of(vol, sw, p["nyquist"]), p["velocity"], region)
    if op == "remove_platform_motion":
        from edit import platform_motion as pm
        nq = nyquist_of(vol, sw, p["nyquist"])
        nav = p["nav"] or None
        src = (p["source"] or "file").strip().lower()
        plan = None
        if src == "clutter":
            plan = pm.cached_plan(vol, field, lambda w: nyquist_of(vol, w, p["nyquist"]), 1.5)[vol.sweeps.index(sw)]
        ve, vn, vz, why = pm.platform_velocity(sw, data, nq, src, p["speed"], p["course_deg"], nav, p["time_offset_s"],
                                               plan=plan)
        new, n, _c = pm.correct_velocity(data, nq, sw.azimuth, sw.elevation, ve, vn, vz, 1.0, True, region)
        chk = pm.clutter_check(new, nq, sw.azimuth, sw.elevation, sw.ranges)
        LAST_INFO["text"] = (f"{why}. Near-range check (0.3-3 km): median {chk['median']:+.2f} m/s, "
                             f"{100 * chk['p_within_2']:.0f}% of rays within 2 m/s of zero"
                             + (f"; leftover velocity error ve {chk['residual_ve']:+.1f}, vn {chk['residual_vn']:+.1f} m/s"
                                if chk["n_rays"] >= 20 else ""))
        return new, n
    if op == "gatefilter":
        import gurt_recipe as gr
        from edit.gatefilter import build_filter
        by = p["by"]
        if by not in sw.fields:
            raise ValueError(f"filter field '{by}' is not in this sweep")
        cond = gr.GATE_CONDITIONS[p["condition"]]
        gf = build_filter(sw, by, cond, float(p["value"]), float(p["value2"]))
        ex = gf._excluded if region is None else (gf._excluded & region)
        vals = np.ma.filled(data, np.nan).astype("float32", copy=True)
        n = int(np.count_nonzero(ex & np.isfinite(vals)))
        vals[ex] = np.nan
        return np.ma.masked_invalid(vals), n
    raise ValueError(f"unknown op {op}")


def removed_mask(old, new):
    """Gates that had data before and have none after."""
    o = np.ma.filled(old, np.nan).astype("float32")
    n = np.ma.filled(new, np.nan).astype("float32")
    return np.isfinite(o) & ~np.isfinite(n)


def mean_shift(old, new):
    """Mean change in value over gates that survive (for the preview text of value-changing ops)."""
    o = np.ma.filled(old, np.nan).astype("float32")
    n = np.ma.filled(new, np.nan).astype("float32")
    ok = np.isfinite(o) & np.isfinite(n)
    return float(np.mean(n[ok] - o[ok])) if ok.any() else 0.0


def recipe_step(op, field, p, dst):
    """The recipe step (gurt_recipe) equivalent to applying *op* to every sweep, or None if it has none."""
    s = {"op": op, "field": field, "out": dst or None}
    if op == "gatefilter":
        s.update({"by": p["by"], "condition": p["condition"], "value": float(p["value"]), "value2": float(p["value2"])})
    else:
        s.update({k: v for k, v in p.items() if v is not None and v != ""})
        if op == "remove_platform_motion":
            s["source"] = str(s.get("source", "file")).strip().lower()
        if op == "remove_surface":
            s["gate_shift"] = int(s["gate_shift"])
    return s
