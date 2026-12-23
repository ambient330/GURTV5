# SPDX-License-Identifier: GPL-2.0-only
# GURT - Copyright (C) the GURT authors.
# This program is free software; you can redistribute it and/or modify it under
# the terms of the GNU General Public License version 2 as published by the
# Free Software Foundation. It is distributed WITHOUT ANY WARRANTY; see the
# file LICENSE for details.
"""asce7_ch27.py - external pressure coefficients of ASCE/SEI 7-22 Chapter 27 (the Directional Procedure) that
Chapter 32 (tornado loads) tells you to use, plus the Chapter 31 wind-tunnel limits.

Figure 27.3-1 walls and roofs, 27.3-3 arched roofs, 27.3-4 .. 27.3-7 open buildings with free roofs (net C_N),
27.3.3 overhangs, 27.3.4 parapets. The numbers were transcribed by hand from page images of the standard: check any
value you rely on against the standard itself. Not here: domes (a graph in Figure 27.3-2), Figure 27.3-8 load cases,
the elevated-building provisions, and Chapters 28-30 (low-rise MWFRS, other structures, C&C).

Conventions: negative = acting away from the surface (suction). Roof values come back as a list of candidate
coefficients, because the standard lists two values for many roofs and both have to be checked.
"""

# Figure 27.3-1, walls
WINDWARD_WALL_CP = 0.8            # with q_z
SIDEWALL_CP = -0.7                # with q_h


def leeward_wall_cp(L, B):
    """-0.5 for L/B 0-1, -0.3 at 2, -0.2 for >= 4 (linear in between). L = building dimension parallel to the wind,
    B = normal to it. Use with q_h."""
    r = float(L) / float(B)
    if r <= 1.0:
        return -0.5
    if r <= 2.0:
        return -0.5 + 0.2 * (r - 1.0)
    if r <= 4.0:
        return -0.3 + 0.05 * (r - 2.0)
    return -0.2


def _lerp(x, x0, x1, y0, y1):
    return y0 + (y1 - y0) * (x - x0) / (x1 - x0)


# Figure 27.3-1, roofs, wind normal to the ridge, theta >= 10 deg. Rows h/L <= 0.25, 0.5, >= 1.0.
_ANG = [10, 15, 20, 25, 30, 35, 45, 60]
# (value, interpolation-only flag). None = no entry.
_NEG = {
    0.25: [(-0.7, 0), (-0.5, 0), (-0.3, 0), (-0.2, 0), (-0.2, 0), (0.0, 1), None, None],
    0.5: [(-0.9, 0), (-0.7, 0), (-0.4, 0), (-0.3, 0), (-0.2, 0), (-0.2, 0), (0.0, 1), None],
    1.0: [(-1.3, 0), (-1.0, 0), (-0.7, 0), (-0.5, 0), (-0.3, 0), (-0.2, 0), (0.0, 1), None],
}
_POS = {
    0.25: [(-0.18, 0), (0.0, 1), (0.2, 0), (0.3, 0), (0.3, 0), (0.4, 0), (0.4, 0), (0.6, 0)],
    0.5: [(-0.18, 0), (-0.18, 0), (0.0, 1), (0.2, 0), (0.2, 0), (0.3, 0), (0.4, 0), (0.6, 0)],
    1.0: [(-0.18, 0), (-0.18, 0), (-0.18, 0), (0.0, 1), (0.2, 0), (0.2, 0), (0.3, 0), (0.6, 0)],
}
_LEE = {0.25: (-0.3, -0.5, -0.6), 0.5: (-0.5, -0.5, -0.6), 1.0: (-0.7, -0.6, -0.6)}   # theta 10, 15, >= 20


def _row_at(row, theta):
    """Interpolate one row of (value, flag) over theta; returns (value, flagged) or None when not available."""
    for i in range(len(_ANG) - 1):
        a0, a1 = _ANG[i], _ANG[i + 1]
        if a0 <= theta <= a1:
            e0, e1 = row[i], row[i + 1]
            if e0 is None or e1 is None:
                if theta == a0 and e0 is not None:
                    return e0[0], bool(e0[1])
                if theta == a1 and e1 is not None:
                    return e1[0], bool(e1[1])
                return None
            if theta == a0:
                return e0[0], bool(e0[1])
            if theta == a1:
                return e1[0], bool(e1[1])
            return _lerp(theta, a0, a1, e0[0], e1[0]), False
    return None


def _across_hl(rows, hL, theta):
    keys = (0.25, 0.5, 1.0)
    if hL <= 0.25:
        return _row_at(rows[0.25], theta)
    if hL >= 1.0:
        return _row_at(rows[1.0], theta)
    if hL == 0.5:
        return _row_at(rows[0.5], theta)
    k0, k1 = (0.25, 0.5) if hL <= 0.5 else (0.5, 1.0)
    a, b = _row_at(rows[k0], theta), _row_at(rows[k1], theta)
    if a is None or b is None:
        return None                      # interpolation only between values of like kind
    return _lerp(hL, k0, k1, a[0], b[0]), a[1] and b[1]


def windward_roof_cp(h, L, theta_deg):
    """Windward roof, wind normal to the ridge, 10 <= theta <= 80+. Returns the list of Cp to check (with q_h)."""
    th = float(theta_deg)
    hL = float(h) / float(L)
    if th > 80.0:
        return [0.8]
    if th > 60.0:
        return [round(0.01 * th, 4)]
    out = []
    for rows in (_NEG, _POS):
        r = _across_hl(rows, hL, th)
        if r is not None and not (r[1] and r[0] == 0.0):
            out.append(round(r[0], 4))
    return out


def leeward_roof_cp(h, L, theta_deg):
    """Leeward roof, wind normal to the ridge, theta >= 10 (with q_h); interpolated in h/L and theta (10, 15, >= 20)."""
    th = float(theta_deg)
    hL = float(h) / float(L)

    def at_theta(vals):
        if th <= 10:
            return vals[0]
        if th <= 15:
            return _lerp(th, 10, 15, vals[0], vals[1])
        if th <= 20:
            return _lerp(th, 15, 20, vals[1], vals[2])
        return vals[2]
    if hL <= 0.25:
        return [at_theta(_LEE[0.25])]
    if hL >= 1.0:
        return [at_theta(_LEE[1.0])]
    k0, k1 = (0.25, 0.5) if hL <= 0.5 else (0.5, 1.0)
    return [round(_lerp(hL, k0, k1, at_theta(_LEE[k0]), at_theta(_LEE[k1])), 4)]


def roof_parallel_cp(h, L, dist_from_windward_edge):
    """Roof Cp for wind normal to the ridge with theta < 10 deg, and for wind parallel to the ridge for all theta.
    Depends on the horizontal distance from the windward edge (same units as h). Returns the two values [suction, +].
    h/L <= 0.5 and >= 1.0 are the table rows (the standard permits interpolation between them: done on the first value)."""
    h, x = float(h), float(dist_from_windward_edge)
    hL = h / float(L)

    def small(x):                                  # h/L <= 0.5
        if x <= h / 2:
            return -0.9
        if x <= h:
            return -0.9
        if x <= 2 * h:
            return -0.5
        return -0.3

    def large(x):                                  # h/L >= 1.0
        return -1.3 if x <= h / 2 else -0.7
    if hL <= 0.5:
        v = small(x)
    elif hL >= 1.0:
        v = large(x)
    else:
        v = _lerp(hL, 0.5, 1.0, small(x), large(x))
    return [round(v, 4), -0.18]


def area_reduction(area_m2):
    """Reduction factor for the -1.3 value (footnote b): 1.0 up to 9.3 m2, 0.9 at 23.2 m2, 0.8 from 92.9 m2 (log-linear)."""
    import math
    a = float(area_m2)
    if a <= 9.3:
        return 1.0
    if a >= 92.9:
        return 0.8
    return 1.0 - 0.1 * math.log(a / 9.3) / math.log(23.2 / 9.3) if a <= 23.2 else \
        0.9 - 0.1 * math.log(a / 23.2) / math.log(92.9 / 23.2)


# Figure 27.3-3, arched roofs (r = rise / span); returns the Cp list for a region
def arched_roof_cp(r, region="windward", springing_from_ground=False):
    r = float(r)
    if not 0.0 < r <= 0.6:
        raise ValueError("rise-to-span ratio must be in (0, 0.6]")
    if region == "center":
        return [-0.7 - r]
    if region == "leeward":
        return [-0.5]
    if springing_from_ground:
        return [1.4 * r]
    if r < 0.2:
        return [-0.9]
    if r < 0.3:
        return [1.5 * r - 0.3, 6 * r - 2.1]
    return [2.75 * r - 0.7]


# 27.3.3 / 27.3.4
ROOF_OVERHANG_CP = 0.8                 # on the bottom surface of the windward overhang, with the top-surface pressure
PARAPET_GCPN = {"windward": 1.5, "leeward": -1.0}

# Figures 27.3-4 .. 27.3-7, open buildings with free roofs: net pressure coefficients C_N
# keys: (angle) -> {case: (clear CNW, clear CNL, obstructed CNW, obstructed CNL)}, gamma = 0 deg ; gamma = 180 deg below
_ANGLES = [7.5, 15.0, 22.5, 30.0, 37.5, 45.0]

_MONO_LT75 = {  # theta < 7.5 deg: gamma 0 (clear, obstructed) then 180
    0: {"A": (1.2, 0.3, -0.5, -1.2), "B": (-1.1, -0.1, -1.1, -0.6)},
    180: {"A": (1.2, 0.3, -0.5, -1.2), "B": (-1.1, -0.1, -1.1, -0.6)},
}
_MONO = {
    0: {7.5: {"A": (-0.6, -1.0, -1.0, -1.5), "B": (-1.4, 0.0, -1.7, -0.8)},
        15.0: {"A": (-0.9, -1.3, -1.1, -1.5), "B": (-1.9, 0.0, -2.1, -0.6)},
        22.5: {"A": (-1.5, -1.6, -1.5, -1.7), "B": (-2.4, -0.3, -2.3, -0.9)},
        30.0: {"A": (-1.8, -1.8, -1.5, -1.8), "B": (-2.5, -0.5, -2.3, -1.1)},
        37.5: {"A": (-1.8, -1.8, -1.5, -1.8), "B": (-2.4, -0.6, -2.2, -1.1)},
        45.0: {"A": (-1.6, -1.8, -1.3, -1.8), "B": (-2.3, -0.7, -1.9, -1.2)}},
    180: {7.5: {"A": (0.9, 1.5, -0.2, -1.2), "B": (1.6, 0.3, 0.8, -0.3)},
          15.0: {"A": (1.3, 1.6, 0.4, -1.1), "B": (1.8, 0.6, 1.2, -0.3)},
          22.5: {"A": (1.7, 1.8, 0.5, -1.0), "B": (2.2, 0.7, 1.3, 0.0)},
          30.0: {"A": (2.1, 2.1, 0.6, -1.0), "B": (2.6, 1.0, 1.6, 0.1)},
          37.5: {"A": (2.1, 2.2, 0.7, -0.9), "B": (2.7, 1.1, 1.9, 0.3)},
          45.0: {"A": (2.2, 2.5, 0.8, -0.9), "B": (2.6, 1.4, 2.1, 0.4)}},
}
_PITCH = {      # gamma 0 and 180 are the same: clear (CNW, CNL), obstructed (CNW, CNL)
    7.5: {"A": (1.1, -0.3, -1.6, -1.0), "B": (0.2, -1.2, -0.9, -1.7)},
    15.0: {"A": (1.1, -0.4, -1.2, -1.0), "B": (0.1, -1.1, -0.6, -1.6)},
    22.5: {"A": (1.1, 0.1, -1.2, -1.2), "B": (-0.1, -0.8, -0.8, -1.7)},
    30.0: {"A": (1.3, 0.3, -0.7, -0.7), "B": (-0.1, -0.9, -0.2, -1.1)},
    37.5: {"A": (1.3, 0.6, -0.6, -0.6), "B": (-0.2, -0.6, -0.3, -0.9)},
    45.0: {"A": (1.1, 0.9, -0.5, -0.5), "B": (-0.3, -0.5, -0.3, -0.7)},
}
_TROUGH = {
    7.5: {"A": (-1.1, 0.3, -1.6, -0.5), "B": (-0.2, 1.2, -0.9, -0.8)},
    15.0: {"A": (-1.1, 0.4, -1.2, -0.5), "B": (0.1, 1.1, -0.6, -0.8)},
    22.5: {"A": (-1.1, -0.1, -1.2, -0.6), "B": (-0.1, 0.8, -0.8, -0.8)},
    30.0: {"A": (-1.3, -0.3, -1.4, -0.4), "B": (0.1, 0.9, -0.2, -0.5)},
    37.5: {"A": (-1.3, -0.6, -1.4, -0.3), "B": (0.2, 0.6, -0.3, -0.4)},
    45.0: {"A": (-1.1, -0.9, -1.2, -0.3), "B": (0.3, 0.5, -0.3, -0.4)},
}
# Figure 27.3-7, wind at 90 / 270 deg: distance from windward edge class -> case -> (clear, obstructed)
_ACROSS = {"<=h": {"A": (-0.8, -1.2), "B": (0.8, 0.5)},
           "<=2h": {"A": (-0.6, -0.9), "B": (0.5, 0.5)},
           ">2h": {"A": (-0.3, -0.6), "B": (0.3, 0.3)}}


def _interp_cn(table, theta, case, idx):
    th = float(theta)
    if th < _ANGLES[0]:
        raise ValueError("theta < 7.5 deg: use the monoslope table (Figure 27.3-4) or open_cn(..., shape='mono')")
    th = min(th, _ANGLES[-1])
    for a0, a1 in zip(_ANGLES[:-1], _ANGLES[1:]):
        if a0 <= th <= a1:
            return _lerp(th, a0, a1, table[a0][case][idx], table[a1][case][idx])


def open_cn(shape, theta_deg, case, obstructed=False, gamma_deg=0, surface="NW"):
    """Net pressure coefficient C_N for an open building with a free roof, with q_h (K_dT G_T): Figures 27.3-4
    (shape 'mono'), 27.3-5 ('pitched') and 27.3-6 ('trough') for wind along the slope (gamma 0 or 180), and
    27.3-7 for wind across it (gamma 90 / 270; needs surface = 'h', '2h' or '>2h' for the distance from the
    windward edge in units of h, shape-independent). case 'A' or 'B'; surface 'NW' (windward half) or 'NL' (leeward half)."""
    shape = shape.lower()
    case = case.upper()
    if int(gamma_deg) in (90, 270):
        key = {"h": "<=h", "2h": "<=2h", ">2h": ">2h"}[str(surface)]
        return _ACROSS[key][case][1 if obstructed else 0]
    g = 180 if int(gamma_deg) == 180 else 0
    off = (2 if obstructed else 0) + (0 if surface.upper() == "NW" else 1)
    if shape == "mono":
        if float(theta_deg) < _ANGLES[0]:
            return _MONO_LT75[g][case][off]
        return _interp_cn(_MONO[g], theta_deg, case, off)
    if shape == "pitched":
        return _interp_cn(_PITCH, theta_deg, case, off)
    if shape == "trough":
        return _interp_cn(_TROUGH, theta_deg, case, off)
    raise ValueError("shape must be 'mono', 'pitched' or 'trough'")


# Chapter 31, wind tunnel: lower limits on the results (31.4.4)
def wind_tunnel_floor(ch27_pressure, relaxed=False, kind="mwfrs"):
    """Smallest magnitude a wind-tunnel pressure / load may take: 80% of the Chapter 27 (MWFRS) or Zone-4-wall /
    Zone-1-roof (C&C) value, reduced to 50% (MWFRS) or 65% (C&C) when there were no specific influential buildings or
    the supplemental runs replaced them with the representative roughness (31.4.4 conditions 1 or 2)."""
    f = (0.5 if kind == "mwfrs" else 0.65) if relaxed else 0.8
    return f * abs(float(ch27_pressure))
