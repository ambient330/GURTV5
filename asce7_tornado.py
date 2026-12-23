# SPDX-License-Identifier: GPL-2.0-only
# GURT - Copyright (C) the GURT authors.
# This program is free software; you can redistribute it and/or modify it under
# the terms of the GNU General Public License version 2 as published by the
# Free Software Foundation. It is distributed WITHOUT ANY WARRANTY; see the
# file LICENSE for details.
"""asce7_tornado.py - the tornado-load procedure of ASCE/SEI 7-22 Chapter 32 as small, testable functions (SI units).

What is here: the tornado velocity pressure (Eq. 32.10-1.SI), the factors of Tables 32.6-1 (directionality),
32.10-1 (exposure), 32.13-1 (internal pressure) and 32.14-1 (vertical winds), the "is tornado design required"
test of Figure 32.1-2, and the pressure / force equations 32.15-1 .. 32.17-7.

What is NOT here, and has to be supplied by the user from the standard: the external pressure coefficients
Cp, GCp, CN, Cf, (GCr), (GCpn), (GCrn) (Chapters 27, 29, 30, 31), the tornado speed V_T itself (hazard maps /
the ASCE Tornado Hazard Tool, return periods), the ground-elevation factor Ke of Section 26.9 (default 1.0 or
exp(-0.0000362 z_g) with z_g in meters) and the gust-effect factor G_T when it is not the 0.85 default.

Radar use: V_T in the standard is a 3-s gust at 10 m above ground. A radar Vgmax is usually a shorter average at a
different height (the DOW values are not corrected for height), so feeding a radar value in is an "if this wind
were the design speed" calculation, not a code design load. This module does not convert between averaging times.
"""
import math

MPH = 0.44704                       # m/s per mph
TORNADO_MIN_MS = 60 * MPH           # 26.8 m/s: below this, tornado design is not required (32.5.2)

KDT = {
    "mwfrs": 0.80,                  # buildings, main wind force resisting system
    "cc_essential": 1.0,            # components and cladding, essential facilities / functionality-critical
    "cc_roof_zone1p": 0.90,         # C&C, roof zone 1' (Figure 30.3-2A)
    "cc_other": 0.75,               # C&C, all other cases
}

# --- Table 32.13-1 tornado internal pressure coefficient (GC_piT): (positive, negative) ---------------------------
GCPI = {
    "sealed": (1.0, None),          # "sealed other structures": +1.0 only
    "enclosed": (0.55, -0.18),
    "partially_enclosed": (0.55, -0.18),
    "partially_open": (0.18, -0.18),
    "open": (0.0, 0.0),
}

# --- Table 32.14-1 K_vT (negative / uplift pressures on roofs; everything else is 1.0) ---------------------------
KVT_ROOF_MWFRS = 1.1
KVT_ROOF_CC = {            # (roof slope class, zone) -> K_vT
    ("<=7", 1): 1.2, ("<=7", 2): 1.05, ("<=7", 3): 1.05,
    (">7", 1): 1.2, (">7", 2): 1.2, (">7", 3): 1.3,
}


def kz_tor(z_m):
    """K_zTor / K_hTor, Table 32.10-1 and its note 1 (z in meters): 1.0 up to 60 m, ((861 - z)/800)^2 from 60 to
    100 m, 0.90 above 100 m."""
    z = float(z_m)
    if z <= 60.0:
        return 1.0
    if z <= 100.0:
        return ((861.0 - z) / 800.0) ** 2
    return 0.90


def ke_elevation(ground_elev_m):
    """Ground elevation factor of Section 26.9: exp(-0.0000362 z_g), z_g in meters above sea level."""
    return math.exp(-0.0000362 * float(ground_elev_m))


def velocity_pressure(vt_ms, z_m, ke=1.0):
    """q_zT = 0.613 K_zTor K_e V_T^2 in N/m^2 (Eq. 32.10-1.SI)."""
    return 0.613 * kz_tor(z_m) * float(ke) * float(vt_ms) ** 2


def kdt(kind):
    try:
        return KDT[kind]
    except KeyError:
        raise ValueError(f"K_dT kind must be one of {sorted(KDT)} (arched roofs, domes and other structures: use "
                         "Table 26.6-1 and pass the number)")


def gcpi(enclosure):
    """(positive, negative) internal pressure coefficient pair; the negative is None for sealed structures."""
    try:
        return GCPI[enclosure]
    except KeyError:
        raise ValueError(f"enclosure must be one of {sorted(GCPI)}")


def kvt_mwfrs(surface, coeff):
    """K_vT for the MWFRS: 1.1 for negative (uplift) pressure on a roof, else 1.0."""
    return KVT_ROOF_MWFRS if (surface == "roof" and coeff < 0) else 1.0


def kvt_cc(surface, gcp, roof_slope_deg=0.0, zone=1):
    """K_vT for C&C of buildings: roof negative pressures by slope and zone, everything else 1.0."""
    if surface != "roof" or gcp >= 0:
        return 1.0
    return KVT_ROOF_CC[("<=7" if roof_slope_deg <= 7.0 else ">7", int(zone))]


def design_required(vt_ms, v_basic_ms, exposure="C", risk_category=3, in_tornado_prone_region=True):
    """Figure 32.1-2. Returns (required, reasons). v_basic_ms is the basic wind speed V of Chapter 26 (m/s)."""
    why = []
    if risk_category not in (3, 4):
        why.append("risk category is not III or IV")
    if not in_tornado_prone_region:
        why.append("not in the tornado-prone region")
    if vt_ms < TORNADO_MIN_MS:
        why.append(f"V_T < 60 mph ({TORNADO_MIN_MS:.1f} m/s)")
    frac = {"B": 0.5, "C": 0.6, "D": 0.67}[exposure.upper()]
    if v_basic_ms is not None and vt_ms < frac * v_basic_ms:
        why.append(f"V_T < {frac} V for exposure {exposure.upper()} ({frac * v_basic_ms:.1f} m/s)")
    return (not why), why


def _internal_q(enclosure, q_z, q_h, surface, q_zop=None):
    """q_i of Section 32.15 / 32.17: q_hT for roofs of enclosed and partially open buildings, q_zT for their walls,
    q_zop for the roof and all walls of partially enclosed buildings."""
    if enclosure == "partially_enclosed":
        if q_zop is None:
            raise ValueError("partially enclosed buildings need z_op (height of the lowest opening) for q_i")
        return q_zop
    return q_h if surface == "roof" else q_z


def _pair(fn, enclosure):
    """Evaluate fn(gcpi) for the positive and the negative internal pressure and name the governing one."""
    pos, neg = gcpi(enclosure)
    vals = {"+GCpi": fn(pos)}
    if neg is not None:
        vals["-GCpi"] = fn(neg)
    gov = max(vals, key=lambda k: abs(vals[k]))
    return {"cases": vals, "governing": gov, "p": vals[gov]}


def mwfrs_pressure(vt_ms, cp, surface="wall", z_m=10.0, h_m=10.0, kd="mwfrs", gt=0.85, ke=1.0,
                   enclosure="enclosed", z_op_m=None):
    """Eq. 32.15-1.SI, enclosed / partially enclosed / partially open buildings (MWFRS):
        p_T = q G_T K_dT K_vT C_p - q_i (GC_piT)
    q = q_zT at height z for walls, q_hT at mean roof height h for roofs. surface: 'wall' or 'roof'."""
    kdv = kdt(kd) if isinstance(kd, str) else float(kd)
    q_z = velocity_pressure(vt_ms, z_m, ke)
    q_h = velocity_pressure(vt_ms, h_m, ke)
    q = q_h if surface == "roof" else q_z
    qi = _internal_q(enclosure, q_z, q_h, surface, velocity_pressure(vt_ms, z_op_m, ke) if z_op_m else None)
    kv = kvt_mwfrs(surface, cp)
    out = _pair(lambda g: q * gt * kdv * kv * cp - qi * g, enclosure)
    out.update(q=q, qi=qi, kd=kdv, kv=kv, gt=gt)
    return out


def open_building_pressure(vt_ms, cn, h_m=10.0, kd="mwfrs", gt=0.85, ke=1.0, negative_uplift=False):
    """Eq. 32.15-2.SI (open buildings, monoslope / pitched / troughed roofs, MWFRS) and Eq. 32.17-3.SI (C&C):
        p_T = q_hT G_T K_dT K_vT C_N   (K_vT = 1.1 only for the negative MWFRS case)"""
    kdv = kdt(kd) if isinstance(kd, str) else float(kd)
    q_h = velocity_pressure(vt_ms, h_m, ke)
    kv = KVT_ROOF_MWFRS if (negative_uplift or cn < 0) else 1.0
    return {"p": q_h * gt * kdv * kv * cn, "q": q_h, "kd": kdv, "kv": kv, "gt": gt}


def cc_pressure(vt_ms, gcp, h_m=10.0, kd="cc_other", ke=1.0, enclosure="enclosed", surface="wall",
                roof_slope_deg=0.0, zone=1, z_m=None, z_op_m=None):
    """Components and cladding. Buildings h <= 60 ft (18.3 m): Eq. 32.17-1.SI
         p_T = q_hT [K_dT K_vT (GC_p) - (GC_piT)]
    Buildings h > 18.3 m: Eq. 32.17-2.SI  p_T = q K_dT K_vT (GC_p) - q_i (GC_piT)   (q_zT for walls)."""
    kdv = kdt(kd) if isinstance(kd, str) else float(kd)
    kv = kvt_cc(surface, gcp, roof_slope_deg, zone)
    q_h = velocity_pressure(vt_ms, h_m, ke)
    if h_m <= 18.3:
        out = _pair(lambda g: q_h * (kdv * kv * gcp - g), enclosure)
        out.update(q=q_h, qi=q_h, kd=kdv, kv=kv)
        return out
    zz = h_m if z_m is None else z_m
    q = q_h if surface == "roof" else velocity_pressure(vt_ms, zz, ke)
    qi = _internal_q(enclosure, velocity_pressure(vt_ms, zz, ke), q_h, surface,
                     velocity_pressure(vt_ms, z_op_m, ke) if z_op_m else None)
    out = _pair(lambda g: q * kdv * kv * gcp - qi * g, enclosure)
    out.update(q=q, qi=qi, kd=kdv, kv=kv)
    return out


def parapet_pressure(vt_ms, gcpn, h_m=10.0, kd="mwfrs", ke=1.0):
    """Eq. 32.15-3.SI (MWFRS): p_pT = q_pT K_dT (GC_pn), q_pT at the top of the parapet (pass its height as h_m)."""
    kdv = kdt(kd) if isinstance(kd, str) else float(kd)
    q = velocity_pressure(vt_ms, h_m, ke)
    return {"p": q * kdv * gcpn, "q": q, "kd": kdv}


def force_on_structure(vt_ms, cf, area_m2, z_m=10.0, kd=0.75, gt=0.85, ke=1.0):
    """Eq. 32.16-1.SI / 32.16-2.SI: F_T = q_zT G_T K_dT C_f A (solid freestanding walls / signs, and other structures:
    chimneys, tanks, open signs, single-plane frames, trussed towers). Newtons."""
    kdv = kdt(kd) if isinstance(kd, str) else float(kd)
    q = velocity_pressure(vt_ms, z_m, ke)
    return {"F": q * gt * kdv * cf * area_m2, "q": q, "kd": kdv, "gt": gt}


def rooftop_force(vt_ms, gcr, area_m2, h_m=10.0, kd="mwfrs", ke=1.0, vertical=False):
    """Eq. 32.16-3.SI (lateral) / 32.16-4.SI (vertical uplift, K_vT = 1.1): F_hT = q_hT K_dT (GC_r) A_f;
    F_vT = q_hT K_dT K_vT (GC_r) A_f. Newtons."""
    kdv = kdt(kd) if isinstance(kd, str) else float(kd)
    q = velocity_pressure(vt_ms, h_m, ke)
    kv = KVT_ROOF_MWFRS if vertical else 1.0
    return {"F": q * kdv * kv * gcr * area_m2, "q": q, "kd": kdv, "kv": kv}


def building_mwfrs(vt_ms, h_m, L_m, B_m, theta_deg=0.0, enclosure="enclosed", ke=1.0, gt=0.85, kd="mwfrs",
                   z_m=None, z_op_m=None):
    """Eq. 32.15-1.SI on every surface of a regular enclosed / partially enclosed / partially open building, with the
    Chapter 27 external pressure coefficients of Figure 27.3-1 (wind normal to the ridge; L parallel to the wind, B normal
    to it). Returns [(label, [cp, ...], [result, ...])]. Roof angles under 10 deg use the distance-from-the-windward-edge
    zones. Compare p_T with the governing results for each surface; the standard also asks for the load cases of Fig. 27.3-8."""
    import asce7_ch27 as C
    z = h_m if z_m is None else z_m
    rows = []

    def add(label, cps, surface):
        res = [mwfrs_pressure(vt_ms, cp, surface, z, h_m, kd, gt, ke, enclosure, z_op_m) for cp in cps]
        rows.append((label, list(cps), res))
    add("windward wall (q_z)", [C.WINDWARD_WALL_CP], "wall")
    add("leeward wall", [C.leeward_wall_cp(L_m, B_m)], "wall")
    add("side walls", [C.SIDEWALL_CP], "wall")
    if theta_deg >= 10.0:
        add("windward roof", C.windward_roof_cp(h_m, L_m, theta_deg), "roof")
        add("leeward roof", C.leeward_roof_cp(h_m, L_m, theta_deg), "roof")
    else:
        for lab, x in (("roof 0 to h/2", 0.25 * h_m), ("roof h/2 to h", 0.75 * h_m),
                       ("roof h to 2h", 1.5 * h_m), ("roof beyond 2h", 2.5 * h_m)):
            add(lab, C.roof_parallel_cp(h_m, L_m, x), "roof")
    return rows


def summary_lines(vt_ms, rows, note=True):
    """Plain-text report: V_T in m/s and mph, then one line per (label, value, unit) row."""
    L = [f"V_T = {vt_ms:.1f} m/s ({vt_ms / MPH:.0f} mph)   ASCE/SEI 7-22 Chapter 32"]
    for label, val, unit in rows:
        L.append(f"  {label:<44} {val:>12.1f} {unit}")
    if note:
        L.append("  Cp / GCp / Cf must come from the standard (Chapters 27-31); Ke and G_T default to 1.0 and 0.85.")
    return L


def report(vt_ms, z_m=10.0, h_m=10.0, ke=1.0, gt=0.85, enclosure="enclosed", kd_mwfrs="mwfrs", kd_cc="cc_other",
           cp=None, surface="wall", gcp=None, cc_surface="wall", zone=1, slope_deg=0.0, cf=None, area_m2=None,
           v_basic_ms=None, exposure="C", risk_category=3, z_op_m=None, L_m=None, B_m=None, theta_deg=0.0):
    """Run whatever the given coefficients allow and return plain-text report lines (used by the CLI and the dialog)."""
    L = [f"ASCE/SEI 7-22 Chapter 32 tornado loads   V_T = {vt_ms:.1f} m/s ({vt_ms / MPH:.0f} mph)",
         f"  K_zTor(z={z_m:g} m) = {kz_tor(z_m):.3f}   K_zTor(h={h_m:g} m) = {kz_tor(h_m):.3f}   K_e = {ke:.3f}   G_T = {gt:g}",
         f"  q_zT = {velocity_pressure(vt_ms, z_m, ke):.0f} N/m2   q_hT = {velocity_pressure(vt_ms, h_m, ke):.0f} N/m2"]
    if v_basic_ms:
        ok, why = design_required(vt_ms, v_basic_ms, exposure, risk_category)
        L.append("  Figure 32.1-2: tornado design " + ("IS required" if ok else "is NOT required (" + "; ".join(why) + ")"))
    else:
        L.append(f"  Figure 32.1-2 (V_T >= {TORNADO_MIN_MS:.1f} m/s): " + ("passes" if vt_ms >= TORNADO_MIN_MS else "fails")
                 + "; give --vbasic for the 0.5/0.6/0.67 V test")

    def show(title, r, unit="N/m2"):
        if "cases" in r:
            parts = "   ".join(f"{k}: {v:+.0f}" for k, v in r["cases"].items())
            L.append(f"  {title}: {r['p']:+.0f} {unit} governing ({r['governing']})   [{parts}]   K_dT={r['kd']:g} K_vT={r['kv']:g}")
        else:
            L.append(f"  {title}: {r.get('p', r.get('F')):+.0f} {unit}")
    if cp is not None:
        show(f"MWFRS {surface}  p_T = q G K_d K_v Cp - qi GCpi  (32.15-1)",
             mwfrs_pressure(vt_ms, cp, surface, z_m, h_m, kd_mwfrs, gt, ke, enclosure, z_op_m))
    if L_m and B_m:
        L.append(f"  Whole building, Chapter 27 Cp (Figure 27.3-1), L={L_m:g} m, B={B_m:g} m, roof {theta_deg:g} deg:")
        for lab, cps, res in building_mwfrs(vt_ms, h_m, L_m, B_m, theta_deg, enclosure, ke, gt, kd_mwfrs, z_m, z_op_m):
            for cp, r in zip(cps, res):
                L.append(f"    {lab:<22} Cp {cp:+.2f}  p_T = {r['p']:+7.0f} N/m2 ({r['governing']})   "
                         + "  ".join(f"{k} {v:+.0f}" for k, v in r["cases"].items()))
    if gcp is not None:
        show(f"C&C {cc_surface}  (32.17-1 / -2)",
             cc_pressure(vt_ms, gcp, h_m, kd_cc, ke, enclosure, cc_surface, slope_deg, zone, z_m, z_op_m))
    if cf is not None and area_m2 is not None:
        show("Force on other structure / solid wall  F_T = q G K_d Cf A  (32.16-1, -2)",
             force_on_structure(vt_ms, cf, area_m2, z_m, kd_cc if kd_cc in ("cc_other",) else 0.75, gt, ke), "N")
    if cp is None and gcp is None and cf is None and not (L_m and B_m):
        L.append("  (no coefficients given: only the velocity pressures above. Enter building L, B and roof angle for every "
                 "surface at once, or a Cp / GCp / Cf for a single element.)")
    L.append("  Cp, GCp, Cf come from the standard; V_T is a 3-s gust at 10 m, so a radar Vgmax is only an equivalent wind.")
    return L


def add_arguments(p):
    p.add_argument("--vt", type=float, help="tornado speed V_T, m/s")
    p.add_argument("--vt-mph", type=float, help="tornado speed V_T, mph")
    p.add_argument("--z", type=float, default=10.0, help="height of a wall point, m (default 10)")
    p.add_argument("--h", type=float, default=10.0, help="mean roof height, m (default 10)")
    p.add_argument("--elev", type=float, default=0.0, help="ground elevation, m (gives K_e = exp(-0.0000362 z))")
    p.add_argument("--ke", type=float, help="K_e directly (overrides --elev)")
    p.add_argument("--gt", type=float, default=0.85, help="gust-effect factor G_T (default 0.85)")
    p.add_argument("--enclosure", default="enclosed", choices=sorted(GCPI), help="enclosure classification")
    p.add_argument("--zop", type=float, help="height of the lowest opening, m (partially enclosed buildings)")
    p.add_argument("--cp", type=float, help="external pressure coefficient C_p for the MWFRS")
    p.add_argument("--surface", default="wall", choices=("wall", "roof"), help="surface for --cp")
    p.add_argument("--L", type=float, help="building length parallel to the wind, m (with --B: all surfaces, Fig. 27.3-1)")
    p.add_argument("--B", type=float, help="building width normal to the wind, m")
    p.add_argument("--theta", type=float, default=0.0, help="roof angle from horizontal, degrees")
    p.add_argument("--gcp", type=float, help="external pressure coefficient (GC_p) for components and cladding")
    p.add_argument("--cc-surface", default="wall", choices=("wall", "roof"))
    p.add_argument("--zone", type=int, default=1, choices=(1, 2, 3), help="roof zone for C&C (K_vT)")
    p.add_argument("--slope", type=float, default=0.0, help="roof slope, degrees (K_vT)")
    p.add_argument("--kd-cc", default="cc_other", choices=("cc_essential", "cc_roof_zone1p", "cc_other"))
    p.add_argument("--cf", type=float, help="force coefficient for --area")
    p.add_argument("--area", type=float, help="projected area, m2, for --cf")
    p.add_argument("--vbasic", type=float, help="basic wind speed V (m/s) for the Figure 32.1-2 test")
    p.add_argument("--exposure", default="C", choices=("B", "C", "D"))
    p.add_argument("--risk", type=int, default=3, choices=(1, 2, 3, 4))


def run_args(a):
    import sys
    vt = a.vt if a.vt is not None else (a.vt_mph * MPH if a.vt_mph is not None else None)
    if vt is None:
        sys.exit("asce7: give --vt (m/s) or --vt-mph")
    ke = a.ke if a.ke is not None else ke_elevation(a.elev)
    for line in report(vt, a.z, a.h, ke, a.gt, a.enclosure, "mwfrs", a.kd_cc, a.cp, a.surface, a.gcp, a.cc_surface,
                       a.zone, a.slope, a.cf, a.area, a.vbasic, a.exposure, a.risk, a.zop, a.L, a.B, a.theta):
        print(line)
    return 0
