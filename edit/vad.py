# SPDX-License-Identifier: GPL-2.0-only
"""GURT-edit: Velocity-azimuth display (VAD) analysis: Fourier harmonics of radial velocity around a range ring centered on the radar.

Ported from DREADER's extractor "-vad" mode (extract_vad / calc_vad, C. Alexander, GPL-2.0), with these changes:
the harmonics are a true least-squares fit (DREADER summed the products without normalizing, and so was only right
for a complete, evenly spaced ring), gaps in the ring are allowed, elevation is handled in the formulas, and outliers
can be handled robustly.

Model at slant range R, elevation e, azimuth theta (compass degrees, clockwise from north):

    Vr(theta) = A0 + sum_k [ A_k cos(k theta) + B_k sin(k theta) ]

  k = 0   A0 = (D / 2) R cos^2(e)                       divergence   D = 2 A0 / (R cos^2 e)
  k = 1   B1 = u cos(e), A1 = v cos(e)                  mean wind (u east, v north) on the ring
  k = 2   amplitude C2 = hypot(A2, B2)                  deformation  Def = 2 C2 / (R cos^2 e); the axis of dilatation
                                                        lies at azimuth psi = 0.5 atan2(B2, A2) (mod 180 degrees)

Vertical vorticity is not recoverable from a single ring.  No fall-speed correction is applied (DREADER notes the same).
"""
import math

import numpy as np

MIN_WAVES, MAX_WAVES = 1, 6
MAX_GAP_DEG = 120.0         # a ring with a bigger hole than this is not fitted (the harmonics are not constrained)


def _design(theta, nwaves):
    cols = [np.ones_like(theta)]
    for k in range(1, nwaves + 1):
        cols += [np.cos(k * theta), np.sin(k * theta)]
    return np.column_stack(cols)


def _max_gap_deg(theta):
    t = np.sort(np.asarray(theta) % (2 * math.pi))
    if len(t) < 2:
        return 360.0
    gaps = np.diff(np.concatenate([t, [t[0] + 2 * math.pi]]))
    return math.degrees(float(gaps.max()))


def fit_ring(vr, az_deg, range_km, elev_deg=0.0, nwaves=3, robust="none", max_gap_deg=MAX_GAP_DEG):
    """Harmonic fit of one ring.  vr, az_deg: 1-D arrays (NaN = no data).  A ring whose biggest azimuth hole is
    wider than max_gap_deg is refused.  Returns a dict or None.  On a sector scan only the lowest harmonics
    (1 or 2) are well constrained, so use few harmonics and raise max_gap_deg."""
    nwaves = int(max(MIN_WAVES, min(MAX_WAVES, nwaves)))
    vr = np.asarray(vr, float)
    th = np.deg2rad(np.asarray(az_deg, float) % 360.0)
    ok = np.isfinite(vr)
    npar = 2 * nwaves + 1
    if ok.sum() < npar + 2:
        return None
    th, y = th[ok], vr[ok]
    gap = _max_gap_deg(th)
    if gap > max_gap_deg:
        return None
    A = _design(th, nwaves)
    if np.linalg.cond(A) > 1e6:
        return None
    sol, *_ = np.linalg.lstsq(A, y, rcond=None)
    used = np.ones(len(y), bool)
    if robust in ("trim", "huber"):
        for _ in range(6):
            res = y - A @ sol
            s = 1.4826 * np.median(np.abs(res[used] - np.median(res[used])))
            if not s > 1e-6:
                break
            keep = np.abs(res) <= 3.0 * s
            if keep.sum() < npar + 2 or np.array_equal(keep, used):
                break
            used = keep
            sol, *_ = np.linalg.lstsq(A[used], y[used], rcond=None)
    res = y[used] - A[used] @ sol
    rms = float(np.sqrt(np.mean(res * res)))
    ce = max(math.cos(math.radians(elev_deg)), 1e-3)
    A0 = float(sol[0])
    a = [float(sol[1 + 2 * (k - 1)]) for k in range(1, nwaves + 1)]
    b = [float(sol[2 + 2 * (k - 1)]) for k in range(1, nwaves + 1)]
    u, v = b[0] / ce, a[0] / ce
    out = {"range_km": float(range_km), "n": int(used.sum()), "n_rej": int((~used).sum()), "max_gap_deg": gap,
           "rms": rms, "a0": A0, "a": a, "b": b,
           "amp": [float(math.hypot(a[i], b[i])) for i in range(nwaves)],
           "u": u, "v": v, "speed": math.hypot(u, v),
           "dir_from": math.degrees(math.atan2(-u, -v)) % 360.0}
    r_m = range_km * 1000.0
    scale = r_m * ce * ce
    out["div"] = 2.0 * A0 / scale if scale > 0 else float("nan")
    if nwaves >= 2:
        out["deform"] = 2.0 * out["amp"][1] / scale if scale > 0 else float("nan")
        out["deform_axis"] = (0.5 * math.degrees(math.atan2(b[1], a[1]))) % 180.0
    else:
        out["deform"] = out["deform_axis"] = float("nan")
    return out


def vad_profile(vel, az_deg, rng_km, r_min_km, r_max_km, step_km=None, elev_deg=0.0, nwaves=3,
                half_width_gates=0, robust="none", max_gap_deg=MAX_GAP_DEG):
    """VAD analysis at a series of ranges.  vel: (nrays, ngates) array or masked array.

    Each analysis ring uses the gates whose range is within half_width_gates gates of the ring range (0 = one gate
    column, as DREADER).  step_km defaults to one gate spacing.  Returns a list of fit dicts (rings that cannot be
    fitted are skipped)."""
    v = np.ma.filled(np.ma.asarray(vel, float), np.nan)
    rng = np.asarray(rng_km, float)
    az = np.asarray(az_deg, float)
    dr = float(np.median(np.diff(rng))) if len(rng) > 1 else 0.0
    if not step_km or step_km <= 0:
        step_km = dr
    out = []
    r = float(r_min_km)
    hw = int(max(0, half_width_gates))
    while r <= r_max_km + 1e-9:
        g = int(np.argmin(np.abs(rng - r)))
        lo, hi = max(0, g - hw), min(len(rng) - 1, g + hw)
        # one azimuth sample per gate column: stack the columns end to end so every gate is a sample
        cols = np.arange(lo, hi + 1)
        y = v[:, cols].ravel(order="F")
        theta = np.tile(az, len(cols))
        fit = fit_ring(y, theta, float(rng[g]), elev_deg, nwaves, robust, max_gap_deg)
        if fit is not None:
            fit["gates"] = int(len(cols))
            out.append(fit)
        r += step_km if step_km > 0 else 1.0
        if step_km <= 0:
            break
    return out


VAD_COLS = ("range_km", "n", "n_rej", "max_gap_deg", "rms", "speed", "dir_from", "u", "v", "div", "deform",
            "deform_axis")
VAD_HEAD = ("Range(km)", "NumSamp", "NumRejected", "MaxGap(deg)", "FitRMS(m/s)", "WindSpeed(m/s)", "WindFrom(deg)",
            "U(m/s)", "V(m/s)", "Divergence(1/s)", "Deformation(1/s)", "DilatationAxis(deg)")


def vad_to_csv(rows, path):
    """CSV with the derived values followed by the amplitude of each harmonic."""
    nw = len(rows[0]["a"]) if rows else 0
    names = list(VAD_HEAD) + [f"Amp{k}(m/s)" for k in range(1, nw + 1)] + ["MeanRadialVel(m/s)"]
    with open(path, "w") as fh:
        fh.write(",".join(names) + "\n")
        for r in rows:
            vals = [f"{r[c]:.6g}" if c not in ("n", "n_rej") else str(r[c]) for c in VAD_COLS]
            vals += [f"{x:.4f}" for x in r["amp"]] + [f"{r['a0']:.4f}"]
            fh.write(",".join(vals) + "\n")
