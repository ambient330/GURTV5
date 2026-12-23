# SPDX-License-Identifier: GPL-2.0-only
# GURT - Copyright (C) the GURT authors.
# This program is free software; you can redistribute it and/or modify it under
# the terms of the GNU General Public License version 2 as published by the
# Free Software Foundation. It is distributed WITHOUT ANY WARRANTY; see the
# file LICENSE for details.
"""GURT-edit: One-step automatic quality control, with a report of what was removed and why.

Gates are flagged where a quality field is below (or a moment outside) a threshold:

  rhohv_min   correlation coefficient: removes non-meteorological echo (ground clutter, birds, insects, noise)
  sqi_min     signal quality index / normalized coherent power: removes noisy, low-coherence gates
  snr_min     signal-to-noise ratio (dB)
  dbz_min     reflectivity floor (dBZ)
  zdr_min / zdr_max   differential reflectivity limits (dB)

A criterion is skipped, and said to be skipped in the report, when its field is not in the volume or its threshold
is null. All flags are computed from the original data before any field is changed. After that, isolated gates left
standing (fewer than despeckle_min_good good neighbors within despeckle_radius gates) are removed too, and the
combined mask is deleted from every selected field (default: every field).  Gates a criterion field does not
cover (missing there) are not flagged by that criterion.

Written from this description; no code from other packages.
"""
import numpy as np

NAMES = {
    "rhohv": ("RHOHV", "RHO", "RHO_HV", "RHOHV_AC", "CC", "CORR", "RHOHV_F"),
    "sqi": ("SQI", "NCP", "NCPH", "NCP_H", "NCPV", "SQIH"),
    "snr": ("SNR", "SNRH", "SNR_H", "SNRHC", "SNRV", "SNRDB"),
    "dbz": ("DBZ", "DZ", "REF", "ZH", "DBZH", "ZT", "CZ", "DBZ_F", "DBT", "DBZC", "DBZHC", "DBZVC", "DBZH_C"),
    "vel": ("VEL", "VR", "V", "VELOCITY", "VE", "VC", "VM", "VRAD", "VELH", "VEL_C", "VELC", "VELF"),
    "zdr": ("ZDR", "ZDRC", "ZDR_AC", "ZDR_F"),
}


def find_field(names, kind, given=None):
    """The field of *kind* among *names*: *given* if it exists, else the first known alias (case-insensitive)."""
    if given:
        return given if given in names else None
    up = {n.upper(): n for n in names}
    for a in NAMES[kind]:
        if a in up:
            return up[a]
    return None


def _valid(a):
    m = np.ma.getmaskarray(a)
    v = np.ma.getdata(a)
    return ~m & np.isfinite(v) if v.dtype.kind == "f" else ~m


def _flag(a, lo=None, hi=None):
    ok = _valid(a)
    v = np.ma.getdata(a).astype("float64", copy=False)
    bad = np.zeros(v.shape, bool)
    with np.errstate(invalid="ignore"):
        if lo is not None:
            bad |= ok & (v < lo)
        if hi is not None:
            bad |= ok & (v > hi)
    return bad


def qc_sweep(sw, fields=None, rhohv_min=0.7, sqi_min=0.3, snr_min=0.0, dbz_min=None, zdr_min=None, zdr_max=None,
             despeckle=True, despeckle_radius=2, despeckle_min_good=10, despeckle_max_pass=0, wrap=True,
             rhohv=None, sqi=None, snr=None, dbz=None, zdr=None):
    """QC one sweep in place. Returns a dict: gates (valid gates of the reference field), removed (total),
    by (criterion -> gates it flagged, counted separately, so they can add up to more than `removed`),
    skipped (criteria that could not be applied, with the reason)."""
    from edit.despeckle import despeckle_mask, _delete_gates
    names = list(sw.fields)
    given = {"rhohv": rhohv, "sqi": sqi, "snr": snr, "dbz": dbz, "zdr": zdr}
    crit = [("rhohv", rhohv_min, None), ("sqi", sqi_min, None), ("snr", snr_min, None),
            ("dbz", dbz_min, None), ("zdr", zdr_min, zdr_max)]
    ref = find_field(names, "dbz", dbz) or (names[0] if names else None)
    shape = np.ma.getdata(sw.fields[ref]).shape
    bad = np.zeros(shape, bool)
    by, skipped = {}, {}
    for kind, lo, hi in crit:
        if lo is None and hi is None:
            continue
        f = find_field(names, kind, given[kind])
        if f is None:
            skipped[kind] = "no %s field" % (given[kind] or kind.upper())
            continue
        a = sw.fields[f]
        if np.ma.getdata(a).shape != shape:
            skipped[kind] = "%s has a different shape" % f
            continue
        fl = _flag(a, lo, hi)
        by[kind] = int(fl.sum())
        bad |= fl
    good = _valid(sw.fields[ref]) & ~bad
    refvalid = _valid(sw.fields[ref])
    gates = int(refvalid.sum())
    if despeckle:
        kept, nrem, _ = despeckle_mask(good, despeckle_radius, despeckle_min_good, despeckle_max_pass, wrap)
        by["despeckle"] = int(nrem)
        bad |= good & ~kept
    targets = [f for f in (fields or names) if f in sw.fields]
    for f in targets:
        a = sw.fields[f]
        if np.ma.getdata(a).shape == shape:
            sw.fields[f] = _delete_gates(a, np.ma.getmaskarray(a) | bad)
    removed = int((bad & refvalid).sum())
    return {"gates": gates, "removed": removed, "by": by, "skipped": skipped}


def auto_qc(vol, closed=None, **kw):
    """QC every PPI sweep of *vol* in place; returns the combined report (sums over sweeps)."""
    tot = {"gates": 0, "removed": 0, "by": {}, "skipped": {}, "sweeps": 0}
    for sw in vol.sweeps:
        if getattr(sw, "scan_type", "ppi") == "rhi" or not sw.fields:
            continue
        if closed is not None:
            kw["wrap"] = bool(closed(sw))
        r = qc_sweep(sw, **kw)
        tot["sweeps"] += 1
        tot["gates"] += r["gates"]; tot["removed"] += r["removed"]
        for k, v in r["by"].items():
            tot["by"][k] = tot["by"].get(k, 0) + v
        tot["skipped"].update(r["skipped"])
    return tot


def report_text(rep):
    """A short human-readable summary of an auto_qc report."""
    g = max(rep["gates"], 1)
    parts = ["%d of %d gates removed (%.1f%%) in %d sweep(s)" % (rep["removed"], rep["gates"], 100.0 * rep["removed"] / g, rep["sweeps"])]
    for k, v in rep["by"].items():
        parts.append("%s %d" % (k, v))
    for k, why in rep["skipped"].items():
        parts.append("%s skipped (%s)" % (k, why))
    return "; ".join(parts)


def _delete_gates_safe(a, mask):
    """*a* with the masked gates removed (a new masked array); *a* itself is not changed."""
    from edit.despeckle import _delete_gates
    return _delete_gates(a, np.ma.getmaskarray(a) | mask)
