# SPDX-License-Identifier: GPL-2.0-only
# GURT - Copyright (C) the GURT authors.
# This program is free software; you can redistribute it and/or modify it under
# the terms of the GNU General Public License version 2 as published by the
# Free Software Foundation. It is distributed WITHOUT ANY WARRANTY; see the
"""GURT-edit: Multi-condition clutter mask, after the solo3 bad-flag commands (set-bad-flags / and-bad-flags / or-bad-flags,
then assert-bad-flags): several tests on one or more fields are combined with AND or OR, and the gates that pass are
deleted from the chosen field(s).

A condition is {"by": field, "condition": symbol, "value": x, "value2": y} with the same symbols as GateFilter
(<, <=, >, >=, ==, !=, between, outside, nan). A gate where a tested field has no data does not match (except for
the "nan" test), so a missing reflectivity never causes a velocity gate to be deleted, as in solo3.
"""

import numpy as np

SYMBOLS = {
    "<": "Less than (<)", "<=": "Less than or equal (<=)",
    ">": "Greater than (>)", ">=": "Greater than or equal (>=)",
    "==": "Equal to (==)", "!=": "Not equal to (!=)",
    "between": "Between (inclusive)", "outside": "Outside range", "nan": "Is NaN / missing",
}


def condition_mask(sweep, c):
    """Boolean (rays x gates) mask of the gates where condition *c* holds on *sweep*."""
    from edit.gatefilter import build_filter
    by = c["by"]
    if by not in sweep.fields:
        raise ValueError(f"field '{by}' is not in this sweep")
    sym = c["condition"]
    if sym not in SYMBOLS:
        raise ValueError(f"unknown condition '{sym}'")
    gf = build_filter(sweep, by, SYMBOLS[sym], float(c.get("value", 0.0)), float(c.get("value2", 0.0)))
    m = np.asarray(gf._excluded, dtype=bool).copy()
    if sym != "nan":                                    # no data is never a match (it is no evidence of clutter)
        v = np.ma.filled(sweep.fields[by], np.nan)
        m &= np.isfinite(v)
    return m


def clutter_mask(sweep, conditions, combine="and", region=None):
    """AND / OR of all *conditions*, optionally limited to *region* (boolean mask)."""
    if not conditions:
        raise ValueError("at least one condition is needed")
    if combine not in ("and", "or"):
        raise ValueError("combine must be 'and' or 'or'")
    out = None
    for c in conditions:
        m = condition_mask(sweep, c)
        out = m if out is None else ((out & m) if combine == "and" else (out | m))
    if region is not None:
        out = out & region
    return out


def apply_mask(data, mask):
    """Delete the masked gates from *data*. Returns (new masked array, number of gates deleted)."""
    vals = np.ma.filled(data, np.nan).astype("float32", copy=True)
    n = int(np.count_nonzero(mask & np.isfinite(vals)))
    vals[mask] = np.nan
    return np.ma.masked_invalid(vals), n


def _find(names, candidates):
    low = {n.lower(): n for n in names}
    for c in candidates:
        if c.lower() in low:
            return low[c.lower()]
    return None


def ground_clutter_preset(field_names):
    """solo3's documented clutter recipe: velocity within +/-1 m/s AND reflectivity above 35 dBZ.
    Returns (conditions, targets) using the first velocity and reflectivity fields found, or raises ValueError."""
    vel = _find(field_names, ("VEL", "VR", "V", "VELOCITY", "VE", "VC", "VM", "VRAD"))
    dbz = _find(field_names, ("DBZ", "DZ", "REF", "REFLECTIVITY", "DBZH", "Z"))
    if vel is None or dbz is None:
        raise ValueError("needs a velocity field (VEL / VR / V) and a reflectivity field (DBZ / DZ / REF)")
    return ([{"by": vel, "condition": "between", "value": -1.0, "value2": 1.0},
             {"by": dbz, "condition": ">=", "value": 35.0, "value2": 0.0}], [vel, dbz])
