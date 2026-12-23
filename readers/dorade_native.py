# SPDX-License-Identifier: GPL-2.0-only
# GURT - Copyright (C) the GURT authors.
# This program is free software; you can redistribute it and/or modify it under
# the terms of the GNU General Public License version 2 as published by the
# Free Software Foundation. It is distributed WITHOUT ANY WARRANTY; see the
# file LICENSE for details.
"""DORADE loader backed by libgurt's C parser (libgurt/src/dorade.c).

load_dorade_native(path, RadarVolume, SweepData, sane_altitude_m) builds the same RadarVolume as
gurt_core._load_dorade does from readers/dorade_reader.py, and returns None whenever the C parser is missing
or declines the file (HRD compression, unknown block ids, odd sizes ...), so the caller can use the Python
reader.  tests/test_dorade_native.py checks the two against each other.
"""
import datetime
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_MODES = {0: "Cal", 1: "PPI", 2: "Coplane", 3: "RHI", 4: "Vertical", 5: "Target", 6: "Manual", 7: "Idle", 8: "PPI"}


STATUS = {"reason": None}      # why the last load_dorade_native() call returned None (None = it did not)


def _native():
    for d in (os.path.join(_HERE, "..", "libgurt", "python"), os.path.join(_HERE, "..", "..", "libgurt", "python")):
        if os.path.isdir(d) and d not in sys.path:
            sys.path.append(d)
    try:
        import gurt_native
        if gurt_native.has_dorade():
            return gurt_native
        p, err, _found = gurt_native.status()
        STATUS["reason"] = ("libgurt has no DORADE parser (" + str(p) + "): rebuild it") if p else \
            ("libgurt not loaded: " + str(err))
        return None
    except Exception as e:
        STATUS["reason"] = "could not import gurt_native: %s: %s" % (type(e).__name__, e)
        return None


class _Shim:
    """What the rest of GURT reads from DoradeFile (detect_stagger_nyquist)."""


def load_dorade_native(path, RadarVolume, SweepData, sane_altitude_m):
    STATUS["reason"] = None
    if os.environ.get("GURT_NO_NATIVE"):
        STATUS["reason"] = "GURT_NO_NATIVE is set"
        return None
    gn = _native()
    if gn is None:
        return None
    with open(path, "rb") as fh:
        raw = fh.read()
    try:
        d = gn.dorade_decode(raw)
    except ValueError as e:
        STATUS["reason"] = "the C parser declined this file (%s); Python read it" % e
        return None
    inf = d["info"]
    if inf["nrays"] <= 0 or inf["nparams"] <= 0 or inf["ngates"] <= 0:
        STATUS["reason"] = "the C parser found no rays, fields or gates in this file"
        return None
    nr, ng = inf["nrays"], inf["ngates"]
    has_radd = bool(inf["has_radd"])

    df = _Shim()
    df.instrument_name = inf["radar_name"].decode(errors="ignore").strip("\x00").strip() if has_radd else "Unknown"
    df.sweep_start_time = (datetime.datetime.fromtimestamp(inf["start_time"], tz=datetime.timezone.utc)
                           .replace(tzinfo=None)) if inf["has_sswb"] else None
    df.lat = float(inf["radar_lat"]) if has_radd else 0.0
    df.lon = float(inf["radar_lon"]) if has_radd else 0.0
    df.alt = float(inf["radar_alt_km"]) * 1000 if has_radd else 0.0
    df.frequency = float(inf["freq1"]) if has_radd else 0.0
    df.nyquist_velocity = float(inf["eff_unamb_vel"]) if has_radd else 0.0
    df._radd_num_freq = inf["num_freq_trans"]
    df._radd_num_ipps = inf["num_ipps_trans"]
    for i in range(1, 6):
        setattr(df, "_radd_prt%d" % i, float(inf["prt%d" % i]) if has_radd else 0.0)
    df.sweep_mode = _MODES.get(inf["scan_mode"], "PPI") if has_radd else "PPI"
    df.fixed_angle = float(inf["fixed_angle"]) if inf["has_swib"] else 0.0

    vol = RadarVolume()
    vol.radar_name = df.instrument_name
    vol.scan_time = df.sweep_start_time
    vol.latitude = float(df.lat or 0.0)
    vol.longitude = float(df.lon or 0.0)
    vol.altitude = sane_altitude_m(df.alt or 0.0)
    names = [p[0].decode("ascii") for p in d["params"]]
    # duplicate names collapse in the Python reader (last block wins, first position); do the same
    order = list(dict.fromkeys(names))
    last = {n: i for i, n in enumerate(names)}
    vol.field_names = order
    vol.instrument_parameters = {}
    freq_ghz = float(df.frequency or 0.0)
    if np.isfinite(freq_ghz) and freq_ghz > 0.0:
        vol.instrument_parameters["frequency"] = {"data": np.array([freq_ghz * 1.0e9], dtype="float64")}
    nyq = float(df.nyquist_velocity or 0.0)
    if np.isfinite(nyq) and nyq > 0.0:
        vol.instrument_parameters["nyquist_velocity"] = {"data": np.array([nyq], dtype="float32")}
    p1_ms, p2_ms = float(df._radd_prt1 or 0.0), float(df._radd_prt2 or 0.0)
    if p1_ms > 0.0:
        ps_ = p1_ms / 1000.0
        vol.instrument_parameters["prt"] = {"data": np.array([ps_], dtype="float64")}
        if p2_ms > 0.0:
            pl_ = p2_ms / 1000.0
            ps, pl = sorted((ps_, pl_))
            vol.instrument_parameters["prt"] = {"data": np.array([ps], dtype="float64")}
            if int(df._radd_num_ipps or 1) >= 2 and pl > 0.0:
                vol.instrument_parameters["prt_ratio"] = {"data": np.array([ps / pl], dtype="float64")}

    sw = SweepData()
    sw.radar_name = vol.radar_name
    sw.scan_time = vol.scan_time
    sw.fixed_angle = df.fixed_angle
    sw.scan_type = "rhi" if str(df.sweep_mode or "PPI").upper() == "RHI" else "ppi"
    r0, spacing = (inf["p_r0"], inf["p_spacing"]) if inf["first_has_range"] else (inf["celv0"], None)
    if inf["first_has_range"]:
        r0 = float(r0); spacing = float(spacing)
    else:
        r0 = float(inf["celv0"]); spacing = float(np.float32(inf["celv1"]) - np.float32(inf["celv0"]))
    sw.ranges = r0 + np.arange(ng, dtype="float32") * spacing
    sw.azimuth = d["az"].copy()
    sw.elevation = d["el"].copy()

    if d["has_asib"].all():
        a = d["asib"]
        ew, ns, vz, hd = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
        ok = all(np.all(np.isfinite(v)) and np.all(np.abs(v) < 400) for v in (ew, ns, vz))
        if ok and np.nanmax(np.abs(ew)) + np.nanmax(np.abs(ns)) > 0:
            sw.platform = {"ew": ew.copy(), "ns": ns.copy(), "vert": vz.copy(), "heading": hd.copy()}

    t = d["jd"].astype("float64") * 86400.0 + d["tod"]
    t = t - t[0]
    if len(t) > 1 and np.all(np.isfinite(t)) and np.all(np.diff(t) >= 0) and t[-1] > 0:
        sw.ray_time = t

    for n in order:
        arr, m = d["fields"][d["params"][last[n]][0]]
        sw.fields[n] = np.ma.MaskedArray(arr, mask=m)
    vol.sweeps = [sw]
    sw.instrument_parameters = dict(vol.instrument_parameters)
    vol._dorade_file = df
    return vol
