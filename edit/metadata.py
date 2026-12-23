# SPDX-License-Identifier: GPL-2.0-only
# GURT - Copyright (C) the GURT authors.
# This program is free software; you can redistribute it and/or modify it under
# the terms of the GNU General Public License version 2 as published by the
# Free Software Foundation. It is distributed WITHOUT ANY WARRANTY; see the
# file LICENSE for details.
def set_radar_name(volume, name: str):
    """GURT-edit
    Rename the radar/site/instrument for a volume and every sweep in it.

    Mirrors ``geolocation.set_location``: validates, then stamps the new
    value onto the volume and cascades it to each sweep so downstream
    code (title bar, CfRadial/NEXRAD export, per-sweep metadata) all
    agree on the name.
    """
    name = (name or "").strip()
    if not name:
        raise ValueError("Radar name cannot be empty.")
    volume.radar_name = name
    for sw in volume.sweeps:
        sw.radar_name = name


# canonical name -> (unit shown in help, one-line meaning). Names are accepted with '-' or '_'.
HEADER_NAMES = {
    "cell-spacing": ("m", "gate spacing; the ranges become first_range + i * value (the data are not touched)"),
    "range-to-first-cell": ("m", "range of gate 0; every gate range shifts by the same amount"),
    "nyquist-velocity": ("m/s", "Nyquist velocity stored with the sweep (does not refold any data)"),
    "fixed-angle": ("deg", "the sweep's nominal elevation (PPI) or azimuth (RHI)"),
    "elevation-angle": ("deg", "set the elevation of every ray"),
    "corr-elevation": ("deg", "add an offset to the elevation of every ray"),
    "corr-azimuth": ("deg", "add an offset to the azimuth of every ray (wraps at 360)"),
    "diddle-elevation": ("", "replace every ray elevation e by 180 - e (value is ignored)"),
    "latitude": ("deg", "radar latitude"),
    "longitude": ("deg", "radar longitude"),
    "altitude": ("km", "radar altitude above mean sea level (kilometers, as in solo3)"),
}


def header_name(name):
    n = str(name).strip().lower().replace("_", "-")
    if n not in HEADER_NAMES:
        raise ValueError(f"unknown header value {name!r} (known: {', '.join(HEADER_NAMES)})")
    return n


def _set_nyquist(obj, value):
    import numpy as np
    ip = getattr(obj, "instrument_parameters", None)
    if ip is None:
        return False
    old = ip.get("nyquist_velocity") if hasattr(ip, "get") else None
    n = 1
    if old is not None:
        try:
            n = max(int(np.size(old["data"])), 1)
        except (KeyError, TypeError):
            n = 1
    ip["nyquist_velocity"] = {"data": np.full(n, float(value), dtype="float32")}
    return True


def set_header_value(volume, name, value, sweeps=None):
    """Apply one header-value change to *volume* (in place). *sweeps* is a list of 0-based sweep indices or None for all.
    Volume-level values (latitude, longitude, altitude) ignore *sweeps*. Returns the number of sweeps changed
    (1 for a volume-level value)."""
    import numpy as np
    n = header_name(name)
    value = float(value)
    if not np.isfinite(value):
        raise ValueError("header value must be a finite number")
    if n == "latitude":
        if not -90.0 <= value <= 90.0:
            raise ValueError("latitude must be between -90 and 90")
        volume.latitude = value
        return 1
    if n == "longitude":
        if not -360.0 <= value <= 360.0:
            raise ValueError("longitude must be between -360 and 360")
        volume.longitude = value
        return 1
    if n == "altitude":
        volume.altitude = value * 1000.0
        return 1
    if n == "cell-spacing" and value <= 0:
        raise ValueError("cell-spacing must be positive")
    if n == "nyquist-velocity" and value <= 0:
        raise ValueError("nyquist-velocity must be positive")
    idx = range(len(volume.sweeps)) if sweeps is None else sweeps
    done = 0
    for i in idx:
        sw = volume.sweeps[i]
        if n in ("cell-spacing", "range-to-first-cell"):
            r = np.asarray(sw.ranges, dtype="float64")
            if r.size == 0:
                continue
            if n == "cell-spacing":
                sw.ranges = (r[0] + np.arange(r.size) * value).astype(np.asarray(sw.ranges).dtype)
            else:
                sw.ranges = (r - r[0] + value).astype(np.asarray(sw.ranges).dtype)
        elif n == "nyquist-velocity":
            _set_nyquist(sw, value)
        elif n == "fixed-angle":
            sw.fixed_angle = value
        elif n == "elevation-angle":
            sw.elevation = np.full(np.shape(sw.elevation), value, dtype=np.asarray(sw.elevation).dtype)
        elif n == "corr-elevation":
            sw.elevation = ((np.asarray(sw.elevation, dtype="float64") + value) % 360.0).astype(np.asarray(sw.elevation).dtype)
        elif n == "diddle-elevation":
            sw.elevation = ((180.0 - np.asarray(sw.elevation, dtype="float64")) % 360.0).astype(np.asarray(sw.elevation).dtype)
        elif n == "corr-azimuth":
            sw.azimuth = ((np.asarray(sw.azimuth, dtype="float64") + value) % 360.0).astype(np.asarray(sw.azimuth).dtype)
        done += 1
    if n == "nyquist-velocity":
        _set_nyquist(volume, value)
    return done
