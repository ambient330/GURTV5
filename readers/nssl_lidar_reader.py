# SPDX-License-Identifier: GPL-2.0-only
# GURT - Copyright (C) the GURT authors.
# This program is free software; you can redistribute it and/or modify it under
# the terms of the GNU General Public License version 2 as published by the
# Free Software Foundation. It is distributed WITHOUT ANY WARRANTY; see the
# file LICENSE for details.
"""
readers/nssl_lidar_reader.py - NSSL CLAMPS Doppler lidar netCDF (dl*DL1.b1.*.cdf).

The file is a list of rays with a scan number (`snum`). In the continuous scan mode
(CSM) one scan sweeps a sector and comes back, e.g. azimuth 120 -> 60 -> 120; it is
split at the turnaround, so every pass of the beam is a sweep of its own, in time
order. A scan that does not come back stays one sweep.

Fields: VEL, LIDAR_SNR (dB, from the stored SNR + 1), intensity (as stored) and
backscatter. Nothing is masked: beyond the aerosol layer VEL is noise.

Sign of VEL: the files say "positive values are towards the lidar". In the CSM data
this was written for, small-scale features drift away from the lidar where the stored
velocity is positive and toward it where it is negative, so the values are used as
they are: positive = away, as for a radar.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np

from .nclock import serialized

_NEEDED = ("hour", "base_time", "range", "azimuth", "elevation", "velocity", "intensity")
MIN_RAYS = 10              # shorter passes (the odd rays at a turnaround) are dropped
NOISE_GATES = 50


def _open(path):
    import netCDF4
    nc = netCDF4.Dataset(path, "r")
    nc.set_auto_maskandscale(True)
    return nc


def _is_lidar(nc):
    v = nc.variables
    return ("sweep_start_ray_index" not in v and all(k in v for k in _NEEDED)
            and v["velocity"].ndim == 2 and v["hour"].ndim == 1
            and v["velocity"].shape == (v["hour"].shape[0], v["range"].shape[0]))


@serialized
def is_nssl_lidar(path) -> bool:
    """True for a CLAMPS lidar file (decided by its variables, not its name)."""
    try:
        with _open(path) as nc:
            return _is_lidar(nc)
    except Exception:
        return False


def _get(nc, name, dtype="float64"):
    """A variable with its missing values (-999) as NaN."""
    a = np.ma.filled(np.ma.asarray(nc.variables[name][:]).astype(dtype), np.nan)
    a[a == -999.0] = np.nan
    return a


def _site(nc, var, attr):
    """Site coordinate from the per-ray variable or the global attribute; 0 when the file has neither."""
    vals = []
    if var in nc.variables:
        vals.append(np.atleast_1d(_get(nc, var)))
    try:
        vals.append(np.atleast_1d(float(getattr(nc, attr))))
    except (AttributeError, TypeError, ValueError):
        pass
    for a in vals:
        a = a[np.isfinite(a) & (a > -900)]
        if a.size:
            return float(np.median(a))
    return 0.0


def _passes(snum, az, el):
    """[(ray indices, is_rhi)] - the passes of the beam, each scan cut where the moving angle turns around."""
    out = []
    for u in np.unique(snum[np.isfinite(snum)]):
        idx = np.flatnonzero(snum == u)
        azu = np.degrees(np.unwrap(np.radians(az[idx])))
        rhi = np.ptp(el[idx]) > max(2.0, np.ptp(azu))
        a = el[idx] if rhi else azu
        # the turnaround is the extreme farthest from where the scan started
        k = int(np.argmin(a)) if a[0] - a.min() >= a.max() - a[0] else int(np.argmax(a))
        if np.ptp(a) < 1.0:                              # a stare: no turnaround to look for
            k = len(a) - 1
        out += [(p, rhi) for p in (idx[:k + 1], idx[k + 1:])]
    return [(p, r) for p, r in out if len(p) >= MIN_RAYS]


@serialized
def read_nssl_lidar(path, RadarVolume=None, SweepData=None):
    """Read a CLAMPS lidar file into a RadarVolume."""
    if RadarVolume is None or SweepData is None:
        from gurt_core import RadarVolume, SweepData  # type: ignore[assignment]
    with _open(path) as nc:
        if not _is_lidar(nc):
            raise ValueError(f"not an NSSL lidar file: {path}")
        az, el = _get(nc, "azimuth") % 360.0, _get(nc, "elevation")
        # 'hour' (UTC hours of the day) is finer than the whole seconds of time_offset
        sec = _get(nc, "hour") * 3600.0
        with np.errstate(invalid="ignore"):
            sec += 86400.0 * np.r_[0, np.cumsum(np.diff(sec) < -43200.0)]          # past midnight
        base = float(np.ma.filled(nc.variables["base_time"][...], np.nan))
        day0 = base - base % 86400.0
        snum = _get(nc, "snum") if "snum" in nc.variables else np.zeros(len(az))
        snum[~(np.isfinite(az) & np.isfinite(el) & np.isfinite(sec))] = np.nan
        ranges = (_get(nc, "range") * 1000.0).astype("float32")                     # km -> m

        vel = _get(nc, "velocity", "float32")
        inten = _get(nc, "intensity", "float32")
        with np.errstate(invalid="ignore", divide="ignore"):
            snr = 10.0 * np.log10(np.where(inten > 1.0, inten - 1.0, np.nan))
        data = {"VEL": vel, "LIDAR_SNR": snr.astype("float32"), "intensity": inten}
        if "backscatter" in nc.variables:
            data["backscatter"] = _get(nc, "backscatter", "float32")

        vol = RadarVolume()
        name = str(getattr(nc, "System", "") or "")
        vol.radar_name = "CLAMPS" if "CLAMPS" in name.upper() else "NSSL lidar"
        vol.latitude = _site(nc, "lat", "Site_latitude")
        vol.longitude = _site(nc, "lon", "Site_longitude")
        vol.altitude = _site(nc, "alt", "Site_altitude")

    # The noise of the far gates fills the whole Nyquist interval, so its limits are the Nyquist velocity
    # (which the file does not give).
    vol.instrument_parameters = {}
    noise = np.abs(vel[:, -NOISE_GATES:])
    if noise.size and np.isfinite(noise).any():
        top, mid = float(np.nanmax(noise)), float(np.nanmedian(noise))
        if mid > 0.35 * top:
            vol.instrument_parameters["nyquist_velocity"] = {"data": np.array([top], dtype="float32")}

    passes = _passes(snum, az, el)
    if not passes:
        raise ValueError(f"no scans found in the lidar file: {path}")
    passes.sort(key=lambda p: sec[p[0]].min())
    epoch = datetime(1970, 1, 1)
    for idx, rhi in passes:
        idx = idx[np.argsort(sec[idx], kind="stable")]
        sw = SweepData()
        sw.radar_name = vol.radar_name
        sw.scan_type = "rhi" if rhi else "ppi"
        sw.fixed_angle = float(np.median(az[idx] if rhi else el[idx]))
        sw.azimuth, sw.elevation = az[idx].astype("float32"), el[idx].astype("float32")
        sw.ranges = ranges
        sw.ray_time = day0 + sec[idx]                    # unix seconds
        sw.scan_time = epoch + timedelta(seconds=float(sw.ray_time[0]))
        for f, a in data.items():
            sw.fields[f] = np.ma.masked_invalid(a[idx], copy=False)
        vol.sweeps.append(sw)
    vol.field_names = list(data)
    vol.scan_time = vol.sweeps[0].scan_time
    return vol
