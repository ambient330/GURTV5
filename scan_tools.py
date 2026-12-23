# SPDX-License-Identifier: GPL-2.0-only
# GURT - Copyright (C) the GURT authors.
# This program is free software; you can redistribute it and/or modify it under
# the terms of the GNU General Public License version 2 as published by the
# Free Software Foundation. It is distributed WITHOUT ANY WARRANTY; see the
# file LICENSE for details.
"""Helpers for building the inputs of `gurt_cli oban`:

  filelist  - list the radar files of a folder into a text file (one path per line) that other commands read
              with @list.txt
  motion    - translation speed u, v (m/s) and per-scan centers from a vortex detections CSV (the one saved from
              the GURT results window), for oban's --motion / --follow
"""
import csv
import glob as _glob
import math
import os
import re
import sys
from datetime import datetime, timezone

import numpy as np

FILE_EXTENSIONS = ('.nc', '.h5', '.buf', '.raw', '.gz', '_V06', '.msg31', '.0', '.ar2v', '.RAW', '.HDF5', '.hdf5')
DORADE_PREFIXES = ("swp.",)


def list_radar_files(folder, pattern=None, recursive=False, sort="name"):
    """Radar files in a folder (recognized by extension / DORADE sweepfile name, or by `pattern`, a glob).
    sort: "name" or "time" (reads each file's scan time)."""
    if not os.path.isdir(folder):
        raise ValueError(f"{folder} is not a folder")
    out = []
    walker = os.walk(folder) if recursive else [(folder, [], sorted(os.listdir(folder)))]
    for root, _, names in walker:
        for f in sorted(names):
            p = os.path.join(root, f)
            if not os.path.isfile(p):
                continue
            if pattern:
                import fnmatch
                ok = fnmatch.fnmatch(f, pattern)
            else:
                ok = any(f.lower().endswith(e.lower()) for e in FILE_EXTENSIONS) or f.lower().startswith(DORADE_PREFIXES)
                if not ok and f.lower().endswith(".cdf"):
                    from readers import is_nssl_lidar
                    ok = is_nssl_lidar(p)
            if ok:
                out.append(p)
    if sort == "time":
        out = [p for _, p in sorted(((_scan_time(p) or datetime.max.replace(tzinfo=timezone.utc), p) for p in out),
                                    key=lambda r: (r[0], r[1]))]
    return out


def _scan_time(path):
    from gurt_core import load_radar_file
    try:
        vol = load_radar_file(path)
        st = vol.sweeps[0].scan_time or vol.scan_time
        if st is not None and st.tzinfo is None:
            st = st.replace(tzinfo=timezone.utc)
        return st
    except Exception:
        return None


def write_file_list(paths, out_path, times=False, absolute=True):
    """Write one path per line (with `times`, a tab and the scan time in ISO-8601 UTC)."""
    base = os.path.dirname(os.path.abspath(out_path))
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("# GURT file list: one path per line; read it with @" + os.path.basename(out_path) + "\n")
        for p in paths:
            q = os.path.abspath(p) if absolute else os.path.relpath(p, base)
            if times:
                st = _scan_time(p)
                q += "\t" + (st.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ") if st else "")
            f.write(q + "\n")
    return len(paths)


def fix_path(p):
    """On Windows, turn a WSL path (/mnt/c/users/...) into C:\\users\\...; other paths are returned unchanged."""
    m = re.match(r"^/mnt/([a-zA-Z])/(.*)$", str(p))
    if m and os.name == "nt":
        return m.group(1).upper() + ":\\" + m.group(2).replace("/", "\\")
    return p


def read_file_list(path):
    """Paths from a list file: blank lines and # comments skipped, text after a tab ignored, relative paths are
    taken relative to the list file."""
    path = fix_path(path)
    base = os.path.dirname(os.path.abspath(path))
    out = []
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            s = line.rstrip("\r\n").split("\t")[0].strip().strip('"')
            if not s or s.startswith("#"):
                continue
            s = fix_path(s)
            out.append(s if os.path.isabs(s) else os.path.join(base, s))
    return out


def expand_inputs(items):
    """Files from a mix of paths, glob patterns and @list.txt entries (a folder = its radar files, by name)."""
    out = []
    for it in items:
        it = fix_path(it)
        if it.startswith("@"):
            out += read_file_list(it[1:])
        elif os.path.isfile(it) and it.lower().endswith((".txt", ".lst", ".list")):
            out += read_file_list(it)             # a file list given without the @
        elif os.path.isdir(it):
            out += list_radar_files(it)
        else:
            hits = sorted(_glob.glob(it))
            out += hits if hits else [it]
    return out


def _num(r, k):
    try:
        return float(r.get(k, ""))
    except (TypeError, ValueError):
        return float("nan")


def read_track(path, track_id=None):
    """Detections CSV -> dict(t unix s, lat, lon, track id) of one track, sorted by time. With several tracks and
    no track_id, the one with the most rows is used (the id is returned)."""
    rows = []
    with open(fix_path(path), newline="", encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            rows.append((str(r.get("Track", "")).strip(), _num(r, "UnixEpochTime(s)"), _num(r, "GateLat(deg)"),
                         _num(r, "GateLon(deg)")))
    rows = [r for r in rows if np.isfinite(r[1]) and np.isfinite(r[2]) and np.isfinite(r[3])]
    if not rows:
        raise ValueError(f"{path}: no rows with UnixEpochTime(s), GateLat(deg) and GateLon(deg) - is this a GURT detections CSV?")
    ids = {}
    for r in rows:
        ids[r[0]] = ids.get(r[0], 0) + 1
    if track_id is None:
        track_id = max(ids, key=ids.get)
    elif str(track_id) not in ids:
        raise ValueError(f"{path}: no track {track_id!r}; tracks present: {', '.join(sorted(ids))}")
    sel = sorted((r for r in rows if r[0] == str(track_id)), key=lambda r: r[1])
    # several detections at one time (one per elevation): keep the mean position
    t = np.array([r[1] for r in sel]); la = np.array([r[2] for r in sel]); lo = np.array([r[3] for r in sel])
    ut, inv = np.unique(np.round(t, 3), return_inverse=True)
    n = np.bincount(inv)
    return {"t": ut, "lat": np.bincount(inv, la) / n, "lon": np.bincount(inv, lo) / n, "id": str(track_id),
            "tracks": ids}


def to_xy_km(lat, lon, radar_lat, radar_lon):
    """km east / north of the radar (great-circle bearing and distance, as the rest of GURT)."""
    from dreader_detect import calc_greatcirc
    x, y = [], []
    for a, b in zip(np.atleast_1d(lat), np.atleast_1d(lon)):
        d, brg = calc_greatcirc(float(radar_lat), float(radar_lon), float(a), float(b))
        x.append(d / 1000.0 * math.sin(math.radians(brg)))
        y.append(d / 1000.0 * math.cos(math.radians(brg)))
    return np.array(x), np.array(y)


def fit_motion(t, x_km, y_km):
    """Straight-line least-squares motion: dict(u, v (m/s), speed, dir_from (deg), rms_m, n, span_s)."""
    t = np.asarray(t, float)
    if len(t) < 2 or np.ptp(t) <= 0:
        raise ValueError("need at least two track positions at different times to get a motion")
    tt = t - t.mean()
    u, bx = np.polyfit(tt, np.asarray(x_km) * 1000.0, 1)
    v, by = np.polyfit(tt, np.asarray(y_km) * 1000.0, 1)
    res = np.hypot(np.asarray(x_km) * 1000.0 - (u * tt + bx), np.asarray(y_km) * 1000.0 - (v * tt + by))
    sp = math.hypot(u, v)
    return {"u": float(u), "v": float(v), "speed": sp, "dir_from": float((math.degrees(math.atan2(-u, -v))) % 360.0),
            "rms_m": float(np.sqrt(np.mean(res ** 2))), "n": int(len(t)), "span_s": float(np.ptp(t))}


def point_velocities(t, x_km, y_km):
    """Per-position (u, v) in m/s from the neighboring positions (one-sided at the ends)."""
    n = len(t)
    u, v = np.full(n, np.nan), np.full(n, np.nan)
    for k in range(n):
        a, b = max(k - 1, 0), min(k + 1, n - 1)
        dt = t[b] - t[a]
        if dt > 0:
            u[k] = (x_km[b] - x_km[a]) * 1000.0 / dt
            v[k] = (y_km[b] - y_km[a]) * 1000.0 / dt
    return u, v


def centers_at(times, t, x_km, y_km):
    """Track center (x, y km) at each time, linearly interpolated (held at the ends)."""
    return list(zip(np.interp(times, t, x_km), np.interp(times, t, y_km)))


def parse_time(s):
    s = s.strip()
    try:
        return float(s)
    except ValueError:
        d = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if d.tzinfo is None:
            d = d.replace(tzinfo=timezone.utc)
        return d.timestamp()


def radar_position(args_radar, radar_file):
    if args_radar:
        la, lo = (float(v) for v in args_radar.split(","))
        return la, lo
    if radar_file:
        from gurt_core import load_radar_file
        v = load_radar_file(radar_file)
        return float(v.latitude), float(v.longitude)
    raise ValueError("give the radar position: --radar LAT,LON or --radar-file FILE")


def add_filelist_arguments(p):
    p.add_argument("folder")
    p.add_argument("-o", "--output", help="write the list to this .txt file (default: print it)")
    p.add_argument("--glob", help="only names matching this pattern, e.g. 'swp.*' or '*.nc' (default: known radar file types)")
    p.add_argument("-r", "--recursive", action="store_true", help="include sub-folders")
    p.add_argument("--sort", choices=["name", "time"], default="name", help="order by file name (default) or by scan time (reads every file)")
    p.add_argument("--times", action="store_true", help="add a tab and each file's scan time (reads every file)")
    p.add_argument("--relative", action="store_true", help="relative paths (relative to the list file) instead of absolute")


def run_filelist(a):
    files = list_radar_files(a.folder, a.glob, a.recursive, a.sort)
    if not files:
        raise SystemExit(f"no radar files found in {a.folder}")
    if a.output:
        write_file_list(files, a.output, a.times, not a.relative)
        print(f"{len(files)} file(s) -> {a.output}   (use it as @{a.output})")
    else:
        for p in files:
            print(os.path.abspath(p))
    return 0


def add_motion_arguments(p):
    p.add_argument("detections", help="detections CSV saved from the GURT results window (Save CSV)")
    p.add_argument("--radar", help="radar position LAT,LON")
    p.add_argument("--radar-file", help="a radar file of that radar (position is read from it)")
    p.add_argument("--track-id", help="which track (default: the one with the most detections)")
    p.add_argument("--from", dest="t_from", help="only positions after this time (ISO UTC like 2013-05-31T23:25:55, or unix seconds)")
    p.add_argument("--to", dest="t_to", help="only positions before this time")
    p.add_argument("-o", "--output", help="write time, x_km, y_km, u, v of every position to this CSV")


def run_motion(a):
    la, lo = radar_position(a.radar, a.radar_file)
    tr = read_track(a.detections, a.track_id)
    t, x, y = tr["t"], *to_xy_km(tr["lat"], tr["lon"], la, lo)
    keep = np.ones(len(t), bool)
    if a.t_from:
        keep &= t >= parse_time(a.t_from)
    if a.t_to:
        keep &= t <= parse_time(a.t_to)
    if keep.sum() < 2:
        raise SystemExit(f"only {int(keep.sum())} track position(s) in that time range; need two")
    t, x, y = t[keep], x[keep], y[keep]
    m = fit_motion(t, x, y)
    iso = lambda s: datetime.fromtimestamp(s, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    print(f"track {tr['id']}: {m['n']} positions, {iso(t[0])} .. {iso(t[-1])} ({m['span_s']:.0f} s)")
    if len(tr["tracks"]) > 1:
        print("tracks in the file: " + ", ".join(f"{k} ({v})" for k, v in sorted(tr["tracks"].items())))
    print(f"center at start x={x[0]:.3f} km, y={y[0]:.3f} km;  at end x={x[-1]:.3f} km, y={y[-1]:.3f} km (km east / north of the radar)")
    print(f"motion u = {m['u']:.2f} m/s (east), v = {m['v']:.2f} m/s (north); speed {m['speed']:.2f} m/s, "
          f"moving toward {(m['dir_from'] + 180) % 360:.0f} deg (from {m['dir_from']:.0f} deg); fit rms {m['rms_m']:.0f} m")
    print(f"for oban:  --motion {m['u']:.2f},{m['v']:.2f}")
    if a.output:
        u, v = point_velocities(t, x, y)
        with open(a.output, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["UnixEpochTime(s)", "Time", "x_km", "y_km", "u_ms", "v_ms"])
            for k in range(len(t)):
                w.writerow([f"{t[k]:.3f}", iso(t[k]), f"{x[k]:.4f}", f"{y[k]:.4f}", f"{u[k]:.3f}", f"{v[k]:.3f}"])
        print("wrote", a.output)
    return 0
