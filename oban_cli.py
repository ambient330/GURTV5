# SPDX-License-Identifier: GPL-2.0-only
# GURT - Copyright (C) the GURT authors.
# This program is free software; you can redistribute it and/or modify it under
# the terms of the GNU General Public License version 2 as published by the
# Free Software Foundation. It is distributed WITHOUT ANY WARRANTY; see the
# file LICENSE for details.
"""gurt_cli oban: objective analysis (Barnes / Cressman) of one radar sweep per file, with optional time
averaging and time interpolation across a series of scans (Snyder & Bluestein 2014 style 2-s mean VR)."""
import glob
import os
import sys

import numpy as np

EXAMPLE = """examples:
  # analyze each file's sweep 0 on a 15 m grid around (x, y) = (4.0, 1.5) km of the radar, two-pass Barnes
  gurt_cli oban scans/*.nc --field VEL --dx 15 --center 4.0,1.5 --half-km 1.5 -o oban_out
  # 2-s mean VR from consecutive scans 2 s apart (Snyder & Bluestein 2014, Fig. 10): one output per scan pair
  gurt_cli oban scans/*.nc --field VEL --dx 15 --center 4.0,1.5 --half-km 1.5 --step 2 --window 2 -o oban_out
  # the file names from a list written by `gurt_cli filelist`, and the motion from a vortex track
  gurt_cli filelist scans -o scans.txt
  gurt_cli oban @scans.txt --field VEL --track vortex_detections.csv --half-km 1.5 --step 2 --window 2
  # scans 7 s apart -> values every 2 s, scans carried by the tornado motion (u, v in m/s); check it first
  gurt_cli oban scans/*.nc --field VEL --step 2 --motion 12,5 --center 4,1.5 --half-km 1.5 --validate
"""


def _allow_negative_lists(p):
    """argparse treats '-60,60' (a value for --vlim / --motion / --center) as an option; let it through."""
    import re
    p._negative_number_matcher = re.compile(r"^-\d*\.?\d+(,-?\d*\.?\d+)*$")


def add_arguments(p):
    _allow_negative_lists(p)
    p.formatter_class = __import__("argparse").RawDescriptionHelpFormatter
    p.epilog = EXAMPLE
    p.add_argument("files", nargs="+", help="radar files, glob patterns, a folder, or @list.txt (see `gurt_cli filelist`); one sweep per scan")
    p.add_argument("--field", required=True)
    p.add_argument("--sweep", type=int, default=0, help="sweep index within each file (default 0)")
    p.add_argument("--method", choices=["barnes", "cressman"], default="barnes")
    p.add_argument("--kappa", type=float, default=None,
                   help="Barnes smoothing parameter km^2 (Snyder & Bluestein used 0.0097); Cressman radius km. Default: from data spacing")
    p.add_argument("--gamma", type=float, default=0.3, help="convergence factor, passes after the first use kappa*gamma^(n-1)")
    p.add_argument("--passes", type=int, default=2)
    p.add_argument("--dx", type=float, default=None, help="grid spacing in meters (default 0.6 x gate spacing)")
    p.add_argument("--center", help="x,y km east,north of the radar: center of the analysis window")
    p.add_argument("--half-km", type=float, default=None, help="half-width of the window (needs --center)")
    p.add_argument("--min-range", type=float, default=0.0, help="ignore gates closer than this (km)")
    p.add_argument("--min-sum", type=float, default=0.1, help="minimum sum of weights for a valid grid point")
    p.add_argument("--min-count", type=int, default=1, help="minimum number of gates for a valid grid point")
    p.add_argument("--motion", help="u,v m/s: carry each scan to the target time with this motion (frozen field)")
    p.add_argument("--track", help="vortex detections CSV (GURT results window, Save CSV): gives the window center and, unless "
                                   "--motion is given, the motion (straight-line fit over the scans' time span)")
    p.add_argument("--track-id", help="track to use in --track (default: the one with most detections)")
    p.add_argument("--follow", action="store_true",
                   help="with --track: move each scan so the vortex center lands where the track puts it at the target time, "
                        "instead of one constant --motion")
    p.add_argument("--paper-gap", type=float, default=5.0,
                   help="--paper N>1: skip groups whose scans are more than this many seconds apart (default 5; 0 = no limit)")
    p.add_argument("--mask", action="append", metavar="FIELD<VALUE",
                   help="drop gates of --field where another field passes this test, e.g. --mask NCP<0.2 or --mask STD>13 "
                        "(operators < <= > >=; repeat for several). A gate where the tested field is missing is dropped too")
    p.add_argument("--paper", type=int, nargs="?", const=2, default=None, metavar="N",
                   help="Snyder & Bluestein (2014) averaging: analyze each scan by itself and average N consecutive analyzes "
                        "(default N=2, the '2-s mean'; 3 gives the '4-s mean'). No motion correction, no interpolation; "
                        "prints the raw, single-scan and averaged maxima so the loss at each step is visible")
    p.add_argument("--follow-km", type=float, default=None,
                   help="only gates within this radius of the vortex center (then a cosine fade over the same distance) are carried "
                        "with the motion; the background stays put. Default 1.0 with --track; 0 = carry the whole field")
    p.add_argument("--no-fixed-footprint", action="store_true",
                   help="let the edge of the scanned sector move with the motion (default: keep the footprint of the real scans)")
    p.add_argument("--radar2", action="append", metavar="FILES",
                   help="dual-Doppler: the second radar's files (glob, folder or @list.txt; repeat the option to add more). "
                        "Both radars are analyzed on the same grid and times and the horizontal wind is solved from the two radial "
                        "velocities (implies --retrieve dual; needs --center or --track; the second radar's position is read from its files)")
    p.add_argument("--pairs", action="store_true",
                   help="dual-Doppler: one wind per radar-1 scan that has a radar-2 scan within --max-dt (default 5 s); no interpolation "
                        "between scans (radar 2's nearest scan is carried to the time by --motion/--track). Replaces --step/--times. "
                        "Writes DUALDOP_pairs.csv")
    p.add_argument("--max-dt", type=float, default=None, metavar="S",
                   help="dual-Doppler: only target times with a real scan of each radar within S seconds (default: no limit; 5 with --pairs)")
    p.add_argument("--max-speed", type=float, default=None, metavar="M/S",
                   help="retrievals: blank the wind where the speed is above this")
    p.add_argument("--despike", type=float, default=None, metavar="M/S",
                   help="retrievals: blank points whose speed differs from the median over --despike-frames neighboring times by more than this")
    p.add_argument("--despike-frames", type=int, default=5, metavar="N", help="--despike: number of times in the median (default 5)")
    p.add_argument("--peak-radius", type=float, default=None, metavar="KM",
                   help="retrievals: the wind-speed maxima (WSPD_OBAN_maxwind.csv and the printed peak) only search within this distance of the vortex center")
    p.add_argument("--field2", default=None, help="--radar2: the velocity field's name in the second radar's files (default: same as --field)")
    p.add_argument("--sweep2", type=int, default=None, help="--radar2: sweep index in its files (default: same as --sweep)")
    p.add_argument("--min-bba", type=float, default=30.0, metavar="DEG",
                   help="dual-Doppler: leave empty where the angle between the two beams is under this or over 180 minus it (default 30)")
    p.add_argument("--opaws-dir", metavar="DIR", help="--retrieve opaws: the folder with your compiled OPAWS `oban` and `dualdop` "
                   "(or set OPAWS_DIR); the netCDF `ncgen` tool must be on the PATH")
    p.add_argument("--opaws-method", type=int, choices=[1, 2, 3], default=1, help="--retrieve opaws: dualdop synthesis, 1 upward integration "
                   "(default), 2 O'Brien, 3 Sperow")
    p.add_argument("--opaws-z", type=float, default=None, metavar="KM", help="--retrieve opaws: height (km above the first radar) of the one "
                   "grid level (default: between the two beams at the middle of the window)")
    p.add_argument("--opaws-vsp", type=float, default=None, metavar="KM2", help="--retrieve opaws: vertical Barnes smoothing parameter "
                   "(default: at least 0.01, wider if the beams are far apart in height)")
    p.add_argument("--opaws-maxel", type=float, default=50.0, metavar="DEG", help="--retrieve opaws: largest elevation angle used (default 50)")
    p.add_argument("--opaws-keep", metavar="DIR", help="--retrieve opaws: keep OPAWS' working files (inputs, logs, netCDF) in this folder")
    p.add_argument("--retrieve", choices=["tangential", "variational", "dual", "opaws"],
                   help="also estimate the wind; writes WSPD, VT, U and V stacks. dual: the horizontal wind from two radars "
                        "(--radar2), no vortex model needed. opaws: the same two-radar wind from the OPAWS programs you built "
                        "(--radar2, --opaws-dir). tangential: the motion plus a "
                        "purely tangential vortex about the track/--center (no radial flow; leaves a gap along the line through the "
                        "center). variational: streamfunction and velocity potential fitted to the radial velocity in the "
                        "vortex-following frame with vortex-shaped background covariances (after Xu, Wei and Nai, AMS 2014 poster "
                        "P849); fills that gap and includes radial flow; also writes VRAD")
    p.add_argument("--rmw", type=float, default=None, metavar="M",
                   help="variational: radius of maximum wind in meters (default: half the distance between the strongest inbound "
                        "and outbound values near the center)")
    p.add_argument("--ret-radius", type=float, default=None, metavar="KM",
                   help="variational: analysis radius about the vortex in km (default: 5 x radius of maximum wind, at least 1 km)")
    p.add_argument("--corr-rho", type=float, default=1.0,
                   help="variational: background correlation length in the radial coordinate, in units of the radius of maximum wind (default 1.0)")
    p.add_argument("--corr-phi", type=float, default=3.0,
                   help="variational: background correlation length around the vortex in radians (default 3.0; shorter fits noise)")
    p.add_argument("--obs-error", type=float, default=2.0, metavar="M/S",
                   help="variational: radial-velocity error assumed for the analyzed field (default 2)")
    p.add_argument("--chi-ratio", type=float, default=0.5,
                   help="variational: background spread of the velocity potential relative to the streamfunction (default 0.5)")
    p.add_argument("--cos-min", type=float, default=0.3,
                   help="--retrieve: skip points where the beam is within acos(this) of perpendicular to the flow (default 0.3)")
    _add_vector_args(p, False)
    p.add_argument("--maxwind", default="1,2,3,5",
                   help="averaging windows in seconds for the maximum-mean-wind table (default 1,2,3,5; needs --step finer than the window)")
    p.add_argument("--times", help="target times in seconds after the first scan, comma separated")
    p.add_argument("--step", type=float, help="target times every STEP seconds from the first to the last scan")
    p.add_argument("--window", type=float, default=0.0, help="mean over this many seconds centered on each target time")
    p.add_argument("--validate", action="store_true", help="leave-one-out test of the interpolation, then exit")
    p.add_argument("--plots", action="store_true", help="also write GURT-style plots (series, panels, map) and a stats CSV; "
                                                       "with --validate, a scatter and a difference map per scan")
    p.add_argument("--plot-format", choices=["png", "pdf", "svg"], default="png")
    p.add_argument("--gif", action="store_true", help="with --plots (or alone): also write an animated GIF of the maps over time")
    p.add_argument("--vlim", help="color range for the plots, e.g. -60,60 (default: GURT's range for the field)")
    p.add_argument("--cmap", help="colormap name for the plots (default: GURT's colormap for the field)")
    p.add_argument("-o", "--output", default="oban_out", help="output folder (default ./oban_out)")
    p.add_argument("--format", choices=["npz", "nc"], default="npz")


def _apply_mask(sw, field, spec, path=""):
    """Mask gates of `field` where the test in spec ("NCP<0.2") holds (or the tested field is missing)."""
    import re
    m = re.match(r"^\s*([A-Za-z0-9_]+)\s*(<=|>=|<|>)\s*(-?[0-9.eE+-]+)\s*$", spec)
    if not m:
        raise SystemExit(f"--mask {spec!r}: write it like NCP<0.2 or STD>13")
    name, op, val = m.group(1), m.group(2), float(m.group(3))
    if name not in sw.fields:
        raise SystemExit(f"{path}: --mask {spec}: no field {name!r} (has {', '.join(sw.fields)})")
    t = np.ma.asarray(sw.fields[name], dtype=float)
    bad = np.ma.getmaskarray(t) | ~np.isfinite(np.ma.getdata(t))
    d = np.ma.getdata(t)
    with np.errstate(invalid="ignore"):
        hit = {"<": d < val, "<=": d <= val, ">": d > val, ">=": d >= val}[op]
    f = np.ma.asarray(sw.fields[field], dtype=float)
    sw.fields[field] = np.ma.masked_where(bad | hit | np.ma.getmaskarray(f), np.ma.getdata(f))


def _scans(a, files=None, sweep=None, field=None):
    from gurt_core import load_radar_file
    import scan_tools
    paths = scan_tools.expand_inputs(a.files if files is None else files)
    sweep = a.sweep if sweep is None else sweep
    out = []
    for p in paths:
        vol = load_radar_file(p)
        if not (0 <= sweep < len(vol.sweeps)):
            raise SystemExit(f"{p}: has {len(vol.sweeps)} sweep(s), no sweep {sweep}")
        sw = vol.sweeps[sweep]
        fld = field or a.field
        if fld not in sw.fields:
            raise SystemExit(f"{p}: sweep {sweep} has no field {fld!r} (has {', '.join(sw.fields)})")
        for m in (a.mask or []):
            _apply_mask(sw, fld, m, p)
        out.append((p, vol, sw))
    out.sort(key=lambda r: (r[2].scan_time is None, r[2].scan_time))
    return out


def _unix(t):
    """Unix time of a scan time (UTC if it has no zone); -1 if unknown. Stored in the stacks so the viewer can follow its sweep."""
    if t is None:
        return -1.0
    if t.tzinfo is None:
        t = t.replace(tzinfo=__import__("datetime").timezone.utc)
    return float(t.timestamp())


def _radar2_series(a, R2, targets, grid, kw, tkw, center, motion, ts, trk):
    """The second radar's field on the first radar's grid at each target time (same interpolation and vortex-following as
    the first radar)."""
    import scan_tools
    from edit import oban as _o
    scans2, ts2, origin = R2["scans"], R2["ts"], R2["origin"]
    kw2 = dict(kw, origin_km=origin)
    tkw2 = dict(tkw)
    cs2 = None
    if trk is not None:
        cs2 = scan_tools.centers_at([trk[3] + t for t in ts2], trk[0], trk[1], trk[2])
        if "track_centers" in tkw2:
            tkw2["track_centers"] = cs2
    elif center is not None:
        # the center in kw is for the middle of the first radar's scan times; move it to the middle of this radar's
        kw2["center_km"] = (center[0] + motion[0] * (float(np.mean(ts2)) - float(np.mean(ts))) / 1000.0,
                            center[1] + motion[1] * (float(np.mean(ts2)) - float(np.mean(ts))) / 1000.0)
    c2 = cs2 if a.follow else None
    print(f"second radar: analyzing {len(targets)} time(s) on the same grid", flush=True)
    out = []
    for t in targets:
        if len(scans2) == 1 or a.pairs:
            j = int(np.argmin(np.abs(np.asarray(ts2) - t))) if a.pairs else 0
            sh = (motion[0] * (t - ts2[j]) / 1000.0, motion[1] * (t - ts2[j]) / 1000.0)
            tap = None
            fk = tkw2.get("follow_km")
            if fk and cs2 is not None:
                tap = (cs2[j][0], cs2[j][1], float(fk))
            r = _o.analyze_sweep(scans2[j][0], a.field2 or a.field, grid=grid, shift_km=sh, taper=tap, **kw2)
        else:
            r = _o.interpolate_in_time(scans2, a.field2 or a.field, t, grid=grid, motion=motion, centers=c2, window_s=a.window, **tkw2, **kw2)
        out.append(r["z"])
    return out


def _second_radar(a, rows, ts, t0):
    """Load the second radar's scans and work out where it is and when each scan was taken (seconds after the first
    radar's first scan, from the clock times)."""
    import scan_tools
    rows2 = _scans(a, a.radar2, a.sweep2 if a.sweep2 is not None else a.sweep, field=a.field2 or a.field)
    if t0 is None or any(r[2].scan_time is None for r in rows2):
        raise SystemExit("dual-Doppler needs the scan time of every file of both radars")
    base = _unix(t0)
    ts2 = [_unix(r[2].scan_time) - base for r in rows2]
    if any(b <= x for x, b in zip(ts2, ts2[1:])):
        raise SystemExit("two scans of the second radar have the same time")
    v1, v2 = rows[0][1], rows2[0][1]
    x2, y2 = scan_tools.to_xy_km([float(v2.latitude)], [float(v2.longitude)], float(v1.latitude), float(v1.longitude))
    origin2 = (float(x2[0]), float(y2[0]))
    base_km = float(np.hypot(*origin2))
    if base_km < 1.0:
        raise SystemExit(f"the two radars are only {base_km:.2f} km apart; --radar2 needs files from a different site")
    print(f"second radar at x={origin2[0]:.2f}, y={origin2[1]:.2f} km from the first (baseline {base_km:.1f} km), {len(rows2)} scan(s), "
          f"{ts2[0]:.1f} .. {ts2[-1]:.1f} s after the first radar's first scan")
    return {"rows": rows2, "scans": [(r[2], t) for r, t in zip(rows2, ts2)], "ts": ts2, "origin": origin2}


def run_args(a):
    from edit import oban
    rows = _scans(a)
    t0 = rows[0][2].scan_time
    if len(rows) > 1 and any(r[2].scan_time is None for r in rows):
        raise SystemExit("a file has no scan time; cannot order or interpolate the scans")
    ts = [0.0 if t0 is None else (r[2].scan_time - t0).total_seconds() for r in rows]
    if len(rows) > 1 and any(b <= x for x, b in zip(ts, ts[1:])):
        raise SystemExit("two scans have the same time; each file needs a distinct scan time")
    scans = [(r[2], t) for r, t in zip(rows, ts)]
    center = tuple(float(v) for v in a.center.split(",")) if a.center else None
    motion = tuple(float(v) for v in a.motion.split(",")) if a.motion else (0.0, 0.0)
    centers = None
    if a.follow and not a.track:
        raise SystemExit("--follow needs --track")
    if a.track:
        import scan_tools
        vol0 = rows[0][1]
        tr = scan_tools.read_track(a.track, a.track_id)
        tx, ty = scan_tools.to_xy_km(tr["lat"], tr["lon"], float(vol0.latitude), float(vol0.longitude))
        t0u = rows[0][2].scan_time
        if t0u.tzinfo is None:
            t0u = t0u.replace(tzinfo=__import__("datetime").timezone.utc)
        t0u = t0u.timestamp()
        abs_ts = [t0u + t for t in ts]
        lo, hi = abs_ts[0] - 30.0, abs_ts[-1] + 30.0
        if tr["t"][0] > hi or tr["t"][-1] < lo:
            raise SystemExit(f"track {tr['id']} ({tr['t'][0]:.0f}..{tr['t'][-1]:.0f} s) does not overlap the scans ({abs_ts[0]:.0f}..{abs_ts[-1]:.0f} s)")
        sel = (tr["t"] >= lo) & (tr["t"] <= hi)
        if sel.sum() < 2:
            sel[:] = True
        cs = scan_tools.centers_at(abs_ts, tr["t"], tx, ty)
        if center is None:
            center = (float(np.mean([c[0] for c in cs])), float(np.mean([c[1] for c in cs])))
            if not a.half_km:
                a.half_km = 1.5
                print("window half-width 1.5 km around the track (change with --half-km)")
        if a.motion is None:
            try:
                m = scan_tools.fit_motion(tr["t"][sel], tx[sel], ty[sel])
                motion = (m["u"], m["v"])
                print(f"motion from track {tr['id']}: u={m['u']:.2f} v={m['v']:.2f} m/s from {int(sel.sum())} position(s)")
            except ValueError as e:
                print(f"note: no motion from the track ({e}); using 0,0")
        if a.follow:
            centers = cs
    if a.half_km and not center:
        raise SystemExit("--half-km needs --center (or --track)")
    kw = dict(method=a.method, kappa=a.kappa, gamma=a.gamma, npass=a.passes, minsum=a.min_sum, mincount=a.min_count,
              min_range_km=a.min_range, dx_m=a.dx, center_km=center, half_km=a.half_km)
    tkw = {"fixed_footprint": not a.no_fixed_footprint}
    fk = a.follow_km if a.follow_km is not None else (1.0 if a.track else None)
    if a.paper:
        fk = None
    if fk:
        tkw["follow_km"] = fk
        if a.track:
            tkw["track_centers"] = cs
        elif center is None:
            raise SystemExit("--follow-km needs --track or --center")
        print(f"carrying only gates within {fk:g} km of the vortex center (fade to {2 * fk:g} km); the rest stays in place")
    if a.radar2 and a.retrieve in (None, "dual"):
        a.retrieve = "dual"
    if a.retrieve in ("dual", "opaws") and not a.radar2:
        raise SystemExit(f"--retrieve {a.retrieve} needs the second radar's files: --radar2 FILES")
    if a.radar2 and a.retrieve not in ("dual", "opaws"):
        raise SystemExit("--radar2 goes with --retrieve dual or opaws (or leave --retrieve out)")
    if (a.pairs or a.max_dt is not None) and not a.radar2:
        raise SystemExit("--pairs and --max-dt go with --radar2")
    if a.pairs and a.max_dt is None:
        a.max_dt = 5.0
    if a.despike_frames < 3:
        raise SystemExit("--despike-frames must be at least 3")
    if (a.max_speed is not None or a.despike is not None or a.peak_radius is not None) and not a.retrieve:
        raise SystemExit("--max-speed, --despike and --peak-radius go with --retrieve (or --radar2)")
    if a.field2 and not a.radar2:
        raise SystemExit("--field2 goes with --radar2")
    if a.field2 and a.field2 != a.field and a.retrieve == "opaws":
        raise SystemExit("--retrieve opaws needs the same field name in both radars' files (rename it with a recipe 'copy' step); "
                         "--retrieve dual accepts --field2")
    if a.retrieve in ("dual", "opaws") and (a.paper or a.validate):
        raise SystemExit("dual-Doppler is not available with --paper or --validate")
    if a.retrieve and not (a.track or center):
        raise SystemExit("--retrieve needs the vortex center: give --track or --center")
    R2 = None
    if a.retrieve in ("dual", "opaws"):
        R2 = _second_radar(a, rows, ts, t0)
    print(f"{len(scans)} scan(s), times (s): " + ", ".join(f"{t:.2f}" for t in ts))
    kused = a.kappa
    if kused is None and a.method == "barnes":
        wc = center if (center is not None and a.half_km) else None
        kused = oban.auto_kappa(scans[0][0], wc)
        print(f"kappa {kused:.4f} km2 (from the data spacing" + (f" at {float(np.hypot(*wc)):.1f} km range" if wc else " at the median range") +
              "; set --kappa to choose it)")
    if a.validate:
        if len(scans) < 3:
            raise SystemExit("--validate needs at least 3 scans")
        print(f"{'scan':>4} {'t_s':>7} {'rmse':>7} {'persist':>8} {'bias':>7} {'corr':>6} {'peak_obs':>9} {'peak_pred':>9}")
        for k in range(1, len(scans) - 1):
            s = oban.validate_interpolation(scans, a.field, k, motion=motion, centers=centers, return_grids=a.plots, **tkw, **kw)
            if a.plots:
                from edit import oban_plots as op
                os.makedirs(a.output, exist_ok=True)
                lim = max(abs(s["peak_true"]), abs(s["peak_pred"]))
                op.save_figure(op.plot_scatter(s["pred"], s["true"], f"Scan {k} (t = {ts[k]:.1f} s): interpolated vs. observed",
                                               lim=(-lim, lim)), os.path.join(a.output, f"validate_scan{k}_scatter.{a.plot_format}"))
                gx, gy = oban.grid_xy(s["grid"])
                A = {"z": np.stack([s["pred"]]), "x_km": gx, "y_km": gy}
                B = {"z": np.stack([s["true"]]), "x_km": gx, "y_km": gy}
                op.save_figure(op.plot_difference(A, B, 0, title=f"Scan {k}: interpolated minus observed"),
                               os.path.join(a.output, f"validate_scan{k}_difference.{a.plot_format}"))
            print(f"{k:>4} {ts[k]:7.2f} {s['rmse']:7.2f} {s['rmse_persistence']:8.2f} {s['bias']:7.2f} {s['corr']:6.3f} "
                  f"{s['peak_true']:9.1f} {s['peak_pred']:9.1f}")
        print("rmse = interpolated vs. real scan; persist = the earlier scan carried by --motion instead")
        return 0
    if a.paper:
        try:
            pm = oban.scan_means(scans, a.field, a.paper, max_gap=(a.paper_gap or None), **kw)
        except ValueError as e:
            raise SystemExit(str(e))
        zs, grid, targets = pm["zs"], pm["grid"], pm["times"]
        print("paper mode: each scan analyzed alone, then the means of " + str(a.paper) + " consecutive analyzes (no motion, no interpolation)")
        ign = [n for n, on in (("--track", a.track), ("--motion", a.motion), ("--step", a.step), ("--window", a.window), ("--times", a.times),
                               ("--follow", a.follow), ("--follow-km", a.follow_km), ("--validate", a.validate)) if on]
        if ign:
            print("  ignored in paper mode: " + ", ".join(ign))
        if pm["skipped"]:
            print(f"  {pm['skipped']} group(s) of {a.paper} scans skipped because the scans are more than {a.paper_gap:g} s apart (--paper-gap)")
        print(f"{'scan':>4} {'t_s':>7} {'raw_min':>8} {'raw_max':>8} {'at x,y (km)':>16} {'obj_min':>8} {'obj_max':>8} {'at x,y (km)':>16}")
        gx, gy = oban.grid_xy(grid)
        for k, (t, z, rw) in enumerate(zip(pm["single_times"], pm["singles"], pm["raw"])):
            fz = z[np.isfinite(z)]
            if fz.size:
                j = np.unravel_index(np.nanargmax(np.where(np.isfinite(z), z, -np.inf)), z.shape)
                loc = f"{gx[j[1]]:7.3f},{gy[j[0]]:7.3f}"
            else:
                loc = "-"
            print(f"{k:>4} {t:7.2f} {rw[0]:8.1f} {rw[1]:8.1f} {rw[2]:7.3f},{rw[3]:7.3f} {fz.min() if fz.size else float('nan'):8.1f} {fz.max() if fz.size else float('nan'):8.1f} {loc:>16}")
    elif a.times:
        targets = [float(v) for v in a.times.split(",")]
    elif a.step:
        targets = list(np.arange(ts[0], ts[-1] + 1e-9, a.step))
        if a.window > 0:                     # keep the whole window inside the data
            targets = [t for t in targets if ts[0] - 1e-9 <= t - a.window / 2 and t + a.window / 2 <= ts[-1] + 1e-9]
    else:
        targets = list(ts)
    if a.window > 0 and not (a.times or a.step or a.paper):
        targets = [t for t in targets if ts[0] <= t - a.window / 2 + 1e-9 and t + a.window / 2 <= ts[-1] + 1e-9]
    if R2 is not None and a.retrieve == "dual" and len(R2["scans"]) > 1:
        lo, hi = R2["ts"][0] + a.window / 2, R2["ts"][-1] - a.window / 2
        inside = [t for t in targets if lo - 1e-9 <= t <= hi + 1e-9]
        if len(inside) < len(targets):
            if a.times:
                raise SystemExit(f"--times falls outside the second radar's scans ({R2['ts'][0]:.1f} .. {R2['ts'][-1]:.1f} s after the first radar's first scan)")
            print(f"dual-Doppler: using the {len(inside)} of {len(targets)} time(s) that the second radar's scans cover "
                  f"({R2['ts'][0]:.1f} .. {R2['ts'][-1]:.1f} s)")
            targets = inside
    if R2 is not None and a.pairs:
        from edit import dualqc
        targets = dualqc.pair_targets(ts, R2["ts"], a.max_dt)
        print(f"--pairs: {len(targets)} of {len(ts)} radar-1 scan(s) have a radar-2 scan within {a.max_dt:g} s")
    elif R2 is not None and a.max_dt is not None:
        from edit import dualqc
        n0 = len(targets)
        targets = dualqc.keep_targets(targets, ts, R2["ts"], a.max_dt)
        print(f"--max-dt: {len(targets)} of {n0} target time(s) have a real scan of each radar within {a.max_dt:g} s")
    if not targets:
        raise SystemExit("no target times fall inside the scans (with the window requested and --max-dt / --pairs)")
    if a.paper:
        pass
    elif len(scans) == 1:
        r = oban.analyze_sweep(scans[0][0], a.field, **kw)
        zs, grid, targets = [r["z"]], r["grid"], [ts[0]]
    else:
        zs, grid = [], None
        for t in targets:
            if a.pairs:
                r = oban.analyze_sweep(scans[int(np.argmin(np.abs(np.asarray(ts) - t)))][0], a.field, grid=grid, **kw)
            else:
                r = oban.interpolate_in_time(scans, a.field, t, grid=grid, motion=motion, centers=centers, window_s=a.window, **tkw, **kw)
            grid = r["grid"]
            zs.append(r["z"])
    print(f"{'t_s':>8} {'max_in':>8} {'max_out':>8} {'valid':>8}")
    for t, z in zip(targets, zs):
        fin = z[np.isfinite(z)]
        print(f"{t:8.2f} {fin.min() if fin.size else float('nan'):8.1f} {fin.max() if fin.size else float('nan'):8.1f} {fin.size:8d}")
    name = f"{a.field}_OBAN"
    os.makedirs(a.output, exist_ok=True)
    out = os.path.join(a.output, f"{name}.{a.format}")
    oban.save_stack(out, name, targets, zs, grid,
                    {"method": a.method, "kappa_km2": float(kused if kused is not None else -1), "gamma": a.gamma, "passes": a.passes,
                     "window_s": a.window, "radar_lat": float(rows[0][1].latitude), "radar_lon": float(rows[0][1].longitude), "t0_unix": _unix(t0), "motion_ms": str(motion), "source_files": ";".join(os.path.basename(r[0]) for r in rows),
                     "note": "x/y km east/north of the radar; single-Doppler radial velocity, not a wind vector"})
    print("wrote", out)
    stacks = [(out, name)]
    attrs = {"method": a.method, "kappa_km2": float(kused if kused is not None else -1), "gamma": a.gamma, "passes": a.passes,
             "window_s": a.window, "radar_lat": float(rows[0][1].latitude), "radar_lon": float(rows[0][1].longitude), "t0_unix": _unix(t0),
             "motion_ms": str(motion), "source_files": ";".join(os.path.basename(r[0]) for r in rows)}
    _maxwind(a, oban, zs, targets, grid, os.path.join(a.output, f"{name}_maxwind.csv"), "|VR|")
    if a.retrieve:
        if a.track:
            cx_t = np.interp(targets, ts, [c[0] for c in cs]); cy_t = np.interp(targets, ts, [c[1] for c in cs])
        else:
            tm = float(np.mean(ts))
            cx_t = [center[0] + motion[0] * (t - tm) / 1000.0 for t in targets]
            cy_t = [center[1] + motion[1] * (t - tm) / 1000.0 for t in targets]
        el = scans[0][0].elevation
        el0 = float(np.nanmean(np.asarray(el, float))) if el is not None else 0.0
        if a.retrieve == "variational":
            from edit import vortexvar
            res, nfail = [], 0
            nanf = np.full(zs[0].shape, np.nan)
            print(f"variational retrieval at {len(zs)} time(s) (about a second each)", flush=True)
            for k, z in enumerate(zs):
                try:
                    r = vortexvar.retrieve_variational(z, grid, (cx_t[k], cy_t[k]), motion, rmw_km=(a.rmw / 1000.0 if a.rmw else None),
                                                       radius_km=a.ret_radius, corr_rho=a.corr_rho, corr_phi=a.corr_phi,
                                                       sigma_obs=a.obs_error, chi_ratio=a.chi_ratio, elev_deg=el0)
                except ValueError:
                    nfail += 1
                    r = {key: nanf for key in ("u", "v", "speed", "vt", "vrad")}; r["rmw_km"] = float("nan"); r["rms_fit"] = float("nan")
                res.append(r)
                if (k + 1) % 50 == 0:
                    print(f"  retrieved {k + 1}/{len(zs)}", flush=True)
            rm = [r["rmw_km"] for r in res if np.isfinite(r["rmw_km"])]
            fit = [r["rms_fit"] for r in res if np.isfinite(r["rms_fit"])]
            if rm:
                print(f"radius of maximum wind used: {1000 * float(np.median(rm)):.0f} m (median); radial-velocity fit rms {float(np.median(fit)):.2f} m/s (median)"
                      + (f"; {nfail} time(s) had too little data" if nfail else ""))
            keys = (("speed", "WSPD"), ("vt", "VT"), ("vrad", "VRAD"), ("u", "U"), ("v", "V"))
            note = "single-Doppler variational retrieval (streamfunction + velocity potential, vortex-following frame)"
        elif a.retrieve == "opaws":
            from edit import opaws_backend as ob
            opts = {"dir": a.opaws_dir, "method": a.opaws_method, "z": a.opaws_z, "vsp": a.opaws_vsp, "maxel": a.opaws_maxel,
                    "minbba": a.min_bba, "kappa": a.kappa, "gamma": a.gamma, "npass": a.passes, "minsum": 1.0 if a.min_sum is None else a.min_sum,
                    "mincount": 5 if a.min_count is None else a.min_count, "minrange": a.min_range or 0.3, "keep": a.opaws_keep}
            try:
                res = ob.retrieve_dual_opaws(rows, ts, R2["rows"], R2["ts"], R2["origin"], _unix(t0), targets, grid, a.field, motion,
                                             list(zip(cx_t, cy_t)), opts)
            except ob.OpawsError as e:
                raise SystemExit(f"OPAWS: {e}")
            nval = [int(np.isfinite(r["u"]).sum()) for r in res]
            print(f"OPAWS dualdop: {100.0 * float(np.mean(nval)) / res[0]['u'].size:.0f}% of the grid has a wind on average "
                  f"(method {a.opaws_method}, minimum between-beam angle {a.min_bba:g} deg)")
            keys = (("speed", "WSPD"), ("vt", "VT"), ("vrad", "VRAD"), ("u", "U"), ("v", "V"))
            note = ("two-radar wind from OPAWS dualdop (vertical motion neglected at the one level), vt/vrad relative to the "
                    "track/center and --motion")
        elif a.retrieve == "dual":
            from edit import dualdop
            z2s = _radar2_series(a, R2, targets, grid, kw, tkw, center, motion, ts, (tr["t"], tx, ty, t0u) if a.track else None)
            e2 = R2["scans"][0][0].elevation
            el2 = float(np.nanmean(np.asarray(e2, float))) if e2 is not None else 0.0
            res = [dualdop.synthesize_horizontal(z, z2, grid, (0.0, 0.0), R2["origin"], el0, el2, a.min_bba,
                                                 center=(cx_t[k], cy_t[k]), motion=motion) for k, (z, z2) in enumerate(zip(zs, z2s))]
            bba = res[0]["bba"]
            gx2, gy2 = oban.grid_xy(grid)
            mid = bba[len(gy2) // 2, len(gx2) // 2]
            nval = [int(np.isfinite(r["u"]).sum()) for r in res]
            print(f"dual-Doppler: between-beam angle {mid:.0f} deg at the middle of the window (kept where {a.min_bba:g}..{180 - a.min_bba:g}); "
                  f"{100.0 * float(np.mean(nval)) / res[0]['u'].size:.0f}% of the grid has a wind on average")
            if not (a.min_bba <= mid <= 180 - a.min_bba):
                print("  warning: the window is near the baseline between the radars, where two radars cannot separate u and v")
            p2 = os.path.join(a.output, f"{a.field}_R2_OBAN.{a.format}")
            os.makedirs(a.output, exist_ok=True)
            oban.save_stack(p2, f"{a.field}_R2_OBAN", targets, z2s, grid,
                            {**attrs, "radar_lat": float(R2["rows"][0][1].latitude), "radar_lon": float(R2["rows"][0][1].longitude),
                             "note": "second radar, same field, analyzed on the first radar's grid"})
            print("wrote", p2)
            pg = os.path.join(a.output, f"DUALDOP_geometry.{a.format}")
            oban.save_grid(pg, {"BBA": bba, "ERR_GAIN": res[0]["err_gain"]}, grid, {"radar2_x_km": R2["origin"][0], "radar2_y_km": R2["origin"][1]})
            print("wrote", pg)
            keys = (("speed", "WSPD"), ("vt", "VT"), ("vrad", "VRAD"), ("u", "U"), ("v", "V"))
            note = "dual-Doppler horizontal wind (vertical motion neglected), vt/vrad relative to the track/center and --motion"
        else:
            res = [oban.retrieve_tangential(z, grid, (cx_t[k], cy_t[k]), motion, cos_min=a.cos_min, elev_deg=el0) for k, z in enumerate(zs)]
            keys = (("speed", "WSPD"), ("vt", "VT"), ("u", "U"), ("v", "V"))
            note = "single-Doppler estimate: translation + tangential vortex about the track; radial flow ignored"
        if a.max_speed is not None or a.despike is not None:
            from edit import dualqc
            if a.max_speed is not None:
                print(f"--max-speed {a.max_speed:g}: blanked {dualqc.cap_speed(res, a.max_speed)} grid point(s) over all times")
            if a.despike is not None:
                print(f"--despike {a.despike:g} m/s over {a.despike_frames} times: blanked {dualqc.despike(res, a.despike, a.despike_frames)} grid point(s)")
        for key, nm in keys:
            pth = os.path.join(a.output, f"{nm}_OBAN.{a.format}")
            oban.save_stack(pth, f"{nm}_OBAN", targets, [r[key] for r in res], grid,
                            {**attrs, "note": note})
            print("wrote", pth)
            if key == "speed":
                stacks.append((pth, "WSPD_OBAN"))
        gx_, gy_ = oban.grid_xy(grid)
        der = [oban.wind_derivatives(r["u"], r["v"], gx_, gy_) for r in res]
        for key, nm in (("vort", "VORT"), ("div", "DIV")):
            pth = os.path.join(a.output, f"{nm}_OBAN.{a.format}")
            oban.save_stack(pth, f"{nm}_OBAN", targets, [d[key] for d in der], grid,
                            {**attrs, "note": ("vertical vorticity dv/dx - du/dy" if key == "vort" else "horizontal divergence du/dx + dv/dy") + " of the retrieved wind, 1/s"})
            print("wrote", pth)
            if key == "vort":
                stacks.append((pth, "VORT_OBAN"))
        pk = [float(np.nanmax(d["vort"])) if np.isfinite(d["vort"]).any() else float("nan") for d in der]
        print("peak vorticity: " + ", ".join(f"{t:.1f}s {x:.2f}" for t, x in zip(targets, pk)) + " 1/s (max per time)")
        spz = [r["speed"] for r in res]
        if a.peak_radius:
            from edit import dualqc
            spz = [dualqc.within_radius(z, gx_, gy_, (cx_t[k], cy_t[k]), a.peak_radius) for k, z in enumerate(spz)]
            print(f"wind-speed maxima searched within {a.peak_radius:g} km of the vortex center")
        _maxwind(a, oban, spz, targets, grid, os.path.join(a.output, "WSPD_OBAN_maxwind.csv"), "wind speed")
        sp = [float(np.nanmax(z)) if np.isfinite(z).any() else float("nan") for z in spz]
        if R2 is not None:
            import csv
            from edit import dualqc as _dq
            with open(os.path.join(a.output, "DUALDOP_pairs.csv"), "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["Time(s)", "dt_radar1(s)", "dt_radar2(s)", "Coverage(%)", "PeakWind(m/s)", "PeakVort(1/s)"])
                for k, t in enumerate(targets):
                    cov = 100.0 * float(np.isfinite(res[k]["speed"]).mean())
                    w.writerow([f"{t:.3f}", f"{_dq.nearest_dt(t, ts):.2f}", f"{_dq.nearest_dt(t, R2['ts']):.2f}", f"{cov:.1f}",
                                f"{sp[k]:.2f}", f"{pk[k]:.3f}"])
            print("wrote", os.path.join(a.output, "DUALDOP_pairs.csv"))
        print("retrieved wind speed: " + ", ".join(f"{t:.1f}s {s:.1f}" for t, s in zip(targets, sp)) + " m/s (max per time)")
    vec = None
    if a.retrieve and (a.plots or a.gif) and getattr(a, "vectors", None) != "none":
        from edit import oban_plots as op
        a.vectors = a.vectors or "arrow"
        vec = _vectors_from(a, os.path.join(a.output, f"U_OBAN.{a.format}"), os.path.join(a.output, f"V_OBAN.{a.format}"), op)
    elif getattr(a, "vectors", None) in ("arrow", "barb") and not a.retrieve:
        print("note: --vectors needs --retrieve (it draws the U and V stacks); no vectors drawn")
    if a.gif and not a.plots:
        from edit import oban_plots as op
        print("wrote", op.make_gif(op.read_stack(out), os.path.join(a.output, f"{name}.gif"), None, a.cmap,
                                   (tx, ty) if a.track else None, vectors=vec))
    if a.plots:
        from edit import oban_plots as op
        tr = (tx, ty) if a.track else None
        for k, (pth0, nm0) in enumerate(stacks):
            st = op.read_stack(pth0)
            vl = tuple(float(v) for v in a.vlim.split(",")) if (a.vlim and k == 0) else None
            if a.gif:
                print("wrote", op.make_gif(st, os.path.join(a.output, f"{nm0}.gif"), vl, a.cmap if k == 0 else None, tr, vectors=vec))
            for pth in op.make_plots(st, a.output, vlim=vl, cmap=a.cmap if k == 0 else None, fmt=a.plot_format, track=tr, vectors=vec):
                print("wrote", pth)
            print("wrote", op.write_stats_csv(st, os.path.join(a.output, f"{nm0}_stats.csv")))
    return 0


def _add_vector_args(p, plot_cmd):
    p.add_argument("--vectors", choices=["arrow", "barb", "none"], default=None,
                   help="draw wind arrows or barbs (knots) from the U and V stacks on the maps and GIFs"
                        + (" (default with --retrieve: arrow; none turns them off)" if not plot_cmd else
                           " (needs U_OBAN and V_OBAN stacks, found next to the stack or given by --vector-stack)"))
    p.add_argument("--vector-spacing", type=float, default=None, metavar="KM",
                   help="distance between vectors in km (default: about 22 across the map)")
    p.add_argument("--vector-size", type=float, default=1.0, metavar="X",
                   help="scale the arrow / barb length (and line width): 0.5 = half size (default 1)")
    p.add_argument("--vector-color", default="black", help="vector color (default black, with a white outline)")
    p.add_argument("--vector-ref", type=float, default=60.0, metavar="M/S",
                   help="arrows: the wind speed whose arrow is 1.6 spacings long (default 60)")
    if plot_cmd:
        p.add_argument("--vector-stack", metavar="U_OBAN.npz",
                       help="the U stack; the V stack is the same name with U_OBAN replaced by V_OBAN "
                            "(default: U_OBAN.npz / V_OBAN.npz next to the stack to plot)")


def _vectors_from(a, upath, vpath, op):
    """The `vectors` dict for edit.oban_plots from --vectors and friends, or None."""
    style = getattr(a, "vectors", None)
    if not style or style == "none":
        return None
    for q in (upath, vpath):
        if not q or not os.path.exists(q):
            raise SystemExit(f"--vectors needs the U and V stacks written by `oban --retrieve`; not found: {q}")
    return {"u": op.read_stack(upath), "v": op.read_stack(vpath), "style": style,
            "spacing_km": a.vector_spacing, "color": a.vector_color, "ref": a.vector_ref, "size": a.vector_size}


def _maxwind(a, oban, zs, targets, grid, path, what):
    if len(targets) < 1:
        return
    try:
        wins = [float(v) for v in str(a.maxwind).split(",") if v.strip()]
    except ValueError:
        raise SystemExit(f"--maxwind must be seconds, comma separated (got {a.maxwind})")
    if getattr(a, "paper", None):
        wins = []                                  # running means over a time series make no sense for separate scans
    summ, _ = oban.write_maxwind_csv(path, zs, targets, grid, wins)
    print(f"maximum {what} (m/s):")
    for r in summ:
        lab = "instantaneous" if r["window_s"] == 0 else f"{r['window_s']:g}-s mean"
        print(f"  {lab:>14}: {r['value']:7.2f} at t={r['t_s']:.1f} s, x={r['x_km']:.3f} y={r['y_km']:.3f} km" + ("" if r["window_s"] == 0 else f" ({r['n']} samples)"))
    skipped = [w for w in wins if w > 0 and not any(r["window_s"] == w for r in summ)]
    if skipped:
        print("  no " + ", ".join(f"{w:g}-s" for w in skipped) + " mean: the time samples are too coarse or too short (use --step 0.5 or finer)")
    print("wrote", path)


def add_plot_arguments(p):
    _allow_negative_lists(p)
    p.add_argument("stack", nargs="?", help="VEL_OBAN.npz or .nc written by `gurt_cli oban` (not needed with --maxwind-csv)")
    p.add_argument("--kind", default="series,panels,map,swath",
                   help="comma list of: series (peaks and couplet vs time), panels (several times), map (one time), "
                        "swath (all times on one map: peak value at each point, extremes marked by time), "
                        "gif (animation of the maps over time), maxwind (maximum on the grid vs time with running means; "
                        "needs --step finer than the windows); default series,panels,map,swath")
    p.add_argument("--maxwind-csv", help="with --kind maxwind: plot this *_maxwind.csv written by oban instead of the stack")
    p.add_argument("--fps", type=float, default=4.0, help="gif frames per second (default 4)")
    p.add_argument("--gif-dpi", type=int, default=100, help="gif frame resolution (default 100; 760 x 640 pixels)")
    p.add_argument("--gif-step", type=float, default=None, help="gif: one frame every this many seconds of the stack's time")
    p.add_argument("--gif-max-frames", type=int, default=200, help="gif: at most this many frames, taken evenly (default 200; 0 = all, slow)")
    p.add_argument("--gif-from", type=float, default=None, help="gif: first time (s) to include")
    p.add_argument("--gif-to", type=float, default=None, help="gif: last time (s) to include")
    _add_vector_args(p, True)
    p.add_argument("--derive", choices=["vorticity", "divergence"],
                   help="plot the vertical vorticity (cyclonic positive) or the divergence of the wind instead: the given stack must be the "
                        "U_OBAN (or V_OBAN) written by `oban --retrieve`; the U and V stacks beside it are differentiated and the result "
                        "is also written to the output folder as VORT_OBAN / DIV_OBAN")
    p.add_argument("--at", help="time (s) for the map; default: the time of the strongest couplet")
    p.add_argument("--vlim", help="color range, e.g. -60,60 (default: GURT's range for the field)")
    p.add_argument("--cmap", help="colormap name (GURT names such as Carbone42, or any matplotlib name)")
    p.add_argument("--track", help="detections CSV to draw on the map (needs the radar position stored in the stack)")
    p.add_argument("--stats", help="write per-time peaks and couplet to this .csv file")
    p.add_argument("--radar", help="radar position LAT,LON (for --track, if the stack does not carry it)")
    p.add_argument("--radar-file", help="a radar file of that radar (for --track, if the stack does not carry the position)")
    p.add_argument("-o", "--output", default="oban_plots")
    p.add_argument("--format", choices=["png", "pdf", "svg"], default="png")


def run_plot(a):
    from edit import oban_plots as op
    if a.stats and not str(a.stats).lower().endswith(".csv"):
        raise SystemExit(f"--stats must be a .csv file (got {a.stats}); it would not overwrite your stack")
    vl = tuple(float(v) for v in a.vlim.split(",")) if a.vlim else None
    kinds = [k.strip() for k in a.kind.split(",") if k.strip()]
    bad = [k for k in kinds if k not in ("series", "panels", "map", "gif", "maxwind", "swath")]
    if bad:
        raise SystemExit(f"unknown plot kind(s): {', '.join(bad)} (series, panels, map, gif, maxwind, swath)")
    if a.stack and str(a.stack).lower().endswith(".csv"):         # a maxwind CSV given where the stack goes
        if "maxwind" not in kinds:
            raise SystemExit(f"{a.stack} is a CSV, not a stack (.npz/.nc); to plot a *_maxwind.csv use --kind maxwind")
        if not a.maxwind_csv:
            a.maxwind_csv = a.stack
        a.stack = None
    if a.maxwind_csv and "maxwind" in kinds:
        kinds.remove("maxwind")
        os.makedirs(a.output, exist_ok=True)
        try:
            d = op.read_maxwind_csv(a.maxwind_csv)
        except (OSError, ValueError, KeyError) as e:
            raise SystemExit(str(e))
        nm = os.path.basename(a.maxwind_csv)
        nm = nm[:-4] if nm.lower().endswith(".csv") else nm
        wsp = "WSPD" in nm
        print("wrote", op.save_figure(op.plot_maxwind(d, f"{nm.replace('_maxwind', '')}: maximum on the grid vs. time",
                                                       "Maximum wind speed (m/s)" if wsp else "Maximum |Vr| (m/s)"),
                                      os.path.join(a.output, f"{nm}.{a.format}")))
        if not kinds:
            return 0
    if not a.stack:
        raise SystemExit("give the stack (.npz/.nc) to plot, or --maxwind-csv with --kind maxwind")
    st = op.read_stack(a.stack)
    if a.derive:
        from edit import oban
        d0, ext = os.path.dirname(os.path.abspath(a.stack)), os.path.splitext(a.stack)[1]
        up, vp = os.path.join(d0, "U_OBAN" + ext), os.path.join(d0, "V_OBAN" + ext)
        for q in (up, vp):
            if not os.path.exists(q):
                raise SystemExit(f"--derive needs the U and V stacks written by `oban --retrieve`; not found: {q}")
        us, vs = op.read_stack(up), op.read_stack(vp)
        if us["z"].shape != vs["z"].shape:
            raise SystemExit("the U and V stacks have different sizes")
        key, nm = ("vort", "VORT_OBAN") if a.derive == "vorticity" else ("div", "DIV_OBAN")
        zs = [oban.wind_derivatives(u1, v1, us["x_km"], us["y_km"])[key] for u1, v1 in zip(us["z"], vs["z"])]
        xs, ys = us["x_km"], us["y_km"]
        grid = (float(xs[0]), float(ys[0]), float(xs[1] - xs[0]), float(ys[1] - ys[0]), len(xs), len(ys))
        os.makedirs(a.output, exist_ok=True)
        pth = os.path.join(a.output, nm + ext)
        oban.save_stack(pth, nm, us["time_s"], zs, grid, {**us["attrs"], "note": a.derive + " of the U and V stacks, 1/s"})
        print("wrote", pth)
        st = op.read_stack(pth)
    tr = None
    if a.track:
        import scan_tools
        at = st["attrs"]
        if a.radar or a.radar_file:
            rla, rlo = scan_tools.radar_position(a.radar, a.radar_file)
        elif "radar_lat" in at:
            rla, rlo = float(at["radar_lat"]), float(at["radar_lon"])
        else:
            raise SystemExit("this stack (made by an older oban) does not carry the radar position: add --radar LAT,LON or "
                             "--radar-file SCAN_FILE, or re-run oban")
        t = scan_tools.read_track(a.track)
        tr = scan_tools.to_xy_km(t["lat"], t["lon"], rla, rlo)
    os.makedirs(a.output, exist_ok=True)
    vec = None
    if getattr(a, "vectors", None) in ("arrow", "barb"):
        up = a.vector_stack or os.path.join(os.path.dirname(os.path.abspath(a.stack)), "U_OBAN" + os.path.splitext(a.stack)[1])
        bn = os.path.basename(up)
        vp = os.path.join(os.path.dirname(up), bn.replace("U_OBAN", "V_OBAN") if "U_OBAN" in bn else "V_OBAN" + os.path.splitext(up)[1])
        vec = _vectors_from(a, up, vp, op)
    if a.at is not None and "map" in kinds:
        k = int(np.argmin(np.abs(st["time_s"] - float(a.at))))
        pth = op.save_figure(op.plot_map(st, k, vl, a.cmap, tr, vectors=vec), os.path.join(a.output, f"{st['name']}_map_t{st['time_s'][k]:.1f}s.{a.format}"))
        print("wrote", pth)
        kinds.remove("map")
    if "gif" in kinds:
        kinds.remove("gif")
        try:
            print("wrote", op.make_gif(st, os.path.join(a.output, f"{st['name']}.gif"), vl, a.cmap, tr, a.fps, a.gif_dpi,
                                 step_s=a.gif_step, max_frames=a.gif_max_frames, t_from=a.gif_from, t_to=a.gif_to, vectors=vec))
        except ValueError as e:
            raise SystemExit(str(e))
    for pth in op.make_plots(st, a.output, kinds, vl, a.cmap, a.format, tr, vec):
        print("wrote", pth)
    if a.stats:
        print("wrote", op.write_stats_csv(st, a.stats))
    return 0
