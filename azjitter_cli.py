# SPDX-License-Identifier: GPL-2.0-only
# GURT - Copyright (C) the GURT authors.
# This program is free software; you can redistribute it and/or modify it under
# the terms of the GNU General Public License version 2 as published by the
# Free Software Foundation. It is distributed WITHOUT ANY WARRANTY; see the
# file LICENSE for details.
"""`gurt_cli azjitter`: estimate (and optionally remove) the azimuth error that alternates with the rotation
direction of successive sweeps in a volume. See edit/azjitter.py."""
import copy
import csv
import os
import sys


def add_arguments(p):
    p.add_argument("files", nargs="+", help="the sweep files of ONE volume (DORADE sweep files, or a file with several sweeps): "
                                           "paths, globs, a folder, or a list file (@list.txt / list.txt)")
    p.add_argument("--field", help="reflectivity field to compare (default: DBZ, DZ, REF, ZH, ... whichever exists)")
    p.add_argument("--max-shift", type=float, default=1.0, help="largest trial shift in degrees (tries -max .. +max; default 1)")
    p.add_argument("--step", type=float, default=0.05, help="trial shift step in degrees (default 0.05)")
    p.add_argument("--min-range", type=float, default=1.0, help="ignore ground ranges closer than this, km (default 1)")
    p.add_argument("--max-range", type=float, default=None, help="ignore ground ranges beyond this, km (default: all)")
    p.add_argument("--dr", type=float, default=None, help="comparison grid range spacing in meters (default: gate spacing, at least 50)")
    p.add_argument("--daz", type=float, default=0.5, help="comparison grid azimuth spacing in degrees (default 0.5)")
    p.add_argument("--max-elev-gap", type=float, default=3.0, help="only compare sweeps this close in elevation, degrees (default 3)")
    p.add_argument("--rays", action="store_true",
                   help="correct ray-to-ray jitter inside each sweep instead (works when all sweeps turn the same way, or on one sweep)")
    p.add_argument("--frames", action="store_true",
                   help="correct the smooth azimuth wobble that differs from scan to scan: give several consecutive scans of the SAME elevation "
                        "(time order); each is aligned to the average of the frames")
    p.add_argument("--frame-window", type=float, default=16.0, help="--frames: azimuth window width in degrees (default 16)")
    p.add_argument("--frame-max-shift", type=float, default=3.0, help="--frames: largest scan-to-scan shift to search, degrees (default 3)")
    p.add_argument("--frame-max-gap", type=float, default=45.0,
                   help="--frames: start a new series when consecutive scans of one elevation are further apart than this, seconds (default 45)")
    p.add_argument("--no-drift", action="store_true", help="--frames: do not fit the movement of the echoes between scans (use for scans 1-2 s apart)")
    p.add_argument("--no-progress", action="store_true", help="do not draw the progress bar")
    p.add_argument("--progress", action="store_true", help="draw the progress bar even when the output is not a terminal")
    p.add_argument("--ray-iterations", type=int, default=6, help="--rays: refinement passes (default 6)")
    p.add_argument("--ray-max-shift", type=float, default=0.5, help="--rays: largest per-ray shift, in ray spacings (default 0.5)")
    p.add_argument("--no-regrid", action="store_true", help="--rays / --frames: only move the stored azimuths, do not resample the fields")
    p.add_argument("--apply-min-range", type=float, default=None, metavar="KM",
                   help="--rays / --frames: only correct gates from this range on (km); nearer gates keep the recorded values")
    p.add_argument("--apply-max-range", type=float, default=None, metavar="KM",
                   help="--rays / --frames: only correct gates up to this range (km); farther gates keep the recorded values")
    p.add_argument("--skip-range", type=float, nargs=2, action="append", default=None, metavar=("KM1", "KM2"),
                   help="--rays / --frames: leave the gates between KM1 and KM2 as recorded (repeat for several intervals), e.g. a patch of "
                        "ground clutter; needs resampling, so not with --no-regrid")
    p.add_argument("--nearest", action="store_true", help="--rays / --frames: resample by copying the nearest ray instead of blending two "
                   "(no smoothing, no invented values, no growing holes)")
    p.add_argument("--shift", type=float, default=None, help="skip the estimate and use this shift (degrees) with --apply")
    p.add_argument("--apply", action="store_true",
                   help="write corrected copies of the sweeps (clockwise sweeps +shift, counter-clockwise -shift) into OUTPUT/corrected")
    p.add_argument("--format", choices=["dorade", "cfradial"], default="dorade", help="--apply output format (default dorade sweep files)")
    p.add_argument("--plot", action="store_true", help="write the cost curve as a GURT-style figure")
    p.add_argument("--plot-format", choices=["png", "pdf", "svg"], default="png")
    p.add_argument("-o", "--output", default="azjitter_out", help="output folder (default ./azjitter_out)")


class Progress:
    """One-line progress bar on stderr: label, bar, percent, count and a time estimate.  Silent when disabled."""

    def __init__(self, enabled=True, width=28):
        import time
        self.on = bool(enabled)
        self.width = width
        self._t = time.time
        self.t0 = self._t()
        self.label = ""
        self.last = 0.0
        self.shown = False

    def stage(self, label, total, unit="steps"):
        self.finish()
        self.label, self.total, self.unit = label, max(1, int(total)), unit
        self.t0 = self._t(); self.last = 0.0
        self.update(0)

    def update(self, done, total=None):
        if not self.on:
            return
        if total:
            self.total = max(1, int(total))
        now = self._t()
        if done < self.total and now - self.last < 0.1:
            return
        self.last = now
        frac = min(1.0, done / self.total)
        el = now - self.t0
        eta = el * (1 - frac) / frac if frac > 0 else float("nan")
        fill = int(round(frac * self.width))
        eta_s = "--:--" if eta != eta else f"{int(eta) // 60:d}:{int(eta) % 60:02d}"
        line = f"\r{self.label:<28.28} [{'#' * fill}{'.' * (self.width - fill)}] {frac * 100:5.1f}%  {int(done)}/{self.total} {self.unit}  {int(el) // 60:d}:{int(el) % 60:02d} elapsed, ETA {eta_s}  "
        sys.stderr.write(line); sys.stderr.flush(); self.shown = True

    def finish(self):
        if self.on and self.shown:
            self.update(self.total)
            sys.stderr.write("\n"); sys.stderr.flush()
        self.shown = False


def _progress(a):
    return Progress(enabled=not getattr(a, "no_progress", False) and (getattr(a, "progress", False) or sys.stderr.isatty()))


def _load(a, prog=None):
    import scan_tools
    from gurt_core import load_radar_file
    paths = scan_tools.expand_inputs(a.files)
    vols = []
    if prog:
        prog.stage("Reading files", len(paths), "files")
    for i, p in enumerate(paths):
        try:
            vols.append((p, load_radar_file(p)))
        except Exception as e:
            if prog:
                prog.finish()
            raise SystemExit(f"{p}: {e}")
        if prog:
            prog.update(i + 1)
    if prog:
        prog.finish()
    if not vols:
        raise SystemExit("no input files")
    return vols


def plot_cost(res, title):
    from edit import oban_plots as op
    import numpy as np
    fig = op.new_figure(8.0, 4.8)
    ax = fig.subplots(1, 1)
    ax.plot(res["shifts"], res["cost"], color="black", lw=1.4, label="RMS difference between adjacent sweeps")
    ax.axvline(0.0, color="0.5", lw=1.0, ls="--")
    if np.isfinite(res["best"]):
        ax.plot([res["best"]], [np.interp(res["best"], res["shifts"], res["cost"])], "^", color="red", ms=8,
                label=f"best shift {res['best']:+.3f}°")
    op.style_axes(ax, xlabel="Azimuth shift (deg): + for clockwise sweeps, − for counter-clockwise", ylabel=f"RMS {res['field']} difference",
                  title=title, hrules=True, legend=True, ncol=2)
    return fig


def _gates(a, sw):
    """Gates to correct (None = all), from --apply-min-range / --apply-max-range / --skip-range."""
    from edit import azjitter
    return azjitter.gate_mask(sw.ranges, a.apply_min_range, a.apply_max_range, a.skip_range)


def run_args(a):
    from edit import azjitter
    prog = _progress(a)
    vols = _load(a, prog)
    sweeps = [s for _, v in vols for s in v.sweeps]
    kw = dict(field=a.field, max_shift=a.max_shift, step=a.step, min_range_km=a.min_range, max_range_km=a.max_range,
              dr_m=a.dr, daz_deg=a.daz, max_elev_gap=a.max_elev_gap)
    res = None
    if a.rays:
        import numpy as np
        rows = []
        todo = sum(1 for _, v in vols for sw in v.sweeps if getattr(sw, "scan_type", "ppi") == "ppi")
        done_sw = 0
        prog.stage("Per-ray jitter", todo, "sweeps")
        for _, v in vols:
            for k, sw in enumerate(v.sweeps):
                if getattr(sw, "scan_type", "ppi") != "ppi":
                    continue
                try:
                    e = azjitter.estimate_rays(sw, field=a.field, iterations=a.ray_iterations, max_shift_rays=a.ray_max_shift,
                                               min_range_km=a.min_range, max_range_km=a.max_range,
                                               progress=lambda d, t, _b=done_sw, _n=todo: prog.update(_b + d / t, _n))
                    fld = a.field or azjitter.default_field([sw])
                    before = azjitter.roughness(sw, fld, a.min_range)
                    if a.apply:
                        azjitter.correct_rays(sw, e, regrid=False if a.no_regrid else ("nearest" if a.nearest else True), gates=_gates(a, sw))
                        after = azjitter.roughness(sw, fld, a.min_range)
                    else:
                        after = float("nan")
                except ValueError as ex:
                    prog.finish(); print(f"sweep {k}: skipped ({ex})"); continue
                done_sw += 1
                prog.update(done_sw)
                prog.finish() if done_sw == todo else None
                print(f"sweep {k}: per-ray azimuth error std {np.std(e):.3f} deg, max {np.max(np.abs(e)):.3f} deg"
                      + (f"; ray-to-ray roughness {before:.3f} -> {after:.3f}" if a.apply else ""))
                rows.append((k, e))
        if not rows:
            raise SystemExit("no sweep could be analyzed")
        os.makedirs(a.output, exist_ok=True)
        pth = os.path.join(a.output, "azjitter_rays.csv")
        with open(pth, "w", newline="") as f:
            w = csv.writer(f); w.writerow(["Sweep", "Ray", "Offset(deg)"])
            for k, e in rows:
                for i, x in enumerate(e):
                    w.writerow([k, i, f"{x:.4f}"])
        print("wrote", pth)
        a.shift = 0.0
        a._rays_done = True
    elif a.frames:
        import numpy as np
        sw_all = [sw for _, v in vols for sw in v.sweeps]
        owner = [(vi, si) for vi, (_, v) in enumerate(vols) for si in range(len(v.sweeps))]
        groups = azjitter.group_frames(sw_all, max_gap_s=a.frame_max_gap)
        if not groups:
            raise SystemExit("--frames needs two or more scans of the same elevation, in the same series "
                             f"(no more than --frame-max-gap {a.frame_max_gap:g} s apart)")
        print(f"{len(groups)} series of repeated scans: " + ", ".join(
            f"{np.median(np.asarray(sw_all[g[0]].elevation)):.1f} deg x{len(g)}" for g in groups[:12]) + (" ..." if len(groups) > 12 else ""))
        nwin = 36
        prog.stage("Scan-to-scan wobble", len(groups) * nwin, "windows")
        os.makedirs(a.output, exist_ok=True)
        pth = os.path.join(a.output, "azjitter_frames.csv")
        worst = 0.0; n_at_limit = 0; stds = []
        with open(pth, "w", newline="") as f:
            w = csv.writer(f); w.writerow(["Series", "Elevation(deg)", "ScanTime", "File", "Ray", "Offset(deg)"])
            for gi, g in enumerate(groups):
                S = [sw_all[i] for i in g]
                tms = [azjitter.sweep_seconds(x) for x in S]
                try:
                    offs, cen, raw = azjitter.estimate_frames(
                        S, field=a.field, window_deg=a.frame_window, max_shift=a.frame_max_shift, step=0.1,
                        min_range_km=a.min_range, max_range_km=a.max_range, gate_stride=2, az_res=0.2,
                        times=tms if all(t is not None for t in tms) else None, drift=False if a.no_drift else None,
                        progress=lambda d, t, _g=gi: prog.update(_g * nwin + d * nwin / t))
                except ValueError as ex:
                    prog.finish(); print(f"series {gi}: skipped ({ex})"); continue
                if np.isfinite(raw).any() and np.nanmax(np.abs(raw)) >= a.frame_max_shift - 0.15:
                    n_at_limit += 1
                el = float(np.median(np.asarray(S[0].elevation)))
                for i, o in zip(g, offs):
                    stds.append(float(np.std(o))); worst = max(worst, float(np.max(np.abs(o))))
                    vi, si = owner[i]
                    t = sw_all[i].scan_time
                    for r, x in enumerate(o):
                        w.writerow([gi, f"{el:.2f}", t, os.path.basename(vols[vi][0]), r, f"{x:.4f}"])
                    if a.apply:
                        azjitter.correct_rays(sw_all[i], o, regrid=False if a.no_regrid else ("nearest" if a.nearest else True), gates=_gates(a, sw_all[i]))
        prog.finish()
        print(f"{len(stds)} scans corrected; azimuth error relative to the average of each series: "
              f"median std {np.median(stds):.2f} deg, largest {worst:.2f} deg")
        if n_at_limit:
            print(f"warning: in {n_at_limit} series a measured shift reached the search limit; raise --frame-max-shift")
        print("wrote", pth)
        a.shift = 0.0
        a._rays_done = True
    elif a.shift is None:
        try:
            res = azjitter.estimate(sweeps, **kw)
        except ValueError as e:
            raise SystemExit(f"cannot estimate the azimuth jiggle: {e}")
        shift = res["best"]
        d = res["directions"]
        print(f"{len(sweeps)} sweep(s): {sum(1 for x in d if x > 0)} clockwise, {sum(1 for x in d if x < 0)} counter-clockwise; "
              f"{len(res['pairs'])} adjacent pair(s) compared on {res['field']}")
        print(f"cost (RMS difference) at no shift {res['cost_zero']:.4f}, at the best shift {res['cost_best']:.4f}")
        print(f"best shift {shift:+.3f} deg: add it to the azimuth of clockwise sweeps, subtract it from counter-clockwise sweeps")
        if res["at_edge"]:
            print(f"warning: the minimum is at the edge of the search (+-{a.max_shift:g} deg); raise --max-shift")
        gain = 1.0 - res["cost_best"] / res["cost_zero"] if res["cost_zero"] > 0 else 0.0
        if gain < 0.02:
            print("note: the cost barely changes, so there may be no azimuth error to remove (or too little structure to see it)")
        os.makedirs(a.output, exist_ok=True)
        pth = os.path.join(a.output, "azjitter_cost.csv")
        with open(pth, "w", newline="") as f:
            w = csv.writer(f); w.writerow(["Shift(deg)", f"RMS_{res['field']}"])
            for s, c in zip(res["shifts"], res["cost"]):
                w.writerow([f"{s:.4f}", f"{c:.5f}"])
        print("wrote", pth)
        if a.plot:
            from edit import oban_plots as op
            nm = getattr(vols[0][1], "radar_name", "") or "radar"
            print("wrote", op.save_figure(plot_cost(res, f"{nm}: azimuth shift between sweeps"), os.path.join(a.output, f"azjitter_cost.{a.plot_format}")))
    else:
        shift = a.shift
    if a.apply:
        for _, v in vols:
            if not getattr(a, "_rays_done", False):
                azjitter.apply_shift(v.sweeps, shift)
        if getattr(a, "_rays_done", False) and a.format == "cfradial":
            from exporters.cfradial_writer import write_cfradial
            outd = os.path.join(a.output, "corrected"); os.makedirs(outd, exist_ok=True)
            prog.stage("Writing corrected files", len(vols), "files")
            for i, (_, v) in enumerate(vols):
                write_cfradial(v, outd); prog.update(i + 1)
            prog.finish()
            print(f"wrote {len(vols)} corrected CfRadial file(s) in {outd}")
            print("applied the per-ray / per-azimuth offsets; the input files were not changed")
            return 0
        merged = copy.copy(vols[0][1])
        merged.sweeps = [s for _, v in vols for s in v.sweeps]
        names = []
        for _, v in vols:
            for n in v.field_names:
                if n not in names:
                    names.append(n)
        merged.field_names = names
        out = os.path.join(a.output, "corrected")
        os.makedirs(out, exist_ok=True)
        if a.format == "cfradial":
            from exporters.cfradial_writer import write_cfradial
            print("wrote", write_cfradial(merged, out))
        else:
            from exporters.dorade_lrose import write_dorade
            r = write_dorade(merged, out)
            print("wrote", r if isinstance(r, str) else f"{len(r)} DORADE sweep file(s) in {out}")
        print("applied the per-ray / per-azimuth offsets; the input files were not changed" if getattr(a, "_rays_done", False)
              else f"applied {shift:+.3f} deg; the input files were not changed")
    elif a.shift is not None and not getattr(a, "_rays_done", False):
        raise SystemExit("--shift is only used with --apply")
    return 0
