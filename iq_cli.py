# SPDX-License-Identifier: GPL-2.0-only
# GURT - Copyright (C) the GURT authors.
# This program is free software; you can redistribute it and/or modify it under
# the terms of the GNU General Public License version 2 as published by the
# Free Software Foundation. It is distributed WITHOUT ANY WARRANTY; see the
# file LICENSE for details.
"""`gurt_cli iq`: convert I/Q (time-series) files to CfRadial or DORADE, one by one or as one stream of pulses."""

import argparse
import glob
import os
import re
import shutil
import sys
import time

import gurt_progress as gp

# what --format accepts -> the reader's name
FORMATS = {
    "auto": "auto",
    "iwrf": "IWRF", "iwrf_ts": "IWRF", "dow": "IWRF", "cow": "IWRF",
    "vaisala": "Vaisala", "rvpts": "Vaisala", "rvp": "Vaisala", "rvp8": "Vaisala", "rvp9": "Vaisala",
    "rvp900": "Vaisala", "sigmet": "Vaisala", "tsarchive": "Vaisala",
    "radarkit": "RadarKit", "rkc": "RadarKit", "rkr": "RadarKit", "raxpol": "RadarKit",
    "smg1": "SMG1", "tdwr": "SMG1",
    "frxx": "frxxIQ", "frxxiq": "frxxIQ",
}

EPILOG = """input formats (--format):
  auto                         look at each file (default)
  iwrf                         IWRF time series: DOW / COW .iwrf_ts
  rvpts, vaisala, rvp8, rvp9   Vaisala / SIGMET RVP time series
  radarkit, rkc, rkr           RadarKit .rkc / .rkr (RaXPol, PX-1000)
  smg1, tdwr                   TDWR .iq
  frxx                         frxxIQ netCDF

examples:
  gurt iq D:/TDWR_IQ -o out                              every I/Q file of a folder, one CfRadial file each
  gurt iq "D:/cow2/*.iwrf_ts" -o out --dorade            DORADE sweep files instead
  gurt iq D:/cow2 -o out --continuous                    all files = one stream of pulses, new sweep at 0 deg
  gurt iq D:/cow2 -o out --continuous --az-cut 135       ... new sweep at 135 deg
  gurt iq D:/scans -o out --format rkc --dwell 1deg -j 4
"""


def parse_dwell(text):
    """'32' -> pulses, '50ms', '0.5deg', 'file' = the radar's own."""
    s = str(text).strip().lower()
    if s == "file":
        return 0.0, "pulses"
    m = re.fullmatch(r"([0-9]*\.?[0-9]+)\s*(pulses?|ms|deg)?", s)
    v = float(m.group(1)) if m else 0.0
    if v <= 0:
        raise argparse.ArgumentTypeError(f"{text!r}: give pulses (32), milliseconds (50ms), degrees (0.5deg) or 'file'")
    unit = m.group(2) or "pulses"
    return v, "pulses" if unit.startswith("pulse") else unit


def parse_format(text):
    fmt = FORMATS.get(text.strip().lower())
    if fmt is None:
        raise argparse.ArgumentTypeError(
            f"unknown format {text!r} (use auto, iwrf, rvpts/vaisala, radarkit/rkc/rkr, smg1/tdwr or frxx)")
    return fmt


def parse_products(text):
    """{product key: field name}. Takes product keys or the usual field names; NAME=OUT renames."""
    from IQ_beta.products import PRODUCT_SPECS
    if text.strip().lower() == "all":
        return {s["key"]: s["default_name"] for s in PRODUCT_SPECS if not s.get("coded")}
    names = {n.lower(): s for s in PRODUCT_SPECS for n in (s["key"], s["moment"], s["default_name"])}
    out = {}
    for item in filter(None, (x.strip() for x in text.split(","))):
        n, _, new = item.partition("=")
        s = names.get(n.strip().lower())
        if s is None:
            raise argparse.ArgumentTypeError(
                f"unknown product {n!r}; choose from {', '.join(s['default_name'] for s in PRODUCT_SPECS)}")
        out[s["key"]] = new.strip() or s["default_name"]
    if not out:
        raise argparse.ArgumentTypeError("no products given")
    if len(set(out.values())) != len(out):
        raise argparse.ArgumentTypeError("two products have the same output name")
    return out


def parse_azimuth(text):
    v = float(text)
    if not -360.0 <= v <= 360.0:
        raise argparse.ArgumentTypeError("azimuth must be in degrees, 0 to 360")
    return v % 360.0


def add_arguments(ap):
    ap.formatter_class = argparse.RawDescriptionHelpFormatter
    ap.epilog = EPILOG
    ap.add_argument("paths", nargs="+", help="I/Q files, folders or wildcards")
    ap.add_argument("-o", "--output", default="gurt_out", help="output folder (default ./gurt_out)")
    ap.add_argument("--format", type=parse_format, default="auto", metavar="FMT",
                    help="format of the input: auto (default), iwrf, rvpts/vaisala, radarkit/rkc/rkr, smg1/tdwr, frxx")
    ap.add_argument("-r", "--recursive", action="store_true", help="include the sub-folders of a folder")
    g = ap.add_argument_group("sweeps")
    g.add_argument("--continuous", action="store_true",
                   help="treat all files as one stream of pulses in time order, ignoring file borders and sweep "
                        "numbers, and start a new sweep every time the azimuth passes the cut (0 deg)")
    g.add_argument("--az-cut", "--split-az", type=parse_azimuth, default=None, metavar="DEG",
                   help="azimuth where a new sweep starts (default 0 with --continuous). Without --continuous "
                        "every file is cut there on its own")
    g.add_argument("--min-sweep-rays", type=int, default=0, metavar="N",
                   help="leave out sweeps with fewer than N rays, e.g. the partial ones at both ends")
    g.add_argument("--skip-transition", action="store_true", help="leave out pulses flagged as antenna transition")
    g = ap.add_argument_group("moments")
    g.add_argument("--dwell", type=parse_dwell, default=(32.0, "pulses"), metavar="N",
                   help="length of a ray: pulses (32, the default), milliseconds (50ms), degrees of antenna motion "
                        "(0.5deg) or 'file' for the radar's own")
    g.add_argument("--products", type=parse_products, default="all", metavar="LIST",
                   help="comma list, e.g. DBZHC,VEL,WIDTH or DBZHC=DBZ to rename; default: everything the file allows")
    g.add_argument("--cal", metavar="XML", help="calibration file for IWRF (DsRadarCalib / TsCalAuto XML)")
    g.add_argument("--no-atten", action="store_true", help="no correction for attenuation by the atmosphere")
    g.add_argument("--dealias", choices=("table", "uvm", "unwrap"), default="table",
                   help="staggered-PRT velocity unfolding: table (M:N lookup, default) or uvm (unfolded-velocity "
                        "matching, Cho 2005; reaches beyond the table's range), or unwrap (global quality-guided unwrapping "
                        "of the finished velocity sweep into a new field, VG; for single-PRT data, or to finish what table/uvm leave)")
    g.add_argument("--uvm-vmax", type=float, default=0.0, metavar="M/S",
                   help="largest |velocity| uvm will consider (default 3 x the shorter PRT's Nyquist velocity)")
    g.add_argument("--unwrap-name", default="VG", metavar="NAME",
                   help="field that --dealias unwrap writes (default VG); the original velocity field is kept")
    g.add_argument("--fdc", action="store_true",
                   help="2-D false-dealias correction of the finished velocity (3 rays x 5 gates weighted median)")
    g.add_argument("--phase-code", default=None, metavar="CODE",
                   help="the data are phase coded (range-ambiguity mitigation): sz8_64 (SZ(8/64); also szN_M), "
                        "random[:SEED] or file:PATH (transmit phases in degrees). Writes the first trip as the "
                        "usual fields and the second trip as DBZ2, VEL2, WIDTH2, SNR2, TRIP (observed gate g = "
                        "range of gate g + c*PRT/2). Dwell becomes the code length (64 pulses).")
    g.add_argument("--code-offset", default="auto", metavar="N",
                   help="code index of the first pulse of the file (default auto: searched for the most coherent first trip)")
    g.add_argument("--code-sign", default="auto", choices=("auto", "1", "-1"),
                   help="sign of the transmit phase as recorded (default auto)")
    g.add_argument("--invert-vel", action="store_true", help="flip the sign of the velocity")
    g = ap.add_argument_group("output")
    g.add_argument("--dorade", action="store_true", help="write DORADE sweep files instead of CfRadial")
    g.add_argument("--rotate", type=float, default=0.0, metavar="DEG",
                   help="add DEG to every azimuth; --az-cut then means the rotated azimuth")
    g.add_argument("--lat", type=float, help="radar latitude (default: from the file)")
    g.add_argument("--lon", type=float, help="radar longitude, east positive")
    g.add_argument("--alt", type=float, help="radar altitude, m")
    g.add_argument("--name", help="radar name (default: from the file)")
    ap.add_argument("-j", "--jobs", type=int, default=1, help="files converted at the same time (not with --continuous)")
    ap.add_argument("--info", action="store_true", help="only list what the files contain, write nothing")
    ap.add_argument("-v", "--verbose", action="store_true", help="print a line per file instead of a counter")


def find_inputs(paths, fmt="auto", recursive=False):
    """(I/Q files, number of other files passed over). Folders and wildcards give only the files that look like the
    wanted format; a file that is named outright is always tried."""
    from IQ_beta.iq_formats import detect_iq_format
    cand = []                                            # (path, named outright)
    for p in paths:
        if os.path.isfile(p):
            cand.append((p, True))
        elif os.path.isdir(p):
            if recursive:
                for root, dirs, names in os.walk(p):
                    dirs.sort()
                    cand += [(os.path.join(root, n), False) for n in sorted(names)]
            else:
                cand += [(os.path.join(p, n), False) for n in sorted(os.listdir(p))]
        else:
            hits = sorted(glob.glob(p, recursive=True))
            if not hits:
                sys.exit(f"error: nothing matches {p}")
            cand += [(h, False) for h in hits]
    out, other, seen = [], 0, set()
    for p, named in cand:
        key = os.path.normcase(os.path.abspath(p))
        if key in seen or not os.path.isfile(p):
            continue
        seen.add(key)
        if not named:
            gp.check()
            got = detect_iq_format(p)
            if got is None or fmt not in ("auto", got):
                other += 1
                continue
        out.append(p)
    return out, other


def _unwrap(vol, s, o, vel):
    """--dealias unwrap: global quality-guided unwrapping of one sweep's velocity (weights = NCP when present)."""
    import numpy as np
    ip = getattr(vol, "instrument_parameters", None) or {}
    nyq = ip.get("nyquist_velocity", {}).get("data") if isinstance(ip, dict) else None
    nyq = float(np.nanmedian(nyq)) if nyq is not None and np.size(nyq) else 0.0
    if not nyq > 0:
        return
    from edit.unwrap import unwrap_sweep
    from gurt_recipe import _closed
    ncp = o["products"].get("ncp")
    q = s.fields.get(ncp) if ncp else None
    q = None if q is None else np.clip(np.ma.filled(np.ma.asarray(q, np.float32), 0.0), 0.0, 1.0)
    out = o.get("unwrap_name") or "VG"
    s.fields[out], _n, _c = unwrap_sweep(s.fields[vel], nyq, q, _closed(s), True, 0.3, 2)
    if out not in vol.field_names:
        vol.field_names.append(out)
    return out


def _fdc(vol, s, o, vel):
    """--fdc: 2-D false-dealias correction of one sweep's velocity (weights = NCP when present)."""
    import numpy as np
    ip = getattr(vol, "instrument_parameters", None) or {}
    nyq = ip.get("nyquist_velocity", {}).get("data") if isinstance(ip, dict) else None
    nyq = float(np.nanmedian(nyq)) if nyq is not None and np.size(nyq) else 0.0
    if not nyq > 0:
        return
    from IQ_beta import uvm as _u
    try:
        import gurt_native as gn
        fn = gn.fdc if gn.has_uvm() else _u.fdc
    except Exception:
        fn = _u.fdc
    f = s.fields[vel]
    x = np.ma.filled(np.ma.asarray(f, np.float32), np.nan)
    q = s.fields.get(o["products"].get("ncp")) if o["products"].get("ncp") else None
    q = None if q is None else np.ma.filled(np.ma.asarray(q, np.float32), np.nan)
    y, _n = fn(x, nyq, q, 1, 2, True, 0.0, 0.4, False, 1)
    s.fields[vel] = np.ma.masked_invalid(y)


def _adjust(vol, o, rotate=True):
    """--min-sweep-rays / --rotate / --invert-vel / --lat ... on a finished volume."""
    import numpy as np
    vol.sweeps = [s for s in vol.sweeps if len(s.azimuth) >= o["min_sweep_rays"]]
    vel = o["products"].get("vel")
    for s in vol.sweeps:
        if rotate and o["rotate"]:
            s.azimuth = ((np.asarray(s.azimuth, float) + o["rotate"]) % 360.0).astype(np.float32)
            if s.scan_type == "rhi":
                s.fixed_angle = (float(s.fixed_angle) + o["rotate"]) % 360.0
        if o["invert_vel"] and vel in s.fields:
            s.fields[vel] = -s.fields[vel]
        if o["name"]:
            s.radar_name = o["name"]
        target = vel
        if o.get("dealias") == "unwrap" and vel in s.fields:
            target = _unwrap(vol, s, o, vel) or vel      # unwrapped velocity goes to a NEW field; VEL is kept
        if o.get("fdc") and target in s.fields:
            _fdc(vol, s, o, target)
    for k, a in (("lat", "latitude"), ("lon", "longitude"), ("alt", "altitude"), ("name", "radar_name")):
        if o[k] is not None:
            setattr(vol, a, o[k])
    return vol


def _write(vol, o, folder):
    """Write a volume into `folder`; returns the paths."""
    if o["dorade"]:
        from exporters.dorade_writer import write_dorade
        return write_dorade(vol, folder)
    from exporters.cfradial_writer import write_cfradial
    t = vol.sweeps[0].scan_time
    site = re.sub(r"[^A-Za-z0-9_.+-]", "_", (vol.radar_name or "").strip()) or "UNKN"
    stamp = f"{t:%Y%m%d_%H%M%S}.{t.microsecond // 1000:03d}" if t else "00000000_000000.000"
    kind = "RHI" if vol.sweeps[0].scan_type == "rhi" else "SUR"
    return [write_cfradial(vol, folder, filename=f"cfrad.{stamp}_{site}_{kind}.nc")]


class Output:
    """Files are written into a work folder and moved to the output folder when complete, so an interrupted run
    leaves no half-written files and two inputs never overwrite each other's output."""

    def __init__(self, folder):
        self.folder = os.path.abspath(folder)
        self.work = os.path.join(self.folder, f"_iq_tmp_{os.getpid()}")
        self.taken = set()
        self.count = 0
        os.makedirs(self.work, exist_ok=True)

    def scratch(self):
        self.count += 1
        return os.path.join(self.work, str(self.count))

    def keep(self, paths):
        out = []
        for p in paths:
            base = os.path.basename(p)
            stem, ext = os.path.splitext(base) if base.endswith(".nc") else (base, "")
            name, k = base, 1
            while name.lower() in self.taken:
                k += 1
                name = f"{stem}_{k}{ext}"
            self.taken.add(name.lower())
            dest = os.path.join(self.folder, name)
            os.replace(p, dest)
            out.append(dest)
        return out

    def close(self):
        shutil.rmtree(self.work, ignore_errors=True)


def _stream(o, per_file=False, log=None):
    from IQ_beta.iq_moments import read_cal_xml
    from IQ_beta.iq_stream import PulseStream
    return PulseStream(o["products"], az_cut=o["az_cut"] or 0.0, dwell=o["dwell"][0], dwell_units=o["dwell"][1],
                       skip_transition=o["skip_transition"], rotate=o["rotate"], fmt=o["format"],
                       calibration=read_cal_xml(o["cal"]) if o["cal"] else None, atten=not o["no_atten"],
                       per_file=per_file, log=log or gp.line, check=gp.check)


def convert_file(path, o, folder):
    """Convert one file on its own. Returns {input, outputs, sweeps, rays, notes, seconds} or {input, error}."""
    t0 = time.time()
    try:
        if o["az_cut"] is not None:
            st = _stream(o, per_file=True, log=lambda m: None)
            paths, rays, sweeps = [], 0, 0
            for vol in st.run([path]):
                if _adjust(vol, o, rotate=False).sweeps:
                    sweeps += 1
                    rays += len(vol.sweeps[0].azimuth)
                    paths += _write(vol, o, os.path.join(folder, str(sweeps)))
            if st.failed:
                raise RuntimeError(st.failed[0][1])
            notes = st.notes
        else:
            from IQ_beta.iq_engine import load_iq_volume
            vol, notes = load_iq_volume(path, o["products"], fmt=o["format"], dwell=o["dwell"][0],
                                        dwell_units=o["dwell"][1], calibration_file=o["cal"], atten=not o["no_atten"],
                                        exclude_transition=o["skip_transition"])
            vol.iq_session = None                        # free the pulses
            notes = [n for n in notes if not n.startswith("Skipped ")]
            _adjust(vol, o)
            sweeps, rays = len(vol.sweeps), sum(len(s.azimuth) for s in vol.sweeps)
            paths = _write(vol, o, folder) if vol.sweeps else []
        return dict(input=path, outputs=paths, sweeps=sweeps, rays=rays, notes=notes, seconds=time.time() - t0)
    except Exception as e:                               # report it and go on with the next file
        msg = re.sub(r"\s+", " ", str(e)) or type(e).__name__
        if o["format"] != "auto":
            from IQ_beta.iq_formats import detect_iq_format
            got = detect_iq_format(path) if os.path.isfile(path) else None
            if got not in (None, o["format"]):
                msg += f" (the file looks like {got}, not {o['format']})"
        return dict(input=path, error=msg)


def _job(args):
    return convert_file(*args)


def _ignore_sigint():
    import signal
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def show_info(files, fmt):
    import numpy as np
    from datetime import datetime, timezone
    from IQ_beta.iq_formats import open_iq_source
    bad = 0
    for p in files:
        gp.check()
        try:
            s = open_iq_source(p, fmt)
        except Exception as e:
            print(f"{os.path.basename(p)}: FAILED {e}")
            bad += 1
            continue
        try:
            m = s.meta
            az, el, t, _prt, tr, sw, _fx = s.pulse_info()
            prt = f"{m['prt_s'] * 1e6:.0f}" + (f"/{m['prt_long_s'] * 1e6:.0f}" if m.get("staggered") else "")
            when = datetime.fromtimestamp(float(t[0]), timezone.utc)
            print(f"{os.path.basename(p)}: {m['format']} {m.get('radar_name') or 'Unknown'}  "
                  f"{when:%Y-%m-%d %H:%M:%S}.{when.microsecond // 1000:03d} UTC, {float(t[-1] - t[0]):.1f} s  "
                  f"{len(t)} pulses x {m['ngates']} gates ({m['gate_spacing_m']:g} m), PRT {prt} us, "
                  f"{'dual' if m.get('dual_pol') else 'single'}-pol, {'RHI' if m.get('is_rhi') else 'PPI'}, "
                  f"{len(np.unique(sw))} sweep(s), az {az[0]:.1f} to {az[-1]:.1f}, el {np.nanmedian(el):.1f}"
                  + (", antenna transition" if np.mean(tr) > 0.5 else ""))
        finally:
            s.close()
    return 1 if bad else 0


def run_args(a):
    o = dict(vars(a))
    if o.get("dealias") == "uvm":
        os.environ["GURT_UVM_VMAX"] = str(o["uvm_vmax"]) if o.get("uvm_vmax") else "auto"
    if o.get("phase_code"):
        os.environ["GURT_PHASE_CODE"] = o["phase_code"]
        os.environ["GURT_CODE_OFFSET"] = str(o.get("code_offset") or "auto")
        os.environ["GURT_CODE_SIGN"] = str(o.get("code_sign") or "auto")
    o.pop("fn", None)                                    # not picklable, and the workers do not need it
    if isinstance(o["products"], str):
        o["products"] = parse_products(o["products"])
    if o.get("phase_code") and o["products"] == parse_products("all"):   # default products: the second-trip ones come with them
        from IQ_beta.products import PRODUCT_SPECS
        o["products"].update({s["key"]: s["default_name"] for s in PRODUCT_SPECS if s.get("coded")})
    if o["cal"] and not os.path.isfile(o["cal"]):
        sys.exit(f"error: calibration file {o['cal']} not found")
    files, other = find_inputs(a.paths, a.format, a.recursive)
    if not files:
        sys.exit(f"error: no {'I/Q' if a.format == 'auto' else a.format} files found"
                 + (f" ({other} other file(s) there)" if other else ""))
    if other:
        print(f"{other} other file(s) passed over")
    if a.info:
        return show_info(files, a.format)
    out = Output(a.output)
    t0 = time.time()
    try:
        done, failed = (_run_continuous if a.continuous else _run_batch)(files, o, out, a)
    except KeyboardInterrupt:
        gp.end()
        print(f"Stopped. The {len(out.taken)} file(s) written so far are in {a.output}")
        return 130
    finally:
        out.close()
    gp.end()
    print(f"Done: {done}, {len(failed)} failed, {time.time() - t0:.1f} s. Output: {a.output}")
    return 1 if failed or not out.taken else 0


def _run_batch(files, o, out, a):
    print(f"{len(files)} I/Q file(s)" + (f", each cut at {a.az_cut:g} deg" if a.az_cut is not None else ""))
    jobs = [(p, o, out.scratch()) for p in files]
    total = len(jobs)
    failed, shown, converted = [], set(), 0

    def finish(n, r):
        nonlocal converted
        name = os.path.basename(r["input"])
        if "error" in r:
            failed.append(r)
            gp.line(f"[{n}/{total}] FAILED {name}: {r['error']}")
            return
        kept = out.keep(r["outputs"])
        converted += bool(kept)
        for note in r["notes"]:
            if note not in shown:
                shown.add(note)
                gp.line(f"note ({name}): {note}")
        if not kept:
            gp.line(f"[{n}/{total}] {name}: no sweeps left to write")
        elif a.verbose:
            dest = os.path.basename(kept[0]) if len(kept) == 1 else f"{len(kept)} files"
            gp.line(f"[{n}/{total}] {name} -> {dest}  ({r['sweeps']} sweep(s), {r['rays']} rays, {r['seconds']:.1f} s)")
        else:
            gp.counter(n, total)

    if a.jobs > 1 and total > 1:
        from concurrent.futures import ProcessPoolExecutor
        ex = ProcessPoolExecutor(max_workers=min(a.jobs, total), initializer=_ignore_sigint)
        try:
            for n, r in enumerate(ex.map(_job, jobs), 1):
                finish(n, r)
                gp.check()
        except KeyboardInterrupt:
            for p in list((getattr(ex, "_processes", None) or {}).values()):
                p.terminate()
            ex.shutdown(wait=False, cancel_futures=True)
            raise
        ex.shutdown()
    else:
        for n, j in enumerate(jobs, 1):
            gp.check()
            finish(n, _job(j))
    return f"{converted} of {total} file(s) converted, {len(out.taken)} written", failed


def _run_continuous(files, o, out, a):
    st = _stream(o)
    if a.jobs > 1:
        print("note: -j has no effect with --continuous (one stream, processed in order)")
    files = st.sort(files)
    print(f"{len(files)} I/Q file(s) as one stream of pulses, new sweep at {a.az_cut or 0.0:g} deg")
    if not a.verbose:
        st.on_file = gp_counter
    short = 0
    for vol in st.run(files):
        if not _adjust(vol, o, rotate=False).sweeps:
            short += 1
            continue
        kept = out.keep(_write(vol, o, out.scratch()))
        if a.verbose:
            s = vol.sweeps[0]
            gp.line(f"sweep {len(out.taken)}: {len(s.azimuth)} rays x {len(s.ranges)} gates, "
                    f"az {float(s.azimuth[0]):.1f} to {float(s.azimuth[-1]):.1f}, el {float(s.fixed_angle):.1f} -> "
                    f"{os.path.basename(kept[0])}")
    if short:
        gp.line(f"{short} sweep(s) with fewer than {a.min_sweep_rays} rays left out")
    return f"{len(files)} file(s) -> {len(out.taken)} sweep(s)", st.failed


def gp_counter(i, n, path):
    gp.counter(i, n)
