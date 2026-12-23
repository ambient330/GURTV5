# SPDX-License-Identifier: GPL-2.0-only
# GURT - Copyright (C) the GURT authors.
# This program is free software; you can redistribute it and/or modify it under
# the terms of the GNU General Public License version 2 as published by the
# Free Software Foundation. It is distributed WITHOUT ANY WARRANTY; see the
# file LICENSE for details.
"""GURT-edit: Run the OPAWS programs (oban, dualdop; D. Dowell et al.) from GURT as separate programs.

GURT contains no OPAWS code: this module only prepares what those programs read and reads back what they write.
You build OPAWS yourself and point GURT at the folder holding the `oban` and `dualdop` executables
(`--opaws-dir`, or the OPAWS_DIR environment variable); `ncgen` (netCDF tools) must be on the PATH, because OPAWS
calls it to write its netCDF files.

Per target time and radar the pipeline is:
  1. the loaded sweep (with any --mask edits) is written with GURT's DORADE exporter,
  2. rewritten as the little-endian, old-descriptor DORADE that the OPAWS reader needs (`to_opaws_dorade`),
  3. `oban` grids it (Cartesian output, one level, Barnes; the vortex motion moves every ray to the central time),
  4. `dualdop` synthesizes the wind from the two gridded radial velocities.
"""
import datetime as _dt
import math
import os
import shutil
import struct
import subprocess
import tempfile

import numpy as np

from edit import oban as _oban


KAPPA_FLOOR = 0.01


class OpawsError(RuntimeError):
    pass


def find_executables(opaws_dir=None):
    """(oban, dualdop) executable paths from `opaws_dir` (or $OPAWS_DIR); ncgen must be on the PATH."""
    d = opaws_dir or os.environ.get("OPAWS_DIR")
    if not d:
        raise OpawsError("OPAWS is not set up: give --opaws-dir FOLDER (the folder with your compiled `oban` and `dualdop`) "
                         "or set the OPAWS_DIR environment variable")
    found = []
    for name in ("oban", "dualdop"):
        hit = None
        for sub in ("", "bin"):
            for ext in ("", ".exe"):
                p = os.path.join(d, sub, name + ext)
                if os.path.isfile(p) and os.access(p, os.X_OK):
                    hit = p
                    break
            if hit:
                break
        if not hit:
            raise OpawsError(f"no executable `{name}` in {d}; build OPAWS first (see RECIPES.md, 'OPAWS dual-Doppler')")
        found.append(os.path.abspath(hit))
    if shutil.which("ncgen") is None:
        raise OpawsError("OPAWS writes netCDF through the `ncgen` program, which was not found on the PATH "
                         "(install the netCDF tools, e.g. `apt install netcdf-bin`)")
    return found[0], found[1]


def _formats():
    from exporters import dorade_lrose as D
    return {b"COMM": D._F_COMM, b"VOLD": D._F_VOLD, b"RADD": D._F_RADD, b"CFAC": D._F_CFAC, b"PARM": D._F_PARM,
            b"SWIB": D._F_SWIB, b"ASIB": D._F_ASIB, b"RYIB": D._F_RYIB}


def to_opaws_dorade(src, dst):
    """Rewrite a big-endian DORADE sweep file (as GURT writes) in the layout OPAWS reads: little-endian, 144-byte RADD
    and 104-byte PARM, a CFAC block, and a CELV block of gate ranges built from the CSFD block.  A file that is already
    little-endian is copied unchanged.  Returns the number of rays' worth of RDAT blocks written."""
    b = open(src, "rb").read()
    if len(b) < 12 or b[:4] not in (b"COMM", b"SSWB", b"VOLD"):
        raise OpawsError(f"{src}: not a DORADE sweep file")
    be = 8 <= struct.unpack(">i", b[4:8])[0] < 100000
    if not be:
        shutil.copyfile(src, dst)
        return 0
    FMT = _formats()
    OLD = {b"RADD": 144, b"PARM": 104}
    out = bytearray(); pos = 0; binfmt = {}; nrdat = 0
    while pos + 8 <= len(b):
        ident = b[pos:pos + 4]
        (n,) = struct.unpack(">i", b[pos + 4:pos + 8])
        if n < 8 or pos + n > len(b):
            raise OpawsError(f"{src}: damaged DORADE descriptor {ident!r}")
        blk = b[pos:pos + n]
        if ident in FMT:
            f = FMT[ident]; size = struct.calcsize(f)
            vals = struct.unpack(f, blk[:size])
            conv = struct.pack(f.replace(">", "<"), *vals)
            if ident == b"PARM":
                binfmt[vals[2].split(b"\0")[0].strip()] = vals[11]
            if ident in OLD:
                conv = conv[:OLD[ident]]
                conv = conv[:4] + struct.pack("<i", OLD[ident]) + conv[8:]
            elif size != n:
                conv += blk[size:]
            out += conv
            if ident == b"RADD":
                out += b"CFAC" + struct.pack("<i", 72) + bytes(64)          # "no corrections"
        elif ident == b"CSFD":
            _, _, nseg, r0 = struct.unpack(">4siif", blk[:16])
            spacing = struct.unpack(">8f", blk[16:48]); cells = struct.unpack(">8h", blk[48:64])
            rng, r = [], r0
            for k in range(nseg):
                for _ in range(cells[k]):
                    rng.append(r); r += spacing[k]
            out += b"CELV" + struct.pack("<ii", 12 + 4 * len(rng), len(rng)) + struct.pack("<%df" % len(rng), *rng)
        elif ident == b"CELV":
            out += ident + struct.pack("<i", n) + b"".join(blk[8 + 4 * i:12 + 4 * i][::-1] for i in range((n - 8) // 4))
        elif ident == b"RDAT":
            name = blk[8:16].split(b"\0")[0].strip()
            k = {1: 1, 2: 2, 3: 4, 4: 4}.get(binfmt.get(name, 2), 2)
            body = blk[16:]
            if k > 1:
                m = len(body) - len(body) % k
                body = b"".join(body[i:i + k][::-1] for i in range(0, m, k)) + body[m:]
            out += ident + struct.pack("<i", n) + blk[8:16] + body
            nrdat += 1
        else:                                                      # COMM, SSWB, RKTB, NULL ...: only the length changes
            out += ident + struct.pack("<i", n) + blk[8:]
        pos += n
        if ident == b"NULL":
            break
    if not bytes(out).endswith(b"NULL" + struct.pack("<i", 8)):
        out += b"NULL" + struct.pack("<i", 8)
    with open(dst, "wb") as fh:
        fh.write(bytes(out))
    return nrdat


def pick_reflectivity(sw, vel_field):
    """A field of the sweep to hand to OPAWS as 'reflectivity' (it is carried along, not used for the wind): a DBZ-like
    name if there is one, else any other field, else the velocity field itself."""
    names = list(sw.fields)
    for pat in ("DBZ", "DZ", "DBM", "REF", "ZH", "MM", "CZ", "DBT"):
        for n in names:
            if n != vel_field and pat in n.upper():
                return n
    for n in names:
        if n != vel_field:
            return n
    return vel_field


def beam_height_km(range_km, elev_deg, radar_alt_km, ref_alt_km):
    """Beam-center height (km) above `ref_alt_km` at ground range-ish `range_km` (4/3 earth radius)."""
    e = math.radians(float(elev_deg))
    return range_km * math.sin(e) + range_km ** 2 / (2.0 * 4.0 / 3.0 * 6371.0) + radar_alt_km - ref_alt_km


def gate_heights(sw, field, grid, origin, radar_alt_km, ref_alt_km):
    """(x, y, height) of the valid gates of a sweep inside the grid window: x, y km in the grid's frame, height km above
    `ref_alt_km` (4/3 earth radius)."""
    x0, y0, dx, dy, nx, ny = grid
    x, y, _, ri, _ = _oban.sweep_points(sw, field, 0.0, None, origin)
    k = (x >= x0 - 3 * dx) & (x <= x0 + dx * (nx + 3)) & (y >= y0 - 3 * dy) & (y <= y0 + dy * (ny + 3))
    if not k.any():
        return np.zeros(0), np.zeros(0), np.zeros(0)
    el = np.asarray(sw.elevation, float)[ri[k]]
    rng = np.hypot(x[k] - origin[0], y[k] - origin[1])
    e = np.radians(el)
    return x[k], y[k], rng * np.sin(e) + rng ** 2 / (2.0 * 4.0 / 3.0 * 6371.0) + radar_alt_km - ref_alt_km


def _weight_map(g, grid, z, vsp, kappa):
    """Barnes weight sum at every grid point for gates g = (x, y, h) with the vertical weight of level z."""
    x0, y0, dx, dy, nx, ny = grid
    x, y, h = g
    w = np.exp(-((z - h) ** 2) / vsp)
    H, _, _ = np.histogram2d(y, x, bins=[ny, nx], range=[[y0 - dy / 2, y0 + dy * (ny - 0.5)], [x0 - dx / 2, x0 + dx * (nx - 0.5)]],
                             weights=w)
    for axis, d in ((0, dy), (1, dx)):
        m = int(math.ceil(3.0 * math.sqrt(kappa) / d))
        kern = np.exp(-((np.arange(-m, m + 1) * d) ** 2) / kappa)
        H = np.apply_along_axis(lambda v: np.convolve(v, kern, mode="same"), axis, H)
    return H


def auto_level(g1, g2, grid, kappa1, kappa2, minsum=1.0, vsp=0.01):
    """(z_km, vsp_km2) for the one grid level.  OPAWS fills a grid point only if the Barnes weights of the gates around it
    add up to more than `minsum`, and the weight of a gate falls off with its height distance from the level.  Each candidate
    level is scored by the number of grid points that both radars can fill; the best is taken, and the vertical smoothing
    parameter (at least `vsp`) is widened if the beams are far from the level."""
    if g1[0].size == 0 or g2[0].size == 0:
        raise OpawsError("one of the radars has no valid gates in the analysis window")
    top = max(float(np.percentile(g1[2], 99)), float(np.percentile(g2[2], 99))) + 0.05
    best, bz = -1.0, 0.0
    for z in np.arange(0.0, max(top, 0.1), 0.005):
        w1, w2 = _weight_map(g1, grid, z, vsp, kappa1), _weight_map(g2, grid, z, vsp, kappa2)
        both = (w1 > minsum) & (w2 > minsum)
        # grid points both can fill, then (to break ties on a plateau) how comfortably the weaker radar clears minsum
        sc = float(both.sum()) + 1e-3 * float(np.minimum(np.minimum(w1, w2), 10 * minsum).sum() / (10 * minsum))
        if sc > best + 1e-9:
            best, bz = sc, float(z)
    off = max(abs(bz - float(np.median(g1[2]))), abs(bz - float(np.median(g2[2]))))
    return bz, max(vsp, 1.5 * (off / 2.0) ** 2)


def _obin_text(radar, galt_grid, grid, z_km, when, motion, vel, dbz, hsp, vsp, gamma, npass, minsum, mincount, minrange,
               sweep, base):
    """The text of an OPAWS `oban` parameter file (Barnes, Cartesian output, one sweep, one level)."""
    lon, lat, alt = radar
    glon, glat, galt = galt_grid
    x0, y0, dx, dy, nx, ny = grid
    lines = [
        f"{lon:.7f} {lat:.7f} {alt:.4f}",
        f"{glon:.7f} {glat:.7f} {galt:.4f}",
        "0",
        f"{nx} {ny} 1",
        f"{dx:.5f} {dy:.5f} 0.100",
        f"{x0:.5f} {y0:.5f} {z_km:.4f}",
        f"{when.year:04d} {when.month:02d} {when.day:02d} {when.hour:02d} {when.minute:02d} {when.second:02d}",
        f"{motion[0]:.3f} {motion[1]:.3f}",
        "2", f"'{vel}'", f"'{dbz}'",
        "2", f"{hsp:.6f}", f"{vsp:.6f}",
        "0", f"{int(mincount)}, {float(minsum):.3f}", f"{minrange:.3f}",
        "0", "0", "0", "0", "0", "0.0", "0.0",
        str(int(npass)), f"{gamma:.4f}",
        "1", f"'{sweep}'",
        "1", f"'{base}.int'", f"'{base}.v5d'", f"'{base}.nc'",
    ]
    return "\n".join(lines) + "\n"


def _dual_text(nc1, nc2, vel, dbz, method, minbba, maxel, fill=1):
    return "\n".join(["1.0, 7.000", f"'{nc1}'", f"'{nc2}'", "2", "'dual.synth'", "'dual.v5d'", "'dual.nc'",
                      "4", f"'{vel}'", f"'{dbz}'", "'AZ'", "'EL'", "4", f"'{vel}'", f"'{dbz}'", "'AZ'", "'EL'",
                      str(int(fill)), str(int(method)), f"{minbba:.1f}", f"{maxel:.1f}"]) + "\n"


def _run(exe, cwd, stdin, timeout, what):
    try:
        p = subprocess.run([exe], cwd=cwd, input=stdin, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        raise OpawsError(f"{what} did not finish in {timeout} s")
    txt = (p.stdout or "") + (p.stderr or "")
    with open(os.path.join(cwd, "log.txt"), "w") as fh:
        fh.write(txt)
    if p.returncode != 0 or "finished" not in txt:
        tail = "\n".join(txt.strip().splitlines()[-6:])
        raise OpawsError(f"{what} failed (exit {p.returncode}); last lines:\n{tail}\n(full log: {cwd}/log.txt)")
    return txt


def _read_nc(path, names):
    try:
        import netCDF4
    except ImportError:
        raise OpawsError("reading OPAWS output needs the netCDF4 package")
    out = {}
    with netCDF4.Dataset(path) as nc:
        nc.set_auto_mask(False)
        for k in names:
            if k in nc.variables:
                a = np.asarray(nc[k][:], float)
                a = a[0, 0] if a.ndim == 4 else a
                a[a < -900.0] = np.nan                         # OPAWS marks missing data -32768 (-1000 in text files)
                out[k] = a
    return out


def read_dual(path):
    """u, v, w, vorticity (1/s, from OPAWS' VORTZ, stored in 1e-4 1/s) and the two radial velocities as (ny, nx) arrays."""
    d = _read_nc(path, ("U", "V", "W", "VORTZ", "VR1", "VR2"))
    if "U" not in d:
        raise OpawsError(f"{path} has no U wind")
    d["VORTZ"] = d["VORTZ"] * 1e-4 if "VORTZ" in d else None
    return d


def _sweep_index(vol, sw):
    return next(i for i, s in enumerate(vol.sweeps) if s is sw)


def prepare_sweep(vol, sw, vel, dbz, outdir, tag):
    """Write one sweep (velocity + reflectivity fields) in OPAWS' DORADE layout; returns (path, vel_name, dbz_name).
    A sweep with no second field gets a temporary constant 'DBZ' field, because OPAWS wants two names."""
    from exporters import write_dorade
    from exporters.dorade_writer import dorade_names
    os.makedirs(outdir, exist_ok=True)
    added = None
    if dbz == vel:
        added = "DBZ" if "DBZ" not in sw.fields else None
        if added:
            sw.fields[added] = np.ma.array(np.zeros(np.shape(sw.fields[vel]), "float32"), mask=np.ma.getmaskarray(sw.fields[vel]))
            dbz = added
    try:
        fields = [vel, dbz]
        paths = write_dorade(vol, outdir, sweep_indices=[_sweep_index(vol, sw)], fields=fields)
    finally:
        if added:
            del sw.fields[added]
    nm = dorade_names(fields)
    dst = os.path.join(outdir, f"{tag}.swp")
    to_opaws_dorade(paths[0], dst)
    os.remove(paths[0])
    for n in (nm[vel], nm[dbz]):
        if len(n) > 8:
            raise OpawsError(f"field name {n!r} is longer than the 8 characters OPAWS allows")
    return dst, nm[vel], nm[dbz]


def _nearest(times, t):
    return int(np.argmin(np.abs(np.asarray(times, float) - t)))


def retrieve_dual_opaws(rows1, ts1, rows2, ts2, origin2, base_unix, targets, grid, field, motion, centers, opts,
                        log=print):
    """Per target time: grid both radars' nearest sweeps with OPAWS `oban` (the motion carries each ray to the target
    time) and synthesize with `dualdop`.  `rows` are (path, vol, sweep) tuples with scan times `ts` (s after `base_unix`);
    `grid` is (x0, y0, dx, dy, nx, ny) km in the first radar's frame; `centers` the vortex center per target (for vt and
    vrad).  `opts`: dict with dir, method, z, vsp, maxel, minbba, kappa, gamma, npass, minsum, mincount, minrange, keep,
    timeout.  Returns a list of dicts (u, v, speed, vt, vrad, w, vortz, info)."""
    from edit import dualdop
    oban_exe, dual_exe = find_executables(opts.get("dir"))
    v1, v2 = rows1[0][1], rows2[0][1]
    alt1, alt2 = float(v1.altitude) / 1000.0, float(v2.altitude) / 1000.0
    xc = (grid[0] + grid[2] * (grid[4] - 1) / 2.0, grid[1] + grid[3] * (grid[5] - 1) / 2.0)
    kap = []
    for (rows, org) in ((rows1, (0.0, 0.0)), (rows2, origin2)):
        k = opts.get("kappa")
        # OPAWS only fills a grid point whose weights add up to more than `minsum`, so the data-spacing kappa that GURT's
        # own analysis uses leaves most of the grid empty; keep it at least KAPPA_FLOOR unless it is given
        kap.append(float(k) if k is not None else max(_oban.auto_kappa(rows[0][2], (xc[0] - org[0], xc[1] - org[1])), KAPPA_FLOOR))
    log(f"OPAWS: Barnes kappa {kap[0]:.4f} km2 (first radar), {kap[1]:.4f} km2 (second radar)"
        + ("" if opts.get("kappa") is not None else f" (at least {KAPPA_FLOOR:g}: OPAWS needs summed weights above minsum)"))
    if opts.get("z") is None or opts.get("vsp") is None:
        g1 = gate_heights(rows1[0][2], field, grid, (0.0, 0.0), alt1, alt1)
        g2 = gate_heights(rows2[0][2], field, grid, origin2, alt2, alt1)
        z_auto, vsp_auto = auto_level(g1, g2, grid, kap[0], kap[1], opts["minsum"], opts.get("vsp") or 0.01)
    z = opts["z"] if opts.get("z") is not None else z_auto
    vsp = opts["vsp"] if opts.get("vsp") is not None else vsp_auto
    log(f"OPAWS: one grid level at z = {z * 1000:.0f} m above the first radar, vertical smoothing {vsp:.4f} km2 "
        f"({'chosen so that both radars fill the most grid points' if opts.get('z') is None else 'as given'})")
    work_root = opts.get("keep") or tempfile.mkdtemp(prefix="gurt_opaws_")
    os.makedirs(work_root, exist_ok=True)
    out = []
    try:
        for k, t in enumerate(targets):
            when = _dt.datetime.fromtimestamp(round(base_unix + t), _dt.timezone.utc)
            wd = os.path.join(work_root, f"t{k:03d}")
            nc = []
            info = []
            for tag, rows, tss, org, kk in (("r1", rows1, ts1, (0.0, 0.0), kap[0]), ("r2", rows2, ts2, origin2, kap[1])):
                i = _nearest(tss, t)
                path, vol, sw = rows[i]
                dbz = pick_reflectivity(sw, field)
                d = os.path.join(wd, tag)
                swp, vname, dname = prepare_sweep(vol, sw, field, dbz, d, tag)
                lon, lat = float(vol.longitude), float(vol.latitude)
                glon, glat = float(v1.longitude), float(v1.latitude)
                # OPAWS places the grid by the radar's lon/lat relative to the grid origin (the first radar)
                with open(os.path.join(d, "obin"), "w") as fh:
                    fh.write(_obin_text((lon, lat, float(vol.altitude) / 1000.0), (glon, glat, alt1), grid, z, when, motion,
                                        vname, dname, kk, vsp, opts["gamma"], opts["npass"], opts["minsum"], opts["mincount"],
                                        opts["minrange"], os.path.basename(swp), tag))
                _run(oban_exe, d, "obin\n", opts.get("timeout", 900), f"OPAWS oban ({tag}, target {t:.1f} s)")
                nc.append(os.path.join("..", tag, f"{tag}.nc"))
                info.append((os.path.basename(path), tss[i] - t, vname, dname))
            dd = os.path.join(wd, "dd")
            os.makedirs(dd, exist_ok=True)
            with open(os.path.join(dd, "dual.in"), "w") as fh:
                fh.write(_dual_text(nc[0], nc[1], info[0][2], info[0][3], opts["method"], opts["minbba"], opts["maxel"]))
            _run(dual_exe, dd, "dual.in\n", opts.get("timeout", 900), f"OPAWS dualdop (target {t:.1f} s)")
            r = read_dual(os.path.join(dd, "dual.nc"))
            comp = dualdop.vortex_components(r["U"], r["V"], grid, centers[k], motion)
            out.append({"u": r["U"], "v": r["V"], "speed": np.hypot(r["U"], r["V"]), "vt": comp["vt"], "vrad": comp["vrad"],
                        "w": r.get("W"), "vortz": r.get("VORTZ"), "info": info})
            for n, (fn, dt_, _, _) in zip(("first radar", "second radar"), info):
                if abs(dt_) > 10.0:
                    log(f"  warning: target {t:.1f} s: the {n}'s nearest scan ({fn}) is {dt_:+.1f} s away; the vortex is moved with --motion")
        return out
    finally:
        if not opts.get("keep"):
            shutil.rmtree(work_root, ignore_errors=True)
