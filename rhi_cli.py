# SPDX-License-Identifier: GPL-2.0-only
# GURT - Copyright (C) the GURT authors.
# This program is free software; you can redistribute it and/or modify it under
# the terms of the GNU General Public License version 2 as published by the
# Free Software Foundation. It is distributed WITHOUT ANY WARRANTY; see the
# file LICENSE for details.
"""gurt_cli.py rhi FILE --az 123 [--field DBZ ...] -o outdir : synthesized RHI (height vs range) from a volume's PPIs."""
import os
import sys


def add_args(p):
    p.add_argument("file", help="a volume file (CfRadial, DORADE...) or a folder of DORADE sweepfiles of one volume")
    p.add_argument("--az", type=float, nargs="+", required=True, help="azimuth(s) in degrees to cut along")
    p.add_argument("--field", nargs="+", default=None, help="field(s) to plot (default: the reflectivity field)")
    p.add_argument("-o", "--output", default="rhi_out", help="output folder (default rhi_out)")
    p.add_argument("--max-range", type=float, default=None, help="furthest ground range, km")
    p.add_argument("--max-height", type=float, default=None, help="highest height, km (default: top beam, at most 25)")
    p.add_argument("--dx", type=float, default=250.0, help="grid spacing along range, m (default 250)")
    p.add_argument("--dz", type=float, default=250.0, help="grid spacing in height, m (default 250)")
    p.add_argument("--width", type=float, default=0.0, help="average the rays within this azimuth width, degrees (default: nearest ray)")
    p.add_argument("--max-gap", type=float, default=2.5, help="leave empty where two beams are further apart than this, km (default 2.5)")
    p.add_argument("--csv", action="store_true", help="also write each cross-section as CSV")
    p.add_argument("--format", default="png", choices=["png", "pdf", "svg"])


def run_args(a):
    import glob
    from gurt_core import load_radar_file
    import gurt_recipe as gr
    from edit import rhi
    src = a.file
    if os.path.isdir(src):
        files = sorted(glob.glob(os.path.join(src, "*")))
        files = [f for f in files if os.path.isfile(f)]
    else:
        files = [src]
    if not files:
        sys.exit("error: no files found")
    vol = gr._load_group(files) if len(files) > 1 else load_radar_file(files[0])
    names = a.field or [next((f for f in ("DBZ", "DZ", "REF", "ZH", "DBZH", "DBZC") if f in vol.sweeps[0].fields), None)]
    if names[0] is None:
        sys.exit("error: no reflectivity field found; name one with --field")
    os.makedirs(a.output, exist_ok=True)
    base = os.path.splitext(os.path.basename(files[0]))[0]
    n = 0
    for f in names:
        for az in a.az:
            try:
                r = rhi.synth_rhi(vol, az, f, a.max_range, a.dx, a.dz, a.max_height, a.width, a.max_gap)
            except ValueError as e:
                print(f"skipped {f} az {az:g}: {e}")
                continue
            stem = os.path.join(a.output, f"{base}_{f}_az{az:g}")
            print("wrote", rhi.plot_rhi(r, stem + "." + a.format))
            if a.csv:
                rhi.save_csv(r, stem + ".csv")
                print("wrote", stem + ".csv")
            n += 1
    return 0 if n else 1
