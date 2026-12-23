# SPDX-License-Identifier: GPL-2.0-only
# GURT - Copyright (C) the GURT authors.
# This program is free software; you can redistribute it and/or modify it under
# the terms of the GNU General Public License version 2 as published by the
# Free Software Foundation. It is distributed WITHOUT ANY WARRANTY; see the
"""Headless GURT command line: run an editing recipe over a folder of radar files.

    python gurt_cli.py run recipe.json /data/in -o /data/out [-j 4] [--dry-run]
    python gurt_cli.py pipeline pipeline.json /data/in -o /data/out   # several recipes in stages, each reading the last one's output
    python gurt_cli.py validate recipe.json          # (or a pipeline file)
    python gurt_cli.py ops
    python gurt_cli.py init recipe.json      # write an example recipe
    python gurt_cli.py iq /data/iq -o /data/out      # I/Q files (IWRF, RVP, RadarKit, TDWR, frxx) -> CfRadial / DORADE
    python gurt_cli.py iq /data/iq -o /data/out --continuous --az-cut 135   # one stream of pulses, cut at 135 deg
    python gurt_cli.py tormodel params.txt --grid --time 60 -o wind.csv   # DREADER tormodel (see tormodel.py)
    python gurt_cli.py tormodel params.txt --folder /data/scans --maxgrid --swath -o swath.txt   # max over a folder's scans
    python gurt_cli.py tormodel --example > params.txt                  # example tormodel parameter file

No Tk / vispy needed. Set GURT_NO_NATIVE=1 to skip libgurt and use the Python fallback.
"""

import argparse
import json
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (_HERE, os.path.join(_HERE, "gui")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import gurt_progress as gp
import gurt_recipe as gr

EXAMPLE = gr.new_recipe([
    {"op": "despeckle", "field": "VE", "radius": 2, "min_good": 12, "max_pass": 3, "out": "VE-edit"},
    {"op": "deglitch", "field": "VE-edit", "radius": 2, "thresh": 15.0, "gapfill": True},
    {"op": "smooth_velmag", "field": "VE-edit", "length_m": 200, "out": "VMAG"},
])


def _worker(args):
    path, rec, out_dir = args
    t0 = time.time()
    try:
        r = gr.process_file(path, rec, out_dir)
        r["seconds"] = round(time.time() - t0, 2)
        return r
    except Exception as e:                      # keep going; report at the end
        return {"input": path if isinstance(path, str) else path[0], "error": f"{type(e).__name__}: {e}"}


def run_folder(rec, label, folder, out_dir, jobs=1, verbose=False, dry_run=False, log=None):
    """Run one recipe over every input in *folder*, writing to *out_dir*. Returns (exit code, results)."""
    if not os.path.isdir(folder):
        sys.exit(f"error: {folder} is not a folder")
    files = gr.list_input_files(rec, folder)
    if not files:
        sys.exit(f"error: no files match {rec['input']['glob']!r} in {folder}")
    print(f"Recipe: {label}  ({len(rec['steps'])} steps)")
    for i, s in enumerate(rec["steps"], 1):
        print(f"  {i}. {gr.describe_step(s)}")
    print(f"{len(files)} input file(s) in {folder}")
    if dry_run:
        from gurt_core import load_radar_file
        try:
            vol = load_radar_file(files[0])
            have = gr.check_fields(vol.field_names, rec["steps"])
        except Exception as e:
            sys.exit(f"dry run failed on {os.path.basename(files[0])}: {e}")
        print(f"Dry run OK on {os.path.basename(files[0])}; output fields: {', '.join(have)}")
        return 0, []
    os.makedirs(out_dir, exist_ok=True)
    groups = gr.group_inputs(files)
    if len(groups) != len(files):
        print(f"{len(files)} sweepfile(s) form {len(groups)} volume(s); each volume is processed and written once")
    jobs_l = [(g if len(g) > 1 else g[0], rec, out_dir) for g in groups]
    results = []
    t0 = time.time()
    try:
        if jobs > 1 and len(jobs_l) > 1:
            from concurrent.futures import ProcessPoolExecutor
            ex = ProcessPoolExecutor(max_workers=jobs, initializer=_ignore_sigint)
            try:
                for n, r in enumerate(ex.map(_worker, jobs_l), 1):
                    results.append(r); _report(n, len(jobs_l), r, verbose)
                    gp.check()
            except KeyboardInterrupt:
                for p in list(getattr(ex, "_processes", {}).values()):   # stop the workers now, not after their files
                    try:
                        p.terminate()
                    except Exception:
                        pass
                ex.shutdown(wait=False, cancel_futures=True)
                raise
            else:
                ex.shutdown()
        else:
            for n, j in enumerate(jobs_l, 1):
                gp.check()
                r = _worker(j); results.append(r); _report(n, len(jobs_l), r, verbose)
    except KeyboardInterrupt:
        gp.end()
        print(f"Stopped after {len(results)} of {len(jobs_l)} volume(s). Output so far is in {out_dir}")
        return 130, results
    gp.end()
    bad = [r for r in results if "error" in r]
    print(f"Done: {len(results) - len(bad)} written, {len(bad)} failed, "
          f"{time.time() - t0:.1f} s. Output: {out_dir}")
    if log:
        with open(log, "w", encoding="utf-8") as f:
            json.dump({"recipe": rec, "results": results}, f, indent=2)
        print(f"Log: {log}")
    return (1 if bad else 0), results


def cmd_run(a):
    rec = gr.load_recipe(a.recipe)
    rc, _ = run_folder(rec, a.recipe, a.folder, a.output, a.jobs, a.verbose, a.dry_run, a.log)
    return rc


def cmd_pipeline(a):
    """Run the stages of a pipeline file in order. Stage 1 reads the input folder; every later stage reads the files
    the stage before it wrote; the last stage writes to the output folder."""
    import shutil
    pl = gr.load_pipeline(a.pipeline)
    stages = pl["stages"]
    keep = pl["keep_intermediate"] or a.keep
    print(f"Pipeline: {a.pipeline}  ({len(stages)} stage(s))")
    for i, (name, rp) in enumerate(stages, 1):
        print(f"  stage {i}: {name}  [{rp}]")
    if a.dry_run:
        rc, _ = run_folder(gr.load_recipe(stages[0][1]), stages[0][0], a.folder, a.output, dry_run=True)
        print("Dry run checked stage 1 only; later stages depend on what the earlier ones write.")
        return rc
    work = os.path.join(a.output, "_stages")
    folder, final_rc, made = a.folder, 0, []
    for i, (name, rp) in enumerate(stages, 1):
        last = i == len(stages)
        out = a.output if last else os.path.join(work, f"{i:02d}_{name}")
        if not last:
            shutil.rmtree(out, ignore_errors=True)         # never mix in a previous run's files
        print(f"\n=== Stage {i}/{len(stages)}: {name} ===")
        rec = gr.load_recipe(rp)
        rc, results = run_folder(rec, name, folder, out, a.jobs, a.verbose, log=(a.log if last else None))
        if rc == 130:
            return rc
        if not last:
            made.append(out)
        if not any("error" not in r for r in results):
            sys.exit(f"error: stage {i} ({name}) produced no files, so the pipeline stops here")
        final_rc = final_rc or rc
        folder = out
    if made and not keep:
        shutil.rmtree(work, ignore_errors=True)
    elif made:
        print(f"\nIntermediate stage output kept in {work}")
    print(f"\nPipeline done. Final output: {a.output}")
    return final_rc


def _report(n, total, r, verbose=False):
    name = os.path.basename(r["input"]) + (f" (+{len(r['inputs']) - 1} more sweepfile(s))" if len(r.get("inputs", [])) > 1 else "")
    if "error" in r:
        gp.line(f"[{n}/{total}] FAILED {name}: {r['error']}")          # failures always get their own line
    elif verbose:
        gates = sum(s["gates"] for s in r["steps"])
        outs = r.get("outputs")
        dest = f"{len(outs)} DORADE sweepfile(s)" if outs else os.path.basename(r["output"])
        gp.line(f"[{n}/{total}] {name} -> {dest}  ({gates} gates changed, {r['seconds']} s)")
    else:
        gp.counter(n, total)


def _ignore_sigint():
    """Pool workers leave Ctrl+C to the parent, which then stops them cleanly."""
    import signal
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def cmd_validate(a):
    try:
        with open(a.recipe, "r", encoding="utf-8") as f:
            d = json.load(f)
        is_pl = isinstance(d, dict) and "gurt_pipeline" in d
    except Exception:
        is_pl = False
    if is_pl:
        pl = gr.load_pipeline(a.recipe)
        print(f"{a.recipe}: OK, pipeline of {len(pl['stages'])} stage(s)")
        for i, (name, rp) in enumerate(pl["stages"], 1):
            rec = gr.load_recipe(rp)
            print(f"  stage {i}: {name}  ({rec['output']['format']} output)")
            for j, s in enumerate(rec["steps"], 1):
                print(f"    {j}. {gr.describe_step(s)}")
        return 0
    rec = gr.load_recipe(a.recipe)
    print(f"{a.recipe}: OK, {len(rec['steps'])} step(s)")
    for i, s in enumerate(rec["steps"], 1):
        print(f"  {i}. {gr.describe_step(s)}")
    return 0


def cmd_ops(a):
    for op, (req, opt) in gr.OPS.items():
        print(f"{op}\n    {gr.OP_HELP[op]}")
        print(f"    required: {', '.join(req)}")
        if opt:
            print("    optional: " + ", ".join(f"{k}={v!r}" for k, v in opt.items()))
    return 0


def cmd_init(a):
    if os.path.exists(a.recipe) and not a.force:
        sys.exit(f"error: {a.recipe} exists (use --force)")
    gr.save_recipe(EXAMPLE, a.recipe)
    print(f"Wrote example recipe to {a.recipe}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="gurt_cli", description=__doc__.split("\n")[0])
    from gurt_version import __version__, CODENAME
    ap.add_argument("--version", action="version", version=f"GURT {__version__} ({CODENAME})")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run a recipe over a folder")
    r.add_argument("recipe"); r.add_argument("folder")
    r.add_argument("-o", "--output", required=False, default="gurt_out", help="output folder (default ./gurt_out)")
    r.add_argument("-j", "--jobs", type=int, default=1, help="parallel files (processes)")
    r.add_argument("--dry-run", action="store_true", help="validate against the first file, write nothing")
    r.add_argument("--log", help="write a JSON log of the run")
    r.add_argument("-v", "--verbose", action="store_true", help="print a line per file instead of a [n/total] counter")
    r.set_defaults(fn=cmd_run)
    pp = sub.add_parser("pipeline", help="run several recipes as stages, each reading the previous stage's output")
    pp.add_argument("pipeline"); pp.add_argument("folder")
    pp.add_argument("-o", "--output", default="gurt_out", help="final output folder (default ./gurt_out)")
    pp.add_argument("-j", "--jobs", type=int, default=1, help="parallel files (processes) within each stage")
    pp.add_argument("--keep", action="store_true", help="keep each stage's output under <output>/_stages")
    pp.add_argument("--dry-run", action="store_true", help="check the pipeline and stage 1 against the first file, write nothing")
    pp.add_argument("--log", help="write a JSON log of the last stage")
    pp.add_argument("-v", "--verbose", action="store_true")
    pp.set_defaults(fn=cmd_pipeline)
    v = sub.add_parser("validate", help="check a recipe or pipeline file"); v.add_argument("recipe"); v.set_defaults(fn=cmd_validate)
    o = sub.add_parser("ops", help="list available steps"); o.set_defaults(fn=cmd_ops)
    i = sub.add_parser("init", help="write an example recipe"); i.add_argument("recipe")
    i.add_argument("--force", action="store_true"); i.set_defaults(fn=cmd_init)
    iq = sub.add_parser("iq", help="convert I/Q files (IWRF, RVP, RadarKit, TDWR SMG1, frxxIQ) to CfRadial or DORADE")
    import iq_cli as _iq
    _iq.add_arguments(iq)
    iq.set_defaults(fn=lambda a: _iq.run_args(a))
    t = sub.add_parser("tormodel", help="analytic tornado wind model (DREADER tormodel): point / grid / maxgrid",
                       description="Pass --example to print an example parameter file.")
    import tormodel as _tm
    _tm.add_arguments(t)
    t.set_defaults(fn=lambda a: _tm.run_args(a))
    op_ = sub.add_parser("obanplot", help="GURT-style plots and statistics of an oban output (series, panels, map)")
    import oban_cli as _ob2
    _ob2.add_plot_arguments(op_)
    op_.set_defaults(fn=lambda a: _ob2.run_plot(a))
    fl = sub.add_parser("filelist", help="list the radar files of a folder into a text file (read it with @list.txt)")
    import scan_tools as _st
    _st.add_filelist_arguments(fl)
    fl.set_defaults(fn=lambda a: _st.run_filelist(a))
    mo = sub.add_parser("motion", help="vortex motion u, v (m/s) and centers from a detections CSV, for oban --motion / --follow")
    _st.add_motion_arguments(mo)
    mo.set_defaults(fn=lambda a: _st.run_motion(a))
    rh = sub.add_parser("rhi", help="synthesize an RHI (height vs range cross-section) along an azimuth from a volume's PPI sweeps")
    import rhi_cli as _rh
    _rh.add_args(rh)
    rh.set_defaults(fn=lambda a: _rh.run_args(a))
    aj = sub.add_parser("azjitter", help="estimate (and remove) the azimuth error that alternates between clockwise and counter-clockwise sweeps")
    import azjitter_cli as _aj
    _aj.add_arguments(aj)
    aj.set_defaults(fn=lambda a: _aj.run_args(a))
    ob = sub.add_parser("oban", help="objective analysis (Barnes / Cressman) of sweeps, 2-s averaging and time interpolation")
    import oban_cli as _ob
    _ob.add_arguments(ob)
    ob.set_defaults(fn=lambda a: _ob.run_args(a))
    try:
        import asce7_tornado as _a7
    except ImportError:                          # the lite release leaves this out
        _a7 = None
    if _a7 is not None:
        q = sub.add_parser("asce7", help="ASCE/SEI 7-22 Chapter 32 tornado loads from a tornado speed V_T")
        _a7.add_arguments(q)
        q.set_defaults(fn=lambda a: _a7.run_args(a))
    if (argv if argv is not None else sys.argv[1:])[:2] == ["tormodel", "--example"]:
        sys.stdout.write(_tm.EXAMPLE_PARAMS)
        return 0
    a = ap.parse_args(argv)
    try:
        return a.fn(a)
    except gr.RecipeError as e:
        sys.exit(f"recipe error: {e}")
    except KeyboardInterrupt:                    # Ctrl+C, or the in-app prompt's stop
        gp.end()
        print("Stopped.")
        return 130


if __name__ == "__main__":
    sys.exit(main())
