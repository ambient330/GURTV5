# SPDX-License-Identifier: GPL-2.0-only
# GURT - Copyright (C) the GURT authors.
# This program is free software; you can redistribute it and/or modify it under
# the terms of the GNU General Public License version 2 as published by the
# Free Software Foundation. It is distributed WITHOUT ANY WARRANTY; see the
# file LICENSE for details.
"""GURT-view
gui/console_core.py - the logic behind the in-app command prompt (no Tk, so it can be tested).

Two modes:
  * GURT commands - the same sub-commands as ``python gurt_cli.py`` (run, validate, ops, init, tormodel, asce7),
    plus cd / pwd / ls / help / clear. Runs in-process, so it also works inside the packaged .exe, where
    there is no separate python to call.
  * Python - one line at a time, with ``app``, ``volume``, ``sweep`` and ``np`` available.
"""
import contextlib
import os
import shlex
import traceback

CLI_HELP = """GURT command prompt. Commands are the same as gurt_cli.py:

  run RECIPE.json IN_DIR [-o OUT_DIR] [-j N] [--dry-run] [--log FILE]
  validate RECIPE.json
  ops                              list the recipe steps
  init RECIPE.json [--force]       write an example recipe
  iq FILES_OR_FOLDER -o OUT_DIR [--format iwrf|rvpts|rkc|smg1|frxx] [--continuous] [--az-cut DEG] [--dorade]
                                   convert I/Q files to CfRadial or DORADE
  tormodel PARAMS.txt --maxgrid --swath -o swath.txt     (add -h for every option)

plus:  cd DIR   pwd   dir (or ls) [DIR]   cls (or clear)   help   exit

Type  examples  (or  help examples ) for copy-and-edit template commands: recipe runs, libgurt/tormodel QC.

Quote paths that contain spaces. A leading "gurt" or "gurt_cli.py" is ignored, so pasted commands work.
Type python for a Python prompt (app, volume, sweep and np are defined); exit() comes back here.
Up and Down recall earlier commands.
"""

EXAMPLES = """Template commands - replace USER and the folder names. /mnt/c/... WSL paths are converted for you.

Recipe QC / batch (libgurt steps run when libgurt is found; otherwise the Python versions are used)
  validate C:\\Users\\USER\\Downloads\\climocopy.json
  run /mnt/c/users/USER/downloads/climocopy.json /mnt/c/users/USER/downloads/ok --dry-run
  run /mnt/c/users/USER/downloads/climocopy.json /mnt/c/users/USER/downloads/ok -o /mnt/c/users/USER/downloads/output -j 4 --log run.json
  ops
  init myrecipe.json

I/Q files -> CfRadial (or --dorade). --continuous = one stream of pulses, new sweep at 0 deg or at --az-cut
  iq C:\\Users\\USER\\Downloads\\TDWR_IQ -o C:\\Users\\USER\\Downloads\\output
  iq C:\\Users\\USER\\Downloads\\cow2 -o C:\\Users\\USER\\Downloads\\output --continuous --az-cut 135 --min-sweep-rays 50
  iq -h

Tornado model (tormodel)
  tormodel /mnt/c/users/USER/downloads/tormodel_params.txt --folder /mnt/c/users/USER/downloads/output --maxgrid --swath -o spencer.txt
  tormodel params.txt --point --xpos 500 --ypos 200 -o point.csv
  tormodel params.txt --grid --time 60 -o wind.csv
  tormodel params.txt --maxgrid -o max.csv
  tormodel -h

Tornado loads (ASCE 7-22 Ch.32) from a tornado speed in m/s:
  asce7 --vt 60 --z 10 --h 8 --enclosure enclosed

Tips: check the first file with --dry-run before a long run; --log run.json keeps a per-file record to
look for failures; quote any path that contains spaces.
"""

_PREFIXES = ("gurt", "gurt_cli", "gurt_cli.py")


def wsl_to_windows(arg):
    """/mnt/c/users/me/x.json -> C:\\users\\me\\x.json (a WSL path pasted into the Windows build); other text unchanged."""
    import re
    m = re.match(r"^/mnt/([a-zA-Z])(?:/(.*))?$", arg)
    if not m:
        return arg
    return m.group(1).upper() + ":\\" + (m.group(2) or "").replace("/", "\\")


def parse_command(line):
    """Split a command line into arguments. Windows paths keep their backslashes; quotes are removed."""
    posix = os.name != "nt"
    parts = shlex.split(line, posix=posix)
    if not posix:
        parts = [p[1:-1] if len(p) >= 2 and p[0] == p[-1] and p[0] in "\"'" else p for p in parts]
        parts = [wsl_to_windows(p) for p in parts]
    return parts


class Writer:
    """Minimal file-like object that forwards text to a callback (for redirect_stdout / redirect_stderr)."""
    encoding = "utf-8"
    supports_cr = True                  # the console window rewrites a line when it sees a carriage return

    def __init__(self, fn):
        self._fn = fn

    def write(self, s):
        if s:
            self._fn(str(s))
        return len(s) if s else 0

    def flush(self):
        pass

    def isatty(self):
        return False


def _ls(args, write):
    target = args[0] if args else "."
    try:
        names = sorted(os.listdir(target), key=str.lower)
    except OSError as e:
        write(f"ls: {e}\n")
        return 1
    for n in names:
        write(n + ("/" if os.path.isdir(os.path.join(target, n)) else "") + "\n")
    return 0


def run_cli_line(line, write):
    """Run one GURT-mode line. Returns an exit code; all output goes through write(str)."""
    try:
        argv = parse_command(line)
    except ValueError as e:
        write(f"error: {e}\n")
        return 1
    if len(argv) > 1 and argv[0].lower() in ("python", "python3", "py") and argv[1].lower() in _PREFIXES:
        argv = argv[2:]                             # "python gurt_cli.py run ..." pasted from a terminal
    elif argv and argv[0].lower() in _PREFIXES:
        argv = argv[1:]
    if not argv:
        return 0
    cmd = argv[0].lower()
    if cmd in ("help", "?"):
        write(EXAMPLES if len(argv) > 1 and argv[1].lower() in ("examples", "example", "templates") else CLI_HELP)
        return 0
    if cmd in ("examples", "example", "templates"):
        write(EXAMPLES)
        return 0
    if cmd == "pwd":
        write(os.getcwd() + "\n")
        return 0
    if cmd in ("ls", "dir"):
        return _ls(argv[1:], write)
    if cmd == "cd":
        dest = " ".join(argv[1:]) if len(argv) > 1 else os.path.expanduser("~")
        try:
            os.chdir(os.path.expanduser(dest))
        except OSError as e:
            write(f"cd: {e}\n")
            return 1
        write(os.getcwd() + "\n")
        return 0
    w = Writer(write)
    try:
        import gurt_progress
        gurt_progress.reset()
    except ImportError:
        pass
    with contextlib.redirect_stdout(w), contextlib.redirect_stderr(w):
        try:
            import gurt_cli
            rc = gurt_cli.main(argv)
            return 0 if rc is None else rc
        except SystemExit as e:                     # argparse errors, -h, and sys.exit("message") in the commands
            if isinstance(e.code, str):
                write(e.code + "\n")
                return 1
            return int(e.code or 0)
        except OSError as e:                        # missing file, permission denied, ...: no traceback needed
            write(f"error: {e}\n")
            return 1
        except KeyboardInterrupt:                   # Ctrl+C / gurt_progress.Canceled that escaped a command
            write("^C\n")
            return 130
        except BaseException:
            write(traceback.format_exc())
            return 1


def run_python_line(line, ns, write):
    """Run one line of Python in namespace ns. Expressions print their value. Returns 0 or 1."""
    w = Writer(write)
    with contextlib.redirect_stdout(w), contextlib.redirect_stderr(w):
        try:
            try:
                code = compile(line, "<console>", "eval")
            except SyntaxError:
                exec(compile(line, "<console>", "exec"), ns)
            else:
                res = eval(code, ns)
                if res is not None:
                    ns["_"] = res
                    write(repr(res) + "\n")
            return 0
        except SystemExit:
            write("(exit is disabled here; close the window instead)\n")
            return 1
        except BaseException:
            tb = traceback.format_exc().splitlines()
            write("\n".join(tb[:1] + tb[3:]) + "\n")   # drop this module's own frames
            return 1
