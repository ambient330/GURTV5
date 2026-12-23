# SPDX-License-Identifier: GPL-2.0-only
# GURT - Copyright (C) the GURT authors.
# This program is free software; you can redistribute it and/or modify it under
# the terms of the GNU General Public License version 2 as published by the
# Free Software Foundation. It is distributed WITHOUT ANY WARRANTY; see the
# file LICENSE for details.
"""gurt_progress.py - a one-line "[12/90]" progress counter and a stop flag, shared by the command-line tools.

On a terminal (or the in-app command prompt) the counter rewrites itself on one line instead of printing a
line per file. When output goes to a file or pipe it falls back to one plain line per step, so logs stay useful.

Stopping: Ctrl+C in a terminal raises KeyboardInterrupt as usual. The in-app prompt cannot send a signal to
its own thread, so it calls request_cancel() and the long loops call check() between files; check() raises
Canceled (a KeyboardInterrupt), so both routes end up in the same place. A single file that is already being
processed (one long C call) finishes first, since it cannot be interrupted from Python.
"""
import sys
import threading

_cancel = threading.Event()
_active = False                      # a counter is currently showing on the stream


class Canceled(KeyboardInterrupt):
    pass


def request_cancel():
    _cancel.set()


def reset():
    global _active
    _cancel.clear()
    _active = False


def check():
    if _cancel.is_set():
        raise Canceled()


def _rewrites(stream):
    return bool(getattr(stream, "supports_cr", False) or (hasattr(stream, "isatty") and stream.isatty()))


def counter(i, n, stream=None, label=""):
    """Show "[i/n]" in place (or, when the stream can't rewrite a line, print it on its own line)."""
    global _active
    stream = stream or sys.stdout
    text = f"[{i}/{n}]" + (f" {label}" if label else "")
    if _rewrites(stream):
        stream.write("\r" + text)
        _active = True
    else:
        stream.write(text + "\n")
    stream.flush()


def line(msg, stream=None):
    """Print a full line (failures, notes) and keep the counter underneath it intact."""
    global _active
    stream = stream or sys.stdout
    stream.write(("\r" if _active else "") + msg + "\n")
    _active = False
    stream.flush()


def end(stream=None):
    """Finish the counter line, so the next print starts on a fresh line."""
    global _active
    stream = stream or sys.stdout
    if _active:
        stream.write("\n")
        stream.flush()
    _active = False
