"""
IQ_beta/iq_folder.py

Optional folder stepping for I/Q files: after opening one I/Q file, GURT's
normal previous / next file controls (and the Left / Right keys) walk the other
I/Q files of the same folder and scan type, processed with the same products,
dwell and calibration.

Read-ahead, in the browsing direction:
  * the next file is fully processed in the background, so stepping to it only
    has to draw it;
  * the one after it is streamed into the OS file cache (no process memory),
    so its own processing does not wait on the disk.
Pulses are not kept in memory once the moments are computed.
"""

import os
import re
import threading

from .iq_engine import load_iq_volume
from .iq_formats import detect_iq_format, prefetch_file

_TS = re.compile(r"^\d{8}_\d{6}")


def _kind(name, fmt):
    """Files of one series share this key: for IWRF the scan-type suffix
    ('sur.iwrf_ts' vs 'sur_trans.iwrf_ts'), for Vaisala the site prefix, for
    RadarKit the radar prefix and extension (RAXPOL-<date>-<time>.rkc), for
    SMG1 the site prefix and whether it is a calibration file
    (..._ReflcCal.iq), for frxxIQ the instrument (frxxIQ.<time>_<radar>.nc)."""
    parts = name.split(".")
    if fmt == "IWRF":
        return ".".join(parts[-2:]).lower()
    if fmt == "RadarKit":
        return f"{name.split('-')[0]}.{parts[-1]}".lower()
    if fmt == "SMG1":
        stem = name.rsplit(".", 1)[0]
        site = re.match(r"[A-Za-z]*", stem).group()
        cal = re.search(r"_([A-Za-z]+(?:Cal|Res))$", stem)
        return f"smg1 {site} {cal.group(1) if cal else ''}".lower()
    if fmt == "frxxIQ":
        m = re.match(r"frxxIQ\.\d{8}_\d{6}(?:\.\d+)?_(.*)\.nc$", name, re.I)
        return f"frxxiq {m.group(1) if m else ''}".lower()
    return parts[0].lower()


def sibling_iq_files(path):
    """Sorted I/Q files of the same folder, format and scan type as `path`."""
    path = os.path.abspath(path)
    folder, name = os.path.split(path)
    fmt = detect_iq_format(path)
    if fmt is None:
        return [path]
    key = _kind(name, fmt)
    out = []
    for f in sorted(os.listdir(folder)):
        p = os.path.join(folder, f)
        if not os.path.isfile(p) or _kind(f, fmt) != key:
            continue
        if p == path or detect_iq_format(p) == fmt:
            out.append(p)
    return out or [path]


class IQStepper:
    """Stands in for the app's load_fn: paths of the I/Q series are loaded as
    I/Q (with read-ahead); any other path goes to the original loader."""

    def __init__(self, app, files, selected, opts, orig_load_fn, first_volume=None):
        self.app = app
        self.files = list(files)
        self._index = {p: i for i, p in enumerate(self.files)}
        self.selected = dict(selected)
        self.opts = {k: v for k, v in opts.items() if k not in ("dwell", "dwell_units")}
        self.orig = orig_load_fn
        self.pulses = int(((getattr(first_volume, "iq_info", None) or {}).get("pulses_per_ray")) or 32)
        self._lock = threading.Lock()
        self._ready = {}            # path -> volume processed ahead
        self._busy = set()          # paths being processed ahead
        self._gen = 0
        self._last = None

    def handles(self, path):
        return path in self._index

    def __call__(self, path):
        if path not in self._index:
            return self.orig(path)
        vol = self._take_ready(path)
        if vol is None:
            vol, _ = load_iq_volume(path, self.selected, dwell=self.pulses, dwell_units="pulses",
                                    keep_pulses=False, **self.opts)
        self._read_ahead(path)
        return vol

    def _take_ready(self, path):
        with self._lock:
            while path in self._busy:                     # being read ahead right now
                self._lock.release()
                try:
                    threading.Event().wait(0.05)
                finally:
                    self._lock.acquire()
            return self._ready.pop(path, None)

    def _read_ahead(self, path):
        i = self._index[path]
        step = -1 if self._last is not None and i == self._last - 1 else 1
        self._last = i
        n = len(self.files)
        if n < 2:
            return
        nxt = self.files[(i + step) % n]
        after = self.files[(i + 2 * step) % n] if n > 2 else None
        with self._lock:
            self._gen += 1
            gen = self._gen
            # keep only what is still ahead of us (memory)
            for p in list(self._ready):
                if p != nxt:
                    self._ready.pop(p, None)
        pulses = self.pulses

        def work():
            with self._lock:
                if gen != self._gen or nxt in self._ready or nxt in self._busy:
                    return
                self._busy.add(nxt)
            try:
                vol, _ = load_iq_volume(nxt, self.selected, dwell=pulses, dwell_units="pulses",
                                        keep_pulses=False, **self.opts)
            except Exception:
                vol = None                                # the foreground load reports it
            finally:
                with self._lock:
                    self._busy.discard(nxt)
            with self._lock:
                if vol is not None and gen == self._gen:
                    self._ready[nxt] = vol
            if after and gen == self._gen:
                prefetch_file(after)                      # warm the OS cache only

        threading.Thread(target=work, daemon=True, name="iq-read-ahead").start()


def enable_stepping(app, path, volume, selected, opts):
    """Point the app's file list at the I/Q series around `path` and route its
    loads through an IQStepper. Returns the file list."""
    files = sibling_iq_files(path)
    orig = app._load_fn
    while isinstance(orig, IQStepper):
        orig = orig.orig
    stepper = IQStepper(app, files, selected, opts, orig, first_volume=volume)
    app._load_fn = stepper
    stepper._read_ahead(os.path.abspath(path))
    return files
