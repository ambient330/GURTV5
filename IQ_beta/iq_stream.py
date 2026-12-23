"""
IQ_beta/iq_stream.py

Continuous I/Q processing: a set of files is one stream of pulses, in time order.

    for vol in PulseStream({"dbz_h": "DBZHC"}, az_cut=0.0).run(paths):   # one-sweep RadarVolumes
        ...

File borders, sweep numbers and (unless asked) antenna-transition flags are ignored:
a dwell may start in one file and end in the next. A new sweep starts at the pulse
where the azimuth crosses `az_cut`, in either direction. Besides that a sweep ends only
  * at a hole in the data in which the antenna turned more than 90 degrees (it cannot
    be told whether it passed the cut),
  * when the gate spacing, the first gate or the scan type (PPI <-> RHI) changes,
  * when its pulses no longer fit in the memory limit (antenna not turning).
The PRT, the calibration or the number of gates may change within a sweep: those pulses
get their own rays (a dwell cannot span two PRTs) and the Nyquist velocity is kept per
ray. RHI files have no azimuth to cut at and keep the sweeps of the file.

Only the pulses of the sweep being built are held in memory.
"""

import os
import struct
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .iq_engine import RadarVolume, _make_sweep
from .iq_formats import (IQFormatError, PulseBlock, _ID_PULSE_HEADER, _INFO, detect_iq_format,
                         open_iq_source, prefetch_file)
from .iq_moments import _antenna_rate, _estimate_noise, compute_moments
from .products import product_by_key

REARM_DEG = 2.0            # after a cut the antenna must get this far from the cut azimuth before the next one counts
HOLE_DEG = 90.0            # a hole in which the antenna turned more than this ends the sweep
MAX_HOLE_S = 30.0          # ... and so does any hole longer than this
# pulses that differ in any of these cannot share a dwell
_PER_CONFIG = ("dual_pol", "wavelength_m", "prt_s", "prt_long_s", "staggered", "noise_dbm_h", "noise_dbm_v",
               "dbz0_h", "dbz0_v", "dbz_correction", "zdr_correction", "receiver_gain_h", "receiver_gain_v",
               "phidp_offset", "vel_sign", "phidp_sign", "swap_odd")
# radar properties a file may lack (e.g. a DOW transition file without a radar_info packet)
_INHERIT = ("latitude", "longitude", "altitude", "beamwidth_deg")


def first_pulse_time(path, fmt="auto"):
    """Time of the first pulse (unix seconds). IWRF: from the packet headers, without reading the file."""
    fmt = detect_iq_format(path) if fmt == "auto" else fmt
    if fmt == "IWRF":
        with open(path, "rb") as f:
            head = f.read(4)
            e = "<" if len(head) == 4 and struct.unpack("<I", head)[0] >> 12 == 0x77770 else ">"
            pos = 0
            for _ in range(10000):
                f.seek(pos)
                b = f.read(_INFO)
                if len(b) < _INFO:
                    break
                pid, ln = struct.unpack_from(e + "Ii", b)
                if pid >> 12 != 0x77770 or ln < _INFO:
                    break
                if pid == _ID_PULSE_HEADER:
                    secs, ns = struct.unpack_from(e + "qi", b, 24)
                    return secs + ns * 1e-9
                pos += ln
    src = open_iq_source(path, fmt)
    try:
        return float(src.pulse_info()[2][0])
    finally:
        src.close()


class AzimuthCutter:
    """Finds the pulses at which a sweep starts. Feed it the azimuths in order."""

    def __init__(self, cut):
        self.cut = float(cut) % 360.0
        self.reset()

    def reset(self):
        self.prev = None                 # previous pulse's azimuth minus the cut, -180..180
        self.armed = False               # the antenna has been REARM_DEG away since the last cut

    def __call__(self, az):
        d = (np.asarray(az, float) - self.cut + 180.0) % 360.0 - 180.0
        ok = np.isfinite(d)
        if not ok.all():                                 # no angle: keep the last good one
            idx = np.maximum.accumulate(np.where(ok, np.arange(d.size), -1))
            d = np.where(idx >= 0, d[np.maximum(idx, 0)], 180.0 if self.prev is None else self.prev)
        p = np.r_[d[0] if self.prev is None else self.prev, d[:-1]]
        hit = np.flatnonzero(((p < 0) != (d < 0)) & (np.abs(p) + np.abs(d) < 90.0))
        far = np.flatnonzero(np.abs(d) >= REARM_DEG)

        def away(a, b):                                  # was the antenna away from the cut in pulses [a, b)?
            k = np.searchsorted(far, a)
            return bool(k < far.size and far[k] < b)

        cuts, since = [], 0
        for i in hit.tolist():
            if self.armed or away(since, i):
                cuts.append(i)
                self.armed, since = False, i
        self.armed = self.armed or away(since, d.size)
        self.prev = float(d[-1])
        return cuts


class _Segment:
    """Consecutive pulses with one PRT and calibration: a compute_moments source."""

    def __init__(self, meta, key):
        self.meta, self.key, self.parts, self.n = dict(meta), key, [], 0
        self.noise_estimate = None

    def add(self, blk):
        self.parts.append(blk)
        self.n += len(blk)

    def ready(self):
        """Join the pulses into one block (a file with fewer gates is padded with NaN)."""
        ng = max(b.h.shape[1] for b in self.parts)
        self.meta["ngates"], self.meta["npulses"] = ng, self.n

        def join(name):
            arrs = [np.asarray(getattr(b, name)) for b in self.parts]
            arrs = [a if a.shape[1] == ng else
                    np.pad(a, ((0, 0), (0, ng - a.shape[1])), constant_values=np.nan) for a in arrs]
            return arrs[0] if len(arrs) == 1 else np.concatenate(arrs)

        cols = [np.concatenate([np.asarray(getattr(b, c)) for b in self.parts])
                for c in ("az", "el", "time", "prt", "transition", "sweep", "fixed_angle")]
        self.parts = [PulseBlock(join("h"), join("v") if self.meta.get("dual_pol") else None, *cols)]
        return self.parts[0]

    def blocks(self, size=None):
        yield self.parts[0]

    def close(self):
        pass


class _Radar:
    """The state of one radar's stream."""

    def __init__(self, cut):
        self.cutter = AzimuthCutter(cut)
        self.segments = []               # pulses of the sweep being built
        self.nbytes = 0
        self.geometry = None
        self.last_t = None
        self.rate = 0.0
        self.known = None                # meta of the last file that described the radar
        self.noise = {}


class PulseStream:
    """products: {product key: output field name} (see products.PRODUCT_SPECS).
    per_file=True starts afresh in every file (each file is cut on its own).
    log(msg) receives warnings, check() may raise to stop, on_file(i, n, path) is called
    before each file. Afterwards .failed holds (path, message) and .notes the warnings."""

    def __init__(self, products, az_cut=0.0, dwell=32, dwell_units="pulses", skip_transition=False, rotate=0.0,
                 fmt="auto", calibration=None, atten=True, snr_min_db=-20.0, per_file=False, max_bytes=None,
                 log=print, check=lambda: None):
        self.products, self.az_cut, self.fmt = dict(products), az_cut, fmt
        self.dwell, self.dwell_units = dwell, dwell_units
        self.skip_transition, self.rotate, self.calibration = skip_transition, float(rotate or 0.0), calibration
        self.atten, self.snr_min_db, self.per_file = atten, snr_min_db, per_file
        self.max_bytes = max_bytes or float(os.environ.get("GURT_IQ_MAX_GB", "4")) * 1e9
        self.log, self.check, self.on_file = log, check, None
        self.radars = {}                 # (format, radar name) -> _Radar
        self.failed, self.notes = [], []


    def _fail(self, path, e):
        self.failed.append((path, str(e) or type(e).__name__))
        self.log(f"FAILED {os.path.basename(path)}: {e}")

    def sort(self, paths):
        """Paths in order of their first pulse; unreadable ones go to self.failed."""
        out = []
        for p in paths:
            self.check()
            try:
                out.append((first_pulse_time(p, self.fmt), p))
            except Exception as e:
                self._fail(p, e)
        return [p for _, p in sorted(out)]

    def run(self, paths):
        paths = list(paths)
        with ThreadPoolExecutor(1) as ahead:             # read the next file while this one is processed
            for i, p in enumerate(paths):
                self.check()
                if self.on_file:
                    self.on_file(i + 1, len(paths), p)
                if i + 1 < len(paths):
                    ahead.submit(prefetch_file, paths[i + 1])
                try:
                    yield from self._file(p)
                except Exception as e:                   # a bad file leaves a hole; the stream goes on
                    self._fail(p, e)
                if self.per_file:
                    yield from self._end()
            yield from self._end()

    def _end(self):
        for r in self.radars.values():
            yield from self._finish(r)
        self.radars = {}

    def _note(self, msg):
        if msg not in self.notes:
            self.notes.append(msg)
            self.log("note: " + msg)

    def _radar_for(self, m):
        name, fmt = m.get("radar_name") or "Unknown", m["format"]
        if name == "Unknown":                            # no name in this file: the radar heard last
            same = [r for k, r in self.radars.items() if k[0] == fmt and r.last_t is not None]
            if same:
                return max(same, key=lambda r: r.last_t)
        elif (fmt, name) not in self.radars and (fmt, "Unknown") in self.radars:
            self.radars[(fmt, name)] = self.radars.pop((fmt, "Unknown"))
        return self.radars.setdefault((fmt, name), _Radar(self.az_cut))

    def _complete(self, r, m):
        """Fill in what this file does not say about the radar from the file before it."""
        k = r.known
        if k is not None:
            if (m.get("radar_name") or "Unknown") == "Unknown":
                m["radar_name"] = k["radar_name"]
            if m.get("wavelength_guessed") and not k.get("wavelength_guessed"):
                m["wavelength_m"], m["wavelength_guessed"] = k["wavelength_m"], False
                self._note("some files do not describe the radar; they use the description in the file before them")
            for f in _INHERIT:
                if m.get(f) is None:
                    m[f] = k.get(f)
        r.known = dict(m)

    def _file(self, path):
        src = open_iq_source(path, self.fmt, **({"calibration": self.calibration} if self.calibration else {}))
        try:
            m = src.meta
            r = self._radar_for(m)
            self._complete(r, m)
            rhi = bool(m.get("is_rhi"))
            geometry = (round(float(m["gate_spacing_m"]), 2), round(float(m["start_range_m"]), 1), rhi)
            if geometry != r.geometry:
                yield from self._finish(r)
                if r.geometry is not None and rhi != r.geometry[2]:
                    r.cutter.reset()
                r.geometry = geometry
            key = tuple(round(x, 9) if isinstance(x, float) else x for x in (m.get(k) for k in _PER_CONFIG))
            first = True
            for blk in src.blocks(8192):
                self.check()
                if not len(blk):
                    continue
                blk.time = np.asarray(blk.time, float)
                if first and r.last_t is not None and -MAX_HOLE_S < blk.time[0] - r.last_t < -0.01:
                    old = int(np.searchsorted(blk.time, r.last_t, side="right"))
                    self._note(f"{os.path.basename(path)} overlaps the file before it: {old} pulse(s) left out")
                    if old >= len(blk):
                        continue
                    blk = _cut(blk, old, len(blk))
                first = False
                if self.rotate:
                    blk.az = (np.asarray(blk.az, float) + self.rotate) % 360.0
                yield from self._pulses(r, m, key, blk, rhi)
        finally:
            src.close()

    def _pulses(self, r, m, key, blk, rhi):
        n, t = len(blk), blk.time
        # holes in the stream, between files or inside one
        dt = np.abs(np.diff(np.r_[t[0] if r.last_t is None else r.last_t, t]))
        gap = max(5.0 * (m.get("prt_long_s") or m["prt_s"]), 0.02)
        rate = 0.0 if rhi else _antenna_rate(np.asarray(blk.az, float), t, False)
        turn = max(r.rate, rate)
        holes = [i for i in np.flatnonzero(dt > gap).tolist() if dt[i] > MAX_HOLE_S or dt[i] * turn > HOLE_DEG]
        r.rate, r.last_t = rate or r.rate, float(t[-1])
        cuts = set(holes)
        if rhi:
            sw = np.asarray(blk.sweep)
            prev = r.segments[-1].parts[-1].sweep[-1] if r.segments else sw[0]
            cuts.update(np.flatnonzero(np.diff(np.r_[prev, sw]) != 0).tolist())
        else:
            edges = sorted({0, n} | cuts)
            for a, b in zip(edges[:-1], edges[1:]):
                if a in cuts:                            # after a hole the cutter starts afresh
                    r.cutter.reset()
                cuts.update(a + c for c in r.cutter(blk.az[a:b]))
        a = 0
        for c in sorted(cuts):
            if c > a:
                self._add(r, m, key, _cut(blk, a, c))
            yield from self._finish(r)
            a = c
        self._add(r, m, key, _cut(blk, a, n))
        if r.nbytes > self.max_bytes:
            self._note("a sweep did not fit in memory (antenna not crossing the cut azimuth?) and was split; "
                       "the environment variable GURT_IQ_MAX_GB sets the limit")
            yield from self._finish(r)

    def _add(self, r, m, key, blk):
        if not r.segments or r.segments[-1].key != key:
            r.segments.append(_Segment(m, key))
        r.segments[-1].add(blk)
        r.nbytes += blk.h.nbytes + (0 if blk.v is None else blk.v.nbytes)


    def _finish(self, r):
        """Yield the sweep built so far as a volume (nothing when it has no complete ray)."""
        segs, r.segments, r.nbytes = r.segments, [], 0
        sweeps = []
        for s in segs:
            dual = bool(s.meta.get("dual_pol"))
            use = {k: n for k, n in self.products.items() if dual or not product_by_key(k)["dual_pol_required"]}
            if not use:
                self._note("a single-polarization file has none of the requested products")
                continue
            b = s.ready()
            if not self.skip_transition:
                b.transition = np.zeros(len(b), bool)
            b.sweep = np.zeros(len(b), np.int32)
            if s.meta.get("noise_dbm_h") is None:        # uncalibrated: one noise level for the whole stream
                est = r.noise.get(s.key)
                if est is None:
                    est = (_estimate_noise(b.h[:8192]), _estimate_noise(b.v[:8192]) if dual else None)
                    if s.n >= 256 and est[0]:
                        r.noise[s.key] = est
                s.noise_estimate = est
            try:
                got, info = compute_moments(
                    s, dwell=self.dwell, dwell_units=self.dwell_units, exclude_transition=self.skip_transition,
                    atten=self.atten, snr_min_db=self.snr_min_db,
                    fields=sorted({product_by_key(k)["moment"] for k in use}))
            except ValueError:                           # too few pulses for one ray
                continue
            for note in info["notes"]:
                self._note(note)
            sweeps += [_make_sweep(s.meta, g, info, use) for g in got]
        if not sweeps:
            return
        sw = sweeps[0] if len(sweeps) == 1 else _merge(sweeps)
        if sw.scan_type != "rhi":
            sw.fixed_angle = float(np.median(sw.elevation))
        m = segs[-1].meta
        vol = RadarVolume()
        vol.sweeps = [sw]
        vol.field_names = list(sw.fields)
        vol.radar_name = sw.radar_name = m.get("radar_name") or "Unknown"
        vol.scan_time = sw.scan_time
        vol.latitude, vol.longitude, vol.altitude = (m.get(k) or 0.0 for k in ("latitude", "longitude", "altitude"))
        vol.instrument_parameters = dict(sw.instrument_parameters)
        vol.format = m["format"]
        yield vol


def _cut(b, a, c):
    """Pulses [a, c) of a block."""
    if a == 0 and c == len(b):
        return b
    s = slice(a, c)
    return PulseBlock(b.h[s], None if b.v is None else b.v[s], b.az[s], b.el[s], b.time[s], b.prt[s],
                      b.transition[s], b.sweep[s], b.fixed_angle[s])


def _merge(sweeps):
    """One sweep from the pieces of a sweep in which the PRT, calibration or gate count changed."""
    out = sweeps[0]
    ranges = max((s.ranges for s in sweeps), key=len)
    fields = {}
    for n in dict.fromkeys(n for s in sweeps for n in s.fields):
        rows = []
        for s in sweeps:
            a = np.full((len(s.azimuth), len(ranges)), np.nan, np.float32)
            if n in s.fields:
                f = np.ma.filled(s.fields[n], np.nan)
                a[:, :f.shape[1]] = f
            rows.append(a)
        fields[n] = np.ma.masked_invalid(np.concatenate(rows), copy=False)
    ip = {"frequency": out.instrument_parameters["frequency"]}
    for k in ("nyquist_velocity", "prt", "prt_ratio"):
        if any(k in s.instrument_parameters for s in sweeps):
            ip[k] = {"data": np.concatenate([
                s.instrument_parameters[k]["data"] if k in s.instrument_parameters
                else np.full(len(s.azimuth), np.nan, np.float32) for s in sweeps])}
    for k in ("azimuth", "elevation", "ray_time"):
        setattr(out, k, np.concatenate([getattr(s, k) for s in sweeps]))
    out.fields, out.instrument_parameters, out.ranges = fields, ip, ranges
    return out
