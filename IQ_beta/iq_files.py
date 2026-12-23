"""
IQ_beta/iq_files.py

More I/Q file formats, as the same pulse sources as iq_formats.py:

    RadarKit .rkc / .rkr (builds 1-8)      - RadarKitSource
    SMG1, the TDWR DSP's I/Q container     - Smg1Source
    frxxIQ netCDF files (frxxIQ.*.nc)      - FrxxSource

The files are walked and their samples decoded in C: libgurt/src/iqfiles.c for
RadarKit and SMG1; a frxxIQ file is netCDF-4, so libnetcdf / HDF5 unpack it and
libgurt turns the samples from gate order into pulse order. This module only
turns the header values into the metadata the moment code needs. There is no
Python fallback: without libgurt these formats are refused.
"""

import mmap
import os
import re
from datetime import datetime, timezone

import numpy as np

from .iq_formats import (CodedIQ, IQFormatError, PulseBlock, _default_meta, _native,
                         _split_sweeps)

C_LIGHT = 299792458.0

# frxx and the RaXPol processing both add this to the file's system Z calibration
RK_ZCAL_OFFSET_DB = 8.0


def _lib(what):
    gn = _native()
    if gn is None or not getattr(gn, "has_iq_files", lambda: False)():
        raise IQFormatError(f"{what} files need the libgurt library (gurtii.dll), which could not be loaded.")
    return gn


def _db(x):
    return float(10.0 * np.log10(x))


def _usable(x, lo, hi):
    return x is not None and np.isfinite(x) and lo <= x <= hi


def _head(path, n):
    try:
        with open(path, "rb") as f:
            return f.read(n)
    except OSError:
        return b""


class _MappedSource:
    """A memory-mapped file whose pulses are the arrays az, el, time, prt,
    transition, sweep and fixed."""

    def _map(self, path):
        self.path = path
        self._f = open(path, "rb")
        self._mm = None
        try:
            self._mm = mmap.mmap(self._f.fileno(), 0, access=mmap.ACCESS_READ)
        except ValueError:
            self._f.close()
            raise IQFormatError("empty file")

    def pulse_info(self):
        """(az, el, time, prt, transition, sweep, fixed_angle) for every pulse."""
        return self.az, self.el, self.time, self.prt, self.transition, self.sweep, self.fixed

    def _block(self, h, v, a, b):
        return PulseBlock(h, v, *[x[a:b] for x in self.pulse_info()])

    def close(self):
        if getattr(self, "_mm", None) is not None:
            try:
                self._mm.close()
            except BufferError:
                pass                                # an array still looks into the map
        self._mm = None
        if getattr(self, "_f", None) is not None:
            self._f.close()
        self._f = None


def _set_prt(m, prt, default=None):
    """prt_s / prt_long_s / staggered from the pulse spacings."""
    p = prt[np.isfinite(prt) & (prt > 0) & (prt < 1)]
    if p.size:
        lo, hi = np.percentile(p, [10, 90])
        if hi > lo * 1.1:
            mid = (lo + hi) / 2
            m["staggered"] = True
            m["prt_s"] = float(np.median(p[p < mid]))
            m["prt_long_s"] = float(np.median(p[p >= mid]))
        else:
            m["prt_s"] = float(np.median(p))
    elif default:
        m["prt_s"] = float(default)
    if not m["prt_s"]:
        raise IQFormatError("the file does not say what its pulse repetition time is")


def _sweeps_from_motion(src):
    """Sweep number, fixed angle and antenna transition from the antenna angles."""
    m = src.meta
    win = int(min(2000, max(32, 0.5 / m["prt_s"])))             # +-0.5 s of pulses
    src.sweep, src.fixed, src.transition = _split_sweeps(
        src.az if m["is_rhi"] else src.el, circular=m["is_rhi"], win=win)


def _looks_rhi(az, el):
    el_span = float(np.ptp(el)) if el.size else 0.0
    az_span = float(np.degrees(np.ptp(np.unwrap(np.radians(az))))) if az.size else 0.0
    return el_span > 20 and el_span > az_span


def _rk_calibrate(m, noise_h, noise_v, zcal_h, zcal_v, probe):
    """Noise and reflectivity constant from RadarKit values (noise and samples
    in the same power units; DBZ = 10 log10(signal) + 20 log10(km) + zcal + 8).
    probe(): a block of pulses, to catch a noise value that does not belong to
    the samples (it would blank every gate)."""
    h, v = probe()
    for ch, x, noise, zcal in (("h", h, noise_h, zcal_h), ("v", v, noise_v, zcal_v)):
        if x is None:
            continue
        with np.errstate(all="ignore"):
            p = np.mean(np.abs(x) ** 2, axis=0)
        p = np.sort(p[np.isfinite(p) & (p > 0)])
        floor = float(np.median(p[: max(1, p.size // 10)])) if p.size else 0.0
        if not (np.isfinite(noise) and noise > 0) or (floor and noise > 4.0 * floor):
            noise = floor
            m["noise_from_data"] = True
        if noise > 0:
            m["noise_dbm_" + ch] = _db(noise)
            if np.isfinite(zcal):
                m["dbz0_" + ch] = float(zcal) + RK_ZCAL_OFFSET_DB + _db(noise)
                m["calibrated"] = True


# RadarKit

def is_radarkit(path):
    b = _head(path, 132)
    if len(b) < 132:
        return False
    named = path.lower().endswith((".rkc", ".rkr"))
    build = int.from_bytes(b[128:132], "little")
    return (b[:8] == b"RadarKit" or named) and 1 <= build <= 1000


class RadarKitSource(_MappedSource):
    """RadarKit pulse file: .rkc (pulse-compressed, float32) or .rkr (raw, int16)."""

    def __init__(self, path):
        gn = _lib("RadarKit")
        self._map(path)
        try:
            try:
                self.hdr = hd = gn.rk_header(self._mm)
                self.dtype = int(hd["dtype"])
                p = gn.rk_index(self._mm, int(hd["build"]), self.dtype, int(hd["data_off"]))
            except ValueError as e:
                raise IQFormatError(str(e))
            if p["payload"].size == 0:
                raise IQFormatError("no pulses in file")
            self.payload, self.gates = p["payload"], p["gates"]
            self.az = p["az"].astype(np.float64) % 360.0
            self.el = p["el"].astype(np.float64)
            self._build_meta(p)
        except BaseException:
            self.close()
            raise

    def _build_meta(self, p):
        hd = self.hdr
        self.meta = m = _default_meta()
        m["format"] = "RadarKit"
        m["vel_sign"] = 1.0                        # RadarKit stores the phase reversed
        m["phidp_sign"] = -1.0                     # its PHIDP is arg<H V*>
        m["phidp_offset"] = hd["pcal"] if np.isfinite(hd["pcal"]) else 0.0
        m["zdr_correction"] = hd["dcal"] if np.isfinite(hd["dcal"]) else 0.0
        m["radar_name"] = m["site_name"] = hd["name"] or "RadarKit"
        m["dual_pol"] = True
        m["npulses"] = n = int(self.payload.size)
        m["ngates"] = int(self.gates.max())
        if _usable(hd["lat"], -90, 90) and _usable(hd["lon"], -180, 360) and (hd["lat"] or hd["lon"]):
            m["latitude"] = hd["lat"]
            m["longitude"] = hd["lon"] - 360.0 if hd["lon"] > 180 else hd["lon"]
            m["altitude"] = hd["height"] if _usable(hd["height"], -1000, 10000) else None
        if _usable(hd["wavelength"], 1e-3, 1.0):
            m["wavelength_m"] = hd["wavelength"]
        else:
            m["wavelength_m"], m["wavelength_guessed"] = 0.0533, True
        pw = hd["pw"][(hd["pw"] > 0) & (hd["pw"] < 1e-2)]
        m["pulse_width_s"] = float(pw[0]) if pw.size else None
        # compressed files keep one gate in `ratio`
        dr = hd["gate_m"] if _usable(hd["gate_m"], 0.1, 5000) else float(np.median(p["gate_m"]))
        if not _usable(dr, 0.1, 5000):
            dr = 30.0 / (hd["ratio"] if self.dtype == 2 and hd["ratio"] else 1.0)
        if self.dtype == 2 and hd["ratio"] >= 1:
            dr *= hd["ratio"]
        m["gate_spacing_m"] = float(dr)
        m["start_range_m"] = 0.5 * float(dr)                  # gate centers

        # Pulse spacing from the transmit counter when it agrees with the configured
        # PRT (the host time stamps jitter), else the configured PRT.
        conf = hd["prt"][(hd["prt"] > 1e-5) & (hd["prt"] < 0.1)]
        self.time = p["time"]
        self.prt = np.full(n, float(conf[0]) if conf.size else np.nan)
        if n > 1:
            for tics in (hd["tics"], 1e6):
                if not tics > 0:
                    continue
                d = np.diff(p["tic"].astype(np.int64)).astype(np.float64) / tics
                md = float(np.median(d))
                if not (1e-5 < md < 0.1) or (conf.size and not 0.9 * conf.min() < md < 1.1 * conf.max()):
                    continue
                self.prt[0] = np.nan
                self.prt[1:] = d
                t = p["time"][0] + (p["tic"] - p["tic"][0]).astype(np.float64) / tics
                if np.abs(t - p["time"]).max() < 0.5:
                    self.time = t
                break
            else:
                if not conf.size:
                    self.prt[1:] = np.diff(p["time"])
        _set_prt(m, self.prt, conf[0] if conf.size else None)

        kind = (int(np.median(p["marker"])) or int(hd["marker"])) & 0x60
        m["is_rhi"] = kind == 0x40 or (kind != 0x20 and _looks_rhi(self.az, self.el))
        _sweeps_from_motion(self)

        def probe():
            k = np.unique(np.linspace(0, n - 1, min(n, 512)).astype(np.int64))
            return self._decode(k)
        _rk_calibrate(m, hd["noise_h"], hd["noise_v"], hd["zcal_h"], hd["zcal_v"], probe)

    def _decode(self, sel):
        return _lib("RadarKit").rk_decode(self._mm, self.dtype, self.payload[sel], self.gates[sel],
                                          self.meta["ngates"])

    def blocks(self, size=4096):
        for a in range(0, self.payload.size, size):
            b = min(self.payload.size, a + size)
            h, v = self._decode(slice(a, b))
            yield self._block(h, v, a, b)


# Layout and constants: worked out from files, not from documentation.

SMG1_CLOCK_HZ = 72e6
SMG1_GATE_M = 150.0
SMG1_FIRST_GATE_M = 75.0
SMG1_DBM_OFFSET = -144.5        # dBm - 10 log10(counts^2), when the file cannot give it
SMG1_DBZ_CAL = -43.0            # dBZ - SNR - 20 log10(km), when the file cannot give it
SMG1_AZ_LAG_S = 0.42            # the azimuth words run this late


def is_smg1(path):
    return _head(path, 4) == b"SMG1"


def _circ_mean(deg):
    return float(np.degrees(np.angle(np.exp(1j * np.radians(deg)).mean())) % 360.0)


def _wrap180(d):
    return (d + 180.0) % 360.0 - 180.0


def _smg1_az_offset(word, rad, n, min_pulses):
    """(radial-record azimuth - azimuth word) as a circular mean over the
    radials, or None if it is not one constant."""
    z = np.exp(1j * np.radians(word))
    c = np.concatenate([[0], np.cumsum(z)])
    a, b = rad["pulse"], np.append(rad["pulse"][1:], n)
    ok = b - a >= min_pulses
    if ok.sum() < 10:
        return None
    off = rad["az"][ok] - np.degrees(np.angle(c[b[ok]] - c[a[ok]]))
    mid = _circ_mean(off)
    keep = np.abs(_wrap180(off - mid)) < 1.0
    if keep.sum() < 10:
        return None
    mid = _circ_mean(off[keep])
    return mid if np.std(_wrap180(off[keep] - mid)) <= 1.0 else None


def _smg1_azimuth(p, rad, n):
    """True azimuth of every pulse: the pulse headers' azimuth word plus the
    constant that fits it to the radial records. A file can have word A stuck;
    then word B moves. With both stuck, the radial azimuths are interpolated."""
    a = p["az_a"] * (360.0 / 65536.0)
    b = p["az_b"] * (360.0 / 65536.0)
    idx = rad["pulse"]
    if idx.size < 2 or n < 2:
        return a
    lens = np.diff(np.append(idx, n))
    min_pulses = int(max(5, min(20, 0.5 * np.median(lens))))
    stuck = np.unique(a).size <= 2
    for word, usable in ((a, not stuck), (b, stuck and np.unique(b).size > 10)):
        if usable:
            off = _smg1_az_offset(word, rad, n, min_pulses)
            if off is not None:
                return (word + off) % 360.0
    if not stuck or idx.size < 10:
        return a
    az_r = np.degrees(np.unwrap(np.radians(rad["az"])))
    pos = np.arange(n, dtype=np.float64)
    out = np.interp(pos, idx, az_r)
    if idx[-1] > idx[0]:                           # beyond the records: keep turning
        slope = (az_r[-1] - az_r[0]) / (idx[-1] - idx[0])
        out = np.where(pos < idx[0], az_r[0] + (pos - idx[0]) * slope, out)
        out = np.where(pos > idx[-1], az_r[-1] + (pos - idx[-1]) * slope, out)
    return out % 360.0


def _smg1_time(p):
    """Epoch time per pulse: the header time has 1 ms steps, the 72 MHz counter
    (wraps every 59.65 s) fills in the rest."""
    t = p["time"]
    if t.size < 2:
        return t.copy()
    dt = np.diff(t)
    fine = (np.diff(p["counter"]) % 2.0 ** 32) / SMG1_CLOCK_HZ
    step = np.where(np.abs(fine - dt) < 0.01, fine, dt)
    out = np.concatenate([[0.0], np.cumsum(step)])
    return t[0] + out + float(np.median(t - t[0] - out))


def _smg1_radar_constant(s):
    """C in DBZ = 10 log10(P_mW) + 20 log10(km) + C, or None."""
    lim = dict(tx_kw=(10, 2000), gain=(1e3, 1e6), beam_h=(1e-3, 0.1), beam_v=(1e-3, 0.1), k2=(0.1, 1),
               freq_mhz=(4000, 7000), pulse_width=(1e-8, 1e-4), loss1=(1, 10), loss2=(1, 10), loss3=(1, 10))
    if not all(_usable(s[k], *v) for k, v in lim.items()):
        return None
    lam = C_LIGHT / (s["freq_mhz"] * 1e6)
    c = (1024 * np.log(2) * lam ** 2 * s["loss1"] * s["loss2"] * s["loss3"]
         / (np.pi ** 3 * s["tx_kw"] * 1e3 * s["gain"] ** 2 * s["beam_h"] * s["beam_v"]
            * C_LIGHT * s["pulse_width"] * s["k2"]))
    return _db(c * 1e18 * 1e-3 * 1e6)              # mm^6 m^-3, mW, km


class Smg1Source(_MappedSource):
    """One TDWR tilt. Pulses with the main gate count and PRT are used; pulses
    sent with the transmitter off only give the noise level."""

    def __init__(self, path):
        gn = _lib("SMG1")
        self._map(path)
        try:
            try:
                p, rad, site, _ = gn.smg1_index(self._mm)
            except ValueError as e:
                raise IQFormatError(str(e))
            n = p["payload"].size
            if n == 0:
                raise IQFormatError("no pulses in file")
            az, t = _smg1_azimuth(p, rad, n), _smg1_time(p)
            rates = np.unique(np.round(rad["rate"], 2))
            if rates.size == 1 and rates[0] > 0 and rad["az"].size > 1:
                turn = np.sum(_wrap180(np.diff(rad["az"])))
                az = (az + (1.0 if turn >= 0 else -1.0) * rates[0] * SMG1_AZ_LAG_S) % 360.0
            if rad["el"].size and np.all((rad["el"] > -5) & (rad["el"] < 90)):
                el = rad["el"][np.maximum(np.searchsorted(rad["pulse"], np.arange(n), side="right") - 1, 0)]
            else:
                el = np.zeros(n)

            def main(x):
                v, c = np.unique(x, return_counts=True)
                return v[c.argmax()]

            ref = p["burst"][p["sub"] == 0x66]
            ref = float(np.nanmedian(ref)) if np.isfinite(ref).any() else np.nan
            off = p["burst"] < (0.01 * ref if np.isfinite(ref) else 1e-3)     # transmitter off
            use = np.ones(n, bool) if off.all() else ~off
            ng = int(main(p["gates"][use]))
            use &= p["gates"] == ng
            use &= p["tick"] == main(p["tick"][use])
            sel = np.flatnonzero(use)
            self.lut = gn.smg1_table()
            self.payload, self.gates = p["payload"][sel], p["gates"][sel]
            self.az, self.el, self.time = az[sel], el[sel].astype(np.float64), t[sel]
            self.prt = p["tick"][sel] / SMG1_CLOCK_HZ
            step = np.flatnonzero(np.abs(np.diff(self.el)) > 0.2) + 1         # normally none
            self.sweep = np.zeros(sel.size, np.int32)
            self.sweep[step] = 1
            self.sweep = np.cumsum(self.sweep).astype(np.int32)
            self.fixed = self.el.copy()
            self.transition = np.zeros(sel.size, bool)
            self._build_meta(p, rad, site, np.flatnonzero(off), ng)
        except BaseException:
            self.close()
            raise

    def _build_meta(self, p, rad, site, off, ng):
        self.meta = m = _default_meta()
        m["format"] = "SMG1"
        m["vel_sign"] = -1.0
        m["npulses"], m["ngates"] = int(self.payload.size), ng
        m["gate_spacing_m"], m["start_range_m"] = SMG1_GATE_M, SMG1_FIRST_GATE_M
        pre = re.match(r"([A-Za-z]{3,4})_\d{8}_\d{6}", os.path.basename(self.path))
        m["radar_name"] = m["site_name"] = pre.group(1).upper() if pre else "TDWR"
        if _usable(site["lat"], 10, 72) and _usable(site["lon_west"], 30, 180):
            m["latitude"], m["longitude"] = site["lat"], -site["lon_west"]
        freq = site["freq_mhz"] if _usable(site["freq_mhz"], 4000, 7000) else 5620.0
        m["wavelength_m"] = C_LIGHT / (freq * 1e6)
        m["pulse_width_s"] = site["pulse_width"] if _usable(site["pulse_width"], 1e-8, 1e-4) else None
        m["beamwidth_deg"] = float(np.degrees(site["beam_h"])) if _usable(site["beam_h"], 1e-3, 0.1) else None
        for k in ("tilt", "volume"):
            m[k + "_number"] = int(site[k]) if np.isfinite(site[k]) else None
        _set_prt(m, self.prt)

        # Noise: the samples taken with the transmitter off (at least 32 pulses)
        nz = rad["noise_mw"][np.isfinite(rad["noise_mw"]) & (rad["noise_mw"] > 0)]
        dsp = _db(np.median(nz)) if nz.size else None              # the DSP's own figure, dBm
        noise = None
        if off.size >= 32 and off.size < p["payload"].size:
            g, c = np.unique(p["gates"][off], return_counts=True)
            g = int(g[c.argmax()])
            off = off[p["gates"][off] == g][:4096]
            if off.size >= 32 and g > 1:
                x = self.lut[self._codes(p["payload"][off], p["gates"][off], g)].astype(np.float64)
                noise = float(np.median((x ** 2).sum(axis=2).mean(axis=0)[1:]))
        c_db = _smg1_radar_constant(site)
        if noise:
            dbm_off = dsp - _db(noise) if dsp is not None else SMG1_DBM_OFFSET
            m["noise_dbm_h"] = _db(noise)                          # in sample units
            m["dbz0_h"] = c_db + _db(noise) + dbm_off if c_db is not None else SMG1_DBZ_CAL
            m["calibrated"] = True
        else:                                                      # noise comes from the data
            dbm_off = SMG1_DBM_OFFSET
            m["dbz0_h"] = c_db + dsp if c_db is not None and dsp is not None else SMG1_DBZ_CAL
        m["receiver_gain_h"] = -dbm_off

    def _codes(self, payload, gates, ng, out=None):
        return _lib("SMG1").smg1_codes(self._mm, payload, gates, ng, out)

    def blocks(self, size=4096):
        ng = self.meta["ngates"]
        for a in range(0, self.payload.size, size):
            b = min(self.payload.size, a + size)
            h = self.lut[self._codes(self.payload[a:b], self.gates[a:b], ng)]
            yield self._block(h.view(np.complex64).reshape(b - a, ng), None, a, b)

    def raw_codes(self, progress_cb=None):
        """All pulses as (CodedIQ, None): the 16-bit samples as stored."""
        n, ng = self.payload.size, self.meta["ngates"]
        out = np.empty((n, ng, 2), np.uint16)
        for a in range(0, n, 16384):
            b = min(n, a + 16384)
            self._codes(self.payload[a:b], self.gates[a:b], ng, out[a:b])
            if progress_cb:
                progress_cb(f"Reading pulses… {100.0 * b / n:.0f}%")
        return CodedIQ(out, self.lut), None


# frxxIQ

def _open_nc(path):
    try:
        import netCDF4
    except ImportError:
        raise IQFormatError("frxxIQ files need the netCDF4 package.")
    nc = netCDF4.Dataset(path, "r")
    nc.set_auto_maskandscale(False)
    return nc


def is_frxx(path):
    b = _head(path, 8)
    if not (b == b"\x89HDF\r\n\x1a\n" or b[:3] == b"CDF"):
        return False
    try:
        nc = _open_nc(path)
    except Exception:
        return False
    try:
        return str(getattr(nc, "frxx_data_type", "")) == "IQ"
    finally:
        nc.close()


def _epoch(units):
    """Epoch seconds of "seconds since <ISO time>"."""
    s = re.sub(r"^\s*seconds\s+since\s+", "", str(units)).strip().replace("Z", "+00:00")
    d = datetime.fromisoformat(s)
    return (d if d.tzinfo else d.replace(tzinfo=timezone.utc)).timestamp()


class FrxxSource(_MappedSource):
    """frxxIQ netCDF file: samples iq [pol][range][time][I, Q]."""

    def __init__(self, path):
        _lib("frxxIQ")
        self.path = path
        self._h = self._v = None
        try:
            self._nc = nc = _open_nc(path)
        except OSError as e:
            raise IQFormatError(f"could not open the netCDF file: {e}")
        try:
            if str(getattr(nc, "frxx_data_type", "")) != "IQ":
                raise IQFormatError("not a frxxIQ file (frxx_data_type is not IQ)")
            var = nc.variables.get("iq")
            if var is None:
                raise IQFormatError("this frxxIQ file holds no samples (no 'iq' variable)")
            if var.dimensions != ("pol", "range", "time", "iqdim") or var.shape[3] != 2:
                raise IQFormatError(f"unexpected layout of 'iq': {var.dimensions}")
            if 0 in var.shape or var.shape[1] < 2:
                raise IQFormatError("no pulses in file")
            self._build_meta(nc, var)
        except KeyError as e:
            self.close()
            raise IQFormatError(f"the frxxIQ file has no {e}")
        except BaseException:
            self.close()
            raise

    def _build_meta(self, nc, var):
        npol, ng, n = var.shape[:3]
        get = lambda k: np.ma.filled(nc.variables[k][...], np.nan) if nc.variables[k].dtype.kind == "f" \
            else np.asarray(nc.variables[k][...])                       # noqa: E731

        def one(k, i=0, default=np.nan):
            if k not in nc.variables:
                return default
            a = np.atleast_1d(get(k)).ravel()
            return float(a[min(i, a.size - 1)]) if a.size else default

        self.meta = m = _default_meta()
        m["format"] = "frxxIQ"
        m["vel_sign"] = 1.0 if str(getattr(nc, "phase_direction", "normal")) == "reversed" else -1.0
        m["phidp_sign"] = -1.0                                           # frxx: arg<H V*> + Pcal
        m["phidp_offset"] = one("Pcal", default=0.0)
        m["zdr_correction"] = one("Dcal", default=0.0)
        m["radar_name"] = m["site_name"] = str(getattr(nc, "instrument_name", "") or "Unknown")
        m["npulses"], m["ngates"], m["dual_pol"] = int(n), int(ng), npol >= 2
        rng = get("range").astype(np.float64)
        m["start_range_m"] = float(rng[0])
        m["gate_spacing_m"] = float((rng[-1] - rng[0]) / (ng - 1))
        if not m["gate_spacing_m"] > 0:
            raise IQFormatError("bad range gates")
        lat, lon, alt = one("latitude"), one("longitude"), one("altitude")
        if _usable(lat, -90, 90) and _usable(lon, -180, 360):
            m["latitude"], m["longitude"] = lat, (lon - 360.0 if lon > 180 else lon)
            m["altitude"] = alt if np.isfinite(alt) else None
        wl = one("wavelength")
        if _usable(wl, 1e-3, 1.0):
            m["wavelength_m"] = wl
        else:
            m["wavelength_m"], m["wavelength_guessed"] = 0.0533, True
        pw = one("pulse_width")
        m["pulse_width_s"] = pw if _usable(pw, 1e-9, 1e-2) else None
        self.az = get("azimuth").astype(np.float64) % 360.0
        self.el = get("elevation").astype(np.float64)
        self.time = _epoch(nc.variables["time"].units) + get("time").astype(np.float64)
        self.prt = get("prt").astype(np.float64)
        if not (self.az.size == self.el.size == self.time.size == self.prt.size == n):
            raise IQFormatError("azimuth, elevation, time and prt do not match the number of pulses")
        _set_prt(m, self.prt)
        m["is_rhi"] = _looks_rhi(self.az, self.el)

        _sweeps_from_motion(self)
        s0 = np.atleast_1d(get("sweep_start_ray_index")).astype(np.int64)
        s1 = np.atleast_1d(get("sweep_end_ray_index")).astype(np.int64)
        if s0.size > 1 and s0.size == s1.size:                           # several sweeps stored
            num = np.zeros(n, np.int32)
            for i, (a, b) in enumerate(zip(s0, s1)):
                num[max(0, a):b + 1] = i
            self.sweep = num

        def probe():
            k = slice(n // 2, min(n, n // 2 + 512), 1)
            f = lambda i: self._read(i, k)                               # noqa: E731
            return f(0), (f(1) if npol >= 2 else None)
        nh, nv = (10.0 ** (one("noise", i) / 10.0) for i in (0, 1))
        _rk_calibrate(m, nh, nv, one("Zcal", 0), one("Zcal", 1), probe)

    def _read(self, pol, when=None, progress=None):
        """Channel `pol` as complex64 [pulses, gates]; when = slice of pulses (default all)."""
        gn, var = _lib("frxxIQ"), self._nc.variables["iq"]
        ng, n = var.shape[1], var.shape[2]
        when = when or slice(0, n, 1)
        k = len(range(*when.indices(n)))
        out = np.empty((k, ng), np.complex64)
        sc = getattr(var, "scale_factor", None)
        of = getattr(var, "add_offset", None)
        fill = getattr(var, "_FillValue", None)
        chunk = var.chunking()
        base = chunk[1] if isinstance(chunk, (list, tuple)) else 1
        step = max(base, (64 << 20) // (n * 8) // base * base, 1)        # whole chunks, ~64 MB
        for a in range(0, ng, step):
            b = min(ng, a + step)
            x = np.asarray(var[pol, a:b, when, :])
            if x.dtype.kind != "f" or sc is not None or of is not None:  # packed integers
                bad = x == fill if fill is not None else None
                x = x * np.float32(1.0 if sc is None else sc) + np.float32(0.0 if of is None else of)
                if bad is not None:
                    x[bad] = np.nan
            gn.iq_range_to_pulse(x, a, out)
            if progress:
                progress(b / ng)
        return out

    def read_pulses(self, progress_cb=None):
        """All pulses, (h, v) complex64 [npulse, ngates] (v None for one channel)."""
        np_ = 2 if self.meta["dual_pol"] else 1
        tell = lambda i: (lambda f: progress_cb(f"Reading pulses… {100.0 * (i + f) / np_:.0f}%")) \
            if progress_cb else None                                     # noqa: E731
        h = self._read(0, progress=tell(0))
        return h, (self._read(1, progress=tell(1)) if np_ == 2 else None)

    def blocks(self, size=4096):
        h, v = self.read_pulses()
        for a in range(0, len(h), size):
            b = min(len(h), a + size)
            yield self._block(h[a:b], None if v is None else v[a:b], a, b)

    def close(self):
        if getattr(self, "_nc", None) is not None:
            self._nc.close()
        self._nc = None
