"""
IQ_beta/iq_formats.py

Time-series (I/Q) file readers. Every format is turned into the same thing: a
source object with a metadata dict and a pulse stream,

    src = open_iq_source(path)
    src.meta                    # wavelength, gate geometry, calibration, PRTs, site ...
    for blk in src.blocks(4096):
        blk.h, blk.v            # complex64 [n, ngates] (v None for single-pol)
        blk.az, blk.el          # float64 [n] degrees
        blk.time                # float64 [n] epoch seconds
        blk.prt                 # float64 [n] seconds since the previous pulse (NaN unknown)
        blk.transition          # bool [n] antenna in transition
        blk.sweep               # int32 [n] sweep number (0 when the format has none)
        blk.fixed_angle         # float64 [n] commanded angle (NaN unknown)
    src.close()

Pulses are decoded one block at a time from a memory map, so a file is never
held in memory as complex samples all at once (a step toward processing a
live pulse stream). The heavy loops (IWRF packet walk, I/Q decode) run in
libgurt when it is available, with numpy fallbacks.

Formats:
    IWRF time series (.iwrf_ts, NCAR / DOW / COW / SPOL)   - IwrfSource
    Vaisala RVP8 / RVP900 tsarchive (rvp8PulseInfo text)   - VaisalaSource
    RadarKit .rkc / .rkr, SMG1 (TDWR), frxxIQ netCDF       - iq_files.py
"""

import bz2
import mmap
import os
import re
import struct
import sys

import numpy as np

_here = os.path.dirname(os.path.abspath(__file__))
_root = os.path.dirname(_here)
for _p in (os.path.join(_root, "libgurt", "python"),):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    import gurt_native as _gn
except Exception:                      # pragma: no cover - library missing
    _gn = None


def _native():
    if os.environ.get("GURT_NO_NATIVE"):
        return None
    if _gn is not None and _gn.has_iq():
        return _gn
    return None


class IQFormatError(Exception):
    pass


def prefetch_file(path, progress_cb=None, chunk=32 << 20):
    """Read a file front to back in large chunks so the OS file cache holds it
    before it is memory-mapped. Page-by-page reads through a memory map run at
    about half a hard drive's streaming speed (59 vs 119 MB/s measured on a
    7200 rpm disk); on an SSD or an already-cached file this costs ~0.1 s."""
    try:
        size = os.path.getsize(path)
        if path.lower().endswith(".bz2") or size < (64 << 20):
            return
        buf = bytearray(chunk)
        mv = memoryview(buf)
        done = 0
        with open(path, "rb", buffering=0) as fh:
            while True:
                k = fh.readinto(mv)
                if not k:
                    break
                done += k
                if progress_cb:
                    progress_cb(f"Reading file… {100.0 * done / size:.0f}%")
    except OSError:
        pass                                   # the real open reports any problem


class CodedIQ:
    """Complex samples held as 16-bit (I, Q) codes, uint16 [npulse, ngates, 2],
    plus the float32 [65536] table that decodes them: half the memory of
    complex64. Row slices are views; np.asarray() decodes."""
    __slots__ = ("codes", "lut")

    def __init__(self, codes, lut):
        self.codes, self.lut = codes, lut

    @property
    def shape(self):
        return self.codes.shape[:2]

    @property
    def nbytes(self):
        return self.codes.nbytes

    def __len__(self):
        return self.codes.shape[0]

    def __getitem__(self, idx):
        if isinstance(idx, slice):
            return CodedIQ(self.codes[idx], self.lut)
        return self.decode()[idx]

    def decode(self):
        return self.lut[self.codes].view(np.complex64).reshape(self.shape)

    def __array__(self, dtype=None, copy=None):
        a = self.decode()
        return a if dtype is None else a.astype(dtype)


class PulseBlock:
    __slots__ = ("h", "v", "az", "el", "time", "prt", "transition", "sweep", "fixed_angle")

    def __init__(self, h, v, az, el, time, prt, transition, sweep, fixed_angle):
        self.h, self.v = h, v
        self.az, self.el, self.time, self.prt = az, el, time, prt
        self.transition, self.sweep, self.fixed_angle = transition, sweep, fixed_angle

    def __len__(self):
        return len(self.az)


def _default_meta():
    return dict(
        format="", radar_name="Unknown", site_name="", latitude=None, longitude=None,
        altitude=None, wavelength_m=None, prt_s=None, prt_long_s=None, staggered=False,
        start_range_m=0.0, gate_spacing_m=None, ngates=0, dual_pol=False,
        noise_dbm_h=None, noise_dbm_v=None, dbz0_h=None, dbz0_v=None, dbz_correction=0.0,
        zdr_correction=0.0, receiver_gain_h=0.0, receiver_gain_v=0.0, vel_sign=-1.0,
        phidp_sign=1.0, swap_odd=False, scan_mode=None, is_rhi=False,
        integration_cycle_pulses=0, pulse_width_s=None, npulses=0, calibrated=False,
        beamwidth_deg=None,
    )


# IWRF

_ID_RADAR_INFO = 0x77770002
_ID_SCAN_SEGMENT = 0x77770003
_ID_TS_PROCESSING = 0x77770005
_ID_CALIBRATION = 0x77770008
_ID_PULSE_HEADER = 0x7777000C
_ID_GEOREF = 0x77770111
_INFO = 56

_CAL_NAMES = (
    "wavelength_cm beamwidth_deg_h beamwidth_deg_v gain_ant_db_h gain_ant_db_v "
    "pulse_width_us xmit_power_dbm_h xmit_power_dbm_v "
    "two_way_waveguide_loss_db_h two_way_waveguide_loss_db_v "
    "two_way_radome_loss_db_h two_way_radome_loss_db_v receiver_mismatch_loss_db "
    "radar_constant_h radar_constant_v "
    "noise_dbm_hc noise_dbm_hx noise_dbm_vc noise_dbm_vx "
    "receiver_gain_db_hc receiver_gain_db_hx receiver_gain_db_vc receiver_gain_db_vx "
    "base_dbz_1km_hc base_dbz_1km_hx base_dbz_1km_vc base_dbz_1km_vx "
    "sun_power_dbm_hc sun_power_dbm_hx sun_power_dbm_vc sun_power_dbm_vx "
    "noise_source_power_dbm_h noise_source_power_dbm_v "
    "power_meas_loss_db_h power_meas_loss_db_v "
    "coupler_forward_loss_db_h coupler_forward_loss_db_v "
    "test_power_dbm_h test_power_dbm_v "
    "zdr_correction_db ldr_correction_db_h ldr_correction_db_v phidp_rot_deg "
    "receiver_slope_hc receiver_slope_hx receiver_slope_vc receiver_slope_vx "
    "i0_dbm_hc i0_dbm_hx i0_dbm_vc i0_dbm_vx "
    "dynamic_range_db_hc dynamic_range_db_hx dynamic_range_db_vc dynamic_range_db_vx "
    "k_squared_water dbz_correction").split()

_TS_NAMES_I = ("xmit_rcv_mode", "xmit_phase_mode", "prf_mode", "pulse_type")


def _pulse_dtype(e):
    f4, i4 = e + "f4", e + "i4"
    names, fmts = [], []

    def add(n, t):
        names.append(n)
        fmts.append(t)
    add("pkt_id", i4); add("pkt_len", i4); add("pkt_seq", e + "i8"); add("pkt_ver", i4)
    add("pkt_rid", i4); add("secs", e + "i8"); add("nsecs", i4); add("pkt_res", (i4, 5))
    add("pulse_seq_num", e + "i8")
    for n in ("scan_mode", "follow_mode", "volume_num", "sweep_num"):
        add(n, i4)
    for n in ("fixed_el", "fixed_az", "elevation", "azimuth", "prt", "prt_next", "pulse_width_us"):
        add(n, f4)
    for n in ("n_gates", "n_channels", "iq_encoding", "hv_flag", "antenna_transition",
              "phase_cohered", "status", "n_data"):
        add(n, i4)
    add("iq_offset", (i4, 4)); add("burst_mag", (f4, 4)); add("burst_arg", (f4, 4))
    add("burst_arg_diff", (f4, 4))
    add("scale", f4); add("offset", f4); add("n_gates_burst", i4)
    add("start_range_m", f4); add("gate_spacing_m", f4)
    add("event_flags", i4); add("txrx_state", i4); add("tx_phase_deg", f4); add("block_id", i4)
    add("unused", (i4, 4))
    dt = np.dtype({"names": names, "formats": fmts})
    assert dt.itemsize == 256, dt.itemsize
    return dt


def _valid(x, lo=-9000.0, hi=9000.0):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return False
    return np.isfinite(x) and lo < x < hi


def _cstr(b):
    return b.split(b"\0", 1)[0].decode("latin-1", "replace").strip()


def is_iwrf(path):
    try:
        with open(path, "rb") as f:
            b = f.read(4)
    except OSError:
        return False
    if len(b) < 4:
        return False
    for e in ("<", ">"):
        if 0x77770000 <= struct.unpack(e + "I", b)[0] <= 0x77770FFF:
            return True
    return False


def _py_index(buf, be, start=0):
    """Pure-Python packet walk (libgurt's gurt_iwrf_index does the same)."""
    e = ">" if be else "<"
    hdr = struct.Struct(e + "Ii")
    n = len(buf)
    pos = start
    offs, ids, lens = [], [], []
    magic = bytes([0x2A] * 4 + [0x7E] * 4)
    while pos + _INFO <= n:
        pid, ln = hdr.unpack_from(buf, pos)
        if (pid & 0xFFFFF000) != 0x77770000 or ln < _INFO or ln > (1 << 28):
            i = buf.find(magic, pos + 1)
            if i < 0:
                pos = n
                break
            pos = i + 8
            continue
        if pos + ln > n:
            break
        offs.append(pos)
        ids.append(pid)
        lens.append(ln)
        pos += ln
    return (np.array(offs, np.int64), np.array(ids, np.uint32), np.array(lens, np.int32), pos)


def _sigmet_fl16_lut():
    c = np.arange(65536, dtype=np.int64)
    out = np.zeros(65536, np.float64)
    hi = (c & 0xF000) != 0
    man = c & 0x7FF
    ex = (c >> 12) & 0xF
    man = np.where(c & 0x800, man | ~np.int64(0xFFF), man | 0x800)
    out[hi] = (man * (1 << ex).astype(np.float64) / 3.355443e7)[hi]
    v = ((c << 20) & 0xFFFFFFFF)
    v = np.where(v & 0x80000000, v - (1 << 32), v)
    out[~hi] = (v / 1.759218e13)[~hi]
    return out.astype(np.float32)


_FL16 = None


def _py_decode_pulse(buf, e, hd, off, ngout, want_v):
    """numpy decode of one pulse payload -> (h, v) complex64 [ngout]."""
    global _FL16
    enc, nch, ng, nb = int(hd["iq_encoding"]), int(hd["n_channels"]), int(hd["n_gates"]), int(hd["n_gates_burst"])
    n = 2 * nch * (ng + nb)
    if enc == 1:
        raw = np.frombuffer(buf, e + "f4", n, off).astype(np.float64)
    elif enc == 2:
        raw = np.frombuffer(buf, e + "i2", n, off) * float(hd["scale"]) + float(hd["offset"])
    elif enc == 5:
        raw = np.frombuffer(buf, e + "i4", n, off) * float(hd["scale"]) + float(hd["offset"])
    elif enc == 3:
        p = np.frombuffer(buf, e + "i2", n, off).astype(np.float64)
        mag = 10.0 ** (p[0::2] * float(hd["scale"]) / 20.0) * 10.0 ** (float(hd["offset"]) / 20.0)
        ph = np.deg2rad(p[1::2] * (180.0 / 32767.0))
        raw = np.empty(n)
        raw[0::2] = mag * np.cos(ph)
        raw[1::2] = mag * np.sin(ph)
    elif enc == 4:
        if _FL16 is None:
            _FL16 = _sigmet_fl16_lut()
        raw = _FL16[np.frombuffer(buf, e + "u2", n, off)].astype(np.float64)
    else:
        raise IQFormatError(f"unsupported IWRF iq_encoding {enc}")
    cpx = (raw[0::2] + 1j * raw[1::2]).reshape(nch, nb + ng)[:, nb:]
    h = np.full(ngout, np.nan + 1j * np.nan, np.complex64)
    k = min(ng, ngout)
    h[:k] = cpx[0, :k]
    v = None
    if want_v:
        v = np.full(ngout, np.nan + 1j * np.nan, np.complex64)
        if nch > 1:
            v[:k] = cpx[1, :k]
    return h, v


class IwrfSource:
    """IWRF time-series file (one file; typically one sweep)."""

    def __init__(self, path, calibration=None):
        self.path = path
        self._f = open(path, "rb")
        try:
            self._mm = mmap.mmap(self._f.fileno(), 0, access=mmap.ACCESS_READ)
        except ValueError:
            self._f.close()
            raise IQFormatError("empty file")
        head = self._mm[:4]
        self.be = None
        for be, e in ((False, "<"), (True, ">")):
            if 0x77770000 <= struct.unpack(e + "I", head)[0] <= 0x77770FFF:
                self.be = be
                break
        if self.be is None:
            self.close()
            raise IQFormatError("first packet id is not 0x7777xxxx - not an IWRF time-series file")
        self.e = ">" if self.be else "<"
        gn = _native()
        if gn is not None:
            offs, ids, lens, _ = gn.iwrf_index(self._mm, self.be)
        else:
            offs, ids, lens, _ = _py_index(self._mm, self.be)
        self.meta = m = _default_meta()
        m["format"] = "IWRF"
        m["vel_sign"] = -1.0
        self._parse_meta(offs, ids, calibration)
        sel = ids == _ID_PULSE_HEADER
        poffs = offs[sel]
        if poffs.size == 0:
            self.close()
            raise IQFormatError("no pulses in file")
        dt = _pulse_dtype(self.e)
        if gn is not None:
            raw = gn.gather(self._mm, poffs, 256)
            hd = raw.view(dt).reshape(-1)
        else:
            hd = np.empty(poffs.size, dt)
            mv = memoryview(self._mm)
            for i, o in enumerate(poffs.tolist()):
                hd[i] = np.frombuffer(mv[o:o + 256], dt)[0]
            del mv
        good = (hd["n_gates"] > 0) & (hd["n_channels"] >= 1) & (hd["iq_encoding"] >= 1) & (hd["iq_encoding"] <= 5)
        self.hd = hd[good]
        self.poffs = poffs[good] + 256           # payload starts after info + 200-byte header
        self._finish_meta()

    def _body(self, off, ln):
        return self._mm[off + _INFO: off + ln]

    def _parse_meta(self, offs, ids, calibration):
        e, m = self.e, self.meta
        lens = None

        def first(pid):
            k = np.flatnonzero(ids == pid)
            return int(offs[k[0]]) if k.size else None
        mm = self._mm
        o = first(_ID_RADAR_INFO)
        if o is not None:
            ln = struct.unpack_from(e + "i", mm, o + 4)[0]
            b = self._body(o, ln)
            lat, lon, alt = struct.unpack_from(e + "3f", b, 0)
            bw_h, bw_v, wl_cm = struct.unpack_from(e + "3f", b, 16)
            m["latitude"], m["longitude"], m["altitude"] = lat, lon, alt
            if _valid(wl_cm, 0, 1000) and wl_cm > 0:
                m["wavelength_m"] = wl_cm / 100.0
            m["beamwidth_deg"] = bw_h if _valid(bw_h, 0, 20) else None
            nm_off = 4 * 9 + 25 * 4
            if len(b) >= nm_off + 64:
                m["radar_name"] = _cstr(b[nm_off:nm_off + 32]) or "Unknown"
                m["site_name"] = _cstr(b[nm_off + 32:nm_off + 64])
        o = first(_ID_TS_PROCESSING)
        if o is not None:
            ln = struct.unpack_from(e + "i", mm, o + 4)[0]
            b = self._body(o, ln)
            xr, xp, prf_mode, ptype = struct.unpack_from(e + "4i", b, 0)
            prt_us, prt2_us = struct.unpack_from(e + "2f", b, 16)
            pw_us, r0, dr = struct.unpack_from(e + "3f", b, 32)
            icp = struct.unpack_from(e + "i", b, 44)[0]
            m["xmit_rcv_mode"] = xr
            m["prf_mode"] = prf_mode
            m["swap_odd"] = xr == 6
            if _valid(pw_us, 0, 1000):
                m["pulse_width_s"] = pw_us * 1e-6
            if _valid(r0, -1e6, 1e7):
                m["start_range_m"] = float(r0)
            if _valid(dr, 0, 1e5) and dr > 0:
                m["gate_spacing_m"] = float(dr)
            m["integration_cycle_pulses"] = icp if 0 < icp < 100000 else 0
            if prf_mode in (2, 3, 4) and _valid(prt_us, 0, 1e6) and _valid(prt2_us, 0, 1e6) and prt2_us > 0:
                m["prt_s"] = min(prt_us, prt2_us) * 1e-6
                m["prt_long_s"] = max(prt_us, prt2_us) * 1e-6
                m["staggered"] = True
            elif _valid(prt_us, 0, 1e6) and prt_us > 0:
                m["prt_s"] = prt_us * 1e-6
        o = first(_ID_SCAN_SEGMENT)
        if o is not None:
            ln = struct.unpack_from(e + "i", mm, o + 4)[0]
            b = self._body(o, ln)
            m["scan_mode"] = struct.unpack_from(e + "i", b, 0)[0]
        o = first(_ID_GEOREF)
        if o is not None:
            ln = struct.unpack_from(e + "i", mm, o + 4)[0]
            b = self._body(o, ln)
            alt_km = struct.unpack_from(e + "f", b, 8)[0]
            lon, lat = struct.unpack_from(e + "2d", b, 8 + 18 * 4)
            if _valid(lat, -91, 91) and _valid(lon, -361, 361) and (lat or lon):
                m["latitude"], m["longitude"] = lat, lon
                if _valid(alt_km, -1, 10):
                    m["altitude"] = alt_km * 1000.0
        cal = None
        if calibration:
            cal = dict(calibration)
        else:
            o = first(_ID_CALIBRATION)
            if o is not None:
                ln = struct.unpack_from(e + "i", mm, o + 4)[0]
                b = self._body(o, ln)
                n = min(len(_CAL_NAMES), len(b) // 4)
                cal = dict(zip(_CAL_NAMES[:n], struct.unpack_from(e + f"{n}f", b, 0)))
        self._apply_cal(cal)
        del lens

    def _apply_cal(self, cal):
        m = self.meta
        if not cal:
            return
        need = ("noise_dbm_hc", "receiver_gain_db_hc", "base_dbz_1km_hc")
        if not all(_valid(cal.get(k)) for k in need):
            return
        m["calibrated"] = True
        m["noise_dbm_h"] = float(cal["noise_dbm_hc"])
        m["receiver_gain_h"] = float(cal["receiver_gain_db_hc"])
        m["dbz0_h"] = float(cal["base_dbz_1km_hc"])
        nv, gv, zv = cal.get("noise_dbm_vc"), cal.get("receiver_gain_db_vc"), cal.get("base_dbz_1km_vc")
        m["noise_dbm_v"] = float(nv) if _valid(nv) else m["noise_dbm_h"]
        m["receiver_gain_v"] = float(gv) if _valid(gv) else m["receiver_gain_h"]
        m["dbz0_v"] = float(zv) if _valid(zv) else m["dbz0_h"]
        dc = cal.get("dbz_correction", 0.0)
        m["dbz_correction"] = float(dc) if _valid(dc, -100, 100) else 0.0
        zc = cal.get("zdr_correction_db", 0.0)
        m["zdr_correction"] = float(zc) if _valid(zc, -100, 100) else 0.0
        if not m["wavelength_m"] and _valid(cal.get("wavelength_cm"), 0, 1000) and cal["wavelength_cm"] > 0:
            m["wavelength_m"] = float(cal["wavelength_cm"]) / 100.0

    def _finish_meta(self):
        m, hd = self.meta, self.hd
        ng = hd["n_gates"]
        m["ngates"] = int(np.max(ng))
        m["npulses"] = int(hd.size)
        m["dual_pol"] = bool(np.median(hd["n_channels"]) >= 2)
        r0 = float(np.median(hd["start_range_m"]))
        dr = float(np.median(hd["gate_spacing_m"]))
        if _valid(dr, 0, 1e5) and dr > 0:
            m["gate_spacing_m"] = dr
            if _valid(r0, -1e6, 1e7):
                m["start_range_m"] = r0
        if not m["gate_spacing_m"]:
            raise IQFormatError("IWRF file has no gate spacing")
        prt = hd["prt"].astype(np.float64)
        prt = prt[np.isfinite(prt) & (prt > 0) & (prt < 1)]
        if prt.size:
            lo, hi = np.percentile(prt, [10, 90])
            if hi > lo * 1.1:
                m["staggered"] = True
                m["prt_s"] = float(np.median(prt[prt < (lo + hi) / 2]))
                m["prt_long_s"] = float(np.median(prt[prt >= (lo + hi) / 2]))
            else:
                m["staggered"] = False
                m["prt_s"] = float(np.median(prt))
                m["prt_long_s"] = None
        sm = m.get("scan_mode")
        if sm is None:
            sm = int(np.median(hd["scan_mode"]))
            m["scan_mode"] = sm
        m["is_rhi"] = sm in (3, 16)
        if not m["wavelength_m"]:
            m["wavelength_m"] = 0.0533           # C band guess; flagged in warnings
            m["wavelength_guessed"] = True

    def blocks(self, size=4096):
        hd, m = self.hd, self.meta
        ngout = m["ngates"]
        want_v = m["dual_pol"]
        gn = _native()
        t_all = hd["secs"].astype(np.float64) + hd["nsecs"].astype(np.float64) * 1e-9
        for a in range(0, hd.size, size):
            b = min(hd.size, a + size)
            sl = hd[a:b]
            if gn is not None:
                h, v = gn.iwrf_decode(self._mm, self.be, self.poffs[a:b], sl["iq_encoding"],
                                      sl["n_channels"], sl["n_gates"], sl["n_gates_burst"],
                                      sl["scale"], sl["offset"], ngout, 1.0, want_v)
            else:
                h = np.empty((b - a, ngout), np.complex64)
                v = np.empty((b - a, ngout), np.complex64) if want_v else None
                for i in range(b - a):
                    hh, vv = _py_decode_pulse(self._mm, self.e, sl[i], int(self.poffs[a + i]), ngout, want_v)
                    h[i] = hh
                    if want_v:
                        v[i] = vv
            prt = sl["prt"].astype(np.float64)
            prt[~(np.isfinite(prt) & (prt > 0) & (prt < 1))] = np.nan
            fx = np.where(m["is_rhi"], sl["fixed_az"], sl["fixed_el"]).astype(np.float64)
            fx[~((fx > -720) & (fx < 720))] = np.nan
            yield PulseBlock(h, v, sl["azimuth"].astype(np.float64) % 360.0,
                             sl["elevation"].astype(np.float64), t_all[a:b], prt,
                             sl["antenna_transition"] != 0, sl["sweep_num"].astype(np.int32), fx)

    def pulse_info(self):
        """(az, el, time, prt, transition, sweep, fixed_angle) for every pulse."""
        hd, m = self.hd, self.meta
        t_all = hd["secs"].astype(np.float64) + hd["nsecs"].astype(np.float64) * 1e-9
        prt = hd["prt"].astype(np.float64)
        prt[~(np.isfinite(prt) & (prt > 0) & (prt < 1))] = np.nan
        fx = np.where(m["is_rhi"], hd["fixed_az"], hd["fixed_el"]).astype(np.float64)
        fx[~((fx > -720) & (fx < 720))] = np.nan
        return (hd["azimuth"].astype(np.float64) % 360.0, hd["elevation"].astype(np.float64),
                t_all, prt, hd["antenna_transition"] != 0, hd["sweep_num"].astype(np.int32), fx)

    def raw_codes(self, progress_cb=None):
        """All pulses as CodedIQ (h, v) when every pulse is scaled 16-bit I/Q
        (encoding 2) with one scale / offset, one gate count and one burst
        length; else None (the caller decodes to complex64 instead)."""
        hd, m = self.hd, self.meta
        gn = _native()
        ng = int(m["ngates"])
        if gn is None or hd.size == 0:
            return None
        enc, nch, ngs, nbs = hd["iq_encoding"], hd["n_channels"], hd["n_gates"], hd["n_gates_burst"]
        sc, of = hd["scale"], hd["offset"]
        dual = bool(m["dual_pol"])
        if not (np.all(enc == 2) and np.all(ngs == ng) and np.all(nbs == nbs[0])
                and np.all(sc == sc[0]) and np.all(of == of[0]) and np.all(nch >= (2 if dual else 1))):
            return None
        nb = int(nbs[0])
        code = np.arange(65536, dtype=np.uint32).astype(np.uint16).view(np.int16).astype(np.float64)
        lut = (code * float(sc[0]) + float(of[0])).astype(np.float32)   # as gurt_iwrf_decode
        n = hd.size
        hc = np.empty((n, ng, 2), np.uint16)
        vc = np.empty((n, ng, 2), np.uint16) if dual else None
        step = 16384
        for a in range(0, n, step):
            b = min(n, a + step)
            off = self.poffs[a:b]
            hc[a:b] = gn.gather(self._mm, off + nb * 4, ng * 4).view(np.uint16).reshape(b - a, ng, 2)
            if dual:
                vc[a:b] = gn.gather(self._mm, off + (nb + ng) * 4 + nb * 4, ng * 4).view(np.uint16).reshape(b - a, ng, 2)
            if progress_cb:
                progress_cb(f"Reading pulses… {100.0 * b / n:.0f}%")
        if self.be:
            hc.byteswap(inplace=True)
            if vc is not None:
                vc.byteswap(inplace=True)
        return CodedIQ(hc, lut), (CodedIQ(vc, lut) if dual else None)

    def close(self):
        try:
            if getattr(self, "_mm", None) is not None:
                self._mm.close()
        except BufferError:
            pass                                    # a block still references the map
        self._mm = None
        try:
            self._f.close()
        except Exception:
            pass


# Vaisala RVP8 / RVP900 tsarchive

_VKEYS = re.compile(rb"\n(iNumVecs|iVIQPerBin|iAz|iEl|iPrevPRT|iTimeUTC|iMSecUTC|iFlags)=(-?\d+)")


def is_vaisala(path):
    try:
        if path.lower().endswith(".bz2"):
            with bz2.open(path, "rb") as f:
                head = f.read(4096)
        else:
            with open(path, "rb") as f:
                head = f.read(4096)
    except OSError:
        return False
    return b"rvp8PulseInfo" in head or b"rvptsPulseInfo" in head


def _parse_info_block(text):
    out = {}
    for ln in text.decode("ascii", "ignore").splitlines():
        if "=" not in ln:
            continue
        k, val = ln.strip().split("=", 1)
        parts = val.split()
        vals = []
        for p in parts:
            try:
                vals.append(int(p))
            except ValueError:
                try:
                    vals.append(float(p))
                except ValueError:
                    vals.append(p)
        out[k] = vals[0] if len(vals) == 1 else (vals if vals else "")
    return out


def _decode_range_mask(info, skip=0):
    """(first gate range, spacing) of the iRangeMask bins after the first `skip`
    (the burst samples are written over the leading mask bins)."""
    mask = info.get("iRangeMask")
    res = info.get("fRangeMaskRes")
    if mask is None or res is None:
        return None, None
    if not isinstance(mask, list):
        mask = [mask]
    res = float(res)
    bins = [ii * 16 + bit for ii, mv in enumerate(mask) if isinstance(mv, int) and mv > 0
            for bit in range(16) if (mv >> bit) & 1]
    bins = bins[skip:]
    if not bins:
        return None, None
    start = bins[0] * res
    spacing = (bins[-1] * res - start) / (len(bins) - 1) if len(bins) > 1 else res
    return start, spacing


def _split_sweeps(ang, circular=False, win=32, tol=0.2, min_pulses=200):
    """Sweeps of a multi-tilt pulse stream from its fixed angle (elevation for
    PPI, azimuth for RHI): a pulse is steady when the angle stays within *tol*
    degrees over +-win pulses; steady runs at the same angle form one sweep,
    the rest is antenna transition. Returns (sweep int32, fixed float64, transition bool)."""
    a = np.asarray(ang, np.float64)
    n = a.size
    if circular:
        a = np.degrees(np.unwrap(np.radians(a)))
    if n < 4 * win:
        return np.zeros(n, np.int32), np.full(n, float(np.median(a) % 360 if circular else np.median(a))), np.zeros(n, bool)
    try:
        from scipy.ndimage import maximum_filter1d, minimum_filter1d
        span = maximum_filter1d(a, 2 * win + 1, mode="nearest") - minimum_filter1d(a, 2 * win + 1, mode="nearest")
    except ImportError:
        from numpy.lib.stride_tricks import sliding_window_view
        pad = np.pad(a, win, mode="edge")
        w = sliding_window_view(pad, 2 * win + 1)
        span = w.max(axis=1) - w.min(axis=1)
    steady = span < tol
    sweep = np.full(n, -1, np.int32)
    fixed = np.full(n, np.nan)
    edges = np.flatnonzero(np.diff(np.r_[0, steady.astype(np.int8), 0]))
    runs = [(s, e) for s, e in zip(edges[0::2], edges[1::2])]
    cur, cur_ang, last_end = -1, None, 0
    for s, e in runs:
        med = float(np.median(a[s:e]))
        if cur_ang is None or abs(med - cur_ang) > 2 * tol:
            if e - s < min_pulses:
                continue
            cur += 1
            cur_ang = med
        sweep[s:e] = cur
        fixed[s:e] = cur_ang
        last_end = e
    if cur < 0:
        return np.zeros(n, np.int32), np.full(n, float(np.median(a))), np.zeros(n, bool)
    trans = sweep < 0
    # transition pulses belong to the following sweep (ray formation skips them)
    idx = np.where(sweep >= 0, np.arange(n), n)
    nxt = np.minimum.accumulate(idx[::-1])[::-1]
    fill = np.where(nxt < n, sweep[np.minimum(nxt, n - 1)], cur)
    sweep = np.where(trans, fill, sweep).astype(np.int32)
    fixed = np.where(trans, np.nan, fixed)
    if circular:
        fixed = fixed % 360.0
    return sweep, fixed, trans


class VaisalaSource:
    """Vaisala RVP8 / RVP900 time-series archive (text headers + packed 16-bit I/Q)."""

    def __init__(self, path):
        from .vaisalaIQ import _IQ_LUT
        self._lut = _IQ_LUT
        self.path = path
        self._f = None
        if path.lower().endswith(".bz2"):
            with bz2.open(path, "rb") as f:
                self._mm = f.read()
        else:
            self._f = open(path, "rb")
            self._mm = mmap.mmap(self._f.fileno(), 0, access=mmap.ACCESS_READ)
        buf = self._mm
        i0 = buf.find(b"PulseInfo start")
        if i0 < 0:
            self.close()
            raise IQFormatError("rvp8PulseInfo / rvptsPulseInfo not found")
        i1 = buf.find(b"PulseInfo end", i0)
        if i1 < 0:
            self.close()
            raise IQFormatError("unterminated pulse info block")
        info = _parse_info_block(buf[i0:i1])
        self.info = info
        nl = buf.find(b"\n", i1)
        pos = pos0 = nl + 1
        rows = []
        find = buf.find
        n = len(buf)
        gn = _native()
        c_index = gn is not None and getattr(gn, "has_vaisala_index", lambda: False)()
        arr = None
        if c_index:                                        # C header scan
            body, vals = gn.vaisala_index(buf, pos0)
            if body.size:
                arr = np.column_stack([body, vals])
        while not c_index:
            s = find(b"PulseHdr start", pos)
            if s < 0:
                break
            e_ = find(b"PulseHdr end", s)
            if e_ < 0:
                break
            d = dict(_VKEYS.findall(buf[s:e_ + 1]))
            body = find(b"\n", e_) + 1
            nv = int(d.get(b"iNumVecs", 0))
            npol = max(1, int(d.get(b"iVIQPerBin", 1)))
            nbytes = nv * 4
            if body + nbytes * npol > n:
                break
            rows.append((body, nv, npol, int(d.get(b"iAz", 0)), int(d.get(b"iEl", 0)),
                         int(d.get(b"iPrevPRT", 0)), int(d.get(b"iTimeUTC", 0)),
                         int(d.get(b"iMSecUTC", 0))))
            pos = body + nbytes * npol
        if not c_index and rows:
            arr = np.array(rows, dtype=np.int64)
        if arr is None:
            self.close()
            raise IQFormatError("file contains no pulses")
        self.off, self.nvec, self.npol = arr[:, 0], arr[:, 1], arr[:, 2]
        self.az = (arr[:, 3] & 0xFFFF) * (360.0 / 65536.0)
        el = (arr[:, 4] & 0xFFFF) * (360.0 / 65536.0)
        self.el = np.where(el > 180.0, el - 360.0, el)   # small negative elevations
        self._first_hdr = _parse_info_block(buf[buf.find(b"PulseHdr start", pos0):int(arr[0, 0])])
        clk = float(info.get("fSyClkMHz") or 0) * 1e6
        prt = arr[:, 5].astype(np.float64)
        self.prt = np.where((prt > 0) & (clk > 0), prt / clk if clk else np.nan, np.nan)
        self.time = arr[:, 6].astype(np.float64) + arr[:, 7].astype(np.float64) / 1000.0
        self._build_meta()

    def _build_meta(self):
        info, m = self.info, _default_meta()
        self.meta = m
        m["format"] = "Vaisala"
        m["vel_sign"] = 1.0
        m["phidp_sign"] = 1.0
        m["radar_name"] = str(info.get("sSiteName") or "Unknown")
        m["site_name"] = m["radar_name"]
        wl = info.get("fWavelengthCM")
        m["wavelength_m"] = float(wl) / 100.0 if wl else 0.1
        pw = info.get("fPWidthUSec")
        m["pulse_width_s"] = float(pw) * 1e-6 if pw else None
        # The RVP8 writes the transmit burst into the first samples of each
        # channel block (2 by default; a producer that used another count puts
        # 9999 in uiqOnce.iLong[0] and the count in iLong[1]). They are not
        # gates: drop them, and the first gate is that many mask bins out.
        il = self._first_hdr.get("uiqOnce.iLong")
        nb = 2
        if isinstance(il, list) and len(il) >= 2 and il[0] == 9999 and 0 <= il[1] < 64:
            nb = int(il[1])
        self.n_burst = nb
        r0, dr = _decode_range_mask(info, skip=nb)
        if dr is None:
            dr = float(info.get("fRangeMaskRes") or 250.0)
            r0 = nb * dr
        m["gate_spacing_m"] = dr
        m["start_range_m"] = r0 + 0.5 * dr               # gate centers
        m["ngates"] = max(1, int(np.max(self.nvec)) - nb)
        m["npulses"] = int(self.off.size)
        m["dual_pol"] = bool(np.median(self.npol) >= 2)
        sat = info.get("fSaturationDBM")
        self.iq_scale = float(np.sqrt(10.0 ** (float(sat) / 10.0))) if sat is not None else 1.0
        nd = info.get("fNoiseDBm")
        if isinstance(nd, list) and len(nd) >= 2:
            m["noise_dbm_h"], m["noise_dbm_v"] = float(nd[0]), float(nd[1])
        elif nd is not None and nd != "":
            m["noise_dbm_h"] = m["noise_dbm_v"] = float(nd)
        zc = info.get("fDBzCalib")
        if zc is not None and zc != "":
            m["dbz0_h"] = m["dbz0_v"] = float(zc)
            m["calibrated"] = m["noise_dbm_h"] is not None
        else:
            m["dbz0_h"] = m["dbz0_v"] = 0.0
        prt = self.prt[np.isfinite(self.prt)]
        if prt.size:
            lo, hi = np.percentile(prt, [10, 90])
            if hi > lo * 1.1:
                m["staggered"] = True
                m["prt_s"] = float(np.median(prt[prt < (lo + hi) / 2]))
                m["prt_long_s"] = float(np.median(prt[prt >= (lo + hi) / 2]))
            else:
                m["prt_s"] = float(np.median(prt))
        if not m["prt_s"]:
            m["prt_s"] = 1e-3
        fh = self._first_hdr
        lat, lon = fh.get("inu.iLatitude"), fh.get("inu.iLongitude")
        if isinstance(lat, (int, float)) and isinstance(lon, (int, float)):
            lat, lon = lat * 180.0 / 2 ** 31, lon * 180.0 / 2 ** 31
            m["latitude"], m["longitude"] = lat, (lon - 360.0 if lon > 180 else lon)
            hgt = fh.get("inu.iHeight")
            m["altitude"] = float(hgt) if isinstance(hgt, (int, float)) else None
        st = info.get("taskID.iScanType")
        m["scan_mode"] = st
        # RVP8 scan types: 1 PPI, 2 RHI, 3 manual, 4 PPI full, 5 file
        el_span = float(np.ptp(self.el)) if self.el.size else 0.0
        az_span = float(np.ptp(np.unwrap(np.radians(self.az)))) * 180 / np.pi if self.az.size else 0.0
        m["is_rhi"] = (st == 2) or (el_span > 20 and el_span > az_span)
        win = int(min(2000, max(32, 0.5 / (m["prt_s"] or 1e-3))))    # +-0.5 s of pulses
        self.sweep, self.fixed, self.transition = _split_sweeps(
            self.az if m["is_rhi"] else self.el, circular=m["is_rhi"], win=win)

    def blocks(self, size=4096):
        m = self.meta
        ng = m["ngates"]
        nb = self.n_burst
        nt = ng + nb                                   # samples per channel incl. burst
        gn = _native()
        lut = self._lut
        sc = np.float32(self.iq_scale)
        lut_s = (lut * sc).astype(np.float32)
        for a in range(0, self.off.size, size):
            b = min(self.off.size, a + size)
            nv, off, npol = self.nvec[a:b], self.off[a:b], self.npol[a:b]
            uniform = bool(np.all(nv == nt))
            v = None
            if uniform and gn is not None:
                # (I, Q) float32 pairs straight from the scaled LUT are already complex64
                raw = gn.gather(self._mm, off + nb * 4, ng * 4)
                h = lut_s[raw.view("<u2")].view(np.complex64).reshape(b - a, ng)
                if m["dual_pol"]:
                    raw = gn.gather(self._mm, off + (nt + nb) * 4, ng * 4)
                    v = lut_s[raw.view("<u2")].view(np.complex64).reshape(b - a, ng)
                    bad = npol < 2
                    if bad.any():
                        v[bad] = np.nan
            else:
                h = np.full((b - a, ng), np.nan + 1j * np.nan, np.complex64)
                v = np.full((b - a, ng), np.nan + 1j * np.nan, np.complex64) if m["dual_pol"] else None
                for i in range(b - a):
                    k = int(nv[i])
                    o = int(off[i])
                    x = lut[np.frombuffer(self._mm, "<u2", 2 * k, o)].reshape(k, 2)[nb:]
                    kk = min(k - nb, ng)
                    if kk <= 0:
                        continue
                    h.real[i, :kk], h.imag[i, :kk] = x[:kk, 0] * sc, x[:kk, 1] * sc
                    if v is not None and npol[i] >= 2:
                        y = lut[np.frombuffer(self._mm, "<u2", 2 * k, o + 4 * k)].reshape(k, 2)[nb:]
                        v.real[i, :kk], v.imag[i, :kk] = y[:kk, 0] * sc, y[:kk, 1] * sc
            yield PulseBlock(h, v, self.az[a:b], self.el[a:b], self.time[a:b], self.prt[a:b],
                             self.transition[a:b], self.sweep[a:b], self.fixed[a:b])

    def pulse_info(self):
        """(az, el, time, prt, transition, sweep, fixed_angle) for every pulse."""
        return self.az, self.el, self.time, self.prt, self.transition, self.sweep, self.fixed

    def raw_codes(self, progress_cb=None):
        """All pulses as CodedIQ (h, v), or None when the file can't be held that
        way (pulses of differing length, half-present V channel, no libgurt)."""
        m = self.meta
        ng, nb = m["ngates"], self.n_burst
        nt = ng + nb
        gn = _native()
        if gn is None or not np.all(self.nvec == nt):
            return None
        dual = bool(m["dual_pol"])
        if dual and not np.all(self.npol >= 2):
            return None
        lut = (self._lut * np.float32(self.iq_scale)).astype(np.float32)
        n = self.off.size
        hc = np.empty((n, ng, 2), np.uint16)
        vc = np.empty((n, ng, 2), np.uint16) if dual else None
        step = 16384
        for a in range(0, n, step):
            b = min(n, a + step)
            off = self.off[a:b]
            hc[a:b] = gn.gather(self._mm, off + nb * 4, ng * 4).view("<u2").reshape(b - a, ng, 2)
            if dual:
                vc[a:b] = gn.gather(self._mm, off + (nt + nb) * 4, ng * 4).view("<u2").reshape(b - a, ng, 2)
            if progress_cb:
                progress_cb(f"Reading pulses… {100.0 * b / n:.0f}%")
        return CodedIQ(hc, lut), (CodedIQ(vc, lut) if dual else None)

    def close(self):
        if isinstance(getattr(self, "_mm", None), mmap.mmap):
            try:
                self._mm.close()
            except BufferError:
                pass
        self._mm = None
        if self._f is not None:
            self._f.close()
            self._f = None


FORMATS = ("auto", "IWRF", "Vaisala", "RadarKit", "SMG1", "frxxIQ")


def detect_iq_format(path):
    if is_iwrf(path):
        return "IWRF"
    if is_vaisala(path):
        return "Vaisala"
    from . import iq_files as more
    for fmt, test in (("SMG1", more.is_smg1), ("RadarKit", more.is_radarkit), ("frxxIQ", more.is_frxx)):
        if test(path):
            return fmt
    return None


def open_iq_source(path, fmt="auto", **kw):
    fmt = (fmt or "auto")
    if fmt == "auto":
        fmt = detect_iq_format(path)
        if fmt is None:
            raise IQFormatError("Not a recognized I/Q time-series file "
                                "(IWRF, Vaisala RVP8, RadarKit, SMG1 or frxxIQ).")
    if fmt == "IWRF":
        return IwrfSource(path, **kw)
    if fmt == "Vaisala":
        return VaisalaSource(path)
    if fmt in FORMATS:
        from . import iq_files as more
        return {"RadarKit": more.RadarKitSource, "SMG1": more.Smg1Source, "frxxIQ": more.FrxxSource}[fmt](path)
    raise IQFormatError(f"unknown I/Q format {fmt!r}")
