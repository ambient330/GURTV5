"""
IQ_beta/iq_moments.py

The one place moments are computed from I/Q, for every input format.

    sweeps, info = compute_moments(src, dwell=32, dwell_units="pulses")

* Pulse-pair processing over a DWELL, not interpolation to an angle grid:
  each ray is a run of N consecutive pulses and its moments come from the
  lag-0/lag-1 autocorrelations over those N pulses. The dwell length is given
  in pulses, in milliseconds (N = dwell / mean PRT) or in degrees (N = the
  pulses the antenna needs to move that far at its measured rate); when it is
  not given, the radar's own dwell from the file (IWRF integration cycle) is
  used, else 0.5 degree of antenna motion. The default is 32 pulses. Its angle
  is the (circular) mean of its pulses' angles. A ray never spans a gap in
  the pulse stream, an antenna transition or a sweep change; the stub at the
  end of a run is kept as a short ray when it has at least N/2 pulses.
* Staggered PRT is detected from the pulse PRTs; rays then start on a
  short-PRT pulse and hold an even number of pulses, and velocity is unfolded
  with the M:N stagger table (2:3, 3:4, 4:5).
* Pulses are consumed block by block from the source (src.blocks()), with
  the unfinished ray carried to the next block, so a file is processed as a
  stream of pulses and never held in memory in full.
* The arithmetic runs in libgurt (gurt_iq_moments, several threads); a numpy
  port of the same formulas is used when the library is not available.
"""

import os
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .iq_formats import _native, PulseBlock, CodedIQ

FIELDS = ("DBZ", "VEL", "WIDTH", "SNR", "NCP", "DBM", "ZDR", "RHOHV", "PHIDP",
          "DBZV", "SNRV", "DBMV")
CODED_FIELDS = ("DBZ2", "VEL2", "WIDTH2", "SNR2", "TRIP")   # second-trip products of phase-coded data
DUAL_FIELDS = ("ZDR", "RHOHV", "PHIDP", "DBZV", "SNRV", "DBMV")
PARAMS = ("wavelength", "prt", "prt_long", "noise_h", "noise_v", "dbz0_h", "dbz0_v",
          "dbz_corr", "zdr_cal", "phidp_off", "vel_sign", "snr_min", "atten_wl",
          "gain_h", "gain_v", "swap_odd", "phidp_sign", "uvm_vmax")


def phase_code_setting():
    """(spec, offset, sign) of the transmit phase code from GURT_PHASE_CODE / GURT_CODE_OFFSET / GURT_CODE_SIGN
    (set by `iq --phase-code`).  spec None = the data are not phase coded."""
    spec = (os.environ.get("GURT_PHASE_CODE", "") or "").strip()
    if spec.lower() in ("", "none", "off"):
        return None, "auto", "auto"
    return spec, (os.environ.get("GURT_CODE_OFFSET", "auto") or "auto").strip().lower(), \
        (os.environ.get("GURT_CODE_SIGN", "auto") or "auto").strip().lower()


def _coded_apply(out, have, dec, rkm, rel, params, ra_km):
    """Overwrite DBZ/VEL/WIDTH/SNR with the decoded first trip and return the second-trip fields (observed-gate
    grid: gate g holds the echo from range rkm[g] + ra_km)."""
    nh, wl = params["noise_h"], params["atten_wl"]
    F = {k: i for i, k in enumerate(have)}
    ex = {}
    for tag, pk, vk, wk, rr in (("", "p1", "v1", "w1", rkm), ("2", "p2", "v2", "w2", rkm + ra_km)):
        p, v, w = dec[pk], dec[vk], dec[wk]
        rc = np.where(rr < 0.001, 0.0, 20.0 * np.log10(np.maximum(rr, 1e-9)))
        with np.errstate(all="ignore"):
            snr = 10 * np.log10(p / nh) if nh > 0 else 10 * np.log10(p)
        ok = np.isfinite(p) & (p > 0) & (snr >= 10 * np.log10(params["snr_min"]) if nh > 0 else True)
        dbz = np.empty_like(p)
        for r in range(p.shape[0]):
            at = _atten_db(rel[r], rr, wl) if wl > 0 else 0.0
            dbz[r] = snr[r] + params["dbz0_h"] + rc + params["dbz_corr"] + at
        dbz = np.where(ok, dbz, np.nan).astype(np.float32)
        vv = np.where(ok & np.isfinite(v), v, np.nan).astype(np.float32)
        ww = np.where(ok & np.isfinite(w), np.clip(w, 0.01, None), np.nan).astype(np.float32)
        sn = np.where(ok, snr, np.nan).astype(np.float32)
        if tag == "":
            for k, a in (("DBZ", dbz), ("VEL", vv), ("WIDTH", ww), ("SNR", sn)):
                if k in F:
                    out[F[k]] = a
        else:
            ex.update(DBZ2=dbz, VEL2=vv, WIDTH2=ww, SNR2=sn)
    ex["TRIP"] = dec["strong"].astype(np.float32)
    return ex


def uvm_vmax_setting():
    """Largest |velocity| (m/s) for unfolded-velocity matching of staggered-PRT data, from the GURT_UVM_VMAX
    environment variable (set by `iq --dealias uvm`); 0 = the M:N table unfolding."""
    v = (os.environ.get("GURT_UVM_VMAX", "0") or "0").strip().lower()
    if v == "auto":
        return -1.0                              # 3 x the shorter PRT's Nyquist velocity
    try:
        return max(0.0, float(v))
    except ValueError:
        return 0.0


_XML_CAL = {"noiseDbmHc": "noise_dbm_hc", "noiseDbmVc": "noise_dbm_vc",
            "receiverGainDbHc": "receiver_gain_db_hc", "receiverGainDbVc": "receiver_gain_db_vc",
            "baseDbz1kmHc": "base_dbz_1km_hc", "baseDbz1kmVc": "base_dbz_1km_vc",
            "dbzCorrection": "dbz_correction", "zdrCorrectionDb": "zdr_correction_db",
            "wavelengthCm": "wavelength_cm"}


def read_cal_xml(path):
    """LROSE DsRadarCalib XML (TsCalAuto_*.xml) -> calibration dict (IWRF names)."""
    root = ET.parse(path).getroot()
    d = {}
    for tag, key in _XML_CAL.items():
        e = root.find(tag)
        if e is not None and e.text:
            try:
                d[key] = float(e.text)
            except ValueError:
                pass
    for k in ("noise_dbm_hc", "receiver_gain_db_hc", "base_dbz_1km_hc"):
        if k not in d or not np.isfinite(d[k]) or d[k] <= -9000:
            raise ValueError(f"{os.path.basename(path)}: {k} missing or invalid")
    return d


def _circ_mean_deg(a):
    r = np.radians(a)
    return float(np.degrees(np.arctan2(np.nanmean(np.sin(r)), np.nanmean(np.cos(r)))) % 360.0)


def _antenna_rate(ang, t, rhi):
    """Median antenna rate (deg/s) of a stretch of pulses."""
    n = len(ang)
    if n < 8:
        return 0.0
    lag = max(1, min(200, n // 4))
    d = ang[lag:] - ang[:-lag]
    if not rhi:
        d = (d + 180.0) % 360.0 - 180.0
    dt = t[lag:] - t[:-lag]
    ok = (dt > 0) & np.isfinite(d)
    if not ok.any():
        return 0.0
    return float(np.median(np.abs(d[ok]) / dt[ok]))


def _ray_mean(x, starts, lens):
    """Mean of x over each ray [start, start+len), via a cumulative sum (NaN-safe)."""
    x = np.asarray(x, np.float64)
    ok = np.isfinite(x)
    c = np.concatenate([[0.0], np.cumsum(np.where(ok, x, 0.0))])
    k = np.concatenate([[0], np.cumsum(ok)])
    e = starts + lens
    cnt = k[e] - k[starts]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(cnt > 0, (c[e] - c[starts]) / cnt, np.nan)


class PulseStore:
    """All pulses of an I/Q source decoded once and held in memory, so the
    moments can be re-estimated (e.g. a new dwell length) without reading or
    decoding the file again. Acts as a source for compute_moments: same .meta,
    and blocks() hands over every pulse as one block."""

    def __init__(self, src, progress_cb=None):
        m = src.meta
        self.meta = dict(m)
        self.path = getattr(src, "path", None)
        self.noise_estimate = None       # filled by the first compute_moments that needs it
        # 16-bit sample formats (Vaisala, IWRF scaled int16): keep the codes (half the
        # memory of complex64, no decode pass); the C kernel decodes them per ray
        raw = src.raw_codes(progress_cb) if hasattr(src, "raw_codes") else None
        if raw is not None:
            gn = _native()
            if gn is not None and getattr(gn, "has_iq_codes", lambda: False)():
                h, v = raw
                self.block = PulseBlock(h, v, *src.pulse_info())
                self.meta["npulses"] = len(h)
                return
        if hasattr(src, "read_pulses"):          # format that is not stored pulse by pulse
            h, v = src.read_pulses(progress_cb)
            self.block = PulseBlock(h, v, *src.pulse_info())
            self.meta["npulses"] = len(h)
            return
        n, ng = int(m.get("npulses") or 0), int(m["ngates"])
        dual = bool(m.get("dual_pol"))
        parts = []
        h = np.empty((n, ng), np.complex64) if n else None
        v = np.empty((n, ng), np.complex64) if (n and dual) else None
        i = 0
        for blk in src.blocks(8192):
            k = len(blk)
            if h is not None and i + k <= n and blk.h.shape[1] == ng:
                h[i:i + k] = blk.h
                if v is not None:
                    if blk.v is not None:
                        v[i:i + k] = blk.v
                    else:
                        v[i:i + k] = np.nan
            else:                                    # pulse count in meta was off
                h = v = None
            parts.append((blk.az, blk.el, blk.time, blk.prt, blk.transition, blk.sweep,
                          blk.fixed_angle, None if h is not None else (blk.h, blk.v)))
            i += k
            if progress_cb and n:
                progress_cb(f"Reading pulses… {100.0 * min(i, n) / n:.0f}%")
        if h is None:
            h = np.concatenate([p[7][0] for p in parts])
            v = np.concatenate([p[7][1] for p in parts]) if dual and all(p[7][1] is not None for p in parts) else None
        else:
            h = h[:i]
            v = v[:i] if v is not None else None
        cols = [np.concatenate([p[j] for p in parts]) for j in range(7)]
        self.block = PulseBlock(h, v, *cols)
        self.meta["npulses"] = i
        self.noise_estimate = None       # filled by the first compute_moments that needs it

    @property
    def nbytes(self):
        b = self.block
        return b.h.nbytes + (0 if b.v is None else b.v.nbytes)

    def blocks(self, size=None):
        yield self.block

    def close(self):
        pass


def _estimate_noise(x):
    """Noise power from the weakest gates of a block of pulses (no calibration available)."""
    if x is None:
        return None
    p = np.nanmean(np.abs(x[:, x.shape[1] // 10:]) ** 2, axis=0)
    p = p[np.isfinite(p) & (p > 0)]
    if p.size == 0:
        return None
    return float(np.median(np.sort(p)[: max(1, p.size // 10)]))


def _params(meta, noise_h, noise_v, snr_min_db, atten):
    stag = bool(meta.get("staggered") and meta.get("prt_long_s"))
    d = dict(
        wavelength=meta["wavelength_m"], prt=meta["prt_s"],
        prt_long=meta["prt_long_s"] if stag else 0.0,
        noise_h=noise_h or 0.0, noise_v=noise_v or 0.0,
        dbz0_h=meta.get("dbz0_h") or 0.0, dbz0_v=meta.get("dbz0_v") or 0.0,
        dbz_corr=meta.get("dbz_correction") or 0.0, zdr_cal=meta.get("zdr_correction") or 0.0,
        phidp_off=meta.get("phidp_offset") or 0.0, vel_sign=meta.get("vel_sign", -1.0),
        snr_min=10.0 ** (snr_min_db / 10.0),
        atten_wl=(meta["wavelength_m"] * 100.0) if atten else 0.0,
        gain_h=meta.get("receiver_gain_h") or 0.0, gain_v=meta.get("receiver_gain_v") or 0.0,
        swap_odd=1.0 if meta.get("swap_odd") else 0.0, phidp_sign=meta.get("phidp_sign", 1.0),
        uvm_vmax=0.0)
    vm = (meta.get("uvm_vmax") or uvm_vmax_setting()) if stag else 0.0
    if vm < 0:
        # the velocity range two PRTs can tell apart: the extended Nyquist velocity of the closest M:N ratio.
        # (Beyond it two estimates cannot decide between candidates; more PRIs are needed -- see IQ.md.)
        ratio = meta["prt_s"] / meta["prt_long_s"]
        M = min((2, 3, 4), key=lambda m_: abs(m_ / (m_ + 1) - ratio))
        vm = meta["wavelength_m"] / (meta["prt_s"] / M) / 4.0
    d["uvm_vmax"] = vm
    return d


def _atten_db(el, rkm, wl_cm):
    corr = (1.2 - (wl_cm - 5.0) / 5.0 * 0.2) if wl_cm >= 5.0 else (1.5 - (wl_cm - 3.3) / 1.7 * 0.3)
    ie = min(max(int(el / 0.1 + 0.5), 0), 199)
    e = ie * 0.1
    ir = np.clip((rkm + 0.5).astype(int), 0, 499)
    return (0.4 + 3.45 * np.exp(-e / 1.8)) * (1.0 - np.exp(-ir / (27.8 + 154.0 * np.exp(-e / 2.2)))) * corr


def _stag_table(M, N):
    LL = (M + N - 1) // 2
    if LL > 5:
        LL = 2
    tab = np.zeros(2 * LL + 1, int)
    cc = pp = 0
    for ll in range(1, LL + 1):
        if ll % 2 == 0:
            cc -= N
            pp += 1
        else:
            cc += M
        if -LL <= cc <= LL:
            tab[cc + LL] = pp
            tab[-cc + LL] = -pp
    return LL, tab


def _moments_numpy(h, v, starts, lens, els, rkm, p):
    nf, nr, ng = len(FIELDS), len(starts), h.shape[1]
    out = np.full((nf, nr, ng), np.nan, np.float32)
    F = {k: i for i, k in enumerate(FIELDS)}
    wl, prt, prt_l = p["wavelength"], p["prt"], p["prt_long"]
    nh, nv, snrmin = p["noise_h"], p["noise_v"], p["snr_min"]
    stag = prt_l > prt > 0
    nyqS = wl / prt / 4.0
    rc = np.where(rkm < 0.001, 0.0, 20.0 * np.log10(np.maximum(rkm, 1e-9)))
    if stag:
        ratio = prt / prt_l
        M, N = min(((2, 3), (3, 4), (4, 5)), key=lambda mn: abs(mn[0] / mn[1] - ratio))
        LL, tab = _stag_table(M, N)
        nyqL = wl / prt_l / 4.0
        nyq_nom = wl / (prt / M) / 4.0
        wfac = 1.0 / (np.pi * np.sqrt(M * M / 2.0))
    with np.errstate(all="ignore"):
        for r in range(nr):
            s, n = int(starts[r]), int(lens[r])
            if stag:
                n &= ~1
            if n < (6 if stag else 3):
                continue
            x = h[s:s + n].astype(np.complex128)
            if not stag:
                lag0 = np.mean(np.abs(x) ** 2, axis=0)
                R1 = np.mean(x[1:] * np.conj(x[:-1]), axis=0)
                m1 = np.abs(R1)
            else:
                S, L = x[0::2], x[1::2]
                k = n // 2 - 1
                lag0s = np.mean(np.abs(S[:k]) ** 2, axis=0)
                lag0l = np.mean(np.abs(L[:k]) ** 2, axis=0)
                lag0 = np.minimum(lag0s, lag0l)
                m1 = np.abs(np.mean(S[1:k + 1] * np.conj(S[:k]), axis=0))
                s2l = np.mean(S[:k] * np.conj(L[:k]), axis=0)
                l2s = np.mean(L[:k] * np.conj(S[1:k + 1]), axis=0)
            good = (lag0 > 0) & np.isfinite(lag0)
            ns = lag0 - nh if nh > 0 else lag0
            ok = good & ((ns >= snrmin * nh) & (ns > 0) if nh > 0 else True)
            at = _atten_db(els[r], rkm, p["atten_wl"]) if p["atten_wl"] > 0 else 0.0
            out[F["DBM"], r] = np.where(good, 10 * np.log10(lag0) - p["gain_h"], np.nan)
            snr = 10 * np.log10(ns / nh) if nh > 0 else 10 * np.log10(ns)
            if nh > 0:
                out[F["SNR"], r] = np.where(ok, snr, np.nan)
            out[F["DBZ"], r] = np.where(ok, snr + p["dbz0_h"] + rc + p["dbz_corr"] + at, np.nan)
            if not stag:
                out[F["NCP"], r] = np.where(good, np.clip(m1 / lag0, 0, 1), np.nan)
                out[F["VEL"], r] = np.where(good, p["vel_sign"] * np.angle(R1) / np.pi * nyqS, np.nan)
                w = np.where((ns > m1) & (m1 > 0), np.sqrt(np.log(ns / m1) * 2.0) / np.pi, 0.0)
                out[F["WIDTH"], r] = np.where(ok, np.clip(np.clip(w, 0, 1) * nyqS, 0.01, nyqS), np.nan)
            else:
                ml2s = np.abs(l2s)
                out[F["NCP"], r] = np.where(good, np.clip(m1 / lag0s, 0, 1), np.nan)
                vs = -p["vel_sign"] * np.angle(s2l) / np.pi * nyqS
                vl = -p["vel_sign"] * np.angle(l2s) / np.pi * nyqL
                iv = ((vs - vl) / (nyqS - nyqL)) / 2.0
                fin = np.isfinite(iv)
                ll = np.clip(np.floor(np.where(fin, iv, 0) + 0.5), -LL, LL).astype(int)
                out[F["VEL"], r] = np.where(good & fin, vs + tab[ll + LL] * nyqS * 2.0, np.nan)
                if p.get("uvm_vmax", 0.0) > 0:
                    from .uvm import uvm
                    ln = np.sqrt(lag0s * lag0l)
                    ww = np.stack([np.abs(s2l) / ln, ml2s / ln], -1)
                    u, _, _ = uvm(np.stack([vs, vl], -1), [nyqS, nyqL], ww, p["uvm_vmax"], 2, 0.0, 1)
                    out[F["VEL"], r] = np.where(good & np.isfinite(u), u, np.nan)
                R0 = lag0s - (nh if nh > 0 else 0.0)
                w = np.where((R0 > ml2s) & (ml2s > 0), np.sqrt(np.log(R0 / ml2s)), 0.0)
                out[F["WIDTH"], r] = np.where(ok, np.clip(w * wfac * nyq_nom, 0.01, nyqS), np.nan)
            if v is not None:
                nn = int(lens[r])
                H = h[s:s + nn].astype(np.complex128)
                V = v[s:s + nn].astype(np.complex128)
                if p["swap_odd"]:
                    H2 = H.copy()
                    H[1::2], V[1::2] = V[1::2], H2[1::2]
                ph0 = np.mean(np.abs(H) ** 2, axis=0)
                pv0 = np.mean(np.abs(V) ** 2, axis=0)
                c = np.mean(V * np.conj(H), axis=0)
                hns = ph0 - (nh if nh > 0 else 0)
                vns = pv0 - (nv if nv > 0 else 0)
                okd = good & (hns > 0) & (vns > 0)
                out[F["ZDR"], r] = np.where(okd, 10 * np.log10(hns / vns) + p["zdr_cal"], np.nan)
                out[F["RHOHV"], r] = np.where(okd, np.minimum(np.abs(c) / np.sqrt(hns * vns), 1.0), np.nan)
                ph = p["phidp_sign"] * np.degrees(np.angle(c)) + p["phidp_off"]
                ph = (ph + 180.0) % 360.0 - 180.0
                out[F["PHIDP"], r] = np.where(good, ph, np.nan)
                out[F["DBMV"], r] = np.where(good & (pv0 > 0), 10 * np.log10(pv0) - p["gain_v"], np.nan)
                okv = good & ((vns > snrmin * nv) & (vns > 0) if nv > 0 else (pv0 > 0))
                snrv = 10 * np.log10(vns / nv) if nv > 0 else 10 * np.log10(pv0)
                if nv > 0:
                    out[F["SNRV"], r] = np.where(okv, snrv, np.nan)
                out[F["DBZV"], r] = np.where(okv, snrv + p["dbz0_v"] + rc + p["dbz_corr"] + at, np.nan)
    return out


def _run_moments(h, v, starts, lens, els, rkm, p, threads, want=None):
    """float32 [len(fields), nrays, ngates]: all FIELDS, or only `want` (a list of
    FIELDS names, in FIELDS order) when given."""
    gn = _native()
    if gn is not None and p.get("uvm_vmax", 0.0) > 0 and not getattr(gn, "has_uvm", lambda: False)():
        gn = None                                # this libgurt predates UVM: numpy does it
    sel = [FIELDS.index(f) for f in want] if want else None
    coded = isinstance(h, CodedIQ)
    if coded and (gn is None or not getattr(gn, "has_iq_codes", lambda: False)()):
        h, v, coded = np.asarray(h), (None if v is None else np.asarray(v)), False
    if gn is None:
        out = _moments_numpy(h, v, starts, lens, els, rkm, p)
        return out if sel is None else out[sel]
    nr = len(starts)
    if not gn.has_iq_fast():                     # older libgurt: per-thread outputs
        if coded:
            h, v = np.asarray(h), (None if v is None else np.asarray(v))
        out = _run_moments_old(gn, h, v, starts, lens, els, rkm, p, threads, nr)
        return out if sel is None else out[sel]
    mask = 0 if sel is None else sum(1 << i for i in sel)
    nf = len(gn.IQ_FIELDS) if sel is None else len(sel)
    # one shared output; each thread fills its own rows (no concatenate copy)
    if coded:
        hc = np.ascontiguousarray(h.codes)
        vc = None if v is None else np.ascontiguousarray(v.codes)
        lut = np.ascontiguousarray(h.lut, dtype=np.float32)
        out = np.empty((nf, nr, hc.shape[1]), np.float32)
        kern = lambda ab: gn.iq_moments_codes(hc, vc, lut, starts[ab[0]:ab[1]], lens[ab[0]:ab[1]],  # noqa: E731
                                              els[ab[0]:ab[1]], rkm, p, out, ab[0], mask)
    else:
        h = np.ascontiguousarray(h, dtype=np.complex64)
        v = None if v is None else np.ascontiguousarray(v, dtype=np.complex64)
        out = np.empty((nf, nr, h.shape[1]), np.float32)
        kern = None
    nt = max(1, min(threads, nr))
    cuts = np.linspace(0, nr, nt + 1).astype(int)
    parts = [(cuts[i], cuts[i + 1]) for i in range(nt) if cuts[i + 1] > cuts[i]]
    run = kern or (lambda ab: gn.iq_moments_into(h, v, starts[ab[0]:ab[1]], lens[ab[0]:ab[1]],
                                                  els[ab[0]:ab[1]], rkm, p, out, ab[0], mask))
    if len(parts) == 1:
        run(parts[0])
    else:
        list(_pool(len(parts)).map(run, parts))
    return out


def _run_moments_old(gn, h, v, starts, lens, els, rkm, p, threads, nr):
    if threads <= 1 or nr < 2 * threads:
        return gn.iq_moments(h, v, starts, lens, els, rkm, p)
    cuts = np.linspace(0, nr, threads + 1).astype(int)
    parts = [(cuts[i], cuts[i + 1]) for i in range(threads) if cuts[i + 1] > cuts[i]]
    with ThreadPoolExecutor(len(parts)) as ex:
        res = list(ex.map(lambda ab: gn.iq_moments(h, v, starts[ab[0]:ab[1]], lens[ab[0]:ab[1]],
                                                   els[ab[0]:ab[1]], rkm, p), parts))
    return np.concatenate(res, axis=1)


_POOL = {}


def _pool(n):
    """A reusable thread pool (starting threads per call costs ~10 ms)."""
    p = _POOL.get(n)
    if p is None:
        p = _POOL[n] = ThreadPoolExecutor(n)
    return p


def _form_rays(az, el, t, prt, trans, sweep, N, stag, exclude_transition, final, gap_s):
    """Split pulses [0, n) into rays. Returns (starts, lens, next_carry_index)."""
    gn = _native()
    if gn is not None and gn.has_iq_fast():
        return gn.form_rays(t, prt, trans, sweep, N, stag, exclude_transition, final, gap_s)
    return _form_rays_py(az, el, t, prt, trans, sweep, N, stag, exclude_transition, final, gap_s)


def _form_rays_py(az, el, t, prt, trans, sweep, N, stag, exclude_transition, final, gap_s):
    n = len(az)
    excl = trans if exclude_transition else np.zeros(n, bool)
    brk = np.zeros(n, bool)
    if n > 1:
        dt = np.diff(t)
        brk[1:] = (sweep[1:] != sweep[:-1]) | (dt > gap_s) | (dt < -gap_s) | (excl[1:] != excl[:-1])
    stop = np.flatnonzero(brk | excl)               # a ray may not run into these pulses
    if stag:
        nxt = np.empty(n)
        nxt[:-1] = prt[1:]
        nxt[-1] = np.nan
        isS = nxt < prt
        if n > 1:
            isS[-1] = not isS[-2]
    min_len = max(6 if stag else 3, N // 2)
    starts, lens = [], []
    i = 0
    while i < n:
        if excl[i]:
            i += 1
            continue
        k = np.searchsorted(stop, i, side="right")
        seg_end = int(stop[k]) if k < stop.size else n
        if stag and not isS[i]:
            i += 1
            continue
        if seg_end - i >= N:
            starts.append(i)
            lens.append(N)
            i += N
            continue
        if seg_end == n and not final:
            break                                    # finish this ray with the next block
        ln = seg_end - i
        if stag:
            ln &= ~1
        if ln >= min_len:
            starts.append(i)
            lens.append(ln)
        i = seg_end
    return np.array(starts, np.int32), np.array(lens, np.int32), i


def compute_moments(src, dwell=32, dwell_units="pulses", exclude_transition=True,
                    snr_min_db=-20.0, atten=True, block_pulses=8192, threads=None,
                    progress_cb=None, pulses_per_ray=None, ray_spacing_deg=None,
                    fields=None, phase_code=None, code_offset=None, code_sign=None):
    """Moments for every ray of an I/Q source (see iq_formats).
    fields: FIELDS names to compute (None = all); the others are skipped in
    the kernel, which is most of its time at short dwells.

    Returns (sweeps, info). sweeps: list of dicts with azimuth, elevation, time,
    fixed_angle, sweep_number, fields {FIELDS name: float32 [nrays, ngates]}.
    info: the numbers used (pulses per ray, nyquist, noise, notes).

    dwell / dwell_units: pulse-pair dwell length, units "pulses", "ms" or
    "deg" (default 32 pulses); dwell <= 0 means the file's own dwell
    (else 0.5 deg of motion, else 32 pulses).
    pulses_per_ray / ray_spacing_deg are the older spellings of
    dwell=N, "pulses" and dwell=D, "deg"."""
    ask = None if fields is None else set(fields)
    want = None if ask is None else [f for f in FIELDS if f in ask]
    cspec, coff, csign = phase_code_setting()
    if phase_code is not None:
        cspec = phase_code or None
        coff = "auto" if code_offset is None else str(code_offset)
        csign = "auto" if code_sign is None else str(code_sign)
    ccfg = None
    if cspec:
        from . import phasecode as _pcm
        ccfg = _pcm.parse_spec(cspec)
        want_extra = [f for f in CODED_FIELDS if ask is None or f in ask]
    else:
        want_extra = []
    if want is not None and not want and not want_extra:
        raise ValueError("no known fields requested")
    if want is not None and not want:
        want = ["DBZ"]                       # the decoder needs the base fields to exist
    if pulses_per_ray:
        dwell, dwell_units = pulses_per_ray, "pulses"
    elif ray_spacing_deg and not dwell:
        dwell, dwell_units = ray_spacing_deg, "deg"
    dwell = float(dwell or 0)
    dwell_units = (dwell_units or "pulses").lower()
    if dwell_units not in ("pulses", "ms", "deg"):
        raise ValueError(f"dwell_units must be pulses, ms or deg, not {dwell_units!r}")
    meta = src.meta
    notes = []
    threads = threads or min(8, os.cpu_count() or 1)
    ng = meta["ngates"]
    rkm = (meta["start_range_m"] + np.arange(ng) * meta["gate_spacing_m"]) / 1000.0
    stag = bool(meta.get("staggered") and meta.get("prt_long_s"))
    rhi = bool(meta.get("is_rhi"))
    dual = bool(meta.get("dual_pol"))
    prt_mean = (meta["prt_s"] + meta["prt_long_s"]) / 2.0 if stag else meta["prt_s"]
    prt_max = meta["prt_long_s"] if stag else meta["prt_s"]
    gap_s = max(5.0 * prt_max, 0.02)
    if meta.get("wavelength_guessed"):
        notes.append("Wavelength missing from the file; assumed 5.33 cm (velocities may be scaled wrong).")

    N = None
    source = None
    params = None
    carry = None
    total = max(1, meta.get("npulses", 0))
    done = 0
    acc = {"az": [], "el": [], "time": [], "sweep": [], "fixed": [], "fields": []}
    noise_h = noise_v = None
    for blk in src.blocks(block_pulses):
        if params is None:
            # first block: noise, dwell length, moment constants
            noise_h = 10.0 ** (meta["noise_dbm_h"] / 10.0) if meta.get("noise_dbm_h") is not None else None
            noise_v = 10.0 ** (meta["noise_dbm_v"] / 10.0) if meta.get("noise_dbm_v") is not None else None
            if noise_h is None:
                cached = getattr(src, "noise_estimate", None)   # PulseStore keeps it
                if cached is not None:
                    noise_h, noise_v = cached
                else:
                    noise_h = _estimate_noise(blk.h[:8192])
                    noise_v = _estimate_noise(blk.v[:8192]) if dual else None
                    if isinstance(src, PulseStore):
                        src.noise_estimate = (noise_h, noise_v)
                if noise_h:
                    meta["noise_dbm_h_est"] = 10 * np.log10(noise_h)
                    notes.append("No receiver calibration in the file: noise estimated from the data, "
                                 "DBZ/DBM are uncalibrated (relative) values.")
            elif not meta.get("calibrated"):
                notes.append("No reflectivity calibration constant in the file: DBZ is relative.")
            keep = ~blk.transition if blk.transition.any() and not blk.transition.all() else slice(None)
            ang = (blk.el if rhi else blk.az)[keep]
            rate = _antenna_rate(np.asarray(ang, float), np.asarray(blk.time, float)[keep], rhi)
            meta["antenna_rate_dps"] = rate
            file_dwell = int(meta.get("integration_cycle_pulses") or 0)
            if dwell > 0 and dwell_units == "pulses":
                N, source = int(round(dwell)), "set"
            elif dwell > 0 and dwell_units == "ms":
                N, source = int(round(dwell * 1e-3 / prt_mean)), "set"
            elif dwell <= 0 and file_dwell >= 3:
                N, source = file_dwell, "file"
            elif rate > 0.1:
                deg = dwell if dwell > 0 else 0.5
                N, source = int(round(deg / rate / prt_mean)), "angle"
            else:
                N, source = 32, "default"
                if dwell_units == "deg" or dwell <= 0:
                    notes.append("Antenna not scanning; 32 pulses per ray.")
            N = int(min(max(N, 6 if stag else 3), 4096))
            if stag and N % 2:
                N += 1
            if ccfg is not None:
                if stag or dual:
                    raise ValueError("phase-coded processing is for single-PRT, single-channel data")
                if N != ccfg["M"]:
                    notes.append(f"Phase coding: dwell set to the code length, {ccfg['M']} pulses.")
                N = ccfg["M"]
                _pcm_off, _pcm_sign = 0, 1.0
                if coff == "auto" or csign == "auto":
                    signs = (1.0, -1.0) if csign == "auto" else (float(csign),)
                    if coff != "auto":
                        sc = [(_pcm.coherence_score(blk.h, ccfg, int(coff), sg), sg) for sg in signs]
                        _pcm_off, _pcm_sign = int(coff), max(sc)[1]
                    else:
                        _pcm_off, _pcm_sign, best, second = _pcm.find_alignment(blk.h, ccfg, signs)
                        notes.append(f"Phase code alignment search: offset {_pcm_off}, sign {_pcm_sign:+.0f}, "
                                     f"coherence {best:.2f} (next best {second:.2f}).")
                        if best < 1.3 * second or best < 0.3:
                            notes.append("Warning: the code alignment is not clear-cut -- the data may not be "
                                         "phase coded with this code; check --phase-code/--code-offset/--code-sign.")
                else:
                    _pcm_off, _pcm_sign = int(coff), float(csign)
                ra_km = 299792.458 * meta["prt_s"] / 2.0          # c in km/s: the range of one PRT
            params = _params(meta, noise_h, noise_v, snr_min_db, atten)
        base = done - (0 if carry is None else len(carry.h))
        if carry is not None:
            cat = lambda a, b: None if a is None else np.concatenate([a, b])   # noqa: E731
            h = np.concatenate([carry.h, blk.h])
            v = cat(carry.v, blk.v) if dual else None
            az, el, t = np.concatenate([carry.az, blk.az]), np.concatenate([carry.el, blk.el]), np.concatenate([carry.time, blk.time])
            prt = np.concatenate([carry.prt, blk.prt])
            tr = np.concatenate([carry.transition, blk.transition])
            sw = np.concatenate([carry.sweep, blk.sweep])
            fx = np.concatenate([carry.fixed_angle, blk.fixed_angle])
        else:
            h, v, az, el, t, prt, tr, sw, fx = (blk.h, blk.v if dual else None, blk.az, blk.el,
                                               blk.time, blk.prt, blk.transition, blk.sweep,
                                               blk.fixed_angle)
        done += len(blk)
        final = done >= total
        starts, lens, nxt = _form_rays(az, el, t, prt, tr, sw, N, stag, exclude_transition,
                                       final, gap_s)
        if starts.size:
            rel = _ray_mean(el, starts, lens).astype(np.float32)
            out = _run_moments(h, v, starts, lens, rel, rkm, params, threads, want)
            if ccfg is not None:
                dec = _pcm.decode_rays(h, starts, lens, base, ccfg, _pcm_off, _pcm_sign,
                                       meta["wavelength_m"] / meta["prt_s"] / 4.0,
                                       params["noise_h"], params["vel_sign"])
                acc.setdefault("extra", []).append(_coded_apply(out, want or list(FIELDS), dec, rkm, rel, params, ra_km))
            acc["fields"].append(out)
            acc["el"].append(rel)
            ra = np.radians(az)
            acc["az"].append(np.degrees(np.arctan2(_ray_mean(np.sin(ra), starts, lens),
                                                   _ray_mean(np.cos(ra), starts, lens))) % 360.0)
            acc["time"].append(t[starts + lens // 2])
            acc["sweep"].append(sw[starts])
            # fixed angle is constant within a sweep: the ray's middle pulse is enough
            acc["fixed"].append(np.asarray(fx, float)[starts + lens // 2])
        from types import SimpleNamespace as _NS
        carry = _NS(h=h[nxt:], v=None if v is None else v[nxt:], az=az[nxt:], el=el[nxt:],
                    time=t[nxt:], prt=prt[nxt:], transition=tr[nxt:], sweep=sw[nxt:],
                    fixed_angle=fx[nxt:]) if nxt < len(az) else None
        if progress_cb:
            progress_cb(f"Computing moments… {100.0 * done / total:.0f}%")
    if not acc["fields"]:
        raise ValueError("No complete rays could be formed from the pulses in this file.")

    fields = acc["fields"][0] if len(acc["fields"]) == 1 else np.concatenate(acc["fields"], axis=1)
    az = np.concatenate(acc["az"])
    el = np.concatenate(acc["el"])
    tm = np.concatenate(acc["time"])
    swn = np.concatenate(acc["sweep"])
    fixed = np.concatenate(acc["fixed"])

    have = want or FIELDS
    keep_fields = [f for f in have if (dual or f not in DUAL_FIELDS) and (ask is None or f in ask or ccfg)]
    if ccfg is not None and ask is not None:
        keep_fields = [f for f in keep_fields if f in ask]
    extras = {}
    if ccfg is not None and acc.get("extra"):
        for k in want_extra:
            extras[k] = np.concatenate([d[k] for d in acc["extra"]], axis=0)
    if noise_h is None:
        keep_fields = [f for f in keep_fields if f not in ("SNR", "SNRV")]
    sweeps = []
    cuts = np.flatnonzero(np.diff(swn) != 0) + 1
    for a, b in zip(np.r_[0, cuts], np.r_[cuts, swn.size]):
        if b - a < 2:
            continue
        fa = fixed[a:b]
        if np.isfinite(fa).any():
            fixed_angle = float(np.nanmedian(fa))
        else:
            fixed_angle = float(np.median(az[a:b] if rhi else el[a:b]))
        sweeps.append(dict(
            azimuth=az[a:b].astype(np.float32), elevation=el[a:b].astype(np.float32),
            time=tm[a:b], sweep_number=int(swn[a]), fixed_angle=fixed_angle,
            fields={**{f: fields[have.index(f), a:b] for f in keep_fields},
                    **{k: v_[a:b] for k, v_ in extras.items()}}))
    nyq = meta["wavelength_m"] / meta["prt_s"] / 4.0
    if stag:
        M = min(((2, 3), (3, 4), (4, 5)), key=lambda mn: abs(mn[0] / mn[1] - meta["prt_s"] / meta["prt_long_s"]))[0]
        nyq_ext = nyq * M
    else:
        nyq_ext = nyq
    info = dict(pulses_per_ray=N, dwell_ms=(N * prt_mean * 1e3) if N else None, dwell_source=source if N else None, nyquist=nyq_ext, nyquist_short=nyq, staggered=stag,
                ranges_m=(rkm * 1000.0).astype(np.float32), noise_h=noise_h, noise_v=noise_v,
                notes=notes, native=_native() is not None, fields=keep_fields + list(extras))
    if ccfg is not None:
        info["phase_code"] = dict(spec=cspec, offset=_pcm_off, sign=_pcm_sign, second_trip_offset_m=ra_km * 1000.0)
    return sweeps, info
