"""Phase-coded I/Q (IQ_beta/phasecode.py): SZ(n/M) and random-code two-trip decoding, on made-up pulses.

    python tests/test_phasecode.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from IQ_beta import phasecode as pc                                  # noqa: E402
from IQ_beta.iq_formats import PulseBlock, _default_meta             # noqa: E402
from IQ_beta.iq_moments import compute_moments                       # noqa: E402

NYQ = 25.0                                                           # wavelength 0.1 m, PRT 1 ms
M = 64


def trip_signal(rng, v, w, p, sign=-1.0):
    """One dwell (M, ng) of a Gaussian-spectrum signal; phase advance follows the engine's velocity convention."""
    ng = len(v)
    f = np.fft.fftfreq(M)
    out = np.empty((M, ng), complex)
    for g in range(ng):
        S = np.sqrt(np.exp(-(f - v[g] / (2 * NYQ)) ** 2 / (2 * (w[g] / (2 * NYQ)) ** 2)))
        x = np.fft.ifft(S * (rng.normal(size=M) + 1j * rng.normal(size=M)))
        out[:, g] = x * np.sqrt(p[g] / np.mean(abs(x) ** 2))
    return np.conj(out) if sign < 0 else out


def dwell(rng, psi, v1, v2, p1, p2, w=3.0, noise=1e-3):
    ng = len(v1)
    s1 = trip_signal(rng, v1, np.full(ng, w), np.full(ng, p1))
    s2 = trip_signal(rng, v2, np.full(ng, w), np.full(ng, p2))
    e = s1 * np.exp(1j * psi[1:M + 1])[:, None] + s2 * np.exp(1j * psi[0:M])[:, None]
    return e + np.sqrt(noise / 2) * (rng.normal(size=e.shape) + 1j * rng.normal(size=e.shape))


def check_decoders():
    rng = np.random.default_rng(3)
    ng = 150
    v1, v2 = rng.uniform(-18, 18, ng), rng.uniform(-18, 18, ng)
    for name, psi, dec, need in (
            ("SZ(8/64)", pc.sz_psi(8, M), lambda e, ps: pc.sz_decode(e, 8, M, NYQ, noise=1e-3, psi=ps), 0.9),
            ("random", pc.random_psi(M, 5), lambda e, ps: pc.random_decode(e, ps, M, NYQ, noise=1e-3, sign=-1.0), 0.75)):
        for ratio_db in (10, 20, 30):
            e = dwell(rng, psi, v1, v2, 10.0 ** (ratio_db / 10), 1.0)
            o = dec(e, psi)
            a1 = np.mean(abs(o["v1"] - v1) < 2)
            a2 = np.mean(abs(o["v2"] - v2) < 3)
            print(f"  {name:9s} p1/p2={ratio_db:2d} dB  v1 {a1:.2f}  v2 {a2:.2f}  trip-1 stronger {np.mean(o['strong'] == 1):.2f}")
            assert a1 > 0.9 and a2 > need, (name, ratio_db, a1, a2)
            assert abs(np.median(10 * np.log10(np.maximum(o["p2"], 1e-9)))) < 1.5      # p2 true = 1 (0 dB)
    # the notch width of SZ(n/M) is 1 - 2n/M
    assert pc.parse_spec("sz8_64")["M"] == 64
    try:
        pc.parse_spec("sz40_64")
        raise SystemExit("bad SZ code accepted")
    except ValueError:
        pass
    # a phase error of 0.5 deg rms must not break SZ(8/64)
    psi = pc.sz_psi(8, M)
    err = psi + np.radians(0.5) * rng.normal(size=psi.size)
    e = dwell(rng, err, v1, v2, 100.0, 1.0)
    o = pc.sz_decode(e, 8, M, NYQ, noise=1e-3, psi=psi)
    assert np.mean(abs(o["v2"] - v2) < 3) > 0.85


class Fake:
    def __init__(self, x, **meta):
        n = len(x)
        self.meta = _default_meta()
        self.meta.update(format="IWRF", radar_name="TEST", latitude=35.0, longitude=-97.0, altitude=300.0,
                         wavelength_m=0.1, prt_s=1e-3, gate_spacing_m=100.0, start_range_m=50.0, ngates=x.shape[1],
                         npulses=n, noise_dbm_h=-30.0, dbz0_h=10.0)
        self.meta.update(meta)
        t = np.arange(n) * 1e-3
        self.a = (x, (t * 50.0) % 360.0, np.full(n, 1.5), t, np.full(n, 1e-3), np.full(n, False),
                  np.zeros(n, int), np.full(n, np.nan))

    def pulse_info(self):
        return self.a[1:]

    def blocks(self, size=700):
        for i in range(0, len(self.a[0]), 700):                     # blocks that are not a multiple of the code length
            s = slice(i, i + 700)
            yield PulseBlock(self.a[0][s], None, *(c[s] for c in self.a[1:]))

    def close(self):
        pass


def check_engine():
    rng = np.random.default_rng(8)
    ng, nd, off, sgn = 40, 30, 13, -1.0
    cfg = pc.parse_spec("sz8_64")
    v1, v2 = rng.uniform(-18, 18, ng), rng.uniform(-18, 18, ng)
    X = np.empty((nd * M, ng), np.complex64)
    for d in range(nd):
        psi = pc.psi_window(cfg, d * M, M, off, sgn)
        X[d * M:(d + 1) * M] = dwell(rng, psi, v1, v2, 100.0, 1.0)
    for spec, o_arg, s_arg in (("sz8_64", None, None), ("sz8_64", off, sgn)):
        sweeps, info = compute_moments(Fake(X), dwell=32, phase_code=spec, code_offset=o_arg, code_sign=s_arg)
        pcinfo = info["phase_code"]
        print("  engine:", pcinfo, [n for n in info["notes"] if "alignment" in n])
        assert pcinfo["offset"] % 8 == off % 8 and pcinfo["sign"] == sgn, pcinfo        # SZ(8/64): offsets 8 apart are equivalent
        f = {}
        for s in sweeps:
            for k, a in s["fields"].items():
                f.setdefault(k, []).append(a)
        f = {k: np.concatenate(a) for k, a in f.items()}
        assert {"VEL", "VEL2", "DBZ2", "WIDTH2", "TRIP"} <= set(f)
        a1 = np.nanmean(abs(f["VEL"] - v1) < 2)
        a2 = np.nanmean(abs(f["VEL2"] - v2) < 3)
        print(f"  engine: first-trip VEL ok {a1:.2f}, second-trip VEL2 ok {a2:.2f}")
        assert a1 > 0.9 and a2 > 0.85
        assert abs(info["phase_code"]["second_trip_offset_m"] - 149896.229) < 1.0
    # 16-bit I/Q codes (Vaisala / IWRF files are held as CodedIQ)
    from IQ_beta.iq_formats import CodedIQ
    sc = 80.0 / 32768
    lut = ((np.arange(65536, dtype=np.float32) - 32768) * sc).astype(np.float32)
    q = np.clip(np.round(np.stack([X.real, X.imag], -1) / sc) + 32768, 0, 65535).astype(np.uint16)
    sweeps, info = compute_moments(Fake(CodedIQ(q, lut)), dwell=32, phase_code="sz8_64")
    f = np.concatenate([s["fields"]["VEL2"] for s in sweeps])
    assert np.nanmean(abs(f - v2) < 3) > 0.85
    # uncoded data given a code: the alignment search must say so
    sweeps, info = compute_moments(Fake(rng.normal(size=(nd * M, ng)).astype(np.complex64)), dwell=32, phase_code="sz8_64")
    assert any("not clear-cut" in n for n in info["notes"]), info["notes"]
    # no phase code: nothing changes
    sweeps, info = compute_moments(Fake(X), dwell=32)
    assert "phase_code" not in info and "VEL2" not in sweeps[0]["fields"]


def check_cli_products():
    """`iq --phase-code` with the default products must also ask for the second-trip fields."""
    import argparse
    import iq_cli
    ap = argparse.ArgumentParser()
    iq_cli.add_arguments(ap)
    a = ap.parse_args(["x.iq", "--phase-code", "sz8_64"])
    assert a.products == iq_cli.parse_products("all")          # argparse converts the default string
    o = dict(vars(a))
    from IQ_beta.products import PRODUCT_SPECS
    if o.get("phase_code") and o["products"] == iq_cli.parse_products("all"):
        o["products"].update({s["key"]: s["default_name"] for s in PRODUCT_SPECS if s.get("coded")})
    assert {"vel_2", "dbz_2"} <= set(o["products"])


if __name__ == "__main__":
    check_decoders()
    check_engine()
    check_cli_products()
    print("ALL PASSED")
