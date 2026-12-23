"""RadarKit, SMG1 and frxxIQ readers (IQ_beta/iq_files.py, libgurt/src/iqfiles.c)
on small files made here, whole, cut off and damaged.

    python tests/test_iq_files.py
"""
import os
import struct
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from IQ_beta.iq_engine import load_iq_volume, IQLoadError          # noqa: E402
from IQ_beta.iq_folder import _kind                                # noqa: E402
from IQ_beta.iq_formats import IQFormatError, detect_iq_format, open_iq_source   # noqa: E402

N, NG, PRT, WL = 640, 40, 1e-3, 0.0308
rng = np.random.default_rng(3)
az = (350 + np.arange(N) * 0.03) % 360.0
failed = 0


def check(name, ok, note=""):
    global failed
    failed += not ok
    print(("PASS " if ok else "FAIL ") + name, note)


def echo(vel, sign):
    """Samples [N, NG] of a target moving at `vel` m/s, plus weak noise."""
    ph = sign * 4 * np.pi * vel * PRT / WL * np.arange(N)
    x = 300.0 * np.exp(1j * ph)[:, None] * np.ones(NG)
    return x + rng.normal(size=(N, NG)) + 1j * rng.normal(size=(N, NG))


def iq2(x):
    return np.stack([x.real, x.imag], -1)


def radarkit(build, dtype):
    h, v = iq2(echo(3.0, 1)), iq2(echo(3.0, 1) * 0.5)
    cfg = np.zeros(8, "<f4")
    cfg[0] = PRT
    tail = cfg.tobytes() + cfg.tobytes() + struct.pack("<If", NG * 10, 15.0)
    tail += (struct.pack("<I", 0) if build >= 6 else b"") + bytes(4 + 32)
    tail += struct.pack("<6f", 2.0, 2.0, -40.0, -41.0, 0.5, 10.0)
    desc = bytearray(1072)
    struct.pack_into("<H", desc, 8, 10)
    struct.pack_into("<I", desc, 120, 1000000)
    struct.pack_into("<2d3f", desc, 140, 35.0, -97.0, 0.0, 300.0, WL)
    desc[168:175] = b"TestRad"
    hd = bytearray(4096)
    hd[:11] = b"RadarKit/IQ"
    struct.pack_into("<IB", hd, 128, build, dtype)
    d = 256 if build >= 6 else 132
    hd[d:d + 1072] = desc
    c = d + 1072
    if build >= 6:
        c2 = c + (24 if build >= 8 else 8)
        hd[c2:c2 + 12 + len(tail)] = struct.pack("<2fI", 1.0, 0.0, 32) + tail
    else:
        hd[c + 8:c + 20] = struct.pack("<2fI", 1.0, 0.0, 32)
        hd[c + 533:c + 533 + len(tail)] = tail
        if build == 5:
            hd[c + 1441] = dtype
    out = bytes(hd)
    if build >= 6:                                       # one waveform, one filter, 5 samples
        w = bytearray(512)
        struct.pack_into("<BI", w, 0, 1, 5)
        w[153] = 1
        out += bytes(w) + bytes(64 + 60)
    for i in range(N):
        t = 1.5e9 + i * PRT
        g = (NG, 0) if dtype == 1 else (NG * 10, NG)
        p = struct.pack("<3Q6I2Qd", 7 + i, i, i * 1000, 0, 4000, *g, 32, 10, int(t), int(round(t % 1 * 1e6)), 0.0)
        p += bytes(12) + (bytes(4) if build >= 7 else bytes(2)) + struct.pack("<5f", 15.0, 1.0, az[i], 0, 0)
        out += p + (bytes(84) if build >= 7 else b"")
        out += np.stack([h[i], v[i]]).astype("<i2" if dtype == 1 else "<f4").tobytes()
    return out, np.stack([h, v]).astype("<i2" if dtype == 1 else "<f4")


def smg1():
    rec = lambda t, s, b: b"SMG1" + struct.pack(">IHH", len(b), t, s) + b          # noqa: E731
    site = bytearray(130)
    for o, x in ((20, 35.4), (24, 97.6), (44, 250), (52, 92897), (56, 1.5453), (60, .0096), (64, .0096),
                 (68, .93), (72, 1.135), (80, 5620), (84, 1.5136), (92, 1.1e-6)):
        struct.pack_into(">f", site, o, x)
    out, code = [rec(0x15, 0x65, bytes(site))], rng.integers(0, 65536, (N + 50, NG, 2))
    for i in range(N + 50):                              # the first 50 with the transmitter off
        on, a = i >= 50, (350 + (i - 50) * 0.03 - 12.0) % 360.0
        if on and (i - 50) % 32 == 0:
            r = bytearray(59)
            struct.pack_into(">3f", r, 0, az[i - 50] + 16 * 0.03, 0.5, 30.0)
            struct.pack_into(">H", r, 21, NG)
            struct.pack_into(">f", r, 47, 1000.0)
            struct.pack_into(">f", r, 55, 1e-11)
            out.append(rec(0x04, 0x66, bytes(r)))
        h = struct.pack(">5I", 0x02000000, 0, (i * 72000 + 2 ** 32 - 99) % 2 ** 32, 72000, 72000)
        h += struct.pack(">d2H2f4H", 1.5e9 + i * 1e-3, int(a / 360 * 65536), 77, 0.3 if on else 2e-5, 0,
                         i, 0, NG, NG)
        out.append(rec(0x02, 0x66 if on else 0x68, h + code[i].astype(">u2").tobytes()))
    return b"".join(out), code[50:]


def smg1_value(w):
    e, m = w >> 12, ((w & 0xFFF) ^ 0x800) - 0x800
    return np.where(e == 0, m, np.where(m >= 0, m + 2048, m - 2048) * 2.0 ** np.maximum(e - 1, 0))


def frxx(path):
    import netCDF4
    x = np.stack([iq2(echo(3.0, 1)), iq2(echo(3.0, 1) * 0.5)]).astype("f4")       # pol, time, range, iq
    nc = netCDF4.Dataset(path, "w")
    nc.frxx_data_type, nc.phase_direction, nc.instrument_name = "IQ", "reversed", "TestRad"
    for k, n in (("pol", 2), ("range", NG), ("time", N), ("iqdim", 2), ("sweep", 1)):
        nc.createDimension(k, n)

    def var(k, dims, a):
        nc.createVariable(k, np.asarray(a).dtype, dims)[...] = a
    var("iq", ("pol", "range", "time", "iqdim"), x.transpose(0, 2, 1, 3))
    var("time", ("time",), np.arange(N) * PRT)
    nc["time"].units = "seconds since 2017-07-14T02:40:00Z"
    var("range", ("range",), (75 + 150 * np.arange(NG)).astype("f4"))
    for k, a in (("azimuth", az), ("elevation", np.full(N, 1.0)), ("prt", np.full(N, PRT)),
                 ("wavelength", np.full(N, WL)), ("pulse_width", np.full(N, 1e-6))):
        var(k, ("time",), np.asarray(a, "f4"))
    for k, a in (("noise", [3.0103, 3.0103]), ("Zcal", [-40.0, -41.0])):
        var(k, ("pol",), np.array(a))
    for k, a in (("Dcal", 0.5), ("Pcal", 10.0), ("latitude", 35.0), ("longitude", -97.0), ("altitude", 300.0)):
        var(k, (), np.float64(a))
    var("sweep_start_ray_index", ("sweep",), np.array([0], "i4"))
    var("sweep_end_ray_index", ("sweep",), np.array([N - 1], "i4"))
    nc.close()
    return x


def pulses(path):
    s = open_iq_source(path)
    b = list(s.blocks(100))
    h = np.concatenate([q.h for q in b])
    v = None if b[0].v is None else np.concatenate([q.v for q in b])
    a = np.concatenate([q.az for q in b])
    t = np.concatenate([q.time for q in b])
    m = dict(s.meta)
    s.close()
    return m, h, v, a, t


PRODUCTS = {"dbz_h": "DBZ", "vel": "VEL", "zdr": "ZDR", "phidp": "PHIDP"}


def check_moments(path, name, spacing_km):
    vol, _ = load_iq_volume(path, PRODUCTS)
    f = vol.sweeps[0].fields
    get = lambda k: np.ma.filled(np.ma.asarray(f[k]["data"] if isinstance(f[k], dict) else f[k]), np.nan)   # noqa: E731
    check(name + " velocity", abs(np.nanmedian(get("VEL")) - 3.0) < 0.05, np.nanmedian(get("VEL")))
    check(name + " ZDR", abs(np.nanmedian(get("ZDR")) - 6.52) < 0.1, np.nanmedian(get("ZDR")))
    check(name + " PHIDP", abs(np.nanmedian(get("PHIDP")) - 10.0) < 0.5, np.nanmedian(get("PHIDP")))
    g = 20                                               # 20 log10(300) + zcal + 8 + range
    want = 49.54 - 32 + 20 * np.log10((g + 0.5) * spacing_km)
    check(name + " reflectivity", abs(np.nanmedian(get("DBZ")[:, g]) - want) < 0.3,
          (np.nanmedian(get("DBZ")[:, g]), want))


def load_damaged(path, data):
    """True when the reader either copes or refuses with its own error."""
    with open(path, "wb") as f:
        f.write(data)
    try:
        load_iq_volume(path, {"vel": "VEL"})
    except IQLoadError:
        pass
    except (ValueError, IndexError) as e:                # "no complete rays"
        return "rays" in str(e)
    return True


with tempfile.TemporaryDirectory() as tmp:
    p = lambda n: os.path.join(tmp, n)                   # noqa: E731
    files = {}
    for build, dtype in ((3, 1), (5, 2), (6, 2), (6, 1), (7, 2), (7, 1), (8, 2), (8, 1)):
        name = f"b{build}." + ("rkr" if dtype == 1 else "rkc")
        data, x = radarkit(build, dtype)
        files[name] = data
        with open(p(name), "wb") as f:
            f.write(data + b"\1" * 77)                   # a pulse still being written
        m, h, v, a, t = pulses(p(name))
        check(name, detect_iq_format(p(name)) == "RadarKit" and len(h) == N
              and np.array_equal(iq2(h), x[0]) and np.array_equal(iq2(v), x[1])
              and np.allclose(a, az, atol=1e-4) and np.allclose(np.diff(t), PRT, atol=1e-6)
              and abs(m["prt_s"] - PRT) < 1e-9 and m["radar_name"] == "TestRad"
              and m["gate_spacing_m"] == (150.0 if dtype == 2 else 15.0))
        if build in (5, 7):
            check_moments(p(name), name, 0.15 if dtype == 2 else 0.015)

    data, code = smg1()
    files["20130531_210045.iq"] = data
    with open(p("20130531_210045.iq"), "wb") as f:
        f.write(data)
    m, h, v, a, t = pulses(p("20130531_210045.iq"))
    z = smg1_value(code)
    check("SMG1 samples", m["format"] == "SMG1" and v is None and np.array_equal(iq2(h), z.astype("f4")))
    d = (a - az - 30.0 * 0.42 + 180) % 360 - 180         # 0.42 s azimuth lag at 30 deg/s
    check("SMG1 azimuth", np.abs(d).max() < 0.05, np.abs(d).max())
    check("SMG1 time", np.allclose(np.diff(t), 1e-3, atol=1e-6) and abs(t[0] - 1.5e9 - 0.05) < 2e-3)
    check("SMG1 calibration", m["calibrated"] and abs(m["dbz0_h"] - (64.53 - 110.0)) < 0.1, m["dbz0_h"])

    name = "frxxIQ.20170714_024000.000_TestRad.nc"
    x = frxx(p(name))
    m, h, v, a, t = pulses(p(name))
    check("frxxIQ samples", m["format"] == "frxxIQ" and np.array_equal(iq2(h), x[0])
          and np.array_equal(iq2(v), x[1]) and np.allclose(t - 1.5e9, np.arange(N) * PRT, atol=1e-5))
    check_moments(p(name), "frxxIQ", 0.15)

    bad = 0
    for name, data in files.items():
        head = 5000 if name.startswith("b") else 400
        for k in range(25):
            b = bytearray(data[:int(rng.integers(1, len(data)))] if k % 2 else data)
            for j in rng.integers(0, min(head, len(b)), 1 + k):
                b[j] = int(rng.integers(0, 256))
            if not load_damaged(p("x_" + name), bytes(b)):
                bad += 1
    check("damaged files are refused or read in part", bad == 0, bad)
    with open(p("b9.rkc"), "wb") as f:
        f.write(files["b7.rkc"][:128] + struct.pack("<I", 9) + files["b7.rkc"][132:])
    try:
        open_iq_source(p("b9.rkc"))
        check("unknown RadarKit build", False)
    except IQFormatError as e:
        check("unknown RadarKit build", "build 9" in str(e), e)

k = lambda n, f: _kind(n, f)                             # noqa: E731
check("folder series", k("RAXPOL-20230616-020149.295.rkc", "RadarKit") == k("RAXPOL-20230616-020152.1.rkc", "RadarKit")
      and k("20130531_210019.iq", "SMG1") == k("20130531_210045.iq", "SMG1")
      and k("20130531_210019.iq", "SMG1") != k("20130531_210018_STCCal.iq", "SMG1")
      and k("20130531_210019.iq", "SMG1") != k("PSF_20130531_230618.iq", "SMG1")
      and k("PSF_20130520_200002_BadAzimuths.iq", "SMG1") == k("PSF_20130520_195501.iq", "SMG1"))
print("ALL PASSED" if not failed else f"{failed} FAILED")
sys.exit(bool(failed))
