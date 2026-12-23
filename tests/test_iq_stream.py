"""Continuous I/Q (IQ_beta/iq_stream.py) and the `gurt_cli iq` command, on made-up pulses.

    python tests/test_iq_stream.py
"""
import argparse
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import iq_cli                                                       # noqa: E402
from IQ_beta import iq_stream                                       # noqa: E402
from IQ_beta.iq_formats import PulseBlock, _default_meta            # noqa: E402
from IQ_beta.iq_moments import compute_moments                      # noqa: E402

PRT, RATE, NG = 1e-3, 50.0, 40
PRODUCTS = {"dbz_h": "DBZHC", "vel": "VEL", "width": "WIDTH"}
FILES = {}


class Fake:
    """An I/Q source made from arrays."""

    def __init__(self, t, az, x, sweep=0, trans=False, **meta):
        n = len(t)
        self.meta = _default_meta()
        self.meta.update(format="IWRF", radar_name="TEST", latitude=35.0, longitude=-97.0, altitude=300.0,
                         wavelength_m=0.1, prt_s=PRT, gate_spacing_m=100.0, start_range_m=50.0, ngates=x.shape[1],
                         npulses=n, noise_dbm_h=-30.0, dbz0_h=10.0)
        self.meta.update(meta)
        self.a = (x, np.asarray(az, float) % 360.0, np.full(n, 1.5), np.asarray(t, float),
                  np.full(n, self.meta["prt_s"]), np.full(n, trans), np.full(n, sweep), np.full(n, np.nan))

    def pulse_info(self):
        return self.a[1:]

    def blocks(self, size=700):
        for i in range(0, len(self.a[0]), 700):                     # small blocks: borders everywhere
            s = slice(i, i + 700)
            yield PulseBlock(self.a[0][s], None, *(c[s] for c in self.a[1:]))

    def close(self):
        pass


def pulses(n, ng=NG, seed=1):
    r = np.random.default_rng(seed)
    ph = np.exp(1j * (0.4 * np.arange(n)[:, None] + r.uniform(0, 6, ng)))
    return (ph + 0.3 * (r.normal(size=(n, ng)) + 1j * r.normal(size=(n, ng)))).astype(np.complex64)


def run(files, **kw):
    FILES.clear()
    FILES.update({str(i): f for i, f in enumerate(files)})
    log = []
    st = iq_stream.PulseStream(PRODUCTS, log=log.append, **kw)
    vols = list(st.run(st.sort(list(FILES))))
    return vols, st, log


def _open(path, fmt="auto", **kw):
    f = FILES[path]
    if isinstance(f, Exception):
        raise f
    return f


iq_stream.open_iq_source = _open
iq_stream.prefetch_file = lambda p, *a: None
iq_stream.detect_iq_format = lambda p: "fake"
T0 = 1.7e9


def split(t, az, x, at, **kw):
    edges = [0] + list(at) + [len(t)]
    return [Fake(t[a:b], az[a:b], x[a:b], sweep=i, trans=i % 2 == 1, **kw)
            for i, (a, b) in enumerate(zip(edges[:-1], edges[1:]))]


def test_files_are_one_stream():
    n = 20000                                                       # 1000 deg at 50 deg/s
    t, az, x = T0 + np.arange(n) * PRT, 100.0 + RATE * PRT * np.arange(n), pulses(n)
    for cut in (0.0, 135.0):
        whole, *_ = run([Fake(t, az, x)], az_cut=cut)
        # odd borders, shuffled input, alternating sweep numbers and transition flags: nothing may change
        parts, st, _ = run(split(t, az, x, (33, 5001, 5010, 12345))[::-1], az_cut=cut)
        assert not st.failed
        want = 1 + sum(1 for k in range(9) if 100 < cut + 360 * k < 1100)
        assert len(whole) == len(parts) == want, (cut, len(whole), len(parts), want)
        for a, b in zip(whole, parts):
            sa, sb = a.sweeps[0], b.sweeps[0]
            assert np.array_equal(sa.azimuth, sb.azimuth) and np.array_equal(sa.ray_time, sb.ray_time)
            for f in PRODUCTS.values():
                assert np.array_equal(np.ma.filled(sa.fields[f], -99), np.ma.filled(sb.fields[f], -99)), f
        # every sweep but the first starts on the cut, to half a ray
        for v in whole[1:]:
            off = (float(v.sweeps[0].azimuth[0]) - cut) % 360.0
            assert 0.0 <= off <= 16.5 * RATE * PRT, off
        # and equals the moments of exactly those pulses
        a0 = int(np.ceil((cut + (360 if cut < 100 else 0) - 100.0) / (RATE * PRT) - 1e-9))
        a1 = a0 + int(round(360 / (RATE * PRT)))
        ref, _i = compute_moments(Fake(t[a0:a1], az[a0:a1], x[a0:a1]), fields=["DBZ", "VEL", "WIDTH"])
        got = whole[1].sweeps[0]
        assert np.array_equal(got.azimuth, ref[0]["azimuth"])
        assert np.array_equal(np.ma.filled(got.fields["VEL"], np.nan), ref[0]["fields"]["VEL"], equal_nan=True)


def test_direction_and_jitter():
    c = iq_stream.AzimuthCutter(0.0)
    assert c(np.r_[350:360, 0:10]) == [10]                          # clockwise
    c = iq_stream.AzimuthCutter(0.0)
    assert len(c(np.r_[10:0:-1, 0, 359:350:-1])) == 1               # counter-clockwise
    c = iq_stream.AzimuthCutter(135.0)
    assert len(c([120, 130, 134.9, 135.1, 134.9, 135.2, 136, 140])) == 1            # encoder jitter at the cut
    c = iq_stream.AzimuthCutter(0.0)
    assert c(np.full(500, 0.0) + np.tile([0.1, -0.1], 250)) == []   # parked on the cut
    c = iq_stream.AzimuthCutter(0.0)
    assert c(np.r_[170:190]) == []                                  # the far side is not a crossing
    c = iq_stream.AzimuthCutter(5.0)
    back_and_forth = np.concatenate([np.arange(0, 10, .5), np.arange(10, 0, -.5)] * 3)
    assert len(c(back_and_forth)) == 6                              # sector scan: every pass
    c = iq_stream.AzimuthCutter(0.0)
    assert c([350.0, np.nan, 358.0]) == [] and c([np.nan, 1.0, 2.0]) == [1]


def test_holes():
    n = 1000
    t, az, x = T0 + np.arange(n) * PRT, 10.0 + RATE * PRT * np.arange(n), pulses(n)
    for gap, sweeps in ((0.5, 1), (3.0, 2), (3600.0, 2)):           # 25 deg, 150 deg, an hour
        t2 = t + gap + n * PRT
        az2 = az + RATE * (n * PRT + gap)
        vols, *_ = run([Fake(t, az, x), Fake(t2, az2 if gap < 5 else az, x)], az_cut=5.0)
        assert len(vols) == sweeps, (gap, len(vols))


def test_prt_gates_and_missing_description():
    n = 3200
    t, az, x = T0 + np.arange(2 * n) * PRT, 10.0 + 25 * PRT * np.arange(2 * n), pulses(2 * n)
    a = Fake(t[:n], az[:n], x[:n])
    b = Fake(t[n:], az[n:], x[n:, :30], prt_s=2 * PRT, radar_name="Unknown", wavelength_m=0.0533,
             wavelength_guessed=True, latitude=None)
    vols, st, log = run([a, b])
    assert len(vols) == 1 and len(st.radars) == 0
    s = vols[0].sweeps[0]
    ny = s.instrument_parameters["nyquist_velocity"]["data"]
    assert len(s.azimuth) == 200 and s.fields["VEL"].shape == (200, NG)
    assert np.allclose(ny[:100], 25.0) and np.allclose(ny[100:], 12.5)       # 10 cm taken over from file 1
    assert np.ma.getmaskarray(s.fields["VEL"])[100:, 30:].all() and not np.ma.getmaskarray(s.fields["VEL"])[:, :30].any()
    assert vols[0].radar_name == "TEST" and vols[0].latitude == 35.0
    # through the CfRadial writer: Nyquist per ray and true ray times
    import netCDF4
    from exporters.cfradial_writer import write_cfradial
    with tempfile.TemporaryDirectory() as d:
        p = write_cfradial(vols[0], d, filename="x.nc")
        with netCDF4.Dataset(p) as nc:
            assert np.allclose(nc["nyquist_velocity"][:], ny)
            assert np.allclose(np.diff(nc["time"][:]), 32 * PRT, atol=1e-5)
            start = netCDF4.num2date(0, nc["time"].units).replace(microsecond=0)
            assert abs(float(nc["time"][0]) + (start - type(start)(1970, 1, 1)).total_seconds() - s.ray_time[0]) < 2e-3


def test_bad_file_overlap_radars():
    n = 3200
    t, az, x = T0 + np.arange(n) * PRT, 10.0 + 25 * PRT * np.arange(n), pulses(n)
    vols, st, log = run([Fake(t[:1600], az[:1600], x[:1600]), ValueError("broken"), Fake(t[1000:], az[1000:], x[1000:])])
    assert len(st.failed) == 1 and len(vols) == 1 and len(vols[0].sweeps[0].azimuth) == 100     # repeated pulses once
    vols, *_ = run([Fake(t, az, x), Fake(t + 0.5, az, x, radar_name="OTHER")])
    assert sorted(v.radar_name for v in vols) == ["OTHER", "TEST"]
    vols, st, _ = run([Fake(t, np.full(n, 90.0), x)], max_bytes=x.nbytes / 3)       # parked antenna: split, not endless
    assert len(vols) > 1 and any("memory" in s for s in st.notes)


def test_arguments():
    for a, b in (("frxx", "frxxIQ"), ("SMG1", "SMG1"), ("iwrf", "IWRF"), ("rvpts", "Vaisala"), ("vaisala", "Vaisala"),
                 ("rkc", "RadarKit"), ("rkr", "RadarKit"), ("tdwr", "SMG1"), ("auto", "auto")):
        assert iq_cli.parse_format(a) == b
    assert iq_cli.parse_dwell("32") == (32.0, "pulses") and iq_cli.parse_dwell("0.5deg") == (0.5, "deg")
    assert iq_cli.parse_dwell("50 ms") == (50.0, "ms") and iq_cli.parse_dwell("file")[0] == 0
    assert iq_cli.parse_products("dbzhc=DBZ, VEL") == {"dbz_h": "DBZ", "vel": "VEL"}
    for f, bad in ((iq_cli.parse_format, "pdf"), (iq_cli.parse_dwell, "fast"), (iq_cli.parse_dwell, "-3"),
                   (iq_cli.parse_products, "KDP"), (iq_cli.parse_products, "DBZ=A,VEL=A"), (iq_cli.parse_azimuth, "400")):
        try:
            f(bad)
        except argparse.ArgumentTypeError:
            continue
        raise AssertionError(bad)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok  ", name)
    print("ALL PASSED")
