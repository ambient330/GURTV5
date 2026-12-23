"""NSSL CLAMPS lidar reader (readers/nssl_lidar_reader.py) on made-up files.

    python tests/test_nssl_lidar.py
"""
import os
import sys
import tempfile

import netCDF4
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gurt_core import load_radar_file                               # noqa: E402
from readers import is_nssl_lidar                                   # noqa: E402

NG, NYQ = 120, 39.0
DAY = 1781136000                                                    # 2026-06-11 00:00 UTC


def write(path, scans, t0=1000.0, lat=-999.0):
    """scans: [(snum, azimuths, elevations)], one ray every 0.5 s."""
    az = np.concatenate([s[1] for s in scans])
    el = np.concatenate([np.broadcast_to(s[2], len(s[1])) for s in scans])
    sn = np.concatenate([np.full(len(s[1]), s[0]) for s in scans])
    n = len(az)
    t = t0 + 0.5 * np.arange(n)
    r = np.random.default_rng(0)
    with netCDF4.Dataset(path, "w") as d:
        d.System = "CLAMPS Doppler lidar"
        d.createDimension("time", n)
        d.createDimension("range", NG)
        d.createVariable("base_time", "i8", ())[...] = DAY + int(t0)
        vel = r.uniform(-NYQ, NYQ, (n, NG))
        vel[:, :40] = 5.0
        vel[0, 3] = -999.0
        vel[1, 100] = NYQ
        for k, v in (("hour", (t % 86400) / 3600), ("azimuth", az % 360), ("elevation", el), ("snum", sn),
                     ("lat", np.full(n, lat)), ("lon", np.full(n, -97.0 if lat > 0 else -999.0))):
            d.createVariable(k, "f8", ("time",))[:] = v
        d.createVariable("range", "f4", ("range",))[:] = 0.015 + 0.03 * np.arange(NG)
        d.createVariable("velocity", "f4", ("time", "range"))[:] = vel
        d.createVariable("intensity", "f4", ("time", "range"))[:] = np.where(np.arange(NG) < 40, 1.1, 0.999)
    return t


def main():
    there = np.linspace(30, -30, 40)                                # a sector across north, there and back
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "dl.cdf")
        t = write(p, [(5, np.r_[there, there[::-1][1:]], 0.5), (2, np.linspace(0, 359, 90), 4.0),
                      (3, np.full(40, 200.0), np.linspace(0, 60, 40)), (4, np.full(30, 10.0), 90.0)], lat=35.2)
        assert is_nssl_lidar(p)
        v = load_radar_file(p)
        assert [len(s.azimuth) for s in v.sweeps] == [40, 39, 90, 40, 30]
        assert [s.scan_type for s in v.sweeps] == ["ppi", "ppi", "ppi", "rhi", "ppi"]
        assert v.sweeps[2].fixed_angle == 4.0 and v.sweeps[3].fixed_angle == 200.0
        assert np.allclose(np.concatenate([s.ray_time for s in v.sweeps]), DAY + t, atol=1e-3)
        assert v.sweeps[0].scan_time.isoformat().startswith("2026-06-11T00:16:40")
        assert abs(v.latitude - 35.2) < 1e-6 and v.longitude == -97.0 and v.radar_name == "CLAMPS"
        assert abs(float(v.instrument_parameters["nyquist_velocity"]["data"][0]) - NYQ) < 1e-3
        s = v.sweeps[0]
        assert np.allclose(s.ranges[:2], [15, 45]) and s.fields["VEL"].mask[0, 3] and s.fields["VEL"][0, 4] == 5.0
        assert np.allclose(s.fields["LIDAR_SNR"][:, :40], -10.0, atol=1e-3) and s.fields["LIDAR_SNR"].mask[:, 40:].all()
        # past midnight, and no position in the file
        t = write(p, [(0, np.linspace(0, 60, 60), 1.0)], t0=86390.0)
        v = load_radar_file(p)
        assert np.allclose(v.sweeps[0].ray_time, DAY + t, atol=1e-3) and v.latitude == 0.0
        # other netCDF files are left alone
        q = os.path.join(d, "other.nc")
        with netCDF4.Dataset(q, "w") as nc:
            nc.createDimension("x", 2)
            nc.createVariable("velocity", "f4", ("x",))[:] = 1
        assert not is_nssl_lidar(q)
    print("ALL PASSED")


if __name__ == "__main__":
    main()
