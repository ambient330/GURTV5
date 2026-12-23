# SPDX-License-Identifier: GPL-2.0-only
"""Dual-Doppler synthesis on a synthetic wind field.  Run from GURTv4/:  python tests/test_dualdoppler.py"""
import math
import os
import sys
import types

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path[:0] = [ROOT]
from edit import dualdoppler as dd

fails = 0


def check(name, ok, extra=""):
    global fails
    fails += not ok
    print(("PASS " if ok else "FAIL ") + name, extra if not ok else "")


def wind(x, y):                       # solid-body-ish shear flow, m/s
    return 8.0 + 0.4 * y - 0.2 * x, -5.0 + 0.3 * x + 0.1 * y


def radar(lat, lon, origin_xy, elev, name, rmax=20.0, naz=720, dr=0.03, noise=0.0, seed=0):
    az = np.arange(naz) * (360.0 / naz)
    r = (np.arange(int(rmax / dr)) + 1) * dr
    X, Y = dd._gate_xy(az, r, np.full(naz, elev), origin_xy)
    u, v = wind(X, Y)
    th = np.deg2rad(az)[:, None]
    vr = (u * np.sin(th) + v * np.cos(th)) * math.cos(math.radians(elev))
    vr = vr + np.random.default_rng(seed).normal(0, noise, vr.shape)
    sw = types.SimpleNamespace(azimuth=az, ranges=r * 1000.0, elevation=np.full(naz, elev), fields={"V": vr}, radar_name=name)
    return types.SimpleNamespace(latitude=lat, longitude=lon, sweeps=[sw])


A = radar(35.0, -97.0, (0.0, 0.0), 0.5, "A")
# radar B 6 km north and 2 km east of A
lat_b = 35.0 + math.degrees(6.0 / dd.EARTH_R_KM)
lon_b = -97.0 + math.degrees(2.0 / (dd.EARTH_R_KM * math.cos(math.radians(35.0 + 0.5 * math.degrees(6.0 / dd.EARTH_R_KM)))))
B = radar(lat_b, lon_b, (2.0, 6.0), 1.5, "B")
bx, by = dd.km_offset(35.0, -97.0, lat_b, lon_b)
check("km_offset", abs(bx - 2.0) < 0.01 and abs(by - 6.0) < 0.01, f"{bx:.3f} {by:.3f}")
B = radar(lat_b, lon_b, (bx, by), 1.5, "B")
res = dd.dual_doppler(A, B, "V", "V", dx_km=0.2, extent_km=(-6, 8, -4, 10))
g = np.isfinite(res["u"])
XX, YY = np.meshgrid(res["x"], res["y"])
tu, tv = wind(XX, YY)
err = np.hypot(res["u"] - tu, res["v"] - tv)[g]
check("synthesis recovers the wind", g.sum() > 1000 and np.median(err) < 0.25 and np.percentile(err, 90) < 1.0,
      f"cells {g.sum()} median err {np.median(err):.3f} p90 {np.percentile(err, 90):.3f}")
check("baseline length", abs(res["baseline_km"] - math.hypot(2, 6)) < 0.01)
# the line through both radars is masked (beams are parallel there)
on_line = np.hypot(XX - 2.0 * (YY / 6.0), 0) < 0.15
check("cells on the baseline are masked", not np.isfinite(res["u"][on_line & (YY > 0.5) & (YY < 5.5)]).any())
check("crossing angle over the minimum where valid", np.nanmin(res["cross_deg"][g]) >= 30.0 - 1e-6 and
      np.nanmax(res["cross_deg"][g]) <= 150.0 + 1e-6)
wide = dd.dual_doppler(A, B, "V", "V", dx_km=0.2, extent_km=(-6, 8, -4, 10), min_cross_deg=60.0)
check("a bigger minimum crossing angle masks more cells", np.isfinite(wide["u"]).sum() < g.sum())
noisy = dd.dual_doppler(radar(35.0, -97.0, (0.0, 0.0), 0.5, "A", noise=1.0),
                        radar(lat_b, lon_b, (bx, by), 1.5, "B", noise=1.0, seed=2), "V", "V", dx_km=0.2, extent_km=(-6, 8, -4, 10))
ge = np.isfinite(noisy["u"])
en = np.hypot(noisy["u"] - tu, noisy["v"] - tv)[ge]
check("noise is amplified by about the stated factor (no more than 3x)", np.median(en) < 3 * np.median(noisy["amplification"][ge]) * 0.4,
      f"median err {np.median(en):.2f}, median amp {np.median(noisy['amplification'][ge]):.2f}")
import tempfile
try:
    from netCDF4 import Dataset
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "dd.nc")
        dd.dd_to_netcdf(res, p)
        with Dataset(p) as ds:
            check("NetCDF has u, v and the grid", {"u", "v", "x", "y"} <= set(ds.variables) and ds.variables["u"].shape == res["u"].shape)
except ImportError:
    print("SKIP netCDF4 not installed")
print("ALL PASSED" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
