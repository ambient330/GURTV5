# SPDX-License-Identifier: GPL-2.0-only
"""VAD harmonic analysis on a synthetic linear wind field.  Run from GURTv4/:  python tests/test_vad.py"""
import math
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path[:0] = [ROOT]
from edit import vad

fails = 0


def check(name, ok, extra=""):
    global fails
    fails += not ok
    print(("PASS " if ok else "FAIL ") + name, extra)


def field(u0, v0, div, st, sh, elev=0.0, naz=360, ngates=60, dr=0.5, noise=0.0, seed=0):
    """Wind u = u0 + .5(D+st) x + .5 sh y,  v = v0 + .5 sh x + .5(D-st) y  (x east, y north, meters)."""
    rng = np.random.default_rng(seed)
    az = np.arange(naz) * (360.0 / naz)
    r = (np.arange(ngates) + 1) * dr
    a = np.deg2rad(az)[:, None]
    ce = math.cos(math.radians(elev))
    X, Y = r[None] * ce * np.sin(a) * 1000, r[None] * ce * np.cos(a) * 1000
    u = u0 + 0.5 * (div + st) * X + 0.5 * sh * Y
    v = v0 + 0.5 * sh * X + 0.5 * (div - st) * Y
    vr = (u * np.sin(a) + v * np.cos(a)) * ce
    return vr + rng.normal(0, noise, vr.shape), az, r


vel, az, r = field(8.0, -6.0, 2e-3, 1e-3, 0.5e-3, elev=3.0)
out = vad.vad_profile(vel, az, r, 10.0, 12.0, elev_deg=3.0, nwaves=3)
f = out[0]
check("mean wind recovered", abs(f["u"] - 8.0) < 0.02 and abs(f["v"] + 6.0) < 0.02, f"u {f['u']:.3f} v {f['v']:.3f}")
check("wind speed / direction", abs(f["speed"] - 10.0) < 0.02 and abs(f["dir_from"] - (math.degrees(math.atan2(-8, 6)) % 360)) < 0.2,
      f"{f['speed']:.2f} from {f['dir_from']:.1f}")
check("divergence recovered", abs(f["div"] - 2e-3) < 5e-5, f"{f['div']:.2e}")
check("deformation magnitude", abs(f["deform"] - math.hypot(1e-3, 0.5e-3)) < 5e-5, f"{f['deform']:.2e}")
check("exact fit leaves ~zero residual", f["rms"] < 1e-6, f"{f['rms']:.1e}")
check("range profile has every requested gate", len(out) >= 4)

# partial ring (90-degree sector missing): the least-squares fit still recovers the wind
m = vel.copy()
m[100:190] = np.nan
fp = vad.vad_profile(m, az, r, 10.0, 10.0, elev_deg=3.0)[0]
check("fit across a 90 degree gap", abs(fp["u"] - 8.0) < 0.05 and abs(fp["v"] + 6.0) < 0.05, f"{fp['u']:.2f},{fp['v']:.2f}")
big = vel.copy()
big[40:300] = np.nan
check("gap over 120 degrees refused", vad.vad_profile(big, az, r, 10.0, 10.0, elev_deg=3.0) == [])

# outliers
nv, az, r = field(8.0, -6.0, 2e-3, 1e-3, 0.5e-3, noise=0.2)
rng = np.random.default_rng(3)
bad = nv.copy()
h = rng.random(bad.shape) < 0.05
bad[h] = rng.choice([-30.0, 30.0], h.sum())
e0 = vad.vad_profile(bad, az, r, 15.0, 15.0)[0]
e1 = vad.vad_profile(bad, az, r, 15.0, 15.0, robust="trim")[0]
err = lambda q: math.hypot(q["u"] - 8, q["v"] + 6)
check("trim reduces outlier error", err(e1) < err(e0) and e1["n_rej"] > 0, f"{err(e0):.2f} -> {err(e1):.2f}")
wide = vad.vad_profile(nv, az, r, 15.0, 15.0, half_width_gates=2)[0]
check("half-width uses more gates", wide["n"] == 5 * 360, str(wide["n"]))
sec, _, _ = field(8.0, -6.0, 0.0, 0.0, 0.0, elev=3.0)           # uniform wind: a sector still pins it down
sec[130:] = np.nan                         # a 230 degree hole: refused by default, fitted when allowed
check("sector refused by default", vad.vad_profile(sec, az, r, 10.0, 10.0, elev_deg=3.0, nwaves=1) == [])
fs = vad.vad_profile(sec, az, r, 10.0, 10.0, elev_deg=3.0, nwaves=1, max_gap_deg=240.0)
check("sector fitted with a bigger gap allowed", len(fs) == 1 and abs(fs[0]["u"] - 8) < 0.5, str(fs[0]["u"]) if fs else "")
import tempfile
with tempfile.TemporaryDirectory() as d:
    p = os.path.join(d, "v.csv")
    vad.vad_to_csv(out, p)
    check("CSV written", open(p).readline().startswith("Range(km)") and len(open(p).read().splitlines()) == len(out) + 1)
from edit import vad_plot as VP
with tempfile.TemporaryDirectory() as d:
    p = os.path.join(d, "v.csv")
    vad.vad_to_csv(out, p)
    back = VP.read_vad_csv(p)
    check("CSV round trip", len(back) == len(out) and abs(back[0]["speed"] - out[0]["speed"]) < 1e-4 and len(back[0]["amp"]) == 3)
    png = VP.vad_png(back, "test", size=(8, 6))
    check("plot is a PNG", png[:8] == b"\x89PNG\r\n\x1a\n" and len(png) > 20000, str(len(png)))
    check("wrapping angle is broken, not drawn across", np.isnan(VP._break_wrap([0, 1, 2], [350, 5, 10], 360.0)[1]).any())
print("ALL PASSED" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
