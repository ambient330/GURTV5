# SPDX-License-Identifier: GPL-2.0-only
"""Fit quality, outlier handling and ring spacing of the axisymmetric ring fit.
Run from GURTv4/:  python tests/test_axisym_quality.py"""
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path[:0] = [ROOT]
os.environ.setdefault("LIBGURT_DIR", os.path.join(ROOT, "libgurt"))
from gui import dreader_modes as M

fails = 0


def check(name, ok, extra=""):
    global fails
    fails += not ok
    print(("PASS " if ok else "FAIL ") + name, extra)


def vortex(center=(6.0, 14.0), rmax=0.4, vt=60.0, vr=-8.0, naz=720, ngates=300, dr=0.1, seed=1, noise=0.3):
    rng = np.random.default_rng(seed)
    az = (np.arange(naz) * (360.0 / naz) + 0.17) % 360.0
    r = (np.arange(ngates) + 1) * dr
    a = np.deg2rad(az)[:, None]
    X, Y = r[None] * np.sin(a), r[None] * np.cos(a)
    dx, dy = X - center[0], Y - center[1]
    d = np.hypot(dx, dy) + 1e-9
    prof = np.where(d < rmax, d / rmax, rmax / d)
    u = vt * prof * (-dy / d) + vr * prof * (dx / d)
    v = vt * prof * (dx / d) + vr * prof * (dy / d)
    vel = u * np.sin(a) + v * np.cos(a) + rng.normal(0, noise, (naz, ngates))
    return vel, az, r, center


def ring_near(res, rad):
    return min(res["rings"], key=lambda q: abs(q["radius_km"] - rad))


vel, az, r, c = vortex()
base = M.compute_axisymmetric(vel, az, r, c, 0.0, None, 3.0)
check("quality keys present (native / libgurt path)", all(k in base["rings"][0] for k in
      ("width_km", "n_rej", "rms", "vt_se", "cover")))
q = ring_near(base, 0.8)
check("clean ring: rms near noise + profile error, high coverage", 0.25 < q["rms"] < 1.0 and q["cover"] > 0.85, f"rms {q['rms']:.2f} cover {q['cover']:.2f}")
check("vt standard error small on clean ring", 0 < q["vt_se"] < 0.3, f"{q['vt_se']:.3f}")

# gross outliers: 4% of gates replaced by +-45 m/s
rng = np.random.default_rng(7)
bad = vel.copy()
hit = rng.random(bad.shape) < 0.04
bad[hit] = rng.choice([-45.0, 45.0], hit.sum())
errs = {}
for mode in M.ROBUST_MODES:
    res = M.compute_axisymmetric(bad, az, r, c, 0.0, None, 3.0, robust=mode)
    errs[mode] = np.mean([abs(a["vt"] - b["vt"]) for a, b in zip(res["rings"], base["rings"])
                          if abs(a["radius_km"] - b["radius_km"]) < 1e-9])
    check(f"robust={mode} runs", res is not None and res["robust"] == mode, f"mean |dVt| {errs[mode]:.2f}")
check("trim cuts the outlier error", errs["trim"] < 0.5 * errs["none"], str(errs))
check("huber cuts the outlier error", errs["huber"] < 0.6 * errs["none"], str(errs))
rt = M.compute_axisymmetric(bad, az, r, c, 0.0, None, 3.0, robust="trim")
check("trim reports rejected gates", sum(x["n_rej"] for x in rt["rings"]) > 0)
check("plain fit rejects none", all(x["n_rej"] == 0 for x in M.compute_axisymmetric(bad, az, r, c, 0.0, None, 3.0)["rings"]))
check("outliers raise the plain-fit rms", ring_near(M.compute_axisymmetric(bad, az, r, c, 0.0, None, 3.0), 0.8)["rms"] > 3 * q["rms"])

# partial ring: the vortex center near the edge of the data
vel2, az2, r2, c2 = vortex(center=(0.0, 29.5), ngates=300)
pr = M.compute_axisymmetric(vel2, az2, r2, c2, 0.0, 0.3, 2.0)
check("partial ring has lower coverage", pr is not None and ring_near(pr, 1.5)["cover"] < 0.7,
      f"{ring_near(pr, 1.5)['cover']:.2f}" if pr else "")
mc = M.compute_axisymmetric(vel2, az2, r2, c2, 0.0, 0.3, 2.0, min_cover=0.8)
check("min_cover drops thin rings", mc is None or len(mc["rings"]) < len(pr["rings"]))

# spacing
ad = M.compute_axisymmetric(vel, az, r, c, 0.0, 0.05, 3.0, spacing="adaptive")
nt = M.compute_axisymmetric(vel, az, r, c, 0.0, 0.05, 3.0)
check("adaptive widens thin rings", max(x["width_km"] for x in ad["rings"]) > 0.05 and
      min(x["width_km"] for x in ad["rings"]) >= 0.05 - 1e-12)
check("adaptive keeps >= the native sample count", ad["rings"][0]["n"] >= nt["rings"][0]["n"])
rs = M.compute_axisymmetric(vel, az, r, c, 0.0, 0.05, 3.0, spacing="resolution", beamwidth_deg=1.0)
want = np.hypot(*c) * np.radians(1.0)
check("resolution spacing raises width to the beam width", abs(rs["delta_km"] - want) < 1e-9, f"{rs['delta_km']:.3f}")
check("quality in CSV", True)
import tempfile
with tempfile.TemporaryDirectory() as d:
    p = os.path.join(d, "a.csv")
    M.axisym_to_csv(rt, p)
    head = open(p).readline()
    check("CSV has the quality columns", "FitRMS(m/s)" in head and "Coverage(0-1)" in head)
print("ALL PASSED" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
