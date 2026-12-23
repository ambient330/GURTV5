# SPDX-License-Identifier: GPL-2.0-only
"""Two-gate manual pick (detect_from_gates) and velocity-field recognition (VG, VADJ, VG_ADJ ...)."""
import os, sys, types
import numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [ROOT, os.path.join(ROOT, "gui")]
from dreader_xsect import is_velocity_field
from dreader_detect import detect_from_gates

fails = []
def check(name, ok, extra=""):
    print(("PASS " if ok else "FAIL ") + name + ((" - " + str(extra)) if extra and not ok else ""))
    if not ok:
        fails.append(name)

for n, want in (("VG", True), ("VG_ADJ", True), ("VADJ", True), ("VG-edit", True), ("VE-edit", True), ("VEL", True),
                ("DZ", False), ("SW", False), ("VGMAX", False)):
    check(f"is_velocity_field({n!r}) == {want}", is_velocity_field(n) == want)

az = np.arange(0.0, 360.0, 0.5); rng = np.arange(1000.0, 6000.0, 50.0)
X = np.outer(np.sin(np.radians(az)), rng / 1000.0); Y = np.outer(np.cos(np.radians(az)), rng / 1000.0)
V = np.where(np.hypot(X - 2.0, Y - 2.0) < 0.6, 30.0 * np.sign(X - 2.0), np.nan).astype("float32")
sw = types.SimpleNamespace(azimuth=az, ranges=rng, elevation=np.full(az.size, 0.5), fixed_angle=0.5, scan_type="ppi",
                           fields={"VG": np.ma.masked_invalid(V)}, scan_time=None, ray_time=None, instrument_parameters={})
vol = types.SimpleNamespace(latitude=35.0, longitude=-97.0, scan_time=None, sweeps=[sw], instrument_parameters={})
why = []
d = detect_from_gates(sw, "VG", (2.35, 2.0), (1.65, 2.0), 35.0, -97.0, file_id="f", sweep_index=0, vol=vol, why=why)   # either order
check("two picks give a detection", d is not None, why)
if d:
    check("center is the midpoint", abs(d["x_km"] - 2.0) < 0.06 and abs(d["y_km"] - 2.0) < 0.06, (d["x_km"], d["y_km"]))
    check("diameter is the picked separation", abs(d["diameter_m"] - 700.0) < 120.0, d["diameter_m"])
    check("extrema are the picked gates", d["init_min"] == -30.0 and d["init_max"] == 30.0)
    check("flagged manual", d["manual"] is True)
for label, a, b in (("same sign", (2.3, 2.0), (2.4, 2.0)), ("no data", (4.5, 4.5), (2.3, 2.0)), ("same gate", (2.3, 2.0), (2.3, 2.0)),
                    ("outside range", (40.0, 40.0), (2.3, 2.0))):
    w = []
    check(f"rejects {label}", detect_from_gates(sw, "VG", a, b, 35.0, -97.0, vol=vol, why=w) is None and bool(w), w)
print("ALL PASS" if not fails else "FAILED: %s" % fails)
sys.exit(1 if fails else 0)
