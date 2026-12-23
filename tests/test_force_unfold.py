# SPDX-License-Identifier: GPL-2.0-only
"""Force-unfold of chosen gates and the Taste Test click helpers.  Run from GURTv4/:  python tests/test_force_unfold.py"""
import math
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path[:0] = [ROOT, os.path.join(ROOT, "gui")]
from edit.force_unfold import force_unfold_gates
import taste_test as tt

fails = 0


def check(name, ok, extra=""):
    global fails
    fails += not ok
    print(("PASS " if ok else "FAIL ") + name, extra if not ok else "")


N = 20.0
smooth = np.add.outer(np.linspace(-6, 6, 40), np.linspace(0, 10, 50)).astype(np.float32)
bad = smooth.copy()
bad[10, 20] += 2 * N            # one gate folded +1 step too high
bad[25, 30] -= 4 * N            # one folded two steps
bad[5, 5] = np.nan
new, k, ref = force_unfold_gates(bad, [10, 25, 5], [20, 30, 5], N)
check("auto: single fold restored", abs(new[0] - smooth[10, 20]) < 0.5 and k[0] == -1, f"{new[0]:.2f} vs {smooth[10, 20]:.2f} k {k[0]}")
check("auto: double fold restored", abs(new[1] - smooth[25, 30]) < 0.5 and k[1] == 2, f"k {k[1]}")
check("NaN gate untouched", np.isnan(new[2]) and k[2] == 0)
good_new, gk, _ = force_unfold_gates(smooth, [10], [20], N)
check("auto leaves a consistent gate alone", gk[0] == 0 and good_new[0] == smooth[10, 20])
fnew, fk, _ = force_unfold_gates(smooth, [10], [20], N, direction=+1)
check("direction +1 forces exactly one step", fk[0] == 1 and abs(fnew[0] - (smooth[10, 20] + 2 * N)) < 1e-4)
fnew, fk, _ = force_unfold_gates(smooth, [10], [20], N, direction=-1)
check("direction -1 forces one step down", fk[0] == -1)
cap, ck, _ = force_unfold_gates(bad, [25], [30], N, max_steps=1)
check("max_steps caps the shift", ck[0] == 1)
# the selected gates do not vouch for themselves: two adjacent folded gates both come right
b2 = smooth.copy()
b2[10, 20] += 2 * N
b2[10, 21] += 2 * N
n2, k2, _ = force_unfold_gates(b2, [10, 10], [20, 21], N)
check("adjacent folded gates both restored", np.all(k2 == -1) and np.allclose(n2, [smooth[10, 20], smooth[10, 21]], atol=0.5), str(k2))
# azimuth wraps at a full circle
w = np.add.outer(np.linspace(-6, 6, 360), np.linspace(0, 10, 50)).astype(np.float32)
w[0, 20] += 2 * N
wn, wk, _ = force_unfold_gates(w, [0], [20], N)
check("works on the ray at the seam of the circle", wk[0] == -1)
try:
    force_unfold_gates(smooth, [1], [1], 0.0)
    check("zero Nyquist refused", False)
except ValueError:
    check("zero Nyquist refused", True)

# click helpers
check("nearest_sample picks the closest within tolerance", tt.nearest_sample([10, 50, 90], [10, 10, 10], 52, 14) == 1)
check("nearest_sample refuses a far click", tt.nearest_sample([10, 50, 90], [10, 10, 10], 52, 80) is None)
check("nearest_sample ignores NaN samples", tt.nearest_sample([10, np.nan], [10, np.nan], 11, 11) == 0)


class Sw:
    pass


sw = Sw()
sw.ranges = np.arange(500.0, 10000.0, 250.0)
sw.azimuth = np.arange(0.0, 360.0, 1.0)
sw.fields = {"V": np.zeros((360, sw.ranges.size))}
d, v, idx = tt.az_profile_idx(sw, "V", 5, 3.0, 359.0)
check("az_profile_idx returns the ray indices, sorted by offset", list(idx) == [356, 357, 358, 359, 0, 1, 2], str(list(idx)))
poly = tt.gate_polygon_km(sw, 90, 10)
cx = sum(p[0] for p in poly) / 4
cy = sum(p[1] for p in poly) / 4
rr = sw.ranges[10] / 1000.0
check("gate polygon surrounds the gate center", abs(cx - rr) < 0.01 and abs(cy) < 0.01 and len(poly) == 4, str(poly))
print("ALL PASSED" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
