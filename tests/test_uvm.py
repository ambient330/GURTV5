"""Unfolded-velocity matching and 2-D false-dealias correction: native vs numpy, and staggered-PRT I/Q."""
import os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "libgurt", "python"))
os.environ.pop("GURT_UVM_VMAX", None)
import gurt_native as gn
from IQ_beta import uvm as U
import IQ_beta.iq_moments as im

bad = []
def check(name, ok):
    print(("PASS " if ok else "FAIL ") + name)
    if not ok: bad.append(name)

rng = np.random.default_rng(1)
fold = lambda v, a: (v + a) % (2 * a) - a  # noqa: E731
vt = rng.uniform(-45, 45, 5000)
va = np.array([16.0, 12.0])
vel = np.stack([fold(vt, 16.0), fold(vt, 12.0)], 1) + rng.normal(0, 0.3, (5000, 2))
w = rng.uniform(0.3, 1, (5000, 2))
v2, a2, f2 = U.uvm(vel, va, w, 50, 2, 0, 1)
check("numpy uvm recovers velocities beyond both Nyquists", np.mean(np.abs(v2 - vt) < 1.0) > 0.99)
# three PRIs reach farther than two: Nyquists 16/12/10 -> unique range 240 m/s at vmax 100
va3 = np.array([16.0, 12.0, 10.0]); vt3 = rng.uniform(-90, 90, 3000)
vel3 = np.stack([fold(vt3, a) for a in va3], 1) + rng.normal(0, 0.3, (3000, 3))
r3, _, _ = U.uvm(vel3, va3, None, 100, 3, 0, 1)
check("three PRIs: +-90 m/s recovered", np.mean(np.abs(r3 - vt3) < 1.0) > 0.99)
check("single usable estimate is returned and flagged",
      (lambda r: r[0][0] == 3.0 and r[2][0])(U.uvm(np.array([[3.0, np.nan]]), va, None, 50, 2, 0, 1)))
if gn.has_uvm():
    v1, a1, f1 = gn.uvm(vel, va, w, 50, 2, 0, 1)
    check("native uvm == numpy uvm", np.nanmax(np.abs(v1 - v2)) < 1e-4 and np.mean(np.abs(a1 - a2) < 1e-3) == 1.0)
    v1, _, _ = gn.uvm(vel3, va3, None, 100, 3, 0, 1)
    check("native uvm three PRIs", np.mean(np.abs(v1 - vt3) < 1.0) > 0.99)
    for m in (1, 2, 3):
        bad_in = np.full((4, m), np.nan, np.float32)
        r = gn.uvm(bad_in, va3[:m], None, 50, 0, 0, 1)[0]
        check(f"native uvm all-NaN input m={m}", np.isnan(r).all())

    base = rng.normal(5, 1, (60, 200)).astype(np.float32)
    err = base.copy(); err.flat[rng.integers(0, 60 * 200, 150)] += 32
    r1, c1 = gn.fdc(err, 16.0, None, 1, 2, True, 0, 0.4, False, 1)
    r2, c2 = U.fdc(err, 16.0, None, 1, 2, True, 0, 0.4, False, 1)
    check("fdc repairs scattered folds", np.mean(np.abs(r1 - base) < 5) == 1.0 and c1 == c2 and np.array_equal(r1, r2))
    check("fdc leaves clean data alone", gn.fdc(base, 16.0)[1] == 0)
else:
    print("(native library without UVM: native checks skipped)")

# staggered-PRT I/Q: native and numpy moments agree, UVM is at least as good as the table
wl, prt, prl = 0.1, 1e-3, 1.5e-3
npul, ng = 64, 300
t = np.cumsum(np.tile([prl, prt], npul // 2)); t -= t[0]
vt = rng.uniform(-45, 45, ng)
x = (np.exp(1j * 4 * np.pi * vt[None, :] * t[:, None] / wl)
     + 0.6 * (rng.normal(size=(npul, ng)) + 1j * rng.normal(size=(npul, ng)))).astype(np.complex64)
meta = dict(wavelength_m=wl, prt_s=prt, prt_long_s=prl, staggered=True, vel_sign=-1.0)
def run(vm, native):
    meta["uvm_vmax"] = vm
    p = im._params(meta, 1e-6, None, -20.0, False)
    g = im._native
    if not native: im._native = lambda: None
    try:
        return im._run_moments(x, None, np.array([0]), np.array([npul]), np.array([1.0], np.float32),
                               np.arange(ng) * 0.15 + 0.1, p, 1, want=["VEL"])[0, 0]
    finally:
        im._native = g
tab, uv = run(0.0, False), run(-1.0, False)
check("auto vmax = extended Nyquist (50 m/s here)", abs(im._params(dict(meta, uvm_vmax=-1.0), 0, 0, -20, False)["uvm_vmax"] - 50.0) < 1e-9)
e_t, e_u = np.mean(np.abs(tab + vt) < 3), np.mean(np.abs(uv + vt) < 3)
check(f"staggered I/Q: table {e_t:.3f}, uvm {e_u:.3f} within 3 m/s", e_t > 0.9 and e_u >= e_t - 0.01)
if gn.has_uvm():
    un = run(-1.0, True)
    check("staggered I/Q: native uvm == numpy uvm", np.nanmax(np.abs(un - uv)) < 1e-3)
print("ALL PASSED" if not bad else "FAILED: " + ", ".join(bad))
sys.exit(1 if bad else 0)
