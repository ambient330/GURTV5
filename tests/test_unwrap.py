"""Global quality-guided velocity unwrapping: native vs numpy, correctness, quality gating, recipe step."""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "libgurt", "python"))
import numpy as np
import gurt_native as gn
import gurt_recipe as gr
from edit.unwrap import unwrap_py, unwrap_sweep
from gurt_core import SweepData, RadarVolume

fails = 0
def check(name, ok, info=""):
    global fails
    print(("PASS " if ok else "FAIL ") + name, "" if ok else info)
    fails += 0 if ok else 1

rng = np.random.default_rng(2)
nr, ng, nyq = 180, 120, 25.0
az = np.linspace(0, 2 * np.pi, nr, endpoint=False)[:, None]; rg = np.linspace(0, 1, ng)[None, :]
true = (45 * np.sin(az) * (0.3 + rg) + 10 * np.cos(3 * az) * rg).astype(np.float32)
obs = ((true + nyq) % (2 * nyq) - nyq + rng.normal(0, 0.5, true.shape)).astype(np.float32)
obs[rng.random(true.shape) < 0.25] = np.nan
obs[40:60, 50:80] = np.nan
q = rng.uniform(0.3, 1, true.shape).astype(np.float32)
ok = np.isfinite(obs)

def right(o):
    d = np.round((o - true)[ok] / (2 * nyq)); k = np.bincount((d - d.min()).astype(int)).argmax() + d.min()
    return float(np.mean(d == k))

o2, n2 = unwrap_py(obs, nyq, q, True, True, 0.0)
check("numpy unwrap recovers a +-60 m/s field with 25 m/s Nyquist", right(o2) > 0.999 and n2 == 1, right(o2))
if gn.has_unwrap():
    o1, n1 = gn.unwrap(obs, nyq, q, True, True, 0.0, 0)
    check("native == numpy", np.mean(np.abs(o1 - o2)[ok] < 1e-3) == 1.0 and n1 == n2)
    o3, _ = gn.unwrap(obs, nyq, None, False, True, 0.0, 0); o4, _ = unwrap_py(obs, nyq, None, False, True, 0.0)
    check("native == numpy without quality or wrap", np.mean(np.abs(o3 - o4)[ok] < 1e-3) == 1.0)
    # quality gate: low-quality gates keep their measured value and do not take part
    qq = q.copy(); qq[:, 100:] = 0.05
    o5, _ = gn.unwrap(obs, nyq, qq, True, True, 0.2, 0); o6, _ = unwrap_py(obs, nyq, qq, True, True, 0.2, 0)
    gate = ok.copy(); gate[:, :100] = False
    check("gated gates unchanged (native)", np.array_equal(o5[gate], obs[gate]))
    check("quality gate native == numpy", np.mean(np.abs(o5 - o6)[ok] < 1e-3) == 1.0)
    # fill: gates below min_quality are folded to the median of their unfolded surroundings
    qf = rng.uniform(0, 1, true.shape).astype(np.float32)
    for fl in (0, 2):
        a_, _ = gn.unwrap(obs, nyq, qf, True, True, 0.3, fl); b_, _ = unwrap_py(obs, nyq, qf, True, True, 0.3, fl)
        check(f"fill={fl}: native == numpy", np.mean(np.abs(a_ - b_)[ok] < 1e-3) == 1.0)
        if fl: check("fill repairs noisy gates (>99% right)", right(a_) > 0.99, right(a_))
        else: check("without fill the noisy gates stay folded", right(a_) < 0.95, right(a_))
    check("fill changes values only by whole folds", np.allclose(np.mod(a_ - obs + nyq, 2 * nyq)[ok], nyq, atol=1e-3) or
          np.max(np.abs(((a_ - obs)[ok] / (2 * nyq)) - np.round((a_ - obs)[ok] / (2 * nyq)))) < 1e-4)
    check("all-NaN sweep", np.isnan(gn.unwrap(np.full((10, 10), np.nan, np.float32), 25.0)[0]).all())
    try:
        gn.unwrap(obs, 0.0); check("zero Nyquist raises", False)
    except Exception:
        check("zero Nyquist raises", True)
else:
    print("(native library without unwrap: native checks skipped)")
# an isolated aliased patch inside smooth flow is fixed: ray-by-ray unfolding is fooled, the global one is not
flow = np.full((90, 90), 10.0, np.float32); flow[:, :] += np.linspace(0, 25, 90)[None, :]
w = ((flow + nyq) % (2 * nyq) - nyq).astype(np.float32)
res, _, ch = unwrap_sweep(w, nyq, None, False, True)
check("smooth 10-35 m/s flow (aliased above 25) restored", np.nanmax(np.abs(np.ma.filled(res, np.nan) - flow)) < 1e-3 and ch > 0)

# recipe step
sw = SweepData(); nr2 = 90
sw.azimuth = np.arange(nr2) * 4.0; sw.elevation = np.full(nr2, 1.0); sw.ranges = 500.0 + np.arange(120) * 150.0; sw.fixed_angle = 1.0
t2 = (40 * np.sin(np.arange(nr2)[:, None] * 2 * np.pi / nr2) * np.linspace(0.3, 1, 120)[None, :]).astype(np.float32)
sw.fields = {"VEL": np.ma.masked_invalid(((t2 + nyq) % (2 * nyq) - nyq).astype(np.float32)),
             "NCP": np.ma.masked_invalid(np.full((nr2, 120), 0.9, np.float32))}
v = RadarVolume(); v.sweeps = [sw]; v.field_names = ["VEL", "NCP"]
rec = gr.validate_recipe({"steps": [{"op": "unwrap", "field": "VEL", "out": "VEL_U", "nyquist": nyq}]})
st = gr.run_steps(v, rec["steps"])
u = np.ma.filled(sw.fields["VEL_U"], np.nan)
d = np.round((u - t2) / (2 * nyq)); check("recipe unwrap step (360 deg sweep, NCP weights)", len(np.unique(d)) == 1 and st[0]["gates"] > 0, st)
for bad in ({"fill": -1}, {"fill": 1.5}, {"quality_range": [1, 0]}, {"min_quality": 2}, {"wrap": "yes"}, {"anchor": 1}):
    try:
        gr.validate_recipe({"steps": [dict({"op": "unwrap", "field": "VEL"}, **bad)]}); check(f"rejects {bad}", False)
    except gr.RecipeError:
        check(f"rejects {bad}", True)
print("ALL PASSED" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
