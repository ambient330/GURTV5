"""Tests for the neighbor-region unfolder (run: python3 tests/test_unfold_regions.py)."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import gurt_recipe as gr
from edit.unfold_regions import unfold_regions
from edit import suggest

Vn = 30.0
nr, ng = 360, 300
az = np.arange(nr, dtype=float)
t = np.radians(az)[:, None]
r = np.arange(ng)[None, :]
truth = (18 * np.sin(t) + 0.02 * r * np.cos(2 * t)).astype("float32")


def run(obs, **kw):
    return unfold_regions(np.ma.masked_invalid(obs), Vn, azimuth=az, **kw)


# 1) folded patches of several shapes, one across the 359 -> 0 seam, are restored exactly
obs = truth.copy()
for sl in [(np.arange(100, 106), np.arange(20, 26)), (np.arange(150, 180), np.arange(100, 140)),
           (np.r_[355:360, 0:5], np.arange(200, 210))]:
    ix = np.ix_(*sl)
    obs[ix] = truth[ix] - 2 * Vn
new, info = run(obs)
assert np.allclose(np.ma.filled(new, np.nan), truth, atol=1e-3)
assert (info["k"] != 0).sum() == 3 and (info["support"][info["k"] != 0] > 0.99).all()

# 2) a clean field is left alone; isolated wild gates are not touched (they are for despeckle / deglitch)
rng = np.random.default_rng(5)
wild = truth.copy()
idx = rng.integers(0, nr * ng, 300)
wild.ravel()[idx] += 2 * Vn * rng.choice([-1, 1], idx.size)
new, info = run(truth)
assert np.array_equal(np.ma.filled(new, np.nan), truth)
new, info = run(wild)
x = np.ma.filled(new, np.nan)
assert np.array_equal(x[np.isfinite(x)], wild[np.isfinite(wild)]) or (np.abs(x - wild) > 1e-3).sum() < 10

# 3) holes in the data do not stop a patch being unfolded
hole = truth.copy()
hole[rng.random(hole.shape) < 0.15] = np.nan
folded = hole.copy()
ix = np.ix_(np.arange(150, 180), np.arange(100, 140))
folded[ix] -= 2 * Vn
new, _ = run(folded)
d = np.abs(np.ma.filled(new, np.nan) - hole)
# the few gates cut off from the patch by holes (tiny regions) are left for the despeckle filter
assert (np.isfinite(d) & (d > 1e-3)).sum() <= 0.01 * np.isfinite(hole[ix]).sum()

# 4) max_fold: a patch needing two steps is left alone with max_fold=1 and fixed with 2
two = truth.copy()
ix = np.ix_(np.arange(150, 170), np.arange(100, 130))
two[ix] -= 4 * Vn
new1, _ = run(two, max_fold=1)
new2, _ = run(two, max_fold=2)
assert np.nanmax(np.abs(np.ma.filled(new1, np.nan) - two)) < 1e-3
assert np.nanmax(np.abs(np.ma.filled(new2, np.nan) - truth)) < 1e-3

# 5) a sector scan does not join its two ends
sec_az = np.arange(0, 90, 0.5)
sv = np.tile(np.linspace(-10, 10, 200)[None, :], (sec_az.size, 1)).astype("float32")
f = sv.copy()
f[:4, :] -= 2 * Vn            # first rays only (not next to the last ray in a sector)
n, _ = unfold_regions(np.ma.masked_invalid(f), Vn, azimuth=sec_az)
assert np.nanmax(np.abs(np.ma.filled(n, np.nan) - sv)) < 1e-3          # fixed through its touching rays, no wrap needed

# 6) the difference from along-ray unfolding: a vortex-like couplet with noise, holes and wild gates, low Nyquist
Vn2 = 12.0
nr2, ng2 = 360, 400
az2 = np.arange(nr2, dtype=float)
rr = (np.arange(ng2) + 5) * 0.075
X = np.outer(np.sin(np.radians(az2)), rr)
Y = np.outer(np.cos(np.radians(az2)), rr)
dx, dy = X - 6.0, Y - 8.0
R = np.hypot(dx, dy) + 1e-6
vt = np.where(R < 0.4, 55.0 * R / 0.4, 55.0 * 0.4 / R)
tr = (((-vt * dy / R + 8.0) * X + (vt * dx / R + 5.0) * Y) / np.hypot(X, Y)).astype("float32")
g = np.random.default_rng(3)
ob = (((tr + g.normal(0, 1.0, tr.shape)) + Vn2) % (2 * Vn2) - Vn2).astype("float32")
ob[g.random(ob.shape) < 0.15] = np.nan
bad = g.random(ob.shape) < 0.01
ob[bad] = (((ob[bad] + g.uniform(-60, 60, bad.sum())) + Vn2) % (2 * Vn2) - Vn2)
good = np.isfinite(ob) & ~bad
wrong0 = good & (np.abs(ob - tr) > Vn2 / 2)
new, info = unfold_regions(np.ma.masked_invalid(ob), Vn2, azimuth=az2)
x = np.ma.filled(new, np.nan)
wrong1 = good & (np.abs(x - tr) > Vn2 / 2)
fixed = (wrong0 & ~wrong1).sum()
broken = (wrong1 & ~wrong0).sum()
assert fixed >= 0.6 * wrong0.sum() and broken <= 0.01 * wrong0.sum(), (int(wrong0.sum()), int(fixed), int(broken))

# 6b) several passes peel double and triple folds; a gate changed in one pass is never changed by a later one
Vn3 = 15.0
x3 = np.linspace(-1, 1, 300)[None, :]
y3 = np.linspace(-1, 1, 360)[:, None]
tr3 = (85.0 * np.exp(-(x3 ** 2 + y3 ** 2) / 0.35) * np.cos(2.0 * x3)).astype("float32")       # peak 85 m/s: up to +-3 folds
ob3 = (((tr3 + Vn3) % (2 * Vn3)) - Vn3).astype("float32")
azs = np.arange(360, dtype=float)
r1, i1 = unfold_regions(np.ma.masked_invalid(ob3), Vn3, azimuth=azs, passes=1)
r3, i3 = unfold_regions(np.ma.masked_invalid(ob3), Vn3, azimuth=azs, passes=4)
e1 = (np.abs(np.ma.filled(r1, np.nan) - tr3) > 1e-3).sum()
e3 = (np.abs(np.ma.filled(r3, np.nan) - tr3) > 1e-3).sum()
assert e1 > 0 and e3 == 0, (int(e1), int(e3), i3["changed_per_pass"])
assert len([c for c in i3["changed_per_pass"] if c]) >= 3                                       # it really took several passes
shift = np.rint((np.ma.filled(r3, np.nan) - ob3) / (2 * Vn3))
for pnum in (1, 2, 3):
    sel = i3["pass_of"] == pnum
    assert sel.any() and (np.abs(shift[sel]) >= pnum).all()                                       # no gate was moved back and forth
assert (i3["done"] == (i3["pass_of"] > 0)).all()

# 7) as a recipe region_edit and as a suggestion
class Obj:
    pass
sw = Obj()
sw.ranges = np.arange(500.0, 500.0 + 250.0 * ng, 250.0)
sw.azimuth = az
sw.elevation = np.full(nr, 0.5)
sw.fixed_angle = 0.5
sw.scan_type = "ppi"
obs = truth.copy()
ix = np.ix_(np.arange(100, 110), np.arange(60, 80))
obs[ix] -= 2 * Vn
sw.fields = {"VEL": np.ma.masked_invalid(obs)}
vol = Obj()
vol.sweeps = [sw]
vol.field_names = ["VEL"]
sug = suggest.suggest_fixes(sw, "VEL", Vn, kinds=("regions",))
assert len(sug) == 1 and sug[0]["kind"] == "regions" and sug[0]["gates"] == 200 and sug[0]["confidence"] > 0.3, sug
rec = gr.validate_recipe(gr.new_recipe([sug[0]["step"]]))
gr.run_steps(vol, rec["steps"])
assert np.allclose(np.ma.filled(sw.fields["VEL"], np.nan), truth, atol=1e-3)
assert not suggest.suggest_fixes(sw, "VEL", Vn, kinds=("regions",))
for bad_step in ({"max_fold": 0}, {"min_support": 2}, {"jump": -1}):
    st = dict(sug[0]["step"])
    st.update(bad_step)
    try:
        gr.validate_recipe(gr.new_recipe([st]))
        raise SystemExit(f"accepted {bad_step}")
    except gr.RecipeError:
        pass
print("unfold_regions tests passed")
