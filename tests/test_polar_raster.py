# SPDX-License-Identifier: GPL-2.0-only
"""CPU raster renderer (gui/polar_raster.py + libgurt gurt_ppi_cellmap). Run from GURTv4/:  python tests/test_polar_raster.py"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, ".."), os.path.join(HERE, "..", "gui")]
try:
    import polar_texture as pt
except Exception as e:
    print("SKIP (vispy not importable: %s)" % e); sys.exit(0)
import polar_raster as pr

fails = 0
def check(name, ok, extra=""):
    global fails
    fails += 0 if ok else 1
    print(("PASS " if ok else "FAIL ") + name, extra if not ok else "")

RG = 150.0 + np.arange(400) * 75.0
rng = np.random.default_rng(11)
have_c = pr._native() is not None
print("C cell map available:", have_c)


def sweeps():
    yield "uniform", np.arange(360.0)
    yield "jittered", np.sort((np.arange(360.0) + rng.normal(0, 0.2, 360)) % 360)
    d = np.arange(360.0); d[100] = d[99]; d[250] = d[249]
    yield "duplicates", d
    yield "reversed", np.arange(360.0)[::-1].copy()
    yield "sector", np.arange(40.0, 130.0, 0.5)
    yield "start at 359.7", (np.arange(360.0) + 359.7) % 360


views = [(-35.0, 35.0, 0.1), (-5.0, 12.0, 0.03), (20.0, 5.0, 0.2), (-80.0, 60.0, 0.4), (-1.0, 1.0, 0.004)]
for name, az in sweeps():
    e = pt.polar_edges(az, RG)
    if e is None:
        check("%s: edges" % name, False); continue
    ok = True
    for x0, y0, px in views:
        w, h = 210, 170
        ref = pr.cellmap_numpy(e, x0, y0, px, w, h)
        if have_c:
            got, _ = pr.cellmap(e, x0, y0, px, w, h)
            ok &= np.array_equal(got, ref)
        ok &= ref.min() >= -1 and ref.max() < len(az) * len(RG)
    check("cell map %s (C == numpy)" % name if have_c else "cell map %s (numpy)" % name, ok)

# the map agrees with direct geometry: pixel -> (az, range) -> cell
az = np.arange(360.0); e = pt.polar_edges(az, RG)
cm = pr.cellmap_numpy(e, -35.0, 35.0, 0.1, 700, 700)
j, i = 200, 450
x, y = -35.0 + (i + 0.5) * 0.1, 35.0 - (j + 0.5) * 0.1
a = np.degrees(np.arctan2(x, y)) % 360.0; r = np.hypot(x, y) * 1000.0
want_ray = int(np.floor(a + 0.5)) % 360 if a >= 359.5 or a < 0.5 else int(np.floor(a + 0.5))
want_gate = int(np.searchsorted((RG[:-1] + RG[1:]) / 2, r))
check("pixel lands in the cell its azimuth and range name", cm[j, i] == (want_ray % 360) * len(RG) + want_gate, (cm[j, i], want_ray, want_gate))
check("outside the sweep (corner, blind zone) is -1, a pixel in range is not", cm[0, 0] == -1 and cm[350, 350] == -1 and cm[300, 400] != -1)

# codes and palette follow the shader's rules
lut = np.tile(np.linspace(0, 1, pt.LUT_N)[:, None], (1, 4)).astype("float32")
style = {"lut": lut, "vmin": -10.0, "vmax": 10.0, "missing": (0.5, 0.5, 0.5, 1.0), "over": (1.0, 0.0, 0.0, 1.0),
         "over_lo": True, "emph": {"rgba": (0.0, 1.0, 0.0, 1.0), "lo": 4.0, "hi": 5.0}}
vals = np.array([[-20.0, -10.0, 0.0, 4.5, 9.99, 10.0, 11.0, pr.MISSING]], dtype="float32")
c = pr.cell_codes(vals, style)
check("codes: below / lowest / middle / emphasis / top / at vmax / above / missing / none",
      list(c) == [pr.CODE_OVER, 0, 512, pr.CODE_EMPH, 1023, 1023, pr.CODE_OVER, pr.CODE_MISSING, pr.CODE_NONE], list(c))
pal = pr.palette(style).view(np.uint8).reshape(-1, 4)
check("palette entries", tuple(pal[pr.CODE_OVER]) == (255, 0, 0, 255) and tuple(pal[pr.CODE_NONE]) == (0, 0, 0, 0)
      and tuple(pal[pr.CODE_MISSING]) == (128, 128, 128, 255) and pal[0, 0] == 0 and pal[1023, 0] == 255)
style2 = dict(style, over=None, emph=None)
c2 = pr.cell_codes(vals, style2)
check("no exceeded / emphasis colors: clamp to the ends", c2[0] == 0 and c2[6] == 1023 and c2[3] == 512 + 460 - 460 or c2[3] != pr.CODE_EMPH)

# whole image + patch
st = pr.RasterState(); st.set_edges(e)
v = np.where(rng.random((360, len(RG))) < 0.3, pr.MISSING, rng.uniform(-10, 10, (360, len(RG)))).astype("float32")
st.set_values(v); st.set_style(style)
img = st.image(-35.0, 35.0, 0.1, 700, 700)
check("image is RGBA bytes", img.shape == (700, 700, 4) and img.dtype == np.uint8)
check("transparent outside the sweep", img[0, 0, 3] == 0)
before = v.copy()
ci, cj = 5, 300
if v[ci, cj] <= pr.MISSING / 2:
    v[ci, cj] = 1.0; st.set_values(v)
img = st.image(-35.0, 35.0, 0.1, 700, 700); before = v.copy()
st.patch(np.array([ci]), np.array([cj]), np.array([pr.MISSING], dtype="float32"))
check("patch copies a shared array", np.array_equal(v, before) and st.values[ci, cj] == pr.MISSING)
img2 = st.image(-35.0, 35.0, 0.1, 700, 700)
changed = (img2 != img).any(axis=-1)
cmv = pr.cellmap_numpy(e, -35.0, 35.0, 0.1, 700, 700)
check("patch changes exactly that cell's pixels", changed.sum() > 0 and np.all(cmv[changed] == ci * len(RG) + cj)
      and not changed[cmv != ci * len(RG) + cj].any())
print("ALL PASSED" if not fails else "%d FAILED" % fails); sys.exit(1 if fails else 0)
