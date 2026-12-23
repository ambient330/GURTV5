# SPDX-License-Identifier: GPL-2.0-only
"""Palette-file colormaps.  Run from GURTv4/:  python tests/test_pal_cmaps.py"""
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path[:0] = [os.path.join(ROOT, "gui")]
import pal_cmaps as P

fails = 0


def check(name, ok, extra=""):
    global fails
    fails += not ok
    print(("PASS " if ok else "FAIL ") + name, extra if not ok else "")


def rgb255(cm, v):
    lo, hi = cm.pal_range
    c = cm((v - lo) / (hi - lo))
    return tuple(round(x * 255) for x in c[:3])


cms = P.load_builtin()
check("all palettes load under the requested names", set(cms) == {"PPIscope reflectivity", "PPIScope Velocity", "carbone-z", "oucarbone"}, str(set(cms)))
ref, vel = cms["PPIscope reflectivity"], cms["PPIScope Velocity"]
check("reflectivity range 0-75, velocity range 0-64", ref.pal_range == (0.0, 75.0) and vel.pal_range == (0.0, 64.0),
      f"{ref.pal_range} {vel.pal_range}")
check("steps keep their colors", rgb255(ref, 10.5) == (0, 177, 59) and rgb255(ref, 43.5) == (254, 250, 3) and
      rgb255(ref, 1.0) == (60, 60, 60) and rgb255(ref, 62.5) == (210, 210, 210), str(rgb255(ref, 10.5)))
check("color changes exactly at the entry value", rgb255(ref, 8.9) == (0, 158, 30) and rgb255(ref, 9.1) == (0, 177, 59))
check("velocity palette top entry", rgb255(vel, 63.5) == (0, 0, 0) and rgb255(vel, 55.5) == (253, 52, 28))
check("flagged so the solid-step setting leaves it alone", ref.own_steps and vel.own_steps)
e, h = P.parse_pal("Product: X\nUnits: M\nColor: 0 0 0 0\nColor: 10 255 255 255\nSolidColor: 20 255 0 0\n")
cm = P.build_cmap("t", e)
check("Color entries blend", 100 < rgb255(cm, 5)[0] < 150, str(rgb255(cm, 5)))
check("header read", h.get("Units") == "M")
cz, ou = cms["carbone-z"], cms["oucarbone"]
check("carbone-z and oucarbone ranges", cz.pal_range == (-50.0, 50.0) and ou.pal_range == (-30.0, 80.0), f"{cz.pal_range} {ou.pal_range}")
check("two-color row blends to its second color before the next entry", 80 < rgb255(cz, -12.5)[0] < 130 and rgb255(cz, -0.1)[0] > 200 and rgb255(cz, 0.1)[0] > 230, f"{rgb255(cz, -12.5)} {rgb255(cz, -0.1)} {rgb255(cz, 0.1)}")
check("repeated values make hard breaks", rgb255(ou, -3.1)[2] > 240 and rgb255(ou, -2.9)[1] < 112 and rgb255(ou, 21.9)[0] > 170 and max(abs(a - b) for a, b in zip(rgb255(ou, 22.1), (179, 179, 179))) <= 3, f"{rgb255(ou, -3.1)} {rgb255(ou, 22.1)}")
e4, _ = P.parse_pal("Color4: 0 10 20 30 255\nColor4: 5 1 2 3 255 4 5 6 255\nColor4: 9 7 8 9 255\n")
check("Color4 rows with alpha and a second color", len(e4) == 3 and e4[1][3] is not None and abs(e4[1][3][0] - 4 / 255) < 1e-9 and e4[0][3] is None)
print("ALL PASSED" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
