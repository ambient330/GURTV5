# SPDX-License-Identifier: GPL-2.0-only
"""Solid-color steps and the out-of-range mask (gui/gurt_gui.py), tested on the extracted helper functions.
Run from GURTv4/:  python tests/test_cmap_style.py"""
import ast, os, sys, tempfile, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
src = open(os.path.join(ROOT, "gui", "gurt_gui.py"), encoding="utf-8").read()
tree = ast.parse(src)
want_funcs = {"set_cmap_style", "_cmap_style_key", "_colorize", "_styled_colorbar_cmap", "_hex_rgba", "_valid_hex",
              "load_appearance"}
want_assign = {"_CMAP_STYLE", "DEFAULT_APPEARANCE", "_COLOR_KEYS", "_STYLES", "_APPEARANCE_PATH"}
body = []
for n in tree.body:
    if isinstance(n, ast.FunctionDef) and n.name in want_funcs:
        body.append(n)
    elif isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in want_assign for t in n.targets):
        body.append(n)
ns = {"np": np, "mcolors": mcolors, "os": os, "resolve_cmap": lambda c: plt.get_cmap(c) if isinstance(c, str) else c}
exec(compile(ast.Module(body=body, type_ignores=[]), "gurt_gui_extract", "exec"), ns)

fails = 0
def check(name, ok, extra=""):
    global fails
    fails += 0 if ok else 1
    print(("PASS " if ok else "FAIL ") + name, extra if not ok else "")

cm = plt.get_cmap("viridis")
PINK = np.array(ns["_hex_rgba"]("#DC3AFF"), "float32")
ns["set_cmap_style"]({"solid": False, "over_on": True, "over": "#DC3AFF", "steps": 40})
v = np.array([-70, -50, 0, 50, 97], "float32")
r = ns["_colorize"](cm, v, -60, 60)                      # symmetric range: both ends masked
check("above vmax masked", np.allclose(r[4], PINK) and np.allclose(r[0], PINK))
check("inside range is the cmap", np.allclose(r[2], cm(0.5)) and np.allclose(r[1], cm((-50 + 60) / 120.0), atol=1e-6))
r = ns["_colorize"](cm, np.array([-30, 97], "float32"), -20, 70)     # asymmetric (reflectivity-like): no under mask
check("below vmin not masked on asymmetric ranges", not np.allclose(r[0], PINK) and np.allclose(r[1], PINK))
ns["set_cmap_style"]({"over_on": False})
r = ns["_colorize"](cm, np.array([97], "float32"), -60, 60)
check("mask off clips to the end color", np.allclose(r[0], cm(1.0)))
# solid steps
ns["set_cmap_style"]({"solid": True, "steps": 10, "over_on": False})
vals = np.linspace(-60, 60, 1201, dtype="float32")
r = ns["_colorize"](cm, vals, -60, 60)
uniq = {tuple(np.round(x, 5)) for x in r}
check("10 steps -> 10 flat colors", len(uniq) == 10, str(len(uniq)))
check("step centers", np.allclose(ns["_colorize"](cm, np.array([-59.0], "float32"), -60, 60)[0], cm(0.05)))
check("NaN does not crash", ns["_colorize"](cm, np.array([np.nan, 1.0], "float32"), -60, 60).shape == (2, 4))
bar = ns["_styled_colorbar_cmap"](cm)
check("colorbar cmap is stepped", bar.N == 10 and np.allclose(bar(0.0), cm(0.05)))
ns["set_cmap_style"]({"solid": False})
check("colorbar cmap untouched when off", ns["_styled_colorbar_cmap"](cm) is cm)
check("style key changes", ns["_cmap_style_key"]() != (True, 10, False, "#DC3AFF"))
# saved settings
tmp = os.path.join(tempfile.mkdtemp(), "a.json")
ns["_APPEARANCE_PATH"] = tmp
json.dump({"solid": True, "steps": 12, "over_on": False, "over": "#112233", "cmap_v": 2}, open(tmp, "w"))
a = ns["load_appearance"]()
check("saved style loads", a["solid"] is True and a["steps"] == 12 and a["over_on"] is False and a["over"] == "#112233")
json.dump({"solid": "yes", "steps": 999, "over": "red"}, open(tmp, "w"))
a = ns["load_appearance"]()
check("bad saved style falls back", a["solid"] is True and a["steps"] == 40 and a["over"] == "#DC3AFF")
import re as _re
_src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "gui", "gurt_gui.py"), encoding="utf-8").read()
check("solid blocks are the default", ns["DEFAULT_APPEARANCE"]["solid"] is True
      and _re.search(r'^_CMAP_STYLE = \{"solid": True', _src, _re.M) is not None)
json.dump({"solid": False, "steps": 20}, open(tmp, "w"))           # saved before solid became the default: no cmap_v
a = ns["load_appearance"]()
check("old saved file does not keep the old smooth default", a["solid"] is True and a["steps"] == 20)
json.dump({"solid": False, "cmap_v": 2}, open(tmp, "w"))           # a deliberate later choice is kept
check("a deliberate smooth choice is kept", ns["load_appearance"]()["solid"] is False)
print("ALL PASSED" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
