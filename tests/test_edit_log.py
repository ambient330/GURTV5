# SPDX-License-Identifier: GPL-2.0-only
"""Edit log hooks in brushes.py (one entry per stroke / boundary edit). Needs tkinter (brushes imports it):
HOME=/tmp/h xvfb-run -a python3.12 tests/test_edit_log.py"""
import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path[:0] = [ROOT, os.path.join(ROOT, "gui")]
try:
    import tkinter  # noqa
except ImportError:
    print("SKIP (needs tkinter)"); sys.exit(0)
import numpy as np
import brushes

class Var:
    def __init__(s, v): s.v = v
    def get(s): return s.v

class PPI:
    def patch_gate_colors(self, *a, **k): pass

class Panel:
    ppi = PPI()
    class field_combo:
        @staticmethod
        def get(): return "VEL"
    def current_field_info(self): return None

class App:
    def __init__(s):
        s.log = []; s.sweep_index = Var(0); s.panels = []
    def _log_edit(s, kind, field, **info):
        e = {"kind": kind, "field": field, **info}; s.log.append(e); return e
    def _push_undo(s, f): pass
    def _invalidate_render_cache(s, **k): pass
    def _record_brush_touch(s, *a): pass
    def _schedule_refresh(s): pass

brushes._compute_edit_values = lambda app, sw, f, data, ai, gi, mode, warn=True: (ai[:3], gi[:3], np.zeros(3, "float32"))
app, panel = App(), Panel()
data = np.zeros((4, 4), "float32")
ai = np.arange(5) % 4; gi = np.arange(5) % 4
app._edit_log_extra = {"radius_km": 1.0}
brushes._apply_edit_core(app, panel, None, "VEL", data, ai, gi, "delete", None, "_brush_undo_pushed")
brushes._apply_edit_core(app, panel, None, "VEL", data, ai, gi, "delete", None, "_brush_undo_pushed")   # 2nd dab, same stroke
assert len(app.log) == 1 and app.log[0]["kind"] == "brush" and app.log[0]["gates"] == 6, app.log
panel._boundary_undo_pushed = False
app._edit_log_extra = {"polygon_km": [[0, 0], [1, 0], [1, 1]]}
brushes._apply_edit_core(app, panel, None, "VEL", data, ai, gi, "fill", None, "_boundary_undo_pushed")
assert len(app.log) == 2 and app.log[1]["kind"] == "boundary" and app.log[1]["polygon_km"], app.log
print("ALL PASSED")
