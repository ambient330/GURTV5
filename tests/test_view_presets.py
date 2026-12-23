"""Tests for gui/view_presets.py (run: python3 tests/test_view_presets.py)."""
import os, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "gui"))
import view_presets as vp


class V:
    def __init__(self, v): self.v = v
    def get(self): return self.v
    def set(self, x): self.v = x


class Panel:
    def __init__(self, f, a, b, c):
        self.field_combo, self.vmin_var, self.vmax_var, self.cmap_override = V(f), V(a), V(b), c


class App:
    def __init__(self):
        self.panels = [Panel("DZ", "-10", "70", "gurt_ref"), Panel("VE", "-30", "30", None)]
        self._layout_rows, self._layout_cols = 1, 2
        self.max_range, self.ring_interval, self.az_interval = V(150.0), V(25.0), V(45.0)
        self.show_rings = V(True)
        self.volume = type("Vol", (), {"field_names": ["DZ", "VE"]})()
        self.grid = None
        self.refreshed = 0
    def _build_panel_grid(self, r, c): self.grid = (r, c)
    def _schedule_refresh(self): self.refreshed += 1


a = App()
p = vp.capture(a)
assert p["layout"] == [1, 2] and p["panels"][1]["field"] == "VE" and p["view"]["ring_interval"] == 25.0
a.panels[0].field_combo.set("ZDR"); a.panels[0].vmin_var.set("0"); a.ring_interval.set(5.0)
a.volume = type("Vol", (), {"field_names": ["DZ", "VE"]})()
skipped = vp.apply(a, p)
assert a.panels[0].field_combo.get() == "DZ" and a.panels[0].vmin_var.get() == "-10"
assert a.ring_interval.get() == 25.0 and a.grid == (1, 2) and a.refreshed == 1 and not skipped
a.volume = type("Vol", (), {"field_names": ["VE"]})()
assert vp.apply(a, p) == ["DZ"]
with tempfile.TemporaryDirectory() as d:
    f = os.path.join(d, "p.json")
    assert vp.save_named("one", p, f) and "one" in vp.load_all(f)
    dest = os.path.join(d, "x.json")
    assert vp.export_file("one", dest, f)
    g = os.path.join(d, "q.json")
    assert vp.import_file(dest, g) == ["one"]
    assert vp.delete_named("one", f) and "one" not in vp.load_all(f)
print("view_presets tests passed")
