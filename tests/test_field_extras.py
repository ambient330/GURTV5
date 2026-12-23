"""Per-field palette extras (exceeded / missing / emphasis / annotation) and Center/Increment maths."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, ".."), os.path.join(HERE, "..", "gui"), os.path.join(HERE, "..", "edit")]
os.environ.setdefault("GURT_NO_NATIVE", "1")
import numpy as np
try:
    import tkinter  # noqa
except ImportError:
    print('SKIP (needs tkinter; run with python3.12 under xvfb)'); sys.exit(0)
import gurt_gui as g


def test_parse_color():
    assert g.parse_color("gray70") == (0.7, 0.7, 0.7, 1.0)
    assert g.parse_color("#DC3AFF")[0] == 220 / 255
    assert g.parse_color("hotpink") is not None and g.parse_color("none") is None and g.parse_color("zzz") is None


def test_exceed_and_emphasis():
    g._FIELD_EXTRAS.clear()
    cm = g._field_cmap("VEL", "Carbone42")
    assert not hasattr(cm, "extras")                       # no extras -> plain colormap
    g.set_field_extras("VEL", {"exceed": "gray70", "emph": "hotpink", "emin": -1.0, "emax": 1.0})
    cm = g._field_cmap("VEL", "Carbone42")
    v = np.array([-80.0, -0.5, 0.0, 30.0, 80.0], dtype="float32")
    rgba = g._colorize(cm, v, -75.0, 75.0)
    gray = g.parse_color("gray70"); pink = g.parse_color("hotpink")
    assert np.allclose(rgba[0], gray, atol=1e-6) and np.allclose(rgba[4], gray, atol=1e-6)   # both ends exceeded
    assert np.allclose(rgba[1], pink, atol=1e-6) and np.allclose(rgba[2], pink, atol=1e-6)   # emphasis band wins
    assert not np.allclose(rgba[3], pink) and not np.allclose(rgba[3], gray)
    g.set_field_extras("VEL", {})                           # all default -> cleared
    assert "VEL" not in g._FIELD_EXTRAS


def test_missing_and_cache_name():
    g._FIELD_EXTRAS.clear()
    g.set_field_extras("DBZ", {"missing": "darkslateblue"})
    cm = g._field_cmap("DBZ", "Carbone42")
    assert g._missing_rgba(cm)[3] == 1.0 and g._missing_rgba(g.resolve_cmap("Carbone42"))[3] == 0.0
    n1 = cm.name
    g.set_field_extras("DBZ", {"missing": "red"})
    assert g._field_cmap("DBZ", "Carbone42").name != n1     # render-cache key changes with the extras
    data = np.ma.masked_array([[1.0, 2.0]], mask=[[False, True]])
    out = g._data_to_rgba(data, g._field_cmap("DBZ", "Carbone42"), 0, 10, dtype=np.float32)
    assert np.allclose(out[0, 1], g.parse_color("red")) and out[0, 0, 3] == 1.0
    g._FIELD_EXTRAS.clear()


def test_colorbar_wrapper():
    g.set_field_extras("VEL", {"exceed": "gray70"})
    cm = g._field_cmap("VEL", "Carbone42")
    img = g._render_colorbar(cm, -75, 75, "Vr", 300, 60)
    assert img.size == (300, 60)
    g._FIELD_EXTRAS.clear()


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"): f()
    print("ALL PASSED")
