"""Display-color helpers and the ring/azimuth split (pulled out of gurt_gui by AST; no Tk or vispy needed)."""
import ast, json, math, os, tempfile
import numpy as np

def _ns():
    src = open(os.path.join(os.path.dirname(__file__), "..", "gui", "gurt_gui.py")).read()
    fn = {"_valid_hex", "_hex_rgba", "load_appearance", "save_appearance", "_build_ring_lines", "_build_rhi_ring_lines", "_dash_pairs"}
    names = {"DEFAULT_APPEARANCE", "LIGHT_APPEARANCE", "_APPEARANCE_PATH", "_COLOR_KEYS", "_STYLES"}
    body = [n for n in ast.parse(src).body
            if (isinstance(n, ast.FunctionDef) and n.name in fn)
            or (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") in names)]
    ns = {"os": os, "np": np, "math": math}
    exec(compile(ast.Module(body, []), "x", "exec"), ns)
    return ns

def test_hex():
    ns = _ns()
    assert ns["_valid_hex"]("#a0B1c2") and not ns["_valid_hex"]("a0b1c2") and not ns["_valid_hex"]("#fff") and not ns["_valid_hex"](None)
    assert ns["_hex_rgba"]("#FF0000", 0.5) == (1.0, 0.0, 0.0, 0.5)

def test_save_load():
    ns = _ns()
    p = os.path.join(tempfile.mkdtemp(), "a.json"); ns["_APPEARANCE_PATH"] = p
    assert ns["load_appearance"]() == ns["DEFAULT_APPEARANCE"]
    ap = dict(ns["DEFAULT_APPEARANCE"], bg="#102030", tick="#ff00ff")
    ns["save_appearance"](ap)
    got = ns["load_appearance"]()
    assert got["bg"] == "#102030" and got["tick"] == "#FF00FF" and got["ring"] == "#FFFFFF"
    open(p, "w").write("{oops"); assert ns["load_appearance"]() == ns["DEFAULT_APPEARANCE"]
    json.dump({"bg": "red", "ring": "#112233"}, open(p, "w"))
    g = ns["load_appearance"](); assert g["bg"] == "#000000" and g["ring"] == "#112233"

def test_parts():
    ns = _ns()
    for b in ("_build_ring_lines", "_build_rhi_ring_lines"):
        f = ns[b]
        both = f(50.0, 10.0, 30.0)
        rings, az = f(50.0, 10.0, 30.0, "rings"), f(50.0, 10.0, 30.0, "az")
        assert len(rings) > 2 and len(az) > 2
        assert len(rings) + len(az) == len(both)          # the two parts add up to the old combined line
        assert len(f(50.0, 10.0, 30.0)) == len(both)       # default unchanged
    az = ns["_build_ring_lines"](50.0, 10.0, 90.0, "az")
    assert len(az) == 8                                     # 4 spokes x 2 points
    rg = ns["_build_ring_lines"](50.0, 10.0, 90.0, "rings")
    assert np.allclose(np.hypot(rg[:, 0], rg[:, 1]).max(), 50.0, atol=0.2)
def test_line_settings_persist():
    ns = _ns()
    p = os.path.join(tempfile.mkdtemp(), "a.json"); ns["_APPEARANCE_PATH"] = p
    ap = dict(ns["DEFAULT_APPEARANCE"], ring_width=2.5, az_style="dotted")
    ns["save_appearance"](ap)
    g = ns["load_appearance"](); assert g["ring_width"] == 2.5 and g["az_style"] == "dotted" and g["ring_style"] == "solid"
    json.dump({"ring_width": 99, "az_width": "x", "ring_style": "wavy", "az_style": "dashed", "style_v": 2}, open(p, "w"))
    g = ns["load_appearance"](); assert g["ring_width"] == 1.0 and g["az_width"] == 1.0 and g["ring_style"] == "solid" and g["az_style"] == "dashed"

def test_dash():
    ns = _ns(); f = ns["_dash_pairs"]
    az = ns["_build_ring_lines"](100.0, 20.0, 90.0, "az")
    assert f(az, 100.0, "solid") is az                       # solid leaves the geometry alone
    d = f(az, 100.0, "dashed")
    assert 0 < len(d) and len(d) % 2 == 0 and len(d) > len(az)
    def tot(p): return np.hypot(*(p[1::2, :2] - p[0::2, :2]).T).sum()
    frac = tot(d) / tot(az)
    assert 0.55 < frac < 0.78, frac                          # dash / (dash + gap) = 2/3
    dot = f(az, 100.0, "dotted"); fr2 = tot(dot) / tot(az)
    assert 0.05 < fr2 < 0.25, fr2
    assert np.hypot(d[:, 0], d[:, 1]).max() <= 100.0 + 1e-3  # nothing drawn past the max range
    rings = ns["_build_ring_lines"](100.0, 20.0, 90.0, "rings")
    dr = f(rings, 100.0, "dashed"); frr = tot(dr) / tot(rings)
    assert 0.5 < frr < 0.85, frr
    assert len(f(np.zeros((0, 3), "f4"), 100.0, "dashed")) == 0
    rhi = ns["_build_rhi_ring_lines"](100.0, 20.0, 30.0, "rings")
    assert len(f(rhi, 100.0, "dotted")) > 0

if __name__ == "__main__":
    test_hex(); test_save_load(); test_parts(); test_line_settings_persist(); test_dash(); print("ALL PASSED")
