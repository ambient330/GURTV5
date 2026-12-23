"""Readout table helpers (no Tk needed): pulled out of axisym_overlay by AST so the module's Tk/vispy imports are skipped."""
import ast, math, os
def _ns():
    src = open(os.path.join(os.path.dirname(__file__), "..", "gui", "axisym_overlay.py")).read()
    want = {"rating_index", "rating_cell", "readout_rows", "lower_tables"}
    body = [n for n in ast.parse(src).body
            if (isinstance(n, ast.FunctionDef) and n.name in want)
            or (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") in ("EF_COLORS", "EF_TEXT", "BELOW_COLOR", "LARGEST_HEAD"))]
    ns = {"math": math}
    exec(compile(ast.Module(body, []), "x", "exec"), ns)
    return ns
def test_rating():
    ns = _ns()
    assert ns["rating_index"](2.4) == 2 and ns["rating_index"](7) == 5 and ns["rating_index"](-0.1) is None
    assert ns["rating_cell"](0.2, "EF")[1] == "#54F5BC" and ns["rating_cell"](4.9, "F")[1] == "#D30F00"
    assert "<EF0" in ns["rating_cell"](-0.5, "EF")[0]
def test_rows():
    ns = _ns()
    p = dict(min=dict(v=-50, az=10, rng_km=1), max=dict(v=60, az=190, rng_km=1.1), diam_km=.3, axis_deg=40, mean_radius_km=.15,
             aspect_corr=1.1, min_adj=-55, max_adj=66, v_mean=60, v_asym=3, delta_v=110, min_ground=-45, max_ground=65,
             min_ground_adj=-50, max_ground_adj=70, circulation_m2s=3e4, delta_p_pa=-4000, max_vort_radius_km=.12,
             largest=dict(a=60, b=66, c=65, d=70), fscale={k: 2.1 for k in "abcd"}, efscale={k: 3.5 for k in "abcd"})
    r = ns["readout_rows"](p)
    assert len(r) == 14 and r[0][0].startswith("Min") and r[-1][0] == "EF-scale" and len(r[-1][1]) == 4
def test_lower_tables():
    ns = _ns()
    p = dict(levels=[dict(fraction=.5, radius_km=.1, vvort=1.0, hdiv=float("nan"), stretch=0.1, angmom=5.0)])
    a = dict(rings=[dict(radius_km=.1, n=5, vr=1, vt=2, vtot=3, circ=4000, dp_pa=500)] * 3, delta_km=.08, vt_max=-60, r_vt_max_km=.2)
    t = ns["lower_tables"](p, a)
    assert len(t) == 2 and t[0][2][0][3] == "--" and len(t[1][2]) == 3 and len(t[1][1]) == 12
    assert ns["lower_tables"](p, None)[1][2] == []
def test_rows_wurman():
    ns = _ns()
    keys = ("doppler", "adjusted", "ground", "ground_adjusted", "wurman")
    p = dict(min=dict(v=-50, az=10, rng_km=1), max=dict(v=60, az=190, rng_km=1.1), diam_km=.3, axis_deg=40, mean_radius_km=.15,
             aspect_corr=1.1, min_adj=-55, max_adj=66, v_mean=60, v_asym=3, delta_v=110, min_ground=-45, max_ground=65,
             min_ground_adj=-50, max_ground_adj=70, circulation_m2s=3e4, delta_p_pa=-4000, max_vort_radius_km=.12,
             largest={k: 60.0 for k in keys}, fscale={k: 2.1 for k in keys}, efscale={k: 3.5 for k in keys},
             w21=dict(aspect_corr=1.086, vp=10.0, theta_deg=45.0, vgmax=70.0, vda=65.0))
    r = ns["readout_rows"](p)
    assert len(r) == 15 and "Wurman" in r[5][0] and len(r[-1][1]) == 5 and len(ns["LARGEST_HEAD"]) == 5
