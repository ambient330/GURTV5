# SPDX-License-Identifier: GPL-2.0-only
"""header_value recipe op (the idea of solo3's "header-value <name> is <real>")."""
import os, sys, tempfile
import numpy as np
import pytest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path[:0] = [ROOT, os.path.join(ROOT, "gui")]
from gurt_core import RadarVolume, SweepData, load_radar_file
from exporters import write_dorade
import gurt_recipe as gr


def vol(nsw=2):
    v = RadarVolume(); v.radar_name = "T"; v.latitude, v.longitude, v.altitude = 35.0, -97.0, 300.0
    v.field_names = ["VE"]
    v.instrument_parameters = {"nyquist_velocity": {"data": np.array([30.0], "float32")}}
    for k in range(nsw):
        s = SweepData(); n, g = 36, 50
        s.azimuth = (np.arange(n) * 10.0).astype("float32"); s.elevation = np.full(n, 1.0 + k, "float32")
        s.ranges = (150.0 + np.arange(g) * 75.0).astype("float32"); s.fixed_angle = 1.0 + k
        s.fields["VE"] = np.ma.masked_array(np.ones((n, g), "float32"), mask=np.zeros((n, g), bool))
        s.instrument_parameters = dict(v.instrument_parameters)
        v.sweeps.append(s)
    return v


def run(v, **st):
    rec = gr.validate_recipe({"steps": [dict(op="header_value", **st)]})
    return gr.run_steps(v, rec["steps"])


def test_cell_spacing_rebuilds_ranges_and_keeps_data():
    v = vol(); before = v.sweeps[0].fields["VE"].copy()
    st = run(v, name="cell-spacing", value=156.7)
    r = np.asarray(v.sweeps[0].ranges, float)
    assert r[0] == 150.0 and abs(np.diff(r) - 156.7).max() < 1e-3
    assert np.array_equal(v.sweeps[1].ranges, v.sweeps[0].ranges)
    assert np.array_equal(v.sweeps[0].fields["VE"], before)
    assert st[0]["sweeps"] == 2


def test_underscore_name_and_sweep_selection():
    v = vol()
    run(v, name="cell_spacing", value=100.0, sweeps="2")
    assert np.diff(v.sweeps[0].ranges)[0] == 75.0
    assert abs(np.diff(v.sweeps[1].ranges)[0] - 100.0) < 1e-3


def test_first_cell_nyquist_angles_position():
    v = vol()
    run(v, name="range-to-first-cell", value=300.0)
    assert v.sweeps[0].ranges[0] == 300.0 and np.diff(v.sweeps[0].ranges)[0] == 75.0
    run(v, name="nyquist-velocity", value=23.45)
    assert abs(v.instrument_parameters["nyquist_velocity"]["data"][0] - 23.45) < 1e-4
    assert abs(v.sweeps[1].instrument_parameters["nyquist_velocity"]["data"][0] - 23.45) < 1e-4
    run(v, name="corr-azimuth", value=110)
    assert abs(v.sweeps[0].azimuth[0] - 110.0) < 1e-4 and v.sweeps[0].azimuth.max() < 360
    run(v, name="corr-elevation", value=0.5)
    assert abs(v.sweeps[0].elevation[0] - 1.5) < 1e-5
    run(v, name="diddle-elevation", value=0)
    assert abs(v.sweeps[0].elevation[0] - 178.5) < 1e-4
    run(v, name="latitude", value=47.614567); run(v, name="altitude", value=1.7102)
    assert v.latitude == 47.614567 and abs(v.altitude - 1710.2) < 1e-6


@pytest.mark.parametrize("st,msg", [
    (dict(name="cell-spacing", value=0), "positive"),
    (dict(name="cell-spacing", value="x"), "number"),
    (dict(name="bogus", value=1), "unknown header value"),
    (dict(name="latitude", value=95), "latitude"),
    (dict(name="fixed-angle", value=1, sweeps="0"), None),
])
def test_validation(st, msg):
    with pytest.raises(gr.RecipeError, match=msg or None):
        gr.validate_recipe({"steps": [dict(op="header_value", **st)]})


def test_needs_no_field_and_describes():
    rec = gr.validate_recipe({"steps": [dict(op="header_value", name="cell_spacing", value=150)]})
    assert gr.check_fields(["VE"], rec["steps"]) == ["VE"]
    assert gr.describe_step(rec["steps"][0]).startswith("header_value cell-spacing is 150 m")


def test_dorade_roundtrip_keeps_new_spacing():
    v = vol(1); run(v, name="cell-spacing", value=120.0)
    with tempfile.TemporaryDirectory() as d:
        p = write_dorade(v, d)[0]
        w = load_radar_file(p)
    r = np.asarray(w.sweeps[0].ranges, float)
    assert abs(np.diff(r).mean() - 120.0) < 0.5
