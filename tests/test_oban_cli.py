# SPDX-License-Identifier: GPL-2.0-only
"""oban recipe op and `gurt_cli oban` on real files (CfRadial written by GURT)."""
import os, sys, tempfile
from datetime import datetime, timedelta, timezone
import numpy as np
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [H, os.path.join(H, "gui"), os.path.join(H, "tests")]
import gurt_cli, gurt_recipe as gr
from gurt_core import RadarVolume
from exporters import write_cfradial
from test_oban import make_sweep


def _volume(t, cx, cy):
    t0 = datetime(2013, 5, 31, 23, 25, 55, tzinfo=timezone.utc) + timedelta(seconds=t)
    vol = RadarVolume(); vol.radar_name = "TEST"; vol.latitude, vol.longitude, vol.altitude = 35.0, -97.0, 300.0
    vol.scan_time = t0; vol.field_names = ["VEL"]
    vol.instrument_parameters = {"nyquist_velocity": {"data": np.array([90.0], "float32")}}
    sw = make_sweep(cx, cy)
    sw.azimuth = sw.azimuth.astype("float32"); sw.elevation = sw.elevation.astype("float32")
    sw.ranges = sw.ranges.astype("float32"); sw.fixed_angle = 0.0; sw.radar_name = "TEST"; sw.scan_time = t0
    sw.instrument_parameters = dict(vol.instrument_parameters)
    vol.sweeps.append(sw)
    return vol


def _files(tmp, times, u=(15.0, 0.0)):
    d = os.path.join(tmp, "in"); os.makedirs(d, exist_ok=True)
    for t in times:
        v = _volume(t, 900.0 + u[0] * t, 1500.0 + u[1] * t)
        sub = os.path.join(tmp, f"w{int(t)}"); os.makedirs(sub)
        p = write_cfradial(v, sub)
        os.replace(p, os.path.join(d, f"scan_{int(t):03d}.nc"))
    return d


def test_recipe_oban_op(tmp_path):
    tmp = str(tmp_path)
    d = _files(tmp, [0.0])
    rec = gr.validate_recipe({"steps": [{"op": "oban", "field": "VEL", "kappa_km2": 0.0097, "dx_m": 25,
                                         "center_km": [0.9, 1.5], "half_km": 0.5, "grid_out": os.path.join(tmp, "g")}],
                              "output": {"format": "cfradial"}})
    assert gr.step_out_name(rec["steps"][0]) == "VEL_OBAN"
    out = gr.process_file(os.path.join(d, "scan_000.nc"), rec, os.path.join(tmp, "o"))
    from gurt_core import load_radar_file
    v = load_radar_file(out["output"])
    assert "VEL_OBAN" in v.sweeps[0].fields and "VEL" in v.sweeps[0].fields
    a = v.sweeps[0].fields["VEL_OBAN"]
    assert (~np.ma.getmaskarray(a)).sum() > 300 and abs(float(a.max())) < 70
    assert any(f.endswith(".npz") for f in os.listdir(os.path.join(tmp, "g")))
    for bad in ({"method": "x"}, {"passes": 0}, {"center_km": [1, 2]}, {"kappa_km2": -1}):
        try:
            gr.validate_recipe({"steps": [dict({"op": "oban", "field": "VEL"}, **bad)]}); raise AssertionError(bad)
        except gr.RecipeError:
            pass


def test_cli_series(tmp_path, capsys):
    tmp = str(tmp_path)
    d = _files(tmp, [0.0, 7.0, 14.0])
    base = [os.path.join(d, "*.nc"), "--field", "VEL", "--center", "1.05,1.5", "--half-km", "0.4", "--dx", "30",
            "--kappa", "0.0097", "--motion", "15,0"]
    assert gurt_cli.main(["oban"] + base + ["--validate"]) == 0
    out = capsys.readouterr().out
    assert "rmse" in out and "persist" in out
    od = os.path.join(tmp, "o")
    assert gurt_cli.main(["oban"] + base + ["--step", "2", "-o", od]) == 0
    z = np.load(os.path.join(od, "VEL_OBAN.npz"))
    assert list(z["time_s"]) == [0, 2, 4, 6, 8, 10, 12, 14]
    assert z["VEL_OBAN"].shape[0] == 8 and np.isfinite(z["VEL_OBAN"]).any()
    assert gurt_cli.main(["oban"] + base + ["--step", "2", "--window", "2", "-o", od, "--format", "nc"]) == 0
    assert os.path.exists(os.path.join(od, "VEL_OBAN.nc"))
    try:
        gurt_cli.main(["oban"] + base + ["--times", "20", "-o", od]); raise AssertionError("extrapolated")
    except ValueError as e:
        assert "extrapolation" in str(e)
