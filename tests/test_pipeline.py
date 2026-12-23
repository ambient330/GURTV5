# SPDX-License-Identifier: GPL-2.0-only
"""Pipeline: stages chain through intermediate folders, fields carry through, bad pipelines are rejected."""
import json, os, shutil, sys, tempfile
import numpy as np
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [H, os.path.join(H, "gui")]
import gurt_cli, gurt_recipe as gr
from gurt_core import load_radar_file, RadarVolume, SweepData

fails = []
def check(n, c, d=""):
    print(("PASS " if c else "FAIL ") + n, "" if c else d)
    if not c: fails.append(n)

tmp = tempfile.mkdtemp()
try:
    exp = os.path.join(H, "examples", "pipeline")
    pl = gr.load_pipeline(os.path.join(exp, "pipeline.json"))
    check("example pipeline loads", [n for n, _ in pl["stages"]] == ["stage1_clean", "adjust"])

    def w(name, d):
        p = os.path.join(tmp, name); json.dump(d, open(p, "w")); return p
    base = {"gurt_recipe": 1, "input": {"glob": "*"}}
    r1 = w("a.json", dict(base, steps=[{"op": "copy", "field": "VE", "out": "VG"}], output={"format": "cfradial"}))
    r2 = w("b.json", dict(base, steps=[{"op": "copy", "field": "VG", "out": "VH"}], output={"format": "cfradial"}))
    p = w("p.json", {"gurt_pipeline": 1, "stages": ["a.json", {"recipe": "b.json", "name": "second"}]})
    check("pipeline loads, relative recipes", len(gr.load_pipeline(p)["stages"]) == 2)
    for bad, why in [({"gurt_pipeline": 1, "stages": []}, "empty"), ({"gurt_pipeline": 1, "stages": ["nope.json"]}, "missing recipe"),
                     ({"stages": ["a.json"]}, "no version")]:
        try:
            gr.load_pipeline(w("bad.json", bad)); check("rejects " + why, False)
        except gr.RecipeError:
            check("rejects " + why, True)

    # a real volume to run through
    from datetime import datetime, timezone
    t0 = datetime(2015, 5, 6, 21, 13, 21, tzinfo=timezone.utc)
    az = np.arange(0.0, 360.0, 6.0); rng = np.arange(2000.0, 8000.0, 150.0)
    V = np.random.RandomState(1).uniform(-20, 20, (az.size, rng.size)).astype("float32")
    vol = RadarVolume(); vol.radar_name = "TEST"; vol.latitude, vol.longitude, vol.altitude = 35.0, -97.0, 300.0
    vol.scan_time = t0; vol.field_names = ["VE"]
    vol.instrument_parameters = {"nyquist_velocity": {"data": np.array([30.0], "float32")}}
    sw = SweepData(); sw.azimuth = az.astype("float32"); sw.elevation = np.full(az.size, 1.0, "float32")
    sw.ranges = rng.astype("float32"); sw.fixed_angle = 1.0; sw.radar_name = "TEST"; sw.scan_time = t0
    sw.instrument_parameters = dict(vol.instrument_parameters)
    sw.fields["VE"] = np.ma.masked_array(V, mask=np.zeros(V.shape, bool))
    vol.sweeps.append(sw)
    from exporters import write_cfradial
    ind = os.path.join(tmp, "in"); os.makedirs(ind)
    write_cfradial(vol, ind)
    out = os.path.join(tmp, "out")
    rc = gurt_cli.main(["pipeline", p, ind, "-o", out])
    check("pipeline exit 0", rc == 0, rc)
    outs = [f for f in os.listdir(out) if f.endswith(".nc")]
    check("final output written, no leftover stages", len(outs) == 1 and not os.path.exists(os.path.join(out, "_stages")), os.listdir(out))
    v = load_radar_file(os.path.join(out, outs[0]))
    check("fields from both stages present", {"VE", "VG", "VH"} <= set(v.field_names), v.field_names)
    out2 = os.path.join(tmp, "out2")
    gurt_cli.main(["pipeline", p, ind, "-o", out2, "--keep"])
    check("--keep keeps stage output", os.path.isdir(os.path.join(out2, "_stages", "01_a")))
    # output.sweeps: which sweeps are written
    check("sweep spec '1-3,5'", gr.parse_sweep_selection("1-3,5") == [0, 1, 2, 4])
    check("sweep spec list", gr.parse_sweep_selection([3, 1]) == [0, 2])
    check("sweep spec all", gr.parse_sweep_selection(None) is None and gr.parse_sweep_selection("all") is None)
    for bad in ("0", "3-1", "x", [1, "a"]):
        try:
            gr.parse_sweep_selection(bad); check(f"rejects sweeps {bad!r}", False)
        except gr.RecipeError:
            check(f"rejects sweeps {bad!r}", True)
    try:
        gr.parse_sweep_selection("4", 2); check("rejects sweep past the end", False)
    except gr.RecipeError:
        check("rejects sweep past the end", True)
    sw2 = SweepData(); sw2.azimuth = az.astype("float32"); sw2.elevation = np.full(az.size, 2.0, "float32")
    sw2.ranges = rng.astype("float32"); sw2.fixed_angle = 2.0; sw2.radar_name = "TEST"; sw2.scan_time = t0
    sw2.instrument_parameters = dict(vol.instrument_parameters)
    sw2.fields["VE"] = np.ma.masked_array(V.copy(), mask=np.zeros(V.shape, bool))
    vol.sweeps.append(sw2)
    ind2 = os.path.join(tmp, "in2"); os.makedirs(ind2); write_cfradial(vol, ind2)
    for fmt, want_n in (("dorade", 1), ("cfradial", 1)):
        rp_ = w(f"s_{fmt}.json", dict(base, steps=[{"op": "copy", "field": "VE", "out": "VG"}], output={"format": fmt, "sweeps": [2]}))
        o_ = os.path.join(tmp, "o_" + fmt)
        gurt_cli.main(["run", rp_, ind2, "-o", o_])
        fs = sorted(os.listdir(o_))
        if fmt == "dorade":
            check("dorade: only the chosen sweep written", len(fs) == 1, fs)
        else:
            vv = load_radar_file(os.path.join(o_, fs[0]))
            check("cfradial: only the chosen sweep written", len(vv.sweeps) == 1 and abs(vv.sweeps[0].fixed_angle - 2.0) < 1e-3, len(vv.sweeps))
    rp_all = w("s_all.json", dict(base, steps=[{"op": "copy", "field": "VE", "out": "VG"}], output={"format": "dorade"}))
    gurt_cli.main(["run", rp_all, ind2, "-o", os.path.join(tmp, "o_all")])
    check("dorade without sweeps: both written", len(os.listdir(os.path.join(tmp, "o_all"))) == 2)
    check("validate accepts a pipeline", gurt_cli.main(["validate", p]) == 0)
finally:
    shutil.rmtree(tmp, ignore_errors=True)
print("ALL PASS" if not fails else "FAILED: %s" % fails)
sys.exit(1 if fails else 0)
