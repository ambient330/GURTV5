# SPDX-License-Identifier: GPL-2.0-only
"""Dual-Doppler quality control: pairing, --max-dt, speed cap, despike, peak radius, --field2."""
import os, sys, csv
import numpy as np
import pytest
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [H, os.path.join(H, "gui"), os.path.join(H, "tests")]
import gurt_cli
from edit import dualqc
from test_dualdop import _radar2_files


def _res(speeds):
    return [{"u": np.array(s, float), "v": np.zeros_like(s, float), "speed": np.array(s, float),
             "vt": np.array(s, float), "vrad": np.zeros_like(s, float)} for s in speeds]


def test_pair_and_keep_targets():
    ts1, ts2 = [0.0, 16.0, 32.0, 48.0], [2.0, 17.0, 40.0]
    assert dualqc.pair_targets(ts1, ts2, 3.0) == [0.0, 16.0]
    assert dualqc.pair_targets(ts1, ts2, 9.0) == [0.0, 16.0, 32.0, 48.0]
    assert dualqc.keep_targets([0.0, 8.0, 16.0, 40.0], ts1, ts2, 3.0) == [0.0, 16.0]
    assert dualqc.nearest_dt(30.0, ts2) == 10.0


def test_cap_speed():
    r = _res([[10.0, 160.0, np.nan], [50.0, 60.0, 170.0]])
    assert dualqc.cap_speed(r, 150.0) == 2
    assert np.isnan(r[0]["u"][1]) and np.isnan(r[1]["vt"][2]) and r[1]["speed"][1] == 60.0


def test_despike_removes_a_one_frame_jump_and_keeps_a_steady_wind():
    steady = [[60.0, 61.0]] * 7
    r = _res(steady)
    assert dualqc.despike(r, 20.0, 5) == 0
    spiky = [[60.0, 60.0]] * 7
    spiky[3] = [190.0, 60.0]
    r = _res(spiky)
    assert dualqc.despike(r, 20.0, 5) == 1
    assert np.isnan(r[3]["speed"][0]) and r[3]["speed"][1] == 60.0 and r[2]["speed"][0] == 60.0
    assert dualqc.despike(_res([[1.0], [2.0]]), 5.0, 5) == 0          # needs three times


def test_within_radius():
    z = np.ones((5, 5)); xs = ys = np.arange(5.0)
    out = dualqc.within_radius(z, xs, ys, (2.0, 2.0), 1.0)
    assert np.isfinite(out).sum() == 5 and np.isfinite(out[2, 2])


def _run(tmp_path, extra, times1=(0.0, 7.0, 14.0), times2=(0.0, 7.0, 14.0)):
    from test_oban_cli import _files
    tmp = str(tmp_path)
    d1 = _files(tmp, list(times1))
    d2 = _radar2_files(tmp, list(times2), 3.0, 0.0)
    od = os.path.join(tmp, "o")
    args = ["oban", os.path.join(d1, "*.nc"), "--radar2", os.path.join(d2, "*.nc"), "--field", "VEL", "--center", "1.05,1.5",
            "--half-km", "0.4", "--dx", "30", "--kappa", "0.0097", "--motion", "15,0", "-o", od] + extra
    return args, od


def test_cli_pairs_and_diagnostics(tmp_path, capsys):
    args, od = _run(tmp_path, ["--pairs"], times2=(0.0, 7.0, 14.0))
    assert gurt_cli.main(args) == 0
    log = capsys.readouterr().out
    assert "--pairs: 3 of 3" in log
    rows = list(csv.DictReader(open(os.path.join(od, "DUALDOP_pairs.csv"))))
    assert len(rows) == 3 and float(rows[0]["Coverage(%)"]) > 20 and float(rows[1]["dt_radar2(s)"]) == 0.0
    assert np.load(os.path.join(od, "WSPD_OBAN.npz"))["WSPD_OBAN"].shape[0] == 3


def test_cli_max_dt_drops_times_and_pairs_skip_unpaired(tmp_path, capsys):
    args, od = _run(tmp_path, ["--times", "0,3.5,7", "--max-dt", "1"])
    assert gurt_cli.main(args) == 0
    assert "--max-dt: 2 of 3" in capsys.readouterr().out
    assert np.load(os.path.join(od, "WSPD_OBAN.npz"))["WSPD_OBAN"].shape[0] == 2
    # radar 2 only scanned at 0 and 7: with --pairs radar-1 scan 14 has no partner within 5 s
    args, od = _run(tmp_path / "b", ["--pairs"], times2=(0.0, 7.0, 40.0))
    from test_oban_cli import _files
    assert gurt_cli.main(args) == 0
    assert "--pairs: 2 of 3" in capsys.readouterr().out


def test_cli_speed_cap_peak_radius_and_errors(tmp_path, capsys):
    args, od = _run(tmp_path, ["--times", "7", "--max-speed", "30", "--peak-radius", "0.3"])
    assert gurt_cli.main(args) == 0
    log = capsys.readouterr().out
    assert "--max-speed 30" in log and "within 0.3 km" in log
    assert np.nanmax(np.load(os.path.join(od, "WSPD_OBAN.npz"))["WSPD_OBAN"]) <= 30.0 + 1e-6
    a2, _ = _run(tmp_path / "c", [])
    for bad, msg in ((["--despike-frames", "2"], "at least 3"),):
        with pytest.raises(SystemExit) as e:
            gurt_cli.main(a2 + bad)
        assert msg in str(e.value)
    solo = ["oban", a2[1], "--field", "VEL", "--center", "1,1.5", "--half-km", "0.4"]
    for bad, msg in ((["--pairs"], "go with --radar2"), (["--max-speed", "50"], "go with --retrieve")):
        with pytest.raises(SystemExit) as e:
            gurt_cli.main(solo + bad)
        assert msg in str(e.value)


def test_cli_despike_series(tmp_path, capsys):
    args, od = _run(tmp_path, ["--times", "0,3.5,7,10.5,14", "--despike", "25"])
    assert gurt_cli.main(args) == 0
    assert "--despike 25" in capsys.readouterr().out


def test_field2_missing_field_message(tmp_path):
    args, od = _run(tmp_path, ["--field2", "NOPE"])
    with pytest.raises(SystemExit) as e:
        gurt_cli.main(args)
    assert "NOPE" in str(e.value)
