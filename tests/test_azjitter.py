# SPDX-License-Identifier: GPL-2.0-only
"""Sweep-to-sweep azimuth jiggle estimation."""
import os, sys
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from edit import azjitter
from gurt_core import SweepData


def blobs(az_deg, rng_m):
    """A reflectivity field with compact cells (az in true degrees, range in m)."""
    az = np.asarray(az_deg, float)[:, None]; r = np.asarray(rng_m, float)[None, :]
    out = np.full((az.shape[0], r.shape[1]), 5.0)
    for a0, r0, amp in ((40, 8000, 30), (95, 15000, 35), (170, 11000, 28), (250, 20000, 32), (310, 6000, 25), (20, 24000, 30)):
        da = (az - a0 + 180) % 360 - 180
        sig_a = np.degrees(1500.0 / r0)
        out = out + amp * np.exp(-0.5 * (da / sig_a) ** 2 - 0.5 * ((r - r0) / 1200.0) ** 2)
    return out


def sweep(el, cw, err, n=720, seed=0):
    sw = SweepData()
    true = np.arange(n) * 360.0 / n
    if not cw:
        true = true[::-1].copy()
    sw.azimuth = (true + (1 if cw else -1) * err) % 360.0
    sw.elevation = np.full(n, el)
    sw.fixed_angle = el
    sw.ranges = np.arange(500.0, 30000.0, 100.0)
    z = blobs(true, sw.ranges) + np.random.default_rng(seed).normal(0, 0.3, (n, len(sw.ranges)))
    sw.fields = {"DBZ": np.ma.masked_invalid(z.astype("float32"))}
    return sw


def volume(err, n_sw=4):
    return [sweep(0.5 + 1.0 * k, k % 2 == 0, err, seed=k) for k in range(n_sw)]


def test_direction():
    assert azjitter.sweep_direction(sweep(0.5, True, 0.0)) == 1
    assert azjitter.sweep_direction(sweep(0.5, False, 0.0)) == -1


@pytest.mark.parametrize("err", [0.0, 0.3, -0.45])
def test_recovers_error(err):
    r = azjitter.estimate(volume(err), max_shift=1.0, step=0.05)
    assert abs(r["best"] - (-err)) < 0.06, (err, r["best"])
    assert r["cost_best"] <= r["cost_zero"] + 1e-9
    if abs(err) > 0.2:
        assert r["cost_best"] < 0.7 * r["cost_zero"]
    assert not r["at_edge"] and r["field"] == "DBZ" and len(r["pairs"]) == 3


def test_native_matches_numpy():
    vol = volume(0.3, 2)
    a = azjitter.estimate(vol, max_shift=0.6, step=0.1, use_native=True)
    b = azjitter.estimate(vol, max_shift=0.6, step=0.1, use_native=False)
    assert np.allclose(a["cost"], b["cost"], rtol=1e-6, atol=1e-6)
    assert a["pairs"] == b["pairs"]


def test_apply_shift_removes_error():
    vol = volume(0.4)
    r = azjitter.estimate(vol, max_shift=1.0, step=0.05)
    n = azjitter.apply_shift(vol, r["best"])
    assert n == len(vol)
    r2 = azjitter.estimate(vol, max_shift=1.0, step=0.05)
    assert abs(r2["best"]) < 0.06


def test_cannot_estimate_cases():
    same = [sweep(0.5, True, 0.2), sweep(1.5, True, 0.2)]
    with pytest.raises(ValueError, match="same way"):
        azjitter.estimate(same)
    with pytest.raises(ValueError, match="at least two"):
        azjitter.estimate(same[:1])
    far = [sweep(0.5, True, 0.2), sweep(9.5, False, 0.2)]
    with pytest.raises(ValueError, match="within"):
        azjitter.estimate(far)
    with pytest.raises(ValueError, match="field"):
        azjitter.estimate(volume(0.0, 2), field="NOPE")


def _file_volume(err, tmp):
    from datetime import datetime, timezone
    from gurt_core import RadarVolume
    from exporters import write_cfradial
    t0 = datetime(2013, 5, 31, 23, 25, 55, tzinfo=timezone.utc)
    vol = RadarVolume(); vol.radar_name = "TEST"; vol.latitude, vol.longitude, vol.altitude = 35.0, -97.0, 300.0
    vol.scan_time = t0; vol.field_names = ["DBZ"]
    vol.instrument_parameters = {"nyquist_velocity": {"data": np.array([20.0], "float32")}}
    for sw in volume(err, 4):
        sw.azimuth = sw.azimuth.astype("float32"); sw.elevation = sw.elevation.astype("float32")
        sw.ranges = sw.ranges.astype("float32"); sw.radar_name = "TEST"; sw.scan_time = t0
        sw.instrument_parameters = dict(vol.instrument_parameters)
        vol.sweeps.append(sw)
    os.makedirs(tmp, exist_ok=True)
    return write_cfradial(vol, tmp)


def test_cli_estimate_apply_and_plot(tmp_path, capsys):
    import gurt_cli
    tmp = str(tmp_path)
    f = _file_volume(0.35, os.path.join(tmp, "in"))
    out = os.path.join(tmp, "o")
    assert gurt_cli.main(["azjitter", f, "--plot", "--apply", "--format", "cfradial", "--step", "0.05", "-o", out]) == 0
    log = capsys.readouterr().out
    import re
    m = re.search(r"best shift ([+-][\d.]+) deg", log)
    assert m and abs(float(m.group(1)) + 0.35) < 0.07, log
    assert "2 clockwise, 2 counter-clockwise" in log
    names = os.listdir(out)
    assert "azjitter_cost.csv" in names and "azjitter_cost.png" in names and "corrected" in names
    fixed = [os.path.join(out, "corrected", n) for n in os.listdir(os.path.join(out, "corrected"))]
    assert len(fixed) == 1
    assert gurt_cli.main(["azjitter", fixed[0], "-o", os.path.join(tmp, "o2")]) == 0
    m2 = re.search(r"best shift ([+-][\d.]+) deg", capsys.readouterr().out)
    assert abs(float(m2.group(1))) < 0.08
    # a given shift, written as DORADE sweep files
    assert gurt_cli.main(["azjitter", f, "--shift", "-0.35", "--apply", "-o", os.path.join(tmp, "o3")]) == 0
    assert any(os.scandir(os.path.join(tmp, "o3", "corrected")))
    with pytest.raises(SystemExit):
        gurt_cli.main(["azjitter", f, "--shift", "0.1", "-o", os.path.join(tmp, "o4")])


def _single(err_std=0.3, n=360, seed=1):
    rs = np.random.default_rng(seed)
    true = np.arange(n) * 360.0 / n
    e = rs.normal(0, err_std, n)
    sw = SweepData()
    sw.azimuth = true.copy(); sw.elevation = np.full(n, 0.5); sw.fixed_angle = 0.5
    sw.ranges = np.arange(500.0, 30000.0, 60.0)
    sw.fields = {"DBZ": np.ma.masked_invalid(blobs(true + e, sw.ranges).astype("float32"))}
    return sw, e


def test_rays_single_sweep_same_direction_only():
    sw, e = _single()
    est = azjitter.estimate_rays(sw)
    assert np.corrcoef(est, e)[0, 1] > 0.5
    assert np.std(e - est) < np.std(e)


def test_rays_correction_reduces_roughness_and_keeps_shape():
    sw, e = _single()
    import copy
    c = copy.deepcopy(sw)
    r0 = azjitter.roughness(sw)
    azjitter.correct_rays(c, azjitter.estimate_rays(sw))
    assert azjitter.roughness(c) < r0
    assert c.fields["DBZ"].shape == sw.fields["DBZ"].shape


def test_rays_no_regrid_moves_azimuth_only():
    sw, e = _single()
    f0 = np.ma.filled(sw.fields["DBZ"], np.nan).copy()
    off = np.full(len(sw.azimuth), 0.2)
    a0 = np.asarray(sw.azimuth).copy()
    azjitter.correct_rays(sw, off, regrid=False)
    assert np.allclose((np.asarray(sw.azimuth) - a0) % 360, 0.2)
    assert np.array_equal(np.ma.filled(sw.fields["DBZ"], np.nan), f0, equal_nan=True)


def test_frames_recovers_smooth_wobble():
    n = 360
    true = np.arange(n) * 1.0

    def mk(err):
        sw = SweepData()
        sw.azimuth = true.copy(); sw.elevation = np.full(n, 0.5); sw.fixed_angle = 0.5
        sw.ranges = np.arange(500.0, 30000.0, 60.0)
        sw.fields = {"DBZ": np.ma.masked_invalid(blobs(true + err, sw.ranges).astype("float32"))}
        return sw
    e1 = 0.6 * np.sin(np.radians(true * 2)); e2 = -0.4 * np.sin(np.radians(true * 2 + 40))
    off, cen, raw = azjitter.estimate_frames([mk(e1), mk(e2)])
    ref = (e1 + e2) / 2
    assert np.std(off[0] - (e1 - ref)) < 0.5 * np.std(e1 - ref)
    assert np.allclose(off[0] + off[1], 0, atol=1e-6)


def test_frames_needs_two_scans():
    sw, _ = _single()
    with pytest.raises(ValueError):
        azjitter.estimate_frames([sw])


def test_group_frames_splits_by_elevation_and_gap():
    from datetime import datetime, timedelta
    sws = []
    t0 = datetime(2021, 5, 24, 23, 10, 0)
    for k in range(4):                       # two elevations x two scans, then a 3 minute pause, then two more scans
        for el in (2.0, 4.0):
            sw, _ = _single()
            sw.elevation = np.full(len(sw.azimuth), el + 0.03 * k); sw.scan_time = t0 + timedelta(seconds=20 * k + (180 if k >= 2 else 0))
            sws.append(sw)
    groups = azjitter.group_frames(sws, max_gap_s=45.0)
    assert sorted(len(g) for g in groups) == [2, 2, 2, 2]
    assert all(abs(float(np.median(sws[g[0]].elevation)) - float(np.median(sws[g[1]].elevation))) < 0.5 for g in groups)


def test_frames_drift_term_removes_echo_motion():
    n = 360
    true = np.arange(n) * 1.0
    rs = np.random.default_rng(3)

    def mk(err, drift, t):
        sw = SweepData()
        sw.azimuth = true.copy(); sw.elevation = np.full(n, 2.0); sw.fixed_angle = 2.0
        sw.ranges = np.arange(500.0, 30000.0, 60.0); sw.scan_time = float(t)
        sw.fields = {"DBZ": np.ma.masked_invalid(blobs(true + err - drift, sw.ranges).astype("float32"))}
        return sw
    wob = [0.5 * np.sin(np.radians(3 * true + rs.uniform(0, 360))) for _ in range(8)]
    sws = [mk(wob[k], 0.12 * k, 20 * k) for k in range(8)]
    ref = np.array(wob) - np.mean(wob, axis=0)
    off, _, _ = azjitter.estimate_frames(sws, max_shift=3, step=0.1, window_deg=16, gate_stride=3, az_res=0.2)
    off0, _, _ = azjitter.estimate_frames(sws, max_shift=3, step=0.1, window_deg=16, gate_stride=3, az_res=0.2, drift=False)
    assert np.std(np.array(off) - ref) < 0.5 * np.std(np.array(off0) - ref)


def test_progress_bar_draws_and_finishes(capsys):
    import azjitter_cli as c
    p = c.Progress(True)
    p.stage("Test", 4, "steps")
    for i in range(1, 5):
        p.update(i)
    p.finish()
    err = capsys.readouterr().err
    assert "100.0%" in err and "4/4 steps" in err and err.endswith("\n")
    q = c.Progress(False); q.stage("x", 2); q.update(1); q.finish()
    assert capsys.readouterr().err == ""
