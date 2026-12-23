# SPDX-License-Identifier: GPL-2.0-only
"""The OPAWS adapter (edit/opaws_backend.py): file preparation, input files, errors; the full run needs your OPAWS build."""
import os, struct, sys
import numpy as np
import pytest
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [H, os.path.join(H, "gui"), os.path.join(H, "tests")]
import gurt_cli
from edit import opaws_backend as ob
from exporters import write_dorade
from test_oban_cli import _volume, _files
from test_dualdop import _radar2_files, _truth


def _blocks(path):
    b = open(path, "rb").read(); out = []; p = 0
    while p + 8 <= len(b):
        n = struct.unpack("<i", b[p + 4:p + 8])[0]
        out.append((b[p:p + 4], n, b[p:p + n])); p += n
    return out, p == len(b)


def test_dorade_conversion_gives_the_old_little_endian_layout(tmp_path):
    vol = _volume(0.0, 900.0, 1500.0)
    src = write_dorade(vol, str(tmp_path), [0], fields=["VEL"])[0]
    dst = str(tmp_path / "le.swp")
    assert ob.to_opaws_dorade(src, dst) > 100                       # one RDAT per ray
    blocks, whole = _blocks(dst)
    assert whole and blocks[-1][0] == b"NULL"
    kinds = [k for k, _, _ in blocks]
    assert [k for k in kinds if k not in (b"RYIB", b"RDAT", b"ASIB")] [:7] == [b"COMM", b"SSWB", b"VOLD", b"RADD", b"CFAC", b"PARM", b"CELV"] or \
        kinds.index(b"RADD") < kinds.index(b"CFAC") < kinds.index(b"PARM") < kinds.index(b"CELV") < kinds.index(b"SWIB")
    sizes = {k: n for k, n, _ in blocks}
    assert sizes[b"RADD"] == 144 and sizes[b"PARM"] == 104 and sizes[b"CFAC"] == 72
    celv = next(bl for k, _, bl in blocks if k == b"CELV")
    ng = struct.unpack("<i", celv[8:12])[0]
    gates = np.frombuffer(celv[12:12 + 4 * ng], "<f4")
    sw = vol.sweeps[0]
    assert ng == len(sw.range_m) if hasattr(sw, "range_m") else ng > 10
    assert np.all(np.diff(gates) > 0)
    # converting a file that is already little-endian leaves it alone
    again = str(tmp_path / "again.swp")
    assert ob.to_opaws_dorade(dst, again) == 0 and open(dst, "rb").read() == open(again, "rb").read()
    with pytest.raises(ob.OpawsError):
        open(tmp_path / "junk", "wb").write(b"not a dorade file at all")
        ob.to_opaws_dorade(str(tmp_path / "junk"), str(tmp_path / "x"))


def test_input_files_have_the_lines_oban_and_dualdop_read():
    import datetime as dt
    t = dt.datetime(2016, 5, 9, 21, 59, 33, tzinfo=dt.timezone.utc)
    s = ob._obin_text((-96.9674, 34.5908, 0.352), (-96.9674, 34.5908, 0.352), (-4.2, -4.3, 0.05, 0.05, 101, 101), 0.09, t,
                      (8.6, 1.7), "VE-edit", "DBMHC", 0.012, 0.01, 0.3, 2, 1.0, 5, 0.3, "r1.swp", "r1").split("\n")
    assert s[3] == "101 101 1" and s[5] == "-4.20000 -4.30000 0.0900" and s[6] == "2016 05 09 21 59 33" and s[7] == "8.600 1.700"
    assert s[9:11] == ["'VE-edit'", "'DBMHC'"] and s[-5] == "1" and s[-4] == "'r1.swp'" or "'r1.swp'" in s
    assert "'r1.nc'" in s and s[11] == "2"                          # output format list: two fields, then the smoothing
    d = ob._dual_text("../r1/r1.nc", "../r2/r2.nc", "VE-edit", "DBMHC", 1, 30.0, 50.0).split("\n")
    assert d[1:3] == ["'../r1/r1.nc'", "'../r2/r2.nc'"] and d[-5:-1] == ["1", "1", "30.0", "50.0"]


def test_finding_the_programs(tmp_path, monkeypatch):
    monkeypatch.delenv("OPAWS_DIR", raising=False)
    with pytest.raises(ob.OpawsError, match="--opaws-dir"):
        ob.find_executables(None)
    with pytest.raises(ob.OpawsError, match="no executable `oban`"):
        ob.find_executables(str(tmp_path))
    for n in ("oban", "dualdop"):
        p = tmp_path / n; p.write_text("#!/bin/sh\n"); p.chmod(0o755)
    monkeypatch.setattr(ob.shutil, "which", lambda n: None)
    with pytest.raises(ob.OpawsError, match="ncgen"):
        ob.find_executables(str(tmp_path))
    monkeypatch.setattr(ob.shutil, "which", lambda n: "/usr/bin/ncgen")
    monkeypatch.setenv("OPAWS_DIR", str(tmp_path))
    assert [os.path.basename(x) for x in ob.find_executables(None)] == ["oban", "dualdop"]


def test_level_choice_favors_the_radar_with_less_data():
    rng = np.random.default_rng(1)
    grid = (-1.0, -1.0, 0.05, 0.05, 41, 41)
    def gates(n, h):
        return rng.uniform(-1, 1, n), rng.uniform(-1, 1, n), np.full(n, h)
    g1 = gates(60000, 0.02)                                         # dense, low beam
    g2 = gates(5000, 0.09)                                          # sparse, higher beam
    z, vsp = ob.auto_level(g1, g2, grid, 0.01, 0.01)
    assert 0.02 <= z <= 0.09 and vsp >= 0.01
    with pytest.raises(ob.OpawsError):
        ob.auto_level((np.zeros(0),) * 3, g2, grid, 0.01, 0.01)


def test_cli_messages(tmp_path, monkeypatch):
    monkeypatch.delenv("OPAWS_DIR", raising=False)
    tmp = str(tmp_path)
    d1 = _files(tmp, [0.0, 7.0, 14.0]); d2 = _radar2_files(tmp, [0.0, 7.0, 14.0], 3.0, 0.0)
    base = ["oban", os.path.join(d1, "*.nc"), "--field", "VEL", "--center", "1.05,1.5", "--half-km", "0.4", "--dx", "30",
            "--step", "7", "-o", os.path.join(tmp, "o")]
    with pytest.raises(SystemExit, match="--radar2"):
        gurt_cli.main(base + ["--retrieve", "opaws"])
    with pytest.raises(SystemExit, match="OPAWS: OPAWS is not set up"):
        gurt_cli.main(base + ["--retrieve", "opaws", "--radar2", os.path.join(d2, "*.nc")])


@pytest.mark.skipif(not os.environ.get("OPAWS_DIR"), reason="set OPAWS_DIR to a folder with your compiled oban and dualdop")
def test_full_run_against_the_real_programs(tmp_path):
    tmp = str(tmp_path)
    d1 = _files(tmp, [0.0, 7.0, 14.0]); d2 = _radar2_files(tmp, [0.0, 7.0, 14.0], 3.0, 0.0)
    od = os.path.join(tmp, "o")
    assert gurt_cli.main(["oban", os.path.join(d1, "*.nc"), "--radar2", os.path.join(d2, "*.nc"), "--retrieve", "opaws", "--field", "VEL",
                          "--center", "1.05,1.5", "--half-km", "0.4", "--dx", "30", "--motion", "15,0", "--step", "7",
                          "--opaws-z", "0.0", "--opaws-vsp", "0.05", "--kappa", "0.0097", "--opaws-keep", os.path.join(tmp, "keep"),
                          "-o", od]) == 0
    assert os.path.exists(os.path.join(tmp, "keep", "t000", "dd", "dual.nc"))
    U = np.load(os.path.join(od, "U_OBAN.npz")); V = np.load(os.path.join(od, "V_OBAN.npz"))
    X, Y = np.meshgrid(U["x_km"], U["y_km"])
    tu, tv = _truth(1000 * X, 1000 * Y, 900.0, 1500.0)
    z, w = U["U_OBAN"][0], V["V_OBAN"][0]
    near = np.isfinite(z) & (np.hypot(X - 0.9, Y - 1.5) < 0.3)
    assert near.sum() > 50
    assert np.sqrt(np.mean((z[near] - tu[near]) ** 2 + (w[near] - tv[near]) ** 2)) < 15.0
    assert os.path.exists(os.path.join(od, "VORT_OBAN.npz"))
