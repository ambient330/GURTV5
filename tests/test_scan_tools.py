# SPDX-License-Identifier: GPL-2.0-only
"""filelist, motion, and oban --track / @list."""
import csv, os, sys
import pytest
from datetime import datetime, timezone
import numpy as np
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [H, os.path.join(H, "gui"), os.path.join(H, "tests")]
import gurt_cli, scan_tools as st
from test_oban_cli import _files

T0 = datetime(2013, 5, 31, 23, 25, 55, tzinfo=timezone.utc).timestamp()
RADAR = (35.0, -97.0)


def latlon_for(x_km, y_km):
    """lat/lon whose great-circle position from the radar is (x, y) km (Newton on to_xy_km)."""
    la, lo = RADAR[0] + y_km / 111.2, RADAR[1] + x_km / 91.0
    for _ in range(6):
        x, y = st.to_xy_km([la], [lo], *RADAR)
        ex, ey = x_km - x[0], y_km - y[0]
        x2, y2 = st.to_xy_km([la + 1e-3], [lo], *RADAR); x3, y3 = st.to_xy_km([la], [lo + 1e-3], *RADAR)
        J = np.array([[(x2[0] - x[0]) / 1e-3, (x3[0] - x[0]) / 1e-3], [(y2[0] - y[0]) / 1e-3, (y3[0] - y[0]) / 1e-3]])
        d = np.linalg.solve(J, [ex, ey]); la += d[0]; lo += d[1]
    return la, lo


def write_track(path, times, xs, ys, ids=None):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["File", "Sweep", "UnixEpochTime(s)", "ElevationAng(deg)", "AzimuthAngle(deg)", "Range(m)",
                    "GateLat(deg)", "GateLon(deg)", "TransSpeed(m/s)", "TransDirect(deg)", "Track"])
        for k, (t, x, y) in enumerate(zip(times, xs, ys)):
            la, lo = latlon_for(x, y)
            w.writerow(["a.nc", 0, f"{t:.3f}", 0, 0, 0, f"{la:.6f}", f"{lo:.6f}", 0, 0, (ids[k] if ids else "1")])


def test_filelist_and_at_list(tmp_path):
    tmp = str(tmp_path)
    d = _files(tmp, [14.0, 0.0, 7.0])                    # file names sort in a different order than time? (scan_014 first by time? no)
    open(os.path.join(d, "notes.txt"), "w").write("x")
    by_name = st.list_radar_files(d)
    assert [os.path.basename(p) for p in by_name] == ["scan_000.nc", "scan_007.nc", "scan_014.nc"]
    lst = os.path.join(tmp, "scans.txt")
    assert gurt_cli.main(["filelist", d, "-o", lst, "--times"]) == 0
    txt = open(lst).read().splitlines()
    assert txt[0].startswith("#") and len(txt) == 4 and "\t2013-05-31T" in txt[1]
    assert st.read_file_list(lst) == [os.path.abspath(p) for p in by_name]
    rel = os.path.join(tmp, "rel.txt")
    gurt_cli.main(["filelist", d, "-o", rel, "--relative", "--sort", "time"])
    assert st.read_file_list(rel) == [os.path.abspath(p) for p in by_name]
    assert st.expand_inputs(["@" + lst]) == st.read_file_list(lst)
    assert st.list_radar_files(d, pattern="*007*") == [by_name[1]]


def test_motion_and_track_cli(tmp_path, capsys):
    tmp = str(tmp_path)
    d = _files(tmp, [0.0, 7.0, 14.0], u=(15.0, 0.0))
    ts = T0 + np.arange(-10, 30, 2.0)
    xs, ys = 0.9 + 0.015 * (ts - T0), np.full(len(ts), 1.5)
    trk = os.path.join(tmp, "det.csv"); write_track(trk, ts, xs, ys)
    f0 = os.path.join(d, "scan_000.nc")
    assert gurt_cli.main(["motion", trk, "--radar-file", f0, "-o", os.path.join(tmp, "m.csv")]) == 0
    out = capsys.readouterr().out
    m = st.fit_motion(ts, *st.to_xy_km(*zip(*[latlon_for(x, y) for x, y in zip(xs, ys)]), *RADAR))
    assert abs(m["u"] - 15.0) < 0.5 and abs(m["v"]) < 0.5, m
    assert "--motion 15." in out or "--motion 14.9" in out or "--motion 15" in out
    rows = list(csv.DictReader(open(os.path.join(tmp, "m.csv"))))
    assert len(rows) == len(ts) and abs(float(rows[3]["u_ms"]) - 15.0) < 0.6
    od = os.path.join(tmp, "o")
    for extra in ([], ["--follow"]):
        assert gurt_cli.main(["oban", "@" + os.path.join(tmp, "l.txt") if False else os.path.join(d, "*.nc"), "--field", "VEL",
                              "--track", trk, "--half-km", "0.4", "--dx", "30", "--kappa", "0.0097", "--step", "2",
                              "-o", od] + extra) == 0
        z = np.load(os.path.join(od, "VEL_OBAN.npz"))
        assert z["VEL_OBAN"].shape[0] == 8 and np.isfinite(z["VEL_OBAN"]).sum() > 50
    log = capsys.readouterr().out
    assert "motion from track" in log
    try:
        gurt_cli.main(["motion", trk, "--radar", "35,-97", "--track-id", "9"]); raise AssertionError
    except ValueError as e:
        assert "tracks present" in str(e)


def test_plots_from_cli(tmp_path, capsys):
    tmp = str(tmp_path)
    d = _files(tmp, [0.0, 7.0, 14.0], u=(15.0, 0.0))
    ts = T0 + np.arange(-10, 30, 2.0)
    trk = os.path.join(tmp, "det.csv"); write_track(trk, ts, 0.9 + 0.015 * (ts - T0), np.full(len(ts), 1.5))
    od = os.path.join(tmp, "o")
    base = [os.path.join(d, "*.nc"), "--field", "VEL", "--track", trk, "--half-km", "0.4", "--dx", "30", "--kappa", "0.0097"]
    assert gurt_cli.main(["oban"] + base + ["--step", "2", "--plots", "-o", od]) == 0
    names = sorted(os.listdir(od))
    assert "VEL_OBAN_series.png" in names and "VEL_OBAN_panels.png" in names and "VEL_OBAN_stats.csv" in names
    assert any(n.startswith("VEL_OBAN_map_t") for n in names)
    assert gurt_cli.main(["oban"] + base + ["--validate", "--plots", "-o", od]) == 0
    assert os.path.exists(os.path.join(od, "validate_scan1_scatter.png")) and os.path.exists(os.path.join(od, "validate_scan1_difference.png"))
    op_dir = os.path.join(tmp, "p")
    assert gurt_cli.main(["obanplot", os.path.join(od, "VEL_OBAN.npz"), "--kind", "map,series", "--at", "6", "--track", trk,
                          "--vlim", "-40,40", "--stats", os.path.join(tmp, "s.csv"), "--format", "pdf", "-o", op_dir]) == 0
    got = sorted(os.listdir(op_dir))
    assert got == ["VEL_OBAN_map_t6.0s.pdf", "VEL_OBAN_series.pdf"], got
    assert os.path.getsize(os.path.join(tmp, "s.csv")) > 100
    try:
        gurt_cli.main(["obanplot", os.path.join(od, "VEL_OBAN.npz"), "--kind", "pie"]); raise AssertionError
    except SystemExit as e:
        assert "unknown plot kind" in str(e)


def test_old_stack_radar_option_stats_guard_and_pdf_fallback(tmp_path, capsys):
    tmp = str(tmp_path)
    d = _files(tmp, [0.0, 7.0], u=(15.0, 0.0))
    ts = T0 + np.arange(-10, 20, 2.0)
    trk = os.path.join(tmp, "det.csv"); write_track(trk, ts, 0.9 + 0.015 * (ts - T0), np.full(len(ts), 1.5))
    od = os.path.join(tmp, "o")
    assert gurt_cli.main(["oban", os.path.join(d, "*.nc"), "--field", "VEL", "--center", "1.0,1.5", "--half-km", "0.4",
                          "--dx", "30", "--kappa", "0.0097", "--times", "0,3.5,7", "-o", od]) == 0
    stk = os.path.join(od, "VEL_OBAN.npz")
    z = dict(np.load(stk)); z.pop("attr_radar_lat"); z.pop("attr_radar_lon")               # a stack from an older version
    old = os.path.join(tmp, "old.npz"); np.savez(old, **z)
    for args, msg in ((["--track", trk], "radar position"), (["--stats", old], ".csv")):
        try:
            gurt_cli.main(["obanplot", old, "--kind", "map"] + args + ["-o", os.path.join(tmp, "p")]); raise AssertionError
        except SystemExit as e:
            assert msg in str(e)
    assert os.path.getsize(old) > 0
    assert gurt_cli.main(["obanplot", old, "--kind", "map", "--track", trk, "--radar", "35,-97", "-o", os.path.join(tmp, "p")]) == 0
    import matplotlib.figure as mf
    real = mf.Figure.savefig
    def fake(self, fname, *a, **k):
        if str(fname).endswith(".pdf"):
            raise ModuleNotFoundError("No module named 'matplotlib.backends.backend_pdf'")
        return real(self, fname, *a, **k)
    mf.Figure.savefig = fake
    try:
        assert gurt_cli.main(["obanplot", old, "--kind", "map", "--format", "pdf", "-o", os.path.join(tmp, "q")]) == 0
    finally:
        mf.Figure.savefig = real
    assert [n for n in os.listdir(os.path.join(tmp, "q"))][0].endswith(".png")
    assert "cannot write .pdf" in capsys.readouterr().out


def test_gif_cli(tmp_path):
    from PIL import Image
    tmp = str(tmp_path)
    d = _files(tmp, [0.0, 7.0], u=(15.0, 0.0))
    od = os.path.join(tmp, "o")
    base = [os.path.join(d, "*.nc"), "--field", "VEL", "--center", "1.0,1.5", "--half-km", "0.4", "--dx", "30", "--kappa", "0.0097"]
    assert gurt_cli.main(["oban"] + base + ["--times", "0,2,4,7", "--gif", "-o", od]) == 0
    assert Image.open(os.path.join(od, "VEL_OBAN.gif")).n_frames == 4
    assert gurt_cli.main(["obanplot", os.path.join(od, "VEL_OBAN.npz"), "--kind", "gif", "--fps", "10", "--gif-dpi", "60",
                          "-o", os.path.join(tmp, "g")]) == 0
    im = Image.open(os.path.join(tmp, "g", "VEL_OBAN.gif")); assert im.n_frames == 4 and im.size == (456, 384)


def test_retrieve_and_maxwind_cli(tmp_path, capsys):
    tmp = str(tmp_path)
    d = _files(tmp, [0.0, 7.0, 14.0], u=(15.0, 0.0))
    ts = T0 + np.arange(-10, 30, 2.0)
    trk = os.path.join(tmp, "det.csv"); write_track(trk, ts, 0.9 + 0.015 * (ts - T0), np.full(len(ts), 1.5))
    od = os.path.join(tmp, "o")
    assert gurt_cli.main(["oban", os.path.join(d, "*.nc"), "--field", "VEL", "--track", trk, "--half-km", "0.4", "--dx", "30",
                          "--kappa", "0.0097", "--step", "1", "--retrieve", "tangential", "--maxwind", "2,3", "-o", od]) == 0
    log = capsys.readouterr().out
    names = os.listdir(od)
    for n in ("VEL_OBAN.npz", "WSPD_OBAN.npz", "VT_OBAN.npz", "U_OBAN.npz", "V_OBAN.npz", "VEL_OBAN_maxwind.csv", "WSPD_OBAN_maxwind.csv"):
        assert n in names, (n, names)
    assert "carrying only gates within 1 km" in log and "2-s mean" in log
    rows = list(csv.DictReader(open(os.path.join(od, "VEL_OBAN_maxwind.csv"))))
    assert {r["Kind"] for r in rows} == {"window", "time"}
    # vectors on the map, from the stored U and V stacks (obanplot), and straight from oban --plots (default arrows)
    vp = os.path.join(tmp, "vp")
    assert gurt_cli.main(["obanplot", os.path.join(od, "VEL_OBAN.npz"), "--kind", "map", "--vectors", "barb", "-o", vp]) == 0
    assert any(n.startswith("VEL_OBAN_map") for n in os.listdir(vp))
    assert gurt_cli.main(["obanplot", os.path.join(od, "VEL_OBAN.npz"), "--kind", "map", "--vectors", "arrow",
                          "--vector-spacing", "0.1", "--at", "3", "-o", vp]) == 0
    try:
        gurt_cli.main(["obanplot", os.path.join(od, "VEL_OBAN.npz"), "--kind", "map", "--vectors", "arrow",
                       "--vector-stack", os.path.join(tmp, "nope_U_OBAN.npz"), "-o", vp])
        raise AssertionError("expected an error")
    except SystemExit as e:
        assert "not found" in str(e)
    assert gurt_cli.main(["oban", os.path.join(d, "*.nc"), "--field", "VEL", "--track", trk, "--half-km", "0.4", "--dx", "30",
                          "--kappa", "0.0097", "--step", "2", "--retrieve", "tangential", "--plots", "--vectors", "barb",
                          "-o", os.path.join(tmp, "ov")]) == 0
    assert any(n.startswith("VEL_OBAN_map") for n in os.listdir(os.path.join(tmp, "ov")))
    # the variational retrieval writes the same stacks plus the radial part
    ovv = os.path.join(tmp, "ovv")
    assert gurt_cli.main(["oban", os.path.join(d, "*.nc"), "--field", "VEL", "--track", trk, "--half-km", "0.6", "--dx", "30",
                          "--kappa", "0.0097", "--step", "4", "--retrieve", "variational", "--rmw", "100", "--plots", "-o", ovv]) == 0
    assert "variational retrieval" in capsys.readouterr().out
    for n in ("U_OBAN.npz", "V_OBAN.npz", "VT_OBAN.npz", "VRAD_OBAN.npz", "WSPD_OBAN.npz"):
        assert n in os.listdir(ovv), n
    # --follow-km 0 and the footprint switch are accepted
    assert gurt_cli.main(["oban", os.path.join(d, "*.nc"), "--field", "VEL", "--track", trk, "--half-km", "0.4", "--dx", "30",
                          "--kappa", "0.0097", "--follow-km", "0", "--no-fixed-footprint", "-o", os.path.join(tmp, "o2")]) == 0
    try:
        gurt_cli.main(["oban", os.path.join(d, "*.nc"), "--field", "VEL", "--retrieve", "tangential", "-o", os.path.join(tmp, "o3")])
        raise AssertionError("expected an error")
    except SystemExit as e:
        assert "center" in str(e)


def test_list_without_at_and_wsl_paths(tmp_path):
    import scan_tools
    d = _files(str(tmp_path), [0.0, 7.0], u=(5.0, 0.0))
    lst = os.path.join(str(tmp_path), "scans.txt")
    scan_tools.write_file_list(scan_tools.list_radar_files(d), lst)
    assert scan_tools.expand_inputs([lst]) == scan_tools.expand_inputs(["@" + lst])
    assert scan_tools.fix_path("/mnt/c/users/x/a.csv") in ("/mnt/c/users/x/a.csv", "C:\\users\\x\\a.csv")
    assert scan_tools.fix_path("/home/a") == "/home/a"


def test_maxwind_plot_kind(tmp_path, capsys):
    tmp = str(tmp_path)
    d = _files(tmp, [0.0, 7.0, 14.0], u=(15.0, 0.0))
    ts = T0 + np.arange(-10, 30, 2.0)
    trk = os.path.join(tmp, "det.csv"); write_track(trk, ts, 0.9 + 0.015 * (ts - T0), np.full(len(ts), 1.5))
    od = os.path.join(tmp, "o")
    assert gurt_cli.main(["oban", os.path.join(d, "*.nc"), "--field", "VEL", "--track", trk, "--half-km", "0.4", "--dx", "30",
                          "--kappa", "0.0097", "--step", "1", "-o", od]) == 0
    op = os.path.join(tmp, "p")
    assert gurt_cli.main(["obanplot", os.path.join(od, "VEL_OBAN.npz"), "--kind", "maxwind", "-o", op]) == 0
    assert gurt_cli.main(["obanplot", "--kind", "maxwind", "--maxwind-csv", os.path.join(od, "VEL_OBAN_maxwind.csv"), "-o", op]) == 0
    names = sorted(os.listdir(op))
    assert "VEL_OBAN_maxwind.png" in names and len(names) == 1 or "VEL_OBAN_maxwind.png" in names
    assert all(os.path.getsize(os.path.join(op, n)) > 5000 for n in names)
    try:
        gurt_cli.main(["obanplot", "--kind", "maxwind", "-o", op]); raise AssertionError("expected an error")
    except SystemExit as e:
        assert "stack" in str(e)


def test_maxwind_csv_as_first_argument(tmp_path):
    tmp = str(tmp_path)
    c = os.path.join(tmp, "VE_OBAN_maxwind.csv")
    with open(c, "w") as f:
        f.write("Kind,Window(s),Time(s),Max(m/s),x(km),y(km),Samples\nwindow,0,2.0,30.0,1.0,1.0,1\n")
        for i in range(5):
            f.write(f"time,0,{i}.0,{20 + i},1.0,1.0,1\n")
    assert gurt_cli.main(["obanplot", c, "--kind", "maxwind", "-o", os.path.join(tmp, "p")]) == 0
    assert "VE_OBAN_maxwind.png" in os.listdir(os.path.join(tmp, "p"))
    try:
        gurt_cli.main(["obanplot", c, "--kind", "map", "-o", os.path.join(tmp, "p2")]); raise AssertionError("expected an error")
    except SystemExit as e:
        assert "CSV" in str(e)


def test_paper_mode(tmp_path, capsys):
    from edit import oban
    from gurt_core import load_radar_file
    tmp = str(tmp_path)
    d = _files(tmp, [0.0, 2.0, 4.0], u=(15.0, 0.0))
    od = os.path.join(tmp, "o")
    args = ["oban", os.path.join(d, "*.nc"), "--field", "VEL", "--center", "1.0,1.5", "--half-km", "0.4", "--dx", "30",
            "--kappa", "0.0097"]
    assert gurt_cli.main(args + ["--paper", "-o", od]) == 0
    log = capsys.readouterr().out
    assert "paper mode" in log and "raw_max" in log and "obj_max" in log
    st = np.load(os.path.join(od, "VEL_OBAN.npz"), allow_pickle=False)
    assert list(np.round(st["time_s"], 3)) == [1.0, 3.0]
    # the mean of two consecutive single-scan analyzes, nothing else
    files = sorted(os.listdir(d))
    sc = [(load_radar_file(os.path.join(d, f)).sweeps[0], t) for f, t in zip(files, [0.0, 2.0, 4.0])]
    pm = oban.scan_means(sc, "VEL", 2, method="barnes", kappa=0.0097, gamma=0.3, npass=2, minsum=0.0, mincount=1, dx_m=30,
                         center_km=(1.0, 1.5), half_km=0.4)
    ref = 0.5 * (pm["singles"][0] + pm["singles"][1])
    ok = np.isfinite(ref)
    assert ok.sum() > 100 and np.allclose(pm["zs"][0][ok], ref[ok])
    assert gurt_cli.main(args + ["--paper", "3", "-o", os.path.join(tmp, "o3")]) == 0
    try:
        gurt_cli.main(args + ["--paper", "9", "-o", os.path.join(tmp, "o9")]); raise AssertionError("expected an error")
    except SystemExit as e:
        assert "cannot average" in str(e)


def test_mask_option(tmp_path, capsys):
    import oban_cli
    from gurt_core import load_radar_file
    d = _files(str(tmp_path), [0.0])
    sw = load_radar_file(os.path.join(d, "scan_000.nc")).sweeps[0]
    sw.fields["NCP"] = np.ma.masked_invalid(np.where(np.arange(sw.fields["VEL"].shape[0])[:, None] % 2 == 0, 0.1, 0.9)
                                            * np.ones(sw.fields["VEL"].shape))
    n0 = np.ma.asarray(sw.fields["VEL"]).count()
    oban_cli._apply_mask(sw, "VEL", "NCP<0.2")
    n1 = np.ma.asarray(sw.fields["VEL"]).count()
    assert 0.4 * n0 < n1 < 0.6 * n0
    with pytest.raises(SystemExit, match="write it like"):
        oban_cli._apply_mask(sw, "VEL", "NCP is bad")
    with pytest.raises(SystemExit, match="no field"):
        oban_cli._apply_mask(sw, "VEL", "NOPE>1")


def test_paper_gap_and_ignored_options(tmp_path, capsys):
    tmp = str(tmp_path)
    d = _files(tmp, [0.0, 2.0, 28.0, 30.0, 55.0])
    args = ["oban", os.path.join(d, "*.nc"), "--field", "VEL", "--center", "1.0,1.5", "--half-km", "0.4", "--dx", "30", "--kappa", "0.0097"]
    assert gurt_cli.main(args + ["--paper", "2", "--step", "0.5", "--motion", "10,0", "-o", os.path.join(tmp, "o")]) == 0
    log = capsys.readouterr().out
    assert "ignored in paper mode: --motion, --step" in log and "2 group(s)" in log
    st = np.load(os.path.join(tmp, "o", "VEL_OBAN.npz"), allow_pickle=False)
    assert list(np.round(st["time_s"], 3)) == [1.0, 29.0]
    assert "no 1-s" not in log and "-s mean" not in log
    with pytest.raises(SystemExit, match="within"):
        gurt_cli.main(args + ["--paper", "3", "-o", os.path.join(tmp, "o3")])
