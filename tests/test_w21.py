# SPDX-License-Identifier: GPL-2.0-only
"""Wurman 2021 aspect factor / Vgmax, per-scan fitted RMW, swath Vgmax product, tormodel use_fit.
Run from GURTv4/:  python tests/test_w21.py"""
import os, sys, types
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "gui")]
os.environ.setdefault("GURT_NO_NATIVE", "1")
import dreader_detect as dd
import dreader_modes as dm

fails = 0
def check(name, ok, extra=""):
    global fails
    fails += 0 if ok else 1
    print(("PASS " if ok else "FAIL ") + name, extra if not ok else "")

# aspect factor: ~1 when well resolved, exactly capped at 1.086 when the beam is wide
check("aspect small beam ~1", abs(dm.aspect_ratio_correction_w21(1.0, 10.0, 5.0) - 1.0 / (1 - 0.48 * 0.1745 / 5.0)) < 1e-4)
check("aspect capped 1.086", dm.aspect_ratio_correction_w21(1.0, 40.0, 0.5) == 1.086)
check("aspect never above cap", all(dm.aspect_ratio_correction_w21(1.0, 20.0, d) <= 1.086 for d in np.linspace(0.05, 10, 60)))
check("aspect invalid -> 1", dm.aspect_ratio_correction_w21(0, 10, 1) == 1.0)
# Vgmax
check("vgmax folded", abs(dm.vgmax_w21(60, 10, 180, True) - 60) < 1e-9 and abs(dm.vgmax_w21(60, 10, 90, True) - 70) < 1e-9)
check("vgmax literal", abs(dm.vgmax_w21(60, 10, 180, False) - 80) < 1e-9)
w = dm.w21_block(-50, 60, 1.0, 10.0, 5.0, 0.0, 10.0, 90.0, True)
check("w21_block", abs(w["vgmax"] - (60 * w["aspect_corr"] + 10)) < 1e-9 and abs(w["theta_deg"] - 90) < 1e-9, str(w))

# patch result carries the Wurman column
az = np.arange(0.0, 360.0, 0.5); rng = np.arange(2.0, 40.0, 0.25)
X = np.outer(np.sin(np.radians(az)), rng); Y = np.outer(np.cos(np.radians(az)), rng)
def vortex(diam_m, vmax, noise=0.0, seed=0, yc=20.0):
    dx, dy = X, Y - yc
    r = np.hypot(dx, dy) * 1000.0
    R = diam_m / 2.0
    vt = np.where(r < R, vmax * r / R, vmax * R / np.maximum(r, 1.0))
    vt = np.where(r > 4 * R, 0.0, vt)
    vr = vt * (-dy * X + dx * Y) / np.maximum(np.hypot(dx, dy), 1e-6) / np.maximum(np.hypot(X, Y), 1e-6)
    return vr + np.random.RandomState(seed).normal(0, noise, vr.shape)
V = vortex(800, 50)
p = dm.compute_dreader_patch(V, az, rng, (0.0, 20.0), 0.8, 1.0, 1.0, 12.0, 90.0)
check("patch has w21 + wurman column", p is not None and "w21" in p and "wurman" in p["largest"]
      and p["largest"]["wurman"] >= p["largest"]["adjusted"] - 1e-9, str(p and p.get("w21")))

# fitted RMW is steadier than half the raw chord, and near the truth
def sweep(V):
    return types.SimpleNamespace(azimuth=az, ranges=rng * 1000.0, elevation=np.full(az.size, 0.5), fixed_angle=0.5,
                                 fields={"VEL": V}, scan_time=None, ray_time=None)
box = (-4.0, 4.0, 16.0, 24.0)
rm, ch = [], []
for s in range(12):
    d = dd.detect_in_box(sweep(vortex(600, 45, noise=4.0, seed=s)), "VEL", box, 37.0, -88.0, polarity="Either", min_azshear=0.005)
    if d is not None and "rmw_m" in d:
        rm.append(d["rmw_m"]); ch.append(d["diameter_m"] / 2.0)
check("fit produced", len(rm) >= 10, str(len(rm)))
check("fitted RMW near truth (300 m)", abs(np.mean(rm) - 300.0) < 90.0, f"{np.mean(rm):.0f}")
check("fitted RMW scatter under 15% with 4 m/s noise", np.std(rm) < 0.15 * np.mean(rm), f"{np.std(rm):.1f} (raw half-chord {np.std(ch):.1f}, gate-quantized)")

# the detection's fit IS the axisymmetric patch fit: same center + radius -> same extremes, diameter, RMW
for seed, (dm_, vm_, ns_) in enumerate([(800, 50, 0.0), (600, 45, 4.0), (1200, 60, 3.0)]):
    Vn = vortex(dm_, vm_, noise=ns_, seed=seed)
    dn = dd.detect_in_box(sweep(Vn), "VEL", box, 37.0, -88.0, polarity="Either", min_azshear=0.005)
    pt = dm.compute_dreader_patch(Vn, az, rng, (dn["x_km"], dn["y_km"]), dd.FIT_RADIUS_KM, 1.0, 1.0, 0.0, 0.0)
    check(f"detect fit == axisymmetric patch (diam {dm_} m, noise {ns_})",
          pt is not None and abs(dn["fit_diam_m"] - pt["diam_km"] * 1000.0) < 1e-6
          and abs(dn["rmw_m"] - 500.0 * pt["diam_km"]) < 1e-6
          and abs(dn["ext_min"] - pt["min"]["v"]) < 1e-9 and abs(dn["ext_max"] - pt["max"]["v"]) < 1e-9,
          f"{dn['fit_diam_m']:.1f} vs {pt and pt['diam_km'] * 1000:.1f}")
    mid = (0.5 * (pt["min"]["x"] + pt["max"]["x"]), 0.5 * (pt["min"]["y"] + pt["max"]["y"]))
    check("detect fit center == patch circle center", abs(dn["fit_x_km"] - mid[0]) < 1e-9 and abs(dn["fit_y_km"] - mid[1]) < 1e-9)
dd.FIT_RADIUS_KM = 0.3
d_small = dd.detect_in_box(sweep(vortex(800, 50)), "VEL", box, 37.0, -88.0, polarity="Either", min_azshear=0.005)
dd.FIT_RADIUS_KM = 1.0
check("fit radius setting is honored", d_small is None or d_small["fit_diam_m"] <= 2 * 300.0 + 1e-6, str(d_small and d_small["fit_diam_m"]))

# finalize + swath product
d0 = dd.detect_in_box(sweep(vortex(800, 50)), "VEL", box, 37.0, -88.0, polarity="Either", min_azshear=0.005)
d1 = dict(d0); d1["time"] = d0["time"] + 60.0
d0.update(trans_speed=12.0, trans_dir=90.0); d1.update(trans_speed=12.0, trans_dir=90.0)
dd.finalize_vgmax([d0, d1], 1.0)
check("AR = 2RMW / beam width", abs(d0["ar"] - d0["fit_diam_m"] / (d0["range_m"] * np.deg2rad(1.0))) < 1e-6, str(d0.get("ar")))
check("finalize fields", all(k in d0 for k in ("rmw_m", "w21_ar", "dv_adj", "vda", "vp", "theta_deg", "vgmax")) and d0["vgmax"] >= d0["vda"])
sw = dd.WindSwath(37.0, -88.0, 200.0)
sw.add(sweep(vortex(800, 50)), "VEL", box, 37.0, -88.0, det=d0)
gv, gm = sw.grid(100.0, "vgmax"), sw.grid(100.0, "velmag")
check("swath vgmax >= velmag everywhere, higher at the peak",
      np.nanmax(gv["M"]) > np.nanmax(gm["M"]) and np.all((gv["M"] >= gm["M"] - 1e-9) | np.isnan(gv["M"])), f"{np.nanmax(gv['M']):.1f} {np.nanmax(gm['M']):.1f}")
sw2 = dd.WindSwath(37.0, -88.0, 200.0); sw2.add(sweep(vortex(800, 50)), "VEL", box, 37.0, -88.0)
check("no detection -> plain |V|", np.nanmax(sw2.grid(100.0, "vgmax")["M"]) == np.nanmax(gm["M"]))

# CSV columns
import tempfile
f = os.path.join(tempfile.mkdtemp(), "d.csv")
dd.detections_to_csv([d0, d1], f, [1, 1])
hdr = open(f).readline()
check("csv has Vgmax / FitRMW", "Vgmax(m/s)" in hdr and "FitRMW(m)" in hdr)

# tormodel export uses the fit
import tormodel as TM
def mk(t, lat, lon):
    return dict(time=1.6e9 + t, lat=lat, lon=lon, diameter_m=900.0, delta_v=80.0, rmw_m=250.0, dv_adj=100.0)
dets = [mk(60 * i, 37.2 + 0.001 * i, -88.0) for i in range(6)]
radar = {"name": "R", "lat": 37.0, "lon": -88.0, "elev": 0.0}
t_fit, _ = TM.params_from_track(dets, radar, smooth_s=0, use_fit=True)
t_raw, _ = TM.params_from_track(dets, radar, smooth_s=0, use_fit=False)
check("use_fit changes the parameter file", t_fit != t_raw and "250" in t_fit and "450" in t_raw, "")
print("ALL PASSED" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
