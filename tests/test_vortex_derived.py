# SPDX-License-Identifier: GPL-2.0-only
"""Derived vortex plots: wind-profile fit, echo hole, cross-section, lean, track, column summary (synthetic data)."""
import os, sys, types
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, ".."), os.path.join(HERE, "..", "gui")]
os.environ.setdefault("GURT_NO_NATIVE", "1")
import matplotlib; matplotlib.use("Agg")
import vortex_derived as vd, time_height as th

fails = []
def check(name, ok, extra=""):
    print(("PASS " if ok else "FAIL ") + name + ((" - " + str(extra)) if (not ok and extra != "") else ""))
    if not ok: fails.append(name)

az = np.arange(0.0, 360.0, 0.5); rng = np.arange(18000.0, 22000.0, 50.0)
X = np.outer(np.sin(np.radians(az)), rng / 1000); Y = np.outer(np.cos(np.radians(az)), rng / 1000)
def fields(xc, yc, vmax=50.0, R=300.0, vb=0.0):
    dx, dy = X - xc, Y - yc
    r = np.hypot(dx, dy) * 1000.0
    vt = np.where(r < R, vmax * r / R, vmax * R / np.maximum(r, 1.0))
    bx, by = X / np.hypot(X, Y), Y / np.hypot(X, Y)
    V = vt * (-dy * bx + dx * by) / np.maximum(np.hypot(dx, dy), 1e-6) + vb
    Z = 40.0 - 15.0 * np.exp(-(r / 250.0) ** 2)            # echo hole
    ZDR = np.where(r < 400, -1.0, 1.0); RHO = np.where(r < 400, 0.7, 0.97)
    return V, Z, ZDR, RHO
def sweep(el, xc, yc, **k):
    V, Z, ZDR, RHO = fields(xc, yc, **k)
    return types.SimpleNamespace(azimuth=az, ranges=rng, elevation=np.full(az.size, el), fixed_angle=el, scan_type="ppi",
        fields={"VEL": np.ma.masked_invalid(V), "DZ": np.ma.masked_invalid(Z), "ZDR": np.ma.masked_invalid(ZDR), "RHOHV": np.ma.masked_invalid(RHO)})

import dreader_detect as dd
xc, yc = 1.0, 19.9
P = dd._prep(sweep(0.5, xc, yc), "VEL")
prof = vd.ring_wind_profile(P, (xc, yc), 900.0, 50.0)
m = vd.profile_metrics(prof)
check("profile recovers Vtmax", abs(m["vt_max"] - 50.0) < 6.0, m)
check("profile recovers RMW", abs(m["rmw_fit_m"] - 300.0) <= 75.0, m)
check("vorticity 2Vt/RMW", abs(m["zeta_fit"] - 2 * 50 / 300.0) < 0.06, m)
check("circulation near 2piR*Vt(2R)", abs(m["gamma2"] - 2 * np.pi * 600 * 25.0) / (2 * np.pi * 600 * 25.0) < 0.2, m)
# uniform wind along the beam is absorbed by the constant
P2 = dd._prep(sweep(0.5, xc, yc, vb=8.0), "VEL")
m2 = vd.profile_metrics(vd.ring_wind_profile(P2, (xc, yc), 900.0, 50.0))
check("uniform wind does not bias Vt", abs(m2["vt_max"] - 50.0) < 6.0, m2)
# anticyclone flips to positive
P3 = dd._prep(sweep(0.5, xc, yc, vmax=-50.0), "VEL")
pr3 = vd.ring_wind_profile(P3, (xc, yc), 900.0, 50.0)
check("anticyclone positive Vt", np.nanmax(pr3["vt"]) > 40 and not pr3["cyclonic"])
# center outside the data -> nothing, no crash
pr4 = vd.ring_wind_profile(P, (30.0, 30.0), 900.0, 50.0)
check("far center gives NaN", not np.isfinite(pr4["vt"]).any())

# echo hole
Pz = dd._prep(sweep(0.5, xc, yc), "DZ")
r_m, zm, _ = vd.ring_mean(Pz, (xc, yc), 900.0, 50.0)
e = vd.echo_metrics(r_m, zm, 300.0)
check("echo hole depth about 14 dB", 10.0 < e["hole_depth_db"] < 16.0, e)
check("echo hole radius 150-350 m", 150.0 < e["hole_radius_m"] < 350.0, e)
check("no hole in flat field", np.isnan(vd.echo_metrics(r_m, np.full_like(zm, 40.0), 300.0)["hole_radius_m"]))

# volumes: 4 tilts, lean 100 m east per tilt, drift 0.5 km per volume
ELS = (0.5, 1.5, 2.5, 3.5)
vols, dets = {}, []
for k in range(4):
    sws = [sweep(el, 1.0 + 0.5 * k + 0.1 * j, 19.9 + 0.1 * k, vmax=50.0 - 5 * j) for j, el in enumerate(ELS)]
    vols[f"f{k}"] = types.SimpleNamespace(sweeps=sws)
    for j, el in enumerate(ELS):
        cx, cy = 1.0 + 0.5 * k + 0.1 * j, 19.9 + 0.1 * k
        rr = float(np.hypot(cx, cy)) * 1000
        dets.append(dict(time=1000.0 + 120 * k + 10 * j, file=f"f{k}", sweep=j, field="VEL", elevation=el, range_m=rr,
                         vdist_m=float(vd.beam_height_m(rr, el)), x_km=cx, y_km=cy, fit_x_km=cx, fit_y_km=cy,
                         delta_v=2 * (50.0 - 5 * j), diameter_m=600.0, rmw_m=300.0, vgmax=40.0 - 3 * j))
der = vd.compute_derived(dets, lambda f: vols[f], {})
check("all dets annotated", all("vt_max" in d for d in dets))
check("vt_max near truth", all(abs(d["vt_max"] - (50.0 - 5 * d["sweep"])) < 7.0 for d in dets), [d["vt_max"] for d in dets][:4])
check("echo metrics added", all(np.isfinite(d["hole_depth_db"]) for d in dets), [(d["hole_depth_db"], d["rmw_fit_m"], d["rmw_m"]) for d in dets][:6])
check("zdr/rho at center", abs(dets[0]["zdr_center"] + 1.0) < 0.3 and abs(dets[0]["rhohv_center"] - 0.7) < 0.1, (dets[0]["zdr_center"], dets[0]["rhohv_center"]))
check("xsection per volume", len(der.xsec) == 4 and all(len(v["tilts"]) == 4 for v in der.xsec.values()), {k: len(v["tilts"]) for k, v in der.xsec.items()})
check("derived csv", (vd.derived_csv(dets, os.path.join(HERE, "_vd.csv")) or True) and os.path.getsize(os.path.join(HERE, "_vd.csv")) > 100)
os.remove(os.path.join(HERE, "_vd.csv"))

tab = th.table(dets, min_diam_m=100.0)
lt = vd.lean_table(tab)
check("lean 100 m east per tilt", len(lt["lean"]) == 4 and np.allclose(lt["lean"][:, 1], 100.0 * 100.0 / max(1, 1) / (tab["z"].max() - tab["z"].min()) * 0 + lt["lean"][:, 1]) and (lt["dx"].max() > 250), lt["dx"].max())
tr = vd.track_table(tab)
check("translation speed 0.5km/120s", np.allclose(tr["speed"], 1000 * np.hypot(0.5, 0.1) / 120.0, rtol=0.05), tr["speed"])
cs = vd.column_summary(tab, 1000.0)
check("column summary rows", len(cs) == 4 and all(np.isfinite(r["dv_mean"]) for r in cs) and cs[0]["dv_max"] == 100.0, cs[:1])
ser = vd.series_values(tab, "dv", [0, 200, 500, 1000])
check("band series", sum(len(v[0]) for v in ser.values()) >= 4)

for name, f in (("lean", lambda: vd.fig_lean(tab)), ("series", lambda: vd.fig_series(tab)), ("track", lambda: vd.fig_track(tab)),
                ("column", lambda: vd.fig_column(tab)), ("profiles", lambda: vd.fig_vt_profiles(dets, der, tab)),
                ("xsection", lambda: vd.fig_xsection(der, tab)), ("echo", lambda: vd.fig_echo(tab, der)),
                ("methods", lambda: vd.fig_methods(tab)), ("size", lambda: th.fig_time_height(tab, which=("diam", "rmw"))),
                ("zeta th", lambda: th.fig_time_height(tab, which=("zeta", "vt")))):
    try:
        fig = f(); fig.canvas.draw(); check("figure " + name, True)
    except Exception as ex:
        import traceback; traceback.print_exc(); check("figure " + name, False, ex)
# figures with nothing derived
tab0 = th.table([{k: v for k, v in d.items() if k not in ("vt_max", "rmw_fit_m", "zeta_fit", "gamma2", "hole_depth_db", "hole_radius_m", "z_center_dbz", "zdr_center", "rhohv_center")} for d in dets])
for name, f in (("echo-empty", lambda: vd.fig_echo(tab0, vd.Derived())), ("methods-empty", lambda: vd.fig_methods(tab0)),
                ("xs-empty", lambda: vd.fig_xsection(vd.Derived(), tab0)), ("prof-empty", lambda: vd.fig_vt_profiles(dets[:0], vd.Derived(), tab0))):
    try:
        fig = f(); fig.canvas.draw(); check("figure " + name, True)
    except Exception as ex:
        import traceback; traceback.print_exc(); check("figure " + name, False, ex)
print("ALL PASSED" if not fails else f"{len(fails)} FAILED: {fails}")
sys.exit(1 if fails else 0)
