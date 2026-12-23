# SPDX-License-Identifier: GPL-2.0-only
"""Chapter 27 external pressure coefficients (as transcribed) and the whole-building tornado report.
Run from GURTv4/:  python tests/test_asce7_ch27.py"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "gui")]
import asce7_ch27 as C
import asce7_tornado as A

fails = 0
def check(name, ok, extra=""):
    global fails
    fails += 0 if ok else 1
    print(("PASS " if ok else "FAIL ") + name, extra if not ok else "")
near = lambda a, b, t=1e-9: abs(a - b) <= t

check("walls", C.WINDWARD_WALL_CP == 0.8 and C.SIDEWALL_CP == -0.7 and C.leeward_wall_cp(1, 1) == -0.5
      and near(C.leeward_wall_cp(2, 1), -0.3) and near(C.leeward_wall_cp(4, 1), -0.2) and C.leeward_wall_cp(9, 1) == -0.2
      and near(C.leeward_wall_cp(3, 1), -0.25))
# table rows exactly on the grid
check("windward roof 20 deg h/L .5", C.windward_roof_cp(5, 10, 20) == [-0.4])            # positive 0.0 is interpolation-only
check("windward roof 15 deg h/L .25", C.windward_roof_cp(2.5, 10, 15) == [-0.5])
check("windward roof 30 deg h/L 1", C.windward_roof_cp(10, 10, 30) == [-0.3, 0.2])
check("windward roof 10 deg h/L 1", C.windward_roof_cp(10, 10, 10) == [-1.3, -0.18])
check("windward roof interpolated 12.5 deg h/L .25", C.windward_roof_cp(2.5, 10, 12.5) == [-0.6, -0.09])
check("windward roof 45 deg: positive only", C.windward_roof_cp(5, 10, 45) == [0.4])
check("windward roof 70 deg = 0.01 theta, 85 deg = 0.8", C.windward_roof_cp(5, 10, 70) == [0.7] and C.windward_roof_cp(5, 10, 85) == [0.8])
check("leeward roof", C.leeward_roof_cp(2.5, 10, 10) == [-0.3] and C.leeward_roof_cp(10, 10, 15) == [-0.6]
      and C.leeward_roof_cp(5, 10, 30) == [-0.6] and near(C.leeward_roof_cp(3.75, 10, 10)[0], -0.4))
check("parallel roof zones", C.roof_parallel_cp(4, 20, 1) == [-0.9, -0.18] and C.roof_parallel_cp(4, 20, 6) == [-0.5, -0.18]
      and C.roof_parallel_cp(4, 20, 9) == [-0.3, -0.18] and C.roof_parallel_cp(10, 10, 4)[0] == -1.3
      and C.roof_parallel_cp(10, 10, 6)[0] == -0.7)
check("area reduction", C.area_reduction(5) == 1.0 and near(C.area_reduction(23.2), 0.9, 1e-9) and C.area_reduction(200) == 0.8)
check("arched", C.arched_roof_cp(0.1) == [-0.9] and C.arched_roof_cp(0.4) == [2.75 * 0.4 - 0.7]
      and len(C.arched_roof_cp(0.25)) == 2 and near(C.arched_roof_cp(0.3, "center")[0], -1.0)
      and C.arched_roof_cp(0.3, "leeward") == [-0.5] and near(C.arched_roof_cp(0.3, "windward", True)[0], 0.42))
check("parapet / overhang", C.PARAPET_GCPN == {"windward": 1.5, "leeward": -1.0} and C.ROOF_OVERHANG_CP == 0.8)
# open buildings
check("mono 7.5 A clear gamma 0", C.open_cn("mono", 7.5, "A") == -0.6 and C.open_cn("mono", 7.5, "A", surface="NL") == -1.0)
check("mono 45 B obstructed g180 NL", C.open_cn("mono", 45, "B", True, 180, "NL") == 0.4)
check("mono <7.5", C.open_cn("mono", 5, "A") == 1.2)
check("mono interpolation", near(C.open_cn("mono", 11.25, "A"), (-0.6 + -0.9) / 2))
check("pitched 30 A", C.open_cn("pitched", 30, "A") == 1.3 and C.open_cn("pitched", 30, "A", surface="NL") == 0.3)
check("trough 15 B obstructed", C.open_cn("trough", 15, "B", True) == -0.6)
check("across the slope", C.open_cn("mono", 20, "A", gamma_deg=90, surface="h") == -0.8
      and C.open_cn("mono", 20, "B", True, 90, "2h") == 0.5 and C.open_cn("mono", 20, "A", False, 270, ">2h") == -0.3)
check("wind tunnel floor", C.wind_tunnel_floor(-1000) == 800 and C.wind_tunnel_floor(1000, True, "mwfrs") == 500
      and C.wind_tunnel_floor(1000, True, "cc") == 650)
# whole building
q = 0.613 * 3600
rows = A.building_mwfrs(60, 8, 12, 10, 20)
lab = {r[0]: r for r in rows}
check("building rows", {"windward wall (q_z)", "leeward wall", "side walls", "windward roof", "leeward roof"} <= set(lab))
ww = lab["windward wall (q_z)"][2][0]
check("windward wall by hand", near(ww["cases"]["-GCpi"], q * 0.85 * 0.8 * 0.8 + q * 0.18, 1e-6))
roof = A.building_mwfrs(60, 8, 12, 10, 5)
check("low slope roof zones", [r[0] for r in roof][-4:] == ["roof 0 to h/2", "roof h/2 to h", "roof h to 2h", "roof beyond 2h"])
check("report includes the building", any("Whole building" in l for l in A.report(60, 10, 8, 1.0, 0.85, "enclosed", "mwfrs", "cc_other",
      None, "wall", None, "wall", 1, 0, None, None, None, "C", 3, None, 12, 10, 20)))
print("ALL PASSED" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
