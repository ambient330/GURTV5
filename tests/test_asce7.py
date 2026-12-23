# SPDX-License-Identifier: GPL-2.0-only
"""ASCE 7-22 Chapter 32 functions, checked against hand calculations and the printed tables.
Run from GURTv4/:  python tests/test_asce7.py"""
import os, sys, io, contextlib
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "gui")]
import asce7_tornado as A

fails = 0
def check(name, ok, extra=""):
    global fails
    fails += 0 if ok else 1
    print(("PASS " if ok else "FAIL ") + name, extra if not ok else "")
near = lambda a, b, t=1e-6: abs(a - b) <= t * max(1.0, abs(b))

# Table 32.10-1 (meters column): 0-61 -> 1.0, 76.2 -> 0.96, 91.4 -> 0.92, >100 -> 0.90
check("KzTor table", A.kz_tor(30) == 1.0 and near(A.kz_tor(76.2), 0.96, 1e-2) and near(A.kz_tor(91.4), 0.92, 1e-2)
      and A.kz_tor(150) == 0.90)
check("Ke sea level", A.ke_elevation(0) == 1.0 and A.ke_elevation(1000) < 1.0)
check("qz SI", near(A.velocity_pressure(60, 10), 0.613 * 3600))
check("Table 32.6-1", A.kdt("mwfrs") == 0.80 and A.kdt("cc_essential") == 1.0 and A.kdt("cc_roof_zone1p") == 0.90
      and A.kdt("cc_other") == 0.75)
check("Table 32.13-1", A.gcpi("enclosed") == (0.55, -0.18) and A.gcpi("partially_open") == (0.18, -0.18)
      and A.gcpi("open") == (0.0, 0.0) and A.gcpi("sealed") == (1.0, None))
check("Table 32.14-1", A.kvt_mwfrs("roof", -0.5) == 1.1 and A.kvt_mwfrs("roof", 0.3) == 1.0 and A.kvt_mwfrs("wall", -0.5) == 1.0
      and A.kvt_cc("roof", -1, 3, 1) == 1.2 and A.kvt_cc("roof", -1, 3, 2) == 1.05 and A.kvt_cc("roof", -1, 20, 3) == 1.3
      and A.kvt_cc("wall", -1) == 1.0)
# Eq. 32.15-1.SI by hand: roof, Cp = -0.9, enclosed, V_T = 60
q = 0.613 * 3600
r = A.mwfrs_pressure(60, -0.9, "roof", 8, 8)
check("32.15-1 +GCpi", near(r["cases"]["+GCpi"], q * 0.85 * 0.8 * 1.1 * -0.9 - q * 0.55))
check("32.15-1 -GCpi", near(r["cases"]["-GCpi"], q * 0.85 * 0.8 * 1.1 * -0.9 + q * 0.18) and r["governing"] == "+GCpi")
# 32.17-1.SI
c = A.cc_pressure(60, -1.8, 8, "cc_other", 1.0, "enclosed", "roof", 5, 1)
check("32.17-1", near(c["cases"]["+GCpi"], q * (0.75 * 1.2 * -1.8 - 0.55)))
# sealed structures have one case; partially enclosed needs z_op
check("sealed single case", list(A.mwfrs_pressure(60, 0.8, "wall", enclosure="sealed")["cases"]) == ["+GCpi"])
try:
    A.mwfrs_pressure(60, 0.8, "wall", enclosure="partially_enclosed"); ok = False
except ValueError:
    ok = True
check("partially enclosed needs z_op", ok)
check("force 32.16-2", near(A.force_on_structure(60, 1.3, 10)["F"], q * 0.85 * 0.75 * 1.3 * 10))
check("rooftop 32.16-4 uses 1.1", near(A.rooftop_force(60, -1, 2, 8, vertical=True)["F"], q * 0.8 * 1.1 * -1 * 2))
# Figure 32.1-2
check("required", A.design_required(60, 45, "C")[0])
check("below 60 mph", not A.design_required(25, 45, "B")[0])
check("below 0.6 V (exposure C)", not A.design_required(30, 60, "C")[0] and A.design_required(37, 60, "C")[0])
# CLI
import gurt_cli
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    rc = gurt_cli.main(["asce7", "--vt-mph", "134", "--cp", "-0.9", "--surface", "roof"])
check("cli asce7", rc == 0 and "32.15-1" in buf.getvalue(), buf.getvalue())
print("ALL PASSED" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
