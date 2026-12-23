"""Tests for gui/taste_test.py (run: python3 tests/test_taste_test.py)."""
import math, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "gui"))
import taste_test as tt


class Sw:
    pass


sw = Sw()
sw.ranges = np.arange(500.0, 30000.0, 250.0)             # m
sw.azimuth = np.arange(0.0, 360.0, 1.0)
R, A = np.meshgrid(sw.ranges / 1000.0, sw.azimuth, indexing="xy")[::-1][0], None
rr = (sw.ranges / 1000.0)[None, :] * np.ones((360, 1))
aa = sw.azimuth[:, None] * np.ones((1, sw.ranges.size))
sw.fields = {"DBZ": 20.0 + 0.5 * rr, "VEL": np.sin(np.radians(aa)) * 10.0}
sw.fields["VEL"][100, 40] = np.nan

x, y = 10.0, 0.0                                         # due east, 10 km -> az 90
loc = tt.locate(sw, x, y)
assert loc is not None and abs(loc[2] - 90.0) < 1e-6 and abs(loc[3] - 10.0) < 1e-9 and loc[0] == 90
assert tt.locate(sw, 100.0, 0.0) is None
r = tt.taste(sw, ["DBZ", "VEL", "ZZZ"], x, y, 0.0)
assert [q["field"] for q in r["rows"]] == ["DBZ", "VEL"]                    # unknown field is skipped
assert abs(r["rows"][0]["value"] - 25.0) < 0.2 and abs(r["rows"][1]["value"] - 10.0) < 1e-6
s = tt.region_stats(sw, "DBZ", x, y, 2.0)                                  # linear in range: mean ~ center value
assert s["n"] > 50 and abs(s["mean"] - 25.0) < 0.15 and s["min"] < s["median"] < s["max"], s
assert tt.region_stats(sw, "DBZ", x, y, 0.0)["n"] == 1
assert tt.region_stats(sw, "DBZ", 100.0, 0.0, 2.0)["n"] == 0
# region at the radar (radius larger than r) must not crash and should cover gates in all directions
assert tt.region_stats(sw, "DBZ", 0.5, 0.5, 3.0)["n"] > 10
# NaN gates are ignored
v = tt.region_stats(sw, "VEL", 0.0, 0.0, 1.0)
rng, vals = tt.ray_profile(sw, "DBZ", 90)
assert rng.shape == vals.shape and np.isclose(vals[np.argmin(abs(rng - 10))], 25.0, atol=0.2)
d, v2 = tt.az_profile(sw, "VEL", 40, 5.0, 90.0)
assert abs(d.min() + 5) < 1e-9 and abs(d.max() - 5) < 1e-9 and np.all(np.diff(d) > 0)
wrap, _ = tt.az_profile(sw, "VEL", 40, 5.0, 1.0)                           # wraps through north
assert abs(wrap.min() + 5) < 1e-9 and abs(wrap.max() - 5) < 1e-9
txt = tt.to_text(tt.taste(sw, ["DBZ"], x, y, 2.0))
assert "median" in txt and "DBZ" in txt
rows = tt.to_csv_rows(tt.taste(sw, ["DBZ", "VEL"], x, y, 1.0))
assert rows[0][0] == "field" and len(rows) == 3
print("taste_test tests passed")
