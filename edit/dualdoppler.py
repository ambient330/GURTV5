# SPDX-License-Identifier: GPL-2.0-only
"""GURT-edit: Dual-Doppler synthesis of the horizontal wind (U east, V north) from one PPI sweep of each of two radars.

Each radar's radial velocities are averaged into the cells of a common Cartesian grid (so radars with different
gate spacing and beam widths meet on equal terms).  In a cell, with theta the bearing from a radar to the cell
center and e the elevation angle,

    Vr = (U sin(theta) + V cos(theta)) cos(e)  [+ W sin(e)]

and the two radars give two equations for (U, V).  W is taken as zero: this is a horizontal-wind synthesis from low
sweeps, so the vertical motion and the particle fall speed are not removed, and the two sweeps are treated as simultaneous
and at the same height (neither is true exactly: check the elevation angles and scan times).

The pair is only well conditioned where the two beams cross at a decent angle.  Cells where the crossing angle is under
min_cross_deg (or over 180 - min_cross_deg, which includes the line between the radars) are left masked.
amplification = sqrt(2) / |sin(crossing angle)| multiplies a radial-velocity error into a horizontal-wind error.
"""
import math

import numpy as np

EARTH_R_KM = 6371.0088


def km_offset(lat0, lon0, lat1, lon1):
    """(dx, dy) km of point 1 east and north of point 0 (local tangent plane, fine for tens of km)."""
    dy = math.radians(lat1 - lat0) * EARTH_R_KM
    dx = math.radians(lon1 - lon0) * EARTH_R_KM * math.cos(math.radians(0.5 * (lat0 + lat1)))
    return dx, dy


def _gate_xy(az_deg, rng_km, elev_deg, origin):
    az = np.deg2rad(np.asarray(az_deg, float))[:, None]
    el = np.deg2rad(np.broadcast_to(np.asarray(elev_deg, float), np.shape(az_deg)))[:, None]
    gr = np.asarray(rng_km, float)[None, :] * np.cos(el)
    return origin[0] + gr * np.sin(az), origin[1] + gr * np.cos(az)


def grid_radial(vel, az_deg, rng_km, elev_deg, origin, xedges, yedges):
    """Cell means of Vr / cos(e) on the grid: (mean (ny, nx) with NaN where empty, gate count (ny, nx))."""
    v = np.ma.filled(np.ma.asarray(vel, float), np.nan)
    X, Y = _gate_xy(az_deg, rng_km, elev_deg, origin)
    ce = np.cos(np.deg2rad(np.broadcast_to(np.asarray(elev_deg, float), np.shape(az_deg))))[:, None]
    ok = np.isfinite(v)
    nx, ny = len(xedges) - 1, len(yedges) - 1
    dx, dy = xedges[1] - xedges[0], yedges[1] - yedges[0]
    ix = np.floor((X[ok] - xedges[0]) / dx).astype(int)
    iy = np.floor((Y[ok] - yedges[0]) / dy).astype(int)
    inside = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    flat = iy[inside] * nx + ix[inside]
    val = (v / ce)[ok][inside]
    s = np.bincount(flat, weights=val, minlength=nx * ny)
    c = np.bincount(flat, minlength=nx * ny)
    with np.errstate(invalid="ignore", divide="ignore"):
        m = np.where(c > 0, s / c, np.nan)
    return m.reshape(ny, nx), c.reshape(ny, nx)


def dual_doppler(vol_a, vol_b, field_a, field_b, dx_km=0.1, extent_km=None,
                 min_cross_deg=30.0, min_gates=1, sweep_a=0, sweep_b=0):
    """Synthesize (U, V) from sweep *sweep_a* of volume *vol_a* and sweep *sweep_b* of *vol_b*.

    The grid origin is radar A.  extent_km = (xmin, xmax, ymin, ymax) relative to radar A; by default the box around
    the smaller of the two radars' coverage.  Returns a dict: x, y (cell centers, km east / north of radar A), u, v,
    speed (m/s), cross_deg, amplification, vr_a, vr_b (gridded Vr / cos e), n_a, n_b, radars {name: (x, y) km},
    baseline_km, and the inputs used."""
    sa, sb = vol_a.sweeps[sweep_a], vol_b.sweeps[sweep_b]
    bx, by = km_offset(vol_a.latitude, vol_a.longitude, vol_b.latitude, vol_b.longitude)
    pa, pb = (0.0, 0.0), (bx, by)
    ra, rb = np.asarray(sa.ranges, float) / 1000.0, np.asarray(sb.ranges, float) / 1000.0
    if extent_km is None:
        r = min(ra.max(), rb.max())
        xc, yc = 0.5 * (pa[0] + pb[0]), 0.5 * (pa[1] + pb[1])
        extent_km = (xc - r, xc + r, yc - r, yc + r)
    x0, x1, y0, y1 = extent_km
    nx, ny = int(round((x1 - x0) / dx_km)), int(round((y1 - y0) / dx_km))
    xe, ye = x0 + dx_km * np.arange(nx + 1), y0 + dx_km * np.arange(ny + 1)
    xc, yc = 0.5 * (xe[:-1] + xe[1:]), 0.5 * (ye[:-1] + ye[1:])
    XX, YY = np.meshgrid(xc, yc)
    va, na = grid_radial(sa.fields[field_a], sa.azimuth, ra, sa.elevation, pa, xe, ye)
    vb, nb = grid_radial(sb.fields[field_b], sb.azimuth, rb, sb.elevation, pb, xe, ye)
    tha = np.arctan2(XX - pa[0], YY - pa[1])           # bearing radar -> cell center
    thb = np.arctan2(XX - pb[0], YY - pb[1])
    det = np.sin(tha - thb)
    cross = np.degrees(np.abs((tha - thb + np.pi) % (2 * np.pi) - np.pi))
    good = (na >= min_gates) & (nb >= min_gates) & np.isfinite(va) & np.isfinite(vb) & \
        (np.abs(det) >= math.sin(math.radians(min_cross_deg)))
    with np.errstate(invalid="ignore", divide="ignore"):
        u = (va * np.cos(thb) - np.cos(tha) * vb) / det
        v = (np.sin(tha) * vb - va * np.sin(thb)) / det
        amp = math.sqrt(2.0) / np.abs(det)
    u, v = np.where(good, u, np.nan), np.where(good, v, np.nan)
    return {"x": xc, "y": yc, "u": u, "v": v, "speed": np.hypot(u, v), "cross_deg": cross,
            "amplification": np.where(good, amp, np.nan), "vr_a": va, "vr_b": vb, "n_a": na, "n_b": nb,
            "radars": {getattr(sa, "radar_name", "A") or "A": pa, getattr(sb, "radar_name", "B") or "B": pb},
            "baseline_km": float(math.hypot(bx, by)), "field_a": field_a, "field_b": field_b,
            "dx_km": dx_km, "min_cross_deg": min_cross_deg,
            "elev_a": float(np.nanmedian(sa.elevation)), "elev_b": float(np.nanmedian(sb.elevation))}


def dd_to_netcdf(res, path, title="Dual-Doppler synthesis"):
    """Write the grid as a small CF-style NetCDF file (needs netCDF4)."""
    from netCDF4 import Dataset
    with Dataset(path, "w") as ds:
        ds.title = title
        ds.history = "GURT edit/dualdoppler.py"
        ds.comment = (f"U east, V north from {res['field_a']} and {res['field_b']}; W taken as zero; "
                      f"cells with beam crossing angle under {res['min_cross_deg']} deg masked; grid origin = first radar")
        ds.createDimension("y", len(res["y"]))
        ds.createDimension("x", len(res["x"]))
        for name, arr, units in (("x", res["x"], "km"), ("y", res["y"], "km")):
            var = ds.createVariable(name, "f4", (name,))
            var[:] = arr
            var.units = units
            var.long_name = f"{name} distance from the first radar (east / north)"
        for name, units, long in (("u", "m s-1", "eastward wind"), ("v", "m s-1", "northward wind"),
                                  ("speed", "m s-1", "horizontal wind speed"), ("cross_deg", "degree", "beam crossing angle"),
                                  ("amplification", "1", "radial-velocity error to wind error factor"),
                                  ("vr_a", "m s-1", "gridded radial velocity / cos(elevation), radar 1"),
                                  ("vr_b", "m s-1", "gridded radial velocity / cos(elevation), radar 2"),
                                  ("n_a", "1", "gates in the cell, radar 1"), ("n_b", "1", "gates in the cell, radar 2")):
            data = np.asarray(res[name])
            var = ds.createVariable(name, "f4", ("y", "x"), fill_value=np.float32(-9999.0))
            var[:] = np.ma.masked_invalid(data.astype("float32"))
            var.units = units
            var.long_name = long
