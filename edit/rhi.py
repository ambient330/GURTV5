# SPDX-License-Identifier: GPL-2.0-only
# GURT - Copyright (C) the GURT authors.
# This program is free software; you can redistribute it and/or modify it under
# the terms of the GNU General Public License version 2 as published by the
# Free Software Foundation. It is distributed WITHOUT ANY WARRANTY; see the
# file LICENSE for details.
"""GURT-edit: Synthesized RHI: a height-versus-range cross-section along one azimuth, built from the PPI sweeps of a volume.

For each sweep the ray nearest the azimuth is taken (or the mean of the rays within +-width/2 when width is given).
Every gate gets its ground range and height from the standard 4/3-earth-radius beam model

    h = sqrt(r^2 + R^2 + 2 r R sin(el)) - R          s = R asin(r cos(el) / (R + h))          R = 4/3 * 6371 km

The values are then placed on a regular (ground range, height) grid: along range each sweep is sampled at the nearest
gate, and in the vertical the values of the two beams above and below a grid point are blended linearly. Nothing is
extrapolated: a grid point is empty when it lies above the top beam or below the bottom one, when either neighboring
beam has no data there, or when the two beams are more than max_gap_km apart in height (the cone of silence and the
wide gaps between beams at long range stay empty rather than being smeared).
Written from this description; no code from other packages.
"""
import numpy as np

R_EFF = 4.0 / 3.0 * 6371000.0


def beam_geometry(ranges_m, elev_deg):
    """(ground range m, height above the radar m) of every gate along a beam of elevation *elev_deg*."""
    r = np.asarray(ranges_m, float)
    el = np.radians(float(elev_deg))
    h = np.sqrt(r * r + R_EFF * R_EFF + 2.0 * r * R_EFF * np.sin(el)) - R_EFF
    s = R_EFF * np.arcsin(np.clip(r * np.cos(el) / (R_EFF + h), -1.0, 1.0))
    return s, h


def _ray_values(sw, field, az, width_deg):
    a = np.asarray(sw.azimuth, float) % 360.0
    d = np.abs((a - az + 180.0) % 360.0 - 180.0)
    data = np.ma.filled(np.ma.asarray(sw.fields[field]).astype("float64"), np.nan)
    if width_deg and width_deg > 0:
        sel = np.where(d <= width_deg / 2.0)[0]
        if sel.size:
            with np.errstate(all="ignore"):
                return np.nanmean(data[sel], axis=0), float(np.nanmedian(np.asarray(sw.elevation, float)[sel])), float(d[sel].min())
    k = int(np.argmin(d))
    return data[k], float(np.asarray(sw.elevation, float)[k]), float(d[k])


def synth_rhi(vol, azimuth, field, max_range_km=None, dx_m=250.0, dz_m=250.0, max_height_km=None,
              width_deg=0.0, max_gap_km=2.5, max_az_diff_deg=None, sweeps=None):
    """Build the RHI. Returns a dict: x_km, z_km (grid axes), data (nz, nx masked array), elevations (the beam
    elevations used), azimuth, field. Raises ValueError when the volume has no usable PPI sweeps."""
    az = float(azimuth) % 360.0
    use = []
    for i, sw in enumerate(vol.sweeps):
        if getattr(sw, "scan_type", "ppi") == "rhi" or field not in sw.fields or sw.azimuth is None:
            continue
        if sweeps is not None and i not in sweeps:
            continue
        use.append(sw)
    if len(use) < 2:
        raise ValueError("need at least two PPI sweeps with field %r to build an RHI" % field)
    beams = []
    for sw in use:
        v, el, dist = _ray_values(sw, field, az, width_deg)
        spacing = float(np.median(np.abs(np.diff(np.sort(np.asarray(sw.azimuth, float) % 360.0))))) or 1.0
        if dist > (max_az_diff_deg if max_az_diff_deg is not None else max(2.0 * spacing, 1.0)):
            continue                              # a sector scan that does not reach this azimuth
        s, h = beam_geometry(sw.ranges, el)
        beams.append((el, s, h, v))
    if len(beams) < 2:
        raise ValueError("fewer than two sweeps cover azimuth %.1f" % az)
    beams.sort(key=lambda b: b[0])
    smax = max(b[1][-1] for b in beams)
    if max_range_km:
        smax = min(smax, max_range_km * 1000.0)
    x = np.arange(0.0, smax + dx_m / 2, dx_m)
    hmax = max(b[2][-1] for b in beams) if max_height_km is None else max_height_km * 1000.0
    hmax = min(hmax, max_height_km * 1000.0) if max_height_km else min(hmax, 25000.0)
    z = np.arange(0.0, hmax + dz_m / 2, dz_m)
    nb = len(beams)
    H = np.full((nb, x.size), np.nan)
    V = np.full((nb, x.size), np.nan)
    for j, (el, s, h, v) in enumerate(beams):
        idx = np.clip(np.searchsorted(s, x), 1, s.size - 1)
        idx = np.where(np.abs(s[idx - 1] - x) <= np.abs(s[idx] - x), idx - 1, idx)
        inside = (x >= s[0] - dx_m) & (x <= s[-1] + dx_m)
        H[j] = np.where(inside, h[idx], np.nan)
        V[j] = np.where(inside, v[idx], np.nan)
    out = np.full((z.size, x.size), np.nan)
    gap = max_gap_km * 1000.0
    for i in range(x.size):
        hh, vv = H[:, i], V[:, i]
        ok = np.isfinite(hh)
        if ok.sum() < 2:
            continue
        hh, vv = hh[ok], vv[ok]
        o = np.argsort(hh)
        hh, vv = hh[o], vv[o]
        up = np.searchsorted(hh, z)
        lo = up - 1
        have = (lo >= 0) & (up < hh.size)
        lo_c, up_c = np.clip(lo, 0, hh.size - 1), np.clip(up, 0, hh.size - 1)
        span = hh[up_c] - hh[lo_c]
        w = np.where(span > 0, (z - hh[lo_c]) / np.where(span > 0, span, 1.0), 0.0)
        val = vv[lo_c] * (1 - w) + vv[up_c] * w
        have &= np.isfinite(vv[lo_c]) & np.isfinite(vv[up_c]) & (span <= gap)
        out[:, i] = np.where(have, val, np.nan)
    return {"x_km": x / 1000.0, "z_km": z / 1000.0, "data": np.ma.masked_invalid(out),
            "elevations": [b[0] for b in beams], "azimuth": az, "field": field}


def rhi_mesh(vol, azimuth, field, width_deg=0.0, max_fill_deg=3.0, beamwidth_deg=1.0, sweeps=None,
             max_range_km=None, max_az_diff_deg=None):
    """Every gate of the beams along *azimuth* as a quadrilateral in (ground range, height), no gridding.

    One beam per sweep (the ray nearest the azimuth, or the mean of the rays within +-width/2).  A gate spans
    +-half a range spacing along the beam; in elevation a beam reaches halfway to its neighbor, but no further
    than *max_fill_deg* (so a wide gap between sweeps stays empty), and the outermost beams extend by half
    *beamwidth_deg*.  A true RHI sweep (scan_type 'rhi') contributes one beam per ray whose azimuth is near *azimuth*.
    Only gates with data get a polygon.

    Returns dict: verts (N,4,2) km, vals (N,), elev (N,), rng_km (N,), beam (N, index into beams), beams (list of dict:
    el, az, sweep, s_km, h_km of the beam center), x_max_km, z_max_km, field, azimuth."""
    az = float(azimuth) % 360.0
    cand = []                                          # (elevation, ranges, values, az_used, sweep index)
    for i, sw in enumerate(vol.sweeps):
        if field not in sw.fields or sw.azimuth is None or (sweeps is not None and i not in sweeps):
            continue
        if getattr(sw, "scan_type", "ppi") == "rhi":
            a = np.asarray(sw.azimuth, float) % 360.0
            d = np.abs((a - az + 180.0) % 360.0 - 180.0)
            data = np.ma.filled(np.ma.asarray(sw.fields[field]).astype("float64"), np.nan)
            for k in np.where(d <= (max_az_diff_deg if max_az_diff_deg is not None else 1.5))[0]:
                cand.append((float(np.asarray(sw.elevation, float)[k]), np.asarray(sw.ranges, float), data[k], float(a[k]), i))
            continue
        v, el, dist = _ray_values(sw, field, az, width_deg)
        spacing = float(np.median(np.abs(np.diff(np.sort(np.asarray(sw.azimuth, float) % 360.0))))) or 1.0
        if dist > (max_az_diff_deg if max_az_diff_deg is not None else max(2.0 * spacing, 1.0)):
            continue
        cand.append((el, np.asarray(sw.ranges, float), v, az, i))
    if not cand:
        raise ValueError("no sweep with field %r covers azimuth %.1f" % (field, az))
    cand.sort(key=lambda c: c[0])
    keep = [cand[0]]                                   # elevations closer than 0.05 deg are the same beam
    for c in cand[1:]:
        if c[0] - keep[-1][0] > 0.05:
            keep.append(c)
    cand = keep
    els = np.array([c[0] for c in cand])
    half = 0.5 * float(beamwidth_deg)
    lo = np.empty(els.size)
    hi = np.empty(els.size)
    for j in range(els.size):
        lo[j] = els[j] - (min(0.5 * (els[j] - els[j - 1]), max_fill_deg) if j > 0 else half)
        hi[j] = els[j] + (min(0.5 * (els[j + 1] - els[j]), max_fill_deg) if j < els.size - 1 else half)
    V, VV, E, RG, B = [], [], [], [], []
    beams = []
    xmax = zmax = 0.0
    for j, (el, rng, vals, azu, si) in enumerate(cand):
        n = min(rng.size, vals.size)
        rng, vals = rng[:n], vals[:n]
        dr = float(np.median(np.diff(rng))) if n > 1 else 150.0
        edges = np.concatenate([rng - dr / 2.0, [rng[-1] + dr / 2.0]])
        edges = np.maximum(edges, 0.0)
        s0, h0 = beam_geometry(edges, lo[j])
        s1, h1 = beam_geometry(edges, hi[j])
        sc, hc = beam_geometry(rng, el)
        beams.append(dict(el=el, az=azu, sweep=si, s_km=sc / 1000.0, h_km=hc / 1000.0))
        ok = np.isfinite(vals)
        if max_range_km:
            ok &= (sc <= max_range_km * 1000.0 + dr)
        g = np.where(ok)[0]
        if not g.size:
            continue
        q = np.empty((g.size, 4, 2))
        q[:, 0, 0], q[:, 0, 1] = s0[g], h0[g]
        q[:, 1, 0], q[:, 1, 1] = s0[g + 1], h0[g + 1]
        q[:, 2, 0], q[:, 2, 1] = s1[g + 1], h1[g + 1]
        q[:, 3, 0], q[:, 3, 1] = s1[g], h1[g]
        V.append(q / 1000.0)
        VV.append(vals[g])
        E.append(np.full(g.size, el))
        RG.append(rng[g] / 1000.0)
        B.append(np.full(g.size, j))
        xmax = max(xmax, float(s1[g + 1].max()) / 1000.0)
        zmax = max(zmax, float(h1[g + 1].max()) / 1000.0)
    if not V:
        raise ValueError("no data along azimuth %.1f" % az)
    out = dict(verts=np.concatenate(V), vals=np.concatenate(VV), elev=np.concatenate(E), rng_km=np.concatenate(RG),
               beam=np.concatenate(B), beams=beams, x_max_km=xmax, z_max_km=zmax, field=field, azimuth=az)
    return out


def mesh_pick(mesh, x_km, z_km):
    """Index of the gate polygon containing (x_km, z_km), or -1."""
    v = mesh["verts"]
    cand = np.where((v[:, :, 0].min(1) <= x_km) & (v[:, :, 0].max(1) >= x_km) &
                    (v[:, :, 1].min(1) <= z_km) & (v[:, :, 1].max(1) >= z_km))[0]
    for i in cand:
        q = v[i]
        sg = 0
        inside = True
        for k in range(4):
            a, b = q[k], q[(k + 1) % 4]
            c = (b[0] - a[0]) * (z_km - a[1]) - (b[1] - a[1]) * (x_km - a[0])
            if c != 0:
                if sg == 0:
                    sg = 1 if c > 0 else -1
                elif (c > 0) != (sg > 0):
                    inside = False
                    break
        if inside:
            return int(i)
    return -1


def save_csv(rhi, path):
    """Write the grid as CSV: first row = ground ranges (km), first column = heights (km)."""
    arr = np.ma.filled(rhi["data"], np.nan)
    with open(path, "w", encoding="utf-8") as f:
        f.write("height_km\\range_km," + ",".join("%.3f" % v for v in rhi["x_km"]) + "\n")
        for zi, z in enumerate(rhi["z_km"]):
            f.write("%.3f," % z + ",".join("" if not np.isfinite(v) else "%.3f" % v for v in arr[zi]) + "\n")


_STYLE = {"DBZ": ("turbo", -10, 70), "ZDR": ("RdYlBu_r", -2, 6), "RHOHV": ("viridis", 0.5, 1.0),
          "VEL": ("RdBu_r", None, None), "VE": ("RdBu_r", None, None),
          "VC": ("RdBu_r", None, None), "VM": ("RdBu_r", None, None), "KDP": ("plasma", -1, 6)}


def plot_rhi(rhi, path, vmin=None, vmax=None, cmap=None, dpi=130, title=None):
    """Render the RHI to an image file (png, pdf, svg...). Returns the path."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    f = rhi["field"]
    base = next((k for k in _STYLE if f.upper().startswith(k) and not f.upper().startswith("VMAG")), None)
    cm, lo, hi = _STYLE.get(base, ("viridis", None, None))
    data = rhi["data"]
    if lo is None and data.count():
        m = float(np.nanpercentile(np.abs(np.ma.filled(data, np.nan)), 98))
        lo, hi = ((-m, m) if base in ("VEL", "VE", "VC", "VM") else (float(np.nanpercentile(np.ma.filled(data, np.nan), 2)), float(np.nanpercentile(np.ma.filled(data, np.nan), 98))))
    fig, ax = plt.subplots(figsize=(11, 4.2))
    im = ax.pcolormesh(rhi["x_km"], rhi["z_km"], data, cmap=cmap or cm, vmin=lo if vmin is None else vmin,
                       vmax=hi if vmax is None else vmax, shading="auto")
    ax.set_xlabel("ground range (km)"); ax.set_ylabel("height above radar (km)")
    ax.set_title(title or "%s  synthesized RHI  azimuth %.1f deg  (%d beams, %.1f-%.1f deg)" % (
        f, rhi["azimuth"], len(rhi["elevations"]), min(rhi["elevations"]), max(rhi["elevations"])))
    fig.colorbar(im, ax=ax, pad=0.01)
    fig.tight_layout(); fig.savefig(path, dpi=dpi); plt.close(fig)
    return path
