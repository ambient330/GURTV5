# SPDX-License-Identifier: GPL-2.0-only
# GURT - Copyright (C) the GURT authors.
# This program is free software; you can redistribute it and/or modify it under
# the terms of the GNU General Public License version 2 as published by the
# Free Software Foundation. It is distributed WITHOUT ANY WARRANTY; see the
# file LICENSE for details.
"""GURT-edit: Single-Doppler vortex wind retrieval by a variational method, after Xu, Wei and Nai (AMS 94th Annual Meeting,
poster P849, "Automated tornadic vortex wind retrievals from radar observations"), written from that description.

The control variables are the streamfunction psi and velocity potential chi of the flow relative to the moving vortex,
    u = -dpsi/dy + dchi/dx,   v = dpsi/dx + dchi/dy,
and the cost function is
    J = 1/2 sum (VR_obs/cos(el) - (u + u0, v + v0) . b)^2 / sigma_o^2  +  1/2 (psi' B_psi^-1 psi + chi' B_chi^-1 chi),
b = unit vector radar -> point and (u0, v0) the motion of the vortex.  The background error covariance is
    B = sigma^2 exp[-(rho_ij^2 / R^2 + phi_ij^2 / Phi^2) / 2]
in the vortex-centered coordinates rho = ln(r / r_m) (r <= r_m), r / r_m - 1 (r > r_m), phi = atan2(y, x), r_m = the radius
of maximum tangential wind.  It is Gaussian on a (rho, phi) grid, so its square root is a convolution with a Gaussian
(the convolution theorem); the retrieval solves for w with psi = sigma * (B^1/2 w) and J = |H w - d|^2 / (2 sigma_o^2) + |w|^2 / 2
by conjugate gradients.  Because the covariance is long in phi, the flow on the far side of the vortex and on the two sides
of it fill in the line through the center where the beam is perpendicular to the flow, which the tangential-only
retrieval has to leave empty.

Units: x, y km east / north of the radar; velocities m/s; psi, chi in m/s * km.
"""
import math

import numpy as np

from edit.oban import grid_xy


def _dx(f, h):
    out = np.empty_like(f)
    out[:, 1:-1] = (f[:, 2:] - f[:, :-2]) / (2.0 * h)
    out[:, 0] = (f[:, 1] - f[:, 0]) / h
    out[:, -1] = (f[:, -1] - f[:, -2]) / h
    return out


def _dxT(g, h):
    out = np.zeros_like(g)
    out[:, 2:] += g[:, 1:-1] / (2.0 * h)
    out[:, :-2] -= g[:, 1:-1] / (2.0 * h)
    out[:, 1] += g[:, 0] / h
    out[:, 0] -= g[:, 0] / h
    out[:, -1] += g[:, -1] / h
    out[:, -2] -= g[:, -1] / h
    return out


def _dy(f, h):
    return _dx(f.T, h).T


def _dyT(g, h):
    return _dxT(g.T, h).T


def _kernel(sigma_cells):
    n = max(1, int(math.ceil(4.0 * sigma_cells)))
    k = np.exp(-0.5 * (np.arange(-n, n + 1) / sigma_cells) ** 2)
    return k / k.sum()


def _conv_axis(a, k, axis, wrap):
    n = (len(k) - 1) // 2
    if wrap:
        pad = [(0, 0)] * a.ndim; pad[axis] = (n, n)
        ap = np.pad(a, pad, mode="wrap")
    else:
        pad = [(0, 0)] * a.ndim; pad[axis] = (n, n)
        ap = np.pad(a, pad, mode="constant")
    out = np.zeros_like(a)
    sl = [slice(None)] * a.ndim
    for j, kj in enumerate(k):
        sl[axis] = slice(j, j + a.shape[axis])
        out += kj * ap[tuple(sl)]
    return out


class _Polar:
    """Gaussian square-root covariance on a (rho, phi) grid and the bilinear map of that grid onto the Cartesian grid."""

    def __init__(self, X, Y, center, rm, rmin, rmax, corr_rho, corr_phi):
        self.shape_xy = X.shape
        dr0 = min(corr_rho / 3.0, 0.3)                        # control grid spacing: fine enough whatever the correlation length
        nphi = max(12, int(math.ceil(2.0 * math.pi / min(corr_phi / 3.0, 0.4))))
        self.dphi = 2.0 * math.pi / nphi
        self.nphi = nphi
        rho_lo = math.log(rmin / rm)
        rho_hi = max(rmax / rm - 1.0, 0.5)
        s_rho = (corr_rho / 2.0) / dr0                       # kernel sigma (cells): variance of each of two convolved Gaussians
        s_phi = (corr_phi / 2.0) / self.dphi
        self.k_rho, self.k_phi = _kernel(s_rho), _kernel(s_phi)
        marg = len(self.k_rho) // 2 + 1
        self.d_rho = dr0
        self.rho0 = rho_lo - marg * dr0                       # margin so the zero padding does not touch the used area
        self.n_rho = int(math.ceil((rho_hi - self.rho0) / dr0)) + 1 + marg
        # unit variance: sum of squared kernel weights is prod 1 / (2 sqrt(pi) sigma)
        self.scale = math.sqrt((2.0 * math.sqrt(math.pi) * s_rho) * (2.0 * math.sqrt(math.pi) * s_phi))
        dx, dy = X - center[0], Y - center[1]
        r = np.hypot(dx, dy)
        rc = np.maximum(r, rmin)
        rho = np.where(rc <= rm, np.log(rc / rm), rc / rm - 1.0)
        phi = np.mod(np.arctan2(dy, dx), 2.0 * math.pi)
        fr = np.clip((rho - self.rho0) / dr0, 0, self.n_rho - 1.000001)
        fp = phi / self.dphi
        ir = np.floor(fr).astype(int); wr = fr - ir
        ip = np.floor(fp).astype(int) % nphi; wp = fp - np.floor(fp)
        ip1 = (ip + 1) % nphi
        n = self.n_rho * nphi
        self.idx = [(ir * nphi + ip).ravel(), (ir * nphi + ip1).ravel(), ((ir + 1) * nphi + ip).ravel(), ((ir + 1) * nphi + ip1).ravel()]
        self.wts = [((1 - wr) * (1 - wp)).ravel(), ((1 - wr) * wp).ravel(), (wr * (1 - wp)).ravel(), (wr * wp).ravel()]
        self.n = n
        # inside r_m the field is scaled like solid-body rotation (psi ~ r^2): with unit variance per unit of rho = ln(r / r_m)
        # the velocity variance would grow as 1 / r^2 toward the center and the retrieval would invent huge winds there
        self.taper = np.minimum(1.0, (r / rm) ** 2)

    def sqrt_b(self, w):                                      # w (n_rho * nphi) -> field on the Cartesian grid, unit variance
        g = w.reshape(self.n_rho, self.nphi)
        g = _conv_axis(_conv_axis(g, self.k_rho, 0, False), self.k_phi, 1, True) * self.scale
        gf = g.ravel()
        out = sum(wt * gf[ix] for ix, wt in zip(self.idx, self.wts))
        return out.reshape(self.shape_xy) * self.taper

    def sqrt_bT(self, f):                                     # adjoint of sqrt_b
        ff = (f * self.taper).ravel()
        gf = np.zeros(self.n)
        for ix, wt in zip(self.idx, self.wts):
            gf += np.bincount(ix, weights=wt * ff, minlength=self.n)
        g = gf.reshape(self.n_rho, self.nphi)
        g = _conv_axis(_conv_axis(g, self.k_rho, 0, False), self.k_phi, 1, True) * self.scale
        return g.ravel()


def _cg(apply, b, iters, tol):
    x = np.zeros_like(b)
    r = b.copy()
    p = r.copy()
    rs = float(r @ r)
    b2 = max(float(b @ b), 1e-30)
    for it in range(iters):
        Ap = apply(p)
        a = rs / max(float(p @ Ap), 1e-300)
        x += a * p
        r -= a * Ap
        rs2 = float(r @ r)
        if rs2 <= tol * tol * b2:
            return x, it + 1
        p = r + (rs2 / rs) * p
        rs = rs2
    return x, iters


def estimate_rmw(d, X, Y, center, search_km=1.0, lo=0.05, hi=1.0):
    """Radius of maximum wind (km) as half the distance between the strongest inbound and outbound values of the
    storm-relative radial velocity d near the center; None if there are no data."""
    near = np.isfinite(d) & (np.hypot(X - center[0], Y - center[1]) <= search_km)
    if near.sum() < 10:
        return None
    dn = np.where(near, d, np.nan)
    a = np.unravel_index(np.nanargmin(dn), dn.shape); b = np.unravel_index(np.nanargmax(dn), dn.shape)
    sep = math.hypot(X[a] - X[b], Y[a] - Y[b])
    return float(min(max(0.5 * sep, lo), hi))


def retrieve_variational(vr, grid, center, motion=(0.0, 0.0), rmw_km=None, radius_km=None, corr_rho=1.0, corr_phi=3.0,
                         sigma_obs=2.0, chi_ratio=0.5, elev_deg=0.0, iters=500, tol=1e-6):
    """Wind estimate from one radar's radial velocity `vr` (analyzed grid, NaN = no data) in the vortex-following frame.
    center = (x, y) km of the vortex, motion = (u0, v0) m/s of the vortex, rmw_km = radius of maximum wind (estimated
    from the couplet if None), radius_km = analysis radius (default max(5 rmw, 1 km)), corr_rho / corr_phi = correlation
    lengths of the background covariance in rho (log / scaled radius) and phi (radians), sigma_obs = observation error
    (m/s), chi_ratio = sigma_chi / sigma_psi.
    Returns dict(u, v, speed, vt, vrad, psi, chi, rmw_km, radius_km, rms_fit, iterations): u, v are total winds (relative
    flow + motion), vt and vrad the tangential and radial parts of the relative flow about `center`; NaN outside the radius."""
    xs, ys = grid_xy(grid)
    X, Y = np.meshgrid(xs, ys)
    hx, hy = float(grid[2]), float(grid[3])
    rr = np.hypot(X, Y)
    bx = np.where(rr > 0, X / np.maximum(rr, 1e-9), 0.0); by = np.where(rr > 0, Y / np.maximum(rr, 1e-9), 0.0)
    cel = max(math.cos(math.radians(elev_deg)), 0.05)
    u0, v0 = float(motion[0]), float(motion[1])
    d_all = np.asarray(vr, float) / cel - (u0 * bx + v0 * by)       # storm-relative radial wind
    rm = rmw_km if rmw_km else estimate_rmw(d_all, X, Y, center)
    if rm is None:
        raise ValueError("no radial velocity near the vortex center")
    radius = radius_km if radius_km else max(5.0 * rm, 1.0)
    rc = np.hypot(X - center[0], Y - center[1])
    obs = np.isfinite(d_all) & (rc <= radius)
    if obs.sum() < 20:
        raise ValueError("too few radial-velocity points inside the retrieval radius")
    d = np.where(obs, d_all, 0.0)
    vscale = max(0.5 * (float(np.nanmax(d_all[obs])) - float(np.nanmin(d_all[obs]))), 5.0)
    sig_psi = vscale * rm
    sig_chi = chi_ratio * sig_psi
    pol = _Polar(X, Y, center, rm, max(0.15 * rm, 0.5 * min(hx, hy)), radius, corr_rho, corr_phi)
    n = pol.n

    def winds(w):
        psi = sig_psi * pol.sqrt_b(w[:n]); chi = sig_chi * pol.sqrt_b(w[n:])
        return psi, chi, -_dy(psi, hy) + _dx(chi, hx), _dx(psi, hx) + _dy(chi, hy)

    def A(w):                                                  # control vector -> storm-relative radial wind at the data
        _, _, u, v = winds(w)
        return np.where(obs, bx * u + by * v, 0.0)

    def AT(res):
        gu, gv = bx * res, by * res
        gpsi = -_dyT(gu, hy) + _dxT(gv, hx)
        gchi = _dxT(gu, hx) + _dyT(gv, hy)
        return np.concatenate([sig_psi * pol.sqrt_bT(gpsi), sig_chi * pol.sqrt_bT(gchi)])

    s2 = float(sigma_obs) ** 2
    w, nit = _cg(lambda p: AT(A(p)) / s2 + p, AT(d) / s2, iters, tol)
    psi, chi, u, v = winds(w)
    rms = float(np.sqrt(np.mean((A(w)[obs] - d[obs]) ** 2)))
    dom = rc <= radius
    ur = np.where(dom, u, np.nan); vrl = np.where(dom, v, np.nan)
    px, py = X - center[0], Y - center[1]
    rsafe = np.maximum(np.hypot(px, py), 1e-9)
    vt = (-py * ur + px * vrl) / rsafe
    vrad = (px * ur + py * vrl) / rsafe
    ut, vtot = ur + u0, vrl + v0
    return {"u": ut, "v": vtot, "speed": np.hypot(ut, vtot), "vt": vt, "vrad": vrad,
            "psi": np.where(dom, psi, np.nan), "chi": np.where(dom, chi, np.nan),
            "rmw_km": float(rm), "radius_km": float(radius), "rms_fit": rms, "iterations": int(nit)}
