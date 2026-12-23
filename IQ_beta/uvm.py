# SPDX-License-Identifier: GPL-2.0-only
"""Numpy versions of libgurt's unfolded-velocity matching (gurt_uvm_batch) and 2-D false-dealias
correction (gurt_fdc) -- same algorithm, used when the native library is missing or too old.
See libgurt/src/dealias.c for the description (Trunk & Brockett 1993; Cho 2005, 2010)."""
import numpy as np


def _wmedian_sorted(v, w):
    """Weighted median along axis 0 of value-sorted v [k, ...] with weights w (same shape):
    first value whose cumulative weight reaches half the total (mean with the next on an exact tie)."""
    tot = w.sum(axis=0)
    cum = np.cumsum(w, axis=0)
    hit = cum >= 0.5 * tot
    i = np.argmax(hit, axis=0)
    take = lambda a, ix: np.take_along_axis(a, ix[None], axis=0)[0]  # noqa: E731
    val = take(v, i)
    c = take(cum, i)
    nxt_i = np.minimum(i + 1, v.shape[0] - 1)
    nxt = take(v, nxt_i)
    tie = (np.abs(c - 0.5 * tot) <= 1e-12 * tot) & (i + 1 < v.shape[0]) & np.isfinite(nxt) \
        & (take(w, nxt_i) > 0)
    val = np.where(tie, 0.5 * (val + nxt), val)
    return np.where(tot > 0, val, v[v.shape[0] // 2])


def uvm(vel, va, w=None, vmax=50.0, window=0, dev_lim=0.0, pick=1):
    """vel [..., m] (NaN = unusable), va [m] unambiguous velocities, w [..., m] weights or None.
    Returns (v, v_alt, fail) with the leading shape of vel."""
    vel = np.asarray(vel, np.float64)
    va = np.asarray(va, np.float64)
    lead, m = vel.shape[:-1], vel.shape[-1]
    V = vel.reshape(-1, m)
    n = V.shape[0]
    W = np.ones_like(V) if w is None else np.asarray(w, np.float64).reshape(-1, m)
    W = np.where(np.isfinite(W), np.maximum(W, 1e-6), 1.0)
    valid = np.isfinite(V) & (va > 0)
    nvalid = valid.sum(axis=1)
    cands, cw, cp = [], [], []
    for p in range(m):
        kmax = int(np.ceil(vmax / (2.0 * va[p]))) + 1
        for k in range(-kmax, kmax + 1):
            c = V[:, p] + 2.0 * k * va[p]
            ok = valid[:, p] & (np.abs(c) <= vmax)
            cands.append(np.where(ok, c, np.inf)); cw.append(np.where(ok, W[:, p], 0.0)); cp.append(np.full(n, p))
    C = np.stack(cands); CW = np.stack(cw); CP = np.stack(cp)
    order = np.argsort(C, axis=0, kind="stable")
    C = np.take_along_axis(C, order, 0); CW = np.take_along_axis(CW, order, 0)
    ncand = np.isfinite(C).sum(axis=0)
    npw = np.where(window > 0, np.minimum(window, nvalid), nvalid) if window else nvalid
    npw = np.maximum(npw, 1)
    out_v = np.full(n, np.nan); out_a = np.full(n, np.nan); fail = np.ones(n, bool)
    first = np.nanmax(np.where(valid, V, -np.inf), axis=1)    # any valid value; replaced below
    firstv = np.array([V[i, valid[i].argmax()] if valid[i].any() else np.nan for i in range(n)]) \
        if n < 1 else np.where(valid.any(axis=1), V[np.arange(n), valid.argmax(axis=1)], np.nan)
    del first
    one = nvalid >= 1
    out_v[one] = firstv[one]; out_a[one] = firstv[one]
    multi = (nvalid >= 2) & (ncand >= npw)
    if multi.any():
        for L in np.unique(npw[multi]):
            sel = np.where(multi & (npw == L))[0]
            Cs, Ws = C[:, sel], CW[:, sel]
            nq = Cs.shape[0] - L + 1
            wm = np.empty((nq, sel.size)); dv = np.empty((nq, sel.size))
            for q in range(nq):
                a, b = Cs[q:q + L], Ws[q:q + L]
                with np.errstate(invalid="ignore"):
                    wq = _wmedian_sorted(a, b)
                    tot = b.sum(axis=0)
                    d = (b * np.abs(a - wq)).sum(axis=0) / np.where(tot > 0, tot, np.nan)
                wm[q] = wq; dv[q] = np.where(np.isfinite(d) & np.isfinite(a).all(axis=0), d, np.inf)
            qb = np.argmin(dv, axis=0)
            cols = np.arange(sel.size)
            best = dv[qb, cols]
            vv = wm[qb, cols]
            if pick:
                bi = qb.copy(); bw = np.full(sel.size, -1.0)
                for j in range(L):
                    ww_ = Ws[np.minimum(qb + j, Cs.shape[0] - 1), cols]
                    take = ww_ > bw
                    bw = np.where(take, ww_, bw); bi = np.where(take, qb + j, bi)
                vv = Cs[bi, cols]
            qq = np.arange(nq)[:, None]
            dv2 = np.where(np.abs(qq - qb[None]) < L, np.inf, dv)
            qa = np.argmin(dv2, axis=0)
            alt = np.where(np.isfinite(dv2[qa, cols]), wm[qa, cols], vv)
            good = np.isfinite(best)
            out_v[sel[good]] = vv[good]; out_a[sel[good]] = alt[good]
            fail[sel] = (best > dev_lim) if dev_lim > 0 else False
    fail[(nvalid < 2) | ~multi] = True
    # single usable estimate / too few candidates: C returns that value with fail set
    return out_v.reshape(lead), out_a.reshape(lead), fail.reshape(lead)


def fdc(v, nyq, sqi=None, ry=1, rg=2, wrap=True, tol=0.0, sqi_lim=0.4, replace=False, min_n=1):
    """2-D false-dealias correction of v [nrays, ngates]; returns (new v, n_changed). See gurt_fdc."""
    v = np.asarray(v, np.float32)
    nr, ng = v.shape
    nyq = np.broadcast_to(np.asarray(nyq, np.float64), (nr,))
    orig = v.astype(np.float64)
    S = np.ones_like(orig) if sqi is None else np.asarray(sqi, np.float64)
    S = np.where(np.isfinite(S) & (S > 1e-6), S, 1e-6)
    vals, wts = [], []
    for dr in range(-ry, ry + 1):
        if wrap:
            sh = np.roll(orig, -dr, axis=0); sw_ = np.roll(S, -dr, axis=0)
        else:
            sh = np.full_like(orig, np.nan); sw_ = np.zeros_like(orig)
            lo, hi = max(0, -dr), min(nr, nr - dr)
            sh[lo:hi] = orig[lo + dr:hi + dr]; sw_[lo:hi] = S[lo + dr:hi + dr]
        for dg in range(-rg, rg + 1):
            a = np.full_like(orig, np.nan); b = np.zeros_like(orig)
            if dg >= 0:
                a[:, :ng - dg] = sh[:, dg:]; b[:, :ng - dg] = sw_[:, dg:]
            else:
                a[:, -dg:] = sh[:, :ng + dg]; b[:, -dg:] = sw_[:, :ng + dg]
            vals.append(a); wts.append(np.where(np.isfinite(a), b, 0.0))
    A = np.stack(vals); B = np.stack(wts)
    cnt = np.isfinite(A).sum(axis=0)
    order = np.argsort(np.where(np.isfinite(A), A, np.inf), axis=0, kind="stable")
    As = np.take_along_axis(A, order, 0); Bs = np.take_along_axis(B, order, 0)
    vwm = _wmedian_sorted(np.where(np.isfinite(As), As, np.inf), Bs)
    nq = nyq[:, None]
    t = np.where(tol > 0, tol, nq) * np.ones_like(orig)
    fin = np.isfinite(orig) & (cnt >= max(1, min_n)) & (t > 0)
    d0 = np.abs(orig - vwm)
    need = fin & (d0 > t)
    bestv = orig.copy(); bestd = d0.copy()
    for f in range(-3, 4):
        cv = orig + 2.0 * f * nq
        d = np.abs(cv - vwm)
        better = (nq > 0) & (d < bestd)
        bestv = np.where(better, cv, bestv); bestd = np.where(better, d, bestd)
    newv = np.where(bestd <= t, bestv, np.where(replace | ((sqi is not None) & (S < sqi_lim)), vwm, orig))
    out = np.where(need, newv, orig)
    ch = need & (out.astype(np.float32) != v)
    return out.astype(np.float32), int(ch.sum())
