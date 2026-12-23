# SPDX-License-Identifier: GPL-2.0-only
"""GURT-edit: Global (quality-guided) velocity dealiasing of a sweep: the gates are unwrapped in order of reliability, so a fold
error in noisy data cannot spread through good data. libgurt does the work (gurt_unwrap); the numpy/heapq version
below is the same algorithm for libraries without it. See libgurt/src/unwrap.c for the description."""
import heapq
import warnings

import numpy as np

try:
    import gurt_native as _gn
except Exception:                                   # pragma: no cover
    _gn = None


def _native():
    import os
    if os.environ.get("GURT_NO_NATIVE") or _gn is None:
        return None
    try:
        return _gn if _gn.has_unwrap() else None
    except Exception:
        return None


def unwrap_py(v, nyq, q=None, wrap=False, anchor=True, qmin=0.0, fill=0):
    v = np.asarray(v, np.float32)
    nr, ng = v.shape
    ny = np.broadcast_to(np.asarray(nyq, np.float64), (nr,))
    fin0 = np.isfinite(v)
    fin = fin0 if q is None else fin0 & (np.nan_to_num(np.asarray(q, np.float32), nan=-1.0) >= qmin)
    v64 = v.astype(np.float64)
    qq = np.ones((nr, ng)) if q is None else np.asarray(q, np.float32).astype(np.float64)
    qq = np.where(np.isfinite(qq), np.clip(qq, 1e-3, 1.0), 1e-3)
    s = np.zeros((nr, ng)); k = np.zeros((nr, ng))
    T = 2.0 * ny[:, None]
    for dr, dg in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        if dr:
            w = np.roll(v64, -dr, axis=0); wf = np.roll(fin, -dr, axis=0)
            if not wrap:
                if dr == -1: wf[0] = False
                else: wf[-1] = False
        else:
            w = np.full_like(v64, np.nan); wf = np.zeros_like(fin)
            if dg == -1: w[:, 1:] = v64[:, :-1]; wf[:, 1:] = fin[:, :-1]
            else: w[:, :-1] = v64[:, 1:]; wf[:, :-1] = fin[:, 1:]
        with np.errstate(invalid="ignore"):
            dv = w - v64
            dv = dv - T * np.floor(dv / T + 0.5)
        m = wf & fin
        s += np.where(m, dv * dv / (ny[:, None] ** 2), 0.0); k += m
    pq = qq / (1.0 + 10.0 * np.where(k > 0, s / np.maximum(k, 1), 1.0))
    pq = np.where(fin, pq, -1.0)
    out = np.full((nr, ng), np.nan, np.float32)
    st = np.zeros((nr, ng), np.uint8)
    idxs = np.flatnonzero(fin.ravel())
    order = idxs[np.lexsort((idxs, -pq.ravel()[idxs]))]
    pqf, vf, of, stf, finf = pq.ravel(), v64.ravel(), out.ravel(), st.ravel(), fin.ravel()
    nbrs = [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b]
    def around(i):
        r, g = divmod(i, ng)
        for a, b in nbrs:
            rr, gg = r + a, g + b
            if wrap: rr %= nr
            elif rr < 0 or rr >= nr: continue
            if gg < 0 or gg >= ng: continue
            yield rr * ng + gg
    nreg = 0
    for seed in order:
        seed = int(seed)
        if stf[seed]: continue
        of[seed] = vf[seed]; stf[seed] = 2
        members = [seed]; heap = []
        cur = seed
        while True:
            for j in around(cur):
                if not stf[j] and finf[j]:
                    stf[j] = 1; heapq.heappush(heap, (-pqf[j], j))
            if not heap: break
            _, cur = heapq.heappop(heap)
            sw = sp = 0.0
            for j in around(cur):
                if stf[j] == 2:
                    sw += pqf[j]; sp += pqf[j] * float(of[j])
            pred = sp / sw if sw > 0 else vf[cur]
            t2 = 2.0 * ny[cur // ng]
            of[cur] = np.float32(vf[cur] + t2 * np.floor((pred - vf[cur]) / t2 + 0.5))
            stf[cur] = 2; members.append(cur)
        if anchor:
            mem = np.array(members)
            vals = np.sort(of[mem])
            med = float(vals[len(mem) // 2])
            kf = int(np.floor(med / (2.0 * ny[int(mem[len(mem) // 2]) // ng]) + 0.5))
            if kf:
                of[mem] -= (2.0 * ny[mem // ng] * kf).astype(np.float32)
        nreg += 1
    if fill > 0 and q is not None:
        use = fin.copy()
        for _ in range(fill):
            snap = np.where(use, out.astype(np.float64), np.nan)
            stack = []
            for dr in range(-2, 3):
                if wrap:
                    sh = np.roll(snap, -dr, axis=0)
                else:
                    sh = np.full_like(snap, np.nan)
                    lo, hi = max(0, -dr), min(nr, nr - dr)
                    sh[lo:hi] = snap[lo + dr:hi + dr]
                for dg in range(-3, 4):
                    a = np.full_like(snap, np.nan)
                    if dg >= 0: a[:, :ng - dg] = sh[:, dg:]
                    else: a[:, -dg:] = sh[:, :ng + dg]
                    stack.append(a)
            A = np.stack(stack)
            cnt = np.isfinite(A).sum(axis=0)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                med = np.nanmedian(A, axis=0)
            todo = fin0 & ~use & (cnt >= 5)
            if not todo.any():
                break
            t2 = 2.0 * ny[:, None]
            newv = v64 + t2 * np.floor((med - v64) / t2 + 0.5)
            out = np.where(todo, newv.astype(np.float32), out)
            use = use | todo
    keep = fin0 & ~np.isfinite(out)
    out[keep] = v[keep]
    return out, nreg


def unwrap_sweep(v, nyq, q=None, wrap=False, anchor=True, qmin=0.0, fill=0):
    """v: masked array or array [nrays, ngates]; returns (masked float32 array, n_regions, n_changed)."""
    x = np.ma.filled(np.ma.asarray(v, np.float32), np.nan) if isinstance(v, np.ma.MaskedArray) else np.asarray(v, np.float32)
    qa = None
    if q is not None:
        qa = np.ma.filled(np.ma.asarray(q, np.float32), 0.0) if isinstance(q, np.ma.MaskedArray) else np.asarray(q, np.float32)
    nat = _native()
    out, nreg = nat.unwrap(x, nyq, qa, wrap, anchor, qmin, fill) if nat else unwrap_py(x, nyq, qa, wrap, anchor, qmin, fill)
    changed = int(np.sum(np.isfinite(x) & (np.abs(out - x) > 1e-3)))
    return np.ma.masked_invalid(out), nreg, changed
