# SPDX-License-Identifier: GPL-2.0-only
# GURT - Copyright (C) the GURT authors.
# This program is free software; you can redistribute it and/or modify it under
# the terms of the GNU General Public License version 2 as published by the
# Free Software Foundation. It is distributed WITHOUT ANY WARRANTY; see the
# file LICENSE for details.
"""GURT-edit: Neighbor-region unfolding.

The Bargen-Brown unfolder walks along each ray and compares a gate with the gates it has already corrected, so one
wrong correction is carried down the rest of the ray.  This unfolder never follows a ray.  It works in two dimensions
on touching gates (the four neighbors: one gate in and out along the ray, and the rays either side):

1. Join every pair of touching gates whose velocities differ by less than ``jump`` x Nyquist.  The connected pieces are
   *regions of continuous velocity*.  A fold shows up as a seam of jumps near 2 x Nyquist between two regions.
2. Look at every seam between two regions.  Each pair of touching gates across it says how many 2 x Nyquist steps the
   regions would have to be apart to join up; the seam's answer is the most common one, and its weight is the
   number of touching pairs.
3. Start from the largest region (taken as correctly unfolded) and settle the other regions strongest seam first,
   so a region is decided by the longest border it shares with a region that is already decided.  A region touching
   its neighbors by only a few gates, or one that would need more than ``max_fold`` steps, is left alone.
4. A region is only changed when, after the change, at least ``min_support`` of the touching pairs around it agree.

Regions smaller than ``min_region`` gates (isolated noisy gates) are never changed; they are for the despeckle filter.
This is a region-based approach in the family of James and Houze (2001); what is specific here is the strict
four-touching-gate rule, the strongest-seam-first order and the per-region support score, which is what the
"Suggest fixes" list shows.  A very large folded area that outnumbers the correctly unfolded gates is a case it
cannot decide on its own: give it a reference (previous sweep, wind) with the ordinary unfolder instead.
"""
import heapq

import numpy as np


def _full_circle(azimuth):
    """True when the first and last rays are neighbors (a 360-degree sweep)."""
    az = np.asarray(azimuth, float)
    if az.size < 3:
        return False
    d = np.abs((np.diff(az) + 180.0) % 360.0 - 180.0)
    step = float(np.median(d)) or 1.0
    seam = abs((az[0] - az[-1] + 180.0) % 360.0 - 180.0)
    return seam <= 3.0 * step and d.sum() > 300.0


def _edges(v, wrap):
    """Touching-gate pairs as flat-index arrays (a, b) over the whole grid, only where both gates are valid."""
    nr, ng = v.shape
    flat = np.arange(nr * ng).reshape(nr, ng)
    parts = [(flat[:, :-1], flat[:, 1:]), (flat[:-1, :], flat[1:, :])]
    if wrap and nr > 2:
        parts.append((flat[-1:, :], flat[:1, :]))
    a = np.concatenate([p[0].ravel() for p in parts])
    b = np.concatenate([p[1].ravel() for p in parts])
    vf = v.ravel()
    ok = np.isfinite(vf[a]) & np.isfinite(vf[b])
    return a[ok], b[ok]


def _unfold_pass(data, nyquist, jump, max_fold, min_support, min_region, wrap, azimuth, protect=None, core=0, smooth=0):
    """One pass over *data* (masked array, nrays x ngates).  Returns (new float32 masked array, info).

    info: ``labels`` (region id per gate, -1 for no data), ``k`` (steps of 2 x Nyquist added to each region),
    ``support`` (share of agreeing touching pairs around each region after the change), ``size`` (gates per region).
    """
    m = np.ma.asarray(data)
    v = np.array(np.ma.filled(m.astype("float32"), np.nan), dtype=np.float32)
    nr, ng = v.shape
    if wrap is None:
        wrap = _full_circle(azimuth) if azimuth is not None else False
    vf = v.ravel()
    T = float(jump) * float(nyquist)
    step = 2.0 * float(nyquist)
    a, b = _edges(v, wrap)
    d = vf[a] - vf[b]
    joined = np.abs(d) < T
    if smooth and smooth > 1:
        # Edge-preserving check: the pair must also agree after a median filter, so a few noisy gates sitting on a
        # fold boundary cannot join the zones on either side of it.
        from scipy import ndimage as ndi
        ok = np.isfinite(v)
        if ok.any() and not ok.all():
            idx = ndi.distance_transform_edt(~ok, return_distances=False, return_indices=True)
            filled = v[tuple(idx)]
        else:
            filled = v
        sm = ndi.median_filter(filled, size=int(smooth), mode="wrap" if wrap else "nearest").ravel()
        joined &= np.abs(sm[a] - sm[b]) < T
    if core:
        # Core gates have at least `core` agreeing neighbors.  Only core-core pairs build regions, and each other
        # gate is hung on ONE core neighbor, so a thin chain of noisy gates cannot bridge two different zones.
        n_all = nr * ng
        deg = np.bincount(a[joined], minlength=n_all) + np.bincount(b[joined], minlength=n_all)
        nval = np.bincount(a, minlength=n_all) + np.bincount(b, minlength=n_all)
        iscore = (deg >= np.minimum(int(core), nval)) & (nval > 0)
        cc = joined & iscore[a] & iscore[b]
        hang = joined & ~cc & (iscore[a] ^ iscore[b])
        sel = np.zeros(n_all, dtype=bool)
        keep = np.zeros(len(a), dtype=bool)
        for i in np.nonzero(hang)[0]:
            o = b[i] if iscore[a[i]] else a[i]      # the non-core end
            if not sel[o]:
                sel[o] = True
                keep[i] = True
        rest = joined & ~iscore[a] & ~iscore[b] & ~sel[a] & ~sel[b]
        joined = cc | keep | rest

    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    n = nr * ng
    g = coo_matrix((np.ones(int(joined.sum()), dtype=np.int8), (a[joined], b[joined])), shape=(n, n))
    _nc, lab = connected_components(g, directed=False)
    valid = np.isfinite(vf)
    lab = np.where(valid, lab, -1)
    uniq, inv = np.unique(lab[valid], return_inverse=True)       # compact region ids 0..R-1
    rid = np.full(n, -1, dtype=np.int64)
    rid[valid] = inv
    nreg = uniq.size
    size = np.bincount(inv, minlength=nreg) if nreg else np.zeros(0, int)
    has_prot = np.zeros(nreg, dtype=bool)                        # regions holding gates already unfolded in an earlier pass
    if protect is not None and nreg:
        pr = np.asarray(protect, bool).ravel()[valid]
        has_prot[np.unique(inv[pr])] = True
    k = np.zeros(nreg, dtype=np.int64)
    support = np.ones(nreg, dtype=float)
    info = {"labels": rid.reshape(nr, ng), "k": k, "support": support, "size": size}
    if nreg < 2:
        return np.ma.masked_invalid(v), info

    # seams between different regions, both regions big enough to be a region
    ra, rb = rid[a], rid[b]
    cross = (ra != rb) & (size[ra] >= min_region) & (size[rb] >= min_region)
    ca, cb, cd = ra[cross], rb[cross], d[cross]
    if ca.size == 0:
        return np.ma.masked_invalid(v), info
    mm = np.rint(cd / step).astype(np.int64)                     # k_b - k_a that would join this pair
    lo = np.minimum(ca, cb)
    hi = np.maximum(ca, cb)
    mm = np.where(ca < cb, mm, -mm)                              # express as k_hi - k_lo
    key = (lo * nreg + hi) * 11 + np.clip(mm, -5, 5) + 5
    uk, cnt = np.unique(key, return_counts=True)
    pair_id = uk // 11
    vote = (uk % 11) - 5
    # per region pair: the most common step and the total weight
    order = np.lexsort((-cnt, pair_id))
    pair_id, vote, cnt = pair_id[order], vote[order], cnt[order]
    first = np.r_[True, pair_id[1:] != pair_id[:-1]]
    tot = np.add.reduceat(cnt, np.flatnonzero(first))
    pid, pm = pair_id[first], vote[first]
    adj = {}
    for p, mval, w in zip(pid.tolist(), pm.tolist(), tot.tolist()):
        r_lo, r_hi = divmod(p, nreg)
        adj.setdefault(r_lo, []).append((r_hi, mval, w))
        adj.setdefault(r_hi, []).append((r_lo, -mval, w))

    decided = np.zeros(nreg, dtype=bool)
    resolved = np.zeros(nreg, dtype=bool)                         # decided and within max_fold: its seams count as evidence
    for start in np.argsort(-size):                              # each connected set of regions is anchored on its largest
        start = int(start)
        if decided[start] or start not in adj:
            continue
        decided[start] = True
        resolved[start] = True
        k[start] = 0
        heap = [(-w, start, nb, mval) for nb, mval, w in adj[start]]
        heapq.heapify(heap)
        while heap:
            negw, r, s, mval = heapq.heappop(heap)
            if decided[s]:
                continue
            ks = int(k[r]) + int(mval)                           # k_s - k_r = mval
            decided[s] = True
            if has_prot[s]:                                      # settled in an earlier pass: never changed, but others can be judged against it
                k[s] = 0
                resolved[s] = True
                for nb, m2, w2 in adj.get(s, ()):
                    if not decided[nb]:
                        heapq.heappush(heap, (-w2, s, nb, m2))
                continue
            if abs(ks) > max_fold:
                continue                                         # would need too many folds: leave it, do not build on it
            k[s] = ks
            resolved[s] = True
            for nb, m2, w2 in adj.get(s, ()):
                if not decided[nb]:
                    heapq.heappush(heap, (-w2, s, nb, m2))

    # support: share of touching pairs around each region that agree after the change
    after = vf.copy()
    sel = valid
    after[sel] = vf[sel] + step * k[rid[sel]]
    da = np.abs(after[a] - after[b])
    agree = da < max(T, 0.5 * float(nyquist))                    # judged on the Nyquist scale, not on the strict joining threshold
    cr = (rid[a] != rid[b]) & resolved[np.maximum(rid[a], 0)] & resolved[np.maximum(rid[b], 0)]   # seams to unresolved regions say nothing yet
    ok_cnt = np.bincount(rid[a][cr], weights=agree[cr], minlength=nreg) + np.bincount(rid[b][cr], weights=agree[cr], minlength=nreg)
    all_cnt = np.bincount(rid[a][cr], minlength=nreg) + np.bincount(rid[b][cr], minlength=nreg)
    support = np.where(all_cnt > 0, ok_cnt / np.maximum(all_cnt, 1), 1.0)
    weak = (k != 0) & (support < min_support)
    k[weak] = 0
    info.update(k=k, support=support)
    out = vf.copy()
    out[valid] = vf[valid] + step * k[rid[valid]]
    return np.ma.masked_invalid(out.reshape(nr, ng)), info


def unfold_regions(data, nyquist, jump=1.0, max_fold=1, min_support=0.7, min_region=4, wrap=None, azimuth=None,
                   passes=1, core=0, smooth=0):
    """Unfold *data* (masked array, nrays x ngates) with up to *passes* passes.  Returns (new float32 masked array, info).

    Pass 1 allows regions to move by at most ``max_fold`` steps of 2 x Nyquist (the single folds), pass 2 by at most
    2 x ``max_fold`` (so the double folds join in), pass 3 by 3 x ``max_fold``, and so on.  A region that needs more
    steps than the pass allows is left alone and not built upon, so a wrong guess about a double fold cannot
    spoil the single folds.  A gate changed in a pass is remembered (``done``) and is never
    changed again by a later pass; a region holding such gates is not moved, but other regions are still judged
    against it.  Stops early when a pass changes nothing.

    info: ``labels`` / ``k`` / ``support`` / ``size`` of the last pass (see _unfold_pass), ``pass_of`` (0 = unchanged,
    else the pass that changed the gate), ``done`` (the remembered gates) and ``changed_per_pass``.
    """
    m = np.ma.asarray(data)
    cur = m.astype("float32")
    orig = np.array(np.ma.filled(cur, np.nan), dtype=np.float32)
    done = np.zeros(orig.shape, dtype=bool)
    pass_of = np.zeros(orig.shape, dtype=np.int16)
    per_pass = []
    info = None
    for p in range(1, max(1, int(passes)) + 1):
        new, info = _unfold_pass(cur, nyquist, jump, int(max_fold) * p, min_support, min_region, wrap, azimuth,
                                 protect=done if p > 1 else None, core=core, smooth=smooth)
        nv = np.array(np.ma.filled(new, np.nan), dtype=np.float32)
        cv = np.array(np.ma.filled(cur, np.nan), dtype=np.float32)
        ch = np.isfinite(cv) & np.isfinite(nv) & ~np.isclose(cv, nv, atol=1e-3) & ~done
        per_pass.append(int(ch.sum()))
        if not ch.any():
            break
        pass_of[ch] = p
        done |= ch
        cur = np.ma.masked_invalid(nv)
    out = np.ma.masked_invalid(np.array(np.ma.filled(cur, np.nan), dtype=np.float32))
    info = dict(info or {})
    info.update(pass_of=pass_of, done=done, changed_per_pass=per_pass, original=orig)
    return out, info
