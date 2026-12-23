# SPDX-License-Identifier: GPL-2.0-only
# GURT - Copyright (C) the GURT authors.
# This program is free software; you can redistribute it and/or modify it under
# the terms of the GNU General Public License version 2 as published by the
# Free Software Foundation. It is distributed WITHOUT ANY WARRANTY; see the
# file LICENSE for details.
"""GURT-edit: Suggested fixes: find spots in a sweep where GURT's own unfolder or despeckle filter would change data, group
them into small regions and score each, so a person can accept the ones they agree with.

Nothing is changed here.  Every suggestion carries a ready-to-run ``region_edit`` recipe step (a disc around the
cluster), so accepting it is just running that step, and it can be saved and replayed like any other recipe step.
"""
import numpy as np

from edit.region import apply_region_edit, gate_xy


def seam_confidence(old, new, sel):
    """How much smoother the change makes the surroundings: 1 - (mean jump between touching gates after) / (before),
    over the touching pairs that have a gate in *sel* and data in both versions.  0 = no smoother (or rougher)."""
    jb, ja = [], []
    for sl_a, sl_b in (((slice(None), slice(None, -1)), (slice(None), slice(1, None))),
                       ((slice(None, -1), slice(None)), (slice(1, None), slice(None)))):
        use = (sel[sl_a] | sel[sl_b]) & np.isfinite(old[sl_a]) & np.isfinite(old[sl_b]) & np.isfinite(new[sl_a]) & np.isfinite(new[sl_b])
        jb.append(np.abs(old[sl_a] - old[sl_b])[use])
        ja.append(np.abs(new[sl_a] - new[sl_b])[use])
    jb, ja = np.concatenate(jb), np.concatenate(ja)
    if jb.size == 0 or jb.mean() <= 0:
        return 0.0
    return float(np.clip(1.0 - ja.mean() / jb.mean(), 0.0, 1.0))


def _clusters(changed, grow=2):
    from scipy import ndimage
    grown = ndimage.binary_dilation(changed, structure=np.ones((3, 3), bool), iterations=grow)
    lab, n = ndimage.label(grown)
    lab = np.where(changed, lab, 0)
    return lab, n


def suggest_fixes(sweep, field, nyquist=None, kinds=("regions", "despeckle"), max_suggestions=40, max_radius_km=3.0,
                  unfold_radius=2, unfold_thresh=0.8, regions_jump=1.0, regions_max_fold=1,
                  regions_min_support=0.7, regions_min_region=4, despeckle_radius=2, despeckle_min_good=10, min_gates=2):
    """List of suggestions, biggest first.  Each is a dict with kind, center_km, radius_km, gates, confidence (0..1)
    and step (a recipe ``region_edit`` step for this field)."""
    data = np.ma.asarray(sweep.fields[field])
    old = np.array(np.ma.filled(data.astype("float32"), np.nan), dtype=np.float32)
    gx, gy = gate_xy(sweep)
    rng = np.asarray(sweep.ranges, float) / 1000.0
    gstep = float(np.median(np.diff(rng))) if rng.size > 1 else 0.25
    whole = {"disc": [0.0, 0.0, float(rng[-1]) * 2 + 1.0]}                       # covers the whole sweep
    out = []
    for kind in kinds:
        if kind == "unfold":
            if not nyquist or nyquist <= 0:
                continue
            res, _n = apply_region_edit(sweep, data, "unfold_local", whole, nyquist=nyquist,
                                        radius=unfold_radius, thresh=unfold_thresh)
            new = np.array(np.ma.filled(res, np.nan), dtype=np.float32)
            changed = np.isfinite(old) & np.isfinite(new) & ~np.isclose(old, new, atol=1e-3)
            step = {"op": "region_edit", "field": field, "mode": "unfold_local", "nyquist": float(nyquist),
                    "radius": int(unfold_radius), "thresh": float(unfold_thresh)}
            label = "velocity looks folded"
        elif kind == "regions":
            if not nyquist or nyquist <= 0:
                continue
            from edit.unfold_regions import unfold_regions
            res, info = unfold_regions(data, nyquist, jump=regions_jump, max_fold=regions_max_fold,
                                       min_support=regions_min_support, min_region=regions_min_region,
                                       azimuth=sweep.azimuth)
            new = np.array(np.ma.filled(res, np.nan), dtype=np.float32)
            changed = np.isfinite(old) & np.isfinite(new) & ~np.isclose(old, new, atol=1e-3)
            step = {"op": "region_edit", "field": field, "mode": "unfold_regions", "nyquist": float(nyquist),
                    "jump": float(regions_jump), "max_fold": int(regions_max_fold),
                    "min_support": float(regions_min_support), "min_region": int(regions_min_region)}
            label = "region looks folded"
            if not changed.any():
                continue
            groups = []
            for rid in np.flatnonzero(info["k"] != 0):
                sel = info["labels"] == rid
                if int(sel.sum()) >= min_gates:
                    groups.append(sel)
            for sel in groups:
                cnt = int(sel.sum())
                cx, cy = float(gx[sel].mean()), float(gy[sel].mean())
                r = max(float(np.hypot(gx[sel] - cx, gy[sel] - cy).max()) + gstep, 0.3)
                st = dict(step)
                st["region"] = {"disc": [round(cx, 3), round(cy, 3), round(r, 3)]}
                out.append({"kind": kind, "label": label, "center_km": [cx, cy], "radius_km": r, "gates": cnt,
                            "confidence": seam_confidence(old, new, sel), "step": st})
            continue
        elif kind == "despeckle":
            res, _n = apply_region_edit(sweep, data, "despeckle_local", whole, radius=despeckle_radius,
                                        min_good=despeckle_min_good)
            new = np.array(np.ma.filled(res, np.nan), dtype=np.float32)
            changed = np.isfinite(old) & ~np.isfinite(new)
            good = np.isfinite(old).astype(float)
            pad = np.pad(good, despeckle_radius)
            h, w = good.shape
            k = 2 * despeckle_radius + 1
            nb = sum(pad[i:i + h, j:j + w] for i in range(k) for j in range(k)) - good
            step = {"op": "region_edit", "field": field, "mode": "despeckle_local",
                    "radius": int(despeckle_radius), "min_good": int(despeckle_min_good)}
            label = "isolated speckle"
        else:
            continue
        if not changed.any():
            continue
        lab, n = _clusters(changed)
        groups = []
        for i in range(1, n + 1):
            sel = lab == i
            if int(sel.sum()) < min_gates:
                continue
            cx, cy = float(gx[sel].mean()), float(gy[sel].mean())
            if float(np.hypot(gx[sel] - cx, gy[sel] - cy).max()) <= max_radius_km:
                groups.append(sel)
                continue
            # a very large cluster is split into cells so that each suggestion stays a small, reviewable region
            cell = 2.0 * max_radius_km / 1.5
            key = np.floor(gx / cell).astype(np.int64) * 100003 + np.floor(gy / cell).astype(np.int64)
            for kv in np.unique(key[sel]):
                sub = sel & (key == kv)
                if int(sub.sum()) >= min_gates:
                    groups.append(sub)
        for sel in groups:
            cnt = int(sel.sum())
            cx, cy = float(gx[sel].mean()), float(gy[sel].mean())
            r = max(float(np.hypot(gx[sel] - cx, gy[sel] - cy).max()) + gstep, 0.3)
            if kind == "unfold":
                conf = seam_confidence(old, new, sel)
            else:
                # share of the removed gates that were already nearly alone (at most half the required neighbors)
                conf = float(np.mean(nb[sel] <= 0.5 * despeckle_min_good))
            s = dict(step)
            s["region"] = {"disc": [round(cx, 3), round(cy, 3), round(r, 3)]}
            out.append({"kind": kind, "label": label, "center_km": [cx, cy], "radius_km": r, "gates": cnt,
                        "confidence": conf, "step": s})
    out.sort(key=lambda d: (d["kind"] == "despeckle", -d["gates"], -d["confidence"]))   # folds first, then biggest
    return out[:max_suggestions]
