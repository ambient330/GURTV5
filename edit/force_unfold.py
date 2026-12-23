# SPDX-License-Identifier: GPL-2.0-only
"""GURT-edit: Force-unfold chosen gates: shift each by whole multiples of 2 x Nyquist (Taste Test Widget: double-click a bin).

The shift is chosen from the surrounding data, not from a fixed center: the reference is the median of the valid gates
in the window around the gate (the selected gates themselves left out, so a chosen gate cannot vouch for itself)."""
import numpy as np


def force_unfold_gates(data, ai, gi, nyquist, direction=0, max_steps=3, ring=1):
    """New values for the gates (ai[i], gi[i]) of the 2-D (rays x gates) *data*.

    direction  0   automatic: k = round((reference - v) / (2 Nyquist)), limited to +-max_steps (k may be 0:
                   the gate already agrees with its surroundings and is left alone)
               +1 / -1   exactly one step, v + 2 Nyquist or v - 2 Nyquist, whatever the surroundings say
    ring       the reference window is (2 ring + 1) gates on a side; azimuth wraps when the rays close a circle
    Returns (new_values float32, k int array, ref float array).  NaN gates and gates with no reference (auto) keep k = 0."""
    ai = np.asarray(ai, int)
    gi = np.asarray(gi, int)
    if not nyquist or nyquist <= 0:
        raise ValueError("force_unfold needs a positive nyquist")
    arr = np.array(np.ma.filled(np.ma.asarray(data, float), np.nan), dtype=np.float64)
    nr, ng = arr.shape
    step = 2.0 * float(nyquist)
    sel = np.zeros(arr.shape, bool)
    sel[ai, gi] = True
    pool = np.where(sel, np.nan, arr)
    vals = arr[ai, gi]
    new = vals.astype(np.float32).copy()
    k = np.zeros(len(ai), int)
    ref = np.full(len(ai), np.nan)
    for i in range(len(ai)):
        if not np.isfinite(vals[i]):
            continue
        rows = np.arange(ai[i] - ring, ai[i] + ring + 1) % nr      # a sector's ends just wrap onto far-away rays
        cols = np.arange(max(0, gi[i] - ring), min(ng, gi[i] + ring + 1))
        win = pool[np.ix_(rows, cols)]
        win = win[np.isfinite(win)]
        if win.size:
            ref[i] = float(np.median(win))
        if direction:
            k[i] = 1 if direction > 0 else -1
        elif np.isfinite(ref[i]):
            k[i] = int(np.clip(np.round((ref[i] - vals[i]) / step), -max_steps, max_steps))
        new[i] = np.float32(vals[i] + k[i] * step)
    return new, k, ref
