# SPDX-License-Identifier: GPL-2.0-only
"""Two-trip phase-coded I/Q decoding: SZ(n/M) (Sachidananda & Zrnic 1999) and random codes (Cho 2003).

`e` is (M, ngates) complex with pulses on axis 0; `psi` has length M+1 with psi[0] the phase of the pulse
before the dwell and psi[k+1] = psi_k.  Trip t arrives with phase psi_{k-t+1}; cohering trip 1 leaves trip 2
modulated by exp(j phi_k), phi_k = psi_{k-1} - psi_k (n pi k^2/M for SZ).
"""
import numpy as np


def sz_psi(n, M, length=None):
    """psi array (len M+1, psi[0]=psi_{-1}=0) for SZ(n/M).  The code repeats every M pulses."""
    L = length or M
    k = np.arange(L, dtype=np.float64)
    return np.concatenate([[0.0], -np.cumsum(n * np.pi * k * k / M)])


def sz_phi(n, M):
    k = np.arange(M, dtype=np.float64)
    return n * np.pi * k * k / M


def random_psi(M, seed=1):
    rng = np.random.default_rng(seed)
    return np.concatenate([[0.0], rng.uniform(0, 2 * np.pi, M)])


def psi_from_degrees(tx_deg, prev=None):
    """psi array from recorded transmit phases in degrees (IWRF tx_phase_deg) for one dwell."""
    t = np.radians(np.asarray(tx_deg, np.float64))
    return np.concatenate([[t[0] if prev is None else np.radians(prev)], t])


def cohere(e, psi, trip):
    """Multiply by exp(-j psi_{k-trip+1}) so that `trip` becomes coherent."""
    M = e.shape[0]
    s = 1 - (trip - 1)
    ph = psi[s:s + M]
    return e * np.exp(-1j * ph)[:, None]


def hann(M):
    k = np.arange(M)
    h = 0.5 * (1.0 - np.cos(2 * np.pi * (k + 0.5) / M))
    return h / np.sqrt(np.mean(h * h))          # unit rms: power is preserved


def _pp(x):
    R0 = np.mean(np.abs(x) ** 2, axis=0)
    R1 = np.mean(x[1:] * np.conj(x[:-1]), axis=0)
    R2 = np.mean(x[2:] * np.conj(x[:-2]), axis=0)
    return R0, R1, R2


def _vel(R1, nyq, sign):
    return sign * np.angle(R1) / np.pi * nyq


def _width(R0, R1, nyq):
    """Doviak & Zrnic eq. 6.27 (R0/R1 ratio): sigma_v = nyq sqrt(2 ln(R0/|R1|))/pi, nyq = lambda/(4T)."""
    a = np.abs(R1)
    with np.errstate(all="ignore"):
        w = np.where((R0 > a) & (a > 0), np.sqrt(np.log(R0 / a)), 0.0)
    return w * nyq * np.sqrt(2.0) / np.pi


def _width_prime(R1, R2, nyq):
    """eq. 6.32 (R1/R2 ratio, free of noise bias): sigma_v = nyq sqrt(2 ln(|R1|/|R2|)/3)/pi."""
    a1, a2 = np.abs(R1), np.abs(R2)
    with np.errstate(all="ignore"):
        w = np.where((a1 > a2) & (a2 > 0), np.sqrt(np.log(a1 / a2)), np.nan)
    return w * nyq * np.sqrt(2.0 / 3.0) / np.pi


def _notch(M, center_bin, width_bins):
    """Boolean (M, ng) mask True inside a circular notch of `width_bins` centered on center_bin (per gate)."""
    k = np.arange(M)[:, None]
    d = (k - np.round(center_bin)[None, :] + M / 2.0) % M - M / 2.0
    return np.abs(d) <= (width_bins / 2.0 - 0.5 + 1e-9)


def _vbin(v, nyq, M, sign):
    """spectral bin of velocity v (bin 0 = zero velocity, bin index grows with positive phase advance)."""
    return (sign * v / nyq * (M / 2.0)) % M


def _dft(x):
    return np.fft.fft(x, axis=0)


def _idft(X):
    return np.fft.ifft(X, axis=0)


_DCACHE = {}


def sz_deconv_matrix(n, M, nw, center=0, power=False):
    """Regularized inverse of |T| (or |T|^2), where T is the code + notch map on the recohered weak-trip spectrum."""
    key = (n, M, round(nw, 4), int(center) % M, power)
    if key in _DCACHE:
        return _DCACHE[key]
    c = np.exp(1j * sz_phi(n, M))
    Fm = np.fft.fft(np.eye(M), axis=0)
    Fi = np.fft.ifft(np.eye(M), axis=0)
    notch = _notch(M, np.array([float(center)]), nw * M)[:, 0]
    F = np.where(notch, 0.0, 1.0)
    T = Fm @ np.diag(np.conj(c)) @ Fi @ np.diag(F) @ Fm @ np.diag(c) @ Fi
    A = np.abs(T) ** (2 if power else 1)
    U, s, Vt = np.linalg.svd(A)
    keep = s > 1e-3 * s[0]
    D = (Vt[keep].T / s[keep]) @ U[:, keep].T
    _DCACHE[key] = D
    return D


def sz_decode(e, n, M, nyq, noise=0.0, sign=-1.0, psi=None, deconv="magnitude", clutter_notch=None):
    """Two-trip SZ(n/M) decode of a dwell e (M, ngates).  Returns dict of (ngates,) arrays:
    p1,v1,w1,p2,v2,w2 (power, m/s, m/s), strong (1 or 2: which trip was stronger), pr_db."""
    assert e.shape[0] == M
    if psi is None:
        psi = sz_psi(n, M)
    nw = 1.0 - 2.0 * n / M                                   # maximum notch width (fraction of M)
    phi = (psi[0:M] - psi[1:M + 1])[:, None]                 # phi_k = psi_{k-1} - psi_k (= n pi k^2/M for SZ)
    h = hann(M)[:, None]
    e1 = cohere(e, psi, 1) * h                               # steps 2-3
    e2 = e1 * np.exp(-1j * phi)                              # step 5 (already windowed)
    _, R1a, R2a = _pp(e1)
    _, R1b, R2b = _pp(e2)
    wa = _width_prime(R1a, R2a, nyq)                         # step 6-7
    wb = _width_prime(R1b, R2b, nyq)
    with np.errstate(all="ignore"):
        trip2 = np.where(np.isfinite(wa) & np.isfinite(wb), wa / wb > 1.0, np.abs(R1b) > np.abs(R1a))
    es = np.where(trip2[None, :], e2, e1)
    R1s = np.where(trip2, R1b, R1a)
    r1 = cohere(e, psi, 1)
    ru = np.where(trip2[None, :], r1 * np.exp(-1j * phi), r1)       # unwindowed strong series
    U0, U1, _ = _pp(ru)
    p_s = np.maximum(U0 - noise, 0.0)
    v_s = _vel(R1s, nyq, sign)
    w_s = _width(np.maximum(U0 - noise, 1e-30) if noise > 0 else U0, U1, nyq)
    E = _dft(es)                                             # step 9
    cb = _vbin(v_s, nyq, M, sign)
    nm = _notch(M, cb, nw * M)                               # step 10
    if clutter_notch is not None:
        pass                                                 # reserved: ground-clutter filter (step 4)
    F = np.where(nm, 0.0, 1.0)
    rem = np.sum(np.abs(E * F) ** 2, axis=0) / (M * M)       # Parseval, unnormalized DFT
    p_w = np.maximum(rem / (1.0 - nw) - noise, 0.0)          # step 11
    with np.errstate(all="ignore"):
        pr = 10.0 * np.log10(np.maximum(p_s, 1e-30) / np.maximum(p_w, 1e-30))
    p_s = np.where(pr < 25.0, np.maximum(p_s - p_w, 0.0), p_s)   # step 13
    ew = _idft(E * F)                                        # step 14
    ph = np.exp(np.where(trip2, +1j, -1j)[None, :] * phi)
    ew = ew * ph
    R0w, R1w, _ = _pp(ew)
    v_w = _vel(R1w, nyq, sign)                               # step 15
    Ew = _dft(ew)
    P = np.abs(Ew) ** 2 if deconv == "power" else np.abs(Ew)
    w_w = np.full(e.shape[1], np.nan)
    cbw = np.round(_vbin(v_w, nyq, M, sign)).astype(int) % M
    for c0 in np.unique(cbw[np.isfinite(v_w)]) if np.any(np.isfinite(v_w)) else []:
        sel = (cbw == c0)
        for cs in np.unique(np.round(cb[sel]).astype(int) % M):
            ss = sel & (np.round(cb).astype(int) % M == cs)
            D = sz_deconv_matrix(n, M, nw, cs, power=(deconv == "power"))
            Pm = np.maximum(D @ P[:, ss], 0.0)
            if deconv != "power":
                Pm = Pm * Pm
            k = np.arange(M)[:, None]
            R0d = np.sum(Pm, axis=0) / M
            R1d = np.sum(Pm * np.exp(2j * np.pi * k / M), axis=0) / M
            w_w[ss] = _width(R0d, R1d, nyq)
    sw = np.clip(np.nan_to_num(w_w, nan=0.0), 0.0, nyq)
    out = dict(p1=np.where(trip2, p_w, p_s), v1=np.where(trip2, v_w, v_s), w1=np.where(trip2, sw, w_s),
               p2=np.where(trip2, p_s, p_w), v2=np.where(trip2, v_s, v_w), w2=np.where(trip2, w_s, sw),
               strong=np.where(trip2, 2, 1), pr_db=pr)
    return out


def hildebrand_sekhon(P, navg=3.0):
    """Noise floor of spectra P (M, ng) by the Hildebrand-Sekhon (1974) criterion."""
    M = P.shape[0]
    S = np.sort(P, axis=0)
    n = np.arange(1, M + 1)[:, None]
    c1 = np.cumsum(S, axis=0)
    c2 = np.cumsum(S * S, axis=0)
    mean = c1 / n
    var = np.maximum(c2 / n - mean ** 2, 1e-300)
    with np.errstate(all="ignore"):
        ok = (mean ** 2 / var >= navg) | (n <= 2)
    good = np.cumprod(ok, axis=0).astype(bool)
    nn = np.maximum(good.sum(axis=0), 2)
    return mean[nn - 1, np.arange(P.shape[1])]


def _smooth5(P):
    return sum(np.roll(P, s, axis=0) for s in (-2, -1, 0, 1, 2)) / 5.0


def random_decode(e, psi, M, nyq, noise=0.0, sign=-1.0):
    """Two-trip random-phase-code decode.  Same output as sz_decode."""
    assert e.shape[0] == M
    h = hann(M)[:, None]
    ng = e.shape[1]
    e1 = cohere(e, psi, 1) * h
    e2 = cohere(e, psi, 2) * h
    R0a, R1a, R2a = _pp(e1)
    R0b, R1b, R2b = _pp(e2)
    trip2 = (np.abs(R1b) > np.abs(R1a))
    es = np.where(trip2[None, :], e2, e1)
    R1s = np.where(trip2, R1b, R1a)
    ru = np.where(trip2[None, :], cohere(e, psi, 2), cohere(e, psi, 1))
    U0, U1, _ = _pp(ru)
    p_s = np.maximum(U0 - noise, 0.0)
    v_s = _vel(R1s, nyq, sign)
    w_s = _width(np.maximum(U0 - noise, 1e-30) if noise > 0 else U0, U1, nyq)
    E = _dft(es)
    cb = _vbin(v_s, nyq, M, sign)
    # fixed 3M/4 notch gives the weak-trip power
    nm = _notch(M, cb, 0.75 * M)
    rem = np.sum(np.abs(E) ** 2 * (~nm), axis=0) / (M * M)
    p_w = np.maximum(rem * 4.0 - noise, 0.0)
    pr = 10.0 * np.log10(np.maximum(p_s, 1e-30) / np.maximum(p_w, 1e-30))
    p_s = np.where(pr < 25.0, np.maximum(p_s - p_w, 0.0), p_s)
    # adaptive notch: from the peak out to the noise floor, at most M/2 bins
    P = np.abs(E) ** 2
    Ps = _smooth5(P)
    nf = hildebrand_sekhon(Ps)
    pk = np.round(cb).astype(int) % M
    idx = np.arange(ng)
    inn = np.zeros((M, ng), bool)
    inn[pk, idx] = True
    left = np.ones(ng, bool)
    right = np.ones(ng, bool)
    for d in range(1, M // 4 + 1):
        l = (pk - d) % M
        r = (pk + d) % M
        left &= Ps[l, idx] > nf
        right &= Ps[r, idx] > nf
        inn[l, idx] |= left
        inn[r, idx] |= right
    ew = _idft(E * (~inn))
    ps_ = psi[1:M + 1][:, None]
    pw1 = psi[0:M][:, None]
    d1 = np.exp(-1j * (pw1 - ps_))            # strong trip 1 -> weak trip 2
    d2 = np.exp(+1j * (pw1 - ps_))            # strong trip 2 -> weak trip 1
    ew = ew * np.where(trip2[None, :], d2, d1)
    R0w, R1w, _ = _pp(ew)
    v_w = _vel(R1w, nyq, sign)
    Ew = _dft(ew)
    Pw = np.abs(Ew) ** 2
    nfw = hildebrand_sekhon(_smooth5(Pw))
    # keep only the coherent part: the contiguous run of bins above the noise floor around the weak peak
    Pws = _smooth5(Pw)
    pkw = np.argmax(Pws, axis=0)
    keep = np.zeros((M, ng), bool)
    keep[pkw, idx] = True
    lf = np.ones(ng, bool)
    rt = np.ones(ng, bool)
    for d in range(1, M // 2):
        l = (pkw - d) % M
        r = (pkw + d) % M
        lf &= Pws[l, idx] > nfw
        rt &= Pws[r, idx] > nfw
        keep[l, idx] |= lf
        keep[r, idx] |= rt
    Pc = np.where(keep, Pw, 0.0)
    k = np.arange(M)[:, None]
    R0d = np.sum(Pc, axis=0) / M
    R1d = np.sum(Pc * np.exp(2j * np.pi * k / M), axis=0) / M
    w_w = np.clip(_width(R0d, R1d, nyq), 0.0, nyq)
    return dict(p1=np.where(trip2, p_w, p_s), v1=np.where(trip2, v_w, v_s), w1=np.where(trip2, w_w, w_s),
                p2=np.where(trip2, p_s, p_w), v2=np.where(trip2, v_s, v_w), w2=np.where(trip2, w_s, w_w),
                strong=np.where(trip2, 2, 1), pr_db=pr)


def parse_spec(spec):
    """'sz8_64' / 'sz12_64' / 'sz16_64' (any szN_M), 'random[:SEED]' or 'file:PATH' (transmit phases in degrees,
    .npy or text, one per pulse, repeated if the file is shorter than the data).
    Returns dict(kind, n, M, table) where table[c] = psi of code index c (radians), period len(table)."""
    sp = (spec or "").strip().lower()
    if sp.startswith("sz"):
        n, M = (int(x) for x in sp[2:].split("_"))
        if M % n or (n * M) % 2 or n * 4 >= M * 2:
            raise ValueError(f"SZ({n}/{M}): need n dividing M, n*M even and n < M/2")
        return dict(kind="sz", n=n, M=M, table=sz_psi(n, M)[1:])
    if sp.startswith("random"):
        seed = int(sp.split(":")[1]) if ":" in sp else 1
        M = 64
        return dict(kind="random", n=0, M=M, table=random_psi(M, seed)[1:])
    if sp.startswith("file:"):
        path = spec.strip()[5:]
        t = np.load(path) if path.endswith(".npy") else np.loadtxt(path)
        t = np.radians(np.asarray(t, np.float64).ravel())
        return dict(kind="random", n=0, M=64, table=t)
    raise ValueError(f"unknown phase code {spec!r}: use szN_M (e.g. sz8_64), random[:SEED] or file:PATH")


def psi_window(cfg, g0, M, offset, sign):
    """psi array (M+1) for a dwell whose first pulse has global index g0 (psi[0] = the pulse before it)."""
    t = cfg["table"]
    idx = (g0 + offset + np.arange(-1, M)) % len(t)
    return sign * t[idx]


def coherence_score(h, cfg, offset, sign, M=None, ndwell=12):
    """Power-weighted lag-1 coherence of the first trip after removing the code: high when the code is right."""
    M = M or cfg["M"]
    nd = min(ndwell, h.shape[0] // M)
    num = den = 0.0
    for i in range(nd):
        g0 = i * M
        x = cohere(np.asarray(h[g0:g0 + M]).astype(np.complex128), psi_window(cfg, g0, M, offset, sign), 1)
        num += np.sum(np.abs(np.mean(x[1:] * np.conj(x[:-1]), axis=0)))
        den += np.sum(np.mean(np.abs(x) ** 2, axis=0))
    return num / den if den > 0 else 0.0


def find_alignment(h, cfg, signs=(1.0, -1.0), progress=None):
    """Search code offset (0..period-1) and sign that make the first trip coherent.  Returns (offset, sign, best, second)."""
    L = len(cfg["table"])
    if cfg["kind"] == "sz":
        L = cfg["M"] // cfg["n"]          # offsets that differ by the period of c_k give the same decode (constant phase only)
    res = []
    for sg in signs:
        for o in range(L):
            res.append((coherence_score(h, cfg, o, sg), o, sg))
    res.sort(reverse=True)
    return res[0][1], res[0][2], res[0][0], res[1][0]


def decode_rays(h, starts, lens, base, cfg, offset, sign, nyq, noise, vel_sign):
    """Decode each ray (first M pulses) -> dict of float32 (nrays, ngates) arrays p1 v1 w1 p2 v2 w2 strong pr_db."""
    M = cfg["M"]
    nr, ng = len(starts), h.shape[1]
    keys = ("p1", "v1", "w1", "p2", "v2", "w2", "strong", "pr_db")
    out = {k: np.full((nr, ng), np.nan, np.float32) for k in keys}
    for r in range(nr):
        s, n = int(starts[r]), int(lens[r])
        if n < M:
            continue
        e = np.asarray(h[s:s + M]).astype(np.complex128)       # h may be 16-bit codes (CodedIQ)
        psi = psi_window(cfg, base + s, M, offset, sign)
        if cfg["kind"] == "sz":
            o = sz_decode(e, cfg["n"], M, nyq, noise=noise, sign=vel_sign, psi=psi)
        else:
            o = random_decode(e, psi, M, nyq, noise=noise, sign=vel_sign)
        for k in keys:
            out[k][r] = o[k]
    return out
