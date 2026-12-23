# SPDX-License-Identifier: GPL-2.0-only
# GURT - Copyright (C) the GURT authors.
# This program is free software; you can redistribute it and/or modify it under
# the terms of the GNU General Public License version 2 as published by the
# Free Software Foundation. It is distributed WITHOUT ANY WARRANTY; see the
# file LICENSE for details.
"""ctypes binding for libgurt (see ../include/gurt.h).

    import gurt_native as gn
    out, n_removed, n_passes = gn.despeckle(masked_array, radius=2, min_good=10)

Every function takes / returns numpy masked arrays (or plain float arrays with
NaN for missing), never modifies its input, and accepts an optional boolean
`region` of the same shape: gates outside it are left untouched (the brush /
polygon footprint), though neighbors there still count as context.

`available()` tells whether the shared library was found; GURT can fall back
to its Python implementations when it was not.
"""

import ctypes as C
import os
import sys

import numpy as np

LIB_GENERATION = 2      # libgurt v2: binaries are gurtii.dll / libgurtii.so / libgurtii.dylib (the v1 names are still found)
_LIB = None
_ERR = None
_PATH = None


def _candidates():
    here = os.path.dirname(os.path.abspath(__file__))
    names = {"win32": ["gurtii.dll", "gurt.dll", "libgurt.dll"], "darwin": ["libgurtii.dylib", "libgurt.dylib"]}.get(
        sys.platform, ["libgurtii.so", "libgurt.so"])
    root = os.path.join(here, "..")
    dirs = [os.environ.get("LIBGURT_DIR", ""), here, root, os.path.join(root, "build"),
            os.path.join(root, "build", "Release"), os.path.join(root, "build", "Debug")]
    if sys.platform == "win32":
        dirs.append(os.path.join(root, "prebuilt", "windows-x64"))
    if getattr(sys, "frozen", False):      # PyInstaller: modules live in the archive, files in _internal / next to the exe
        base = getattr(sys, "_MEIPASS", "") or os.path.dirname(sys.executable)
        exe = os.path.dirname(sys.executable)
        for b in (exe, base):
            dirs += [b, os.path.join(b, "libgurt"), os.path.join(b, "libgurt", "prebuilt", "windows-x64"),
                     os.path.join(b, "libgurt", "build")]
    for d in dirs:
        for n in names:
            if d:
                yield os.path.join(d, n)


def _load():
    global _LIB, _ERR, _PATH
    if _LIB is not None or _ERR is not None:
        return _LIB
    for path in _candidates():
        if os.path.exists(path):
            try:
                if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
                    try:
                        os.add_dll_directory(os.path.dirname(os.path.abspath(path)))
                    except OSError:
                        pass
                lib = C.CDLL(path)
                _bind(lib)
                _LIB = lib
                _PATH = os.path.abspath(path)
                return _LIB
            except OSError as e:
                _ERR = str(e)
    _ERR = _ERR or ("libgurt not found for this platform (" + sys.platform + "); build it per libgurt/README.md"
                    + ("; searched next to the exe, _internal/libgurt/prebuilt/windows-x64 and LIBGURT_DIR"
                       if getattr(sys, "frozen", False) else ""))
    return None


def available():
    return _load() is not None


def status():
    """(loaded library path or None, error text or None, files searched that exist)"""
    _load()
    return _PATH, _ERR, [p for p in _candidates() if os.path.exists(p)]


def _bind(lib):
    f32p = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS,WRITEABLE")
    f32c = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
    f64c = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    f64p = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS,WRITEABLE")
    u8c = np.ctypeslib.ndpointer(np.uint8, flags="C_CONTIGUOUS")
    opt = lambda t: C.c_void_p            # noqa: E731  (NULL-able pointer argument)
    lib.gurt_version.restype = C.c_char_p
    lib.gurt_despeckle.argtypes = [f32p, C.c_int32, C.c_int32, C.c_int32, C.c_int32, C.c_int32,
                                   C.c_int32, C.c_void_p, C.POINTER(C.c_int64), C.POINTER(C.c_int32)]
    lib.gurt_despeckle.restype = C.c_int
    lib.gurt_deglitch.argtypes = [f32p, C.c_int32, C.c_int32, f64c, C.c_int32, C.c_double,
                                  C.c_int32, C.c_int32, C.c_int32, C.c_void_p, C.c_void_p,
                                  C.c_void_p, C.c_void_p, C.c_void_p,
                                  C.POINTER(C.c_int64), C.POINTER(C.c_int32)]
    lib.gurt_deglitch.restype = C.c_int
    lib.gurt_gapfill.argtypes = [f32p, C.c_int32, C.c_int32, C.c_int32, C.c_int32, C.c_int32,
                                 C.c_void_p, C.c_void_p, C.POINTER(C.c_int64)]
    lib.gurt_gapfill.restype = C.c_int
    try:                                   # tormodel (newer builds)
        i32c = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
        i32 = C.c_int32
        lib.gurt_tor_interp.argtypes = [i32, i32c, f32c, i32, i32, i32, f32p]
        lib.gurt_tor_interp.restype = C.c_int
        lib.gurt_tor_grid.argtypes = [f32c, i32, i32, i32, i32, i32, i32, i32, i32,
                                      C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p]
        lib.gurt_tor_grid.restype = C.c_int
        lib.gurt_tor_maxgrid.argtypes = [f32c, i32, i32, i32, i32, i32, i32, i32, i32, f32p]
        lib.gurt_tor_maxgrid.restype = C.c_int
        lib.gurt_tor_point.argtypes = [f32c, i32, C.c_float, C.c_float, f32p]
        lib.gurt_tor_point.restype = C.c_int
        lib.gurt_tor_latlon.argtypes = [C.c_float, C.c_float, C.c_float, C.c_float,
                                        C.POINTER(C.c_float), C.POINTER(C.c_float)]
        lib.gurt_tor_latlon.restype = C.c_int
        lib.gurt_tor_polar.argtypes = [C.c_float, C.c_float, C.POINTER(C.c_float), C.POINTER(C.c_float)]
        lib.gurt_tor_polar.restype = C.c_int
        lib.gurt_tor_cart.argtypes = [C.c_float, C.c_float, C.POINTER(C.c_float), C.POINTER(C.c_float)]
        lib.gurt_tor_cart.restype = C.c_int
    except AttributeError:
        pass
    try:                                   # velocity dealiasing from several estimates (UVM) + 2-D FDC
        vp_, i32_, i64_, f64_ = C.c_void_p, C.c_int32, C.c_int64, C.c_double
        lib.gurt_uvm_batch.argtypes = [vp_, vp_, vp_, i64_, i32_, f64_, i32_, f64_, i32_, vp_, vp_, vp_]
        lib.gurt_uvm_batch.restype = C.c_int
        lib.gurt_fdc.argtypes = [vp_, vp_, vp_, i32_, i32_, i32_, i32_, i32_, f64_, f64_, i32_, i32_,
                                 C.POINTER(C.c_int64)]
        lib.gurt_fdc.restype = C.c_int
        lib.gurt_unwrap.argtypes = [vp_, vp_, vp_, i32_, i32_, i32_, i32_, f64_, i32_, vp_, C.POINTER(C.c_int32)]
        lib.gurt_unwrap.restype = C.c_int
    except AttributeError:
        pass
    try:                                   # time series (I/Q)
        i32, i64, vp = C.c_int32, C.c_int64, C.c_void_p
        lib.gurt_iwrf_index.argtypes = [vp, i64, i32, i64, i64, vp, vp, vp,
                                        C.POINTER(C.c_int64), C.POINTER(C.c_int64)]
        lib.gurt_iwrf_index.restype = C.c_int
        lib.gurt_gather.argtypes = [vp, i64, vp, i64, i32, vp]
        lib.gurt_gather.restype = C.c_int
        lib.gurt_iwrf_decode.argtypes = [vp, i64, i32, i64, vp, vp, vp, vp, vp, vp, vp, i32,
                                         C.c_float, vp, vp]
        lib.gurt_iwrf_decode.restype = C.c_int
        lib.gurt_iq_moments.argtypes = [vp, vp, i64, i32, i32, vp, vp, vp, vp, vp, i32, vp]
        lib.gurt_iq_moments.restype = C.c_int
    except AttributeError:
        pass
    try:                                   # newer I/Q entry points (older DLLs lack them)
        i32, i64, vp = C.c_int32, C.c_int64, C.c_void_p
        lib.gurt_iq_moments_into.argtypes = [vp, vp, i64, i32, i32, vp, vp, vp, vp, vp, i32,
                                             i32, i32, vp]
        lib.gurt_iq_moments_into.restype = C.c_int
        lib.gurt_form_rays.argtypes = [i64, vp, vp, vp, vp, i32, i32, i32, i32, C.c_double,
                                       vp, vp, C.POINTER(C.c_int64), C.POINTER(C.c_int64)]
        lib.gurt_form_rays.restype = C.c_int
        lib.gurt_iq_moments_codes.argtypes = [vp, vp, vp, i64, i32, i32, vp, vp, vp, vp, vp, i32,
                                              i32, i32, vp]
        lib.gurt_iq_moments_codes.restype = C.c_int
        lib.gurt_vaisala_index.argtypes = [vp, i64, i64, i64, vp, vp, C.POINTER(C.c_int64)]
        lib.gurt_vaisala_index.restype = C.c_int
    except AttributeError:
        pass
    try:                                   # RadarKit, SMG1 and frxxIQ readers
        i32, i64, vp = C.c_int32, C.c_int64, C.c_void_p
        lib.gurt_rk_header.argtypes = [vp, i64, vp, vp]
        lib.gurt_rk_index.argtypes = [vp, i64, i32, i32, i64, i64] + [vp] * 10
        lib.gurt_rk_decode.argtypes = [vp, i64, i32, i64, vp, vp, i32, vp, vp]
        lib.gurt_smg1_index.argtypes = [vp, i64, i64, i64] + [vp] * 7
        lib.gurt_smg1_table.argtypes = [vp]
        lib.gurt_smg1_codes.argtypes = [vp, i64, i64, vp, vp, i32, vp]
        lib.gurt_iq_range_to_pulse.argtypes = [vp, i32, i64, i32, i32, vp]
        for f in ("rk_header", "rk_index", "rk_decode", "smg1_index", "smg1_table", "smg1_codes",
                  "iq_range_to_pulse"):
            getattr(lib, "gurt_" + f).restype = C.c_int
    except AttributeError:
        pass
    try:                                   # axisymmetric analysis (full GURT builds only)
        i32 = C.c_int32
        lib.gurt_annulus_width.argtypes = [f64c, i32, f64c, i32, C.c_double]
        lib.gurt_annulus_width.restype = C.c_double
        lib.gurt_axisym.argtypes = [f64c, i32, i32, f64c, f64c] + [C.c_double] * 5 + \
            [i32, C.c_double, C.c_double, C.c_double, i32, f64p, i32, C.POINTER(C.c_int32)]
        lib.gurt_axisym.restype = C.c_int
        lib.gurt_patch.argtypes = [f64c, i32, i32, f64c, f64c] + [C.c_double] * 8 + \
            [i32] + [C.c_double] * 4 + [f64p, f64p, C.POINTER(C.c_int32)]
        lib.gurt_patch.restype = C.c_int
    except AttributeError:
        pass
    try:                                   # older builds of the library have no unfold
        lib.gurt_unfold.argtypes = [f32p, C.c_int32, C.c_int32, f64c, C.c_int32, C.c_double,
                                    C.c_void_p, C.c_int32, C.c_int32, C.c_void_p, C.c_void_p,
                                    C.c_void_p, C.POINTER(C.c_int64)]
        lib.gurt_unfold.restype = C.c_int
    except AttributeError:
        pass
    try:
        lib.gurt_ordered_fill.argtypes = [np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS"),
                                          C.c_int32, C.c_int32, C.c_double, C.c_void_p,
                                          C.c_int32, C.c_int32, C.POINTER(C.c_int64)]
        lib.gurt_ordered_fill.restype = C.c_int
    except AttributeError:
        pass
    try:
        i32p = C.POINTER(C.c_int32)
        lib.gurt_sigmet_decompress.argtypes = [C.c_void_p, C.c_int32, C.c_int32, C.c_int32,
                                               C.c_int32, C.c_int32, C.c_void_p, i32p, i32p, i32p]
        lib.gurt_sigmet_decompress.restype = C.c_int
    except AttributeError:
        pass
    try:
        lib.gurt_unfold_ex.argtypes = [f32p, C.c_int32, C.c_int32, f64c, C.c_int32, C.c_double,
                                       C.c_void_p, C.c_int32, C.c_int32, C.c_void_p, C.c_void_p,
                                       C.c_void_p, C.c_int32, C.c_int32, C.c_int32, C.c_int32,
                                       C.c_void_p, C.POINTER(C.c_int64)]
        lib.gurt_unfold_ex.restype = C.c_int
    except AttributeError:
        pass


def has_oban():
    lib = _load()
    return lib is not None and hasattr(lib, "gurt_oban2d")


def oban2d(x, y, v, grid, method="barnes", hsp=0.0097, gamma=0.3, npass=2, minsum=0.0, mincount=1):
    """Multi-pass Barnes / Cressman analysis of scattered points on a regular grid.
    grid = (x0, y0, dx, dy, nx, ny). Returns (analysis[ny, nx] with NaN where invalid, count[ny, nx])."""
    lib = _need()
    if not hasattr(lib, "gurt_oban2d"):
        raise RuntimeError("this libgurt build has no objective analysis; rebuild it (libgurt/README.md)")
    if not getattr(lib, "_oban_bound", False):
        _bind_oban(lib)
        lib._oban_bound = True
    x0, y0, dx, dy, nx, ny = grid
    x = np.ascontiguousarray(x, np.float64); y = np.ascontiguousarray(y, np.float64)
    v = np.ascontiguousarray(v, np.float64)
    out = np.empty((int(ny), int(nx)), np.float64)
    cnt = np.empty((int(ny), int(nx)), np.int32)
    m = {"cressman": 1, "barnes": 2}[str(method).lower()]
    _check(lib.gurt_oban2d(len(x), x, y, v, m, float(hsp), float(gamma), int(npass), int(nx), int(ny),
                           float(x0), float(y0), float(dx), float(dy), float(minsum), int(mincount), out, cnt), "oban2d")
    return out, cnt


def has_azjitter():
    lib = _load()
    return lib is not None and hasattr(lib, "gurt_azjitter_pair")


def _bind_azjitter(lib):
    f64c = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    f64p = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS,WRITEABLE")
    f32c = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
    i64p = np.ctypeslib.ndpointer(np.int64, flags="C_CONTIGUOUS,WRITEABLE")
    side = [C.c_int64, f64c, C.c_int64, f64c, C.c_double, f32c, C.c_double]
    lib.gurt_azjitter_pair.argtypes = side + side + [C.c_int64, f64c] + [C.c_double] * 5 + [f64p, f64p, i64p]
    lib.gurt_azjitter_pair.restype = C.c_int


def azjitter_pair(a, b, shifts, r0, r1, dr, daz, maxgap):
    """Cost sums for two sweeps over trial azimuth shifts. a, b = (azimuth sorted ascending [0,360), ranges m,
    elevation deg, data[ray, gate] with NaN for missing, direction +1 cw / -1 ccw).
    Returns (sumsq, sumw, count), each of length len(shifts); RMS = sqrt(sumsq / sumw)."""
    lib = _need()
    if not hasattr(lib, "gurt_azjitter_pair"):
        raise RuntimeError("this libgurt build has no azimuth-jiggle code; rebuild it (libgurt/README.md)")
    if not getattr(lib, "_azj_bound", False):
        _bind_azjitter(lib)
        lib._azj_bound = True
    args = []
    for az, rng, el, data, d in (a, b):
        az = np.ascontiguousarray(az, np.float64); rng = np.ascontiguousarray(rng, np.float64)
        data = np.ascontiguousarray(data, np.float32)
        args += [az.shape[0], az, rng.shape[0], rng, float(el), data, float(d)]
    shifts = np.ascontiguousarray(shifts, np.float64)
    n = len(shifts)
    ss = np.empty(n, np.float64); sw = np.empty(n, np.float64); cnt = np.empty(n, np.int64)
    _check(lib.gurt_azjitter_pair(*args, n, shifts, float(r0), float(r1), float(dr), float(daz), float(maxgap), ss, sw, cnt),
           "azjitter_pair")
    return ss, sw, cnt


def has_tormodel():
    lib = _load()
    return lib is not None and hasattr(lib, "gurt_tor_interp")


def has_axisym():
    lib = _load()
    return lib is not None and hasattr(lib, "gurt_axisym")


def has_unfold():
    lib = _load()
    return lib is not None and hasattr(lib, "gurt_unfold")


def has_ordered_fill():
    lib = _load()
    return lib is not None and hasattr(lib, "gurt_ordered_fill")


def ordered_fill(data, bad_val, target_mask, use_median, max_passes):
    """Gap Fill Brush ordered 3x3 fill; data (float64 2-D) is filled in place and returned."""
    lib = _need()
    if data.dtype != np.float64 or not data.flags.c_contiguous:
        raise ValueError("data must be C-contiguous float64")
    nr, ng = data.shape
    tm = _u8(target_mask, data.shape)
    n = C.c_int64(0)
    _check(lib.gurt_ordered_fill(data, nr, ng, float(bad_val), _ptr(tm), int(bool(use_median)),
                                 int(max_passes), C.byref(n)), "ordered_fill")
    return data


def has_sigmet():
    lib = _load()
    return lib is not None and hasattr(lib, "gurt_sigmet_decompress")


def sigmet_decompress(records, rec_idx, word_idx, nrays, nbins):
    """readers/sigmet_reader._decompress_sweep in C: (raw, rec_idx, word_idx, nrays_read)."""
    lib = _need()
    rec = np.ascontiguousarray(records, dtype=np.int16)
    if rec.ndim != 2 or rec.shape[1] != 3072:
        raise ValueError("records must be (nrecords, 3072) int16")
    raw = np.ones((int(nrays), int(nbins) + 6), dtype=np.int16)
    ro, wo, nr = C.c_int32(0), C.c_int32(0), C.c_int32(0)
    _check(lib.gurt_sigmet_decompress(_ptr(rec), rec.shape[0], int(rec_idx), int(word_idx),
                                      int(nrays), int(nbins), _ptr(raw), C.byref(ro), C.byref(wo),
                                      C.byref(nr)), "sigmet_decompress")
    return raw, int(ro.value), int(wo.value), int(nr.value)


def has_unfold_ex():
    lib = _load()
    return lib is not None and hasattr(lib, "gurt_unfold_ex")


def version():
    lib = _load()
    return lib.gurt_version().decode() if lib else None


def _to_nan(a):
    """Masked/NaN array -> C-contiguous float32 copy with NaN for missing."""
    m = np.ma.getmaskarray(a)
    x = np.array(np.ma.getdata(a), dtype=np.float32, order="C", copy=True)
    x[m] = np.nan
    return x


def _to_masked(x):
    return np.ma.masked_invalid(x)


def _u8(mask, shape):
    if mask is None:
        return None
    m = np.ascontiguousarray(np.asarray(mask, dtype=bool).astype(np.uint8))
    if m.shape != shape:
        raise ValueError("region/protect mask must have the same shape as the field")
    return m


def _bind_oban(lib):
    f64c = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    f64p = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS,WRITEABLE")
    i32p = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS,WRITEABLE")
    lib.gurt_oban2d.argtypes = [C.c_int64, f64c, f64c, f64c, C.c_int32, C.c_double, C.c_double, C.c_int32,
                                C.c_int32, C.c_int32] + [C.c_double] * 4 + [C.c_double, C.c_int32, f64p, i32p]
    lib.gurt_oban2d.restype = C.c_int


def _ptr(a):
    return None if a is None else a.ctypes.data_as(C.c_void_p)


def _check(rc, what):
    if rc != 0:
        raise ValueError(f"libgurt {what} failed (code {rc})")


def _need():
    lib = _load()
    if lib is None:
        raise RuntimeError(_ERR)
    return lib


def despeckle(data, radius=2, min_good=10, max_pass=0, wrap=True, region=None):
    """DREADER despeck_parm. Returns (masked array, n_removed, n_passes)."""
    lib = _need()
    x = _to_nan(data)
    nr, ng = x.shape
    reg = _u8(region, x.shape)
    nrem, npass = C.c_int64(0), C.c_int32(0)
    _check(lib.gurt_despeckle(x, nr, ng, int(radius), int(min_good), int(max_pass), int(bool(wrap)),
                              _ptr(reg), C.byref(nrem), C.byref(npass)), "despeckle")
    return _to_masked(x), int(nrem.value), int(npass.value)


def deglitch(data, nyquist, radius=2, thresh=15.0, max_pass=0, delete_bad=True,
             numprt=1, prt1=None, prt2=None, nyq1=None, nyq2=None, region=None):
    """DREADER deglitch_parm. `nyquist` (and nyq1/nyq2) may be a scalar or a per-ray array.
    Returns (masked array, n_glitch_last_pass, n_passes)."""
    lib = _need()
    x = _to_nan(data)
    nr, ng = x.shape

    def per_ray(v):
        if v is None:
            return None
        return np.ascontiguousarray(np.broadcast_to(np.asarray(v, np.float64), (nr,)).copy())

    nq, q1, q2 = per_ray(nyquist), per_ray(nyq1), per_ray(nyq2)
    p1 = None if prt1 is None else _to_nan(prt1)
    p2 = None if prt2 is None else _to_nan(prt2)
    reg = _u8(region, x.shape)
    ngl, npass = C.c_int64(0), C.c_int32(0)
    _check(lib.gurt_deglitch(x, nr, ng, nq, int(radius), float(thresh), int(max_pass),
                             int(bool(delete_bad)), int(numprt), _ptr(p1), _ptr(p2), _ptr(q1),
                             _ptr(q2), _ptr(reg), C.byref(ngl), C.byref(npass)), "deglitch")
    return _to_masked(x), int(ngl.value), int(npass.value)


def gapfill(data, n_neighbors=3, method="median", n_passes=5, protect=None, region=None):
    """Fill missing gates along each ray. Returns (masked array, n_filled)."""
    if method not in ("median", "mean"):
        raise ValueError("method must be 'median' or 'mean'")
    lib = _need()
    x = _to_nan(data)
    nr, ng = x.shape
    prot, reg = _u8(protect, x.shape), _u8(region, x.shape)
    nf = C.c_int64(0)
    _check(lib.gurt_gapfill(x, nr, ng, int(n_neighbors), int(method == "median"), int(n_passes),
                            _ptr(prot), _ptr(reg), C.byref(nf)), "gapfill")
    return _to_masked(x), int(nf.value)


def unfold(data, nyquist, radius=2, thresh=0.8, ref=None, ray_map=None, gate_map=None, region=None,
           max_pos_folds=0, max_neg_folds=0, az_rays=0, shear_aware=False, protect=None):
    """DREADER dealias_parm. `nyquist` scalar or per-ray. Optional reference sweep `ref`
    (2-D, NaN/masked = missing) with `ray_map` (len nrays) / `gate_map` (len ngates) giving
    the matching ref ray / gate index (-1 = none). Returns (masked array, n_unfolded)."""
    lib = _need()
    if not hasattr(lib, "gurt_unfold"):
        raise RuntimeError("this libgurt build has no unfold; rebuild it (make)")
    x = _to_nan(data)
    nr, ng = x.shape
    nq = np.ascontiguousarray(np.broadcast_to(np.asarray(nyquist, np.float64), (nr,)).copy())
    reg = _u8(region, x.shape)
    r = rm = gm = None
    rnr = rng_ = 0
    if ref is not None:
        r = _to_nan(ref)
        rnr, rng_ = r.shape
        rm = np.ascontiguousarray(np.asarray(ray_map, np.int32))
        gm = np.ascontiguousarray(np.asarray(gate_map, np.int32))
        if rm.shape != (nr,) or gm.shape != (ng,):
            raise ValueError("ray_map / gate_map must have lengths nrays / ngates")
    n = C.c_int64(0)
    if max_pos_folds or max_neg_folds or az_rays or shear_aware or protect is not None:
        if not hasattr(lib, "gurt_unfold_ex"):
            raise RuntimeError("this libgurt build has no unfold_ex; rebuild it (make)")
        prot = _u8(protect, x.shape)
        _check(lib.gurt_unfold_ex(x, nr, ng, nq, int(radius), float(thresh), _ptr(r), rnr, rng_,
                                  _ptr(rm), _ptr(gm), _ptr(reg), int(max_pos_folds), int(max_neg_folds),
                                  int(az_rays), int(bool(shear_aware)), _ptr(prot), C.byref(n)), "unfold")
        return _to_masked(x), int(n.value)
    _check(lib.gurt_unfold(x, nr, ng, nq, int(radius), float(thresh), _ptr(r), rnr, rng_,
                           _ptr(rm), _ptr(gm), _ptr(reg), C.byref(n)), "unfold")
    return _to_masked(x), int(n.value)


TOR_NOBS, TOR_NSTATE = 9, 13
# observation columns / state columns (same order as gurt.h GURT_OBS_* / GURT_ST_*)
TOR_OBS_COLS = ("azim", "rang", "radius", "maxtan", "coretan", "decaytan", "maxrad", "corerad", "decayrad")
TOR_STATE_COLS = ("x", "y", "azim", "rang", "radius", "transvel", "transang", "maxtan", "coretan",
                  "decaytan", "maxrad", "corerad", "decayrad")


def _tor_lib():
    lib = _need()
    if not hasattr(lib, "gurt_tor_interp"):
        raise RuntimeError("this libgurt build has no tormodel; rebuild it (make)")
    return lib


def tor_interp(tobs, obs, numt, t0, dt):
    """Interpolate observations to numt steps t0 + k*dt. tobs: seconds (strictly increasing,
    int32 range -- pass them relative to any origin, t0 on the same origin); obs: [numobs, 9]
    (TOR_OBS_COLS). Returns float32 [numt, 13] (TOR_STATE_COLS)."""
    lib = _tor_lib()
    tobs = np.ascontiguousarray(tobs, np.int32)
    obs = np.ascontiguousarray(obs, np.float32)
    out = np.zeros((int(numt), TOR_NSTATE), np.float32)
    _check(lib.gurt_tor_interp(len(tobs), tobs, obs, int(numt), int(t0), int(dt), out), "tormodel interpolation")
    return out


def tor_grid(state, tstep, x0, dx, numx, y0, dy, numy, want=("speed",)):
    """Wind on the grid at one time step. Returns {name: float32 [numy, numx]} for the names in
    `want` (speed, direc, tordist, posang)."""
    lib = _tor_lib()
    state = np.ascontiguousarray(state, np.float32)
    arrs = {n: np.zeros((int(numy), int(numx)), np.float32) for n in want}
    ptr = lambda n: arrs[n].ctypes.data if n in arrs else None      # noqa: E731
    _check(lib.gurt_tor_grid(state, len(state), int(tstep), int(x0), int(dx), int(numx), int(y0),
                             int(dy), int(numy), ptr("speed"), ptr("direc"), ptr("tordist"),
                             ptr("posang")), "tormodel grid")
    return arrs


def tor_maxgrid(state, nsteps, x0, dx, numx, y0, dy, numy, threads=None):
    """Maximum wind over the first *nsteps* steps at every grid cell, float32 [numy, numx]. Large grids are split
    into strips of rows that run on separate threads (ctypes releases the GIL during the C call), so the work
    scales with the number of cores; the result is identical to a single call. threads: None = automatic
    (GURT_THREADS environment variable, else the CPU count), 1 = no splitting."""
    lib = _tor_lib()
    state = np.ascontiguousarray(state, np.float32)
    numy, numx = int(numy), int(numx)
    out = np.zeros((numy, numx), np.float32)
    if threads is None:
        try:
            threads = int(os.environ.get("GURT_THREADS", "") or (os.cpu_count() or 1))
        except ValueError:
            threads = os.cpu_count() or 1
    work = float(numy) * numx * max(int(nsteps), 1)
    n = max(1, min(int(threads), numy, int(work // 2.0e6) + 1))       # no point splitting small jobs

    def strip(r0, r1):
        sub = out[r0:r1]                                              # contiguous rows
        _check(lib.gurt_tor_maxgrid(state, len(state), int(nsteps), int(x0), int(dx), numx,
                                    int(y0) + r0 * int(dy), int(dy), r1 - r0, sub), "tormodel max grid")

    if n == 1:
        strip(0, numy)
        return out
    from concurrent.futures import ThreadPoolExecutor
    cuts = [numy * i // (n * 4) for i in range(n * 4 + 1)]            # 4 strips per thread: even load
    with ThreadPoolExecutor(max_workers=n) as ex:
        for f in [ex.submit(strip, cuts[i], cuts[i + 1]) for i in range(n * 4) if cuts[i + 1] > cuts[i]]:
            f.result()
    return out


def tor_point(state, xpos, ypos):
    """Time series at a point: float32 [numt, 4] = tornado distance, tornado direction, speed, direction."""
    lib = _tor_lib()
    state = np.ascontiguousarray(state, np.float32)
    out = np.zeros((len(state), 4), np.float32)
    _check(lib.gurt_tor_point(state, len(state), float(xpos), float(ypos), out), "tormodel point")
    return out


def tor_latlon(radar_lat, radar_lon, xpos, ypos):
    lib = _tor_lib()
    la, lo = C.c_float(), C.c_float()
    _check(lib.gurt_tor_latlon(float(radar_lat), float(radar_lon), float(xpos), float(ypos),
                               C.byref(la), C.byref(lo)), "tormodel lat/lon")
    return la.value, lo.value


def tor_polar(x, y):
    """(range, azimuth) of a point x, y; DREADER's convert_polar (azimuth is meteorological)."""
    lib = _tor_lib()
    m, a = C.c_float(), C.c_float()
    _check(lib.gurt_tor_polar(float(x), float(y), C.byref(m), C.byref(a)), "tormodel polar")
    return m.value, a.value


def tor_cart(rang, azim):
    lib = _tor_lib()
    x, y = C.c_float(), C.c_float()
    _check(lib.gurt_tor_cart(float(rang), float(azim), C.byref(x), C.byref(y)), "tormodel cart")
    return x.value, y.value


AXI_COLS = ("radius_km", "n", "vr", "vt", "vtot", "rvr", "angmom", "circ", "dp_pa", "flow_angle_deg")
PATCH_KEYS = ("patch_radius_km", "v_min", "az_min", "rng_min", "x_min", "y_min",
              "v_max", "az_max", "rng_max", "x_max", "y_max", "min_radius_km", "max_radius_km",
              "mean_radius_km", "diam_km", "axis_deg", "aspect_corr", "min_adj", "max_adj", "v_mean",
              "v_asym", "delta_v", "circulation_m2s", "delta_p_pa", "max_vort_radius_km",
              "min_ground", "max_ground", "min_ground_adj", "max_ground_adj",
              "largest_doppler", "largest_adjusted", "largest_ground", "largest_ground_adjusted")


def _axi_lib():
    lib = _load()
    if lib is None or not hasattr(lib, "gurt_axisym"):
        raise RuntimeError("this libgurt build has no axisymmetric analysis (full GURT build only)")
    return lib


def _vel64(vel):
    m = np.ma.getmaskarray(vel)
    x = np.array(np.ma.getdata(vel), dtype=np.float64, order="C", copy=True)
    x[m] = np.nan
    return x


def annulus_width(az_deg, rng_km, center_range_km):
    lib = _axi_lib()
    az = np.ascontiguousarray(az_deg, np.float64)
    rg = np.ascontiguousarray(rng_km, np.float64)
    return float(lib.gurt_annulus_width(az, len(az), rg, len(rg), float(center_range_km)))


def axisym(vel, az_deg, rng_km, xc, yc, elev_deg, delta_km, max_radius_km, translation=None,
           air_density=1.0, min_samples=5):
    """Ring table [n, 10] (AXI_COLS) of the axisymmetric analysis."""
    lib = _axi_lib()
    v = _vel64(vel)
    az = np.ascontiguousarray(az_deg, np.float64)
    rg = np.ascontiguousarray(rng_km, np.float64)
    cap = int(max_radius_km / (delta_km / 2.0)) + 4
    rings = np.zeros((cap, 10), np.float64)
    n = C.c_int32()
    u, w = translation if translation is not None else (0.0, 0.0)
    _check(lib.gurt_axisym(v, v.shape[0], v.shape[1], az, rg, float(xc), float(yc), float(elev_deg),
                           float(delta_km), float(max_radius_km), int(translation is not None),
                           float(u), float(w), float(air_density), int(min_samples), rings, cap,
                           C.byref(n)), "axisymmetric analysis")
    return rings[:n.value].copy()


def patch(vel, az_deg, rng_km, xc, yc, base_diam_km, beamwidth_deg, numdiam, storm_speed_ms,
          storm_dir_deg, air_density, extrema=None):
    """Patch dynamics. Returns None (no couplet) or (dict of PATCH_KEYS, levels[8, 6])."""
    lib = _axi_lib()
    v = _vel64(vel)
    az = np.ascontiguousarray(az_deg, np.float64)
    rg = np.ascontiguousarray(rng_km, np.float64)
    out = np.zeros(len(PATCH_KEYS), np.float64)
    lev = np.zeros((8, 6), np.float64)
    st = C.c_int32()
    (x0, y0), (x1, y1) = extrema if extrema is not None else ((0.0, 0.0), (0.0, 0.0))
    _check(lib.gurt_patch(v, v.shape[0], v.shape[1], az, rg, float(xc), float(yc), float(base_diam_km),
                          float(beamwidth_deg or 0.0), float(numdiam or 0.0), float(storm_speed_ms),
                          float(storm_dir_deg), float(air_density), int(extrema is not None),
                          float(x0), float(y0), float(x1), float(y1), out, lev, C.byref(st)),
           "patch dynamics")
    if st.value:
        return None
    return dict(zip(PATCH_KEYS, out.tolist())), lev


class _DDInfo(C.Structure):
    _fields_ = ([(n, C.c_int32) for n in (
        "nrays", "nparams", "ngates", "big_endian", "has_radd", "has_swib", "has_sswb", "has_celv",
        "scan_mode", "data_compress", "num_freq_trans", "num_ipps_trans", "sweep_num", "swib_num_rays",
        "start_time", "stop_time", "celv_count", "first_has_range")] +
        [(n, C.c_float) for n in (
            "radar_lat", "radar_lon", "radar_alt_km", "freq1", "eff_unamb_vel", "eff_unamb_range",
            "prt1", "prt2", "prt3", "prt4", "prt5", "fixed_angle", "p_r0", "p_spacing", "celv0", "celv1")] +
        [("radar_name", C.c_char * 9)])


class _DDParam(C.Structure):
    _fields_ = [("name", C.c_char * 9), ("scale", C.c_float), ("bias", C.c_float), ("bad_data", C.c_int32)]


def has_dorade():
    lib = _load()
    return lib is not None and hasattr(lib, "gurt_dd_open")


def _bind_dorade(lib):
    f32p = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS,WRITEABLE")
    f64p = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS,WRITEABLE")
    i32p = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS,WRITEABLE")
    u8p = np.ctypeslib.ndpointer(np.uint8, flags="C_CONTIGUOUS,WRITEABLE")
    lib.gurt_dd_open.argtypes = [C.c_void_p, C.c_int64, C.POINTER(C.c_void_p)]
    lib.gurt_dd_open.restype = C.c_int
    lib.gurt_dd_info_get.argtypes = [C.c_void_p, C.POINTER(_DDInfo)]
    lib.gurt_dd_info_get.restype = C.c_int
    lib.gurt_dd_param_get.argtypes = [C.c_void_p, C.c_int32, C.POINTER(_DDParam)]
    lib.gurt_dd_param_get.restype = C.c_int
    lib.gurt_dd_rays.argtypes = [C.c_void_p, f32p, f32p, i32p, i32p, f64p, u8p, f64p]
    lib.gurt_dd_rays.restype = C.c_int
    lib.gurt_dd_field.argtypes = [C.c_void_p, C.c_int32, f32p, u8p]
    lib.gurt_dd_field.restype = C.c_int
    lib.gurt_dd_close.argtypes = [C.c_void_p]
    lib.gurt_dd_close.restype = None


def dorade_decode(data):
    """Decode a whole DORADE sweepfile held in `data` (bytes). Returns a dict with
    info (dict), params [(name, scale, bias, bad)], az, el, status, jd, tod, has_asib, asib[nrays, 8],
    fields {name: (float32[nrays, ngates] with NaN, bool mask)}.
    Raises ValueError for anything the C reader leaves to the Python reader (code -30 / -31)."""
    lib = _need()
    if not hasattr(lib, "gurt_dd_open"):
        raise RuntimeError("this libgurt build has no DORADE reader; rebuild it (libgurt/README.md)")
    if not getattr(lib, "_dd_bound", False):
        _bind_dorade(lib)
        lib._dd_bound = True
    arr = np.frombuffer(data, dtype=np.uint8)        # no copy; C only reads it, and `data` outlives the call
    h = C.c_void_p()
    rc = lib.gurt_dd_open(arr.ctypes.data, len(data), C.byref(h))
    if rc != 0:
        raise ValueError(f"libgurt dorade_open failed (code {rc})")
    try:
        inf = _DDInfo()
        _check(lib.gurt_dd_info_get(h, C.byref(inf)), "dorade_info")
        info = {n: getattr(inf, n) for n, _ in _DDInfo._fields_ if n != "radar_name"}
        info["radar_name"] = bytes(inf.radar_name)
        nr, ng = inf.nrays, inf.ngates
        params = []
        for k in range(inf.nparams):
            p = _DDParam()
            _check(lib.gurt_dd_param_get(h, k, C.byref(p)), "dorade_param")
            params.append((bytes(p.name), p.scale, p.bias, p.bad_data))
        az = np.empty(nr, np.float32); el = np.empty(nr, np.float32)
        st = np.empty(nr, np.int32); jd = np.empty(nr, np.int32); tod = np.empty(nr, np.float64)
        ha = np.empty(nr, np.uint8); asib = np.empty((nr, 8), np.float64)
        _check(lib.gurt_dd_rays(h, az, el, st, jd, tod, ha, asib), "dorade_rays")
        fields = {}
        for k, p in enumerate(params):
            out = np.empty((nr, ng), np.float32); m = np.empty((nr, ng), np.uint8)
            _check(lib.gurt_dd_field(h, k, out, m), "dorade_field")
            fields[p[0]] = (out, m.view(np.bool_))
        return {"info": info, "params": params, "az": az, "el": el, "status": st, "jd": jd, "tod": tod,
                "has_asib": ha.astype(bool), "asib": asib, "fields": fields}
    finally:
        lib.gurt_dd_close(h)


def has_raster():
    """True when the loaded libgurt has the CPU raster renderer's pixel -> cell map."""
    try:
        return hasattr(_need(), "gurt_ppi_cellmap")
    except Exception:
        return False


def ppi_cellmap(az_edges, rg_edges, rev, x0, y0, px, w, h):
    """int32[h, w] of ray * ngates + gate for the cell under each pixel center, -1 where none (see gurt_raster.h).
    az_edges: radians, non-decreasing, nrays + 1 values; rg_edges: km, increasing, ngates + 1 values."""
    lib = _need()
    if not hasattr(lib, "gurt_ppi_cellmap"):
        raise RuntimeError("this libgurt build has no raster renderer; rebuild it (libgurt/README.md)")
    if not getattr(lib, "_ras_bound", False):
        f64c = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
        i32p = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS,WRITEABLE")
        lib.gurt_ppi_cellmap.argtypes = [f64c, C.c_int32, f64c, C.c_int32, C.c_int32, C.c_double, C.c_double,
                                         C.c_double, C.c_int32, C.c_int32, i32p]
        lib.gurt_ppi_cellmap.restype = C.c_int
        lib._ras_bound = True
    az = np.ascontiguousarray(az_edges, dtype=np.float64)
    rg = np.ascontiguousarray(rg_edges, dtype=np.float64)
    out = np.empty((int(h), int(w)), dtype=np.int32)
    rc = lib.gurt_ppi_cellmap(az, len(az) - 1, rg, len(rg) - 1, 1 if rev else 0, float(x0), float(y0), float(px),
                              int(w), int(h), out)
    if rc != 0:
        raise ValueError("libgurt ppi_cellmap failed (code %d)" % rc)
    return out


IQ_PARAMS = ("wavelength", "prt", "prt_long", "noise_h", "noise_v", "dbz0_h", "dbz0_v",
             "dbz_corr", "zdr_cal", "phidp_off", "vel_sign", "snr_min", "atten_wl",
             "gain_h", "gain_v", "swap_odd", "phidp_sign")
IQ_FIELDS = ("DBZ", "VEL", "WIDTH", "SNR", "NCP", "DBM", "ZDR", "RHOHV", "PHIDP",
             "DBZV", "SNRV", "DBMV")


def has_iq():
    lib = _load()
    return lib is not None and hasattr(lib, "gurt_iq_moments")


def _iq_lib():
    lib = _load()
    if lib is None or not hasattr(lib, "gurt_iq_moments"):
        raise NotImplementedError("libgurt without the I/Q routines")
    return lib


def _vp(a):
    return None if a is None else a.ctypes.data


def iwrf_index(buf, big_endian, start=0, maxpk=None):
    """Packet table of an IWRF buffer (bytes / uint8 array / mmap).
    Returns (offsets int64, ids int32 (as uint32 values), lens int32, next_start)."""
    lib = _iq_lib()
    b = np.frombuffer(buf, dtype=np.uint8)
    n = b.size
    if maxpk is None:
        maxpk = max(16, (n - start) // 56 + 1)
    off = np.empty(maxpk, np.int64)
    ids = np.empty(maxpk, np.int32)
    lens = np.empty(maxpk, np.int32)
    k, nxt = C.c_int64(), C.c_int64()
    _check(lib.gurt_iwrf_index(b.ctypes.data, n, int(bool(big_endian)), int(start), int(maxpk),
                               off.ctypes.data, ids.ctypes.data, lens.ctypes.data,
                               C.byref(k), C.byref(nxt)), "IWRF index")
    k = k.value
    return off[:k].copy(), ids[:k].view(np.uint32).copy(), lens[:k].copy(), nxt.value


def gather(buf, offsets, size):
    """uint8 [len(offsets), size] = the *size* bytes at each offset of *buf*."""
    lib = _iq_lib()
    b = np.frombuffer(buf, dtype=np.uint8)
    offs = np.ascontiguousarray(offsets, dtype=np.int64)
    out = np.empty((offs.size, int(size)), np.uint8)
    _check(lib.gurt_gather(b.ctypes.data, b.size, offs.ctypes.data, offs.size, int(size),
                           out.ctypes.data), "gather")
    return out


def iwrf_decode(buf, big_endian, payload_off, encoding, nchan, ngates, nburst, scale, offset,
                ngout, sat_mult=1.0, want_v=True):
    """Decode pulse payloads -> (h, v) complex64 [npulse, ngout] (v None unless want_v).
    Gates a pulse does not have are NaN. Unusable pulses come back all-NaN."""
    lib = _iq_lib()
    b = np.frombuffer(buf, dtype=np.uint8)
    po = np.ascontiguousarray(payload_off, dtype=np.int64)
    npul = po.size
    a = [np.ascontiguousarray(x, dtype=np.int32) for x in (encoding, nchan, ngates, nburst)]
    sc = np.ascontiguousarray(scale, dtype=np.float32)
    of = np.ascontiguousarray(offset, dtype=np.float32)
    h = np.empty((npul, int(ngout)), np.complex64)
    v = np.empty((npul, int(ngout)), np.complex64) if want_v else None
    rc = lib.gurt_iwrf_decode(b.ctypes.data, b.size, int(bool(big_endian)), npul, po.ctypes.data,
                              a[0].ctypes.data, a[1].ctypes.data, a[2].ctypes.data,
                              a[3].ctypes.data, sc.ctypes.data, of.ctypes.data, int(ngout),
                              float(sat_mult), h.ctypes.data, _vp(v))
    if rc not in (0, -3):
        _check(rc, "IWRF decode")
    return h, v


def has_vaisala_index():
    lib = _load()
    return lib is not None and hasattr(lib, "gurt_vaisala_index")


def vaisala_index(buf, start=0, chunk=65536):
    """Pulse table of an RVP8 time-series buffer. Returns (body int64 [n],
    vals int64 [n, 7]: iNumVecs, iVIQPerBin, iAz, iEl, iPrevPRT, iTimeUTC, iMSecUTC)."""
    lib = _iq_lib()
    b = np.frombuffer(buf, dtype=np.uint8)
    n = b.size
    bodies, rows = [], []
    pos = int(start)
    while True:
        body = np.empty(chunk, np.int64)
        vals = np.empty((chunk, 7), np.int64)
        k = C.c_int64()
        _check(lib.gurt_vaisala_index(b.ctypes.data, n, pos, chunk, body.ctypes.data,
                                      vals.ctypes.data, C.byref(k)), "Vaisala index")
        k = k.value
        bodies.append(body[:k])
        rows.append(vals[:k])
        if k < chunk:
            break
        pos = int(body[k - 1] + vals[k - 1, 0] * 4 * vals[k - 1, 1])   # end of the last pulse
    return np.concatenate(bodies), np.concatenate(rows)


def has_iq_files():
    """RadarKit, SMG1 and frxxIQ readers present?"""
    lib = _load()
    return lib is not None and hasattr(lib, "gurt_iq_range_to_pulse")


_RK_INFO = ("build dtype data_off ratio tics lat lon heading height wavelength sweep_el sweep_az marker "
            "gates gate_m noise_h noise_v zcal_h zcal_v dcal pcal").split()


def rk_header(buf):
    """RadarKit file header as a dict (see gurt_rk_header); prt and pw are arrays of 8."""
    b = np.frombuffer(buf, dtype=np.uint8)
    info = np.zeros(len(_RK_INFO) + 16, np.float64)
    name = C.create_string_buffer(129)
    rc = _iq_lib().gurt_rk_header(b.ctypes.data, b.size, info.ctypes.data, name)
    d = dict(zip(_RK_INFO, info.tolist()))
    if rc == -3:
        k = int(d["build"])
        raise ValueError(f"RadarKit file build {k} is not supported (1 to 8 are)" if k
                         else "damaged RadarKit file header")
    _check(rc, "RadarKit header")
    k = len(_RK_INFO)
    d["prt"], d["pw"] = info[k:k + 8].copy(), info[k + 8:k + 16].copy()
    d["name"] = name.value.decode("latin-1", "replace").strip()
    return d


def rk_index(buf, build, dtype, start):
    """Pulse table of a RadarKit file: dict of payload, gates, marker, cfg, tic, time, gate_m, el, az."""
    lib = _iq_lib()
    b = np.frombuffer(buf, dtype=np.uint8)
    start = int(start)
    if b.size <= start:
        return dict(payload=np.empty(0, np.int64))
    head = 192 if build >= 7 else 106
    first = b[start + 32:start + 40].tobytes()
    gates = int.from_bytes(first[:4] if dtype == 1 else first[4:8], "little") if len(first) == 8 else 0
    cap = (b.size - start) // (head + max(1, gates) * (8 if dtype == 1 else 16)) + 1
    parts, pos = [], start
    cols = (("payload", np.int64), ("gates", np.int32), ("marker", np.uint32), ("cfg", np.int32),
            ("tic", np.uint64), ("time", np.float64), ("gate_m", np.float32), ("el", np.float32),
            ("az", np.float32))
    while True:
        t = {k: np.empty(cap, dt) for k, dt in cols}
        n = C.c_int64()
        rc = lib.gurt_rk_index(b.ctypes.data, b.size, int(build), int(dtype), pos, cap,
                               *[t[k].ctypes.data for k, _ in cols], C.byref(n))
        n = n.value
        if rc == -3 and not parts and n < 2:
            raise ValueError("the pulse headers of this RadarKit file could not be followed")
        if rc != -3:
            _check(rc, "RadarKit index")
        parts.append({k: a[:n] for k, a in t.items()})
        if n < cap or rc:
            break
        pos = int(t["payload"][n - 1]) + int(t["gates"][n - 1]) * (8 if dtype == 1 else 16)
    return {k: np.concatenate([p[k] for p in parts]) for k, _ in cols}


def rk_decode(buf, dtype, payload, gates, ngout):
    """RadarKit samples -> (h, v) complex64 [npulse, ngout]."""
    b = np.frombuffer(buf, dtype=np.uint8)
    po = np.ascontiguousarray(payload, dtype=np.int64)
    ga = np.ascontiguousarray(gates, dtype=np.int32)
    h = np.empty((po.size, int(ngout)), np.complex64)
    v = np.empty((po.size, int(ngout)), np.complex64)
    _check(_iq_lib().gurt_rk_decode(b.ctypes.data, b.size, int(dtype), po.size, po.ctypes.data,
                                    ga.ctypes.data, int(ngout), h.ctypes.data, v.ctypes.data),
           "RadarKit decode")
    return h, v


_SMG1_INFO = ("lat lon_west tx_kw gain loss1 beam_h beam_v k2 loss2 freq_mhz loss3 pulse_width "
              "tilt volume").split()


def smg1_index(buf):
    """SMG1 (TDWR) record table: (pulses, radials, info, counts), see gurt_smg1_index."""
    lib = _iq_lib()
    b = np.frombuffer(buf, dtype=np.uint8)
    info = np.empty(len(_SMG1_INFO), np.float64)
    cnt = np.zeros(4, np.int64)
    rc = lib.gurt_smg1_index(b.ctypes.data, b.size, 0, 0, None, None, None, None, None,
                             info.ctypes.data, cnt.ctypes.data)
    if rc == -3:
        raise ValueError("damaged SMG1 file")
    _check(rc, "SMG1 index")
    n, r = int(cnt[0]), int(cnt[1])
    pay, pi, pd = np.empty(n, np.int64), np.empty((n, 4), np.int32), np.empty((n, 4), np.float64)
    rp, rd = np.empty(r, np.int64), np.empty((r, 6), np.float64)
    _check(lib.gurt_smg1_index(b.ctypes.data, b.size, n, r, pay.ctypes.data, pi.ctypes.data,
                               pd.ctypes.data, rp.ctypes.data, rd.ctypes.data, info.ctypes.data,
                               cnt.ctypes.data), "SMG1 index")
    pulses = dict(payload=pay, gates=pi[:, 0], sub=pi[:, 1], az_a=pi[:, 2], az_b=pi[:, 3],
                  time=pd[:, 0], counter=pd[:, 1], tick=pd[:, 2], burst=pd[:, 3])
    radials = dict(pulse=rp, az=rd[:, 0], el=rd[:, 1], rate=rd[:, 2], gates=rd[:, 3],
                   prt_us=rd[:, 4], noise_mw=rd[:, 5])
    return pulses, radials, dict(zip(_SMG1_INFO, info.tolist())), cnt


def smg1_table():
    """float32 [65536]: value of each SMG1 sample code."""
    lut = np.empty(65536, np.float32)
    _check(_iq_lib().gurt_smg1_table(lut.ctypes.data), "SMG1 table")
    return lut


def smg1_codes(buf, payload, gates, ngout, out=None):
    """uint16 [npulse, ngout, 2] sample codes in native byte order."""
    b = np.frombuffer(buf, dtype=np.uint8)
    po = np.ascontiguousarray(payload, dtype=np.int64)
    ga = np.ascontiguousarray(gates, dtype=np.int32)
    if out is None:
        out = np.empty((po.size, int(ngout), 2), np.uint16)
    _check(_iq_lib().gurt_smg1_codes(b.ctypes.data, b.size, po.size, po.ctypes.data, ga.ctypes.data,
                                     int(ngout), out.ctypes.data), "SMG1 decode")
    return out


def iq_range_to_pulse(src, gate0, out):
    """src float32 [gates, pulses, 2] into columns gate0.. of out complex64 [pulses, ngates]."""
    src = np.ascontiguousarray(src, dtype=np.float32)
    if src.ndim != 3 or src.shape[2] != 2 or src.shape[1] != out.shape[0]:
        raise ValueError("sample array shape does not match")
    _check(_iq_lib().gurt_iq_range_to_pulse(src.ctypes.data, src.shape[0], src.shape[1], int(gate0),
                                            out.shape[1], out.ctypes.data), "I/Q transpose")


def has_iq_fast():
    lib = _load()
    return lib is not None and hasattr(lib, "gurt_form_rays") and hasattr(lib, "gurt_iq_moments_into")


def form_rays(t, prt, trans, sweep, N, stag, exclude_transition, final, gap_s):
    """Dwell rays of a pulse stream (see gurt_form_rays). Returns (starts, lens, next)."""
    lib = _iq_lib()
    t = np.ascontiguousarray(t, dtype=np.float64)
    n = t.size
    pr = np.ascontiguousarray(prt, dtype=np.float64) if stag else None
    tr = np.ascontiguousarray(trans, dtype=np.uint8) if trans is not None else None
    sw = np.ascontiguousarray(sweep, dtype=np.int32)
    starts = np.empty(max(n, 1), np.int32)
    lens = np.empty(max(n, 1), np.int32)
    k, nxt = C.c_int64(), C.c_int64()
    _check(lib.gurt_form_rays(n, t.ctypes.data, _vp(pr), _vp(tr), sw.ctypes.data, int(N),
                              int(bool(stag)), int(bool(exclude_transition)), int(bool(final)),
                              float(gap_s), starts.ctypes.data, lens.ctypes.data,
                              C.byref(k), C.byref(nxt)), "form rays")
    k = k.value
    return starts[:k].copy(), lens[:k].copy(), nxt.value


def iq_moments_into(h, v, ray_start, ray_len, ray_el, range_km, params, out, ray0, field_mask=0):
    """Like iq_moments, writing rows [ray0, ray0 + len(ray_start)) of a preallocated
    float32 out [len(IQ_FIELDS), total_rays, ngates]. h / v / out must be C-contiguous
    (h, v complex64); safe to call from several threads on disjoint row ranges.
    field_mask: bit i = compute IQ_FIELDS[i] (0 = all); out then holds only the
    selected fields, in IQ_FIELDS order."""
    lib = _iq_lib()
    npul, ng = h.shape
    rs = np.ascontiguousarray(ray_start, dtype=np.int32)
    rl = np.ascontiguousarray(ray_len, dtype=np.int32)
    el = np.ascontiguousarray(ray_el, dtype=np.float32)
    rk = np.ascontiguousarray(range_km, dtype=np.float64)
    par = np.array([float(params.get(k, 0.0) or 0.0) for k in IQ_PARAMS] + [float(field_mask), float(params.get("uvm_vmax", 0.0) or 0.0)],
                   np.float64)
    _check(lib.gurt_iq_moments_into(h.ctypes.data, _vp(v), npul, ng, rs.size, rs.ctypes.data,
                                    rl.ctypes.data, el.ctypes.data, rk.ctypes.data,
                                    par.ctypes.data, par.size, out.shape[1], int(ray0),
                                    out.ctypes.data), "I/Q moments")


def has_uvm():
    """True when the library has unfolded-velocity matching (gurt_uvm_batch, gurt_fdc and the
    GURT_IQP_UVM_VMAX staggered-moments option)."""
    lib = _load()
    return lib is not None and hasattr(lib, "gurt_uvm_batch") and hasattr(lib, "gurt_fdc")


def uvm(vel, va, w=None, vmax=50.0, window=0, dev_lim=0.0, pick=1):
    """Unfolded-velocity matching. vel float [..., m] (NaN = unusable), va [m] unambiguous velocities (m/s),
    w [..., m] weights (e.g. SQI) or None. Returns (v, v_alt, fail). See libgurt/src/dealias.c."""
    lib = _need()
    if not hasattr(lib, "gurt_uvm_batch"):
        raise RuntimeError("this libgurt build has no UVM; rebuild it (make)")
    vel = np.asarray(vel, np.float32)
    lead, m = vel.shape[:-1], vel.shape[-1]
    V = np.ascontiguousarray(vel.reshape(-1, m))
    va = np.ascontiguousarray(va, np.float64)
    W = None if w is None else np.ascontiguousarray(np.asarray(w, np.float32).reshape(-1, m))
    n = V.shape[0]
    o, a, f = np.empty(n, np.float32), np.empty(n, np.float32), np.empty(n, np.uint8)
    _check(lib.gurt_uvm_batch(V.ctypes.data, va.ctypes.data, _vp(W), n, m, float(vmax), int(window),
                              float(dev_lim), int(pick), o.ctypes.data, a.ctypes.data,
                              f.ctypes.data), "UVM")
    return o.reshape(lead), a.reshape(lead), f.reshape(lead).astype(bool)


def fdc(v, nyq, sqi=None, ry=1, rg=2, wrap=True, tol=0.0, sqi_lim=0.4, replace=False, min_n=1):
    """2-D false-dealias correction (in a copy). Returns (v, n_changed)."""
    lib = _need()
    if not hasattr(lib, "gurt_fdc"):
        raise RuntimeError("this libgurt build has no FDC; rebuild it (make)")
    x = np.ascontiguousarray(np.asarray(v, np.float32).copy())
    nr, ng = x.shape
    ny = np.ascontiguousarray(np.broadcast_to(np.asarray(nyq, np.float64), (nr,)))
    sq = None if sqi is None else np.ascontiguousarray(sqi, np.float32)
    ch = C.c_int64()
    _check(lib.gurt_fdc(x.ctypes.data, ny.ctypes.data, _vp(sq), nr, ng, int(ry), int(rg), int(bool(wrap)),
                        float(tol), float(sqi_lim), int(bool(replace)), int(min_n), C.byref(ch)), "FDC")
    return x, ch.value


def has_unwrap():
    lib = _load()
    return lib is not None and hasattr(lib, "gurt_unwrap")


def unwrap(v, nyq, q=None, wrap=False, anchor=True, qmin=0.0, fill=0):
    """Global quality-guided dealiasing of a velocity sweep v [nrays, ngates] (NaN = no data); nyq scalar or per-ray.
    q = optional weights 0..1. Returns (float32 array, n_regions). See libgurt/src/unwrap.c."""
    lib = _need()
    if not hasattr(lib, "gurt_unwrap"):
        raise RuntimeError("this libgurt build has no unwrap; rebuild it (make)")
    x = np.ascontiguousarray(v, np.float32)
    nr, ng = x.shape
    ny = np.ascontiguousarray(np.broadcast_to(np.asarray(nyq, np.float64), (nr,)))
    qq = None if q is None else np.ascontiguousarray(q, np.float32)
    out = np.empty_like(x)
    nreg = C.c_int32()
    _check(lib.gurt_unwrap(x.ctypes.data, _vp(qq), ny.ctypes.data, nr, ng, int(bool(wrap)), int(bool(anchor)),
                           float(qmin), int(fill), out.ctypes.data, C.byref(nreg)), "unwrap")
    return out, nreg.value


def has_iq_codes():
    lib = _load()
    return lib is not None and hasattr(lib, "gurt_iq_moments_codes")


def iq_moments_codes(hc, vc, lut, ray_start, ray_len, ray_el, range_km, params, out, ray0,
                     field_mask=0):
    """iq_moments_into for 16-bit sample codes: hc / vc uint16 [npulse, ngates, 2]
    (C-contiguous, vc may be None), lut float32 [65536] (scaled values)."""
    lib = _iq_lib()
    npul, ng = hc.shape[0], hc.shape[1]
    rs = np.ascontiguousarray(ray_start, dtype=np.int32)
    rl = np.ascontiguousarray(ray_len, dtype=np.int32)
    el = np.ascontiguousarray(ray_el, dtype=np.float32)
    rk = np.ascontiguousarray(range_km, dtype=np.float64)
    par = np.array([float(params.get(k, 0.0) or 0.0) for k in IQ_PARAMS] + [float(field_mask), float(params.get("uvm_vmax", 0.0) or 0.0)],
                   np.float64)
    _check(lib.gurt_iq_moments_codes(hc.ctypes.data, _vp(vc), lut.ctypes.data, npul, ng, rs.size,
                                     rs.ctypes.data, rl.ctypes.data, el.ctypes.data,
                                     rk.ctypes.data, par.ctypes.data, par.size, out.shape[1],
                                     int(ray0), out.ctypes.data), "I/Q moments")


def iq_moments(h, v, ray_start, ray_len, ray_el, range_km, params):
    """Moments of the rays [ray_start[r], +ray_len[r]) of complex64 h / v [npulse, ngates].
    params: dict with IQ_PARAMS keys. Returns float32 [len(IQ_FIELDS), nrays, ngates]."""
    lib = _iq_lib()
    h = np.ascontiguousarray(h, dtype=np.complex64)
    v = None if v is None else np.ascontiguousarray(v, dtype=np.complex64)
    npul, ng = h.shape
    rs = np.ascontiguousarray(ray_start, dtype=np.int32)
    rl = np.ascontiguousarray(ray_len, dtype=np.int32)
    el = np.ascontiguousarray(ray_el, dtype=np.float32)
    rk = np.ascontiguousarray(range_km, dtype=np.float64)
    par = np.array([float(params.get(k, 0.0) or 0.0) for k in IQ_PARAMS], np.float64)
    out = np.empty((len(IQ_FIELDS), rs.size, ng), np.float32)
    _check(lib.gurt_iq_moments(h.ctypes.data, _vp(v), npul, ng, rs.size, rs.ctypes.data,
                               rl.ctypes.data, el.ctypes.data, rk.ctypes.data, par.ctypes.data,
                               par.size, out.ctypes.data), "I/Q moments")
    return out
