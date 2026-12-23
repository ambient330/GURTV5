# SPDX-License-Identifier: GPL-2.0-only
# GURT - Copyright (C) the GURT authors.
# This program is free software; you can redistribute it and/or modify it under
# the terms of the GNU General Public License version 2 as published by the
# Free Software Foundation. It is distributed WITHOUT ANY WARRANTY; see the
# file LICENSE for details.
"""GURT-view: Text for Help > Acceleration status: what is really being used, and why something is not."""
import os
import sys


def report(app=None):
    L = []
    add = L.append
    add("GURT acceleration status")
    add("=" * 25)
    add("Frozen exe: %s%s" % (bool(getattr(sys, "frozen", False)),
                              ("   (bundle: %s)" % getattr(sys, "_MEIPASS", "")) if getattr(sys, "frozen", False) else ""))
    add("Python %s on %s" % (sys.version.split()[0], sys.platform))
    env = {k: os.environ.get(k) for k in ("GURT_NATIVE_DORADE", "GURT_NO_NATIVE", "GURT_RENDER", "LIBGURT_DIR",
                                           "LIBGL_ALWAYS_SOFTWARE") if os.environ.get(k) is not None}
    add("Settings: %s" % (env or "none set (defaults)"))
    add("")

    add("libgurt (C library)")
    try:
        import gurt_native as gn
        path, err, found = gn.status()
        if path:
            add("  loaded: %s" % path)
            try:
                add("  version: %s" % gn.version())
            except Exception:
                pass
            add("  has DORADE parser: %s" % ("YES" if gn.has_dorade() else "NO  (this library is older than the parser: rebuild it)"))
        else:
            add("  NOT loaded: %s" % err)
        if found:
            add("  library files found: " + "; ".join(found))
    except Exception as e:
        add("  gurt_native could not be imported: %s: %s" % (type(e).__name__, e))
    add("")

    add("DORADE reading")
    try:
        import gurt_core
        st = gurt_core.DORADE_STATS
        add("  files read this session: C parser %d, Python reader %d" % (st["c"], st["python"]))
        add("  last reason the Python reader was used: %s" % (st["reason"] or "(none)"))
    except Exception as e:
        add("  unavailable: %s" % e)
    add("")

    add("Graphics")
    try:
        import polar_texture as pt
        gi = pt.GL_INFO
        if gi.get("error"):
            add("  OpenGL query failed: %s" % gi["error"])
        elif gi:
            add("  renderer: %s" % gi.get("renderer"))
            add("  OpenGL version: %s" % gi.get("version"))
            r = (gi.get("renderer") or "").lower()
            if any(k in r for k in ("llvmpipe", "software", "gdi generic", "softpipe")):
                add("  >> this is a SOFTWARE renderer: the CPU is drawing, not the GPU")
        else:
            add("  (nothing drawn yet: open a sweep, then check again)")
        _mode = os.environ.get("GURT_RENDER", "").strip().lower()
        add("  polar renderer: %s" % ("MESH forced (GURT_RENDER=mesh)" if _mode == "mesh" else
                                      "RASTER, CPU image of the view, after SoloII (GURT_RENDER=raster)" if _mode == "raster" else
                                      "GPU texture shader, %s (default)" % ("beam by beam" if pt.MODE == "beam" else "pixel by pixel, GURT_TEX_MODE=pixel")))
        try:
            ps = app.PREFETCH_STATS
            add("  next-file prefetch: %s  (used %d, loaded normally %d, started %d)" % (
                "off (GURT_PREFETCH=0)" if os.environ.get("GURT_PREFETCH") == "0" else "on", ps["hit"], ps["miss"], ps["started"]))
        except Exception:
            pass
        if not pt.USE_LUT:
            add("  ray/gate lookup tables: off (GURT_TEX_LUT=0), binary search only")
        if pt.FAIL["reason"]:
            add("  texture path turned off: %s" % pt.FAIL["reason"])
        if app is not None:
            for i, p in enumerate(getattr(app, "panels", [])):
                ppi = getattr(p, "ppi", None)
                if ppi is None:
                    continue
                if getattr(ppi, "_raster", None) is not None and getattr(ppi, "_tex_mode", False):
                    try:
                        import polar_raster as _prm
                        st = _prm.STATS
                        add("  panel %d: drawing with the RASTER renderer (pixel map from %s)" % (i + 1, st["backend"]))
                        add("      last view fill %.1f ms (%d pixels), color/gather %.1f ms" % (
                            st["cellmap_ms"] or 0.0, st["pixels"], st["gather_ms"] or 0.0))
                    except Exception:
                        pass
                    continue
                add("  panel %d: %s" % (i + 1, "drawing with the TEXTURE renderer" if getattr(ppi, "_tex_mode", False)
                                       else "drawing with the MESH" + ("" if getattr(ppi, "_tex", None) is not None
                                                                       else " (texture renderer not available)")))
                if getattr(ppi, "_tex_mode", False):
                    try:
                        pr = ppi._tex.shared_program
                        if getattr(ppi._tex, "_beam", False):
                            add("      drawn beam by beam (one triangle per ray); gate lookup: %s" % (
                                "table" if float(pr["u_rgl_n"]) > 0.5 else "binary search"))
                        else:
                            add("      drawn pixel by pixel (GURT_TEX_MODE=pixel); ray lookup: %s, gate lookup: %s" % (
                                "table" if float(pr["u_azl_n"]) > 0.5 else "binary search",
                                "table" if float(pr["u_rgl_n"]) > 0.5 else "binary search"))
                    except Exception:
                        pass
    except Exception as e:
        add("  polar_texture unavailable: %s: %s" % (type(e).__name__, e))
    return "\n".join(L)


if __name__ == "__main__":
    print(report())
