# GURT view presets: save and recall the look of the display (layout, field / colormap / limits per panel,
# range-ring and azimuth settings, zoom). GPL-2.0-only, part of GURT.
"""GURT-view: A preset is a small JSON dict.  ``capture(app)`` reads it from the running window and ``apply(app, preset)``
puts it back; both only touch attributes the window already has, so they are easy to test with a stub.

Stored in ``~/.gurt_view_presets.json`` as {name: preset}.  Presets can be exported / imported as separate files."""
import json
import os

PRESET_PATH = os.path.join(os.path.expanduser("~"), ".gurt_view_presets.json")
VERSION = 1

# window variables saved with a preset: attribute -> kind
_VARS = {"max_range": float, "ring_interval": float, "az_interval": float, "tick_interval": float,
         "show_rings": bool, "show_azimuths": bool, "show_ticks": bool, "az_from_ring": bool,
         "az_label_km": float, "ring_label_mode": str, "ring_label_deg": float}


def _get(obj, name, default=None):
    try:
        return getattr(obj, name).get()
    except Exception:
        return default


def capture(app, include_zoom=True, include_fields=True):
    """The current look of *app* as a plain dict."""
    p = {"version": VERSION}
    panels = list(getattr(app, "panels", []) or [])
    rows, cols = getattr(app, "_layout_rows", None), getattr(app, "_layout_cols", None)
    if rows and cols:
        p["layout"] = [int(rows), int(cols)]
    else:
        p["layout"] = [1, max(1, len(panels))]
    if include_fields:
        p["panels"] = []
        for pn in panels:
            p["panels"].append({"field": pn.field_combo.get(), "vmin": pn.vmin_var.get(),
                                "vmax": pn.vmax_var.get(), "cmap": pn.cmap_override})
    v = {}
    for k, kind in _VARS.items():
        val = _get(app, k)
        if val is not None:
            try:
                v[k] = kind(val)
            except (TypeError, ValueError):
                pass
    p["view"] = v
    if include_zoom and panels:
        try:
            r = panels[0].ppi._view.camera.rect
            p["zoom"] = [float(r.left), float(r.bottom), float(r.width), float(r.height)]
        except Exception:
            pass
    return p


def apply(app, preset, apply_zoom=True):
    """Put *preset* on *app*.  Fields that the open volume doesn't have are skipped (and returned in the list)."""
    skipped = []
    lay = preset.get("layout")
    if lay and len(lay) == 2:
        app._build_panel_grid(int(lay[0]), int(lay[1]))
    avail = None
    try:
        avail = set(app.volume.field_names) if app.volume else None
    except Exception:
        avail = None
    for pn, ps in zip(app.panels, preset.get("panels", [])):
        f = ps.get("field", "")
        if f and (avail is None or f in avail):
            pn.field_combo.set(f)
            pn.vmin_var.set(str(ps.get("vmin", "")))
            pn.vmax_var.set(str(ps.get("vmax", "")))
            pn.cmap_override = ps.get("cmap") or None
        elif f:
            skipped.append(f)
    for k, val in preset.get("view", {}).items():
        if k in _VARS:
            try:
                getattr(app, k).set(val)
            except Exception:
                pass
    if apply_zoom and preset.get("zoom") and len(preset["zoom"]) == 4:
        x, y, w, h = preset["zoom"]
        for pn in app.panels:
            try:
                from vispy.geometry import Rect
                pn.ppi._view.camera.rect = Rect(x, y, w, h)
            except Exception:
                pass
    try:
        app._schedule_refresh()
    except Exception:
        pass
    return skipped


def load_all(path=None):
    try:
        with open(path or PRESET_PATH, "r", encoding="utf-8") as fh:
            d = json.load(fh)
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


def save_all(presets, path=None):
    try:
        with open(path or PRESET_PATH, "w", encoding="utf-8") as fh:
            json.dump(presets, fh, indent=1)
        return True
    except Exception:
        return False


def save_named(name, preset, path=None):
    d = load_all(path)
    d[name] = preset
    return save_all(d, path)


def delete_named(name, path=None):
    d = load_all(path)
    if name in d:
        del d[name]
        return save_all(d, path)
    return False


def export_file(name, dest, path=None):
    d = load_all(path)
    if name not in d:
        return False
    with open(dest, "w", encoding="utf-8") as fh:
        json.dump({name: d[name]}, fh, indent=1)
    return True


def import_file(src, path=None):
    """Merge presets from *src*; returns the names added."""
    with open(src, "r", encoding="utf-8") as fh:
        new = json.load(fh)
    if not isinstance(new, dict):
        return []
    new = {k: v for k, v in new.items() if isinstance(v, dict)}
    d = load_all(path)
    d.update(new)
    save_all(d, path)
    return list(new)
