"""
IQ_beta/iq_engine.py

Core engine behind "Open I/Q File (Beta)": opens an I/Q time-series file
(iq_formats / iq_files: IWRF, Vaisala, RadarKit, SMG1, frxxIQ), computes the moments (iq_moments, on
libgurt) and packages the requested products as a duck-typed
RadarVolume/SweepData pair -- same attribute shape as gurt_core's classes --
so gurt_gui.py's PPI pipeline renders it like any other loaded file.

No Tkinter here; safe to use headlessly (e.g. from a script):

    vol, warnings = load_iq_volume("file.iwrf_ts", {"dbz_h": "DBZHC", "vel": "VEL"})
"""

import os
from datetime import datetime, timezone

import numpy as np

from .iq_formats import open_iq_source, IQFormatError, prefetch_file
from .iq_moments import compute_moments, read_cal_xml, PulseStore
from .products import product_by_key


class IQLoadError(Exception):
    """Raised for any failure between opening the file and producing a
    renderable volume. str(e) is shown to the user as-is."""
    pass


class SweepData:
    """Duck-typed stand-in for gurt_core.SweepData (kept local so IQ_beta
    has no import dependency on the app)."""
    def __init__(self):
        self.azimuth = None
        self.elevation = None
        self.ranges = None
        self.fixed_angle = 0.0
        self.fields = {}
        self.range_folded = {}
        self.radar_name = "Unknown"
        self.scan_time = None
        self.scan_type = "ppi"
        self.instrument_parameters = {}
        self.ray_time = None


class RadarVolume:
    """Duck-typed stand-in for gurt_core.RadarVolume."""
    def __init__(self):
        self.sweeps = []
        self.field_names = []
        self.radar_name = "Unknown"
        self.scan_time = None
        self.latitude = 0.0
        self.longitude = 0.0
        self.altitude = 0.0
        self.instrument_parameters = {}


def is_koun_file(path, instrument_name=None):
    """True if 'koun' shows up in the filename or site name (dialog warning only)."""
    name = os.path.basename(path).lower()
    if 'koun' in name:
        return True
    if instrument_name and 'koun' in str(instrument_name).lower():
        return True
    return False


def _utc(t):
    try:
        return datetime.fromtimestamp(float(t), tz=timezone.utc).replace(tzinfo=None)
    except (ValueError, OSError, OverflowError, TypeError):
        return None


def load_iq_volume(path, selected_keys, fmt="auto", dwell=32, dwell_units="pulses",
                   calibration_file=None, exclude_transition=True, atten=True,
                   snr_min_db=-20.0, progress_cb=None, verbose=False, az_deg=None,
                   pulses_per_ray=None, ray_spacing_deg=None, keep_pulses=True):
    """
    Load an I/Q file and compute the requested moment products.

    selected_keys : {product_key: output_field_name} (keys from products.PRODUCT_SPECS)
    fmt           : "auto", "IWRF", "Vaisala", "RadarKit", "SMG1" or "frxxIQ"
    dwell, dwell_units: pulse-pair dwell length per ray, in "pulses", "ms"
                    or "deg" (antenna motion); default 32 pulses; 0 = the
                    radar's own dwell from the file, else 0.5 deg. pulses_per_ray / ray_spacing_deg /
                    az_deg are older spellings of the same setting.
    calibration_file: optional LROSE TsCalAuto / DsRadarCalib XML (IWRF)
    Returns (RadarVolume, [warning strings]).
    """
    def _progress(msg):
        if progress_cb:
            progress_cb(msg)

    if az_deg is not None and ray_spacing_deg is None:
        ray_spacing_deg = az_deg
    if not selected_keys:
        raise IQLoadError("No products were selected to render.")

    cal = None
    if calibration_file:
        try:
            cal = read_cal_xml(calibration_file)
        except Exception as e:
            raise IQLoadError(f"Could not read the calibration file:\n{e}") from e

    prefetch_file(path, progress_cb)          # stream the file into the OS cache first
    _progress("Reading pulse headers…")
    try:
        kw = {"calibration": cal} if cal else {}
        src = open_iq_source(path, fmt, **kw)
    except IQFormatError as e:
        raise IQLoadError(str(e)) from e
    except Exception as e:
        raise IQLoadError(f"Failed to read file:\n{e}") from e
    if cal and src.meta["format"] != "IWRF":
        src.close()
        raise IQLoadError("A calibration XML can only be applied to IWRF files.")

    meta = src.meta
    dual_pol = bool(meta.get("dual_pol"))
    warnings = []
    active = {}
    for key, out_name in selected_keys.items():
        spec = product_by_key(key)
        if spec is None:
            continue
        if spec['dual_pol_required'] and not dual_pol:
            warnings.append(f"Skipped {spec['label']} ({out_name}) — file is single-polarization.")
            continue
        active[key] = out_name
    if not active:
        src.close()
        raise IQLoadError("None of the selected products could be produced — this file is "
                          "single-polarization and every checked product requires dual-pol data.")

    store = None
    if keep_pulses and _store_fits(meta):
        try:
            store = PulseStore(src, progress_cb=progress_cb)
        except MemoryError:
            store = None
            warnings.append("Not enough memory to keep the pulses: dwell changes will re-read the file.")
    if store is not None:
        src.close()
        src = store
    # only the moments behind the selected products are computed
    need = sorted({product_by_key(k)["moment"] for k in active})
    moment_kw = dict(exclude_transition=exclude_transition, snr_min_db=snr_min_db, atten=atten,
                     fields=need)
    _progress("Computing moments…")
    try:
        sweeps, info = compute_moments(src, dwell=dwell, dwell_units=dwell_units,
                                       pulses_per_ray=pulses_per_ray,
                                       ray_spacing_deg=ray_spacing_deg,
                                       progress_cb=progress_cb, **moment_kw)
    except Exception as e:
        raise IQLoadError(f"Moment computation failed:\n{e}") from e
    finally:
        src.close()
    warnings.extend(info["notes"])
    vol = _build_volume(meta, sweeps, info, active, warnings)
    if store is not None:
        vol.iq_session = IQSession(store, active, moment_kw, vol)
    _progress(_summary(meta, vol, info))
    if verbose:
        print(_summary(meta, vol, info))
    return vol, warnings


def _store_fits(meta):
    """Whether the decoded pulses (complex64) fit comfortably in RAM."""
    need = int(meta.get("npulses") or 0) * int(meta["ngates"]) * 8 * (2 if meta.get("dual_pol") else 1)
    cap = float(os.environ.get("GURT_IQ_MAX_GB", "4")) * 1e9
    try:
        import psutil
        cap = min(cap, 0.5 * psutil.virtual_memory().available)
    except Exception:
        pass
    return 0 < need <= cap


def _summary(meta, vol, info):
    return (f"{meta['format']}: {len(vol.sweeps)} sweep(s), {info['pulses_per_ray']}-pulse dwell"
            + (f" ({info['dwell_ms']:.1f} ms" + (", radar's own" if info["dwell_source"] == "file" else "") + ")"
               if info.get("dwell_ms") else "")
            + (", staggered PRT" if info["staggered"] else "")
            + ("" if info["native"] else " (numpy fallback: libgurt not found)"))


class IQSession:
    """The decoded pulses of an opened I/Q file plus the settings they were
    processed with. Re-estimates the moments for a new dwell straight from
    memory (no file read, no decode), one sweep at a time if wanted: sweeps
    are contiguous runs of pulses and rays never cross them, so a sweep
    computed alone is identical to the same sweep of a full pass."""

    def __init__(self, store, active, moment_kw, volume):
        self.store, self.active, self.moment_kw = store, dict(active), dict(moment_kw)
        self.staggered = bool(store.meta.get("staggered") and store.meta.get("prt_long_s"))
        b = store.block
        sw = np.asarray(b.sweep)
        cut = np.flatnonzero(sw[1:] != sw[:-1]) + 1
        self.runs = list(zip(np.r_[0, cut].tolist(), np.r_[cut, sw.size].tolist()))
        # volume sweep i <- pulse run vol_runs[i] (runs too short for a ray have no sweep)
        t = np.asarray(b.time, float)
        starts = np.array([t[a] for a, _ in self.runs])
        self.vol_runs = []
        for s in volume.sweeps:
            rt = np.asarray(getattr(s, "ray_time", []), float)
            k = int(np.searchsorted(starts, rt[0], side="right") - 1) if rt.size else 0
            self.vol_runs.append(max(0, min(k, len(self.runs) - 1)))

    def _sub(self, run):
        a, b = self.runs[run]
        return _SubStore(self.store, a, b)

    def compute_sweeps(self, pulses, run_ids):
        """{run: SweepData or None} for the given pulse runs, plus the info of the last."""
        meta = dict(self.store.meta)
        out, info = {}, None
        for r in run_ids:
            try:
                sweeps, info = compute_moments(self._sub(r), dwell=int(pulses), dwell_units="pulses",
                                               **self.moment_kw)
            except ValueError:            # too few pulses for one ray at this dwell
                out[r] = None
                continue
            out[r] = _make_sweep(meta, sweeps[0], info, self.active) if sweeps else None
        return out, info

    def assemble(self, base_volume, computed, info):
        """A volume like base_volume, with the sweeps in `computed` replaced."""
        meta = self.store.meta
        vol = RadarVolume()
        vol.sweeps = [computed[r] if computed.get(r) is not None else base_volume.sweeps[i]
                      for i, r in enumerate(self.vol_runs)]
        for k in ("field_names", "radar_name", "scan_time", "latitude", "longitude", "altitude",
                  "instrument_parameters"):
            setattr(vol, k, getattr(base_volume, k, None))
        vol.instrument_parameters = dict(vol.sweeps[0].instrument_parameters) if vol.sweeps else {}
        vol.iq_info = dict(getattr(base_volume, "iq_info", {}) or {})
        if info:
            vol.iq_info.update(pulses_per_ray=info["pulses_per_ray"], dwell_ms=info["dwell_ms"],
                               dwell_source="set", nyquist=info["nyquist"])
        vol.iq_session = self
        vol.format = meta.get("format")
        return vol

    def reprocess(self, pulses, base_volume=None, sweep_index=None):
        """New volume at `pulses` per dwell. With sweep_index, only that volume
        sweep is recomputed (others come from base_volume); else all of them."""
        if sweep_index is not None and base_volume is not None:
            runs = [self.vol_runs[sweep_index]]
        else:
            runs = list(dict.fromkeys(self.vol_runs))
        computed, info = self.compute_sweeps(pulses, runs)
        if base_volume is None:
            missing = [r for r in runs if computed.get(r) is None]
            if missing:                  # no previous sweep to fall back on: full pass
                meta = dict(self.store.meta)
                sweeps, info = compute_moments(self.store, dwell=int(pulses), dwell_units="pulses",
                                               **self.moment_kw)
                vol = _build_volume(meta, sweeps, info, self.active, list(info["notes"]))
                vol.iq_session = self
                return vol, info
            base_volume = _Placeholder(len(self.vol_runs))
            vol = self.assemble(base_volume, computed, info)
            names = []
            for sw in vol.sweeps:
                names += [n for n in sw.fields if n not in names]
            vol.field_names = names
            vol.radar_name = self.store.meta.get("radar_name") or "Unknown"
            vol.scan_time = vol.sweeps[0].scan_time if vol.sweeps else None
            vol.latitude = self.store.meta.get("latitude") or 0.0
            vol.longitude = self.store.meta.get("longitude") or 0.0
            vol.altitude = self.store.meta.get("altitude") or 0.0
            return vol, info
        return self.assemble(base_volume, computed, info), info

    @property
    def nbytes(self):
        return self.store.nbytes


class _Placeholder:
    def __init__(self, n):
        self.sweeps = [None] * n


class _SubStore:
    """Pulses [a, b) of a PulseStore (views, no copy), usable as a compute_moments source."""

    def __init__(self, store, a, b):
        from .iq_formats import PulseBlock
        B = store.block
        self.meta = dict(store.meta)
        self.meta["npulses"] = b - a
        self.noise_estimate = store.noise_estimate
        sl = slice(a, b)
        self.block = PulseBlock(B.h[sl], None if B.v is None else B.v[sl], B.az[sl], B.el[sl],
                                B.time[sl], B.prt[sl], B.transition[sl], B.sweep[sl],
                                B.fixed_angle[sl])

    def blocks(self, size=None):
        yield self.block

    def close(self):
        pass


def _make_sweep(meta, s, info, active, names_order=None):
    """SweepData for one compute_moments sweep dict (fields renamed to the products)."""
    sw = SweepData()
    sw.azimuth = s["azimuth"]
    sw.elevation = s["elevation"]
    sw.ranges = info["ranges_m"]
    sw.fixed_angle = s["fixed_angle"]
    sw.radar_name = meta.get("radar_name") or "Unknown"
    sw.scan_type = "rhi" if meta.get("is_rhi") else "ppi"
    sw.scan_time = _utc(s["time"][0]) if len(s["time"]) else None
    sw.ray_time = s["time"]
    for key, out_name in active.items():
        mom = product_by_key(key)["moment"]
        arr = s["fields"].get(mom)
        if arr is None:
            continue
        sw.fields[out_name] = np.ma.masked_invalid(arr, copy=False)
        if names_order is not None and out_name not in names_order:
            names_order.append(out_name)
    ip = {
        'nyquist_velocity': {'data': np.full(len(sw.azimuth), info["nyquist"], np.float32)},
        'prt': {'data': np.full(len(sw.azimuth), meta["prt_s"], np.float64)},
        'frequency': {'data': np.array([299792458.0 / meta["wavelength_m"]], np.float64)},
    }
    if info["staggered"]:
        ip['prt_ratio'] = {'data': np.full(len(sw.azimuth), meta["prt_s"] / meta["prt_long_s"], np.float32)}
    sw.instrument_parameters = ip
    return sw


def _build_volume(meta, sweeps, info, active, warnings):

    out_sweeps = []
    names_order = []
    for sd in sweeps:
        out_sweeps.append(_make_sweep(meta, sd, info, active, names_order))

    for key, out_name in active.items():
        if out_name not in names_order:
            warnings.append(f"Skipped {out_name} — not available for this file.")
    if not names_order:
        raise IQLoadError("No products could be computed for this file.\n\n" + "\n".join(warnings))

    vol = RadarVolume()
    vol.sweeps = out_sweeps
    vol.field_names = names_order
    vol.radar_name = meta.get("radar_name") or "Unknown"
    vol.scan_time = out_sweeps[0].scan_time if out_sweeps else None
    vol.latitude = meta.get("latitude") or 0.0
    vol.longitude = meta.get("longitude") or 0.0
    vol.altitude = meta.get("altitude") or 0.0
    vol.instrument_parameters = dict(out_sweeps[0].instrument_parameters) if out_sweeps else {}
    vol.iq_info = dict(format=meta["format"], pulses_per_ray=info["pulses_per_ray"],
                       dwell_ms=info["dwell_ms"], dwell_source=info["dwell_source"],
                       staggered=info["staggered"], nyquist=info["nyquist"],
                       native=info["native"])
    vol.iq_session = None
    return vol
