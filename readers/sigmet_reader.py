#!/usr/bin/env python3
"""
readers/sigmet_reader.py — Pure-Python + numba SIGMET/IRIS raw-product
reader for GURT.

Reads Vaisala IRIS "raw" ingest files (RECORD_SIZE=6144-byte blocked
files, the same layout Py-ART's `pyart.io.sigmet.SigmetFile` and
xradar's `iris.py` decode). No cython, no pyart, no xarray — just
`struct` for the (tiny, one-shot) header parsing and numba `njit`/
`prange` for the two hot loops:

  1. `_decompress_sweep`      — walks the run-length-ish record/ray
                                 compression scheme (sequential by
                                 nature, but JIT-compiled to C speed).
  2. `_convert_rays_parallel` — turns raw counts into physical units
                                 per data type (independent per ray,
                                 so this one *does* run across threads
                                 with `prange`).

If numba isn't installed, everything still runs (falls back to
identity decorators / a plain range loop) — just slower.

Ported from the SigmetFile Cython reader (record/ray decompression)
and the IRIS struct tables (header layout) that were used as
reference while writing this module. Lives in ``readers/`` alongside
``dorade_reader.py`` / ``cfradial_reader.py`` and is re-exported the
same way::

    from readers import read_sigmet

Only the classic "raw" ingest-data layout is handled (multi-sweep,
one file per volume). IRIS *product* files (single-sweep PPI/RHI
product exports, different header layout) are NOT handled here and
raise ``ValueError``.
"""

from __future__ import annotations

import struct
import warnings
from datetime import datetime, timedelta
from typing import Optional

import numpy as np

try:
    from numba import njit, prange
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False

    def njit(*args, **kwargs):  # type: ignore[no-redef]
        # no-op decorator fallback: @njit or @njit(...)
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]

        def _wrap(fn):
            return fn

        return _wrap

    prange = range  # type: ignore[assignment]


RECORD_SIZE = 6144          # bytes per blocked record
RECORD_WORDS = RECORD_SIZE // 2   # 3072 int16 words per record


# Struct tables (ported from the IRIS Programmer's Manual / SigmetFile.pyx)

SINT1, UINT1 = "b", "B"
SINT2, UINT2 = "h", "H"
SINT4, UINT4 = "i", "I"
BIN1, BIN2, BIN4 = "B", "H", "I"

STRUCTURE_HEADER = (
    ("structure_identifier", SINT2),
    ("format_version", SINT2),
    ("bytes_in_structure", SINT4),
    ("reserved", SINT2),
    ("flag", SINT2),
)

YMDS_TIME = (
    ("seconds", SINT4),
    ("milliseconds", UINT2),
    ("year", SINT2),
    ("month", SINT2),
    ("day", SINT2),
)

COLOR_SCALE_DEF = (
    ("iflags", UINT4), ("istart", SINT4), ("istep", SINT4),
    ("icolcnt", SINT2), ("iset_and_scale", UINT2), ("ilevel_seams", "32s"),
)

PRODUCT_CONFIGURATION = (
    ("structure_header", "12s"), ("product_type_code", UINT2),
    ("scheduling_code", UINT2), ("seconds_between_runs", SINT4),
    ("generation_time", "12s"), ("sweep_ingest_time", "12s"),
    ("file_ingest_time", "12s"), ("spare_0", "6s"), ("product_name", "12s"),
    ("task_name", "12s"), ("flag", UINT2), ("x_scale", SINT4),
    ("y_scale", SINT4), ("z_scale", SINT4), ("x_size", SINT4),
    ("y_size", SINT4), ("z_size", SINT4), ("x_location", SINT4),
    ("y_location", SINT4), ("z_location", SINT4), ("maximum_range", SINT4),
    ("spare_1", "2s"), ("data_type", UINT2), ("projection_name", "12s"),
    ("input_data_type", UINT2), ("projection_type", UINT1), ("spare_2", "1s"),
    ("radial_smoother", SINT2), ("times_run", SINT2), ("zr_constant", SINT4),
    ("zr_exponent", SINT4), ("x_smoother", SINT2), ("y_smoother", SINT2),
    ("product_specific_bytes", "80s"), ("minor_task_suffix", "16s"),
    ("spare_3", "12s"), ("color_scale_def", "48s"),
)

PRODUCT_END = (
    ("site_name", "16s"), ("iris_version_created", "8s"),
    ("ingest_iris_version", "8s"), ("ingest_time", "12s"), ("spare_0", "28s"),
    ("GMT_minute_offset_local", SINT2), ("ingest_hardware_name_", "16s"),
    ("ingest_site_name_", "16s"), ("GMT_minute_offset_standard", SINT2),
    ("latitude", BIN4), ("longitude", BIN4), ("ground_height", SINT2),
    ("radar_height", SINT2), ("prf", SINT4), ("pulse_width", SINT4),
    ("signal_processor_type", UINT2), ("trigger_rate", UINT2),
    ("samples_used", SINT2), ("clutter_filter", "12s"),
    ("number_linear_filter", UINT2), ("wavelength", SINT4),
    ("truncation_height", SINT4), ("first_bin_range", SINT4),
    ("last_bin_range", SINT4), ("number_bins", SINT4), ("flag", UINT2),
    ("number_ingest", SINT2), ("polarization", UINT2),
    ("horizontal_calibration_i0", SINT2), ("horizontal_calibration_noise", SINT2),
    ("horizontal_radar_constant", SINT2), ("reciever_bandwidth", UINT2),
    ("horizontal_current_noise", SINT2), ("vertical_current_noise", SINT2),
    ("ldr_offset", SINT2), ("zdr_offset", SINT2), ("tcf_cal_flags_1", UINT2),
    ("tcf_cal_flags_2", UINT2),
    ("spare_bit1", UINT1), ("spare_bit2", UINT1), ("spare_bit3", UINT1),
    ("spare_bit4", UINT1), ("spare_bit5", UINT1), ("spare_bit6", UINT1),
    ("spare_1", "12s"), ("standard_parallel_1", BIN4),
    ("standard_parallel_2", BIN4), ("earth_radius", UINT4),
    ("inverse_flatting", UINT4), ("fault_status", UINT4), ("input_mask", UINT4),
    ("number_log_filter", UINT2), ("cluttermap", UINT2),
    ("latitude_projection", BIN4), ("longitude_projection", BIN4),
    ("product_sequence_number", SINT2), ("spare_2", "32s"), ("melting_level", SINT2),
    ("radar_height_above_reference", SINT2), ("number_elements", SINT2),
    ("mean_wind_speed", UINT1), ("mean_wind_direction", BIN1), ("spare_3", "2s"),
    ("tz_name", "8s"), ("extended_product_header_offset", UINT4), ("spare_4", "4s"),
)

PRODUCT_HDR = (
    ("structure_header", "12s"), ("product_configuration", "320s"),
    ("product_end", "308s"),
)

DSP_DATA_MASK = (
    ("mask_word_0", UINT4), ("extended_header_type", UINT4),
    ("mask_word_1", UINT4), ("mask_word_2", UINT4), ("mask_word_3", UINT4),
    ("mask_word_4", UINT4),
)

TASK_DSP_MODE_BATCH = (
    ("low_prf_hz", UINT2), ("low_prf_factional", UINT2),
    ("low_prf_sample_size", SINT2), ("low_prf_range_averaging", SINT2),
    ("reflectivity_unfolding_threshold", SINT2),
    ("velocity_unfolding_threshold", SINT2),
    ("width_unfolding_threshold", SINT2), ("spare_0", "18s"),
)

TASK_DSP_INFO = (
    ("major_mode", UINT2), ("dsp_type", UINT2),
    ("current_data_type_mask", "24s"), ("original_data_type_mask", "24s"),
    ("task_dsp_mode", "32s"), ("spare_0", "52s"), ("prf", SINT4),
    ("pulse_width", SINT4), ("multi_prf_flag", UINT2), ("dual_prf_delay", SINT2),
    ("agc_feedback_code", UINT2), ("sample_size", SINT2),
    ("gain_control_flag", UINT2), ("clutter_filter_name", "12s"),
    ("linear_filter_first_bin", UINT1), ("log_filter_first_bin", UINT1),
    ("attenuation", SINT2), ("gas_attenuation", UINT2),
    ("cluttermap_flag", UINT2), ("tranmitter_phase_sequence", UINT2),
    ("ray_header_mask", UINT4), ("playback_flag", UINT2), ("spare_1", "2s"),
    ("custom_ray_header_name", "16s"), ("spare_2", "120s"),
)

TASK_CALIB_INFO = (
    ("reflectivity_slope", SINT2), ("reflectivity_noise_threshold", SINT2),
    ("clutter_correction_threshold", SINT2), ("sqi_threshold", SINT2),
    ("power_threshold", SINT2), ("spare_0", "8s"),
    ("reflectivity_calibration", SINT2),
    ("uncorrected_reflectivity_threshold_flags", UINT2),
    ("corrected_reflectivity_threshold_flags", UINT2),
    ("velocity_threshold_flags", UINT2), ("width_threshold_flags", UINT2),
    ("zdr_threshold_flags", UINT2), ("spare_1", "6s"), ("flags", UINT2),
    ("spare_2", "2s"), ("ldr_bias", SINT2), ("zdr_bias", SINT2),
    ("nexrad_clutter_threshold", SINT2), ("nexrad_clutter_skip", UINT2),
    ("horizontal_i0_calibration", SINT2), ("vertical_i0_calibration", SINT2),
    ("horizontal_noise_calibration", SINT2), ("vertical_noise_calibration", SINT2),
    ("horizontal_radar_constant", SINT2), ("vertical_radar_constant", SINT2),
    ("reciever_bandwidth", UINT2), ("flags2", UINT2), ("spare_3", "256s"),
)

TASK_RANGE_INFO = (
    ("first_bin_range", SINT4), ("last_bin_range", SINT4),
    ("number_input_bins", SINT2), ("number_output_bins", SINT2),
    ("step_input_bins", SINT4), ("step_output_bins", SINT4),
    ("variable_range_bin_flag", UINT2), ("range_bin_averaging_flag", SINT2),
    ("spare_0", "136s"),
)

TASK_SCAN_INFO = (
    ("antenna_scan_mode", UINT2), ("angular_resolution_desired", SINT2),
    ("spare_0", "2s"), ("number_sweeps", SINT2),
    ("task_scan_type_scan_info", "200s"), ("spare_1", "112s"),
)

TASK_MISC_INFO = (
    ("wavelength", SINT4), ("tr_serial_number", "16s"), ("transmit_power", SINT4),
    ("flags", UINT2), ("polarization_type", UINT2), ("trucation_height", SINT4),
    ("spare_0", "18s"), ("spare_1", "12s"), ("comment_bytes", SINT2),
    ("horizontal_beamwidth", BIN4), ("vertical_beamwidth", BIN4),
    ("customer_storage", "40s"), ("spare_2", "208s"),
)

TASK_END_INFO = (
    ("task_major_number", SINT2), ("task_minor_number", SINT2),
    ("task_configuration_file_name", "12s"), ("task_description", "80s"),
    ("number_tasks", SINT4), ("task_state", UINT2), ("spare_0", "2s"),
    ("task_data_time", "12s"), ("spare_1", "204s"),
)

TASK_SCHED_INFO = (
    ("start_time", SINT4), ("stop_time", SINT4), ("skip_time", SINT4),
    ("last_run_time", SINT4), ("time_used_last_run", SINT4),
    ("last_run_day", SINT4), ("flag", UINT2), ("spare_0", "94s"),
)

TASK_CONFIGURATION = (
    ("structure_header", "12s"), ("task_sched_info", "120s"),
    ("task_dsp_info", "320s"), ("task_calib_info", "320s"),
    ("task_range_info", "160s"), ("task_scan_info", "320s"),
    ("task_misc_info", "320s"), ("task_end_info", "320s"), ("comments", "720s"),
)

INGEST_CONFIGURATION = (
    ("filename", "80s"), ("number_files", SINT2), ("number_sweeps_completed", SINT2),
    ("total_size", SINT4), ("volume_scan_start_time", "12s"), ("spare_0", "12s"),
    ("ray_header_bytes", SINT2), ("extended_ray_header_bytes", SINT2),
    ("number_task_config_table", SINT2), ("playback_version", SINT2),
    ("spare_1", "4s"), ("iris_version", "8s"), ("hardware_site", "16s"),
    ("gmt_offset_minutes_local", SINT2), ("site_name", "16s"),
    ("gmt_offset_minutes_standard", SINT2), ("latitude_radar", BIN4),
    ("longitude_radar", BIN4), ("height_site", SINT2), ("height_radar", SINT2),
    ("resolution_rays", UINT2), ("first_ray_index", UINT2),
    ("number_rays_sweep", UINT2), ("gparam_bytes", SINT2),
    ("altitude_radar", SINT4), ("velocity_east", SINT4), ("velocity_north", SINT4),
    ("velocity_up", SINT4), ("antenna_offset_starboard", SINT4),
    ("antenna_offset_bow", SINT4), ("antenna_offset_up", SINT4),
    ("fault_status", UINT4), ("melting_layer", SINT2), ("spare_2", "2s"),
    ("local_timezone", "8s"), ("flags", UINT4), ("configuration_name", "16s"),
    ("spare_3", "228s"),
)

INGEST_HEADER = (
    ("structure_header", "12s"), ("ingest_configuration", "480s"),
    ("task_configuration", "2612s"), ("spare_0", "732s"), ("gparm", "128s"),
    ("reserved", "920s"),
)

INGEST_DATA_HEADER = (
    ("structure_header", "12s"), ("sweep_start_time", "12s"),
    ("sweep_number", SINT2), ("number_rays_sweep", SINT2),
    ("first_ray_index", SINT2), ("number_rays_file_expected", SINT2),
    ("number_rays_file_actual", SINT2), ("fixed_angle", BIN2),
    ("bit_per_bin", SINT2), ("data_type", UINT2), ("spare_0", "36s"),
)

RAW_PROD_BHDR = (
    ("record_number", SINT2), ("sweep_number", SINT2),
    ("first_ray_offset", SINT2), ("ray_number", SINT2), ("flags", UINT2),
    ("spare_0", "2s"),
)

# Data type codes we know how to decode (name -> IRIS data_type int).
# Anything else is skipped with a warning rather than crashing the load.
SIGMET_DATA_TYPES = {
    0: "XHDR", 1: "DBT", 2: "DBZ", 3: "VEL", 4: "WIDTH", 5: "ZDR",
    7: "DBZC", 8: "DBT2", 9: "DBZ2", 10: "VEL2", 11: "WIDTH2", 12: "ZDR2",
    14: "KDP", 15: "KDP2", 16: "PHIDP", 17: "VELC", 18: "SQI", 19: "RHOHV",
    20: "RHOHV2", 21: "DBZC2", 22: "VELC2", 23: "SQI2", 24: "PHIDP2",
    46: "RHOH", 47: "RHOH2", 48: "RHOV", 49: "RHOV2", 55: "HCLASS",
    56: "HCLASS2", 65: "SNR8", 66: "SNR16",
}

# Numeric "kind" codes handed to the numba conversion kernels below —
# keeps the JIT'd functions free of Python string comparisons.
_KIND_DBT = 0        # 1-byte, (n-64)/2,               like_dbt family
_KIND_VEL = 1        # 1-byte, (n-128)/127 * nyquist
_KIND_WIDTH = 2       # 1-byte, n/256 * nyquist
_KIND_ZDR = 3        # 1-byte, (n-128)/16
_KIND_KDP = 4        # 1-byte, sign/exp formula / wavelength
_KIND_PHIDP = 5      # 1-byte, 180*(n-1)/254
_KIND_SQI = 6        # 1-byte, sqrt((n-1)/253)
_KIND_HCLASS = 7     # 1-byte, passthrough with 0/255 masked
_KIND_DBT2 = 8       # 2-byte, (n-32768)/100
_KIND_WIDTH2 = 9      # 2-byte, n/100 * nyquist
_KIND_PHIDP2 = 10     # 2-byte, 360*(n-1)/65534
_KIND_SQI2 = 11       # 2-byte, (n-1)/65533
_KIND_HCLASS2 = 12    # 2-byte, passthrough
_KIND_UNKNOWN = -1

_ONE_BYTE_KIND = {
    "DBT": _KIND_DBT, "DBZ": _KIND_DBT, "DBZC": _KIND_DBT,
    "SNR8": _KIND_DBT,
    "VEL": _KIND_VEL, "VELC": _KIND_VEL,
    "WIDTH": _KIND_WIDTH,
    "ZDR": _KIND_ZDR,
    "KDP": _KIND_KDP,
    "PHIDP": _KIND_PHIDP,
    "SQI": _KIND_SQI, "RHOHV": _KIND_SQI, "RHOH": _KIND_SQI, "RHOV": _KIND_SQI,
    "HCLASS": _KIND_HCLASS,
}
_TWO_BYTE_KIND = {
    "DBT2": _KIND_DBT2, "DBZ2": _KIND_DBT2, "DBZC2": _KIND_DBT2,
    "VEL2": _KIND_DBT2, "VELC2": _KIND_DBT2, "ZDR2": _KIND_DBT2,
    "KDP2": _KIND_DBT2, "SNR16": _KIND_DBT2,
    "WIDTH2": _KIND_WIDTH2,
    "PHIDP2": _KIND_PHIDP2,
    "SQI2": _KIND_SQI2, "RHOHV2": _KIND_SQI2, "RHOH2": _KIND_SQI2, "RHOV2": _KIND_SQI2,
    "HCLASS2": _KIND_HCLASS2,
}

# fields that need a per-file scale (nyquist velocity or wavelength) applied
# on top of the base kind formula.
_NEEDS_NYQUIST = {"VEL", "VEL2", "VELC", "VELC2", "WIDTH", "WIDTH2"}
_NEEDS_WAVELENGTH = {"KDP", "KDP2"}


# Header unpacking helpers (pure Python — run once per file, no need for
# numba here; the cost is a handful of struct.unpack() calls)

def _unpack_structure(buf: bytes, structure) -> dict:
    fmt = "<" + "".join(f[1] for f in structure)
    vals = struct.unpack(fmt, buf)
    return dict(zip((f[0] for f in structure), vals))


def _unpack_key(dic, key, structure):
    dic[key] = _unpack_structure(dic[key], structure)


def bin2_to_angle(bin2) -> float:
    return 360.0 * bin2 / 65536.0


def bin4_to_angle(bin4) -> float:
    return 360.0 * bin4 / 4294967296.0


def _decode_ymds(d: dict) -> Optional[datetime]:
    ms = d["milliseconds"] & 0x3FF
    try:
        return datetime(d["year"], d["month"], d["day"]) + timedelta(
            seconds=d["seconds"], milliseconds=ms
        )
    except ValueError:
        return None


def _unpack_product_hdr(record: bytes) -> dict:
    hdr = _unpack_structure(record[:640], PRODUCT_HDR)
    _unpack_key(hdr, "structure_header", STRUCTURE_HEADER)
    _unpack_key(hdr, "product_configuration", PRODUCT_CONFIGURATION)
    _unpack_key(hdr, "product_end", PRODUCT_END)
    return hdr


def _unpack_ingest_header(record: bytes) -> dict:
    hdr = _unpack_structure(record[:4884], INGEST_HEADER)
    _unpack_key(hdr, "structure_header", STRUCTURE_HEADER)
    _unpack_key(hdr, "ingest_configuration", INGEST_CONFIGURATION)
    _unpack_key(hdr, "task_configuration", TASK_CONFIGURATION)

    tc = hdr["task_configuration"]
    _unpack_key(tc, "task_sched_info", TASK_SCHED_INFO)
    _unpack_key(tc, "task_dsp_info", TASK_DSP_INFO)
    _unpack_key(tc, "task_calib_info", TASK_CALIB_INFO)
    _unpack_key(tc, "task_range_info", TASK_RANGE_INFO)
    _unpack_key(tc, "task_scan_info", TASK_SCAN_INFO)
    _unpack_key(tc, "task_misc_info", TASK_MISC_INFO)
    _unpack_key(tc, "task_end_info", TASK_END_INFO)

    dsp = tc["task_dsp_info"]
    _unpack_key(dsp, "current_data_type_mask", DSP_DATA_MASK)
    _unpack_key(dsp, "original_data_type_mask", DSP_DATA_MASK)
    _unpack_key(dsp, "task_dsp_mode", TASK_DSP_MODE_BATCH)
    return hdr


def _unpack_ingest_data_header(record: bytes, number: int) -> Optional[dict]:
    offset = 12 + 76 * number
    idh = _unpack_structure(record[offset : offset + 76], INGEST_DATA_HEADER)
    _unpack_key(idh, "structure_header", STRUCTURE_HEADER)
    _unpack_key(idh, "sweep_start_time", YMDS_TIME)
    if idh["structure_header"]["structure_identifier"] != 24:
        return None
    return idh


def _is_bit_set(number: int, bit: int) -> bool:
    return (number >> bit) & 1 == 1


def _data_types_from_mask(w0, w1, w2, w3):
    dtypes = [i for i in range(32) if _is_bit_set(w0, i)]
    dtypes += [i + 32 for i in range(32) if _is_bit_set(w1, i)]
    dtypes += [i + 64 for i in range(32) if _is_bit_set(w2, i)]
    dtypes += [i + 96 for i in range(32) if _is_bit_set(w3, i)]
    return dtypes


# Ray/record decompression (numba njit — sequential by construction, since
# each ray's start position depends on decoding the previous one, but
# JIT-compiled so the byte-shuffling loop runs at C speed instead of
# Python's).

@njit(cache=True)
def _incr_pos(records, rec_idx, word_idx, incr, nrecords):
    word_idx += incr
    if word_idx >= RECORD_WORDS:
        rec_idx += 1
        word_idx = 6  # skip the 12-byte raw_prod_bhdr at the head of a record
        if rec_idx >= nrecords:
            return rec_idx, word_idx, -1
    return rec_idx, word_idx, 0


@njit(cache=True)
def _decode_ray(records, rec_idx, word_idx, out_row, nrecords):
    rec_idx, word_idx, ok = _incr_pos(records, rec_idx, word_idx, 1, nrecords)
    if ok == -1:
        return rec_idx, word_idx, -1
    compression_code = np.int32(records[rec_idx, word_idx])
    out_pos = 0
    out_len = out_row.shape[0]

    if compression_code == 1:
        out_row[4] = -1   # mark ray missing (nbins field of the 6-word header)
        return rec_idx, word_idx, 0

    while compression_code != 1:
        rec_idx, word_idx, ok = _incr_pos(records, rec_idx, word_idx, 1, nrecords)
        if ok == -1:
            return rec_idx, word_idx, -1

        if compression_code < 0:
            words = compression_code + 32768
            if word_idx + words <= RECORD_WORDS:
                for i in range(words):
                    out_row[out_pos + i] = records[rec_idx, word_idx + i]
                rec_idx, word_idx, ok = _incr_pos(records, rec_idx, word_idx, words, nrecords)
                if ok == -1:
                    return rec_idx, word_idx, -1
                out_pos += words
            else:
                remain = words - (RECORD_WORDS - word_idx)
                first_end = out_pos + words - remain
                for i in range(first_end - out_pos):
                    out_row[out_pos + i] = records[rec_idx, word_idx + i]

                rec_idx += 1
                word_idx = 6
                if rec_idx >= nrecords:
                    return rec_idx, word_idx, -1
                for i in range(out_pos + words - first_end):
                    out_row[first_end + i] = records[rec_idx, word_idx + i]

                rec_idx, word_idx, ok = _incr_pos(records, rec_idx, word_idx, remain, nrecords)
                if ok == -1:
                    return rec_idx, word_idx, -1
                out_pos += words
        else:
            if compression_code + out_pos > out_len:
                return rec_idx, word_idx, -1
            for i in range(compression_code):
                out_row[out_pos + i] = 0
            out_pos += compression_code

        compression_code = np.int32(records[rec_idx, word_idx])

    return rec_idx, word_idx, 0


@njit(cache=True)
def _decompress_sweep(records, rec_idx, word_idx, nrays, nbins):
    """Decode `nrays` rays starting at (rec_idx, word_idx).

    Returns (raw_sweep_data, rec_idx, word_idx, nrays_read). If the file
    is truncated mid-sweep, nrays_read < nrays and the caller should stop.
    """
    nrecords = records.shape[0]
    raw = np.ones((nrays, nbins + 6), dtype=np.int16)
    for ray_i in range(nrays):
        rec_idx, word_idx, status = _decode_ray(records, rec_idx, word_idx, raw[ray_i], nrecords)
        if status == -1:
            return raw, rec_idx, word_idx, ray_i
    return raw, rec_idx, word_idx, nrays


# Data-type conversion (numba njit + prange — independent per ray, this is
# the part that actually benefits from multi-threading on large volumes)

@njit(cache=True, parallel=True)
def _convert_1byte_parallel(ndata, kind, nyquist, wavelength_cm, out, mask):
    nrays, nbins = ndata.shape
    for r in prange(nrays):
        for b in range(nbins):
            n = ndata[r, b]
            if kind == _KIND_DBT:
                out[r, b] = (n - 64.0) / 2.0
                mask[r, b] = n == 0
            elif kind == _KIND_VEL:
                out[r, b] = (n - 128.0) / 127.0 * nyquist
                mask[r, b] = n == 0
            elif kind == _KIND_WIDTH:
                out[r, b] = (n / 256.0) * nyquist
                mask[r, b] = n == 0
            elif kind == _KIND_ZDR:
                out[r, b] = (n - 128.0) / 16.0
                mask[r, b] = n == 0
            elif kind == _KIND_KDP:
                if n == 128:
                    out[r, b] = 0.0
                elif n > 128:
                    out[r, b] = 0.25 * 600.0 ** ((n - 129.0) / 126.0) / wavelength_cm
                else:
                    out[r, b] = -0.25 * 600.0 ** ((127.0 - n) / 126.0) / wavelength_cm
                mask[r, b] = (n == 0) or (n == 255)
            elif kind == _KIND_PHIDP:
                out[r, b] = 180.0 * (n - 1.0) / 254.0
                mask[r, b] = (n == 0) or (n == 255)
            elif kind == _KIND_SQI:
                v = (n - 1.0) / 253.0
                out[r, b] = np.sqrt(v) if v > 0.0 else 0.0
                mask[r, b] = (n == 0) or (n == 255)
            elif kind == _KIND_HCLASS:
                out[r, b] = float(n)
                mask[r, b] = (n == 0) or (n == 255)
            else:
                out[r, b] = float(n)
                mask[r, b] = False


@njit(cache=True, parallel=True)
def _convert_2byte_parallel(ndata, kind, nyquist, out, mask):
    nrays, nbins = ndata.shape
    for r in prange(nrays):
        for b in range(nbins):
            n = ndata[r, b]
            if kind == _KIND_DBT2:
                out[r, b] = (n - 32768.0) / 100.0
                mask[r, b] = n == 0
            elif kind == _KIND_WIDTH2:
                out[r, b] = (n / 100.0) * nyquist
                mask[r, b] = n == 0
            elif kind == _KIND_PHIDP2:
                out[r, b] = 360.0 * (n - 1.0) / 65534.0
                mask[r, b] = n == 0
            elif kind == _KIND_SQI2:
                out[r, b] = (n - 1.0) / 65533.0
                mask[r, b] = n == 0
            elif kind == _KIND_HCLASS2:
                out[r, b] = float(n)
                mask[r, b] = n == 0
            else:
                out[r, b] = float(n)
                mask[r, b] = False


def _lut_1byte(kind, nyquist, wavelength_cm):
    """(value[256] float32, mask[256] bool): _convert_1byte_parallel as a lookup table."""
    n = np.arange(256, dtype=np.float64)
    m = n == 0
    if kind == _KIND_DBT:
        v = (n - 64.0) / 2.0
    elif kind == _KIND_VEL:
        v = (n - 128.0) / 127.0 * nyquist
    elif kind == _KIND_WIDTH:
        v = (n / 256.0) * nyquist
    elif kind == _KIND_ZDR:
        v = (n - 128.0) / 16.0
    elif kind == _KIND_KDP:
        v = np.where(n > 128, 0.25 * 600.0 ** ((n - 129.0) / 126.0) / wavelength_cm,
                     -0.25 * 600.0 ** ((127.0 - n) / 126.0) / wavelength_cm)
        v[128] = 0.0
        m = (n == 0) | (n == 255)
    elif kind == _KIND_PHIDP:
        v = 180.0 * (n - 1.0) / 254.0
        m = (n == 0) | (n == 255)
    elif kind == _KIND_SQI:
        q = (n - 1.0) / 253.0
        v = np.where(q > 0.0, np.sqrt(np.maximum(q, 0.0)), 0.0)
        m = (n == 0) | (n == 255)
    elif kind == _KIND_HCLASS:
        v = n.copy()
        m = (n == 0) | (n == 255)
    else:
        v = n.copy()
        m = np.zeros(256, bool)
    return v.astype(np.float32), m


def _lut_2byte(kind, nyquist):
    """(value[65536] float32, mask[65536] bool): _convert_2byte_parallel as a lookup table."""
    n = np.arange(65536, dtype=np.float64)
    m = n == 0
    if kind == _KIND_DBT2:
        v = (n - 32768.0) / 100.0
    elif kind == _KIND_WIDTH2:
        v = (n / 100.0) * nyquist
    elif kind == _KIND_PHIDP2:
        v = 360.0 * (n - 1.0) / 65534.0
    elif kind == _KIND_SQI2:
        v = (n - 1.0) / 65533.0
    elif kind == _KIND_HCLASS2:
        v = n.copy()
    else:
        v = n.copy()
        m = np.zeros(65536, bool)
    return v.astype(np.float32), m


def _have_c_sigmet():
    try:
        from edit.native import native
        nat = native()
        return nat is not None and hasattr(nat, "has_sigmet") and nat.has_sigmet()
    except Exception:
        return False


def _decompress(records, rec_idx, word_idx, nrays, nbins):
    """libgurt's gurt_sigmet_decompress when built, else the numba/Python walker."""
    try:
        from edit.native import native
        nat = native()
    except Exception:
        nat = None
    if nat is not None and hasattr(nat, "has_sigmet") and nat.has_sigmet():
        return nat.sigmet_decompress(records, rec_idx, word_idx, nrays, nbins)
    return _decompress_sweep(records, rec_idx, word_idx, nrays, nbins)


def _mask_gates_not_collected(mask: np.ndarray, nbins_per_ray: np.ndarray):
    full = mask.shape[1]
    for i, nb in enumerate(nbins_per_ray):
        if 0 <= nb < full:
            mask[i, nb:] = True
        elif nb < 0:
            mask[i, :] = True


# Public entry point

def read_sigmet(path: str, RadarVolume=None, SweepData=None):
    """
    Read a Vaisala IRIS/SIGMET raw ingest file and return a ``RadarVolume``.

    ``RadarVolume``/``SweepData`` default to importing from ``main`` like
    the other GURT readers.
    """
    if RadarVolume is None or SweepData is None:
        from gurt_core import RadarVolume, SweepData  # type: ignore[assignment]

    if not NUMBA_AVAILABLE and not _have_c_sigmet():
        warnings.warn(
            "neither libgurt nor numba is available -- SIGMET decoding will use "
            "a slow Python fallback.",
            RuntimeWarning,
        )

    with open(path, "rb") as fh:
        raw_bytes = fh.read()

    if len(raw_bytes) < 2 * RECORD_SIZE:
        raise ValueError(f"File too small to be a SIGMET raw file: {path}")

    product_hdr = _unpack_product_hdr(raw_bytes[:RECORD_SIZE])
    ingest_header = _unpack_ingest_header(raw_bytes[RECORD_SIZE : 2 * RECORD_SIZE])

    task_config = ingest_header["task_configuration"]
    dsp_info = task_config["task_dsp_info"]
    mask = dsp_info["current_data_type_mask"]
    data_types = _data_types_from_mask(
        mask["mask_word_0"], mask["mask_word_1"], mask["mask_word_2"], mask["mask_word_3"]
    )
    # keep only types we know how to decode; XHDR (extended header) is
    # skipped since it's not radar moment data.
    data_types = [dt for dt in data_types if dt in SIGMET_DATA_TYPES and dt != 0]
    if not data_types:
        raise ValueError(f"No decodable SIGMET data types found in {path}")
    data_type_names = [SIGMET_DATA_TYPES[dt] for dt in data_types]
    ndata_types_total = len(_data_types_from_mask(
        mask["mask_word_0"], mask["mask_word_1"], mask["mask_word_2"], mask["mask_word_3"]
    ))
    if 0 in [SIGMET_DATA_TYPES.get(dt, -1) for dt in
             _data_types_from_mask(mask["mask_word_0"], mask["mask_word_1"],
                                    mask["mask_word_2"], mask["mask_word_3"])]:
        pass  # XHDR presence already accounted for in ndata_types_total

    product_end = product_hdr["product_end"]
    nbins = product_end["number_bins"]
    nsweeps = task_config["task_scan_info"]["number_sweeps"]
    scan_mode = task_config["task_scan_info"]["antenna_scan_mode"]
    wavelength_raw = product_end["wavelength"]  # hundredths of a cm, e.g. 532 == 5.32 cm
    wavelength_cm = wavelength_raw / 100.0      # actual cm, for KDP scaling / frequency
    prf_hz = product_end["prf"]
    multi_prf_flag = dsp_info["multi_prf_flag"]
    multiplier = [1, 2, 3, 4][multi_prf_flag] if 0 <= multi_prf_flag <= 3 else 1
    if prf_hz > 0:
        prt = 1.0 / prf_hz
        # NOTE: this formula wants the *raw* (un-divided-by-100) wavelength
        # value -- the /10000 below already folds in that scale factor.
        # Feeding it wavelength_cm (already /100) silently produces a
        # nyquist velocity 100x too small.
        nyquist = wavelength_raw / (10000.0 * 4.0 * prt) * multiplier
    else:
        nyquist = 0.0

    lat = bin4_to_angle(product_end["latitude"])
    if lat > 180.0:
        lat -= 360.0
    lon = bin4_to_angle(product_end["longitude"])
    if lon > 180.0:
        lon -= 360.0
    alt = float(product_end.get("ground_height", 0) or 0.0)
    radar_name = product_end["site_name"].decode(errors="ignore").strip() or "Unknown"

    gen_time = _unpack_structure(product_hdr["product_configuration"]["generation_time"], YMDS_TIME) \
        if isinstance(product_hdr["product_configuration"]["generation_time"], (bytes, bytearray)) else None
    scan_time = None

    task_range = task_config["task_range_info"]
    range_first_bin = task_range["first_bin_range"]
    range_last_bin = task_range["last_bin_range"]
    step = task_range["step_output_bins"]
    if range_first_bin == 0 and step > 0:
        range_first_bin = step / 2
        range_last_bin += step
    if step > 0:
        ranges_m = (
            np.arange(range_first_bin, range_last_bin + step, step, dtype="float64")[:nbins] / 100.0
        ).astype("float32")
        if len(ranges_m) < nbins:
            # pad if rounding left us short
            pad = np.arange(len(ranges_m), nbins) * (step / 100.0) + ranges_m[-1] if len(ranges_m) else 0
            ranges_m = np.concatenate([ranges_m, np.asarray(pad, dtype="float32")])
    else:
        ranges_m = (np.arange(nbins, dtype="float64") * 1000.0).astype("float32")

    usable_bytes = (len(raw_bytes) // RECORD_SIZE) * RECORD_SIZE
    records = np.frombuffer(raw_bytes[:usable_bytes], dtype="<i2").reshape(-1, RECORD_WORDS)
    nrecords = records.shape[0]

    ndata_types = ndata_types_total  # matches how many ingest_data_headers are packed per lead record

    vol = RadarVolume()
    vol.radar_name = radar_name
    vol.latitude = float(lat)
    vol.longitude = float(lon)
    vol.altitude = float(alt)
    vol.field_names = list(data_type_names)
    vol.instrument_parameters = {}
    if nyquist > 0:
        vol.instrument_parameters["nyquist_velocity"] = {"data": np.array([nyquist], dtype="float32")}
    if prf_hz > 0:
        vol.instrument_parameters["prt"] = {"data": np.array([1.0 / prf_hz], dtype="float64")}
    if wavelength_cm > 0:
        # frequency in Hz from wavelength in cm: f = c / lambda
        freq_hz = 2.99792458e10 / wavelength_cm
        vol.instrument_parameters["frequency"] = {"data": np.array([freq_hz], dtype="float64")}

    rec_idx = 2  # records[0]=product_hdr, records[1]=ingest_header
    scan_type = "rhi" if scan_mode == 2 else "ppi"

    for si in range(nsweeps):
        if rec_idx >= nrecords:
            warnings.warn(f"SIGMET file truncated before sweep {si}: {path}")
            break

        lead_bytes = records[rec_idx].tobytes()
        ing_hdrs = [_unpack_ingest_data_header(lead_bytes, i) for i in range(ndata_types)]
        if any(h is None for h in ing_hdrs):
            warnings.warn(f"Corrupt lead record for sweep {si} in {path}, stopping")
            break

        nrays_per_type = [h["number_rays_file_expected"] for h in ing_hdrs]
        nrays_sweep = sum(nrays_per_type)
        word_idx0 = (12 + 76 * ndata_types) // 2 - 1

        raw, rec_idx_after, word_idx_after, nrays_read = _decompress(
            records, rec_idx, word_idx0, nrays_sweep, nbins
        )
        if nrays_read < nrays_sweep:
            warnings.warn(
                f"SIGMET file truncated mid-sweep {si} ({nrays_read}/{nrays_sweep} rays): {path}"
            )
            if nrays_read == 0:
                break

        rec_idx = rec_idx_after + 1  # next sweep's lead record starts on a fresh record

        # keep only fields we're decoding, interleaved across ndata_types
        sw = SweepData()
        sw.radar_name = radar_name
        sw.scan_type = scan_type
        sw.ranges = ranges_m

        first_field_hdr = None
        for i in range(ndata_types_total):
            # the mask enumerates ALL types (including ones we dropped, e.g.
            # XHDR); ing_hdrs is indexed the same way the file actually
            # stores them, so map by position, not by our filtered list.
            if i >= len(ing_hdrs):
                continue
            hdr = ing_hdrs[i]
            all_names = [SIGMET_DATA_TYPES.get(dt, None) for dt in
                         _data_types_from_mask(mask["mask_word_0"], mask["mask_word_1"],
                                                mask["mask_word_2"], mask["mask_word_3"])]
            name = all_names[i] if i < len(all_names) else None
            if name is None or name not in data_type_names:
                continue
            if first_field_hdr is None:
                first_field_hdr = hdr

            block = raw[i::ndata_types, :]           # (nrays_this_type, nbins+6)
            headers6 = block[:, :6]
            data_words = block[:, 6:]

            az0 = bin2_to_angle(headers6[:, 0].astype("uint16"))
            el0 = bin2_to_angle(headers6[:, 1].astype("uint16"))
            nbins_ray = headers6[:, 4].astype("int32")

            if sw.azimuth is None:
                sw.azimuth = az0.astype("float32")
                sw.elevation = el0.astype("float32")

            kind1 = _ONE_BYTE_KIND.get(name)
            kind2 = _TWO_BYTE_KIND.get(name)
            field_nyquist = nyquist if name in _NEEDS_NYQUIST else 1.0
            field_wavelength = wavelength_cm if (name in _NEEDS_WAVELENGTH and wavelength_cm > 0) else 1.0

            if kind2 is not None:
                lut_v, lut_m = _lut_2byte(kind2, field_nyquist)
                idx = data_words.view("uint16")
            elif kind1 is not None:
                lut_v, lut_m = _lut_1byte(kind1, field_nyquist, field_wavelength)
                nrays_f, nbin_full = data_words.shape
                idx = data_words.view("uint8").reshape(nrays_f, -1)[:, :nbin_full]
            else:
                warnings.warn(f"Unhandled SIGMET data type {name!r}, skipping field")
                continue
            out = lut_v[idx]
            mflag = lut_m[idx]

            _mask_gates_not_collected(mflag, nbins_ray)
            out[mflag] = np.nan  # gurt_gui.py reads sw.fields via np.asarray(),
                                  # which drops the mask -- masked gates must
                                  # already be NaN in the underlying data or
                                  # they render as a stray background color.
            sw.fields[name] = np.ma.masked_invalid(out)

        if first_field_hdr is not None:
            sw.fixed_angle = float(bin2_to_angle(first_field_hdr["fixed_angle"] & 0xFFFF))
            sw.scan_time = _decode_ymds(first_field_hdr["sweep_start_time"]) or vol.scan_time

        if sw.azimuth is None:
            warnings.warn(f"Sweep {si} produced no decodable fields, skipping")
            continue

        if vol.scan_time is None and sw.scan_time is not None:
            vol.scan_time = sw.scan_time

        vol.sweeps.append(sw)

    if not vol.sweeps:
        raise ValueError(f"No sweeps could be decoded from SIGMET file: {path}")

    if vol.scan_time is None:
        vol.scan_time = datetime(2000, 1, 1)

    return vol