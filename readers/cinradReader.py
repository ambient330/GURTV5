# readers/cinradReader.py
#
# CINRAD (WSR-98D) format reader: Standard Data, phased-array Standard
# Data, and legacy "old CINRAD" (SAB/CAB/SC/CD/CC/CC2) files.
#
# Origin / consolidation note
# This file merges everything needed to read all three CINRAD sub-formats
# into a single, dependency-free module:
#
#   - the struct layouts that in the full PyCINRAD package live spread
#     across cinrad/io/_radar_struct/{standard_data,CC,CD,CC2,PA}.py,
#     cinrad/io/_dtype.py, cinrad/io/base.py, and cinrad/io/_typing.py
#   - the parsing/decoding logic: Standard Data decoding originated as a
#     standalone notebook script (credited to pysoer in the original
#     header); phased-array and legacy decoding are ported from
#     PyCINRAD's `cinrad.io.level2.PhasedArrayData` / `CinradReader`
#   - is_x()/read_x() wrapper functions for each sub-format so this
#     module plugs into GURT's readers/ package the same way
#     ukmo_reader.py, odim_h5_reader.py, etc. do
#
# Scope / what this does NOT cover
# StandardPUP, MocMosaic, and SWAN (PyCINRAD's level3.py products) are
# still not implemented here; they're display/product files rather than
# raw volume data and don't map onto RadarVolume/SweepData.
#
# Geolocation (lon/lat/height per gate) is also intentionally not ported
# from PyCINRAD's `cinrad.projection` -- GURT already derives that from
# each sweep's site lat/lon/height + ranges/azimuth/elevation for every
# other reader in this package, so redoing it here would just duplicate
# that path with a second, inconsistent implementation.
#
# One real gap inherited from the source formats themselves: SA/SB/CA/CB
# and CC files don't carry site lat/lon/height/name in the file at all
# (PyCINRAD fills these in from an external radar-station table keyed by
# site code, which wasn't provided alongside these files). `read_cinrad_legacy`
# accepts an optional `site_lookup` dict/callable (site code -> (lat, lon,
# height_m, name)) for this; without one, those fields default to 0.0/""
# and a warning is raised. CD/SC, CC2, and phased-array files all carry
# their own site info and don't need this.

import os
import re
import struct
import warnings
from datetime import datetime, timedelta, timezone

import numpy as np

__all__ = [
    "cinradReader",
    "is_cinrad",
    "read_cinrad",
    "data_type",
    "cinradLegacyReader",
    "is_cinrad_legacy",
    "read_cinrad_legacy",
    "cinradPhasedArrayReader",
    "is_cinrad_phased_array",
    "read_cinrad_phased_array",
    "is_cinrad_any",
    "read_cinrad_any",
]


# (moment_header.data_type in the Standard Data spec)
data_type = {
    1: "dBT",
    2: "REF",  # 'dBZ'
    3: "VEL",  # 'V'
    4: "W",
    5: "SQI",
    6: "CPA",
    7: "ZDR",
    8: "LDR",
    9: "RHO",
    10: "PHI",
    11: "KDP",
    12: "CP",
    14: "HCL",
    15: "CF",
    16: "SNRH",
    17: "SNRV",
    19: "POTS",
    21: "COP",
    26: "VELSZ",
    27: "DR",
    32: "Zc",
    33: "Vc",
    34: "Wc",
    35: "ZDRc",
}

# Rename to match GURT's own field-naming convention (see
# gurt_gui.FIELD_DEFAULTS) where it differs from the raw CINRAD name.
# Everything not listed here is passed through unchanged.
_GURT_FIELD_NAME_MAP = {
    "W": "SW",
}


# ── Struct layouts (Standard Data: generic/site/task/cut/radial/moment) ─────
GENERIC_HEADER = [
    ("magic_number", "i4"),
    ("major_version", "i2"),
    ("minor_version", "i2"),
    ("generic_type", "i4"),
    ("product_type", "i4"),
    ("res1", "16c"),
]

SITE_CONFIG = [
    ("site_code", "S8"),
    ("site_name", "S32"),
    ("Latitude", "f4"),
    ("Longitude", "f4"),
    ("antenna_height", "i4"),
    ("ground_height", "i4"),
    ("frequency", "f4"),
    ("beam_width_hori", "f4"),
    ("beam_width_vert", "f4"),
    ("RDA_version", "i4"),
    ("radar_type", "i2"),
    ("antenna_gain", "i2"),
    ("trans_loss", "i2"),
    ("recv_loss", "i2"),
    ("other_loss", "i2"),
    ("res2", "46c"),
]

TASK_CONFIG = [
    ("task_name", "S32"),
    ("task_dsc", "S128"),
    ("polar_type", "i4"),
    ("scan_type", "i4"),
    ("pulse_width", "i4"),
    ("scan_start_time", "i4"),
    ("cut_number", "i4"),
    ("hori_noise", "f4"),
    ("vert_noise", "f4"),
    ("hori_cali", "f4"),
    ("vert_cali", "f4"),
    ("hori_tmp", "f4"),
    ("vert_tmp", "f4"),
    ("ZDR_cali", "f4"),
    ("PHIDP_cali", "f4"),
    ("LDR_cali", "f4"),
    ("res3", "40c"),
]

CUT_CONFIG = [
    ("process_mode", "i4"),
    ("wave_form", "i4"),
    ("PRF1", "f4"),
    ("PRF2", "f4"),
    ("dealias_mode", "i4"),
    ("azimuth", "f4"),
    ("elev", "f4"),
    ("start_angle", "f4"),
    ("end_angle", "f4"),
    ("angular_reso", "f4"),
    ("scan_spd", "f4"),
    ("log_reso", "i4"),
    ("dop_reso", "i4"),
    ("max_range1", "i4"),
    ("max_range2", "i4"),
    ("start_range", "i4"),
    ("sample1", "i4"),
    ("sample2", "i4"),
    ("phase_mode", "i4"),
    ("atmos_loss", "f4"),
    ("nyquist_spd", "f4"),
    ("moments_mask", "i8"),
    ("moments_size_mask", "i8"),
    ("misc_filter_mask", "i4"),
    ("SQI_thres", "f4"),
    ("SIG_thres", "f4"),
    ("CSR_thres", "f4"),
    ("LOG_thres", "f4"),
    ("CPA_thres", "f4"),
    ("PMI_thres", "f4"),
    ("DPLOG_thres", "f4"),
    ("res_thres", "4V"),
    ("dBT_mask", "i4"),
    ("dBZ_mask", "i4"),
    ("vel_mask", "i4"),
    ("sw_mask", "i4"),
    ("DP_mask", "i4"),
    ("res_mask", "12V"),
    ("scan_sync", "i4"),
    ("direction", "i4"),
    ("ground_clutter_classifier_type", "i2"),
    ("ground_clutter_filter_type", "i2"),
    ("ground_clutter_filter_notch_width", "i2"),
    ("ground_clutter_filter_window", "i2"),
    ("res4", "72V"),
]

RADIAL_HEADER = [
    ("radial_state", "i4"),
    ("spot_blank", "i4"),
    ("seq_number", "i4"),
    ("radial_number", "i4"),
    ("elevation_number", "i4"),
    ("azimuth", "f4"),
    ("elevation", "f4"),
    ("seconds", "i4"),
    ("microseconds", "i4"),
    ("data_length", "i4"),
    ("moment_number", "i4"),
    ("res5", "i2"),
    ("hori_est_noise", "i2"),
    ("vert_est_noise", "i2"),
    ("zip_type", "c"),
    ("res6", "13c"),
]

MOMENT_HEADER = [
    ("data_type", "i4"),
    ("scale", "i4"),
    ("offset", "i4"),
    ("bin_length", "i2"),
    ("flags", "i2"),
    ("block_length", "i4"),
    ("res", "12c"),
]

_DTYPE_CACHE = {}


def _np_dtype(structure):
    """numpy dtype of a struct layout list, built once per layout."""
    key = id(structure)
    dt = _DTYPE_CACHE.get(key)
    if dt is None:
        dt = _DTYPE_CACHE[key] = np.dtype(structure)
    return dt


# 4-byte magic number at the very start of every CINRAD Standard Data file.
STANDARD_DATA_MAGIC = b"RSTM"


def _prepare_file(inpath):
    """Open ``inpath``, transparently unwrapping one level of gzip/bz2.

    Accepts an already-open file-like object too (returned unchanged).
    """
    import bz2
    import gzip

    if hasattr(inpath, "read"):
        return inpath
    f = open(inpath, "rb")
    magic = f.read(3)
    f.close()
    if magic.startswith(b"\x1f\x8b"):
        return gzip.GzipFile(inpath, "rb")
    if magic.startswith(b"BZh"):
        return bz2.BZ2File(inpath, "rb")
    return open(inpath, "rb")


class cinradReader(object):
    """
    Class for accessing all info and data in a CINRAD (WSR-98D) "Standard
    Data" binary file (magic number ``RSTM``).

    Parameters
    ----------
    inpath : str
        Path of the CINRAD file to read (plain, .gz, or .bz2).

    Attributes
    ----------
    info : dict
        Common blocks (generic header, site, task and cuts) in the file.
    rec : dict
        Radial blocks, including header and data (moment_header,
        moment_data), in the file.
    data, gate, azimuth, elevation : list
        Per-sweep decoded arrays, keyed by field name (see ``data_type``).

    References
    ----------
    .. [1] https://www.cma.gov.cn/zfxxgk/gknr/flfgbz/bz/202307/t20230712_5642881.html
    """

    dtype_corr = data_type

    def def_vcp(self, nswps: int):
        """Determine volume coverage pattern by number of scans."""
        if nswps == 7:
            vcp = 31
        elif nswps == 11:
            vcp = 21
        elif nswps == 16:
            vcp = 11
        else:
            vcp = nswps  # fall back to raw cut count
        return vcp

    def __init__(self, inpath):
        with _prepare_file(inpath) as self.f:
            self._parse()

    def decode(self, arg, encoding="ascii") -> str:
        """Decode a fixed-width byte field, stripping NUL padding."""
        return arg.decode(encoding, "ignore").replace("\x00", "").strip()

    def _parse(self):
        # Fast path: read the whole (decompressed) file once and walk it with
        # struct.unpack_from. The old per-radial np.frombuffer(dtype-list) calls
        # rebuilt a numpy dtype from a field list for every radial and moment,
        # which was ~2/3 of the load time.
        buf = self.f.read()
        pos = 0

        def take(structure):
            nonlocal pos
            dt = _np_dtype(structure)
            out = np.frombuffer(buf, dtype=dt, count=1, offset=pos)
            pos += dt.itemsize
            return out

        header = take(GENERIC_HEADER)
        site = take(SITE_CONFIG)
        task = take(TASK_CONFIG)
        cut = [take(CUT_CONFIG) for _ in range(int(task["cut_number"][0]))]
        info = {"header": header, "site": site, "task": task, "cut": cut}

        rh_dt = _np_dtype(RADIAL_HEADER)
        rh_size = rh_dt.itemsize                      # 64
        hdr_offsets = []
        moments = []                                  # (ray, type, scale, offset, binlen, data_pos, nbytes)
        n = len(buf)
        unpack = struct.unpack_from
        ray = 0
        while pos + rh_size <= n:
            nmom = unpack("<i", buf, pos + 40)[0]
            hdr_offsets.append(pos)
            pos += rh_size
            ok = True
            for _ in range(max(nmom, 0)):
                if pos + 32 > n:
                    ok = False
                    break
                dtype_code, scale, offset, bin_len, _flags, blo_len = unpack("<iiihhi", buf, pos)
                pos += 32
                if blo_len == 0:                      # some ill-formed files
                    continue
                if pos + blo_len > n:
                    ok = False
                    break
                moments.append((ray, dtype_code, scale, offset, bin_len, pos, blo_len))
                pos += blo_len
            if not ok:
                hdr_offsets.pop()
                break
            ray += 1

        if hdr_offsets:
            hdrs = np.empty(len(hdr_offsets), dtype=rh_dt)
            for k, o in enumerate(hdr_offsets):
                hdrs[k] = np.frombuffer(buf, dtype=rh_dt, count=1, offset=o)[0]
        else:
            hdrs = np.empty(0, dtype=rh_dt)
        self._buf = buf
        self._moments = moments
        self._hdrs = hdrs
        # rec["header"][i]["seconds"][0] keeps working for existing callers
        self.info = info
        self.rec = {"header": hdrs.reshape(-1, 1), "data": [None] * len(hdrs)}

        # spherical
        self.data, self.gate, self.azimuth, self.elevation = self.get_data()

    def get_data(self):
        """
        Returns
        -------
        data, gate, azimuth, elevation
            Each is a list indexed by sweep number. ``data[nswp]`` and
            ``gate[nswp]`` are further keyed by field name (see
            ``data_type``). Also sets ``self.rf`` (range-folded masks, raw
            code 1) and ``self.ray_time`` (unix seconds per ray).
        """
        hdrs = self._hdrs
        nswps = int(self.info["task"]["cut_number"][0])
        self.nswps = nswps
        self.vcp = self.def_vcp(self.nswps)

        el_num = hdrs["elevation_number"].astype(np.int64) - 1
        data = [{} for _ in range(nswps)]
        gate = [{} for _ in range(nswps)]
        rf = [{} for _ in range(nswps)]
        azimuth, elevation, ray_time = [], [], []
        row_of = np.full(len(hdrs), -1, dtype=np.int64)
        for nswp in range(nswps):
            rays = np.nonzero(el_num == nswp)[0]
            row_of[rays] = np.arange(rays.size)
            azimuth.append(hdrs["azimuth"][rays].astype(np.float32).tolist())
            elevation.append(hdrs["elevation"][rays].astype(np.float32).tolist())
            ray_time.append((hdrs["seconds"][rays].astype(np.float64)
                             + hdrs["microseconds"][rays] / 1e6).tolist())

        # group moments by (sweep, field)
        groups = {}
        for (ray, code, scale, offset, bin_len, dpos, nbytes) in self._moments:
            swp = int(el_num[ray])
            if not (0 <= swp < nswps):
                continue
            field = data_type.get(code)
            if field is None:
                continue
            groups.setdefault((swp, field), []).append((ray, scale, offset, bin_len, dpos, nbytes))

        buf = self._buf
        for (nswp, field), items in groups.items():
            nrows = int(np.count_nonzero(el_num == nswp))
            maxg = max(nb // max(bl, 1) for (_, _, _, bl, _, nb) in items)
            raw = np.zeros((nrows, maxg), dtype=np.uint16)   # 0 = no data (masked below)
            sc = np.ones(nrows, dtype=np.float64)
            of = np.zeros(nrows, dtype=np.float64)
            for (ray, scale, offset, bin_len, dpos, nbytes) in items:
                r = row_of[ray]
                v = np.frombuffer(buf, dtype="u%d" % bin_len, count=nbytes // bin_len, offset=dpos)
                raw[r, :v.size] = v
                sc[r] = scale or 1
                of[r] = offset
            rf[nswp][field] = raw == 1
            mask = raw < 5                                   # codes 0-4 have special meanings
            vals = ((raw - of[:, None]) / sc[:, None]).astype(np.float64)
            data[nswp][field] = np.ma.array(vals, mask=mask)
            c = self.info["cut"][nswp]
            gate[nswp][field] = (np.arange(maxg) * int(c["log_reso"][0])
                                 + int(c["start_range"][0]))

        self.ray_time = ray_time
        self.rf = rf
        return data, gate, azimuth, elevation

    def get_cut(self, field="REF", nswp=0):
        """Return (range, azimuth, elevation, field data) for one sweep."""
        ran = self.gate[nswp][field]
        azi = self.azimuth[nswp]
        ele = self.elevation[nswp]
        field_data = self.data[nswp][field]
        return ran, azi, ele, field_data

    def _unpack_from_buf(self, a, structure):
        """Unpack a structure from a buffer."""
        ndtype = np.dtype(structure)
        bsize = self._structure_size(structure)
        return np.frombuffer(self.f.read(bsize), dtype=ndtype)

    def _structure_size(self, structure):
        """Find the size of a structure in bytes."""
        total = 0
        for _, dtype in structure:
            match = re.search(r"\d+", dtype)
            if match:
                total += int(match.group())
        return total


# Public entry points (matching the is_x()/read_x() pattern used by the
# other modules in readers/)

def is_cinrad(path: str) -> bool:
    """
    Signature check for CINRAD "Standard Data" files.

    Only the ``RSTM``-magic Standard Data layout is checked/supported
    here (see the module docstring for the sub-formats this module
    doesn't implement).
    """
    try:
        with _prepare_file(path) as f:
            magic = f.read(4)
            return magic == STANDARD_DATA_MAGIC
    except OSError:
        return False
    except Exception:
        return False


def read_cinrad(path: str, RadarVolume=None, SweepData=None):
    """
    Read a CINRAD Standard Data file and return a ``RadarVolume``.

    ``RadarVolume`` and ``SweepData`` are imported from ``main`` by
    default; pass them explicitly to use this module standalone.
    """
    if RadarVolume is None or SweepData is None:
        from gurt_core import RadarVolume, SweepData  # type: ignore[assignment]

    reader = cinradReader(path)
    site = reader.info["site"]
    task = reader.info["task"]
    cuts = reader.info["cut"]

    vol = RadarVolume()
    site_name = reader.decode(bytes(site["site_name"][0]))
    site_code = reader.decode(bytes(site["site_code"][0]))
    vol.radar_name = site_name or site_code or "Unknown"
    vol.latitude = float(site["Latitude"][0])
    vol.longitude = float(site["Longitude"][0])
    vol.altitude = float(site["antenna_height"][0])

    if len(reader.rec["header"]):
        first_seconds = int(reader.rec["header"][0]["seconds"][0])
        try:
            vol.scan_time = datetime.fromtimestamp(first_seconds, tz=timezone.utc)
        except (OverflowError, OSError, ValueError):
            vol.scan_time = None
    else:
        vol.scan_time = None

    vol.instrument_parameters = {}
    freq_mhz = float(site["frequency"][0])
    if freq_mhz:
        vol.instrument_parameters["frequency"] = {
            "data": np.array([freq_mhz * 1.0e6], dtype="float64")
        }

    field_names_all = []
    for nswp in range(reader.nswps):
        cut = cuts[nswp]
        sw = SweepData()
        sw.radar_name = vol.radar_name
        sw.fixed_angle = float(cut["elev"][0])
        sw.scan_type = "ppi"

        # Per-ray unix timestamps for this sweep (seconds, as float).
        # NB: previously this was `sw.scan_time = vol.scan_time`, which
        # copied the *volume's* first-ray time onto every sweep, and there
        # was no per-ray time at all -- every ray in every sweep ended up
        # sharing one timestamp downstream. Give each sweep its own first
        # ray as scan_time, and expose the full per-ray array separately.
        sw_ray_times = reader.ray_time[nswp] if getattr(reader, "ray_time", None) else []
        sw.ray_time = np.asarray(sw_ray_times, dtype="float64")  # unix seconds, one per ray
        if len(sw_ray_times):
            try:
                sw.scan_time = datetime.fromtimestamp(sw_ray_times[0], tz=timezone.utc)
            except (OverflowError, OSError, ValueError):
                sw.scan_time = vol.scan_time
        else:
            sw.scan_time = vol.scan_time

        sw.azimuth = np.asarray(reader.azimuth[nswp], dtype="float32")
        sw.elevation = np.asarray(reader.elevation[nswp], dtype="float32")

        sw.instrument_parameters = {}
        nyquist = float(cut["nyquist_spd"][0])
        if nyquist:
            sw.instrument_parameters["nyquist_velocity"] = {
                "data": np.array([nyquist], dtype="float32")
            }
        prf1 = float(cut["PRF1"][0])
        if prf1:
            sw.instrument_parameters["prt"] = {
                "data": np.array([1.0 / prf1], dtype="float64")
            }

        # Use whichever field has the most gates as the sweep's range axis
        # (fields can differ in gate spacing/count, e.g. REF vs VEL).
        ranges = None
        for garr in reader.gate[nswp].values():
            if ranges is None or len(garr) > len(ranges):
                ranges = garr
        sw.ranges = (
            np.asarray(ranges, dtype="float32")
            if ranges is not None
            else np.array([], dtype="float32")
        )

        for field, farr in reader.data[nswp].items():
            dst_name = _GURT_FIELD_NAME_MAP.get(field, field)
            arr = np.ma.filled(farr, np.nan).astype("float32")
            sw.fields[dst_name] = np.ma.masked_invalid(arr)
            if dst_name not in field_names_all:
                field_names_all.append(dst_name)
            rf_arr = reader.rf[nswp].get(field) if getattr(reader, "rf", None) else None
            if rf_arr is not None and rf_arr.any():
                sw.range_folded[dst_name] = rf_arr

        vol.sweeps.append(sw)

    vol.field_names = field_names_all
    return vol

# Legacy "old CINRAD" formats: SA/SB/CA/CB (SAB/CAB), CC, CC2, SC/CD.
#
# Ported from PyCINRAD's cinrad/io/level2.py::CinradReader and its struct
# layouts (cinrad/io/_dtype.py, cinrad/io/_radar_struct/{CC,CD,CC2}.py).

_SAB_HEADER = [("spare", "u2", 7), ("a", "u2"), ("res", "u2", 6)]

_SAB_INFO = [
    ("time", "u4"),
    ("day", "u2"),
    ("unambiguous_distance", "u2"),
    ("azimuth", "u2"),
    ("radial_num", "u2"),
    ("radial_state", "u2"),
    ("elevation", "u2"),
    ("el_num", "u2"),
    ("first_gate_r", "u2"),
    ("first_gate_v", "u2"),
    ("gate_length_r", "u2"),
    ("gate_length_v", "u2"),
    ("gate_num_r", "u2"),
    ("gate_num_v", "u2"),
    ("sector_num", "u2"),
    ("system_coff", "u4"),
    ("r_pointer", "u2"),
    ("v_pointer", "u2"),
    ("w_pointer", "u2"),
    ("v_reso", "u2"),
    ("vcp_mode", "u2"),
    ("res2", "u2", 4),
    ("r_pointer_2", "u2"),
    ("v_pointer_2", "u2"),
    ("w_pointer_2", "u2"),
    ("nyquist_vel", "u2"),
]

_SAB_RES = [("res3", "u2", 19)]
_SAB_RES_SPECIAL = [("res3", "u2", 21)]

_SAB_DATA = [("r", "u1", 460), ("v", "u1", 920), ("w", "u1", 920), ("res4", "u2", 2)]
_CAB_DATA = [("r", "u1", 800), ("v", "u1", 1600), ("w", "u1", 1600), ("res4", "u2", 2)]
_SPECIAL_DATA = [("r", "u1", 1000), ("v", "u1", 1000), ("w", "u1", 1000)]

SAB_DTYPE = np.dtype(_SAB_HEADER + _SAB_INFO + _SAB_RES + _SAB_DATA)
CAB_DTYPE = np.dtype(_SAB_HEADER + _SAB_INFO + _SAB_RES + _CAB_DATA)
S_SPECIAL_DTYPE = np.dtype(_SAB_HEADER + _SAB_INFO + _SAB_RES_SPECIAL + _SPECIAL_DATA)


CC_HEADER = [
    ("cFileType", "S16"),
    ("cCountry", "S30"),
    ("cProvince", "S20"),
    ("cStation", "S40"),
    ("cStationNumber", "S10"),
    ("cRadarType", "S20"),
    ("cLongitude", "S16"),
    ("cLatitude", "S16"),
    ("lLongitudeValue", "i4"),
    ("lLatitudeValue", "i4"),
    ("lHeight", "i4"),
    ("sMaxAngle", "i2"),
    ("sOptAngle", "i2"),
    ("ucSYear1", "B"),
    ("ucSYear2", "B"),
    ("ucSMonth", "B"),
    ("ucSDay", "B"),
    ("ucSHour", "B"),
    ("ucSMinute", "B"),
    ("ucSSecond", "B"),
    ("ucTimeFrom", "B"),
    ("ucEYear1", "B"),
    ("ucEYear2", "B"),
    ("ucEMonth", "B"),
    ("ucEDay", "B"),
    ("ucEHour", "B"),
    ("ucEMinute", "B"),
    ("ucESecond", "B"),
    ("ucScanMode", "B"),
    ("ulSmilliSecond", "u4"),
    ("usRHIA", "u2"),
    ("sRHIL", "i2"),
    ("sRHIH", "i2"),
    ("usEchoType", "u2"),
    ("usProdCode", "u2"),
    ("ucCalibration", "B"),
    ("remain1", "3B"),
    ("remain2", "660B"),
    ("test", "2B"),
    ("lAntennaG", "i4"),
    ("lPower", "i4"),
    ("lWavelength", "i4"),
    ("usBeamH", "u2"),
    ("usBeamL", "u2"),
    ("usPolarization", "u2"),
    ("usLogA", "u2"),
    ("usLineA", "u2"),
    ("usAGCP", "u2"),
    ("usFreqMode", "u2"),
    ("usFreqRepeat", "u2"),
    ("usPPPPulse", "u2"),
    ("usFFTPoint", "u2"),
    ("usProcessType", "u2"),
    ("ucClutterT", "B"),
    ("cSidelobe", "c"),
    ("ucVelocityT", "B"),
    ("ucFilderP", "B"),
    ("ucNoiseT", "B"),
    ("ucSQIT", "B"),
    ("ucIntensityC", "B"),
    ("ucIntensityR", "B"),
    ("ucCalNoise", "B"),
    ("ucCalPower", "B"),
    ("ucCalPulseWidth", "B"),
    ("ucCalWorkFreq", "B"),
    ("ucCalLog", "B"),
    ("remain3", "92B"),
    ("test2", "B"),
    ("liDataOffset", "u4"),
]
CC_HEADER_DTYPE = np.dtype(CC_HEADER)

CC_SCAN_PARAM = [
    ("usMaxV", "u2"),
    ("usMaxL", "u2"),
    ("usBindWidth", "u2"),
    ("usBinNumber", "u2"),
    ("usRecordNumber", "u2"),
    ("usArotate", "u2"),
    ("usPrf1", "u2"),
    ("usPrf2", "u2"),
    ("usSpulseW", "u2"),
    ("usAngle", "i2"),
    ("cSweepStatus", "B"),
    ("cAmbiguousp", "B"),
]
CC_PARAM_DTYPE = np.dtype(CC_SCAN_PARAM)

CC_DATA = [("Z", "500i2"), ("V", "500i2"), ("W", "500i2")]
CC_DATA_DTYPE = np.dtype(CC_DATA)


CD_RADARSITE = [
    ("country", "S30"),
    ("province", "S20"),
    ("station", "S40"),
    ("stationnumber", "S10"),
    ("radartype", "S20"),
    ("Longitude", "S16"),
    ("Latitude", "S16"),
    ("Longitudevalue", "i4"),
    ("Latitudevalue", "i4"),
    ("height", "i4"),
    ("Maxangle", "i2"),
    ("Opangle", "i2"),
    ("MangFreq", "i2"),
]
CD_SITE_DTYPE = np.dtype(CD_RADARSITE)

CD_PERFORMANCE = [
    ("AntennaG", "i4"),
    ("BeamH", "u2"),
    ("BeamL", "u2"),
    ("polarizations", "B"),
    ("sidelobe", "c"),
    ("Power", "i4"),
    ("wavelength", "i4"),
    ("logA", "u2"),
    ("LineA", "u2"),
    ("AGCP", "u2"),
    ("clutterT", "B"),
    ("VelocityP", "B"),
    ("filderP", "B"),
    ("noiseT", "B"),
    ("SQIT", "B"),
    ("intensityC", "B"),
    ("intensityR", "B"),
]
CD_PERF_DTYPE = np.dtype(CD_PERFORMANCE)

CD_LAYER_PARAM = [
    ("ambiguousp", "B"),
    ("Arotate", "u2"),
    ("Prf1", "u2"),
    ("Prf2", "u2"),
    ("spulseW", "u2"),
    ("MaxV", "u2"),
    ("MaxL", "u2"),
    ("binWidth", "u2"),
    ("binnumber", "u2"),
    ("recordnumber", "u2"),
    ("Swangles", "i2"),
]
CD_LAYER_DTYPE = np.dtype(CD_LAYER_PARAM)

CD_OBSERVATION_PARAM = [
    ("stype", "B"),
    ("syear", "u2"),
    ("smonth", "B"),
    ("sday", "B"),
    ("shour", "B"),
    ("sminute", "B"),
    ("ssecond", "B"),
    ("Timep", "B"),
    ("smillisecond", "u4"),
    ("calibration", "B"),
    ("intensityI", "B"),
    ("VelocityP_1", "B"),
    ("layerparam", CD_LAYER_DTYPE, 30),
    ("RHIA", "u2"),
    ("RHIL", "i2"),
    ("RHIH", "i2"),
    ("Eyear", "u2"),
    ("Emonth", "B"),
    ("Eday", "B"),
    ("Ehour", "B"),
    ("Eminute", "B"),
    ("Esecond", "B"),
    ("Etenth", "B"),
]
CD_OBS_DTYPE = np.dtype(CD_OBSERVATION_PARAM)

CD_DTYPE = np.dtype(
    [
        ("site_info", CD_SITE_DTYPE),
        ("performance", CD_PERF_DTYPE),
        ("obs", CD_OBS_DTYPE),
        ("res", "163c"),
    ]
)

_CD_RECORD = np.dtype([("m_dbz", "B"), ("m_vel", "B"), ("m_undbz", "B"), ("m_sw", "B")])

CD_DATA_DTYPE = np.dtype(
    [
        ("s_az", "u2"),
        ("s_el", "u2"),
        ("e_az", "u2"),
        ("e_el", "u2"),
        ("rec", _CD_RECORD, 998),
    ]
)


CC2_HEADER = [
    ("sFileID", "S4"),
    ("fVersionNo", "f4"),
    ("lFileHeaderLength", "i4"),
    ("sCountry", "S30"),
    ("sProvince", "S20"),
    ("sStation", "S40"),
    ("sStationNumber", "S10"),
    ("sRadarType", "S20"),
    ("sLongitude", "S16"),
    ("sLatitude", "S16"),
    ("lLongitudeValue", "i4"),
    ("lLatitudeValue", "i4"),
    ("lHeight", "i4"),
    ("shMaxAngle", "i2"),
    ("shOptiAngle", "i2"),
    ("lAntennaG", "i4"),
    ("usBeamH", "u2"),
    ("usBeamL", "u2"),
    ("ucPolarization", "B"),
    ("usSidelobe", "u2"),
    ("lPower", "i4"),
    ("lWavelength", "i4"),
    ("usLogA", "u2"),
    ("usLineA", "u2"),
    ("usAGCP", "u2"),
    ("usLogMinPower", "u2"),
    ("usLineMinPower", "u2"),
    ("ucClutterT", "B"),
    ("ucVelocityP", "B"),
    ("ucFilterP", "B"),
    ("ucNoiseT", "B"),
    ("ucSQIT", "B"),
    ("ucIntensityC", "B"),
    ("ucIntensityR", "B"),
]
CC2_HEADER_DTYPE = np.dtype(CC2_HEADER)

CC2_BIN_PARAM = [("sCode", "i2"), ("Begin", "i2"), ("End", "i2"), ("BinLength", "i2")]
CC2_BIN_PARAM_DTYPE = np.dtype(CC2_BIN_PARAM)

CC2_LAYER_PARAM = [
    ("ucDataType", "B"),
    ("ucAmbiguousP", "B"),
    ("usSpeed", "u2"),
    ("usPRF1", "u2"),
    ("usPRF2", "u2"),
    ("usPulseWidth", "u2"),
    ("usMaxV", "u2"),
    ("usMaxL", "u2"),
    ("usZBinWidth", "u2"),
    ("usVBinWidth", "u2"),
    ("usWBinWidth", "u2"),
    ("usZBinNumber", "u2"),
    ("usVBinNumber", "u2"),
    ("usWBinNumber", "u2"),
    ("usRecordNumber", "u2"),
    ("sSwpAngle", "i2"),
    ("cDataForm", "c"),
    ("ulDataBegin", "u4"),
]
CC2_LAYER_DTYPE = np.dtype(CC2_LAYER_PARAM)

CC2_OBSERVATION_PARAM = [
    ("ucType", "B"),
    ("usSYear", "u2"),
    ("ucSMonth", "B"),
    ("ucSDay", "B"),
    ("ucSHour", "B"),
    ("ucSMinute", "B"),
    ("ucSSecond", "B"),
    ("ucTimeP", "B"),
    ("ulSMillisecond", "u4"),
    ("ucCalibration", "B"),
    ("ucIntensityI", "B"),
    ("ucVelocityP", "B"),
    ("usZStartBin", "u2"),
    ("usVStartBin", "u2"),
    ("usWStartBin", "u2"),
    ("LayerInfo", CC2_LAYER_DTYPE, 32),
    ("usRHIA", "u2"),
    ("sRHIL", "i2"),
    ("sRHIH", "i2"),
    ("usEYear", "u2"),
    ("ucEMonth", "B"),
    ("ucEDay", "B"),
    ("ucEHour", "B"),
    ("ucEMinute", "B"),
    ("ucESecond", "B"),
    ("ucETenth", "B"),
    ("usZBinByte", "u2"),
    ("BinRange1", CC2_BIN_PARAM_DTYPE, 5),
    ("usVBinByte", "u2"),
    ("BinRange2", CC2_BIN_PARAM_DTYPE, 5),
    ("usWBinByte", "u2"),
    ("BinRange3", CC2_BIN_PARAM_DTYPE, 5),
]
CC2_OBS_DTYPE = np.dtype(CC2_OBSERVATION_PARAM)

CC2_OTHER_INFO = [("sStationID", "S2"), ("sScanName", "S10"), ("sSpare", "S550")]
CC2_OTHER_DTYPE = np.dtype(CC2_OTHER_INFO)

CC2_DATA_BLOCK = [
    ("sElevation", "i2"),
    ("usAzimuth", "u2"),
    ("ucHour", "B"),
    ("ucMinute", "B"),
    ("ucSecond", "B"),
    ("ulMillisecond", "u4"),
    ("ucCorZ", "4096B"),
    ("ucUnZ", "4096B"),
    ("cV", "4096c"),
    ("ucW", "4096B"),
    ("siZDR", "4096i2"),
    ("siPHDP", "4096i2"),
    ("siROHV", "4096i2"),
    ("uKDP", "4096i2"),
]
CC2_DATA_DTYPE = np.dtype(CC2_DATA_BLOCK)


_UTC8 = timezone(timedelta(hours=8))


def _epoch_seconds_to_utc(epoch_seconds):
    """Convert epoch seconds to a UTC datetime."""
    return datetime.fromtimestamp(epoch_seconds, tz=timezone.utc)


def _localdatetime_to_utc(local_dt, tz=_UTC8):
    """Convert a naive local datetime (default UTC+8, China Standard Time) to UTC."""
    if local_dt.tzinfo is None:
        local_dt = local_dt.replace(tzinfo=tz)
    return local_dt.astimezone(timezone.utc)


def _legacy_vcp_name(el_num):
    """Determine volume coverage pattern name by number of scans."""
    if el_num == 5:
        return "VCP31"
    elif el_num == 9:
        return "VCP21"
    elif el_num == 14:
        return "VCP11"
    return "Unknown"


def _infer_legacy_type(f, filename):
    """
    Detect the legacy CINRAD sub-format (SA/SB/CA/CB/CC/CC2/SC/CD) from
    in-file signatures and/or filename conventions.

    SC/CD and CC carry a textual watermark at a fixed offset; SA/SB/CA/CB
    and CC2 don't, and can only be told apart by CMA's standard filename
    conventions (``RADA-<code>-<type>-...`` or
    ``Z_RADR_I_<code>..._<type>...``). If neither applies, the caller must
    pass ``radar_type`` explicitly.
    """
    radartype = None
    code = None
    f.seek(100)
    typestring = f.read(9)
    if typestring == b"CINRAD/SC":
        radartype = "SC"
    elif typestring == b"CINRAD/CD":
        radartype = "CD"
    f.seek(116)
    if f.read(9) == b"CINRAD/CC":
        radartype = "CC"
    if filename.startswith("RADA"):
        spart = filename.split("-")
        if len(spart) > 2:
            code = spart[1]
            radartype = spart[2]
    elif filename.startswith("Z"):
        spart = filename.split("_")
        if len(spart) > 7:
            code = spart[3]
            radartype = spart[7]
    return code, radartype


class cinradLegacyReader(object):
    """
    Reader for legacy "old CINRAD" data: SA/SB/CA/CB (SAB/CAB), CC, CC2,
    and SC/CD.

    Ported from PyCINRAD's ``cinrad.io.level2.CinradReader``, minus the
    ``RadarBase``/xarray/``cinrad.projection`` dependencies -- this stores
    plain per-scan numpy arrays (``self.data[scan][field]``), same as
    ``cinradReader`` above, rather than an ``xarray.Dataset``.

    Parameters
    ----------
    inpath : str or file-like
        Path (or open file object) of the legacy CINRAD file. Plain,
        .gz, or .bz2.
    radar_type : str, optional
        One of "SA", "SB", "CA", "CB", "CC", "CC2", "SC", "CD". Only
        needed if the file can't be auto-identified (see
        ``_infer_legacy_type``).
    site_lookup : dict or callable, optional
        SA/SB/CA/CB and CC files don't carry site lat/lon/height/name.
        If given, looked up by radar site code (``dict[code]`` or
        ``site_lookup(code)``) and should return
        ``(latitude, longitude, height_m, name)``. Without one, those
        fields default to 0.0/"" and a warning is raised.

    Attributes
    ----------
    el : np.ndarray
        Fixed elevation angle (degrees) per sweep.
    nyquist_v : np.ndarray
        Nyquist velocity (m/s) per sweep.
    Rreso, Vreso : float
        Reflectivity / velocity gate spacing (km).
    data : dict
        ``data[scan]`` is a dict keyed by field name ("REF", "VEL", "SW",
        "ZDR", "PHI", "RHO", "KDP", "RF") of 2-D masked arrays
        (nrays, ngates), plus an "azimuth" key holding the per-ray
        azimuth in radians.
    """

    def __init__(self, inpath, radar_type=None, site_lookup=None):
        self.name = ""
        self.code = None
        self.stationlon = 0.0
        self.stationlat = 0.0
        self.radarheight = 0.0
        self.site_info = {}

        f = _prepare_file(inpath)
        filename = os.path.basename(inpath) if isinstance(inpath, str) else ""
        self.code, t_infer = _infer_legacy_type(f, filename)
        if radar_type:
            if t_infer and t_infer != radar_type:
                warnings.warn(
                    "Contradictory information from input radar_type ({}) and "
                    "radar type detected from the file ({}).".format(radar_type, t_infer)
                )
            self.radartype = radar_type
        else:
            if not t_infer:
                raise ValueError(
                    "Unable to determine legacy CINRAD sub-format from file "
                    "content or filename; pass radar_type explicitly (one of "
                    "SA, SB, CA, CB, CC, CC2, SC, CD)."
                )
            self.radartype = t_infer

        f.seek(0)
        if self.radartype in ("SA", "SB"):
            self._sab_reader(f)
        elif self.radartype in ("CA", "CB"):
            self._sab_reader(f, dtype="CAB")
        elif self.radartype == "CC2":
            self._cc2_reader(f)
        else:
            try:
                if self.radartype == "CC":
                    self._cc_reader(f)
                elif self.radartype in ("SC", "CD"):
                    self._cd_reader(f)
                else:
                    raise ValueError(
                        "Unrecognized legacy CINRAD sub-format: {!r}".format(self.radartype)
                    )
            except Exception as err:
                try:
                    f.seek(0)
                    self._sab_reader(f, dtype="special")
                except Exception:
                    raise err

        if "longitude" in self.site_info:
            self.stationlon = self.site_info["longitude"]
        if "latitude" in self.site_info:
            self.stationlat = self.site_info["latitude"]
        if "height" in self.site_info:
            self.radarheight = self.site_info["height"]
        if "name" in self.site_info:
            self.name = self.site_info["name"]
        if "code" in self.site_info:
            self.code = self.site_info["code"]
        if not self.name and self.code:
            self.name = self.code
        if self.code is None and self.name:
            self.code = self.name

        if not self.stationlon and not self.stationlat:
            entry = None
            if site_lookup is not None:
                entry = site_lookup(self.code) if callable(site_lookup) else site_lookup.get(self.code)
            if entry:
                self.stationlat, self.stationlon, self.radarheight, name = entry
                self.name = name or self.name
            else:
                warnings.warn(
                    "{} format has no in-file site location; stationlon/"
                    "stationlat/radarheight default to 0.0. Pass site_lookup= "
                    "to fill these in.".format(self.radartype)
                )

        self.nswps = len(self.el)
        if hasattr(f, "close"):
            f.close()

    def decode(self, arg, encoding="ascii"):
        """Decode a fixed-width byte field, stripping NUL padding."""
        return arg.decode(encoding, "ignore").replace("\x00", "")

    def _sab_reader(self, f, dtype="SAB"):
        angle_conversion = (180 / 4096) * 0.125
        header_size = 128
        if dtype == "SAB":
            radar_dtype = SAB_DTYPE
        elif dtype == "CAB":
            radar_dtype = CAB_DTYPE
        else:
            radar_dtype = S_SPECIAL_DTYPE
            header_size = 132

        data = np.frombuffer(f.read(), dtype=radar_dtype)
        delta_day = timedelta(days=int(data["day"][0]))
        delta_sec = timedelta(milliseconds=int(data["time"][0]))
        one_day = timedelta(days=1)
        epoch_seconds = (delta_day + delta_sec - one_day).total_seconds()
        self.scantime = _epoch_seconds_to_utc(epoch_seconds)
        self.Rreso = data["gate_length_r"][0] / 1000
        self.Vreso = data["gate_length_v"][0] / 1000
        boundary = np.where(data["radial_num"] == 1)[0]
        self.el = data["elevation"][boundary] * angle_conversion
        azimuth_rad = np.deg2rad(data["azimuth"] * angle_conversion)
        dv = data["v_reso"][0]
        self.nyquist_v = data["nyquist_vel"][boundary] / 100
        self.task_name = "VCP{}".format(data["vcp_mode"][0])

        f.seek(0)
        size = radar_dtype.itemsize
        b = np.append(boundary, data.shape[0])
        gnr = data["gate_num_r"][boundary]
        gnv = data["gate_num_v"][boundary]
        out_data = dict()
        for bidx, rnum, vnum, idx in zip(np.diff(b), gnr, gnv, range(len(b))):
            temp_dtype = [
                ("header", "u1", header_size),
                ("ref", "u1", rnum),
                ("vel", "u1", vnum),
                ("sw", "u1", vnum),
                ("res", "u1", size - header_size - rnum - vnum * 2),
            ]
            da = np.frombuffer(f.read(bidx * size), dtype=np.dtype(temp_dtype))
            out_data[idx] = dict()
            r = (np.ma.masked_equal(da["ref"], 0) - 2) / 2 - 32
            r[r == 95.5] = 0
            out_data[idx]["REF"] = r
            v = np.ma.masked_less(da["vel"], 2)
            sw = np.ma.masked_less(da["sw"], 2)
            if dv == 2:
                out_data[idx]["VEL"] = (v - 2) / 2 - 63.5
                out_data[idx]["SW"] = (sw - 2) / 2 - 63.5
            elif dv == 4:
                out_data[idx]["VEL"] = v - 2 - 127
                out_data[idx]["SW"] = sw - 2 - 127
            out_data[idx]["azimuth"] = azimuth_rad[b[idx] : b[idx + 1]]
            out_data[idx]["RF"] = np.ma.masked_not_equal(da["vel"], 1)
        self.data = out_data

    def _cc_reader(self, f):
        header = np.frombuffer(f.read(CC_HEADER_DTYPE.itemsize), CC_HEADER_DTYPE)
        self.site_info = {
            "name": self.decode(bytes(header["cStation"][0]), "gbk"),
            "code": self.decode(bytes(header["cStationNumber"][0]), "utf-8")[:5],
        }
        scan_mode = int(header["ucScanMode"][0])
        if scan_mode < 100:
            raise NotImplementedError("Only VPPI scan mode is supported for CC data")
        stop_angle = scan_mode - 100
        self.scantime = _localdatetime_to_utc(
            datetime(
                int(header["ucEYear1"][0]) * 100 + int(header["ucEYear2"][0]),
                int(header["ucEMonth"][0]),
                int(header["ucEDay"][0]),
                int(header["ucEHour"][0]),
                int(header["ucEMinute"][0]),
                int(header["ucESecond"][0]),
            )
        )
        f.seek(218)
        param = np.frombuffer(f.read(660), CC_PARAM_DTYPE)
        self.el = param["usAngle"][:stop_angle] / 100
        self.nyquist_v = param["usMaxV"][:stop_angle] / 100
        self.task_name = _legacy_vcp_name(len(self.el))
        f.seek(1024)
        data = np.frombuffer(f.read(), CC_DATA_DTYPE)
        r = np.ma.masked_equal(data["Z"], -0x8000) / 10
        v = np.ma.masked_equal(data["V"], -0x8000) / 10
        w = np.ma.masked_equal(data["W"], -0x8000) / 10
        self.Rreso = 0.3
        self.Vreso = 0.3
        azimuth_rad = np.linspace(0, 2 * np.pi, 512, endpoint=False)
        out_data = dict()
        for i in range(len(self.el)):
            out_data[i] = {
                "REF": r[i * 512 : (i + 1) * 512],
                "VEL": v[i * 512 : (i + 1) * 512],
                "SW": w[i * 512 : (i + 1) * 512],
                "azimuth": azimuth_rad,
            }
        self.data = out_data

    def _cd_reader(self, f):
        header = np.frombuffer(f.read(CD_DTYPE.itemsize), CD_DTYPE)
        self.site_info = {
            "name": self.decode(bytes(header["site_info"]["station"][0]), "gbk"),
            "code": self.decode(bytes(header["site_info"]["stationnumber"][0]), "utf-8")[:5],
            "longitude": header["site_info"]["Longitudevalue"][0] / 100,
            "latitude": header["site_info"]["Latitudevalue"][0] / 100,
            "height": header["site_info"]["height"][0] / 1000,
        }
        scan_type = int(header["obs"]["stype"][0])
        if scan_type == 1:
            raise NotImplementedError("RHI scan type is not supported for CD/SC data")
        elif scan_type == 10:
            el_num = 1
        elif 100 < scan_type < 200:
            el_num = scan_type - 100
        else:
            raise ValueError("Invalid CD/SC scan type {}".format(scan_type))
        self.task_name = _legacy_vcp_name(el_num)
        self.scantime = _localdatetime_to_utc(
            datetime(
                int(header["obs"]["syear"][0]),
                int(header["obs"]["smonth"][0]),
                int(header["obs"]["sday"][0]),
                int(header["obs"]["shour"][0]),
                int(header["obs"]["sminute"][0]),
                int(header["obs"]["ssecond"][0]),
            )
        )
        self.nyquist_v = header["obs"]["layerparam"]["MaxV"][0][:el_num] / 100
        self.Rreso = self.Vreso = header["obs"]["layerparam"]["binWidth"][0][0] / 10000
        self.el = header["obs"]["layerparam"]["Swangles"][0][:el_num] / 100
        azimuth_rad = np.linspace(0, 2 * np.pi, 360, endpoint=False)
        out_data = dict()
        for el in range(el_num):
            full_scan = np.frombuffer(f.read(360 * CD_DATA_DTYPE.itemsize), CD_DATA_DTYPE)
            raw_ref = full_scan["rec"]["m_dbz"].astype(int)
            raw_vel = full_scan["rec"]["m_vel"].astype(int)
            raw_sw = full_scan["rec"]["m_sw"].astype(int)
            out_data[el] = {
                "REF": (np.ma.masked_equal(raw_ref, 0) - 64) / 2,
                "VEL": self.nyquist_v[el] * (np.ma.masked_equal(raw_vel, 0) - 128) / 128,
                "SW": self.nyquist_v[el] * np.ma.masked_equal(raw_sw, 0) / 256,
                "RF": np.ma.masked_not_equal(raw_vel, 128),
                "azimuth": azimuth_rad,
            }
        self.data = out_data

    def _cc2_reader(self, f):
        header = np.frombuffer(f.read(CC2_HEADER_DTYPE.itemsize), CC2_HEADER_DTYPE)
        self.site_info = {
            "longitude": header["lLongitudeValue"][0] / 1000,
            "latitude": header["lLatitudeValue"][0] / 1000,
            "height": header["lHeight"][0] / 1000,
            "name": self.decode(bytes(header["sStation"][0]), "gbk"),
        }
        obs_param = np.frombuffer(f.read(CC2_OBS_DTYPE.itemsize), CC2_OBS_DTYPE)
        self.scantime = _localdatetime_to_utc(
            datetime(
                int(obs_param["usSYear"][0]),
                int(obs_param["ucSMonth"][0]),
                int(obs_param["ucSDay"][0]),
                int(obs_param["ucSHour"][0]),
                int(obs_param["ucSMinute"][0]),
                int(obs_param["ucSSecond"][0]),
            )
        )
        layer_info = obs_param["LayerInfo"]
        scan_type = int(obs_param["ucType"][0])
        if scan_type == 1:
            raise NotImplementedError("RHI scan type is not supported for CC2 data")
        elif scan_type == 10:
            raise NotImplementedError("Single-layer PPI scan type is not supported for CC2 data")
        elif not (100 < scan_type < 200):
            raise ValueError("Invalid CC2 scan type {}".format(scan_type))

        el_num = scan_type - 100
        radial_num = layer_info["usRecordNumber"][0][:el_num]
        self.el = layer_info["sSwpAngle"][0][:el_num] / 100
        self.nyquist_v = layer_info["usMaxV"][0][:el_num] / 100
        self.Rreso = layer_info["usZBinWidth"][0][0] / 10000
        self.Vreso = layer_info["usVBinWidth"][0][0] / 10000
        other_info = np.frombuffer(f.read(CC2_OTHER_DTYPE.itemsize), CC2_OTHER_DTYPE)
        self.task_name = self.decode(bytes(other_info["sScanName"][0]))

        data_block = np.frombuffer(f.read(), CC2_DATA_DTYPE)
        raw_azimuth = np.deg2rad(data_block["usAzimuth"] / 100)
        dbz = (np.ma.masked_equal(data_block["ucCorZ"].astype(int), 0) - 64) / 2
        zdr = np.ma.masked_equal(data_block["siZDR"].astype(int), -32768) * 0.01
        phi = np.ma.masked_equal(data_block["siPHDP"].astype(int), -32768) * 0.01
        rho = np.ma.masked_equal(data_block["siROHV"].astype(int), 0) * 0.001
        kdp = np.ma.masked_equal(data_block["uKDP"].astype(int), -32768) * 0.01

        radial_idx = [0] + (np.cumsum(radial_num) - 1).tolist()
        out_data = dict()
        for el in range(el_num):
            s, e = radial_idx[el], radial_idx[el + 1]
            out_data[el] = {
                "azimuth": raw_azimuth[s:e],
                "REF": dbz[s:e],
                "ZDR": zdr[s:e],
                "PHI": phi[s:e],
                "RHO": rho[s:e],
                "KDP": kdp[s:e],
            }
        self.data = out_data


def is_cinrad_legacy(path, radar_type=None):
    """
    Best-effort signature check for legacy CINRAD files (SA/SB/CA/CB/CC/
    CC2/SC/CD).

    SA/SB/CA/CB and CC2 have no in-file magic and can only be identified
    from filenames following CMA's standard conventions; pass
    ``radar_type`` (or check the filename yourself) if this returns
    ``False`` on a file you know is one of those.
    """
    try:
        with _prepare_file(path) as f:
            if f.read(4) == STANDARD_DATA_MAGIC:
                return False
            filename = os.path.basename(path) if isinstance(path, str) else ""
            f.seek(0)
            _, t_infer = _infer_legacy_type(f, filename)
            return bool(radar_type or t_infer)
    except OSError:
        return False
    except Exception:
        return False


def read_cinrad_legacy(path, radar_type=None, site_lookup=None, RadarVolume=None, SweepData=None):
    """
    Read a legacy CINRAD file (SA/SB/CA/CB/CC/CC2/SC/CD) and return a
    ``RadarVolume``.

    ``RadarVolume`` and ``SweepData`` are imported from ``main`` by
    default; pass them explicitly to use this module standalone.
    """
    if RadarVolume is None or SweepData is None:
        from gurt_core import RadarVolume, SweepData  # type: ignore[assignment]

    reader = cinradLegacyReader(path, radar_type=radar_type, site_lookup=site_lookup)

    vol = RadarVolume()
    vol.radar_name = reader.name or reader.code or "Unknown"
    vol.latitude = float(reader.stationlat)
    vol.longitude = float(reader.stationlon)
    vol.altitude = float(reader.radarheight)
    vol.scan_time = reader.scantime
    vol.instrument_parameters = {}

    field_names_all = []
    for nswp in range(reader.nswps):
        sweep_raw = reader.data[nswp]
        sw = SweepData()
        sw.radar_name = vol.radar_name
        sw.fixed_angle = float(reader.el[nswp])
        sw.scan_type = "ppi"
        sw.scan_time = vol.scan_time
        sw.ray_time = np.array([], dtype="float64")

        azimuth_rad = sweep_raw.get("azimuth")
        sw.azimuth = (
            (np.rad2deg(np.asarray(azimuth_rad, dtype="float64")) % 360.0).astype("float32")
            if azimuth_rad is not None
            else np.array([], dtype="float32")
        )
        sw.elevation = np.full(sw.azimuth.shape, sw.fixed_angle, dtype="float32")

        sw.instrument_parameters = {}
        nyquist = float(reader.nyquist_v[nswp]) if nswp < len(reader.nyquist_v) else 0.0
        if nyquist:
            sw.instrument_parameters["nyquist_velocity"] = {
                "data": np.array([nyquist], dtype="float32")
            }

        rf_mask = None
        if "RF" in sweep_raw:
            rf_mask = ~np.ma.getmaskarray(sweep_raw["RF"])

        ranges = None
        for field, farr in sweep_raw.items():
            if field in ("azimuth", "RF"):
                continue
            reso_km = reader.Rreso if field == "REF" else reader.Vreso
            ngates = farr.shape[1]
            field_ranges = (np.arange(1, ngates + 1) * reso_km * 1000).astype("float32")
            if ranges is None or len(field_ranges) > len(ranges):
                ranges = field_ranges

            dst_name = _GURT_FIELD_NAME_MAP.get(field, field)
            arr = np.ma.filled(farr, np.nan).astype("float32")
            sw.fields[dst_name] = np.ma.masked_invalid(arr)
            if dst_name not in field_names_all:
                field_names_all.append(dst_name)
            if rf_mask is not None and field in ("VEL", "SW") and rf_mask.any():
                sw.range_folded[dst_name] = rf_mask

        sw.ranges = ranges if ranges is not None else np.array([], dtype="float32")
        vol.sweeps.append(sw)

    vol.field_names = field_names_all
    return vol


# Phased-array Standard Data (XAD-2023).
#
# Ported from PyCINRAD's cinrad/io/level2.py::PhasedArrayData and its
# struct layout (cinrad/io/_radar_struct/standard_data.py: PA_radial).

PA_HEADER = [
    ("filetype", "u2"),
    ("longitude", "i2"),
    ("latitude", "i2"),
    ("v_beam_width", "B"),
    ("h_beam_width", "B"),
    ("height", "u2"),
    ("reserved", "S22"),
]
PA_HEADER_DTYPE = np.dtype(PA_HEADER)

PA_DATA_BLOCK = [
    ("radial_time", "u4"),
    ("radial_date", "u4"),
    ("unambiguous_dist", "u2"),
    ("azimuth", "u2"),
    ("az_num", "u2"),
    ("elevation", "u2"),
    ("el_num", "u2"),
    ("radial_index", "u2"),
    ("first_gate_dist", "u2"),
    ("gate_length", "u2"),
    ("gate_num", "u2"),
    ("reserved", "S26"),
    ("tref_pt", "u2"),
    ("ref_pt", "u2"),
    ("vel_pt", "u2"),
    ("sw_pt", "u2"),
    ("zdr_pt", "u2"),
    ("phi_pt", "u2"),
    ("kdp_pt", "u2"),
    ("rho_pt", "u2"),
    ("tref", "2000B"),
    ("ref", "2000B"),
    ("vel", "2000B"),
    ("sw", "2000B"),
    ("zdr", "2000B"),
    ("phi", "2000B"),
    ("kdp", "2000B"),
    ("rho", "2000B"),
    ("res2", "S4"),
]
PA_DATA_BLOCK_DTYPE = np.dtype(PA_DATA_BLOCK)

PA_RADIAL_DTYPE = np.dtype([("header", PA_HEADER_DTYPE), ("data", PA_DATA_BLOCK_DTYPE)])

PA_NGATES = 2000


class cinradPhasedArrayReader(object):
    """
    Reader for CINRAD phased-array "Standard Data" (XAD-2023) files.

    Ported from PyCINRAD's ``cinrad.io.level2.PhasedArrayData``, with the
    ``cinrad.projection`` coordinate/height math dropped (GURT derives
    that itself from site lat/lon/height + ranges/azimuth/elevation) and
    the return model changed from ``xarray.Dataset`` to plain per-sweep
    arrays, matching the other readers in this module.

    Attributes
    ----------
    el : np.ndarray
        Fixed elevation angle (degrees) per sweep.
    reso, first_gate_dist : float
        Gate spacing / first-gate range (km), shared by all fields.
    data : dict
        ``data[sweep]`` is a dict keyed by field name ("TREF", "REF",
        "VEL", "SW", "ZDR", "PHI", "KDP", "RHO") of 2-D masked arrays
        (nrays, ngates).
    aux : dict
        ``aux[sweep]["azimuth"]`` holds the per-ray azimuth in degrees.
    """

    def __init__(self, inpath):
        f = _prepare_file(inpath)
        filename = os.path.basename(inpath) if isinstance(inpath, str) else ""
        try:
            self.code = self.name = filename.split("_")[3]
        except IndexError:
            self.code = self.name = "Unknown"

        raw = np.frombuffer(f.read(), dtype=PA_RADIAL_DTYPE)
        if hasattr(f, "close"):
            f.close()

        self.stationlon = raw["header"]["longitude"][0].astype(int) * 360 / 65535
        self.stationlat = raw["header"]["latitude"][0].astype(int) * 360 / 65535
        self.radarheight = raw["header"]["height"][0].astype(int) * 1000 / 65535
        self.scantime = _epoch_seconds_to_utc(float(raw["data"]["radial_time"][0]))
        self.reso = np.round(raw["data"]["gate_length"][0].astype(int) * 1000 / 65535) / 1000
        self.first_gate_dist = (
            np.round(raw["data"]["first_gate_dist"][0].astype(int) * 1000 / 65535) / 1000
        )

        el_num = int(raw["data"]["el_num"][0])
        az_num = int(raw["data"]["az_num"][0])

        el = raw["data"]["elevation"].astype(int) * 360 / 65535
        self.el = el.reshape(az_num, el_num).max(axis=0)
        az = raw["data"]["azimuth"].astype(int).reshape(az_num, el_num) * 360 / 65535

        def _scale(field, span, offset):
            arr = np.ma.masked_equal(
                raw["data"][field].reshape(az_num, el_num, PA_NGATES), 255
            ).astype("float32")
            return arr * span / 255 - offset

        tref = _scale("tref", 106, 20)
        ref = _scale("ref", 106, 20)
        vel = _scale("vel", 101, 50)
        sw = _scale("sw", 101, 50)
        zdr = _scale("zdr", 16, 5)
        phi = _scale("phi", 181, 0)
        kdp = _scale("kdp", 31, 10)
        rho = _scale("rho", 1.1, 0)

        self.data = dict()
        self.aux = dict()
        for el_idx in range(el_num):
            self.data[el_idx] = {
                "TREF": tref[:, el_idx, :],
                "REF": ref[:, el_idx, :],
                "VEL": vel[:, el_idx, :],
                "SW": sw[:, el_idx, :],
                "ZDR": zdr[:, el_idx, :],
                "PHI": phi[:, el_idx, :],
                "KDP": kdp[:, el_idx, :],
                "RHO": rho[:, el_idx, :],
            }
            self.aux[el_idx] = {"azimuth": az[:, el_idx]}
        self.nswps = el_num


def is_cinrad_phased_array(path):
    """
    Signature check for CINRAD phased-array Standard Data files
    (2-byte ``filetype`` field == 1, little-endian ``\\x01\\x00``).
    """
    try:
        with _prepare_file(path) as f:
            if f.read(4) == STANDARD_DATA_MAGIC:
                return False
            f.seek(0)
            return f.read(2) == b"\x01\x00"
    except OSError:
        return False
    except Exception:
        return False


def read_cinrad_phased_array(path, RadarVolume=None, SweepData=None):
    """
    Read a CINRAD phased-array Standard Data file and return a
    ``RadarVolume``.

    ``RadarVolume`` and ``SweepData`` are imported from ``main`` by
    default; pass them explicitly to use this module standalone.
    """
    if RadarVolume is None or SweepData is None:
        from gurt_core import RadarVolume, SweepData  # type: ignore[assignment]

    reader = cinradPhasedArrayReader(path)

    vol = RadarVolume()
    vol.radar_name = reader.name or "Unknown"
    vol.latitude = float(reader.stationlat)
    vol.longitude = float(reader.stationlon)
    vol.altitude = float(reader.radarheight)
    vol.scan_time = reader.scantime
    vol.instrument_parameters = {}

    ranges = (
        reader.first_gate_dist * 1000 + np.arange(1, PA_NGATES + 1) * reader.reso * 1000
    ).astype("float32")

    field_names_all = []
    for nswp in range(reader.nswps):
        sw = SweepData()
        sw.radar_name = vol.radar_name
        sw.fixed_angle = float(reader.el[nswp])
        sw.scan_type = "ppi"
        sw.scan_time = vol.scan_time
        sw.ray_time = np.array([], dtype="float64")

        sw.azimuth = (np.asarray(reader.aux[nswp]["azimuth"], dtype="float64") % 360.0).astype(
            "float32"
        )
        sw.elevation = np.full(sw.azimuth.shape, sw.fixed_angle, dtype="float32")
        sw.instrument_parameters = {}
        sw.ranges = ranges

        for field, farr in reader.data[nswp].items():
            dst_name = _GURT_FIELD_NAME_MAP.get(field, field)
            arr = np.ma.filled(farr, np.nan).astype("float32")
            sw.fields[dst_name] = np.ma.masked_invalid(arr)
            if dst_name not in field_names_all:
                field_names_all.append(dst_name)

        vol.sweeps.append(sw)

    vol.field_names = field_names_all
    return vol


# Unified dispatcher across all three CINRAD sub-formats.

def is_cinrad_any(path):
    """True if ``path`` looks like any supported CINRAD sub-format."""
    return is_cinrad(path) or is_cinrad_phased_array(path) or is_cinrad_legacy(path)


def read_cinrad_any(path, radar_type=None, site_lookup=None, RadarVolume=None, SweepData=None):
    """
    Read any supported CINRAD file (Standard Data, phased-array Standard
    Data, or legacy SA/SB/CA/CB/CC/CC2/SC/CD) and return a
    ``RadarVolume``, auto-detecting the sub-format.
    """
    if is_cinrad(path):
        return read_cinrad(path, RadarVolume=RadarVolume, SweepData=SweepData)
    if is_cinrad_phased_array(path):
        return read_cinrad_phased_array(path, RadarVolume=RadarVolume, SweepData=SweepData)
    if is_cinrad_legacy(path, radar_type=radar_type):
        return read_cinrad_legacy(
            path,
            radar_type=radar_type,
            site_lookup=site_lookup,
            RadarVolume=RadarVolume,
            SweepData=SweepData,
        )
    raise ValueError("{!r} is not a recognized CINRAD file".format(path))