"""
IQ_beta — the psiqii I/Q engine ("Open I/Q File (Beta)") for GURT-view.

Reads I/Q time series (IWRF .iwrf_ts, Vaisala RVP8 tsarchive, RadarKit .rkc /
.rkr, SMG1 TDWR .iq, frxxIQ netCDF), computes
pulse-pair moments on libgurt (uniform or staggered PRT, single or dual pol),
forms rays by dwell (consecutive pulses) and renders the result through GURT's
PPI pipeline like any other loaded file.

Wired into gurt_gui.py's File menu as:

    File ▸ Open I/Q File (Beta)…
        -> GURTVispy.open_iq_beta_file()
        -> from IQ_beta import IQBetaDialog; IQBetaDialog(self)

Layout:
    iq_formats.py — file readers; every format becomes metadata + a stream of
                    pulse blocks (complex H/V, angles, times, PRTs).
    iq_files.py   — RadarKit, SMG1 and frxxIQ readers (decoding in libgurt).
    iq_moments.py — the one moments script: dwell ray formation, stagger
                    handling, libgurt kernel (numpy fallback).
    iq_engine.py  — products -> RadarVolume/SweepData. No Tkinter.
    iq_dialog.py  — the Tk dialog and install_iq_volume().
    products.py   — product registry shown in the dialog.
    vaisalaIQ.py  — RVP8 16-bit I/Q code table (and the legacy reader).
"""

from .iq_dialog import IQBetaDialog, install_iq_volume
from .iq_engine import load_iq_volume, IQLoadError, RadarVolume, SweepData, is_koun_file
from .iq_formats import open_iq_source, detect_iq_format, IQFormatError
from .iq_moments import compute_moments, read_cal_xml
from .products import PRODUCT_SPECS, PRODUCT_GROUPS, product_by_key

__all__ = [
    "IQBetaDialog", "install_iq_volume",
    "load_iq_volume", "IQLoadError", "RadarVolume", "SweepData", "is_koun_file",
    "open_iq_source", "detect_iq_format", "IQFormatError", "compute_moments", "read_cal_xml",
    "PRODUCT_SPECS", "PRODUCT_GROUPS", "product_by_key",
]
