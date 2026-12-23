# libgurt

GURT's radar editing and QC algorithms in portable C99, with a ctypes binding so
the Python GURT can use them today and a future C GURT can link them directly.

## Build

    make                 # libgurtii.so / libgurtii.dylib / gurtii.dll
    # or: cmake -B build && cmake --build build

### Windows

`make` produces a Linux library (`libgurtii.so`); a Windows Python needs `gurtii.dll`.
A prebuilt 64-bit `prebuilt/windows-x64/gurtii.dll` is included and found
automatically. To rebuild it: `pip install ziglang` then `sh build_windows_dll.sh`
(works from WSL), or use Visual Studio Build Tools:

    cmake -B build
    cmake --build build --config Release

If you run GURT from WSL / Linux Python instead, `make` is the right build.

## Test (compares against GURT's pure-Python implementations)

    python tests/test_libgurt.py
    python tests/test_tormodel.py      # vs. output of DREADER's own tormodel binary
    python tests/test_axisym.py        # full tree: C vs Python reference
    python tests/test_dorade_native.py FILES...   # C DORADE parser vs readers/dorade_reader.py (exact equality)

## Contents (v0.1)

| function | source | notes |
|---|---|---|
| `gurt_despeckle` | DREADER `despeck_parm` | iterative neighbor-count removal; optional circular rays |
| `gurt_deglitch`  | DREADER `deglitch_parm` / `edit/deglitch.py` | fold toward local median; single-PRT, two-PRT, same-field staggered retry |
| `gurt_gapfill`   | `edit/deglitch.py: gap_fill` | nearest-neighbor fill along each ray |
| `gurt_unfold`    | DREADER `dealias_parm` | Bargen-Brown along-ray median reference |
| `gurt_oban2d`    | Cressman 1959 / Barnes 1964 / Koch et al. 1983; what Snyder & Bluestein 2014 call OBAN | 2-D multi-pass objective analysis of scattered points onto a grid; `edit/oban.py` has a numpy fallback |
| `gurt_azjitter_pair` | sweep-to-sweep azimuth error that alternates with rotation direction | area-weighted RMS difference of two sweeps on a common polar grid for many trial azimuth shifts; `edit/azjitter.py` has a numpy fallback |
| `gurt_tor_*`     | DREADER `tormodel` | observation interpolation (cubic-spline track), wind grid / max grid / point time series; output identical to DREADER's |
| `gurt_dd_*` | `readers/dorade_reader.py` | DORADE sweepfile parser (`src/dorade.c`), including HRD run-length data and CELV/CSFD ranges; declines odd files so Python reads them. On by default; `GURT_NATIVE_DORADE=0` turns it off. Checked identical to the Python reader on 54 sweeps; about 4-33x faster per file (about 10x over a batch) |
| `gurt_ppi_cellmap` | `gui/polar_raster.py` | Pixel-to-cell map for the CPU raster renderer (`GURT_RENDER=raster`, after SoloII): the sweep cell under every pixel of the view, built in about 5-30 ms per megapixel. A numpy version in `polar_raster.py` gives the same map where libgurt is missing |
| `gurt_axisym`, `gurt_patch`, `gurt_annulus_width` | DREADER `extractor` axisymmetric / patch modes | **full build only** (`src/axisym.c`, `include/gurt_axisym.h`); the lite tree omits these files and the build picks them up only when present |

## Brush design

Every routine takes an optional `region` mask (uint8 `[nrays][ngates]`). Only
gates inside it are modified; neighbors outside still count as context. A brush
circle or boundary polygon becomes a mask, and the same routine runs on it, so
brush editing and whole-sweep editing share one code path.

Planned next on the same pattern: brush footprint -> mask (circle / polygon in
km, using sweep geometry), unfold (fold multiplier / center modes), gradient
(gap fill by ordered neighbors), GateFilter expressions, then azimuthal shear,
vortex detection / tracking, cross-sections and the swath.

## Python

`python/gurt_native.py` wraps these (masked arrays in / out, `region=` keyword).
Set `LIBGURT_DIR` or put the library next to it; `gurt_native.available()` says
whether it was found, so GURT can fall back to the Python code.

## Use inside GURT

GURT picks libgurt up automatically if it has been built (`make` in `libgurt/`):
Edit -> Despeckle, the Deglitch / Gap Fill brushes (custom algorithm) and the
boundary deglitch all call it, and print `[GURT] libgurt 0.1.0 loaded` at startup.
Without the library they fall back to the Python code. `GURT_NO_NATIVE=1` forces
the Python path. `python libgurt/tests/test_integration.py` checks both paths agree.
