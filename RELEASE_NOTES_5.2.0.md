# GURT 5.2.0 Release Notes

Changes since the previous release, **GURT v4 initial release** (git commit `fca8d55`, 2026-11-07). The comparison below was made by diffing that release's source tree against the current Full build.

**Size of the change:** Python code (excluding tests) grew from about 26,400 to 53,800 lines; C/H code from about 1,400 to 4,200 lines; test files from 7 to 72; the GUI module from 6,600 to 9,300 lines. About 164 files are new and about 60 existing files changed. The only file removed is the old prebuilt `gurt.dll`, which `gurtii.dll` replaces.

This is the largest update so far: a rebuilt I/Q engine with phase coding and new velocity dealiasing, a new native library generation (libgurt v2), new recipe steps for QC and correction, GPU raster rendering, and an interactive RHI viewer.

The Full and Lite builds share all of the changes below except where marked **Full only**.

---

## What v4 shipped with (baseline)

The v4 release had: the Tk/vispy editor, recipe ops `copy`, `deglitch`, `despeckle`, `drop`, `gapfill`, `gatefilter`, `smooth_velmag`, `unfold`; CLI commands `run`, `validate`, `ops`, `init`, `tormodel`; the tornado wind model; axisymmetric and vortex detection, tracking and cross-section tools; an I/Q engine reachable only from the GUI dialog; readers for CfRadial, DORADE, NEXRAD Level 2, ODIM HDF5, UKMO, GRIB2 and nclock; Carbone42 palettes; and a first libgurt (`gurt.dll`) with `axisym`, `deglitch`, `despeckle`, `gapfill`, `tormodel` and `unfold` only.

## Highlights

- **Phase-coded I/Q processing** (SZ(n/M) and random codes) with second-trip products.
- **Spectral dealiasing (UVM + false-dealias correction)** and **global quality-guided velocity unwrapping**, both in libgurt.
- **Interactive RHI viewer** with true-geometry mesh rendering, plus synthesized RHI from PPI volumes.
- **GPU raster rendering** (SoloII-style) and **look-ahead prefetching** in the GUI.
- **New recipe steps:** `kdp`, `attenuation`, `overlap`, `azjitter`, `qc`, `clutter_smart`, `unwrap`, plus `scale`.
- **libgurt v2:** the native library is now `gurtii` (`gurtii.dll`, `libgurtii.so`, `libgurtii.dylib`), growing from 6 to 15 C source files and adding about 35 new C API functions.
- Version string introduced: **5.2.0** (v4 had none).
- **New CLI commands:** `iq`, `pipeline`, `rhi`, `azjitter`, `oban`, `obanplot`, `filelist`, `motion`, and `asce7` (Full only).

---

## I/Q engine (psiqii)

The I/Q engine now has its own short name, **psiqii** (**p**hase coding, **s**pectral processing, **i**/**q**, and **ii** for the second-generation libgurt that runs it), alongside the *xeriq* release codename.

- **Phase coding** (`IQ_beta/phasecode.py`)
  - SZ(n/M) codes: n must divide M, n·M must be even, and n < M/2. SZ(8/64) is the tested configuration; SZ(12/64) is not supported.
  - Spectral decoding with notch filtering, von Hann windowing, a width-ratio trip decision, power-ratio correction, recohering of the weak trip, and spectral deconvolution for the weak-trip width.
  - Random-code decoding with an adaptive notch and a Hildebrand–Sekhon noise floor.
  - Automatic code alignment search (offset and sign), or set them by hand.
  - CLI: `--phase-code` (`szN_M`, `random[:SEED]`, `file:PATH`), `--code-offset`, `--code-sign`.
  - Environment variables: `GURT_PHASE_CODE`, `GURT_CODE_OFFSET`, `GURT_CODE_SIGN`.
  - New products: `DBZ2`, `VEL2`, `WIDTH2`, `SNR2`, `TRIP`. They are added automatically when a code is set and are excluded from `products all`.
  - Handles 16-bit `CodedIQ` sample files.
- **Dealiasing options** for `gurt iq`: `--dealias {table,uvm,unwrap}`, `--uvm-vmax`, `--fdc`.
  - UVM (unambiguous velocity from spectral data) with 2-D false-dealias correction.
  - `--dealias unwrap` writes the result to a **new field `VG`** and keeps the original `VEL`. Rename it with `--unwrap-name`.
- The v4 I/Q engine (`iq_engine`, `products`, GUI dialog) gained a native C moment engine (`iq.c`, `iqfiles.c`), a new moments module, I/Q file and folder readers, streaming, and a CLI (`iq_cli.py`). v4 had no I/Q CLI.
- **I/Q zip merge** and per-sweep grouping of CfRadial inputs (`group_inputs`).
- Lower-level I/Q reading and streaming improvements in `iq_files`, `iq_stream` and `iq_folder`.
- Details are in `IQ.md`.

## Velocity unwrapping

- Global quality-guided 2-D unwrapping (`libgurt/src/unwrap.c`, `edit/unwrap.py`).
- New recipe op `unwrap` (see `examples/unwrap.json`). It can write to a separate output field such as `VG`.
- Works on non-staggered data as well as staggered-PRT data.
- Falls back to numpy when the native library is old or missing.

## Recipe steps

v4 had 9 recipe ops; there are now 30. Ops marked **new** were not in v4, and each has an example in `examples/`. Also new: `fill_nan`, `clutter_mask`, `header_value`, `region_edit`, `remove_surface`, `remove_ring`, `remove_platform_motion`, `remove_aircraft_motion`, `remove_storm_motion`, `unfold_regions`, `oban`, and `vortex_adjust` (Full only). `gurt_cli.py pipeline` runs a multi-stage recipe pipeline (`examples/pipeline/`).


| Step | Purpose |
|---|---|
| `scale` | Multiply and offset a field (unit conversions, calibration). |
| `kdp` | Specific differential phase estimation. |
| `attenuation` | Attenuation correction. |
| `overlap` | Handles ray doubling and overlapped rays. |
| `azjitter` | Azimuth jitter correction (robust frames solve), with a CLI (`azjitter_cli.py`). Can extend to a user-set range or the whole sweep. |
| `qc` | Better default quality control. |
| `clutter_smart` | Smarter clutter filtering. |
| `unwrap` | Global velocity unwrapping (see above). |
| `vorticity` | Inferred vertical vorticity (`VORT`, 1/s) from a dealiased velocity field, across a fixed cross-beam baseline (default 50 m). Correct sign for both clockwise and counterclockwise antenna rotation. |

## Rendering and GUI

- **GPU raster renderer** (SoloII-style) and a lookup-table shader, selectable with `GURT_RENDER=raster`.
- **Beam-by-beam texture drawing:** the default GPU path now draws each ray as one triangle and the shader only finds the gate, instead of searching for the ray at every pixel. `GURT_TEX_MODE=pixel` restores the old per-pixel path.
- **Look-ahead prefetch** of upcoming sweeps while browsing.
- **carbone-z** (-50 to 50) and **oucarbone** (-30 to 80 dBZ) palettes added from `.pal` files; the palette reader now accepts `Color4` rows and two-color rows.
- **Carbone17** color map added (Carbone42 existed in v4), plus PPIScope reflectivity and velocity `.pal` palettes, palette range tools, and palette-based color maps (`pal_cmaps.py`).
- New GUI tools not in v4: view presets, command console, cookbook, "Suggest fixes", Taste Test widget, azimuth dial, acceleration status, wind-vector overlay, VAD analysis, objective-analysis plots, ring geometry, edit log, manual vortex tracking, and manual gate editing (`solo_edit.py`, `solo_ops.py`). The menus gained about 40 entries.
- The old "Rotate Sweep…" dialog is kept but its code was reworked for partial refreshes.
- **Time–height plots**, including from volumes, and **same-sweep tracking** (vortex tracks that skip other sweeps).
- **Derived vortex plots.**
- Velocity fields named `VC` and `VM` are recognized like `VEL` and `VE`: default velocity palette and range, QC and clutter field lookup, cross-sections, RHI styling and NEXRAD export.
- **New naming:** the release codename is *xeriq*. The main window is now titled **GURT-view** (it was "GURT Vispy — Radar Viewer"), and the editing tools panel and every editing dialog are titled **GURT-edit** (the panel was "GURT Editor"). Docstrings in `gui/` are tagged GURT-view, and `edit/` plus the editing parts of the GUI (brushes, solo edit, cookbook, velocity magnitude, azimuth dial) are tagged GURT-edit. `gurt_cli.py --version` prints `GURT 5.2.0 (xeriq)`. Module, class and folder names (for example `GURTVispy`) are unchanged so recipes, imports and tests keep working.

## RHI

- `edit/rhi.py`: synthesized RHI from PPI volumes, with a CLI (`rhi_cli.py`, `gurt_cli.py rhi`).
- **Interactive RHI viewer** (`gui/rhi_window.py`)
  - True-geometry gate polygons on a 4/3 earth model. True RHI sweeps are also supported.
  - Azimuth slider, entry, buttons and arrow keys, or pick the azimuth by clicking on the PPI. The chosen azimuth is drawn on the PPI.
  - Field selector using the PPI palettes, min/max and Auto, range and height limits, averaging width, gap filling, beamwidth and beam center lines, 1:1 aspect, wheel zoom, drag pan, double-click reset, and a hover readout.
  - Save as PNG, PDF or SVG; export to CSV.
  - Analysis menu: "RHI viewer…", "RHI: click the PPI along the azimuth…", "Clear RHI line"; right-click "RHI along this ray".

## libgurt v2

- Renamed to **gurtii** (`LIB_GENERATION = 2`). The generation bump also fixes stale-DLL loading problems.
- New native routines: spectral dealiasing and false-dealias correction, unwrap, azjitter, OBAN, raster, I/Q moments and file indexing (IWRF, Rainbow, SMG1, Vaisala), Sigmet decompression, and a C DORADE parser. Existing `unfold`, `axisym`, `despeckle`, `gapfill` and `tormodel` were updated.
- Python wrappers fall back to numpy when a native routine is missing.
- Build scripts updated (`Makefile`, `CMakeLists.txt`, `build_windows_dll.sh`).

## Readers and exporters

- C DORADE parser and native DORADE reader (new); DORADE (LROSE) export updates.
- New readers: Sigmet (with native decompression), CINRAD, NEXRAD Level 3, NSSL lidar. `detect_format.py` was rewritten.
- CfRadial reader trimmed and sped up; per-sweep grouping.
- Updated readers: CfRadial, DORADE, NEXRAD Level 2, ODIM HDF5, UKMO.
- CfRadial writer extended (about 50 changed lines); DORADE and NEXRAD writers essentially unchanged.

## Analysis tools

- Dual-Doppler analysis and objective analysis (OBAN) with plots and CLI (`oban_cli.py`). These are original implementations written from published algorithms.
- VAD tools and plots, platform-motion correction, and tornado model updates.
- **Full only:** Wurman et al. (2021) aspect-ratio correction and Vgmax, fitted RMW per scan, RMW/Vp/Vgmax time series, ASCE 7 tornado wind-load tools (dialog and Chapter 27 module), and the OPAWS backend (see Licensing).

## Licensing and notices

- **OPAWS is no longer bundled.** The OPAWS and OBAN packages have no license text from any institution, so the source tree was removed from GURT.
  - The `edit/opaws_backend.py` bridge remains. It runs an OPAWS build you supply through `--opaws-dir` or `OPAWS_DIR`.
  - `tools/build_opaws.sh OPAWS_SOURCE_DIR [OUTDIR]` builds it from your own copy (Full only).
  - `THIRD_PARTY_NOTICES.md` states that nothing was copied from OPAWS.
- `THIRD_PARTY_NOTICES.md` now lists the published methods behind the new features (spectral dealiasing, unwrapping, phase coding, and others).
- New files carry SPDX headers. GURT remains GPL-2.0-only.

---

## Upgrade notes and known issues

1. **Rebuild the Windows DLL.** The shipped `libgurt/prebuilt/windows-x64/gurtii.dll` is stale (December 14) and lacks UVM and unwrap, so those fall back to numpy. Rebuild it with `libgurt/build_windows_dll.sh` in WSL (`pip install ziglang`; run `sed -i 's/\r$//'` on the script first). Then check that `gurt_native.has_uvm()` and `gurt_native.has_unwrap()` both return `True`.
2. **Phase coding is validated only on synthetic data** (SZ(8/64): first trip within 2 m/s on about 97–99% of gates; second trip within 3 m/s on about 93–97%). No real coded data has been tested. The TDWR files tried so far are not phase coded.
3. Not yet implemented: ground-clutter filtering ahead of the notch, three or more trips, IWRF `tx_phase_deg` reading, and SZ(12/64).
4. The interactive RHI viewer has been tested only on synthetic data and under a virtual display.
5. The folder and zip names still say `GURTv4`.
6. Citations in `THIRD_PARTY_NOTICES.md` (Cho 2005, ATC-363, Ghiglia & Pritt, Herraez) were written from memory. Check the page numbers before publishing.
7. **Full vs Lite:** Lite omits the Full-only items above and sets `GURT_LITE=1` behavior (vortex detection and axisymmetric tools disabled). If you want a release with no licensing questions, publish Lite.

---

*This comparison is against the v4 zip you supplied (`GURTV5/` folder, commit `fca8d55`, 2026-11-07). It is a file-level diff, so small behavior changes inside files that existed in v4 are summarized rather than listed.*
