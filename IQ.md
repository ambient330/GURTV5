# I/Q (time-series) files: the psiqii engine

GURT turns raw I/Q pulse data into radar moments, either one file at a time in the viewer (**File ▸ Open I/Q File
(Beta)…**) or in bulk from the command line (`gurt_cli.py iq`, or `GURT.exe iq` from the packaged build). The I/Q engine is called **psiqii** (**p**hase coding, **s**pectral processing, **i**/**q**, and **ii** for the second-generation libgurt that runs it). The code is in
`IQ_beta/`; `iq_cli.py` is the command-line front end. The feature is still marked Beta.

## What it reads

| `--format` | Files | Notes |
|---|---|---|
| `iwrf` | IWRF time series, `.iwrf_ts` (NCAR, DOW, COW, SPOL) | calibration can come from the file or an XML file |
| `rvpts` (`vaisala`, `rvp8`, `rvp9`, `tsarchive`) | Vaisala / SIGMET RVP8 and RVP900 time-series archives | RVP8 16-bit I/Q code table in `vaisalaIQ.py` |
| `radarkit` (`rkc`, `rkr`) | RadarKit `.rkc` / `.rkr` (RaXPol, PX-1000) | |
| `smg1` (`tdwr`) | TDWR SMG1 `.iq` | |
| `frxx` (`frxxiq`) | frxxIQ netCDF | |
| `auto` (default) | looks at each file and picks the reader | |

Every format is turned into the same thing: a stream of pulse blocks (complex H and V samples, angles, times, PRTs,
antenna-transition flags, sweep numbers). Files are read through a memory map one block at a time, so a file is never
held in memory as complex samples all at once.

## How the moments are made

All formats share one moment calculator (`IQ_beta/iq_moments.py`), which runs in libgurt on several threads and falls
back to numpy when the library is not available.

* **Dwell, not interpolation.** Each ray is a run of N consecutive pulses, and its moments come from the lag-0 and lag-1
  autocorrelations over those pulses (pulse-pair processing). The ray's azimuth and elevation are the circular mean of
  its pulses'. A ray never spans a gap in the pulse stream, an antenna transition or a sweep change. The leftover stub
  at the end of a run is kept as a short ray when it has at least N/2 pulses.
* **Dwell length** is given in pulses (default 32), in milliseconds (N = dwell / mean PRT), in degrees of antenna motion
  (the pulses the antenna needs to turn that far at its measured rate), or as `file` / 0 for the radar's own dwell
  (IWRF integration cycle; if the file has none, 0.5 degree).
* **Staggered PRT** is detected from the PRTs of the pulses. Rays then start on a short-PRT pulse and hold an even number
  of pulses, and the velocity is unfolded with the M:N stagger table (2:3, 3:4, 4:5). The Nyquist velocity is kept per
  ray.
* **Gaseous attenuation** is corrected by default (it depends on elevation, range and wavelength). Turn it off with
  `--no-atten` or in the dialog.
* **Calibration** (noise power, receiver gain, base reflectivity at 1 km, reflectivity and ZDR corrections, wavelength)
  comes from the file where the format carries it. For IWRF you can give a calibration XML (`DsRadarCalib` /
  `TsCalAuto_*.xml`, read by `read_cal_xml`) with `--cal` or in the dialog; it needs the noise, receiver gain and base
  dBZ at 1 km for the H channel.
* **Velocity sign** follows the file's convention; `--invert-vel` flips it.

## Products

The default field names are in the second column. Products marked dual-pol need H and V data.

| Product key | Field | What |
|---|---|---|
| `dbz_h` | `DBZHC` | reflectivity, H (on by default in the dialog) |
| `dbz_v` | `DBZVC` | reflectivity, V (dual-pol) |
| `vel` | `VEL` | velocity (on by default in the dialog) |
| `width` | `WIDTH` | spectrum width |
| `snr_h`, `snr_v` | `SNRHC`, `SNRVC` | signal-to-noise ratio |
| `dbm_h`, `dbm_v` | `DBMHC`, `DBMVC` | received power |
| `ncp` | `NCP` | normalized coherent power, \|R1\| / R0 |
| `zdr` | `ZDR` | differential reflectivity (dual-pol) |
| `phidp` | `PHIDP` | differential phase (dual-pol) |
| `rhohv` | `RHOHV` | correlation coefficient (dual-pol) |

Fields come out with the names above, so the GURT recipes and the color tables work on them unchanged. The dialog lets
you edit each output name, and on the command line `NAME=OUT` renames (`--products DBZHC=DBZ,VEL`).

## In the viewer

**File ▸ Open I/Q File (Beta)…** opens a dialog with:

* **I/Q file** and **Format** (`auto` unless a file is misdetected).
* **Pulse-pair dwell** with units pulses, ms or deg. Changing the unit fills in that unit's default (32 pulses, 0.5 deg,
  25 ms); 0 means the radar's own dwell.
* **Skip antenna-transition pulses** (on) and **Gaseous attenuation correction** (on).
* **Step through this folder's I/Q files (← / →)**: after the first file, the usual previous and next file controls and
  the Left and Right keys walk the other I/Q files of the same folder and scan type, with the same products, dwell and
  calibration. The next file is processed in the background while you look at the current one, and the one after it is
  read into the operating system's file cache.
* **Calibration XML** (IWRF, optional) with Browse and Clear.
* **Products to render**, with an editable output name for each.

**Render** computes the moments and opens the result like any other radar file, so every GURT tool works on it. The
window title shows the file name and `[I/Q Beta]`.

## From the command line

```
GURT.exe iq D:\TDWR_IQ -o out                              every I/Q file of a folder, one CfRadial file each
GURT.exe iq "D:\cow2\*.iwrf_ts" -o out --dorade            DORADE sweep files instead
GURT.exe iq D:\cow2 -o out --continuous                    all files as one stream of pulses, new sweep at 0 deg
GURT.exe iq D:\cow2 -o out --continuous --az-cut 135       new sweep at 135 deg
GURT.exe iq D:\scans -o out --format rkc --dwell 1deg -j 4
GURT.exe iq D:\scans --info                                list what the files contain, write nothing
```

From source, use `python gurt_cli.py iq ...`. The options:

| Option | Meaning |
|---|---|
| `paths` | I/Q files, folders, wildcards |
| `-o`, `--output` | output folder (default `./gurt_out`) |
| `--format` | input format, see the table at the top (default `auto`) |
| `-r`, `--recursive` | include sub-folders of a folder |
| `-j N`, `--jobs` | files converted at the same time (not with `--continuous`) |
| `--info` | only list what the files contain |
| `-v` | one line per file instead of a counter |
| `--continuous` | treat all files as one stream of pulses in time order, ignoring file borders and sweep numbers |
| `--az-cut DEG` (`--split-az`) | azimuth where a new sweep starts (default 0 with `--continuous`; without it every file is cut there on its own) |
| `--min-sweep-rays N` | leave out sweeps with fewer than N rays, e.g. the partial ones at both ends |
| `--skip-transition` | leave out pulses flagged as antenna transition |
| `--dwell N` | ray length: pulses (`32`, the default), milliseconds (`50ms`), degrees (`0.5deg`) or `file` |
| `--products LIST` | comma list such as `DBZHC,VEL,WIDTH`; `NAME=OUT` renames; `all`; default is everything the file allows |
| `--cal XML` | calibration file for IWRF |
| `--no-atten` | no gaseous attenuation correction |
| `--invert-vel` | flip the sign of the velocity |
| `--dorade` | write DORADE sweep files instead of CfRadial |
| `--rotate DEG` | add DEG to every azimuth; `--az-cut` then means the rotated azimuth |
| `--lat`, `--lon`, `--alt` | radar position, if the file has none or it is wrong (longitude east positive, altitude in meters) |
| `--name NAME` | radar name |

### Continuous mode

With `--continuous` the files are one stream of pulses in time order. A dwell may start in one file and end in the next. A
new sweep starts at the pulse where the azimuth crosses `--az-cut`, in either direction (after a cut, the antenna must
get 2 degrees from the cut before the next one counts). Besides the cut, a sweep also ends:

* at a hole in the data in which the antenna turned more than 90 degrees, or any hole longer than 30 s, because it cannot
  be told whether the antenna passed the cut;
* when the gate spacing, the first gate or the scan type (PPI or RHI) changes;
* when its pulses no longer fit in the memory limit (an antenna that is not turning).

The PRT, the calibration or the number of gates may change within a sweep: those pulses get their own rays, because a
dwell cannot span two PRTs. RHI files have no azimuth to cut at and keep the sweeps of the file. Only the pulses of the
sweep being built are held in memory. Radar properties a file lacks (for example a DOW transition file without a
radar-info packet) are taken from the other files of the stream.

## From a script

```python
from IQ_beta import load_iq_volume, compute_moments, open_iq_source

vol, warnings = load_iq_volume("file.iwrf_ts", {"dbz_h": "DBZHC", "vel": "VEL"})   # products: key -> field name
```

`load_iq_volume` gives a volume that the rest of GURT handles like any loaded file, with no Tk needed.
`open_iq_source(path)` gives the pulse stream (`src.meta`, `src.blocks()`), and `compute_moments(src, dwell=32,
dwell_units="pulses")` the sweeps.

## Not wired in yet

`IQ_beta/clutter_filter.py` (and `IQ_beta/qc/`) holds a ground-clutter filter that fits a global polynomial to the I/Q
time series and subtracts it (Hubbert et al. 2025, "A New Paradigm for Automated Ground Clutter Removal: Global
Regression Filtering"; Python version by Vitor Goede). It is not used by the dialog or the command line yet, so the
moments above are computed without clutter filtering. `IQ_beta/calcIQ.py` is the earlier RVP8 calculator, kept for
reference.

## Tests

`tests/test_iq_files.py` and `tests/test_iq_stream.py` build small made-up pulse files and check the readers, the dwell
and sweep logic, continuous mode and the `iq` command: `python tests/test_iq_files.py`.

## Velocity dealiasing: table, UVM and the 2-D correction

Staggered-PRT data gives two velocity estimates per gate, one from the short and one from the long PRT, each known only modulo its own Nyquist interval. GURT unfolds them in one of two ways:

| `--dealias` | method |
|---|---|
| `table` (default) | The M:N look-up table (2:3, 3:4, 4:5) of the original code. |
| `uvm` | **Unfolded-velocity matching** (Trunk & Brockett 1993; Cho 2005 JTECH; Cho 2010 ATC-363 section 3.3.3.14). Every velocity each estimate could stand for up to `--uvm-vmax` is listed; the window of two entries that agree best (smallest weighted median absolute deviation, weights = pulse-pair coherence) is the answer, and the velocity is taken from the estimate with the larger weight. |

`--uvm-vmax M/S` defaults to the extended Nyquist velocity of the PRT ratio (50 m/s for 2:3 at 10 cm / 1 ms). **Two PRTs cannot tell candidates apart beyond that range**, so UVM on a staggered pair mostly gains in noise robustness (it chooses by how well the two agree instead of rounding an interval); the range itself only grows with three or more PRIs. The same routine is available for that case as `gurt_native.uvm(vel[..., m], va[m], weights, vmax, window, dev_lim, pick)` / C `gurt_uvm_batch`, for up to 16 estimates per gate.

`--fdc` runs the **2-D false-dealias correction** on the finished velocity sweep: each gate is compared with the weighted median of the 3-ray x 5-gate window around it (weights = NCP when it is a product); when it differs by more than the Nyquist velocity, the fold nearest the median is chosen (`gurt_native.fdc`, C `gurt_fdc`). It repairs scattered wrong folds, not whole wrong regions.

### `--dealias unwrap` and the `unwrap` recipe step (single-PRT data)

`iq --dealias unwrap` writes the result to a **new field, `VG`** (`--unwrap-name NAME` changes it) and keeps the original velocity field; `--fdc` then works on `VG`.

With one PRT there is only one velocity estimate per gate, so there is nothing for UVM to compare; the aliasing has to be resolved from the spatial continuity of the sweep. `--dealias unwrap` (and the `unwrap` recipe step, for existing CfRadial/DORADE files) does that globally: gates are unfolded in order of **reliability**, starting from the best gate and always taking the most reliable gate next to the region already done, each against the quality-weighted mean of its unfolded neighbors. Reliability is the quality (NCP, or SQI/SNR via the recipe step) divided by `1 + 10 R`, where R is the local roughness of the wrapped field. Noisy or rough gates are therefore decided last, from what the good data around them says, and a wrong fold in noise cannot spread through good data the way it can with ray-by-ray or region-growing unfolding. Gates below `min_quality` (0.3) take no part in the unfolding. With `fill` (default 2 passes) each of them is then given the whole-fold shift that brings it nearest the median of the unfolded gates around it (5 rays x 7 gates, at least 5), so noisy gates inside strong flow (NCP is low in a vortex core) are not left folded. Their values change only by whole folds, and they never steer the unfolding; `fill: 0` leaves them as measured. A noisy gate gets a fold that fits its surroundings whether or not its velocity is meaningful, so mask on NCP/SNR if you do not want such gates shown.

Limits: separate (disconnected) regions cannot be tied to each other, so each is shifted by whole folds until its median is within +-Nyquist; an isolated storm that is truly more than a fold away from zero can come out one fold off. Tiny isolated regions keep their measured fold. On two TDWR sweeps (518 us PRT, 25.7 m/s Nyquist) it agreed with a reference two-dimensional phase unwrapper on 99.4-99.9% of gates and left far fewer fold discontinuities than the region-growing `unfold`; there is no ground truth for these files.

The core is `gurt_unwrap` in libgurt (`gurt_native.unwrap`); a numpy version is used when the library lacks it.

Not implemented: the cross-spectrum method of Zakia & Suksmono (2016), which only applies to alternating H/V transmission, and spectral clutter filtering of the split sequences.

The Windows library `gurtii.dll` shipped in `libgurt/prebuilt` predates UVM; GURT detects this and does the work in numpy (same results, slower). Rebuild it with `libgurt/build_windows_dll.sh` (needs `pip install ziglang`) to get the native version.


## Phase-coded data: separating first and second trip echoes

For radars that transmit a phase code (range-ambiguity mitigation), `iq --phase-code` decodes two overlaid trips.
Two trips only; the code must be known.

    gurt_cli.py iq tdwr_coded.iq --phase-code sz8_64 -o out
    gurt_cli.py iq tdwr_coded.iq --phase-code random:7 --code-offset 12 --code-sign -1
    gurt_cli.py iq file.iq --phase-code file:tx_phase_deg.npy            # recorded transmit phases, degrees

* **Codes.** `szN_M` (SZ(8/64) is `sz8_64`; Sachidananda & Zrnic 1999), `random[:SEED]` (a periodic 64-pulse random
  code; Cho 2003 processing) or `file:PATH` (one transmit phase in degrees per pulse, `.npy` or text, repeated if
  shorter than the data).  IWRF `tx_phase_deg` is not read yet: export it to a file if you need it.
* **Dwell** becomes the code length (64 pulses).  `--code-offset` is the code index of the first pulse of the file and
  `--code-sign` the sign of the recorded phase; both default to `auto`, which searches for the combination that makes
  the first trip coherent and prints the result as a note (with a warning if the answer is not clear-cut, i.e. the data
  are probably not coded this way).  For SZ(8/64) offsets 8 apart are equivalent.
* **Output.** The usual fields (`DBZ`, `VEL`, `WIDTH`, `SNR`) hold the first trip.  The second trip is written as
  `DBZ2`, `VEL2`, `WIDTH2`, `SNR2`; `TRIP` is the trip that was stronger (1 or 2).  Gate g of a second-trip field is
  the echo from range(g) + c*PRT/2 (`info["phase_code"]["second_trip_offset_m"]`); DBZ2 is calibrated at that range.
  With `--products all` they come along; otherwise name them (`--products vel,vel_2`).
* **SZ decoder** (`IQ_beta/phasecode.py::sz_decode`): cohere the first trip, von Hann window, compare the widths of
  both cohered series to choose the stronger trip, notch of width 1-2n/M centered on its mean velocity, power ratio and
  subtraction (below 25 dB), recohere the weak trip and take its velocity from R(1), spectral deconvolution of the
  notch/code for its width.  `random_decode` follows Cho's twelve steps (Hildebrand-Sekhon noise floor, adaptive notch).
* **Tested on made-up data only** (`tests/test_phasecode.py`): two Gaussian trips, 10-30 dB power ratio, 3 m/s
  widths.  SZ(8/64): first trip within 2 m/s on 97-99 % of gates, second trip within 3 m/s on 93-97 %, 0.5 degree rms
  phase noise tolerated.  Random code: second trip about 83 % at these ratios.  No coded radar data was available.
* **Not done:** ground-clutter filtering ahead of the notch, three or more trips, the low-PRF companion scan SZ needs
  for censoring (Cho 2003), range-folded gates beyond what the file holds, and the weak-trip width is only as good as the
  deconvolution (the weak-trip width of random codes is rough).  The deconvolution is done on amplitude spectra as in the paper's step 16.
* Needs the numpy path only (no libgurt change), so it works with the shipped libraries.
