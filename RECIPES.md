# GURT recipes (command-line batch processing)

A recipe is a small JSON file listing editing steps. GURT can record one while you work
(**Recipe** menu), and `gurt_cli.py` replays it over a whole folder with no GUI, so it also
runs over SSH or on a cluster.

```bash
python gurt_cli.py ops                                  # list steps and their parameters
python gurt_cli.py init my_recipe.json                  # write an example recipe
python gurt_cli.py validate my_recipe.json
python gurt_cli.py run my_recipe.json /data/in -o /data/out --dry-run
python gurt_cli.py run my_recipe.json /data/in -o /data/out -j 4 --log run.json
```

While a run is going you get a single `[12/90]` counter that updates in place; files that fail still get their own
line. Add `-v` to print a line per file instead. Ctrl+C stops the run (also the tormodel `--folder` scan): files that
were already written stay, the summary says how many volumes were done, and the exit status is 130. A file that is
already being processed finishes first. The same counter and Ctrl+C work in the in-app command prompt.

Needs numpy, netCDF4 and numba (Tk and vispy are **not**
needed). If libgurt is built (`libgurt/README.md`) the despeckle / deglitch / gap-fill steps use
it; `GURT_NO_NATIVE=1` forces the Python versions (identical results, slower).

Worked examples with notes are in [`examples/README.md`](examples/README.md).

## Recording from the GUI

1. Keep **Recipe → Record applied steps** ticked.
2. Apply tools as usual. Recorded so far: **Despeckle**, **Unfold** and **Offset and Scale Product** (when applied to *All sweeps*), **GateFilter** (scope
   *volume*) and **Smoothed velocity magnitude**.
3. **Recipe → Show recipe… / Remove last step / Clear recipe**, then **Save recipe…**.

Brush strokes and boundary edits are hand-drawn on one sweep, so they are not recorded.

See `examples/ve_cleanup.json` for a worked example (gate-filter VE on DBMHC < -100, copy to
VE-edit, despeckle, deglitch, write CfRadial).

## Format

```json
{
  "gurt_recipe": 1,
  "input":  {"glob": "*", "recursive": false},
  "steps": [
    {"op": "despeckle", "field": "VE", "radius": 2, "min_good": 12, "max_pass": 3, "out": "VE-edit"},
    {"op": "deglitch",  "field": "VE-edit", "radius": 2, "thresh": 15.0, "gapfill": true},
    {"op": "smooth_velmag", "field": "VE-edit", "length_m": 200, "out": "VMAG"}
  ],
  "output": {"format": "cfradial"}
}
```

* Each step runs on every PPI sweep that has `field` (RHI sweeps are skipped). A step whose
  field exists in no sweep stops that file with an error.
* `out` is the result field. Leave it out to overwrite `field` in memory. The input files are
  never modified; results are written as CfRadial into the `-o` folder (never into the input
  file itself).
* Steps run in order, so later steps can read earlier results (`VE-edit` above).
* `"output"` can also write DORADE sweepfiles (one `swp.*` file per sweep):
  `{"format": "dorade", "compat": "dreader", "fields": ["VE", "VE-edit"]}` (`fields` optional = every field in the file, including the ones your steps created, such as `VADJ` and `VG_ADJ`; a `"*"` in the list stands for every field not already named, e.g. `["VADJ", "VG_ADJ", "*"]`;
  `compat` `standard` or `dreader`, see below). See `examples/ve_cleanup_dorade.json`.
* The output file's `history` attribute records the recipe that produced it.
* `.yaml` recipes work too if PyYAML is installed.
* Any step may carry a `"note"` string (ignored by the runner) to document the recipe.
* Deglitch takes the Nyquist velocity from the file; set `"nyquist": 26.3` to override it.

| op | what it does | key parameters (defaults) |
|---|---|---|
| `despeckle` | DREADER iterative despeckle | `radius` 2, `min_good` 10, `max_pass` 0 (until stable), `wrap` true |
| `deglitch` (GUI: Edit ▸ Deglitch, recorded when applied to all sweeps) | DREADER deglitch (fold toward local median by 2×Nyquist) | `radius` 2, `thresh` 15, `max_pass` 0, `delete_bad` true, `nyquist`, `gapfill` false, `gapfill_n_neighbors` 3, `gapfill_method` median, `gapfill_n_passes` 5 |
| `unfold` | DREADER unfold/dealias: along-ray median reference, steps of 2×Nyquist | `radius` 2, `thresh` 0.8 (fraction of Nyquist), `nyquist` (from file), `reference` `none` or `previous_sweep`, `az_tol` 0.5, `fixed_angle_tol` 10 |
| `gapfill` | fill masked gates from nearest good gates along the ray (use `fill_nan` for a neighborhood in both directions) | `n_neighbors` 3, `method` median, `n_passes` 5 |
| `fill_nan` | fill empty gates with the median / mean of the valid gates around them, in two dimensions (the Gap Fill brush's *Fill NaN / empty gates with neighborhood estimate* option, for the whole sweep) | `radius` 1 (1 = 3x3 box), `min_neighbors` 2, `method` median, `n_passes` 1, `wrap` true |
| `smooth_velmag` | smoothed \|V\| | `length_m` 200, `min_frac` 0.5 |
| `gatefilter` | mask gates of `field` where the `by` field meets a condition (like Edit ▸ GateFilter) | `field`, `by`, `condition` (`<` `<=` `>` `>=` `==` `!=` `between` `outside` `nan`), `value`, `value2`, `out` |
| `vortex_adjust` | `VADJ` (velocity x the aspect-ratio correction, signed) and `VG_ADJ` (ground-relative: VADJ plus the cross-beam part of the vortex motion, signed; or the Wurman 2021 Vgmax magnitude) around each tracked vortex center, from a GURT detections CSV. See below. | `field`, `track` (CSV path), `out` VADJ, `out_ground` VG_ADJ (null = skip), `factor` `w21` or `dreader`, `beamwidth` 1.0, `half_km` 1.5, `fit_radius_km` 1.0, `track_id`, `time_tol_s` 90, `window` `box` or `sweep`, `taper_km` 3, `vg_method` `alexander` or `w21`, `height_alpha` 0, `height_floor_m` 100 |
| `header_value` | change one header value without touching the data, like solo3's `header-value <name> is <real>`. No `field` needed. See below. | `name`, `value`, `sweeps` (e.g. `"1-3,5"`, default all) |
| `scale` (GUI: Edit ▸ Offset and Scale Product, recorded when applied to all sweeps) | `new = old × scale + offset` on every gate of `field`. `scale` -1 with `offset` 0 flips the sign of a velocity field (e.g. an already dealiased `VE-edit` whose sign is reversed). Masked gates stay masked. See `examples/flip_sign.json`. | `field`, `scale` 1, `offset` 0, `out` |
| `vorticity` | Inferred vertical vorticity (1/s) of one sweep from a dealiased Doppler velocity field: 2 × the velocity difference across the beam over a cross-beam baseline of `baseline_m` meters (the number of rays either side follows the range, so the baseline is constant). Written to `VORT` unless `out` is set. It is an estimate: exact for a solid-body vortex at the gate's own range, it assumes a roughly round vortex, and it depends on the baseline (short is noisy, long smooths a small tornado). A gate is blank where either of its two velocities is missing or, on a sector scan, where the baseline passes the edge. `min_range_km` / `max_range_km` blank gates outside that band; `max_abs` blanks gates whose magnitude is larger. Run `unfold` or `unwrap` first. See `examples/vorticity.json`. | `field`, `out` `VORT`, `baseline_m` 50, `min_range_km` 0, `max_range_km`, `max_abs` |
| `kdp` | specific differential phase `KDP` (deg/km) from a differential phase field, by the Wang and Chandrasekar (2009) method: the complex phase exp(j·PHIDP) is fitted with an adaptive cubic smoothing spline and differentiated, so wrapped phase needs no unfolding. Rain cells come from the phase coherence (and `rhohv` when given); gates outside them get no KDP. See *KDP* below and `examples/kdp.json`. | `field` (PHIDP, degrees), `rhohv` (field name), `out` (KDP), `lam` 1.1, `lam_rough` 0.1, `adaptive` true, `mask` true, `unambiguous_deg` 360, `units` deg, `dispersion_gates` 5, `dispersion_thresh` 0.98, `good_gates` 5, `bad_gates` 3, `rhohv_thresh` 0.9, `min_gates` 8, `kdp_floor` 0.1, `kdp_min` -10, `kdp_max` 40 (null = no limit), plus the smoothing options listed under *KDP* (`method`, `pre_smooth_gates`, `kdp_smooth_gates`, `kdp_smooth_rays`, `lsf_*`, `dbz`, `min_dbz`, `max_range_km`) |
| `azjitter` | azimuth jiggle correction, as `gurt_cli.py azjitter --apply` (see *Azimuth jiggle between sweeps*). `sweeps` mode finds the shift that makes adjacent clockwise and counter-clockwise sweeps agree and adds it to clockwise sweeps, subtracts it from counter-clockwise ones; `rays` mode estimates a per-ray error in each sweep (all sweeps turning the same way). `regrid` decides how the fields follow the corrected azimuths: `true` blends the two nearest rays (smooths, and widens holes a little), `"nearest"` copies the nearest ray (nothing is invented or smoothed), `false` only moves the stored azimuths and leaves every field untouched. The command line has `--nearest` and `--no-regrid` for the same. To limit where the per-ray or per-scan correction is applied (for example to leave a patch of ground clutter alone, which does not wobble the way the weather does), use `apply_min_km`, `apply_max_km` and `skip_km` (a list of `[from_km, to_km]` pairs, e.g. `[[12, 15]]`) in the recipe, or `--apply-min-range`, `--apply-max-range` and `--skip-range KM1 KM2` (repeatable) on the command line: the gates outside keep the recorded values. This needs the fields resampled, so not with `regrid` false / `--no-regrid`. `min_range_km` / `max_range_km` (`--min-range` / `--max-range`) are different: they only choose which ranges the error is *estimated* from. With `nearest`, a shift of less than half a ray spacing changes nothing (the nearest ray is still the same ray). The estimated shift is reported in the step statistics. See `examples/azjitter.json`. `sweeps` mode compares the sweeps of one volume, so it does nothing useful on one-sweep files (such as DORADE sweepfiles that each form their own volume): estimate the shift over the folder with `gurt_cli.py azjitter` and give it as `shift`, or use `rays` mode. | `mode` (`sweeps`), `field` (first reflectivity field), `shift` (null = estimate), `max_shift` 1.0, `step` 0.05, `min_range_km` 1, `max_range_km`, and for `rays` mode `iterations` 6, `max_shift_rays` 0.5, `smooth` 0, `regrid` true |
| `qc` | one-step automatic quality control with a report. Deletes gates where RHOHV < `rhohv_min` (0.7: clutter, birds, insects, noise), SQI/NCP < `sqi_min` (0.3), SNR < `snr_min` (0 dB), optionally reflectivity < `dbz_min` or ZDR outside `zdr_min`..`zdr_max`; `null` turns a criterion off and a criterion whose field is missing is skipped and reported. All flags come from the original data; then `despeckle` removes the isolated gates left and the combined mask is deleted from every field (or only `fields`). The counts per criterion are in the run log. See `examples/qc.json`. | `rhohv_min` 0.7, `sqi_min` 0.3, `snr_min` 0, `despeckle` true, `fields`, `rhohv`/`sqi`/`snr`/`dbz`/`zdr` (field names) |
| `clutter_smart` | ground-clutter removal that looks at the gates around each candidate, so weather on the zero isodop is kept. Candidates are gates with abs(velocity) <= `vel_max` and reflectivity >= `dbz_min`. Single polarization: the surrounding moving gates are fitted with a plane and extrapolated to the candidate; if that predicts a velocity within `pred_tol` of zero and the fit changes by at least `min_span` across the window, the gate sits on a real zero crossing (an isodop) and is kept, otherwise it is deleted; a flat near-zero field is judged by reflectivity texture (`tdbz_max`), echo rougher than `tdbz_veto` is never kept, and a gate is only deleted when at least `min_density` of the gates around it are candidates too (clutter comes in patches; lone near-zero gates are weather). Larger fit windows are tried when the small one has too few moving gates, and `undecided` (`texture`, `keep`, `delete`) settles what is left. With a RHOHV field, the mean RHOHV around the gate decides: >= `rhohv_met` keep, <= `rhohv_clutter` delete, in between the velocity test. `suffix` (e.g. `"_F"`) writes new fields and keeps the originals. See `examples/clutter_smart.json`. | `vel_max` 1, `dbz_min` 10, `windows` [[9,15],[21,41]], `min_fit` 12, `pred_tol` 1, `min_span` 4, `undecided` texture, `tdbz_max` 40, `tdbz_veto` 90, `min_density` 0.3, `rhohv_met` 0.95, `rhohv_clutter` 0.9, `suffix`, `fields` |
| `unwrap` | global dealiasing of a velocity field: gates are unfolded in order of reliability (most reliable first, noise last), so one wrong fold cannot spread through good data. `quality` (default NCP/SQI), `quality_range`, `min_quality` (0.3), `wrap`, `anchor`, `nyquist`; see `examples/unwrap.json` |
| `overlap` | deal with a sweep that turns more than 360 degrees ("ray doubling": the last rays lie over the first ones in azimuth). The overlapping rays are separate looks at the same azimuths, not copies. `first` keeps the first 360 degrees of rotation, `last` keeps the last 360, `split` keeps the first 360 and puts the surplus rays into a sweep of their own after it, so nothing is lost. Sweeps that turn 360 degrees or less are left alone. See `examples/overlap.json`. | `mode` (`first`), `margin_deg` 0 |
| `attenuation` | correct `field` (reflectivity, dBZ) and optionally `zdr` for rain attenuation and differential attenuation using the differential phase, after Bringi et al. (2001) and Park et al. (2005). See *Attenuation correction* below and `examples/attenuation.json`. | `field` (ZH), `phidp` (PHIDP, degrees), `zdr`, `rhohv`, `kdp`, `out` (`<field>_AC`), `out_zdr` (`<zdr>_AC`), `pia_out`, `alpha_out`, `gamma_out`, `method` (`self_consistent`/`zphi`/`kdp`), `band` (X/C/S), `alpha`, `alpha_min`, `alpha_max`, `n_alpha` 40, `b`, `gamma`, `d`, `alpha_dp`, `zdr_p` 0, `zdr_q` 0, `min_dphi_deg` 5, `min_dbz` 10, `phidp_smooth_km` 1, `end_km` 1 (or `phidp_smooth_gates` / `end_gates`), `smooth_rays` 5, `weak_pia_db` 3, `max_pia_db` 30, `carry` true, `despeckle` true, `despeckle_radius` 2, `despeckle_min_good` 10, `despeckle_max_pass` 0, `unambiguous_deg` 360, `units` deg, and the rain-cell settings of `kdp` |
| `copy` | copy a field under a new name | `field`, `out` |
| `drop` | remove fields from the output | `fields` (list) |

Exit status is 1 if any file failed, so scripts can check it. Failed files are reported and the
rest still run.

## header_value (solo3 `header-value`)

solo3 has `header-value cell-spacing is 156.7 meters`; the recipe version is

```json
{"op": "header_value", "name": "cell-spacing", "value": 156.7}
```

`name` takes the solo3 spelling with `-` or `_`. Values use solo3's units:

| name | unit | effect |
|---|---|---|
| `cell-spacing` | m | gate ranges become `first_range + i * value`; the data arrays are not touched |
| `range-to-first-cell` | m | every gate range moves by the same amount (spacing unchanged) |
| `nyquist-velocity` | m/s | the stored Nyquist velocity (volume and sweeps); does **not** refold velocities |
| `fixed-angle` | deg | the sweep's nominal elevation (PPI) or azimuth (RHI) |
| `elevation-angle` | deg | every ray's elevation is set to the value |
| `corr-elevation` / `corr-azimuth` | deg | add an offset to every ray's elevation / azimuth (azimuth wraps at 360) |
| `diddle-elevation` | - | every elevation `e` becomes `180 - e` (the value is ignored, give 0) |
| `latitude`, `longitude` | deg | radar position (whole volume) |
| `altitude` | km | radar altitude above mean sea level, **kilometers** as in solo3 (stored as meters) |

`sweeps` limits the sweep-level values to some sweeps (counted from 1); latitude, longitude and altitude belong to the volume. Steps run in order, so put `header_value` before steps that depend on it (`remove_ring` uses the ranges). Changing `cell-spacing` re-labels the gates; it does not resample. Use it to correct a header that is wrong, not to change resolution. Not carried over from solo3: `scan-mode`, `ipp1`, `ipp2`, `rotation-angle`, `tilt-angle`, `agl-altitude`, `msl-into-agl-corr` (GURT keeps none of them per ray or volume).

## Unfold: neighboring rays, shear-aware, protected vortices

Plain Bargen-Brown only looks back along the ray, so one wrong fold runs down the whole ray, and the first gates of a ray have no reference. Three options on `unfold`, all off by default (they use the Python unfolder, not libgurt):

- `az_rays: N` adds the same-range gates (±1 gate) of the previous N rays to the reference. Start with 2. It also gives gates with no along-ray reference one.
- `shear_aware: true` (needs `az_rays` ≥ 1) leaves a gate alone if it is within `thresh × Nyquist` of the along-ray median **or** of the azimuthal median, so a real couplet edge that is continuous in one direction is not treated as an alias. Only gates that fit neither are unfolded.
- `protect_track: "vortex_detections.csv"` (with `protect_km`, default 1.5, and optional `protect_track_id`, `time_tol_s`) never changes gates within `protect_km` of the tracked vortex on that sweep. Matching works as in `vortex_adjust`. Protected gates still serve as reference for their neighbors. Use it where the data is already unfolded: a gate inside the window that really is aliased stays aliased.

The viewer's Unfold dialog has the same settings (its protect option uses the current Vortex-tracking detections and is not recorded in the recipe). On synthetic folded data `az_rays` removes the error propagation completely; on a synthetic tornado-sized couplet, protection is what prevents wrong folds and `shear_aware` helps only partly. Check the result on your own data before trusting it.

## region_edit: edits confined to a place on the sweep

`region_edit` applies an edit only to the gates inside a disc or polygon, given in km east / north of the radar. Gates
are chosen by position, so the same step replays on any sweep or volume from the same radar location. Boundary edits
drawn in the viewer (delete, unfold) and fixes accepted from *Suggest fixes* are recorded as `region_edit` steps.

```json
{"op": "region_edit", "field": "VEL", "mode": "unfold_regions", "nyquist": 30.8,
 "region": {"disc": [6.0, -1.3, 2.0]}, "sweeps": "1-3"}
```

| `mode` | what it does inside the region |
|---|---|
| `delete` | mask the gates |
| `unfold_center` | fold toward `center` by multiples of 2 x `nyquist` (what the Unfold brush does) |
| `unfold_local` | the Bargen-Brown sweep unfolder (`radius`, `thresh`); its changes are kept only inside the region |
| `unfold_regions` | the neighbor-region unfolder (below); `jump`, `max_fold`, `min_support`, `min_region` |
| `despeckle_local` | the despeckle filter (`radius`, `min_good`), kept only inside the region |

`region` is `{"disc": [x_km, y_km, r_km]}` or `{"polygon": [[x_km, y_km], ...]}`; `sweeps` (e.g. `"1-3,5"`) limits the
sweeps and defaults to all. `nyquist` defaults to the file's value for the unfold modes.

### Neighbor-region unfolding (`unfold_regions`)

The Bargen-Brown unfolder walks along each ray, comparing a gate with gates it has already corrected, so one wrong
correction is carried down the rest of the ray. `unfold_regions` never follows a ray; it works on touching gates
(the four neighbors: in and out along the ray, and the rays either side):

1. Touching gates whose velocities differ by less than `jump` x Nyquist (default 1) are joined into regions of
   continuous velocity. A fold shows as a seam of jumps near 2 x Nyquist between two regions.
2. Each seam votes for how many 2 x Nyquist steps would join its two regions (the most common answer across the
   touching pairs), weighted by the number of pairs.
3. The largest region is taken as correct, and the others are settled strongest seam first. A region needing more
   than `max_fold` steps (default 1), or touching its neighbors by only a few gates, is left alone.
4. A region is changed only if, afterwards, at least `min_support` (default 0.7) of the touching pairs around it
   agree. Regions smaller than `min_region` gates (default 4) are never changed.

What to expect: coherent folded areas are fixed whatever their size, including across the 359-to-0 degree seam and
with holes in the data. Isolated wild gates are not touched (use despeckle / deglitch), and two situations are left
alone because the data cannot say: a fold area larger than the correct area around it, and adjacent gates that truly
differ by more than the Nyquist velocity (steep shear, e.g. a tornado core at a low Nyquist velocity). Give such a
sweep a reference with the ordinary `unfold` step (`reference` previous_sweep or wind).

## unfold_regions: whole-sweep neighbor-region unfolding

```json
{"op": "unfold_regions", "field": "V1", "out": "V1_UF", "nyquist": 19.7, "jump": 0.08, "min_region": 1,
 "min_support": 0.6, "passes": 3, "valid_from": "VE", "pass_field": "V1_UFP"}
```

Touching gates (4 neighbors, azimuth wrap on full circles) whose velocities differ by less than `jump` x Nyquist
form a region; seams between regions vote for the fold step; regions are settled outward from the largest.

- `passes`: pass p may move a region by up to p x `max_fold` steps (2 x Nyquist each), so pass 2 takes the double
  folds and pass 3 the triple folds. Gates changed in an earlier pass are remembered and are never changed again;
  later passes still judge other regions against them. `pass_field` stores the pass that changed each gate (0 = untouched).
- `valid_from`: a field whose mask is used as the signal mask (raw dual-PRF velocities such as V1 are valid everywhere,
  noise included). Only the mask is used, never its values. Output is masked where that field is masked.
- `jump` matters on noisy data: a few leaky pairs at a fold boundary can join folded and unfolded zones into one
  region (single linkage). A strict `jump` (0.05-0.1 on DOW V1) keeps zones apart; the seam vote does the real work.
  Too loose (0.12+ on the DOW3 test sweep) collapsed it into one region and nothing was unfolded.
- DORADE field names are cut to 8 characters; keep `out` / `pass_field` short.

## vortex_adjust (VADJ / VG_ADJ)

Run the vortex tracker in the GUI, then **Save CSV** in the results window. That CSV is the `track` input. For each
sweep the step finds that sweep's entry (same file name and sweep number; otherwise the nearest entry in time at
the same elevation, within `time_tol_s`, using its latitude / longitude), then:

1. measures the couplet in `field` the way the axisymmetric patch does (extreme inbound / outbound gates inside
   `fit_radius_km` of the center; diameter = their separation);
2. computes the aspect factor from that diameter, `beamwidth` and the range (`w21` = Wurman 2021, capped 1.086;
   `dreader` = DREADER's, capped 1.14);
3. writes `VADJ` = velocity x factor and `VG_ADJ`. With `vg_method` `alexander` (default) it is signed:
   VADJ + Vp sin(direction - beam azimuth) x min(1, |VADJ| / Vda), the cross-beam part of the vortex motion (Alexander
   2010, eq. 3.11; the axisymmetric patch's "Ground" convention). With `w21` it is the Wurman 2021 magnitude
   |VADJ| + Vp (1 - |cos theta|) x min(1, |VADJ| / Vda),
   with Vp and the motion direction taken from the CSV (TransSpeed / TransDirect). If a track has 4 or more rows but
   no motion recorded (all zeros, as older CSVs have), the step works it out from the row positions and times.

`track` can be a full path; a relative one is looked for next to the recipe file first, then in the folder you run the command from. If the input folder holds other files (a `desktop.ini`, say), set `"input": {"glob": "*.nc"}` so they are not tried.

`window` `box` (default) fills only gates within `half_km` of the center and masks the rest. `window` `sweep` keeps every gate: the correction is full inside `half_km` and fades linearly to nothing over `taper_km`, so the far field equals the plain velocity (`VADJ` = V, `VG_ADJ` = V with `alexander`, |V| with `w21`); sweeps with no track entry then also get the plain velocity instead of empty fields.

In `box` mode only gates within `half_km` of the center are filled; everything else is masked. Sweeps with no matching entry get
empty fields, so every sweep ends up with the same field list (useful for DORADE). Run it on velocity that is
already dealiased and despeckled. Both values are at beam height unless you set `height_alpha`.

**Height scale.** `height_alpha` (default 0 = off) above 0 multiplies VG_ADJ's vortex winds by (`height_floor_m` / beam height) ^ `height_alpha` for gates whose beam is above `height_floor_m` (default 100 m); gates at or below it are left alone, because Alexander (2010) found the peak-wind profile nearly flat below about 100 m. The exponent is your assumption, not a standard value. VADJ and the translation term are never scaled. Beam height is above the radar, not above the ground.
See `examples/vortex_adjust_dorade.json`. In the GUI the same two fields appear on tracked sweeps automatically.

## oban: objective analysis of a sweep (single-Doppler)

```json
{"op": "oban", "field": "VEL", "method": "barnes", "kappa_km2": 0.0097, "gamma": 0.3, "passes": 2,
 "dx_m": 15, "center_km": [4.0, 1.5], "half_km": 1.5, "grid_out": "oban_grids"}
```

Cressman or multi-pass Barnes analysis (the "OBAN" of Snyder & Bluestein 2014) of one sweep onto a fine
Cartesian grid; the analysis is sampled back onto the sweep's own gates as `VEL_OBAN`, so it is smoothed, small
gaps are filled and gates the analysis cannot support (too little data nearby: `min_sum`, `min_count`) are masked.
`kappa_km2` is the Barnes smoothing parameter (`null` = from the gate and beam spacing, Koch et al. 1983; the paper
used 0.0097), `gamma` the convergence factor (pass *n* uses kappa × gamma^(n-1) and corrects the analysis with the
residuals), `dx_m` the grid spacing (`null` = 0.6 × gate spacing), `center_km` + `half_km` a square window in km
east / north of the radar (leave both out for the whole sweep; very fine grids over a whole sweep are refused).
`grid_out` also writes each sweep's Cartesian grid as `.npz`. For `method: "cressman"`, `kappa_km2` is the radius of
influence in km. It analyzes the one radial component that was measured; no wind vector is retrieved.

### Averaging scans, and values between scans

`gurt_cli.py oban FILES --field VEL ...` works across files (one sweep per scan):

```
# the paper's 2-s mean VR from consecutive 2-s scans, 15 m grid around the tornado
python gurt_cli.py oban scans/*.nc --field VEL --dx 15 --center 4.0,1.5 --half-km 1.5 --step 2 --window 2 -o out
# scans 7 s apart -> a value every 2 s, each scan carried by the tornado motion (u, v in m/s)
python gurt_cli.py oban scans/*.nc --field VEL --step 2 --motion 12,5 --center 4,1.5 --half-km 1.5
# first check how well that works on your scans: predict each middle scan from its neighbors
python gurt_cli.py oban scans/*.nc --field VEL --motion 12,5 --center 4,1.5 --half-km 1.5 --validate
```

Each scan is analyzed on the same grid after its gates are moved to the target time by `--motion`, and the two
scans around the target time are blended linearly in time. `--window W` averages several instants across W seconds.
Output is `VEL_OBAN.npz` (or `.nc` with `--format nc`): `time_s`, `x_km`, `y_km` and a (time, y, x) array.

What the interpolation can and cannot do: scans 7 s apart cannot tell you what happened in between, only a
frozen-pattern estimate (the pattern moves with `--motion`, otherwise it is just a linear blend). It is good for
slowly evolving structure and poor for a rotating multiple-vortex tornado, where features move around the
circulation faster than the translation. A value for a window shorter than the gap between scans is an interpolated
instant, not a measured mean, and peaks are smoothed. Moving the pattern also changes the beam direction the radial
velocity belongs to, which matters once the shift is a sizeable fraction of the range. `--validate` prints, for each
interior scan, the RMS error of the interpolated field against the real scan, the same for simply carrying the
previous scan forward, the bias, correlation and peaks; use it to decide how far apart your scans can be.

### Inputs: file lists and vortex motion

```
# write the radar files of a folder to a text file (one path per line; --sort time orders by scan time, --times adds them)
python gurt_cli.py filelist /data/scans --sort time -o scans.txt
# u, v (m/s) of the vortex from the detections CSV saved from the results window; -o writes every position's u, v
python gurt_cli.py motion vortex_detections.csv --radar-file /data/scans/scan_000.nc -o motion.csv
# oban reads @scans.txt, takes the window center and the motion from the track
python gurt_cli.py oban @scans.txt --field VEL --track vortex_detections.csv --half-km 1.5 --step 2 --window 2 -o out
```

`@file` also works in other places that take file names on the oban command line; in the GUI, File > "Save file list of
the open folder…" writes the same kind of list. `motion` fits a straight line through the track positions (km east /
north of the radar, from GateLat/GateLon) and prints `--motion u,v` for pasting; `--from` / `--to` restrict the fit to a
time range, `--track-id` picks a track. With `--track`, oban fits the motion over the scans' time span (unless you give
`--motion`) and puts the window around the track. `--follow` moves each scan so the vortex center lands where the track
puts it at the target time, which follows a vortex that speeds up or turns better than one constant motion.

### Jitter, single-radar wind and maximum mean wind

```
# carry only the vortex region with the motion (default with --track: 1 km, fading to nothing at 2 km); the background stays put
python gurt_cli.py oban @scans.txt --field VEL --track vortex_detections.csv --step 1 --follow-km 1.0 -o out
# a wind estimate from this one radar, and the maximum mean wind over 1, 2, 3 and 5 s
python gurt_cli.py oban @scans.txt --field VEL --track vortex_detections.csv --step 0.5 --retrieve tangential --maxwind 1,2,3,5 -o out
```

*Jitter.* Carrying every gate with the vortex motion also slid the edge of the scanned sector and the whole background
across the fixed grid, so an animation seemed to drift between real scans. Now only gates within `--follow-km` of the
vortex center (taken from the track, or `--center` moved with `--motion`) are carried, with a cosine fade over the next
`--follow-km`, and a cell is valid only where the real scans had data (`--no-fixed-footprint` restores the old sliding
edge; `--follow-km 0` carries everything). Without a track or `--center` there is no vortex center, so only the
footprint is held. Ray-to-ray streaks come from the Barnes `--kappa` being smaller than the beam spacing: leave it at
the automatic value, or raise it, when the range is long.

*Single-radar wind.* One radar sees one component, so a wind vector needs an assumption. `--retrieve tangential` takes the
flow about the track as the translation (the motion) plus a purely tangential (cyclonic positive) vortex:
`Vt = (VR/cos(elev) − motion·b) / (t·b)`, with b the beam direction and t the tangent. Points where the beam is
nearly perpendicular to the flow (`|t·b| < --cos-min`, default 0.3, the line through the radar and the vortex center) are
left empty. Radial inflow or outflow is not modeled and leaks into Vt there. It writes `WSPD_OBAN`, `VT_OBAN`, `U_OBAN`
and `V_OBAN` stacks, which `obanplot` and `--plots` handle like `VEL_OBAN`. A general local fit of (u, v) (VVP) was tried
and left out: within a few hundred meters at 10 km the beam directions differ by a degree or two, so the fit is singular.

*Maximum mean wind.* Every run writes `<field>_OBAN_maxwind.csv` (and `WSPD_OBAN_maxwind.csv` with `--retrieve`): the
maximum anywhere, instantaneous and as a running mean over each `--maxwind` window of the interpolated series, with the time
and position, and the maximum at every time. A window needs at least two samples inside it, so use `--step` finer than the
window; windows that do not fit in the record are listed as skipped. The values are |VR| (a lower bound on the wind) unless
`--retrieve` was used, in which case they are the estimated wind speed.

A plot of it: `python gurt_cli.py obanplot out/VEL_OBAN.npz --kind maxwind -o plots` (instantaneous maximum and a curve for each
running mean, with a red `^` at the peak and the position of the maximum underneath), or from the CSV alone with
`--kind maxwind --maxwind-csv out/VEL_OBAN_maxwind.csv`. A maximum that sits on the edge of the grid is usually not the vortex.

*Swath.* `--kind swath` (also written by `--plots` and in the default `obanplot` set) puts every analysis of a stack on one map:
at each grid point the value of largest magnitude over all times, with the strongest inbound (blue) and outbound (black) point of
each time marked and numbered. For a set of 2-s means (`--times ... --window 2`, or `--paper 2`) this reads as one track of the
peak winds; `--track` adds the vortex track on top. Written as `<field>_OBAN_swath.png`.

*Wind arrows and barbs.* With `--retrieve tangential` the run writes U and V stacks (m/s, east and north of the radar). Adding
`--plots` or `--gif` now draws them on the maps and GIFs as arrows (`--vectors arrow`, the default with `--retrieve`) or standard
wind barbs in knots (`--vectors barb`; a flag is 50 kt, a bar 10, a half bar 5), outlined in white so they read on the color
field. `--vectors none` turns them off, `--vector-spacing KM` sets the spacing (default: about 22 across the map),
`--vector-color` the color, and `--vector-ref M/S` the speed whose arrow is 1.6 spacings long (default 60). To add them to a
stack you already made: `obanplot VE-edit_OBAN.npz --kind map --vectors barb` (it looks for `U_OBAN.npz` and `V_OBAN.npz` beside
the stack, or give `--vector-stack path/U_OBAN.npz`). These are the tangential-model winds, so the arrows show the translation
plus the rotation about the track; they carry no radial inflow or outflow.

*Variational retrieval (`--retrieve variational`).* The tangential retrieval leaves a blank strip along the line through the
vortex center that points along the beam, because there the flow is perpendicular to the beam and the radial velocity says
nothing about it. `--retrieve variational` fills it, using the method of Xu, Wei and Nai (AMS 94th Annual Meeting, poster P849,
written here from the poster's description): the control variables are the streamfunction and velocity potential of the flow
relative to the vortex, fitted to the analyzed radial velocity in a frame centered on and moving with the track, with a background
covariance that is Gaussian in the vortex-following coordinates rho = ln(r/r_m) inside the radius of maximum wind r_m and
r/r_m - 1 outside, and phi around the vortex. Inside the radius of maximum wind the fields are scaled like solid-body rotation, so the winds cannot grow without limit toward the center. It includes radial inflow and outflow (written as `VRAD_OBAN`) as well as the
tangential wind (`VT_OBAN`), and writes the same `U`, `V` and `WSPD` stacks, so the vector plots and the PPI overlay work
unchanged. Options: `--rmw M` (radius of maximum wind; default half the distance between the strongest inbound and outbound
values), `--ret-radius KM` (analysis radius, default 5 r_m and at least 1 km; outside it the arrays are empty),
`--corr-rho` (default 1.0, in units of r_m), `--corr-phi` (default 3.0 radians; the long azimuthal correlation is what
fills the gap, and shorter values start fitting noise), `--obs-error` (default 2 m/s) and `--chi-ratio` (default 0.5).
On a synthetic Rankine vortex with inflow and a translation the tangential retrieval has a vector error of about 14 m/s and the
variational one about 1.5 m/s with the default settings. Use it on the analyzed (OBAN) field, not raw gates: noise in the radial velocity
goes straight into the winds. It is about a second per time, so use `--step 2` or `--times` rather than 0.2 for long records.
The component across the beam is still an estimate from the background covariance and not a measurement.

*Dual-Doppler (`--radar2`).* With a second radar's files for the same event, the horizontal wind comes from the two radial
velocities directly, with no vortex model and no gap along the beam. Both radars are analyzed (Barnes, as above) on one grid
in the first radar's frame, interpolated to the same target times (each with its own scan times, taken from the file clock
times, and the same `--motion` / `--track`), and at every grid point the 2 x 2 system
VR_i / cos(el_i) = u b_ix + v b_iy is solved for u and v. Where the angle between the two beams is under `--min-bba` (default 30
degrees) or over 180 minus that, near the baseline between the radars, the wind is left empty because errors grow like
1 / sin(angle). Vertical motion and fall speed are neglected, so use low elevations. The second radar's position is read from
its files, so no extra position option is needed; it needs `--center` or `--track` (the analysis window) and its scans must
cover the target times (a single scan is carried with `--motion`). Example:

    gurt_cli oban KTLX/*.nc --radar2 KOUN/*.nc --field VEL --track det.csv --half-km 3 --dx 60 --step 5 --plots

It writes the same `U`, `V`, `WSPD`, `VT` (about the track, cyclonic positive) and `VRAD` stacks as the single-Doppler
retrievals, so arrows, barbs and the PPI overlay work unchanged, plus `<FIELD>_R2_OBAN` (the second radar's analyzed field) and
`DUALDOP_geometry` (the between-beam angle and the error gain 1/sin(angle) on the grid). If the two radars name the velocity field differently, give the second radar's name with `--field2` (e.g. `--field VE --field2 VEL`;
not available with `--retrieve opaws`). Both radars must have been
unfolded and cleaned first; the two scans are never exactly simultaneous, which matters for fast-changing vortices.
The synthesis is written independently from the standard dual-Doppler geometry; it does not use code from OPAWS or other packages.

*OPAWS dual-Doppler (`--retrieve opaws`, full build only).* The same two-radar wind, but synthesized by the OPAWS programs
(`oban` and `dualdop`, D. Dowell et al.) that you obtain from its authors and build yourself. GURT does not contain or link that
code (OPAWS has no license, so it is not distributed with GURT); it writes the inputs, runs the programs and reads the result back into the usual `U`, `V`, `WSPD`, `VT`, `VRAD`, `VORT`
and `DIV` stacks.

    sh tools/build_opaws.sh ~/opaws_source ~/opaws_bin     # gfortran, libnetcdff-dev, and ncgen (netcdf-bin) at run time
    gurt_cli oban DOW.swp --radar2 RAX.swp --retrieve opaws --opaws-dir ~/opaws_bin --field VE-edit \
        --center=-1.7,-1.8 --half-km 2.5 --dx 50 --plots -o out

For each target time and radar, GURT writes the sweep (with any `--mask` edits) as DORADE, rewrites it in the layout the OPAWS
reader needs (little-endian, old descriptor sizes, a CELV block), runs `oban` (Barnes, Cartesian output, one level; `--motion`
carries each ray to the target time) and then `dualdop`. The nearest scan of each radar to the target is used.
Options: `--opaws-method 1|2|3` (upward integration, O'Brien, Sperow), `--min-bba`, `--opaws-maxel`, `--opaws-z` (height of the
one level, km above the first radar) and `--opaws-vsp` (vertical smoothing, km2), `--opaws-keep DIR` (keep inputs, logs and the
netCDF files). Things to know:
- Single sweeps give a one-level grid, so OPAWS's vertical velocity is meaningless; only u, v and the vorticity are used.
- OPAWS fills a grid point only where the Barnes weights add up to more than `--min-sum` (default 1), and a gate's weight falls
  with its height from the level. Unless you give `--opaws-z`, GURT picks the level at which both radars fill the most grid
  points (printed), and uses a kappa of at least 0.01 km2. On the 9 May 2016 DOW7low / RaXPol pair the coverage swung from 14% to
  38% and the peak vorticity from 0.3 to 1.4 1/s between levels 30 and 90 m, so check the printed level and try `--opaws-z`.
- On that pair OPAWS and GURT's own `--radar2` agreed to about 2 m/s rms (peak 100 and 99 m/s).

*Dual-Doppler series: pairing and quality control.* Scans of different radars are seldom simultaneous, and an interpolated series
(`--step 2` between scans 16 s apart) carries one radar's older scan forward with the motion vector until the next one arrives.
On a tornado a few hundred meters across that produces spikes and a sawtooth in the peak wind. Options (dual and OPAWS runs):

    gurt_cli oban @r1.txt --radar2 @r2.txt --field VG --track det.csv --half-km 2 --dx 15 --pairs --max-speed 150 --peak-radius 1.5 -o out_pairs

- `--pairs`: one wind per radar-1 scan that has a radar-2 scan within `--max-dt` seconds (default 5). No interpolation between
  scans: radar 1 is analyzed as scanned, and radar 2's *nearest* scan is carried to that time with `--motion` / `--track`. It
  replaces `--step` and `--times`. Check the printed "--pairs: N of M" and the `dt_radar2` column of the diagnostics file.
- `--max-dt S`: with `--step` or `--times`, drop target times that do not have a real scan of each radar within S seconds.
- `--max-speed M`: blank the wind (and VT, VRAD) wherever the speed is above M m/s. Vorticity and divergence are computed afterwards.
- `--despike M` (`--despike-frames N`, default 5): blank points whose speed differs by more than M m/s from the median over N
  neighboring times at the same point. It removes one- or two-frame spikes; a jump that lasts about half of N frames or more stays.
- `--peak-radius KM`: the wind-speed maxima (`WSPD_OBAN_maxwind.csv` and the printed peak) only search within KM of the vortex
  center, so an edge or an unrelated feature elsewhere in the window cannot set the peak. The stacks themselves are unchanged.
- Every dual run writes `DUALDOP_pairs.csv`: for each time the distance to the nearest scan of each radar, the grid coverage,
  the peak wind and the peak vorticity.

There is no test for "the two radials disagree" at one time: two radars give an exactly determined 2 x 2 system for (u, v),
so any pair of radial velocities has an exact wind, and the noise is amplified by 1 / sin(beam angle) (raise `--min-bba` to limit it).
What can be tested is the scan time distance, impossible speeds and temporal jumps, which is what these options do.

*Vorticity and divergence.* Every `--retrieve` run (tangential, variational or dual) also writes `VORT_OBAN` (vertical
vorticity, dv/dx - du/dy, cyclonic positive) and `DIV_OBAN` (du/dx + dv/dy), both in 1/s, from the retrieved U and V on the grid
(centered differences; a point next to a gap is left empty; a uniform translation changes neither). `--plots` draws the vorticity
maps, panels and swath like any other stack (default color range -1 to 1 1/s; change it with `--vlim`), and the run prints the
peak vorticity per time. For a stack you already made: `obanplot path/U_OBAN.npz --derive vorticity --kind map,swath -o out`
(or `--derive divergence`; the V stack is found beside it). For scale, solid-body rotation at 60 m/s out to 150 m gives 0.8 1/s.
Differentiating amplifies noise and the smoothing of the analysis: with the single-Doppler retrievals the vorticity is the model's
(largely the background covariance's), and with dual-Doppler it is only as good as the two radars' agreement, so treat peak
values as lower bounds set by `--kappa` and `--dx`.

*Wind vectors on the PPI canvas.* In the viewer, Analysis > "Wind vectors on PPI: load U / V…" reads the U stack (the V stack
is found beside it) and draws arrows or barbs on every panel, in the radar's own frame. "Follow the displayed sweep's time"
picks the stack time nearest the sweep on screen, so stepping through the sweeps steps the vectors (stacks written by this
version store the first scan's clock time; for older ones choose a time from the list). "Wind vector settings…" changes
style, spacing, color and arrow scale; "Clear wind vectors" removes them.

### Reproducing Snyder and Bluestein (2014)

```
python gurt_cli.py oban @scans.txt --field VEL --paper 2 --center 3.9,-1.0 --half-km 1.0 --dx 15 --kappa 0.0097 --gamma 0.3 --passes 2 -o paper
```

`--mask FIELD<VALUE` (repeatable, e.g. `--mask NCP<0.2` as in the paper's gate removal, or `--mask STD>13`) drops gates of `--field` where
another field passes the test; it works with every mode.

`--paper N` does what the paper's Fig. 13 did: every scan is analyzed by itself (two-pass Barnes, 15 m grid, kappa 0.0097 km2,
gamma 0.3) and N consecutive analyzes are averaged, N = 2 for the "2-s mean" and 3 for the "4-s mean" when the scans are 2 s
apart. There is no motion correction and no interpolation, so `--motion`, `--track` shifting, `--follow-km`, `--window` and `--step` are
ignored (the run says which). With N > 1, groups whose scans are more than `--paper-gap` seconds apart (default 5) are skipped, so scans
taken in separate 2-s pairs are not averaged together. It prints, per scan, the largest and smallest gate value inside the grid (raw), the largest and smallest analyzed value
(obj), and the means are in the stack. In the paper the raw maximum is 132.1 m/s, the analyzed maximum 129.4, the 2-s mean 118.4 and
the 4-s mean 110.8, so a comparison step by step shows where a different result comes from: the raw-to-obj step is the Barnes
smoothing (the field, kappa, and the gates kept), the obj-to-mean step is the vortex moving or changing between scans.

### Plots and statistics

```
# plots written together with the analysis: peaks / couplet vs. time, a panel of times, a map of the strongest couplet
python gurt_cli.py oban @scans.txt --field VEL --track vortex_detections.csv --step 2 --window 2 --plots -o out
# the same, later, from the saved stack; choose kinds, time, color range, colormap and format
python gurt_cli.py obanplot out/VEL_OBAN.npz --kind series,map --at 12 --vlim -60,60 --track vortex_detections.csv --stats out/stats.csv --format pdf -o plots
# an animated GIF of the maps over time (same colors in every frame): from the stack, or with oban --gif
python gurt_cli.py obanplot out/VEL_OBAN.npz --kind gif --fps 5 --vlim -60,60 -o plots
# a long stack (e.g. --step 0.5 over minutes) is thinned to 200 frames; choose: --gif-step 5, --gif-max-frames 400, --gif-from 900 --gif-to 1200
# --validate --plots adds, for every interior scan, a scatter (interpolated vs. observed) and a difference map
python gurt_cli.py oban @scans.txt --field VEL --track vortex_detections.csv --validate --plots -o out
```

The figures use the look of GURT's other plots: Times bold, boxed black axes with outward ticks, black horizontal rules,
the legend centered above the axes, red `^` for the couplet, and a bold colorbar label, with GURT's own colors and range
for the field (`Carbone42` for velocity). `series` shows the strongest outbound and inbound analyzed Vr and the couplet
(max − min) against time; `panels` shows up to 12 times with one colorbar; `map` shows one time, with the track drawn
over it when `--track` is given. The statistics CSV has, per time, the peak outbound and inbound, the peak |Vr|, the
couplet, (max − min)/2, where the extremes are (km east / north of the radar) and the valid area. In the GUI, Edit >
"Plot objective analysis output…" opens a stack and shows the same plots with a color-range box and Save buttons.

## DORADE export

**Edit ▸ Export DORADE sweepfiles…** (and `"output": {"format": "dorade"}` in recipes) writes one big-endian
sweepfile per sweep: `swp.<YYMMDDHHMMSS, year-1900>.<radar>.<msec>.<angle>.<tenths>_<PPI|RHI>_v<volume>`.
Fields are stored as 16-bit integers with a scale chosen per field (0.01 for velocities and dBZ, finer for
ratios), bad = -32768. DORADE limits field names to 8 characters (longer ones are shortened and kept
unique) and a CELV range block to 1500 gates (uniformly spaced longer sweeps use a CSFD cell-spacing block).

**Choosing sweeps.** In the export dialog, pick the sweeps to write in the list (Ctrl/Shift-click for several; nothing
picked = all; "Current" selects the sweep on screen). With *All loaded files* the same sweep numbers are used in every
file, and a file with fewer sweeps writes the ones it has. In a recipe, `"output": {"format": "dorade", "sweeps": [1, 3]}`
or `"sweeps": "1-3,5"` (counted from 1, like the viewer). It also works with `"format": "cfradial"`. Leave it out for all
sweeps. A sweep number past the end of a volume stops that volume with a clear error.

`compat: "dreader"` (the **DREADER-compatible range block** menu option, on by default in the GUI) writes
the CELV block with 8192 slots, which is what the DREADER build in this source tree expects. Other DORADE
readers prefer the standard block (`compat: "standard"`, the default for recipes and the Python API).
Verified: GURT's reader round-trips the data (to the 0.01 quantization), and DREADER's own `editor`
reads the files, copies a field and rewrites them.

## Pipelines (several recipes in stages)

A pipeline runs recipe files one after another. Stage 1 reads your input folder, every later stage reads the files
the stage before it wrote, and the last stage writes to the `-o` folder. Use it when one job needs different output
formats or different input settings in different steps, for example "clean to CfRadial, then adjust to DORADE".

```json
{
  "gurt_pipeline": 1,
  "stages": [
    "stage1_clean.json",
    {"recipe": "stage2_adjust.json", "name": "adjust"}
  ],
  "keep_intermediate": false
}
```

```
python gurt_cli.py validate pipeline.json
python gurt_cli.py pipeline pipeline.json /data/in -o /data/out -j 4
```

- Each stage is an ordinary recipe (its own `input.glob`, `steps` and `output`). A relative recipe path is looked for next
  to the pipeline file, then in the current folder.
- A stage's `input.glob` is applied to the previous stage's output, so `"*"` always works. If you use `"*.nc"` the stage
  before must write CfRadial.
- Intermediate output goes to `<output>/_stages/NN_name/` and is deleted when the pipeline finishes. Add `--keep` (or
  `"keep_intermediate": true`) to keep it, e.g. to inspect a stage or to rerun later stages by hand with `run`.
- Fields carry through: a field made in stage 1 (like `VG`) is in the file stage 2 reads, and with no `output.fields`
  the last stage writes every field.
- If every file fails in a stage the pipeline stops. If only some fail, the rest continue and the exit code is 1.
- `vortex_adjust` track matching uses the file name and sweep first, and falls back to time and elevation. After a
  CfRadial stage the file name has changed, so the fallback is what matches; it needs the radar position in the file
  (CfRadial keeps it).
- `--dry-run` validates the whole pipeline and checks stage 1 against the first input file.

## Azimuth jiggle between sweeps

Antennas that scan back and forth can carry an azimuth error whose sign follows the rotation direction, so the same cell sits
at slightly different azimuths in adjacent clockwise and counter-clockwise sweeps. `azjitter` finds the shift that makes
adjacent sweeps agree best:

```
python gurt_cli.py azjitter sweeps_folder --field DZ --plot -o azj
python gurt_cli.py azjitter @sweeps.txt --max-shift 1.5 --step 0.025 --apply --format dorade -o azj
```

For each trial shift, clockwise sweeps are moved by +shift and counter-clockwise ones by -shift; adjacent sweeps (different
direction, within `--max-elev-gap` degrees of elevation) are sampled on one polar grid on the ground, and the cost is the
area-weighted RMS difference of the field (reflectivity: DBZ, DZ, REF, ZH ... is found automatically, or give `--field`). The
lowest cost, refined by a parabola, is printed as "add it to the azimuth of clockwise sweeps, subtract it from counter-clockwise
sweeps"; `azjitter_cost.csv` has the whole curve and `--plot` draws it. `--apply` (or `--shift X` with `--apply`) writes
corrected DORADE sweep files or a CfRadial file into `OUTPUT/corrected`; the input files are never changed. Give it the sweeps of
ONE volume (a folder, a glob or a list file). If every sweep turns the same way, or no adjacent pair has opposite directions, it
says so, because the error cannot be told apart from a shift of the whole volume. A minimum at the edge of the search means
the shift is larger than `--max-shift`. The cost loop is in libgurt (`gurt_azjitter_pair`) with a numpy fallback.

**Ray-to-ray jitter (`--rays`).** The method above needs sweeps that turn in opposite directions. When every sweep turns
the same way (RaXPol's full-circle surveillance scans, say), the ragged, streaky look comes from individual rays that sit
a fraction of a beam off their recorded azimuth. `--rays` handles this inside each sweep: for every ray it fits a local
quadratic in azimuth through the two rays on either side, compares the observed ray with that model and solves the
small azimuth offset that explains the difference (damped, refined over `--ray-iterations` passes, limited to
`--ray-max-shift` ray spacings). `--apply` resamples every field onto the nominal azimuths (`--no-regrid` only moves the
stored azimuths). `azjitter_rays.csv` lists the offset of every ray. The estimate is noisy: expect the streaks to get
softer, not to vanish, and velocity fields are interpolated linearly (folds between neighboring rays are not handled).
```
python gurt_cli.py azjitter swp.* --field DBZ --rays --apply -o azj_rays
```

**Scan-to-scan wobble (`--frames`).** Looping consecutive scans can show whole regions swaying left and right even
when each scan looks smooth. That is an azimuth error that varies smoothly with azimuth and differs from scan to scan.
Give `--frames` any number of files; sweeps are grouped automatically into series of repeated scans of one elevation
(rounded to 0.5 degree, no more than `--frame-max-gap` seconds apart), so a whole set of RaXPol volumes can be given at once.
Scans of a series are compared pairwise (neighbors and next-but-one) in azimuth windows (`--frame-window`, default
16 degrees; reflectivity, ranges beyond `--min-range`); the shift that makes two scans match is the difference of their
azimuth errors plus the real movement of the echoes between the scans. When there are four or more scans the echo
movement is fitted per azimuth window (a straight drift in time) and removed (`--no-drift` for scans a second or two apart,
where there is none). Solving everything together, with the errors at each azimuth forced to average zero, gives every
scan's wobble relative to the average of the series, and `--apply` resamples each scan with it (CfRadial output gives one
corrected file per input file). Windows without echo are filled by interpolation, so the correction is uncertain
there. Absolute azimuth cannot be found this way. A warning is printed when a shift reaches `--frame-max-shift`.
A progress bar (label, bar, percent, count, elapsed and ETA) is drawn on the terminal; `--no-progress` turns it off and
`--progress` forces it when the output is redirected. `azjitter_frames.csv` lists every ray's offset.
```
python gurt_cli.py azjitter volumes/*.nc --frames --field DBZ --apply --format cfradial -o azj_frames
```

### `remove_platform_motion`
Removes the motion of a moving radar from a velocity field, ray by ray (see the tutorial section "Moving radars"). Parameters:
`field`, `out`, `source` (`file` = DORADE navigation block, `constant`, `csv`, `clutter`), `speed` (m/s) and `course_deg`
(constant), `nav` (navigation CSV: Unix `time` plus `ve`/`vn`, or `speed`/`course`, or `lat`/`lon`; a relative path is found next to the
recipe), `time_offset_s`, `nyquist`, `scale` (multiplies the correction, default 1), `vertical` (use the vertical velocity, default true),
`refold` (fold back into +/- Nyquist, default true), `clutter_rmax_km` (near range used by `clutter`, default 3).
`check_motion` (default true): with `source: clutter`, accept a motion only when the clutter proves it (a new spike at 0 m/s) and leave a sweep that proves stationary unchanged. `borrow` (default true) and `borrow_max_gap_s` (default 30): a sweep with no verifiable clutter takes the velocity of the verified sweeps before and/or after it in the same volume.

### KDP

`kdp` estimates the specific differential phase from the differential phase profile of each ray, after Wang and Chandrasekar (2009, *J. Atmos. Oceanic Technol.* 26, 2565-2578). Differentiating PHIDP directly is a noisy, unstable operation and wrapped phase breaks it; this method instead smooths and differentiates the complex profile exp(j·k·PHIDP) with a cubic smoothing spline, so the wrap never appears.

1. **Rain cells.** The dispersion D (the length of the mean of exp(j·k·PHIDP) over `dispersion_gates` gates) is near 1 where the phase is coherent. A cell starts after `good_gates` consecutive gates with D above `dispersion_thresh` and ends after `bad_gates` consecutive gates below it (and, when `rhohv` is given, with RHOHV below `rhohv_thresh`). KDP is computed only inside cells of at least `min_gates` valid gates; `mask: false` treats the whole ray as one cell.
2. **Rough pass.** A plain smoothing spline (`lam_rough`) gives a first slope.
3. **Adaptive pass.** The spline's smoothness is scaled by 1 / (the rough phase slope, floored at `kdp_floor` deg/km), so steep KDP is not flattened and quiet stretches are smoothed hard, and its data weight is 1 / (1 - RHOHV) (or from the local dispersion when there is no RHOHV), so noisy gates count for less. `adaptive: false` gives the plain spline.
4. **KDP = 0.5 · d(PHIDP)/dr**, in deg/km, from the spline's derivative at each gate.

`lam` sets the balance between bias and variance and is multiplied by the gate spacing in km. The paper used values from 0.1 (sharper, noisier) to 1.1 (smoother; the default here and the value it used for its case studies). `unambiguous_deg` is 360 for simultaneous H/V transmission and 180 for alternate H/V. `units` is `deg` or `rad` for the input field.

Not included: the removal of backscatter-phase bumps from large drops, hail or the melting layer (Hubbert and Bringi 1995), and any attenuation or Z-ZDR correction. In melting layers and hail KDP can be biased; mask those gates first with `gatefilter` or `clutter_mask`. For a path with an unknown PHIDP offset, KDP does not depend on it.

**Smoothing options.** The default is the spline above. These extra parameters change how smooth the result is:

| Parameter | Default | Effect |
|---|---|---|
| `lam` | 1.1 | spline smoothing (x gate spacing in km): 0.1 sharper and noisier, 1.1 smoother, larger = smoother still |
| `adaptive` | true | false = plain spline (no steep-slope or RHOHV weighting) |
| `pre_smooth_gates` | 0 | running mean of the phase over N gates before the fit (the complex phase for the spline) |
| `kdp_smooth_gates`, `kdp_smooth_method` | 0, `median` | running mean or median of KDP along the ray over N gates after the estimate |
| `kdp_smooth_rays`, `kdp_smooth_rays_method` | 0, `median` | the same across N neighboring rays (wraps around a full 360 degree sweep); only gates that already have KDP are kept |
| `method` | `spline` | `lsf` = the operational least-squares estimate instead: PHIDP is unwrapped in the rain cell and KDP is half the slope of a line fitted over a window (Doviak and Zrnic 1993; the WSR-88D form in Mishler et al. 2024, eq. 2) |
| `dbz`, `lsf_dbz` | none, 40 | for `lsf`: the reflectivity field and the dBZ above which the short window is used |
| `lsf_km_low`, `lsf_km_high` | 6.25, 2.25 | `lsf` window lengths in km at or below / above `lsf_dbz` (the WSR-88D's 25 and 9 gates of 250 m). Without `dbz` the long window is used |
| `lsf_gates_low`, `lsf_gates_high` | none | the same windows given in gates (override the km values) |
| `lsf_window_km` | none | one fixed window in km (overrides the others) |
| `min_dbz`, `max_range_km` | none | no KDP where ZH (needs `dbz`) is below `min_dbz`, or beyond `max_range_km` |
| `kdp_min`, `kdp_max` | -10, 40 | values outside are dropped (null = no limit) |

On a 15 m gate RaXPol sweep the 25 and 9 gate WSR-88D windows would be only 0.4 and 0.1 km and give a speckled field; that is why the `lsf` windows are in km by default. Spline with `kdp_smooth_rays` 3 to 5 is a good way to remove the faint range streaks without losing the cores. The spline uses the phase's coherence for rain-cell masking whichever method you pick; `lsf` unwraps with numpy's `unwrap`, which can fail across a very noisy gap, so keep the rain-cell mask on.

Not included: the linear-programming estimate of Giangrande et al. (2013) and Mishler et al. (2024), which separates the backscatter phase delta from the propagation phase; it needs ZH, ZDR and RHOHV constraints and is a separate, heavier method.

Check on synthetic data (tests/test_recipe_kdp.py): a Gaussian KDP peak of 30 deg/km and a triangular peak of 30, with PHIDP wrapping many times and 4 degrees of noise, come back with an rms error near 1 deg/km and peaks within a few deg/km.

### Attenuation correction

`attenuation` removes the loss of reflectivity (ZH) and of differential reflectivity (ZDR) caused by rain between the radar and a gate, using the differential phase. Rain attenuates the H and V channels by different amounts (A_H, A_V), and PHIDP grows with the same rain (2 KDP per km), so PHIDP gives a measured path total to hold the correction to. This matters most at X band, where heavy rain can take away tens of dB.

Equations (one-way specific values in dB/km, ranges in km): ZH = ZH' + 2 ∫ A_H ds and ZDR = ZDR' + 2 ∫ A_DP ds, with A_H = α KDP, A_DP = A_H − A_V = γ A_H^d, and A_H = a ZH^b (ZH linear).

* **`self_consistent`** (default; Bringi et al. 2001, Park et al. 2005). Inside each rain cell the ZPHI profile of A_H (Testud et al. 2000) is built from ZH' and the total phase change ΔΦ across the cell for a range of α (`alpha_min`..`alpha_max`, `n_alpha` steps). The α whose reconstructed phase profile 2 ∫ A_H/α ds is closest to the measured PHIDP is kept. For ZDR, γ is chosen so that the corrected ZDR at the far end of the cell is `zdr_p` × ZH(r0) − `zdr_q` (0 dB with the defaults, the Smyth and Illingworth constraint; Park et al. give the dependence on ZH).
* **`zphi`**: the same profile with a fixed `alpha` and `gamma` (Testud et al. 2000; Snyder et al. 2010 used α = 0.313, b = 0.76).
* **`kdp`**: A_H = `alpha` × KDP and A_DP = `alpha_dp` × KDP from the field `kdp` (Bringi et al. 1990); no ZH is needed in the integral, so noisy ZH does not matter but the KDP must be good (see the `kdp` step).

`band` gives the starting coefficients: X (α 0.254 dB/deg with a search range 0.139 to 0.335, b 0.78, γ 0.139, d 1.134; Park et al. 2005), C (α 0.08 with 0.05 to 0.11, b 0.80, γ 0.29) and S (rough means of Bringi et al. 1990, check them before relying on S). Any of them can be overridden. Coefficients depend on temperature and drop shape, so look at `alpha_out`: if most cells sit at one end of the search range, widen it or fix `alpha`.

Rain cells are found from the phase coherence (and `rhohv`) exactly as in `kdp`. A cell ends at its last gate with ZH' of at least `min_dbz`, cells with less than `min_dphi_deg` of phase change are left alone, and gates under `min_dbz` are never changed. With `carry` (default) the attenuation that built up inside a cell is added to everything behind it, so a second cell far out is corrected for the first one too. `max_pia_db` limits the total path attenuation a cell can claim.

**Phase smoothing.** The path attenuation of a ray is set by the total phase change over its rain cell, which is measured as the mean of the last `end_km` (1 km) of the cell after a `phidp_smooth_km` (1 km) running mean of PHIDP. Both are lengths so that they mean the same on 15 m and 150 m gates; `phidp_smooth_gates` and `end_gates` replace them when given. Short windows on fine gates leave the total phase noisy, and the corrected reflectivity then changes from ray to ray (choppy or streaky sectors). Lengthen the windows for noisier phase.

**Smoothing across rays.** `smooth_rays` (default 5, 0 = off, otherwise 3 or more) takes the alpha and gamma fitted for each ray's rain cell, replaces them by their median over that many neighboring rays at each range (wrapping round on a full circle) and redoes the correction with those values. Each ray's own fit rests on a few noisy gates, so without this the corrected ZDR is streaky from ray to ray; ZH is streaky in the same way, to a lesser degree. Larger values give a smoother field and follow real azimuthal changes in the rain less closely.

**Despeckle.** The corrected fields are despeckled by default (`despeckle: true`), which is how the corrected reflectivity of radar processors is usually finished: after the correction, gates with fewer than `despeckle_min_good` good neighbors within `despeckle_radius` gates (the 5 x 5 box at the defaults) are deleted, iterating until stable (`despeckle_max_pass` limits the passes; 0 = until stable). This is the same routine as the `despeckle` step. ZDR is despeckled on its own and then also loses every gate removed from ZH, and the optional outputs follow ZH. Set `despeckle: false` to keep every corrected gate.

Outputs: `<field>_AC` (corrected ZH), `<zdr>_AC` (corrected ZDR), and optionally `pia_out` (the two-way attenuation added to ZH, dB), `alpha_out` and `gamma_out` (the cell values).

Not handled: hail, melting layers and large drops (resonance, backscatter phase) are corrected as if they were rain; partial beam blockage and radome or receiver calibration errors are not attenuation; the 3 dB/20 dB style limits of operational schemes are not applied except `max_pia_db`. Gate-to-gate phase noise sets the accuracy of ΔΦ, so the corrections are good to a few dB.
