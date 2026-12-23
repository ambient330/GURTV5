# SPDX-License-Identifier: GPL-2.0-only
# GURT - Copyright (C) the GURT authors.
# This program is free software; you can redistribute it and/or modify it under
# the terms of the GNU General Public License version 2 as published by the
# Free Software Foundation. It is distributed WITHOUT ANY WARRANTY; see the
"""GURT recipes: a JSON description of an editing pipeline for a folder of radar files.

No GUI dependencies. Used by gurt_cli.py (``python gurt_cli.py run recipe.json DIR -o OUT``)
and written by the GURT GUI ("Recipe" menu).

Recipe layout::

    {
      "gurt_recipe": 1,
      "input":  {"glob": "*", "recursive": false},
      "steps":  [ {"op": "despeckle", "field": "VE", "radius": 2, "min_good": 12,
                   "max_pass": 3, "out": "VE-edit"}, ... ],
      "output": {"format": "cfradial"}
    }

Every step works on every PPI sweep that has the step's ``field`` (RHI sweeps are
skipped). ``out`` names the result field; when omitted the step overwrites ``field``
in memory (the input files themselves are never modified).
"""

import json
import os
import re
import fnmatch

import numpy as np

RECIPE_VERSION = 1

# op -> (required params, {optional param: default})
OPS = {
    "despeckle": (["field"], {"out": None, "radius": 2, "min_good": 10, "max_pass": 0, "wrap": True}),
    "deglitch": (["field"], {"out": None, "radius": 2, "thresh": 15.0, "max_pass": 0,
                             "delete_bad": True, "nyquist": None, "gapfill": False,
                             "gapfill_n_neighbors": 3, "gapfill_method": "median",
                             "gapfill_n_passes": 5}),
    "unfold": (["field"], {"out": None, "radius": 2, "thresh": 0.8, "nyquist": None,
                           "reference": "none", "az_tol": 0.5, "fixed_angle_tol": 10.0,
                           "max_pos_folds": 0, "max_neg_folds": 0, "wind_dir": None, "wind_speed": None,
                           "az_rays": 0, "shear_aware": False, "protect_track": None, "protect_km": 1.5, "protect_track_id": None, "time_tol_s": 90.0}),
    "unwrap": (["field"], {"out": None, "nyquist": None, "quality": None, "quality_range": [0.0, 1.0], "min_quality": 0.3, "fill": 2,
                           "wrap": None, "anchor": True}),
    "remove_ring": (["field", "start_km"], {"out": None, "end_km": None}),
    "remove_surface": (["field", "altitude_m"], {"out": None, "beamwidth": 1.0, "gate_shift": 0}),
    "remove_storm_motion": (["field", "from_deg", "speed"], {"out": None}),
    "remove_aircraft_motion": (["field", "velocity"], {"out": None, "nyquist": None}),
    "remove_platform_motion": (["field"], {"out": None, "nyquist": None, "source": "file", "speed": 0.0,
                                           "course_deg": 0.0, "nav": None, "time_offset_s": 0.0, "scale": 1.0,
                                           "vertical": True, "refold": True, "clutter_rmax_km": 3.0,
                                           "check_motion": True, "borrow": True, "borrow_max_gap_s": 30.0}),
    "gapfill": (["field"], {"out": None, "n_neighbors": 3, "method": "median", "n_passes": 5}),
    "fill_nan": (["field"], {"out": None, "radius": 1, "min_neighbors": 2, "method": "median",
                             "n_passes": 1, "wrap": True}),
    "smooth_velmag": (["field"], {"out": None, "length_m": 200.0, "min_frac": 0.5}),
    "gatefilter": (["field", "by", "condition"],
                   {"out": None, "value": 0.0, "value2": 0.0}),
    "clutter_mask": (["field", "conditions"], {"out": None, "combine": "and", "also": None}),
    "vortex_adjust": (["field", "track"], {"out": "VADJ", "out_ground": "VG_ADJ", "factor": "w21", "beamwidth": 1.0,
                                           "half_km": 1.5, "fit_radius_km": 1.0, "track_id": None,
                                           "time_tol_s": 90.0, "window": "box", "taper_km": 3.0, "vg_method": "alexander",
                                           "height_alpha": 0.0, "height_floor_m": 100.0}),
    "oban": (["field"], {"out": None, "method": "barnes", "kappa_km2": None, "gamma": 0.3, "passes": 2, "dx_m": None,
                         "center_km": None, "half_km": None, "min_range_km": 0.0, "max_range_km": None,
                         "min_sum": 0.1, "min_count": 1, "grid_out": None}),
    "region_edit": (["field", "mode", "region"], {"out": None, "nyquist": None, "center": 0.0, "radius": 2, "thresh": 0.8,
                                                  "min_good": 10, "jump": 1.0, "max_fold": 1, "min_support": 0.7, "min_region": 4,
                                                  "passes": 1, "sweeps": None}),
    "unfold_regions": (["field"], {"out": None, "nyquist": None, "jump": 1.0, "max_fold": 1, "min_support": 0.7,
                                   "min_region": 4, "passes": 1, "valid_from": None, "pass_field": None}),
    "header_value": (["name", "value"], {"sweeps": None}),
    "overlap": ([], {"mode": "first", "margin_deg": 0.0}),
    "clutter_smart": ([], {"fields": None, "suffix": None, "vel": None, "dbz": None, "rhohv": None, "vel_max": 1.0,
                           "dbz_min": 10.0, "windows": [[9, 15], [21, 41]], "min_fit": 12, "pred_tol": 1.0,
                           "min_span": 4.0, "undecided": "texture", "tdbz_max": 40.0, "tdbz_veto": 90.0, "min_density": 0.3, "rhohv_met": 0.95, "rhohv_clutter": 0.9}),
    "qc": ([], {"fields": None, "rhohv_min": 0.7, "sqi_min": 0.3, "snr_min": 0.0, "dbz_min": None, "zdr_min": None,
                "zdr_max": None, "despeckle": True, "despeckle_radius": 2, "despeckle_min_good": 10,
                "despeckle_max_pass": 0, "rhohv": None, "sqi": None, "snr": None, "dbz": None, "zdr": None}),
    "azjitter": ([], {"mode": "sweeps", "field": None, "shift": None, "max_shift": 1.0, "step": 0.05, "min_range_km": 1.0,
                      "max_range_km": None, "iterations": 6, "max_shift_rays": 0.5, "smooth": 0.0, "regrid": True,
                      "apply_min_km": None, "apply_max_km": None, "skip_km": None}),
    "scale": (["field"], {"out": None, "scale": 1.0, "offset": 0.0}),
    "vorticity": (["field"], {"out": None, "baseline_m": 50.0, "min_range_km": 0.0, "max_range_km": None, "max_abs": None}),
    "kdp": (["field"], {"out": None, "rhohv": None, "unambiguous_deg": 360.0, "units": "deg", "lam": 1.1, "lam_rough": 0.1,
                        "adaptive": True, "mask": True, "dispersion_gates": 5, "dispersion_thresh": 0.98, "good_gates": 5,
                        "bad_gates": 3, "rhohv_thresh": 0.9, "min_gates": 8, "kdp_floor": 0.1, "kdp_min": -10.0, "kdp_max": 40.0,
                        "method": "spline", "dbz": None, "lsf_dbz": 40.0, "lsf_gates_low": None, "lsf_gates_high": None,
                        "lsf_km_low": 6.25, "lsf_km_high": 2.25, "lsf_window_km": None, "pre_smooth_gates": 0, "kdp_smooth_gates": 0, "kdp_smooth_method": "median",
                        "kdp_smooth_rays": 0, "kdp_smooth_rays_method": "median", "min_dbz": None, "max_range_km": None}),
    "attenuation": (["field"], {"phidp": "PHIDP", "zdr": None, "rhohv": None, "kdp": None, "out": None, "out_zdr": None,
                                "pia_out": None, "alpha_out": None, "gamma_out": None, "method": "self_consistent", "band": "X",
                                "alpha": None, "alpha_min": None, "alpha_max": None, "n_alpha": 40, "b": None, "gamma": None,
                                "d": None, "alpha_dp": None, "zdr_p": 0.0, "zdr_q": 0.0, "min_dphi_deg": 5.0, "min_dbz": 10.0, "weak_pia_db": 3.0, "smooth_rays": 5,
                                "phidp_smooth_gates": None, "end_gates": None, "phidp_smooth_km": 1.0, "end_km": 1.0, "max_pia_db": 30.0, "carry": True,
                                "despeckle": True, "despeckle_radius": 2, "despeckle_min_good": 10, "despeckle_max_pass": 0,
                                "unambiguous_deg": 360.0, "units": "deg", "dispersion_gates": 5, "dispersion_thresh": 0.98,
                                "good_gates": 5, "bad_gates": 3, "rhohv_thresh": 0.9, "min_gates": 8}),
    "copy": (["field", "out"], {}),
    "drop": (["fields"], {}),
}

OP_HELP = {
    "despeckle": "DREADER iterative despeckle: remove gates with too few good neighbors.",
    "deglitch": "DREADER deglitch: fold velocity toward the local median by multiples of 2*Nyquist; "
                "optionally gap-fill the gates it could not fix.",
    "unwrap": "Global dealiasing of a velocity field (quality-guided unwrapping). Gates are unfolded in order of reliability, starting from the most reliable one and always taking the most reliable gate next to the region already done, each against the weighted mean of its unfolded neighbors; noisy or rough gates are decided last, so one wrong fold cannot spread through good data (the weakness of region-growing/ray-by-ray unfolding). Reliability = quality / (1 + 10 R), R = the local roughness of the wrapped field. 'quality' names a field with weights (default: NCP or SQI if the sweep has one; 'none' = unweighted); 'quality_range' [lo, hi] scales it to 0..1 (use [0, 30] for an SNR field in dB). Gates whose scaled quality is below 'min_quality' (default 0.3) take no part and keep their measured value: without this, noise gates would let the fold count random-walk away (ignored when there is no quality field). 'fill' (default 2, 0 = off) then gives each of those gates the whole-fold shift that brings it nearest the median of the unfolded gates around it (5 rays x 7 gates, at least 5; up to 'fill' passes so settled gates can settle their neighbors), so noisy gates inside strong flow (low NCP in a vortex core) are not left folded; their values change only by whole folds and they never steer the unfolding. 'wrap' (default: automatic, true for a full circle) lets the last ray touch the first. 'anchor' (default true) shifts every connected region by whole folds so its median velocity is within +-Nyquist; false keeps each region's most reliable gate as measured. Separate regions cannot be tied to each other, and tiny isolated regions keep their measured fold. nyquist overrides the Nyquist velocity.",
    "unfold": "DREADER unfold (dealias): along-ray Bargen-Brown unfolding against a local median; "
              "optional reference='previous_sweep' or 'wind' (uniform wind_dir/wind_speed), and max_pos_folds / "
              "max_neg_folds to cap the fold count (0 = unlimited). az_rays (N>0) adds the same-range gates of the previous N rays to the reference; shear_aware leaves a gate alone when it is continuous with the along-ray OR the azimuthal median; protect_track (a vortex detections CSV, window protect_km) never changes gates near a tracked vortex.",
    "remove_ring": "solo3 remove-ring: delete gates between start_km and end_km (blank = to the end of the ray).",
    "remove_surface": "solo3 remove-surface (airborne): delete gates from the ground intercept outward, given the "
                      "platform height above ground altitude_m and the vertical beamwidth.",
    "remove_storm_motion": "solo3 remove-storm-motion: subtract the radial part of a uniform motion (from_deg = "
                           "direction it moves FROM, speed in m/s) from the velocity.",
    "remove_aircraft_motion": "solo3 remove-aircraft-motion: add the aircraft velocity (mod 2*Nyquist) to the "
                              "velocity and refold.",
    "remove_platform_motion": "Remove the motion of a moving radar (truck, ship, aircraft) from the velocity, ray by ray: "
                              "adds the platform velocity's component along each beam and refolds. source = file (the DORADE "
                              "navigation block), constant (speed + course_deg), csv (nav = a navigation file) or clutter "
                              "(estimated from the near-range ground echo). Azimuth and elevation must be earth-relative.",
    "gapfill": "Fill masked gates from the nearest good gates along each ray.",
    "fill_nan": "Fill empty (NaN / masked) gates with the median (or mean) of the valid gates around them "
                "in a (2*radius+1)^2 box; the Gap Fill brush's neighborhood option for a whole sweep.",
    "smooth_velmag": "Smoothed |V| (boxcar of length_m in range and arc length).",
    "gatefilter": "Mask gates of 'field' wherever the 'by' field meets a condition "
                  "(<, <=, >, >=, ==, !=, between, outside, nan), like Edit > GateFilter.",
    "clutter_mask": "Delete gates of 'field' where ALL ('combine': 'and') or ANY ('or') of several conditions hold; "
                    "'conditions' is a list of {by, condition, value, value2} (solo3 bad-flag style). 'also' lists more fields "
                    "to clean in place from the same mask (the tests are evaluated before any field changes).",
    "vortex_adjust": "Per-gate VADJ (velocity x the aspect-ratio correction, signed) and VG_ADJ (ground-relative) around "
                     "each tracked vortex center, from a GURT detections CSV ('track'). VG_ADJ = VADJ + the cross-beam part of "
                     "the vortex motion, Vp sin(direction - beam azimuth) (vg_method 'alexander', signed; or 'w21' = Wurman "
                     "2021 Vgmax, a magnitude). Optional height scale: height_alpha (0 = off), gates at or below "
                     "height_floor_m left alone. Gates outside the window (half_km) are masked, or with window 'sweep' kept "
                     "and faded to the plain velocity over taper_km; sweeps with no track entry get empty fields (plain "
                     "velocity with window 'sweep'). factor = 'w21' or 'dreader'. out_ground null = skip VG_ADJ.",
    "oban": "Objective analysis (Cressman / multi-pass Barnes, as in Snyder & Bluestein 2014) of a sweep onto a fine Cartesian "
            "grid, sampled back onto the sweep's own gates as <field>_OBAN (smoothed; gates the analysis cannot support are "
            "masked, small gaps are filled). kappa_km2 is the Barnes smoothing parameter (null = from the data spacing; the "
            "paper used 0.0097), gamma the convergence factor, passes the number of passes, dx_m the grid spacing (null = "
            "0.6 x gate spacing), center_km [x, y] + half_km restrict the grid to a window. grid_out (a folder) also writes the "
            "Cartesian grid of every sweep as .npz. Single-Doppler: radial velocity only.",
    "unfold_regions": "Neighbor-region unfolding of a whole sweep (no chain down the ray): touching gates are joined into regions "
                      "of continuous velocity (jump = continuity limit in Nyquists), each seam votes for how many 2*Nyquist steps joins "
                      "its two regions, and regions are settled strongest seam first from the largest one. A region is changed only "
                      "if min_support of the touching pairs around it agree afterwards; regions under min_region gates are never "
                      "changed. passes = 1 fixes single folds; passes = 2 or 3 then allows double and triple folds (pass p allows "
                      "p x max_fold steps), and a gate changed in one pass is remembered and never changed again by a later pass. "
                      "valid_from names a field whose masked gates are no-signal: they are left out of the analysis and masked in the "
                      "output. pass_field (optional) stores the pass that changed each gate (0 = unchanged). nyquist is the Nyquist "
                      "velocity of THIS field (for a dual-PRF file give V1's, not the file's largest).",
    "region_edit": "An edit confined to a place on the PPI, so hand-drawn and suggested fixes can be replayed. region = {\"disc\": "
                   "[x_km, y_km, r_km]} or {\"polygon\": [[x_km, y_km], ...]} (km east / north of the radar). mode = delete (mask the "
                   "gates), unfold_center (fold toward 'center' by 2*Nyquist), unfold_local (the sweep unfolder with radius / thresh, "
                   "kept only inside the region) or despeckle_local (despeckle with radius / min_good, kept only inside). 'sweeps' "
                   "(e.g. \"1-3,5\", default all) limits which sweeps. Gates are picked by position, so this suits a series from "
                   "one radar location.",
    "azjitter": "Azimuth jiggle correction. mode 'sweeps' (default): antennas that scan back and forth carry an azimuth error whose sign follows the turning direction; the shift (degrees, searched within +-max_shift in steps of step) that makes adjacent clockwise and counter-clockwise sweeps agree best is found on `field` (default: the first reflectivity field) between min_range_km and max_range_km, then added to clockwise sweeps and subtracted from counter-clockwise ones. Needs sweeps of both directions. Give `shift` to apply a known value instead of searching. mode 'rays': per-ray azimuth error of each sweep on its own (for sweeps that all turn the same way): iterations, max_shift_rays (fraction of the ray spacing), smooth (0..1), apply_min_km, apply_max_km and skip_km (a list of [from_km, to_km] pairs) limit where the correction is applied, gates outside keep the recorded values (not with regrid false); regrid (true resamples all fields onto the nominal azimuths by blending the two nearest rays; 'nearest' copies the nearest ray instead, which invents and smooths nothing; false only moves the stored azimuths). The estimate is written to the step statistics.",
    "clutter_smart": "Ground-clutter removal that checks the gates around each candidate before deleting it, so weather at the zero isodop is kept. Candidates are gates with |velocity| <= vel_max (default 1 m/s) and reflectivity >= dbz_min (10 dBZ). Single polarization: the surrounding gates that are moving (|velocity| > vel_max) are fitted with a plane and extrapolated to the candidate; if that predicts a velocity within pred_tol (1 m/s) of zero and the fitted velocity changes by at least min_span (4 m/s) across the window, the candidate agrees with a wind field that crosses zero there and is kept (an isodop), otherwise it is clutter and deleted; a flat near-zero field is judged by reflectivity texture (TDBZ above tdbz_max, 40, deletes). Echo rougher than tdbz_veto (90) is never kept. A candidate is deleted only when at least min_density (0.3) of the gates around it (a 5 x 7 window) are candidates too: clutter comes in patches, and a lone near-zero gate among moving ones is weather (0 turns this off). 'windows' ([rays, gates] pairs, tried in order) are the fit neighborhoods and min_fit the moving gates needed in one; where no window has enough, 'undecided' decides: 'texture' (delete if the reflectivity texture TDBZ is above tdbz_max), 'keep' or 'delete'. Dual polarization: if a RHOHV field exists, the mean RHOHV around the candidate decides: >= rhohv_met (0.95) keep, <= rhohv_clutter (0.9) delete, in between the velocity test. The gates are deleted from every field (or 'fields'); with 'suffix' (e.g. \"_F\") the results go to new fields NAME+suffix and the originals stay. vel, dbz and rhohv name the fields when the automatic choice is wrong.",
    "qc": "One-step automatic quality control with a report. Gates are deleted where RHOHV is below rhohv_min (default 0.7: ground clutter, birds, insects, noise), where SQI or NCP is below sqi_min (0.3), where SNR is below snr_min (0 dB), and optionally where reflectivity is below dbz_min or ZDR is outside zdr_min..zdr_max; null turns a criterion off, and a criterion whose field is not in the file is skipped and reported. All flags are taken from the original data. Then despeckle (default true; despeckle_radius 2, despeckle_min_good 10, despeckle_max_pass 0 = until stable) removes the isolated gates that are left, and the combined mask is deleted from every field (or only from 'fields', a list). rhohv, sqi, snr, dbz and zdr name the field to use when the automatic choice (RHOHV/RHO, SQI/NCP, SNR, DBZ/DZ/REF/ZH, ZDR) is wrong. The per-criterion gate counts are in the run log.",
    "overlap": "Deal with a sweep that turns more than 360 degrees ('ray doubling': the last rays lie over the first ones in azimuth). The overlapping rays are separate looks, not copies. mode 'first' keeps the first 360 degrees of rotation and drops the later rays; 'last' keeps the last 360 degrees; 'split' keeps the first 360 degrees and moves the surplus rays into a sweep of their own right after it, so nothing is lost. margin_deg (default 0) lets a sweep run that far past 360 before anything is touched. Sweeps that turn 360 degrees or less are left alone.",
    "header_value": "solo3 header-value <name> is <real>: change a header value without touching the data. name = cell-spacing "
                    "(m, ranges are rebuilt from the first gate), range-to-first-cell (m), nyquist-velocity (m/s), fixed-angle, "
                    "elevation-angle, corr-elevation, corr-azimuth, diddle-elevation (deg), latitude, longitude (deg) or altitude (km MSL). "
                    "'sweeps' (e.g. \"1-3,5\", default all) limits the sweep-level values. Does not need a field.",
    "vorticity": "Inferred vertical vorticity (1/s, field name VORT) from a dealiased Doppler velocity field of one sweep: 2 x the velocity difference across the beam divided by the cross-beam distance, over a baseline of baseline_m meters (default 50; the number of rays either side of a gate follows the range so the baseline stays the same). It is an estimate that assumes a roughly round vortex, and it depends on the baseline: a short baseline is noisy, a long one smooths a small tornado. min_range_km and max_range_km blank gates outside that range band; max_abs blanks gates whose magnitude is larger (for example 15). A gate is blank when either of its two velocities is missing. Run unfold or unwrap first.",
    "scale": "new = old x scale + offset on every gate (Edit > Offset and Scale Product). scale -1 flips the sign of a "
             "velocity field (already dealiased or not) and changes nothing else; masked gates stay masked.",
    "kdp": "Specific differential phase KDP (deg/km, field name KDP) from a differential phase field (PHIDP, degrees), by the "
           "Wang and Chandrasekar (2009) method: the complex phase exp(j PHIDP) is fitted with an adaptive cubic smoothing spline and "
           "differentiated, so wrapped phase needs no unfolding. Rain cells are found from the phase coherence (and RHOHV, when "
           "'rhohv' names a field); gates outside them get no KDP (mask false = the whole ray). lam (about 1.1; 0.1 = sharper and noisier) "
           "sets the smoothing, lam_rough the first pass, adaptive false = plain spline, unambiguous_deg 360 (simultaneous H/V) or 180 "
           "(alternate H/V), units deg or rad. dispersion_gates / dispersion_thresh / good_gates / bad_gates / rhohv_thresh control the "
           "rain-cell mask, min_gates the shortest cell used, kdp_floor (deg/km) the smallest slope the adaptive weight resolves, kdp_min / kdp_max (default -10 / 40 deg/km, null = off) drop values outside that range. "
           "Smoothing options: method 'lsf' = the operational WSR-88D-style least-squares slope of the unwrapped phase over a window of "
           "lsf_km_low (6.25 km) where ZH (field 'dbz') is at or below lsf_dbz (40) and lsf_km_high (2.25 km) above it (the WSR-88D's 25 and 9 gates of 250 m; lsf_gates_low / lsf_gates_high set it in gates instead), or a fixed lsf_window_km; "
           "pre_smooth_gates = running mean of the phase over N gates before fitting; kdp_smooth_gates / kdp_smooth_method (mean or median) = "
           "running filter of KDP along the ray; kdp_smooth_rays / kdp_smooth_rays_method = the same across N neighboring rays (circular for a "
           "full sweep). min_dbz (needs 'dbz') and max_range_km leave out weak or distant gates.",
    "attenuation": "Correct reflectivity (and, with 'zdr', differential reflectivity) for rain attenuation and differential attenuation "
                   "using the differential phase 'phidp' (degrees). method 'self_consistent' (default): in each rain cell the ZPHI "
                   "profile of specific attenuation is built for a range of alpha (A_H = alpha KDP) and the one that best reproduces the "
                   "measured PHIDP is kept (Bringi et al. 2001; Park et al. 2005); gamma (A_DP = gamma A_H^d) comes from forcing the "
                   "corrected ZDR at the end of the cell to zdr_p x ZH - zdr_q dB (0 by default). 'zphi': fixed alpha and gamma. 'kdp': "
                   "A_H = alpha KDP from the field 'kdp'. band X, C or S picks the coefficients (alpha, alpha_min/alpha_max, b, gamma, d, "
                   "alpha_dp); each can be overridden. Rain cells come from the phase coherence and 'rhohv'; the attenuation of a cell is "
                   "carried into the gates behind it (carry); a cell ends at its last gate with ZH of at least min_dbz (10, null = off) and gates below min_dbz are left uncorrected, or deleted when more than weak_pia_db (3 dB, null = never) of attenuation has built up in front of them (their signal is at the noise floor). despeckle (default true) then removes isolated gates from the corrected fields, as the corrected fields of the radar processors do: gates with fewer than despeckle_min_good good neighbors within despeckle_radius gates are deleted (the same iterative despeckle as the despeckle step, despeckle_max_pass 0 = until stable); gates deleted from the corrected ZH are also removed from the corrected ZDR and the optional outputs. phidp_smooth_km and end_km (1 km each) set the length of the running mean on the phase and of the end-of-cell window that gives the total phase change; phidp_smooth_gates / end_gates give them in gates instead. smooth_rays (default 5, 0 = off) replaces the alpha and gamma fitted for each ray's cell by their median over that many neighboring rays and redoes the correction with them, which removes the ray-to-ray streaks in the corrected ZDR. Writes <field>_AC (out), <zdr>_AC (out_zdr), and optionally the two-way "
                   "path attenuation added to ZH (pia_out) and the cell alpha / gamma (alpha_out, gamma_out). Hail and melting layers "
                   "are corrected as if they were rain.",
    "copy": "Copy a field under a new name.",
    "drop": "Remove fields (list) from the output.",
}


# recipe symbol -> label used by edit/gatefilter.py (and the GUI dialog)
GATE_CONDITIONS = {
    "<": "Less than (<)", "<=": "Less than or equal (<=)",
    ">": "Greater than (>)", ">=": "Greater than or equal (>=)",
    "==": "Equal to (==)", "!=": "Not equal to (!=)",
    "between": "Between (inclusive)", "outside": "Outside range", "nan": "Is NaN / missing",
}


class RecipeError(ValueError):
    pass


def load_recipe(path):
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    if path.lower().endswith((".yml", ".yaml")):
        try:
            import yaml
        except ImportError as e:
            raise RecipeError("YAML recipes need PyYAML (pip install pyyaml); JSON needs nothing.") from e
        rec = yaml.safe_load(text)
    else:
        try:
            rec = json.loads(text)
        except json.JSONDecodeError as e:
            raise RecipeError(f"{path}: not valid JSON ({e})") from e
    rec = validate_recipe(rec)
    # a relative 'track' file is looked for next to the recipe first, then where the command is run from
    here = os.path.dirname(os.path.abspath(path))
    for st in rec["steps"]:
        key = ("track" if st["op"] == "vortex_adjust" else "protect_track" if st["op"] == "unfold"
               else "nav" if st["op"] == "remove_platform_motion" else None)
        t = st.get(key) if key else None
        if t and not os.path.isabs(t):
            for base in (here, os.getcwd()):
                if os.path.exists(os.path.join(base, t)):
                    st[key] = os.path.join(base, t)
                    break
    return rec


def validate_recipe(rec):
    """Return a normalized copy (defaults filled in) or raise RecipeError."""
    if not isinstance(rec, dict):
        raise RecipeError("recipe must be a JSON object")
    ver = rec.get("gurt_recipe", RECIPE_VERSION)
    if ver != RECIPE_VERSION:
        raise RecipeError(f"unsupported recipe version {ver!r} (this GURT reads {RECIPE_VERSION})")
    steps = rec.get("steps")
    if not isinstance(steps, list) or not steps:
        raise RecipeError("recipe needs a non-empty 'steps' list")
    out_steps = []
    for i, st in enumerate(steps, 1):
        if not isinstance(st, dict) or "op" not in st:
            raise RecipeError(f"step {i}: needs an 'op'")
        op = st["op"]
        if op not in OPS:
            raise RecipeError(f"step {i}: unknown op {op!r} (known: {', '.join(OPS)})")
        req, opt = OPS[op]
        extra = set(st) - {"op", "note"} - set(req) - set(opt)
        if extra:
            raise RecipeError(f"step {i} ({op}): unknown parameter(s) {sorted(extra)}")
        for k in req:
            if k not in st or st[k] in (None, "", []):
                raise RecipeError(f"step {i} ({op}): missing required parameter '{k}'")
        s = {"op": op}
        if st.get("note"):
            s["note"] = str(st["note"])
        for k in req:
            s[k] = st[k]
        for k, d in opt.items():
            s[k] = st.get(k, d)
        _check_values(i, s)
        out_steps.append(s)
    inp = dict({"glob": "*", "recursive": False}, **(rec.get("input") or {}))
    outp = dict({"format": "cfradial"}, **(rec.get("output") or {}))
    if outp["format"] not in ("cfradial", "dorade"):
        raise RecipeError("output.format must be 'cfradial' or 'dorade'")
    if outp.get("sweeps") is not None:
        parse_sweep_selection(outp["sweeps"])               # syntax check only; the range is checked per volume
    if outp["format"] == "dorade":
        outp = dict({"compat": "standard", "fields": None}, **outp)
        if outp["compat"] not in ("standard", "dreader"):
            raise RecipeError("output.compat must be 'standard' or 'dreader'")
        if outp["fields"] is not None and not (isinstance(outp["fields"], list)
                                               and all(isinstance(x, str) for x in outp["fields"])):
            raise RecipeError("output.fields must be a list of field names")
    return {"gurt_recipe": RECIPE_VERSION, "input": inp, "steps": out_steps, "output": outp}


def _check_values(i, s):
    op = s["op"]
    def pos(k, allow_zero=False):
        v = s.get(k)
        if v is None:
            return
        if not isinstance(v, (int, float)) or isinstance(v, bool) or v < 0 or (v == 0 and not allow_zero):
            raise RecipeError(f"step {i} ({op}): '{k}' must be a {'non-negative' if allow_zero else 'positive'} number")
    if op == "despeckle":
        pos("radius"); pos("min_good", True); pos("max_pass", True)
    elif op == "deglitch":
        pos("radius"); pos("thresh"); pos("max_pass", True); pos("nyquist")
        pos("gapfill_n_neighbors"); pos("gapfill_n_passes")
        if s["gapfill_method"] not in ("median", "mean"):
            raise RecipeError(f"step {i} (deglitch): gapfill_method must be 'median' or 'mean'")
    elif op == "oban":
        pos("kappa_km2"); pos("gamma"); pos("dx_m"); pos("half_km"); pos("min_range_km", True); pos("max_range_km"); pos("min_sum", True)
        if s["method"] not in ("barnes", "cressman"):
            raise RecipeError(f"step {i} (oban): method must be 'barnes' or 'cressman'")
        for k in ("passes", "min_count"):
            if not isinstance(s[k], int) or isinstance(s[k], bool) or s[k] < 1:
                raise RecipeError(f"step {i} (oban): {k} must be a whole number >= 1")
        c = s["center_km"]
        if c is not None and not (isinstance(c, list) and len(c) == 2 and all(isinstance(v, (int, float)) for v in c)):
            raise RecipeError(f"step {i} (oban): center_km must be [x_km, y_km]")
        if (c is None) != (s["half_km"] is None):
            raise RecipeError(f"step {i} (oban): center_km and half_km go together (or give neither for the whole sweep)")
    elif op == "unwrap":
        pos("nyquist")
        qr = s["quality_range"]
        if not (isinstance(qr, list) and len(qr) == 2 and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in qr) and qr[1] > qr[0]):
            raise RecipeError(f"step {i} (unwrap): quality_range must be [low, high] with high > low")
        if isinstance(s["min_quality"], bool) or not isinstance(s["min_quality"], (int, float)) or not 0 <= s["min_quality"] <= 1:
            raise RecipeError(f"step {i} (unwrap): min_quality must be between 0 and 1")
        if isinstance(s["fill"], bool) or not isinstance(s["fill"], int) or not 0 <= s["fill"] <= 10:
            raise RecipeError(f"step {i} (unwrap): fill must be a whole number from 0 to 10")
        if s["quality"] is not None and not isinstance(s["quality"], str):
            raise RecipeError(f"step {i} (unwrap): quality must be a field name, 'none' or null")
        if s["wrap"] is not None and not isinstance(s["wrap"], bool):
            raise RecipeError(f"step {i} (unwrap): wrap must be true, false or null")
        if not isinstance(s["anchor"], bool):
            raise RecipeError(f"step {i} (unwrap): anchor must be true or false")
    elif op == "unfold":
        pos("radius", True); pos("thresh"); pos("nyquist"); pos("az_tol", True); pos("fixed_angle_tol", True)
        pos("max_pos_folds", True); pos("max_neg_folds", True)
        if not isinstance(s["az_rays"], int) or isinstance(s["az_rays"], bool) or s["az_rays"] < 0:
            raise RecipeError(f"step {i} (unfold): az_rays must be a whole number >= 0")
        if not isinstance(s["shear_aware"], bool):
            raise RecipeError(f"step {i} (unfold): shear_aware must be true or false")
        if s["shear_aware"] and s["az_rays"] == 0:
            raise RecipeError(f"step {i} (unfold): shear_aware needs az_rays of at least 1")
        pos("protect_km"); pos("time_tol_s")
        if s["protect_track"] is not None and not isinstance(s["protect_track"], str):
            raise RecipeError(f"step {i} (unfold): protect_track must be the path of a detections CSV")
        if s["reference"] not in ("none", "previous_sweep", "wind"):
            raise RecipeError(f"step {i} (unfold): reference must be 'none', 'previous_sweep' or 'wind'")
        if s["reference"] == "wind":
            for k in ("wind_dir", "wind_speed"):
                if not isinstance(s[k], (int, float)) or isinstance(s[k], bool):
                    raise RecipeError(f"step {i} (unfold): reference 'wind' needs a numeric '{k}'")
    elif op == "unfold_regions":
        pos("nyquist"); pos("jump"); pos("min_region", True)
        for k_ in ("max_fold", "passes"):
            if not isinstance(s[k_], int) or isinstance(s[k_], bool) or s[k_] < 1:
                raise RecipeError(f"step {i} (unfold_regions): {k_} must be a whole number >= 1")
        if not isinstance(s["min_support"], (int, float)) or isinstance(s["min_support"], bool) or not 0 <= s["min_support"] <= 1:
            raise RecipeError(f"step {i} (unfold_regions): min_support must be between 0 and 1")
        for k_ in ("valid_from", "pass_field"):
            if s[k_] is not None and not isinstance(s[k_], str):
                raise RecipeError(f"step {i} (unfold_regions): {k_} must be a field name")
    elif op == "region_edit":
        from edit.region import MODES, check_region
        if s["mode"] not in MODES:
            raise RecipeError(f"step {i} (region_edit): mode must be one of {', '.join(MODES)}")
        try:
            check_region(s["region"])
        except ValueError as e:
            raise RecipeError(f"step {i} (region_edit): {e}")
        pos("nyquist"); pos("radius", True); pos("thresh"); pos("min_good", True); pos("jump"); pos("min_region", True)
        for k_ in ("max_fold", "passes"):
            if not isinstance(s[k_], int) or isinstance(s[k_], bool) or s[k_] < 1:
                raise RecipeError(f"step {i} (region_edit): {k_} must be a whole number >= 1")
        if not isinstance(s["min_support"], (int, float)) or isinstance(s["min_support"], bool) or not 0 <= s["min_support"] <= 1:
            raise RecipeError(f"step {i} (region_edit): min_support must be between 0 and 1")
        if s["mode"] in ("unfold_center", "unfold_local") and s["nyquist"] is None:
            pass                                                  # taken from the file when it has one
        if s["sweeps"] is not None:
            parse_sweep_selection(s["sweeps"])
    elif op == "kdp":
        pos("lam"); pos("lam_rough"); pos("kdp_floor"); pos("rhohv_thresh", True)
        if s["units"] not in ("deg", "rad"):
            raise RecipeError(f"step {i} (kdp): units must be 'deg' or 'rad'")
        if s["unambiguous_deg"] not in (180, 180.0, 360, 360.0):
            raise RecipeError(f"step {i} (kdp): unambiguous_deg must be 180 or 360")
        for k in ("dispersion_gates", "good_gates", "bad_gates", "min_gates"):
            if not isinstance(s[k], int) or isinstance(s[k], bool) or s[k] < 1:
                raise RecipeError(f"step {i} (kdp): {k} must be a whole number >= 1")
        if not isinstance(s["dispersion_thresh"], (int, float)) or isinstance(s["dispersion_thresh"], bool) or not 0 < s["dispersion_thresh"] < 1:
            raise RecipeError(f"step {i} (kdp): dispersion_thresh must be between 0 and 1")
        for k in ("adaptive", "mask"):
            if not isinstance(s[k], bool):
                raise RecipeError(f"step {i} (kdp): {k} must be true or false")
        if s["rhohv"] is not None and not isinstance(s["rhohv"], str):
            raise RecipeError(f"step {i} (kdp): rhohv must be a field name")
        if s["method"] not in ("spline", "lsf"):
            raise RecipeError(f"step {i} (kdp): method must be 'spline' or 'lsf'")
        for k in ("kdp_smooth_method", "kdp_smooth_rays_method"):
            if s[k] not in ("mean", "median"):
                raise RecipeError(f"step {i} (kdp): {k} must be 'mean' or 'median'")
        for k in ("lsf_gates_low", "lsf_gates_high"):
            if s[k] is not None and (not isinstance(s[k], int) or isinstance(s[k], bool) or s[k] < 3):
                raise RecipeError(f"step {i} (kdp): {k} must be a whole number >= 3 or null")
        pos("lsf_km_low"); pos("lsf_km_high")
        for k in ("pre_smooth_gates", "kdp_smooth_gates", "kdp_smooth_rays"):
            if not isinstance(s[k], int) or isinstance(s[k], bool) or s[k] < 0:
                raise RecipeError(f"step {i} (kdp): {k} must be a whole number >= 0 (0 = off)")
        pos("lsf_window_km"); pos("max_range_km")
        for k in ("lsf_dbz", "min_dbz"):
            if s[k] is not None and (not isinstance(s[k], (int, float)) or isinstance(s[k], bool)):
                raise RecipeError(f"step {i} (kdp): {k} must be a number")
        if s["dbz"] is not None and not isinstance(s["dbz"], str):
            raise RecipeError(f"step {i} (kdp): dbz must be a field name")
        if s["min_dbz"] is not None and not s["dbz"]:
            raise RecipeError(f"step {i} (kdp): min_dbz needs 'dbz' (the reflectivity field)")
        for k in ("kdp_min", "kdp_max"):
            if s[k] is not None and (not isinstance(s[k], (int, float)) or isinstance(s[k], bool)):
                raise RecipeError(f"step {i} (kdp): {k} must be a number or null")
        if s["kdp_min"] is not None and s["kdp_max"] is not None and s["kdp_min"] >= s["kdp_max"]:
            raise RecipeError(f"step {i} (kdp): kdp_min must be below kdp_max")
    elif op == "attenuation":
        if s["method"] not in ("self_consistent", "zphi", "kdp"):
            raise RecipeError(f"step {i} (attenuation): method must be 'self_consistent', 'zphi' or 'kdp'")
        if s["band"] not in ("X", "C", "S"):
            raise RecipeError(f"step {i} (attenuation): band must be 'X', 'C' or 'S'")
        if s["units"] not in ("deg", "rad"):
            raise RecipeError(f"step {i} (attenuation): units must be 'deg' or 'rad'")
        if s["unambiguous_deg"] not in (180, 180.0, 360, 360.0):
            raise RecipeError(f"step {i} (attenuation): unambiguous_deg must be 180 or 360")
        for k in ("alpha", "alpha_min", "alpha_max", "b", "gamma", "d", "alpha_dp", "max_pia_db"):
            if s[k] is not None and (not isinstance(s[k], (int, float)) or isinstance(s[k], bool) or s[k] <= 0):
                raise RecipeError(f"step {i} (attenuation): {k} must be a positive number" + (" or null" if k != "max_pia_db" else ""))
        if s["alpha_min"] is not None and s["alpha_max"] is not None and s["alpha_min"] >= s["alpha_max"]:
            raise RecipeError(f"step {i} (attenuation): alpha_min must be below alpha_max")
        for k in ("zdr_p", "zdr_q"):
            if not isinstance(s[k], (int, float)) or isinstance(s[k], bool):
                raise RecipeError(f"step {i} (attenuation): {k} must be a number")
        if s["weak_pia_db"] is not None and (not isinstance(s["weak_pia_db"], (int, float)) or isinstance(s["weak_pia_db"], bool) or s["weak_pia_db"] < 0):
            raise RecipeError(f"step {i} (attenuation): weak_pia_db must be 0 or more, or null")
        if not isinstance(s["smooth_rays"], int) or isinstance(s["smooth_rays"], bool) or s["smooth_rays"] < 0 or (s["smooth_rays"] and s["smooth_rays"] < 3):
            raise RecipeError(f"step {i} (attenuation): smooth_rays must be 0 (off) or a whole number >= 3")
        if s["min_dbz"] is not None and (not isinstance(s["min_dbz"], (int, float)) or isinstance(s["min_dbz"], bool)):
            raise RecipeError(f"step {i} (attenuation): min_dbz must be a number or null")
        if not isinstance(s["min_dphi_deg"], (int, float)) or isinstance(s["min_dphi_deg"], bool) or s["min_dphi_deg"] < 0:
            raise RecipeError(f"step {i} (attenuation): min_dphi_deg must be 0 or more")
        for k in ("phidp_smooth_km", "end_km"):
            if not isinstance(s[k], (int, float)) or isinstance(s[k], bool) or s[k] <= 0:
                raise RecipeError(f"step {i} (attenuation): {k} must be a positive number")
        for k in ("phidp_smooth_gates", "end_gates"):
            if s[k] is not None and (not isinstance(s[k], int) or isinstance(s[k], bool) or s[k] < 1):
                raise RecipeError(f"step {i} (attenuation): {k} must be a whole number >= 1 or null")
        for k in ("n_alpha", "dispersion_gates", "good_gates", "bad_gates", "min_gates"):
            if not isinstance(s[k], int) or isinstance(s[k], bool) or s[k] < 1:
                raise RecipeError(f"step {i} (attenuation): {k} must be a whole number >= 1")
        if not isinstance(s["dispersion_thresh"], (int, float)) or isinstance(s["dispersion_thresh"], bool) or not 0 < s["dispersion_thresh"] < 1:
            raise RecipeError(f"step {i} (attenuation): dispersion_thresh must be between 0 and 1")
        if not isinstance(s["carry"], bool) or not isinstance(s["despeckle"], bool):
            raise RecipeError(f"step {i} (attenuation): carry and despeckle must be true or false")
        for k in ("despeckle_radius", "despeckle_min_good", "despeckle_max_pass"):
            if not isinstance(s[k], int) or isinstance(s[k], bool) or s[k] < 0:
                raise RecipeError(f"step {i} (attenuation): {k} must be a whole number >= 0")
        if s["despeckle_radius"] < 1 and s["despeckle"]:
            raise RecipeError(f"step {i} (attenuation): despeckle_radius must be at least 1")
        for k in ("phidp", "zdr", "rhohv", "kdp", "out", "out_zdr", "pia_out", "alpha_out", "gamma_out"):
            if s[k] is not None and not isinstance(s[k], str):
                raise RecipeError(f"step {i} (attenuation): {k} must be a field name")
        if not s["phidp"] and s["method"] != "kdp":
            raise RecipeError(f"step {i} (attenuation): phidp (the differential phase field) is needed")
        if s["method"] == "kdp" and not s["kdp"]:
            raise RecipeError(f"step {i} (attenuation): method 'kdp' needs the 'kdp' field")
        if s["out_zdr"] and not s["zdr"]:
            raise RecipeError(f"step {i} (attenuation): out_zdr needs 'zdr'")
    elif op == "vorticity":
        pos("baseline_m"); pos("max_abs"); pos("min_range_km", True); pos("max_range_km")
        if s["out"] is not None and not isinstance(s["out"], str):
            raise RecipeError(f"step {i} (vorticity): out must be a field name")
    elif op == "scale":
        for k in ("scale", "offset"):
            v = s[k]
            if not isinstance(v, (int, float)) or isinstance(v, bool) or not np.isfinite(v):
                raise RecipeError(f"step {i} (scale): '{k}' must be a finite number")
    elif op == "remove_ring":
        pos("start_km", True); pos("end_km", True)
        if s["end_km"] is not None and s["end_km"] < s["start_km"]:
            raise RecipeError(f"step {i} (remove_ring): end_km is before start_km")
    elif op == "remove_surface":
        pos("altitude_m", True); pos("beamwidth")
        if not isinstance(s["gate_shift"], int) or isinstance(s["gate_shift"], bool):
            raise RecipeError(f"step {i} (remove_surface): gate_shift must be a whole number")
    elif op == "remove_storm_motion":
        for k in ("from_deg", "speed"):
            if not isinstance(s[k], (int, float)) or isinstance(s[k], bool):
                raise RecipeError(f"step {i} (remove_storm_motion): '{k}' must be a number")
    elif op == "remove_aircraft_motion":
        pos("nyquist")
        if not isinstance(s["velocity"], (int, float)) or isinstance(s["velocity"], bool):
            raise RecipeError(f"step {i} (remove_aircraft_motion): 'velocity' must be a number")
    elif op == "remove_platform_motion":
        pos("nyquist"); pos("clutter_rmax_km"); pos("borrow_max_gap_s")
        if s["source"] not in ("file", "constant", "csv", "clutter"):
            raise RecipeError(f"step {i} (remove_platform_motion): source must be file, constant, csv or clutter")
        for k in ("speed", "course_deg", "time_offset_s", "scale"):
            if not isinstance(s[k], (int, float)) or isinstance(s[k], bool):
                raise RecipeError(f"step {i} (remove_platform_motion): '{k}' must be a number")
        if s["source"] == "csv" and not s["nav"]:
            raise RecipeError(f"step {i} (remove_platform_motion): source 'csv' needs 'nav' (the navigation file)")
    elif op == "gapfill":
        pos("n_neighbors"); pos("n_passes")
        if s["method"] not in ("median", "mean"):
            raise RecipeError(f"step {i} (gapfill): method must be 'median' or 'mean'")
    elif op == "fill_nan":
        pos("radius"); pos("min_neighbors"); pos("n_passes")
        if s["method"] not in ("median", "mean"):
            raise RecipeError(f"step {i} (fill_nan): method must be 'median' or 'mean'")
        if int(s["min_neighbors"]) > (2 * int(s["radius"]) + 1) ** 2 - 1:
            raise RecipeError(f"step {i} (fill_nan): min_neighbors is more than the gates in the box")
    elif op == "smooth_velmag":
        pos("length_m")
        if not (0 < float(s["min_frac"]) <= 1):
            raise RecipeError(f"step {i} (smooth_velmag): min_frac must be in (0, 1]")
    elif op == "gatefilter":
        if s["condition"] not in GATE_CONDITIONS:
            raise RecipeError(f"step {i} (gatefilter): condition must be one of "
                              f"{', '.join(repr(c) for c in GATE_CONDITIONS)}")
        for k in ("value", "value2"):
            if not isinstance(s[k], (int, float)) or isinstance(s[k], bool):
                raise RecipeError(f"step {i} (gatefilter): '{k}' must be a number")
    elif op == "clutter_mask":
        if s["combine"] not in ("and", "or"):
            raise RecipeError(f"step {i} (clutter_mask): combine must be 'and' or 'or'")
        if s["also"] is not None and (not isinstance(s["also"], list) or not all(isinstance(x, str) for x in s["also"])):
            raise RecipeError(f"step {i} (clutter_mask): 'also' must be a list of field names")
        cs = s["conditions"]
        if not isinstance(cs, list) or not cs or not all(isinstance(c, dict) for c in cs):
            raise RecipeError(f"step {i} (clutter_mask): 'conditions' must be a non-empty list of {{by, condition, value, value2}}")
        for j, c in enumerate(cs, 1):
            if not isinstance(c.get("by"), str) or c.get("condition") not in GATE_CONDITIONS:
                raise RecipeError(f"step {i} (clutter_mask): condition {j} needs 'by' (a field) and 'condition' "
                                  f"(one of {', '.join(repr(k) for k in GATE_CONDITIONS)})")
            for k in ("value", "value2"):
                v = c.get(k, 0.0)
                if not isinstance(v, (int, float)) or isinstance(v, bool):
                    raise RecipeError(f"step {i} (clutter_mask): condition {j} '{k}' must be a number")
    elif op == "vortex_adjust":
        pos("beamwidth"); pos("half_km"); pos("fit_radius_km"); pos("time_tol_s", True); pos("taper_km")
        if s["vg_method"] not in ("alexander", "w21"):
            raise RecipeError(f"step {i} (vortex_adjust): vg_method must be 'alexander' or 'w21'")
        pos("height_floor_m")
        ha = s["height_alpha"]
        if isinstance(ha, bool) or not isinstance(ha, (int, float)) or ha != ha or abs(ha) > 5:
            raise RecipeError(f"step {i} (vortex_adjust): height_alpha must be a number between -5 and 5 (0 = off)")
        if s["window"] not in ("box", "sweep"):
            raise RecipeError(f"step {i} (vortex_adjust): window must be 'box' or 'sweep'")
        if not isinstance(s["track"], str):
            raise RecipeError(f"step {i} (vortex_adjust): 'track' must be the path of a GURT detections CSV")
        if s["factor"] not in ("w21", "dreader"):
            raise RecipeError(f"step {i} (vortex_adjust): factor must be 'w21' or 'dreader'")
        if s["track_id"] is not None and (not isinstance(s["track_id"], int) or isinstance(s["track_id"], bool)):
            raise RecipeError(f"step {i} (vortex_adjust): track_id must be a whole number")
        if s["out_ground"] is not None and (not isinstance(s["out_ground"], str) or not s["out_ground"]):
            raise RecipeError(f"step {i} (vortex_adjust): out_ground must be a field name or null")
        if not isinstance(s["out"], str) or not s["out"]:
            raise RecipeError(f"step {i} (vortex_adjust): out must be a field name")
    elif op == "azjitter":
        if s["mode"] not in ("sweeps", "rays"):
            raise RecipeError(f"step {i} (azjitter): mode must be 'sweeps' or 'rays'")
        if s["field"] is not None and (not isinstance(s["field"], str) or not s["field"]):
            raise RecipeError(f"step {i} (azjitter): field must be a field name or null")
        def _num(k, lo=None, hi=None, allow_none=False):
            v = s[k]
            if v is None and allow_none:
                return
            if isinstance(v, bool) or not isinstance(v, (int, float)) or v != v or (lo is not None and v < lo) or (hi is not None and v > hi):
                raise RecipeError(f"step {i} (azjitter): {k} must be a number" + (f" of at least {lo}" if lo is not None else ""))
        _num("shift", allow_none=True); _num("max_shift", 0.0, 45.0); _num("step", 1e-3, 5.0); _num("min_range_km", 0.0)
        _num("max_range_km", 0.0, allow_none=True); _num("max_shift_rays", 0.0, 2.0); _num("smooth", 0.0, 1.0)
        if not isinstance(s["iterations"], int) or isinstance(s["iterations"], bool) or s["iterations"] < 1:
            raise RecipeError(f"step {i} (azjitter): iterations must be a whole number >= 1")
        _num("apply_min_km", 0.0, allow_none=True); _num("apply_max_km", 0.0, allow_none=True)
        sk = s["skip_km"]
        if sk is not None and not (isinstance(sk, list) and all(isinstance(p, list) and len(p) == 2 and all(
                isinstance(x, (int, float)) and not isinstance(x, bool) and x >= 0 for x in p) for p in sk)):
            raise RecipeError(f"step {i} (azjitter): skip_km must be a list of [from_km, to_km] pairs, e.g. [[12, 15]]")
        if (s["apply_min_km"] is not None or s["apply_max_km"] is not None or sk) and s["regrid"] is False:
            raise RecipeError(f"step {i} (azjitter): a range limit needs the fields resampled; use regrid true or 'nearest'")
        if not (isinstance(s["regrid"], bool) or s["regrid"] == "nearest"):
            raise RecipeError(f"step {i} (azjitter): regrid must be true, false or 'nearest'")
    elif op == "qc":
        for k in ("rhohv_min", "sqi_min", "snr_min", "dbz_min", "zdr_min", "zdr_max"):
            if s[k] is not None and (not isinstance(s[k], (int, float)) or isinstance(s[k], bool)):
                raise RecipeError(f"step {i} (qc): '{k}' must be a number or null")
        if s["zdr_min"] is not None and s["zdr_max"] is not None and s["zdr_min"] >= s["zdr_max"]:
            raise RecipeError(f"step {i} (qc): zdr_min must be below zdr_max")
        if not isinstance(s["despeckle"], bool):
            raise RecipeError(f"step {i} (qc): despeckle must be true or false")
        pos("despeckle_radius"); pos("despeckle_min_good", True); pos("despeckle_max_pass", True)
        if s["fields"] is not None and not (isinstance(s["fields"], list) and all(isinstance(x, str) for x in s["fields"])):
            raise RecipeError(f"step {i} (qc): 'fields' must be a list of field names or null")
        for k in ("rhohv", "sqi", "snr", "dbz", "zdr"):
            if s[k] is not None and not isinstance(s[k], str):
                raise RecipeError(f"step {i} (qc): '{k}' must be a field name or null")
    elif op == "clutter_smart":
        for k in ("vel_max", "dbz_min", "pred_tol", "min_span", "tdbz_max", "tdbz_veto", "min_density", "rhohv_met", "rhohv_clutter"):
            if isinstance(s[k], bool) or not isinstance(s[k], (int, float)):
                raise RecipeError(f"step {i} (clutter_smart): '{k}' must be a number")
        pos("vel_max"); pos("min_fit")
        if s["undecided"] not in ("texture", "keep", "delete"):
            raise RecipeError(f"step {i} (clutter_smart): undecided must be texture, keep or delete")
        w = s["windows"]
        if not (isinstance(w, list) and w and all(isinstance(x, list) and len(x) == 2 and all(isinstance(y, int) and not isinstance(y, bool) and y >= 3 for y in x) for x in w)):
            raise RecipeError(f"step {i} (clutter_smart): 'windows' must be a list of [rays, gates] pairs, each at least 3")
        if s["suffix"] is not None and (not isinstance(s["suffix"], str) or not s["suffix"]):
            raise RecipeError(f"step {i} (clutter_smart): 'suffix' must be a non-empty string or null")
        if s["fields"] is not None and not (isinstance(s["fields"], list) and all(isinstance(x, str) for x in s["fields"])):
            raise RecipeError(f"step {i} (clutter_smart): 'fields' must be a list of field names or null")
        for k in ("vel", "dbz", "rhohv"):
            if s[k] is not None and not isinstance(s[k], str):
                raise RecipeError(f"step {i} (clutter_smart): '{k}' must be a field name or null")
    elif op == "overlap":
        if s["mode"] not in ("first", "last", "split"):
            raise RecipeError(f"step {i} (overlap): mode must be 'first', 'last' or 'split'")
        if isinstance(s["margin_deg"], bool) or not isinstance(s["margin_deg"], (int, float)) or not 0 <= s["margin_deg"] < 360:
            raise RecipeError(f"step {i} (overlap): margin_deg must be between 0 and 360")
    elif op == "header_value":
        from edit.metadata import header_name
        try:
            s["name"] = header_name(s["name"])
        except ValueError as e:
            raise RecipeError(f"step {i} (header_value): {e}")
        v = s["value"]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or v != v:
            raise RecipeError(f"step {i} (header_value): 'value' must be a number")
        if s["name"] == "cell-spacing" and v <= 0:
            raise RecipeError(f"step {i} (header_value): cell-spacing must be positive (meters)")
        if s["name"] == "nyquist-velocity" and v <= 0:
            raise RecipeError(f"step {i} (header_value): nyquist-velocity must be positive (m/s)")
        if s["name"] == "latitude" and not -90 <= v <= 90:
            raise RecipeError(f"step {i} (header_value): latitude must be between -90 and 90")
        if s["sweeps"] is not None:
            parse_sweep_selection(s["sweeps"])
    elif op == "drop":
        if not isinstance(s["fields"], list) or not all(isinstance(x, str) for x in s["fields"]):
            raise RecipeError(f"step {i} (drop): 'fields' must be a list of field names")


def step_out_name(s):
    if s["op"] in ("drop", "header_value", "overlap", "azjitter", "qc", "clutter_smart"):
        return None
    if s.get("out"):
        return s["out"]
    if s["op"] == "smooth_velmag":
        return s["field"] + "-vmag"
    if s["op"] == "oban":
        return s["field"] + "_OBAN"
    if s["op"] == "kdp":
        return "KDP"
    if s["op"] == "vorticity":
        return "VORT"
    if s["op"] == "attenuation":
        return s["out"] or (s["field"] + "_AC")
    return s["field"]


def describe_step(s):
    op = s["op"]
    if op == "drop":
        return "drop " + ", ".join(s["fields"])
    if op == "azjitter":
        return f"azjitter {s['mode']}" + (f" shift {s['shift']:g} deg" if s["shift"] is not None and s["mode"] == "sweeps" else "")
    if op == "qc":
        on = [f"{k} {s[k]:g}" for k in ("rhohv_min", "sqi_min", "snr_min", "dbz_min") if s[k] is not None]
        return "qc " + ", ".join(on + (["despeckle"] if s["despeckle"] else []))
    if op == "clutter_smart":
        return f"clutter_smart vel<={s['vel_max']:g}, dbz>={s['dbz_min']:g}" + (f" -> *{s['suffix']}" if s["suffix"] else "")
    if op == "overlap":
        return f"overlap {s['mode']}" + (f" (margin {s['margin_deg']:g} deg)" if s["margin_deg"] else "")
    if op == "header_value":
        from edit.metadata import HEADER_NAMES
        return (f"header_value {s['name']} is {s['value']} {HEADER_NAMES[s['name']][0]}".rstrip()
                + (f"  (sweeps {s['sweeps']})" if s["sweeps"] is not None else ""))
    if op == "gatefilter":
        return (f"gatefilter {s['field']}: mask where {s['by']} {s['condition']} {s['value']}"
                + (f" .. {s['value2']}" if s["condition"] in ("between", "outside") else "")
                + f" -> {step_out_name(s)}")
    if op == "clutter_mask":
        tests = f" {s['combine'].upper()} ".join(
            f"{c['by']} {c['condition']} {c.get('value', 0.0)}" + (f"..{c.get('value2', 0.0)}" if c["condition"] in ("between", "outside") else "")
            for c in s["conditions"])
        return f"clutter_mask {s['field']}: delete where {tests} -> {step_out_name(s)}"
    if op == "vortex_adjust":
        outs = s["out"] + (f", {s['out_ground']}" if s["out_ground"] else "")
        return (f"vortex_adjust {s['field']} -> {outs}  (track={os.path.basename(s['track'])}, factor={s['factor']}, "
                f"half_km={s['half_km']}, window={s['window']}, vg={s['vg_method']}"
                + (f", height_alpha={s['height_alpha']}" if s['height_alpha'] else "") + ")")
    params = ", ".join(f"{k}={v}" for k, v in s.items()
                       if k not in ("op", "field", "out", "note") and v is not None)
    return f"{op} {s['field']} -> {step_out_name(s)}" + (f"  ({params})" if params else "")


def list_input_files(rec, folder):
    inp = rec["input"]
    pat = inp.get("glob") or "*"
    found = []
    if inp.get("recursive"):
        for d, _, fs in os.walk(folder):
            found += [os.path.join(d, f) for f in fs if fnmatch.fnmatch(f, pat)]
    else:
        found = [os.path.join(folder, f) for f in os.listdir(folder)
                 if fnmatch.fnmatch(f, pat) and os.path.isfile(os.path.join(folder, f))]
    return sorted(p for p in found if not os.path.basename(p).startswith("."))


def group_inputs(files):
    """Group input files into volumes. DORADE sweepfiles hold one sweep each, named
    swp.<yyyymmddhhmmss-ish>.<radar>.<ms>.<angle>_<mode>_v<n>; those sharing swp.<time>.<radar> are one volume
    and are processed together (so the volume is written once, not once per sweep). CfRadial files named
    <name>_v<n>_s<m>.nc (one sweep each) are grouped by <name>_v<n> the same way. Any other file is its own
    group. Returns a list of path lists, in input order."""
    import re
    groups, order = {}, []
    for p in files:
        base = os.path.basename(p)
        parts = base.split(".")
        m = re.match(r"^(.*_v\d+)_s\d+(\.nc)$", base, re.I)          # cfrad.<time>_<radar>_v18_s23.nc: one sweep of volume v18
        if parts[0] == "swp" and len(parts) >= 6:
            key = (os.path.dirname(p),) + tuple(parts[:3])
        elif m:
            key = (os.path.dirname(p), m.group(1) + m.group(2))
        else:
            key = (p,)
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(p)
    return [groups[k] for k in order]


def _load_group(paths):
    """Load one volume from one or more files; sweepfiles are merged, ordered by fixed angle."""
    from gurt_core import load_radar_file
    vols = [load_radar_file(p) for p in paths]
    vol = vols[0]
    vol.source_path = paths[0]
    if len(vols) > 1:
        sweeps = [sw for v in vols for sw in v.sweeps]
        sweeps.sort(key=lambda sw: (str(getattr(sw, "scan_type", "ppi")), float(getattr(sw, "fixed_angle", 0.0) or 0.0)))
        vol.sweeps = sweeps
        names = list(vol.field_names)
        for v in vols[1:]:
            names += [n for n in v.field_names if n not in names]
        vol.field_names = names
    return vol


def _sweep_nyquist(vol, sw, override):
    if override:
        return float(override)
    for ip in (getattr(sw, "instrument_parameters", None), getattr(vol, "instrument_parameters", None)):
        try:
            d = np.asarray(ip["nyquist_velocity"]["data"], dtype=float)
            d = d[np.isfinite(d) & (d > 0)]
            if d.size:
                return float(np.median(d))
        except (KeyError, TypeError, IndexError):
            pass
    raise RecipeError("no Nyquist velocity in the file; set 'nyquist' in the deglitch step")


def _as_masked(a):
    a = np.ma.masked_invalid(np.ma.asanyarray(a))
    return a


def _apply_step(vol, sw, s, prev=None):
    """Run one step on one sweep; returns (new_field_array or None, gates_changed)."""
    op, f = s["op"], s["field"]
    data = sw.fields[f]
    if op == "despeckle":
        from edit import despeckle
        new, n, _ = despeckle.despeckle_field(data, s["radius"], s["min_good"], s["max_pass"], s["wrap"])
        return new, int(n)
    if op == "deglitch":
        from edit.deglitch import _run_core, gap_fill
        bad = -9999.0
        m = _as_masked(data)
        orig_mask = np.ma.getmaskarray(m).copy()
        filled = np.ma.filled(m, bad).astype(np.float64)
        nyq = np.full(filled.shape[0], _sweep_nyquist(vol, sw, s["nyquist"]), dtype=np.float64)
        corr = _run_core(filled, bad, nyq, int(s["radius"]), float(s["thresh"]),
                         int(s["max_pass"]), bool(s["delete_bad"]), numprt=1)
        res = np.ma.masked_where(np.abs(corr - bad) <= 1e-5, corr)
        if s["gapfill"]:
            res = gap_fill(res, orig_mask=orig_mask, n_neighbors=int(s["gapfill_n_neighbors"]),
                           method=s["gapfill_method"], n_passes=int(s["gapfill_n_passes"]))
        res = res.astype("float32")
        changed = int(np.sum(~np.isclose(np.ma.filled(m, np.nan), np.ma.filled(res, np.nan),
                                          equal_nan=True, atol=1e-3)))
        return res, changed
    if op == "unwrap":
        from edit.unwrap import unwrap_sweep
        nyq = _sweep_nyquist(vol, sw, s["nyquist"])
        qn = s["quality"]
        if qn is None:
            qn = next((n_ for n_ in ("NCP", "SQI", "ncp", "sqi") if n_ in sw.fields), None)
        elif qn.lower() == "none":
            qn = None
        elif qn not in sw.fields:
            raise RecipeError(f"unwrap: quality field '{qn}' is not in this sweep")
        qa = None
        if qn is not None:
            lo, hi = s["quality_range"]
            qa = np.clip((np.ma.filled(np.ma.asarray(sw.fields[qn], np.float32), np.nan) - lo) / (hi - lo), 0.0, 1.0)
        wrap = _closed(sw) if s["wrap"] is None else s["wrap"]
        res, nreg, n = unwrap_sweep(data, nyq, qa, wrap, s["anchor"], s["min_quality"], s["fill"])
        return res, n
    if op == "unfold":
        from edit.unfold import unfold_field, match_reference
        nyq = _sweep_nyquist(vol, sw, s["nyquist"])
        m = _as_masked(data)
        ref = rmap = gmap = None
        if s["reference"] == "wind":
            from edit.solo_ops import wind_reference
            ref, rmap, gmap = wind_reference(m.shape, sw.azimuth, sw.elevation, s["wind_dir"], s["wind_speed"])
        if s["reference"] == "previous_sweep" and prev is not None:
            ref = _as_masked(prev.fields[step_out_name(s)] if step_out_name(s) in prev.fields
                             else prev.fields[f])
            rmap, gmap = match_reference(sw.azimuth, sw.ranges, prev.azimuth, prev.ranges, s["az_tol"])
        prot = None
        if s.get("protect_track"):
            from edit.unfold import protect_mask
            rows = _read_track(s["protect_track"])
            if s["protect_track_id"] is not None:
                rows = [r for r in rows if str(r["track"]) == str(s["protect_track_id"])]
            base = re.split(r"[\\/]", str(getattr(vol, "source_path", "") or ""))[-1]
            _row, center = _match_track(vol, sw, vol.sweeps.index(sw), rows, base, s["time_tol_s"])
            if center is not None:
                prot = protect_mask(sw, [center], s["protect_km"])
        new, n = unfold_field(m, nyq, int(s["radius"]), float(s["thresh"]), ref, rmap, gmap,
                              max_pos_folds=int(s["max_pos_folds"]), max_neg_folds=int(s["max_neg_folds"]),
                              az_rays=int(s["az_rays"]), shear_aware=bool(s["shear_aware"]), protect=prot)
        return new.astype("float32"), int(n)
    if op == "region_edit":
        from edit.region import apply_region_edit
        nyq = None
        if s["mode"] in ("unfold_center", "unfold_local", "unfold_regions"):
            nyq = _sweep_nyquist(vol, sw, s["nyquist"])
        new, n = apply_region_edit(sw, data, s["mode"], s["region"], nyq, s["center"], s["radius"], s["thresh"], s["min_good"],
                                     s["jump"], s["max_fold"], s["min_support"], s["min_region"], s["passes"])
        return new.astype("float32"), int(n)
    if op == "remove_ring":
        from edit.solo_ops import remove_ring
        new, n = remove_ring(data, sw.ranges, s["start_km"] * 1000.0,
                             None if s["end_km"] is None else s["end_km"] * 1000.0)
        return new.astype("float32"), n
    if op == "remove_surface":
        from edit.solo_ops import remove_surface
        new, n = remove_surface(data, sw.elevation, sw.ranges, s["altitude_m"], s["beamwidth"], s["gate_shift"])
        return new.astype("float32"), n
    if op == "remove_storm_motion":
        from edit.solo_ops import remove_storm_motion
        new, n = remove_storm_motion(data, sw.azimuth, sw.elevation, s["from_deg"], s["speed"])
        return new.astype("float32"), n
    if op == "remove_aircraft_motion":
        from edit.solo_ops import remove_aircraft_motion
        new, n = remove_aircraft_motion(data, _sweep_nyquist(vol, sw, s["nyquist"]), s["velocity"])
        return new.astype("float32"), n
    if op == "remove_platform_motion":
        from edit import platform_motion as pm
        nav = s["nav"]
        nyq = _sweep_nyquist(vol, sw, s["nyquist"])
        plan = None
        if s["source"] == "clutter" and s["check_motion"]:
            pl = pm.cached_plan(vol, s["field"], lambda w: _sweep_nyquist(vol, w, s["nyquist"]),
                                min(s["clutter_rmax_km"], 1.5), s["borrow"], s["borrow_max_gap_s"])
            plan = pl[vol.sweeps.index(sw)]
        try:
            ve, vn, vz, why = pm.platform_velocity(sw, data, nyq, s["source"], s["speed"], s["course_deg"], nav,
                                                   s["time_offset_s"], s["clutter_rmax_km"], s["check_motion"], plan)
        except ValueError as e:
            raise RecipeError(f"remove_platform_motion: {e}")
        new, n, _c = pm.correct_velocity(data, nyq, sw.azimuth, sw.elevation, ve, vn,
                                         vz if s["vertical"] else 0.0, s["scale"], s["refold"])
        sw.platform_note = why
        return new.astype("float32"), n
    if op == "gapfill":
        from edit.deglitch import gap_fill
        m = _as_masked(data)
        res = gap_fill(m, orig_mask=None, n_neighbors=int(s["n_neighbors"]),
                       method=s["method"], n_passes=int(s["n_passes"])).astype("float32")
        return res, int(np.ma.getmaskarray(m).sum() - np.ma.getmaskarray(res).sum())
    if op == "fill_nan":
        from edit.fillnan import fill_nan
        res, n = fill_nan(data, int(s["radius"]), int(s["min_neighbors"]), s["method"], int(s["n_passes"]), s["wrap"])
        return res.astype("float32"), n
    if op == "smooth_velmag":
        from velmag import smoothed_velmag
        return smoothed_velmag(sw, f, s["length_m"], s["min_frac"]), 0
    if op == "gatefilter":
        from edit.gatefilter import build_filter
        cond = GATE_CONDITIONS[s["condition"]]
        if s["by"] not in sw.fields:
            raise RecipeError(f"gatefilter: filter field '{s['by']}' is missing in a sweep that has '{f}'")
        gf = build_filter(sw, s["by"], cond, float(s["value"]), float(s["value2"]))
        vals = np.ma.filled(data, np.nan).astype("float32", copy=True)
        n = int(np.count_nonzero(gf._excluded & np.isfinite(vals)))
        vals[gf._excluded] = np.nan
        return np.ma.masked_invalid(vals), n
    if op == "clutter_mask":
        from edit.clutter import clutter_mask, apply_mask
        try:
            mk = clutter_mask(sw, s["conditions"], s["combine"])
        except ValueError as e:
            raise RecipeError(f"clutter_mask: {e} (in a sweep that has '{f}')")
        new, n = apply_mask(data, mk)
        return new, n
    if op == "oban":
        from edit import oban
        try:
            r = oban.analyze_sweep(sw, f, dx_m=s["dx_m"], method=s["method"], kappa=s["kappa_km2"], gamma=s["gamma"],
                                   npass=s["passes"], minsum=s["min_sum"], mincount=s["min_count"],
                                   min_range_km=s["min_range_km"], max_range_km=s["max_range_km"],
                                   center_km=tuple(s["center_km"]) if s["center_km"] else None, half_km=s["half_km"])
        except ValueError as e:
            raise RecipeError(f"oban: {e}")
        if s["grid_out"]:
            os.makedirs(s["grid_out"], exist_ok=True)
            base = re.sub(r"[^A-Za-z0-9_.-]", "_", os.path.splitext(os.path.basename(str(getattr(vol, "source_path", "") or "vol")))[0])
            oban.save_grid(os.path.join(s["grid_out"], f"{base}_sw{vol.sweeps.index(sw)}_{f}_OBAN.npz"), {f + "_OBAN": r["z"]}, r["grid"],
                           {"method": s["method"], "kappa_km2": r["kappa"], "gamma": s["gamma"], "passes": s["passes"]})
        res = oban.sample_to_gates(r["z"], r["grid"], sw)
        return res, int((~np.ma.getmaskarray(res)).sum())
    if op == "kdp":
        from edit import kdp
        rho = None
        if s["rhohv"]:
            if s["rhohv"] not in sw.fields:
                raise RecipeError(f"kdp: rhohv field '{s['rhohv']}' is missing in a sweep that has '{f}'")
            rho = sw.fields[s["rhohv"]]
        dbz_f = None
        if s["dbz"]:
            if s["dbz"] not in sw.fields:
                raise RecipeError(f"kdp: dbz field '{s['dbz']}' is missing in a sweep that has '{f}'")
            dbz_f = sw.fields[s["dbz"]]
        ph = _as_masked(data)
        if s["units"] == "rad":
            ph = ph * (180.0 / np.pi)
        res, n = kdp.kdp_field(ph, sw.ranges, rho, dbz_data=dbz_f, azimuth=sw.azimuth, min_dbz=s["min_dbz"], max_range_km=s["max_range_km"],
                               kdp_smooth_rays=s["kdp_smooth_rays"], kdp_smooth_rays_method=s["kdp_smooth_rays_method"],
                               method=s["method"], lsf_dbz=s["lsf_dbz"], lsf_gates_low=s["lsf_gates_low"], lsf_gates_high=s["lsf_gates_high"], lsf_km_low=s["lsf_km_low"], lsf_km_high=s["lsf_km_high"],
                               lsf_window_km=s["lsf_window_km"], pre_smooth_gates=s["pre_smooth_gates"], kdp_smooth_gates=s["kdp_smooth_gates"],
                               kdp_smooth_method=s["kdp_smooth_method"], unamb_deg=float(s["unambiguous_deg"]), lam=s["lam"], lam_rough=s["lam_rough"],
                               mask=s["mask"], disp_gates=s["dispersion_gates"], d_thresh=s["dispersion_thresh"],
                               good_gates=s["good_gates"], bad_gates=s["bad_gates"], rho_thresh=s["rhohv_thresh"],
                               min_gates=s["min_gates"], kdp_floor=s["kdp_floor"], adaptive=s["adaptive"],
                               kdp_min=s["kdp_min"], kdp_max=s["kdp_max"])
        return res, n
    if op == "vorticity":
        from edit.vorticity import inferred_vorticity
        res = inferred_vorticity(_as_masked(data), sw.azimuth, sw.ranges, sw.elevation, s["baseline_m"],
                                 s["min_range_km"], s["max_range_km"], s["max_abs"])
        return res, int(np.ma.count(res))
    if op == "scale":
        m = _as_masked(data)
        vals = np.ma.filled(m, np.nan).astype("float64") * float(s["scale"]) + float(s["offset"])
        res = np.ma.masked_invalid(vals).astype("float32")
        return res, int(np.ma.count(m))
    if op == "copy":
        return data.copy(), 0
    raise RecipeError(f"unhandled op {op}")


def _unfold_regions_step(vol, sw, s):
    """Whole-sweep neighbor-region unfolding; returns (new field, gates changed, pass-of array)."""
    from edit.unfold_regions import unfold_regions
    data = _as_masked(sw.fields[s["field"]])
    if s["valid_from"]:
        if s["valid_from"] not in sw.fields:
            raise RecipeError(f"unfold_regions: valid_from field '{s['valid_from']}' is missing in a sweep that has '{s['field']}'")
        sig = ~np.ma.getmaskarray(_as_masked(sw.fields[s["valid_from"]]))
        data = np.ma.masked_array(np.ma.getdata(data), mask=np.ma.getmaskarray(data) | ~sig)
    nyq = _sweep_nyquist(vol, sw, s["nyquist"])
    res, info = unfold_regions(data, nyq, jump=s["jump"], max_fold=s["max_fold"], min_support=s["min_support"],
                               min_region=s["min_region"], azimuth=sw.azimuth, passes=s["passes"])
    return res.astype("float32"), int(info["done"].sum()), info["pass_of"]


def _fill_motion(rows, minlocs=4, maxtran=25.0):
    """Older CSVs (and tracks made of one elevation) can carry TransSpeed = 0 for every row because no translation
    was computed. When a track has no motion recorded at all but has at least *minlocs* positions, derive it from the
    positions: the speed and direction of travel between each row's neighbors in time (one-sided at the ends)."""
    import math
    from dreader_detect import calc_greatcirc
    by = {}
    for r in rows:
        by.setdefault(r["track"], []).append(r)
    for rs in by.values():
        rs.sort(key=lambda r: r["time"])
        good = [r for r in rs if np.isfinite(r["lat"]) and np.isfinite(r["lon"]) and np.isfinite(r["time"])]
        if len(good) < minlocs or any((np.isfinite(r["vp"]) and r["vp"] > 0) for r in rs):
            continue
        for k, r in enumerate(good):
            a, b = good[max(k - 1, 0)], good[min(k + 1, len(good) - 1)]
            dt = b["time"] - a["time"]
            if dt <= 0:
                continue
            d, ang = calc_greatcirc(a["lat"], a["lon"], b["lat"], b["lon"])
            sp = d / dt
            if sp < maxtran:
                r["vp"], r["dir"], r["derived"] = float(sp), float(ang), True


def _read_track(path):
    """Rows of a GURT detections CSV (the Vortex results 'Save CSV'), cached by path and modification time."""
    import csv
    if not os.path.isfile(path):
        raise RecipeError(f"track file not found: {path!r}. 'track' must be the detections CSV saved from the GURT "
                          f"results window (Save CSV). Give its full path, or put it in the same folder as the recipe.")
    key = (os.path.abspath(path), os.path.getmtime(path))
    hit = _TRACK_CACHE.get(key)
    if hit is not None:
        return hit
    rows = []
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            def num(k):
                try:
                    return float(r.get(k, ""))
                except (TypeError, ValueError):
                    return float("nan")
            rows.append({"file": re.split(r"[\\/]", str(r.get("File", "")))[-1], "sweep": r.get("Sweep", ""),
                         "time": num("UnixEpochTime(s)"), "el": num("ElevationAng(deg)"),
                         "az": num("AzimuthAngle(deg)"), "rng": num("Range(m)"),
                         "lat": num("GateLat(deg)"), "lon": num("GateLon(deg)"),
                         "vp": num("TransSpeed(m/s)"), "dir": num("TransDirect(deg)"),
                         "track": r.get("Track", "")})
    if not rows:
        raise RecipeError(f"track file {path!r} has no detections")
    _fill_motion(rows)
    if not any(np.isfinite(r["lat"]) for r in rows):
        raise RecipeError(f"track file {path!r} does not look like a GURT detections CSV (no GateLat(deg) column)")
    _TRACK_CACHE.clear()
    _TRACK_CACHE[key] = rows
    return rows


_TRACK_CACHE = {}


def _match_track(vol, sw, si, rows, base, time_tol_s):
    """The detection row for sweep *si* and its (x_km, y_km) center: same file name + sweep number (stored gate
    position), else nearest in time at the same elevation (lat/lon). (None, None) when nothing matches."""
    import math
    from dreader_detect import calc_greatcirc, _unix
    row, center = None, None
    for r in rows:                                     # same file and sweep: use the stored gate position
        if base and r["file"] == base and str(r["sweep"]) == str(si) and np.isfinite(r["az"]) and np.isfinite(r["rng"]):
            row = r
            a = math.radians(r["az"])
            center = (r["rng"] / 1000.0 * math.sin(a), r["rng"] / 1000.0 * math.cos(a))
            break
    if row is None:                                    # otherwise nearest in time at the same elevation
        try:
            t0 = float(_unix(sw, vol, 0))
        except Exception:
            t0 = float("nan")
        el = float(getattr(sw, "fixed_angle", 0.0) or 0.0)
        best = None
        for r in rows:
            if not (np.isfinite(r["lat"]) and np.isfinite(r["lon"]) and np.isfinite(t0) and np.isfinite(r["time"])):
                continue
            if np.isfinite(r["el"]) and abs(r["el"] - el) > 1.0:
                continue
            dt = abs(r["time"] - t0)
            if dt <= float(time_tol_s) and (best is None or dt < best[0]):
                best = (dt, r)
        if best is not None:
            row = best[1]
            d_m, b = calc_greatcirc(float(vol.latitude), float(vol.longitude), row["lat"], row["lon"])
            slant = d_m / 1000.0 / max(math.cos(math.radians(el)), 0.2)
            center = (slant * math.sin(math.radians(b)), slant * math.cos(math.radians(b)))

    return row, center


def _run_vortex_adjust(vol, s, step_no):
    """vortex_adjust: VADJ / VG_ADJ for each sweep that has a track entry (matched by file name + sweep number, else
    by elevation and time); other sweeps get empty fields so every sweep carries the same field list."""
    import math
    from dreader_detect import vadj_for_point, calc_greatcirc, _unix
    rows = _read_track(s["track"])
    if s["track_id"] is not None:
        rows = [r for r in rows if str(r["track"]) == str(s["track_id"])]
        if not rows:
            raise RecipeError(f"step {step_no} (vortex_adjust): track {s['track_id']} is not in {s['track']!r}")
    base = re.split(r"[\\/]", str(getattr(vol, "source_path", "") or ""))[-1]
    f, out, out_g = s["field"], s["out"], s["out_ground"]
    nsw = matched = gates = 0
    for si, sw in enumerate(vol.sweeps):
        if f not in sw.fields or getattr(sw, "scan_type", "ppi") == "rhi":
            continue
        nsw += 1
        row, center = _match_track(vol, sw, si, rows, base, s["time_tol_s"])
        res = None
        if center is not None:
            res = vadj_for_point(sw, f, center, vp=row["vp"] if np.isfinite(row["vp"]) else 0.0,
                                 vp_dir=row["dir"] if np.isfinite(row["dir"]) else 0.0,
                                 beamwidth_deg=s["beamwidth"], factor=s["factor"], half_km=s["half_km"],
                                 fit_radius_km=s["fit_radius_km"], whole=(s["window"] == "sweep"),
                                 taper_km=s["taper_km"], method=s["vg_method"], height_alpha=s["height_alpha"],
                                 height_floor_m=s["height_floor_m"])
        shape = np.shape(sw.fields[f])
        if res is None:
            if s["window"] == "sweep":              # whole-sweep mode: no vortex here, so the plain velocity / speed
                v0 = np.ma.masked_invalid(np.ma.asarray(sw.fields[f], float)).astype("float32")
                sw.fields[out] = v0
                if out_g:
                    sw.fields[out_g] = np.ma.abs(v0) if s["vg_method"] == "w21" else v0.copy()
                continue
            empty = np.ma.masked_all(shape, dtype="float32")
            sw.fields[out] = empty
            if out_g:
                sw.fields[out_g] = empty.copy()
            continue
        matched += 1
        sw.fields[out] = res["vadj"]
        gates += int((~np.ma.getmaskarray(res["vadj"])).sum())
        if out_g:
            sw.fields[out_g] = res["vg_adj"]
    if nsw == 0:
        raise RecipeError(f"step {step_no} (vortex_adjust): no PPI sweep has field '{f}'")
    for nm in (out, out_g):
        if nm and nm not in vol.field_names:
            vol.field_names.append(nm)
    return {"step": step_no, "op": "vortex_adjust", "sweeps": nsw, "gates": gates, "matched": matched}


def _attenuation_extra_names(s):
    out = []
    if s["zdr"]:
        out.append(s["out_zdr"] or (s["zdr"] + "_AC"))
    for k in ("pia_out", "alpha_out", "gamma_out"):
        if s[k]:
            out.append(s[k])
    return out


def _closed(sw):
    """True when the rays of the sweep close the full circle."""
    try:
        az = np.sort(np.asarray(sw.azimuth, float) % 360.0)
        gap = np.diff(np.r_[az, az[0] + 360.0])
        return bool(len(az) > 8 and az[-1] - az[0] + np.median(gap) * 3 > 360.0 and gap.max() < 3 * np.median(gap) + 1e-6)
    except Exception:
        return False


def _attenuation_step(vol, sw, s):
    """Run edit.attenuation on one sweep. Returns (corrected field, gates corrected, {extra field: array})."""
    from edit import attenuation as at
    f = s["field"]
    for k in ("phidp", "zdr", "rhohv", "kdp"):
        if s[k] and s[k] not in sw.fields:
            raise RecipeError(f"attenuation: field '{s[k]}' is missing in a sweep that has '{f}'")
    ph = _as_masked(sw.fields[s["phidp"]]) if s["phidp"] else np.ma.masked_all(sw.fields[f].shape)
    if s["units"] == "rad":
        ph = ph * (180.0 / np.pi)
    g = lambda k: sw.fields[s[k]] if s[k] else None
    zc, zdc, pia, al, gm, n = at.attenuation_field(
        _as_masked(sw.fields[f]), ph, sw.ranges, zdr=g("zdr"), rho=g("rhohv"), kdp=g("kdp"), method=s["method"], band=s["band"],
        alpha=s["alpha"], alpha_min=s["alpha_min"], alpha_max=s["alpha_max"], n_alpha=s["n_alpha"], b=s["b"], gamma=s["gamma"],
        d=s["d"], alpha_dp=s["alpha_dp"], zdr_p=s["zdr_p"], zdr_q=s["zdr_q"], min_dphi_deg=s["min_dphi_deg"], min_dbz=s["min_dbz"], weak_pia_db=s["weak_pia_db"], smooth_rays=s["smooth_rays"], wrap=_closed(sw),
        phidp_smooth_gates=s["phidp_smooth_gates"], end_gates=s["end_gates"], phidp_smooth_km=s["phidp_smooth_km"], end_km=s["end_km"], max_pia_db=s["max_pia_db"], carry=s["carry"],
        unamb_deg=float(s["unambiguous_deg"]), disp_gates=s["dispersion_gates"], d_thresh=s["dispersion_thresh"],
        good_gates=s["good_gates"], bad_gates=s["bad_gates"], rho_thresh=s["rhohv_thresh"], min_gates=s["min_gates"])
    if s["despeckle"]:
        from edit import despeckle as _ds
        zc, nrem, _p = _ds.despeckle_field(zc, s["despeckle_radius"], s["despeckle_min_good"], s["despeckle_max_pass"], True)
        gone = np.ma.getmaskarray(zc) | ~np.isfinite(np.ma.getdata(zc).astype(float))
        if zdc is not None:
            zdc, _n2, _p2 = _ds.despeckle_field(zdc, s["despeckle_radius"], s["despeckle_min_good"], s["despeckle_max_pass"], True)
            zdc = np.ma.masked_array(np.ma.getdata(zdc), mask=np.ma.getmaskarray(zdc) | gone)
        pia, al, gm = (np.ma.masked_array(np.ma.getdata(a), mask=np.ma.getmaskarray(a) | gone) for a in (pia, al, gm))
        n = int(np.ma.count(zc))
    extra = {}
    if s["zdr"]:
        extra[s["out_zdr"] or (s["zdr"] + "_AC")] = zdc
    for k, a in (("pia_out", pia), ("alpha_out", al), ("gamma_out", gm)):
        if s[k]:
            extra[s[k]] = a
    return zc, n, extra


def _run_azjitter(vol, s, i):
    """The azjitter step: see OP_HELP. Returns the stats dict (with the estimated shift for mode 'sweeps')."""
    from edit import azjitter as aj
    ppi = [sw for sw in vol.sweeps if getattr(sw, "scan_type", "ppi") != "rhi" and sw.azimuth is not None]
    st = {"step": i, "op": "azjitter", "sweeps": 0, "gates": 0}
    try:
        if s["mode"] == "sweeps":
            shift = s["shift"]
            if shift is None and len(ppi) < 2:
                raise RecipeError(f"step {i} (azjitter): mode 'sweeps' compares sweeps of one volume, and this file holds only {len(ppi)}. "
                                  "A recipe works on one file at a time, so for one-sweep files either find the shift over the whole folder with "
                                  "'gurt_cli.py azjitter <folder> --apply' (or '--frames' for repeated scans of one elevation) and then put that value in "
                                  "'shift' here, or use mode 'rays', which corrects each sweep on its own")
            if shift is None:
                est = aj.estimate(ppi, field=s["field"], max_shift=s["max_shift"], step=s["step"],
                                  min_range_km=s["min_range_km"], max_range_km=s["max_range_km"])
                shift = float(est["best"])
                st["note"] = (f"shift {shift:+.3f} deg (cost {est['cost_zero']:.3f} -> {est['cost_best']:.3f} on {est['field']})"
                              + ("; at the edge of the search range, raise max_shift" if est["at_edge"] else ""))
            else:
                st["note"] = f"shift {float(shift):+.3f} deg"
            st["shift_deg"] = float(shift)
            st["sweeps"] = aj.apply_shift(ppi, float(shift))
        else:
            n = 0
            for sw in ppi:
                f = s["field"] or aj.default_field([sw])
                if f is None or f not in sw.fields:
                    continue
                e = aj.estimate_rays(sw, field=f, iterations=s["iterations"], max_shift_rays=s["max_shift_rays"],
                                     min_range_km=s["min_range_km"], max_range_km=s["max_range_km"], smooth=s["smooth"])
                aj.correct_rays(sw, e, regrid=s["regrid"], gates=aj.gate_mask(sw.ranges, s["apply_min_km"], s["apply_max_km"], s["skip_km"]))
                n += 1
            st["sweeps"] = n
    except RecipeError:
        raise
    except ValueError as e:
        raise RecipeError(f"step {i} (azjitter): {e}")
    return st


def run_steps(vol, steps):
    """Apply *steps* to every PPI sweep of *vol* in place. Returns a list of per-step stats."""
    stats = []
    for i, s in enumerate(steps, 1):
        op = s["op"]
        if op == "drop":
            for sw in vol.sweeps:
                for k in s["fields"]:
                    sw.fields.pop(k, None)
            vol.field_names = [n for n in vol.field_names if n not in s["fields"]]
            stats.append({"step": i, "op": op, "sweeps": len(vol.sweeps), "gates": 0})
            continue
        if op == "vortex_adjust":
            stats.append(_run_vortex_adjust(vol, s, i))
            continue
        if op == "azjitter":
            stats.append(_run_azjitter(vol, s, i))
            continue
        if op == "qc":
            from edit.qc import auto_qc, report_text
            kw = {k: v for k, v in s.items() if k not in ("op",)}
            rep = auto_qc(vol, closed=_closed, **kw)
            stats.append({"step": i, "op": op, "sweeps": rep["sweeps"], "gates": rep["removed"], "qc": rep["by"],
                          "note": report_text(rep)})
            continue
        if op == "clutter_smart":
            from edit.clutter_smart import apply_smart
            kw = {k: v for k, v in s.items() if k != "op"}
            kw["windows"] = tuple(tuple(x) for x in kw["windows"])
            try:
                rep = apply_smart(vol, closed=_closed, **kw)
            except ValueError as e:
                raise RecipeError(f"step {i} (clutter_smart): {e}")
            stats.append({"step": i, "op": op, "sweeps": rep["sweeps"], "gates": rep["deleted"],
                          "note": f"{rep['deleted']} of {rep['candidates']} candidate gates deleted"})
            continue
        if op == "overlap":
            from edit.overlap import apply_overlap
            ns, nr = apply_overlap(vol, s["mode"], s["margin_deg"])
            stats.append({"step": i, "op": op, "sweeps": ns, "gates": 0, "rays": nr})
            continue
        if op == "header_value":
            from edit.metadata import set_header_value
            sel = parse_sweep_selection(s["sweeps"], len(vol.sweeps))
            n = set_header_value(vol, s["name"], s["value"], sel)
            stats.append({"step": i, "op": op, "sweeps": n, "gates": 0})
            continue
        dst = step_out_name(s)
        nsw = gates = 0
        for si, sw in enumerate(vol.sweeps):
            if s["field"] not in sw.fields or getattr(sw, "scan_type", "ppi") == "rhi":
                continue
            if op == "region_edit" and s["sweeps"] is not None and si not in parse_sweep_selection(s["sweeps"], len(vol.sweeps)):
                continue
            prev = None
            if op == "unfold" and s["reference"] == "previous_sweep":
                for pj in range(si - 1, -1, -1):          # nearest earlier sweep at a similar angle
                    ps = vol.sweeps[pj]
                    if (s["field"] in ps.fields and getattr(ps, "scan_type", "ppi") != "rhi"
                            and abs(float(ps.fixed_angle) - float(sw.fixed_angle)) < s["fixed_angle_tol"]):
                        prev = ps
                        break
            extra = {}
            if op == "clutter_mask" and s["also"]:           # same mask for several fields, tested before any is changed
                from edit.clutter import clutter_mask, apply_mask
                mk = clutter_mask(sw, s["conditions"], s["combine"])
                extra = {a: apply_mask(sw.fields[a], mk)[0] for a in s["also"] if a in sw.fields}
            if op == "attenuation":
                new, n, extra = _attenuation_step(vol, sw, s)
            elif op == "unfold_regions":
                new, n, pass_of = _unfold_regions_step(vol, sw, s)
                if s["pass_field"]:
                    extra = {s["pass_field"]: np.ma.masked_array(pass_of.astype("float32"), mask=np.ma.getmaskarray(new))}
            else:
                new, n = _apply_step(vol, sw, s, prev)
            sw.fields[dst] = new
            for a, v in extra.items():
                sw.fields[a] = v
            nsw += 1
            gates += n
        if nsw == 0:
            raise RecipeError(f"step {i} ({op}): no PPI sweep has field '{s['field']}'")
        if dst not in vol.field_names:
            vol.field_names.append(dst)
        if op == "attenuation":
            for a in _attenuation_extra_names(s):
                if a not in vol.field_names:
                    vol.field_names.append(a)
        if op == "unfold_regions" and s["pass_field"] and s["pass_field"] not in vol.field_names:
            vol.field_names.append(s["pass_field"])
        st = {"step": i, "op": op, "sweeps": nsw, "gates": gates}
        if op == "remove_platform_motion":
            notes = [getattr(sw_, "platform_note", None) for sw_ in vol.sweeps]
            notes = [x for x in notes if x]
            if notes:
                st["note"] = notes[0] if len(set(notes)) == 1 else "; ".join(notes)
        stats.append(st)
    return stats


def check_fields(field_names, steps):
    """Dry-run the field bookkeeping; raises RecipeError if a step reads a missing field."""
    have = list(field_names)
    for i, s in enumerate(steps, 1):
        if s["op"] == "drop":
            have = [f for f in have if f not in s["fields"]]
            continue
        if s["op"] in ("header_value", "overlap", "azjitter", "qc", "clutter_smart"):
            continue
        if s["field"] not in have:
            raise RecipeError(f"step {i} ({s['op']}): field '{s['field']}' is not available here "
                              f"(have: {', '.join(have)})")
        if s["op"] == "attenuation":
            for k in ("phidp", "zdr", "rhohv", "kdp"):
                if s[k] and s[k] not in have:
                    raise RecipeError(f"step {i} (attenuation): {k} field '{s[k]}' is not available here (have: {', '.join(have)})")
            for a in _attenuation_extra_names(s):
                if a not in have:
                    have.append(a)
        if s["op"] == "kdp" and s["dbz"] and s["dbz"] not in have:
            raise RecipeError(f"step {i} (kdp): dbz field '{s['dbz']}' is not available here (have: {', '.join(have)})")
        if s["op"] == "kdp" and s["rhohv"] and s["rhohv"] not in have:
            raise RecipeError(f"step {i} (kdp): rhohv field '{s['rhohv']}' is not available here (have: {', '.join(have)})")
        if s["op"] == "gatefilter" and s["by"] not in have:
            raise RecipeError(f"step {i} (gatefilter): filter field '{s['by']}' is not available here "
                              f"(have: {', '.join(have)})")
        if s["op"] == "clutter_mask":
            for a in (s["also"] or []):
                if a not in have:
                    raise RecipeError(f"step {i} (clutter_mask): field '{a}' in 'also' is not available here "
                                      f"(have: {', '.join(have)})")
            for c in s["conditions"]:
                if c["by"] not in have:
                    raise RecipeError(f"step {i} (clutter_mask): condition field '{c['by']}' is not available here "
                                      f"(have: {', '.join(have)})")
        d = step_out_name(s)
        if d not in have:
            have.append(d)
        if s["op"] == "vortex_adjust" and s["out_ground"] and s["out_ground"] not in have:
            have.append(s["out_ground"])
    return have


def parse_sweep_selection(spec, n_sweeps=None):
    """Sweep selection -> sorted list of 0-based sweep indices, or None for 'all sweeps'. *spec* counts sweeps from 1
    like the viewer does: a list of ints, or text such as "1-3,5". None, "", "all" and "*" mean every sweep.
    With *n_sweeps* given, numbers outside 1..n_sweeps raise RecipeError."""
    if spec is None or (isinstance(spec, str) and spec.strip().lower() in ("", "all", "*")):
        return None
    nums = []
    try:
        if isinstance(spec, (list, tuple)):
            nums = [int(x) for x in spec if not isinstance(x, bool)]
            if len(nums) != len(spec):
                raise ValueError
        elif isinstance(spec, int) and not isinstance(spec, bool):
            nums = [spec]
        else:
            for part in str(spec).replace(" ", "").split(","):
                if not part:
                    continue
                if "-" in part:
                    a, b = part.split("-", 1)
                    a, b = int(a), int(b)
                    if b < a:
                        raise ValueError
                    nums += list(range(a, b + 1))
                else:
                    nums.append(int(part))
    except ValueError:
        raise RecipeError(f"sweeps {spec!r}: use sweep numbers counted from 1, e.g. [1, 3] or \"1-3,5\"") from None
    if not nums:
        return None
    if min(nums) < 1 or (n_sweeps is not None and max(nums) > n_sweeps):
        raise RecipeError(f"sweeps {spec!r}: this volume has sweeps 1 to {n_sweeps}" if n_sweeps else
                          f"sweeps {spec!r}: sweep numbers start at 1")
    return sorted({n - 1 for n in nums})


def expand_output_fields(fields, vol):
    """output.fields for the writer: None (or an empty list) = every field in the volume; a '*' in the list stands for
    every field in the volume not already named, so ["VADJ", "VG_ADJ", "*"] writes those first, then the rest."""
    if not fields:
        return None
    if "*" not in fields:
        return list(fields)
    named = [f for f in fields if f != "*"]
    return named + [f for f in vol.field_names if f not in named]


def process_file(path, rec, out_dir):
    """Load *path* (one file, or a list of DORADE sweepfiles of one volume), run the recipe, write CfRadial
    into *out_dir*. Returns a result dict."""
    from exporters import write_cfradial
    paths = [path] if isinstance(path, str) else list(path)
    path = paths[0]
    vol = _load_group(paths)
    stats = run_steps(vol, rec["steps"])
    sel = parse_sweep_selection(rec["output"].get("sweeps"), len(vol.sweeps))    # None = every sweep
    os.makedirs(out_dir, exist_ok=True)
    if rec["output"]["format"] == "dorade":
        from exporters import write_dorade
        paths_out = write_dorade(vol, out_dir, sweep_indices=sel, fields=expand_output_fields(rec["output"].get("fields"), vol),
                             compat=rec["output"].get("compat", "standard"))
        outs = paths_out
        return {"input": path, "inputs": paths, "output": outs[0] if len(outs) == 1 else f"{len(outs)} sweepfiles in {out_dir}",
                "outputs": outs, "steps": stats}
    try:
        out = write_cfradial(vol, out_dir, sweep_indices=sel)
    except PermissionError as e:
        raise RecipeError(f"cannot write into {out_dir}: {e}. The file is probably open in another program (Explorer preview, "
                          "antivirus or OneDrive sync, a GURT window); close it or use an output folder outside Downloads/OneDrive") from e
    if os.path.abspath(out) == os.path.abspath(path):
        raise RecipeError("output would overwrite the input file; choose a different output folder")
    try:
        import netCDF4
        with netCDF4.Dataset(out, "a") as nc:
            nc.history = (str(getattr(nc, "history", "") or "") +
                          "GURT recipe: " + json.dumps(rec["steps"], separators=(",", ":")) +
                          f"; input={os.path.basename(path)}")
    except Exception:
        pass
    return {"input": path, "inputs": paths, "output": out, "steps": stats}


PIPELINE_VERSION = 1


def load_pipeline(path):
    """Read a pipeline file: {"gurt_pipeline": 1, "stages": [recipe, ...], "keep_intermediate": false}. Each stage is a
    recipe file path (relative paths are looked for next to the pipeline file, then the current folder) or
    {"recipe": path, "name": label}. Stage N reads the files stage N-1 wrote. Returns a dict with 'stages' as
    [(name, absolute recipe path)] after checking that every recipe loads and validates."""
    with open(path, "r", encoding="utf-8") as f:
        try:
            pl = json.load(f)
        except json.JSONDecodeError as e:
            raise RecipeError(f"{path}: not valid JSON ({e})") from e
    if not isinstance(pl, dict) or pl.get("gurt_pipeline") != PIPELINE_VERSION:
        raise RecipeError(f'{path}: not a pipeline file (needs "gurt_pipeline": {PIPELINE_VERSION})')
    raw = pl.get("stages")
    if not isinstance(raw, list) or not raw:
        raise RecipeError(f"{path}: 'stages' must be a non-empty list of recipe files")
    here = os.path.dirname(os.path.abspath(path))
    stages = []
    for i, st in enumerate(raw, 1):
        name = None
        if isinstance(st, dict):
            name, st = st.get("name"), st.get("recipe")
        if not isinstance(st, str) or not st:
            raise RecipeError(f"{path}: stage {i} needs a recipe file path")
        rp = None
        for base in ([""] if os.path.isabs(st) else [here, os.getcwd()]):
            cand = os.path.join(base, st)
            if os.path.isfile(cand):
                rp = os.path.abspath(cand)
                break
        if rp is None:
            raise RecipeError(f"{path}: stage {i} recipe {st!r} not found (looked next to the pipeline file and in {os.getcwd()})")
        try:
            load_recipe(rp)
        except RecipeError as e:
            raise RecipeError(f"stage {i} ({os.path.basename(rp)}): {e}") from e
        stages.append((str(name or os.path.splitext(os.path.basename(rp))[0]), rp))
    return {"stages": stages, "keep_intermediate": bool(pl.get("keep_intermediate", False))}


def new_recipe(steps=None):
    return {"gurt_recipe": RECIPE_VERSION, "input": {"glob": "*", "recursive": False},
            "steps": list(steps or []), "output": {"format": "cfradial"}}


def save_recipe(rec, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=2)
        f.write("\n")
