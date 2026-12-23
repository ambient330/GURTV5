/* SPDX-License-Identifier: GPL-2.0-only
 * libgurt - Copyright (C) the GURT authors.
 * Algorithms ported from DREADER (GPL-2.0). This program is free software;
 * you can redistribute it and/or modify it under the terms of the GNU General
 * Public License version 2 as published by the Free Software Foundation.
 * WITHOUT ANY WARRANTY; see the file LICENSE.
 */
/*
 * libgurt -- GURT's radar editing / QC algorithms in portable C99.
 *
 * Data model
 * ----------
 * A field is a row-major float array [nrays][ngates]; a missing / masked gate
 * is NaN. Rays are in the sweep's own order (not azimuth sorted); functions
 * that need azimuth adjacency (despeckle's `wrap`) document it.
 *
 * Regions (the hook for brushes)
 * ------------------------------
 * Every editing routine takes an optional `region` mask, uint8 [nrays][ngates].
 * NULL = the whole sweep. Otherwise a gate is only *modified* where the mask
 * is non-zero, but its neighbors are always read from the whole field. That is
 * exactly a brush or polygon edit: the footprint (circle, polygon, ...) is
 * turned into a mask by the caller, and the algorithm runs only on it, with
 * context from the gates around it. Brush footprints and the remaining brush
 * modes (unfold, gradient, GateFilter) are planned on top of this same shape.
 *
 * All routines return GURT_OK (0) or a negative GURT_E* code.
 */
#ifndef GURT_H
#define GURT_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#  define GURT_API __declspec(dllexport)
#else
#  define GURT_API __attribute__((visibility("default")))
#endif

#define GURT_VERSION "0.1.0"

enum {
    GURT_OK        =  0,
    GURT_EARG      = -1,   /* bad argument */
    GURT_ENOMEM    = -2,
    GURT_EFORMAT   = -3    /* input data in a layout this routine does not handle */
};

GURT_API const char *gurt_version(void);

/* ------------------------------------------------------- time series (I/Q)
 * gurt_iwrf_index: walk IWRF packets from byte `start`; per packet store its
 * offset, id and length (at most maxpk). Stops at an incomplete packet;
 * *next_out is where the next call should start. Resyncs on bad ids.
 *
 * gurt_gather: out[i*size .. ] = buf[offsets[i] .. +size].
 *
 * gurt_iwrf_decode: decode npulse pulse payloads (I/Q pairs, burst gates
 * first, one block per channel; encodings 1 FL32, 2 SCALED_SI16,
 * 3 DBM_PHASE_SI16, 4 SIGMET_FL16, 5 SCALED_SI32) into out_h / out_v
 * (float32 [npulse][ngout][2], out_v may be NULL). Missing gates are NaN.
 * Returns GURT_EFORMAT (after decoding the rest) if a pulse was unusable.
 *
 * gurt_iq_moments: moments for nrays rays, ray r = pulses
 * [ray_start[r], ray_start[r] + ray_len[r]) of h / v (float32
 * [npulse][ngates][2]; v may be NULL). par[GURT_IQ_NPAR] as below; staggered
 * PRT when par[PRT_LONG] > par[PRT] (rays must then start on a short-PRT
 * pulse). out = float32 [GURT_IQ_NF][nrays][ngates], NaN where undefined.
 */
enum {
    GURT_IQP_WAVELENGTH = 0, GURT_IQP_PRT, GURT_IQP_PRT_LONG, GURT_IQP_NOISE_H, GURT_IQP_NOISE_V,
    GURT_IQP_DBZ0_H, GURT_IQP_DBZ0_V, GURT_IQP_DBZ_CORR, GURT_IQP_ZDR_CAL, GURT_IQP_PHIDP_OFF,
    GURT_IQP_VEL_SIGN, GURT_IQP_SNR_MIN, GURT_IQP_ATTEN_WL, GURT_IQP_GAIN_H, GURT_IQP_GAIN_V,
    GURT_IQP_SWAP_ODD, GURT_IQP_PHIDP_SIGN, GURT_IQ_NPAR
};
enum {
    GURT_IQF_DBZ = 0, GURT_IQF_VEL, GURT_IQF_WIDTH, GURT_IQF_SNR, GURT_IQF_NCP, GURT_IQF_DBM,
    GURT_IQF_ZDR, GURT_IQF_RHOHV, GURT_IQF_PHIDP, GURT_IQF_DBZV, GURT_IQF_SNRV, GURT_IQF_DBMV,
    GURT_IQ_NF
};
/* Optional par[GURT_IQP_FIELD_MASK] (pass npar > GURT_IQ_NPAR): bit f set =
 * compute field f. out then holds only the selected fields' planes, in
 * GURT_IQF order (float32 [nselected][out_nrays][ngates]); 0 = all fields. */
#define GURT_IQP_FIELD_MASK GURT_IQ_NPAR
/* Optional par[GURT_IQP_UVM_VMAX] (pass npar > GURT_IQP_UVM_VMAX): > 0 dealiases staggered-PRT velocity with
 * unfolded-velocity matching (gurt_uvm_batch) up to +-this many m/s instead of the M:N table. */
#define GURT_IQP_UVM_VMAX (GURT_IQ_NPAR + 1)
GURT_API int gurt_iwrf_index(const uint8_t *buf, int64_t n, int32_t big_endian, int64_t start,
                             int64_t maxpk, int64_t *offsets, int32_t *ids, int32_t *lens,
                             int64_t *npk_out, int64_t *next_out);
GURT_API int gurt_gather(const uint8_t *buf, int64_t n, const int64_t *offsets, int64_t count,
                         int32_t size, uint8_t *out);
GURT_API int gurt_iwrf_decode(const uint8_t *buf, int64_t n, int32_t big_endian, int64_t npulse,
                              const int64_t *payload_off, const int32_t *encoding,
                              const int32_t *nchan, const int32_t *ngates, const int32_t *nburst,
                              const float *scale, const float *offset, int32_t ngout,
                              float sat_mult, float *out_h, float *out_v);
GURT_API int gurt_iq_moments(const float *h, const float *v, int64_t npulse, int32_t ngates,
                             int32_t nrays, const int32_t *ray_start, const int32_t *ray_len,
                             const float *ray_el, const double *range_km, const double *par,
                             int32_t npar, float *out);
/* Same, writing rays into rows [out_ray0, out_ray0 + nrays) of an output
 * float32 [GURT_IQ_NF][out_nrays][ngates] (so threads can share one buffer). */
GURT_API int gurt_iq_moments_into(const float *h, const float *v, int64_t npulse, int32_t ngates,
                                  int32_t nrays, const int32_t *ray_start, const int32_t *ray_len,
                                  const float *ray_el, const double *range_km, const double *par,
                                  int32_t npar, int32_t out_nrays, int32_t out_ray0, float *out);
/* gurt_form_rays: split pulses [0, n) into dwells of N consecutive pulses.
 * A ray never spans a sweep change, a time gap > gap_s, or (when
 * exclude_transition) an antenna-transition pulse. Staggered PRT (stag): rays
 * start on a short-PRT pulse (prt[i+1] < prt[i]) and short rays have even
 * length. A segment's remainder is kept as a short ray when it has
 * >= max(3 or 6, N/2) pulses. When !final, an unfinished ray at the end is
 * left for the next call: *next = the first pulse not consumed.
 * starts / lens need room for n entries; *nrays = rays written. */
/* Same as gurt_iq_moments_into, with h / v given as 16-bit sample codes
 * (uint16 [npulse][ngates][2], I then Q; vc may be NULL) decoded through
 * lut[65536] (float32, already scaled): half the memory of float pairs. */
GURT_API int gurt_iq_moments_codes(const uint16_t *hc, const uint16_t *vc, const float *lut,
                                   int64_t npulse, int32_t ngates, int32_t nrays,
                                   const int32_t *ray_start, const int32_t *ray_len,
                                   const float *ray_el, const double *range_km, const double *par,
                                   int32_t npar, int32_t out_nrays, int32_t out_ray0, float *out);
/* gurt_vaisala_index: walk the "...PulseHdr start" ... "...PulseHdr end"
 * text headers of an RVP8 / RVP900 time-series archive from byte `start`.
 * Per pulse: body[i] = offset of its I/Q bytes, vals[7 i ..] = iNumVecs,
 * iVIQPerBin (>= 1), iAz, iEl, iPrevPRT, iTimeUTC, iMSecUTC (0 / 1 when
 * absent). Stops at maxp pulses or at a pulse whose body runs past n. */
GURT_API int gurt_vaisala_index(const uint8_t *buf, int64_t n, int64_t start, int64_t maxp,
                                int64_t *body, int64_t *vals, int64_t *count);
GURT_API int gurt_form_rays(int64_t n, const double *t, const double *prt, const uint8_t *trans,
                            const int32_t *sweep, int32_t N, int32_t stag, int32_t exclude_transition,
                            int32_t final, double gap_s, int32_t *starts, int32_t *lens,
                            int64_t *nrays, int64_t *next);

/* ------------------------------------------------- RadarKit .rkc / .rkr I/Q
 * gurt_rk_header: info[GURT_RK_NINFO] (below) and the radar name (129 bytes,
 * NUL-terminated). GURT_EFORMAT for an unknown build (info[GURT_RK_BUILD]
 * then holds the number found, 0 if the rest of the header is bad).
 * gurt_rk_index: walk the pulses from byte `start`; per pulse the offset of
 * its samples, gates, marker, config index, transmit tic, host time (epoch s),
 * raw gate size (m), elevation and azimuth (deg). Stops at maxp pulses or at a
 * cut-off pulse; GURT_EFORMAT when a pulse header makes no sense.
 * gurt_rk_decode: samples -> float32 [npulse][ngout][2] (either may be NULL).
 * Data type 1 = raw (int16), 2 = compressed (float32). */
enum {
    GURT_RK_BUILD = 0, GURT_RK_DTYPE, GURT_RK_DATA_OFF, GURT_RK_RATIO, GURT_RK_TICS,
    GURT_RK_LAT, GURT_RK_LON, GURT_RK_HEADING, GURT_RK_HEIGHT, GURT_RK_WAVELENGTH,
    GURT_RK_SWEEP_EL, GURT_RK_SWEEP_AZ, GURT_RK_MARKER, GURT_RK_GATES, GURT_RK_GATE_M,
    GURT_RK_NOISE_H, GURT_RK_NOISE_V, GURT_RK_ZCAL_H, GURT_RK_ZCAL_V, GURT_RK_DCAL, GURT_RK_PCAL,
    GURT_RK_PRT, GURT_RK_PW = GURT_RK_PRT + 8, GURT_RK_NINFO = GURT_RK_PW + 8
};
GURT_API int gurt_rk_header(const uint8_t *buf, int64_t n, double *info, char *name);
GURT_API int gurt_rk_index(const uint8_t *buf, int64_t n, int32_t build, int32_t dtype,
                           int64_t start, int64_t maxp, int64_t *payload, int32_t *gates,
                           uint32_t *marker, int32_t *cfg, uint64_t *tic, double *time,
                           float *gate_m, float *el, float *az, int64_t *count);
GURT_API int gurt_rk_decode(const uint8_t *buf, int64_t n, int32_t dtype, int64_t npulse,
                            const int64_t *payload, const int32_t *gates, int32_t ngout,
                            float *out_h, float *out_v);

/* ------------------------------------------------------- SMG1 (TDWR) I/Q
 * gurt_smg1_index: walk every record. counts = pulses, radials, malformed
 * pulses, 1 if the file is cut off; call once with maxp = maxr = 0 to size the
 * arrays. Per pulse: payload offset of the samples; pint = gates, subtype,
 * azimuth word A, azimuth word B; pdbl = time, 72 MHz counter, PRT ticks,
 * transmit burst magnitude. Per radial record: rpulse = pulses before it; rdbl
 * = azimuth, elevation, scan rate, gates, PRT us, noise mW. info = the site
 * record's latitude, longitude west, Tx kW, antenna gain, loss 1, beamwidth h,
 * v (rad), |K|^2, loss 2, frequency MHz, loss 3, pulse width s, then the tilt
 * and volume numbers (NaN when absent).
 * gurt_smg1_table: value of each of the 65536 sample codes.
 * gurt_smg1_codes: sample codes (native byte order) [npulse][ngout][2]; every
 * pulse must have at least ngout gates. */
enum {
    GURT_SMG1_PINT = 4, GURT_SMG1_PDBL = 4, GURT_SMG1_RDBL = 6,
    GURT_SMG1_TILT = 12, GURT_SMG1_VOLUME = 13, GURT_SMG1_NINFO = 14
};
GURT_API int gurt_smg1_index(const uint8_t *buf, int64_t n, int64_t maxp, int64_t maxr,
                             int64_t *payload, int32_t *pint, double *pdbl,
                             int64_t *rpulse, double *rdbl, double *info, int64_t *counts);
GURT_API int gurt_smg1_table(float *lut);
GURT_API int gurt_smg1_codes(const uint8_t *buf, int64_t n, int64_t npulse, const int64_t *payload,
                             const int32_t *gates, int32_t ngout, uint16_t *out);

/* Samples stored [gate][pulse][I, Q] (frxxIQ) -> [pulse][ngates][I, Q]: fills
 * gates gate0 .. gate0 + nsrc - 1 of `out`. */
GURT_API int gurt_iq_range_to_pulse(const float *src, int32_t nsrc, int64_t npulse,
                                    int32_t gate0, int32_t ngates, float *out);

/* ---------------------------------------------------------------- despeckle
 * DREADER despeck_parm. A good gate is deleted (set NaN) when fewer than
 * `min_good` of the good gates in its (2r+1)x(2r+1) window (itself excluded)
 * remain; the minimum scales down at clipped sweep edges. Repeats until a pass
 * removes nothing, or `max_pass` passes (0 = until stable). Each pass reads
 * the data as it stood at the start of the pass.
 * wrap != 0 treats the ray axis as circular (full-circle sweeps).
 * n_removed / n_passes may be NULL.
 */
GURT_API int gurt_despeckle(float *data, int32_t nrays, int32_t ngates,
                            int32_t radius, int32_t min_good, int32_t max_pass,
                            int32_t wrap, const uint8_t *region,
                            int64_t *n_removed, int32_t *n_passes);

/* ---------------------------------------------------------------- deglitch
 * DREADER deglitch_parm as used by GURT (edit/deglitch.py).
 *
 * A gate whose |value - median of its good neighbors| exceeds `thresh` is
 * folded by +/- 2*nyquist steps toward the median; the closest result wins. If
 * none lands within `thresh` the gate is deleted (delete_bad) or left alone.
 * Passes repeat until the glitch count stops changing, or max_pass (0 =
 * until stable).
 *
 * nyq       per-ray Nyquist of `data`, length nrays (required)
 * numprt    1: fold against nyq only
 *           2: two-PRT: after nyq fails, retry prt1 (with nyq1) then prt2
 *              (with nyq2), each a separate velocity field
 *           3: same-field retry: re-fold the original value against nyq1 then
 *              nyq2 (staggered PRT with one combined velocity field)
 * prt1, prt2, nyq1, nyq2 used for numprt 2 / 3 as described (else NULL).
 * n_glitch / n_passes may be NULL (n_glitch = glitches found in the last pass).
 */
GURT_API int gurt_deglitch(float *data, int32_t nrays, int32_t ngates,
                           const double *nyq, int32_t radius, double thresh,
                           int32_t max_pass, int32_t delete_bad, int32_t numprt,
                           const float *prt1, const float *prt2,
                           const double *nyq1, const double *nyq2,
                           const uint8_t *region,
                           int64_t *n_glitch, int32_t *n_passes);

/* ---------------------------------------------------------------- gap fill
 * Fill missing gates along each ray from the nearest `n_neighbors` good gates
 * (alternating left / right outward), by median or mean, over `n_passes`
 * sweeps (a filled gate counts as a neighbor afterwards).
 * `protect` (uint8, may be NULL): non-zero gates are never filled (gates that
 * were missing in the original data, before deglitching).
 * Returns the number of gates filled in *n_filled (may be NULL).
 */
GURT_API int gurt_gapfill(float *data, int32_t nrays, int32_t ngates,
                          int32_t n_neighbors, int32_t use_median,
                          int32_t n_passes, const uint8_t *protect,
                          const uint8_t *region, int64_t *n_filled);
/* gurt_ordered_fill: the Gap Fill Brush's ordered 3x3 fill (gui/brushes.py).
 * data (float64, in place): target gates hold bad_val; repeated raster passes
 * fill each one from the median (use_median) or mean of its >= 2 valid 3x3
 * neighbors (|v - bad_val| > 1e-5), reusing fills at once, until a pass
 * changes nothing or max_passes. */
GURT_API int gurt_ordered_fill(double *data, int32_t nrays, int32_t ngates, double bad_val,
                               const uint8_t *target, int32_t use_median, int32_t max_passes,
                               int64_t *n_filled);

/* gurt_sigmet_decompress: decode nrays SIGMET/IRIS rays starting at
 * (rec_idx, word_idx) of records (nrecords x 3072 int16). raw is
 * nrays x (nbins + 6) int16, pre-filled by the caller (sigmet_reader fills 1);
 * a missing ray gets raw[4] = -1. Returns the position after the last ray read
 * and the number of rays read (< nrays when the file is truncated). */
GURT_API int gurt_sigmet_decompress(const int16_t *records, int32_t nrecords, int32_t rec_idx,
                                    int32_t word_idx, int32_t nrays, int32_t nbins, int16_t *raw,
                                    int32_t *rec_out, int32_t *word_out, int32_t *nrays_read);

/* ------------------------------------------------------------------ unfold
 * DREADER dealias_parm (unfold mode), Bargen-Brown style. For each good gate
 * (ray by ray, range increasing, edited in place) a local reference velocity is
 * the median of the good gates among the previous radius+1 gates on the same
 * ray (already-unfolded values). If the gate differs from it by more than
 * thresh*nyquist it is stepped by +/-2*nyquist toward the reference for as
 * long as it stays on the same side, and the closest value seen is kept.
 * Gates with no reference value are left alone.
 *
 * Optional reference sweep (ref != NULL, [ref_nrays][ref_ngates], NaN = missing):
 * the reference is instead the median of the good ref gates within +/-radius
 * gates of the matching ref gate (ray_map[ray] / gate_map[gate] give the ref
 * ray / gate index, or -1 for none), then the nearest good gate along that ref
 * ray. When the reference gives nothing the same-ray rule above is used.
 *
 * nyq   per-ray Nyquist (length nrays). n_unfolded may be NULL.
 */
GURT_API int gurt_unfold(float *data, int32_t nrays, int32_t ngates,
                         const double *nyq, int32_t radius, double thresh,
                         const float *ref, int32_t ref_nrays, int32_t ref_ngates,
                         const int32_t *ray_map, const int32_t *gate_map,
                         const uint8_t *region, int64_t *n_unfolded);
/* gurt_unfold_ex: gurt_unfold plus solo3-style fold caps (max_pos / max_neg
 * +-2*Nyquist steps, 0 = unlimited), az_rays (also use the same-range gates of
 * the previous az_rays rays as reference), shear (leave a gate alone when it is
 * continuous with either the along-ray or the azimuthal reference) and protect
 * (uint8 mask of gates never changed). All float32, as edit/unfold.py. */
GURT_API int gurt_unfold_ex(float *data, int32_t nrays, int32_t ngates, const double *nyq,
                            int32_t radius, double thresh, const float *ref, int32_t ref_nrays,
                            int32_t ref_ngates, const int32_t *ray_map, const int32_t *gate_map,
                            const uint8_t *region, int32_t max_pos, int32_t max_neg,
                            int32_t az_rays, int32_t shear, const uint8_t *protect,
                            int64_t *n_unfolded);


/* ---------------------------------------------------------------- tormodel
 * DREADER tormodel: an analytic tornado wind field driven by radar observations.
 * Observations (time, vortex position as radar azimuth / range, radius of maximum
 * wind and tangential / radial wind-profile attributes) are interpolated to a
 * regular time axis (cubic spline for the position, linear for everything else,
 * translation from the position track), and the horizontal wind is
 *     V = translation + Vt(r) * tangential + Vr(r) * radial,
 *     V*(r) = Vmax* * (r / R)^exp   (core exponent for r <= R, decay exponent beyond).
 * Arrays are float32; angles are degrees (meteorological: 0 = north, clockwise);
 * x east, y north, meters from the radar.
 *
 * gurt_tor_interp  obs: [numobs][GURT_TOR_NOBS] (order GURT_OBS_*), tobs: seconds
 *                  (strictly increasing, int32 -- pass them relative to any origin),
 *                  step t is at t0 + t*dt (same origin). state: [numt][GURT_TOR_NSTATE]
 *                  (order GURT_ST_*). Needs numobs >= 2 and numt >= 3.
 * gurt_tor_grid    wind on an x/y grid at one time step. Outputs [numy][numx], any may be NULL.
 * gurt_tor_maxgrid maximum speed over the first `nsteps` steps (0 = the first step only).
 * gurt_tor_point   time series at a point: out [numt][4] = tornado distance, tornado
 *                  direction, wind speed, wind direction.
 * gurt_tor_latlon  latitude / longitude of a ground point x, y meters from the radar.
 * gurt_tor_polar / gurt_tor_cart  DREADER's coordinate conversions (x, y <-> range, azimuth).
 */
#define GURT_TOR_NOBS   9
#define GURT_TOR_NSTATE 13
enum { GURT_OBS_AZIM, GURT_OBS_RANG, GURT_OBS_RADIUS, GURT_OBS_MAXTAN, GURT_OBS_CORETAN,
       GURT_OBS_DECAYTAN, GURT_OBS_MAXRAD, GURT_OBS_CORERAD, GURT_OBS_DECAYRAD };
enum { GURT_ST_X, GURT_ST_Y, GURT_ST_AZIM, GURT_ST_RANG, GURT_ST_RADIUS, GURT_ST_TRANSVEL,
       GURT_ST_TRANSANG, GURT_ST_MAXTAN, GURT_ST_CORETAN, GURT_ST_DECAYTAN, GURT_ST_MAXRAD,
       GURT_ST_CORERAD, GURT_ST_DECAYRAD };

GURT_API int gurt_tor_interp(int32_t numobs, const int32_t *tobs, const float *obs,
                             int32_t numt, int32_t t0, int32_t dt, float *state);
GURT_API int gurt_tor_grid(const float *state, int32_t numt, int32_t tstep,
                           int32_t x0, int32_t dx, int32_t numx, int32_t y0, int32_t dy, int32_t numy,
                           float *speed, float *direc, float *tordist, float *posang);
GURT_API int gurt_tor_maxgrid(const float *state, int32_t numt, int32_t nsteps,
                              int32_t x0, int32_t dx, int32_t numx, int32_t y0, int32_t dy, int32_t numy,
                              float *maxspeed);
GURT_API int gurt_tor_point(const float *state, int32_t numt, float xpos, float ypos, float *out);
GURT_API int gurt_tor_latlon(float radar_lat, float radar_lon, float xpos, float ypos,
                             float *lat, float *lon);
GURT_API int gurt_tor_polar(float x, float y, float *mag, float *angle);
GURT_API int gurt_tor_cart(float mag, float angle, float *x, float *y);

/* ---------------------------------------------------------------- objective analysis
 * 2-D multi-pass Barnes (hsp = kappa, km^2 or whatever unit x/y use) or Cressman (hsp = radius) analysis of n
 * scattered observations (x, y, v; non-finite ones ignored) onto an nx*ny grid, row-major, x fastest:
 * grid point (i, j) is at (x0 + i*dx, y0 + j*dy). Pass k>1 uses hsp*gamma^(k-1) (Barnes) and corrects the
 * previous analysis with the weighted mean residual of the observations (bilinear back-interpolation).
 * A grid point is valid (else NaN) when its pass-1 weight sum >= minsum and it has >= mincount observations.
 * count (optional, nx*ny) receives the pass-1 observation count. */
enum { GURT_OBAN_CRESSMAN = 1, GURT_OBAN_BARNES = 2 };
GURT_API int gurt_oban2d(int64_t n, const double *x, const double *y, const double *v,
                         int32_t method, double hsp, double gamma, int32_t npass,
                         int32_t nx, int32_t ny, double x0, double y0, double dx, double dy,
                         double minsum, int32_t mincount, double *out, int32_t *count);

/* ---------------------------------------------------------------- sweep-to-sweep azimuth jiggle
 * Two sweeps (azimuths sorted ascending in [0,360), data[ray*ngates+gate] float with NaN for missing, ranges in
 * meters, el in degrees) are bilinearly sampled on a common ground-range / azimuth grid (ground range r0..r1 m in
 * dr steps, azimuth bins daz deg), for each trial shift d: sweep A's azimuths are moved by dir_a*d and B's by dir_b*d
 * (dir = +1 clockwise, -1 counter-clockwise). Rays more than maxgap deg apart are not interpolated across.
 * For every shift: sumsq = sum (a-b)^2 * r, sumw = sum r, count = number of grid cells used.
 * The area-weighted RMS difference is sqrt(sumsq/sumw). Returns 0 on success. */
GURT_API int gurt_azjitter_pair(
    int64_t na, const double *az_a, int64_t ng_a, const double *rng_a, double el_a, const float *va, double dir_a,
    int64_t nb, const double *az_b, int64_t ng_b, const double *rng_b, double el_b, const float *vb, double dir_b,
    int64_t nshift, const double *shifts,
    double r0, double r1, double dr, double daz, double maxgap,
    double *sumsq, double *sumw, int64_t *count);

/* internal (single gate), used by the staggered-PRT moments */
int gurt_uvm_core(const double *vel, const double *va, const double *w, int m, double vmax,
                  int np, double dev_lim, int pick, double *v_out, double *v_alt, int *fail, double *dev_out);

/* gurt_uvm_batch: unfolded-velocity matching (Trunk & Brockett 1993; Cho 2005, 2010) for n gates with m velocity
 * estimates each (vel float[n][m], NaN = unusable) whose unambiguous velocities are va[m] (m/s, each
 * estimate is known modulo 2 va[p]). w = optional float[n][m] quality weights (SQI). vmax = largest |velocity|
 * considered; np = window length (<= 0: the number of usable estimates); dev_lim = the best window's weighted
 * median absolute deviation above which fail is set (<= 0: never); pick 0 = weighted median of the best
 * cluster, 1 = the cluster member from the estimate with the largest weight. v_alt (optional) = the alternative
 * dealiased velocity (next best, non-overlapping cluster); fail (optional) uint8[n]. */
GURT_API int gurt_uvm_batch(const float *vel, const double *va, const float *w, int64_t n, int32_t m,
                            double vmax, int32_t np, double dev_lim, int32_t pick,
                            float *v_out, float *v_alt, uint8_t *fail);
/* gurt_unwrap: global quality-guided dealiasing of a velocity sweep float[nr][ng] (NaN = no data) with per-ray Nyquist
 * velocity nyq[nr]. q = optional float[nr][ng] quality weights in 0..1 (NCP, SQI, scaled SNR). wrap != 0: ray nr-1
 * touches ray 0 (full circle). anchor != 0: every connected region is shifted by whole folds so its median lies within
 * +-nyq. qmin: gates with q < qmin are left as measured and take no part (needs q); fill > 0 then folds them (up to `fill` passes) to the median of the unfolded gates around them (5 rays x 7 gates, at least 5). out = float[nr][ng] (NaN where v is NaN). n_regions (optional) = number of connected regions. See src/unwrap.c. */
GURT_API int gurt_unwrap(const float *v, const float *q, const double *nyq, int32_t nr, int32_t ng,
                         int32_t wrap, int32_t anchor, double qmin, int32_t fill, float *out, int32_t *n_regions);
/* gurt_fdc: 2-D false-dealias correction of a velocity sweep float[nrays][ngates] (in place); see src/dealias.c. */
GURT_API int gurt_fdc(float *v, const double *nyq, const float *sqi, int32_t nrays, int32_t ngates,
                      int32_t ry, int32_t rg, int32_t wrap, double tol, double sqi_lim,
                      int32_t replace, int32_t min_n, int64_t *n_changed);

#ifdef __cplusplus
}
#endif
#endif /* GURT_H */
