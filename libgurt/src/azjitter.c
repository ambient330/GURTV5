/* SPDX-License-Identifier: GPL-2.0-only
 * libgurt - Copyright (C) the GURT authors.
 * This program is free software; you can redistribute it and/or modify it under
 * the terms of the GNU General Public License version 2 as published by the
 * Free Software Foundation. WITHOUT ANY WARRANTY; see the file LICENSE.
 *
 * Sweep-to-sweep azimuth "jiggle": sweeps that rotate in opposite directions can have opposite azimuth
 * errors (antenna / time-stamp lag). For each trial shift d, the azimuths of one sweep are moved by +d
 * (clockwise) or -d (counter-clockwise) and both sweeps are bilinearly sampled on one common polar grid on
 * the ground; the cost is the area-weighted mean square difference.  Written from that description only.
 */
#include "gurt.h"
#include "util.h"

/* Bracketing rays for azimuth phi (deg) in sorted azimuths az[0..n-1] (ascending in [0,360)).
 * Returns 0 when the gap between them exceeds maxgap (a hole in the sweep). */
static int bracket(const double *az, int64_t n, double phi, double maxgap, int64_t *i0, int64_t *i1, double *t)
{
    int64_t lo = 0, hi = n;                       /* first index with az >= phi */
    while (lo < hi) { int64_t m = (lo + hi) / 2; if (az[m] < phi) lo = m + 1; else hi = m; }
    int64_t b = lo >= n ? 0 : lo;
    int64_t a = lo == 0 ? n - 1 : lo - 1;
    double gap = az[b] - az[a];
    if (gap < 0) gap += 360.0;
    if (n == 1) gap = 360.0;
    if (gap > maxgap || gap <= 0) return 0;
    double up = phi - az[a];
    if (up < 0) up += 360.0;
    *i0 = a; *i1 = b; *t = up / gap;
    return 1;
}

static double wrap360(double x)
{
    x = fmod(x, 360.0);
    return x < 0 ? x + 360.0 : x;
}

/* One sweep sampled at the grid's azimuth phi_k for every ground range: fills out[nr] (NaN where invalid). */
static void sample_row(const double *az, int64_t na, const double *rng, int64_t ng, double el_deg,
                       const float *v, double shift, double phi, double maxgap,
                       int nr, double r0, double dr, double *out)
{
    int64_t i0, i1; double t;
    double ce = cos(el_deg * 3.14159265358979323846 / 180.0);
    double g0 = rng[0], dg = ng > 1 ? (rng[ng - 1] - rng[0]) / (double)(ng - 1) : 1.0;
    int ok = bracket(az, na, wrap360(phi - shift), maxgap, &i0, &i1, &t);
    for (int j = 0; j < nr; j++) {
        out[j] = NAN;
        if (!ok) continue;
        double R = (r0 + (j + 0.5) * dr) / ce;                  /* slant range of this ground range */
        double fg = (R - g0) / dg;
        if (fg < 0 || fg > (double)(ng - 1)) continue;
        int64_t k = (int64_t)floor(fg);
        if (k >= ng - 1) k = ng > 1 ? ng - 2 : 0;
        double u = ng > 1 ? fg - (double)k : 0.0;
        int64_t k1 = ng > 1 ? k + 1 : k;
        double a = v[i0 * ng + k], b = v[i0 * ng + k1], c = v[i1 * ng + k], d = v[i1 * ng + k1];
        if (isnan(a) || isnan(b) || isnan(c) || isnan(d)) continue;
        out[j] = (1 - t) * ((1 - u) * a + u * b) + t * ((1 - u) * c + u * d);
    }
}

GURT_API int gurt_azjitter_pair(
    int64_t na, const double *az_a, int64_t ng_a, const double *rng_a, double el_a, const float *va, double dir_a,
    int64_t nb, const double *az_b, int64_t ng_b, const double *rng_b, double el_b, const float *vb, double dir_b,
    int64_t nshift, const double *shifts,
    double r0, double r1, double dr, double daz, double maxgap,
    double *sumsq, double *sumw, int64_t *count)
{
    if (na < 1 || nb < 1 || ng_a < 1 || ng_b < 1 || nshift < 1 || dr <= 0 || daz <= 0 || r1 <= r0) return 1;
    int nr = (int)floor((r1 - r0) / dr);
    int nphi = (int)floor(360.0 / daz + 0.5);
    if (nr < 1 || nphi < 1) return 1;
    double *ra = (double *)malloc(sizeof(double) * (size_t)nr * 2);
    if (!ra) return 2;
    double *rb = ra + nr;
    for (int64_t s = 0; s < nshift; s++) {
        double sa = dir_a * shifts[s], sb = dir_b * shifts[s], ss = 0, sw = 0;
        int64_t n = 0;
        for (int k = 0; k < nphi; k++) {
            double phi = (k + 0.5) * daz;
            sample_row(az_a, na, rng_a, ng_a, el_a, va, sa, phi, maxgap, nr, r0, dr, ra);
            sample_row(az_b, nb, rng_b, ng_b, el_b, vb, sb, phi, maxgap, nr, r0, dr, rb);
            for (int j = 0; j < nr; j++) {
                if (isnan(ra[j]) || isnan(rb[j])) continue;
                double d = ra[j] - rb[j], w = r0 + (j + 0.5) * dr;      /* polar cell area ~ r */
                ss += d * d * w; sw += w; n++;
            }
        }
        sumsq[s] = ss; sumw[s] = sw; if (count) count[s] = n;
    }
    free(ra);
    return 0;
}
