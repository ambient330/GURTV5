/* SPDX-License-Identifier: GPL-2.0-only
 * libgurt - Copyright (C) the GURT authors.
 * This program is free software; you can redistribute it and/or modify it under
 * the terms of the GNU General Public License version 2 as published by the
 * Free Software Foundation. It is distributed WITHOUT ANY WARRANTY; see the
 * file LICENSE.
 *
 * Velocity dealiasing from several velocity estimates of one gate (multi-PRI / staggered-PRT) and the 2-D
 * false-dealias correction that follows it.
 *
 * UVM (unfolded-velocity matching; Trunk & Brockett 1993, Cho 2005, 2010): every velocity v_p + 2 k va_p
 * within vmax is listed and sorted, a window of np entries slides over the list, and the window with the
 * smallest weighted median absolute deviation (weights = signal quality) is where the PRIs agree. Its weighted
 * median is the result (pick = 0), or the member from the PRI with the largest weight (pick = 1). The best
 * non-overlapping window gives the alternative. A result is flagged failed when the smallest deviation exceeds
 * dev_lim or fewer than two estimates are usable. Written from the papers; no code from other packages.
 */
#include "gurt.h"
#include "util.h"
#include <string.h>

#define UVM_MAXC 1024

typedef struct { double v, w; int p; } uvm_c;

static void sort_c(uvm_c *c, int n)
{
    for (int i = 1; i < n; i++) {                   /* insertion sort: n is a few dozen */
        uvm_c x = c[i];
        int j = i - 1;
        while (j >= 0 && c[j].v > x.v) { c[j + 1] = c[j]; j--; }
        c[j + 1] = x;
    }
}

/* weighted median of the sorted entries c[0..n-1]; the value where the cumulative weight reaches
 * half the total (the mean of two values when it reaches it exactly) */
static double wmedian_c(const uvm_c *c, int n)
{
    double tot = 0;
    for (int i = 0; i < n; i++) tot += c[i].w;
    if (!(tot > 0)) return c[n / 2].v;
    double cum = 0;
    for (int i = 0; i < n; i++) {
        cum += c[i].w;
        if (cum >= 0.5 * tot) {
            if (i + 1 < n && fabs(cum - 0.5 * tot) <= 1e-12 * tot) return 0.5 * (c[i].v + c[i + 1].v);
            return c[i].v;
        }
    }
    return c[n - 1].v;
}

static double wmad_c(const uvm_c *c, int n, double wm)
{
    double s = 0, t = 0;
    for (int i = 0; i < n; i++) { s += c[i].w * fabs(c[i].v - wm); t += c[i].w; }
    return t > 0 ? s / t : INFINITY;
}

/* One gate. vel/va/w: m values each (w may be NULL). Returns 0 normally; *fail is set to 1 when
 * the result is not trustworthy. v_out / v_alt are NaN when no estimate was usable. */
int gurt_uvm_core(const double *vel, const double *va, const double *w, int m, double vmax,
                  int np, double dev_lim, int pick, double *v_out, double *v_alt, int *fail,
                  double *dev_out)
{
    uvm_c c[UVM_MAXC];
    int n = 0, nvalid = 0, first = -1;
    *fail = 1; *v_out = NAN; *v_alt = NAN;
    if (dev_out) *dev_out = NAN;
    for (int p = 0; p < m; p++) {
        if (!isfinite(vel[p]) || !(va[p] > 0)) continue;
        nvalid++;
        if (first < 0) first = p;
        double wt = (w && isfinite(w[p])) ? (w[p] > 1e-6 ? w[p] : 1e-6) : 1.0;
        int k0 = (int)ceil((-vmax - vel[p]) / (2.0 * va[p]));
        int k1 = (int)floor((vmax - vel[p]) / (2.0 * va[p]));
        for (int k = k0; k <= k1; k++) {
            if (n >= UVM_MAXC) return GURT_EARG;    /* vmax is far too large for these Nyquist velocities */
            c[n].v = vel[p] + 2.0 * k * va[p]; c[n].w = wt; c[n].p = p; n++;
        }
    }
    if (nvalid == 0) return 0;
    if (nvalid == 1 || n == 0) { *v_out = *v_alt = vel[first]; return 0; }
    if (np <= 0 || np > nvalid) np = nvalid;
    if (n < np) { *v_out = *v_alt = vel[first]; return 0; }
    sort_c(c, n);
    double best = INFINITY, wm_best = 0;
    int qbest = -1;
    for (int q = 0; q + np <= n; q++) {
        double wm = wmedian_c(c + q, np), d = wmad_c(c + q, np, wm);
        if (d < best) { best = d; wm_best = wm; qbest = q; }
    }
    if (qbest < 0) { *v_out = *v_alt = vel[first]; return 0; }
    double vv = wm_best;
    if (pick) {                                     /* member of the cluster from the PRI with the largest weight */
        int bi = qbest;
        for (int i = qbest; i < qbest + np; i++) if (c[i].w > c[bi].w) bi = i;
        vv = c[bi].v;
    }
    double alt = INFINITY, wm_alt = vv;
    for (int q = 0; q + np <= n; q++) {
        if (abs(q - qbest) < np) continue;          /* overlapping windows are the same cluster */
        double wm = wmedian_c(c + q, np), d = wmad_c(c + q, np, wm);
        if (d < alt) { alt = d; wm_alt = wm; }
    }
    *v_out = vv;
    *v_alt = wm_alt;
    if (dev_out) *dev_out = best;
    *fail = (dev_lim > 0 && best > dev_lim) ? 1 : 0;
    return 0;
}

GURT_API int gurt_uvm_batch(const float *vel, const double *va, const float *w, int64_t n, int32_t m,
                            double vmax, int32_t np, double dev_lim, int32_t pick,
                            float *v_out, float *v_alt, uint8_t *fail)
{
    if (!vel || !va || !v_out || n < 0 || m < 1 || m > 16 || !(vmax > 0)) return GURT_EARG;
    double vv[16], ww[16];
    for (int64_t i = 0; i < n; i++) {
        for (int p = 0; p < m; p++) {
            vv[p] = vel[i * m + p];
            ww[p] = w ? w[i * m + p] : 1.0;
        }
        double a, b;
        int f;
        int rc = gurt_uvm_core(vv, va, w ? ww : NULL, m, vmax, np, dev_lim, pick, &a, &b, &f, NULL);
        if (rc) return rc;
        v_out[i] = (float)a;
        if (v_alt) v_alt[i] = (float)b;
        if (fail) fail[i] = (uint8_t)f;
    }
    return GURT_OK;
}

/* weighted median of n (value, weight) pairs; sorts them */
static double wmedian_vw(double *v, double *w, int n)
{
    uvm_c c[256];
    if (n > 256) n = 256;
    for (int i = 0; i < n; i++) { c[i].v = v[i]; c[i].w = w[i]; c[i].p = 0; }
    sort_c(c, n);
    return wmedian_c(c, n);
}

/* 2-D false-dealias correction (after the FDC filter of Cho 2005 / ATC-363 section 3.4.4, adapted
 * to a field that carries only one velocity per gate). Every gate is compared with the weighted
 * median VWM of the (2 ry + 1) x (2 rg + 1) window of ORIGINAL values around it (the gate itself
 * included; rays wrap round when `wrap`; weights = sqi, or 1). When |v - VWM| <= tol the gate
 * stays. Otherwise the fold v + 2 k nyq (|k| <= 3) nearest to VWM is taken if it lies within
 * tol; if none does, the gate becomes VWM when replace is set or its sqi is below sqi_lim, and
 * is left alone otherwise. tol = 0 means that ray's Nyquist velocity. Windows with fewer than
 * min_n finite values are left alone. n_changed (may be NULL) counts the gates changed. */
GURT_API int gurt_fdc(float *v, const double *nyq, const float *sqi, int32_t nrays, int32_t ngates,
                      int32_t ry, int32_t rg, int32_t wrap, double tol, double sqi_lim,
                      int32_t replace, int32_t min_n, int64_t *n_changed)
{
    if (!v || !nyq || nrays < 1 || ngates < 1 || ry < 0 || rg < 0 || (2 * ry + 1) * (2 * rg + 1) > 256)
        return GURT_EARG;
    size_t N = (size_t)nrays * (size_t)ngates;
    float *orig = (float *)malloc(N * sizeof(float));
    if (!orig) return GURT_ENOMEM;
    memcpy(orig, v, N * sizeof(float));
    int64_t changed = 0;
    if (min_n < 1) min_n = 1;
    for (int32_t r = 0; r < nrays; r++) {
        double nq = nyq[r];
        for (int32_t g = 0; g < ngates; g++) {
            float x = orig[IDX(r, g, ngates)];
            if (!isfinite(x)) continue;
            double vals[256], wts[256];
            int k = 0;
            for (int dr = -ry; dr <= ry; dr++) {
                int rr = r + dr;
                if (wrap) rr = ((rr % nrays) + nrays) % nrays;
                else if (rr < 0 || rr >= nrays) continue;
                for (int dg = -rg; dg <= rg; dg++) {
                    int gg = g + dg;
                    if (gg < 0 || gg >= ngates) continue;
                    float y = orig[IDX(rr, gg, ngates)];
                    if (!isfinite(y)) continue;
                    vals[k] = y;
                    double s = sqi ? sqi[IDX(rr, gg, ngates)] : 1.0;
                    wts[k] = (isfinite(s) && s > 1e-6) ? s : 1e-6;
                    k++;
                }
            }
            if (k < min_n) continue;
            double vwm = wmedian_vw(vals, wts, k);
            double t = tol > 0 ? tol : nq;
            if (!(t > 0) || fabs(x - vwm) <= t) continue;
            double bestv = x, bestd = fabs(x - vwm);
            if (nq > 0)
                for (int f = -3; f <= 3; f++) {
                    double cv = x + 2.0 * f * nq, d = fabs(cv - vwm);
                    if (d < bestd) { bestd = d; bestv = cv; }
                }
            float nv = x;
            if (bestd <= t) nv = (float)bestv;
            else {
                double s0 = sqi ? sqi[IDX(r, g, ngates)] : 1.0;
                if (replace || (sqi && isfinite(s0) && s0 < sqi_lim)) nv = (float)vwm;
            }
            if (nv != x) { v[IDX(r, g, ngates)] = nv; changed++; }
        }
    }
    free(orig);
    if (n_changed) *n_changed = changed;
    return GURT_OK;
}
