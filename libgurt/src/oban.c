/* SPDX-License-Identifier: GPL-2.0-only
 * libgurt - Copyright (C) the GURT authors.
 * This program is free software; you can redistribute it and/or modify it under
 * the terms of the GNU General Public License version 2 as published by the
 * Free Software Foundation. WITHOUT ANY WARRANTY; see the file LICENSE.
 *
 * 2-D multi-pass objective analysis (Cressman 1959; Barnes 1964; Koch et al. 1983
 * successive corrections) of scattered observations onto a regular grid.
 * Written from the published algorithms; a re-implementation of what
 * oban/multi_oban does for one horizontal plane, not a translation of that code.
 */
#include "gurt.h"
#include "util.h"
#include <string.h>

/* bilinear sample of a grid (row-major, ny rows of nx); returns 0 when any corner is NaN / outside */
static int sample(const double *g, int nx, int ny, double fx, double fy, double *out)
{
    int i = (int)floor(fx), j = (int)floor(fy);
    if (i < 0 || j < 0 || i >= nx - 1 || j >= ny - 1) {
        if (i == nx - 1 && fx == (double)i) i--;          /* exactly on the last column / row */
        if (j == ny - 1 && fy == (double)j) j--;
        if (i < 0 || j < 0 || i >= nx - 1 || j >= ny - 1) return 0;
    }
    double tx = fx - i, ty = fy - j;
    double a = g[(size_t)j * nx + i], b = g[(size_t)j * nx + i + 1];
    double c = g[(size_t)(j + 1) * nx + i], d = g[(size_t)(j + 1) * nx + i + 1];
    if (isnan(a) || isnan(b) || isnan(c) || isnan(d)) return 0;
    *out = (1 - ty) * ((1 - tx) * a + tx * b) + ty * ((1 - tx) * c + tx * d);
    return 1;
}

/* Accumulate  sw += w  and  sv += w*val[p]  (val = obs - background in correction passes) on the grid. */
static void scatter(int n, const double *x, const double *y, const double *val, const unsigned char *use,
                    int method, double par, int nx, int ny, double x0, double y0, double dx, double dy,
                    double *sw, double *sv, int *cnt)
{
    /* Barnes: par = kappa (weight exp(-d^2/kappa), cut at d^2 = 7 kappa); Cressman: par = R */
    double rad = method == GURT_OBAN_BARNES ? sqrt(7.0 * par) : par;
    int ri = (int)ceil(rad / dx), rj = (int)ceil(rad / dy);
    double *ex = malloc(sizeof(double) * (2 * ri + 2)), *ey = malloc(sizeof(double) * (2 * rj + 2));
    if (!ex || !ey) { free(ex); free(ey); return; }
    for (int p = 0; p < n; p++) {
        if (!use[p]) continue;
        int ci = (int)floor((x[p] - x0) / dx + 0.5), cj = (int)floor((y[p] - y0) / dy + 0.5);
        int i0 = ci - ri, i1 = ci + ri, j0 = cj - rj, j1 = cj + rj;
        if (i1 < 0 || j1 < 0 || i0 >= nx || j0 >= ny) continue;
        if (i0 < 0) i0 = 0;
        if (j0 < 0) j0 = 0;
        if (i1 >= nx) i1 = nx - 1;
        if (j1 >= ny) j1 = ny - 1;
        if (method == GURT_OBAN_BARNES) {                  /* separable weights */
            for (int i = i0; i <= i1; i++) { double d = x[p] - (x0 + i * dx); ex[i - i0] = exp(-d * d / par); }
            for (int j = j0; j <= j1; j++) { double d = y[p] - (y0 + j * dy); ey[j - j0] = exp(-d * d / par); }
            for (int j = j0; j <= j1; j++) {
                double dyy = y[p] - (y0 + j * dy);
                for (int i = i0; i <= i1; i++) {
                    double dxx = x[p] - (x0 + i * dx);
                    if (dxx * dxx + dyy * dyy > 7.0 * par) continue;
                    double w = ex[i - i0] * ey[j - j0];
                    size_t k = (size_t)j * nx + i;
                    sw[k] += w; sv[k] += w * val[p];
                    if (cnt) cnt[k]++;
                }
            }
        } else {
            double R2 = par * par;
            for (int j = j0; j <= j1; j++) {
                double dyy = y[p] - (y0 + j * dy);
                for (int i = i0; i <= i1; i++) {
                    double dxx = x[p] - (x0 + i * dx);
                    double d2 = dxx * dxx + dyy * dyy;
                    if (d2 >= R2) continue;
                    double w = (R2 - d2) / (R2 + d2);
                    size_t k = (size_t)j * nx + i;
                    sw[k] += w; sv[k] += w * val[p];
                    if (cnt) cnt[k]++;
                }
            }
        }
    }
    free(ex); free(ey);
}

GURT_API int gurt_oban2d(int64_t n, const double *x, const double *y, const double *v,
                         int32_t method, double hsp, double gamma, int32_t npass,
                         int32_t nx, int32_t ny, double x0, double y0, double dx, double dy,
                         double minsum, int32_t mincount, double *out, int32_t *count)
{
    if (!x || !y || !v || !out || n < 0 || nx < 2 || ny < 2 || dx <= 0 || dy <= 0 || hsp <= 0 ||
        npass < 1 || gamma <= 0 || (method != GURT_OBAN_BARNES && method != GURT_OBAN_CRESSMAN))
        return GURT_EARG;
    size_t N = (size_t)nx * ny;
    double *sw = malloc(N * sizeof(double)), *sv = malloc(N * sizeof(double));
    int *cnt = calloc(N, sizeof(int));
    unsigned char *use = malloc((size_t)(n > 0 ? n : 1));
    double *res = malloc((n > 0 ? (size_t)n : 1) * sizeof(double));
    if (!sw || !sv || !cnt || !use || !res) { free(sw); free(sv); free(cnt); free(use); free(res); return GURT_ENOMEM; }
    for (int64_t p = 0; p < n; p++) use[p] = isfinite(v[p]) && isfinite(x[p]) && isfinite(y[p]);
    memset(sw, 0, N * sizeof(double)); memset(sv, 0, N * sizeof(double));
    scatter((int)n, x, y, v, use, method, hsp, nx, ny, x0, y0, dx, dy, sw, sv, cnt);
    for (size_t k = 0; k < N; k++)
        out[k] = (sw[k] > 0 && sw[k] >= minsum && cnt[k] >= mincount) ? sv[k] / sw[k] : NAN;
    if (count) for (size_t k = 0; k < N; k++) count[k] = cnt[k];
    double par = hsp;
    for (int pass = 2; pass <= npass; pass++) {
        par = method == GURT_OBAN_BARNES ? par * gamma : par * sqrt(gamma);     /* Cressman: R shrinks by sqrt(gamma) so R^2 follows gamma */
        for (int64_t p = 0; p < n; p++) {                                         /* residual vs. the current analysis */
            double b;
            if (use[p] && sample(out, nx, ny, (x[p] - x0) / dx, (y[p] - y0) / dy, &b)) res[p] = v[p] - b;
            else { res[p] = 0; use[p] = 0; }
        }
        memset(sw, 0, N * sizeof(double)); memset(sv, 0, N * sizeof(double));
        scatter((int)n, x, y, res, use, method, par, nx, ny, x0, y0, dx, dy, sw, sv, NULL);
        for (size_t k = 0; k < N; k++)
            if (!isnan(out[k]) && sw[k] > 0) out[k] += sv[k] / sw[k];
    }
    free(sw); free(sv); free(cnt); free(use); free(res);
    return GURT_OK;
}
