/* SPDX-License-Identifier: GPL-2.0-only
 * libgurt - Copyright (C) the GURT authors.
 * This program is free software; you can redistribute it and/or modify it under the terms of the GNU General
 * Public License version 2 as published by the Free Software Foundation. WITHOUT ANY WARRANTY; see the file LICENSE.
 *
 * PPI pixel -> cell map. See include/gurt_raster.h. The cell rules are those of the GPU shader in
 * gui/polar_texture.py: cell = largest i with edge[i] <= x, sweeps that wrap past 360 degrees overlap the way the
 * shader does, and reversed sweeps count rays from the other end.
 */
#include <math.h>
#include <stdlib.h>
#include "gurt_raster.h"
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("O3")
#endif

#define TWO_PI 6.28318530717958647692

/* start[b] = a cell at or below the answer for every x in bin b of [lo, hi): found by the same rule as the final
 * search, slightly before the bin's start so that rounding in the bin number never lands past the answer. */
static int build_start(const double *e, int n, int m, double lo, double w, int32_t *start)
{
    int c = 0;
    for (int b = 0; b < m; b++) {
        double x = lo + (double)b * w - 1e-6 * w;
        while (c + 1 < n && e[c + 1] <= x) c++;
        start[b] = c;
    }
    return 0;
}

static inline int find_cell(const double *e, int n, const int32_t *start, int m, double lo, double inv_w, double x)
{
    int b = (int)((x - lo) * inv_w);
    if (b < 0) b = 0; else if (b >= m) b = m - 1;
    int c = start[b];
    while (c + 1 < n && e[c + 1] <= x) c++;
    return c;
}

int gurt_ppi_cellmap(const double *az, int32_t nr, const double *rg, int32_t ng, int32_t rev,
                     double x0, double y0, double px, int32_t w, int32_t h, int32_t *out)
{
    if (!az || !rg || !out || nr < 1 || ng < 1 || w < 1 || h < 1 || !(px > 0.0)) return GURT_EARG;
    const double a0 = az[0], a1 = az[nr], r0 = rg[0], r1 = rg[ng];
    if (!(a1 >= a0) || !(r1 > r0)) return GURT_EARG;

    int ma = 4 * nr; if (ma < 64) ma = 64; if (ma > 65536) ma = 65536;
    int mg = 4 * ng; if (mg < 64) mg = 64; if (mg > 65536) mg = 65536;
    int32_t *sa = (int32_t *)malloc(sizeof(int32_t) * (size_t)ma);
    int32_t *sg = (int32_t *)malloc(sizeof(int32_t) * (size_t)mg);
    if (!sa || !sg) { free(sa); free(sg); return GURT_ENOMEM; }
    const double wa = (a1 > a0) ? (a1 - a0) / ma : 1.0;
    const double wg = (r1 - r0) / mg;
    build_start(az, nr, ma, a0, wa, sa);
    build_start(rg, ng, mg, r0, wg, sg);
    const double inv_wa = 1.0 / wa, inv_wg = 1.0 / wg;
    const double r0sq = r0 * r0, r1sq = r1 * r1;

    for (int32_t j = 0; j < h; j++) {
        const double y = y0 - ((double)j + 0.5) * px;
        const double ysq = y * y;
        int32_t *row = out + (size_t)j * (size_t)w;
        for (int32_t i = 0; i < w; i++) {
            const double x = x0 + ((double)i + 0.5) * px;
            const double rsq = x * x + ysq;
            if (rsq < r0sq || rsq >= r1sq) { row[i] = -1; continue; }
            const double r = sqrt(rsq);
            if (r < r0 || r >= r1) { row[i] = -1; continue; }
            double a = atan2(x, y);                       /* clockwise from north, as the shader's atan(x, y) */
            if (a < 0.0) a += TWO_PI;
            a += TWO_PI * ceil((a0 - a) / TWO_PI);
            if (a + TWO_PI < a1) a += TWO_PI;
            if (a < a0 || a >= a1) { row[i] = -1; continue; }
            int ray = find_cell(az, nr, sa, ma, a0, inv_wa, a);
            const int gate = find_cell(rg, ng, sg, mg, r0, inv_wg, r);
            if (rev) ray = nr - 1 - ray;
            row[i] = (int32_t)((int64_t)ray * ng + gate);
        }
    }
    free(sa); free(sg);
    return GURT_OK;
}
