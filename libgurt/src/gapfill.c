/* SPDX-License-Identifier: GPL-2.0-only
 * libgurt - Copyright (C) the GURT authors.
 * Algorithms ported from DREADER (GPL-2.0). This program is free software;
 * you can redistribute it and/or modify it under the terms of the GNU General
 * Public License version 2 as published by the Free Software Foundation.
 * WITHOUT ANY WARRANTY; see the file LICENSE.
 */
#include "gurt.h"
#include "util.h"

GURT_API const char *gurt_version(void) { return GURT_VERSION; }

GURT_API int gurt_gapfill(float *data, int32_t nrays, int32_t ngates,
                          int32_t n_neighbors, int32_t use_median,
                          int32_t n_passes, const uint8_t *protect,
                          const uint8_t *region, int64_t *n_filled)
{
    if (!data || nrays < 1 || ngates < 1 || n_neighbors < 1 || n_passes < 1) return GURT_EARG;
    double *nb = (double *)malloc((size_t)n_neighbors * sizeof(double));
    if (!nb) return GURT_ENOMEM;
    int64_t filled = 0;
    for (int32_t pass = 0; pass < n_passes; pass++) {
        for (int32_t ray = 0; ray < nrays; ray++) {
            for (int32_t gate = 0; gate < ngates; gate++) {
                size_t k = IDX(ray, gate, ngates);
                if ((protect && protect[k]) || (region && !region[k])) continue;
                if (!IS_BAD(data[k])) continue;
                int count = 0;
                int32_t left = gate - 1, right = gate + 1;
                while ((left >= 0 || right < ngates) && count < n_neighbors) {
                    if (left >= 0) {
                        float lv = data[IDX(ray, left, ngates)];
                        if (!IS_BAD(lv)) nb[count++] = (double)lv;
                    }
                    if (count >= n_neighbors) break;
                    if (right < ngates) {
                        float rv = data[IDX(ray, right, ngates)];
                        if (!IS_BAD(rv)) nb[count++] = (double)rv;
                    }
                    left--; right++;
                }
                if (count == 0) continue;
                double v;
                if (use_median) v = median_inplace(nb, count);
                else { double s = 0.0; for (int i = 0; i < count; i++) s += nb[i]; v = s / count; }
                data[k] = (float)v;
                filled++;
            }
        }
    }
    if (n_filled) *n_filled = filled;
    free(nb);
    return GURT_OK;
}


/* gui/brushes.py's _ordered_local_fill_core: repeated raster passes; a target
 * gate still at bad_val takes the median/mean of its valid 3x3 neighbors once
 * it has >= 2 of them, and that fill is seen by the rest of the pass. */
GURT_API int gurt_ordered_fill(double *data, int32_t nrays, int32_t ngates, double bad_val,
                               const uint8_t *target, int32_t use_median, int32_t max_passes,
                               int64_t *n_filled)
{
    if (!data || !target || nrays < 0 || ngates < 0) return GURT_EARG;
    int64_t nf = 0;
    double vals[8];
    for (int p = 0; p < max_passes; p++) {
        int changed = 0;
        for (int ray = 0; ray < nrays; ray++)
            for (int gate = 0; gate < ngates; gate++) {
                size_t k = IDX(ray, gate, ngates);
                if (!target[k] || fabs(data[k] - bad_val) > 1.0e-5) continue;
                int r0 = ray > 0 ? ray - 1 : 0, r1 = ray + 2 < nrays ? ray + 2 : nrays;
                int g0 = gate > 0 ? gate - 1 : 0, g1 = gate + 2 < ngates ? gate + 2 : ngates;
                int n = 0;
                for (int rr = r0; rr < r1; rr++)
                    for (int gg = g0; gg < g1; gg++) {
                        if (rr == ray && gg == gate) continue;
                        double v = data[IDX(rr, gg, ngates)];
                        if (fabs(v - bad_val) > 1.0e-5) vals[n++] = v;
                    }
                if (n < 2) continue;
                double nv;
                if (use_median) nv = median_inplace(vals, n);
                else { double s = 0.0; for (int i = 0; i < n; i++) s += vals[i]; nv = s / n; }
                data[k] = nv;
                changed = 1;
                nf++;
            }
        if (!changed) break;
    }
    if (n_filled) *n_filled = nf;
    return GURT_OK;
}
