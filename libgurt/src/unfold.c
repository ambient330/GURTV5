/* SPDX-License-Identifier: GPL-2.0-only
 * libgurt - Copyright (C) the GURT authors.
 * Algorithms ported from DREADER (GPL-2.0). This program is free software;
 * you can redistribute it and/or modify it under the terms of the GNU General
 * Public License version 2 as published by the Free Software Foundation.
 * WITHOUT ANY WARRANTY; see the file LICENSE.
 */
#include "gurt.h"
#include "util.h"

/* DREADER dealias_parm (unfold mode). All arithmetic is float, as in the C original. */

static int median_f(float *v, int n, float *out)
{
    if (n <= 0) return 0;
    for (int i = 1; i < n; i++) {                       /* insertion sort: n is tiny */
        float x = v[i];
        int j = i - 1;
        while (j >= 0 && v[j] > x) { v[j + 1] = v[j]; j--; }
        v[j + 1] = x;
    }
    *out = (n % 2 == 0) ? (v[n / 2 - 1] + v[n / 2]) / 2.0f : v[(n - 1) / 2];
    return 1;
}

GURT_API int gurt_unfold(float *data, int32_t nrays, int32_t ngates,
                         const double *nyq, int32_t radius, double thresh,
                         const float *ref, int32_t ref_nrays, int32_t ref_ngates,
                         const int32_t *ray_map, const int32_t *gate_map,
                         const uint8_t *region, int64_t *n_unfolded)
{
    if (!data || !nyq || nrays < 1 || ngates < 1 || radius < 0) return GURT_EARG;
    if (ref && (ref_nrays < 1 || ref_ngates < 1 || !ray_map || !gate_map)) return GURT_EARG;
    float *good = (float *)malloc((size_t)(2 * radius + 4) * sizeof(float));
    if (!good) return GURT_ENOMEM;
    const float fthresh = (float)thresh;
    int64_t changed = 0;

    for (int32_t ray = 0; ray < nrays; ray++) {
        const float nq = (float)nyq[ray];
        if (!(nq > 0.0f) || !isfinite(nq)) continue;
        for (int32_t gate = 0; gate < ngates; gate++) {
            size_t k = IDX(ray, gate, ngates);
            if (IS_BAD(data[k]) || (region && !region[k])) continue;

            int abort = 0, numgood = 0;
            float locvalue = 0.0f, median = 0.0f;

            if (ref) {                                       /* reference sweep */
                int32_t rr = ray_map[ray], rg = gate_map[gate];
                if (rr < 0 || rg < 0) abort = 1;
                else {
                    const float *row = ref + (size_t)rr * (size_t)ref_ngates;
                    int32_t lg = rg, count = 0;
                    while (lg >= 0 && count <= radius) {
                        if (!IS_BAD(row[lg])) good[numgood++] = row[lg];
                        count++; lg--;
                    }
                    lg = rg + 1; count = 0;
                    while (lg < ref_ngates && count <= radius) {
                        if (!IS_BAD(row[lg])) good[numgood++] = row[lg];
                        count++; lg++;
                    }
                    if (numgood == 0) {                      /* nearest good gate beyond, then behind */
                        while (lg < ref_ngates && numgood == 0) {
                            if (!IS_BAD(row[lg])) good[numgood++] = row[lg];
                            lg++;
                        }
                    }
                    if (numgood == 0) {
                        lg = rg - radius;
                        while (lg >= 0 && numgood == 0) {
                            if (!IS_BAD(row[lg])) good[numgood++] = row[lg];
                            lg--;
                        }
                    }
                    if (median_f(good, numgood, &median)) locvalue = median; else abort = 1;
                }
            }

            if (!ref || abort) {                             /* same ray, previous gates */
                int32_t lg = gate - 1, count = 0;
                numgood = 0;
                while (lg >= 0 && count <= radius) {
                    float v = data[IDX(ray, lg, ngates)];
                    if (!IS_BAD(v)) good[numgood++] = v;
                    count++; lg--;
                }
                if (median_f(good, numgood, &median)) { locvalue = median; abort = 0; }
                else abort = 1;
            }

            const float orig = data[k];
            float newvalue = orig;
            float mindiff = fabsf(newvalue - locvalue);
            if (mindiff > fthresh * nq && !abort) {
                int unf = 0, prev = 0, steps = 0;
                while (!abort && steps++ < 100000) {
                    if (unf == prev || prev == 0) {
                        prev = unf;
                        if (newvalue < locvalue) { newvalue = newvalue + 2.0f * nq; unf = 1; }
                        else                     { newvalue = newvalue - 2.0f * nq; unf = -1; }
                        float newdiff = fabsf(newvalue - locvalue);
                        if (newdiff < mindiff) { data[k] = newvalue; mindiff = newdiff; }
                    } else abort = 1;
                }
            }
            if (data[k] != orig) changed++;
        }
    }
    free(good);
    if (n_unfolded) *n_unfolded = changed;
    return GURT_OK;
}


/* ------------------------------------------------------------ gurt_unfold_ex
 * edit/unfold.py's _unfold_core (float32 arithmetic throughout, as there). */
static float med32(const float *v, int n, float *tmp)
{
    for (int i = 0; i < n; i++) tmp[i] = v[i];
    for (int i = 1; i < n; i++) {
        float x = tmp[i];
        int j = i - 1;
        while (j >= 0 && tmp[j] > x) { tmp[j + 1] = tmp[j]; j--; }
        tmp[j + 1] = x;
    }
    if (n % 2 == 0) return (float)(((double)tmp[n / 2 - 1] + (double)tmp[n / 2]) / 2.0);
    return tmp[(n - 1) / 2];
}

int gurt_unfold_ex(float *data, int32_t nrays, int32_t ngates, const double *nyq,
                   int32_t radius, double thresh, const float *ref, int32_t ref_nrays,
                   int32_t ref_ngates, const int32_t *ray_map, const int32_t *gate_map,
                   const uint8_t *region, int32_t max_pos, int32_t max_neg, int32_t az_rays,
                   int32_t shear, const uint8_t *protect, int64_t *n_unfolded)
{
    if (!data || !nyq || nrays < 0 || ngates < 0 || radius < 0 || az_rays < 0 ||
        (ref && (!ray_map || !gate_map || ref_nrays <= 0 || ref_ngates <= 0)))
        return GURT_EARG;
    const int azn = 3 * (az_rays > 1 ? az_rays : 1) + 1;
    const int ng_cap = 2 * radius + 4;
    float *good = (float *)malloc(sizeof(float) * (size_t)ng_cap);
    float *azb = (float *)malloc(sizeof(float) * (size_t)azn);
    float *ub = (float *)malloc(sizeof(float) * (size_t)(ng_cap + azn));
    float *tmp = (float *)malloc(sizeof(float) * (size_t)(ng_cap + azn));
    if (!good || !azb || !ub || !tmp) { free(good); free(azb); free(ub); free(tmp); return GURT_ENOMEM; }
    const float f_thresh = (float)thresh, two = 2.0f;
    int64_t changed = 0;
    for (int ray = 0; ray < nrays; ray++) {
        const float nq = (float)nyq[ray];
        if (!(nq > 0.0f) || !isfinite(nq)) continue;
        for (int gate = 0; gate < ngates; gate++) {
            float *pd = data + IDX(ray, gate, ngates);
            const float orig = *pd;
            if (isnan(orig) || (region && !region[IDX(ray, gate, ngates)]) ||
                (protect && protect[IDX(ray, gate, ngates)]))
                continue;
            int abort = 0, numgood = 0;
            float locvalue = 0.0f;
            if (ref) {
                int rr = ray_map[ray], rg = gate_map[gate];
                if (rr < 0 || rg < 0 || rr >= ref_nrays || rg >= ref_ngates) {
                    abort = 1;
                } else {
                    const float *R = ref + IDX(rr, 0, ref_ngates);
                    int lg = rg, count = 0;
                    while (lg >= 0 && count <= radius) {
                        if (!isnan(R[lg])) good[numgood++] = R[lg];
                        count++; lg--;
                    }
                    lg = rg + 1; count = 0;
                    while (lg < ref_ngates && count <= radius) {
                        if (!isnan(R[lg])) good[numgood++] = R[lg];
                        count++; lg++;
                    }
                    if (numgood == 0)
                        while (lg < ref_ngates && numgood == 0) {
                            if (!isnan(R[lg])) good[numgood++] = R[lg];
                            lg++;
                        }
                    if (numgood == 0) {
                        lg = rg - radius;
                        while (lg >= 0 && numgood == 0) {
                            if (!isnan(R[lg])) good[numgood++] = R[lg];
                            lg--;
                        }
                    }
                    if (numgood > 0) locvalue = med32(good, numgood, tmp);
                    else abort = 1;
                }
            }
            if (!ref || abort) {
                int lg = gate - 1, count = 0;
                numgood = 0;
                while (lg >= 0 && count <= radius) {
                    float v = data[IDX(ray, lg, ngates)];
                    if (!isnan(v)) good[numgood++] = v;
                    count++; lg--;
                }
                int ray_ok = numgood > 0;
                float lv_ray = ray_ok ? med32(good, numgood, tmp) : 0.0f;
                locvalue = lv_ray;
                abort = !ray_ok;
                if (az_rays > 0) {
                    int nz = 0;
                    for (int k = 1; k <= az_rays; k++) {
                        int rr2 = ray - k;
                        if (rr2 < 0) break;
                        for (int g2 = gate - 1; g2 < gate + 2; g2++)
                            if (g2 >= 0 && g2 < ngates) {
                                float v2 = data[IDX(rr2, g2, ngates)];
                                if (!isnan(v2)) azb[nz++] = v2;
                            }
                    }
                    if (nz > 0) {
                        float lv_az = med32(azb, nz, tmp);
                        if (ray_ok) {
                            for (int q = 0; q < numgood; q++) ub[q] = good[q];
                            for (int q = 0; q < nz; q++) ub[numgood + q] = azb[q];
                            locvalue = med32(ub, numgood + nz, tmp);
                            if (shear && (fabsf(orig - lv_ray) <= f_thresh * nq ||
                                          fabsf(orig - lv_az) <= f_thresh * nq))
                                abort = 1;
                        } else {
                            locvalue = lv_az;
                            abort = 0;
                        }
                    }
                }
            }
            float newvalue = orig, mindiff = fabsf(newvalue - locvalue);
            if (!abort && mindiff > f_thresh * nq) {
                int unf = 0, prev = 0, nfold = 0;
                long steps = 0;
                while (!abort && steps < 100000) {
                    steps++;
                    if (unf == prev || prev == 0) {
                        prev = unf;
                        if (newvalue < locvalue) { newvalue = newvalue + two * nq; unf = 1; }
                        else { newvalue = newvalue - two * nq; unf = -1; }
                        nfold++;
                        int cap = unf == 1 ? max_pos : max_neg;
                        if (cap > 0 && nfold > cap) {
                            abort = 1;
                        } else {
                            float newdiff = fabsf(newvalue - locvalue);
                            if (newdiff < mindiff) { *pd = newvalue; mindiff = newdiff; }
                        }
                    } else {
                        abort = 1;
                    }
                }
            }
            if (*pd != orig) changed++;
        }
    }
    free(good); free(azb); free(ub); free(tmp);
    if (n_unfolded) *n_unfolded = changed;
    return GURT_OK;
}
