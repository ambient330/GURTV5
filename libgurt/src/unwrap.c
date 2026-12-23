/* SPDX-License-Identifier: GPL-2.0-only
 * libgurt - Copyright (C) the GURT authors.
 * This program is free software; you can redistribute it and/or modify it under
 * the terms of the GNU General Public License version 2 as published by the
 * Free Software Foundation. It is distributed WITHOUT ANY WARRANTY; see the
 * file LICENSE.
 *
 * Global (quality-guided) velocity dealiasing of one sweep.
 *
 * Gates are unwrapped in order of reliability, not scan order: the region grows from the most reliable gate,
 * always taking the most reliable gate that touches it, and each new gate is unfolded against the
 * quality-weighted mean of its unwrapped neighbors, so a fold error in noisy data cannot spread through good data.
 *
 * Reliability = quality (SNR, NCP, SQI; 1 if none) / (1 + 10 R), R = mean squared wrapped difference to the valid
 * 4-neighbors in units of nyq^2 (Ghiglia & Pritt 1998, Herraez et al. 2002; Wuest 2001 for the radar problem).
 * Each connected region is unwrapped on its own and, with anchor = 1, shifted by whole folds so its median is
 * within +-nyq. Gates with quality below qmin take no part; with fill > 0 they get the whole-fold shift nearest
 * the median of the unfolded gates around them, otherwise they keep their measured value.
 */
#include "gurt.h"
#include "util.h"
#include <string.h>

typedef struct { double p; int32_t i; } hn;

static int h_before(const hn *a, const hn *b)      /* a pops before b: higher reliability, then lower index */
{
    return a->p > b->p || (a->p == b->p && a->i < b->i);
}
static void h_push(hn *h, int64_t *n, hn x)
{
    int64_t k = (*n)++;
    while (k > 0) {
        int64_t up = (k - 1) / 2;
        if (!h_before(&x, &h[up])) break;
        h[k] = h[up]; k = up;
    }
    h[k] = x;
}
static hn h_pop(hn *h, int64_t *n)
{
    hn top = h[0], x = h[--(*n)];
    int64_t k = 0;
    for (;;) {
        int64_t c = 2 * k + 1;
        if (c >= *n) break;
        if (c + 1 < *n && h_before(&h[c + 1], &h[c])) c++;
        if (!h_before(&h[c], &x)) break;
        h[k] = h[c]; k = c;
    }
    if (*n > 0) h[k] = x;
    return top;
}

typedef struct { double p; int32_t i; } kv;
static int kv_cmp(const void *a, const void *b)
{
    const kv *x = (const kv *)a, *y = (const kv *)b;
    if (x->p != y->p) return x->p > y->p ? -1 : 1;
    return (x->i > y->i) - (x->i < y->i);
}

static int cmp_f(const void *a, const void *b)
{
    float x = *(const float *)a, y = *(const float *)b;
    return (x > y) - (x < y);
}

GURT_API int gurt_unwrap(const float *v, const float *q, const double *nyq, int32_t nr, int32_t ng,
                         int32_t wrap, int32_t anchor, double qmin, int32_t fill, float *out, int32_t *n_regions)
{
    if (!v || !nyq || !out || nr < 1 || ng < 1) return GURT_EARG;
    for (int32_t r = 0; r < nr; r++) if (!(nyq[r] > 0)) return GURT_EARG;
    const size_t N = (size_t)nr * ng;
    if (N > 0x7ffffff0u) return GURT_EARG;
    double *pq = (double *)malloc(N * sizeof(double));
    uint8_t *st = (uint8_t *)calloc(N, 1), *okm = (uint8_t *)calloc(N, 1);              /* 0 unseen, 1 queued, 2 done */
    int32_t *order = (int32_t *)malloc(N * sizeof(int32_t));
    hn *heap = (hn *)malloc(N * sizeof(hn));
    int32_t *reg = (int32_t *)malloc(N * sizeof(int32_t));
    if (!okm || !pq || !st || !order || !heap || !reg) { free(okm); free(pq); free(st); free(order); free(heap); free(reg); return GURT_ENOMEM; }
    for (size_t i = 0; i < N; i++) out[i] = (float)NAN;

    for (size_t i = 0; i < N; i++) {
        double qq = q ? (double)q[i] : 1.0;
        okm[i] = isfinite(v[i]) && (!q || (isfinite(qq) && qq >= qmin));
    }
    const int dr4[4] = { -1, 1, 0, 0 }, dg4[4] = { 0, 0, -1, 1 };
    int64_t nvalid = 0;
    for (int32_t r = 0; r < nr; r++)
        for (int32_t g = 0; g < ng; g++) {
            size_t i = IDX(r, g, ng);
            if (!okm[i]) { pq[i] = -1; continue; }
            double qq = q ? (double)q[i] : 1.0;
            if (!isfinite(qq)) qq = 0.0;
            if (qq < 1e-3) qq = 1e-3;
            if (qq > 1.0) qq = 1.0;
            double s = 0; int k = 0;
            for (int d = 0; d < 4; d++) {
                int32_t rr = r + dr4[d], gg = g + dg4[d];
                if (wrap) rr = (rr % nr + nr) % nr; else if (rr < 0 || rr >= nr) continue;
                if (gg < 0 || gg >= ng) continue;
                if (!okm[IDX(rr, gg, ng)]) continue;
                float w = v[IDX(rr, gg, ng)];
                double dv = (double)w - (double)v[i], t = 2.0 * nyq[r];
                dv = dv - t * floor(dv / t + 0.5);          /* wrapped difference, in (-nyq, nyq] */
                s += dv * dv / (nyq[r] * nyq[r]); k++;
            }
            pq[i] = qq / (1.0 + 10.0 * (k ? s / k : 1.0));
            order[nvalid++] = (int32_t)i;
        }
    /* seeds: most reliable first, ties by index */
    {
        kv *k = (kv *)malloc((size_t)(nvalid > 0 ? nvalid : 1) * sizeof(kv));
        if (!k) { free(okm); free(pq); free(st); free(order); free(heap); free(reg); return GURT_ENOMEM; }
        for (int64_t j = 0; j < nvalid; j++) { k[j].p = pq[order[j]]; k[j].i = order[j]; }
        qsort(k, (size_t)nvalid, sizeof(kv), kv_cmp);
        for (int64_t j = 0; j < nvalid; j++) order[j] = k[j].i;
        free(k);
    }
    int32_t nreg = 0;
    float *tmp = (float *)malloc((size_t)(nvalid > 0 ? nvalid : 1) * sizeof(float));
    int32_t *members = (int32_t *)malloc((size_t)(nvalid > 0 ? nvalid : 1) * sizeof(int32_t));
    if (!tmp || !members) { free(okm); free(tmp); free(members); free(pq); free(st); free(order); free(heap); free(reg); return GURT_ENOMEM; }
    for (int64_t s = 0; s < nvalid; s++) {
        int32_t seed = order[s];
        if (st[seed]) continue;
        int64_t hn_ = 0, nm = 0;
        out[seed] = v[seed]; st[seed] = 2; members[nm++] = seed; reg[seed] = nreg;
        int32_t cur = seed;
        for (;;) {
            int32_t r = cur / ng, g = cur % ng;
            for (int dr = -1; dr <= 1; dr++)
                for (int dg = -1; dg <= 1; dg++) {
                    if (!dr && !dg) continue;
                    int32_t rr = r + dr, gg = g + dg;
                    if (wrap) rr = (rr % nr + nr) % nr; else if (rr < 0 || rr >= nr) continue;
                    if (gg < 0 || gg >= ng) continue;
                    size_t j = IDX(rr, gg, ng);
                    if (st[j] || !okm[j]) continue;
                    st[j] = 1;
                    h_push(heap, &hn_, (hn){ pq[j], (int32_t)j });
                }
            if (hn_ == 0) break;
            hn t = h_pop(heap, &hn_);
            cur = t.i;
            int32_t cr = cur / ng, cg = cur % ng;
            double sw = 0, sp = 0;
            for (int dr = -1; dr <= 1; dr++)
                for (int dg = -1; dg <= 1; dg++) {
                    if (!dr && !dg) continue;
                    int32_t rr = cr + dr, gg = cg + dg;
                    if (wrap) rr = (rr % nr + nr) % nr; else if (rr < 0 || rr >= nr) continue;
                    if (gg < 0 || gg >= ng) continue;
                    size_t j = IDX(rr, gg, ng);
                    if (st[j] != 2) continue;
                    double w = pq[j];
                    sw += w; sp += w * (double)out[j];
                }
            double pred = sw > 0 ? sp / sw : (double)v[cur], t2 = 2.0 * nyq[cr];
            out[cur] = (float)((double)v[cur] + t2 * floor((pred - (double)v[cur]) / t2 + 0.5));
            st[cur] = 2; members[nm++] = cur; reg[cur] = nreg;
        }
        if (anchor && nm > 0) {
            for (int64_t m = 0; m < nm; m++) tmp[m] = out[members[m]];
            qsort(tmp, (size_t)nm, sizeof(float), cmp_f);
            double med = tmp[nm / 2];
            double nref = nyq[members[nm / 2] / ng];
            int k = (int)floor(med / (2.0 * nref) + 0.5);
            if (k)
                for (int64_t m = 0; m < nm; m++) out[members[m]] -= (float)(2.0 * nyq[members[m] / ng] * k);
        }
        nreg++;
    }
    if (fill > 0 && q) {
        /* Gates below qmin: give each the fold nearest the MEDIAN of the already unfolded gates around it (5 rays x 7 gates,
         * at least 5 of them). Their values change only by whole folds, they never steer the growth above, and passes
         * let a gate be settled from gates that were themselves settled in the previous pass. */
        const int RY = 2, RG = 3, MINN = 5;
        uint8_t *use = (uint8_t *)malloc(N), *nu = (uint8_t *)malloc(N);
        float *snap = (float *)malloc(N * sizeof(float));
        if (!use || !nu || !snap) { free(use); free(nu); free(snap); free(okm); free(tmp); free(members); free(pq); free(st); free(order); free(heap); free(reg); return GURT_ENOMEM; }
        for (size_t i = 0; i < N; i++) use[i] = okm[i];
        for (int pass = 0; pass < fill; pass++) {
            memcpy(snap, out, N * sizeof(float));
            memset(nu, 0, N);
            int changed = 0;
            for (int32_t r = 0; r < nr; r++)
                for (int32_t g = 0; g < ng; g++) {
                    size_t i = IDX(r, g, ng);
                    if (use[i] || !isfinite(v[i])) continue;
                    float w[(2 * RY + 1) * (2 * RG + 1)];
                    int n = 0;
                    for (int dr = -RY; dr <= RY; dr++) {
                        int32_t rr = r + dr;
                        if (wrap) rr = (rr % nr + nr) % nr; else if (rr < 0 || rr >= nr) continue;
                        for (int dg = -RG; dg <= RG; dg++) {
                            int32_t gg = g + dg;
                            if (gg < 0 || gg >= ng) continue;
                            size_t j = IDX(rr, gg, ng);
                            if (use[j]) w[n++] = snap[j];
                        }
                    }
                    if (n < MINN) continue;
                    qsort(w, (size_t)n, sizeof(float), cmp_f);
                    double med = (n & 1) ? (double)w[n / 2] : 0.5 * ((double)w[n / 2 - 1] + (double)w[n / 2]);
                    double t2 = 2.0 * nyq[r];
                    out[i] = (float)((double)v[i] + t2 * floor((med - (double)v[i]) / t2 + 0.5));
                    nu[i] = 1; changed = 1;
                }
            for (size_t i = 0; i < N; i++) if (nu[i]) use[i] = 1;
            if (!changed) break;
        }
        free(use); free(nu); free(snap);
    }
    for (size_t i = 0; i < N; i++) if (!okm[i] && isfinite(v[i]) && !isfinite(out[i])) out[i] = v[i];     /* below qmin: left as measured */
    if (n_regions) *n_regions = nreg;
    free(okm);
    free(tmp); free(members); free(pq); free(st); free(order); free(heap); free(reg);
    return GURT_OK;
}
