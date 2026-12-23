/* SPDX-License-Identifier: GPL-2.0-only
 * libgurt - Copyright (C) the GURT authors.
 * This program is free software; you can redistribute it and/or modify it under the terms of the GNU General
 * Public License version 2 as published by the Free Software Foundation. WITHOUT ANY WARRANTY; see the file LICENSE.
 *
 * DORADE sweepfile reader; mirrors readers/dorade_reader.py + gurt_core._load_dorade. See include/gurt_dorade.h.
 */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "gurt_dorade.h"
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("O3")                      /* the field loops are written to be auto-vectorized */
#endif /* GURT_DD_OPT */

#define MAXP 64

typedef struct {
    int64_t pos;          /* start of the RDAT block */
    int64_t nwords;       /* gates of data after the offset and any trimming to number_cells */
    int64_t data_off;     /* byte offset of the data from pos */
    int32_t ray;
    int32_t comp;         /* 1: HRD run-length coded; nwords = gates after decoding, avail = coded words */
    int64_t avail;
    char    name[9];
} rd_t;

struct gurt_dd {
    const uint8_t *buf;
    int64_t n;
    int big;
    gurt_dd_info info;
    int np;
    int has_dist;         /* a CELV block, or a CSFD one, supplied the cell distances (Python's dist_cells) */
    gurt_dd_param par[MAXP];
    int32_t p_ncells[MAXP], p_off[MAXP], p_is216[MAXP];
    float p_r0[MAXP], p_sp[MAXP];
    int32_t nrays, cap_rays;
    float *az, *el;
    int32_t *status, *jd;
    double *tod;
    uint8_t *has_asib;
    double *asib;
    int64_t nrd, cap_rd;
    rd_t *rd;
};

static int32_t rd_i32(const gurt_dd *h, int64_t p)
{
    const uint8_t *b = h->buf + p;
    uint32_t v = h->big ? ((uint32_t)b[0] << 24 | (uint32_t)b[1] << 16 | (uint32_t)b[2] << 8 | b[3])
                        : ((uint32_t)b[3] << 24 | (uint32_t)b[2] << 16 | (uint32_t)b[1] << 8 | b[0]);
    return (int32_t)v;
}
static int16_t rd_i16(const gurt_dd *h, int64_t p)
{
    const uint8_t *b = h->buf + p;
    uint16_t v = h->big ? (uint16_t)(b[0] << 8 | b[1]) : (uint16_t)(b[1] << 8 | b[0]);
    return (int16_t)v;
}
static float rd_f32(const gurt_dd *h, int64_t p)
{
    uint32_t u = (uint32_t)rd_i32(h, p);
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static const char *KNOWN[] = {"COMM", "SSWB", "VOLD", "RADD", "CFAC", "CELV", "CSFD", "SWIB", "ASIB", "RYIB", "RDAT",
                              "QDAT", "XSTF", "NULL", "RKTB", "FRAD", "FRIB", "LIDR", "FLIB", "SITU", "ISIT", "INDF",
                              "MINI", "NDDS", "TIME", "WAVE", "PARM", NULL};
static int is_known(const uint8_t *id)
{
    for (int i = 0; KNOWN[i]; i++)
        if (memcmp(id, KNOWN[i], 4) == 0)
            return 1;
    return 0;
}
static int is_blk(const uint8_t *id, const char *s) { return memcmp(id, s, 4) == 0; }

/* Python: bytes.decode(errors="ignore").strip("\x00").strip() for an 8-byte name; ASCII only */
static int clean_name(const uint8_t *raw, char out[9])
{
    int a = 0, b = 8;
    for (int i = 0; i < 8; i++)
        if (raw[i] >= 0x80)
            return -1;
    while (a < b && raw[a] == 0) a++;
    while (b > a && raw[b - 1] == 0) b--;
    while (a < b && (raw[a] == ' ' || (raw[a] >= 9 && raw[a] <= 13) || (raw[a] >= 0x1c && raw[a] <= 0x1f))) a++;
    while (b > a && (raw[b - 1] == ' ' || (raw[b - 1] >= 9 && raw[b - 1] <= 13) || (raw[b - 1] >= 0x1c && raw[b - 1] <= 0x1f))) b--;
    for (int i = a; i < b; i++)                 /* an embedded NUL cannot live in a C string: leave it to Python */
        if (raw[i] == 0)
            return -1;
    memset(out, 0, 9);
    memcpy(out, raw + a, (size_t)(b - a));
    return 0;
}

static int detect_endian(const uint8_t *buf, int64_t n)
{
    if (n < 8)
        return -1;
    uint32_t le = (uint32_t)buf[7] << 24 | (uint32_t)buf[6] << 16 | (uint32_t)buf[5] << 8 | buf[4];
    uint32_t be = (uint32_t)buf[4] << 24 | (uint32_t)buf[5] << 16 | (uint32_t)buf[6] << 8 | buf[7];
    int le_ok = (int32_t)le > 0 && (int64_t)(int32_t)le < n;
    int be_ok = (int32_t)be > 0 && (int64_t)(int32_t)be < n;
    if (le_ok && !be_ok) return 0;
    if (be_ok && !le_ok) return 1;
    if (be_ok && le_ok) return is_known(buf) ? 1 : 0;
    return -1;
}

static int grow_rays(gurt_dd *h)
{
    if (h->nrays < h->cap_rays)
        return 0;
    int32_t nc = h->cap_rays ? h->cap_rays * 2 : 1024;
    float *az = realloc(h->az, sizeof(float) * (size_t)nc);          if (!az) return -1; h->az = az;
    float *el = realloc(h->el, sizeof(float) * (size_t)nc);          if (!el) return -1; h->el = el;
    int32_t *st = realloc(h->status, sizeof(int32_t) * (size_t)nc);  if (!st) return -1; h->status = st;
    int32_t *jd = realloc(h->jd, sizeof(int32_t) * (size_t)nc);      if (!jd) return -1; h->jd = jd;
    double *td = realloc(h->tod, sizeof(double) * (size_t)nc);       if (!td) return -1; h->tod = td;
    uint8_t *ha = realloc(h->has_asib, (size_t)nc);                  if (!ha) return -1; h->has_asib = ha;
    double *as = realloc(h->asib, sizeof(double) * 8 * (size_t)nc);  if (!as) return -1; h->asib = as;
    h->cap_rays = nc;
    return 0;
}

static int find_param(const gurt_dd *h, const char *name)
{
    for (int i = 0; i < h->np; i++)
        if (strcmp(h->par[i].name, name) == 0)
            return i;
    return -1;
}

GURT_API int gurt_dd_open(const uint8_t *buf, int64_t n, gurt_dd **out)
{
    if (!buf || !out || n < 8)
        return GURT_EARG;
    *out = NULL;
    gurt_dd *h = calloc(1, sizeof(*h));
    if (!h)
        return GURT_ENOMEM;
    h->buf = buf;
    h->n = n;
    int e = detect_endian(buf, n);
    if (e < 0) { free(h); return GURT_DD_EFORMAT; }
    h->big = e;
    int rc = GURT_DD_EFORMAT;
    int64_t pos = 0;
    int compression = 0, have_csfd = 0;
    int32_t prev_nbytes = 0;
    h->info.big_endian = e;
    while (pos < n) {
        if (pos + 8 > n)
            goto fail;
        const uint8_t *id = buf + pos;
        int32_t nbytes = rd_i32(h, pos + 4);
        if (!is_known(id)) {                     /* Python keeps the previous block's size for an unknown id (e.g. the
                                                    trailing SEDS block): skip exactly as far, read nothing */
            if (prev_nbytes < 8) goto fail;
            pos += prev_nbytes;
            continue;
        }
        if (nbytes < 8 || pos + nbytes > n) goto fail;
        if (is_blk(id, "PARM")) {
            if (nbytes != 104 && nbytes != 216) goto fail;
            char nm[9];
            if (clean_name(buf + pos + 8, nm) < 0) { rc = GURT_DD_EUNSUPPORTED; goto fail; }
            int k = find_param(h, nm);
            if (k < 0) {
                if (h->np >= MAXP) { rc = GURT_DD_EUNSUPPORTED; goto fail; }
                k = h->np++;
                memcpy(h->par[k].name, nm, 9);
            }
            h->par[k].scale = rd_f32(h, pos + 92);
            h->par[k].bias = rd_f32(h, pos + 96);
            h->par[k].bad_data = rd_i32(h, pos + 100);
            h->p_is216[k] = nbytes == 216;
            h->p_off[k] = nbytes == 216 ? rd_i32(h, pos + 120) : 0;
            h->p_ncells[k] = nbytes == 216 ? rd_i32(h, pos + 200) : 0;
            h->p_r0[k] = nbytes == 216 ? rd_f32(h, pos + 204) : 0.0f;
            h->p_sp[k] = nbytes == 216 ? rd_f32(h, pos + 208) : 0.0f;
        } else if (is_blk(id, "RYIB")) {
            if (nbytes < 44) goto fail;
            if (grow_rays(h) < 0) { rc = GURT_ENOMEM; goto fail; }
            int32_t i = h->nrays++;
            h->az[i] = rd_f32(h, pos + 24);
            h->el[i] = rd_f32(h, pos + 28);
            h->status[i] = rd_i32(h, pos + 40);
            h->jd[i] = rd_i32(h, pos + 12);
            h->tod[i] = (double)rd_i16(h, pos + 16) * 3600.0 + (double)rd_i16(h, pos + 18) * 60.0
                        + (double)rd_i16(h, pos + 20) + (double)rd_i16(h, pos + 22) / 1000.0;
            h->has_asib[i] = 0;
        } else if (is_blk(id, "ASIB")) {
            if (nbytes < 80) goto fail;
            if (h->nrays > 0) {
                int32_t i = h->nrays - 1;
                double *a = h->asib + 8 * (size_t)i;
                a[0] = rd_f32(h, pos + 24);  /* ew_velocity */
                a[1] = rd_f32(h, pos + 28);  /* ns_velocity */
                a[2] = rd_f32(h, pos + 32);  /* vert_velocity */
                a[3] = rd_f32(h, pos + 36);  /* heading */
                a[4] = rd_f32(h, pos + 52);  /* rotation_angle */
                a[5] = rd_f32(h, pos + 56);  /* tilt */
                a[6] = rd_f32(h, pos + 12);  /* latitude */
                a[7] = rd_f32(h, pos + 8);   /* longitude */
                h->has_asib[i] = 1;
            }
        } else if (is_blk(id, "RADD")) {
            if (nbytes < 144) goto fail;
            gurt_dd_info *I = &h->info;
            I->has_radd = 1;
            memcpy(I->radar_name, buf + pos + 8, 8);
            I->radar_name[8] = 0;
            I->scan_mode = rd_i16(h, pos + 50);
            compression = rd_i16(h, pos + 68);
            I->data_compress = compression;
            I->radar_lon = rd_f32(h, pos + 80);
            I->radar_lat = rd_f32(h, pos + 84);
            I->radar_alt_km = rd_f32(h, pos + 88);
            I->eff_unamb_vel = rd_f32(h, pos + 92);
            I->eff_unamb_range = rd_f32(h, pos + 96);
            I->num_freq_trans = rd_i16(h, pos + 100);
            I->num_ipps_trans = rd_i16(h, pos + 102);
            I->freq1 = rd_f32(h, pos + 104);
            I->prt1 = rd_f32(h, pos + 124);
            I->prt2 = rd_f32(h, pos + 128);
            I->prt3 = rd_f32(h, pos + 132);
            I->prt4 = rd_f32(h, pos + 136);
            I->prt5 = rd_f32(h, pos + 140);
        } else if (is_blk(id, "RDAT")) {
            if (h->nrays == 0 || nbytes < 16) goto fail;
            char nm[9];
            if (clean_name(buf + pos + 8, nm) < 0) { rc = GURT_DD_EUNSUPPORTED; goto fail; }
            int64_t off = 16;
            int k = find_param(h, nm);
            if (k >= 0 && h->p_is216[k] && h->p_off[k] >= 16)
                off = h->p_off[k];
            int64_t a = pos + off, b = pos + nbytes;          /* Python: buf[pos+off : pos+data_length] */
            if (b > n) b = n;
            int64_t nbyt = b > a ? b - a : 0;
            if (nbyt & 1) goto fail;
            int64_t nw = nbyt / 2;
            int64_t avail = nw;
            if (compression == 1) {                           /* gates per ray: the cell table, else number_cells */
                if (h->has_dist) nw = h->info.celv_count;
                else if (k >= 0 && h->p_is216[k]) nw = h->p_ncells[k];
                else goto fail;
            } else if (k >= 0) {
                int64_t nc = h->p_is216[k] ? h->p_ncells[k] : 0;
                if (0 < nc && nc < nw) nw = nc;
            }
            if (h->nrd == h->cap_rd) {
                int64_t nc = h->cap_rd ? h->cap_rd * 2 : 4096;
                rd_t *r = realloc(h->rd, sizeof(rd_t) * (size_t)nc);
                if (!r) { rc = GURT_ENOMEM; goto fail; }
                h->rd = r;
                h->cap_rd = nc;
            }
            rd_t *r = &h->rd[h->nrd++];
            r->pos = pos; r->nwords = nw; r->data_off = off; r->ray = h->nrays - 1;
            r->comp = compression == 1; r->avail = avail;
            memcpy(r->name, nm, 9);
        } else if (is_blk(id, "SSWB")) {
            if (nbytes < 196) goto fail;
            h->info.has_sswb = 1;
            h->info.start_time = rd_i32(h, pos + 12);
            h->info.stop_time = rd_i32(h, pos + 16);
        } else if (is_blk(id, "SWIB")) {
            if (nbytes < 40) goto fail;
            h->info.has_swib = 1;
            h->info.sweep_num = rd_i32(h, pos + 16);
            h->info.swib_num_rays = rd_i32(h, pos + 20);
            h->info.fixed_angle = rd_f32(h, pos + 32);
        } else if (is_blk(id, "CELV")) {
            if (nbytes < 12) goto fail;
            int32_t nc = rd_i32(h, pos + 8);
            int32_t avail = (nbytes - 12) / 4;
            if (nc > 1500) nc = 1500;
            if (nc > avail) nc = avail;
            h->info.has_celv = 1;
            h->has_dist = 1;
            h->info.celv_count = nc > 0 ? nc : 0;
            if (nc > 0) h->info.celv0 = rd_f32(h, pos + 12);
            if (nc > 1) h->info.celv1 = rd_f32(h, pos + 16);
        } else if (is_blk(id, "CSFD")) {
            have_csfd = 1;
            if (nbytes < 64) goto fail;
            int32_t ns = rd_i32(h, pos + 8);
            if (ns < 0) { rc = GURT_DD_EUNSUPPORTED; goto fail; }
            if (ns > 8) ns = 8;
            if (!h->has_dist) {                    /* Python: only when no cell table has been read yet */
                double r = (double)rd_f32(h, pos + 12);
                int64_t total = 0;
                float c0 = 0.0f, c1 = 0.0f;
                for (int s = 0; s < ns; s++) {
                    float sp = rd_f32(h, pos + 16 + 4 * s);
                    int nc = rd_i16(h, pos + 48 + 2 * s);
                    if (nc <= 0) continue;
                    for (int k2 = 0; k2 < nc && total + k2 < 2; k2++) {
                        float v = (float)r + (float)k2 * sp;
                        if (total + k2 == 0) c0 = v; else c1 = v;
                    }
                    total += nc;
                    r += (double)nc * (double)sp;
                }
                if (total > 0) {
                    h->has_dist = 1; h->info.has_celv = 1;
                    h->info.celv_count = (int32_t)total; h->info.celv0 = c0; h->info.celv1 = c1;
                }
            }
        }
        prev_nbytes = nbytes;
        pos += nbytes;
    }
    h->info.nrays = h->nrays;
    h->info.nparams = h->np;
    if (h->np == 0 || h->nrays == 0) goto fail;
    /* range geometry exactly as gurt_core._load_dorade chooses it */
    {
        int k0 = 0;
        if (h->p_is216[k0] && h->p_r0[k0] != 0.0f) {
            int64_t mx = 0;
            for (int64_t i = 0; i < h->nrd; i++)
                if (strcmp(h->rd[i].name, h->par[k0].name) == 0 && h->rd[i].nwords > mx)
                    mx = h->rd[i].nwords;
            if (mx == 0) goto fail;
            h->info.first_has_range = 1;
            h->info.p_r0 = h->p_r0[k0];
            h->info.p_spacing = h->p_sp[k0];
            h->info.ngates = (int32_t)mx;
        } else if (h->info.has_celv) {
            if (h->info.celv_count < 2) goto fail;
            h->info.ngates = h->info.celv_count;
        } else {
            rc = have_csfd ? GURT_DD_EUNSUPPORTED : GURT_DD_EFORMAT;
            goto fail;
        }
    }
    *out = h;
    return GURT_OK;
fail:
    gurt_dd_close(h);
    return rc;
}

GURT_API int gurt_dd_info_get(const gurt_dd *h, gurt_dd_info *info)
{
    if (!h || !info) return GURT_EARG;
    *info = h->info;
    return GURT_OK;
}

GURT_API int gurt_dd_param_get(const gurt_dd *h, int32_t k, gurt_dd_param *p)
{
    if (!h || !p || k < 0 || k >= h->np) return GURT_EARG;
    *p = h->par[k];
    return GURT_OK;
}

GURT_API int gurt_dd_rays(const gurt_dd *h, float *az, float *el, int32_t *status, int32_t *jd, double *tod,
                          uint8_t *has_asib, double *asib)
{
    if (!h) return GURT_EARG;
    size_t n = (size_t)h->nrays;
    memcpy(az, h->az, n * sizeof(float));
    memcpy(el, h->el, n * sizeof(float));
    memcpy(status, h->status, n * sizeof(int32_t));
    memcpy(jd, h->jd, n * sizeof(int32_t));
    memcpy(tod, h->tod, n * sizeof(double));
    memcpy(has_asib, h->has_asib, n);
    memcpy(asib, h->asib, n * 8 * sizeof(double));
    return GURT_OK;
}

/* HRD run-length decode of one ray (DoradeFile._rle_decode_row): returns int16[ngates], -32768 where nothing was coded */
static int16_t *rle_decode(const gurt_dd *h, const uint8_t *src, int64_t nwords, int64_t ngates)
{
    int16_t *out = malloc(sizeof(int16_t) * (size_t)(ngates > 0 ? ngates : 1));
    if (!out) return NULL;
    for (int64_t j = 0; j < ngates; j++) out[j] = -32768;
#define W(i) ((uint16_t)(h->big ? (src[2 * (i)] << 8 | src[2 * (i) + 1]) : (src[2 * (i) + 1] << 8 | src[2 * (i)])))
    int64_t i = 0, j = 0;
    int prev_bad = 0;
    while (i < nwords && j < ngates) {
        uint16_t val = W(i);
        if (val == 0 || val == 1) break;
        int64_t n = val & 0x7FFF;
        if (val & 0x8000) {
            prev_bad = 0;
            i++;
            int64_t avail = nwords - i;
            if (n > avail) n = avail;
            if (n > ngates - j) n = ngates - j;
            if (n <= 0) break;
            for (int64_t q = 0; q < n; q++) out[j + q] = (int16_t)W(i + q);
            i += n;
        } else {
            if (prev_bad) break;
            prev_bad = 1;
            if (n > ngates - j) n = ngates - j;
            for (int64_t q = 0; q < n; q++) out[j + q] = -32768;
            i++;
        }
        j += n;
    }
#undef W
    return out;
}

GURT_API int gurt_dd_field(const gurt_dd *h, int32_t k, float *out, uint8_t *mask)
{
    if (!h || !out || !mask || k < 0 || k >= h->np) return GURT_EARG;
    const gurt_dd_param *P = &h->par[k];
    const int64_t ng = h->info.ngates, nr = h->nrays;
    const float bias = P->bias, scale = P->scale, bad = (float)P->bad_data;
    uint8_t *seen = calloc((size_t)(nr > 0 ? nr : 1), 1);
    if (!seen) return GURT_ENOMEM;
    for (int64_t i = 0; i < h->nrd; i++) {          /* later blocks for the same ray overwrite earlier ones */
        const rd_t *r = &h->rd[i];
        if (strcmp(r->name, P->name) != 0)
            continue;
        float *o = out + (int64_t)r->ray * ng;
        uint8_t *m = mask + (int64_t)r->ray * ng;
        seen[r->ray] = 1;
        int64_t nw = r->nwords < ng ? r->nwords : ng;
        const uint8_t *src = h->buf + r->pos + r->data_off;
        int16_t *rle = NULL;
        if (r->comp) {
            rle = rle_decode(h, src, r->avail, r->nwords);
            if (!rle) { free(seen); return GURT_ENOMEM; }
        }
        /* gates 0..nw-1: raw -> (raw - bias) / scale; bad_data and non-finite results are NaN-masked.
         * Written branch-free so the compiler can vectorize it; the arithmetic is the same float32 IEEE
         * subtract and divide as the Python reader's, so the results are bit-identical. */
        if (rle) {
            for (int64_t j = 0; j < nw; j++) {
                float raw = (float)rle[j];
                float phys = (raw - bias) / scale;
                int isbad = raw == bad;
                o[j] = isbad ? NAN : phys;
                m[j] = (uint8_t)(isbad | !((phys - phys) == 0.0f));
            }
        } else if (h->big) {
            for (int64_t j = 0; j < nw; j++) {
                float raw = (float)(int16_t)(uint16_t)(src[2 * j] << 8 | src[2 * j + 1]);
                float phys = (raw - bias) / scale;
                int isbad = raw == bad;
                o[j] = isbad ? NAN : phys;
                m[j] = (uint8_t)(isbad | !((phys - phys) == 0.0f));
            }
        } else {
            for (int64_t j = 0; j < nw; j++) {
                float raw = (float)(int16_t)(uint16_t)(src[2 * j + 1] << 8 | src[2 * j]);
                float phys = (raw - bias) / scale;
                int isbad = raw == bad;
                o[j] = isbad ? NAN : phys;
                m[j] = (uint8_t)(isbad | !((phys - phys) == 0.0f));
            }
        }
        for (int64_t j = nw; j < ng; j++) {           /* a whole row is rewritten: gates past the data are missing */
            o[j] = NAN;
            m[j] = 1;
        }
        free(rle);
    }
    for (int64_t q = 0; q < nr; q++)                  /* rays that have no block for this field */
        if (!seen[q])
            for (int64_t j = 0; j < ng; j++) {
                out[q * ng + j] = NAN;
                mask[q * ng + j] = 1;
            }
    free(seen);
    return GURT_OK;
}

GURT_API void gurt_dd_close(gurt_dd *h)
{
    if (!h) return;
    free(h->az); free(h->el); free(h->status); free(h->jd); free(h->tod); free(h->has_asib); free(h->asib);
    free(h->rd);
    free(h);
}
