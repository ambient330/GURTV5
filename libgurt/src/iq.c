/* SPDX-License-Identifier: GPL-2.0-only
 * libgurt - Copyright (C) the GURT authors.
 * This program is free software; you can redistribute it and/or modify it
 * under the terms of the GNU General Public License version 2 as published by
 * the Free Software Foundation. WITHOUT ANY WARRANTY; see the file LICENSE.
 */
/*
 * Time-series (I/Q) support for IQ_beta:
 *
 *   gurt_iwrf_index    walk the packets of an IWRF time-series buffer
 *   gurt_gather        copy fixed-size records from many offsets into one array
 *   gurt_iwrf_decode   decode the I/Q payloads of many pulse packets
 *   gurt_iq_moments    pulse-pair moments for a block of rays (uniform or
 *                      staggered PRT, single or simultaneous dual-pol)
 *
 * The moment formulas follow the DOW_IQ / lrose iwrf processing:
 *   power   lag0 = <|x|^2>, ns = lag0 - noise, valid where ns >= snr_min * noise
 *   SNR     10 log10(ns / noise)
 *   DBZ     SNR + dbz0 + 20 log10(r_km) + dbz_correction (+ gaseous attenuation)
 *   DBM     10 log10(lag0) - receiver gain
 *   VEL     uniform:   vel_sign * arg(R1) / pi * nyq,  R1 = <x[n+1] x*[n]>
 *           staggered: short/long pulse-pair velocities unfolded with the M:N table
 *   WIDTH   R0/R1 (uniform) or R0/R(Tl) (staggered)
 *   NCP     |R1| / lag0
 *   ZDR, RHOHV, PHIDP from <|H|^2>, <|V|^2> and c = <V H*>
 */
#include "gurt.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static uint32_t rd_u32(const uint8_t *p, int be)
{
    return be ? ((uint32_t)p[0] << 24 | (uint32_t)p[1] << 16 | (uint32_t)p[2] << 8 | p[3])
              : ((uint32_t)p[3] << 24 | (uint32_t)p[2] << 16 | (uint32_t)p[1] << 8 | p[0]);
}
static uint16_t rd_u16(const uint8_t *p, int be)
{
    return be ? (uint16_t)(p[0] << 8 | p[1]) : (uint16_t)(p[1] << 8 | p[0]);
}
static float rd_f32(const uint8_t *p, int be)
{
    uint32_t u = rd_u32(p, be);
    float f;
    memcpy(&f, &u, 4);
    return f;
}

/* ── packet index ─────────────────────────────────────────────────────────── */

#define IWRF_INFO 56

int gurt_iwrf_index(const uint8_t *buf, int64_t n, int32_t big_endian, int64_t start,
                    int64_t maxpk, int64_t *offsets, int32_t *ids, int32_t *lens,
                    int64_t *npk_out, int64_t *next_out)
{
    if (!buf || !offsets || !ids || !lens || !npk_out || !next_out || maxpk < 0 || start < 0)
        return GURT_EARG;
    int be = big_endian ? 1 : 0;
    int64_t pos = start, k = 0;
    while (k < maxpk && pos + IWRF_INFO <= n) {
        uint32_t id = rd_u32(buf + pos, be);
        int32_t len = (int32_t)rd_u32(buf + pos + 4, be);
        if ((id & 0xFFFFF000u) != 0x77770000u || len < IWRF_INFO || len > (1 << 28)) {
            /* resync on the sync packet body 0x2a2a2a2a 0x7e7e7e7e */
            int64_t q = pos + 1, found = -1;
            for (; q + 8 <= n; q++) {
                if (buf[q] == 0x2a && buf[q + 1] == 0x2a && buf[q + 2] == 0x2a && buf[q + 3] == 0x2a &&
                    buf[q + 4] == 0x7e && buf[q + 5] == 0x7e && buf[q + 6] == 0x7e && buf[q + 7] == 0x7e) {
                    found = q;
                    break;
                }
            }
            if (found < 0) { pos = n; break; }
            pos = found + 8;
            continue;
        }
        if (pos + len > n) break;                      /* incomplete packet: caller reads more */
        offsets[k] = pos;
        ids[k] = (int32_t)id;
        lens[k] = len;
        k++;
        pos += len;
    }
    *npk_out = k;
    *next_out = pos;
    return GURT_OK;
}

int gurt_gather(const uint8_t *buf, int64_t n, const int64_t *offsets, int64_t count,
                int32_t size, uint8_t *out)
{
    if (!buf || !offsets || !out || size <= 0 || count < 0) return GURT_EARG;
    for (int64_t i = 0; i < count; i++) {
        int64_t o = offsets[i];
        if (o < 0 || o + size > n) return GURT_EARG;
        memcpy(out + (size_t)i * (size_t)size, buf + o, (size_t)size);
    }
    return GURT_OK;
}

/* ── I/Q payload decode ───────────────────────────────────────────────────── */

static float fl16_lut[65536];
static int fl16_ready = 0;

static void fl16_init(void)
{
    /* RVP8 16-bit packed float (12-bit mantissa), port of vecFloatIQFromPackIQ */
    for (int c = 0; c < 65536; c++) {
        double v;
        if (c & 0xF000) {
            int64_t man = c & 0x7FF;
            int ex = (c >> 12) & 0xF;
            if (c & 0x800) man |= ~(int64_t)0xFFF;
            else man |= 0x800;
            v = (double)man * (double)(1 << ex) / 3.355443e7;
        } else {
            int32_t s = (int32_t)((uint32_t)c << 20);
            v = (double)s / 1.759218e13;
        }
        fl16_lut[c] = (float)v;
    }
    fl16_ready = 1;
}

int gurt_iwrf_decode(const uint8_t *buf, int64_t n, int32_t big_endian, int64_t npulse,
                     const int64_t *payload_off, const int32_t *encoding, const int32_t *nchan,
                     const int32_t *ngates, const int32_t *nburst, const float *scale,
                     const float *offset, int32_t ngout, float sat_mult,
                     float *out_h, float *out_v)
{
    if (!buf || !payload_off || !encoding || !nchan || !ngates || !nburst || !scale ||
        !offset || !out_h || ngout <= 0 || npulse < 0)
        return GURT_EARG;
    int be = big_endian ? 1 : 0;
    if (!fl16_ready) fl16_init();
    const float nanf_ = (float)NAN;
    const double PH = M_PI / 32767.0;       /* 180/32767 deg -> rad */
    int rc = GURT_OK;
    for (int64_t p = 0; p < npulse; p++) {
        float *dst[2] = { out_h + (size_t)p * ngout * 2, out_v ? out_v + (size_t)p * ngout * 2 : NULL };
        int nch = nchan[p], ng = ngates[p], nb = nburst[p], enc = encoding[p];
        int bytes = (enc == 1 || enc == 5) ? 4 : 2;
        int64_t o = payload_off[p];
        int64_t need = (int64_t)nch * (nb + ng) * 2 * bytes;
        int ok = (enc >= 1 && enc <= 5) && nch >= 1 && ng >= 0 && nb >= 0 && o >= 0 && o + need <= n;
        for (int c = 0; c < 2; c++) {
            float *d = dst[c];
            if (!d) continue;
            int gmax = (ok && c < nch) ? (ng < ngout ? ng : ngout) : 0;
            const uint8_t *src = buf + o + (int64_t)c * (nb + ng) * 2 * bytes + (int64_t)nb * 2 * bytes;
            double sc = scale[p], of = offset[p];
            for (int g = 0; g < gmax; g++) {
                const uint8_t *s = src + (size_t)g * 2 * bytes;
                double I, Q;
                switch (enc) {
                case 1: I = rd_f32(s, be); Q = rd_f32(s + 4, be); break;
                case 2: I = (int16_t)rd_u16(s, be) * sc + of; Q = (int16_t)rd_u16(s + 2, be) * sc + of; break;
                case 5: I = (int32_t)rd_u32(s, be) * sc + of; Q = (int32_t)rd_u32(s + 4, be) * sc + of; break;
                case 3: {
                    double m = pow(10.0, (int16_t)rd_u16(s, be) * sc / 20.0) * pow(10.0, of / 20.0);
                    double ph = (int16_t)rd_u16(s + 2, be) * PH;
                    I = m * cos(ph); Q = m * sin(ph);
                    break;
                }
                default:
                    I = (double)fl16_lut[rd_u16(s, be)] * sat_mult;
                    Q = (double)fl16_lut[rd_u16(s + 2, be)] * sat_mult;
                    break;
                }
                d[2 * g] = (float)I;
                d[2 * g + 1] = (float)Q;
            }
            for (int g = gmax; g < ngout; g++) { d[2 * g] = nanf_; d[2 * g + 1] = nanf_; }
        }
        if (!ok) rc = GURT_EFORMAT;
    }
    return rc;
}

/* ── moments ──────────────────────────────────────────────────────────────── */

static double atten_db(double el_deg, double r_km, double wl_cm)
{
    double corr = wl_cm >= 5.0 ? (1.2 - (wl_cm - 5.0) / 5.0 * 0.2) : (1.5 - (wl_cm - 3.3) / 1.7 * 0.3);
    int ie = (int)(el_deg / 0.1 + 0.5);
    if (ie < 0) ie = 0;
    if (ie > 199) ie = 199;
    double el = ie * 0.1;
    int ir = (int)(r_km + 0.5);
    if (ir < 0) ir = 0;
    if (ir > 499) ir = 499;
    return (0.4 + 3.45 * exp(-el / 1.8)) * (1.0 - exp(-ir / (27.8 + 154.0 * exp(-el / 2.2)))) * corr;
}

static void stag_table(int M, int N, int *LLout, int *tab)
{
    int LL = (M + N - 1) / 2;
    if (LL > 5) LL = 2;
    for (int i = 0; i < 2 * LL + 1; i++) tab[i] = 0;
    int cc = 0, pp = 0;
    for (int ll = 1; ll <= LL; ll++) {
        if (ll % 2 == 0) { cc -= N; pp++; }
        else cc += M;
        if (cc >= -LL && cc <= LL) { tab[cc + LL] = pp; tab[-cc + LL] = -pp; }
    }
    *LLout = LL;
}

static double clampd(double v, double lo, double hi) { return v < lo ? lo : (v > hi ? hi : v); }

/* accumulate a += x * conj(y) */
#define CACC(re, im, xr, xi, yr, yi) do { re += (double)(xr) * (yr) + (double)(xi) * (yi); \
                                        im += (double)(xi) * (yr) - (double)(xr) * (yi); } while (0)

int gurt_iq_moments(const float *h, const float *v, int64_t npulse, int32_t ngates,
                    int32_t nrays, const int32_t *ray_start, const int32_t *ray_len,
                    const float *ray_el, const double *range_km, const double *par,
                    int32_t npar, float *out)
{
    return gurt_iq_moments_into(h, v, npulse, ngates, nrays, ray_start, ray_len, ray_el,
                                range_km, par, npar, nrays, 0, out);
}

static int iq_moments_impl(const float *h, const float *v, const uint16_t *hc,
                           const uint16_t *vc, const float *lut, int64_t npulse, int32_t ngates,
                           int32_t nrays, const int32_t *ray_start, const int32_t *ray_len,
                           const float *ray_el, const double *range_km, const double *par,
                           int32_t npar, int32_t out_nrays, int32_t out_ray0, float *out);

int gurt_iq_moments_into(const float *h, const float *v, int64_t npulse, int32_t ngates,
                         int32_t nrays, const int32_t *ray_start, const int32_t *ray_len,
                         const float *ray_el, const double *range_km, const double *par,
                         int32_t npar, int32_t out_nrays, int32_t out_ray0, float *out)
{
    if (!h) return GURT_EARG;
    return iq_moments_impl(h, v, NULL, NULL, NULL, npulse, ngates, nrays, ray_start, ray_len,
                           ray_el, range_km, par, npar, out_nrays, out_ray0, out);
}

int gurt_iq_moments_codes(const uint16_t *hc, const uint16_t *vc, const float *lut,
                          int64_t npulse, int32_t ngates, int32_t nrays, const int32_t *ray_start,
                          const int32_t *ray_len, const float *ray_el, const double *range_km,
                          const double *par, int32_t npar, int32_t out_nrays, int32_t out_ray0,
                          float *out)
{
    if (!hc || !lut) return GURT_EARG;
    return iq_moments_impl(NULL, NULL, hc, vc, lut, npulse, ngates, nrays, ray_start, ray_len,
                           ray_el, range_km, par, npar, out_nrays, out_ray0, out);
}

static int iq_moments_impl(const float *h, const float *v, const uint16_t *hc,
                           const uint16_t *vc, const float *lut, int64_t npulse, int32_t ngates,
                           int32_t nrays, const int32_t *ray_start, const int32_t *ray_len,
                           const float *ray_el, const double *range_km, const double *par,
                           int32_t npar, int32_t out_nrays, int32_t out_ray0, float *out)
{
    if (!(h || hc) || !ray_start || !ray_len || !range_km || !par || !out || ngates <= 0 || nrays < 0 ||
        npar < GURT_IQ_NPAR || out_ray0 < 0 || (int64_t)out_ray0 + nrays > out_nrays)
        return GURT_EARG;
    const double wl = par[GURT_IQP_WAVELENGTH], prt = par[GURT_IQP_PRT], prt_l = par[GURT_IQP_PRT_LONG];
    const double nh = par[GURT_IQP_NOISE_H], nv = par[GURT_IQP_NOISE_V];
    const double dbz0h = par[GURT_IQP_DBZ0_H], dbz0v = par[GURT_IQP_DBZ0_V], dbzc = par[GURT_IQP_DBZ_CORR];
    const double zdrc = par[GURT_IQP_ZDR_CAL], phoff = par[GURT_IQP_PHIDP_OFF], vsign = par[GURT_IQP_VEL_SIGN];
    const double snrmin = par[GURT_IQP_SNR_MIN] > 0 ? par[GURT_IQP_SNR_MIN] : 0.0;
    const double atwl = par[GURT_IQP_ATTEN_WL], gh = par[GURT_IQP_GAIN_H], gv = par[GURT_IQP_GAIN_V];
    const int swap_odd = par[GURT_IQP_SWAP_ODD] != 0.0;
    const double phsign = par[GURT_IQP_PHIDP_SIGN] != 0.0 ? par[GURT_IQP_PHIDP_SIGN] : 1.0;
    const int stag = prt_l > prt && prt > 0;
    if (!(wl > 0) || !(prt > 0)) return GURT_EARG;

    /* optional field selection: out holds only the selected fields' planes, in
     * GURT_IQF order */
    uint32_t fmask = (1u << GURT_IQ_NF) - 1u;
    if (npar > GURT_IQP_FIELD_MASK && par[GURT_IQP_FIELD_MASK] > 0)
        fmask = (uint32_t)par[GURT_IQP_FIELD_MASK] & ((1u << GURT_IQ_NF) - 1u);
    int pidx[GURT_IQ_NF], nout = 0;
    for (int f = 0; f < GURT_IQ_NF; f++) pidx[f] = (fmask >> f) & 1u ? nout++ : -1;
    const int want_dp = (fmask & ((1u << GURT_IQF_ZDR) | (1u << GURT_IQF_RHOHV) | (1u << GURT_IQF_PHIDP) |
                                  (1u << GURT_IQF_DBZV) | (1u << GURT_IQF_SNRV) | (1u << GURT_IQF_DBMV))) != 0;
    const size_t plane = (size_t)out_nrays * ngates;
    for (int f = 0; f < nout; f++) {
        float *q = out + f * plane + (size_t)out_ray0 * ngates;
        for (size_t i = 0; i < (size_t)nrays * ngates; i++) q[i] = (float)NAN;
    }

    double uvm_vmax = (npar > GURT_IQP_UVM_VMAX && par[GURT_IQP_UVM_VMAX] > 0) ? par[GURT_IQP_UVM_VMAX] : 0.0;
    int M = 1, N = 1, LL = 0, tab[16];
    double nyqS = wl / prt / 4.0, nyqL = 0, nyq_nom = 0;
    if (stag) {
        double ratio = prt / prt_l, best = 1e9;
        static const int mn[3][2] = { {2, 3}, {3, 4}, {4, 5} };
        for (int i = 0; i < 3; i++) {
            double d = fabs((double)mn[i][0] / mn[i][1] - ratio);
            if (d < best) { best = d; M = mn[i][0]; N = mn[i][1]; }
        }
        stag_table(M, N, &LL, tab);
        nyqL = wl / prt_l / 4.0;
        nyq_nom = wl / (prt / M) / 4.0;

    }
    const double wfac = stag ? 1.0 / (M_PI * sqrt((double)M * M / 2.0)) : 0.0;

    /* per-gate accumulators: 16 doubles per gate */
    double *acc = (double *)malloc(sizeof(double) * 16 * (size_t)ngates);
    double *rcorr = (double *)malloc(sizeof(double) * (size_t)ngates);
    /* 16-bit codes: each ray's pulses are decoded through lut into scratch */
    float *scr = NULL;
    size_t scr_pulses = 0;
    if (hc) {
        for (int r = 0; r < nrays; r++)
            if (ray_len[r] > 0 && (size_t)ray_len[r] > scr_pulses) scr_pulses = (size_t)ray_len[r];
        scr = (float *)malloc(sizeof(float) * 2 * (size_t)ngates * (scr_pulses ? scr_pulses : 1) *
                              ((vc && want_dp) ? 2 : 1));
    }
    if (!acc || !rcorr || (hc && !scr)) { free(acc); free(rcorr); free(scr); return GURT_ENOMEM; }
    for (int g = 0; g < ngates; g++)
        rcorr[g] = range_km[g] < 0.001 ? 0.0 : 20.0 * log10(range_km[g] > 1e-9 ? range_km[g] : 1e-9);

    const size_t rs = (size_t)ngates * 2;       /* floats per pulse */
    for (int r = 0; r < nrays; r++) {
        int64_t p0 = ray_start[r];
        int n = ray_len[r];
        if (p0 < 0 || n <= 0 || p0 + n > npulse) continue;
        if (stag) n &= ~1;
        if (n < (stag ? 6 : 3)) continue;
        memset(acc, 0, sizeof(double) * 16 * (size_t)ngates);
        /* acc layout per gate g (a = acc + 16 g):
         *  uniform  : 0 lag0h, 1 R1re, 2 R1im
         *  staggered: 0 lag0s, 1 lag0l, 2,3 lag1s, 4,5 lag1l, 6,7 s2l, 8,9 l2s
         *  dual-pol : 10 lag0h(all), 11 lag0v(all), 12,13 c = <V H*>                */
        const float *H, *V;
        if (hc) {
            const size_t cnt = (size_t)ray_len[r] * rs;
            const uint16_t *ch = hc + (size_t)p0 * rs;
            for (size_t i = 0; i < cnt; i++) scr[i] = lut[ch[i]];
            H = scr;
            V = NULL;
            if (vc && want_dp) {
                float *sv = scr + scr_pulses * rs;
                const uint16_t *cv = vc + (size_t)p0 * rs;
                for (size_t i = 0; i < cnt; i++) sv[i] = lut[cv[i]];
                V = sv;
            }
        } else {
            H = h + (size_t)p0 * rs;
            V = (v && want_dp) ? v + (size_t)p0 * rs : NULL;
        }
        if (!stag) {
            for (int p = 0; p < n; p++) {
                const float *x = H + (size_t)p * rs;
                const float *xp = p ? x - rs : NULL;
                for (int g = 0; g < ngates; g++) {
                    double *a = acc + 16 * (size_t)g;
                    float xr = x[2 * g], xi = x[2 * g + 1];
                    a[0] += (double)xr * xr + (double)xi * xi;
                    if (xp) CACC(a[1], a[2], xr, xi, xp[2 * g], xp[2 * g + 1]);
                }
            }
        } else {
            int nhalf = n / 2, k = nhalf - 1;
            for (int j = 0; j < nhalf; j++) {
                const float *S = H + (size_t)(2 * j) * rs, *L = S + rs;
                const float *Sn = (j + 1 < nhalf) ? S + 2 * rs : NULL, *Ln = Sn ? Sn + rs : NULL;
                for (int g = 0; g < ngates; g++) {
                    double *a = acc + 16 * (size_t)g;
                    float sr = S[2 * g], si = S[2 * g + 1], lr = L[2 * g], li = L[2 * g + 1];
                    if (j < k) {
                        a[0] += (double)sr * sr + (double)si * si;
                        a[1] += (double)lr * lr + (double)li * li;
                        CACC(a[6], a[7], sr, si, lr, li);                         /* S L*   */
                        CACC(a[8], a[9], lr, li, Sn[2 * g], Sn[2 * g + 1]);        /* L Snext* */
                        CACC(a[2], a[3], Sn[2 * g], Sn[2 * g + 1], sr, si);       /* Snext S* */
                        CACC(a[4], a[5], Ln[2 * g], Ln[2 * g + 1], lr, li);       /* Lnext L* */
                    }
                }
            }
        }
        if (V) {
            int nn = ray_len[r];
            for (int p = 0; p < nn; p++) {
                const float *x = H + (size_t)p * rs, *y = V + (size_t)p * rs;
                if (swap_odd && (p & 1)) { const float *t = x; x = y; y = t; }
                for (int g = 0; g < ngates; g++) {
                    double *a = acc + 16 * (size_t)g;
                    float xr = x[2 * g], xi = x[2 * g + 1], yr = y[2 * g], yi = y[2 * g + 1];
                    a[10] += (double)xr * xr + (double)xi * xi;
                    a[11] += (double)yr * yr + (double)yi * yi;
                    CACC(a[12], a[13], yr, yi, xr, xi);
                }
            }
        }

        const double el = ray_el ? ray_el[r] : 0.0;
        float *o[GURT_IQ_NF];
        for (int f = 0; f < GURT_IQ_NF; f++)
            o[f] = pidx[f] >= 0 ? out + pidx[f] * plane + (size_t)(out_ray0 + r) * ngates : NULL;
        for (int g = 0; g < ngates; g++) {
            double *a = acc + 16 * (size_t)g;
            double lag0, lag0s = 0, lag0l = 0, m1;
            if (!stag) {
                lag0 = a[0] / n;
                m1 = hypot(a[1], a[2]) / (n - 1);
            } else {
                int k = n / 2 - 1;
                lag0s = a[0] / k; lag0l = a[1] / k;
                lag0 = lag0l < lag0s ? lag0l : lag0s;
                m1 = hypot(a[2], a[3]) / k;
            }
            if (!(lag0 > 0) || !isfinite(lag0)) continue;
            double ns = nh > 0 ? lag0 - nh : lag0;
            int ok = nh > 0 ? (ns >= snrmin * nh && ns > 0) : 1;
            if (o[GURT_IQF_DBM]) o[GURT_IQF_DBM][g] = (float)(10.0 * log10(lag0) - gh);
            double at = (atwl > 0 && (o[GURT_IQF_DBZ] || o[GURT_IQF_DBZV])) ? atten_db(el, range_km[g], atwl) : 0.0;
            if (ok && (o[GURT_IQF_SNR] || o[GURT_IQF_DBZ])) {
                double snr = nh > 0 ? 10.0 * log10(ns / nh) : 10.0 * log10(ns);
                if ((nh > 0) && o[GURT_IQF_SNR]) o[GURT_IQF_SNR][g] = (float)snr;
                if (o[GURT_IQF_DBZ]) o[GURT_IQF_DBZ][g] = (float)(snr + dbz0h + rcorr[g] + dbzc + at);
            }
            if (!stag) {
                if (o[GURT_IQF_NCP]) o[GURT_IQF_NCP][g] = (float)clampd(m1 / lag0, 0.0, 1.0);
                if (o[GURT_IQF_VEL]) o[GURT_IQF_VEL][g] = (float)(vsign * atan2(a[2], a[1]) / M_PI * nyqS);
                if (ok && o[GURT_IQF_WIDTH]) {
                    double w = 0.0;
                    if (ns > m1 && m1 > 0) w = sqrt(log(ns / m1) * 2.0) / M_PI;
                    if (o[GURT_IQF_WIDTH]) o[GURT_IQF_WIDTH][g] = (float)clampd(clampd(w, 0.0, 1.0) * nyqS, 0.01, nyqS);
                }
            } else {
                int k = n / 2 - 1;
                double ms = m1, ml2s = hypot(a[8], a[9]) / k;
                if (o[GURT_IQF_NCP]) o[GURT_IQF_NCP][g] = (float)clampd(ms / lag0s, 0.0, 1.0);
                double vs = 0, vl = 0;
                if (o[GURT_IQF_VEL]) {
                    vs = vsign * -atan2(a[7], a[6]) / M_PI * nyqS;    /* arg(S L*) = -arg(L S*) */
                    vl = vsign * -atan2(a[9], a[8]) / M_PI * nyqL;
                }
                double interval = ((vs - vl) / (nyqS - nyqL)) / 2.0;
                if (o[GURT_IQF_VEL] && uvm_vmax > 0) {
                    /* unfolded-velocity matching of the two per-PRI velocities, weighted by their coherence */
                    double ln = sqrt(lag0s * lag0l);
                    double vv[2] = { vs, vl }, va2[2] = { nyqS, nyqL };
                    double ww[2] = { ln > 0 ? hypot(a[6], a[7]) / k / ln : 1.0, ln > 0 ? hypot(a[8], a[9]) / k / ln : 1.0 };
                    double u, ua; int fl;
                    ww[1] = ww[0];     /* both come from the same pulse pairs' cross lags; keep them equal-trust unless lags differ */
                    if (ml2s > 0 && ln > 0) ww[1] = ml2s / ln;
                    if (gurt_uvm_core(vv, va2, ww, 2, uvm_vmax, 2, 0.0, 1, &u, &ua, &fl, NULL) == 0 && isfinite(u))
                        o[GURT_IQF_VEL][g] = (float)u;
                } else if (o[GURT_IQF_VEL] && isfinite(interval)) {
                    int ll = (int)floor(interval + 0.5);
                    if (ll < -LL) ll = -LL;
                    if (ll > LL) ll = LL;
                    if (o[GURT_IQF_VEL]) o[GURT_IQF_VEL][g] = (float)(vs + tab[ll + LL] * nyqS * 2.0);
                }
                if (ok && o[GURT_IQF_WIDTH]) {
                    double R0 = lag0s - (nh > 0 ? nh : 0.0), w = 0.0;
                    if (R0 > ml2s && ml2s > 0) w = sqrt(log(R0 / ml2s));
                    if (o[GURT_IQF_WIDTH]) o[GURT_IQF_WIDTH][g] = (float)clampd(w * wfac * nyq_nom, 0.01, nyqS);
                }
            }
            if (V) {
                int nn = ray_len[r];
                double ph0 = a[10] / nn, pv0 = a[11] / nn;
                double hns = ph0 - (nh > 0 ? nh : 0.0), vns = pv0 - (nv > 0 ? nv : 0.0);
                double cr = a[12] / nn, ci = a[13] / nn;
                if (hns > 0 && vns > 0) {
                    if (o[GURT_IQF_ZDR]) o[GURT_IQF_ZDR][g] = (float)(10.0 * log10(hns / vns) + zdrc);
                    if (o[GURT_IQF_RHOHV]) {
                        double rho = hypot(cr, ci) / sqrt(hns * vns);
                        o[GURT_IQF_RHOHV][g] = (float)(rho < 1.0 ? rho : 1.0);
                    }
                }
                if (o[GURT_IQF_PHIDP]) {
                    double ph = phsign * atan2(ci, cr) * 180.0 / M_PI + phoff;
                    while (ph > 180.0) ph -= 360.0;
                    while (ph < -180.0) ph += 360.0;
                    if (o[GURT_IQF_PHIDP]) o[GURT_IQF_PHIDP][g] = (float)ph;
                }
                if ((pv0 > 0) && o[GURT_IQF_DBMV]) o[GURT_IQF_DBMV][g] = (float)(10.0 * log10(pv0) - gv);
                int okv = nv > 0 ? (vns > snrmin * nv && vns > 0) : (pv0 > 0);
                if (okv && (o[GURT_IQF_SNRV] || o[GURT_IQF_DBZV])) {
                    double snrv = nv > 0 ? 10.0 * log10(vns / nv) : 10.0 * log10(pv0);
                    if ((nv > 0) && o[GURT_IQF_SNRV]) o[GURT_IQF_SNRV][g] = (float)snrv;
                    if (o[GURT_IQF_DBZV]) o[GURT_IQF_DBZV][g] = (float)(snrv + dbz0v + rcorr[g] + dbzc + at);
                }
            }
        }
    }
    free(acc);
    free(rcorr);
    free(scr);
    return GURT_OK;
}


/* ------------------------------------------------------------ ray formation
 * Split pulses [0, n) into dwells of N consecutive pulses; see gurt.h. */
int gurt_form_rays(int64_t n, const double *t, const double *prt, const uint8_t *trans,
                   const int32_t *sweep, int32_t N, int32_t stag, int32_t exclude_transition,
                   int32_t final, double gap_s, int32_t *starts, int32_t *lens,
                   int64_t *nrays, int64_t *next)
{
    if (!t || !sweep || !starts || !lens || !nrays || !next || n < 0 || N < 1 || (stag && !prt))
        return GURT_EARG;
    *nrays = 0;
    *next = 0;
    if (n == 0) return GURT_OK;
    /* nstop[i] = first pulse j > i a ray may not run into (a break, or an
     * excluded pulse), n if none */
    int64_t *nstop = (int64_t *)malloc(sizeof(int64_t) * (size_t)n);
    if (!nstop) return GURT_ENOMEM;
#define EXCL(i) (exclude_transition && trans && trans[i])
    int64_t nxt = n;
    for (int64_t i = n - 1; i >= 0; i--) {
        nstop[i] = nxt;
        int stop = EXCL(i);
        if (i > 0) {
            double dt = t[i] - t[i - 1];
            if (sweep[i] != sweep[i - 1] || dt > gap_s || dt < -gap_s || EXCL(i) != EXCL(i - 1))
                stop = 1;
        }
        if (stop) nxt = i;
    }
    const int32_t min_len = (stag ? 6 : 3) > N / 2 ? (stag ? 6 : 3) : N / 2;
    int64_t nr = 0, i = 0;
    while (i < n) {
        if (EXCL(i)) { i++; continue; }
        int64_t seg_end = nstop[i];
        if (stag) {
            int isS;
            if (i < n - 1) isS = prt[i + 1] < prt[i];
            else isS = n > 1 ? !(prt[n - 1] < prt[n - 2]) : 0;
            if (!isS) { i++; continue; }
        }
        if (seg_end - i >= N) {
            starts[nr] = (int32_t)i; lens[nr] = N; nr++;
            i += N;
            continue;
        }
        if (seg_end == n && !final) break;
        int64_t ln = seg_end - i;
        if (stag) ln &= ~(int64_t)1;
        if (ln >= min_len) { starts[nr] = (int32_t)i; lens[nr] = (int32_t)ln; nr++; }
        i = seg_end;
    }
#undef EXCL
    free(nstop);
    *nrays = nr;
    *next = i;
    return GURT_OK;
}


/* ------------------------------------------------- Vaisala RVP8 pulse index
 * Walk the text pulse headers of an RVP8 / RVP900 time-series archive. */
static int64_t find_bytes(const uint8_t *buf, int64_t n, int64_t from, const char *pat, int64_t plen)
{
    if (from < 0) from = 0;
    while (from + plen <= n) {
        const uint8_t *q = (const uint8_t *)memchr(buf + from, (unsigned char)pat[0], (size_t)(n - plen + 1 - from));
        if (!q) return -1;
        int64_t i = q - buf;
        if (memcmp(q, pat, (size_t)plen) == 0) return i;
        from = i + 1;
    }
    return -1;
}

int gurt_vaisala_index(const uint8_t *buf, int64_t n, int64_t start, int64_t maxp,
                       int64_t *body, int64_t *vals, int64_t *count)
{
    static const char *keys[7] = { "iNumVecs", "iVIQPerBin", "iAz", "iEl", "iPrevPRT", "iTimeUTC", "iMSecUTC" };
    if (!buf || !body || !vals || !count || n < 0 || maxp < 0) return GURT_EARG;
    size_t klen[7];
    for (int k = 0; k < 7; k++) klen[k] = strlen(keys[k]);
    int64_t pos = start, np = 0;
    while (np < maxp) {
        int64_t s = find_bytes(buf, n, pos, "PulseHdr start", 14);
        if (s < 0) break;
        int64_t e = find_bytes(buf, n, s, "PulseHdr end", 12);
        if (e < 0) break;
        int64_t v[7] = { 0, 1, 0, 0, 0, 0, 0 };
        /* "\nkey=value" lines inside [s, e] */
        for (int64_t i = s; i < e; i++) {
            if (buf[i] != '\n') continue;
            const uint8_t *l = buf + i + 1;
            int64_t room = e - (i + 1);
            for (int k = 0; k < 7; k++) {
                if ((int64_t)klen[k] + 1 > room || memcmp(l, keys[k], klen[k]) != 0 || l[klen[k]] != '=')
                    continue;
                const uint8_t *c = l + klen[k] + 1, *end = buf + e;
                int neg = 0;
                if (c < end && *c == '-') { neg = 1; c++; }
                if (c >= end || *c < '0' || *c > '9') break;
                int64_t x = 0;
                while (c < end && *c >= '0' && *c <= '9') { x = x * 10 + (*c - '0'); c++; }
                v[k] = neg ? -x : x;
                break;
            }
        }
        const uint8_t *nl = (const uint8_t *)memchr(buf + e, '\n', (size_t)(n - e));
        if (!nl) break;
        int64_t b = (nl - buf) + 1;
        int64_t nv = v[0], npol = v[1] < 1 ? 1 : v[1];
        int64_t nbytes = nv * 4;
        if (nv < 0 || b + nbytes * npol > n) break;
        body[np] = b;
        v[1] = npol;
        memcpy(vals + 7 * np, v, sizeof v);
        np++;
        pos = b + nbytes * npol;
    }
    *count = np;
    return GURT_OK;
}
