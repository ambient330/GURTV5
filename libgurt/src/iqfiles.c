/* SPDX-License-Identifier: GPL-2.0-only
 * libgurt - Copyright (C) the GURT authors.
 * This program is free software; you can redistribute it and/or modify it
 * under the terms of the GNU General Public License version 2 as published by
 * the Free Software Foundation. WITHOUT ANY WARRANTY; see the file LICENSE.
 */
/*
 * Time-series (I/Q) file readers, besides the IWRF and Vaisala ones in iq.c:
 *
 *   gurt_rk_header, gurt_rk_index, gurt_rk_decode
 *       RadarKit .rkc (compressed, float32) and .rkr (raw, int16), builds 1-8
 *   gurt_smg1_index, gurt_smg1_decode
 *       SMG1 container of the TDWR DSP (big-endian records)
 *   gurt_iq_range_to_pulse
 *       [gate][pulse] -> [pulse][gate] for frxxIQ files (netCDF)
 *
 * All of them take a whole file as a byte buffer (normally a memory map) and
 * check every offset against its size.
 */
#include "gurt.h"

#include <math.h>
#include <string.h>

static uint16_t le16(const uint8_t *p) { return (uint16_t)(p[0] | p[1] << 8); }
static uint32_t le32(const uint8_t *p)
{
    return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
}
static uint64_t le64(const uint8_t *p) { return (uint64_t)le32(p) | (uint64_t)le32(p + 4) << 32; }
static uint16_t be16(const uint8_t *p) { return (uint16_t)(p[0] << 8 | p[1]); }
static uint32_t be32(const uint8_t *p)
{
    return (uint32_t)p[0] << 24 | (uint32_t)p[1] << 16 | (uint32_t)p[2] << 8 | p[3];
}
static float f_of(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static double d_of(uint64_t u) { double d; memcpy(&d, &u, 8); return d; }
static float lef(const uint8_t *p) { return f_of(le32(p)); }
static double led(const uint8_t *p) { return d_of(le64(p)); }
static float bef(const uint8_t *p) { return f_of(be32(p)); }
static double bed(const uint8_t *p) { return d_of((uint64_t)be32(p) << 32 | be32(p + 4)); }

/* ═══════════════════════════════════════════════════════════════ RadarKit ══
 * [128 preface][u32 build] ... 4096-byte file header, waveform section (build
 * 6 on), then pulses: header + [2 pol][gates][I, Q]. Little-endian, packed. */

#define RK_FILEHDR 4096
#define RK_DESC    1072

/* prt[8] pw[8] gateCount gateSize (transition, build 6 on) ringFilter
 * waveformId[8] noise[2] systemZCal[2] systemDCal systemPCal */
static void rk_config_tail(const uint8_t *p, int has_transition, double *info)
{
    for (int k = 0; k < 8; k++) {
        info[GURT_RK_PRT + k] = lef(p + 4 * k);
        info[GURT_RK_PW + k] = lef(p + 32 + 4 * k);
    }
    info[GURT_RK_GATES] = le32(p + 64);
    info[GURT_RK_GATE_M] = lef(p + 68);
    p += 72 + (has_transition ? 4 : 0) + 4 + 32;
    info[GURT_RK_NOISE_H] = lef(p);
    info[GURT_RK_NOISE_V] = lef(p + 4);
    info[GURT_RK_ZCAL_H] = lef(p + 8);
    info[GURT_RK_ZCAL_V] = lef(p + 12);
    info[GURT_RK_DCAL] = lef(p + 16);
    info[GURT_RK_PCAL] = lef(p + 20);
}

int gurt_rk_header(const uint8_t *buf, int64_t n, double *info, char *name)
{
    if (!buf || !info || !name) return GURT_EARG;
    for (int i = 0; i < GURT_RK_NINFO; i++) info[i] = 0.0;
    memset(name, 0, 129);
    if (n < RK_FILEHDR) return GURT_EFORMAT;
    uint32_t build = le32(buf + 128);
    if (build < 1 || build > 8) { info[GURT_RK_BUILD] = build; return GURT_EFORMAT; }
    int dtype = build >= 5 ? buf[132] : 1;

    /* radar description */
    const uint8_t *d = buf + (build >= 6 ? 256 : 132);
    const uint8_t *q;                   /* latitude, longitude, heading, height, wavelength, name */
    if (build >= 2) {
        info[GURT_RK_RATIO] = le16(d + 8);
        info[GURT_RK_TICS] = le32(d + 120);
        q = d + 140;
    } else {
        info[GURT_RK_RATIO] = le32(d + 8);
        q = d + 36;
    }
    info[GURT_RK_LAT] = led(q);
    info[GURT_RK_LON] = led(q + 8);
    info[GURT_RK_HEADING] = lef(q + 16);
    info[GURT_RK_HEIGHT] = lef(q + 20);
    info[GURT_RK_WAVELENGTH] = lef(q + 24);
    memcpy(name, q + 28, 128);

    /* configuration */
    const uint8_t *c = (build >= 6 ? buf + 256 : buf + 132) + RK_DESC;
    if (build >= 6) {
        c += build >= 8 ? 24 : 8;
        info[GURT_RK_SWEEP_EL] = lef(c);
        info[GURT_RK_SWEEP_AZ] = lef(c + 4);
        info[GURT_RK_MARKER] = le32(c + 8);
        rk_config_tail(c + 12, 1, info);
    } else if (build >= 2) {
        info[GURT_RK_SWEEP_EL] = lef(c + 8);
        info[GURT_RK_SWEEP_AZ] = lef(c + 12);
        info[GURT_RK_MARKER] = le32(c + 16);
        rk_config_tail(c + 21 + 8 * 64, 0, info);          /* after the 8 filter anchors */
        if (build == 5) dtype = buf[132 + RK_DESC + 1441];
    } else {
        /* i, pw[8], prf[8], gateCount[8], waveformId[8], noise[2], ZCal[2][8], DCal[8], PCal[8], SNR, el, az */
        for (int k = 0; k < 8; k++) {
            uint32_t prf = le32(c + 40 + 4 * k);
            info[GURT_RK_PRT + k] = prf ? 1.0 / prf : 0.0;
            info[GURT_RK_PW + k] = le32(c + 8 + 4 * k) * 1e-9;
        }
        info[GURT_RK_GATES] = le32(c + 72);
        info[GURT_RK_NOISE_H] = lef(c + 136);
        info[GURT_RK_NOISE_V] = lef(c + 140);
        info[GURT_RK_ZCAL_H] = lef(c + 144);
        info[GURT_RK_ZCAL_V] = lef(c + 144 + 32);
        info[GURT_RK_DCAL] = lef(c + 208);
        info[GURT_RK_PCAL] = lef(c + 240);
        info[GURT_RK_SWEEP_EL] = lef(c + 276);
        info[GURT_RK_SWEEP_AZ] = lef(c + 280);
        info[GURT_RK_MARKER] = le32(c + 284);
    }

    /* waveform section: 512-byte header, then per waveform its filter anchors
     * and `depth` samples as complex float32 and complex int16 */
    int64_t off = RK_FILEHDR;
    if (build >= 6) {
        if (n < off + 512) return GURT_EFORMAT;
        const uint8_t *w = buf + off;
        int count = w[0];
        int64_t depth = le32(w + 1);
        if (count > 22) return GURT_EFORMAT;
        off += 512;
        for (int i = 0; i < count; i++) {
            off += (int64_t)w[153 + i] * 64 + depth * 12;
            if (off > n) return GURT_EFORMAT;
        }
    }
    if (dtype != 1 && dtype != 2) return GURT_EFORMAT;
    info[GURT_RK_BUILD] = build;
    info[GURT_RK_DTYPE] = dtype;
    info[GURT_RK_DATA_OFF] = (double)off;
    return GURT_OK;
}

int gurt_rk_index(const uint8_t *buf, int64_t n, int32_t build, int32_t dtype, int64_t start,
                  int64_t maxp, int64_t *payload, int32_t *gates, uint32_t *marker, int32_t *cfg,
                  uint64_t *tic, double *time, float *gate_m, float *el, float *az, int64_t *count)
{
    if (!buf || !payload || !gates || !marker || !cfg || !tic || !time || !gate_m || !el || !az ||
        !count || start < 0 || maxp < 0 || (dtype != 1 && dtype != 2))
        return GURT_EARG;
    const int64_t hs = build >= 7 ? 192 : 106;
    const int fo = build >= 7 ? 88 : 86;                   /* gate size, el, az */
    const int64_t bps = dtype == 1 ? 8 : 16;               /* bytes per gate, both channels */
    int64_t pos = start, k = 0;
    uint64_t prev = 0;
    while (k < maxp && pos + hs <= n) {
        const uint8_t *p = buf + pos;
        uint32_t cap = le32(p + 28), g = le32(p + (dtype == 1 ? 32 : 36));
        uint64_t seq = le64(p);
        /* a wrong header size shows at once: the pulse counter stops counting */
        if (g == 0 || g > (1u << 24) || (cap && g > cap) || (k && (seq <= prev || seq - prev > 100000000u))) {
            *count = k;
            return GURT_EFORMAT;
        }
        if (pos + hs + (int64_t)g * bps > n) break;        /* cut-off last pulse */
        payload[k] = pos + hs;
        gates[k] = (int32_t)g;
        tic[k] = le64(p + 16);
        marker[k] = le32(p + 40);
        time[k] = (double)le64(p + 48) + (double)le64(p + 56) * 1e-6;
        cfg[k] = le16(p + 80);
        gate_m[k] = lef(p + fo);
        el[k] = lef(p + fo + 4);
        az[k] = lef(p + fo + 8);
        prev = seq;
        k++;
        pos += hs + (int64_t)g * bps;
    }
    *count = k;
    return GURT_OK;
}

static void rk_channel(const uint8_t *p, int dtype, int32_t g, int32_t ngout, float *o)
{
    int32_t m = g < ngout ? g : ngout;
    if (dtype == 1)
        for (int32_t i = 0; i < 2 * m; i++) o[i] = (float)(int16_t)le16(p + 2 * (size_t)i);
    else
        for (int32_t i = 0; i < 2 * m; i++) o[i] = lef(p + 4 * (size_t)i);
    for (int32_t i = 2 * m; i < 2 * ngout; i++) o[i] = NAN;
}

int gurt_rk_decode(const uint8_t *buf, int64_t n, int32_t dtype, int64_t npulse,
                   const int64_t *payload, const int32_t *gates, int32_t ngout,
                   float *out_h, float *out_v)
{
    if (!buf || !payload || !gates || ngout <= 0 || npulse < 0 || (dtype != 1 && dtype != 2))
        return GURT_EARG;
    const int64_t bpg = dtype == 1 ? 4 : 8;
    for (int64_t i = 0; i < npulse; i++) {
        int64_t o = payload[i], g = gates[i];
        if (o < 0 || g < 0 || o + 2 * g * bpg > n) return GURT_EARG;
        size_t row = (size_t)i * 2 * (size_t)ngout;
        if (out_h) rk_channel(buf + o, dtype, (int32_t)g, ngout, out_h + row);
        if (out_v) rk_channel(buf + o + g * bpg, dtype, (int32_t)g, ngout, out_v + row);
    }
    return GURT_OK;
}

/* ═══════════════════════════════════════════════════════════════════ SMG1 ══
 * Records: "SMG1", u32 payload length, u16 type, u16 subtype, payload; all
 * big-endian. Type 2 = pulse (48-byte header, then 16-bit I, Q per gate),
 * 4 = radial, 0x15 = site constants, 0xC9 = tilt / volume numbers. */

#define SMG1_HDR  12
#define SMG1_PHDR 48

int gurt_smg1_index(const uint8_t *buf, int64_t n, int64_t maxp, int64_t maxr,
                    int64_t *payload, int32_t *pint, double *pdbl,
                    int64_t *rpulse, double *rdbl, double *info, int64_t *counts)
{
    if (!buf || !info || !counts || maxp < 0 || maxr < 0 ||
        (maxp && (!payload || !pint || !pdbl)) || (maxr && (!rpulse || !rdbl)))
        return GURT_EARG;
    for (int i = 0; i < GURT_SMG1_NINFO; i++) info[i] = NAN;
    int64_t pos = 0, np = 0, nr = 0, bad = 0, trunc = 0;
    int have_site = 0, have_tilt = 0, rc = GURT_OK;
    while (pos < n) {
        if (n - pos < SMG1_HDR) { trunc = 1; break; }
        const uint8_t *r = buf + pos;
        if (memcmp(r, "SMG1", 4) != 0) { rc = GURT_EFORMAT; break; }
        int64_t len = be32(r + 4);
        int type = be16(r + 8), sub = be16(r + 10);
        if (pos + SMG1_HDR + len > n) { trunc = 1; break; }
        const uint8_t *p = r + SMG1_HDR;
        if (type == 0x02 && len >= SMG1_PHDR) {
            int ga = be16(p + 44), gb = be16(p + 46);
            if (ga != gb || len - SMG1_PHDR != 4 * (int64_t)ga) {
                bad++;
            } else {
                if (np < maxp) {
                    int32_t *q = pint + GURT_SMG1_PINT * np;
                    double *d = pdbl + GURT_SMG1_PDBL * np;
                    double bi = bef(p + 32), bq = bef(p + 36);
                    payload[np] = pos + SMG1_HDR + SMG1_PHDR;
                    q[0] = ga;
                    q[1] = sub;
                    q[2] = be16(p + 28);                   /* azimuth word, channel A */
                    q[3] = be16(p + 30);                   /* azimuth word, channel B */
                    d[0] = bed(p + 20);                    /* time, 1 ms steps */
                    d[1] = be32(p + 8);                    /* 72 MHz counter at the pulse */
                    d[2] = be32(p + 12);                   /* ticks since the previous pulse */
                    d[3] = hypot(bi, bq);                  /* transmitter burst magnitude */
                }
                np++;
            }
        } else if (type == 0x04 && len >= 55) {
            if (nr < maxr) {
                double *d = rdbl + GURT_SMG1_RDBL * nr;
                rpulse[nr] = np;
                d[0] = bef(p);                             /* azimuth */
                d[1] = bef(p + 4);                         /* commanded elevation */
                d[2] = bef(p + 8);                         /* scan rate, deg/s */
                d[3] = be16(p + 21);                       /* gates */
                d[4] = bef(p + 47);                        /* PRT, us */
                d[5] = len >= 59 ? bef(p + 55) : NAN;      /* DSP noise power, mW */
            }
            nr++;
        } else if (type == 0x15 && len >= 96 && !have_site) {
            static const int at[GURT_SMG1_TILT] = { 20, 24, 44, 52, 56, 60, 64, 68, 72, 80, 84, 92 };
            for (int i = 0; i < GURT_SMG1_TILT; i++) info[i] = bef(p + at[i]);
            have_site = 1;
        } else if (type == 0xC9 && len >= 123 && !have_tilt) {
            info[GURT_SMG1_TILT] = be16(p);
            info[GURT_SMG1_VOLUME] = be16(p + 2);
            have_tilt = 1;
        }
        pos += SMG1_HDR + len;
    }
    counts[0] = np;
    counts[1] = nr;
    counts[2] = bad;
    counts[3] = trunc;
    return np ? GURT_OK : (rc != GURT_OK ? rc : GURT_OK);
}

/* 16-bit float [e:4][m:12], m two's complement: e = 0 -> m, else (m +- 2048) 2^(e-1) */
static float smg1_value(uint16_t w)
{
    int e = w >> 12, m = ((w & 0xFFF) ^ 0x800) - 0x800;
    if (!e) return (float)m;
    return (float)((m >= 0 ? m + 2048 : m - 2048) * (1 << (e - 1)));
}

int gurt_smg1_table(float *lut)
{
    if (!lut) return GURT_EARG;
    for (int i = 0; i < 65536; i++) lut[i] = smg1_value((uint16_t)i);
    return GURT_OK;
}

int gurt_smg1_codes(const uint8_t *buf, int64_t n, int64_t npulse, const int64_t *payload,
                    const int32_t *gates, int32_t ngout, uint16_t *out)
{
    if (!buf || !payload || !gates || !out || ngout <= 0 || npulse < 0) return GURT_EARG;
    for (int64_t i = 0; i < npulse; i++) {
        int64_t o = payload[i], g = gates[i];
        if (o < 0 || g < ngout || o + 4 * (int64_t)ngout > n) return GURT_EARG;
        const uint8_t *p = buf + o;
        uint16_t *q = out + (size_t)i * 2 * (size_t)ngout;
        for (int32_t k = 0; k < 2 * ngout; k++) q[k] = be16(p + 2 * (size_t)k);
    }
    return GURT_OK;
}

/* ═════════════════════════════════════════════════════════════════ frxxIQ ══
 * src: float32 [nsrc gates][npulse][I, Q], the file's order;
 * out: float32 [npulse][ngates][I, Q], gates gate0 .. gate0 + nsrc - 1 filled. */
int gurt_iq_range_to_pulse(const float *src, int32_t nsrc, int64_t npulse, int32_t gate0,
                           int32_t ngates, float *out)
{
    if (!src || !out || nsrc < 0 || npulse < 0 || gate0 < 0 || (int64_t)gate0 + nsrc > ngates)
        return GURT_EARG;
    enum { B = 64 };                                       /* cache blocks */
    for (int64_t a = 0; a < npulse; a += B) {
        int64_t b = a + B < npulse ? a + B : npulse;
        for (int32_t g = 0; g < nsrc; g++) {
            const float *s = src + 2 * ((size_t)g * (size_t)npulse + (size_t)a);
            for (int64_t t = a; t < b; t++, s += 2) {
                float *o = out + 2 * ((size_t)t * (size_t)ngates + (size_t)(gate0 + g));
                o[0] = s[0];
                o[1] = s[1];
            }
        }
    }
    return GURT_OK;
}
