/* SPDX-License-Identifier: GPL-2.0-only
 * libgurt - Copyright (C) the GURT authors.
 * This program is free software; you can redistribute it and/or modify it under the terms of the GNU General
 * Public License version 2 as published by the Free Software Foundation. WITHOUT ANY WARRANTY; see the file LICENSE.
 */
/*
 * DORADE sweepfile reader. It decodes what GURT's Python reader (readers/dorade_reader.py) decodes, including HRD
 * run-length compressed data, CELV and CSFD range tables, and unknown trailing blocks (skipped the way the Python
 * reader skips them). It fails with GURT_DD_EUNSUPPORTED / GURT_DD_EFORMAT, so that the caller falls back to the
 * Python reader, for:
 *   - malformed or truncated blocks, odd-length data, PARM blocks that are not 104 or 216 bytes
 *   - parameter names that are not plain ASCII or hold an embedded NUL; more than 64 parameters
 *   - no usable range geometry
 *
 *   gurt_dd *h; gurt_dd_open(buf, n, &h);        // parses the whole file, keeps small tables
 *   gurt_dd_info(h, &info);                     // sizes and header values
 *   gurt_dd_rays(h, ...);                       // per-ray angles, times, navigation
 *   gurt_dd_field(h, k, out, mask);             // field k decoded to float32 [nrays][ngates] + invalid mask
 *   gurt_dd_close(h);
 * `buf` must stay valid until gurt_dd_close.
 */
#ifndef GURT_DORADE_H
#define GURT_DORADE_H
#include "gurt.h"

#ifdef __cplusplus
extern "C" {
#endif

enum {
    GURT_DD_EFORMAT      = -30,   /* malformed file */
    GURT_DD_EUNSUPPORTED = -31    /* valid, but something this reader leaves to the Python reader */
};

typedef struct gurt_dd gurt_dd;

typedef struct {
    int32_t nrays, nparams, ngates;      /* ngates: by the first parameter's data, else by CELV */
    int32_t big_endian;
    int32_t has_radd, has_swib, has_sswb, has_celv;
    int32_t scan_mode, data_compress, num_freq_trans, num_ipps_trans;
    int32_t sweep_num, swib_num_rays, start_time, stop_time;
    int32_t celv_count;                  /* usable CELV entries */
    int32_t first_has_range;             /* 1: r0/spacing below come from the first parameter, else from CELV */
    float   radar_lat, radar_lon, radar_alt_km, freq1, eff_unamb_vel, eff_unamb_range;
    float   prt1, prt2, prt3, prt4, prt5, fixed_angle;
    float   p_r0, p_spacing, celv0, celv1;
    char    radar_name[9];
} gurt_dd_info;

typedef struct {
    char    name[9];
    float   scale, bias;
    int32_t bad_data;
} gurt_dd_param;

GURT_API int  gurt_dd_open(const uint8_t *buf, int64_t n, gurt_dd **out);
GURT_API int  gurt_dd_info_get(const gurt_dd *h, gurt_dd_info *info);
GURT_API int  gurt_dd_param_get(const gurt_dd *h, int32_t k, gurt_dd_param *p);
/* per-ray arrays, each length nrays: az, el (float32), status, jd (int32), tod (float64 seconds in the day),
 * has_asib (uint8) and asib [nrays][8] = ew, ns, vert, heading, rotation, tilt, lat, lon (float64) */
GURT_API int  gurt_dd_rays(const gurt_dd *h, float *az, float *el, int32_t *status, int32_t *jd, double *tod,
                           uint8_t *has_asib, double *asib);
/* field k as float32 [nrays][ngates]; NaN and mask=1 where the gate is bad, missing, or past the ray's data */
GURT_API int  gurt_dd_field(const gurt_dd *h, int32_t k, float *out, uint8_t *mask);
GURT_API void gurt_dd_close(gurt_dd *h);

#ifdef __cplusplus
}
#endif
#endif
