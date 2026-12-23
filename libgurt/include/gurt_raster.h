/* SPDX-License-Identifier: GPL-2.0-only
 * libgurt - Copyright (C) the GURT authors.
 * This program is free software; you can redistribute it and/or modify it under the terms of the GNU General
 * Public License version 2 as published by the Free Software Foundation. WITHOUT ANY WARRANTY; see the file LICENSE.
 */
/*
 * PPI pixel -> cell map for the CPU ("raster") renderer.
 *
 * For every pixel of a w x h view it stores the index (ray * ngates + gate) of the sweep cell that covers the pixel's
 * center, or -1 where no cell does. The caller colors the image by gathering from a per-cell palette index, so a new
 * field, color map or limit costs a gather and no new map; only a pan / zoom needs a new map.
 *
 *   az[0..nr]  cell edges of the rays in radians, non-decreasing (gui/polar_texture.polar_edges)
 *   rg[0..ng]  cell edges of the gates in km, increasing
 *   rev        non-zero when the edges were reversed (the ray index is then counted from the other end)
 *   x0, y0     scene position (km) of the view's left edge and top edge; x grows right, y grows up
 *   px         km per pixel (square pixels); pixel (i, j) has its center at (x0 + (i + .5) px, y0 - (j + .5) px)
 *   out        int32[h * w], row 0 = top of the view
 * Returns 0, or a negative GURT_ error code.
 */
#ifndef GURT_RASTER_H
#define GURT_RASTER_H
#include "gurt.h"

#ifdef __cplusplus
extern "C" {
#endif

GURT_API int gurt_ppi_cellmap(const double *az, int32_t nr, const double *rg, int32_t ng, int32_t rev,
                              double x0, double y0, double px, int32_t w, int32_t h, int32_t *out);

#ifdef __cplusplus
}
#endif
#endif
