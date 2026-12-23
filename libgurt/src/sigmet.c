/* SPDX-License-Identifier: GPL-2.0-only
 * libgurt - Copyright (C) the GURT authors.
 * SIGMET/IRIS raw ray decompression (readers/sigmet_reader.py _decompress_sweep).
 */
#include "gurt.h"
#include "util.h"
#include <string.h>

#define SIG_WORDS 3072                          /* int16 words per 6144-byte record */

/* advance the read position; returns -1 when it runs past the last record */
static int incr_pos(int32_t *rec, int32_t *word, int32_t incr, int32_t nrec)
{
    *word += incr;
    if (*word >= SIG_WORDS) {
        (*rec)++;
        *word = 6;                              /* skip the 12-byte raw_prod_bhdr */
        if (*rec >= nrec) return -1;
    }
    return 0;
}

static void put(int16_t *row, int32_t len, int32_t pos, int16_t v)
{
    if (pos >= 0 && pos < len) row[pos] = v;
}

static int decode_ray(const int16_t *R, int32_t nrec, int32_t *rec, int32_t *word,
                      int16_t *row, int32_t len)
{
    if (incr_pos(rec, word, 1, nrec)) return -1;
    int32_t code = R[(size_t)*rec * SIG_WORDS + *word], pos = 0;
    if (code == 1) {
        if (len > 4) row[4] = -1;               /* missing ray: nbins = -1 */
        return 0;
    }
    while (code != 1) {
        if (incr_pos(rec, word, 1, nrec)) return -1;
        if (code < 0) {
            int32_t words = code + 32768;
            if (*word + words <= SIG_WORDS) {
                const int16_t *src = R + (size_t)*rec * SIG_WORDS + *word;
                for (int32_t i = 0; i < words; i++) put(row, len, pos + i, src[i]);
                if (incr_pos(rec, word, words, nrec)) return -1;
                pos += words;
            } else {
                int32_t remain = words - (SIG_WORDS - *word);
                int32_t first = words - remain;
                const int16_t *src = R + (size_t)*rec * SIG_WORDS + *word;
                for (int32_t i = 0; i < first; i++) put(row, len, pos + i, src[i]);
                (*rec)++;
                *word = 6;
                if (*rec >= nrec) return -1;
                src = R + (size_t)*rec * SIG_WORDS + *word;
                for (int32_t i = 0; i < remain && *word + i < SIG_WORDS; i++)
                    put(row, len, pos + first + i, src[i]);
                if (incr_pos(rec, word, remain, nrec)) return -1;
                pos += words;
            }
        } else {
            if (code + pos > len) return -1;
            memset(row + pos, 0, sizeof(int16_t) * (size_t)code);
            pos += code;
        }
        code = R[(size_t)*rec * SIG_WORDS + *word];
    }
    return 0;
}

GURT_API int gurt_sigmet_decompress(const int16_t *records, int32_t nrecords, int32_t rec_idx,
                                    int32_t word_idx, int32_t nrays, int32_t nbins, int16_t *raw,
                                    int32_t *rec_out, int32_t *word_out, int32_t *nrays_read)
{
    if (!records || !raw || nrecords < 0 || nrays < 0 || nbins < 0 || rec_idx < 0 ||
        word_idx < 0 || word_idx >= SIG_WORDS)
        return GURT_EARG;
    const int32_t len = nbins + 6;
    int32_t r = 0;
    if (rec_idx < nrecords)
        for (; r < nrays; r++)
            if (decode_ray(records, nrecords, &rec_idx, &word_idx, raw + (size_t)r * len, len))
                break;
    if (rec_out) *rec_out = rec_idx;
    if (word_out) *word_out = word_idx;
    if (nrays_read) *nrays_read = r;
    return GURT_OK;
}
