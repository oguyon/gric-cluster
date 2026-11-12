/**
 * @file scalar_quant_filter.c
 * @brief Bulk cluster anchor matrix filtering and interleaved layout for SQ16.
 */

#include "scalar_quant.h"
#include "gric_simd.h"
#include <stdint.h>
#include <stddef.h>
#include <string.h>

#if !defined(__CUDACC__) && \
    (defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86))
#include <immintrin.h>
#endif

#if GRIC_HAVE_AVX2_TARGET
/**
 * sq16_load_pair32() - Safely pack two adjacent int16 coordinates into int32.
 */
static inline int32_t sq16_load_pair32(
    const int16_t *cur_sq16,
    int            j,
    long           dim)
{
    long idx = 2L * (long)j;
    if (idx + 1 < dim)
    {
        int32_t pair32;
        memcpy(&pair32, &cur_sq16[idx], sizeof(int32_t));
        return pair32;
    }
    return (int32_t)(uint16_t)cur_sq16[idx];
}

/**
 * sq16_adds_epu32_sse() - Unsigned 32-bit saturating add for 4 SSE lanes.
 */
GRIC_TARGET_AVX2
static inline __m128i sq16_adds_epu32_sse(
    __m128i a,
    __m128i b)
{
    __m128i inv_a = _mm_xor_si128(a, _mm_set1_epi32(-1));
    return _mm_add_epi32(a, _mm_min_epu32(b, inv_a));
}

/**
 * sq16_adds_epu32_avx2() - Unsigned 32-bit saturating add for 8 AVX2 lanes.
 */
GRIC_TARGET_AVX2
static inline __m256i sq16_adds_epu32_avx2(
    __m256i a,
    __m256i b)
{
    __m256i inv_a = _mm256_xor_si256(a, _mm256_set1_epi32(-1));
    return _mm256_add_epi32(a, _mm256_min_epu32(b, inv_a));
}

/**
 * sq16_reduce_add_epu32_avx2() - Exact 64-bit horizontal sum of 8 unsigned 32-bit lanes.
 */
GRIC_TARGET_AVX2
static inline uint64_t sq16_reduce_add_epu32_avx2(
    __m256i v)
{
    __m256i zero = _mm256_setzero_si256();
    __m256i s64 = _mm256_add_epi64(_mm256_unpacklo_epi32(v, zero),
                                   _mm256_unpackhi_epi32(v, zero));
    __m128i s128 = _mm_add_epi64(_mm256_castsi256_si128(s64),
                                 _mm256_extracti128_si256(s64, 1));
    s128 = _mm_add_epi64(s128, _mm_unpackhi_epi64(s128, s128));
    return (uint64_t)_mm_cvtsi128_si64(s128);
}

/**
 * sq16_hsum4_epu32_avx2() - Saturating horizontal sum of 4x8 uint32 vectors into 4 lanes.
 */
GRIC_TARGET_AVX2
static inline __m128i sq16_hsum4_epu32_avx2(
    __m256i acc0,
    __m256i acc1,
    __m256i acc2,
    __m256i acc3)
{
    __m256i s01 = sq16_adds_epu32_avx2(_mm256_unpacklo_epi32(acc0, acc1),
                                       _mm256_unpackhi_epi32(acc0, acc1));
    __m256i s23 = sq16_adds_epu32_avx2(_mm256_unpacklo_epi32(acc2, acc3),
                                       _mm256_unpackhi_epi32(acc2, acc3));
    __m256i p = sq16_adds_epu32_avx2(_mm256_unpacklo_epi64(s01, s23),
                                     _mm256_unpackhi_epi64(s01, s23));
    return sq16_adds_epu32_sse(_mm256_castsi256_si128(p), _mm256_extracti128_si256(p, 1));
}
#endif // GRIC_HAVE_AVX2_TARGET

/**
 * sq16_set_anchor_interleaved() - Set coordinates into Block-8 interleaved format across all dim.
 * @matrix_interleaved: Interleaved buffer [num_blocks x num_pairs x 8].
 * @cl_idx:             Cluster index.
 * @anchor_coords:      Pointer to cluster's int16_t coordinates [dim].
 * @dim:                Dimension count.
 */
void sq16_set_anchor_interleaved(
    int32_t       *restrict matrix_interleaved,
    int                     cl_idx,
    const int16_t *restrict anchor_coords,
    long                    dim)
{
    if (matrix_interleaved == NULL || anchor_coords == NULL || dim <= 0)
    {
        return;
    }

    int b = cl_idx / 8;
    int k = cl_idx % 8;
    size_t num_pairs = ((size_t)dim + 1) / 2;
    size_t base = (size_t)b * (num_pairs * 8) + (size_t)k;

    for (size_t j = 0; j < num_pairs; j++)
    {
        uint32_t v0 = (uint32_t)(uint16_t)anchor_coords[2 * j];
        uint32_t v1 = 0;
        if (2 * j + 1 < (size_t)dim)
        {
            v1 = (uint32_t)(uint16_t)anchor_coords[2 * j + 1];
        }
        matrix_interleaved[base + j * 8] = (int32_t)((v1 << 16) | v0);
    }
}

/**
 * sq16_rebuild_anchor_interleaved() - Rebuild Block-8 interleaved buffer.
 * @matrix_interleaved: Interleaved buffer [num_blocks x num_pairs x 8].
 * @anchor_matrix:      Row-major anchor matrix [num_clusters x dim].
 * @num_clusters:       Number of clusters.
 * @dim:                Dimension of each cluster anchor.
 */
void sq16_rebuild_anchor_interleaved(
    int32_t       *restrict matrix_interleaved,
    const int16_t *restrict anchor_matrix,
    int                     num_clusters,
    long                    dim)
{
    if (matrix_interleaved == NULL || anchor_matrix == NULL || num_clusters <= 0 || dim <= 0)
    {
        return;
    }

    size_t num_blocks = ((size_t)num_clusters + 7) / 8;
    size_t num_pairs = ((size_t)dim + 1) / 2;
    size_t total_elements = num_blocks * num_pairs * 8;
    memset(matrix_interleaved, 0, total_elements * sizeof(int32_t));

    for (int c = 0; c < num_clusters; c++)
    {
        sq16_set_anchor_interleaved(
            matrix_interleaved,
            c,
            anchor_matrix + (size_t)c * (size_t)dim,
            dim
        );
    }
}

static void sq16_filter_anchor_matrix_scalar(
    const int16_t *restrict cur_sq16,
    const int16_t *restrict anchor_matrix,
    const int32_t *restrict anchor_interleaved,
    int                     num_clusters,
    long                    dim,
    uint64_t                sq16_ssd_thresh,
    int           *restrict clmembflag,
    int           *restrict active_clusters,
    int           *restrict out_num_active,
    int           *restrict out_pruned_count);

#if GRIC_HAVE_AVX2_TARGET
static void sq16_filter_anchor_matrix_avx2(
    const int16_t *restrict cur_sq16,
    const int16_t *restrict anchor_matrix,
    const int32_t *restrict anchor_interleaved,
    int                     num_clusters,
    long                    dim,
    uint64_t                sq16_ssd_thresh,
    int           *restrict clmembflag,
    int           *restrict active_clusters,
    int           *restrict out_num_active,
    int           *restrict out_pruned_count);

static void sq16_filter_anchor_matrix_avx_vnni(
    const int16_t *restrict cur_sq16,
    const int16_t *restrict anchor_matrix,
    const int32_t *restrict anchor_interleaved,
    int                     num_clusters,
    long                    dim,
    uint64_t                sq16_ssd_thresh,
    int           *restrict clmembflag,
    int           *restrict active_clusters,
    int           *restrict out_num_active,
    int           *restrict out_pruned_count);

/**
 * sq16_compact_active_clusters_avx2() - Vectorized gather of surviving cluster indices.
 * @clmembflag:       Candidate flags array (0 = pruned, 1 = active).
 * @active_clusters:  Output array of surviving cluster indices.
 * @num_clusters:     Total clusters count.
 * @out_num_active:   Count of surviving clusters.
 * @out_pruned_count: Count of pruned clusters.
 */
GRIC_TARGET_AVX2
static inline void sq16_compact_active_clusters_avx2(
    int *restrict clmembflag,
    int *restrict active_clusters,
    int           num_clusters,
    int *restrict out_num_active,
    int *restrict out_pruned_count)
{
    int num_active = 0;
    int i = 0;
    for (; i + 8 <= num_clusters; i += 8)
    {
        __m256i vf = _mm256_loadu_si256((const __m256i *)(clmembflag + i));
        if (_mm256_testz_si256(vf, vf))
        {
            continue;
        }
        int mask = _mm256_movemask_ps(_mm256_castsi256_ps(
            _mm256_cmpgt_epi32(vf, _mm256_setzero_si256())));
        for (int k = 0; k < 8; k++)
        {
            if (mask & (1 << k))
            {
                active_clusters[num_active++] = i + k;
            }
        }
    }
    for (; i < num_clusters; i++)
    {
        if (clmembflag[i])
        {
            active_clusters[num_active++] = i;
        }
    }
    *out_num_active = num_active;
    if (out_pruned_count)
    {
        *out_pruned_count = num_clusters - num_active;
    }
}
#endif

#if GRIC_HAVE_AVX512_TARGET
/**
 * sq16_adds_epu32_avx512() - Unsigned 32-bit saturating add for 16 AVX-512 lanes.
 */
GRIC_TARGET_AVX512
static inline __m512i sq16_adds_epu32_avx512(
    __m512i a,
    __m512i b)
{
    __m512i inv_a = _mm512_xor_si512(a, _mm512_set1_epi32(-1));
    return _mm512_add_epi32(a, _mm512_min_epu32(b, inv_a));
}

/**
 * sq16_reduce_add_epu32_avx512() - Exact 64-bit horizontal sum of 16 unsigned 32-bit lanes.
 */
GRIC_TARGET_AVX512
static inline uint64_t sq16_reduce_add_epu32_avx512(
    __m512i v)
{
    __m512i zero = _mm512_setzero_si512();
    __m512i s64 = _mm512_add_epi64(_mm512_unpacklo_epi32(v, zero),
                                   _mm512_unpackhi_epi32(v, zero));
    return (uint64_t)_mm512_reduce_add_epi64(s64);
}
/**
 * sq16_compact_active_clusters_avx512() - Hardware compress-store gather of active clusters.
 * @clmembflag:       Candidate flags array (0 = pruned, 1 = active).
 * @active_clusters:  Output array of surviving cluster indices.
 * @num_clusters:     Total clusters count.
 * @out_num_active:   Count of surviving clusters.
 * @out_pruned_count: Count of pruned clusters.
 */
GRIC_TARGET_AVX512
static inline void sq16_compact_active_clusters_avx512(
    const int *restrict clmembflag,
    int       *restrict active_clusters,
    int                 num_clusters,
    int       *restrict out_num_active,
    int       *restrict out_pruned_count)
{
    int num_active = 0;
    int i = 0;
    __m512i vzero = _mm512_setzero_si512();
    __m512i vramp = _mm512_setr_epi32(
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);

    for (; i + 16 <= num_clusters; i += 16)
    {
        __m512i vf = _mm512_loadu_si512((const void *)(clmembflag + i));
        __mmask16 mask = _mm512_cmpgt_epi32_mask(vf, vzero);
        if (mask == 0)
        {
            continue;
        }
        __m512i vindices = _mm512_add_epi32(_mm512_set1_epi32(i), vramp);
        _mm512_mask_compressstoreu_epi32(
            (void *)(active_clusters + num_active), mask, vindices);
        num_active += (int)_mm_popcnt_u32((uint32_t)mask);
    }
    for (; i < num_clusters; i++)
    {
        if (clmembflag[i])
        {
            active_clusters[num_active++] = i;
        }
    }
    *out_num_active = num_active;
    if (out_pruned_count)
    {
        *out_pruned_count = num_clusters - num_active;
    }
}

/**
 * sq16_filter_anchor_matrix_avx512() - AVX-512 kernel for anchor filtering.
 * @cur_sq16:           Query int16 array [dim].
 * @anchor_matrix:      Contiguous anchor matrix [num_clusters x dim].
 * @anchor_interleaved: Interleaved anchor matrix [num_blocks x num_pairs x 8].
 * @num_clusters:       Cluster count.
 * @dim:                Vector dimensionality.
 * @sq16_ssd_thresh:    Squared distance cutoff threshold.
 * @clmembflag:         Candidate flags array (0 = pruned).
 * @active_clusters:    Surviving cluster indices array.
 * @out_num_active:     Count of surviving clusters.
 * @out_pruned_count:   Count of pruned clusters.
 */
GRIC_TARGET_AVX512
static void sq16_filter_anchor_matrix_avx512(
    const int16_t *restrict cur_sq16,
    const int16_t *restrict anchor_matrix,
    const int32_t *restrict anchor_interleaved,
    int                     num_clusters,
    long                    dim,
    uint64_t                sq16_ssd_thresh,
    int           *restrict clmembflag,
    int           *restrict active_clusters,
    int           *restrict out_num_active,
    int           *restrict out_pruned_count)
{
    if (dim < 16 || sq16_ssd_thresh >= 0xFFFFFFFFULL)
    {
        sq16_filter_anchor_matrix_scalar(cur_sq16, anchor_matrix, anchor_interleaved,
                                         num_clusters, dim, sq16_ssd_thresh, clmembflag,
                                         active_clusters, out_num_active, out_pruned_count);
        return;
    }

    uint32_t thresh32 = (uint32_t)sq16_ssd_thresh;

    if (anchor_interleaved != NULL)
    {
        int num_pairs = (int)((dim + 1) / 2);
        int num_blocks = num_clusters / 8;
        int num_sb = num_blocks / 2;
        size_t blk_stride = (size_t)num_pairs * 8;
        __m512i v_cut512 = _mm512_set1_epi32((int32_t)thresh32);

#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if(num_sb >= 512)
#endif
        for (int sb = 0; sb < num_sb; sb++)
        {
            const int32_t *blk0 = anchor_interleaved + (size_t)(2 * sb + 0) * blk_stride;
            const int32_t *blk1 = anchor_interleaved + (size_t)(2 * sb + 1) * blk_stride;

            __m512i acc0 = _mm512_setzero_si512();
            __m512i acc1 = _mm512_setzero_si512();
            __m512i acc2 = _mm512_setzero_si512();
            __m512i acc3 = _mm512_setzero_si512();
            int pruned = 0;

            /* Checkpoint 0: Early Dim 4 check */
            if (num_pairs >= 2)
            {
                __m256i c0_0 = _mm256_loadu_si256((const __m256i *)(blk0 + 0 * 8));
                __m256i c1_0 = _mm256_loadu_si256((const __m256i *)(blk1 + 0 * 8));
                __m512i c0 = _mm512_inserti64x4(_mm512_castsi256_si512(c0_0), c1_0, 1);
                __m512i q0 = _mm512_set1_epi32(sq16_load_pair32(cur_sq16, 0, dim));
                __m512i d0 = _mm512_sub_epi16(q0, c0);
                acc0 = _mm512_madd_epi16(d0, d0);

                __m256i c0_1 = _mm256_loadu_si256((const __m256i *)(blk0 + 1 * 8));
                __m256i c1_1 = _mm256_loadu_si256((const __m256i *)(blk1 + 1 * 8));
                __m512i c1 = _mm512_inserti64x4(_mm512_castsi256_si512(c0_1), c1_1, 1);
                __m512i q1 = _mm512_set1_epi32(sq16_load_pair32(cur_sq16, 1, dim));
                __m512i d1 = _mm512_sub_epi16(q1, c1);
                acc1 = _mm512_madd_epi16(d1, d1);

                __m512i a_sum01 = sq16_adds_epu32_avx512(acc0, acc1);
                if (_mm512_cmpgt_epu32_mask(a_sum01, v_cut512) == 0xFFFF)
                {
                    _mm512_storeu_si512((void *)(clmembflag + sb * 16), _mm512_setzero_si512());
                    continue;
                }
            }

            if (num_pairs >= 4)
            {
                __m256i c0_2 = _mm256_loadu_si256((const __m256i *)(blk0 + 2 * 8));
                __m256i c1_2 = _mm256_loadu_si256((const __m256i *)(blk1 + 2 * 8));
                __m512i c2 = _mm512_inserti64x4(_mm512_castsi256_si512(c0_2), c1_2, 1);
                __m512i q2 = _mm512_set1_epi32(sq16_load_pair32(cur_sq16, 2, dim));
                __m512i d2 = _mm512_sub_epi16(q2, c2);
                acc2 = _mm512_madd_epi16(d2, d2);

                __m256i c0_3 = _mm256_loadu_si256((const __m256i *)(blk0 + 3 * 8));
                __m256i c1_3 = _mm256_loadu_si256((const __m256i *)(blk1 + 3 * 8));
                __m512i c3 = _mm512_inserti64x4(_mm512_castsi256_si512(c0_3), c1_3, 1);
                __m512i q3 = _mm512_set1_epi32(sq16_load_pair32(cur_sq16, 3, dim));
                __m512i d3 = _mm512_sub_epi16(q3, c3);
                acc3 = _mm512_madd_epi16(d3, d3);
            }

            int j = 4;
            for (; j + 4 <= num_pairs; j += 4)
            {
                __m256i c0_0 = _mm256_loadu_si256((const __m256i *)(blk0 + (j + 0) * 8));
                __m256i c1_0 = _mm256_loadu_si256((const __m256i *)(blk1 + (j + 0) * 8));
                __m512i c0 = _mm512_inserti64x4(_mm512_castsi256_si512(c0_0), c1_0, 1);
                __m512i q0 = _mm512_set1_epi32(sq16_load_pair32(cur_sq16, j + 0, dim));
                __m512i d0 = _mm512_sub_epi16(q0, c0);
                acc0 = sq16_adds_epu32_avx512(acc0, _mm512_madd_epi16(d0, d0));

                __m256i c0_1 = _mm256_loadu_si256((const __m256i *)(blk0 + (j + 1) * 8));
                __m256i c1_1 = _mm256_loadu_si256((const __m256i *)(blk1 + (j + 1) * 8));
                __m512i c1 = _mm512_inserti64x4(_mm512_castsi256_si512(c0_1), c1_1, 1);
                __m512i q1 = _mm512_set1_epi32(sq16_load_pair32(cur_sq16, j + 1, dim));
                __m512i d1 = _mm512_sub_epi16(q1, c1);
                acc1 = sq16_adds_epu32_avx512(acc1, _mm512_madd_epi16(d1, d1));

                __m256i c0_2 = _mm256_loadu_si256((const __m256i *)(blk0 + (j + 2) * 8));
                __m256i c1_2 = _mm256_loadu_si256((const __m256i *)(blk1 + (j + 2) * 8));
                __m512i c2 = _mm512_inserti64x4(_mm512_castsi256_si512(c0_2), c1_2, 1);
                __m512i q2 = _mm512_set1_epi32(sq16_load_pair32(cur_sq16, j + 2, dim));
                __m512i d2 = _mm512_sub_epi16(q2, c2);
                acc2 = sq16_adds_epu32_avx512(acc2, _mm512_madd_epi16(d2, d2));

                __m256i c0_3 = _mm256_loadu_si256((const __m256i *)(blk0 + (j + 3) * 8));
                __m256i c1_3 = _mm256_loadu_si256((const __m256i *)(blk1 + (j + 3) * 8));
                __m512i c3 = _mm512_inserti64x4(_mm512_castsi256_si512(c0_3), c1_3, 1);
                __m512i q3 = _mm512_set1_epi32(sq16_load_pair32(cur_sq16, j + 3, dim));
                __m512i d3 = _mm512_sub_epi16(q3, c3);
                acc3 = sq16_adds_epu32_avx512(acc3, _mm512_madd_epi16(d3, d3));

                if ((j == 12 || j == 60 || j == 124 || j == 188) && j + 4 < num_pairs)
                {
                    __m512i a_sum = sq16_adds_epu32_avx512(
                        sq16_adds_epu32_avx512(acc0, acc1),
                        sq16_adds_epu32_avx512(acc2, acc3));
                    if (_mm512_cmpgt_epu32_mask(a_sum, v_cut512) == 0xFFFF)
                    {
                        _mm512_storeu_si512((void *)(clmembflag + sb * 16),
                                            _mm512_setzero_si512());
                        pruned = 1;
                        break;
                    }
                }
            }

            if (!pruned)
            {
                for (; j < num_pairs; j++)
                {
                    __m512i q_p = _mm512_set1_epi32(sq16_load_pair32(cur_sq16, j, dim));
                    __m256i c0_p = _mm256_loadu_si256((const __m256i *)(blk0 + j * 8));
                    __m256i c1_p = _mm256_loadu_si256((const __m256i *)(blk1 + j * 8));
                    __m512i c_pair = _mm512_inserti64x4(_mm512_castsi256_si512(c0_p), c1_p, 1);
                    __m512i diff = _mm512_sub_epi16(q_p, c_pair);
                    acc0 = sq16_adds_epu32_avx512(acc0, _mm512_madd_epi16(diff, diff));
                }

                __m512i acc = sq16_adds_epu32_avx512(
                    sq16_adds_epu32_avx512(acc0, acc1),
                    sq16_adds_epu32_avx512(acc2, acc3));
                __mmask16 mask = _mm512_cmpgt_epu32_mask(acc, v_cut512);

                int base = sb * 16;
                if (mask == 0xFFFF)
                {
                    _mm512_storeu_si512((void *)(clmembflag + base), _mm512_setzero_si512());
                }
                else
                {
                    for (int k = 0; k < 16; k++)
                    {
                        clmembflag[base + k] = ((mask & (1 << k)) != 0) ? 0 : 1;
                    }
                }
            }
        } // for (sb = 0 .. num_sb - 1)

        /* Remainder clusters (< 16) */
        int evaluated = num_sb * 16;
        for (int i = evaluated; i < num_clusters; i++)
        {
            const int16_t *ak_ptr = anchor_matrix + (size_t)i * dim;
            uint64_t total = 0;
            int rem_pruned = 0;
            for (long d = 0; d < dim; d += 16)
            {
                if (d + 16 <= dim)
                {
                    __m256i qd = _mm256_loadu_si256((const __m256i *)(cur_sq16 + d));
                    __m256i ad = _mm256_loadu_si256((const __m256i *)(ak_ptr + d));
                    __m256i diff = _mm256_sub_epi16(qd, ad);
                    total += sq16_reduce_add_epu32_avx2(_mm256_madd_epi16(diff, diff));
                }
                else
                {
                    for (long k = d; k < dim; k++)
                    {
                        int32_t diff = (int32_t)cur_sq16[k] - (int32_t)ak_ptr[k];
                        total += (uint64_t)(diff * diff);
                    }
                }
                if (total > sq16_ssd_thresh)
                {
                    rem_pruned = 1;
                    break;
                }
            }
            clmembflag[i] = rem_pruned ? 0 : 1;
        }

        sq16_compact_active_clusters_avx512(clmembflag, active_clusters, num_clusters,
                                             out_num_active, out_pruned_count);
        return;
    } // if (anchor_interleaved != NULL)

    int num_active = 0;
    int pruned_count = 0;

    if (dim == 128)
    {
        __m512i q0 = _mm512_loadu_si512((const void *)(cur_sq16 + 0));
        __m512i q1 = _mm512_loadu_si512((const void *)(cur_sq16 + 32));
        __m512i q2 = _mm512_loadu_si512((const void *)(cur_sq16 + 64));
        __m512i q3 = _mm512_loadu_si512((const void *)(cur_sq16 + 96));

        int i = 0;
        for (; i + 3 < num_clusters; i += 4)
        {
            if (i + 12 < num_clusters)
            {
                _mm_prefetch((const char *)(anchor_matrix + (size_t)(i + 8) * 128), _MM_HINT_T0);
                _mm_prefetch((const char *)(anchor_matrix + (size_t)(i + 10) * 128), _MM_HINT_T0);
            }

            const int16_t *a0_ptr = anchor_matrix + (size_t)(i + 0) * 128;
            const int16_t *a1_ptr = anchor_matrix + (size_t)(i + 1) * 128;
            const int16_t *a2_ptr = anchor_matrix + (size_t)(i + 2) * 128;
            const int16_t *a3_ptr = anchor_matrix + (size_t)(i + 3) * 128;

            __m512i d0 = _mm512_sub_epi16(q0, _mm512_loadu_si512((const void *)(a0_ptr + 0)));
            __m512i d1 = _mm512_sub_epi16(q0, _mm512_loadu_si512((const void *)(a1_ptr + 0)));
            __m512i d2 = _mm512_sub_epi16(q0, _mm512_loadu_si512((const void *)(a2_ptr + 0)));
            __m512i d3 = _mm512_sub_epi16(q0, _mm512_loadu_si512((const void *)(a3_ptr + 0)));

            uint64_t s0 = sq16_reduce_add_epu32_avx512(_mm512_madd_epi16(d0, d0));
            uint64_t s1 = sq16_reduce_add_epu32_avx512(_mm512_madd_epi16(d1, d1));
            uint64_t s2 = sq16_reduce_add_epu32_avx512(_mm512_madd_epi16(d2, d2));
            uint64_t s3 = sq16_reduce_add_epu32_avx512(_mm512_madd_epi16(d3, d3));

            if (s0 > sq16_ssd_thresh && s1 > sq16_ssd_thresh &&
                s2 > sq16_ssd_thresh && s3 > sq16_ssd_thresh)
            {
                clmembflag[i + 0] = 0;
                clmembflag[i + 1] = 0;
                clmembflag[i + 2] = 0;
                clmembflag[i + 3] = 0;
                pruned_count += 4;
                continue;
            }

            uint64_t sums[4] = {s0, s1, s2, s3};
            for (int k = 0; k < 4; k++)
            {
                if (sums[k] > sq16_ssd_thresh)
                {
                    clmembflag[i + k] = 0;
                    pruned_count++;
                    continue;
                }

                const int16_t *ak_ptr = anchor_matrix + (size_t)(i + k) * 128;
                uint64_t total = sums[k];

                __m512i db1 = _mm512_sub_epi16(q1, _mm512_loadu_si512((const void *)(ak_ptr + 32)));
                total += sq16_reduce_add_epu32_avx512(_mm512_madd_epi16(db1, db1));
                if (total > sq16_ssd_thresh)
                {
                    clmembflag[i + k] = 0;
                    pruned_count++;
                    continue;
                }

                __m512i db2 = _mm512_sub_epi16(q2, _mm512_loadu_si512((const void *)(ak_ptr + 64)));
                total += sq16_reduce_add_epu32_avx512(_mm512_madd_epi16(db2, db2));
                if (total > sq16_ssd_thresh)
                {
                    clmembflag[i + k] = 0;
                    pruned_count++;
                    continue;
                }

                __m512i db3 = _mm512_sub_epi16(q3, _mm512_loadu_si512((const void *)(ak_ptr + 96)));
                total += sq16_reduce_add_epu32_avx512(_mm512_madd_epi16(db3, db3));
                if (total > sq16_ssd_thresh)
                {
                    clmembflag[i + k] = 0;
                    pruned_count++;
                    continue;
                }

                clmembflag[i + k] = 1;
                active_clusters[num_active++] = i + k;
            }
        }

        for (; i < num_clusters; i++)
        {
            const int16_t *a_ptr = anchor_matrix + (size_t)i * 128;
            __m512i d0 = _mm512_sub_epi16(q0, _mm512_loadu_si512((const void *)(a_ptr + 0)));
            uint64_t total = sq16_reduce_add_epu32_avx512(_mm512_madd_epi16(d0, d0));
            if (total > sq16_ssd_thresh)
            {
                clmembflag[i] = 0;
                pruned_count++;
                continue;
            }

            __m512i d1 = _mm512_sub_epi16(q1, _mm512_loadu_si512((const void *)(a_ptr + 32)));
            total += sq16_reduce_add_epu32_avx512(_mm512_madd_epi16(d1, d1));
            if (total > sq16_ssd_thresh)
            {
                clmembflag[i] = 0;
                pruned_count++;
                continue;
            }

            __m512i d2 = _mm512_sub_epi16(q2, _mm512_loadu_si512((const void *)(a_ptr + 64)));
            total += sq16_reduce_add_epu32_avx512(_mm512_madd_epi16(d2, d2));
            if (total > sq16_ssd_thresh)
            {
                clmembflag[i] = 0;
                pruned_count++;
                continue;
            }

            __m512i d3 = _mm512_sub_epi16(q3, _mm512_loadu_si512((const void *)(a_ptr + 96)));
            total += sq16_reduce_add_epu32_avx512(_mm512_madd_epi16(d3, d3));
            if (total > sq16_ssd_thresh)
            {
                clmembflag[i] = 0;
                pruned_count++;
                continue;
            }

            clmembflag[i] = 1;
            active_clusters[num_active++] = i;
        }
    }
    else if (dim <= 64)
    {
        if (dim <= 32)
        {
            __mmask32 kmask = (dim >= 32) ? 0xFFFFFFFFU : (uint32_t)((1ULL << dim) - 1ULL);
            __m512i q0 = _mm512_maskz_loadu_epi16(kmask, (const void *)cur_sq16);
            int i = 0;
            for (; i + 3 < num_clusters; i += 4)
            {
                const int16_t *a0_ptr = anchor_matrix + (size_t)(i + 0) * dim;
                const int16_t *a1_ptr = anchor_matrix + (size_t)(i + 1) * dim;
                const int16_t *a2_ptr = anchor_matrix + (size_t)(i + 2) * dim;
                const int16_t *a3_ptr = anchor_matrix + (size_t)(i + 3) * dim;

                __m512i d0 = _mm512_sub_epi16(q0, _mm512_maskz_loadu_epi16(kmask, a0_ptr));
                __m512i d1 = _mm512_sub_epi16(q0, _mm512_maskz_loadu_epi16(kmask, a1_ptr));
                __m512i d2 = _mm512_sub_epi16(q0, _mm512_maskz_loadu_epi16(kmask, a2_ptr));
                __m512i d3 = _mm512_sub_epi16(q0, _mm512_maskz_loadu_epi16(kmask, a3_ptr));

                uint64_t sums[4] = {
                    sq16_reduce_add_epu32_avx512(_mm512_madd_epi16(d0, d0)),
                    sq16_reduce_add_epu32_avx512(_mm512_madd_epi16(d1, d1)),
                    sq16_reduce_add_epu32_avx512(_mm512_madd_epi16(d2, d2)),
                    sq16_reduce_add_epu32_avx512(_mm512_madd_epi16(d3, d3))
                };
                for (int k = 0; k < 4; k++)
                {
                    if (sums[k] > sq16_ssd_thresh)
                    {
                        clmembflag[i + k] = 0;
                        pruned_count++;
                    }
                    else
                    {
                        clmembflag[i + k] = 1;
                        active_clusters[num_active++] = i + k;
                    }
                }
            }
            for (; i < num_clusters; i++)
            {
                const int16_t *a_ptr = anchor_matrix + (size_t)i * dim;
                __m512i d = _mm512_sub_epi16(q0, _mm512_maskz_loadu_epi16(kmask, a_ptr));
                uint64_t s = sq16_reduce_add_epu32_avx512(_mm512_madd_epi16(d, d));
                if (s > sq16_ssd_thresh)
                {
                    clmembflag[i] = 0;
                    pruned_count++;
                }
                else
                {
                    clmembflag[i] = 1;
                    active_clusters[num_active++] = i;
                }
            }
        }
        else // 32 < dim <= 64
        {
            uint32_t rem_dim = (uint32_t)(dim - 32);
            __mmask32 kmask1 = (rem_dim >= 32) ? 0xFFFFFFFFU
                                               : (uint32_t)((1ULL << rem_dim) - 1ULL);
            __m512i q0 = _mm512_loadu_si512((const void *)(cur_sq16 + 0));
            __m512i q1 = _mm512_maskz_loadu_epi16(kmask1, (const void *)(cur_sq16 + 32));
            int i = 0;
            for (; i + 3 < num_clusters; i += 4)
            {
                __m512i a0 = _mm512_loadu_si512((const void *)(anchor_matrix +
                                                              (size_t)(i + 0) * dim));
                __m512i a1 = _mm512_loadu_si512((const void *)(anchor_matrix +
                                                              (size_t)(i + 1) * dim));
                __m512i a2 = _mm512_loadu_si512((const void *)(anchor_matrix +
                                                              (size_t)(i + 2) * dim));
                __m512i a3 = _mm512_loadu_si512((const void *)(anchor_matrix +
                                                              (size_t)(i + 3) * dim));

                __m512i d0 = _mm512_sub_epi16(q0, a0);
                __m512i d1 = _mm512_sub_epi16(q0, a1);
                __m512i d2 = _mm512_sub_epi16(q0, a2);
                __m512i d3 = _mm512_sub_epi16(q0, a3);

                uint64_t s0 = sq16_reduce_add_epu32_avx512(_mm512_madd_epi16(d0, d0));
                uint64_t s1 = sq16_reduce_add_epu32_avx512(_mm512_madd_epi16(d1, d1));
                uint64_t s2 = sq16_reduce_add_epu32_avx512(_mm512_madd_epi16(d2, d2));
                uint64_t s3 = sq16_reduce_add_epu32_avx512(_mm512_madd_epi16(d3, d3));

                if (s0 > sq16_ssd_thresh && s1 > sq16_ssd_thresh &&
                    s2 > sq16_ssd_thresh && s3 > sq16_ssd_thresh)
                {
                    clmembflag[i + 0] = 0;
                    clmembflag[i + 1] = 0;
                    clmembflag[i + 2] = 0;
                    clmembflag[i + 3] = 0;
                    pruned_count += 4;
                    continue;
                }

                uint64_t sums[4] = {s0, s1, s2, s3};
                for (int k = 0; k < 4; k++)
                {
                    if (sums[k] > sq16_ssd_thresh)
                    {
                        clmembflag[i + k] = 0;
                        pruned_count++;
                        continue;
                    }
                    const int16_t *ak_ptr = anchor_matrix + (size_t)(i + k) * dim;
                    __m512i bk = _mm512_maskz_loadu_epi16(kmask1, (const void *)(ak_ptr + 32));
                    __m512i db1 = _mm512_sub_epi16(q1, bk);
                    uint64_t tot = sums[k] +
                                   sq16_reduce_add_epu32_avx512(_mm512_madd_epi16(db1, db1));
                    if (tot > sq16_ssd_thresh)
                    {
                        clmembflag[i + k] = 0;
                        pruned_count++;
                        continue;
                    }
                    clmembflag[i + k] = 1;
                    active_clusters[num_active++] = i + k;
                }
            }
            for (; i < num_clusters; i++)
            {
                const int16_t *a_ptr = anchor_matrix + (size_t)i * dim;
                __m512i a0 = _mm512_loadu_si512((const void *)a_ptr);
                __m512i d0 = _mm512_sub_epi16(q0, a0);
                uint64_t tot = sq16_reduce_add_epu32_avx512(_mm512_madd_epi16(d0, d0));
                if (tot > sq16_ssd_thresh)
                {
                    clmembflag[i] = 0;
                    pruned_count++;
                    continue;
                }
                __m512i bk = _mm512_maskz_loadu_epi16(kmask1, (const void *)(a_ptr + 32));
                __m512i d1 = _mm512_sub_epi16(q1, bk);
                tot += sq16_reduce_add_epu32_avx512(_mm512_madd_epi16(d1, d1));
                if (tot > sq16_ssd_thresh)
                {
                    clmembflag[i] = 0;
                    pruned_count++;
                    continue;
                }
                clmembflag[i] = 1;
                active_clusters[num_active++] = i;
            }
        }
    }
    else
    {
        for (int i = 0; i < num_clusters; i++)
        {
            if (i + 16 < num_clusters)
            {
                _mm_prefetch((const char *)(anchor_matrix + (size_t)(i + 16) * dim), _MM_HINT_T0);
            }
            uint64_t total = 0;
            int pruned = 0;
            const int16_t *a_ptr = anchor_matrix + (size_t)i * dim;
            for (long d = 0; d < dim; d += 32)
            {
                if (d + 32 <= dim)
                {
                    __m512i q = _mm512_loadu_si512((const void *)(cur_sq16 + d));
                    __m512i a = _mm512_loadu_si512((const void *)(a_ptr + d));
                    __m512i diff = _mm512_sub_epi16(q, a);
                    total += sq16_reduce_add_epu32_avx512(_mm512_madd_epi16(diff, diff));
                }
                else
                {
                    for (long rem = d; rem < dim; rem++)
                    {
                        int32_t df = (int32_t)cur_sq16[rem] - (int32_t)a_ptr[rem];
                        total += (uint64_t)(df * df);
                    }
                }
                if (total > sq16_ssd_thresh)
                {
                    pruned = 1;
                    break;
                }
            }

            if (pruned)
            {
                clmembflag[i] = 0;
                pruned_count++;
            }
            else
            {
                clmembflag[i] = 1;
                active_clusters[num_active++] = i;
            }
        }
    }

    *out_num_active = num_active;
    if (out_pruned_count)
    {
        *out_pruned_count = pruned_count;
    }
}
#endif // GRIC_HAVE_AVX512_TARGET

#if GRIC_HAVE_AVX2_TARGET
/**
 * sq16_filter_anchor_matrix_avx2() - AVX2 kernel for anchor filtering.
 */
GRIC_TARGET_AVX2
static void sq16_filter_anchor_matrix_avx2(
    const int16_t *restrict cur_sq16,
    const int16_t *restrict anchor_matrix,
    const int32_t *restrict anchor_interleaved,
    int                     num_clusters,
    long                    dim,
    uint64_t                sq16_ssd_thresh,
    int           *restrict clmembflag,
    int           *restrict active_clusters,
    int           *restrict out_num_active,
    int           *restrict out_pruned_count)
{
    if (dim < 16 || sq16_ssd_thresh >= 0xFFFFFFFFULL)
    {
        sq16_filter_anchor_matrix_scalar(cur_sq16, anchor_matrix, anchor_interleaved,
                                         num_clusters, dim, sq16_ssd_thresh, clmembflag,
                                         active_clusters, out_num_active, out_pruned_count);
        return;
    }

    uint32_t thresh32 = (uint32_t)sq16_ssd_thresh;
    int num_active = 0;
    int pruned_count = 0;
    __m128i v_bias = _mm_set1_epi32((int32_t)0x80000000U);
    __m128i v_cut  = _mm_set1_epi32((int32_t)(thresh32 ^ 0x80000000U));

    if (anchor_interleaved != NULL)
    {
        __m256i v_bias256 = _mm256_set1_epi32((int32_t)0x80000000U);
        __m256i v_cut256  = _mm256_set1_epi32((int32_t)(thresh32 ^ 0x80000000U));

        int num_pairs = (int)((dim + 1) / 2);
        int num_blocks = num_clusters / 8;
        int rem_start = num_blocks * 8;
        size_t blk_stride = (size_t)num_pairs * 8;

#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if(num_blocks >= 1024)
#endif
        for (int b = 0; b < num_blocks; b++)
        {
            const int32_t *blk_ptr = anchor_interleaved + (size_t)b * blk_stride;

            if (b + 1 < num_blocks)
            {
                _mm_prefetch((const char *)(blk_ptr + blk_stride), _MM_HINT_T0);
                _mm_prefetch((const char *)(blk_ptr + blk_stride + 64), _MM_HINT_T0);
            }

            __m256i acc0 = _mm256_setzero_si256();
            __m256i acc1 = _mm256_setzero_si256();
            __m256i acc2 = _mm256_setzero_si256();
            __m256i acc3 = _mm256_setzero_si256();
            int pruned = 0;

            if (num_pairs >= 2)
            {
                __m256i c0 = _mm256_loadu_si256((const __m256i *)(blk_ptr + 0 * 8));
                __m256i q0 = _mm256_set1_epi32(sq16_load_pair32(cur_sq16, 0, dim));
                __m256i d0 = _mm256_sub_epi16(q0, c0);
                acc0 = _mm256_madd_epi16(d0, d0);

                __m256i c1 = _mm256_loadu_si256((const __m256i *)(blk_ptr + 1 * 8));
                __m256i q1 = _mm256_set1_epi32(sq16_load_pair32(cur_sq16, 1, dim));
                __m256i d1 = _mm256_sub_epi16(q1, c1);
                acc1 = _mm256_madd_epi16(d1, d1);

                __m256i a_sum01 = sq16_adds_epu32_avx2(acc0, acc1);
                __m256i cmp01 = _mm256_cmpgt_epi32(_mm256_xor_si256(a_sum01, v_bias256), v_cut256);
                if (_mm256_movemask_ps(_mm256_castsi256_ps(cmp01)) == 0xFF)
                {
                    _mm256_storeu_si256((__m256i *)(clmembflag + b * 8), _mm256_setzero_si256());
                    continue;
                }
            }

            if (num_pairs >= 4)
            {
                __m256i c2 = _mm256_loadu_si256((const __m256i *)(blk_ptr + 2 * 8));
                __m256i q2 = _mm256_set1_epi32(sq16_load_pair32(cur_sq16, 2, dim));
                __m256i d2 = _mm256_sub_epi16(q2, c2);
                acc2 = _mm256_madd_epi16(d2, d2);

                __m256i c3 = _mm256_loadu_si256((const __m256i *)(blk_ptr + 3 * 8));
                __m256i q3 = _mm256_set1_epi32(sq16_load_pair32(cur_sq16, 3, dim));
                __m256i d3 = _mm256_sub_epi16(q3, c3);
                acc3 = _mm256_madd_epi16(d3, d3);
            }

            int j = 4;
            for (; j + 4 <= num_pairs; j += 4)
            {
                __m256i c0 = _mm256_loadu_si256((const __m256i *)(blk_ptr + (j + 0) * 8));
                __m256i d0 = _mm256_sub_epi16(
                    _mm256_set1_epi32(sq16_load_pair32(cur_sq16, j + 0, dim)), c0);
                acc0 = sq16_adds_epu32_avx2(acc0, _mm256_madd_epi16(d0, d0));

                __m256i c1 = _mm256_loadu_si256((const __m256i *)(blk_ptr + (j + 1) * 8));
                __m256i d1 = _mm256_sub_epi16(
                    _mm256_set1_epi32(sq16_load_pair32(cur_sq16, j + 1, dim)), c1);
                acc1 = sq16_adds_epu32_avx2(acc1, _mm256_madd_epi16(d1, d1));

                __m256i c2 = _mm256_loadu_si256((const __m256i *)(blk_ptr + (j + 2) * 8));
                __m256i d2 = _mm256_sub_epi16(
                    _mm256_set1_epi32(sq16_load_pair32(cur_sq16, j + 2, dim)), c2);
                acc2 = sq16_adds_epu32_avx2(acc2, _mm256_madd_epi16(d2, d2));

                __m256i c3 = _mm256_loadu_si256((const __m256i *)(blk_ptr + (j + 3) * 8));
                __m256i d3 = _mm256_sub_epi16(
                    _mm256_set1_epi32(sq16_load_pair32(cur_sq16, j + 3, dim)), c3);
                acc3 = sq16_adds_epu32_avx2(acc3, _mm256_madd_epi16(d3, d3));

                if ((j == 12 || j == 28 || j == 60 || j == 124 || j == 188) && j + 4 < num_pairs)
                {
                    __m256i a_sum = sq16_adds_epu32_avx2(
                        sq16_adds_epu32_avx2(acc0, acc1),
                        sq16_adds_epu32_avx2(acc2, acc3));
                    __m256i cmp = _mm256_cmpgt_epi32(_mm256_xor_si256(a_sum, v_bias256), v_cut256);
                    if (_mm256_movemask_ps(_mm256_castsi256_ps(cmp)) == 0xFF)
                    {
                        _mm256_storeu_si256((__m256i *)(clmembflag + b * 8),
                                            _mm256_setzero_si256());
                        pruned = 1;
                        break;
                    }
                }
            }

            if (!pruned)
            {
                for (; j < num_pairs; j++)
                {
                    __m256i q_p = _mm256_set1_epi32(sq16_load_pair32(cur_sq16, j, dim));
                    __m256i c_pair = _mm256_loadu_si256((const __m256i *)(blk_ptr + j * 8));
                    __m256i diff = _mm256_sub_epi16(q_p, c_pair);
                    acc0 = sq16_adds_epu32_avx2(acc0, _mm256_madd_epi16(diff, diff));
                }

                __m256i acc = sq16_adds_epu32_avx2(
                    sq16_adds_epu32_avx2(acc0, acc1),
                    sq16_adds_epu32_avx2(acc2, acc3));
                __m256i cmp = _mm256_cmpgt_epi32(_mm256_xor_si256(acc, v_bias256), v_cut256);
                int mask = _mm256_movemask_ps(_mm256_castsi256_ps(cmp));

                int base = b * 8;
                if (mask == 0xFF)
                {
                    _mm256_storeu_si256((__m256i *)(clmembflag + base), _mm256_setzero_si256());
                }
                else
                {
                    for (int k = 0; k < 8; k++)
                    {
                        clmembflag[base + k] = ((mask & (1 << k)) != 0) ? 0 : 1;
                    }
                }
            }
        }

        for (int i = rem_start; i < num_clusters; i++)
        {
            const int16_t *ak_ptr = anchor_matrix + (size_t)i * dim;
            uint64_t total = 0;
            int rem_pruned = 0;
            for (long d = 0; d < dim; d += 16)
            {
                if (d + 16 <= dim)
                {
                    __m256i qd = _mm256_loadu_si256((const __m256i *)(cur_sq16 + d));
                    __m256i ad = _mm256_loadu_si256((const __m256i *)(ak_ptr + d));
                    __m256i diff = _mm256_sub_epi16(qd, ad);
                    total += sq16_reduce_add_epu32_avx2(_mm256_madd_epi16(diff, diff));
                }
                else
                {
                    for (long rem = d; rem < dim; rem++)
                    {
                        int32_t df = (int32_t)cur_sq16[rem] - (int32_t)ak_ptr[rem];
                        total += (uint64_t)(df * df);
                    }
                }
                if (total > sq16_ssd_thresh)
                {
                    rem_pruned = 1;
                    break;
                }
            }
            clmembflag[i] = rem_pruned ? 0 : 1;
        }

        sq16_compact_active_clusters_avx2(clmembflag, active_clusters, num_clusters,
                                          out_num_active, out_pruned_count);
        return;
    } // if (anchor_interleaved != NULL)

    if (dim == 128)
    {
        __m256i q0 = _mm256_loadu_si256((const __m256i *)(cur_sq16 + 0));
        __m256i q1 = _mm256_loadu_si256((const __m256i *)(cur_sq16 + 16));
        __m256i q2 = _mm256_loadu_si256((const __m256i *)(cur_sq16 + 32));
        __m256i q3 = _mm256_loadu_si256((const __m256i *)(cur_sq16 + 48));
        __m256i q4 = _mm256_loadu_si256((const __m256i *)(cur_sq16 + 64));
        __m256i q5 = _mm256_loadu_si256((const __m256i *)(cur_sq16 + 80));
        __m256i q6 = _mm256_loadu_si256((const __m256i *)(cur_sq16 + 96));
        __m256i q7 = _mm256_loadu_si256((const __m256i *)(cur_sq16 + 112));

        int i = 0;
        for (; i + 3 < num_clusters; i += 4)
        {
            if (i + 12 < num_clusters)
            {
                _mm_prefetch((const char *)(anchor_matrix + (size_t)(i + 8) * 128), _MM_HINT_T0);
                _mm_prefetch((const char *)(anchor_matrix + (size_t)(i + 10) * 128), _MM_HINT_T0);
            }

            const int16_t *a0_ptr = anchor_matrix + (size_t)(i + 0) * 128;
            const int16_t *a1_ptr = anchor_matrix + (size_t)(i + 1) * 128;
            const int16_t *a2_ptr = anchor_matrix + (size_t)(i + 2) * 128;
            const int16_t *a3_ptr = anchor_matrix + (size_t)(i + 3) * 128;

            __m256i d0_0 = _mm256_sub_epi16(q0, _mm256_loadu_si256((const __m256i *)(a0_ptr + 0)));
            __m256i d0_1 = _mm256_sub_epi16(q1, _mm256_loadu_si256((const __m256i *)(a0_ptr + 16)));
            __m256i acc0 = sq16_adds_epu32_avx2(_mm256_madd_epi16(d0_0, d0_0),
                                                _mm256_madd_epi16(d0_1, d0_1));

            __m256i d1_0 = _mm256_sub_epi16(q0, _mm256_loadu_si256((const __m256i *)(a1_ptr + 0)));
            __m256i d1_1 = _mm256_sub_epi16(q1, _mm256_loadu_si256((const __m256i *)(a1_ptr + 16)));
            __m256i acc1 = sq16_adds_epu32_avx2(_mm256_madd_epi16(d1_0, d1_0),
                                                _mm256_madd_epi16(d1_1, d1_1));

            __m256i d2_0 = _mm256_sub_epi16(q0, _mm256_loadu_si256((const __m256i *)(a2_ptr + 0)));
            __m256i d2_1 = _mm256_sub_epi16(q1, _mm256_loadu_si256((const __m256i *)(a2_ptr + 16)));
            __m256i acc2 = sq16_adds_epu32_avx2(_mm256_madd_epi16(d2_0, d2_0),
                                                _mm256_madd_epi16(d2_1, d2_1));

            __m256i d3_0 = _mm256_sub_epi16(q0, _mm256_loadu_si256((const __m256i *)(a3_ptr + 0)));
            __m256i d3_1 = _mm256_sub_epi16(q1, _mm256_loadu_si256((const __m256i *)(a3_ptr + 16)));
            __m256i acc3 = sq16_adds_epu32_avx2(_mm256_madd_epi16(d3_0, d3_0),
                                                _mm256_madd_epi16(d3_1, d3_1));

            __m128i sum4 = sq16_hsum4_epu32_avx2(acc0, acc1, acc2, acc3);
            __m128i cmp = _mm_cmpgt_epi32(_mm_xor_si128(sum4, v_bias), v_cut);
            int mask = _mm_movemask_ps(_mm_castsi128_ps(cmp));
            if (mask == 0xF)
            {
                clmembflag[i + 0] = 0;
                clmembflag[i + 1] = 0;
                clmembflag[i + 2] = 0;
                clmembflag[i + 3] = 0;
                pruned_count += 4;
                continue;
            }

            uint32_t s4[4];
            _mm_storeu_si128((__m128i *)s4, sum4);

            for (int k = 0; k < 4; k++)
            {
                if ((mask & (1 << k)) != 0)
                {
                    clmembflag[i + k] = 0;
                    pruned_count++;
                    continue;
                }

                const int16_t *ak_ptr = anchor_matrix + (size_t)(i + k) * 128;
                uint64_t total = s4[k];

                __m256i d2 = _mm256_sub_epi16(
                    q2, _mm256_loadu_si256((const __m256i *)(ak_ptr + 32)));
                __m256i d3 = _mm256_sub_epi16(
                    q3, _mm256_loadu_si256((const __m256i *)(ak_ptr + 48)));
                total += sq16_reduce_add_epu32_avx2(_mm256_madd_epi16(d2, d2)) +
                         sq16_reduce_add_epu32_avx2(_mm256_madd_epi16(d3, d3));
                if (total > sq16_ssd_thresh)
                {
                    clmembflag[i + k] = 0;
                    pruned_count++;
                    continue;
                }

                __m256i d4 = _mm256_sub_epi16(
                    q4, _mm256_loadu_si256((const __m256i *)(ak_ptr + 64)));
                __m256i d5 = _mm256_sub_epi16(
                    q5, _mm256_loadu_si256((const __m256i *)(ak_ptr + 80)));
                __m256i d6 = _mm256_sub_epi16(
                    q6, _mm256_loadu_si256((const __m256i *)(ak_ptr + 96)));
                __m256i d7 = _mm256_sub_epi16(
                    q7, _mm256_loadu_si256((const __m256i *)(ak_ptr + 112)));
                total += sq16_reduce_add_epu32_avx2(_mm256_madd_epi16(d4, d4)) +
                         sq16_reduce_add_epu32_avx2(_mm256_madd_epi16(d5, d5)) +
                         sq16_reduce_add_epu32_avx2(_mm256_madd_epi16(d6, d6)) +
                         sq16_reduce_add_epu32_avx2(_mm256_madd_epi16(d7, d7));
                if (total > sq16_ssd_thresh)
                {
                    clmembflag[i + k] = 0;
                    pruned_count++;
                    continue;
                }

                clmembflag[i + k] = 1;
                active_clusters[num_active++] = i + k;
            }
        }

        for (; i < num_clusters; i++)
        {
            const int16_t *a_ptr = anchor_matrix + (size_t)i * 128;
            __m256i d0 = _mm256_sub_epi16(q0, _mm256_loadu_si256((const __m256i *)(a_ptr + 0)));
            __m256i d1 = _mm256_sub_epi16(q1, _mm256_loadu_si256((const __m256i *)(a_ptr + 16)));
            uint64_t total = sq16_reduce_add_epu32_avx2(_mm256_madd_epi16(d0, d0)) +
                             sq16_reduce_add_epu32_avx2(_mm256_madd_epi16(d1, d1));
            if (total > sq16_ssd_thresh)
            {
                clmembflag[i] = 0;
                pruned_count++;
                continue;
            }

            __m256i d2 = _mm256_sub_epi16(q2, _mm256_loadu_si256((const __m256i *)(a_ptr + 32)));
            __m256i d3 = _mm256_sub_epi16(q3, _mm256_loadu_si256((const __m256i *)(a_ptr + 48)));
            total += sq16_reduce_add_epu32_avx2(_mm256_madd_epi16(d2, d2)) +
                     sq16_reduce_add_epu32_avx2(_mm256_madd_epi16(d3, d3));
            if (total > sq16_ssd_thresh)
            {
                clmembflag[i] = 0;
                pruned_count++;
                continue;
            }

            __m256i d4 = _mm256_sub_epi16(q4, _mm256_loadu_si256((const __m256i *)(a_ptr + 64)));
            __m256i d5 = _mm256_sub_epi16(q5, _mm256_loadu_si256((const __m256i *)(a_ptr + 80)));
            __m256i d6 = _mm256_sub_epi16(q6, _mm256_loadu_si256((const __m256i *)(a_ptr + 96)));
            __m256i d7 = _mm256_sub_epi16(q7, _mm256_loadu_si256((const __m256i *)(a_ptr + 112)));
            total += sq16_reduce_add_epu32_avx2(_mm256_madd_epi16(d4, d4)) +
                     sq16_reduce_add_epu32_avx2(_mm256_madd_epi16(d5, d5)) +
                     sq16_reduce_add_epu32_avx2(_mm256_madd_epi16(d6, d6)) +
                     sq16_reduce_add_epu32_avx2(_mm256_madd_epi16(d7, d7));
            if (total > sq16_ssd_thresh)
            {
                clmembflag[i] = 0;
                pruned_count++;
                continue;
            }

            clmembflag[i] = 1;
            active_clusters[num_active++] = i;
        }
    }
    else if (dim == 32)
    {
        __m256i q0 = _mm256_loadu_si256((const __m256i *)(cur_sq16 + 0));
        __m256i q1 = _mm256_loadu_si256((const __m256i *)(cur_sq16 + 16));
        const int16_t *src = anchor_matrix;
        int i = 0;
        for (; i + 3 < num_clusters; i += 4)
        {
            const int16_t *a0_ptr = src + (size_t)(i + 0) * 32;
            const int16_t *a1_ptr = src + (size_t)(i + 1) * 32;
            const int16_t *a2_ptr = src + (size_t)(i + 2) * 32;
            const int16_t *a3_ptr = src + (size_t)(i + 3) * 32;

            __m256i d0_0 = _mm256_sub_epi16(q0, _mm256_loadu_si256((const __m256i *)a0_ptr));
            __m256i d0_1 = _mm256_sub_epi16(q1, _mm256_loadu_si256((const __m256i *)(a0_ptr + 16)));
            __m256i acc0 = sq16_adds_epu32_avx2(_mm256_madd_epi16(d0_0, d0_0),
                                                _mm256_madd_epi16(d0_1, d0_1));

            __m256i d1_0 = _mm256_sub_epi16(q0, _mm256_loadu_si256((const __m256i *)a1_ptr));
            __m256i d1_1 = _mm256_sub_epi16(q1, _mm256_loadu_si256((const __m256i *)(a1_ptr + 16)));
            __m256i acc1 = sq16_adds_epu32_avx2(_mm256_madd_epi16(d1_0, d1_0),
                                                _mm256_madd_epi16(d1_1, d1_1));

            __m256i d2_0 = _mm256_sub_epi16(q0, _mm256_loadu_si256((const __m256i *)a2_ptr));
            __m256i d2_1 = _mm256_sub_epi16(q1, _mm256_loadu_si256((const __m256i *)(a2_ptr + 16)));
            __m256i acc2 = sq16_adds_epu32_avx2(_mm256_madd_epi16(d2_0, d2_0),
                                                _mm256_madd_epi16(d2_1, d2_1));

            __m256i d3_0 = _mm256_sub_epi16(q0, _mm256_loadu_si256((const __m256i *)a3_ptr));
            __m256i d3_1 = _mm256_sub_epi16(q1, _mm256_loadu_si256((const __m256i *)(a3_ptr + 16)));
            __m256i acc3 = sq16_adds_epu32_avx2(_mm256_madd_epi16(d3_0, d3_0),
                                                _mm256_madd_epi16(d3_1, d3_1));

            __m128i sum4 = sq16_hsum4_epu32_avx2(acc0, acc1, acc2, acc3);
            __m128i cmp = _mm_cmpgt_epi32(_mm_xor_si128(sum4, v_bias), v_cut);
            int mask = _mm_movemask_ps(_mm_castsi128_ps(cmp));

            for (int k = 0; k < 4; k++)
            {
                if ((mask & (1 << k)) != 0)
                {
                    clmembflag[i + k] = 0;
                    pruned_count++;
                }
                else
                {
                    clmembflag[i + k] = 1;
                    active_clusters[num_active++] = i + k;
                }
            }
        }
        for (; i < num_clusters; i++)
        {
            const int16_t *a_ptr = src + (size_t)i * 32;
            __m256i d0 = _mm256_sub_epi16(q0, _mm256_loadu_si256((const __m256i *)a_ptr));
            __m256i d1 = _mm256_sub_epi16(q1, _mm256_loadu_si256((const __m256i *)(a_ptr + 16)));
            uint64_t tot = sq16_reduce_add_epu32_avx2(_mm256_madd_epi16(d0, d0)) +
                           sq16_reduce_add_epu32_avx2(_mm256_madd_epi16(d1, d1));
            if (tot > sq16_ssd_thresh)
            {
                clmembflag[i] = 0;
                pruned_count++;
            }
            else
            {
                clmembflag[i] = 1;
                active_clusters[num_active++] = i;
            }
        }
    }
    else if (dim == 64)
    {
        __m256i q0 = _mm256_loadu_si256((const __m256i *)(cur_sq16 + 0));
        __m256i q1 = _mm256_loadu_si256((const __m256i *)(cur_sq16 + 16));
        __m256i q2 = _mm256_loadu_si256((const __m256i *)(cur_sq16 + 32));
        __m256i q3 = _mm256_loadu_si256((const __m256i *)(cur_sq16 + 48));

        int i = 0;
        for (; i + 3 < num_clusters; i += 4)
        {
            const int16_t *a0_ptr = anchor_matrix + (size_t)(i + 0) * 64;
            const int16_t *a1_ptr = anchor_matrix + (size_t)(i + 1) * 64;
            const int16_t *a2_ptr = anchor_matrix + (size_t)(i + 2) * 64;
            const int16_t *a3_ptr = anchor_matrix + (size_t)(i + 3) * 64;

            __m256i d0_0 = _mm256_sub_epi16(q0, _mm256_loadu_si256((const __m256i *)(a0_ptr + 0)));
            __m256i d0_1 = _mm256_sub_epi16(q1, _mm256_loadu_si256((const __m256i *)(a0_ptr + 16)));
            __m256i acc0 = sq16_adds_epu32_avx2(_mm256_madd_epi16(d0_0, d0_0),
                                                _mm256_madd_epi16(d0_1, d0_1));

            __m256i d1_0 = _mm256_sub_epi16(q0, _mm256_loadu_si256((const __m256i *)(a1_ptr + 0)));
            __m256i d1_1 = _mm256_sub_epi16(q1, _mm256_loadu_si256((const __m256i *)(a1_ptr + 16)));
            __m256i acc1 = sq16_adds_epu32_avx2(_mm256_madd_epi16(d1_0, d1_0),
                                                _mm256_madd_epi16(d1_1, d1_1));

            __m256i d2_0 = _mm256_sub_epi16(q0, _mm256_loadu_si256((const __m256i *)(a2_ptr + 0)));
            __m256i d2_1 = _mm256_sub_epi16(q1, _mm256_loadu_si256((const __m256i *)(a2_ptr + 16)));
            __m256i acc2 = sq16_adds_epu32_avx2(_mm256_madd_epi16(d2_0, d2_0),
                                                _mm256_madd_epi16(d2_1, d2_1));

            __m256i d3_0 = _mm256_sub_epi16(q0, _mm256_loadu_si256((const __m256i *)(a3_ptr + 0)));
            __m256i d3_1 = _mm256_sub_epi16(q1, _mm256_loadu_si256((const __m256i *)(a3_ptr + 16)));
            __m256i acc3 = sq16_adds_epu32_avx2(_mm256_madd_epi16(d3_0, d3_0),
                                                _mm256_madd_epi16(d3_1, d3_1));

            __m128i sum4 = sq16_hsum4_epu32_avx2(acc0, acc1, acc2, acc3);
            __m128i cmp = _mm_cmpgt_epi32(_mm_xor_si128(sum4, v_bias), v_cut);
            int mask = _mm_movemask_ps(_mm_castsi128_ps(cmp));
            if (mask == 0xF)
            {
                clmembflag[i + 0] = 0;
                clmembflag[i + 1] = 0;
                clmembflag[i + 2] = 0;
                clmembflag[i + 3] = 0;
                pruned_count += 4;
                continue;
            }

            uint32_t s4[4];
            _mm_storeu_si128((__m128i *)s4, sum4);

            for (int k = 0; k < 4; k++)
            {
                if ((mask & (1 << k)) != 0)
                {
                    clmembflag[i + k] = 0;
                    pruned_count++;
                    continue;
                }

                const int16_t *ak_ptr = anchor_matrix + (size_t)(i + k) * 64;
                uint64_t total = s4[k];
                __m256i d2 = _mm256_sub_epi16(
                    q2, _mm256_loadu_si256((const __m256i *)(ak_ptr + 32)));
                __m256i d3 = _mm256_sub_epi16(
                    q3, _mm256_loadu_si256((const __m256i *)(ak_ptr + 48)));
                total += sq16_reduce_add_epu32_avx2(_mm256_madd_epi16(d2, d2)) +
                         sq16_reduce_add_epu32_avx2(_mm256_madd_epi16(d3, d3));
                if (total > sq16_ssd_thresh)
                {
                    clmembflag[i + k] = 0;
                    pruned_count++;
                    continue;
                }

                clmembflag[i + k] = 1;
                active_clusters[num_active++] = i + k;
            }
        }

        for (; i < num_clusters; i++)
        {
            const int16_t *a_ptr = anchor_matrix + (size_t)i * 64;
            __m256i d0 = _mm256_sub_epi16(q0, _mm256_loadu_si256((const __m256i *)(a_ptr + 0)));
            __m256i d1 = _mm256_sub_epi16(q1, _mm256_loadu_si256((const __m256i *)(a_ptr + 16)));
            uint64_t tot = sq16_reduce_add_epu32_avx2(_mm256_madd_epi16(d0, d0)) +
                           sq16_reduce_add_epu32_avx2(_mm256_madd_epi16(d1, d1));
            if (tot > sq16_ssd_thresh)
            {
                clmembflag[i] = 0;
                pruned_count++;
                continue;
            }
            __m256i d2 = _mm256_sub_epi16(q2, _mm256_loadu_si256((const __m256i *)(a_ptr + 32)));
            __m256i d3 = _mm256_sub_epi16(q3, _mm256_loadu_si256((const __m256i *)(a_ptr + 48)));
            tot += sq16_reduce_add_epu32_avx2(_mm256_madd_epi16(d2, d2)) +
                   sq16_reduce_add_epu32_avx2(_mm256_madd_epi16(d3, d3));
            if (tot > sq16_ssd_thresh)
            {
                clmembflag[i] = 0;
                pruned_count++;
                continue;
            }
            clmembflag[i] = 1;
            active_clusters[num_active++] = i;
        }
    }
    else
    {
        for (int i = 0; i < num_clusters; i++)
        {
            if (i + 16 < num_clusters)
            {
                _mm_prefetch((const char *)(anchor_matrix + (size_t)(i + 16) * dim), _MM_HINT_T0);
            }
            uint64_t total = 0;
            int pruned = 0;
            const int16_t *a_ptr = anchor_matrix + (size_t)i * dim;
            for (long d = 0; d < dim; d += 32)
            {
                if (d + 32 <= dim)
                {
                    __m256i q0 = _mm256_loadu_si256((const __m256i *)(cur_sq16 + d));
                    __m256i q1 = _mm256_loadu_si256((const __m256i *)(cur_sq16 + d + 16));
                    __m256i a0 = _mm256_loadu_si256((const __m256i *)(a_ptr + d));
                    __m256i a1 = _mm256_loadu_si256((const __m256i *)(a_ptr + d + 16));
                    __m256i d0 = _mm256_sub_epi16(q0, a0);
                    __m256i d1 = _mm256_sub_epi16(q1, a1);
                    total += sq16_reduce_add_epu32_avx2(_mm256_madd_epi16(d0, d0)) +
                             sq16_reduce_add_epu32_avx2(_mm256_madd_epi16(d1, d1));
                }
                else
                {
                    for (long rem = d; rem < dim; rem++)
                    {
                        int32_t df = (int32_t)cur_sq16[rem] - (int32_t)a_ptr[rem];
                        total += (uint64_t)(df * df);
                    }
                }
                if (total > sq16_ssd_thresh)
                {
                    pruned = 1;
                    break;
                }
            }

            if (pruned)
            {
                clmembflag[i] = 0;
                pruned_count++;
            }
            else
            {
                clmembflag[i] = 1;
                active_clusters[num_active++] = i;
            }
        }
    }

    *out_num_active = num_active;
    if (out_pruned_count)
    {
        *out_pruned_count = pruned_count;
    }
}

/**
 * sq16_filter_anchor_matrix_avx_vnni() - AVX-VNNI kernel for anchor filtering.
 */
GRIC_TARGET_AVX_VNNI
static void sq16_filter_anchor_matrix_avx_vnni(
    const int16_t *restrict cur_sq16,
    const int16_t *restrict anchor_matrix,
    const int32_t *restrict anchor_interleaved,
    int                     num_clusters,
    long                    dim,
    uint64_t                sq16_ssd_thresh,
    int           *restrict clmembflag,
    int           *restrict active_clusters,
    int           *restrict out_num_active,
    int           *restrict out_pruned_count)
{
    if (anchor_interleaved == NULL || dim < 16 || sq16_ssd_thresh >= 0xFFFFFFFFULL)
    {
        sq16_filter_anchor_matrix_avx2(cur_sq16, anchor_matrix, anchor_interleaved,
                                       num_clusters, dim, sq16_ssd_thresh, clmembflag,
                                       active_clusters, out_num_active, out_pruned_count);
        return;
    }

    uint32_t thresh32 = (uint32_t)sq16_ssd_thresh;
    __m256i v_bias256 = _mm256_set1_epi32((int32_t)0x80000000U);
    __m256i v_cut256  = _mm256_set1_epi32((int32_t)(thresh32 ^ 0x80000000U));
    __m256i v_zero    = _mm256_setzero_si256();

    int num_pairs = (int)((dim + 1) / 2);
    int num_blocks = num_clusters / 8;
    int rem_start = num_blocks * 8;
    size_t blk_stride = (size_t)num_pairs * 8;

#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if(num_blocks >= 1024)
#endif
    for (int b = 0; b < num_blocks; b++)
    {
        const int32_t *blk_ptr = anchor_interleaved + (size_t)b * blk_stride;

        if (b + 1 < num_blocks)
        {
            _mm_prefetch((const char *)(blk_ptr + blk_stride), _MM_HINT_T0);
            _mm_prefetch((const char *)(blk_ptr + blk_stride + 64), _MM_HINT_T0);
        }

        __m256i acc0 = v_zero, acc1 = v_zero, acc2 = v_zero, acc3 = v_zero;
        __m256i acc4 = v_zero, acc5 = v_zero, acc6 = v_zero, acc7 = v_zero;
        int pruned = 0;

        if (num_pairs >= 2)
        {
            __m256i d0 = _mm256_sub_epi16(
                _mm256_set1_epi32(sq16_load_pair32(cur_sq16, 0, dim)),
                _mm256_loadu_si256((const __m256i *)(blk_ptr + 0 * 8)));
            acc0 = _mm256_dpwssd_epi32(v_zero, d0, d0);

            __m256i d1 = _mm256_sub_epi16(
                _mm256_set1_epi32(sq16_load_pair32(cur_sq16, 1, dim)),
                _mm256_loadu_si256((const __m256i *)(blk_ptr + 1 * 8)));
            acc1 = _mm256_dpwssd_epi32(v_zero, d1, d1);

            __m256i a_sum01 = sq16_adds_epu32_avx2(acc0, acc1);
            __m256i cmp01 = _mm256_cmpgt_epi32(_mm256_xor_si256(a_sum01, v_bias256), v_cut256);
            if (_mm256_movemask_ps(_mm256_castsi256_ps(cmp01)) == 0xFF)
            {
                _mm256_storeu_si256((__m256i *)(clmembflag + b * 8), v_zero);
                continue;
            }
        }

        if (num_pairs >= 4)
        {
            __m256i d2 = _mm256_sub_epi16(
                _mm256_set1_epi32(sq16_load_pair32(cur_sq16, 2, dim)),
                _mm256_loadu_si256((const __m256i *)(blk_ptr + 2 * 8)));
            acc2 = _mm256_dpwssd_epi32(v_zero, d2, d2);

            __m256i d3 = _mm256_sub_epi16(
                _mm256_set1_epi32(sq16_load_pair32(cur_sq16, 3, dim)),
                _mm256_loadu_si256((const __m256i *)(blk_ptr + 3 * 8)));
            acc3 = _mm256_dpwssd_epi32(v_zero, d3, d3);
        }

        int j = 4;
        for (; j + 8 <= num_pairs; j += 8)
        {
            __m256i d0 = _mm256_sub_epi16(
                _mm256_set1_epi32(sq16_load_pair32(cur_sq16, j + 0, dim)),
                _mm256_loadu_si256((const __m256i *)(blk_ptr + (j + 0) * 8)));
            acc0 = sq16_adds_epu32_avx2(acc0, _mm256_dpwssd_epi32(v_zero, d0, d0));

            __m256i d1 = _mm256_sub_epi16(
                _mm256_set1_epi32(sq16_load_pair32(cur_sq16, j + 1, dim)),
                _mm256_loadu_si256((const __m256i *)(blk_ptr + (j + 1) * 8)));
            acc1 = sq16_adds_epu32_avx2(acc1, _mm256_dpwssd_epi32(v_zero, d1, d1));

            __m256i d2 = _mm256_sub_epi16(
                _mm256_set1_epi32(sq16_load_pair32(cur_sq16, j + 2, dim)),
                _mm256_loadu_si256((const __m256i *)(blk_ptr + (j + 2) * 8)));
            acc2 = sq16_adds_epu32_avx2(acc2, _mm256_dpwssd_epi32(v_zero, d2, d2));

            __m256i d3 = _mm256_sub_epi16(
                _mm256_set1_epi32(sq16_load_pair32(cur_sq16, j + 3, dim)),
                _mm256_loadu_si256((const __m256i *)(blk_ptr + (j + 3) * 8)));
            acc3 = sq16_adds_epu32_avx2(acc3, _mm256_dpwssd_epi32(v_zero, d3, d3));

            __m256i d4 = _mm256_sub_epi16(
                _mm256_set1_epi32(sq16_load_pair32(cur_sq16, j + 4, dim)),
                _mm256_loadu_si256((const __m256i *)(blk_ptr + (j + 4) * 8)));
            acc4 = sq16_adds_epu32_avx2(acc4, _mm256_dpwssd_epi32(v_zero, d4, d4));

            __m256i d5 = _mm256_sub_epi16(
                _mm256_set1_epi32(sq16_load_pair32(cur_sq16, j + 5, dim)),
                _mm256_loadu_si256((const __m256i *)(blk_ptr + (j + 5) * 8)));
            acc5 = sq16_adds_epu32_avx2(acc5, _mm256_dpwssd_epi32(v_zero, d5, d5));

            __m256i d6 = _mm256_sub_epi16(
                _mm256_set1_epi32(sq16_load_pair32(cur_sq16, j + 6, dim)),
                _mm256_loadu_si256((const __m256i *)(blk_ptr + (j + 6) * 8)));
            acc6 = sq16_adds_epu32_avx2(acc6, _mm256_dpwssd_epi32(v_zero, d6, d6));

            __m256i d7 = _mm256_sub_epi16(
                _mm256_set1_epi32(sq16_load_pair32(cur_sq16, j + 7, dim)),
                _mm256_loadu_si256((const __m256i *)(blk_ptr + (j + 7) * 8)));
            acc7 = sq16_adds_epu32_avx2(acc7, _mm256_dpwssd_epi32(v_zero, d7, d7));

            if ((j == 12 || j == 28 || j == 60 || j == 124 || j == 188) && j + 8 < num_pairs)
            {
                __m256i a_sum = sq16_adds_epu32_avx2(
                    sq16_adds_epu32_avx2(sq16_adds_epu32_avx2(acc0, acc1),
                                         sq16_adds_epu32_avx2(acc2, acc3)),
                    sq16_adds_epu32_avx2(sq16_adds_epu32_avx2(acc4, acc5),
                                         sq16_adds_epu32_avx2(acc6, acc7)));
                __m256i cmp = _mm256_cmpgt_epi32(_mm256_xor_si256(a_sum, v_bias256), v_cut256);
                if (_mm256_movemask_ps(_mm256_castsi256_ps(cmp)) == 0xFF)
                {
                    _mm256_storeu_si256((__m256i *)(clmembflag + b * 8), v_zero);
                    pruned = 1;
                    break;
                }
            }
        }

        if (!pruned)
        {
            for (; j < num_pairs; j++)
            {
                __m256i q_p = _mm256_set1_epi32(sq16_load_pair32(cur_sq16, j, dim));
                __m256i c_pair = _mm256_loadu_si256((const __m256i *)(blk_ptr + j * 8));
                __m256i diff = _mm256_sub_epi16(q_p, c_pair);
                acc0 = sq16_adds_epu32_avx2(acc0, _mm256_dpwssd_epi32(v_zero, diff, diff));
            }

            __m256i acc = sq16_adds_epu32_avx2(
                sq16_adds_epu32_avx2(sq16_adds_epu32_avx2(acc0, acc1),
                                     sq16_adds_epu32_avx2(acc2, acc3)),
                sq16_adds_epu32_avx2(sq16_adds_epu32_avx2(acc4, acc5),
                                     sq16_adds_epu32_avx2(acc6, acc7)));
            __m256i cmp = _mm256_cmpgt_epi32(_mm256_xor_si256(acc, v_bias256), v_cut256);
            int mask = _mm256_movemask_ps(_mm256_castsi256_ps(cmp));

            int base = b * 8;
            if (mask == 0xFF)
            {
                _mm256_storeu_si256((__m256i *)(clmembflag + base), v_zero);
            }
            else
            {
                for (int k = 0; k < 8; k++)
                {
                    clmembflag[base + k] = ((mask & (1 << k)) != 0) ? 0 : 1;
                }
            }
        }
    }

    for (int i = rem_start; i < num_clusters; i++)
    {
        const int16_t *ak_ptr = anchor_matrix + (size_t)i * dim;
        uint64_t total = 0;
        int rem_pruned = 0;
        for (long d = 0; d < dim; d += 16)
        {
            if (d + 16 <= dim)
            {
                __m256i qd = _mm256_loadu_si256((const __m256i *)(cur_sq16 + d));
                __m256i ad = _mm256_loadu_si256((const __m256i *)(ak_ptr + d));
                __m256i diff = _mm256_sub_epi16(qd, ad);
                total += sq16_reduce_add_epu32_avx2(_mm256_madd_epi16(diff, diff));
            }
            else
            {
                for (long rem = d; rem < dim; rem++)
                {
                    int32_t df = (int32_t)cur_sq16[rem] - (int32_t)ak_ptr[rem];
                    total += (uint64_t)(df * df);
                }
            }
            if (total > sq16_ssd_thresh)
            {
                rem_pruned = 1;
                break;
            }
        }
        clmembflag[i] = rem_pruned ? 0 : 1;
    }

    sq16_compact_active_clusters_avx2(clmembflag, active_clusters, num_clusters,
                                      out_num_active, out_pruned_count);
}
#endif // GRIC_HAVE_AVX2_TARGET

/**
 * sq16_filter_anchor_matrix_scalar() - Scalar fallback for anchor filtering.
 * @cur_sq16:         Query int16 array [dim].
 * @anchor_matrix:    Contiguous anchor matrix [num_clusters x dim].
 * @num_clusters:     Cluster count.
 * @dim:              Vector dimensionality.
 * @sq16_ssd_thresh:  Squared distance cutoff threshold.
 * @clmembflag:       Candidate flags array (0 = pruned).
 * @active_clusters:  Surviving cluster indices array.
 * @out_num_active:   Count of surviving clusters.
 * @out_pruned_count: Count of pruned clusters.
 */
static void sq16_filter_anchor_matrix_scalar(
    const int16_t *restrict cur_sq16,
    const int16_t *restrict anchor_matrix,
    const int32_t *restrict anchor_interleaved,
    int                     num_clusters,
    long                    dim,
    uint64_t                sq16_ssd_thresh,
    int           *restrict clmembflag,
    int           *restrict active_clusters,
    int           *restrict out_num_active,
    int           *restrict out_pruned_count)
{
    int num_active = 0;
    int pruned_count = 0;
    int num_pairs = (int)((dim + 1) / 2);
    size_t blk_stride = (size_t)num_pairs * 8;

    for (int i = 0; i < num_clusters; i++)
    {
        uint64_t total = 0;
        int pruned = 0;

        if (anchor_interleaved != NULL)
        {
            int b = i / 8;
            int k = i % 8;
            size_t blk_base = (size_t)b * blk_stride + (size_t)k;
            for (int j = 0; j < num_pairs; j++)
            {
                uint32_t pair = (uint32_t)anchor_interleaved[blk_base + (size_t)j * 8];
                int32_t c0 = (int32_t)(int16_t)(pair & 0xFFFF);
                int32_t c1 = (int32_t)(int16_t)(pair >> 16);
                int32_t diff0 = (int32_t)cur_sq16[2 * j] - c0;
                total += (uint64_t)(diff0 * diff0);
                if (2 * j + 1 < dim)
                {
                    int32_t diff1 = (int32_t)cur_sq16[2 * j + 1] - c1;
                    total += (uint64_t)(diff1 * diff1);
                }
                if (total > sq16_ssd_thresh)
                {
                    pruned = 1;
                    break;
                }
            }
        }
        else
        {
            const int16_t *a_ptr = anchor_matrix + (size_t)i * dim;
            for (long d = 0; d < dim; d++)
            {
                int32_t diff = (int32_t)cur_sq16[d] - (int32_t)a_ptr[d];
                total += (uint64_t)(diff * diff);
                if (total > sq16_ssd_thresh)
                {
                    pruned = 1;
                    break;
                }
            }
        }

        if (pruned)
        {
            clmembflag[i] = 0;
            pruned_count++;
        }
        else
        {
            clmembflag[i] = 1;
            active_clusters[num_active++] = i;
        }
    } // for (int i = 0; i < num_clusters; i++)

    *out_num_active = num_active;
    if (out_pruned_count)
    {
        *out_pruned_count = pruned_count;
    }
}

/**
 * sq16_filter_anchor_matrix() - Bulk filter cluster anchors using SQ16 lower bounds.
 * @cur_sq16:           Query int16 array [dim].
 * @anchor_matrix:      Contiguous anchor matrix [num_clusters x dim].
 * @anchor_interleaved: Interleaved anchor matrix [num_blocks x num_pairs x 8].
 * @num_clusters:       Cluster count.
 * @dim:                Vector dimensionality.
 * @sq16_ssd_thresh:    Squared distance cutoff threshold.
 * @clmembflag:         Candidate flags array (0 = pruned).
 * @active_clusters:    Surviving cluster indices array.
 * @out_num_active:     Count of surviving clusters.
 * @out_pruned_count:   Count of pruned clusters.
 */
void sq16_filter_anchor_matrix(
    const int16_t *restrict cur_sq16,
    const int16_t *restrict anchor_matrix,
    const int32_t *restrict anchor_interleaved,
    int                     num_clusters,
    long                    dim,
    uint64_t                sq16_ssd_thresh,
    int           *restrict clmembflag,
    int           *restrict active_clusters,
    int           *restrict out_num_active,
    int           *restrict out_pruned_count)
{
    if (num_clusters <= 0 || cur_sq16 == NULL || anchor_matrix == NULL)
    {
        if (out_num_active)
        {
            *out_num_active = 0;
        }
        if (out_pruned_count)
        {
            *out_pruned_count = 0;
        }
        return;
    }

#if GRIC_HAVE_AVX512_TARGET
    if (gric_get_simd_level() >= GRIC_SIMD_AVX512)
    {
        sq16_filter_anchor_matrix_avx512(cur_sq16, anchor_matrix, anchor_interleaved,
                                         num_clusters, dim, sq16_ssd_thresh,
                                         clmembflag, active_clusters,
                                         out_num_active, out_pruned_count);
        return;
    }
#endif

#if GRIC_HAVE_AVX2_TARGET
    if (gric_has_avx_vnni() && dim >= 16)
    {
        sq16_filter_anchor_matrix_avx_vnni(cur_sq16, anchor_matrix, anchor_interleaved,
                                           num_clusters, dim, sq16_ssd_thresh,
                                           clmembflag, active_clusters,
                                           out_num_active, out_pruned_count);
        return;
    }

    if (gric_get_simd_level() >= GRIC_SIMD_AVX2 && dim >= 16)
    {
        sq16_filter_anchor_matrix_avx2(cur_sq16, anchor_matrix, anchor_interleaved,
                                       num_clusters, dim, sq16_ssd_thresh,
                                       clmembflag, active_clusters,
                                       out_num_active, out_pruned_count);
        return;
    }
#endif

    sq16_filter_anchor_matrix_scalar(cur_sq16, anchor_matrix, anchor_interleaved,
                                     num_clusters, dim, sq16_ssd_thresh,
                                     clmembflag, active_clusters,
                                     out_num_active, out_pruned_count);
}


