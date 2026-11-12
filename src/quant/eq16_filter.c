/**
 * @file eq16_filter.c
 * @brief High-throughput anchor matrix filtering and interleaving for EQ16.
 */

#include "eq16_quant.h"
#include "scalar_quant.h"
#include "gric_omp.h"
#include "gric_simd.h"
#if !defined(__CUDACC__) && \
    (defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86))
#include <immintrin.h>
#endif
#include <math.h>
#include <string.h>
#include <stdio.h>

int eq16_batch_filter_candidates(
    const int16_t *restrict        q_eq16,
    const int16_t *const *restrict anchor_ptrs,
    const int                     *candidate_indices,
    int                            num_candidates,
    double                         cutoff_dist,
    const EQ16Params              *params,
    int *restrict                  clmembflag)
{
    if (num_candidates <= 0)
    {
        return 0;
    }

    double raw_thresh = (cutoff_dist + 2.0 * (double)params->err_radius) /
                        ((double)params->scale * 0.5);
    if (raw_thresh <= 0.0)
    {
        return 0;
    }

    uint64_t ssd_thresh = (uint64_t)(raw_thresh * raw_thresh);
    long dim = params->dim;
    int pruned_count = 0;
    int b_count = num_candidates / 4;

    for (int b = 0; b < b_count; b++)
    {
        int idx = b * 4;
        const int16_t *batch_anchors[4] = {
            anchor_ptrs[idx + 0],
            anchor_ptrs[idx + 1],
            anchor_ptrs[idx + 2],
            anchor_ptrs[idx + 3]
        };
        uint64_t sq_dists[4];

        eq16_dist_squared_batch_1x4_i16(q_eq16, batch_anchors, sq_dists, dim);

        for (int k = 0; k < 4; k++)
        {
            if (sq_dists[k] > ssd_thresh)
            {
                int cl_id = candidate_indices[idx + k];
                clmembflag[cl_id] = 0;
                pruned_count++;
            }
        }
    }

    for (int i = b_count * 4; i < num_candidates; i++)
    {
        uint64_t ssd = eq16_dist_squared_cutoff_i16(
            q_eq16, anchor_ptrs[i], dim, ssd_thresh
        );
        if (ssd > ssd_thresh)
        {
            int cl_id = candidate_indices[i];
            clmembflag[cl_id] = 0;
            pruned_count++;
        }
    }

    return pruned_count;
}

/**
 * eq16_set_anchor_interleaved() - Set coordinates into Block-8 interleaved format.
 * @matrix_interleaved: Interleaved buffer [num_blocks x num_pairs x 8].
 * @cl_idx:             Cluster index.
 * @anchor_coords:      Pointer to cluster's int16_t coordinates [dim].
 * @dim:                Dimension count.
 */
void eq16_set_anchor_interleaved(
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
        uint16_t v0 = (uint16_t)anchor_coords[2 * j];
        uint16_t v1 = (2 * j + 1 < (size_t)dim)
                      ? (uint16_t)anchor_coords[2 * j + 1]
                      : 0;
        matrix_interleaved[base + j * 8] =
            (int32_t)(((uint32_t)v1 << 16) | (uint32_t)v0);
    }
}

/**
 * eq16_rebuild_anchor_interleaved() - Rebuild Block-8 interleaved buffer.
 * @matrix_interleaved: Interleaved buffer [num_blocks x num_pairs x 8].
 * @anchor_matrix:      Row-major anchor matrix [num_clusters x dim].
 * @num_clusters:       Number of clusters.
 * @dim:                Dimension of each cluster anchor.
 */
void eq16_rebuild_anchor_interleaved(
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
        eq16_set_anchor_interleaved(
            matrix_interleaved,
            c,
            anchor_matrix + (size_t)c * (size_t)dim,
            dim
        );
    }
}

/**
 * eq16_set_anchor_adc_interleaved() - Set coordinates into Block-16 interleaved float format.
 * @matrix_adc_interleaved: Interleaved float buffer [num_blocks x dim x 16].
 * @cl_idx:                 Cluster index.
 * @anchor_coords:          Pointer to cluster's int16_t coordinates [dim].
 * @dim:                    Dimension count.
 */
void eq16_set_anchor_adc_interleaved(
    float         *restrict matrix_adc_interleaved,
    int                     cl_idx,
    const int16_t *restrict anchor_coords,
    long                    dim)
{
    if (matrix_adc_interleaved == NULL || anchor_coords == NULL || dim <= 0)
    {
        return;
    }

    int b = cl_idx / 16;
    int k = cl_idx % 16;
    size_t base = (size_t)b * ((size_t)dim * 16) + (size_t)k;

    for (long d = 0; d < dim; d++)
    {
        matrix_adc_interleaved[base + (size_t)d * 16] = (float)anchor_coords[d];
    }
}

/**
 * eq16_rebuild_anchor_adc_interleaved() - Rebuild Block-16 interleaved float buffer.
 * @matrix_adc_interleaved: Interleaved float buffer [num_blocks x dim x 16].
 * @anchor_matrix:          Row-major anchor matrix [num_clusters x dim].
 * @num_clusters:           Number of clusters.
 * @dim:                    Dimension of each cluster anchor.
 */
void eq16_rebuild_anchor_adc_interleaved(
    float         *restrict matrix_adc_interleaved,
    const int16_t *restrict anchor_matrix,
    int                     num_clusters,
    long                    dim)
{
    if (matrix_adc_interleaved == NULL || anchor_matrix == NULL ||
        num_clusters <= 0 || dim <= 0)
    {
        return;
    }

    size_t num_blocks = ((size_t)num_clusters + 15) / 16;
    size_t total_elements = num_blocks * (size_t)dim * 16;
    memset(matrix_adc_interleaved, 0, total_elements * sizeof(float));

    for (int c = 0; c < num_clusters; c++)
    {
        eq16_set_anchor_adc_interleaved(
            matrix_adc_interleaved,
            c,
            anchor_matrix + (size_t)c * (size_t)dim,
            dim
        );
    }
}

/**
 * eq16_filter_anchor_matrix_scalar() - Scalar fallback for anchor matrix filtering.
 */
static void eq16_filter_anchor_matrix_scalar(
    const int16_t *restrict cur_eq16,
    const int16_t *restrict anchor_matrix,
    int                     num_clusters,
    long                    dim,
    uint64_t                eq16_ssd_thresh,
    int           *restrict clmembflag,
    int           *restrict active_clusters,
    int           *restrict out_num_active,
    long          *restrict out_pruned_count)
{
    int next_active_count = 0;
    long pruned_this_step = 0;

    for (int idx = 0; idx < num_clusters; idx++)
    {
        int c = active_clusters ? active_clusters[idx] : idx;
        if (!clmembflag[c])
        {
            continue;
        }

        const int16_t *anchor_ptr = anchor_matrix + (size_t)c * (size_t)dim;
        uint64_t ssd = eq16_dist_squared_cutoff_i16(
            cur_eq16, anchor_ptr, dim, eq16_ssd_thresh
        );

        if (ssd > eq16_ssd_thresh)
        {
            clmembflag[c] = 0;
            pruned_this_step++;
        }
        else if (active_clusters)
        {
            active_clusters[next_active_count++] = c;
        }
    }

    if (out_num_active && active_clusters)
    {
        *out_num_active = next_active_count;
    }
    if (out_pruned_count)
    {
        *out_pruned_count += pruned_this_step;
    }
}

/**
 * eq16_load_pair32() - Safely pack a pair of int16 coordinates without aliasing UB.
 */
static inline int32_t eq16_load_pair32(
    const int16_t *restrict cur_eq16,
    int                     j,
    long                    dim)
{
    if (2L * (long)j + 1L < dim)
    {
        int32_t pair32 = 0;
        memcpy(&pair32, &cur_eq16[2 * j], sizeof(int32_t));
        return pair32;
    }
    return (int32_t)(uint16_t)cur_eq16[2 * j];
}

#if GRIC_HAVE_AVX2_TARGET
GRIC_TARGET_AVX2
static inline __m256i eq16_adds_epu32_avx2(
    __m256i a,
    __m256i b)
{
    __m256i max_b = _mm256_xor_si256(a, _mm256_set1_epi32(-1));
    return _mm256_add_epi32(a, _mm256_min_epu32(b, max_b));
}

GRIC_TARGET_AVX2
static inline __m256i eq16_step_avx2(
    const int16_t *restrict cur_eq16,
    const int32_t *restrict blk_ptr,
    int                     j,
    long                    dim,
    __m256i                 v_min_clamp)
{
    __m256i qp = _mm256_set1_epi32(eq16_load_pair32(cur_eq16, j, dim));
    __m256i c = _mm256_loadu_si256((const __m256i *)(blk_ptr + (size_t)j * 8));
    __m256i df = _mm256_max_epi16(_mm256_subs_epi16(qp, c), v_min_clamp);
    return _mm256_madd_epi16(df, df);
}

GRIC_TARGET_AVX_VNNI
static inline __m256i eq16_step_avx_vnni(
    const int16_t *restrict cur_eq16,
    const int32_t *restrict blk_ptr,
    int                     j,
    long                    dim,
    __m256i                 v_min_clamp)
{
    __m256i qp = _mm256_set1_epi32(eq16_load_pair32(cur_eq16, j, dim));
    __m256i c = _mm256_loadu_si256((const __m256i *)(blk_ptr + (size_t)j * 8));
    __m256i df = _mm256_max_epi16(_mm256_subs_epi16(qp, c), v_min_clamp);
    return _mm256_dpwssd_epi32(_mm256_setzero_si256(), df, df);
}

/**
 * eq16_compact_active_clusters_avx2() - Vectorized gather of surviving cluster indices.
 */
GRIC_TARGET_AVX2
static inline void eq16_compact_active_clusters_avx2(
    int  *restrict clmembflag,
    int  *restrict active_clusters,
    int            num_clusters,
    int  *restrict out_num_active,
    long *restrict out_pruned_count)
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
                if (active_clusters)
                {
                    active_clusters[num_active] = i + k;
                }
                num_active++;
            }
        }
    }
    for (; i < num_clusters; i++)
    {
        if (clmembflag[i])
        {
            if (active_clusters)
            {
                active_clusters[num_active] = i;
            }
            num_active++;
        }
    }
    if (out_num_active)
    {
        *out_num_active = num_active;
    }
    if (out_pruned_count)
    {
        *out_pruned_count += (long)(num_clusters - num_active);
    }
}

#ifdef EQ16_PROFILE_CHECKPOINTS
static uint64_t g_eq16_exit_pairs[512] = {0};
static uint64_t g_eq16_exit_none = 0;
#endif

/**
 * eq16_filter_anchor_matrix_avx2() - AVX2 kernel for anchor filtering.
 */
GRIC_TARGET_AVX2
static void eq16_filter_anchor_matrix_avx2(
    const int16_t *restrict cur_eq16,
    const int16_t *restrict anchor_matrix,
    const int32_t *restrict anchor_interleaved,
    int                     num_clusters,
    long                    dim,
    uint64_t                eq16_ssd_thresh,
    int           *restrict clmembflag,
    int           *restrict active_clusters,
    int           *restrict out_num_active,
    long          *restrict out_pruned_count)
{
    if (dim < 16 || anchor_interleaved == NULL || eq16_ssd_thresh >= 0xFFFFFFFFULL)
    {
        eq16_filter_anchor_matrix_scalar(cur_eq16, anchor_matrix, num_clusters, dim,
                                         eq16_ssd_thresh, clmembflag, active_clusters,
                                         out_num_active, out_pruned_count);
        return;
    }

    uint32_t thresh32 = (uint32_t)eq16_ssd_thresh;
    __m256i v_bias256 = _mm256_set1_epi32((int32_t)0x80000000U);
    __m256i v_cut256 = _mm256_set1_epi32((int32_t)(thresh32 ^ 0x80000000U));
    __m256i v_min_clamp = _mm256_set1_epi16(-32767);

    int num_pairs = (int)((dim + 1) / 2);
    int num_full_pairs = (int)(dim / 2);
    int num_blocks = num_clusters / 8;
    int rem_start = num_blocks * 8;
    size_t blk_stride = (size_t)num_pairs * 8;

#if defined(_OPENMP)
#pragma omp parallel for schedule(guided, 8) if((long)num_clusters * dim >= GRIC_OMP_MIN_WORK)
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
            acc0 = eq16_step_avx2(cur_eq16, blk_ptr, 0, dim, v_min_clamp);
            acc1 = eq16_step_avx2(cur_eq16, blk_ptr, 1, dim, v_min_clamp);

            __m256i a_sum01 = eq16_adds_epu32_avx2(acc0, acc1);
            __m256i cmp01 = _mm256_cmpgt_epi32(_mm256_xor_si256(a_sum01, v_bias256), v_cut256);
            if (_mm256_movemask_ps(_mm256_castsi256_ps(cmp01)) == 0xFF)
            {
                _mm256_storeu_si256((__m256i *)(clmembflag + b * 8), _mm256_setzero_si256());
#ifdef EQ16_PROFILE_CHECKPOINTS
                __atomic_fetch_add(&g_eq16_exit_pairs[2], 1ULL, __ATOMIC_RELAXED);
#endif
                continue;
            }
        }

        if (num_pairs >= 4)
        {
            acc2 = eq16_step_avx2(cur_eq16, blk_ptr, 2, dim, v_min_clamp);
            acc3 = eq16_step_avx2(cur_eq16, blk_ptr, 3, dim, v_min_clamp);

            __m256i a_sum03 = eq16_adds_epu32_avx2(
                eq16_adds_epu32_avx2(acc0, acc1), eq16_adds_epu32_avx2(acc2, acc3));
            __m256i cmp03 = _mm256_cmpgt_epi32(_mm256_xor_si256(a_sum03, v_bias256), v_cut256);
            if (_mm256_movemask_ps(_mm256_castsi256_ps(cmp03)) == 0xFF)
            {
                _mm256_storeu_si256((__m256i *)(clmembflag + b * 8), _mm256_setzero_si256());
#ifdef EQ16_PROFILE_CHECKPOINTS
                __atomic_fetch_add(&g_eq16_exit_pairs[4], 1ULL, __ATOMIC_RELAXED);
#endif
                continue;
            }
        }

        int j = 4;
        for (; j + 4 <= num_full_pairs; j += 4)
        {
            acc0 = eq16_adds_epu32_avx2(
                acc0, eq16_step_avx2(cur_eq16, blk_ptr, j + 0, dim, v_min_clamp));
            acc1 = eq16_adds_epu32_avx2(
                acc1, eq16_step_avx2(cur_eq16, blk_ptr, j + 1, dim, v_min_clamp));
            acc2 = eq16_adds_epu32_avx2(
                acc2, eq16_step_avx2(cur_eq16, blk_ptr, j + 2, dim, v_min_clamp));
            acc3 = eq16_adds_epu32_avx2(
                acc3, eq16_step_avx2(cur_eq16, blk_ptr, j + 3, dim, v_min_clamp));

            if ((j == 4 || j == 8 || j == 20 || (j & 15) == 12) && j + 4 < num_pairs)
            {
                __m256i a_sum = eq16_adds_epu32_avx2(
                    eq16_adds_epu32_avx2(acc0, acc1), eq16_adds_epu32_avx2(acc2, acc3));
                __m256i cmp = _mm256_cmpgt_epi32(_mm256_xor_si256(a_sum, v_bias256), v_cut256);
                if (_mm256_movemask_ps(_mm256_castsi256_ps(cmp)) == 0xFF)
                {
                    _mm256_storeu_si256((__m256i *)(clmembflag + b * 8), _mm256_setzero_si256());
                    pruned = 1;
#ifdef EQ16_PROFILE_CHECKPOINTS
                    if (j + 4 < 512)
                    {
                        __atomic_fetch_add(&g_eq16_exit_pairs[j + 4], 1ULL, __ATOMIC_RELAXED);
                    }
#endif
                    break;
                }
            }
        } // for (; j + 4 <= num_full_pairs; j += 4)

        if (!pruned)
        {
#ifdef EQ16_PROFILE_CHECKPOINTS
            __atomic_fetch_add(&g_eq16_exit_none, 1ULL, __ATOMIC_RELAXED);
#endif
            for (; j < num_pairs; j++)
            {
                acc0 = eq16_adds_epu32_avx2(
                    acc0, eq16_step_avx2(cur_eq16, blk_ptr, j, dim, v_min_clamp));
            }

            __m256i acc = eq16_adds_epu32_avx2(
                eq16_adds_epu32_avx2(acc0, acc1), eq16_adds_epu32_avx2(acc2, acc3));
            __m256i cmp = _mm256_cmpgt_epi32(_mm256_xor_si256(acc, v_bias256), v_cut256);
            __m256i flags = _mm256_andnot_si256(cmp, _mm256_set1_epi32(1));
            _mm256_storeu_si256((__m256i *)(clmembflag + b * 8), flags);
        } // if (!pruned)
    } // for (int b = 0; b < num_blocks; b++)

    for (int i = rem_start; i < num_clusters; i++)
    {
        const int16_t *ak_ptr = anchor_matrix + (size_t)i * (size_t)dim;
        uint64_t ssd = eq16_dist_squared_cutoff_i16(cur_eq16, ak_ptr, dim, eq16_ssd_thresh);
        clmembflag[i] = (ssd > eq16_ssd_thresh) ? 0 : 1;
    }

    eq16_compact_active_clusters_avx2(clmembflag, active_clusters, num_clusters,
                                      out_num_active, out_pruned_count);
}

/**
 * eq16_filter_anchor_matrix_avx_vnni() - AVX-VNNI kernel for anchor filtering.
 */
GRIC_TARGET_AVX_VNNI
static void eq16_filter_anchor_matrix_avx_vnni(
    const int16_t *restrict cur_eq16,
    const int16_t *restrict anchor_matrix,
    const int32_t *restrict anchor_interleaved,
    int                     num_clusters,
    long                    dim,
    uint64_t                eq16_ssd_thresh,
    int           *restrict clmembflag,
    int           *restrict active_clusters,
    int           *restrict out_num_active,
    long          *restrict out_pruned_count)
{
    if (dim < 16 || anchor_interleaved == NULL || eq16_ssd_thresh >= 0xFFFFFFFFULL)
    {
        eq16_filter_anchor_matrix_scalar(cur_eq16, anchor_matrix, num_clusters, dim,
                                         eq16_ssd_thresh, clmembflag, active_clusters,
                                         out_num_active, out_pruned_count);
        return;
    }

    uint32_t thresh32 = (uint32_t)eq16_ssd_thresh;
    __m256i v_bias256 = _mm256_set1_epi32((int32_t)0x80000000U);
    __m256i v_cut256 = _mm256_set1_epi32((int32_t)(thresh32 ^ 0x80000000U));
    __m256i v_min_clamp = _mm256_set1_epi16(-32767);

    int num_pairs = (int)((dim + 1) / 2);
    int num_full_pairs = (int)(dim / 2);
    int num_blocks = num_clusters / 8;
    int rem_start = num_blocks * 8;
    size_t blk_stride = (size_t)num_pairs * 8;

#if defined(_OPENMP)
#pragma omp parallel for schedule(guided, 8) if((long)num_clusters * dim >= GRIC_OMP_MIN_WORK)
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
        __m256i acc4 = _mm256_setzero_si256();
        __m256i acc5 = _mm256_setzero_si256();
        __m256i acc6 = _mm256_setzero_si256();
        __m256i acc7 = _mm256_setzero_si256();
        int pruned = 0;

        if (num_pairs >= 2)
        {
            acc0 = eq16_step_avx_vnni(cur_eq16, blk_ptr, 0, dim, v_min_clamp);
            acc1 = eq16_step_avx_vnni(cur_eq16, blk_ptr, 1, dim, v_min_clamp);

            __m256i a_sum01 = eq16_adds_epu32_avx2(acc0, acc1);
            __m256i cmp01 = _mm256_cmpgt_epi32(_mm256_xor_si256(a_sum01, v_bias256), v_cut256);
            if (_mm256_movemask_ps(_mm256_castsi256_ps(cmp01)) == 0xFF)
            {
                _mm256_storeu_si256((__m256i *)(clmembflag + b * 8), _mm256_setzero_si256());
#ifdef EQ16_PROFILE_CHECKPOINTS
                __atomic_fetch_add(&g_eq16_exit_pairs[2], 1ULL, __ATOMIC_RELAXED);
#endif
                continue;
            }
        }

        if (num_pairs >= 4)
        {
            acc2 = eq16_step_avx_vnni(cur_eq16, blk_ptr, 2, dim, v_min_clamp);
            acc3 = eq16_step_avx_vnni(cur_eq16, blk_ptr, 3, dim, v_min_clamp);

            __m256i a_sum03 = eq16_adds_epu32_avx2(
                eq16_adds_epu32_avx2(acc0, acc1), eq16_adds_epu32_avx2(acc2, acc3));
            __m256i cmp03 = _mm256_cmpgt_epi32(_mm256_xor_si256(a_sum03, v_bias256), v_cut256);
            if (_mm256_movemask_ps(_mm256_castsi256_ps(cmp03)) == 0xFF)
            {
                _mm256_storeu_si256((__m256i *)(clmembflag + b * 8), _mm256_setzero_si256());
#ifdef EQ16_PROFILE_CHECKPOINTS
                __atomic_fetch_add(&g_eq16_exit_pairs[4], 1ULL, __ATOMIC_RELAXED);
#endif
                continue;
            }
        }

        int j = 4;
        for (; j + 8 <= num_full_pairs; j += 8)
        {
            acc0 = eq16_adds_epu32_avx2(
                acc0, eq16_step_avx_vnni(cur_eq16, blk_ptr, j + 0, dim, v_min_clamp));
            acc1 = eq16_adds_epu32_avx2(
                acc1, eq16_step_avx_vnni(cur_eq16, blk_ptr, j + 1, dim, v_min_clamp));
            acc2 = eq16_adds_epu32_avx2(
                acc2, eq16_step_avx_vnni(cur_eq16, blk_ptr, j + 2, dim, v_min_clamp));
            acc3 = eq16_adds_epu32_avx2(
                acc3, eq16_step_avx_vnni(cur_eq16, blk_ptr, j + 3, dim, v_min_clamp));
            acc4 = eq16_adds_epu32_avx2(
                acc4, eq16_step_avx_vnni(cur_eq16, blk_ptr, j + 4, dim, v_min_clamp));
            acc5 = eq16_adds_epu32_avx2(
                acc5, eq16_step_avx_vnni(cur_eq16, blk_ptr, j + 5, dim, v_min_clamp));
            acc6 = eq16_adds_epu32_avx2(
                acc6, eq16_step_avx_vnni(cur_eq16, blk_ptr, j + 6, dim, v_min_clamp));
            acc7 = eq16_adds_epu32_avx2(
                acc7, eq16_step_avx_vnni(cur_eq16, blk_ptr, j + 7, dim, v_min_clamp));

            if ((j == 4 || (j & 15) == 12) && j + 8 < num_pairs)
            {
                __m256i a_sum = eq16_adds_epu32_avx2(
                    eq16_adds_epu32_avx2(eq16_adds_epu32_avx2(acc0, acc1),
                                         eq16_adds_epu32_avx2(acc2, acc3)),
                    eq16_adds_epu32_avx2(eq16_adds_epu32_avx2(acc4, acc5),
                                         eq16_adds_epu32_avx2(acc6, acc7)));
                __m256i cmp = _mm256_cmpgt_epi32(_mm256_xor_si256(a_sum, v_bias256), v_cut256);
                if (_mm256_movemask_ps(_mm256_castsi256_ps(cmp)) == 0xFF)
                {
                    _mm256_storeu_si256((__m256i *)(clmembflag + b * 8), _mm256_setzero_si256());
                    pruned = 1;
#ifdef EQ16_PROFILE_CHECKPOINTS
                    if (j + 8 < 512)
                    {
                        __atomic_fetch_add(&g_eq16_exit_pairs[j + 8], 1ULL, __ATOMIC_RELAXED);
                    }
#endif
                    break;
                }
            }
        } // for (; j + 8 <= num_full_pairs; j += 8)

        if (!pruned && j + 4 <= num_full_pairs)
        {
            acc0 = eq16_adds_epu32_avx2(
                acc0, eq16_step_avx_vnni(cur_eq16, blk_ptr, j + 0, dim, v_min_clamp));
            acc1 = eq16_adds_epu32_avx2(
                acc1, eq16_step_avx_vnni(cur_eq16, blk_ptr, j + 1, dim, v_min_clamp));
            acc2 = eq16_adds_epu32_avx2(
                acc2, eq16_step_avx_vnni(cur_eq16, blk_ptr, j + 2, dim, v_min_clamp));
            acc3 = eq16_adds_epu32_avx2(
                acc3, eq16_step_avx_vnni(cur_eq16, blk_ptr, j + 3, dim, v_min_clamp));
            j += 4;
        }

        if (!pruned)
        {
#ifdef EQ16_PROFILE_CHECKPOINTS
            __atomic_fetch_add(&g_eq16_exit_none, 1ULL, __ATOMIC_RELAXED);
#endif
            for (; j < num_pairs; j++)
            {
                acc0 = eq16_adds_epu32_avx2(
                    acc0, eq16_step_avx_vnni(cur_eq16, blk_ptr, j, dim, v_min_clamp));
            }

            __m256i acc = eq16_adds_epu32_avx2(
                eq16_adds_epu32_avx2(eq16_adds_epu32_avx2(acc0, acc1),
                                     eq16_adds_epu32_avx2(acc2, acc3)),
                eq16_adds_epu32_avx2(eq16_adds_epu32_avx2(acc4, acc5),
                                     eq16_adds_epu32_avx2(acc6, acc7)));
            __m256i cmp = _mm256_cmpgt_epi32(_mm256_xor_si256(acc, v_bias256), v_cut256);
            __m256i flags = _mm256_andnot_si256(cmp, _mm256_set1_epi32(1));
            _mm256_storeu_si256((__m256i *)(clmembflag + b * 8), flags);
        } // if (!pruned)
    } // for (int b = 0; b < num_blocks; b++)

    for (int i = rem_start; i < num_clusters; i++)
    {
        const int16_t *ak_ptr = anchor_matrix + (size_t)i * (size_t)dim;
        uint64_t ssd = eq16_dist_squared_cutoff_i16(cur_eq16, ak_ptr, dim, eq16_ssd_thresh);
        clmembflag[i] = (ssd > eq16_ssd_thresh) ? 0 : 1;
    }

    eq16_compact_active_clusters_avx2(clmembflag, active_clusters, num_clusters,
                                      out_num_active, out_pruned_count);
}
#endif // GRIC_HAVE_AVX2_TARGET

#if GRIC_HAVE_AVX512_TARGET
GRIC_TARGET_AVX512
static inline __m512i eq16_adds_epu32_avx512(
    __m512i a,
    __m512i b)
{
    __m512i max_b = _mm512_xor_si512(a, _mm512_set1_epi32(-1));
    return _mm512_add_epi32(a, _mm512_min_epu32(b, max_b));
}

GRIC_TARGET_AVX512
static inline __m512i eq16_step_avx512(
    const int16_t *restrict cur_eq16,
    const int32_t *restrict blk0,
    const int32_t *restrict blk1,
    int                     j,
    long                    dim,
    __m512i                 v_min_clamp512)
{
    __m512i qp = _mm512_set1_epi32(eq16_load_pair32(cur_eq16, j, dim));
    __m256i c0 = _mm256_loadu_si256((const __m256i *)(blk0 + (size_t)j * 8));
    __m256i c1 = _mm256_loadu_si256((const __m256i *)(blk1 + (size_t)j * 8));
    __m512i c = _mm512_inserti64x4(_mm512_castsi256_si512(c0), c1, 1);
    __m512i df = _mm512_max_epi16(_mm512_subs_epi16(qp, c), v_min_clamp512);
    return _mm512_madd_epi16(df, df);
}

/**
 * eq16_filter_anchor_matrix_avx512() - AVX-512 kernel for anchor filtering.
 */
GRIC_TARGET_AVX512
static void eq16_filter_anchor_matrix_avx512(
    const int16_t *restrict cur_eq16,
    const int16_t *restrict anchor_matrix,
    const int32_t *restrict anchor_interleaved,
    int                     num_clusters,
    long                    dim,
    uint64_t                eq16_ssd_thresh,
    int           *restrict clmembflag,
    int           *restrict active_clusters,
    int           *restrict out_num_active,
    long          *restrict out_pruned_count)
{
    if (dim < 16 || anchor_interleaved == NULL || eq16_ssd_thresh >= 0xFFFFFFFFULL)
    {
        eq16_filter_anchor_matrix_scalar(cur_eq16, anchor_matrix, num_clusters, dim,
                                         eq16_ssd_thresh, clmembflag, active_clusters,
                                         out_num_active, out_pruned_count);
        return;
    }

    uint32_t thresh32 = (uint32_t)eq16_ssd_thresh;
    int num_pairs = (int)((dim + 1) / 2);
    int num_full_pairs = (int)(dim / 2);
    int num_blocks = num_clusters / 8;
    int num_sb = num_blocks / 2;
    size_t blk_stride = (size_t)num_pairs * 8;
    __m512i v_cut512 = _mm512_set1_epi32((int32_t)thresh32);
    __m512i v_min_clamp512 = _mm512_set1_epi16(-32767);

#if defined(_OPENMP)
#pragma omp parallel for schedule(guided, 4) if(num_sb >= 8)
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

        if (num_pairs >= 2)
        {
            acc0 = eq16_step_avx512(cur_eq16, blk0, blk1, 0, dim, v_min_clamp512);
            acc1 = eq16_step_avx512(cur_eq16, blk0, blk1, 1, dim, v_min_clamp512);

            __m512i a_sum01 = eq16_adds_epu32_avx512(acc0, acc1);
            if (_mm512_cmpgt_epu32_mask(a_sum01, v_cut512) == 0xFFFF)
            {
                _mm512_storeu_si512((void *)(clmembflag + sb * 16), _mm512_setzero_si512());
                continue;
            }
        }

        if (num_pairs >= 4)
        {
            acc2 = eq16_step_avx512(cur_eq16, blk0, blk1, 2, dim, v_min_clamp512);
            acc3 = eq16_step_avx512(cur_eq16, blk0, blk1, 3, dim, v_min_clamp512);

            __m512i a_sum03 = eq16_adds_epu32_avx512(
                eq16_adds_epu32_avx512(acc0, acc1), eq16_adds_epu32_avx512(acc2, acc3));
            if (_mm512_cmpgt_epu32_mask(a_sum03, v_cut512) == 0xFFFF)
            {
                _mm512_storeu_si512((void *)(clmembflag + sb * 16), _mm512_setzero_si512());
                continue;
            }
        }

        int j = 4;
        for (; j + 4 <= num_full_pairs; j += 4)
        {
            acc0 = eq16_adds_epu32_avx512(
                acc0, eq16_step_avx512(cur_eq16, blk0, blk1, j + 0, dim, v_min_clamp512));
            acc1 = eq16_adds_epu32_avx512(
                acc1, eq16_step_avx512(cur_eq16, blk0, blk1, j + 1, dim, v_min_clamp512));
            acc2 = eq16_adds_epu32_avx512(
                acc2, eq16_step_avx512(cur_eq16, blk0, blk1, j + 2, dim, v_min_clamp512));
            acc3 = eq16_adds_epu32_avx512(
                acc3, eq16_step_avx512(cur_eq16, blk0, blk1, j + 3, dim, v_min_clamp512));

            if ((j == 4 || j == 8 || j == 20 || (j & 15) == 12) && j + 4 < num_pairs)
            {
                __m512i a_sum = eq16_adds_epu32_avx512(
                    eq16_adds_epu32_avx512(acc0, acc1), eq16_adds_epu32_avx512(acc2, acc3));
                if (_mm512_cmpgt_epu32_mask(a_sum, v_cut512) == 0xFFFF)
                {
                    _mm512_storeu_si512((void *)(clmembflag + sb * 16), _mm512_setzero_si512());
                    pruned = 1;
                    break;
                }
            }
        } // for (; j + 4 <= num_full_pairs; j += 4)

        if (!pruned)
        {
            for (; j < num_pairs; j++)
            {
                acc0 = eq16_adds_epu32_avx512(
                    acc0, eq16_step_avx512(cur_eq16, blk0, blk1, j, dim, v_min_clamp512));
            }

            __m512i acc = eq16_adds_epu32_avx512(
                eq16_adds_epu32_avx512(acc0, acc1), eq16_adds_epu32_avx512(acc2, acc3));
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
        } // if (!pruned)
    } // for (int sb = 0; sb < num_sb; sb++)

    int evaluated = num_sb * 16;
    for (int i = evaluated; i < num_clusters; i++)
    {
        const int16_t *ak_ptr = anchor_matrix + (size_t)i * (size_t)dim;
        uint64_t ssd = eq16_dist_squared_cutoff_i16(cur_eq16, ak_ptr, dim, eq16_ssd_thresh);
        clmembflag[i] = (ssd > eq16_ssd_thresh) ? 0 : 1;
    }

    eq16_compact_active_clusters_avx2(clmembflag, active_clusters, num_clusters,
                                      out_num_active, out_pruned_count);
}
#endif // GRIC_HAVE_AVX512_TARGET

/**
 * eq16_filter_anchor_matrix() - Filter contiguous cluster anchors using EQ16 lower bounds.
 */
void eq16_filter_anchor_matrix(
    const int16_t *restrict cur_eq16,
    const int16_t *restrict anchor_matrix,
    const int32_t *restrict anchor_interleaved,
    int                     num_clusters,
    long                    dim,
    uint64_t                eq16_ssd_thresh,
    int           *restrict clmembflag,
    int           *restrict active_clusters,
    int           *restrict out_num_active,
    long          *restrict out_pruned_count)
{
    if (num_clusters <= 0)
    {
        if (out_num_active)
        {
            *out_num_active = 0;
        }
        return;
    }
    (void)anchor_interleaved;
#if GRIC_HAVE_AVX512_TARGET
    if (anchor_interleaved != NULL &&
        gric_get_simd_level() >= GRIC_SIMD_AVX512 &&
        dim >= 16)
    {
        eq16_filter_anchor_matrix_avx512(cur_eq16, anchor_matrix, anchor_interleaved,
                                         num_clusters, dim, eq16_ssd_thresh, clmembflag,
                                         active_clusters, out_num_active, out_pruned_count);
        return;
    }
#endif
#if GRIC_HAVE_AVX2_TARGET
    if (anchor_interleaved != NULL && gric_has_avx_vnni() && dim >= 16)
    {
        eq16_filter_anchor_matrix_avx_vnni(cur_eq16, anchor_matrix, anchor_interleaved,
                                           num_clusters, dim, eq16_ssd_thresh, clmembflag,
                                           active_clusters, out_num_active, out_pruned_count);
        return;
    }
    if (anchor_interleaved != NULL &&
        gric_get_simd_level() >= GRIC_SIMD_AVX2 &&
        dim >= 16)
    {
        eq16_filter_anchor_matrix_avx2(cur_eq16, anchor_matrix, anchor_interleaved,
                                       num_clusters, dim, eq16_ssd_thresh, clmembflag,
                                       active_clusters, out_num_active, out_pruned_count);
        return;
    }
#endif

    eq16_filter_anchor_matrix_scalar(cur_eq16, anchor_matrix, num_clusters, dim,
                                     eq16_ssd_thresh, clmembflag, active_clusters,
                                     out_num_active, out_pruned_count);
}

#if GRIC_HAVE_AVX512_TARGET
GRIC_TARGET_AVX512
static void eq16_filter_anchor_matrix_adc_avx512(
    const float   *restrict cur_eq16_adc,
    const int16_t *restrict anchor_matrix,
    const float   *restrict anchor_adc_interleaved,
    int                     num_clusters,
    long                    dim,
    float                   cutoff,
    int           *restrict clmembflag,
    int           *restrict active_clusters,
    int           *restrict out_num_active,
    long          *restrict out_pruned_count)
{
    int num_blocks = num_clusters / 16;
    size_t blk_stride = (size_t)dim * 16;
    __m512 v_cut512 = _mm512_set1_ps(cutoff);
    __m512i v_ones = _mm512_set1_epi32(1);
    __m512i v_zeros = _mm512_setzero_si512();

#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if(num_blocks >= 512)
#endif
    for (int b = 0; b < num_blocks; b++)
    {
        const float *blk_ptr = anchor_adc_interleaved + (size_t)b * blk_stride;

        if (b + 1 < num_blocks)
        {
            _mm_prefetch((const char *)(blk_ptr + blk_stride), _MM_HINT_T0);
            _mm_prefetch((const char *)(blk_ptr + blk_stride + 64), _MM_HINT_T0);
            _mm_prefetch((const char *)(blk_ptr + blk_stride + 128), _MM_HINT_T0);
        }

        __m512 acc0 = _mm512_setzero_ps();
        __m512 acc1 = _mm512_setzero_ps();
        __m512 acc2 = _mm512_setzero_ps();
        __m512 acc3 = _mm512_setzero_ps();
        int pruned = 0;

        long d = 0;
        for (; d + 4 <= dim; d += 4)
        {
            __m512 diff0 = _mm512_sub_ps(
                _mm512_set1_ps(cur_eq16_adc[d + 0]), _mm512_loadu_ps(blk_ptr + (d + 0) * 16));
            acc0 = _mm512_fmadd_ps(diff0, diff0, acc0);

            __m512 diff1 = _mm512_sub_ps(
                _mm512_set1_ps(cur_eq16_adc[d + 1]), _mm512_loadu_ps(blk_ptr + (d + 1) * 16));
            acc1 = _mm512_fmadd_ps(diff1, diff1, acc1);

            __m512 diff2 = _mm512_sub_ps(
                _mm512_set1_ps(cur_eq16_adc[d + 2]), _mm512_loadu_ps(blk_ptr + (d + 2) * 16));
            acc2 = _mm512_fmadd_ps(diff2, diff2, acc2);

            __m512 diff3 = _mm512_sub_ps(
                _mm512_set1_ps(cur_eq16_adc[d + 3]), _mm512_loadu_ps(blk_ptr + (d + 3) * 16));
            acc3 = _mm512_fmadd_ps(diff3, diff3, acc3);

            if ((d == 28 || d == 60 || d == 124 || d == 188 || d == 252 || d == 380) &&
                d + 4 < dim)
            {
                __m512 a_sum = _mm512_add_ps(
                    _mm512_add_ps(acc0, acc1), _mm512_add_ps(acc2, acc3));
                if (_mm512_cmp_ps_mask(a_sum, v_cut512, _CMP_GT_OQ) == 0xFFFF)
                {
                    if (clmembflag != NULL)
                    {
                        _mm512_storeu_si512((void *)(clmembflag + b * 16), v_zeros);
                    }
                    pruned = 1;
                    break;
                }
            }
        } // for (; d + 4 <= dim; d += 4)

        if (!pruned)
        {
            for (; d < dim; d++)
            {
                __m512 diff = _mm512_sub_ps(
                    _mm512_set1_ps(cur_eq16_adc[d]), _mm512_loadu_ps(blk_ptr + d * 16));
                acc0 = _mm512_fmadd_ps(diff, diff, acc0);
            }

            __m512 total = _mm512_add_ps(_mm512_add_ps(acc0, acc1), _mm512_add_ps(acc2, acc3));
            __mmask16 mask_gt = _mm512_cmp_ps_mask(total, v_cut512, _CMP_GT_OQ);
            if (clmembflag != NULL)
            {
                __m512i v_flags = _mm512_mask_mov_epi32(v_ones, mask_gt, v_zeros);
                _mm512_storeu_si512((void *)(clmembflag + b * 16), v_flags);
            }
        } // if (!pruned)
    } // for (int b = 0; b < num_blocks; b++)

    int evaluated = num_blocks * 16;
    for (int i = evaluated; i < num_clusters; i++)
    {
        const int16_t *ak_ptr = anchor_matrix + (size_t)i * (size_t)dim;
        float dist_sq = eq16_dist_asym_cutoff_f32(cur_eq16_adc, ak_ptr, dim, cutoff);
        if (clmembflag != NULL)
        {
            clmembflag[i] = (dist_sq > cutoff) ? 0 : 1;
        }
    }

    eq16_compact_active_clusters_avx2(clmembflag, active_clusters, num_clusters,
                                      out_num_active, out_pruned_count);
}
#endif // GRIC_HAVE_AVX512_TARGET

#if GRIC_HAVE_AVX2_TARGET
GRIC_TARGET_AVX2
static void eq16_filter_anchor_matrix_adc_avx2(
    const float   *restrict cur_eq16_adc,
    const int16_t *restrict anchor_matrix,
    const float   *restrict anchor_adc_interleaved,
    int                     num_clusters,
    long                    dim,
    float                   cutoff,
    int           *restrict clmembflag,
    int           *restrict active_clusters,
    int           *restrict out_num_active,
    long          *restrict out_pruned_count)
{
    int num_blocks = num_clusters / 16;
    size_t blk_stride = (size_t)dim * 16;
    __m256 v_cut256 = _mm256_set1_ps(cutoff);
    __m256i v_one = _mm256_set1_epi32(1);

#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if(num_blocks >= 512)
#endif
    for (int b = 0; b < num_blocks; b++)
    {
        const float *blk_ptr = anchor_adc_interleaved + (size_t)b * blk_stride;

        if (b + 1 < num_blocks)
        {
            _mm_prefetch((const char *)(blk_ptr + blk_stride), _MM_HINT_T0);
            _mm_prefetch((const char *)(blk_ptr + blk_stride + 64), _MM_HINT_T0);
        }

        __m256 acc0_lo = _mm256_setzero_ps();
        __m256 acc0_hi = _mm256_setzero_ps();
        __m256 acc1_lo = _mm256_setzero_ps();
        __m256 acc1_hi = _mm256_setzero_ps();
        __m256 acc2_lo = _mm256_setzero_ps();
        __m256 acc2_hi = _mm256_setzero_ps();
        __m256 acc3_lo = _mm256_setzero_ps();
        __m256 acc3_hi = _mm256_setzero_ps();
        int pruned = 0;

        long d = 0;
        for (; d + 4 <= dim; d += 4)
        {
            __m256 q0 = _mm256_set1_ps(cur_eq16_adc[d + 0]);
            __m256 diff0_lo = _mm256_sub_ps(q0, _mm256_loadu_ps(blk_ptr + (d + 0) * 16 + 0));
            __m256 diff0_hi = _mm256_sub_ps(q0, _mm256_loadu_ps(blk_ptr + (d + 0) * 16 + 8));
            acc0_lo = _mm256_fmadd_ps(diff0_lo, diff0_lo, acc0_lo);
            acc0_hi = _mm256_fmadd_ps(diff0_hi, diff0_hi, acc0_hi);

            __m256 q1 = _mm256_set1_ps(cur_eq16_adc[d + 1]);
            __m256 diff1_lo = _mm256_sub_ps(q1, _mm256_loadu_ps(blk_ptr + (d + 1) * 16 + 0));
            __m256 diff1_hi = _mm256_sub_ps(q1, _mm256_loadu_ps(blk_ptr + (d + 1) * 16 + 8));
            acc1_lo = _mm256_fmadd_ps(diff1_lo, diff1_lo, acc1_lo);
            acc1_hi = _mm256_fmadd_ps(diff1_hi, diff1_hi, acc1_hi);

            __m256 q2 = _mm256_set1_ps(cur_eq16_adc[d + 2]);
            __m256 diff2_lo = _mm256_sub_ps(q2, _mm256_loadu_ps(blk_ptr + (d + 2) * 16 + 0));
            __m256 diff2_hi = _mm256_sub_ps(q2, _mm256_loadu_ps(blk_ptr + (d + 2) * 16 + 8));
            acc2_lo = _mm256_fmadd_ps(diff2_lo, diff2_lo, acc2_lo);
            acc2_hi = _mm256_fmadd_ps(diff2_hi, diff2_hi, acc2_hi);

            __m256 q3 = _mm256_set1_ps(cur_eq16_adc[d + 3]);
            __m256 diff3_lo = _mm256_sub_ps(q3, _mm256_loadu_ps(blk_ptr + (d + 3) * 16 + 0));
            __m256 diff3_hi = _mm256_sub_ps(q3, _mm256_loadu_ps(blk_ptr + (d + 3) * 16 + 8));
            acc3_lo = _mm256_fmadd_ps(diff3_lo, diff3_lo, acc3_lo);
            acc3_hi = _mm256_fmadd_ps(diff3_hi, diff3_hi, acc3_hi);

            if ((d == 28 || d == 60 || d == 124 || d == 188 || d == 252 || d == 380) &&
                d + 4 < dim)
            {
                __m256 sum_lo = _mm256_add_ps(
                    _mm256_add_ps(acc0_lo, acc1_lo), _mm256_add_ps(acc2_lo, acc3_lo));
                __m256 sum_hi = _mm256_add_ps(
                    _mm256_add_ps(acc0_hi, acc1_hi), _mm256_add_ps(acc2_hi, acc3_hi));
                int m_lo = _mm256_movemask_ps(_mm256_cmp_ps(sum_lo, v_cut256, _CMP_GT_OQ));
                int m_hi = _mm256_movemask_ps(_mm256_cmp_ps(sum_hi, v_cut256, _CMP_GT_OQ));
                if (m_lo == 0xFF && m_hi == 0xFF)
                {
                    if (clmembflag != NULL)
                    {
                        _mm256_storeu_si256(
                            (__m256i *)(clmembflag + b * 16 + 0), _mm256_setzero_si256());
                        _mm256_storeu_si256(
                            (__m256i *)(clmembflag + b * 16 + 8), _mm256_setzero_si256());
                    }
                    pruned = 1;
                    break;
                }
            }
        } // for (; d + 4 <= dim; d += 4)

        if (!pruned)
        {
            for (; d < dim; d++)
            {
                __m256 qd = _mm256_set1_ps(cur_eq16_adc[d]);
                __m256 diff_lo = _mm256_sub_ps(qd, _mm256_loadu_ps(blk_ptr + d * 16 + 0));
                __m256 diff_hi = _mm256_sub_ps(qd, _mm256_loadu_ps(blk_ptr + d * 16 + 8));
                acc0_lo = _mm256_fmadd_ps(diff_lo, diff_lo, acc0_lo);
                acc0_hi = _mm256_fmadd_ps(diff_hi, diff_hi, acc0_hi);
            }

            __m256 sum_lo = _mm256_add_ps(
                _mm256_add_ps(acc0_lo, acc1_lo), _mm256_add_ps(acc2_lo, acc3_lo));
            __m256 sum_hi = _mm256_add_ps(
                _mm256_add_ps(acc0_hi, acc1_hi), _mm256_add_ps(acc2_hi, acc3_hi));
            __m256 cmp_lo = _mm256_cmp_ps(sum_lo, v_cut256, _CMP_GT_OQ);
            __m256 cmp_hi = _mm256_cmp_ps(sum_hi, v_cut256, _CMP_GT_OQ);
            if (clmembflag != NULL)
            {
                __m256i flag_lo = _mm256_andnot_si256(_mm256_castps_si256(cmp_lo), v_one);
                __m256i flag_hi = _mm256_andnot_si256(_mm256_castps_si256(cmp_hi), v_one);
                _mm256_storeu_si256((__m256i *)(clmembflag + b * 16 + 0), flag_lo);
                _mm256_storeu_si256((__m256i *)(clmembflag + b * 16 + 8), flag_hi);
            }
        } // if (!pruned)
    } // for (int b = 0; b < num_blocks; b++)

    int evaluated = num_blocks * 16;
    for (int i = evaluated; i < num_clusters; i++)
    {
        const int16_t *ak_ptr = anchor_matrix + (size_t)i * (size_t)dim;
        float dist_sq = eq16_dist_asym_cutoff_f32(cur_eq16_adc, ak_ptr, dim, cutoff);
        if (clmembflag != NULL)
        {
            clmembflag[i] = (dist_sq > cutoff) ? 0 : 1;
        }
    }

    eq16_compact_active_clusters_avx2(clmembflag, active_clusters, num_clusters,
                                      out_num_active, out_pruned_count);
}
#endif // GRIC_HAVE_AVX2_TARGET

/**
 * eq16_filter_anchor_matrix_adc() - Filter cluster anchors using Asymmetric Distance Computation.
 */
void eq16_filter_anchor_matrix_adc(
    const float   *restrict cur_eq16_adc,
    const int16_t *restrict anchor_matrix,
    const float   *restrict anchor_adc_interleaved,
    int                     num_clusters,
    long                    dim,
    float                   cutoff,
    int           *restrict clmembflag,
    int           *restrict active_clusters,
    int           *restrict out_num_active,
    long          *restrict out_pruned_count)
{
    if (num_clusters <= 0)
    {
        if (out_num_active != NULL)
        {
            *out_num_active = 0;
        }
        return;
    }
    (void)anchor_adc_interleaved;
#if GRIC_HAVE_AVX512_TARGET
    if (anchor_adc_interleaved != NULL &&
        gric_get_simd_level() >= GRIC_SIMD_AVX512 &&
        dim >= 16)
    {
        eq16_filter_anchor_matrix_adc_avx512(cur_eq16_adc, anchor_matrix, anchor_adc_interleaved,
                                             num_clusters, dim, cutoff, clmembflag,
                                             active_clusters, out_num_active, out_pruned_count);
        return;
    }
#endif
#if GRIC_HAVE_AVX2_TARGET
    if (anchor_adc_interleaved != NULL &&
        gric_get_simd_level() >= GRIC_SIMD_AVX2 &&
        dim >= 16)
    {
        eq16_filter_anchor_matrix_adc_avx2(cur_eq16_adc, anchor_matrix, anchor_adc_interleaved,
                                           num_clusters, dim, cutoff, clmembflag,
                                           active_clusters, out_num_active, out_pruned_count);
        return;
    }
#endif

    int next_active_count = 0;
    long pruned_this_step = 0;

#if defined(_OPENMP)
    #pragma omp parallel for schedule(static) reduction(+:pruned_this_step) if(num_clusters >= 1024)
#endif
    for (int c = 0; c < num_clusters; c++)
    {
        const int16_t *anchor_ptr = anchor_matrix + (size_t)c * (size_t)dim;
        float dist_sq = eq16_dist_asym_cutoff_f32(cur_eq16_adc, anchor_ptr, dim, cutoff);

        if (dist_sq > cutoff)
        {
            if (clmembflag != NULL)
            {
                clmembflag[c] = 0;
            }
            pruned_this_step++;
        }
        else if (clmembflag != NULL)
        {
            clmembflag[c] = 1;
        }
    }

    if (active_clusters != NULL && clmembflag != NULL)
    {
#if GRIC_HAVE_AVX2_TARGET
        if (gric_get_simd_level() >= GRIC_SIMD_AVX2)
        {
            int num_active = 0;
            long dummy_pruned = 0;
            eq16_compact_active_clusters_avx2(
                clmembflag, active_clusters, num_clusters, &num_active, &dummy_pruned);
            next_active_count = num_active;
        }
        else
#endif
        {
            for (int c = 0; c < num_clusters; c++)
            {
                if (clmembflag[c])
                {
                    active_clusters[next_active_count++] = c;
                }
            }
        }
    }
    else if (active_clusters != NULL)
    {
        next_active_count = num_clusters - (int)pruned_this_step;
    }

    if (out_num_active != NULL)
    {
        *out_num_active = next_active_count;
    }
    if (out_pruned_count != NULL)
    {
        *out_pruned_count += pruned_this_step;
    }
}

/**
 * eq16_print_checkpoint_stats() - Print SIMD early exit statistics.
 */
void eq16_print_checkpoint_stats(void)
{
#ifdef EQ16_PROFILE_CHECKPOINTS
    uint64_t exit_none = __atomic_load_n(&g_eq16_exit_none, __ATOMIC_RELAXED);
    uint64_t total = exit_none;
    for (int p = 0; p < 512; p++)
    {
        total += __atomic_load_n(&g_eq16_exit_pairs[p], __ATOMIC_RELAXED);
    }
    if (total == 0)
    {
        return;
    }

    printf("  EQ16 AVX2 Block Early Exit Checkpoints (Total: %lu blocks):\n", total);
    for (int p = 0; p < 512; p++)
    {
        uint64_t cnt = __atomic_load_n(&g_eq16_exit_pairs[p], __ATOMIC_RELAXED);
        if (cnt > 0)
        {
            printf("    Exit at Dim %3d: %10lu (%5.1f%%)\n",
                   p * 2, cnt, 100.0 * (double)cnt / (double)total);
        }
    }
    printf("    Evaluated to end:%10lu (%5.1f%%)\n",
           exit_none, 100.0 * (double)exit_none / (double)total);
#endif
}

/**
 * eq16_fastscan_32x_adc_scalar() - Scalar fallback for 32-candidate EQ16 ADC FastScan.
 */
static inline uint32_t eq16_fastscan_32x_adc_scalar(
    const float   *restrict q_adc,
    const int16_t *restrict block_coords,
    long                    dim,
    float                   cutoff_f)
{
    float acc[32];
    for (int i = 0; i < 32; i++)
    {
        acc[i] = 0.0f;
    }

    for (long d = 0; d < dim; d++)
    {
        float qd = q_adc[d];
        const int16_t *cd_ptr = block_coords + d * 32;
        for (int i = 0; i < 32; i++)
        {
            float diff = qd - (float)cd_ptr[i];
            acc[i] += diff * diff;
        }

        if (d == 31 || d == 63 || d == 127 || d == 255)
        {
            int any_alive = 0;
            for (int i = 0; i < 32; i++)
            {
                if (acc[i] <= cutoff_f)
                {
                    any_alive = 1;
                    break;
                }
            }
            if (!any_alive)
            {
                return 0;
            }
        }
    } // for (long d = 0; d < dim; d++)

    uint32_t pass_mask = 0;
    for (int i = 0; i < 32; i++)
    {
        if (acc[i] <= cutoff_f)
        {
            pass_mask |= (1U << i);
        }
    }

    return pass_mask;
}

#if GRIC_HAVE_AVX2_TARGET
/**
 * eq16_fastscan_32x_adc_avx2() - AVX2 256-bit SIMD kernel for 32-candidate EQ16 ADC.
 */
GRIC_TARGET_AVX2
static inline uint32_t eq16_fastscan_32x_adc_avx2(
    const float   *restrict q_adc,
    const int16_t *restrict block_coords,
    long                    dim,
    float                   cutoff_f)
{
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();

    for (long d = 0; d < dim; d++)
    {
        __m256 v_qd = _mm256_set1_ps(q_adc[d]);
        const int16_t *cd_ptr = block_coords + d * 32;

        __m256i c_lo = _mm256_loadu_si256((const __m256i *)(const void *)cd_ptr);
        __m256i c0_i32 = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(c_lo));
        __m256i c1_i32 = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(c_lo, 1));
        __m256 diff0 = _mm256_sub_ps(v_qd, _mm256_cvtepi32_ps(c0_i32));
        __m256 diff1 = _mm256_sub_ps(v_qd, _mm256_cvtepi32_ps(c1_i32));
        acc0 = _mm256_fmadd_ps(diff0, diff0, acc0);
        acc1 = _mm256_fmadd_ps(diff1, diff1, acc1);

        __m256i c_hi = _mm256_loadu_si256((const __m256i *)(const void *)(cd_ptr + 16));
        __m256i c2_i32 = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(c_hi));
        __m256i c3_i32 = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(c_hi, 1));
        __m256 diff2 = _mm256_sub_ps(v_qd, _mm256_cvtepi32_ps(c2_i32));
        __m256 diff3 = _mm256_sub_ps(v_qd, _mm256_cvtepi32_ps(c3_i32));
        acc2 = _mm256_fmadd_ps(diff2, diff2, acc2);
        acc3 = _mm256_fmadd_ps(diff3, diff3, acc3);

        if (d == 31 || d == 63 || d == 127 || d == 255)
        {
            __m256 v_cut = _mm256_set1_ps(cutoff_f);
            __m256 cmp0 = _mm256_cmp_ps(acc0, v_cut, _CMP_LE_OQ);
            __m256 cmp1 = _mm256_cmp_ps(acc1, v_cut, _CMP_LE_OQ);
            __m256 cmp2 = _mm256_cmp_ps(acc2, v_cut, _CMP_LE_OQ);
            __m256 cmp3 = _mm256_cmp_ps(acc3, v_cut, _CMP_LE_OQ);
            __m256 any_le = _mm256_or_ps(_mm256_or_ps(cmp0, cmp1),
                                         _mm256_or_ps(cmp2, cmp3));
            if (_mm256_movemask_ps(any_le) == 0)
            {
                return 0;
            }
        }
    } // for (long d = 0; d < dim; d++)

    __m256 v_cut = _mm256_set1_ps(cutoff_f);
    int m0 = _mm256_movemask_ps(_mm256_cmp_ps(acc0, v_cut, _CMP_LE_OQ));
    int m1 = _mm256_movemask_ps(_mm256_cmp_ps(acc1, v_cut, _CMP_LE_OQ));
    int m2 = _mm256_movemask_ps(_mm256_cmp_ps(acc2, v_cut, _CMP_LE_OQ));
    int m3 = _mm256_movemask_ps(_mm256_cmp_ps(acc3, v_cut, _CMP_LE_OQ));

    return (uint32_t)m0 | ((uint32_t)m1 << 8) |
           ((uint32_t)m2 << 16) | ((uint32_t)m3 << 24);
}
#endif // GRIC_HAVE_AVX2_TARGET

#if GRIC_HAVE_AVX512_TARGET
/**
 * eq16_fastscan_32x_adc_avx512() - AVX-512 512-bit SIMD kernel for 32-candidate EQ16 ADC.
 */
GRIC_TARGET_AVX512
static inline uint32_t eq16_fastscan_32x_adc_avx512(
    const float   *restrict q_adc,
    const int16_t *restrict block_coords,
    long                    dim,
    float                   cutoff_f)
{
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    __m512 v_cut = _mm512_set1_ps(cutoff_f);

    for (long d = 0; d < dim; d++)
    {
        __m512 v_qd = _mm512_set1_ps(q_adc[d]);
        const int16_t *cd_ptr = block_coords + d * 32;

        __m256i c0 = _mm256_loadu_si256((const __m256i *)(const void *)cd_ptr);
        __m512 c0_f = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(c0));
        __m512 diff0 = _mm512_sub_ps(v_qd, c0_f);
        acc0 = _mm512_fmadd_ps(diff0, diff0, acc0);

        __m256i c1 = _mm256_loadu_si256((const __m256i *)(const void *)(cd_ptr + 16));
        __m512 c1_f = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(c1));
        __m512 diff1 = _mm512_sub_ps(v_qd, c1_f);
        acc1 = _mm512_fmadd_ps(diff1, diff1, acc1);

        if (d == 31 || d == 63 || d == 127 || d == 255)
        {
            __mmask16 k0 = _mm512_cmp_ps_mask(acc0, v_cut, _CMP_LE_OQ);
            __mmask16 k1 = _mm512_cmp_ps_mask(acc1, v_cut, _CMP_LE_OQ);
            if ((k0 | k1) == 0)
            {
                return 0;
            }
        }
    } // for (long d = 0; d < dim; d++)

    __mmask16 k0 = _mm512_cmp_ps_mask(acc0, v_cut, _CMP_LE_OQ);
    __mmask16 k1 = _mm512_cmp_ps_mask(acc1, v_cut, _CMP_LE_OQ);

    return (uint32_t)k0 | ((uint32_t)k1 << 16);
}
#endif // GRIC_HAVE_AVX512_TARGET

/**
 * eq16_fastscan_32x_adc() - Evaluate EQ16 ADC distance for 32 candidates in SIMD.
 */
uint32_t eq16_fastscan_32x_adc(
    const float   *restrict q_adc,
    const int16_t *restrict block_coords,
    long                    dim,
    float                   cutoff_f)
{
#if GRIC_HAVE_AVX512_TARGET
    if (gric_get_simd_level() >= GRIC_SIMD_AVX512)
    {
        return eq16_fastscan_32x_adc_avx512(q_adc, block_coords, dim, cutoff_f);
    }
#endif

#if GRIC_HAVE_AVX2_TARGET
    if (gric_get_simd_level() >= GRIC_SIMD_AVX2)
    {
        return eq16_fastscan_32x_adc_avx2(q_adc, block_coords, dim, cutoff_f);
    }
#endif

    return eq16_fastscan_32x_adc_scalar(q_adc, block_coords, dim, cutoff_f);
}

/**
 * eq16_fastscan_32x_i16() - Evaluate EQ16 SDC squared distance for 32 candidates in SIMD.
 * @query_eq16:   Quantized int16 query coordinates.
 * @block_coords: Transposed int16 candidate block coordinates [dim * 32].
 * @dim:          Vector dimension.
 * @ssd_cutoff:   Cutoff sum-of-squared-differences threshold.
 *
 * Return: 32-bit bitmask where bit i is 1 if candidate i SSD <= ssd_cutoff.
 */
uint32_t eq16_fastscan_32x_i16(
    const int16_t *restrict query_eq16,
    const int16_t *restrict block_coords,
    long                    dim,
    uint64_t                ssd_cutoff)
{
    if (ssd_cutoff == UINT64_MAX)
    {
        return 0xFFFFFFFFU;
    }

    return sq16_fastscan_32x(query_eq16, block_coords, dim, ssd_cutoff);
}
