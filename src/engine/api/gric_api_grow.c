/**
 * @file gric_api_grow.c
 * @brief Dynamic capacity expansion and buffer reallocation for libgric.
 */

#include "gric_api_internal.h"
#include "cluster_dcc.h"
#include "cluster_steps.h"
#include "eq16_quant.h"
#include "frame_info_arena.h"
#include "quant_memo.h"
#include "scalar_quant.h"

#include <float.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/**
 * safe_realloc_buf() - Reallocate a heap buffer without clobbering on failure.
 * @ptr:       Address of pointer to resize.
 * @new_bytes: Requested byte capacity.
 *
 * Return: 0 on success, or -1 on out-of-memory.
 */
static int safe_realloc_buf(
    void  **ptr,
    size_t  new_bytes)
{
    void *tmp = realloc(*ptr, new_bytes);
    if (tmp == NULL && new_bytes > 0)
    {
        return -1;
    }
    *ptr = tmp;
    return 0;
}

/**
 * grow_aligned_doubles() - Expand a 64-byte aligned double array preserving prefix.
 * @ptr:   Address of aligned pointer to resize.
 * @old_N: Previous element count.
 * @new_N: New element count.
 *
 * Return: 0 on success, or -1 on allocation failure.
 */
static int grow_aligned_doubles(
    double **ptr,
    size_t   old_N,
    size_t   new_N)
{
    double *new_buf = NULL;
    if (posix_memalign((void **)&new_buf, 64, new_N * sizeof(double)) != 0)
    {
        return -1;
    }
    memset(new_buf, 0, new_N * sizeof(double));
    if (*ptr != NULL)
    {
        memcpy(new_buf, *ptr, old_N * sizeof(double));
        free(*ptr);
    }
    *ptr = new_buf;
    return 0;
}

/**
 * grow_matrix() - Expand an N x N matrix to new dimensions preserving submatrix.
 * @old:       Previous matrix buffer (freed upon successful copy).
 * @old_n:     Previous dimension.
 * @new_n:     New dimension.
 * @elem_size: Size in bytes of each element.
 *
 * Return: Pointer to newly allocated matrix, or NULL on error.
 */
static void *grow_matrix(
    void   *old,
    size_t  old_n,
    size_t  new_n,
    size_t  elem_size)
{
    if (new_n == 0 || elem_size == 0)
    {
        return NULL;
    }

    void *new_buf = calloc(new_n * new_n, elem_size);
    if (!new_buf)
    {
        return NULL;
    }

    if (old)
    {
        for (size_t i = 0; i < old_n; i++)
        {
            memcpy(
                (char *)new_buf + (i * new_n * elem_size),
                (char *)old + (i * old_n * elem_size),
                old_n * elem_size
            );
        }
        free(old);
    }
    return new_buf;
}

/**
 * grow_scratch_buffers() - Reallocate scratch vectors during dynamic context growth.
 * @s:     Cluster scratch workspace.
 * @old_N: Previous cluster capacity.
 * @new_N: New cluster capacity.
 *
 * Return: 0 on success, or -1 on allocation failure.
 */
static int grow_scratch_buffers(
    ClusterScratch *s,
    size_t          old_N,
    size_t          new_N)
{
    if (safe_realloc_buf((void **)&s->mixed_probs, new_N * sizeof(double)) != 0 ||
        safe_realloc_buf((void **)&s->clmembflag, new_N * sizeof(int)) != 0 ||
        safe_realloc_buf((void **)&s->active_clusters, new_N * sizeof(int)) != 0 ||
        safe_realloc_buf((void **)&s->probsortedclindex, new_N * sizeof(int)) != 0 ||
        grow_aligned_doubles(&s->cluster_probs, old_N, new_N) != 0 ||
        (s->pred_probs != NULL && grow_aligned_doubles(&s->pred_probs, old_N, new_N) != 0) ||
        safe_realloc_buf((void **)&s->current_gprobs, new_N * sizeof(double)) != 0 ||
        safe_realloc_buf((void **)&s->entropy_p_current, new_N * sizeof(double)) != 0 ||
        safe_realloc_buf((void **)&s->entropy_candidates, new_N * sizeof(Candidate)) != 0 ||
        safe_realloc_buf((void **)&s->entropy_prob_scores, new_N * sizeof(TargetScore)) != 0 ||
        safe_realloc_buf((void **)&s->entropy_prune_scores, new_N * sizeof(TargetScore)) != 0 ||
        safe_realloc_buf((void **)&s->entropy_active_indices, new_N * sizeof(int)) != 0 ||
        safe_realloc_buf((void **)&s->entropy_plog2p, new_N * sizeof(double)) != 0 ||
        safe_realloc_buf((void **)&s->entropy_visited, new_N * sizeof(uint8_t)) != 0 ||
        safe_realloc_buf((void **)&s->refine_queue, new_N * sizeof(Candidate)) != 0 ||
        safe_realloc_buf((void **)&s->tuple_pred_candidates, new_N * sizeof(int)) != 0 ||
        safe_realloc_buf((void **)&s->pred_candidates, new_N * sizeof(int)) != 0 ||
        safe_realloc_buf((void **)&s->local_candidates, new_N * sizeof(int)) != 0 ||
        safe_realloc_buf((void **)&s->sq16_cand_indices, new_N * sizeof(int)) != 0 ||
        safe_realloc_buf((void **)&s->sq16_anchor_ptrs, new_N * sizeof(const int16_t *)) != 0 ||
        safe_realloc_buf((void **)&s->d_min_scratch, new_N * sizeof(double)) != 0 ||
        safe_realloc_buf((void **)&s->d_max_scratch, new_N * sizeof(double)) != 0)
    {
        return -1;
    }

    s->refine_queue_capacity = (int)new_N;
    memset(&s->clmembflag[old_N], 0, (new_N - old_N) * sizeof(int));
    memset(&s->mixed_probs[old_N], 0, (new_N - old_N) * sizeof(double));
    memset(&s->current_gprobs[old_N], 0, (new_N - old_N) * sizeof(double));
    memset(&s->probsortedclindex[old_N], 0, (new_N - old_N) * sizeof(int));
    memset(&s->entropy_visited[old_N], 0, (new_N - old_N) * sizeof(uint8_t));
    return 0;
}

/**
 * grow_telemetry_buffers() - Reallocate telemetry tracking arrays for expanded capacity.
 * @t:     Cluster telemetry workspace.
 * @old_N: Previous cluster capacity.
 * @new_N: New cluster capacity.
 *
 * Return: 0 on success, or -1 on allocation failure.
 */
static int grow_telemetry_buffers(
    ClusterTelemetry *t,
    size_t            old_N,
    size_t            new_N)
{
    if (safe_realloc_buf((void **)&t->pruned_fraction_sum, new_N * sizeof(double)) != 0 ||
        safe_realloc_buf((void **)&t->step_counts, new_N * sizeof(long)) != 0 ||
        safe_realloc_buf((void **)&t->dist_counts, (new_N + 1) * sizeof(long)) != 0 ||
        safe_realloc_buf((void **)&t->pruned_counts_by_dist, (new_N + 1) * sizeof(long)) != 0 ||
        safe_realloc_buf((void **)&t->cluster_query_counts, new_N * sizeof(long)) != 0)
    {
        return -1;
    }

    memset(&t->pruned_fraction_sum[old_N], 0, (new_N - old_N) * sizeof(double));
    memset(&t->step_counts[old_N], 0, (new_N - old_N) * sizeof(long));
    memset(&t->dist_counts[old_N + 1], 0, (new_N - old_N) * sizeof(long));
    memset(&t->pruned_counts_by_dist[old_N + 1], 0, (new_N - old_N) * sizeof(long));
    memset(&t->cluster_query_counts[old_N], 0, (new_N - old_N) * sizeof(long));
    t->max_steps_recorded = (int)new_N;
    return 0;
}

/**
 * grow_consistency_mask() - Reallocate 3D geometric consistency mask if entropy active.
 * @ctx:   Active clustering session.
 * @new_N: New cluster capacity.
 *
 * Return: 0 on success, or -1 on allocation failure.
 */
static int grow_consistency_mask(
    gric_cluster_t *ctx,
    size_t          new_N)
{
    if (ctx->config.optim.entropy_mode <= 0)
    {
        return 0;
    }

    ClusterScratch *s = &ctx->state.scratch;
    size_t new_mask_words = new_N * new_N * ((new_N + 63) / 64);
    uint64_t *new_mask = (uint64_t *)calloc(new_mask_words, sizeof(uint64_t));
    if (!new_mask)
    {
        return -1;
    }
    if (s->consistency_mask != NULL)
    {
        free(s->consistency_mask);
    }
    s->consistency_mask = new_mask;
    recompute_consistency_mask(&ctx->config, &ctx->state);
    return 0;
}

/**
 * grow_anchor_matrices() - Reallocate contiguous anchor and norm matrices during growth.
 * @ctx:   Active clustering session.
 * @old_N: Previous cluster capacity.
 * @new_N: New cluster capacity.
 *
 * Return: 0 on success, or -1 on allocation failure.
 */
/**
 * grow_float_anchors() - Reallocate float anchor and norm matrices during growth.
 * @ctx:   Active clustering session.
 * @old_N: Previous cluster capacity.
 * @new_N: New cluster capacity.
 *
 * Return: 0 on success, or -1 on allocation failure.
 */
static int grow_float_anchors(
    gric_cluster_t *ctx,
    size_t          old_N,
    size_t          new_N)
{
    ClusterState *state = &ctx->state;
    size_t dim = ctx->ndim;

    if (state->anchor_matrix_float != NULL)
    {
        float *new_mat = NULL;
        if (posix_memalign((void **)&new_mat, 64, new_N * dim * sizeof(float)) != 0)
        {
            return -1;
        }
        memcpy(new_mat, state->anchor_matrix_float, old_N * dim * sizeof(float));
        memset(new_mat + old_N * dim, 0, (new_N - old_N) * dim * sizeof(float));
        free(state->anchor_matrix_float);
        state->anchor_matrix_float = new_mat;
    }

    if (state->anchor_norms_float != NULL)
    {
        float *new_norms = NULL;
        if (posix_memalign((void **)&new_norms, 64, new_N * sizeof(float)) != 0)
        {
            return -1;
        }
        memcpy(new_norms, state->anchor_norms_float, old_N * sizeof(float));
        memset(new_norms + old_N, 0, (new_N - old_N) * sizeof(float));
        free(state->anchor_norms_float);
        state->anchor_norms_float = new_norms;
    }

    return 0;
}

/**
 * grow_quantized_anchors() - Reallocate quantized SQ8/SQ16/EQ16 anchor matrices.
 * @ctx:   Active clustering session.
 * @old_N: Previous cluster capacity.
 * @new_N: New cluster capacity.
 *
 * Return: 0 on success, or -1 on allocation failure.
 */
static int grow_quantized_anchors(
    gric_cluster_t *ctx,
    size_t          old_N,
    size_t          new_N)
{
    ClusterState *state = &ctx->state;
    size_t dim = ctx->ndim;

    if (state->anchor_matrix_sq8 != NULL)
    {
        uint8_t *new_sq8 = NULL;
        if (posix_memalign((void **)&new_sq8, 64, new_N * dim * sizeof(uint8_t)) != 0)
        {
            return -1;
        }
        memcpy(new_sq8, state->anchor_matrix_sq8, old_N * dim * sizeof(uint8_t));
        memset(new_sq8 + old_N * dim, 0, (new_N - old_N) * dim * sizeof(uint8_t));
        free(state->anchor_matrix_sq8);
        state->anchor_matrix_sq8 = new_sq8;
        for (int i = 0; i < state->num_clusters; i++)
        {
            state->clusters[i].anchor_sq8 = new_sq8 + (size_t)i * dim;
        }
    }

    if (state->anchor_matrix_sq16 != NULL)
    {
        int16_t *new_sq16 = NULL;
        if (posix_memalign((void **)&new_sq16, 64, new_N * dim * sizeof(int16_t)) != 0)
        {
            return -1;
        }
        memcpy(new_sq16, state->anchor_matrix_sq16, old_N * dim * sizeof(int16_t));
        memset(new_sq16 + old_N * dim, 0, (new_N - old_N) * dim * sizeof(int16_t));
        free(state->anchor_matrix_sq16);
        state->anchor_matrix_sq16 = new_sq16;
        for (int i = 0; i < state->num_clusters; i++)
        {
            state->clusters[i].anchor_sq16 = new_sq16 + (size_t)i * dim;
        }
    }

    if (state->anchor_matrix_eq16 != NULL)
    {
        int16_t *new_eq16 = NULL;
        if (posix_memalign((void **)&new_eq16, 64, new_N * dim * sizeof(int16_t)) != 0)
        {
            return -1;
        }
        memcpy(new_eq16, state->anchor_matrix_eq16, old_N * dim * sizeof(int16_t));
        memset(new_eq16 + old_N * dim, 0, (new_N - old_N) * dim * sizeof(int16_t));
        free(state->anchor_matrix_eq16);
        state->anchor_matrix_eq16 = new_eq16;
        for (int i = 0; i < state->num_clusters; i++)
        {
            state->clusters[i].anchor_eq16 = new_eq16 + (size_t)i * dim;
        }
    }

    return 0;
}

/**
 * grow_interleaved_anchors() - Reallocate SIMD interleaved anchor layouts.
 * @ctx:   Active clustering session.
 * @old_N: Previous cluster capacity.
 * @new_N: New cluster capacity.
 *
 * Return: 0 on success, or -1 on allocation failure.
 */
static int grow_interleaved_anchors(
    gric_cluster_t *ctx,
    size_t          old_N,
    size_t          new_N)
{
    ClusterState *state = &ctx->state;
    size_t dim = ctx->ndim;

    if (state->anchor_matrix_sq16_interleaved != NULL)
    {
        size_t old_blocks = (old_N + 7) / 8;
        size_t new_blocks = (new_N + 7) / 8;
        size_t num_pairs = (dim + 1) / 2;
        int32_t *new_intl = NULL;
        if (posix_memalign((void **)&new_intl, 64,
                           new_blocks * num_pairs * 8 * sizeof(int32_t)) != 0)
        {
            return -1;
        }
        memcpy(new_intl, state->anchor_matrix_sq16_interleaved,
               old_blocks * num_pairs * 8 * sizeof(int32_t));
        memset(new_intl + old_blocks * num_pairs * 8, 0,
               (new_blocks - old_blocks) * num_pairs * 8 * sizeof(int32_t));
        free(state->anchor_matrix_sq16_interleaved);
        state->anchor_matrix_sq16_interleaved = new_intl;
    }

    if (state->anchor_matrix_eq16_interleaved != NULL)
    {
        size_t old_blocks = (old_N + 7) / 8;
        size_t new_blocks = (new_N + 7) / 8;
        size_t num_pairs = (dim + 1) / 2;
        int32_t *new_intl = NULL;
        if (posix_memalign((void **)&new_intl, 64,
                           new_blocks * num_pairs * 8 * sizeof(int32_t)) != 0)
        {
            return -1;
        }
        memcpy(new_intl, state->anchor_matrix_eq16_interleaved,
               old_blocks * num_pairs * 8 * sizeof(int32_t));
        memset(new_intl + old_blocks * num_pairs * 8, 0,
               (new_blocks - old_blocks) * num_pairs * 8 * sizeof(int32_t));
        free(state->anchor_matrix_eq16_interleaved);
        state->anchor_matrix_eq16_interleaved = new_intl;
    }

    if (state->anchor_matrix_adc_interleaved != NULL)
    {
        size_t old_blocks_adc = (old_N + 15) / 16;
        size_t new_blocks_adc = (new_N + 15) / 16;
        float *new_adc = NULL;
        if (posix_memalign((void **)&new_adc, 64,
                           new_blocks_adc * dim * 16 * sizeof(float)) != 0)
        {
            return -1;
        }
        memcpy(new_adc, state->anchor_matrix_adc_interleaved,
               old_blocks_adc * dim * 16 * sizeof(float));
        memset(new_adc + old_blocks_adc * dim * 16, 0,
               (new_blocks_adc - old_blocks_adc) * dim * 16 * sizeof(float));
        free(state->anchor_matrix_adc_interleaved);
        state->anchor_matrix_adc_interleaved = new_adc;
    }

    return 0;
}

/**
 * grow_anchor_matrices() - Reallocate contiguous anchor and norm matrices during growth.
 * @ctx:   Active clustering session.
 * @old_N: Previous cluster capacity.
 * @new_N: New cluster capacity.
 *
 * Return: 0 on success, or -1 on allocation failure.
 */
static int grow_anchor_matrices(
    gric_cluster_t *ctx,
    size_t          old_N,
    size_t          new_N)
{
    if (grow_float_anchors(ctx, old_N, new_N) != 0)
    {
        return -1;
    }
    if (grow_quantized_anchors(ctx, old_N, new_N) != 0)
    {
        return -1;
    }
    if (grow_interleaved_anchors(ctx, old_N, new_N) != 0)
    {
        return -1;
    }
    return 0;
}

/**
 * grow_clusters_and_visitors() - Double cluster structures and visitor arrays.
 * @ctx:   Active clustering session.
 * @old_N: Previous cluster capacity.
 * @new_N: New cluster capacity.
 *
 * Return: 0 on success, or -1 on allocation failure.
 */
static int grow_clusters_and_visitors(
    gric_cluster_t *ctx,
    size_t          old_N,
    size_t          new_N)
{
    Cluster *new_clusters = (Cluster *)realloc(
        ctx->state.clusters, new_N * sizeof(Cluster)
    );
    if (!new_clusters)
    {
        return -1;
    }
    ctx->state.clusters = new_clusters;
    memset(&ctx->state.clusters[old_N], 0, (new_N - old_N) * sizeof(Cluster));

    VisitorList *new_visitors = (VisitorList *)realloc(
        ctx->state.cluster_visitors, new_N * sizeof(VisitorList)
    );
    if (!new_visitors)
    {
        return -1;
    }
    ctx->state.cluster_visitors = new_visitors;
    memset(&ctx->state.cluster_visitors[old_N], 0, (new_N - old_N) * sizeof(VisitorList));
    return 0;
}

int grow_context_capacity(
    gric_cluster_t *ctx)
{
    size_t old_N = (size_t)ctx->config.algo.maxnbclust;
    size_t new_N = old_N * 2;
    if (new_N < 16)
    {
        new_N = 16;
    }

    if (grow_clusters_and_visitors(ctx, old_N, new_N) != 0)
    {
        return -1;
    }

    if (ctx->state.transition_matrix != NULL)
    {
        long *new_tm = (long *)grow_matrix(
            ctx->state.transition_matrix, old_N, new_N, sizeof(long)
        );
        if (!new_tm)
        {
            return -1;
        }
        ctx->state.transition_matrix = new_tm;
    }

    if (grow_scratch_buffers(&ctx->state.scratch, old_N, new_N) != 0)
    {
        return -1;
    }

    if (dcc_grow_capacity(&ctx->state, new_N, ctx->config.optim.sparse_dcc_mode) != 0)
    {
        return -1;
    }

    if (grow_consistency_mask(ctx, new_N) != 0)
    {
        return -1;
    }

    if (grow_anchor_matrices(ctx, old_N, new_N) != 0)
    {
        return -1;
    }

    if (safe_realloc_buf((void **)&ctx->temp_indices, new_N * sizeof(int)) != 0 ||
        safe_realloc_buf((void **)&ctx->temp_dists, new_N * sizeof(double)) != 0 ||
        safe_realloc_buf((void **)&ctx->sorting_candidates, new_N * sizeof(Candidate)) != 0 ||
        grow_telemetry_buffers(&ctx->state.telemetry, old_N, new_N) != 0)
    {
        return -1;
    }

    ctx->config.algo.maxnbclust = (int)new_N;
    return 0;
}

int grow_frame_capacity(
    gric_cluster_t *ctx)
{
    size_t old_fr = ctx->maxnbfr;
    size_t new_fr = (old_fr < 16) ? 16 : old_fr * 2;
    ClusterState *st = &ctx->state;

    if (safe_realloc_buf((void **)&st->assignments, new_fr * sizeof(int)) != 0 ||
        safe_realloc_buf((void **)&st->assignment_dists, new_fr * sizeof(double)) != 0 ||
        safe_realloc_buf((void **)&st->frame_infos, new_fr * sizeof(FrameInfo)) != 0)
    {
        return -1;
    }

    for (size_t i = old_fr; i < new_fr; i++)
    {
        st->assignments[i] = -1;
    }
    memset(&st->assignment_dists[old_fr], 0, (new_fr - old_fr) * sizeof(double));
    memset(&st->frame_infos[old_fr], 0, (new_fr - old_fr) * sizeof(FrameInfo));
    st->frame_capacity = (long)new_fr;
    ctx->maxnbfr = new_fr;
    ctx->config.input.maxnbfr = (long)new_fr;
    return 0;
}

/**
 * reset_telemetry_counters() - Zero scalar telemetry metrics while preserving arrays.
 * @t:    Telemetry structure to reset.
 * @sz_N: Cluster capacity dimension.
 */
static void reset_telemetry_counters(
    ClusterTelemetry *t,
    size_t            sz_N)
{
    double  *p_sum   = t->pruned_fraction_sum;
    long    *s_cnt   = t->step_counts;
    long    *d_cnt   = t->dist_counts;
    long    *p_cnt   = t->pruned_counts_by_dist;
    long    *q_cnt   = t->cluster_query_counts;
    int      max_s   = t->max_steps_recorded;
    uint64_t memo_cap = t->memo_cache_capacity;

    memset(t, 0, sizeof(ClusterTelemetry));
    t->pruned_fraction_sum   = p_sum;
    t->step_counts           = s_cnt;
    t->dist_counts           = d_cnt;
    t->pruned_counts_by_dist = p_cnt;
    t->cluster_query_counts  = q_cnt;
    t->max_steps_recorded    = max_s;
    t->memo_cache_capacity   = memo_cap;

    if (p_sum != NULL)
    {
        memset(p_sum, 0, sz_N * sizeof(double));
    }
    if (s_cnt != NULL)
    {
        memset(s_cnt, 0, sz_N * sizeof(long));
    }
    if (d_cnt != NULL)
    {
        memset(d_cnt, 0, (sz_N + 1) * sizeof(long));
    }
    if (p_cnt != NULL)
    {
        memset(p_cnt, 0, (sz_N + 1) * sizeof(long));
    }
    if (q_cnt != NULL)
    {
        memset(q_cnt, 0, sz_N * sizeof(long));
    }
}

void gric_reset_session_state(
    gric_cluster_t *ctx)
{
    ClusterState   *st   = &ctx->state;
    ClusterScratch *s    = &st->scratch;
    size_t          sz_N = (size_t)ctx->config.algo.maxnbclust;

    for (size_t i = 0; i < sz_N; i++)
    {
        free(st->clusters[i].anchor.data);
        if (st->anchor_matrix_sq8 == NULL)
        {
            free(st->clusters[i].anchor_sq8);
        }
        if (st->anchor_matrix_sq16 == NULL)
        {
            free(st->clusters[i].anchor_sq16);
        }
        if (st->anchor_matrix_eq16 == NULL)
        {
            free(st->clusters[i].anchor_eq16);
        }
        if (st->cluster_visitors != NULL)
        {
            free(st->cluster_visitors[i].records);
        }
    }
    memset(st->clusters, 0, sz_N * sizeof(Cluster));
    if (st->cluster_visitors != NULL)
    {
        memset(st->cluster_visitors, 0, sz_N * sizeof(VisitorList));
    }

    frame_info_arena_destroy(&st->frame_info_arena);
    frame_info_arena_init(&st->frame_info_arena, FRAME_INFO_ARENA_DEFAULT_CHUNK_SIZE);

    for (size_t i = 0; i < ctx->maxnbfr; i++)
    {
        st->assignments[i] = -1;
    }
    if (st->assignment_dists != NULL)
    {
        memset(st->assignment_dists, 0, ctx->maxnbfr * sizeof(double));
    }
    if (st->frame_infos != NULL)
    {
        memset(st->frame_infos, 0, ctx->maxnbfr * sizeof(FrameInfo));
    }
    if (st->transition_matrix != NULL)
    {
        memset(st->transition_matrix, 0, sz_N * sz_N * sizeof(long));
    }
    if (s->consistency_mask != NULL)
    {
        memset(s->consistency_mask, 0, sz_N * sz_N * ((sz_N + 63) / 64) * sizeof(uint64_t));
    }
    if (s->cluster_probs != NULL)
    {
        memset(s->cluster_probs, 0, sz_N * sizeof(double));
    }
    if (s->pred_probs != NULL)
    {
        memset(s->pred_probs, 0, sz_N * sizeof(double));
    }
    if (s->mixed_probs != NULL)
    {
        memset(s->mixed_probs, 0, sz_N * sizeof(double));
    }
    if (s->clmembflag != NULL)
    {
        memset(s->clmembflag, 0, sz_N * sizeof(int));
    }
    if (s->current_gprobs != NULL)
    {
        memset(s->current_gprobs, 0, sz_N * sizeof(double));
    }

    s->probsorted_count               = 0;
    s->num_active_clusters            = 0;
    s->tuple_pred_count               = 0;
    s->refine_queue_size              = 0;
    s->refine_queue_idx               = 0;
    s->refine_queue_last_num_clusters = 0;
    if (s->memo_table.entries != NULL)
    {
        quant_memo_clear(&s->memo_table);
    }

    st->num_clusters    = 0;
    st->sq8_calibrated  = 0;
    st->sq16_calibrated = 0;
    st->eq16_calibrated = 0;
    ctx->current_frame_id = 0;
    ctx->prev_assigned    = -1;

    dcc_reset_matrix(st, ctx->config.optim.sparse_dcc_mode);
    reset_telemetry_counters(&st->telemetry, sz_N);
}

/**
 * scan_loaded_anchors_minmax() - Compute dynamic range across all K loaded anchors.
 * @ctx:     Active clustering session.
 * @K:       Number of loaded clusters.
 * @out_min: Output minimum coordinate value.
 * @out_max: Output maximum coordinate value.
 */
static void scan_loaded_anchors_minmax(
    const gric_cluster_t *ctx,
    int                   K,
    float                *out_min,
    float                *out_max)
{
    float min_v = FLT_MAX;
    float max_v = -FLT_MAX;
    size_t ndim = ctx->ndim;

    for (int c = 0; c < K; c++)
    {
        const Frame *a = &ctx->state.clusters[c].anchor;
        if (a->is_double)
        {
            const double *dptr = (const double *)a->data;
            for (size_t d = 0; d < ndim; d++)
            {
                float v = (float)dptr[d];
                if (v < min_v)
                {
                    min_v = v;
                }
                if (v > max_v)
                {
                    max_v = v;
                }
            }
        }
        else
        {
            const float *fptr = (const float *)a->data;
            for (size_t d = 0; d < ndim; d++)
            {
                float v = fptr[d];
                if (v < min_v)
                {
                    min_v = v;
                }
                if (v > max_v)
                {
                    max_v = v;
                }
            }
        }
    }
    *out_min = min_v;
    *out_max = max_v;
}

/**
 * populate_loaded_float_matrix() - Populate contiguous float anchors and L2 norms.
 * @ctx: Active clustering session.
 * @K:   Number of loaded clusters.
 *
 * Return: 0 on success, or -1 on allocation failure.
 */
static int populate_loaded_float_matrix(
    gric_cluster_t *ctx,
    int             K)
{
    ClusterState *st   = &ctx->state;
    size_t        ndim = ctx->ndim;
    size_t        cap  = (size_t)ctx->config.algo.maxnbclust;

    if (st->anchor_matrix_float == NULL &&
        posix_memalign((void **)&st->anchor_matrix_float, 64, cap * ndim * sizeof(float)) != 0)
    {
        return -1;
    }
    if (st->anchor_norms_float == NULL &&
        posix_memalign((void **)&st->anchor_norms_float, 64, cap * sizeof(float)) != 0)
    {
        return -1;
    }

    for (int c = 0; c < K; c++)
    {
        const float *src = (const float *)st->clusters[c].anchor.data;
        memcpy(st->anchor_matrix_float + (size_t)c * ndim, src, ndim * sizeof(float));
        float norm_sq = 0.0f;
        for (size_t d = 0; d < ndim; d++)
        {
            norm_sq += src[d] * src[d];
        }
        st->anchor_norms_float[c] = norm_sq;
    }
    return 0;
}

/**
 * calibrate_loaded_sq16() - Calibrate and quantize loaded anchors for SQ16 mode.
 * @ctx:   Active clustering session.
 * @K:     Number of loaded clusters.
 * @min_v: Minimum anchor coordinate.
 * @max_v: Maximum anchor coordinate.
 *
 * Return: 0 on success, or -1 on allocation failure.
 */
static int calibrate_loaded_sq16(
    gric_cluster_t *ctx,
    int             K,
    float           min_v,
    float           max_v)
{
    ClusterState *st   = &ctx->state;
    size_t        ndim = ctx->ndim;
    size_t        cap  = (size_t)ctx->config.algo.maxnbclust;
    size_t        intl = ((cap + 7) / 8) * ((ndim + 1) / 2) * 8;

    sq16_init_params(&ctx->config.optim.sq16_params, min_v, max_v, (long)ndim);
    if (st->anchor_matrix_sq16 == NULL &&
        posix_memalign((void **)&st->anchor_matrix_sq16, 64, cap * ndim * sizeof(int16_t)) != 0)
    {
        return -1;
    }
    if (st->anchor_matrix_sq16_interleaved == NULL)
    {
        if (posix_memalign((void **)&st->anchor_matrix_sq16_interleaved, 64,
                           intl * sizeof(int32_t)) != 0)
        {
            return -1;
        }
    }
    memset(st->anchor_matrix_sq16_interleaved, 0, intl * sizeof(int32_t));

    for (int c = 0; c < K; c++)
    {
        int16_t *dst = st->anchor_matrix_sq16 + (size_t)c * ndim;
        if (st->clusters[c].anchor.is_double)
        {
            sq16_quantize_double((const double *)st->clusters[c].anchor.data, dst,
                                 &ctx->config.optim.sq16_params);
        }
        else
        {
            sq16_quantize_float((const float *)st->clusters[c].anchor.data, dst,
                                &ctx->config.optim.sq16_params);
        }
        st->clusters[c].anchor_sq16 = dst;
        sq16_set_anchor_interleaved(st->anchor_matrix_sq16_interleaved, c, dst, (long)ndim);
    }
    st->sq16_calibrated = 1;
    return 0;
}

/**
 * calibrate_loaded_eq16() - Calibrate and quantize loaded anchors for EQ16 mode.
 * @ctx:   Active clustering session.
 * @K:     Number of loaded clusters.
 * @min_v: Minimum anchor coordinate.
 * @max_v: Maximum anchor coordinate.
 *
 * Return: 0 on success, or -1 on allocation failure.
 */
static int calibrate_loaded_eq16(
    gric_cluster_t *ctx,
    int             K,
    float           min_v,
    float           max_v)
{
    ClusterState *st   = &ctx->state;
    size_t        ndim = ctx->ndim;
    size_t        cap  = (size_t)ctx->config.algo.maxnbclust;
    size_t        intl = ((cap + 7) / 8) * ((ndim + 1) / 2) * 8;

    eq16_init_params(&ctx->config.optim.eq16_params, min_v, max_v, (long)ndim);
    if (st->anchor_matrix_eq16 == NULL &&
        posix_memalign((void **)&st->anchor_matrix_eq16, 64, cap * ndim * sizeof(int16_t)) != 0)
    {
        return -1;
    }
    if (st->anchor_matrix_eq16_interleaved == NULL)
    {
        if (posix_memalign((void **)&st->anchor_matrix_eq16_interleaved, 64,
                           intl * sizeof(int32_t)) != 0)
        {
            return -1;
        }
    }
    memset(st->anchor_matrix_eq16_interleaved, 0, intl * sizeof(int32_t));

    for (int c = 0; c < K; c++)
    {
        int16_t *dst = st->anchor_matrix_eq16 + (size_t)c * ndim;
        if (st->clusters[c].anchor.is_double)
        {
            eq16_quantize_double((const double *)st->clusters[c].anchor.data, dst,
                                 &ctx->config.optim.eq16_params);
        }
        else
        {
            eq16_quantize_float((const float *)st->clusters[c].anchor.data, dst,
                                &ctx->config.optim.eq16_params);
        }
        st->clusters[c].anchor_eq16 = dst;
        eq16_set_anchor_interleaved(st->anchor_matrix_eq16_interleaved, c, dst, (long)ndim);
    }
    st->eq16_calibrated = 1;
    return 0;
}

int gric_finalize_loaded_anchors(
    gric_cluster_t *ctx,
    int             K)
{
    if (K <= 0)
    {
        return 0;
    }
    if (!ctx->config.algo.use_double && populate_loaded_float_matrix(ctx, K) != 0)
    {
        return -1;
    }

    float min_v = 0.0f;
    float max_v = 1.0f;
    if (ctx->config.optim.use_sq16 || ctx->config.optim.use_eq16 || ctx->config.optim.use_sq8)
    {
        scan_loaded_anchors_minmax(ctx, K, &min_v, &max_v);
    }
    if (ctx->config.optim.use_sq16 && calibrate_loaded_sq16(ctx, K, min_v, max_v) != 0)
    {
        return -1;
    }
    if (ctx->config.optim.use_eq16 && calibrate_loaded_eq16(ctx, K, min_v, max_v) != 0)
    {
        return -1;
    }
    if (ctx->config.optim.use_sq8)
    {
        ClusterState *st   = &ctx->state;
        size_t        ndim = ctx->ndim;
        size_t        cap  = (size_t)ctx->config.algo.maxnbclust;
        sq8_init_params(&ctx->config.optim.sq8_params, min_v, max_v, (long)ndim);
        if (st->anchor_matrix_sq8 == NULL &&
            posix_memalign((void **)&st->anchor_matrix_sq8, 64, cap * ndim * sizeof(uint8_t)) != 0)
        {
            return -1;
        }
        for (int c = 0; c < K; c++)
        {
            uint8_t *dst = st->anchor_matrix_sq8 + (size_t)c * ndim;
            if (st->clusters[c].anchor.is_double)
            {
                sq8_quantize_double((const double *)st->clusters[c].anchor.data, dst,
                                    &ctx->config.optim.sq8_params);
            }
            else
            {
                sq8_quantize_float((const float *)st->clusters[c].anchor.data, dst,
                                   &ctx->config.optim.sq8_params);
            }
            st->clusters[c].anchor_sq8 = dst;
        }
        st->sq8_calibrated = 1;
    }
    return 0;
}
