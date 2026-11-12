/**
 * @file tile_state.c
 * @brief Implementation of per-tile clustering state
 *        allocation, teardown, and configuration loading.
 */

#define _POSIX_C_SOURCE 200809L
#include "tile_state.h"
#include "cluster_dcc.h"
#include "frame_info_arena.h"
#include "gric_mem.h"
#include "quant_memo.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/**
 * tile_state_free_scratch_and_telem() - Release scratch and telemetry arrays of a tile.
 * @ts: TileState whose scratch and telemetry buffers are released.
 */
static void tile_state_free_scratch_and_telem(TileState *ts)
{
    ClusterScratch *s = &ts->state.scratch;
    free(s->current_gprobs);
    free(s->probsortedclindex);
    free(s->cluster_probs);
    free(s->pred_probs);
    free(s->clmembflag);
    free(s->active_clusters);
    free(s->mixed_probs);
    free(s->consistency_mask);
    free(s->entropy_p_current);
    free(s->entropy_candidates);
    free(s->entropy_prob_scores);
    free(s->entropy_prune_scores);
    free(s->entropy_active_indices);
    free(s->entropy_plog2p);
    free(s->entropy_visited);
    free(s->refine_queue);
    free(s->tuple_pred_candidates);
    free(s->pred_candidates);
    free(s->local_candidates);
    free(s->sq16_cand_indices);
    free((void *)s->sq16_anchor_ptrs);
    free(s->d_min_scratch);
    free(s->d_max_scratch);
    if (s->memo_table.entries != NULL)
    {
        quant_memo_free(&s->memo_table);
    }
    memset(s, 0, sizeof(*s));

    ClusterTelemetry *t = &ts->state.telemetry;
    free(t->pruned_fraction_sum);
    free(t->step_counts);
    free(t->dist_counts);
    free(t->pruned_counts_by_dist);
    free(t->cluster_query_counts);
    t->pruned_fraction_sum = NULL;
    t->step_counts = NULL;
    t->dist_counts = NULL;
    t->pruned_counts_by_dist = NULL;
    t->cluster_query_counts = NULL;
}

/**
 * tile_state_free_cluster_bufs() - Release all maxnbclust-dependent buffers of a tile.
 * @ts: TileState to clean up.
 */
static void tile_state_free_cluster_bufs(TileState *ts)
{
    ClusterState *st = &ts->state;
    int cap = (ts->alloc_maxnbclust > st->num_clusters)
                  ? ts->alloc_maxnbclust
                  : st->num_clusters;

    if (st->clusters != NULL)
    {
        for (int c = 0; c < cap; c++)
        {
            Frame *anc = &st->clusters[c].anchor;
            if (anc->data != NULL && !anc->is_mmap && !anc->is_borrowed)
            {
                free(anc->data);
            }
            if (st->anchor_matrix_sq8 == NULL)
            {
                free(st->clusters[c].anchor_sq8);
            }
            if (st->anchor_matrix_sq16 == NULL)
            {
                free(st->clusters[c].anchor_sq16);
            }
            if (st->anchor_matrix_eq16 == NULL)
            {
                free(st->clusters[c].anchor_eq16);
            }
        }
        free(st->clusters);
        st->clusters = NULL;
    }

    if (st->cluster_visitors != NULL)
    {
        for (int c = 0; c < cap; c++)
        {
            free(st->cluster_visitors[c].records);
        }
        free(st->cluster_visitors);
        st->cluster_visitors = NULL;
    }

    dcc_free_matrix(st);
    free(st->transition_matrix);
    st->transition_matrix = NULL;
    free(st->anchor_matrix_sq8);
    st->anchor_matrix_sq8 = NULL;
    free(st->anchor_matrix_sq16);
    st->anchor_matrix_sq16 = NULL;
    free(st->anchor_matrix_eq16);
    st->anchor_matrix_eq16 = NULL;
    free(st->anchor_matrix_sq16_interleaved);
    st->anchor_matrix_sq16_interleaved = NULL;
    free(st->anchor_matrix_eq16_interleaved);
    st->anchor_matrix_eq16_interleaved = NULL;
    free(st->anchor_matrix_adc_interleaved);
    st->anchor_matrix_adc_interleaved = NULL;
    free(st->anchor_matrix_float);
    st->anchor_matrix_float = NULL;
    free(st->anchor_norms_float);
    st->anchor_norms_float = NULL;

    tile_state_free_scratch_and_telem(ts);

    free(ts->pass1_posterior);
    ts->pass1_posterior = NULL;
    free(ts->temp_indices);
    ts->temp_indices = NULL;
    free(ts->temp_dists);
    ts->temp_dists = NULL;
    free(ts->sorting_candidates);
    ts->sorting_candidates = NULL;
    free(ts->verbose_candidates);
    ts->verbose_candidates = NULL;
    free(ts->st_scores);
    ts->st_scores = NULL;
    ts->st_clust_cap = 0;
    ts->alloc_maxnbclust = 0;
}

/**
 * tile_state_alloc_scratch() - Allocate ClusterScratch buffers for a tile.
 * @ts: TileState receiving scratch buffers.
 * @mc: Cluster capacity (maxnbclust).
 *
 * Return: 0 on success, -1 on allocation failure.
 */
static int tile_state_alloc_scratch(
    TileState *ts,
    size_t     mc)
{
    ClusterScratch *s = &ts->state.scratch;
    int maxnbc = (int)mc;
    size_t pred_cap = (size_t)(ts->config.optim.pred_n > 0 ? ts->config.optim.pred_n : 16);
    if (pred_cap < mc)
    {
        pred_cap = mc;
    }

    int use_sq16 = ts->config.optim.use_sq16 || ts->config.output.dcc_sq16_output;
    dcc_init_matrix(&ts->state, mc, ts->config.optim.sparse_dcc_mode, use_sq16);
    s->dcc_sq16_scale = (ts->config.algo.rlim > 0.0) ? (16384.0 / ts->config.algo.rlim) : 0.0;

    if (posix_memalign((void **)&s->cluster_probs, 64, mc * sizeof(double)) != 0)
    {
        s->cluster_probs = NULL;
        return -1;
    }
    memset(s->cluster_probs, 0, mc * sizeof(double));

    if (ts->config.optim.pred_mode)
    {
        if (posix_memalign((void **)&s->pred_probs, 64, mc * sizeof(double)) != 0)
        {
            s->pred_probs = NULL;
            return -1;
        }
        memset(s->pred_probs, 0, mc * sizeof(double));
    }

    if (ts->config.optim.entropy_mode > 0)
    {
        size_t cw = mc * mc * (size_t)((maxnbc + 63) / 64);
        s->consistency_mask = calloc(cw, sizeof(uint64_t));
        if (s->consistency_mask == NULL)
        {
            return -1;
        }
    }

    s->current_gprobs = malloc(mc * sizeof(double));
    s->probsortedclindex = malloc(mc * sizeof(int));
    s->clmembflag = malloc(mc * sizeof(int));
    s->active_clusters = malloc(mc * sizeof(int));
    s->mixed_probs = calloc(mc, sizeof(double));
    s->entropy_p_current = malloc(mc * sizeof(double));
    s->entropy_candidates = malloc(mc * sizeof(Candidate));
    s->entropy_prob_scores = malloc(mc * sizeof(TargetScore));
    s->entropy_prune_scores = malloc(mc * sizeof(TargetScore));
    s->entropy_active_indices = malloc(mc * sizeof(int));
    s->entropy_plog2p = malloc(mc * sizeof(double));
    s->entropy_visited = malloc(mc * sizeof(uint8_t));
    s->refine_queue = malloc(1024 * sizeof(Candidate));
    s->refine_queue_capacity = 1024;
    s->tuple_pred_candidates = malloc(mc * sizeof(int));
    s->pred_candidates = malloc(pred_cap * sizeof(int));
    s->local_candidates = malloc(pred_cap * sizeof(int));
    s->sq16_cand_indices = malloc(mc * sizeof(int));
    s->sq16_anchor_ptrs = malloc(mc * sizeof(const int16_t *));
    s->d_min_scratch = malloc(mc * sizeof(double));
    s->d_max_scratch = malloc(mc * sizeof(double));

    if (!s->current_gprobs || !s->probsortedclindex || !s->clmembflag ||
        !s->active_clusters || !s->mixed_probs || !s->entropy_p_current ||
        !s->entropy_candidates || !s->entropy_prob_scores || !s->entropy_prune_scores ||
        !s->entropy_active_indices || !s->entropy_plog2p || !s->entropy_visited ||
        !s->refine_queue || !s->tuple_pred_candidates || !s->pred_candidates ||
        !s->local_candidates || !s->sq16_cand_indices || !s->sq16_anchor_ptrs ||
        !s->d_min_scratch || !s->d_max_scratch)
    {
        return -1;
    }
    return 0;
}

/**
 * tile_state_alloc_cluster_bufs() - Allocate all maxnbclust-dependent buffers for a tile.
 * @ts:     TileState to allocate.
 * @maxnbc: Cluster capacity (maxnbclust).
 *
 * Return: 0 on success, -1 on allocation failure.
 */
static int tile_state_alloc_cluster_bufs(
    TileState *ts,
    int        maxnbc)
{
    if (maxnbc <= 0)
    {
        return -1;
    }
    size_t mc = (size_t)maxnbc;
    size_t pairs = mc * mc;

    ts->alloc_maxnbclust = maxnbc;
    ts->state.clusters = calloc(mc, sizeof(Cluster));
    ts->state.cluster_visitors = calloc(mc, sizeof(VisitorList));
    ts->state.transition_matrix = calloc(pairs, sizeof(long));
    if (!ts->state.clusters || !ts->state.cluster_visitors || !ts->state.transition_matrix)
    {
        return -1;
    }

    if (tile_state_alloc_scratch(ts, mc) != 0)
    {
        return -1;
    }

    ClusterTelemetry *t = &ts->state.telemetry;
    t->max_steps_recorded = maxnbc;
    t->pruned_fraction_sum = calloc(mc, sizeof(double));
    t->step_counts = calloc(mc, sizeof(long));
    t->dist_counts = calloc(mc + 1, sizeof(long));
    t->pruned_counts_by_dist = calloc(mc + 1, sizeof(long));
    t->cluster_query_counts = calloc(mc, sizeof(long));

    ts->pass1_posterior = calloc(mc, sizeof(double));
    ts->temp_indices = malloc(mc * sizeof(int));
    ts->temp_dists = malloc(mc * sizeof(double));
    ts->sorting_candidates = malloc(mc * sizeof(Candidate));
    ts->st_scores = calloc(mc, sizeof(double));
    ts->st_clust_cap = maxnbc;

    if (!t->pruned_fraction_sum || !t->step_counts || !t->dist_counts ||
        !t->pruned_counts_by_dist || !t->cluster_query_counts || !ts->pass1_posterior ||
        !ts->temp_indices || !ts->temp_dists || !ts->sorting_candidates || !ts->st_scores)
    {
        return -1;
    }
    return 0;
}

/**
 * tile_state_init_one() - Initialise a single TileState within MultiTileState.
 * @mts:     Parent MultiTileState.
 * @m:       Tile index.
 * @global:  Global clustering configuration.
 * @tm:      Spatial partition TileMap.
 * @maxnbfr: Maximum number of frames to track.
 *
 * Return: 0 on success, -1 on allocation failure.
 */
static int tile_state_init_one(
    MultiTileState *mts,
    int             m,
    ClusterConfig  *global,
    TileMap        *tm,
    long            maxnbfr)
{
    TileState *ts = &mts->tile_states[m];
    int M = mts->num_tiles;

    ts->tile_id = m;
    ts->num_tiles = M;
    ts->tile_def = &tm->tiles[m];
    ts->config = *global;
    memset(&ts->state, 0, sizeof(ts->state));

    if (tile_state_alloc_cluster_bufs(ts, global->algo.maxnbclust) != 0)
    {
        return -1;
    }

    ts->state.assignments = malloc((size_t)maxnbfr * sizeof(int));
    ts->state.assignment_dists = calloc((size_t)maxnbfr, sizeof(double));
    ts->state.frame_infos = calloc((size_t)maxnbfr, sizeof(FrameInfo));
    ts->state.frame_capacity = maxnbfr;
    frame_info_arena_init(&ts->state.frame_info_arena, FRAME_INFO_ARENA_DEFAULT_CHUNK_SIZE);
    if (!ts->state.assignments || !ts->state.assignment_dists || !ts->state.frame_infos)
    {
        return -1;
    }
    for (long i = 0; i < maxnbfr; i++)
    {
        ts->state.assignments[i] = -1;
    }

    size_t elem_sz = global->algo.use_double ? sizeof(double) : sizeof(float);
    size_t raw_bytes = (size_t)tm->tiles[m].num_pixels * elem_sz;
    size_t alloc_bytes = (raw_bytes < 64) ? 64 : ((raw_bytes + 63) & ~(size_t)63);
    if (posix_memalign(&ts->tile_frame_buf, 64, alloc_bytes) != 0)
    {
        ts->tile_frame_buf = NULL;
        return -1;
    }
    memset(ts->tile_frame_buf, 0, alloc_bytes);
    ts->tile_frame_buf_cap = alloc_bytes;

    ts->tile_frame.data = NULL;
    ts->tile_frame.width = (long)tm->tiles[m].num_pixels;
    ts->tile_frame.height = 1;
    ts->pass1_assignment = -1;
    ts->prev_assigned_cluster = -1;
    ts->xtile_board = mts->xtile_board;
    ts->cpt = mts->cpt;
    ts->cpt_scale = &mts->cpt_scale;
    ts->mts = mts;

    ts->last_injected_assignment = calloc((size_t)M, sizeof(int));
    ts->st_spatial_key = malloc((size_t)M * sizeof(int));
    ts->st_spatial_mask = malloc((size_t)M * sizeof(int));
    ts->st_temporal_key = malloc((size_t)M * sizeof(int));
    ts->st_tiles_cap = M;
    if (!ts->last_injected_assignment || !ts->st_spatial_key ||
        !ts->st_spatial_mask || !ts->st_temporal_key)
    {
        return -1;
    }
    return 0;
}

/**
 * multitile_init - Allocate and initialise multi-tile state.
 * @global:  Global clustering configuration (copied into each tile).
 * @tm:      Tile map describing the spatial partition.
 * @maxnbfr: Maximum number of frames to record.
 *
 * Return: Pointer to the new MultiTileState, or NULL on allocation failure.
 */
MultiTileState *multitile_init(
    ClusterConfig *global,
    TileMap       *tm,
    long           maxnbfr)
{
    if (global == NULL || tm == NULL || tm->num_tiles <= 0 || maxnbfr <= 0)
    {
        return NULL;
    }

    MultiTileState *mts = calloc(1, sizeof(*mts));
    if (mts == NULL)
    {
        return NULL;
    }

    int M = tm->num_tiles;
    int maxnbc = global->algo.maxnbclust;
    mts->tile_map = tm;
    mts->num_tiles = M;
    mts->max_clusters = maxnbc;

    mts->tile_states = calloc((size_t)M, sizeof(TileState));
    mts->xtile_board = calloc((size_t)M, sizeof(volatile int));
    mts->cpt = calloc((size_t)M * (size_t)maxnbc * (size_t)M * (size_t)maxnbc, sizeof(double));
    if (!mts->tile_states || !mts->xtile_board || !mts->cpt)
    {
        multitile_free(mts);
        return NULL;
    }

    for (int m = 0; m < M; m++)
    {
        if (tile_state_init_one(mts, m, global, tm, maxnbfr) != 0)
        {
            multitile_free(mts);
            return NULL;
        }
    }

    size_t seq_cap = (size_t)(global->optim.pred_len > 8 ? global->optim.pred_len : 8) * (size_t)M;
    mts->pred_recent_seq = malloc(seq_cap * sizeof(int));
    mts->pred_recent_cap = seq_cap;
    mts->pred_accum_cap = (size_t)M * (size_t)maxnbc;
    mts->pred_accum_scores = calloc(mts->pred_accum_cap, sizeof(double));
    mts->pred_cand_list = malloc((size_t)maxnbc * sizeof(Candidate));
    mts->pred_cand_cap = maxnbc;

    mts->tuple_history = calloc((size_t)(maxnbfr * M), sizeof(int));
    mts->occurrence_head = malloc((size_t)(M * maxnbc) * sizeof(int));
    mts->occurrence_prev = malloc((size_t)(maxnbfr * M) * sizeof(int));
    if (!mts->pred_recent_seq || !mts->pred_accum_scores || !mts->pred_cand_list ||
        !mts->tuple_history || !mts->occurrence_head || !mts->occurrence_prev)
    {
        multitile_free(mts);
        return NULL;
    }

    mts->cpt_scale = 1.0;
    mts->tuple_count = 0;
    mts->retrieval_window = global->input.retrieval_window;
    for (int i = 0; i < M * maxnbc; i++)
    {
        mts->occurrence_head[i] = -1;
    }
    for (long i = 0; i < maxnbfr * M; i++)
    {
        mts->occurrence_prev[i] = -1;
    }

    return mts;
}

/**
 * multitile_free - Release all multi-tile resources.
 * @mts: Multi-tile state to free (may be NULL).
 */
void multitile_free(MultiTileState *mts)
{
    if (mts == NULL)
    {
        return;
    }

    if (mts->tile_states != NULL)
    {
        for (int m = 0; m < mts->num_tiles; m++)
        {
            TileState *ts = &mts->tile_states[m];
            ClusterState *st = &ts->state;

            tile_state_free_cluster_bufs(ts);
            frame_info_arena_destroy(&st->frame_info_arena);
            free(st->assignments);
            free(st->assignment_dists);
            free(st->frame_infos);
            free(st->current_frame_sq8);
            free(st->current_frame_sq16);
            free(st->current_frame_eq16);
            free(st->current_frame_eq16_adc);
            free(st->perm_dim);
            free(st->residual_tail);
            free(ts->tile_frame_buf);
            free(ts->last_injected_assignment);
            free(ts->st_spatial_key);
            free(ts->st_spatial_mask);
            free(ts->st_temporal_key);
        }
        free(mts->tile_states);
    }

    free(mts->tuple_history);
    free(mts->occurrence_head);
    free(mts->occurrence_prev);
    free((void *)mts->xtile_board);
    free(mts->cpt);
    free(mts->pred_recent_seq);
    free(mts->pred_accum_scores);
    free(mts->pred_cand_list);
    free(mts);
}

/**
 * multitile_resize_shared_tables() - Grow shared multi-tile CPT and occurrence tables.
 * @mts:     MultiTileState to resize.
 * @max_all: New maximum cluster count across all tiles.
 *
 * Return: 0 on success, -1 on allocation failure.
 */
static int multitile_resize_shared_tables(
    MultiTileState *mts,
    int             max_all)
{
    int M = mts->num_tiles;
    size_t cpt_n = (size_t)M * (size_t)max_all * (size_t)M * (size_t)max_all;
    double *new_cpt = calloc(cpt_n, sizeof(double));
    int *new_head = malloc((size_t)(M * max_all) * sizeof(int));
    double *new_accum = calloc((size_t)M * (size_t)max_all, sizeof(double));
    Candidate *new_cand = malloc((size_t)max_all * sizeof(Candidate));

    if (!new_cpt || !new_head || !new_accum || !new_cand)
    {
        free(new_cpt);
        free(new_head);
        free(new_accum);
        free(new_cand);
        return -1;
    }

    for (int i = 0; i < M * max_all; i++)
    {
        new_head[i] = -1;
    }
    free(mts->cpt);
    mts->cpt = new_cpt;
    for (int m = 0; m < M; m++)
    {
        mts->tile_states[m].cpt = new_cpt;
    }
    free(mts->occurrence_head);
    mts->occurrence_head = new_head;
    free(mts->pred_accum_scores);
    mts->pred_accum_scores = new_accum;
    mts->pred_accum_cap = (size_t)M * (size_t)max_all;
    free(mts->pred_cand_list);
    mts->pred_cand_list = new_cand;
    mts->pred_cand_cap = max_all;
    mts->max_clusters = max_all;
    return 0;
}

/**
 * multitile_load_tile_config - Parse per-tile config file.
 * @mts:  Multi-tile state with allocated tile_states.
 * @path: Path to ASCII config file.
 *
 * Return: 0 on success, -1 on error.
 */
int multitile_load_tile_config(
    MultiTileState *mts,
    const char     *path)
{
    if (mts == NULL || path == NULL)
    {
        return -1;
    }

    FILE *fp = fopen(path, "r");
    if (fp == NULL)
    {
        fprintf(stderr, "ERROR: cannot open tile config '%s'\n", path);
        return -1;
    }

    char line[256];
    int line_num = 0;
    int max_all = mts->max_clusters;

    while (fgets(line, sizeof(line), fp) != NULL)
    {
        line_num++;
        if (line[0] == '#' || line[0] == '\n')
        {
            continue;
        }

        int tid = 0;
        double rlim_val = 0.0;
        int maxnbc = 0;
        int nread = sscanf(line, "%d %lf %d", &tid, &rlim_val, &maxnbc);
        if (nread != 3)
        {
            fprintf(stderr, "WARNING: tile config line %d: expected 3 fields, got %d\n",
                    line_num, nread);
            continue;
        }
        if (tid < 0 || tid >= mts->num_tiles || maxnbc <= 0)
        {
            fprintf(stderr, "WARNING: tile config line %d: invalid tile_id %d or maxnbclust %d\n",
                    line_num, tid, maxnbc);
            continue;
        }

        TileState *ts = &mts->tile_states[tid];
        ts->config.algo.rlim = rlim_val;
        ts->config.algo.maxnbclust = maxnbc;
        ts->state.scratch.dcc_sq16_scale = (rlim_val > 0.0) ? (16384.0 / rlim_val) : 0.0;

        if (maxnbc > ts->alloc_maxnbclust)
        {
            tile_state_free_cluster_bufs(ts);
            if (tile_state_alloc_cluster_bufs(ts, maxnbc) != 0)
            {
                fclose(fp);
                return -1;
            }
        }
        if (maxnbc > max_all)
        {
            max_all = maxnbc;
        }
    }

    fclose(fp);

    if (max_all > mts->max_clusters)
    {
        if (multitile_resize_shared_tables(mts, max_all) != 0)
        {
            return -1;
        }
    }
    return 0;
}
