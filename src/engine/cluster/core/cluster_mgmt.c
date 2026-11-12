/**
 * @file cluster_mgmt.c
 * @brief Active cluster tracking and lifecycle management.
 *
 * Provides functions to register visitors to clusters and to prune or delete empty
 * clusters during the clustering process.
 *
 * Main Functions:
 * - add_visitor: Records that a frame index has visited/been assigned to a cluster.
 * - remove_cluster: Prunes and completely deletes a cluster from the active set.
 */
#define _POSIX_C_SOURCE 200809L
#include "cluster_mgmt.h"
#include "cluster_core.h"
#include "cluster_dcc.h"
#include "cluster_steps.h"
#include "eq16_quant.h"
#include "quant_memo.h"
#include "scalar_quant.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/**
 * add_visitor() - Safely adds a visitor record to a cluster's visitor history.
 * @list:       Pointer to the VisitorList structure.
 * @frame_idx:  Index of the frame to append.
 * @dist:       Distance from frame to cluster anchor.
 * @assignment: Assigned cluster index of the frame (-1 if not yet assigned).
 *
 * Dynamically resizes the record list capacity as needed (doubles capacity,
 * starting at 16). When the list exceeds VISITOR_COMPACT_THRESHOLD entries,
 * compacts to keep only the most recent VISITOR_COMPACT_KEEP entries to
 * prevent unbounded memory growth in long-running sessions.
 */
#define VISITOR_COMPACT_THRESHOLD 2048
#define VISITOR_COMPACT_KEEP      1024

void add_visitor(
    VisitorList *list,
    int          frame_idx,
    double       dist,
    int          assignment)
{
    /* Compact when the list grows too large */
    if (list->count >= VISITOR_COMPACT_THRESHOLD)
    {
        int keep = VISITOR_COMPACT_KEEP;
        int start = list->count - keep;
        memmove(
            list->records,
            list->records + start,
            (size_t)keep * sizeof(VisitorRecord)
        );
        list->count = keep;
    }

    if (list->count >= list->capacity)
    {
        int new_capacity =
            (list->capacity == 0)
                ? 16 : list->capacity * 2;
        VisitorRecord *new_records = (VisitorRecord *)realloc(
            list->records,
            (size_t)new_capacity * sizeof(VisitorRecord)
        );
        if (new_records)
        {
            list->records = new_records;
            list->capacity = new_capacity;
        }
        else
        {
            perror("Failed to realloc visitor list");
            return;
        }
    }
    list->records[list->count].frame = frame_idx;
    list->records[list->count].dist = dist;
    list->records[list->count].assignment = assignment;
    list->count++;
}

/**
 * transition_matrix_swap() - Swap row and column of removed cluster with the last cluster.
 * @tm:           Transition matrix array.
 * @N:            Cluster capacity dimension.
 * @u:            Index of removed cluster.
 * @last:         Index of the last active cluster.
 * @num_clusters: Current number of active clusters.
 */
static void transition_matrix_swap(
    long *tm,
    int   N,
    int   u,
    int   last,
    int   num_clusters)
{
    if (tm == NULL)
    {
        return;
    }

    if (u != last)
    {
        memcpy(&tm[u * N], &tm[last * N], (size_t)N * sizeof(long));
        for (int r = 0; r < num_clusters; r++)
        {
            tm[r * N + u] = tm[r * N + last];
        }
    }

    memset(&tm[last * N], 0, (size_t)N * sizeof(long));
    for (int r = 0; r < N; r++)
    {
        tm[r * N + last] = 0;
    }
}

/**
 * transition_matrix_shift() - Shift rows and columns to compact transition matrix.
 * @tm:              Transition matrix array.
 * @N:               Cluster capacity dimension.
 * @index_to_remove: Index of the cluster being removed.
 * @num_clusters:    Current number of active clusters before removal.
 */
static void transition_matrix_shift(
    long *tm,
    int   N,
    int   index_to_remove,
    int   num_clusters)
{
    if (tm == NULL)
    {
        return;
    }

    int last = num_clusters - 1;
    for (int r = index_to_remove; r < last; r++)
    {
        memcpy(&tm[r * N], &tm[(r + 1) * N], (size_t)N * sizeof(long));
    }

    int count = N - 1 - index_to_remove;
    if (count > 0)
    {
        for (int r = 0; r < last; r++)
        {
            int dest_idx = r * N + index_to_remove;
            int src_idx = r * N + index_to_remove + 1;
            memmove(&tm[dest_idx], &tm[src_idx], (size_t)count * sizeof(long));
        }
    }

    for (int r = 0; r < N; r++)
    {
        tm[last * N + r] = 0;
        tm[r * N + last] = 0;
    }
}

/**
 * remove_cluster_swap() - Evict a cluster using O(1) swap-remove with the last cluster.
 * @state:           Pointer to the active ClusterState.
 * @config:          Pointer to the active ClusterConfig.
 * @index_to_remove: The index of the cluster being deleted.
 * @index_target:    The merge target index, or -1 to discard completely.
 */
/**
 * clamp_tracked_frames() - Compute valid bound for per-frame metadata arrays.
 * @state:  Active ClusterState.
 * @config: Active ClusterConfig.
 *
 * Return: Number of frames safely stored within maxnbfr bounds.
 */
static long clamp_tracked_frames(
    const ClusterState  *state,
    const ClusterConfig *config)
{
    long n = state->telemetry.total_frames_processed;
    if (n > config->input.maxnbfr)
    {
        n = config->input.maxnbfr;
    }
    return (n > 0) ? n : 0;
}

/**
 * reset_eviction_caches() - Invalidate cached queues and memoization after eviction.
 * @state: Active ClusterState.
 */
static void reset_eviction_caches(
    ClusterState *state)
{
    state->scratch.refine_queue_size = 0;
    state->scratch.refine_queue_idx = 0;
    state->scratch.refine_queue_last_num_clusters = 0;
    state->scratch.probsorted_count = 0;
    if (state->scratch.memo_table.entries != NULL)
    {
        quant_memo_clear(&state->scratch.memo_table);
    }
}

/**
 * remap_swap_frame_and_visitors() - Remap assignments, frame_infos, and visitors on swap.
 * @state:      Active ClusterState (before decrementing num_clusters).
 * @config:     Active ClusterConfig.
 * @u:          Evicted cluster index.
 * @last:       Last cluster index swapped into @u.
 * @target_adj: Remapped merge target index (or -1 if discarded).
 */
static void remap_swap_frame_and_visitors(
    ClusterState        *state,
    const ClusterConfig *config,
    int                  u,
    int                  last,
    int                  target_adj)
{
    long max_tracked = clamp_tracked_frames(state, config);
    if (state->assignments != NULL)
    {
        for (long f = 0; f < max_tracked; f++)
        {
            int a = state->assignments[f];
            if (a == u)
            {
                state->assignments[f] = target_adj;
            }
            else if (a == last)
            {
                state->assignments[f] = u;
            }
        }
    }

    if (state->frame_infos != NULL)
    {
        for (long f = 0; f < max_tracked; f++)
        {
            FrameInfo *fi = &state->frame_infos[f];
            if (fi->assignment == u)
            {
                fi->assignment = target_adj;
            }
            else if (fi->assignment == last)
            {
                fi->assignment = u;
            }
            if (fi->cluster_indices == NULL)
            {
                continue;
            }
            int m = 0;
            while (m < fi->num_dists)
            {
                int ci = fi->cluster_indices[m];
                if (ci == u)
                {
                    fi->num_dists--;
                    fi->cluster_indices[m] = fi->cluster_indices[fi->num_dists];
                    if (fi->distances != NULL)
                    {
                        fi->distances[m] = fi->distances[fi->num_dists];
                    }
                }
                else
                {
                    if (ci == last)
                    {
                        fi->cluster_indices[m] = u;
                    }
                    m++;
                }
            }
        }
    }

    if (state->cluster_visitors != NULL)
    {
        for (int cl = 0; cl < last; cl++)
        {
            for (int ii = 0; ii < state->cluster_visitors[cl].count; ii++)
            {
                int a = state->cluster_visitors[cl].records[ii].assignment;
                if (a == u)
                {
                    state->cluster_visitors[cl].records[ii].assignment = target_adj;
                }
                else if (a == last)
                {
                    state->cluster_visitors[cl].records[ii].assignment = u;
                }
            }
        }
    }
}

/**
 * remap_shift_frame_infos() - Remap frame_infos assignments and measured indices on shift.
 * @state:      Active ClusterState.
 * @max_frames: Clamped number of tracked frames.
 * @u:          Removed cluster index.
 * @target_adj: Remapped merge target index (or -1 if discarded).
 */
static void remap_shift_frame_infos(
    ClusterState *state,
    long          max_frames,
    int           u,
    int           target_adj)
{
    if (state->frame_infos == NULL)
    {
        return;
    }
    for (long f = 0; f < max_frames; f++)
    {
        FrameInfo *fi = &state->frame_infos[f];
        if (fi->assignment == u)
        {
            fi->assignment = target_adj;
        }
        else if (fi->assignment > u)
        {
            fi->assignment--;
        }
        if (fi->cluster_indices == NULL)
        {
            continue;
        }
        int m = 0;
        while (m < fi->num_dists)
        {
            int ci = fi->cluster_indices[m];
            if (ci == u)
            {
                fi->num_dists--;
                fi->cluster_indices[m] = fi->cluster_indices[fi->num_dists];
                if (fi->distances != NULL)
                {
                    fi->distances[m] = fi->distances[fi->num_dists];
                }
            }
            else
            {
                if (ci > u)
                {
                    fi->cluster_indices[m] = ci - 1;
                }
                m++;
            }
        }
    }
}

static void remove_cluster_swap(
    ClusterState  *state,
    ClusterConfig *config,
    int            index_to_remove,
    int            index_target)
{
    int u = index_to_remove;
    int last = state->num_clusters - 1;

    if (config->output.verbose_level >= 1)
    {
        printf("Swap-removing cluster %d (Count: %d). Target: %d\n", u,
               state->cluster_visitors[u].count, index_target);
    }

    /* 1. Log or Merge History */
    if (index_target == -1 && config->output.output_discarded)
    {
        FILE *log = fopen("discarded_frames.txt", "a");
        if (log)
        {
            fprintf(log, "# Discarded Cluster %d\n", u);
            for (int ii = 0; ii < state->cluster_visitors[u].count; ii++)
            {
                fprintf(log, "%d ", state->cluster_visitors[u].records[ii].frame);
            }
            fprintf(log, "\n");
            fclose(log);
        }
    }

    /* 2. Free anchor data for cluster u */
    if (state->clusters[u].anchor.data)
    {
        free(state->clusters[u].anchor.data);
        state->clusters[u].anchor.data = NULL;
    }

    if (u < last)
    {
        size_t dim = (size_t)state->clusters[last].anchor.width *
                     (size_t)state->clusters[last].anchor.height;

        if (state->anchor_matrix_sq8 != NULL)
        {
            memcpy(state->anchor_matrix_sq8 + (size_t)u * dim,
                   state->anchor_matrix_sq8 + (size_t)last * dim,
                   dim * sizeof(uint8_t));
        }
        else if (state->clusters[u].anchor_sq8)
        {
            free(state->clusters[u].anchor_sq8);
            state->clusters[u].anchor_sq8 = state->clusters[last].anchor_sq8;
            state->clusters[last].anchor_sq8 = NULL;
        }

        if (state->anchor_matrix_eq16 != NULL)
        {
            memcpy(state->anchor_matrix_eq16 + (size_t)u * dim,
                   state->anchor_matrix_eq16 + (size_t)last * dim,
                   dim * sizeof(int16_t));
        }
        else if (state->clusters[u].anchor_eq16)
        {
            free(state->clusters[u].anchor_eq16);
            state->clusters[u].anchor_eq16 = state->clusters[last].anchor_eq16;
            state->clusters[last].anchor_eq16 = NULL;
        }

        if (state->anchor_matrix_sq16 != NULL)
        {
            memcpy(state->anchor_matrix_sq16 + (size_t)u * dim,
                   state->anchor_matrix_sq16 + (size_t)last * dim,
                   dim * sizeof(int16_t));
        }
        else if (state->clusters[u].anchor_sq16)
        {
            free(state->clusters[u].anchor_sq16);
            state->clusters[u].anchor_sq16 = state->clusters[last].anchor_sq16;
            state->clusters[last].anchor_sq16 = NULL;
        }

        if (state->anchor_matrix_float != NULL)
        {
            memcpy(state->anchor_matrix_float + (size_t)u * dim,
                   state->anchor_matrix_float + (size_t)last * dim,
                   dim * sizeof(float));
        }

        if (state->anchor_norms_float != NULL)
        {
            state->anchor_norms_float[u] = state->anchor_norms_float[last];
        }

        if (state->scratch.cluster_probs != NULL)
        {
            state->scratch.cluster_probs[u] = state->scratch.cluster_probs[last];
        }
        if (state->scratch.pred_probs != NULL)
        {
            state->scratch.pred_probs[u] = state->scratch.pred_probs[last];
        }

        /* Move cluster struct */
        state->clusters[u] = state->clusters[last];
        state->clusters[u].id = u;
        if (state->anchor_matrix_sq8 != NULL)
        {
            state->clusters[u].anchor_sq8 = state->anchor_matrix_sq8 + (size_t)u * dim;
        }
        if (state->anchor_matrix_eq16 != NULL)
        {
            state->clusters[u].anchor_eq16 = state->anchor_matrix_eq16 + (size_t)u * dim;
        }
        if (state->anchor_matrix_sq16 != NULL)
        {
            state->clusters[u].anchor_sq16 = state->anchor_matrix_sq16 + (size_t)u * dim;
        }

        /* Update only swapped slot u in interleaved matrices */
        if (state->anchor_matrix_sq16_interleaved != NULL &&
            state->clusters[u].anchor_sq16 != NULL)
        {
            sq16_set_anchor_interleaved(state->anchor_matrix_sq16_interleaved,
                                        u,
                                        state->clusters[u].anchor_sq16,
                                        (long)dim);
        }
        if (state->anchor_matrix_eq16_interleaved != NULL &&
            state->clusters[u].anchor_eq16 != NULL)
        {
            eq16_set_anchor_interleaved(state->anchor_matrix_eq16_interleaved,
                                        u,
                                        state->clusters[u].anchor_eq16,
                                        (long)dim);
        }
        if (state->anchor_matrix_adc_interleaved != NULL &&
            state->clusters[u].anchor_eq16 != NULL)
        {
            eq16_set_anchor_adc_interleaved(state->anchor_matrix_adc_interleaved,
                                            u,
                                            state->clusters[u].anchor_eq16,
                                            (long)dim);
        }

        /* 3. Move Visitor Lists */
        if (state->cluster_visitors[u].records)
        {
            free(state->cluster_visitors[u].records);
        }
        state->cluster_visitors[u] = state->cluster_visitors[last];
        memset(&state->cluster_visitors[last], 0, sizeof(VisitorList));

        /* 4. Swap DCC rows and columns in O(K) */
        dcc_remove_cluster_swap(state, u);

        /* 5. Swap Transition Matrix */
        transition_matrix_swap(state->transition_matrix, config->algo.maxnbclust,
                               u, last, state->num_clusters);

        /* 6. Remap assignments, frame_infos, and visitor records */
        int target_adj = (index_target == last) ? u : index_target;
        remap_swap_frame_and_visitors(state, config, u, last, target_adj);
    }
    else
    {
        /* u == last */
        if (state->clusters[last].anchor_sq8 && state->anchor_matrix_sq8 == NULL)
        {
            free(state->clusters[last].anchor_sq8);
            state->clusters[last].anchor_sq8 = NULL;
        }
        if (state->clusters[last].anchor_eq16 && state->anchor_matrix_eq16 == NULL)
        {
            free(state->clusters[last].anchor_eq16);
            state->clusters[last].anchor_eq16 = NULL;
        }
        if (state->clusters[last].anchor_sq16 && state->anchor_matrix_sq16 == NULL)
        {
            free(state->clusters[last].anchor_sq16);
            state->clusters[last].anchor_sq16 = NULL;
        }
        if (state->cluster_visitors[last].records)
        {
            free(state->cluster_visitors[last].records);
        }
        memset(&state->cluster_visitors[last], 0, sizeof(VisitorList));

        dcc_remove_cluster_swap(state, last);

        transition_matrix_swap(state->transition_matrix, config->algo.maxnbclust,
                               last, last, state->num_clusters);

        remap_swap_frame_and_visitors(state, config, last, last, index_target);
    }

    memset(&state->clusters[last], 0, sizeof(Cluster));

    // 7. Decrement Num Clusters
    state->num_clusters--;

    // 8. Recompute Geometric Consistency Mask and update DCC count
    recompute_consistency_mask(config, state);

    state->telemetry.dcc_entries_populated = dcc_count_populated_pairs(state);
    reset_eviction_caches(state);
}

/**
 * remove_cluster() - Deletes a cluster from state, optionally merging its history.
 * @state:           Pointer to the active ClusterState.
 * @config:          Pointer to the active ClusterConfig.
 * @index_to_remove: The index of the cluster being deleted.
 * @index_target:    The merge target index, or -1 to discard completely.
 *
 * Reorganizes the active clusters list:
 * 1. Shifts cluster structs, updating cluster IDs.
 * 2. Shifts visitor history arrays.
 * 3. Compacts and shifts the inter-cluster distance matrix (dccarray).
 * 4. Compacts and shifts the inter-cluster transition probability matrix.
 * 5. Rewrites the assignments logs and maps the deleted cluster assignment
 *    either to a new target cluster index (if merging) or -1 (if discarding).
 */
void remove_cluster(
    ClusterState  *state,
    ClusterConfig *config,
    int            index_to_remove,
    int            index_target)
{
    if (index_to_remove < 0 || index_to_remove >= state->num_clusters)
    {
        return;
    }

    if (config->algo.swap_remove)
    {
        remove_cluster_swap(state, config, index_to_remove, index_target);
        return;
    }

    if (config->output.verbose_level >= 1)
    {
        printf("Removing cluster %d (Count: %d). Target: %d\n", index_to_remove,
               state->cluster_visitors[index_to_remove].count, index_target);
    }

    // 1. Log or Merge History
    if (index_target == -1 && config->output.output_discarded)
    {
        FILE *log = fopen("discarded_frames.txt", "a");
        if (log)
        {
            fprintf(log, "# Discarded Cluster %d\n", index_to_remove);
            for (int ii = 0; ii < state->cluster_visitors[index_to_remove].count; ii++)
            {
                fprintf(log, "%d ", state->cluster_visitors[index_to_remove].records[ii].frame);
            }
            fprintf(log, "\n");
            fclose(log);
        }
    } // if (index_target == -1 && config->output.output_discarded)

    // 2. Shift Clusters Array
    if (state->clusters[index_to_remove].anchor.data)
    {
        free(state->clusters[index_to_remove].anchor.data);
    }
    if (state->anchor_matrix_sq8 != NULL)
    {
        size_t dim = (size_t)state->clusters[index_to_remove].anchor.width *
                     (size_t)state->clusters[index_to_remove].anchor.height;
        int remaining = state->num_clusters - 1 - index_to_remove;
        if (remaining > 0 && dim > 0)
        {
            memmove(state->anchor_matrix_sq8 + (size_t)index_to_remove * dim,
                    state->anchor_matrix_sq8 + (size_t)(index_to_remove + 1) * dim,
                    (size_t)remaining * dim * sizeof(uint8_t));
        }
    }
    else if (state->clusters[index_to_remove].anchor_sq8)
    {
        free(state->clusters[index_to_remove].anchor_sq8);
        state->clusters[index_to_remove].anchor_sq8 = NULL;
    }

    if (state->anchor_matrix_eq16 != NULL)
    {
        size_t dim = (size_t)state->clusters[index_to_remove].anchor.width *
                     (size_t)state->clusters[index_to_remove].anchor.height;
        int remaining = state->num_clusters - 1 - index_to_remove;
        if (remaining > 0 && dim > 0)
        {
            memmove(state->anchor_matrix_eq16 + (size_t)index_to_remove * dim,
                    state->anchor_matrix_eq16 + (size_t)(index_to_remove + 1) * dim,
                    (size_t)remaining * dim * sizeof(int16_t));
        }
    }
    else if (state->clusters[index_to_remove].anchor_eq16)
    {
        free(state->clusters[index_to_remove].anchor_eq16);
        state->clusters[index_to_remove].anchor_eq16 = NULL;
    }

    if (state->anchor_matrix_sq16 != NULL)
    {
        size_t dim = (size_t)state->clusters[index_to_remove].anchor.width *
                     (size_t)state->clusters[index_to_remove].anchor.height;
        int remaining = state->num_clusters - 1 - index_to_remove;
        if (remaining > 0 && dim > 0)
        {
            memmove(state->anchor_matrix_sq16 + (size_t)index_to_remove * dim,
                    state->anchor_matrix_sq16 + (size_t)(index_to_remove + 1) * dim,
                    (size_t)remaining * dim * sizeof(int16_t));
        }
    }
    else if (state->clusters[index_to_remove].anchor_sq16)
    {
        free(state->clusters[index_to_remove].anchor_sq16);
        state->clusters[index_to_remove].anchor_sq16 = NULL;
    }

    if (state->anchor_matrix_sq16_interleaved != NULL && state->anchor_matrix_sq16 != NULL)
    {
        long dim = (long)state->clusters[index_to_remove].anchor.width *
                   (long)state->clusters[index_to_remove].anchor.height;
        sq16_rebuild_anchor_interleaved(state->anchor_matrix_sq16_interleaved,
                                        state->anchor_matrix_sq16,
                                        state->num_clusters - 1,
                                        dim);
    }

    if (state->anchor_matrix_eq16_interleaved != NULL && state->anchor_matrix_eq16 != NULL)
    {
        long dim = (long)state->clusters[index_to_remove].anchor.width *
                   (long)state->clusters[index_to_remove].anchor.height;
        eq16_rebuild_anchor_interleaved(state->anchor_matrix_eq16_interleaved,
                                        state->anchor_matrix_eq16,
                                        state->num_clusters - 1,
                                        dim);
    }

    if (state->anchor_matrix_adc_interleaved != NULL && state->anchor_matrix_eq16 != NULL)
    {
        long dim = (long)state->clusters[index_to_remove].anchor.width *
                   (long)state->clusters[index_to_remove].anchor.height;
        eq16_rebuild_anchor_adc_interleaved(state->anchor_matrix_adc_interleaved,
                                            state->anchor_matrix_eq16,
                                            state->num_clusters - 1,
                                            dim);
    }

    if (state->anchor_matrix_float != NULL)
    {
        size_t dim = (size_t)state->clusters[index_to_remove].anchor.width *
                     (size_t)state->clusters[index_to_remove].anchor.height;
        int remaining = state->num_clusters - 1 - index_to_remove;
        if (remaining > 0 && dim > 0)
        {
            memmove(state->anchor_matrix_float + (size_t)index_to_remove * dim,
                    state->anchor_matrix_float + (size_t)(index_to_remove + 1) * dim,
                    (size_t)remaining * dim * sizeof(float));
        }
    }

    if (state->anchor_norms_float != NULL)
    {
        int remaining = state->num_clusters - 1 - index_to_remove;
        if (remaining > 0)
        {
            memmove(state->anchor_norms_float + index_to_remove,
                    state->anchor_norms_float + index_to_remove + 1,
                    (size_t)remaining * sizeof(float));
        }
    }


    if (state->scratch.cluster_probs != NULL)
    {
        int remaining = state->num_clusters - 1 - index_to_remove;
        if (remaining > 0)
        {
            memmove(state->scratch.cluster_probs + index_to_remove,
                    state->scratch.cluster_probs + index_to_remove + 1,
                    (size_t)remaining * sizeof(double));
        }
    }
    if (state->scratch.pred_probs != NULL)
    {
        int remaining = state->num_clusters - 1 - index_to_remove;
        if (remaining > 0)
        {
            memmove(state->scratch.pred_probs + index_to_remove,
                    state->scratch.pred_probs + index_to_remove + 1,
                    (size_t)remaining * sizeof(double));
        }
    }

    // Shift clusters down
    for (int cl_idx = index_to_remove; cl_idx < state->num_clusters - 1; cl_idx++)
    {
        state->clusters[cl_idx] = state->clusters[cl_idx + 1];
        state->clusters[cl_idx].id = cl_idx; // Update ID
        if (state->anchor_matrix_sq8 != NULL)
        {
            size_t dim = (size_t)state->clusters[cl_idx].anchor.width *
                         (size_t)state->clusters[cl_idx].anchor.height;
            state->clusters[cl_idx].anchor_sq8 =
                state->anchor_matrix_sq8 + (size_t)cl_idx * dim;
        }
        if (state->anchor_matrix_eq16 != NULL)
        {
            size_t dim = (size_t)state->clusters[cl_idx].anchor.width *
                         (size_t)state->clusters[cl_idx].anchor.height;
            state->clusters[cl_idx].anchor_eq16 =
                state->anchor_matrix_eq16 + (size_t)cl_idx * dim;
        }
        if (state->anchor_matrix_sq16 != NULL)
        {
            size_t dim = (size_t)state->clusters[cl_idx].anchor.width *
                         (size_t)state->clusters[cl_idx].anchor.height;
            state->clusters[cl_idx].anchor_sq16 =
                state->anchor_matrix_sq16 + (size_t)cl_idx * dim;
        }
    } // for (int cl_idx = index_to_remove; cl_idx < state->num_clusters - 1; cl_idx++)

    // 3. Shift Visitor Lists
    if (state->cluster_visitors[index_to_remove].records)
    {
        free(state->cluster_visitors[index_to_remove].records);
    }
    for (int cl_idx = index_to_remove; cl_idx < state->num_clusters - 1; cl_idx++)
    {
        state->cluster_visitors[cl_idx] = state->cluster_visitors[cl_idx + 1];
    }
    // Zero out the last one (moved)
    memset(&state->cluster_visitors[state->num_clusters - 1], 0, sizeof(VisitorList));

    // 4. Shift DCC Array
    dcc_remove_cluster(state, index_to_remove, config->optim.sparse_dcc_mode);

    int last = state->num_clusters - 1;
    // 5. Shift Transition Matrix
    transition_matrix_shift(state->transition_matrix, config->algo.maxnbclust,
                            index_to_remove, state->num_clusters);
    memset(&state->clusters[last], 0, sizeof(Cluster));

    // 6. Correct Assignments and FrameInfo Update Loop
    int target_adj = -1;
    if (index_target != -1)
    {
        target_adj = (index_target > index_to_remove) ? (index_target - 1) : index_target;
    }
    long max_tracked = clamp_tracked_frames(state, config);
    if (state->assignments != NULL)
    {
        for (long f = 0; f < max_tracked; f++)
        {
            int a = state->assignments[f];
            if (a == index_to_remove)
            {
                state->assignments[f] = target_adj;
            }
            else if (a > index_to_remove)
            {
                state->assignments[f] = a - 1;
            }
        }
    }
    remap_shift_frame_infos(state, max_tracked, index_to_remove, target_adj);

    if (state->cluster_visitors != NULL)
    {
        for (int cl = 0; cl < state->num_clusters - 1; cl++)
        {
            for (int ii = 0; ii < state->cluster_visitors[cl].count; ii++)
            {
                int a = state->cluster_visitors[cl].records[ii].assignment;
                if (a == index_to_remove)
                {
                    state->cluster_visitors[cl].records[ii].assignment = target_adj;
                }
                else if (a > index_to_remove)
                {
                    state->cluster_visitors[cl].records[ii].assignment = a - 1;
                }
            }
        }
    }

    // 7. Decrement Num Clusters
    state->num_clusters--;

    // 8. Recompute Geometric Consistency Mask and update DCC count
    recompute_consistency_mask(config, state);

    state->telemetry.dcc_entries_populated = dcc_count_populated_pairs(state);
    reset_eviction_caches(state);
}

/**
 * frame_assign_to_anchor() - Assign source frame attributes to cluster anchor.
 * @cluster:      Destination Cluster receiving anchor.
 * @source_frame: Source Frame to assign.
 *
 * Purpose & Context ("What is this used for?"):
 * Transfers frame attributes to a cluster anchor. When source_frame uses zero-copy
 * memory-mapped data (is_mmap = 1), allocates an aligned owned buffer so the anchor
 * maintains an independent buffer that can be freed cleanly during cluster cleanup.
 */
void frame_assign_to_anchor(
    Cluster *cluster,
    Frame   *source_frame)
{
    if (cluster == NULL || source_frame == NULL)
    {
        return;
    }

    cluster->anchor = *source_frame;
    if ((source_frame->is_mmap || source_frame->is_borrowed) && source_frame->data != NULL)
    {
        long dim = source_frame->width * source_frame->height;
        size_t elem_size = source_frame->is_double ? sizeof(double) : sizeof(float);
        void *anchor_buf = NULL;
        if (posix_memalign(&anchor_buf, 64, (size_t)dim * elem_size) == 0)
        {
            memcpy(anchor_buf, source_frame->data, (size_t)dim * elem_size);
            cluster->anchor.data = anchor_buf;
            cluster->anchor.is_mmap = 0;
            cluster->anchor.is_borrowed = 0;
        }
    }

    if (!source_frame->is_borrowed)
    {
        source_frame->data = NULL;
        source_frame->is_mmap = 0;
    }
}
