/**
 * @file update_consistency_mask.c
 * @brief Consistency mask maintenance using
 *        triangle inequality bounds.
 */
#define _POSIX_C_SOURCE 200809L
#include "cluster_steps.h"
#include "cluster_core.h"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
/**
 * update_consistency_mask_range() - Update consistency mask for clusters within distance range.
 * @mask:          Bitmask array storing active cluster candidate flags.
 * @dists:         Array of anchor-to-cluster distances.
 * @count:         Number of clusters to evaluate.
 * @measured_dist: Measured distance from current frame to anchor.
 * @rc2:           Twice the cluster radius threshold (2 * rc).
 */
static inline void update_consistency_mask_range(
    uint64_t           *mask,
    const ClusterState *state,
    int                 i,
    int                 count,
    double              measured_dist,
    double              rc2)
{
    double min_bound = measured_dist - rc2;
    double max_bound = measured_dist + rc2;

    int full_words = count / 64;
    for (int w = 0; w < full_words; w++)
    {
        uint64_t word = 0;
        int base_k = w * 64;
        for (int b = 0; b < 64; b++)
        {
            double dist = dcc_get_dist(state, i, base_k + b);
            if (dist >= 0.0 && dist >= min_bound && dist <= max_bound)
            {
                word |= (1ULL << b);
            }
        }
        mask[w] |= word;
    }

    int rem = count % 64;
    if (rem > 0)
    {
        uint64_t word = 0;
        int base_k = full_words * 64;
        for (int b = 0; b < rem; b++)
        {
            double dist = dcc_get_dist(state, i, base_k + b);
            if (dist >= 0.0 && dist >= min_bound && dist <= max_bound)
            {
                word |= (1ULL << b);
            }
        }
        mask[full_words] |= word;
    }
}

/**
 * recompute_consistency_mask - Rebuild the entire geometric consistency mask from scratch.
 * @config: Config parameters of the clustering execution.
 * @state: Running state of the clustering execution.
 *
 * Scans all active cluster triplets (i, j, k) to determine geometric consistency,
 * clearing and rebuilding the entire bitmask. Called during cluster eviction/merges.
 */
void recompute_consistency_mask(
    ClusterConfig *config,
    ClusterState  *state)
{
    if (config->optim.entropy_mode <= 0 || !state->scratch.consistency_mask)
    {
        return;
    }

    int N = config->algo.maxnbclust;
    int words = (N + 63) / 64;
    double rc = config->algo.rlim;

    size_t clear_bytes = (size_t)N * (size_t)N * (size_t)words * sizeof(uint64_t);
    memset(state->scratch.consistency_mask, 0, clear_bytes);

    #pragma omp parallel for if(state->num_clusters >= OMP_MIN_CLUSTERS)
    for (int i = 0; i < state->num_clusters; i++)
    {
        for (int j = 0; j < state->num_clusters; j++)
        {
            uint64_t *mask = &state->scratch.consistency_mask[(i * N + j) * words];

            if (config->optim.sparse_dcc_mode)
            {
                double d_min_ij = dcc_get_min(state, i, j);
                double d_max_ij = dcc_get_max(state, i, j);

                for (int k = 0; k < state->num_clusters; k++)
                {
                    double d_min_ik = dcc_get_min(state, i, k);
                    double d_max_ik = dcc_get_max(state, i, k);

                    double diff1 = d_min_ik - d_max_ij;
                    double diff2 = d_min_ij - d_max_ik;
                    double delta_min = 0.0;
                    if (diff1 > delta_min) delta_min = diff1;
                    if (diff2 > delta_min) delta_min = diff2;

                    /*
                     * Geometric consistency criterion:
                     * a target-hypothesis pair is
                     * consistent if the minimum possible
                     * distance between them (from
                     * triangle inequality bounds) is
                     * within twice the radius limit,
                     * meaning the measurement could
                     * still change the cluster
                     * assignment.
                     */
                    if (delta_min <= 2.0 * rc)
                    {
                        mask[k / 64] |= (1ULL << (k % 64));
                    }
                }
            }
            else
            {
                double measured_dist = dcc_get_dist(state, i, j);
                if (measured_dist >= 0.0)
                {
                    update_consistency_mask_range(
                        mask, state, i,
                        state->num_clusters, measured_dist, 2.0 * rc
                    );
                }
            }
        }
    }
}

/**
 * update_consistency_mask_for_new_cluster - Compute consistency relations for a new cluster.
 * @config: Config parameters of the clustering execution.
 * @state: Running state of the clustering execution.
 * @new_cl: Index of the newly added cluster.
 *
 * Computes and sets consistency bitmask flags involving the new cluster, avoiding
 * full recalculations.
 * Handles cases where the new cluster is the target, hypothesis, or candidate k.
 */
void update_consistency_mask_for_new_cluster(
    ClusterConfig *config,
    ClusterState  *state,
    int            new_cl)
{
    if (config->optim.entropy_mode <= 0 || !state->scratch.consistency_mask)
    {
        return;
    }

    int N = config->algo.maxnbclust;
    int words = (N + 63) / 64;
    double rc = config->algo.rlim;

    // 1. Clear new rows/cols of the consistency mask
    memset(&state->scratch.consistency_mask[(size_t)new_cl * (size_t)N * (size_t)words], 0,
           (size_t)(new_cl + 1) * (size_t)words * sizeof(uint64_t));

    #pragma omp parallel for if(new_cl >= OMP_MIN_CLUSTERS)
    for (int j = 0; j <= new_cl; j++)
    {
        memset(&state->scratch.consistency_mask[(j * N + new_cl) * words], 0,
               (size_t)words * sizeof(uint64_t));
    }

    // Pre-load the row of new_cl using pre-allocated scratch buffers
    int need_free = 0;
    double *d_min_new_k = state->scratch.d_min_scratch;
    double *d_max_new_k = state->scratch.d_max_scratch;
    if (d_min_new_k == NULL || d_max_new_k == NULL)
    {
        d_min_new_k = (double *)malloc((new_cl + 1) * sizeof(double));
        d_max_new_k = (double *)malloc((new_cl + 1) * sizeof(double));
        need_free = 1;
    }
    if (d_min_new_k == NULL || d_max_new_k == NULL)
    {
        if (need_free)
        {
            free(d_min_new_k);
            free(d_max_new_k);
        }
        return;
    }
    for (int k = 0; k <= new_cl; k++)
    {
        d_min_new_k[k] = dcc_get_min(state, new_cl, k);
        d_max_new_k[k] = dcc_get_max(state, new_cl, k);
    }

    // 2. Compute for target_ci = new_cl
    #pragma omp parallel for if(new_cl >= OMP_MIN_CLUSTERS)
    for (int j = 0; j <= new_cl; j++)
    {
        uint64_t *mask = &state->scratch.consistency_mask[(new_cl * N + j) * words];
        if (config->optim.sparse_dcc_mode)
        {
            double d_min_ij = d_min_new_k[j];
            double d_max_ij = d_max_new_k[j];

            for (int k = 0; k <= new_cl; k++)
            {
                double d_min_ik = d_min_new_k[k];
                double d_max_ik = d_max_new_k[k];

                double diff1 = d_min_ik - d_max_ij;
                double diff2 = d_min_ij - d_max_ik;
                double delta_min = 0.0;
                if (diff1 > delta_min) delta_min = diff1;
                if (diff2 > delta_min) delta_min = diff2;

                if (delta_min <= 2.0 * rc)
                {
                    mask[k / 64] |= (1ULL << (k % 64));
                }
            }
        }
        else
        {
            double measured_dist = d_min_new_k[j];
            if (measured_dist >= 0.0)
            {
                update_consistency_mask_range(
                    mask, state, new_cl, new_cl + 1, measured_dist, 2.0 * rc
                );
            }
        }
    }

    // 3. Compute for hypothesis_cj = new_cl (with target_ci < new_cl)
    #pragma omp parallel for if(new_cl >= OMP_MIN_CLUSTERS)
    for (int i = 0; i < new_cl; i++)
    {
        uint64_t *mask = &state->scratch.consistency_mask[(i * N + new_cl) * words];

        if (config->optim.sparse_dcc_mode)
        {
            double d_min_inew = dcc_get_min(state, i, new_cl);
            double d_max_inew = dcc_get_max(state, i, new_cl);

            for (int k = 0; k <= new_cl; k++)
            {
                double d_min_ik = dcc_get_min(state, i, k);
                double d_max_ik = dcc_get_max(state, i, k);

                double diff1 = d_min_ik - d_max_inew;
                double diff2 = d_min_inew - d_max_ik;
                double delta_min = 0.0;
                if (diff1 > delta_min) delta_min = diff1;
                if (diff2 > delta_min) delta_min = diff2;

                if (delta_min <= 2.0 * rc)
                {
                    mask[k / 64] |= (1ULL << (k % 64));
                }
            }
        }
        else
        {
            double measured_dist = dcc_get_dist(state, i, new_cl);
            if (measured_dist >= 0.0)
            {
                update_consistency_mask_range(
                    mask, state, i, new_cl + 1, measured_dist, 2.0 * rc
                );
            }
        }
    }

    // 4. Compute for candidate k = new_cl (with target_ci < new_cl and hypothesis_cj < new_cl)
    int word_offset = new_cl / 64;
    uint64_t bit_mask = 1ULL << (new_cl % 64);

    #pragma omp parallel for if(new_cl >= OMP_MIN_CLUSTERS)
    for (int i = 0; i < new_cl; i++)
    {
        double d_min_inew = dcc_get_min(state, i, new_cl);
        double d_max_inew = dcc_get_max(state, i, new_cl);
        uint64_t *mask_row = &state->scratch.consistency_mask[i * N * words];

        if (config->optim.sparse_dcc_mode)
        {
            for (int j = 0; j < new_cl; j++)
            {
                double d_min_ij = dcc_get_min(state, i, j);
                double d_max_ij = dcc_get_max(state, i, j);

                double diff1 = d_min_inew - d_max_ij;
                double diff2 = d_min_ij - d_max_inew;
                double delta_min = 0.0;
                if (diff1 > delta_min) delta_min = diff1;
                if (diff2 > delta_min) delta_min = diff2;

                if (delta_min <= 2.0 * rc)
                {
                    mask_row[j * words + word_offset] |= bit_mask;
                }
            }
        }
        else
        {
            if (d_min_inew >= 0.0)
            {
                double min_bound = d_min_inew - 2.0 * rc;
                double max_bound = d_min_inew + 2.0 * rc;
                for (int j = 0; j < new_cl; j++)
                {
                    double measured_dist = dcc_get_dist(state, i, j);
                    if (measured_dist >= 0.0 &&
                        measured_dist >= min_bound &&
                        measured_dist <= max_bound)
                    {
                        mask_row[j * words + word_offset] |= bit_mask;
                    }
                }
            }
        }
    }

    if (need_free)
    {
        free(d_min_new_k);
        free(d_max_new_k);
    }
}
