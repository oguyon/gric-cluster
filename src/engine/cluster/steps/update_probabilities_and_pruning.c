/**
 * @file update_probabilities_and_pruning.c
 * @brief Bayesian probability updates and candidate
 *        pruning after distance measurements.
 */
#define _POSIX_C_SOURCE 200809L
#include "cluster_steps.h"
#include "cluster_core.h"
#include "cluster_prune.h"
#include "cluster_bounds.h"
#include "cluster_math.h"
#include "cluster_locator.h"
#include <math.h>
#include <stdlib.h>
#include "cluster_trace.h"

/* OMP_MIN_CLUSTERS — defined in cluster_defs.h */

/**
 * select_te4_historical_anchors() - Select top informative and orthogonal anchors.
 * @cj:           Current cluster index.
 * @dfc:          Distance from current frame to cj.
 * @config:       Clustering config.
 * @state:        Clustering state.
 * @temp_indices: Array of cluster indices measured so far in this frame.
 * @temp_dists:   Array of frame-to-cluster distances.
 * @num_hist:     Number of historical anchors (temp_count - 1).
 * @max_anchors:  Maximum number of anchors to select.
 * @selected:     Output array to store selected historical indices.
 * @out_cap:      Maximum capacity of @selected buffer.
 *
 * Return: Number of selected anchors written to @selected.
 */
static int select_te4_historical_anchors(
    int            cj,
    double         dfc,
    ClusterConfig *config,
    ClusterState  *state,
    const int     *temp_indices,
    const double  *temp_dists,
    int            num_hist,
    int            max_anchors,
    int           *selected,
    int            out_cap)
{
    if (max_anchors > out_cap)
    {
        max_anchors = out_cap;
    }
    if (num_hist <= 0 || max_anchors <= 0)
    {
        return 0;
    }

    if (num_hist <= max_anchors)
    {
        int count = 0;
        for (int p = 0; p < num_hist; p++)
        {
            int cprev = temp_indices[p];
            if (config->optim.sparse_dcc_mode &&
                !dcc_is_measured(state, cj, cprev))
            {
                continue;
            }
            selected[count++] = p;
        }
        return count;
    }

    /* Candidate pool size: check closest anchors */
    int max_pool = max_anchors * 2;
    if (max_pool > 8)
    {
        max_pool = 8;
    }
    if (max_pool > num_hist)
    {
        max_pool = num_hist;
    }

    int pool[8];
    int pool_sz = 0;
    int maxnbc = config->algo.maxnbclust;

    for (int p = 0; p < num_hist; p++)
    {
        int cprev = temp_indices[p];
        if (config->optim.sparse_dcc_mode &&
            !dcc_is_measured(state, cj, cprev))
        {
            continue;
        }

        double d = temp_dists[p];
        if (pool_sz < max_pool)
        {
            int ins = pool_sz;
            while (ins > 0 && temp_dists[pool[ins - 1]] > d)
            {
                pool[ins] = pool[ins - 1];
                ins--;
            }
            pool[ins] = p;
            pool_sz++;
        }
        else if (d < temp_dists[pool[pool_sz - 1]])
        {
            int ins = pool_sz - 1;
            while (ins > 0 && temp_dists[pool[ins - 1]] > d)
            {
                pool[ins] = pool[ins - 1];
                ins--;
            }
            pool[ins] = p;
        }
    }

    if (pool_sz <= max_anchors)
    {
        for (int i = 0; i < pool_sz; i++)
        {
            selected[i] = pool[i];
        }
        return pool_sz;
    }

    /* 1. Pick nearest anchor (pool[0]) for maximum spatial informativeness */
    selected[0] = pool[0];
    int num_sel = 1;

    /* 2. From remaining candidates, pick the one most orthogonal to cj */
    int best_ortho_idx = -1;
    double min_cos_theta = 2.0;

    for (int i = 1; i < pool_sz; i++)
    {
        int p = pool[i];
        int cprev = temp_indices[p];
        double d_ci_cprev = dcc_get_dist(state, cj, cprev);

        if (d_ci_cprev < 0.0 && !config->optim.sparse_dcc_mode)
        {
            d_ci_cprev = get_dist(
                &state->clusters[cj].anchor,
                &state->clusters[cprev].anchor,
                -1, -1.0, -1.0, config, state);
            set_dcc_pair(state, maxnbc, cj, cprev, d_ci_cprev);
        }

        if (d_ci_cprev <= 1e-9)
        {
            continue;
        }

        double cos_theta = 1.0;
        if (dfc > 1e-9 && temp_dists[p] > 1e-9)
        {
            double num = dfc * dfc + temp_dists[p] * temp_dists[p] - d_ci_cprev * d_ci_cprev;
            double denom = 2.0 * dfc * temp_dists[p];
            cos_theta = fabs(num / denom);
            if (cos_theta > 1.0)
            {
                cos_theta = 1.0;
            }
        }

        if (cos_theta < min_cos_theta)
        {
            min_cos_theta = cos_theta;
            best_ortho_idx = i;
        }
    }

    if (best_ortho_idx >= 0)
    {
        selected[num_sel++] = pool[best_ortho_idx];
    }

    /* 3. Fill remaining slots up to max_anchors with other candidates from pool */
    for (int i = 1; i < pool_sz && num_sel < max_anchors; i++)
    {
        if (i == best_ortho_idx)
        {
            continue;
        }
        selected[num_sel++] = pool[i];
    }

    return num_sel;
}

/**
 * prune_te4_with_anchor() - Apply batched 4-point pruning against one historical anchor.
 * @cj:         Most recently measured cluster index.
 * @cprev:      Historical anchor cluster index.
 * @te4_ref:    Precomputed 4-point reference geometry.
 * @config:     Active ClusterConfig.
 * @state:      Active ClusterState.
 * @act:        Active candidate array (compacted in place).
 * @active_cnt: In/out pointer to active candidate count.
 *
 * Return: Number of candidates pruned in this pass.
 */
static long prune_te4_with_anchor(
    int            cj,
    int            cprev,
    const TE4Ref  *te4_ref,
    ClusterConfig *config,
    ClusterState  *state,
    int           *act,
    int           *active_cnt)
{
    long   local_pruned = 0;
    int    n = *active_cnt;
    int    write_idx = 0;
    int    cand_kk[8];
    double d_ci_ck[8], d_cprev_ck[8], min_d_batch[8];
    int    b_cnt = 0;

    for (int idx = 0; idx < n; idx++)
    {
        int kk = act[idx];
        if (kk == cj || kk == cprev)
        {
            act[write_idx++] = kk;
            continue;
        }

        double d1 = 0.0;
        double d2 = 0.0;
        if (config->optim.sparse_dcc_mode)
        {
            if (!dcc_is_measured(state, cj, kk) || !dcc_is_measured(state, cprev, kk))
            {
                act[write_idx++] = kk;
                continue;
            }
            d1 = dcc_get_dist(state, cj, kk);
            d2 = dcc_get_dist(state, cprev, kk);
        }
        else
        {
            d1 = dcc_get_dist(state, cj, kk);
            if (d1 < 0.0)
            {
                d1 = get_dist(&state->clusters[cj].anchor, &state->clusters[kk].anchor,
                              -1, -1.0, -1.0, config, state);
                set_dcc_pair(state, config->algo.maxnbclust, cj, kk, d1);
            }
            d2 = dcc_get_dist(state, cprev, kk);
            if (d2 < 0.0)
            {
                d2 = get_dist(&state->clusters[cprev].anchor, &state->clusters[kk].anchor,
                              -1, -1.0, -1.0, config, state);
                set_dcc_pair(state, config->algo.maxnbclust, cprev, kk, d2);
            }
        }

        cand_kk[b_cnt] = kk;
        d_ci_ck[b_cnt] = d1;
        d_cprev_ck[b_cnt] = d2;
        if (++b_cnt == 8)
        {
            calc_min_dist_4pt_batch(te4_ref, d_ci_ck, d_cprev_ck, min_d_batch, 8);
            for (int b = 0; b < 8; b++)
            {
                int ck = cand_kk[b];
                if (min_d_batch[b] > config->algo.rlim)
                {
                    state->scratch.clmembflag[ck] = 0;
                    state->scratch.entropy_p_current[ck] = 0.0;
                    local_pruned++;
                }
                else
                {
                    act[write_idx++] = ck;
                }
            }
            b_cnt = 0;
        }
    }

    if (b_cnt > 0)
    {
        calc_min_dist_4pt_batch(te4_ref, d_ci_ck, d_cprev_ck, min_d_batch, b_cnt);
        for (int b = 0; b < b_cnt; b++)
        {
            int ck = cand_kk[b];
            if (min_d_batch[b] > config->algo.rlim)
            {
                state->scratch.clmembflag[ck] = 0;
                state->scratch.entropy_p_current[ck] = 0.0;
                local_pruned++;
            }
            else
            {
                act[write_idx++] = ck;
            }
        }
    }

    *active_cnt = write_idx;
    return local_pruned;
}

/**
 * update_probabilities_and_pruning - Prune search space and update geometric priorities.
 * @cj: Cluster index measured in the last step.
 * @dfc: Computed distance to cluster index cj.
 * @config: Config parameters of the clustering execution.
 * @state: Running state of the clustering execution.
 * @temp_indices: Array of cluster indices measured in this frame.
 * @temp_dists: Array of computed distances in this frame.
 * @temp_count: Total count of measurements recorded in this frame.
 *
 * Employs Multi-Point Triangle Inequality heuristics (TE4/TE5) to prune distant
 * cluster candidates (setting clmembflag[cl] = 0). Updates geometric probabilities.
 */
void update_probabilities_and_pruning(
    int            cj,
    double         dfc,
    ClusterConfig *config,
    ClusterState  *state,
    int           *temp_indices,
    double        *temp_dists,
    int            temp_count)
{
    long local_pruned = 0;
    int maxnbc = config->algo.maxnbclust;
    double rlim = config->algo.rlim;

    if (config->optim.sparse_dcc_mode)
    {
        int active_cnt = state->scratch.num_active_clusters;
        int *act = state->scratch.active_clusters;
        int idx = 0;

        while (idx < active_cnt)
        {
            int cl = act[idx];
            double d_min = dcc_get_min(state, cj, cl);
            double d_max = dcc_get_max(state, cj, cl);

            if (d_min - dfc > rlim || (d_max < 1e18 && dfc - d_max > rlim))
            {
                state->scratch.clmembflag[cl] = 0;
                state->scratch.entropy_p_current[cl] = 0.0;
                local_pruned++;
                active_cnt--;
                act[idx] = act[active_cnt];
            }
            else
            {
                idx++;
            }
        }
        state->scratch.num_active_clusters = active_cnt;
    }
    else
    {
        int active_cnt = state->scratch.num_active_clusters;
        int *act = state->scratch.active_clusters;
        int idx = 0;

        if (state->scratch.dcc_sq16_rows != NULL)
        {
            double scale = state->scratch.dcc_sq16_scale;
            int q_dfc = (int)(dfc * scale + 0.5);
            int q_rlim = (int)(rlim * scale);

            while (idx < active_cnt)
            {
                int cl = act[idx];
                uint16_t q_dcc = dcc_get_sq16(state, cj, cl);

                if (q_dcc == DCC_SQ16_UNMEASURED)
                {
                    double dcc = get_dist(
                        &state->clusters[cj].anchor,
                        &state->clusters[cl].anchor,
                        -1, -1.0, -1.0, config, state);
                    set_dcc_pair(state, maxnbc, cj, cl, dcc);
                    q_dcc = dcc_get_sq16(state, cj, cl);
                }

                int diff = abs((int)q_dcc - q_dfc);
                int prune = 0;

                if (diff > q_rlim + 1)
                {
                    prune = 1;
                }
                else if (diff >= q_rlim - 1)
                {
                    /* Boundary verification against exact double */
                    double dcc = dcc_get_dist(state, cj, cl);
                    if (fabs(dcc - dfc) > rlim)
                    {
                        prune = 1;
                    }
                }

                if (prune)
                {
                    state->scratch.clmembflag[cl] = 0;
                    state->scratch.entropy_p_current[cl] = 0.0;
                    local_pruned++;
                    active_cnt--;
                    act[idx] = act[active_cnt];
                }
                else
                {
                    idx++;
                }
            }
        }
        else
        {
            while (idx < active_cnt)
            {
                int cl = act[idx];
                double dcc = dcc_get_dist(state, cj, cl);
                if (dcc < 0.0)
                {
                    dcc = get_dist(
                        &state->clusters[cj].anchor,
                        &state->clusters[cl].anchor,
                        -1, -1.0, -1.0, config, state);
                    set_dcc_pair(state, maxnbc, cj, cl, dcc);
                }

                if (fabs(dcc - dfc) > rlim)
                {
                    state->scratch.clmembflag[cl] = 0;
                    state->scratch.entropy_p_current[cl] = 0.0;
                    local_pruned++;
                    active_cnt--;
                    act[idx] = act[active_cnt];
                }
                else
                {
                    idx++;
                }
            }
        }
        state->scratch.num_active_clusters = active_cnt;
    }
    state->telemetry.clusters_pruned += local_pruned;

    if (state->trace)
    {
        TraceEvent *ev = trace_emit(state->trace, TRACE_PRUNE_3P);
        if (ev)
        {
            ev->pruned_count = local_pruned;
            ev->cluster_id = cj;
            ev->active_remaining = state->scratch.num_active_clusters;
        }
    }

    if (config->optim.te4_mode && temp_count > 1)
    {
        int active_cnt = state->scratch.num_active_clusters;
        int *act = state->scratch.active_clusters;
        long total_pruned_te4 = 0;
        int num_hist = temp_count - 1;
        int max_te4_anchors = config->optim.te4_max_anchors;
        if (max_te4_anchors <= 0)
        {
            max_te4_anchors = num_hist;
        }

        int selected_stack[64];
        int *selected_anchors = selected_stack;
        int selected_cap = 64;
        if (max_te4_anchors > 64)
        {
            int *dyn = (int *)malloc((size_t)max_te4_anchors * sizeof(int));
            if (dyn != NULL)
            {
                selected_anchors = dyn;
                selected_cap = max_te4_anchors;
            }
        }
        int num_selected = select_te4_historical_anchors(
            cj, dfc, config, state, temp_indices, temp_dists,
            num_hist, max_te4_anchors, selected_anchors, selected_cap);

        for (int s = 0; s < num_selected && active_cnt > 0; s++)
        {
            int    p = selected_anchors[s];
            int    cprev = temp_indices[p];
            double d_m_cprev = temp_dists[p];
            double d_ci_cprev = 0.0;

            if (config->optim.sparse_dcc_mode)
            {
                if (!dcc_is_measured(state, cj, cprev))
                {
                    continue;
                }
                d_ci_cprev = dcc_get_dist(state, cj, cprev);
            }
            else
            {
                d_ci_cprev = dcc_get_dist(state, cj, cprev);
                if (d_ci_cprev < 0.0)
                {
                    d_ci_cprev = get_dist(
                        &state->clusters[cj].anchor,
                        &state->clusters[cprev].anchor,
                        -1, -1.0, -1.0, config, state);
                    set_dcc_pair(state, config->algo.maxnbclust, cj, cprev, d_ci_cprev);
                }
            }

            TE4Ref te4_ref;
            calc_te4_ref_init(&te4_ref, dfc, d_m_cprev, d_ci_cprev);
            long local_pruned_te4 = prune_te4_with_anchor(
                cj, cprev, &te4_ref, config, state, act, &active_cnt);

            total_pruned_te4 += local_pruned_te4;
            if (state->trace)
            {
                TraceEvent *ev = trace_emit(state->trace, TRACE_PRUNE_4P);
                if (ev)
                {
                    ev->pruned_count = local_pruned_te4;
                    ev->cluster_id = cj;
                    ev->active_remaining = active_cnt;
                }
            }
        } // for (int s = 0; ...)

        if (selected_anchors != selected_stack)
        {
            free(selected_anchors);
        }
        state->scratch.num_active_clusters = active_cnt;
        state->telemetry.clusters_pruned += total_pruned_te4;
    }

    if (config->optim.te5_mode)
    {
        int active_before = state->scratch.num_active_clusters;

        prune_candidates_te5(config, state, temp_indices, temp_dists, temp_count);

        if (state->trace)
        {
            int active_after = state->scratch.num_active_clusters;

            TraceEvent *ev = trace_emit(state->trace, TRACE_PRUNE_5P);
            if (ev)
            {
                ev->pruned_count = active_before - active_after;
                ev->active_remaining = active_after;
            }
        }
    }

    state->scratch.clmembflag[cj] = 0;
    state->scratch.entropy_p_current[cj] = 0.0;

    /* Ensure cj itself is removed from active list */
    for (int idx = 0; idx < state->scratch.num_active_clusters; idx++)
    {
        if (state->scratch.active_clusters[idx] == cj)
        {
            state->scratch.num_active_clusters--;
            state->scratch.active_clusters[idx] =
                state->scratch.active_clusters[state->scratch.num_active_clusters];
            break;
        }
    }

    int active_cluster_count = state->scratch.num_active_clusters;

    if ((config->optim.gprob_mode || (config->output.distall_mode && state->distall_out) ||
         config->output.verbose_level >= 2) &&
        active_cluster_count > 1)
    {
        update_geometric_probabilities(config, state, cj, dfc);
    }

    /* Apply pruning and soft Bayesian updates to the posterior */
    double sum_p = 0.0;

    if (config->optim.soft_bayesian_mode)
    {
        double sigma = config->optim.soft_bayesian_sigma_coeff * config->algo.rlim;
        double two_sigma_sq = 2.0 * sigma * sigma;
        int N = config->algo.maxnbclust;
        int act_cnt = state->scratch.num_active_clusters;
        int *act = state->scratch.active_clusters;
        int idx = 0;

        while (idx < act_cnt)
        {
            int i = act[idx];
            double dcc = dcc_get_dist(state, cj, i);
            if (dcc < 0.0)
            {
                dcc = get_dist(&state->clusters[cj].anchor, &state->clusters[i].anchor, -1,
                               -1.0, -1.0, config, state);
                set_dcc_pair(state, N, cj, i, dcc);
            }
            double diff = dfc - dcc;
            double x = (diff * diff) / two_sigma_sq;
            double likelihood = 0.0;
            if (x <= 2.0)
            {
                likelihood = 1.0 - x * (0.978371 - x * (0.419481 - x * 0.073231));
            }
            state->scratch.entropy_p_current[i] *= likelihood;
            if (state->scratch.entropy_p_current[i] < 1e-15)
            {
                state->scratch.clmembflag[i] = 0;
                state->scratch.entropy_p_current[i] = 0.0;
                act_cnt--;
                act[idx] = act[act_cnt];
            }
            else
            {
                sum_p += state->scratch.entropy_p_current[i];
                idx++;
            }
        }
        state->scratch.num_active_clusters = act_cnt;
    }
    else
    {
        for (int idx = 0; idx < state->scratch.num_active_clusters; idx++)
        {
            int i = state->scratch.active_clusters[idx];
            sum_p += state->scratch.entropy_p_current[i];
        }
    }

    /* Renormalize posterior */
    if (sum_p > 0.0)
    {
        double inv_sum_p = 1.0 / sum_p;
        for (int idx = 0; idx < state->scratch.num_active_clusters; idx++)
        {
            int i = state->scratch.active_clusters[idx];
            state->scratch.entropy_p_current[i] *= inv_sum_p;
        }
    }
    else
    {
        /* Fallback: flat distribution over remaining active clusters */
        int active_cnt = state->scratch.num_active_clusters;
        if (active_cnt > 0)
        {
            double flat_p = 1.0 / active_cnt;
            for (int idx = 0; idx < active_cnt; idx++)
            {
                int i = state->scratch.active_clusters[idx];
                state->scratch.entropy_p_current[i] = flat_p;
            }
        }
    }
}
