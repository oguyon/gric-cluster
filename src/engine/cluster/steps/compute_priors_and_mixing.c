/**
 * @file compute_priors_and_mixing.c
 * @brief Prior probability computation with geometric,
 *        transition-matrix, and prediction mixing.
 */
#define _POSIX_C_SOURCE 200809L
#include "cluster_steps.h"
#include "cluster_math.h"
#include "framedistance.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "../trace/cluster_trace.h"

static inline void reset_search_scratch(
    ClusterState *state,
    int           num_cl)
{
    for (int i = 0; i < num_cl; i++)
    {
        state->scratch.current_gprobs[i] = 1.0;
        state->scratch.clmembflag[i] = 1;
        state->scratch.active_clusters[i] = i;
    }
}

/**
 * cluster_normalize_probs() - Normalize cluster prior probabilities to sum to 1.0.
 * @probs:        Contiguous array of cluster prior probabilities.
 * @num_clusters: Number of active clusters.
 *
 * Purpose & Context ("What is this used for?"):
 * Invoked during cluster frame processing to normalize prior probability weights
 * so that the sum of all cluster probabilities equals 1.0.
 */
void cluster_normalize_probs(
    double *restrict probs,
    int              num_clusters)
{
    if (probs == NULL || num_clusters <= 0)
    {
        return;
    }

    double sum = 0.0;
    for (int i = 0; i < num_clusters; i++)
    {
        sum += probs[i];
    }

    if (sum <= 0.0)
    {
        double flat_p = 1.0 / (double)num_clusters;
        for (int j = 0; j < num_clusters; j++)
        {
            probs[j] = flat_p;
        }
        return;
    }

    double inv = 1.0 / sum;
    for (int i = 0; i < num_clusters; i++)
    {
        probs[i] *= inv;
    }
}

/**
 * calculate_sequence_match_metric - Compute match metric mAB between two cluster histories.
 * @seq_A_cl: Array of cluster assignments for sequence A.
 * @seq_A_d: Array of anchor distances for sequence A.
 * @seq_B_cl: Array of cluster assignments for sequence B.
 * @seq_B_d: Array of anchor distances for sequence B.
 * @n_p: Sequence length (pattern length).
 * @r_c: Cluster radius threshold.
 * @state: Running state of the clustering execution.
 * @config: Config parameters of the clustering execution.
 *
 * Implements the sequence matching formula comparing historical transitions to predict priors.
 *
 * Return: Double value representing the match probability metric mAB.
 */
static double calculate_sequence_match_metric(
    const int     *seq_A_cl,
    const double  *seq_A_d,
    const int     *seq_B_cl,
    const double  *seq_B_d,
    int            n_p,
    double         r_c,
    ClusterState  *state,
    ClusterConfig *config)
{
    double sum_dmax = 0.0;
    double a_param = 1.0 - 1.0 / n_p;
    double a_weight = 1.0;
    double inv_rc = 1.0 / r_c;

    for (int j = 0; j < n_p; j++)
    {
        int clA = seq_A_cl[j];
        int clB = seq_B_cl[j];
        double dA = seq_A_d[j];
        double dB = seq_B_d[j];

        if (clA < 0 || clA >= state->num_clusters ||
            clB < 0 || clB >= state->num_clusters)
        {
            a_weight *= a_param;
            continue;
        }

        double dcc = 0.0;
        if (config->optim.sparse_dcc_mode)
        {
            if (dcc_is_measured(state, clA, clB))
            {
                dcc = dcc_get_min(state, clA, clB);
            }
            else
            {
                dcc = dcc_get_max(state, clA, clB);
            }
        }
        else
        {
            dcc = dcc_get_dist(state, clA, clB);
            if (dcc < 0.0)
            {
                dcc = framedist(&state->clusters[clA].anchor, &state->clusters[clB].anchor);
                dcc_set_pair(state, clA, clB, dcc);
            }
        }

        double dmax = dA + dB + dcc;
        if (dmax > r_c)
        {
            return 0.0;
        }
        sum_dmax += a_weight * (dmax * inv_rc);
        a_weight *= a_param;
    }

    /* 1 - 1/e : exponential CDF complement at the mean */
    return exp(-sum_dmax / ((double)n_p * 0.63212055882855767));
}


/**
 * candidate_precedes() - Strict total ordering comparator for cluster candidates.
 * @id_a:        First cluster ID.
 * @id_b:        Second cluster ID.
 * @mixed_probs: Prior predictive probabilities array.
 *
 * Total ordering: probability descending, tie-broken by cluster ID ascending.
 *
 * Return: 1 if @id_a strictly precedes @id_b, 0 otherwise.
 */
static inline int candidate_precedes(
    int           id_a,
    int           id_b,
    const double *mixed_probs)
{
    double pa = mixed_probs[id_a];
    double pb = mixed_probs[id_b];

    if (pa > pb)
    {
        return 1;
    }
    if (pa < pb)
    {
        return 0;
    }
    return id_a < id_b;
}

/**
 * compare_candidates_total() - Comparator for Candidate structs under total order (p desc, id asc).
 * @a: Pointer to first Candidate.
 * @b: Pointer to second Candidate.
 *
 * Return: -1 if a precedes b, 1 if b precedes a, 0 if identical.
 */
static int compare_candidates_total(
    const void *a,
    const void *b)
{
    const Candidate *ca = (const Candidate *)a;
    const Candidate *cb = (const Candidate *)b;

    if (ca->p > cb->p)
    {
        return -1;
    }
    if (ca->p < cb->p)
    {
        return 1;
    }
    if (ca->id < cb->id)
    {
        return -1;
    }
    if (ca->id > cb->id)
    {
        return 1;
    }
    return 0;
}

/**
 * candidate_sort_descending() - Sort candidate cluster indices by probability descending.
 * @cands:            Scratch candidate buffer used during full qsort fallback.
 * @mixed_probs:      Prior predictive probability array for active clusters.
 * @sorted_indices:   In-out array of candidate cluster indices sorted by total order.
 * @probsorted_count: Pointer to count of valid sorted cluster indices from previous frame.
 * @num_cl:           Current active cluster count.
 *
 * Employs an adaptive insertion re-sort over the permutation from the previous frame.
 * Between frames, only a few clusters change probability (the assigned cluster and newly
 * created clusters), giving an O(K) re-sort in the common case. Falls back to qsort with
 * the identical total order (p desc, id asc) if shifts exceed 4*num_cl.
 */
void candidate_sort_descending(
    Candidate    *cands,
    const double *mixed_probs,
    int          *sorted_indices,
    int          *probsorted_count,
    int           num_cl)
{
    if (num_cl <= 0)
    {
        *probsorted_count = 0;
        return;
    }

    if (num_cl == 1)
    {
        sorted_indices[0] = 0;
        *probsorted_count = 1;
        return;
    }

    /* First frame or following cluster removal: do a full sort */
    if (*probsorted_count == 0 || *probsorted_count > num_cl)
    {
        for (int i = 0; i < num_cl; i++)
        {
            cands[i].id = i;
            cands[i].p = mixed_probs[i];
        }
        qsort(cands, (size_t)num_cl, sizeof(Candidate), compare_candidates_total);
        for (int i = 0; i < num_cl; i++)
        {
            sorted_indices[i] = cands[i].id;
        }
        *probsorted_count = num_cl;
        return;
    }

    /* Append newly created cluster IDs to the end of the existing permutation */
    for (int i = *probsorted_count; i < num_cl; i++)
    {
        sorted_indices[i] = i;
    }

    /* Adaptive insertion re-sort with total order (p desc, id asc).
     * If shifts exceed 4*num_cl, fall back to full qsort. */
    long shifts = 0;
    long max_shifts = (long)num_cl * 4;

    for (int i = 1; i < num_cl; i++)
    {
        int cur_id = sorted_indices[i];
        int j = i - 1;

        while (j >= 0 && candidate_precedes(cur_id, sorted_indices[j], mixed_probs))
        {
            sorted_indices[j + 1] = sorted_indices[j];
            j--;
            shifts++;
            if (shifts > max_shifts)
            {
                break;
            }
        }
        sorted_indices[j + 1] = cur_id;

        if (shifts > max_shifts)
        {
            for (int k = 0; k < num_cl; k++)
            {
                cands[k].id = k;
                cands[k].p = mixed_probs[k];
            }
            qsort(cands, (size_t)num_cl, sizeof(Candidate), compare_candidates_total);
            for (int k = 0; k < num_cl; k++)
            {
                sorted_indices[k] = cands[k].id;
            }
            break;
        }
    } // for (int i = 1; i < num_cl; i++)

    *probsorted_count = num_cl;
}

/**
 * compute_priors_and_mixing - Compute mixed priors using frequency and sequence transitions.
 * @config: Config parameters of the clustering execution.
 * @state: Running state of the clustering execution.
 * @prev_assigned_cluster: The cluster index assigned to the previous frame (-1 if none).
 * @sorting_candidates: Scratch memory array used to sort candidates.
 *
 * Normalizes prior probabilities so they sum to 1. If sequence prediction or transition matrix
 * mixing is enabled, blends normalized priors with temporal transition statistics.
 */
/**
 * extract_seq_window() - Safely populate preceding sequence window of length np.
 * @state:   Active ClusterState.
 * @maxnbfr: Allocated capacity of frame metadata arrays.
 * @end_idx: Exclusive end frame index of window (reads end_idx - 1 - j).
 * @np:      Sequence window length.
 * @out_cl:  Output array of cluster assignments [np].
 * @out_d:   Output array of assigned distances [np].
 *
 * Return: 1 if all indices are within [0, maxnbfr), 0 otherwise.
 */
static int extract_seq_window(
    const ClusterState *state,
    long                maxnbfr,
    long                end_idx,
    int                 np,
    int                *out_cl,
    double             *out_d)
{
    if (state->assignments == NULL || end_idx < np || end_idx > maxnbfr)
    {
        return 0;
    }
    for (int j = 0; j < np; j++)
    {
        long idx = end_idx - 1 - j;
        if (idx < 0 || idx >= maxnbfr)
        {
            return 0;
        }
        out_cl[j] = state->assignments[idx];
        if (state->assignment_dists != NULL)
        {
            out_d[j] = state->assignment_dists[idx];
        }
        else if (state->frame_infos != NULL)
        {
            out_d[j] = state->frame_infos[idx].assigned_dist;
        }
        else
        {
            out_d[j] = 0.0;
        }
    }
    return 1;
}

void compute_priors_and_mixing(
    ClusterConfig *config,
    ClusterState  *state,
    int            prev_assigned_cluster,
    Candidate     *sorting_candidates)
{
    int num_cl = state->num_clusters;
    state->scratch.num_active_clusters = num_cl;

    int tm_active = (config->algo.tm_mixing_coeff > 0.0 && prev_assigned_cluster != -1);
    if (config->optim.pred_mode != 2 && !tm_active)
    {
        if (state->scratch.cluster_probs != NULL)
        {
            cluster_normalize_probs(state->scratch.cluster_probs, num_cl);
            memcpy(state->scratch.mixed_probs, state->scratch.cluster_probs,
                   (size_t)num_cl * sizeof(double));
            if (config->optim.entropy_mode || config->optim.gprob_mode ||
                state->cross_tile_hook != NULL)
            {
                memcpy(state->scratch.entropy_p_current, state->scratch.cluster_probs,
                       (size_t)num_cl * sizeof(double));
            }
        }
        else
        {
            double sum_prob = 0.0;
            for (int i = 0; i < num_cl; i++)
            {
                sum_prob += state->clusters[i].prob;
            }
            double inv_sum = (sum_prob > 0.0) ? (1.0 / sum_prob) : 1.0;
            for (int i = 0; i < num_cl; i++)
            {
                double prior = (sum_prob > 0.0) ? (state->clusters[i].prob * inv_sum)
                                                : (1.0 / (double)num_cl);
                state->clusters[i].prob = prior;
                state->scratch.mixed_probs[i] = prior;
                state->scratch.entropy_p_current[i] = prior;
            }
        }
        reset_search_scratch(state, num_cl);
    }
    else
    {
        if (state->scratch.cluster_probs != NULL)
        {
            cluster_normalize_probs(state->scratch.cluster_probs, num_cl);
        }
        else
        {
            double sum_prob = 0.0;
            for (int i = 0; i < num_cl; i++)
            {
                sum_prob += state->clusters[i].prob;
            }
            if (sum_prob > 0.0)
            {
                double inv_sum = 1.0 / sum_prob;
                for (int i = 0; i < num_cl; i++)
                {
                    state->clusters[i].prob *= inv_sum;
                }
            }
        }
        reset_search_scratch(state, num_cl);
    }

    if (config->optim.pred_mode == 2)
    {
        int np = config->optim.pred_len;
        int nl = config->optim.pred_h;
        long t = state->telemetry.total_frames_processed;
        int K = state->num_clusters;
        double rc = config->algo.rlim;

#define MAX_STACK_K 1024
#define MAX_STACK_NP 64

        double p_seq_stack[MAX_STACK_K];
        double *p_seq = (K <= MAX_STACK_K)
            ? p_seq_stack
            : (double *)malloc(K * sizeof(double));
        if (!p_seq)
        {
            for (int i = 0; i < K; i++)
            {
                state->scratch.mixed_probs[i] = 1.0 / K;
            }
        }
        else
        {
            for (int i = 0; i < K; i++)
            {
                p_seq[i] = 1.0 / K;
            }
            if (t >= np)
            {
                double match_scores_stack[MAX_STACK_K];
                double *match_scores = (K <= MAX_STACK_K)
                    ? match_scores_stack
                    : (double *)calloc(K, sizeof(double));
                if (match_scores)
                {
                    if (K <= MAX_STACK_K)
                    {
                        memset(match_scores, 0, K * sizeof(double));
                    }
                    long max_t = (t > config->input.maxnbfr) ? config->input.maxnbfr : t;
                    int seq_A_cl_stack[MAX_STACK_NP];
                    double seq_A_d_stack[MAX_STACK_NP];
                    int *seq_A_cl = (np <= MAX_STACK_NP)
                        ? seq_A_cl_stack
                        : (int *)malloc(np * sizeof(int));
                    double *seq_A_d = (np <= MAX_STACK_NP)
                        ? seq_A_d_stack
                        : (double *)malloc(np * sizeof(double));
                    if (seq_A_cl && seq_A_d &&
                        extract_seq_window(state, config->input.maxnbfr, max_t, np,
                                           seq_A_cl, seq_A_d))
                    {
                        long start_s = max_t - nl;
                        if (start_s < np)
                        {
                            start_s = np;
                        }

                        int seq_B_cl_stack[MAX_STACK_NP];
                        double seq_B_d_stack[MAX_STACK_NP];
                        int *seq_B_cl = (np <= MAX_STACK_NP)
                            ? seq_B_cl_stack
                            : (int *)malloc(np * sizeof(int));
                        double *seq_B_d = (np <= MAX_STACK_NP)
                            ? seq_B_d_stack
                            : (double *)malloc(np * sizeof(double));
                        if (seq_B_cl && seq_B_d && state->assignments != NULL)
                        {
                            for (long s = start_s; s < max_t; s++)
                            {
                                int target_cl = state->assignments[s];
                                if (target_cl < 0 || target_cl >= K)
                                {
                                    continue;
                                }
                                if (!extract_seq_window(state, config->input.maxnbfr, s, np,
                                                        seq_B_cl, seq_B_d))
                                {
                                    continue;
                                }

                                double mAB = calculate_sequence_match_metric(
                                    seq_A_cl, seq_A_d, seq_B_cl, seq_B_d,
                                    np, rc, state, config);
                                match_scores[target_cl] += mAB;
                            }
                            if (seq_B_cl != seq_B_cl_stack)
                            {
                                free(seq_B_cl);
                            }
                            if (seq_B_d != seq_B_d_stack)
                            {
                                free(seq_B_d);
                            }
                        }
                        if (seq_A_cl != seq_A_cl_stack)
                        {
                            free(seq_A_cl);
                        }
                        if (seq_A_d != seq_A_d_stack)
                        {
                            free(seq_A_d);
                        }
                    }

                    double total_score = 0.0;
                    for (int i = 0; i < K; i++)
                    {
                        total_score += match_scores[i];
                    }
                    if (total_score > 0.0)
                    {
                        for (int i = 0; i < K; i++)
                        {
                            p_seq[i] = match_scores[i] / total_score;
                        }
                    }
                    else
                    {
                        for (int i = 0; i < K; i++)
                        {
                            p_seq[i] = 1.0 / K;
                        }
                    }
                    if (match_scores != match_scores_stack)
                    {
                        free(match_scores);
                    }
                }
            }

            const double *fprobs = state->scratch.pred_probs;
            double sum_freq = 0.0;
            for (int i = 0; i < K; i++)
            {
                double p = fprobs ? fprobs[i] : state->clusters[i].prob;
                sum_freq += p;
            }
            if (sum_freq <= 0.0)
            {
                sum_freq = 1.0;
            }

            double sum_final = 0.0;
            for (int i = 0; i < K; i++)
            {
                double p = fprobs ? fprobs[i] : state->clusters[i].prob;
                double p_freq = p / sum_freq;
                state->scratch.mixed_probs[i] = p_freq * p_seq[i];
                sum_final += state->scratch.mixed_probs[i];
            }

            if (sum_final > 0.0)
            {
                for (int i = 0; i < K; i++)
                {
                    state->scratch.mixed_probs[i] /= sum_final;
                }
            }
            else
            {
                for (int i = 0; i < K; i++)
                {
                    state->scratch.mixed_probs[i] = 1.0 / K;
                }
            }
            if (p_seq != p_seq_stack)
            {
                free(p_seq);
            }
        }
    }
    else if (tm_active)
    {
        double trans_prob_sum = 0.0;
        for (int i = 0; i < state->num_clusters; i++)
        {
            trans_prob_sum += (double)state->transition_matrix[
                prev_assigned_cluster * config->algo.maxnbclust + i];
        }

        const double *fprobs = state->scratch.pred_probs;
        for (int i = 0; i < state->num_clusters; i++)
        {
            double prior = fprobs ? fprobs[i] : state->clusters[i].prob;
            double tp = 0.0;
            if (trans_prob_sum > 0.0)
            {
                tp = (double)state->transition_matrix[
                    prev_assigned_cluster * config->algo.maxnbclust + i] / trans_prob_sum;
                state->scratch.mixed_probs[i] =
                    (1.0 - config->algo.tm_mixing_coeff) * prior +
                    config->algo.tm_mixing_coeff * tp;
            }
            else
            {
                state->scratch.mixed_probs[i] = prior;
            }
            state->scratch.entropy_p_current[i] = state->scratch.mixed_probs[i];
        }
    }

    if (!config->optim.gprob_mode)
    {
        candidate_sort_descending(
            sorting_candidates,
            state->scratch.mixed_probs,
            state->scratch.probsortedclindex,
            &state->scratch.probsorted_count,
            state->num_clusters);
    }

    /*
     * Initialize the posterior distribution for
     * entropy-based target selection.  This becomes
     * the starting point that the entropy search
     * progressively refines as measurements are taken.
     */
    if (config->optim.pred_mode == 2)
    {
        memcpy(state->scratch.entropy_p_current, state->scratch.mixed_probs,
               (size_t)state->num_clusters * sizeof(double));
    }

    if (state->trace)
    {
        TraceEvent *ev = trace_emit(state->trace, TRACE_PRIOR_MIXING);
        if (ev)
        {
            Candidate *trace_cands = (Candidate *)malloc(state->num_clusters * sizeof(Candidate));
            if (trace_cands)
            {
                for (int i = 0; i < state->num_clusters; i++)
                {
                    trace_cands[i].id = i;
                    trace_cands[i].p = state->scratch.mixed_probs[i];
                }
                qsort(trace_cands, state->num_clusters, sizeof(Candidate), compare_candidates);
                
                ev->num_candidates = state->num_clusters < TRACE_MAX_CANDIDATES
                                     ? state->num_clusters
                                     : TRACE_MAX_CANDIDATES;
                for (int i = 0; i < ev->num_candidates; i++)
                {
                    ev->candidates[i].id = trace_cands[i].id;
                    ev->candidates[i].prob = trace_cands[i].p;
                    ev->candidates[i].expected_h = 0.0;
                    ev->candidates[i].info_gain = 0.0;
                }
                free(trace_cands);
            }
        }
    }
}
