/**
 * @file tuple_retrieval.c
 * @brief Unified tuple-list retrieval for cross-tile
 *        information sharing in multi-tile GRIC.
 *
 * Replaces dense co-occurrence and transition matrices
 * with a scan over observed assignment tuples, using
 * an exponential match kernel.
 */

#include "tuple_retrieval.h"

#include "cluster_dcc.h"
#include "cluster_math.h"
#include "framedistance.h"
#include "gric_compat.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

#if defined(__AVX2__) && (defined(__x86_64__) || defined(_M_X64))
#include <immintrin.h>
#endif


/**
 * tuple_retrieve() - Scan tuple history for patterns
 *     matching a spatial+temporal key and accumulate
 *     per-cluster match scores for a target tile.
 * @mts:           Multi-tile state with tuple history.
 * @target_tile:   Index of the tile to retrieve for.
 * @spatial_key:   Array[M] of current cluster IDs for
 *                 spatial context tiles.
 * @spatial_mask:  Array[M]; 1 if tile participates in
 *                 spatial matching, 0 otherwise.
 * @temporal_key:  Array[M] of previous-frame cluster
 *                 IDs for temporal context, or NULL
 *                 to disable temporal matching.
 *                 Entries < 0 are ignored.
 * @match_scores:  Output array[max_clusters] receiving
 *                 normalised match scores.
 * @max_clusters:  Length of match_scores array.
 *
 * The function zero-initialises match_scores, scans
 * the most recent retrieval_window tuples, and
 * normalises the accumulated weights to sum to 1.
 */
void tuple_retrieve(
    const MultiTileState *mts,
    int                   target_tile,
    const int            *spatial_key,
    const int            *spatial_mask,
    const int            *temporal_key,
    double               *match_scores,
    int                   max_clusters)
{
    int  M = mts->num_tiles;
    int  W = mts->retrieval_window;
    long T = mts->tuple_count;

    long start = (T - W > 0) ? (T - W) : 0;

    memset(match_scores, 0,
        (size_t) max_clusters * sizeof(double));

    if (T == 0)
    {
        return;
    }

    /* Scan historical tuples in [start, T) */
    for (long s = start; s < T; s++)
    {
        const int *h_curr =
            &mts->tuple_history[s * M];

        double w = 1.0;

        /* Spatial match across context tiles */
        for (int m = 0; m < M; m++)
        {
            if (spatial_mask[m] == 0 || m == target_tile)
            {
                continue;
            }
            int diff = spatial_key[m] - h_curr[m];
            if (diff == 0)
            {
                continue;
            }
            if (diff == 1 || diff == -1)
            {
                w *= 0.5;
            }
            else
            {
                w = 0.0;
                break;
            }
        } // for m (spatial)

        if (w == 0.0)
        {
            continue;
        }

        /* Temporal match against previous tuple */
        if (s > 0 && temporal_key != NULL)
        {
            const int *h_prev =
                &mts->tuple_history[(s - 1) * M];

            for (int m = 0; m < M; m++)
            {
                if (temporal_key[m] < 0)
                {
                    continue;
                }
                int diff = temporal_key[m] - h_prev[m];
                if (diff == 0)
                {
                    continue;
                }
                if (diff == 1 || diff == -1)
                {
                    w *= 0.5;
                }
                else
                {
                    w = 0.0;
                    break;
                }
            } // for m (temporal)
        } // if temporal

        if (w > 0.0)
        {
            int cl = h_curr[target_tile];
            if (cl >= 0 && cl < max_clusters)
            {
                match_scores[cl] += w;
            }
        }
    } // for s (tuple scan)

    /* Normalise match_scores to sum to 1 with Laplace smoothing */
    {
        double sum = 0.0;
        double alpha = 0.01; /* Small pseudocount to prevent zero probability */
        int k = 0;

#if defined(__AVX2__) && (defined(__x86_64__) || defined(_M_X64))
        if (max_clusters >= 4)
        {
            __m256d vsum = _mm256_setzero_pd();
            for (; k <= max_clusters - 4; k += 4)
            {
                vsum = _mm256_add_pd(vsum, _mm256_loadu_pd(&match_scores[k]));
            }
            __m128d lo = _mm256_castpd256_pd128(vsum);
            __m128d hi = _mm256_extractf128_pd(vsum, 1);
            __m128d s128 = _mm_add_pd(lo, hi);
            sum += _mm_cvtsd_f64(_mm_add_sd(s128, _mm_unpackhi_pd(s128, s128)));
        }
#endif
        for (; k < max_clusters; k++)
        {
            sum += match_scores[k];
        }

        if (sum > 0.0)
        {
            double total = sum + (double)max_clusters * alpha;
            double inv_total = 1.0 / total;
            k = 0;

#if defined(__AVX2__) && (defined(__x86_64__) || defined(_M_X64))
            if (max_clusters >= 4)
            {
                __m256d valpha = _mm256_set1_pd(alpha);
                __m256d vinv = _mm256_set1_pd(inv_total);
                for (; k <= max_clusters - 4; k += 4)
                {
                    __m256d vs = _mm256_loadu_pd(&match_scores[k]);
                    __m256d vres = _mm256_mul_pd(_mm256_add_pd(vs, valpha), vinv);
                    _mm256_storeu_pd(&match_scores[k], vres);
                }
            }
#endif
            for (; k < max_clusters; k++)
            {
                match_scores[k] = (match_scores[k] + alpha) * inv_total;
            }
        }
        else
        {
            for (int j = 0; j < max_clusters; j++)
            {
                match_scores[j] = 1.0; /* Flat scores if no match in history */
            }
        }
    } // normalise block
}

static int ensure_tile_st_scratch(
    TileState *ts,
    int        M,
    int        max_clusters)
{
    if (!ts->st_spatial_key || !ts->st_spatial_mask ||
        !ts->st_temporal_key || ts->st_tiles_cap < M)
    {
        int *sk = realloc(ts->st_spatial_key, (size_t)M * sizeof(int));
        int *sm = realloc(ts->st_spatial_mask, (size_t)M * sizeof(int));
        int *tk = realloc(ts->st_temporal_key, (size_t)M * sizeof(int));
        if (sk)
        {
            ts->st_spatial_key = sk;
        }
        if (sm)
        {
            ts->st_spatial_mask = sm;
        }
        if (tk)
        {
            ts->st_temporal_key = tk;
        }
        if (!sk || !sm || !tk)
        {
            return -1;
        }
        ts->st_tiles_cap = M;
    }
    if (!ts->st_scores || ts->st_clust_cap < max_clusters)
    {
        double *sc = realloc(ts->st_scores, (size_t)max_clusters * sizeof(double));
        if (!sc)
        {
            return -1;
        }
        ts->st_scores = sc;
        ts->st_clust_cap = max_clusters;
    }
    return 0;
}

/**
 * pass2_fuse() - Run Pass 2 Bayesian fusion for a single tile.
 * @mts:        Multi-tile state.
 * @tile_idx:   Index of the tile to fuse.
 * @tile_frame: Tile frame buffer for on-demand distance checks.
 */
void pass2_fuse(
    MultiTileState *mts,
    int             tile_idx,
    Frame          *tile_frame)
{
    int M = mts->num_tiles;
    TileState *ts = &mts->tile_states[tile_idx];
    int maxcl = ts->config.algo.maxnbclust;

    if (ts->pass1_assignment >= ts->pass1_old_ncl || ensure_tile_st_scratch(ts, M, maxcl) != 0)
    {
        return;
    }

    int *spatial_key = ts->st_spatial_key;
    int *spatial_mask = ts->st_spatial_mask;
    int *temporal_key = ts->st_temporal_key;
    double *scores = ts->st_scores;
    memset(scores, 0, (size_t)maxcl * sizeof(double));

    for (int m = 0; m < M; m++)
    {
        spatial_key[m] = mts->tile_states[m].pass1_assignment;
        spatial_mask[m] = 1;
    }

    if (mts->tuple_count > 0)
    {
        long prev_idx = (mts->tuple_count - 1) * M;
        for (int m = 0; m < M; m++)
        {
            temporal_key[m] = mts->tuple_history[prev_idx + m];
        }
    }
    else
    {
        for (int m = 0; m < M; m++)
        {
            temporal_key[m] = -1;
        }
    }

    tuple_retrieve(mts, tile_idx, spatial_key, spatial_mask, temporal_key, scores, maxcl);

    double best_val = 0.0;
    int    best_k   = ts->pass1_assignment;
    int    orig_k   = ts->pass1_assignment;

    for (int k = 0; k < maxcl; k++)
    {
        ts->pass1_posterior[k] *= scores[k];
        if (ts->pass1_posterior[k] > best_val)
        {
            best_val = ts->pass1_posterior[k];
            best_k   = k;
        }
    }

    if (best_k != orig_k && best_k >= 0 && best_k < ts->state.num_clusters)
    {
        double dist = -1.0;
        int    found_dist = 0;

        for (int ii = 0; ii < maxcl && ts->temp_indices[ii] != -1; ii++)
        {
            if (ts->temp_indices[ii] == best_k)
            {
                dist = ts->temp_dists[ii];
                found_dist = 1;
                break;
            }
        }

        if (!found_dist)
        {
            dist = framedist(tile_frame, &ts->state.clusters[best_k].anchor);
        }

        ts->pass1_assignment = (dist <= ts->config.algo.rlim) ? best_k : orig_k;
    }
    else
    {
        ts->pass1_assignment = best_k;
    }
}

/**
 * predict_calc_frame_dcc() - Lookup or compute DCC between two clusters on a tile.
 * @ts:  Pointer to TileState.
 * @cA:  First cluster ID.
 * @cB:  Second cluster ID.
 *
 * Return: Distance between clusters cA and cB.
 */
static inline double predict_calc_frame_dcc(
    TileState *ts,
    int        cA,
    int        cB)
{
    if (cA == cB)
    {
        return 0.0;
    }

    double dcc = 0.0;
    if (dcc_is_measured(&ts->state, cA, cB))
    {
        dcc = dcc_get_dist(&ts->state, cA, cB);
    }
    else
    {
        dcc = dcc_get_max(&ts->state, cA, cB);
    }

    if (dcc < 0.0)
    {
        dcc = 2.0 * ts->config.algo.rlim;
    }

    return dcc;
}

static inline int mts_get_max_clusters(const MultiTileState *mts)
{
    return (mts->max_clusters > 0)
               ? mts->max_clusters
               : mts->tile_states[0].config.algo.maxnbclust;
}

static inline double calc_frame_seq_exp(
    MultiTileState *mts,
    const int      *recent_row,
    const int      *hist_row,
    int             M)
{
    double f_exp = 0.0;
    for (int m = 0; m < M; m++)
    {
        int cA = recent_row[m];
        int cB = hist_row[m];
        TileState *ts = &mts->tile_states[m];
        if (cA >= 0 && cA < ts->state.num_clusters &&
            cB >= 0 && cB < ts->state.num_clusters)
        {
            f_exp += predict_calc_frame_dcc(ts, cA, cB) / ts->config.algo.rlim;
        }
    }
    return f_exp;
}

static inline double calc_seq_sum_exponent(
    MultiTileState *mts,
    const int      *recent_seq,
    long            s,
    int             L,
    int             M,
    const double   *decay_w,
    double          decay,
    double          abort_thresh)
{
    double sum_exp = 0.0;
    if (decay_w != NULL)
    {
        for (int j = 0; j < L; j++)
        {
            sum_exp += decay_w[j] * calc_frame_seq_exp(
                mts, &recent_seq[j * M], &mts->tuple_history[(s - L + j) * M], M);
            if (sum_exp > abort_thresh)
            {
                return sum_exp;
            }
        }
        return sum_exp;
    }

    double dw = 1.0;
    for (int j = L - 1; j >= 0; j--)
    {
        sum_exp += dw * calc_frame_seq_exp(
            mts, &recent_seq[j * M], &mts->tuple_history[(s - L + j) * M], M);
        dw *= decay;
        if (sum_exp > abort_thresh)
        {
            return sum_exp;
        }
    }
    return sum_exp;
}

/**
 * predict_scan_occurrence_index() - Scan LIFO occurrence chains to accumulate prediction scores.
 * @mts:          MultiTileState pointer.
 * @recent_seq:   Recent cluster sequence [L * M].
 * @L:            Prediction history window length.
 * @M:            Number of tiles.
 * @m_best:       Most selective anchor tile index.
 * @search_start: Starting historical frame index.
 * @search_limit: Horizon limit index.
 * @decay:        Exponential time decay factor.
 * @accum_scores: Output score accumulator array [M * max_clusters].
 *
 * Return: 1 if index search succeeded, 0 if caller should fall back to linear scan.
 */
static int predict_scan_occurrence_index(
    MultiTileState *mts,
    const int      *recent_seq,
    int             L,
    int             M,
    int             m_best,
    long            search_start,
    long            search_limit,
    double          decay,
    double         *accum_scores)
{
    if (mts->occurrence_head == NULL || mts->occurrence_prev == NULL)
    {
        return 0;
    }

    int max_clusters = mts_get_max_clusters(mts);
    TileState *ts_best = &mts->tile_states[m_best];
    int q_best = recent_seq[(L - 1) * M + m_best];

    if (q_best < 0 || q_best >= ts_best->state.num_clusters)
    {
        return 0;
    }

    double decay_w_stack[64];
    const double *decay_w = NULL;
    if (L > 0 && L <= 64)
    {
        decay_w_stack[L - 1] = 1.0;
        for (int j = L - 2; j >= 0; j--)
        {
            decay_w_stack[j] = decay_w_stack[j + 1] * decay;
        }
        decay_w = decay_w_stack;
    }

    double rlim_best = ts_best->config.algo.rlim;

    for (int C = 0; C < ts_best->state.num_clusters; C++)
    {
        double dcc_best = predict_calc_frame_dcc(ts_best, q_best, C);
        if (dcc_best > 2.0 * rlim_best)
        {
            continue;
        }

        int t_occ = mts->occurrence_head[m_best * max_clusters + C];
        while (t_occ != -1)
        {
            long s = (long)t_occ + 1;
            if (s < search_start)
            {
                break;
            }

            if (s < search_limit)
            {
                int match = 1;
                for (int m = 0; m < M; m++)
                {
                    if (m == m_best)
                    {
                        continue;
                    }
                    int cB = mts->tuple_history[(s - 1) * M + m];
                    int q_m = recent_seq[(L - 1) * M + m];
                    TileState *ts = &mts->tile_states[m];

                    if (cB < 0 || cB >= ts->state.num_clusters ||
                        q_m < 0 || q_m >= ts->state.num_clusters ||
                        predict_calc_frame_dcc(ts, q_m, cB) > 2.0 * ts->config.algo.rlim)
                    {
                        match = 0;
                        break;
                    }
                } // for m

                if (match)
                {
                    double sum_exponent = calc_seq_sum_exponent(
                        mts, recent_seq, s, L, M, decay_w, decay, 10.0);
                    if (sum_exponent <= 10.0)
                    {
                        double score = exp(-sum_exponent / ((double)L * 0.63212055882855767));
                        for (int m = 0; m < M; m++)
                        {
                            int c_next = mts->tuple_history[s * M + m];
                            if (c_next >= 0 &&
                                c_next < mts->tile_states[m].state.num_clusters)
                            {
                                accum_scores[m * max_clusters + c_next] += score;
                            }
                        }
                    }
                } // if match
            } // if s < search_limit

            t_occ = mts->occurrence_prev[t_occ * M + m_best];
        } // while t_occ
    } // for C

    return 1;
}

/**
 * predict_scan_linear_history() - Fallback brute-force linear scan over tuple history.
 * @mts:          MultiTileState pointer.
 * @recent_seq:   Recent cluster sequence [L * M].
 * @L:            Prediction history length.
 * @M:            Number of tiles.
 * @search_start: Starting historical frame.
 * @search_limit: Horizon limit.
 * @decay:        Time decay factor.
 * @accum_scores: Output score accumulator array [M * max_clusters].
 */
static void predict_scan_linear_history(
    MultiTileState *mts,
    const int      *recent_seq,
    int             L,
    int             M,
    long            search_start,
    long            search_limit,
    double          decay,
    double         *accum_scores)
{
    int max_clusters = mts_get_max_clusters(mts);
    double decay_w_stack[64];
    const double *decay_w = NULL;
    if (L > 0 && L <= 64)
    {
        decay_w_stack[L - 1] = 1.0;
        for (int j = L - 2; j >= 0; j--)
        {
            decay_w_stack[j] = decay_w_stack[j + 1] * decay;
        }
        decay_w = decay_w_stack;
    }

    for (long s = search_start; s < search_limit; s++)
    {
        double sum_exponent = calc_seq_sum_exponent(
            mts, recent_seq, s, L, M, decay_w, decay, 1e300);
        double score = exp(-sum_exponent / ((double)L * 0.63212055882855767));
        for (int m = 0; m < M; m++)
        {
            int c_next = mts->tuple_history[s * M + m];
            if (c_next >= 0 && c_next < mts->tile_states[m].state.num_clusters)
            {
                accum_scores[m * max_clusters + c_next] += score;
            }
        }
    }
}

/**
 * predict_populate_tile_scratch() - Normalise scores and rank top prediction candidates.
 * @mts:          MultiTileState pointer.
 * @accum_scores: Computed accumulator scores [M * max_clusters].
 * @pred_n:       Maximum candidates to extract.
 */
static void predict_populate_tile_scratch(
    MultiTileState *mts,
    const double   *accum_scores,
    int             pred_n)
{
    int M = mts->num_tiles;
    int max_clusters = mts_get_max_clusters(mts);

    Candidate cand_stack[1024];
    Candidate *cand_list = cand_stack;
    if (max_clusters > 1024 || mts->pred_cand_list != NULL)
    {
        if (mts->pred_cand_cap < max_clusters)
        {
            Candidate *tmp = realloc(
                mts->pred_cand_list, (size_t)max_clusters * sizeof(Candidate));
            if (tmp == NULL)
            {
                return;
            }
            mts->pred_cand_list = tmp;
            mts->pred_cand_cap = max_clusters;
        }
        cand_list = mts->pred_cand_list;
    }

    for (int m = 0; m < M; m++)
    {
        TileState *ts = &mts->tile_states[m];
        int K = ts->state.num_clusters;
        double sum = 0.0;
        double alpha = 0.01;

        for (int k = 0; k < K; k++)
        {
            sum += accum_scores[m * max_clusters + k] + alpha;
        }

        for (int k = 0; k < K; k++)
        {
            ts->state.scratch.mixed_probs[k] =
                (accum_scores[m * max_clusters + k] + alpha) / sum;
        }

        for (int k = 0; k < K; k++)
        {
            cand_list[k].id = k;
            cand_list[k].p = accum_scores[m * max_clusters + k];
        }

        qsort(cand_list, (size_t)K, sizeof(Candidate), compare_candidates);

        int n_out = (K < pred_n) ? K : pred_n;
        for (int i = 0; i < n_out; i++)
        {
            ts->state.scratch.tuple_pred_candidates[i] = cand_list[i].id;
        }
        ts->state.scratch.tuple_pred_count = n_out;
    }
}

/**
 * predict_joint_tuples() - Predict joint transitions for all tiles before Pass 1.
 * @mts:      Active MultiTileState structure.
 * @pred_len: History sequence match window length L.
 * @pred_h:   Lookback search horizon H.
 * @pred_n:   Maximum shortcut candidates to extract.
 */
void predict_joint_tuples(
    MultiTileState *mts,
    int             pred_len,
    int             pred_h,
    int             pred_n)
{
    int M = mts->num_tiles;
    long T = mts->tuple_count;
    int L = pred_len;
    int H = pred_h;

    if (L <= 0 || T < L)
    {
        for (int m = 0; m < M; m++)
        {
            TileState *ts = &mts->tile_states[m];
            int K = ts->state.num_clusters;
            for (int k = 0; k < K; k++)
            {
                ts->state.scratch.mixed_probs[k] = 1.0 / (double)K;
            }
            ts->state.scratch.tuple_pred_count = 0;
        }
        return;
    }

    size_t seq_need = (size_t)L * (size_t)M;
    if (mts->pred_recent_seq == NULL || mts->pred_recent_cap < seq_need)
    {
        int *tmp = realloc(mts->pred_recent_seq, seq_need * sizeof(int));
        if (tmp == NULL)
        {
            return;
        }
        mts->pred_recent_seq = tmp;
        mts->pred_recent_cap = seq_need;
    }
    int *recent_seq = mts->pred_recent_seq;

    for (int j = 0; j < L; j++)
    {
        long frame_idx = T - L + j;
        memcpy(&recent_seq[j * M],
               &mts->tuple_history[frame_idx * M],
               (size_t)M * sizeof(int));
    }

    double min_prob = 1.0;
    int m_best = 0;
    for (int m = 0; m < M; m++)
    {
        TileState *ts = &mts->tile_states[m];
        int q = recent_seq[(L - 1) * M + m];
        if (q >= 0 && q < ts->state.num_clusters)
        {
            double p = ts->state.scratch.pred_probs
                       ? ts->state.scratch.pred_probs[q]
                       : ts->state.clusters[q].prob;
            if (p < min_prob)
            {
                min_prob = p;
                m_best = m;
            }
        }
        else
        {
            min_prob = 0.0;
        }
    }

    if (min_prob > 0.08)
    {
        H = 100;
    }

    long search_limit = T - L;
    long search_start = (T > H) ? T - H : 0;
    if (search_start > search_limit)
    {
        search_start = search_limit;
    }

    int max_clusters = mts_get_max_clusters(mts);
    size_t accum_need = (size_t)M * (size_t)max_clusters;
    if (mts->pred_accum_scores == NULL || mts->pred_accum_cap < accum_need)
    {
        double *tmp = realloc(mts->pred_accum_scores, accum_need * sizeof(double));
        if (tmp == NULL)
        {
            return;
        }
        mts->pred_accum_scores = tmp;
        mts->pred_accum_cap = accum_need;
    }
    double *accum_scores = mts->pred_accum_scores;
    memset(accum_scores, 0, accum_need * sizeof(double));

    double decay = 1.0 - 1.0 / (double)L;
    long n_frames_in_horizon = search_limit - search_start;
    int index_search_ok = 0;

    if (n_frames_in_horizon > 0)
    {
        index_search_ok = predict_scan_occurrence_index(
            mts, recent_seq, L, M, m_best, search_start, search_limit, decay, accum_scores
        );
    }

    if (!index_search_ok)
    {
        predict_scan_linear_history(
            mts, recent_seq, L, M, search_start, search_limit, decay, accum_scores
        );
    }

    predict_populate_tile_scratch(mts, accum_scores, pred_n);
}

/**
 * cpt_update_incremental() - Update the Conditional Probability Table incrementally with decay.
 * @cpt:           The shared flat CPT array.
 * @tuple_history: The flat tuple history buffer.
 * @tuple_count:   The index of the tuple that was just recorded (0-based).
 * @num_tiles:     Number of tiles in the grid (M).
 * @max_clusters:  Maximum number of clusters per tile.
 * @decay:         Decay coefficient (0.0 to 1.0].
 *
 * Employs multiplicative decay to all historical CPT rows, then adds the new frame's
 * assignment co-occurrences as frequency count updates.
 */
void cpt_update_incremental(
    double           *cpt,
    double           *cpt_scale,
    const int        *tuple_history,
    long              tuple_count,
    int               num_tiles,
    int               max_clusters,
    double            decay)
{
    if (cpt == NULL || cpt_scale == NULL || tuple_history == NULL || tuple_count < 0)
    {
        return;
    }

    if (decay < 1.0 && decay > 0.0)
    {
        /* Scale decay incrementally in O(1) */
        *cpt_scale *= decay;

        /* If scale becomes extremely small, multiply it back to prevent double overflow */
        if (*cpt_scale < 1e-15)
        {
            size_t total_entries =
                (size_t) num_tiles * max_clusters * num_tiles * max_clusters;
            for (size_t i = 0; i < total_entries; i++)
            {
                cpt[i] *= *cpt_scale;
            }
            *cpt_scale = 1.0;
        }
    }

    /* Increment counts using scaled step */
    double add_val = 1.0 / (*cpt_scale);
    const int *tuple = &tuple_history[tuple_count * num_tiles];
    for (int ms = 0; ms < num_tiles; ms++)
    {
        int j = tuple[ms];
        if (j < 0 || j >= max_clusters)
        {
            continue;
        }

        for (int mt = 0; mt < num_tiles; mt++)
        {
            if (mt == ms)
            {
                continue;
            }
            int k = tuple[mt];
            if (k < 0 || k >= max_clusters)
            {
                continue;
            }

            size_t idx =
                ((size_t)(ms * max_clusters + j) * num_tiles + mt)
                * max_clusters + k;
            cpt[idx] += add_val;
        }
    } // for ms
}

static void renormalize_entropy_posterior(
    ClusterState *state,
    int           num_clusters)
{
    double sum_p = 0.0;
    for (int k = 0; k < num_clusters; k++)
    {
        sum_p += state->scratch.entropy_p_current[k];
    }

    if (sum_p > 0.0)
    {
        for (int k = 0; k < num_clusters; k++)
        {
            state->scratch.entropy_p_current[k] /= sum_p;
        }
        return;
    }

    int active_cnt = 0;
    for (int k = 0; k < num_clusters; k++)
    {
        if (state->scratch.clmembflag[k])
        {
            active_cnt++;
        }
    }
    if (active_cnt > 0)
    {
        for (int k = 0; k < num_clusters; k++)
        {
            state->scratch.entropy_p_current[k] =
                state->scratch.clmembflag[k] ? (1.0 / active_cnt) : 0.0;
        }
    }
}

/**
 * inject_cross_tile_priors() - Callback hook to dynamically inject cross-tile priors.
 * @state_ptr: Running state of the clustering execution.
 * @ctx:       Opaque callback context (pointer to the current TileState).
 */
void inject_cross_tile_priors(
    void *state_ptr,
    void *ctx)
{
    ClusterState *state = (ClusterState *) state_ptr;
    TileState *ts = (TileState *) ctx;
    if (ts == NULL)
    {
        return;
    }

    volatile int *board = ts->xtile_board;
    double *cpt = ts->cpt;
    int *last_injected = ts->last_injected_assignment;
    int M = ts->num_tiles;
    int max_clusters = ts->config.algo.maxnbclust;
    int cpt_stride = (ts->mts != NULL && ((MultiTileState *)ts->mts)->max_clusters > 0)
                         ? ((MultiTileState *)ts->mts)->max_clusters
                         : max_clusters;
    int tile_m = ts->tile_id;
    int num_clusters = state->num_clusters;
    int any_resolved = 0;
    double scale = *ts->cpt_scale;
    double alpha = 0.01 / scale;

    for (int mp = 0; mp < M; mp++)
    {
        if (mp == tile_m)
        {
            continue;
        }

        int j = __atomic_load_n(&board[mp], __ATOMIC_ACQUIRE);
        if (j < 0 || j >= cpt_stride || last_injected[mp] == j)
        {
            continue;
        }

        any_resolved = 1;
        size_t idx_base = ((size_t)(mp * cpt_stride + j) * M + tile_m) * cpt_stride;
        const double *cond_counts = &cpt[idx_base];

        double sum = 0.0;
        for (int k = 0; k < num_clusters; k++)
        {
            sum += cond_counts[k];
        }

        for (int k = 0; k < num_clusters; k++)
        {
            double cond_prob = (cond_counts[k] + alpha)
                             / (sum + (double) num_clusters * alpha);
            state->scratch.entropy_p_current[k] *= cond_prob;
        }
        last_injected[mp] = j;
    }

    if (any_resolved)
    {
        renormalize_entropy_posterior(state, num_clusters);
    }
}

/**
 * inject_cross_tile_priors_st() - Callback hook for Strategy C live spatial-temporal priors.
 * @state_ptr:  Running state of the clustering execution.
 * @ctx:        Opaque callback context (pointer to the current TileState).
 */
void inject_cross_tile_priors_st(
    void *state_ptr,
    void *ctx)
{
    ClusterState *state = (ClusterState *) state_ptr;
    TileState *ts = (TileState *) ctx;
    if (ts == NULL || ts->mts == NULL)
    {
        return;
    }

    MultiTileState *mts = (MultiTileState *) ts->mts;
    int M = ts->num_tiles;
    int max_clusters = ts->config.algo.maxnbclust;
    int board_max = mts_get_max_clusters(mts);
    int tile_m = ts->tile_id;
    int num_clusters = state->num_clusters;

    int any_new = 0;
    for (int mp = 0; mp < M; mp++)
    {
        if (mp == tile_m)
        {
            continue;
        }
        int j = __atomic_load_n(&ts->xtile_board[mp], __ATOMIC_ACQUIRE);
        if (j >= 0 && j < board_max && ts->last_injected_assignment[mp] != j)
        {
            any_new = 1;
            break;
        }
    }

    if (!any_new || ensure_tile_st_scratch(ts, M, max_clusters) != 0)
    {
        return;
    }

    int *spatial_key = ts->st_spatial_key;
    int *spatial_mask = ts->st_spatial_mask;
    int *temporal_key = ts->st_temporal_key;
    double *scores = ts->st_scores;

    for (int mp = 0; mp < M; mp++)
    {
        if (mp == tile_m)
        {
            spatial_key[mp] = -1;
            spatial_mask[mp] = 0;
            continue;
        }

        int j = __atomic_load_n(&ts->xtile_board[mp], __ATOMIC_ACQUIRE);
        if (j >= 0 && j < board_max)
        {
            spatial_key[mp] = j;
            spatial_mask[mp] = 1;
        }
        else
        {
            spatial_key[mp] = -1;
            spatial_mask[mp] = 0;
        }
    }

    if (mts->tuple_count > 0)
    {
        long prev_idx = (mts->tuple_count - 1) * M;
        for (int m = 0; m < M; m++)
        {
            temporal_key[m] = mts->tuple_history[prev_idx + m];
        }
    }
    else
    {
        for (int m = 0; m < M; m++)
        {
            temporal_key[m] = -1;
        }
    }

    tuple_retrieve(mts, tile_m, spatial_key, spatial_mask, temporal_key, scores, max_clusters);

    for (int k = 0; k < num_clusters; k++)
    {
        state->scratch.entropy_p_current[k] *= scores[k];
    }

    renormalize_entropy_posterior(state, num_clusters);

    for (int mp = 0; mp < M; mp++)
    {
        if (mp != tile_m)
        {
            ts->last_injected_assignment[mp] =
                __atomic_load_n(&ts->xtile_board[mp], __ATOMIC_ACQUIRE);
        }
    }
}
