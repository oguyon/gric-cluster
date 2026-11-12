/**
 * @file knn_cuda_ivf.cu
 * @brief GPU Inverted-File (IVF) hierarchical metric pruned k-NN search engine.
 *
 * Implements GPU-accelerated inverted-file candidate searching. Functions in this file
 * construct device IVF indices, evaluate query-to-centroid distances to select candidate
 * clusters, dispatch CUDA kernels to compute member distances within candidate posting
 * lists using triangular metric pruning, maintain top-k priority queues in thread registers,
 * and merge final sorted k-NN results.
 */

#include "knn_cuda_ivf.h"
#include "knn_cuda.h"
#include "gpu/cuda_common.h"
#include "gpu/cuda_ivf_index.h"
#include "knn_reader.h"
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define MAX_STATIC_K 128
#define MAX_ACTIVE_CLUSTERS 256
#define IVF_MAX_WARPS_PER_BLOCK 8
#define DEFAULT_QUERY_BATCH 2048

#define CUDA_CHECK(call)                                                      \
    do                                                                        \
    {                                                                         \
        cudaError_t err__ = (call);                                           \
        if (err__ != cudaSuccess)                                             \
        {                                                                     \
            fprintf(stderr, "CUDA error at %s:%d: %s\n",                      \
                    __FILE__, __LINE__, cudaGetErrorString(err__));           \
            goto cleanup;                                                     \
        }                                                                     \
    } while (0)

#define CUBLAS_CHECK(call)                                                    \
    do                                                                        \
    {                                                                         \
        cublasStatus_t st__ = (call);                                         \
        if (st__ != CUBLAS_STATUS_SUCCESS)                                    \
        {                                                                     \
            fprintf(stderr, "cuBLAS error at %s:%d: status %d\n",             \
                    __FILE__, __LINE__, (int)st__);                           \
            goto cleanup;                                                     \
        }                                                                     \
    } while (0)

__global__ void compute_vector_norms_kernel(
    const float *__restrict__ vectors,
    int                       num_vectors,
    int                       dim,
    float       *__restrict__ norms)
{
    int warp_id = threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    int vec_idx = blockIdx.x * (blockDim.x / 32) + warp_id;

    if (vec_idx < num_vectors)
    {
        const float *vec = vectors + (size_t)vec_idx * (size_t)dim;
        float sum = 0.0f;
        for (int d = lane; d < dim; d += 32)
        {
            float val = vec[d];
            sum += val * val;
        }

        #pragma unroll
        for (int offset = 16; offset > 0; offset /= 2)
        {
            sum += __shfl_down_sync(0xffffffff, sum, offset);
        }

        if (lane == 0)
        {
            norms[vec_idx] = sum;
        }
    }
}

__global__ void select_candidate_clusters_kernel(
    const float *__restrict__ d_Q_norms,
    const float *__restrict__ d_A_norms,
    const float *__restrict__ d_P_anchors,
    const float *__restrict__ d_cluster_radii,
    const int   *__restrict__ d_cluster_graph_adj,
    int                       cluster_graph_k,
    int                       B_q,
    int                       K,
    int                       nprobe,
    int                       q_start,
    int         *__restrict__ d_active_clusters,
    float       *__restrict__ d_active_bounds,
    float       *__restrict__ d_active_dists,
    int         *__restrict__ d_active_counts)
{
    int warps_per_block = blockDim.x / 32;
    int warp_in_block = threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    int q = blockIdx.x * warps_per_block + warp_in_block;

    __shared__ float s_cand_bounds[IVF_MAX_WARPS_PER_BLOCK][MAX_ACTIVE_CLUSTERS];
    __shared__ float s_cand_dists[IVF_MAX_WARPS_PER_BLOCK][MAX_ACTIVE_CLUSTERS];
    __shared__ int   s_cand_cls[IVF_MAX_WARPS_PER_BLOCK][MAX_ACTIVE_CLUSTERS];

    if (q >= B_q)
    {
        return;
    }

    int cur_nprobe = (nprobe < MAX_ACTIVE_CLUSTERS) ? nprobe : MAX_ACTIVE_CLUSTERS;
    if (lane == 0)
    {
        for (int i = 0; i < cur_nprobe; i++)
        {
            s_cand_bounds[warp_in_block][i] = 1e30f;
            s_cand_dists[warp_in_block][i]  = 1e30f;
            s_cand_cls[warp_in_block][i]    = -1;
        }
    }

    (void)q_start;
    float q_norm = d_Q_norms[q];
    const float *p_row = d_P_anchors + (size_t)q * (size_t)K;

    if (d_cluster_graph_adj != NULL && cluster_graph_k > 0)
    {
        /* Graph-guided cluster routing: warp-collaborative centroid discovery */
        int my_best_c0 = -1;
        int my_best_c1 = -1;
        float my_min_d0 = 1e30f;
        float my_min_d1 = 1e30f;

        for (int c = lane; c < K; c += 32)
        {
            float a_norm = d_A_norms[c];
            float dot = p_row[c];
            float dist_sq = q_norm + a_norm - 2.0f * dot;
            if (dist_sq < 0.0f)
            {
                dist_sq = 0.0f;
            }
            if (dist_sq < my_min_d0)
            {
                my_min_d1 = my_min_d0;
                my_best_c1 = my_best_c0;
                my_min_d0 = dist_sq;
                my_best_c0 = c;
            }
            else if (dist_sq < my_min_d1)
            {
                my_min_d1 = dist_sq;
                my_best_c1 = c;
            }
        } // for (int c = lane; c < K; c += 32)

        /* Intra-warp reduction to find global top 2 centroids */
        #pragma unroll
        for (int offset = 16; offset > 0; offset /= 2)
        {
            float other_d0 = __shfl_down_sync(0xffffffff, my_min_d0, offset);
            int   other_c0 = __shfl_down_sync(0xffffffff, my_best_c0, offset);
            float other_d1 = __shfl_down_sync(0xffffffff, my_min_d1, offset);
            int   other_c1 = __shfl_down_sync(0xffffffff, my_best_c1, offset);

            if (other_c0 >= 0)
            {
                if (other_d0 < my_min_d0)
                {
                    my_min_d1 = my_min_d0;
                    my_best_c1 = my_best_c0;
                    my_min_d0 = other_d0;
                    my_best_c0 = other_c0;
                    if (other_c1 >= 0 && other_d1 < my_min_d1)
                    {
                        my_min_d1 = other_d1;
                        my_best_c1 = other_c1;
                    }
                }
                else if (other_d0 < my_min_d1)
                {
                    my_min_d1 = other_d0;
                    my_best_c1 = other_c0;
                }
                else if (other_c1 >= 0 && other_d1 < my_min_d1)
                {
                    my_min_d1 = other_d1;
                    my_best_c1 = other_c1;
                }
            }
        }

        int best_c0 = __shfl_sync(0xffffffff, my_best_c0, 0);
        int best_c1 = __shfl_sync(0xffffffff, my_best_c1, 0);

        if (lane == 0)
        {
            #define INSERT_GRAPH_CLUSTER(c_cand)                              \
                do                                                            \
                {                                                             \
                    int cl__ = (c_cand);                                      \
                    if (cl__ >= 0 && cl__ < K)                                \
                    {                                                         \
                        bool found__ = false;                                 \
                        for (int j__ = 0; j__ < cur_nprobe; j__++)            \
                        {                                                     \
                            if (s_cand_cls[warp_in_block][j__] == cl__)       \
                            {                                                 \
                                found__ = true;                               \
                                break;                                        \
                            }                                                 \
                        }                                                     \
                        if (!found__)                                         \
                        {                                                     \
                            float anorm__ = d_A_norms[cl__];                  \
                            float dot__ = p_row[cl__];                        \
                            float dsq__ = q_norm + anorm__ - 2.0f * dot__;    \
                            if (dsq__ < 0.0f)                                 \
                            {                                                 \
                                dsq__ = 0.0f;                                 \
                            }                                                 \
                            float dist__ = sqrtf(dsq__);                      \
                            float r__ = d_cluster_radii[cl__];                \
                            float lb__ = dist__ - r__;                        \
                            if (lb__ < 0.0f)                                  \
                            {                                                 \
                                lb__ = 0.0f;                                  \
                            }                                                 \
                            if (lb__ <                                        \
                                s_cand_bounds[warp_in_block][cur_nprobe - 1]) \
                            {                                                 \
                                int pos__ = cur_nprobe - 1;                   \
                                while (pos__ > 0 &&                           \
                                       s_cand_bounds[warp_in_block][pos__ - 1] > lb__) \
                                {                                             \
                                    s_cand_bounds[warp_in_block][pos__] =     \
                                        s_cand_bounds[warp_in_block][pos__ - 1]; \
                                    s_cand_dists[warp_in_block][pos__]  =     \
                                        s_cand_dists[warp_in_block][pos__ - 1];  \
                                    s_cand_cls[warp_in_block][pos__]    =     \
                                        s_cand_cls[warp_in_block][pos__ - 1]; \
                                    pos__--;                                  \
                                }                                             \
                                s_cand_bounds[warp_in_block][pos__] = lb__;   \
                                s_cand_dists[warp_in_block][pos__]  = dist__; \
                                s_cand_cls[warp_in_block][pos__]    = cl__;   \
                            }                                                 \
                        }                                                     \
                    }                                                         \
                } while (0)

            /* Insert top 2 seed clusters */
            if (best_c0 >= 0)
            {
                INSERT_GRAPH_CLUSTER(best_c0);
            }
            if (best_c1 >= 0)
            {
                INSERT_GRAPH_CLUSTER(best_c1);
            }

            /* Insert 1-hop neighbors of closest centroid */
            if (best_c0 >= 0)
            {
                const int *adj0 = d_cluster_graph_adj +
                                  (size_t)best_c0 * (size_t)cluster_graph_k;
                for (int i = 0; i < cluster_graph_k; i++)
                {
                    INSERT_GRAPH_CLUSTER(adj0[i]);
                }
            }

            /* Insert 1-hop neighbors of second centroid */
            if (best_c1 >= 0)
            {
                const int *adj1 = d_cluster_graph_adj +
                                  (size_t)best_c1 * (size_t)cluster_graph_k;
                int half_k = cluster_graph_k / 2;
                for (int i = 0; i < half_k; i++)
                {
                    INSERT_GRAPH_CLUSTER(adj1[i]);
                }
            }

            /* Insert 2-hop neighbors for top neighbors of closest centroid */
            if (best_c0 >= 0 && cluster_graph_k > 0)
            {
                const int *adj0 = d_cluster_graph_adj +
                                  (size_t)best_c0 * (size_t)cluster_graph_k;
                int n_hops = (cluster_graph_k > 4) ? 4 : cluster_graph_k;
                for (int h = 0; h < n_hops; h++)
                {
                    int c_h = adj0[h];
                    if (c_h >= 0 && c_h < K)
                    {
                        const int *adj_h = d_cluster_graph_adj +
                                          (size_t)c_h * (size_t)cluster_graph_k;
                        int sub_k = cluster_graph_k / 2;
                        for (int j = 0; j < sub_k; j++)
                        {
                            INSERT_GRAPH_CLUSTER(adj_h[j]);
                        }
                    }
                }
            }

            #undef INSERT_GRAPH_CLUSTER
        } // if (lane == 0)
    }
    else
    {
        /* Fallback: warp-parallel scan over all K clusters (32 clusters per step) */
        float tau_bound = 1e30f;

        for (int c_base = 0; c_base < K; c_base += 32)
        {
            int c = c_base + lane;
            float lb = 1e30f;
            float dist = 1e30f;
            bool cand_valid = false;

            if (c < K)
            {
                float a_norm = d_A_norms[c];
                float dot = p_row[c];
                float dist_sq = q_norm + a_norm - 2.0f * dot;
                if (dist_sq < 0.0f)
                {
                    dist_sq = 0.0f;
                }
                dist = sqrtf(dist_sq);
                float radius = d_cluster_radii[c];
                lb = dist - radius;
                if (lb < 0.0f)
                {
                    lb = 0.0f;
                }
                cand_valid = (lb < tau_bound);
            }

            uint32_t mask = __ballot_sync(0xffffffff, cand_valid);
            while (mask != 0)
            {
                int winner_lane = __ffs(mask) - 1;
                float winner_lb = __shfl_sync(0xffffffff, lb, winner_lane);
                float winner_dist = __shfl_sync(0xffffffff, dist, winner_lane);
                int winner_c = c_base + winner_lane;

                if (lane == 0)
                {
                    if (winner_lb < s_cand_bounds[warp_in_block][cur_nprobe - 1])
                    {
                        int pos = cur_nprobe - 1;
                        while (pos > 0 &&
                               s_cand_bounds[warp_in_block][pos - 1] > winner_lb)
                        {
                            s_cand_bounds[warp_in_block][pos] =
                                s_cand_bounds[warp_in_block][pos - 1];
                            s_cand_dists[warp_in_block][pos]  =
                                s_cand_dists[warp_in_block][pos - 1];
                            s_cand_cls[warp_in_block][pos]    =
                                s_cand_cls[warp_in_block][pos - 1];
                            pos--;
                        }
                        s_cand_bounds[warp_in_block][pos] = winner_lb;
                        s_cand_dists[warp_in_block][pos]  = winner_dist;
                        s_cand_cls[warp_in_block][pos]    = winner_c;
                    }
                    tau_bound = s_cand_bounds[warp_in_block][cur_nprobe - 1];
                }

                tau_bound = __shfl_sync(0xffffffff, tau_bound, 0);
                mask &= mask - 1;
            } // while (mask != 0)
        } // for (int c_base = 0; c_base < K; c_base += 32)
    } // else

    if (lane == 0)
    {
        int out_offset = q * cur_nprobe;
        int count = 0;
        for (int i = 0; i < cur_nprobe; i++)
        {
            if (s_cand_cls[warp_in_block][i] >= 0)
            {
                d_active_clusters[out_offset + count] = s_cand_cls[warp_in_block][i];
                d_active_bounds[out_offset + count]   = s_cand_bounds[warp_in_block][i];
                d_active_dists[out_offset + count]    = s_cand_dists[warp_in_block][i];
                count++;
            }
        }
        d_active_counts[q] = count;
    }
}

__global__ void knn_ivf_warp_search_kernel(
    const float        *__restrict__ d_Q,
    const int          *__restrict__ d_active_clusters,
    const float        *__restrict__ d_active_bounds,
    const float        *__restrict__ d_active_dists,
    const int          *__restrict__ d_active_counts,
    const int          *__restrict__ d_cluster_offsets,
    const int          *__restrict__ d_cluster_sizes,
    const float        *__restrict__ d_cluster_radii,
    const int          *__restrict__ d_member_frame_ids,
    const float        *__restrict__ d_member_r_anchors,
    const float        *__restrict__ d_vectors_ivf,
    const float        *__restrict__ d_anchors,
    const int32_t      *__restrict__ d_vectors_rq8_words,
    const int32_t      *__restrict__ d_member_norms_sq,
    const float        *__restrict__ d_cluster_scales,
    const float        *__restrict__ d_cluster_inv_scales,
    const float        *__restrict__ d_cluster_err_radii,
    int                              has_rq8,
    int                              dim_words,
    int                              B_q,
    int                              q_start,
    int                              D,
    int                              k,
    int                              dtmin,
    int                              past_only,
    int                              future_only,
    float                            rlim_sq,
    int                              is_cross_dataset,
    int                              nprobe_max,
    unsigned long long *__restrict__ d_total_evals,
    double             *__restrict__ d_out_dists,
    int                *__restrict__ d_out_indices)
{
    int warps_per_block = blockDim.x / 32;
    int warp_in_block = threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    int q = blockIdx.x * warps_per_block + warp_in_block;

    __shared__ float s_warp_dist_sq[IVF_MAX_WARPS_PER_BLOCK][MAX_STATIC_K];
    __shared__ int   s_warp_id[IVF_MAX_WARPS_PER_BLOCK][MAX_STATIC_K];

    if (q >= B_q)
    {
        return;
    }

    float init_tau_sq = (rlim_sq > 0.0f) ? rlim_sq : 1e30f;
    if (lane == 0)
    {
        for (int i = 0; i < k; i++)
        {
            s_warp_dist_sq[warp_in_block][i] = init_tau_sq;
            s_warp_id[warp_in_block][i]      = -1;
        }
    }

    float tau_sq = init_tau_sq;
    float tau = sqrtf(tau_sq);
    int num_active = d_active_counts[q];
    int g_q = q_start + q;
    const float *q_vec = d_Q + (size_t)q * (size_t)D;
    int active_base = q * nprobe_max;
    int warp_evals = 0;

    float q_reg[32];
    if (D <= 32 && !has_rq8)
    {
        for (int d = 0; d < D; d++)
        {
            q_reg[d] = q_vec[d];
        }
    }

    for (int a = 0; a < num_active; a++)
    {
        float cl_bound = d_active_bounds[active_base + a];

        /* Level 1: Triangle inequality cluster pruning */
        if (cl_bound * cl_bound >= tau_sq)
        {
            break; // All remaining clusters have even larger bounds
        }

        int c = d_active_clusters[active_base + a];
        if (c < 0)
        {
            continue;
        }

        float d_qa = d_active_dists[active_base + a];
        float r_min = d_qa - tau;
        float r_max = d_qa + tau;

        int start_off = d_cluster_offsets[c];
        int count = d_cluster_sizes[c];

        float   scale_c = 1.0f;
        float   err_radius_c = 0.0f;
        int32_t q_word = 0;
        int32_t q_norm_sq = 0;

        if (has_rq8 && dim_words == 32 && D == 128 && d_anchors != NULL)
        {
            scale_c = d_cluster_scales[c];
            float inv_scale_c = d_cluster_inv_scales[c];
            err_radius_c = d_cluster_err_radii[c];
            const float *a_vec = d_anchors + (size_t)c * (size_t)D;

            int32_t q_part_sq = 0;
            #pragma unroll
            for (int sub = 0; sub < 4; sub++)
            {
                int d = lane * 4 + sub;
                float res = (q_vec[d] - a_vec[d]) * inv_scale_c;
                int val = (int)roundf(res);
                if (val < -127)
                {
                    val = -127;
                }
                if (val > 127)
                {
                    val = 127;
                }
                q_word |= ((uint32_t)(uint8_t)(int8_t)val) << (sub * 8);
                q_part_sq += val * val;
            }

            #pragma unroll
            for (int offset = 16; offset > 0; offset /= 2)
            {
                q_part_sq += __shfl_down_sync(0xffffffff, q_part_sq, offset);
            }
            q_norm_sq = __shfl_sync(0xffffffff, q_part_sq, 0);
        }

        int m_start = 0;
        if (r_min > 0.0f)
        {
            int low = 0;
            int high = count;
            while (low < high)
            {
                int mid = low + (high - low) / 2;
                if (d_member_r_anchors[start_off + mid] < r_min)
                {
                    low = mid + 1;
                }
                else
                {
                    high = mid;
                }
            }
            m_start = low;
        }

        if (D <= 32 && !has_rq8)
        {
            /* Fast path: 32 members scored concurrently per warp with register arithmetic */
            for (int m_base = m_start; m_base < count; m_base += 32)
            {
                int m = m_base + lane;
                int cand_idx = start_off + m;
                bool is_above_rmax = false;
                bool valid = false;
                int g_c = -1;

                if (m < count)
                {
                    float r_m = d_member_r_anchors[cand_idx];
                    if (r_m > r_max)
                    {
                        is_above_rmax = true;
                    }
                    else
                    {
                        g_c = d_member_frame_ids[cand_idx];
                        valid = true;
                        if (!is_cross_dataset)
                        {
                            if (abs(g_q - g_c) < dtmin ||
                                (past_only && g_c >= g_q) ||
                                (future_only && g_c <= g_q))
                            {
                                valid = false;
                            }
                        }
                    }
                } // if (m < count)

                uint32_t break_mask = __ballot_sync(0xffffffff, is_above_rmax);
                uint32_t eval_mask = __ballot_sync(0xffffffff, valid);
                warp_evals += __popc(eval_mask);

                float diff_sum = 1e30f;
                bool candidate_beats_tau = false;

                if (valid)
                {
                    const float *cand_vec = d_vectors_ivf + (size_t)cand_idx * (size_t)D;
                    float sum = 0.0f;
                    for (int d = 0; d < D; d++)
                    {
                        float diff = q_reg[d] - cand_vec[d];
                        sum += diff * diff;
                    }
                    diff_sum = sum;
                    candidate_beats_tau = (diff_sum < tau_sq);
                }

                uint32_t win_mask = __ballot_sync(0xffffffff, candidate_beats_tau);
                while (win_mask != 0)
                {
                    int winner_lane = __ffs(win_mask) - 1;
                    float winner_dist = __shfl_sync(0xffffffff, diff_sum, winner_lane);
                    int winner_gc = __shfl_sync(0xffffffff, g_c, winner_lane);

                    if (lane == 0)
                    {
                        if (winner_dist < tau_sq)
                        {
                            int pos = k - 1;
                            while (pos > 0 &&
                                   s_warp_dist_sq[warp_in_block][pos - 1] > winner_dist)
                            {
                                s_warp_dist_sq[warp_in_block][pos] =
                                    s_warp_dist_sq[warp_in_block][pos - 1];
                                s_warp_id[warp_in_block][pos]      =
                                    s_warp_id[warp_in_block][pos - 1];
                                pos--;
                            }
                            s_warp_dist_sq[warp_in_block][pos] = winner_dist;
                            s_warp_id[warp_in_block][pos]      = winner_gc;
                            tau_sq = s_warp_dist_sq[warp_in_block][k - 1];
                        }
                    } // if (lane == 0)

                    win_mask &= ~(1u << winner_lane);
                } // while (win_mask != 0)

                tau_sq = __shfl_sync(0xffffffff, tau_sq, 0);
                tau = sqrtf(tau_sq);
                r_min = d_qa - tau;
                r_max = d_qa + tau;

                if (break_mask != 0)
                {
                    break;
                }
            } // for (int m_base = m_start; ...)
        } // if (D <= 32 && !has_rq8)
        else
        {
            for (int m = m_start; m < count; m++)
            {
                int cand_idx = start_off + m;
                float r_m = d_member_r_anchors[cand_idx];

                /* Level 2 & 3: Annular lower and upper pruning */
                if (r_m > r_max)
                {
                    break; // Members monotonically sorted by r_anchor
                }

                int g_c = d_member_frame_ids[cand_idx];

                if (!is_cross_dataset)
                {
                    if (abs(g_q - g_c) < dtmin)
                    {
                        continue;
                    }
                    if (past_only && g_c >= g_q)
                    {
                        continue;
                    }
                    if (future_only && g_c <= g_q)
                    {
                        continue;
                    }
                }

                /* Level 4: INT8 DP4A metric lower-bound register filter */
                if (has_rq8 && dim_words == 32 && D == 128)
                {
                    int32_t c_word = d_vectors_rq8_words[(size_t)cand_idx * 32 + (size_t)lane];
                    int32_t prod = __dp4a(q_word, c_word, 0);

                    #pragma unroll
                    for (int offset = 16; offset > 0; offset /= 2)
                    {
                        prod += __shfl_down_sync(0xffffffff, prod, offset);
                    }

                    int skip = 0;
                    if (lane == 0)
                    {
                        int32_t c_norm_sq = d_member_norms_sq[cand_idx];
                        int32_t ssd = q_norm_sq + c_norm_sq - 2 * prod;
                        if (ssd < 0)
                        {
                            ssd = 0;
                        }
                        float d_quant = scale_c * sqrtf((float)ssd);
                        float d_lb = d_quant - 2.0f * err_radius_c;
                        if (d_lb > 0.0f && d_lb * d_lb >= tau_sq)
                        {
                            skip = 1;
                        }
                    }
                    skip = __shfl_sync(0xffffffff, skip, 0);
                    if (skip)
                    {
                        continue; // Pruned in registers! Zero FP32 VRAM memory reads!
                    }
                } // if (has_rq8 && ...)

                warp_evals++;
                const float *cand_vec = d_vectors_ivf + (size_t)cand_idx * (size_t)D;

                /* Warp-collaborative distance computation with coalesced loads */
                float diff_sum = 0.0f;
                for (int d = lane; d < D; d += 32)
                {
                    float diff = q_vec[d] - cand_vec[d];
                    diff_sum += diff * diff;
                }

                /* Intra-warp reduction */
                #pragma unroll
                for (int offset = 16; offset > 0; offset /= 2)
                {
                    diff_sum += __shfl_down_sync(0xffffffff, diff_sum, offset);
                }

                if (lane == 0)
                {
                    if (diff_sum < tau_sq)
                    {
                        int pos = k - 1;
                        while (pos > 0 &&
                               s_warp_dist_sq[warp_in_block][pos - 1] > diff_sum)
                        {
                            s_warp_dist_sq[warp_in_block][pos] =
                                s_warp_dist_sq[warp_in_block][pos - 1];
                            s_warp_id[warp_in_block][pos]      =
                                s_warp_id[warp_in_block][pos - 1];
                            pos--;
                        }
                        s_warp_dist_sq[warp_in_block][pos] = diff_sum;
                        s_warp_id[warp_in_block][pos]      = g_c;
                        tau_sq = s_warp_dist_sq[warp_in_block][k - 1];
                    }
                } // if (lane == 0)

                tau_sq = __shfl_sync(0xffffffff, tau_sq, 0);
                tau = sqrtf(tau_sq);
                r_min = d_qa - tau;
                r_max = d_qa + tau;
            } // for (int m = 0; ...)
        } // else (D > 32 or has_rq8)
    } // for (int a = 0; ...)

    if (lane == 0)
    {
        size_t out_base = (size_t)q * (size_t)k;
        for (int i = 0; i < k; i++)
        {
            int id = s_warp_id[warp_in_block][i];
            float dsq = s_warp_dist_sq[warp_in_block][i];
            d_out_indices[out_base + i] = id;
            d_out_dists[out_base + i]   = (id >= 0) ? (double)sqrtf(dsq) : -1.0;
        }

        if (d_total_evals != NULL)
        {
            atomicAdd(d_total_evals, (unsigned long long)warp_evals);
        }
    }
}

/**
 * knn_ivf_streaming_single_frame_kernel() - Dedicated ultra-low latency single-frame search.
 */
__global__ void knn_ivf_streaming_single_frame_kernel(
    const float *__restrict__ d_query,
    const float *__restrict__ d_anchors,
    const float *__restrict__ d_anchor_norms,
    const float *__restrict__ d_cluster_radii,
    const int   *__restrict__ d_cluster_offsets,
    const int   *__restrict__ d_cluster_sizes,
    const int   *__restrict__ d_member_frame_ids,
    const float *__restrict__ d_member_r_anchors,
    const float *__restrict__ d_vectors_ivf,
    int                       K,
    int                       D,
    int                       k,
    int                       nprobe,
    int                       dtmin,
    int                       past_only,
    int                       future_only,
    float                     rlim_sq,
    int                       is_cross_dataset,
    int                       query_frame_id,
    double      *__restrict__ d_out_dists,
    int         *__restrict__ d_out_indices)
{
    int tid = threadIdx.x;
    int lane = tid % 32;
    int warp_id = tid / 32;
    int num_warps = (blockDim.x + 31) / 32;
    if (num_warps > 32)
    {
        num_warps = 32;
    }

    __shared__ float s_query_norm;
    __shared__ float s_active_bounds[MAX_ACTIVE_CLUSTERS];
    __shared__ int   s_active_clusters[MAX_ACTIVE_CLUSTERS];
    __shared__ float s_warp_tau[32];
    __shared__ float s_warp_dists[32][MAX_STATIC_K];
    __shared__ int   s_warp_ids[32][MAX_STATIC_K];

    if (k <= 0)
    {
        return;
    }

    int eff_k = (k < MAX_STATIC_K) ? k : MAX_STATIC_K;
    int eff_nprobe = (nprobe < MAX_ACTIVE_CLUSTERS) ? nprobe : MAX_ACTIVE_CLUSTERS;
    if (eff_nprobe > K)
    {
        eff_nprobe = K;
    }
    if (eff_nprobe < 1)
    {
        eff_nprobe = (K > 0) ? 1 : 0;
    }

    if (eff_nprobe <= 0)
    {
        for (int i = tid; i < k; i += blockDim.x)
        {
            d_out_indices[i] = -1;
            d_out_dists[i]   = -1.0;
        }
        return;
    }

    /* Step 1: Compute query norm across active warps */
    float local_q_norm = 0.0f;
    if (warp_id < num_warps)
    {
        for (int d = tid; d < D; d += num_warps * 32)
        {
            float val = d_query[d];
            local_q_norm += val * val;
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset /= 2)
        {
            local_q_norm += __shfl_down_sync(0xffffffff, local_q_norm, offset);
        }
        if (lane == 0)
        {
            s_warp_tau[warp_id] = local_q_norm;
        }
    }
    __syncthreads();

    if (tid == 0)
    {
        float sum_norm = 0.0f;
        for (int w = 0; w < num_warps; w++)
        {
            sum_norm += s_warp_tau[w];
        }
        s_query_norm = sum_norm;
    }
    for (int i = tid; i < eff_nprobe; i += blockDim.x)
    {
        s_active_bounds[i]   = 1e30f;
        s_active_clusters[i] = -1;
    }
    __syncthreads();

    float q_norm = s_query_norm;

    /* Step 2: Select global smallest-lower-bound eff_nprobe clusters */
    for (int c_base = 0; c_base < K; c_base += num_warps)
    {
        if (warp_id < num_warps)
        {
            int c = c_base + warp_id;
            float lb = 1e30f;
            if (c < K)
            {
                const float *a_vec = d_anchors + (size_t)c * (size_t)D;
                float dot = 0.0f;
                for (int d = lane; d < D; d += 32)
                {
                    dot += d_query[d] * a_vec[d];
                }
                #pragma unroll
                for (int offset = 16; offset > 0; offset /= 2)
                {
                    dot += __shfl_down_sync(0xffffffff, dot, offset);
                }
                if (lane == 0)
                {
                    float a_norm = d_anchor_norms[c];
                    float dist_sq = q_norm + a_norm - 2.0f * dot;
                    if (dist_sq < 0.0f)
                    {
                        dist_sq = 0.0f;
                    }
                    lb = sqrtf(dist_sq) - d_cluster_radii[c];
                    if (lb < 0.0f)
                    {
                        lb = 0.0f;
                    }
                }
            }
            if (lane == 0)
            {
                s_warp_tau[warp_id] = lb;
            }
        }
        __syncthreads();

        if (tid == 0)
        {
            for (int w = 0; w < num_warps; w++)
            {
                int cand_c = c_base + w;
                if (cand_c >= K)
                {
                    break;
                }
                float cand_lb = s_warp_tau[w];
                if (cand_lb < s_active_bounds[eff_nprobe - 1])
                {
                    int pos = eff_nprobe - 1;
                    while (pos > 0 && s_active_bounds[pos - 1] > cand_lb)
                    {
                        s_active_bounds[pos]   = s_active_bounds[pos - 1];
                        s_active_clusters[pos] = s_active_clusters[pos - 1];
                        pos--;
                    }
                    s_active_bounds[pos]   = cand_lb;
                    s_active_clusters[pos] = cand_c;
                }
            }
        }
        __syncthreads();
    }

    int total_clusters_to_search = eff_nprobe;

    /* Step 3: Initialize warp heaps */
    if (warp_id < num_warps && lane == 0)
    {
        for (int i = 0; i < eff_k; i++)
        {
            s_warp_dists[warp_id][i] = 1e30f;
            s_warp_ids[warp_id][i]   = -1;
        }
    }
    __syncthreads();

    if (warp_id < num_warps)
    {
        float my_tau_sq = 1e30f;

        /* Distribute active clusters across active warps */
        for (int a = warp_id; a < total_clusters_to_search; a += num_warps)
        {
            int c = s_active_clusters[a];
            if (c < 0)
            {
                continue;
            }
            float cl_lb = s_active_bounds[a];
            if (cl_lb * cl_lb >= my_tau_sq)
            {
                break;
            }

            int start_off = d_cluster_offsets[c];
            int count = d_cluster_sizes[c];

            for (int m = 0; m < count; m++)
            {
                int cand_idx = start_off + m;
                int g_c = d_member_frame_ids[cand_idx];

                if (!is_cross_dataset)
                {
                    if (abs(query_frame_id - g_c) < dtmin)
                    {
                        continue;
                    }
                    if (past_only && g_c >= query_frame_id)
                    {
                        continue;
                    }
                    if (future_only && g_c <= query_frame_id)
                    {
                        continue;
                    }
                }

                const float *cand_vec = d_vectors_ivf + (size_t)cand_idx * (size_t)D;
                float diff_sum = 0.0f;
                for (int d = lane; d < D; d += 32)
                {
                    float diff = d_query[d] - cand_vec[d];
                    diff_sum += diff * diff;
                }
                #pragma unroll
                for (int offset = 16; offset > 0; offset /= 2)
                {
                    diff_sum += __shfl_down_sync(0xffffffff, diff_sum, offset);
                }

                if (lane == 0)
                {
                    if (rlim_sq <= 0.0f || diff_sum <= rlim_sq)
                    {
                        if (diff_sum < my_tau_sq)
                        {
                            int pos = eff_k - 1;
                            while (pos > 0 &&
                                   s_warp_dists[warp_id][pos - 1] > diff_sum)
                            {
                                s_warp_dists[warp_id][pos] =
                                    s_warp_dists[warp_id][pos - 1];
                                s_warp_ids[warp_id][pos]   =
                                    s_warp_ids[warp_id][pos - 1];
                                pos--;
                            }
                            s_warp_dists[warp_id][pos] = diff_sum;
                            s_warp_ids[warp_id][pos]   = g_c;
                            my_tau_sq = s_warp_dists[warp_id][eff_k - 1];
                        }
                    }
                }
                my_tau_sq = __shfl_sync(0xffffffff, my_tau_sq, 0);
            } // for (int m = 0; ...)
        } // for (int a = warp_id; ...)
    }

    __syncthreads();

    /* Warp 0 merges active warp heaps and writes the final output */
    if (warp_id == 0 && lane == 0)
    {
        for (int w = 1; w < num_warps; w++)
        {
            for (int j = 0; j < eff_k; j++)
            {
                float cand_d = s_warp_dists[w][j];
                int   cand_g = s_warp_ids[w][j];
                if (cand_g < 0)
                {
                    continue;
                }

                if (cand_d < s_warp_dists[0][eff_k - 1])
                {
                    int pos = eff_k - 1;
                    while (pos > 0 && s_warp_dists[0][pos - 1] > cand_d)
                    {
                        s_warp_dists[0][pos] = s_warp_dists[0][pos - 1];
                        s_warp_ids[0][pos]   = s_warp_ids[0][pos - 1];
                        pos--;
                    }
                    s_warp_dists[0][pos] = cand_d;
                    s_warp_ids[0][pos]   = cand_g;
                }
            }
        }

        for (int i = 0; i < eff_k; i++)
        {
            d_out_indices[i] = s_warp_ids[0][i];
            d_out_dists[i]   = (s_warp_ids[0][i] >= 0)
                ? (double)sqrtf(s_warp_dists[0][i])
                : -1.0;
        }
        for (int i = eff_k; i < k; i++)
        {
            d_out_indices[i] = -1;
            d_out_dists[i]   = -1.0;
        }
    }
}

/**
 * knn_cuda_run_ivf_search() - Execute GPU hierarchical metric pruned k-NN search.
 * @config:    Active KnnConfig.
 * @model:     Active KnnModel with clusters and dataset vectors.
 * @results:   Output KnnResults structure to populate.
 * @telemetry: Output KnnTelemetry structure for timing and eviction stats.
 *
 * Return: 0 on success, -1 on failure/fallback.
 */
int knn_cuda_run_ivf_search(
    const KnnConfig *config,
    const KnnModel  *model,
    KnnResults      *results,
    KnnTelemetry    *telemetry)
{
    if (config == NULL || model == NULL || results == NULL || telemetry == NULL)
    {
        return -1;
    }

    int k = config->k;
    if (k > MAX_STATIC_K || model->num_clusters <= 0 || model->frame_elements <= 0)
    {
        return -1;
    }

    int is_cross_dataset = (config->query_data_path != NULL) ? 1 : 0;
    long N_query = model->total_dataset_frames;
    long q_w = model->frame_width;
    long q_h = model->frame_height;

    if (is_cross_dataset)
    {
        if (knn_reader_inspect(config->query_data_path, &N_query, &q_w, &q_h) != 0 ||
            N_query <= 0)
        {
            return -1;
        }
    }

    int K = model->num_clusters;
    long D = model->frame_elements;

    /* The IVF index and the self-query batches need the dataset in RAM: either the CLI cache
     * (dataset_buffer) or an in-memory dataset supplied by the caller (memory_data, e.g. the FPS
     * daemons). Otherwise decline; the caller falls back to the brute-force engine, which can
     * stream frames from the input file. */
    const void *frames = (model->dataset_buffer != NULL) ? model->dataset_buffer
                                                         : config->memory_data;
    if (frames == NULL)
    {
        fprintf(stderr, "Note: GPU IVF engine needs the dataset in memory "
                        "(not cached: -no-mem/-no-cache or larger than 2 GB).\n");
        return -1;
    }

    /* Allocate host results if not pre-allocated */
    int allocated_results = 0;
    results->num_queries = N_query;
    if (results->indices == NULL)
    {
        results->indices = (int *)malloc((size_t)N_query * (size_t)k * sizeof(int));
        allocated_results = 1;
    }
    if (results->distances == NULL)
    {
        results->distances = (double *)malloc((size_t)N_query * (size_t)k * sizeof(double));
        allocated_results = 1;
    }
    if (results->indices == NULL || results->distances == NULL)
    {
        if (allocated_results)
        {
            if (results->indices) { free(results->indices); results->indices = NULL; }
            if (results->distances) { free(results->distances); results->distances = NULL; }
        }
        return -1;
    }

    int status = -1;
    KnnModel *mut_model = (KnnModel *)model;
    GpuIvfIndex *ivf_idx = NULL;
    cublasHandle_t cublas_handle = NULL;
    float *d_anchors = NULL;
    float *d_anchor_norms = NULL;
    float *host_anchors = NULL;

    cudaStream_t streams[2] = {NULL, NULL};
    float  *d_Q[2] = {NULL, NULL};
    float  *d_P_anchors[2] = {NULL, NULL};
    int    *d_active_clusters[2] = {NULL, NULL};
    float  *d_active_bounds[2] = {NULL, NULL};
    float  *d_active_dists[2] = {NULL, NULL};
    int    *d_active_counts[2] = {NULL, NULL};
    double *d_out_dists[2] = {NULL, NULL};
    int    *d_out_indices[2] = {NULL, NULL};

    float  *host_query_batch[2] = {NULL, NULL};
    double *host_out_dists[2] = {NULL, NULL};
    int    *host_out_indices[2] = {NULL, NULL};
    long    batch_starts[2] = {0, 0};
    int     batch_lens[2] = {0, 0};

    float  *d_Q_norms[2] = {NULL, NULL};
    unsigned long long *d_total_evals = NULL;
    void   *frame_scratch = NULL;
    KnnFrameReader query_reader;
    int query_reader_opened = 0;
    float alpha = 1.0f;
    float beta = 0.0f;
    long progress_step = 1;
    unsigned long long h_total_evals = 0;
    double wall_time_ms = 0.0;
    int nprobe = 0;
    int B_q_max = 0;
    float rlim_sq = 0.0f;
    double prep_time_ms = 0.0;
    struct timespec loop_start_time;

    struct timespec start_time, end_time;
    clock_gettime(CLOCK_MONOTONIC, &start_time);

    int is_cached = (mut_model->gpu_ivf_index != NULL &&
                     mut_model->gpu_device_id == config->gpu_device_id);

    if (is_cached)
    {
        if (gric_cuda_init(config->gpu_device_id) != 0)
        {
            goto cleanup;
        }
        ivf_idx = (GpuIvfIndex *)mut_model->gpu_ivf_index;
        cublas_handle = (cublasHandle_t)mut_model->gpu_cublas_handle;
        d_anchors = mut_model->gpu_d_anchors;
        d_anchor_norms = mut_model->gpu_d_anchor_norms;
    }
    else
    {
        /* Destroy any previous stale cache on mut_model on its owning device */
        if (mut_model->gpu_ivf_index != NULL || mut_model->gpu_cublas_handle != NULL ||
            mut_model->gpu_d_anchors != NULL || mut_model->gpu_d_anchor_norms != NULL)
        {
            (void)cudaSetDevice(mut_model->gpu_device_id);
            if (mut_model->gpu_ivf_index != NULL)
            {
                gpu_ivf_index_destroy((GpuIvfIndex *)mut_model->gpu_ivf_index);
                mut_model->gpu_ivf_index = NULL;
            }
            if (mut_model->gpu_cublas_handle != NULL)
            {
                cublasDestroy((cublasHandle_t)mut_model->gpu_cublas_handle);
                mut_model->gpu_cublas_handle = NULL;
            }
            if (mut_model->gpu_d_anchors != NULL)
            {
                cudaFree(mut_model->gpu_d_anchors);
                mut_model->gpu_d_anchors = NULL;
            }
            if (mut_model->gpu_d_anchor_norms != NULL)
            {
                cudaFree(mut_model->gpu_d_anchor_norms);
                mut_model->gpu_d_anchor_norms = NULL;
            }
        }

        /* Step 1: Build GPU Inverted Index */
        ivf_idx = gpu_ivf_index_create(model, frames, config->gpu_device_id);
        if (ivf_idx == NULL)
        {
            goto cleanup;
        }

        CUBLAS_CHECK(cublasCreate(&cublas_handle));
        cublasSetMathMode(cublas_handle, CUBLAS_DEFAULT_MATH);

        /* Upload cluster anchors and compute norms */
        host_anchors = (float *)malloc((size_t)K * (size_t)D * sizeof(float));
        if (host_anchors == NULL)
        {
            goto cleanup;
        }

        for (int c = 0; c < K; c++)
        {
            if (model->clusters[c].anchor_data == NULL)
            {
                goto cleanup;
            }
            float *dst = host_anchors + (size_t)c * (size_t)D;
            if (model->is_double)
            {
                const double *src = (const double *)model->clusters[c].anchor_data;
                for (long d = 0; d < D; d++)
                {
                    dst[d] = (float)src[d];
                }
            }
            else
            {
                memcpy(dst, model->clusters[c].anchor_data, (size_t)D * sizeof(float));
            }
        }

        CUDA_CHECK(cudaMalloc((void **)&d_anchors, (size_t)K * (size_t)D * sizeof(float)));
        CUDA_CHECK(cudaMalloc((void **)&d_anchor_norms, (size_t)K * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_anchors, host_anchors, (size_t)K * (size_t)D * sizeof(float),
                              cudaMemcpyHostToDevice));
        free(host_anchors);
        host_anchors = NULL;

        {
            int threads = 128;
            int blocks = (K + (threads / 32) - 1) / (threads / 32);
            compute_vector_norms_kernel<<<blocks, threads>>>(d_anchors, K, (int)D, d_anchor_norms);
            CUDA_CHECK(cudaGetLastError());
        }

        mut_model->gpu_ivf_index = (void *)ivf_idx;
        mut_model->gpu_cublas_handle = (void *)cublas_handle;
        mut_model->gpu_d_anchors = d_anchors;
        mut_model->gpu_d_anchor_norms = d_anchor_norms;
        mut_model->gpu_device_id = config->gpu_device_id;
    } // else (!is_cached)

    nprobe = (config->gpu_nprobe > 0) ? config->gpu_nprobe :
             ((ivf_idx->d_cluster_graph_adj != NULL && ivf_idx->cluster_graph_k > 0) ? 48 :
              ((K <= 64) ? K : ((K / 8 > 256) ? 256 : (K / 8 < 64 ? 64 : K / 8))));
    if (nprobe > MAX_ACTIVE_CLUSTERS)
    {
        nprobe = MAX_ACTIVE_CLUSTERS;
    }
    if (nprobe > K)
    {
        nprobe = K;
    }

    B_q_max = (config->gpu_batch_size > 0) ? config->gpu_batch_size : DEFAULT_QUERY_BATCH;
    if (B_q_max > N_query)
    {
        B_q_max = (int)N_query;
    }

    rlim_sq = (config->rlim_cutoff > 0.0) ?
              (float)(config->rlim_cutoff * config->rlim_cutoff) : 0.0f;

    /* Allocate batch query buffers for two-stream overlap */
    for (int s = 0; s < 2; s++)
    {
        CUDA_CHECK(cudaStreamCreate(&streams[s]));

        CUDA_CHECK(cudaMalloc((void **)&d_Q[s], (size_t)B_q_max * (size_t)D * sizeof(float)));
        CUDA_CHECK(cudaMalloc((void **)&d_Q_norms[s], (size_t)B_q_max * sizeof(float)));
        CUDA_CHECK(cudaMalloc((void **)&d_P_anchors[s],
                              (size_t)B_q_max * (size_t)K * sizeof(float)));
        CUDA_CHECK(cudaMalloc((void **)&d_active_clusters[s],
                              (size_t)B_q_max * (size_t)nprobe * sizeof(int)));
        CUDA_CHECK(cudaMalloc((void **)&d_active_bounds[s],
                              (size_t)B_q_max * (size_t)nprobe * sizeof(float)));
        CUDA_CHECK(cudaMalloc((void **)&d_active_dists[s],
                              (size_t)B_q_max * (size_t)nprobe * sizeof(float)));
        CUDA_CHECK(cudaMalloc((void **)&d_active_counts[s], (size_t)B_q_max * sizeof(int)));
        CUDA_CHECK(cudaMalloc((void **)&d_out_dists[s],
                              (size_t)B_q_max * (size_t)k * sizeof(double)));
        CUDA_CHECK(cudaMalloc((void **)&d_out_indices[s],
                              (size_t)B_q_max * (size_t)k * sizeof(int)));

        CUDA_CHECK(cudaMallocHost((void **)&host_query_batch[s],
                                  (size_t)B_q_max * (size_t)D * sizeof(float)));
        CUDA_CHECK(cudaMallocHost((void **)&host_out_dists[s],
                                  (size_t)B_q_max * (size_t)k * sizeof(double)));
        CUDA_CHECK(cudaMallocHost((void **)&host_out_indices[s],
                                  (size_t)B_q_max * (size_t)k * sizeof(int)));
    }

    CUDA_CHECK(cudaMalloc((void **)&d_total_evals, sizeof(unsigned long long)));
    CUDA_CHECK(cudaMemset(d_total_evals, 0, sizeof(unsigned long long)));

    if (is_cross_dataset)
    {
        if (knn_reader_open(&query_reader, config->query_data_path, N_query,
                            q_w, q_h, model->is_double) != 0)
        {
            goto cleanup;
        }
        query_reader_opened = 1;
        frame_scratch = malloc((size_t)D * (model->is_double ? sizeof(double) : sizeof(float)));
        if (frame_scratch == NULL)
        {
            goto cleanup;
        }
    }

    alpha = 1.0f;
    beta = 0.0f;
    progress_step = (N_query / 50 > 0) ? N_query / 50 : 1;
    clock_gettime(CLOCK_MONOTONIC, &loop_start_time);
    prep_time_ms = (loop_start_time.tv_sec - start_time.tv_sec) * 1000.0 +
                   (loop_start_time.tv_nsec - start_time.tv_nsec) / 1000000.0;

    for (long q_start = 0; q_start < N_query; q_start += B_q_max)
    {
        int slot = (int)((q_start / B_q_max) % 2);
        int cur_Bq = (int)((q_start + B_q_max <= N_query) ? B_q_max : (N_query - q_start));

        /* If previous batch in this slot was launched, wait and harvest results */
        if (batch_lens[slot] > 0)
        {
            CUDA_CHECK(cudaStreamSynchronize(streams[slot]));
            long prev_q = batch_starts[slot];
            int  prev_Bq = batch_lens[slot];

            for (int i = 0; i < prev_Bq; i++)
            {
                long q_id = prev_q + i;
                size_t b_off = (size_t)i * (size_t)k;
                for (int j = 0; j < k; j++)
                {
                    results->indices[q_id * k + j]   = host_out_indices[slot][b_off + j];
                    results->distances[q_id * k + j] = host_out_dists[slot][b_off + j];
                }
            }

            if (config->progress_mode)
            {
                long done = prev_q + prev_Bq;
                if (done % progress_step == 0 || done == N_query)
                {
                    double pct = 100.0 * (double)done / (double)N_query;
                    int bar_offset = 40 - (int)(pct * 0.4);
                    if (bar_offset < 0)
                    {
                        bar_offset = 0;
                    }
                    if (bar_offset > 40)
                    {
                        bar_offset = 40;
                    }
                    const char *bar = "========================================";
                    printf("\rSearching k-NN (GPU IVF): [%-40s] %5.1f%% (%ld / %ld frames)",
                           &bar[bar_offset], pct, done, N_query);
                    fflush(stdout);
                }
            } // if (config->progress_mode)

            batch_lens[slot] = 0;
        } // if (batch_lens[slot] > 0)

        batch_starts[slot] = q_start;
        batch_lens[slot] = cur_Bq;

        /* Ingest query batch into pinned host_query_batch[slot] */
        if (!is_cross_dataset)
        {
            if (model->is_double)
            {
                const double *src = (const double *)frames + (size_t)q_start * (size_t)D;
                for (size_t i = 0; i < (size_t)cur_Bq * (size_t)D; i++)
                {
                    host_query_batch[slot][i] = (float)src[i];
                }
            }
            else
            {
                const float *src = (const float *)frames + (size_t)q_start * (size_t)D;
                memcpy(host_query_batch[slot], src, (size_t)cur_Bq * (size_t)D * sizeof(float));
            }
        }
        else
        {
            for (int i = 0; i < cur_Bq; i++)
            {
                if (knn_reader_read_frame(&query_reader, q_start + i, frame_scratch) != 0)
                {
                    goto cleanup;
                }
                float *dst = host_query_batch[slot] + (size_t)i * (size_t)D;
                if (model->is_double)
                {
                    const double *fr_d = (const double *)frame_scratch;
                    for (long d = 0; d < D; d++)
                    {
                        dst[d] = (float)fr_d[d];
                    }
                }
                else
                {
                    memcpy(dst, frame_scratch, (size_t)D * sizeof(float));
                }
            }
        }

        /* Asynchronous upload to d_Q[slot] on streams[slot] */
        CUDA_CHECK(cudaMemcpyAsync(d_Q[slot], host_query_batch[slot],
                                   (size_t)cur_Bq * (size_t)D * sizeof(float),
                                   cudaMemcpyHostToDevice, streams[slot]));

        {
            int threads = 128;
            int blocks = (cur_Bq + (threads / 32) - 1) / (threads / 32);
            compute_vector_norms_kernel<<<blocks, threads, 0, streams[slot]>>>(
                d_Q[slot], cur_Bq, (int)D, d_Q_norms[slot]);
            CUDA_CHECK(cudaGetLastError());
        }

        /* Stage 1: Coarse Anchor Filter via cuBLAS IEEE FP32 GEMM on streams[slot] */
        CUBLAS_CHECK(cublasSetStream(cublas_handle, streams[slot]));
        CUBLAS_CHECK(cublasSgemm(cublas_handle, CUBLAS_OP_T, CUBLAS_OP_N,
                                 K, cur_Bq, (int)D,
                                 &alpha,
                                 d_anchors, (int)D,
                                 d_Q[slot], (int)D,
                                 &beta,
                                 d_P_anchors[slot], K));

        {
            int threads_per_block = 256;
            int warps_per_block = threads_per_block / 32;
            int blocks = (cur_Bq + warps_per_block - 1) / warps_per_block;
            select_candidate_clusters_kernel<<<blocks, threads_per_block, 0, streams[slot]>>>(
                d_Q_norms[slot], d_anchor_norms, d_P_anchors[slot], ivf_idx->d_cluster_radii,
                (config->use_cluster_graph ? ivf_idx->d_cluster_graph_adj : NULL),
                ivf_idx->cluster_graph_k,
                cur_Bq, K, nprobe, (int)q_start,
                d_active_clusters[slot], d_active_bounds[slot], d_active_dists[slot],
                d_active_counts[slot]);
            CUDA_CHECK(cudaGetLastError());
        }

        /* Stage 2: Fused Warp-Scanning over Inverted Index with Metric Pruning */
        {
            int threads_per_block = 256;
            int warps_per_block = threads_per_block / 32;
            int blocks = (cur_Bq + warps_per_block - 1) / warps_per_block;

            knn_ivf_warp_search_kernel<<<blocks, threads_per_block, 0, streams[slot]>>>(
                d_Q[slot], d_active_clusters[slot], d_active_bounds[slot], d_active_dists[slot],
                d_active_counts[slot],
                ivf_idx->d_cluster_offsets, ivf_idx->d_cluster_sizes,
                ivf_idx->d_cluster_radii, ivf_idx->d_member_frame_ids,
                ivf_idx->d_member_r_anchors, ivf_idx->d_vectors_ivf,
                d_anchors,
                ivf_idx->d_vectors_rq8_words,
                ivf_idx->d_member_norms_sq,
                ivf_idx->d_cluster_scales,
                ivf_idx->d_cluster_inv_scales,
                ivf_idx->d_cluster_err_radii,
                (config->use_rq8 && ivf_idx->has_rq8) ? 1 : 0,
                ivf_idx->dim_words,
                cur_Bq, (int)q_start, (int)D, k,
                config->min_temporal_sep, config->past_only, config->future_only,
                rlim_sq, is_cross_dataset, nprobe,
                d_total_evals, d_out_dists[slot], d_out_indices[slot]);
            CUDA_CHECK(cudaGetLastError());
        }

        /* Download batch results asynchronously */
        CUDA_CHECK(cudaMemcpyAsync(host_out_dists[slot], d_out_dists[slot],
                                   (size_t)cur_Bq * (size_t)k * sizeof(double),
                                   cudaMemcpyDeviceToHost, streams[slot]));
        CUDA_CHECK(cudaMemcpyAsync(host_out_indices[slot], d_out_indices[slot],
                                   (size_t)cur_Bq * (size_t)k * sizeof(int),
                                   cudaMemcpyDeviceToHost, streams[slot]));
    } // for (long q_start = 0; ...)

    /* Drain all in-flight batches remaining in streams */
    for (int slot = 0; slot < 2; slot++)
    {
        if (batch_lens[slot] > 0)
        {
            CUDA_CHECK(cudaStreamSynchronize(streams[slot]));
            long prev_q = batch_starts[slot];
            int  prev_Bq = batch_lens[slot];

            for (int i = 0; i < prev_Bq; i++)
            {
                long q_id = prev_q + i;
                size_t b_off = (size_t)i * (size_t)k;
                for (int j = 0; j < k; j++)
                {
                    results->indices[q_id * k + j]   = host_out_indices[slot][b_off + j];
                    results->distances[q_id * k + j] = host_out_dists[slot][b_off + j];
                }
            }

            if (config->progress_mode)
            {
                long done = prev_q + prev_Bq;
                if (done % progress_step == 0 || done == N_query)
                {
                    double pct = 100.0 * (double)done / (double)N_query;
                    int bar_offset = 40 - (int)(pct * 0.4);
                    if (bar_offset < 0)
                    {
                        bar_offset = 0;
                    }
                    if (bar_offset > 40)
                    {
                        bar_offset = 40;
                    }
                    const char *bar = "========================================";
                    printf("\rSearching k-NN (GPU IVF): [%-40s] %5.1f%% (%ld / %ld frames)",
                           &bar[bar_offset], pct, done, N_query);
                    fflush(stdout);
                }
            } // if (config->progress_mode)

            batch_lens[slot] = 0;
        } // if (batch_lens[slot] > 0)
    } // for (int slot = 0; slot < 2; slot++)

    if (config->progress_mode)
    {
        printf("\rSearching k-NN (GPU IVF): [========================================] "
               "100.0%% (%ld / %ld frames)\n",
               N_query, N_query);
        fflush(stdout);
    }

    CUDA_CHECK(cudaMemcpy(&h_total_evals, d_total_evals, sizeof(unsigned long long),
                          cudaMemcpyDeviceToHost));

    clock_gettime(CLOCK_MONOTONIC, &end_time);
    wall_time_ms = (end_time.tv_sec - start_time.tv_sec) * 1000.0 +
                   (end_time.tv_nsec - start_time.tv_nsec) / 1000000.0;

    telemetry->total_queries = (uint64_t)N_query;
    telemetry->framedist_calls = (uint64_t)h_total_evals;
    telemetry->time_search_ms = wall_time_ms;
    printf("  [GPU IVF Timing] Index Prep & VRAM Upload: %.2f ms | Query Kernel Loop: %.2f ms\n",
           prep_time_ms, wall_time_ms - prep_time_ms);

    status = 0;

cleanup:
    for (int s = 0; s < 2; s++)
    {
        if (streams[s] != NULL)
        {
            (void)cudaStreamSynchronize(streams[s]);
        }
    }

    if (query_reader_opened)
    {
        knn_reader_close(&query_reader);
    }
    if (frame_scratch)
    {
        free(frame_scratch);
    }
    if (host_anchors)
    {
        free(host_anchors);
    }

    for (int s = 0; s < 2; s++)
    {
        if (host_query_batch[s] != NULL)
        {
            cudaFreeHost(host_query_batch[s]);
        }
        if (host_out_dists[s] != NULL)
        {
            cudaFreeHost(host_out_dists[s]);
        }
        if (host_out_indices[s] != NULL)
        {
            cudaFreeHost(host_out_indices[s]);
        }

        if (d_out_indices[s] != NULL)
        {
            cudaFree(d_out_indices[s]);
        }
        if (d_out_dists[s] != NULL)
        {
            cudaFree(d_out_dists[s]);
        }
        if (d_active_counts[s] != NULL)
        {
            cudaFree(d_active_counts[s]);
        }
        if (d_active_dists[s] != NULL)
        {
            cudaFree(d_active_dists[s]);
        }
        if (d_active_bounds[s] != NULL)
        {
            cudaFree(d_active_bounds[s]);
        }
        if (d_active_clusters[s] != NULL)
        {
            cudaFree(d_active_clusters[s]);
        }
        if (d_P_anchors[s] != NULL)
        {
            cudaFree(d_P_anchors[s]);
        }
        if (d_Q_norms[s] != NULL)
        {
            cudaFree(d_Q_norms[s]);
        }
        if (d_Q[s] != NULL)
        {
            cudaFree(d_Q[s]);
        }
        if (streams[s] != NULL)
        {
            cudaStreamDestroy(streams[s]);
        }
    }

    if (d_total_evals != NULL)
    {
        cudaFree(d_total_evals);
    }

    if (cublas_handle != NULL)
    {
        cublasSetStream(cublas_handle, NULL);
    }

    if (mut_model->gpu_ivf_index == NULL)
    {
        if (d_anchor_norms != NULL)
        {
            cudaFree(d_anchor_norms);
        }
        if (d_anchors != NULL)
        {
            cudaFree(d_anchors);
        }
        if (cublas_handle != NULL)
        {
            cublasDestroy(cublas_handle);
        }
        if (ivf_idx != NULL)
        {
            gpu_ivf_index_destroy(ivf_idx);
        }
    }

    if (status != 0 && allocated_results)
    {
        if (results->indices)
        {
            free(results->indices);
            results->indices = NULL;
        }
        if (results->distances)
        {
            free(results->distances);
            results->distances = NULL;
        }
    }

    return status;
}

/**
 * knn_cuda_ivf_search_single_frame() - Ultra-low-latency single query streaming search.
 * @model:       Active KnnModel.
 * @query_frame: Pointer to single query frame data (float or double).
 * @is_double:   1 if query frame is double precision, 0 if float.
 * @k:           Number of nearest neighbors to retrieve.
 * @out_indices: Output buffer [k] to receive nearest neighbor frame IDs.
 * @out_dists:   Output buffer [k] to receive nearest neighbor distances.
 *
 * Return: 0 on success, -1 on failure.
 */
int knn_cuda_ivf_search_single_frame(
    const KnnModel *model,
    const void     *query_frame,
    int             is_double,
    int             k,
    int            *out_indices,
    float          *out_dists)
{
    (void)model;
    (void)query_frame;
    (void)is_double;
    (void)k;
    (void)out_indices;
    (void)out_dists;

    /* Unsupported stub: return -1 so callers fall back instead of reading uninitialized output */
    return -1;
}

/**
 * knn_cuda_model_free() - Free cached GPU resources stored on KnnModel.
 * @model: Pointer to resident KnnModel.
 */
extern "C" void knn_cuda_model_free(
    KnnModel *model)
{
    if (model == NULL)
    {
        return;
    }

    int prev_dev = 0;
    int got_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);

    knn_cuda_free_cached_anchor_store(model);

    if (model->gpu_ivf_index != NULL || model->gpu_cublas_handle != NULL ||
        model->gpu_d_anchors != NULL || model->gpu_d_anchor_norms != NULL)
    {
        (void)cudaSetDevice(model->gpu_device_id);
        if (model->gpu_ivf_index != NULL)
        {
            gpu_ivf_index_destroy((GpuIvfIndex *)model->gpu_ivf_index);
            model->gpu_ivf_index = NULL;
        }
        if (model->gpu_cublas_handle != NULL)
        {
            cublasDestroy((cublasHandle_t)model->gpu_cublas_handle);
            model->gpu_cublas_handle = NULL;
        }
        if (model->gpu_d_anchors != NULL)
        {
            cudaFree(model->gpu_d_anchors);
            model->gpu_d_anchors = NULL;
        }
        if (model->gpu_d_anchor_norms != NULL)
        {
            cudaFree(model->gpu_d_anchor_norms);
            model->gpu_d_anchor_norms = NULL;
        }
    }

    if (model->gpu_bf_cublas_handle != NULL || model->gpu_d_C != NULL ||
        model->gpu_d_C_norms != NULL)
    {
        (void)cudaSetDevice(model->gpu_bf_device_id);
        if (model->gpu_bf_cublas_handle != NULL)
        {
            cublasDestroy((cublasHandle_t)model->gpu_bf_cublas_handle);
            model->gpu_bf_cublas_handle = NULL;
        }
        if (model->gpu_d_C != NULL)
        {
            cudaFree(model->gpu_d_C);
            model->gpu_d_C = NULL;
        }
        if (model->gpu_d_C_norms != NULL)
        {
            cudaFree(model->gpu_d_C_norms);
            model->gpu_d_C_norms = NULL;
        }
    }

    if (got_prev)
    {
        (void)cudaSetDevice(prev_dev);
    }
}

