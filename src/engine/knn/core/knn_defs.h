#ifndef KNN_DEFS_H
#define KNN_DEFS_H

/**
 * @file knn_defs.h
 * @brief Core data structures and configuration types for the gric-knn engine.
 *
 * Defines primary structures used throughout the k-NN search pipeline, including KnnConfig,
 * KnnModel, KnnCluster, KnnMaxHeap, KnnResults, KnnTelemetry, and KnnVisitedBitset. Also
 * implements inline bitset manipulation and mutual distance matrix indexing helpers.
 */

#include "scalar_quant.h"
#include "eq16_quant.h"
#include "residual_quant.h"
#include "product_quant.h"
#include "rabit_quant.h"
#include "gric_profile.h"
#include <math.h>
#include <stdalign.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

/** Output format selection */
typedef enum
{
    KNN_FORMAT_AUTO = 0,
    KNN_FORMAT_FITS = 1,
    KNN_FORMAT_TXT  = 2
} KnnOutputFormat;

/** Compact metadata for a single frame member */
typedef struct
{
    uint32_t frame_id;
    float    r_anchor; /**< Precomputed Euclidean distance to its cluster anchor */
} MemberMeta;

/** Cluster index structure resident in RAM during Pass 2 */
typedef struct
{
    int         cluster_id;
    void       *anchor_data;        /**< Cluster anchor frame pixel vector */
    double      radius;             /**< Max Euclidean distance from anchor to any member */
    int         num_members;
    int         capacity;
    MemberMeta *members;            /**< Array of member metadata records */
    void       *ivf_vectors;        /**< Contiguous [num_members x D] vector buffer */
    int16_t    *eq16_vectors;       /**< Contiguous [num_members x D] EQ16 vector buffer */
    int8_t     *rq8_vectors;        /**< Contiguous [num_members x D] RQ8 vector buffer */
    int16_t    *sq16_transposed;    /**< [num_sq16_blocks * dim * 32] FastScan block coords */
    int         num_sq16_blocks;    /**< Number of 32-candidate FastScan blocks */
    int16_t    *eq16_transposed;    /**< [num_eq16_blocks * dim * 32] EQ16 FastScan coords */
    int         num_eq16_blocks;    /**< Number of 32-candidate FastScan blocks for EQ16 */
    int8_t     *rq8_transposed;     /**< [num_rq8_blocks * dim * 32] RQ8 FastScan coords */
    int         num_rq8_blocks;     /**< Number of 32-candidate FastScan blocks for RQ8 */
    RQ8Params   rq8_params;         /**< Cluster-adaptive RQ8 parameters */
    uint8_t    *pq_transposed;      /**< [num_pq_blocks * m * 32] PQ FastScan codes */
    int         num_pq_blocks;      /**< Number of 32-candidate FastScan blocks for PQ */
    uint8_t    *rabitq_transposed;  /**< Transposed RaBitQ FastScan codes */
    RaBitQMeta *rabitq_meta;        /**< [num_members] metadata records */
    int         num_rabitq_blocks;  /**< Number of 32-candidate FastScan blocks for RaBitQ */
} KnnCluster;

/** Single nearest neighbor record */
typedef struct
{
    int    frame_id;
    double dist;
} KnnNeighbor;

#define KNN_SIMD_HEAP_MAX 64

/** Bounded Max-Heap and SIMD Bitonic Top-k Candidate Tracker */
typedef struct
{
    int                 k;        /**< Target neighbor count */
    int                 count;    /**< Number of valid neighbors currently inserted */
    int                 capacity; /**< SIMD padded capacity (16, 32, 64) or 0 if fallback */
    float               tau;      /**< Max bounding distance in top-k (dist[k-1]) */
    alignas(32) float   simd_dist[KNN_SIMD_HEAP_MAX]; /**< Vector-aligned candidate distances */
    alignas(32) int32_t simd_id[KNN_SIMD_HEAP_MAX];   /**< Vector-aligned candidate frame IDs */
    KnnNeighbor        *data;     /**< Fallback buffer pointer when k > 64, else NULL */
    char                padding[8]; /**< Align total struct size to 32 bytes (544 bytes) */
} KnnMaxHeap;

/** Runtime configuration parameters for gric-knn */
typedef struct
{
    char           *input_data_path;
    char           *cluster_dir;
    char           *output_path;
    int             k;
    int             min_temporal_sep; /**< Minimum frame index separation |i - j| >= dtmin */
    int             past_only;        /**< 1 to search only in past frames j < i */
    int             future_only;      /**< 1 to search only in future frames j > i */
    double          epsilon;          /**< Slack factor for (1+eps)-ANN pruning */
    double          rlim_cutoff;       /**< Optional max distance cutoff */
    const void     *memory_data;       /**< Optional in-memory dataset buffer [N * elements] */
    char           *query_data_path;   /**< Optional path to external query dataset */
    long            query_num_frames;  /**< Frame count of external query dataset */
    int             nthreads;          /**< Number of OpenMP worker threads */
    KnnOutputFormat output_format;     /**< Output format choice */
    int             progress_mode;     /**< 1 to show live progress bar */
    int             verbose_level;     /**< 0 = quiet, 1 = normal, 2 = verbose */
    int             use_multi_pivot;   /**< 1 to enable Multi-Anchor Pivot Bounding (AESA) */
    int             use_reciprocal;    /**< 1 to enable Symmetric Distance Reciprocal Push */
    int             use_angular_bound; /**< 1 to enable Angular Cosine Directional Bounding */
    int             use_trajectory;    /**< 1 to enable Trajectory Momentum (smooth trajectories) */
    int             approx_mode;       /**< 1 to enable Fast Approximate Graph Search */
    int             ef_search;         /**< Search candidate pool size (default: 2*k in approx) */
    int             use_double;        /**< 1 to run computations in double precision */
    int             use_sq8;           /**< 1 to enable 8-bit scalar quantization filtering */
    char           *sq8_save_path;     /**< Optional path to save .sq8 sidecar file */
    char           *sq8_load_path;     /**< Optional path to load .sq8 sidecar file */
    int             sq8_approx;        /**< 1 to relax lower bounds with epsilon */
    int             use_sq16;          /**< 1 to enable 16-bit scalar quantization filtering */
    char           *sq16_save_path;    /**< Optional path to save .sq16 sidecar file */
    char           *sq16_load_path;    /**< Optional path to load .sq16 sidecar file */
    int             sq16_approx;       /**< 1 to relax lower bounds with epsilon */
    double          sq16_ratio;        /**< Max ratio sqrt(D)*scale / rlim (default 0.05) */
    int             use_sq16_sparse;   /**< 1 to enable on-demand SparseCache FastScan */
    int             use_sq16_sparse_lru; /**< 1 to enable 16-block LRU Transposed FastScan */
    int             use_eq16;          /**< 1 to enable 16-bit E8 lattice quantization */
    int             use_eq16_adc;      /**< 1 to enable Asymmetric Distance Computation */
    int             use_eq16_sparse;   /**< 1 to enable on-demand SparseCache FastScan */
    char           *eq16_save_path;    /**< Optional path to save .eq16 sidecar file */
    char           *eq16_load_path;    /**< Optional path to load .eq16 sidecar file */
    int             eq16_approx;       /**< 1 to relax lower bounds with epsilon */
    double          eq16_ratio;        /**< Max ratio scale / rlim (default 0.05) */
    int             use_rq8;           /**< 1 to enable 8-bit residual quantization filtering */
    int             use_rq8_adc;       /**< 1 to enable Asymmetric Distance Computation */
    int             use_rq8_sparse;    /**< 1 to enable on-demand SparseCache FastScan */
    char           *rq8_save_path;     /**< Optional path to save .rq8 sidecar file */
    char           *rq8_load_path;     /**< Optional path to load .rq8 sidecar file */
    int             rq8_approx;        /**< 1 to relax lower bounds with epsilon */
    int             use_e8_quant;      /**< 1 to enable E8 block lattice quantization in RQ8 */
    int             use_e8_graph;      /**< 1 to enable 240-NN E8 proximity graph routing */
    int             use_pq;            /**< 1 to enable Product Quantization FastScan filtering */
    int             pq_m;              /**< Number of subquantizers (0 = auto dim/4) */
    int             pq_bits;           /**< Codebook bit depth: 4 (FastScan) or 8 */
    char           *pq_save_path;      /**< Optional path to save .pq sidecar file */
    char           *pq_load_path;      /**< Optional path to load .pq sidecar file */
    int             pq_rerank;         /**< Number of top candidates to re-evaluate */
    int             use_rabitq;        /**< 1 to enable RaBitQ filtering */
    int             rabitq_bits;       /**< RaBitQ bit depth: 1 or 2 (default 2) */
    char           *rabitq_save_path;  /**< Optional path to save .rabitq sidecar file */
    char           *rabitq_load_path;  /**< Optional path to load .rabitq sidecar file */
    int             rabitq_approx;     /**< 1 to relax lower bounds with epsilon */
    int             use_memo;          /**< 1 to enable memoization/deduplication */
    int             use_batch_dist;    /**< 1 to enable multi-vector SIMD batch distance */
    const char     *prof_filename;     /**< Optional path to .gricprof file */
    int             no_prof;           /**< 1 to disable auto-loading .gricprof */
    int             no_cache_dataset;  /**< 1 to disable automatic dataset caching in RAM */
    int             no_mutual;         /**< 1 to disable knn_mutual_dists.bin output */
    int             no_txt;            /**< 1 to disable ASCII results output */
    int             refuse_unclustered; /**< 1 to refuse external queries not in any cluster */
    int             use_cluster_graph;  /**< 1 to enable Graph-Guided Cluster Routing */
    int             ef_cluster;         /**< Max clusters to evaluate in graph routing */
    int             use_two_hop;        /**< 1 to enable 2-Hop Candidate Injection */
    int             two_hop_seeds;      /**< Number of top seeds to expand in 2-hop */
    int             two_hop_max_cands;  /**< Maximum 2-hop candidates evaluated per query */
    int             use_gpu;            /**< 1 to enable GPU acceleration */
    int             gpu_device_id;      /**< GPU device index (default 0) */
    int             gpu_batch_size;     /**< Micro-batch size for GPU queries (0=auto) */
    int             gpu_nprobe;         /**< Max clusters to probe on GPU (0=adaptive) */
    int             use_gpu_bruteforce; /**< 1 to force dense GEMM brute-force on GPU */
    int             use_dcc_sq16;       /**< 1 to enable 16-bit quantized DCC matrix filtering */
} KnnConfig;

/** Telemetry statistics for performance diagnostics */
typedef struct
{
    uint64_t total_queries;
    uint64_t total_candidates_considered;
    uint64_t level1_clusters_pruned;
    uint64_t level2_anchors_pruned;
    uint64_t level3_annular_pruned;
    uint64_t temporal_pruned;
    uint64_t reciprocal_reused;
    uint64_t graph_seeds_evaluated;
    uint64_t graph_edges_pruned;
    uint64_t multi_pivot_pruned;
    uint64_t angular_pruned;
    uint64_t global_containment_hits;
    uint64_t framedist_calls;
    uint64_t trajectory_warmstarts;
    uint64_t out_of_cluster_rejected;
    uint64_t sq8_evaluations;
    uint64_t sq8_members_pruned;
    uint64_t sq8_graph_pruned;
    uint64_t sq16_evaluations;
    uint64_t sq16_members_pruned;
    uint64_t sq16_graph_pruned;
    uint64_t eq16_evaluations;
    uint64_t eq16_members_pruned;
    uint64_t eq16_graph_pruned;
    uint64_t rq8_evaluations;
    uint64_t rq8_members_pruned;
    uint64_t rq8_graph_pruned;
    uint64_t pq_evaluations;
    uint64_t pq_members_pruned;
    uint64_t rabitq_evaluations;
    uint64_t rabitq_members_pruned;
    uint64_t clusters_graph_evaluated;
    uint64_t two_hop_evaluations;
    uint64_t two_hop_pruned;
    uint64_t two_hop_injected;
    uint64_t memo_hits;
    uint64_t memo_unique_frames;
    double   time_load_ms;
    double   time_search_ms;
    double   time_write_ms;
} KnnTelemetry;

/** Pass 1 Cluster Model resident in RAM */
typedef struct
{
    long             frame_width;
    long             frame_height;
    long             frame_elements;
    int              num_clusters;
    long             total_dataset_frames;
    double           model_rlim;          /**< Clustering covering radius from gric-cluster */
    int              is_double;           /**< 1 if anchors & queries in double precision */
    KnnCluster      *clusters;
    void            *anchor_matrix;       /**< Contiguous [M x D] buffer for all cluster anchors */
    void            *anchor_mmap_addr;    /**< Base address if anchors.bin mmap'd */
    size_t           anchor_mmap_size;    /**< Size of anchors.bin mmap region */
    double          *dcc_matrix;          /**< Dense M x M inter-cluster distance matrix */
    uint16_t        *dcc_sq16;            /**< 16-bit quantized DCC matrix [M x M] */
    double           dcc_sq16_scale;      /**< Scale factor (16384.0 / rlim) */
    double           dcc_sq16_inv_scale;  /**< Inverse scale factor (1.0 / scale) */
    uint16_t        *cluster_radii_sq16;  /**< Pre-quantized cluster radii [M] */
    int             *frame_cluster_map;   /**< Cluster ID for each frame index [0..N-1] */
    float           *frame_r_anchor;      /**< Distance to anchor for each frame [0..N-1] */
    int              is_fits_input;       /**< 1 if input dataset is FITS, 0 if ASCII */
    int              has_knn_graph;       /**< 1 if precomputed k-NN graph is available */
    int              graph_k;             /**< Number of neighbors per node in graph */
    uint32_t        *graph_indices;       /**< [N x graph_k] neighbor node indices in A */
    float           *graph_distances;     /**< [N x graph_k] precomputed neighbor distances */
    float           *graph_mutual_dists;  /**< [N x (graph_k * (graph_k - 1) / 2)] mutual dists */
    void            *graph_idx_mmap_addr; /**< Base address if graph indices mmap'd */
    size_t           graph_idx_mmap_size; /**< Size of graph indices mmap region */
    void            *graph_dst_mmap_addr; /**< Base address if graph distances mmap'd */
    size_t           graph_dst_mmap_size; /**< Size of graph distances mmap region */
    void            *graph_mut_mmap_addr; /**< Base address if mutual dists mmap'd */
    size_t           graph_mut_mmap_size; /**< Size of mutual dists mmap region */
    const void     **anchor_ptrs;         /**< [M] array of anchor pointers */
    double          *cluster_radii;       /**< [M] array of cluster radii */
    void            *dataset_buffer;      /**< [N x D] resident dataset frames in float/double */
    void            *ivf_dataset_buffer;  /**< [N x D] resident inverted file vectors by cluster */
    void            *dataset_mmap_addr;   /**< Base address if mmap'd */
    size_t           dataset_mmap_size;   /**< Size of mmap region */
    uint8_t         *sq8_dataset_buffer;  /**< [N x D] resident 8-bit quantized dataset */
    uint8_t         *anchor_sq8_buffer;   /**< [M x D] resident quantized anchor vectors */
    SQ8Params        sq8_params;          /**< Calibration parameters for SQ8 */
    int16_t         *sq16_dataset_buffer;    /**< [N x D] resident 16-bit quantized dataset */
    int16_t         *anchor_sq16_buffer;     /**< [M x D] resident quantized anchor vectors */
    SQ16Params       sq16_params;            /**< Calibration parameters for SQ16 */
    int16_t         *sq16_transposed_buffer; /**< Contiguous memory for FastScan blocks */
    int16_t         *eq16_dataset_buffer;    /**< [N x D] resident 16-bit EQ16 quantized dataset */
    int16_t         *anchor_eq16_buffer;     /**< [M x D] resident quantized EQ16 anchor vectors */
    EQ16Params       eq16_params;            /**< Calibration parameters for EQ16 */
    int16_t         *eq16_transposed_buffer; /**< Contiguous memory for EQ16 FastScan blocks */
    int8_t          *rq8_dataset_buffer;     /**< [N x D] resident 8-bit quantized residuals */
    uint32_t        *frame_to_cluster_pos;   /**< [N] Map frame_id to cluster-contiguous offset */
    RQ8Params        rq8_params;             /**< Calibration parameters for RQ8 */
    int8_t          *rq8_transposed_buffer;  /**< Contiguous memory for RQ8 FastScan blocks */
    PQCodebook      *pq_codebook;            /**< Trained PQ codebook */
    uint8_t         *pq_dataset_buffer;      /**< [N x m] resident quantized codes */
    uint8_t         *pq_transposed_buffer;   /**< Contiguous memory for PQ FastScan blocks */
    RaBitQParams     rabitq_params;          /**< Parameters for RaBitQ */
    RaBitQMeta      *rabitq_meta_buffer;     /**< [N] metadata records */
    uint8_t         *rabitq_dataset_buffer;  /**< [N x code_bytes] packed bit codes */
    uint8_t         *rabitq_transposed_buffer; /**< Contiguous memory for RaBitQ FastScan blocks */
    int              cluster_graph_k;     /**< Number of neighbors per cluster anchor */
    int             *cluster_graph_adj;   /**< [M x cluster_graph_k] neighbor cluster IDs */
    int              use_e8_graph;        /**< 1 if cluster graph degree aligns to E8 (240 NNs) */
    double           avg_cluster_size;    /**< Mean number of members per cluster */
    GricProfile      profile;             /**< Optional dataset profile (.gricprof) */
    int              has_profile;         /**< 1 if dataset profile was loaded */
    int             *frame_to_unique_map; /**< [N] Map from dataset frame to unique SQ16 frame ID */
    long             num_unique_frames;   /**< Number of unique SQ16 frames in pool */
    int             *warm_ids;            /**< [M x 8] precomputed nearest non-empty cluster IDs */
    int             *warm_cnt;            /**< [M] count of precomputed warm clusters (<= 8) */
#ifdef USE_CUDA
    void            *gpu_ivf_index;       /**< Cached GpuIvfIndex pointer */
    void            *gpu_cublas_handle;   /**< Cached cublasHandle_t */
    float           *gpu_d_anchors;       /**< Cached device anchor vectors */
    float           *gpu_d_anchor_norms;  /**< Cached device anchor norms */
    int              gpu_device_id;       /**< Device ID where cached resources live */
    void            *gpu_bf_cublas_handle;/**< Cached cuBLAS handle for brute force */
    float           *gpu_d_C;             /**< Cached device candidate matrix */
    float           *gpu_d_C_norms;       /**< Cached device candidate norms */
    int              gpu_bf_device_id;    /**< Device ID for brute force cache */
#endif
} KnnModel;

/** Per-query result structure containing top-k neighbors */
typedef struct
{
    long    num_queries; /**< Total query count */
    int    *indices;     /**< Size N x k */
    double *distances;   /**< Size N x k */
} KnnResults;

/**
 * struct KnnVisitedTracker - Per-query frame deduplication tracker.
 * @tags:       Array of query epochs indexed by candidate frame ID [N_cand].
 * @epoch:      Monotonically increasing query epoch counter.
 * @query_sq8:  Quantized 8-bit representation of active query frame.
 * @query_sq16: Quantized 16-bit representation of active query frame.
 * @query_rq8:  Quantized int16 representation of active query residual.
 * @rep_tags:   Array of query epochs indexed by unique frame ID [N_cand].
 * @rep_dists:  Cached computed distances indexed by unique frame ID [N_cand].
 */
#define KNN_SPARSE_LRU_BLOCKS 16

/** Single cached transposed SQ16 block in L2 cache */
typedef struct
{
    int      cl_id;       /**< Cluster ID (-1 if empty) */
    int      block_id;    /**< Block index inside cluster */
    uint64_t access_seq;  /**< Sequence clock for LRU replacement */
    int16_t *data;        /**< [dim * 32] transposed FastScan block */
} KnnCachedBlock;

/** Thread-local 16-block LRU Transposed Cache */
typedef struct
{
    KnnCachedBlock blocks[KNN_SPARSE_LRU_BLOCKS];
    int16_t       *buffer_pool;  /**< Contiguous pool [16 * dim * 32] */
    uint64_t       access_clock; /**< Monotonic access counter */
} KnnSparseLruCache;

typedef struct
{
    uint32_t          *tags;
    uint32_t           epoch;
    const uint8_t     *query_sq8;  /**< Quantized 8-bit representation of active query frame */
    const int16_t     *query_sq16; /**< Quantized 16-bit representation of active query frame */
    const int16_t     *query_eq16; /**< Quantized EQ16 representation of active query frame */
    const float       *query_eq16_adc; /**< Normalized float vector for EQ16 ADC */
    int16_t           *query_rq8;  /**< Quantized int16 representation of query residual */
    float             *query_rq8_adc; /**< Normalized float vector for RQ8 ADC */
    int                query_rq8_clipped; /**< 1 when query residual quantization saturated */
    uint8_t           *query_pq_lut; /**< Precomputed query distance LUT for PQ FastScan */
    PQLookupTable      query_pq_table; /**< Active query LUT state */
    float             *query_rabitq_rot;  /**< [dim_pad] Rotated query float vector */
    float              query_rabitq_norm; /**< Query Euclidean norm ||q|| */
    RaBitQLookupTable  query_rabitq_lut;  /**< Precomputed query LUT for RaBitQ FastScan */
    int16_t           *sq16_scratch_block;/**< Thread-local on-demand scratchpad [dim * 32] */
    KnnSparseLruCache *sq16_lru_cache;    /**< Thread-local 16-block LRU Transposed Cache */
    KnnMaxHeap        *local_heap;        /**< Thread-private query heap avoiding lock races */
    uint32_t          *rep_tags;   /**< Per-unique representative query epoch tracker */
    float             *rep_dists;  /**< Per-unique representative cached distance to query */
} KnnVisitedTracker;

/**
 * knn_visited_check_and_mark() - Check if frame was visited in current query and mark it.
 * @tracker:  Pointer to KnnVisitedTracker.
 * @frame_id: Frame index to check and mark.
 *
 * Return: 1 if already visited in this query, 0 if not visited yet (and now marked).
 */
static inline int knn_visited_check_and_mark(
    KnnVisitedTracker *tracker,
    long               frame_id)
{
    if (tracker == NULL || tracker->tags == NULL)
    {
        return 0;
    }

    if (tracker->tags[frame_id] == tracker->epoch)
    {
        return 1;
    }

    tracker->tags[frame_id] = tracker->epoch;
    return 0;
}

/**
 * knn_visited_is_visited() - Check if frame was already visited without marking.
 * @tracker:  Pointer to KnnVisitedTracker.
 * @frame_id: Frame index to check.
 *
 * Return: 1 if already visited in this query, 0 if not visited yet.
 */
static inline int knn_visited_is_visited(
    const KnnVisitedTracker *tracker,
    long                     frame_id)
{
    if (tracker == NULL || tracker->tags == NULL)
    {
        return 0;
    }

    return (tracker->tags[frame_id] == tracker->epoch);
}

/**
 * knn_visited_mark() - Explicitly mark a frame as visited.
 * @tracker:  Pointer to KnnVisitedTracker.
 * @frame_id: Frame index to mark.
 */
static inline void knn_visited_mark(
    KnnVisitedTracker *tracker,
    long               frame_id)
{
    if (tracker != NULL && tracker->tags != NULL)
    {
        tracker->tags[frame_id] = tracker->epoch;
    }
}

/**
 * struct KnnTrajectoryTracker - Thread-local sequential query trajectory state.
 * @prev_query_id:   Index of the preceding query frame evaluated by this thread.
 * @prev_cluster_id: Most recent matching cluster ID.
 * @prev_best_seed:  Most recent closest reference frame ID (1-NN match).
 * @prev_best_dist:  Distance to @prev_best_seed.
 * @num_cached:      Number of cached neighbor candidates from preceding query.
 * @cached_ids:      Candidate frame IDs from preceding query top-k.
 * @cached_dists:    Candidate distances from preceding query top-k.
 */
typedef struct
{
    long   prev_query_id;
    int    prev_cluster_id;
    long   prev_best_seed;
    double prev_best_dist;
    int    num_cached;
    int    cached_ids[64];
    double cached_dists[64];
} KnnTrajectoryTracker;

/**
 * knn_get_mutual_dist() - Retrieve precomputed mutual distance between neighbors i and j.
 * @model: Active KnnModel.
 * @u:     Central node frame index in A.
 * @i:     First neighbor local index in [0..graph_k-1].
 * @j:     Second neighbor local index in [0..graph_k-1].
 *
 * Return: Mutual Euclidean distance d_A(i, j) or 0.0f/error.
 */
static inline float knn_get_mutual_dist(
    const KnnModel *model,
    long            u,
    int             i,
    int             j)
{
    if (model == NULL || model->graph_mutual_dists == NULL || i == j)
    {
        return 0.0f;
    }

    int k = model->graph_k;
    if (i >= k || j >= k || u < 0 || u >= model->total_dataset_frames)
    {
        return -1.0f;
    }

    if (i > j)
    {
        int tmp = i;
        i = j;
        j = tmp;
    }

    long m_per_node = ((long)k * (long)(k - 1)) / 2;
    long pair_idx = (long)i * (long)k - ((long)i * (long)(i + 1)) / 2 + (long)(j - i - 1);
    long offset = u * m_per_node + pair_idx;

    return model->graph_mutual_dists[offset];
}

#endif // KNN_DEFS_H
