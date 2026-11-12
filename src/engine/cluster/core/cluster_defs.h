#ifndef CLUSTER_DEFS_H
#define CLUSTER_DEFS_H

/**
 * @file cluster_defs.h
 * @brief Core data structures and configuration types
 *        for the GRIC clustering engine.
 */

#include "common.h"
#include "scalar_quant.h"
#include "eq16_quant.h"
#include "quant_memo.h"
#include "frame_info_arena.h"
#include <signal.h>
#include <stdint.h>
#include <stdio.h>

/** Sentinel value for unmeasured distance in 16-bit quantized DCC cache */
#define DCC_SQ16_UNMEASURED 0xFFFF

// Max Cluster Strategy Enum
typedef enum
{
    MAXCL_STOP = 0,
    MAXCL_DISCARD = 1,
    MAXCL_MERGE = 2
} MaxClustStrategy;

/** Core clustering parameters. */
typedef struct
{
    double           rlim;             /**< Distance threshold for assignment */
    int              auto_rlim_mode;   /**< 1 to auto-compute rlim from scandist */
    double           auto_rlim_factor; /**< Multiplier for auto-rlim */
    double           deltaprob;        /**< Min probability to remain candidate */
    int              maxnbclust;       /**< Maximum number of clusters */
    double           tm_mixing_coeff;  /**< Transition-matrix mixing weight */
    MaxClustStrategy maxcl_strategy;   /**< Strategy when maxnbclust reached */
    double           discard_fraction;   /**< Fraction of clusters to discard */
    int              pass2_nearest_mode; /**< 1 to run second pass closest-anchor reassignment */
    int              query_mode;         /**< 1 = query/classification mode (no new clusters) */
    int              use_double;         /**< 1 to run computations in double precision */
    int              swap_remove;        /**< 1 = O(1) swap-remove cluster eviction */
} ConfigAlgorithm;

/** Input configuration. */
typedef struct
{
    long  maxnbfr;           /**< Max frames to process */
    char *fits_filename;     /**< Path to input FITS or stream */
    int   scandist_mode;     /**< 1 = scandist-only */
    int   filelist_mode;     /**< 1 = input is file list */
    int   stream_input_mode; /**< 1 = shared-memory stream */
    int   cnt2sync_mode;     /**< 1 = cnt2 semaphore sync */
    int   tile_grid_x;       /**< Tile grid columns (0=tilemap) */
    int   tile_grid_y;       /**< Tile grid rows (0=tilemap) */
    char *tile_map_file;     /**< Path to integer FITS tile map */
    char *tile_config_file;  /**< Per-tile ASCII config file */
    int   retrieval_window;  /**< Tuple retrieval lookback */
} ConfigInput;

/** Optimization and acceleration parameters. */
typedef struct
{
    int    ncpu;                    /**< Number of OpenMP threads */
    int    gprob_mode;              /**< 1 to enable geometric probability */
    double fmatch_a;                /**< gprob exponential decay parameter a */
    double fmatch_b;                /**< gprob exponential decay parameter b */
    int    max_gprob_visitors;      /**< Max visitor entries per cluster */
    int    pred_mode;               /**< 0=off, 1=binary (-pred), 2=fuzzy (-predf) */
    int    pred_len;                /**< Pattern length for prediction matching */
    int    pred_h;                  /**< History horizon for pattern search */
    int    pred_n;                  /**< Max prediction candidates returned */
    int    te4_mode;                /**< 1 to enable 4-point triangle ineq. */
    int    te4_max_anchors;         /**< Max historical anchors in TE4 (default 3, 0=all) */
    int    te5_mode;                /**< 1 to enable 5-point triangle ineq. */
    int    entropy_mode;            /**< 1 to enable entropy-guided search */
    int    entropy_max_targets;     /**< Max targets evaluated per entropy step */
    double entropy_min_prob;        /**< Min prior prob to enter entropy eval */
    double entropy_gate_bits;       /**< Entropy gating threshold (bits) */
    double entropy_first_gate_bits; /**< Gate threshold at meas depth 0 (bits) */
    int    entropy_fast_mode;       /**< 1 to use popcount-only surrogate */
    int    entropy_leader_shortcut; /**< 1 to bypass entropy when leader prob >= cutoff */
    double entropy_leader_cutoff;   /**< Threshold for dominant leader bypass (e.g. 0.50) */
    int    sparse_dcc_mode;         /**< 1 to enable bounded sparse DCC, 0 for dense */
    int    sparse_dcc_extra_evals;  /**< Extra inter-cluster measurements per new cluster */
    int    soft_bayesian_mode;      /**< 1 to enable soft Bayesian updates */
    double soft_bayesian_sigma_coeff; /**< Coefficient multiplying rlim for sigma */
    int       disable_pass2;           /**< 1 to disable Pass 2 fusion (tuple prediction) */
    int       xtile_mode;              /**< 1 to enable live cross-tile prior injection */
    double    xtile_decay;             /**< Decay coefficient for CPT history (0.0 to 1.0] */
    int       use_sq8;                 /**< 1 to enable 8-bit scalar quantization pruning */
    SQ8Params sq8_params;              /**< Uniform scalar quantization parameters */
    int       sq8_calibrated;          /**< 1 if SQ8 parameters are pre-calibrated */
    int       use_sq16;                /**< 1 to enable 16-bit scalar quantization pruning */
    SQ16Params sq16_params;            /**< Uniform 16-bit scalar quantization parameters */
    int       sq16_calibrated;         /**< 1 if SQ16 parameters are pre-calibrated */
    int       use_eq16;                /**< 1 to enable 16-bit E8 lattice quantization */
    int       use_eq16_adc;            /**< 1 to enable Asymmetric Distance Computation */
    EQ16Params eq16_params;            /**< Uniform 16-bit E8 lattice parameters */
    int       eq16_calibrated;         /**< 1 if EQ16 parameters are pre-calibrated */
    int       use_memo;                /**< 1 to enable quantized hash memoization cache */
    double    sq16_ratio;              /**< Max ratio sqrt(D)*scale / rlim (default 0.05) */
    int       use_batch_dist;          /**< 1 to enable multi-vector SIMD batch distance */
    char     *prof_filename;           /**< Path to explicitly loaded .gricprof */
    int       no_prof;                 /**< 1 to disable automatic .gricprof loading */
    char      preset_name[32];         /**< Calibrated radius preset name ("fine", etc.) */
    int       use_gpu;                 /**< 1 to enable CUDA GPU acceleration */
    int       use_gpu_pass1;           /**< 1 to enable GPU brute-force online Pass 1 */
    int       gpu_micro_batch_size;    /**< Micro-batch size for GPU Pass 1 (default: 64) */
    int       gpu_device_id;           /**< GPU device index (default 0) */
    int       gpu_prune_mode;          /**< Pass 2: -1=auto, 0=force GEMM, 1=force prune */
} ConfigOptim;

/** Cross-tile injection callback signature. */
typedef void (*CrossTileHookFn)(
    void *state,
    void *ctx);

/** Output configuration. */
typedef struct
{
    char *user_outdir;       /**< User-specified output directory path */
    int   progress_mode;     /**< 1 to print progress bar to stdout */
    int   average_mode;      /**< 1 to write per-cluster average frames */
    int   distall_mode;      /**< 1 to write all distances to distall.txt */
    int   verbose_level;     /**< 0 = quiet, 1 = verbose, 2 = very verbose */
    int   fitsout_mode;      /**< 1 to write results as FITS files */
    int   pngout_mode;       /**< 1 to write results as PNG files */
    int   output_dcc;        /**< 1 to write inter-cluster distance matrix */
    int   dcc_sq16_output;   /**< 1 to write dcc.bin as uint16 SQ16 matrix */
    int   output_tm;         /**< 1 to write transition matrix */
    int   output_anchors;    /**< 1 to write cluster anchor frames */
    int   output_counts;     /**< 1 to write cluster member counts */
    int   output_membership; /**< 1 to write frame membership log */
    int   output_evals;      /**< 1 to write frame distance evaluations (frame_evals.txt) */
    int   output_discarded;  /**< 1 to write discarded-frame list */
    int   output_clustered;  /**< 1 to write clustered-frame cube */
    int   output_clusters;   /**< 1 to write per-cluster frame lists */
    int   no_txt;            /**< 1 to suppress ASCII text file output (write binary only) */
    char *shm_filename;      /**< Shared-memory status image name */
} ConfigOutput;

// Configuration structure
typedef struct
{
    ConfigAlgorithm algo;
    ConfigInput     input;
    ConfigOptim     optim;
    ConfigOutput    output;
} ClusterConfig;

// Visitor record with inline frame, distance, and assignment
typedef struct
{
    int    frame;
    int    assignment;
    double dist;
} VisitorRecord;

// VisitorList structure
typedef struct
{
    VisitorRecord *records;
    int            count;
    int            capacity;
} VisitorList;

// Telemetry structure
typedef struct
{
    long    framedist_calls;
    long    framedist_calls_sample;
    long    framedist_calls_intercluster;
    long    clusters_pruned;
    long    total_frames_processed;
    long    total_missed_frames;
    double *pruned_fraction_sum;
    long   *step_counts;
    int     max_steps_recorded;
    long   *dist_counts;
    long   *pruned_counts_by_dist;
    long   *cluster_query_counts;
    double  last_assignment_dist;
    uint64_t num_new_clusters;
    uint64_t last_frame_dists;
    uint64_t last_frame_dfc;
    uint64_t last_frame_dcc;
    double  time_io_ms;            /**< Cumulative I/O time (ms) */
    double  time_step_1;           /**< Step 1: initial cluster setup (ms) */
    double  time_step_2;           /**< Step 2: prediction candidate retrieval (ms) */
    double  time_step_3a;          /**< Step 3a: prior mixing and pruning (ms) */
    double  time_step_3a_priors;   /**< Step 3a sub: priors and mixing (ms) */
    double  time_step_3a_sq_filter;/**< Step 3a sub: SQ lower-bound filter (ms) */
    double  time_step_3a_sq_tier1; /**< Step 3a sub: SQ coarse Tier 1 filter (ms) */
    double  time_step_3a_sq_tier2; /**< Step 3a sub: SQ refinement Tier 2 filter (ms) */
    double  time_step_3a_subsequent;/**< Step 3a sub: subsequent iterations pruning (ms) */
    double  time_step_3b;          /**< Step 3b: target selection (ms) */
    double  time_step_3b_score;    /**< Step 3b sub: scoring phase (ms) */
    double  time_step_3b_filter;   /**< Step 3b sub: filtering phase (ms) */
    double  time_step_3b_eval;     /**< Step 3b sub: evaluation phase (ms) */
    double  time_step_3c;          /**< Step 3c: distance measurement (ms) */
    double  time_step_4;           /**< Step 4: new cluster creation (ms) */
    double  time_step_5;           /**< Step 5: telemetry and serialization (ms) */
    double   time_step_refine;     /**< Sparse DCC bound refinement (ms) */
    double   time_pass2;           /**< Pass 2 nearest anchor reassignment (ms) */
    uint64_t pass2_frames_reassigned; /**< Frames reassigned during Pass 2 */
    uint64_t pass2_dist_evals;     /**< Distance evaluations performed during Pass 2 */
    uint64_t pass2_dist_pruned;    /**< Distance calculations pruned during Pass 2 */
    double   entropy_sum_initial;      /**< Accumulated H at meas_idx==0 */
    double   entropy_max_initial;      /**< Maximum H at meas_idx==0 */
    double   entropy_last_initial;     /**< H at meas_idx==0 for last frame */
    uint64_t entropy_frames_gated;     /**< Calls where gate returned greedy */
    uint64_t entropy_frames_evaluated; /**< Calls where full eval ran */
    uint64_t pred_attempts;     /**< Frames where pred returned >= 1 candidate */
    uint64_t pred_hits;         /**< Frames where 1st pred candidate was assigned */
    uint64_t pred_same_as_last; /**< Frames where 1st pred == previous cluster */
    uint64_t dcc_entries_populated; /**< Populated exact inter-cluster distance pairs */
    uint64_t dcc_pairs_total;       /**< Total possible inter-cluster pairs K*(K-1)/2 */
    uint64_t sq8_evals;             /**< Cluster candidates evaluated with SQ8 lower bound */
    uint64_t sq8_pruned;            /**< Cluster checks pruned by SQ8 lower bound */
    uint64_t sq16_evals;            /**< Cluster candidates evaluated with SQ16 lower bound */
    uint64_t sq16_pruned;           /**< Cluster checks pruned by SQ16 lower bound */
    uint64_t eq16_evals;            /**< Cluster candidates evaluated with EQ16 lower bound */
    uint64_t eq16_pruned;           /**< Cluster checks pruned by EQ16 lower bound */
    uint64_t memo_lookups;          /**< Total queries to quantized memoization table */
    uint64_t memo_hits;             /**< Duplicate cell hits (multiple samples on same cell) */
    uint64_t memo_cache_entries;    /**< Number of unique quantized cells in cache */
    uint64_t memo_cache_capacity;   /**< Maximum capacity of the memoization cache */
} ClusterTelemetry;

// Candidate structure for sorting
typedef struct
{
    int      id;
    uint64_t pair_id;
    double   p;
} Candidate;

/** Cluster target with associated score for entropy-guided ranking. */
typedef struct
{
    int    id;    /**< Cluster index */
    double score; /**< Computed score (information gain or prune value) */
} TargetScore;

// Scratch/Calculation structure
typedef struct
{
    double *current_gprobs;     /**< Geometric probabilities computed during search */
    double    **dcc_min_rows;      /**< Lower-triangular rows: dcc_min_rows[r][c] for r > c */
    double    **dcc_max_rows;      /**< Upper bounds rows: dcc_max_rows[r][c] (NULL in dense) */
    char      **dcc_measured_rows; /**< Measured flags rows: [r][c] (NULL in dense) */
    uint16_t  **dcc_sq16_rows;     /**< 16-bit quantized DCC cache: dcc_sq16_rows[r][c] */
    double      dcc_sq16_scale;    /**< Scale factor: 16384.0 / rlim */
    size_t      dcc_capacity;      /**< Capacity of row pointer tables */
    int    *probsortedclindex;  /**< Cluster indices sorted by descending prior probability */
    int     probsorted_count;   /**< Number of valid entries in probsortedclindex */
    double *cluster_probs;     /**< Contiguous aligned array of cluster prior probabilities */
    double *pred_probs;        /**< Contiguous SoA array for prediction-mode probabilities */
    int    *clmembflag;         /**< Flag indicating if a cluster is an active candidate */
    int    *active_clusters;    /**< Dense array of currently active candidate indices */
    int     num_active_clusters; /**< Number of currently active cluster candidates */
    double *mixed_probs;        /**< Prior predictive probabilities (frequency * sequence) */
    uint64_t *consistency_mask; /**< Precomputed 3D geometric consistency bitmask */
    double *entropy_p_current;  /**< Pre-allocated buffer for entropy search probabilities */
    Candidate *entropy_candidates; /**< Pre-allocated buffer for sorting candidates */
    TargetScore *entropy_prob_scores;  /**< Pre-allocated buffer for target scores */
    TargetScore *entropy_prune_scores; /**< Pre-allocated buffer for prune scores */
    int         *entropy_active_indices; /**< Pre-allocated active indices array */
    double      *entropy_plog2p;       /**< Pre-allocated plog2p probabilities array */
    uint8_t     *entropy_visited;      /**< Pre-allocated visited boolean array */
    Candidate   *refine_queue;         /**< Pre-allocated queue of closest unmeasured pairs */
    int          refine_queue_size;    /**< Number of active items in the queue */
    int          refine_queue_idx;     /**< Current index in the queue */
    int          refine_queue_capacity;/**< Capacity of the queue */
    int          refine_queue_last_num_clusters; /**< Number of clusters at last queue rebuild */
    int         *tuple_pred_candidates;/**< Pre-populated candidates from joint prediction */
    int          tuple_pred_count;     /**< Number of candidates pre-populated */
    int         *pred_candidates;      /**< Pre-allocated prediction candidates */
    int         *local_candidates;     /**< Pre-allocated local prediction candidates */
    int         *sq16_cand_indices;    /**< Pre-allocated candidate indices for bulk SQ16 */
    const int16_t **sq16_anchor_ptrs;  /**< Pre-allocated anchor pointers for bulk SQ16 */
    double      *d_min_scratch;        /**< Pre-allocated scratch row for DCC bounds */
    double      *d_max_scratch;        /**< Pre-allocated scratch row for DCC bounds */
    QuantizedMemoTable memo_table;     /**< Quantized hash memoization cache */
} ClusterScratch;

/* Forward declaration — full definition in cluster_trace.h */
struct TraceBuffer;

// State structure
typedef struct
{
    Cluster          *clusters;
    VisitorList      *cluster_visitors;
    int              *assignments;
    double           *assignment_dists;
    FrameInfo        *frame_infos;
    long              frame_capacity;    /**< Allocated capacity of frame arrays */
    FrameInfoArena    frame_info_arena;  /**< Chunk arena for frame distance logging */
    int               num_clusters;
    FILE             *distall_out;
    FILE             *evals_out;
    long             *transition_matrix;
    ClusterTelemetry  telemetry;
    ClusterScratch    scratch;
    void               *shm_ptr;
    CrossTileHookFn     cross_tile_hook;    /**< Hook callback for cross-tile updates */
    void               *cross_tile_ctx;     /**< Callback context */
    struct TraceBuffer *trace;              /**< Explain trace buffer (NULL = disabled) */
    uint8_t            *current_frame_sq8;  /**< Scratch buffer for quantized current frame */
    int                 sq8_calibrated;     /**< 1 if global SQ8 params are calibrated */
    int16_t            *current_frame_sq16; /**< Scratch buffer for SQ16 current frame */
    int                 sq16_calibrated;    /**< 1 if global SQ16 params are calibrated */
    int16_t            *current_frame_eq16; /**< Scratch buffer for EQ16 current frame */
    float              *current_frame_eq16_adc; /**< Normalized float query for EQ16 ADC */
    int                 eq16_calibrated;    /**< 1 if global EQ16 params are calibrated */
    uint8_t            *anchor_matrix_sq8;  /**< Contiguous [maxnbclust x dim] SQ8 anchors */
    int16_t            *anchor_matrix_sq16;  /**< Contiguous [maxnbclust x dim] SQ16 anchors */
    int16_t            *anchor_matrix_eq16;  /**< Contiguous [maxnbclust x dim] EQ16 anchors */
    int32_t            *anchor_matrix_sq16_interleaved; /**< Block-8 interleaved SQ16 matrix */
    int32_t            *anchor_matrix_eq16_interleaved; /**< Block-8 interleaved EQ16 matrix */
    float              *anchor_matrix_adc_interleaved; /**< Block-16 interleaved float ADC matrix */
    float              *anchor_matrix_float; /**< Contiguous [maxnbclust x dim] float anchors */
    float              *anchor_norms_float;  /**< Contiguous [maxnbclust] squared L2 norms */
    long               *perm_dim;           /**< Spectral dimension ordering [dim] */
    double             *residual_tail;      /**< Precomputed residual tail array [dim] */
} ClusterState;

/** Minimum cluster count for OpenMP parallelization of pruning loops. */
#define OMP_MIN_CLUSTERS 256

#endif // CLUSTER_DEFS_H
