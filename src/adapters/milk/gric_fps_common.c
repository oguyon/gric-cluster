/**
 * @file gric_fps_common.c
 * @brief Common adapter implementation for GRIC Milk streaming integration.
 */

#define _POSIX_C_SOURCE 200809L
#include "fps.h"
#include "gric_fps_common.h"
#include "gric_fps_params.h"
#include "cluster_shm.h"
#include "shared/sys/gric_rss.h"
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

char     fps_in_name[FUNCTION_PARAMETER_STRMAXLEN]          = "";
char     fps_out_assign_name[FUNCTION_PARAMETER_STRMAXLEN]  = "";
char     fps_out_anchors_name[FUNCTION_PARAMETER_STRMAXLEN] = "";
char     fps_out_counts_name[FUNCTION_PARAMETER_STRMAXLEN]  = "";
uint64_t fps_stream_anchors   = 0;
uint64_t fps_stream_counts    = 0;
uint64_t fps_allow_frame_drop = 0;
uint64_t fps_cnt2sync         = 0;
uint64_t fps_query_mode       = 0;
char     fps_load_anchors[FUNCTION_PARAMETER_STRMAXLEN] = "";
double   fps_rlim             = 0.5;
double   fps_deltaprob        = 0.01;
uint32_t fps_maxnbclust       = 256;
int64_t  fps_maxcl_strategy   = 0;
uint64_t fps_max_frames       = 0;
uint32_t fps_ncpu             = 0;
uint64_t fps_use_double       = 0;
uint64_t fps_use_sq16         = 0;
uint64_t fps_entropy_mode     = 0;
uint64_t fps_reset_state      = 0;

uint64_t fps_status_frames_processed                        = 0;
uint32_t fps_status_num_clusters                            = 0;
uint64_t fps_status_new_clusters                            = 0;
uint64_t fps_status_distance_evals                          = 0;
double   fps_status_pruning_ratio                           = 0.0;
double   fps_status_latency_us                              = 0.0;
double   fps_status_fps                                     = 0.0;
int64_t  fps_status_stream_lag                              = 0;
double   fps_status_memory_rss_mb                           = 0.0;
char     fps_shm_status_file[FUNCTION_PARAMETER_STRMAXLEN]  = "";
char     fps_save_dir[FUNCTION_PARAMETER_STRMAXLEN]         = "";

static GricClusterShmStatus *status_shm_ptr             = NULL;
static char                  active_shm_path[PATH_MAX]  = "";
static struct timespec       session_start_time;
static struct timespec       prev_fps_calc_time;
static uint64_t              prev_fps_calc_frames       = 0;

static gric_cluster_t *cluster_ctx        = NULL;
static double         *coord_conv_buf     = NULL;
static double         *anchor_sync_buf    = NULL;
static int            *member_sync_buf    = NULL;
static size_t          current_ndim       = 0;
static uint32_t        shm_max_clusters   = 0;
static uint32_t        prev_cluster_count = 0;
static uint64_t        prev_new_clusters  = 0;

/**
 * gric_fps_zero_cluster_shm() - Zero out_anchors and out_counts SHM streams on reset.
 * @out_anchors: Centroids output stream handle.
 * @out_counts:  Member counts output stream handle.
 */
static void gric_fps_zero_cluster_shm(
    IMAGE *out_anchors,
    IMAGE *out_counts)
{
    if (out_anchors && out_anchors->used == 1 && out_anchors->array.raw != NULL)
    {
        size_t cap = (size_t)out_anchors->md[0].size[2];
        __atomic_store_n(&out_anchors->md[0].write, 1, __ATOMIC_RELEASE);
        memset(out_anchors->array.raw, 0, cap * current_ndim * sizeof(float));
        __atomic_store_n(&out_anchors->md[0].write, 0, __ATOMIC_RELEASE);
        ImageStreamIO_UpdateIm(out_anchors);
    }

    if (out_counts && out_counts->used == 1 && out_counts->array.raw != NULL)
    {
        size_t cap = (size_t)out_counts->md[0].size[0];
        __atomic_store_n(&out_counts->md[0].write, 1, __ATOMIC_RELEASE);
        memset(out_counts->array.raw, 0, cap * sizeof(uint32_t));
        __atomic_store_n(&out_counts->md[0].write, 0, __ATOMIC_RELEASE);
        ImageStreamIO_UpdateIm(out_counts);
    }
}

/**
 * gric_fps_sync_clusters_to_shm() - Export engine anchors and counts into SHM streams.
 * @out_anchors: Centroids output stream handle.
 * @out_counts:  Member counts output stream handle.
 */
static void gric_fps_sync_clusters_to_shm(
    IMAGE *out_anchors,
    IMAGE *out_counts)
{
    if (!cluster_ctx || !anchor_sync_buf || !member_sync_buf || shm_max_clusters == 0)
    {
        return;
    }

    int64_t n_exp = gric_cluster_get_anchors(
        cluster_ctx, anchor_sync_buf, member_sync_buf, (size_t)shm_max_clusters);
    if (n_exp < 0)
    {
        return;
    }
    size_t count = ((size_t)n_exp <= (size_t)shm_max_clusters)
                       ? (size_t)n_exp
                       : (size_t)shm_max_clusters;

    if (out_anchors && out_anchors->used == 1 && out_anchors->array.raw != NULL)
    {
        size_t cap = (size_t)out_anchors->md[0].size[2];
        size_t lim = (count <= cap) ? count : cap;
        float *dst = (float *)out_anchors->array.raw;
        __atomic_store_n(&out_anchors->md[0].write, 1, __ATOMIC_RELEASE);
        for (size_t ii = 0; ii < lim * current_ndim; ii++)
        {
            dst[ii] = (float)anchor_sync_buf[ii];
        }
        if (lim < cap)
        {
            memset(dst + (lim * current_ndim), 0, (cap - lim) * current_ndim * sizeof(float));
        }
        __atomic_store_n(&out_anchors->md[0].write, 0, __ATOMIC_RELEASE);
        ImageStreamIO_UpdateIm(out_anchors);
    }

    if (out_counts && out_counts->used == 1 && out_counts->array.raw != NULL)
    {
        size_t cap = (size_t)out_counts->md[0].size[0];
        size_t lim = (count <= cap) ? count : cap;
        uint32_t *cdst = (uint32_t *)out_counts->array.raw;
        __atomic_store_n(&out_counts->md[0].write, 1, __ATOMIC_RELEASE);
        for (size_t cc = 0; cc < lim; cc++)
        {
            cdst[cc] = (member_sync_buf[cc] > 0) ? (uint32_t)member_sync_buf[cc] : 0U;
        }
        if (lim < cap)
        {
            memset(cdst + lim, 0, (cap - lim) * sizeof(uint32_t));
        }
        __atomic_store_n(&out_counts->md[0].write, 0, __ATOMIC_RELEASE);
        ImageStreamIO_UpdateIm(out_counts);
    }
}

/**
 * gric_fps_custom_conf_check() - Validate runtime configuration parameters.
 *
 * Checks input stream existence, valid radius limits, thread limits, and cluster limits.
 * Allows fps_maxnbclust == 0 for auto-growing capacity in libgric.
 *
 * Return: 0 on valid configuration, non-zero if invalid.
 */
errno_t gric_fps_custom_conf_check(void)
{
    if (fps_in_name[0] == '\0')
    {
        return 1;
    }

    if (fps_rlim <= 0.0)
    {
        fps_rlim = 0.5;
    }

    if (fps_deltaprob <= 0.0 || fps_deltaprob > 1.0)
    {
        fps_deltaprob = 0.01;
    }

    if (fps_maxnbclust == 1)
    {
        fps_maxnbclust = 2;
    }

    if (fps_ncpu == 0)
    {
        fps_ncpu = 1;
    }

    IMAGE test_img;
    if (ImageStreamIO_read_sharedmem_image_toIMAGE(fps_in_name, &test_img) == 0)
    {
        ImageStreamIO_closeIm(&test_img);
    }

    return 0;
}

/**
 * gric_fps_init_engine() - Allocate and initialize the libgric session.
 * @ndim: Total elements per frame.
 *
 * Return: 0 on success, or non-zero on failure.
 */
errno_t gric_fps_init_engine(
    uint32_t ndim)
{
    gric_fps_cleanup_engine();

    if (ndim == 0)
    {
        return 1;
    }

    current_ndim = (size_t)ndim;
    coord_conv_buf = (double *)calloc(current_ndim, sizeof(double));
    if (!coord_conv_buf)
    {
        return 1;
    }

    gric_cluster_config_t cfg;
    gric_cluster_config_default(&cfg);

    cfg.rlim = fps_rlim;
    cfg.maxnbclust = (int)fps_maxnbclust;
    cfg.tm_mixing_coeff = fps_deltaprob;
    cfg.ncpu = (int)fps_ncpu;
    cfg.use_double = (int)fps_use_double;
    cfg.use_sq16 = (int)fps_use_sq16;
    cfg.entropy_mode = (int)fps_entropy_mode;
    cfg.maxcl_strategy = (int)fps_maxcl_strategy;
    cfg.query_mode = (int)fps_query_mode;

    cluster_ctx = gric_cluster_create(&cfg, current_ndim);
    if (!cluster_ctx)
    {
        free(coord_conv_buf);
        coord_conv_buf = NULL;
        return 1;
    }

    prev_cluster_count = 0;
    prev_new_clusters = 0;
    if (fps_load_anchors[0] != '\0')
    {
        int64_t loaded = gric_cluster_load_anchors(cluster_ctx, fps_load_anchors);
        if (loaded > 0)
        {
            prev_cluster_count = (uint32_t)loaded;
            fps_status_num_clusters = (uint32_t)loaded;
        }
    }
    return 0;
}

/**
 * gric_fps_cleanup_engine() - Free the libgric clustering session and buffers.
 */
void gric_fps_cleanup_engine(void)
{
    if (cluster_ctx)
    {
        gric_cluster_destroy(cluster_ctx);
        cluster_ctx = NULL;
    }
    free(coord_conv_buf);
    coord_conv_buf = NULL;
    free(anchor_sync_buf);
    anchor_sync_buf = NULL;
    free(member_sync_buf);
    member_sync_buf = NULL;
    current_ndim = 0;
    shm_max_clusters = 0;
    prev_cluster_count = 0;
    prev_new_clusters = 0;
}

/**
 * gric_fps_save_results() - Export clustering results to disk in GRIC binary format.
 * @out_dir: Destination output directory path.
 *
 * Return: 0 on success, non-zero on error.
 */
errno_t gric_fps_save_results(
    const char *out_dir)
{
    if (cluster_ctx == NULL || out_dir == NULL || out_dir[0] == '\0')
    {
        return 1;
    }
    return (gric_cluster_save_results(cluster_ctx, out_dir) == GRIC_SUCCESS) ? 0 : 1;
}

/**
 * gric_fps_init_output_streams() - Create all output ImageStreamIO streams.
 * @xsize:        Frame width.
 * @ysize:        Frame height.
 * @max_clusters: Cluster capacity (0 selects auto default >= 64).
 * @out_assign:   Assignment output stream.
 * @out_anchors:  Centroid vectors output stream.
 * @out_counts:   Cluster count output stream.
 *
 * Return: 0 on success, non-zero on failure.
 */
errno_t gric_fps_init_output_streams(
    uint32_t xsize,
    uint32_t ysize,
    uint32_t max_clusters,
    IMAGE   *out_assign,
    IMAGE   *out_anchors,
    IMAGE   *out_counts)
{
    uint32_t eff_y = (ysize > 0) ? ysize : 1U;
    uint32_t eff_max = (max_clusters > 0) ? max_clusters : 64U;
    int64_t preloaded = cluster_ctx ? gric_cluster_get_num_clusters(cluster_ctx) : 0;
    if (preloaded > (int64_t)eff_max)
    {
        eff_max = (uint32_t)preloaded;
    }

    const char *assign_name = (fps_out_assign_name[0] != '\0')
                                  ? fps_out_assign_name : "gric_assign";
    uint32_t assign_dims[2] = { GRIC_ASSIGN_PACKET_ELEMS, 1 };
    if (ImageStreamIO_createIm_gpu(out_assign, assign_name, 2, assign_dims,
                                   _DATATYPE_FLOAT, -1, 1, 10, 0, 0, 0) != 0)
    {
        return 1;
    }

    if (fps_stream_anchors != 0 && out_anchors)
    {
        const char *anchors_name = (fps_out_anchors_name[0] != '\0')
                                       ? fps_out_anchors_name : "gric_anchors";
        uint32_t anchor_dims[3] = { xsize, eff_y, eff_max };
        if (ImageStreamIO_createIm_gpu(out_anchors, anchors_name, 3, anchor_dims,
                                       _DATATYPE_FLOAT, -1, 1, 10, 0, 0, 0) != 0)
        {
            return 1;
        }
    }

    if (fps_stream_counts != 0 && out_counts)
    {
        const char *counts_name = (fps_out_counts_name[0] != '\0')
                                      ? fps_out_counts_name : "gric_counts";
        uint32_t count_dims[1] = { eff_max };
        if (ImageStreamIO_createIm_gpu(out_counts, counts_name, 1, count_dims,
                                       _DATATYPE_UINT32, -1, 1, 10, 0, 0, 0) != 0)
        {
            return 1;
        }
    }

    free(anchor_sync_buf);
    free(member_sync_buf);
    anchor_sync_buf = NULL;
    member_sync_buf = NULL;
    shm_max_clusters = eff_max;
    if ((fps_stream_anchors != 0 || fps_stream_counts != 0) && current_ndim > 0)
    {
        anchor_sync_buf = (double *)calloc((size_t)eff_max * current_ndim, sizeof(double));
        member_sync_buf = (int *)calloc((size_t)eff_max, sizeof(int));
        if (!anchor_sync_buf || !member_sync_buf)
        {
            return 1;
        }
    }

    if (preloaded > 0)
    {
        gric_fps_sync_clusters_to_shm(out_anchors, out_counts);
    }

    return 0;
}

/**
 * gric_fps_close_output_streams() - Safely disconnect output ImageStreamIO streams.
 * @out_assign:  Assignment stream handle.
 * @out_anchors: Centroids stream handle.
 * @out_counts:  Counts stream handle.
 */
void gric_fps_close_output_streams(
    IMAGE *out_assign,
    IMAGE *out_anchors,
    IMAGE *out_counts)
{
    if (out_assign && out_assign->used == 1)
    {
        ImageStreamIO_closeIm(out_assign);
    }
    if (out_anchors && out_anchors->used == 1)
    {
        ImageStreamIO_closeIm(out_anchors);
    }
    if (out_counts && out_counts->used == 1)
    {
        ImageStreamIO_closeIm(out_counts);
    }
}

/**
 * gric_fps_feed_slice() - Feed raw slice zero-copy when precision matches or convert.
 * @raw_pixels:          Source pixel pointer.
 * @datatype:            ImageStreamIO datatype code.
 * @ndim:                Elements per frame.
 * @out_fed_f32:         Set to 1 if raw_pixels was passed as float32, else 0.
 * @out_active_d64:      Set to double buffer used when out_fed_f32 == 0.
 * @assigned_cluster_id: Output assigned cluster ID.
 *
 * Return: 0 on success, non-zero on unsupported type or engine error.
 */
static errno_t gric_fps_feed_slice(
    const void    *raw_pixels,
    int            datatype,
    uint32_t       ndim,
    int           *out_fed_f32,
    const double **out_active_d64,
    int64_t       *assigned_cluster_id)
{
    *out_fed_f32 = 0;
    *out_active_d64 = coord_conv_buf;

    if (datatype == _DATATYPE_FLOAT && !fps_use_double)
    {
        *out_fed_f32 = 1;
        gric_status_t st = gric_cluster_feed_frame_f32(
            cluster_ctx, (const float *)raw_pixels, assigned_cluster_id);
        return (st == GRIC_SUCCESS) ? 0 : 1;
    }

    if (datatype == _DATATYPE_DOUBLE)
    {
        *out_active_d64 = (const double *)raw_pixels;
    }
    else if (datatype == _DATATYPE_FLOAT)
    {
        const float *f_in = (const float *)raw_pixels;
        for (uint32_t ii = 0; ii < ndim; ii++)
        {
            coord_conv_buf[ii] = (double)f_in[ii];
        }
    }
    else if (datatype == _DATATYPE_UINT16)
    {
        const uint16_t *u16_in = (const uint16_t *)raw_pixels;
        for (uint32_t ii = 0; ii < ndim; ii++)
        {
            coord_conv_buf[ii] = (double)u16_in[ii];
        }
    }
    else if (datatype == _DATATYPE_UINT8)
    {
        const uint8_t *u8_in = (const uint8_t *)raw_pixels;
        for (uint32_t ii = 0; ii < ndim; ii++)
        {
            coord_conv_buf[ii] = (double)u8_in[ii];
        }
    }
    else
    {
        return 1;
    }

    gric_status_t st = gric_cluster_feed_frame(
        cluster_ctx, *out_active_d64, assigned_cluster_id);
    return (st == GRIC_SUCCESS) ? 0 : 1;
}

/**
 * gric_fps_publish_cluster_updates() - Update out_anchors and out_counts after assignment.
 * @cid:             Assigned cluster index.
 * @ndim:            Elements per frame.
 * @appended_new:    Non-zero when cluster count grew by appending a new slot.
 * @evicted_replace: Non-zero when MAXCL_DISCARD evicted/replaced an existing slot.
 * @fed_f32:         Non-zero when raw_pixels is float32.
 * @raw_pixels:      Raw input slice pointer.
 * @active_d64:      Double coordinate pointer when fed_f32 == 0.
 * @out_anchors:     Centroids stream handle.
 * @out_counts:      Member counts stream handle.
 */
static void gric_fps_publish_cluster_updates(
    int64_t       cid,
    uint32_t      ndim,
    int           appended_new,
    int           evicted_replace,
    int           fed_f32,
    const void   *raw_pixels,
    const double *active_d64,
    IMAGE        *out_anchors,
    IMAGE        *out_counts)
{
    if (evicted_replace)
    {
        gric_fps_sync_clusters_to_shm(out_anchors, out_counts);
        return;
    }

    if (appended_new && out_anchors && out_anchors->used == 1 &&
        cid >= 0 && (uint32_t)cid < out_anchors->md[0].size[2])
    {
        __atomic_store_n(&out_anchors->md[0].write, 1, __ATOMIC_RELEASE);
        float *anchor_slice = (float *)out_anchors->array.raw + ((size_t)cid * ndim);
        if (fed_f32)
        {
            memcpy(anchor_slice, raw_pixels, (size_t)ndim * sizeof(float));
        }
        else
        {
            for (uint32_t ii = 0; ii < ndim; ii++)
            {
                anchor_slice[ii] = (float)active_d64[ii];
            }
        }
        __atomic_store_n(&out_anchors->md[0].write, 0, __ATOMIC_RELEASE);
        ImageStreamIO_UpdateIm(out_anchors);
    }

    if (!fps_query_mode && out_counts && out_counts->used == 1 &&
        cid >= 0 && (uint32_t)cid < out_counts->md[0].size[0])
    {
        __atomic_store_n(&out_counts->md[0].write, 1, __ATOMIC_RELEASE);
        uint32_t *counts_data = (uint32_t *)out_counts->array.raw;
        counts_data[cid] = appended_new ? 1U : (counts_data[cid] + 1U);
        __atomic_store_n(&out_counts->md[0].write, 0, __ATOMIC_RELEASE);
        ImageStreamIO_UpdateIm(out_counts);
    }
}

/**
 * gric_fps_process_frame() - Cluster one incoming frame and broadcast output.
 * @raw_pixels:  Source pixel buffer pointer.
 * @datatype:    Input stream pixel data type code.
 * @ndim:        Dimension count.
 * @frame_index: Frame count (cnt0).
 * @frame_time:  Arrival timestamp.
 * @latency_us:  Algorithm execution latency in microseconds.
 * @out_assign:  Assignment stream handle.
 * @out_anchors: Centroids stream handle.
 * @out_counts:  Counts stream handle.
 *
 * Return: 0 on success, non-zero on failure.
 */
errno_t gric_fps_process_frame(
    const void      *raw_pixels,
    int              datatype,
    uint32_t         ndim,
    uint64_t         frame_index,
    struct timespec  frame_time,
    double           latency_us,
    IMAGE           *out_assign,
    IMAGE           *out_anchors,
    IMAGE           *out_counts)
{
    (void)frame_time;
    if (!cluster_ctx || !coord_conv_buf || !raw_pixels || ndim != current_ndim)
    {
        return 1;
    }

    if (fps_reset_state != 0)
    {
        fps_reset_state = 0;
        gric_cluster_reset(cluster_ctx);
        prev_cluster_count = 0;
        prev_new_clusters = 0;
        gric_fps_zero_cluster_shm(out_anchors, out_counts);
    }

    gric_cluster_set_query_mode(cluster_ctx, (int)fps_query_mode);
    int fed_f32 = 0;
    const double *active_d64 = NULL;
    int64_t assigned_cluster_id = -1;
    if (gric_fps_feed_slice(raw_pixels, datatype, ndim, &fed_f32,
                            &active_d64, &assigned_cluster_id) != 0)
    {
        return 1;
    }

    gric_cluster_stats_t stats;
    memset(&stats, 0, sizeof(stats));
    gric_cluster_get_stats(cluster_ctx, &stats);

    double last_dist = gric_cluster_get_last_dist(cluster_ctx);
    int64_t total_clusters = gric_cluster_get_num_clusters(cluster_ctx);
    int appended_new = (total_clusters > (int64_t)prev_cluster_count);
    int evicted_replace = (!appended_new && !fps_query_mode && total_clusters > 0 &&
                           stats.num_new_clusters > prev_new_clusters);
    int is_new = appended_new || evicted_replace;

    if (out_assign && out_assign->used == 1)
    {
        __atomic_store_n(&out_assign->md[0].write, 1, __ATOMIC_RELEASE);
        struct gric_assign_sample sample = {
            .frame_index    = (float)frame_index,
            .cluster_id     = (float)assigned_cluster_id,
            .distance       = (float)last_dist,
            .is_new_anchor  = is_new ? 1.0f : 0.0f,
            .total_clusters = (float)total_clusters,
            .latency_us     = (float)latency_us,
            .within_rlim    = (last_dist <= fps_rlim) ? 1.0f : 0.0f,
            .query_mode     = (float)fps_query_mode,
        };
        gric_assign_pack((float *)out_assign->array.raw, &sample);
        __atomic_store_n(&out_assign->md[0].write, 0, __ATOMIC_RELEASE);
    }

    gric_fps_publish_cluster_updates(assigned_cluster_id, ndim, appended_new,
                                     evicted_replace, fed_f32, raw_pixels,
                                     active_d64, out_anchors, out_counts);

    prev_cluster_count = (uint32_t)total_clusters;
    prev_new_clusters = stats.num_new_clusters;
    return 0;
}

/**
 * gric_fps_get_cluster_count() - Query discovered cluster count.
 *
 * Return: Cluster count, or 0 if uninitialized.
 */
int64_t gric_fps_get_cluster_count(void)
{
    return cluster_ctx ? gric_cluster_get_num_clusters(cluster_ctx) : 0;
}

/**
 * gric_fps_resolve_shm_path() - Populate active_shm_path for status file.
 * @fps_name:    Name of active FPS instance.
 * @custom_path: Optional custom status file path.
 */
static void gric_fps_resolve_shm_path(
    const char *fps_name,
    const char *custom_path)
{
    if (custom_path != NULL && custom_path[0] != '\0')
    {
        strncpy(active_shm_path, custom_path, sizeof(active_shm_path) - 1);
        active_shm_path[sizeof(active_shm_path) - 1] = '\0';
        return;
    }

    const char *name = (fps_name && fps_name[0] != '\0') ? fps_name : "gric_cluster";
    const char *shmdir = getenv("MILK_SHM_DIR");
    if (shmdir == NULL && access("/milk/shm", W_OK) == 0)
    {
        shmdir = "/milk/shm";
    }
    if (shmdir == NULL && access("/dev/shm", W_OK) == 0)
    {
        shmdir = "/dev/shm";
    }
    if (shmdir == NULL)
    {
        shmdir = "/tmp";
    }
    snprintf(active_shm_path, sizeof(active_shm_path), "%s/fps.%s.status.shm", shmdir, name);
}

/**
 * gric_fps_status_init() - Initialize file-mapped shared memory status bridge.
 * @fps_name:    Name of the active FPS daemon instance.
 * @custom_path: Optional custom path to SHM status file.
 *
 * Return: 0 on success, non-zero on error.
 */
errno_t gric_fps_status_init(
    const char *fps_name,
    const char *custom_path)
{
    if (status_shm_ptr != NULL)
    {
        munmap(status_shm_ptr, sizeof(GricClusterShmStatus));
        status_shm_ptr = NULL;
    }

    gric_fps_resolve_shm_path(fps_name, custom_path);
    int fd = open(active_shm_path, O_RDWR | O_CREAT | O_TRUNC, 0666);
    if (fd < 0)
    {
        const char *name = (fps_name && fps_name[0] != '\0') ? fps_name : "gric_cluster";
        snprintf(active_shm_path, sizeof(active_shm_path), "/tmp/fps.%s.status.shm", name);
        fd = open(active_shm_path, O_RDWR | O_CREAT | O_TRUNC, 0666);
    }

    if (fd < 0)
    {
        active_shm_path[0] = '\0';
        return 1;
    }

    if (ftruncate(fd, (off_t)sizeof(GricClusterShmStatus)) < 0)
    {
        close(fd);
        active_shm_path[0] = '\0';
        return 1;
    }

    void *ptr = mmap(NULL, sizeof(GricClusterShmStatus), PROT_READ | PROT_WRITE,
                     MAP_SHARED, fd, 0);
    close(fd);
    if (ptr == MAP_FAILED)
    {
        active_shm_path[0] = '\0';
        return 1;
    }

    status_shm_ptr = (GricClusterShmStatus *)ptr;
    memset(status_shm_ptr, 0, sizeof(GricClusterShmStatus));
    status_shm_ptr->magic = GRIC_SHM_MAGIC;
    status_shm_ptr->version = GRIC_SHM_VERSION;
    status_shm_ptr->pid = (uint32_t)getpid();
    status_shm_ptr->status_state = GRIC_STATUS_RUNNING;
    status_shm_ptr->total_frames = fps_max_frames;
    strncpy(status_shm_ptr->input_source, fps_in_name, sizeof(status_shm_ptr->input_source) - 1);
    if (getcwd(status_shm_ptr->config_cwd, sizeof(status_shm_ptr->config_cwd) - 1) == NULL)
    {
        status_shm_ptr->config_cwd[0] = '\0';
    }
    status_shm_ptr->config_rlim = fps_rlim;
    status_shm_ptr->config_maxnbclust = fps_maxnbclust;
    status_shm_ptr->config_dprob = fps_deltaprob;
    status_shm_ptr->config_maxcl_strategy = (uint32_t)fps_maxcl_strategy;
    status_shm_ptr->config_entropy_mode = (uint32_t)fps_entropy_mode;
    status_shm_ptr->active_threads = fps_ncpu;

    clock_gettime(CLOCK_MONOTONIC, &session_start_time);
    prev_fps_calc_time = session_start_time;
    prev_fps_calc_frames = 0;
    return 0;
}

/**
 * gric_fps_status_update() - Update real-time status parameters and bridge shared memory.
 * @frame_index: Frame counter (cnt0).
 * @latency_us:  Algorithm execution latency in microseconds.
 * @stream_lag:  Input stream lag between write and read heads.
 * @write_slice: Current circular buffer write index.
 * @read_slice:  Current circular buffer read index.
 */
void gric_fps_status_update(
    uint64_t frame_index,
    double   latency_us,
    long     stream_lag,
    long     write_slice,
    long     read_slice)
{
    (void)frame_index;

    gric_cluster_stats_t stats;
    memset(&stats, 0, sizeof(stats));
    if (cluster_ctx)
    {
        gric_cluster_get_stats(cluster_ctx, &stats);
    }

    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    double elapsed_ms = (now.tv_sec - session_start_time.tv_sec) * 1000.0 +
                        (now.tv_nsec - session_start_time.tv_nsec) / 1000000.0;

    double dt_fps = (now.tv_sec - prev_fps_calc_time.tv_sec) +
                    (now.tv_nsec - prev_fps_calc_time.tv_nsec) / 1000000000.0;
    if (dt_fps >= 0.1)
    {
        uint64_t dframes = stats.total_frames_processed - prev_fps_calc_frames;
        fps_status_fps = (double)dframes / dt_fps;
        prev_fps_calc_time = now;
        prev_fps_calc_frames = stats.total_frames_processed;
    }

    fps_status_frames_processed = stats.total_frames_processed;
    fps_status_num_clusters = stats.num_clusters;
    fps_status_new_clusters = stats.num_new_clusters;
    fps_status_distance_evals = stats.framedist_calls;

    uint64_t total_possible = stats.total_frames_processed * (uint64_t)stats.num_clusters;
    if (total_possible > 0)
    {
        double ratio = 1.0 - ((double)stats.framedist_calls / (double)total_possible);
        fps_status_pruning_ratio = (ratio < 0.0) ? 0.0 : ratio;
    }
    else
    {
        fps_status_pruning_ratio = 0.0;
    }

    fps_status_latency_us = latency_us;
    fps_status_stream_lag = (int64_t)stream_lag;
    fps_status_memory_rss_mb = gric_rss_mb_sampled();

    if (status_shm_ptr != NULL)
    {
        status_shm_ptr->status_state = GRIC_STATUS_RUNNING;
        status_shm_ptr->total_frames_processed = stats.total_frames_processed;
        status_shm_ptr->num_clusters = stats.num_clusters;
        status_shm_ptr->framedist_calls = stats.framedist_calls;
        status_shm_ptr->framedist_calls_sample = stats.framedist_calls_sample;
        status_shm_ptr->framedist_calls_intercluster = stats.framedist_calls_intercluster;
        status_shm_ptr->clusters_pruned = stats.clusters_pruned;
        status_shm_ptr->elapsed_ms = elapsed_ms;
        status_shm_ptr->stream_read_slice = read_slice;
        status_shm_ptr->stream_write_slice = write_slice;
        status_shm_ptr->stream_lag = stream_lag;
        status_shm_ptr->last_assignment_dist = stats.last_assignment_dist;
        status_shm_ptr->num_new_clusters = stats.num_new_clusters;
        status_shm_ptr->memory_rss_kb = (uint64_t)(fps_status_memory_rss_mb * 1024.0);
        status_shm_ptr->active_threads = fps_ncpu;
        status_shm_ptr->last_frame_dists = stats.last_frame_dists;
        status_shm_ptr->last_frame_dfc = stats.last_frame_dfc;
        status_shm_ptr->last_frame_dcc = stats.last_frame_dcc;
        status_shm_ptr->time_io_ms = stats.time_io_ms;
        status_shm_ptr->time_step_1 = stats.time_step_1;
        status_shm_ptr->time_step_2 = stats.time_step_2;
        status_shm_ptr->time_step_3a = stats.time_step_3a;
        status_shm_ptr->time_step_3b = stats.time_step_3b;
        status_shm_ptr->time_step_3c = stats.time_step_3c;
        status_shm_ptr->time_step_4 = stats.time_step_4;
        status_shm_ptr->time_step_5 = stats.time_step_5;
        status_shm_ptr->time_step_refine = stats.time_step_refine;
        status_shm_ptr->entropy_last_initial = stats.entropy_last_initial;
        status_shm_ptr->entropy_avg_initial = stats.entropy_avg_initial;
        status_shm_ptr->entropy_gate_ratio = stats.entropy_gate_ratio;
        status_shm_ptr->dcc_entries_populated = stats.dcc_entries_populated;
        status_shm_ptr->dcc_pairs_total = stats.dcc_pairs_total;
        status_shm_ptr->memo_hits = stats.memo_hits;
        status_shm_ptr->memo_lookups = stats.memo_lookups;
        status_shm_ptr->memo_cache_entries = stats.memo_cache_entries;
        status_shm_ptr->memo_cache_capacity = stats.memo_cache_capacity;
        status_shm_ptr->config_rlim = fps_rlim;
        status_shm_ptr->config_maxnbclust = fps_maxnbclust;
        status_shm_ptr->config_dprob = fps_deltaprob;
        status_shm_ptr->total_frames = fps_max_frames;

        struct timespec real_now;
        clock_gettime(CLOCK_REALTIME, &real_now);
        status_shm_ptr->last_update_time = (uint64_t)real_now.tv_sec * 1000000000ULL +
                                           (uint64_t)real_now.tv_nsec;
    }
}

/**
 * gric_fps_status_close() - Finalize and unmap the status shared memory bridge.
 * @exit_state: Exit code (0 for success, non-zero for error).
 */
void gric_fps_status_close(
    int exit_state)
{
    if (status_shm_ptr != NULL)
    {
        if (status_shm_ptr->status_state != GRIC_STATUS_ERROR)
        {
            status_shm_ptr->status_state = (exit_state == 0) ? GRIC_STATUS_SUCCESS
                                                             : GRIC_STATUS_ERROR;
        }
        munmap(status_shm_ptr, sizeof(GricClusterShmStatus));
        status_shm_ptr = NULL;
    }
}
