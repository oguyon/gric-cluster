/**
 * @file gric_cluster_FPS.c
 * @brief MILK_RUNNABLE streaming clustering unit (CLI + standalone fpsexec).
 */

#include "milk_runnable.h"
#include "gric_fps_common.h"
#include "gric_fps_params.h"
#include "gric_milk_unit_helpers.h"
#include <stdio.h>
#include <string.h>
#include <time.h>

MILK_PARAMS_DEFINE(gric_cluster, GRIC_FPS_PARAMS);

/**
 * cluster_process_step() - Cluster the current input frame and update telemetry.
 * @in_im:       Input ImageStreamIO stream.
 * @guard:       Input stream guard (frame size, datatype, last frame seen).
 * @processinfo: Active PROCESSINFO handle (may be NULL).
 * @frame_count: Processed frame counter, incremented unless the wake-up brought no new frame.
 * @out_assign:  Assignment telemetry output stream.
 * @out_anchors: Cluster anchors output stream.
 * @out_counts:  Cluster counts output stream.
 *
 * Return: 1 to continue loop, 0 if fps_max_frames has been reached, -1 on error.
 */
static int cluster_process_step(
    IMAGE               *in_im,
    GricMilkStreamGuard *guard,
    PROCESSINFO         *processinfo,
    uint64_t            *frame_count,
    IMAGE               *out_assign,
    IMAGE               *out_anchors,
    IMAGE               *out_counts)
{
    const void *raw_slice = NULL;
    uint32_t slice_idx = 0;
    uint64_t cnt0 = 0;
    int prep = gric_milk_prepare_frame(guard, in_im, processinfo, fps_allow_frame_drop,
                                       &raw_slice, &slice_idx, &cnt0);
    if (prep <= 0)
    {
        return (prep < 0) ? -1 : 1;
    }

    struct timespec t_start;
    struct timespec t_end;
    clock_gettime(CLOCK_MONOTONIC, &t_start);

    errno_t rc = gric_fps_process_frame(raw_slice, in_im->md[0].datatype, (uint32_t)guard->ndim,
                                        cnt0, in_im->md[0].atime, 0.0,
                                        out_assign, out_anchors, out_counts);

    clock_gettime(CLOCK_MONOTONIC, &t_end);
    if (rc != 0)
    {
        fprintf(stderr, "Error processing frame %llu.\n", (unsigned long long)cnt0);
        return -1;
    }

    (*frame_count)++;
    double latency_us = (t_end.tv_sec - t_start.tv_sec) * 1e6 +
                        (t_end.tv_nsec - t_start.tv_nsec) / 1e3;
    if (out_assign->used == 1)
    {
        __atomic_store_n(&out_assign->md[0].write, 1, __ATOMIC_RELEASE);
        ((float *)out_assign->array.raw)[5] = (float)latency_us;
        __atomic_store_n(&out_assign->md[0].write, 0, __ATOMIC_RELEASE);
    }

    processinfo_update_output_stream(processinfo, out_assign, in_im);
    gric_fps_status_update(cnt0, latency_us, gric_milk_compute_lag(guard, in_im, *frame_count),
                           gric_milk_write_slice_idx(in_im), (long)slice_idx);

    if (*frame_count % 100 == 0)
    {
        processinfo_WriteMessage_fmt(processinfo, "K=%ld Frames=%lu",
                                     (long)gric_fps_get_cluster_count(),
                                     (unsigned long)*frame_count);
    }

    if (fps_max_frames > 0 && *frame_count >= fps_max_frames)
    {
        return 0;
    }

    if (fps_cnt2sync)
    {
        in_im->md[0].cnt2++;
    }
    return 1;
}

/**
 * gric_cluster_compute() - Main real-time stream clustering runnable loop.
 * @self: Pointer to runnable_gric_cluster descriptor.
 *
 * Return: RETURN_SUCCESS on clean exit, RETURN_FAILURE on setup or processing error.
 */
static errno_t gric_cluster_compute(
    const MILK_RUNNABLE *self)
{
    IMGID inimg;
    GricMilkStreamGuard guard;
    if (gric_milk_connect_input(fps_in_name, &inimg, &guard) != 0)
    {
        return RETURN_FAILURE;
    }

    if (gric_fps_init_engine((uint32_t)guard.ndim) != 0)
    {
        fprintf(stderr, "Error initializing GRIC engine.\n");
        imgid_free(&inimg);
        return RETURN_FAILURE;
    }

    IMAGE out_assign;
    IMAGE out_anchors;
    IMAGE out_counts;
    memset(&out_assign, 0, sizeof(IMAGE));
    memset(&out_anchors, 0, sizeof(IMAGE));
    memset(&out_counts, 0, sizeof(IMAGE));

    uint32_t xsize = inimg.im->md[0].size[0];
    uint32_t ysize = (uint32_t)gric_milk_stream_ysize(inimg.im);
    if (gric_fps_init_output_streams(xsize, ysize, fps_maxnbclust,
                                     &out_assign, &out_anchors, &out_counts) != 0)
    {
        fprintf(stderr, "Error creating output streams.\n");
        gric_fps_cleanup_engine();
        imgid_free(&inimg);
        return RETURN_FAILURE;
    }

    gric_milk_configure_trigger(self, fps_in_name);

    MILK_PROCINFO_INIT(self)
    gric_milk_bind_trigger(processinfo, inimg.im, fps_max_frames);
    gric_fps_status_init(gric_milk_instance_name("gric_cluster", processinfo),
                         fps_shm_status_file);

    uint64_t frame_count = 0;
    int step = 1;
    MILK_PROCINFO_LOOPSTART(self)
    {
        step = cluster_process_step(inimg.im, &guard, processinfo, &frame_count,
                                    &out_assign, &out_anchors, &out_counts);
        if (step <= 0)
        {
            processloopOK = 0;
        }
    }
    MILK_PROCINFO_END(self)

    int loop_err = (step < 0);
    gric_fps_status_close(loop_err);
    gric_fps_close_output_streams(&out_assign, &out_anchors, &out_counts);
    if (fps_save_dir[0] != '\0' && loop_err == 0)
    {
        gric_fps_save_results(fps_save_dir);
    }
    gric_fps_cleanup_engine();
    imgid_free(&inimg);

    return loop_err ? RETURN_FAILURE : RETURN_SUCCESS;
}

const MILK_RUNNABLE runnable_gric_cluster = {
    .kind = MILK_RUNNABLE_FPS,
    .app  = { .fps_name    = "gric_cluster",
              .cmdkey      = "gric_cluster",
              .description = "GRIC real-time geometric stream clustering" },
    .srcfile = __FILE__,
    .flags   = CLICMDFLAG_PROCINFO,
    MILK_PARAMS_REF(gric_cluster),
    .compute   = gric_cluster_compute,
    .confcheck = gric_fps_custom_conf_check,
};
EXPORT_FPSEXEC(milk, "gric-cluster", runnable_gric_cluster);
