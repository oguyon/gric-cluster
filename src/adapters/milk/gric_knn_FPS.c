/**
 * @file gric_knn_FPS.c
 * @brief MILK_RUNNABLE streaming k-NN search unit (CLI + standalone fpsexec).
 */

#include "milk_runnable.h"
#include "gric_knn_fps_common.h"
#include "gric_knn_fps_params.h"
#include "gric_milk_unit_helpers.h"
#include <stdio.h>
#include <string.h>
#include <time.h>

MILK_PARAMS_DEFINE(gric_knn, GRIC_KNN_FPS_PARAMS);

/**
 * knn_process_step() - Search the k nearest neighbors of the current query and update telemetry.
 * @in_im:       Input query ImageStreamIO stream.
 * @guard:       Input stream guard (frame size, datatype, last frame seen).
 * @processinfo: Active PROCESSINFO handle (may be NULL).
 * @frame_count: Processed frame counter, incremented unless the wake-up brought no new frame.
 * @out_knn:     Output matches stream [k x 2].
 *
 * Return: 1 to continue loop, 0 if fps_knn_max_frames has been reached, -1 on error.
 */
static int knn_process_step(
    IMAGE               *in_im,
    GricMilkStreamGuard *guard,
    PROCESSINFO         *processinfo,
    uint64_t            *frame_count,
    IMAGE               *out_knn)
{
    const void *raw_slice = NULL;
    uint32_t slice_idx = 0;
    uint64_t cnt0 = 0;
    int prep = gric_milk_prepare_frame(guard, in_im, processinfo, fps_knn_allow_frame_drop,
                                       &raw_slice, &slice_idx, &cnt0);
    if (prep <= 0)
    {
        return (prep < 0) ? -1 : 1;
    }

    struct timespec t_start;
    struct timespec t_end;
    clock_gettime(CLOCK_MONOTONIC, &t_start);

    errno_t rc = gric_knn_fps_process_frame(raw_slice, in_im->md[0].datatype, (uint32_t)guard->ndim,
                                            cnt0, in_im->md[0].atime, 0.0, out_knn);

    clock_gettime(CLOCK_MONOTONIC, &t_end);
    if (rc != 0)
    {
        fprintf(stderr, "Error processing k-NN frame %llu.\n", (unsigned long long)cnt0);
        return -1;
    }

    (*frame_count)++;
    double latency_us = (t_end.tv_sec - t_start.tv_sec) * 1e6 +
                        (t_end.tv_nsec - t_start.tv_nsec) / 1e3;

    processinfo_update_output_stream(processinfo, out_knn, in_im);
    gric_knn_fps_status_update(cnt0, latency_us,
                               gric_milk_compute_lag(guard, in_im, *frame_count),
                               gric_milk_write_slice_idx(in_im), (long)slice_idx);

    if (*frame_count % 100 == 0)
    {
        processinfo_WriteMessage_fmt(processinfo, "Queries=%lu Latency=%.1fus",
                                     (unsigned long)*frame_count, latency_us);
    }

    if (fps_knn_max_frames > 0 && *frame_count >= fps_knn_max_frames)
    {
        return 0;
    }

    if (fps_knn_cnt2sync)
    {
        in_im->md[0].cnt2++;
    }
    return 1;
}

/**
 * gric_knn_compute() - Main real-time streaming k-NN runnable loop.
 * @self: Pointer to runnable_gric_knn descriptor.
 *
 * Return: RETURN_SUCCESS on clean exit, RETURN_FAILURE on setup or processing error.
 */
static errno_t gric_knn_compute(
    const MILK_RUNNABLE *self)
{
    IMGID inimg;
    GricMilkStreamGuard guard;
    if (gric_milk_connect_input(fps_knn_in_name, &inimg, &guard) != 0)
    {
        return RETURN_FAILURE;
    }

    if (gric_knn_fps_init_engine((uint32_t)guard.ndim) != 0)
    {
        fprintf(stderr, "Error initializing k-NN engine.\n");
        imgid_free(&inimg);
        return RETURN_FAILURE;
    }

    IMAGE out_knn;
    memset(&out_knn, 0, sizeof(IMAGE));
    if (gric_knn_fps_init_output_streams(fps_knn_k, &out_knn) != 0)
    {
        fprintf(stderr, "Error creating output stream.\n");
        gric_knn_fps_cleanup_engine();
        imgid_free(&inimg);
        return RETURN_FAILURE;
    }

    gric_milk_configure_trigger(self, fps_knn_in_name);

    MILK_PROCINFO_INIT(self)
    gric_milk_bind_trigger(processinfo, inimg.im, fps_knn_max_frames);
    gric_knn_fps_status_init(gric_milk_instance_name("gric_knn", processinfo),
                             fps_knn_shm_status_file);

    uint64_t frame_count = 0;
    int step = 1;
    MILK_PROCINFO_LOOPSTART(self)
    {
        step = knn_process_step(inimg.im, &guard, processinfo, &frame_count, &out_knn);
        if (step <= 0)
        {
            processloopOK = 0;
        }
    }
    MILK_PROCINFO_END(self)

    int loop_err = (step < 0);
    gric_knn_fps_status_close(loop_err);
    gric_knn_fps_close_output_streams(&out_knn);
    gric_knn_fps_cleanup_engine();
    imgid_free(&inimg);

    return loop_err ? RETURN_FAILURE : RETURN_SUCCESS;
}

const MILK_RUNNABLE runnable_gric_knn = {
    .kind = MILK_RUNNABLE_FPS,
    .app  = { .fps_name    = "gric_knn",
              .cmdkey      = "gric_knn",
              .description = "GRIC real-time streaming k-nearest neighbor search" },
    .srcfile = __FILE__,
    .flags   = CLICMDFLAG_PROCINFO,
    MILK_PARAMS_REF(gric_knn),
    .compute   = gric_knn_compute,
    .confcheck = gric_knn_fps_custom_conf_check,
};
EXPORT_FPSEXEC(milk, "gric-knn", runnable_gric_knn);
