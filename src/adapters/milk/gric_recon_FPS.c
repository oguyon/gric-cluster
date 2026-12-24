/**
 * @file gric_recon_FPS.c
 * @brief MILK_RUNNABLE streaming k-NN reconstruction unit (CLI + standalone fpsexec).
 */

#include "milk_runnable.h"
#include "gric_recon_fps_common.h"
#include "gric_recon_fps_params.h"
#include "gric_milk_unit_helpers.h"
#include <stdio.h>
#include <string.h>
#include <time.h>

MILK_PARAMS_DEFINE(gric_reconstruct, GRIC_RECON_FPS_PARAMS);

/**
 * recon_process_step() - Reconstruct one frame from k-NN matches and update telemetry.
 * @in_im:       Input matches ImageStreamIO stream [k x 2].
 * @guard:       Input stream guard (frame size, datatype, last frame seen).
 * @match_k:     Number of neighbor entries per frame.
 * @processinfo: Active PROCESSINFO handle (may be NULL).
 * @frame_count: Processed frame counter, incremented unless the wake-up brought no new frame.
 * @out_recon:   Output reconstructed stream [b_dim].
 *
 * Return: 1 to continue loop, 0 if fps_recon_max_frames has been reached, -1 on error.
 */
static int recon_process_step(
    IMAGE               *in_im,
    GricMilkStreamGuard *guard,
    uint32_t             match_k,
    PROCESSINFO         *processinfo,
    uint64_t            *frame_count,
    IMAGE               *out_recon)
{
    const void *raw_slice = NULL;
    uint32_t slice_idx = 0;
    uint64_t cnt0 = 0;
    int prep = gric_milk_prepare_frame(guard, in_im, processinfo, fps_recon_allow_frame_drop,
                                       &raw_slice, &slice_idx, &cnt0);
    if (prep <= 0)
    {
        return (prep < 0) ? -1 : 1;
    }

    struct timespec t_start;
    struct timespec t_end;
    clock_gettime(CLOCK_MONOTONIC, &t_start);

    errno_t rc = gric_recon_fps_process_frame(raw_slice, in_im->md[0].datatype, match_k,
                                              cnt0, in_im->md[0].atime, 0.0, out_recon);

    clock_gettime(CLOCK_MONOTONIC, &t_end);
    if (rc != 0)
    {
        fprintf(stderr, "Error reconstructing frame %llu.\n", (unsigned long long)cnt0);
        return -1;
    }

    (*frame_count)++;
    double latency_us = (t_end.tv_sec - t_start.tv_sec) * 1e6 +
                        (t_end.tv_nsec - t_start.tv_nsec) / 1e3;

    processinfo_update_output_stream(processinfo, out_recon, in_im);
    gric_recon_fps_status_update(cnt0, latency_us,
                                 gric_milk_compute_lag(guard, in_im, *frame_count),
                                 gric_milk_write_slice_idx(in_im), (long)slice_idx);

    if (*frame_count % 100 == 0)
    {
        processinfo_WriteMessage_fmt(processinfo, "Frames=%lu Latency=%.1fus Var=%.4f",
                                     (unsigned long)*frame_count, latency_us,
                                     fps_recon_status_variance);
    }

    if (fps_recon_max_frames > 0 && *frame_count >= fps_recon_max_frames)
    {
        return 0;
    }

    if (fps_recon_cnt2sync)
    {
        in_im->md[0].cnt2++;
    }
    return 1;
}

/**
 * gric_recon_compute() - Main real-time streaming reconstruction runnable loop.
 * @self: Pointer to runnable_gric_reconstruct descriptor.
 *
 * Return: RETURN_SUCCESS on clean exit, RETURN_FAILURE on setup or processing error.
 */
static errno_t gric_recon_compute(
    const MILK_RUNNABLE *self)
{
    IMGID inimg;
    GricMilkStreamGuard guard;
    if (gric_milk_connect_input(fps_recon_in_name, &inimg, &guard) != 0)
    {
        return RETURN_FAILURE;
    }

    uint32_t match_k = inimg.im->md[0].size[0];
    uint32_t match_rows = (uint32_t)gric_milk_stream_ysize(inimg.im);
    if (match_rows < 2)
    {
        fprintf(stderr, "Error: Input stream must have dimension [k x 2] (got %u x %u)\n",
                match_k, match_rows);
        imgid_free(&inimg);
        return RETURN_FAILURE;
    }

    uint32_t b_dim = 0;
    if (gric_recon_fps_init_engine(&b_dim) != 0)
    {
        fprintf(stderr, "Error initializing reconstruction engine with target dataset.\n");
        imgid_free(&inimg);
        return RETURN_FAILURE;
    }

    IMAGE out_recon;
    memset(&out_recon, 0, sizeof(IMAGE));
    if (gric_recon_fps_init_output_streams(b_dim, &out_recon) != 0)
    {
        fprintf(stderr, "Error creating reconstructed output stream.\n");
        gric_recon_fps_cleanup_engine();
        imgid_free(&inimg);
        return RETURN_FAILURE;
    }

    gric_milk_configure_trigger(self, fps_recon_in_name);

    MILK_PROCINFO_INIT(self)
    gric_milk_bind_trigger(processinfo, inimg.im, fps_recon_max_frames);
    gric_recon_fps_status_init(gric_milk_instance_name("gric_reconstruct", processinfo),
                               fps_recon_shm_status_file);

    uint64_t frame_count = 0;
    int step = 1;
    MILK_PROCINFO_LOOPSTART(self)
    {
        step = recon_process_step(inimg.im, &guard, match_k, processinfo, &frame_count, &out_recon);
        if (step <= 0)
        {
            processloopOK = 0;
        }
    }
    MILK_PROCINFO_END(self)

    int loop_err = (step < 0);
    gric_recon_fps_status_close(loop_err);
    gric_recon_fps_close_output_streams(&out_recon);
    gric_recon_fps_cleanup_engine();
    imgid_free(&inimg);

    return loop_err ? RETURN_FAILURE : RETURN_SUCCESS;
}

const MILK_RUNNABLE runnable_gric_reconstruct = {
    .kind = MILK_RUNNABLE_FPS,
    .app  = { .fps_name    = "gric_reconstruct",
              .cmdkey      = "gric_reconstruct",
              .description = "GRIC real-time streaming k-NN dataset reconstruction" },
    .srcfile = __FILE__,
    .flags   = CLICMDFLAG_PROCINFO,
    MILK_PARAMS_REF(gric_reconstruct),
    .compute   = gric_recon_compute,
    .confcheck = gric_recon_fps_custom_conf_check,
};
EXPORT_FPSEXEC(milk, "gric-reconstruct", runnable_gric_reconstruct);
