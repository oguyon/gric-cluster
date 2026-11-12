/**
 * @file gric_recon_fps_main.c
 * @brief Standalone FPS daemon executable for GRIC real-time streaming reconstruction.
 */

#include "fps.h"
#include "gric_milk_stream.h"
#include "gric_recon_fps_common.h"
#include "gric_recon_fps_params.h"
#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef FPS_STANDALONE
/**
 * init_procinfo_env() - Enable procinfo mode by default for standalone FPS.
 */
__attribute__((constructor))
static void init_procinfo_env(void)
{
    setenv("MILK_FPSPROCINFO", "1", 0);
}
#endif

#ifdef GRIC_HAS_MILK_RUNNABLE
MILK_PARAMS_DEFINE(gric_recon, GRIC_RECON_FPS_PARAMS);
#else
static FPS_APP_INFO FPS_app_info = {
    .fps_name    = "gric_reconstruct",
    .cmdkey      = "gric_reconstruct",
    .description = "GRIC real-time streaming k-NN dataset reconstruction"
};

static FPS_CLI_BINDING my_bindings[] = { GRIC_RECON_FPS_PARAMS(FPS_X_BINDING) };
static const int __attribute__((unused)) nb_bindings =
    sizeof(my_bindings) / sizeof(FPS_CLI_BINDING);

static CLICMDARGDEF farg[] = { GRIC_RECON_FPS_PARAMS(FPS_X_FARG) };

#ifdef FPS_STANDALONE
CLICMDDATA CLIcmddata = {
#else
static CLICMDDATA CLIcmddata = {
#endif
    "", "", CLICMD_FIELDS_DEFAULTS
};

FPS_CMDSETTINGS_INIT(recon, CLIcmddata, FPS_app_info)
#endif

/**
 * resolve_fps_instance_name() - Determine active FPS instance name for status SHM.
 * @processinfo: Active ProcessInfo handle.
 *
 * Return: Non-empty instance name string.
 */
static const char *resolve_fps_instance_name(
    const PROCESSINFO *processinfo)
{
    if (dcfpsptr != NULL && dcfpsptr->md != NULL && dcfpsptr->md->name[0] != '\0')
    {
        return dcfpsptr->md->name;
    }
    if (processinfo != NULL && processinfo->name[0] != '\0')
    {
        return processinfo->name;
    }
    return "gric_reconstruct";
}

/**
 * compute_function() - Main real-time streaming reconstruction loop.
 *
 * Return: RETURN_SUCCESS on clean exit, non-zero on failure.
 */
#ifdef GRIC_HAS_MILK_RUNNABLE
static errno_t compute_function(
    const MILK_RUNNABLE *self)
#else
static errno_t compute_function(void)
#endif
{
    if (fps_recon_in_name[0] == '\0')
    {
        fprintf(stderr, "Error: No input matches stream specified.\n");
        return 1;
    }

    IMAGE in_img;
    if (ImageStreamIO_read_sharedmem_image_toIMAGE(fps_recon_in_name, &in_img) != 0)
    {
        fprintf(stderr, "Error connecting to input stream: %s\n", fps_recon_in_name);
        return 1;
    }

    uint32_t match_k = in_img.md[0].size[0];
    uint64_t ysize = gric_milk_stream_ysize(&in_img);
    uint64_t ndim64 = (uint64_t)match_k * ysize;
    GricMilkStreamGuard stream_guard;
    if (match_k == 0 || ysize < 2 || ndim64 > (uint64_t)UINT32_MAX ||
        gric_milk_guard_init(&stream_guard, &in_img, ndim64) != 0)
    {
        fprintf(stderr, "Error: Input stream must have dimension [k x 2] (got %u x %llu)\n",
                match_k, (unsigned long long)ysize);
        ImageStreamIO_closeIm(&in_img);
        return 1;
    }

    uint32_t b_dim = 0;
    if (gric_recon_fps_init_engine(&b_dim) != 0)
    {
        fprintf(stderr, "Error initializing reconstruction engine with target dataset.\n");
        ImageStreamIO_closeIm(&in_img);
        return 1;
    }

    IMAGE out_recon = {0};
    if (gric_recon_fps_init_output_streams(b_dim, &out_recon) != 0)
    {
        fprintf(stderr, "Error creating reconstructed output stream.\n");
        gric_recon_fps_cleanup_engine();
        ImageStreamIO_closeIm(&in_img);
        return 1;
    }

    strncpy(GRIC_CMDDATA.cmdsettings->triggerstreamname, fps_recon_in_name,
            sizeof(GRIC_CMDDATA.cmdsettings->triggerstreamname) - 1);
    GRIC_CMDDATA.cmdsettings->flags |= CLICMDFLAG_PROCINFO;

    GRIC_PROCINFO_INIT
    if (processinfo != NULL)
    {
        processinfo->triggermode = PROCESSINFO_TRIGGERMODE_SEMAPHORE;
        processinfo_waitoninputstream_init(
            processinfo, &in_img, PROCESSINFO_TRIGGERMODE_SEMAPHORE, -1);
    }

    gric_recon_fps_status_init(resolve_fps_instance_name(processinfo), fps_recon_shm_status_file);
    uint64_t frame_count = 0;
    int loop_err = 0;

    GRIC_PROCINFO_LOOPSTART
    {
        const void *raw_slice = NULL;
        uint32_t slice_idx = 0;
        uint64_t cnt0 = 0;
        int prep = gric_milk_prepare_frame(
            &stream_guard, &in_img, processinfo, fps_recon_allow_frame_drop,
            &raw_slice, &slice_idx, &cnt0);
        if (prep < 0)
        {
            loop_err = 1;
            processloopOK = 0;
        }
        else if (prep > 0)
        {
            struct timespec t_start;
            struct timespec t_end;
            clock_gettime(CLOCK_MONOTONIC, &t_start);

            errno_t rc = gric_recon_fps_process_frame(
                raw_slice, in_img.md[0].datatype, match_k, cnt0, in_img.md[0].atime,
                0.0, &out_recon);
            clock_gettime(CLOCK_MONOTONIC, &t_end);
            if (rc != 0)
            {
                fprintf(stderr, "Error reconstructing frame %llu.\n", (unsigned long long)cnt0);
                loop_err = 1;
                processloopOK = 0;
            }
            else
            {
                frame_count++;
                double latency_us = (t_end.tv_sec - t_start.tv_sec) * 1e6 +
                                    (t_end.tv_nsec - t_start.tv_nsec) / 1e3;
                processinfo_update_output_stream(processinfo, &out_recon, &in_img);

                long lag = gric_milk_compute_lag(&stream_guard, &in_img, frame_count);
                long wslice = gric_milk_write_slice_idx(&in_img);
                gric_recon_fps_status_update(cnt0, latency_us, lag, wslice, (long)slice_idx);

                if (frame_count % 100 == 0)
                {
                    processinfo_WriteMessage_fmt(
                        processinfo, "Frames=%lu Latency=%.1fus Var=%.4f",
                        (unsigned long)frame_count, latency_us, fps_recon_status_variance);
                }
                if (fps_recon_max_frames > 0 && frame_count >= fps_recon_max_frames)
                {
                    processloopOK = 0;
                }
                if (fps_recon_cnt2sync && processloopOK == 1)
                {
                    in_img.md[0].cnt2++;
                }
            }
        }
    }
    GRIC_PROCINFO_END

    gric_recon_fps_status_close(loop_err);
    gric_recon_fps_close_output_streams(&out_recon);
    ImageStreamIO_closeIm(&in_img);
    gric_recon_fps_cleanup_engine();

    return loop_err ? 1 : RETURN_SUCCESS;
}

#ifdef GRIC_HAS_MILK_RUNNABLE
const MILK_RUNNABLE runnable_gric_reconstruct = {
    .kind      = MILK_RUNNABLE_FPS,
    .app       = {
        .fps_name    = "gric_reconstruct",
        .cmdkey      = "gric_reconstruct",
        .description = "GRIC real-time streaming k-NN dataset reconstruction"
    },
    .srcfile   = __FILE__,
    .flags     = CLICMDFLAG_PROCINFO,
    MILK_PARAMS_REF(gric_recon),
    .compute   = compute_function,
    .confcheck = gric_recon_fps_custom_conf_check,
};
#endif

#ifdef FPS_STANDALONE
#ifdef GRIC_HAS_MILK_RUNNABLE
int main(
    int   argc,
    char *argv[])
{
    return milk_runnable_main(argc, argv, &runnable_gric_reconstruct);
}
#else
FPS_MAIN_STANDALONE_V2_CONFCHECK(
    FPS_app_info,
    GRIC_RECON_FPS_PARAMS,
    compute_function,
    gric_recon_fps_custom_conf_check)
#endif
#endif
