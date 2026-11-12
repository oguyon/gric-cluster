/**
 * @file gric_recon_module.c
 * @brief Milk CLI shared module implementation for GRIC streaming reconstruction.
 */

#include "milk_config.h"
#include "CLIcore.h"
#include "fps.h"
#include "COREMOD_memory/COREMOD_memory.h"
#include "gric_milk_stream.h"
#include "gric_recon_fps_common.h"
#include "gric_recon_fps_params.h"
#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef GRIC_HAS_MILK_RUNNABLE
MILK_PARAMS_DEFINE(gric_recon_cli, GRIC_RECON_FPS_PARAMS);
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

static CLICMDDATA CLIcmddata = {
    "", "", CLICMD_FIELDS_DEFAULTS
};

FPS_CMDSETTINGS_INIT(recon, CLIcmddata, FPS_app_info)
#endif

/**
 * resolve_cli_input_stream() - Resolve Milk CLI image or attach shared memory stream.
 * @stream_name:  Requested input stream name.
 * @local_img:    Fallback local IMAGE structure if attaching via SHM.
 * @out_attached: Set to 1 if local_img was attached and requires closeIm.
 * @out_img_ptr:  Resolved active IMAGE pointer.
 *
 * Return: 0 on success, non-zero on failure.
 */
static errno_t resolve_cli_input_stream(
    const char  *stream_name,
    IMAGE       *local_img,
    int         *out_attached,
    IMAGE      **out_img_ptr)
{
    *out_attached = 0;
    *out_img_ptr = NULL;
    if (stream_name[0] == '\0')
    {
        return 1;
    }

    IMGID inimg = imgid_make_from_name(stream_name);
    resolveIMGID(&inimg, ERRMODE_WARN, dcimg, dcnimg);
    if (inimg.ID != -1 && inimg.im != NULL)
    {
        *out_img_ptr = inimg.im;
        return 0;
    }

    if (ImageStreamIO_read_sharedmem_image_toIMAGE(stream_name, local_img) == 0)
    {
        *out_img_ptr = local_img;
        *out_attached = 1;
        return 0;
    }
    return 1;
}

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
 * compute_function() - CLI compute wrapper for gric_reconstruct.
 *
 * Return: RETURN_SUCCESS on success, RETURN_FAILURE on error.
 */
#ifdef GRIC_HAS_MILK_RUNNABLE
static errno_t compute_function(
    const MILK_RUNNABLE *self)
#else
static errno_t compute_function(void)
#endif
{
    IMAGE local_in_img = {0};
    int local_shm_attached = 0;
    IMAGE *in_im_ptr = NULL;
    if (resolve_cli_input_stream(
            fps_recon_in_name, &local_in_img, &local_shm_attached, &in_im_ptr) != 0)
    {
        return RETURN_FAILURE;
    }

    uint32_t match_k = in_im_ptr->md[0].size[0];
    uint64_t ysize = gric_milk_stream_ysize(in_im_ptr);
    uint64_t ndim64 = (uint64_t)match_k * ysize;
    uint32_t b_dim = 0;
    GricMilkStreamGuard stream_guard;
    if (match_k == 0 || ysize < 2 || ndim64 > (uint64_t)UINT32_MAX ||
        gric_milk_guard_init(&stream_guard, in_im_ptr, ndim64) != 0 ||
        gric_recon_fps_init_engine(&b_dim) != 0)
    {
        if (local_shm_attached != 0)
        {
            ImageStreamIO_closeIm(&local_in_img);
        }
        return RETURN_FAILURE;
    }

    IMAGE out_recon = {0};
    if (gric_recon_fps_init_output_streams(b_dim, &out_recon) != 0)
    {
        gric_recon_fps_cleanup_engine();
        if (local_shm_attached != 0)
        {
            ImageStreamIO_closeIm(&local_in_img);
        }
        return RETURN_FAILURE;
    }

    strncpy(GRIC_CMDDATA.cmdsettings->triggerstreamname, fps_recon_in_name,
            sizeof(GRIC_CMDDATA.cmdsettings->triggerstreamname) - 1);
    GRIC_CMDDATA.cmdsettings->flags |= CLICMDFLAG_PROCINFO;

    GRIC_PROCINFO_INIT
    if (processinfo != NULL)
    {
        processinfo_waitoninputstream_init(
            processinfo, in_im_ptr, GRIC_CMDDATA.cmdsettings->triggermode,
            GRIC_CMDDATA.cmdsettings->semindexrequested);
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
            &stream_guard, in_im_ptr, processinfo, fps_recon_allow_frame_drop,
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
                raw_slice, in_im_ptr->md[0].datatype, match_k, cnt0, in_im_ptr->md[0].atime,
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
                processinfo_update_output_stream(processinfo, &out_recon, in_im_ptr);

                long lag = gric_milk_compute_lag(&stream_guard, in_im_ptr, frame_count);
                long wslice = gric_milk_write_slice_idx(in_im_ptr);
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
                    in_im_ptr->md[0].cnt2++;
                }
            }
        }
    }
    GRIC_PROCINFO_END

    gric_recon_fps_status_close(loop_err);
    gric_recon_fps_close_output_streams(&out_recon);
    gric_recon_fps_cleanup_engine();
    if (local_shm_attached != 0)
    {
        ImageStreamIO_closeIm(&local_in_img);
    }

    return loop_err ? RETURN_FAILURE : RETURN_SUCCESS;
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
    MILK_PARAMS_REF(gric_recon_cli),
    .compute   = compute_function,
    .confcheck = gric_recon_fps_custom_conf_check,
};
#else
/**
 * CLIfunction() - Standard FPS CLI wrapper function.
 */
static errno_t CLIfunction(void)
{
    if (data.cmdNBarg >= 2 && data.cmdargtoken[1].val.string[0] == '.')
    {
        char fpsname[200];
        snprintf(fpsname, sizeof(fpsname), "_%s", FPS_app_info.fps_name);
        FPS *lfps = fps_local_get_or_create(fpsname, FUNCTION_PARAMETER_NBPARAM_DEFAULT);
        if (lfps != NULL)
        {
            if (lfps->NBparam == 0)
            {
                fps_generic_init(fpsname, &FPS_app_info, my_bindings, nb_bindings, 0);
            }
            dcfpsptr = lfps;
            dcfpsbindings = my_bindings;
            dcfpsnbindings = nb_bindings;
        }

        CLI_checkarg_array(farg, CLIcmddata.nbarg);
        if (lfps != NULL)
        {
            fps_process_cli_and_sync(lfps, farg, my_bindings, nb_bindings);
        }
        return RETURN_SUCCESS;
    }

    return safe_fps_generic_CLIfunction(
        &FPS_app_info, farg, &CLIcmddata, my_bindings, nb_bindings, compute_function);
}

/**
 * CLIADDCMD_gric_reconstruct() - Register the gric_reconstruct command in Milk CLI.
 *
 * Return: RETURN_SUCCESS on success.
 */
errno_t CLIADDCMD_gric_reconstruct(void)
{
    safe_fps_fill_farg_examples(farg, my_bindings, nb_bindings);
    CLIcmddata.FPS_customCONFcheck = gric_recon_fps_custom_conf_check;
    INSERT_STD_CLIREGISTERFUNC
    return RETURN_SUCCESS;
}
#endif
