/**
 * @file gric_milk_unit_helpers.h
 * @brief Shared inline helpers for GRIC MILK_RUNNABLE streaming units.
 */

#ifndef GRIC_MILK_UNIT_HELPERS_H
#define GRIC_MILK_UNIT_HELPERS_H

#include "milk_runnable.h"
#include "COREMOD_memory/COREMOD_memory.h"
#include "gric_milk_stream.h"
#include <stdint.h>
#include <stdio.h>
#include <string.h>

/**
 * gric_milk_connect_input() - Connect to an input stream and record its frame geometry.
 * @in_name: Input ImageStreamIO stream name.
 * @inimg:   Output connection, released with imgid_free() by the caller on success.
 * @guard:   Output stream guard holding the frame size and datatype.
 *
 * Return: 0 on success, non-zero when the stream is missing or holds no usable frame.
 */
static inline errno_t gric_milk_connect_input(
    const char          *in_name,
    IMGID               *inimg,
    GricMilkStreamGuard *guard)
{
    if (in_name[0] == '\0')
    {
        fprintf(stderr, "Error: No input stream specified.\n");
        return 1;
    }

    *inimg = stream_connect(in_name);
    if (inimg->ID == -1 || inimg->im == NULL)
    {
        fprintf(stderr, "Error connecting to input stream: %s\n", in_name);
        imgid_free(inimg);
        return 1;
    }

    uint64_t ndim = (uint64_t)inimg->im->md[0].size[0] * gric_milk_stream_ysize(inimg->im);
    if (gric_milk_guard_init(guard, inimg->im, ndim) != 0)
    {
        fprintf(stderr, "Error: Invalid input stream geometry/datatype for %s\n", in_name);
        imgid_free(inimg);
        return 1;
    }
    return 0;
}

/**
 * gric_milk_is_cli_call() - Tell a milk-cli call from a standalone fpsexec run.
 *
 * Return: Non-zero when the active FPS is local to the CLI session (name starting with '_').
 */
static inline int gric_milk_is_cli_call(void)
{
    return (dcfpsptr == NULL || dcfpsptr->md == NULL || dcfpsptr->md->name[0] == '_');
}

/**
 * gric_milk_configure_trigger() - Name the trigger stream before MILK_PROCINFO_INIT().
 * @self:    Active MILK_RUNNABLE descriptor.
 * @in_name: Input ImageStreamIO trigger stream name.
 */
static inline void gric_milk_configure_trigger(
    const MILK_RUNNABLE *self,
    const char          *in_name)
{
    CMDSETTINGS *cmdsettings = self->rt->cmddata.cmdsettings;
    strncpy(cmdsettings->triggerstreamname, in_name, STRINGMAXLEN_IMAGE_NAME - 1);
    cmdsettings->triggerstreamname[STRINGMAXLEN_IMAGE_NAME - 1] = '\0';
    cmdsettings->flags |= CLICMDFLAG_PROCINFO;

    if (dcfpsptr != NULL && gric_milk_is_cli_call())
    {
        strncpy(dcfpsptr->cmdset.triggerstreamname, in_name, STRINGMAXLEN_IMAGE_NAME - 1);
        dcfpsptr->cmdset.triggerstreamname[STRINGMAXLEN_IMAGE_NAME - 1] = '\0';
    }
}

/**
 * gric_milk_bind_trigger() - Bind the trigger and loop limit after MILK_PROCINFO_INIT().
 * @processinfo: Active PROCESSINFO handle (may be NULL).
 * @in_im:       Connected input IMAGE pointer.
 * @max_frames:  Maximum frame limit configured in FPS (0 = unbounded).
 *
 * MILK_PROCINFO_INIT() reloads both settings from the FPS, where a CLI call defaults to a single
 * immediate iteration, so this has to run after it. A shared input stream is waited on (semaphore,
 * or cnt0 when it has none) unless another trigger mode was requested, and a CLI call then loops
 * until .max_frames unless it was given its own loop count. An image that is not shared has no
 * producer to wait for and keeps the settings it came with.
 */
static inline void gric_milk_bind_trigger(
    PROCESSINFO *processinfo,
    IMAGE       *in_im,
    uint64_t     max_frames)
{
    if (processinfo == NULL)
    {
        return;
    }

    int triggermode = processinfo->triggermode;
    if (in_im->md[0].shared != 0)
    {
        if (triggermode == PROCESSINFO_TRIGGERMODE_IMMEDIATE)
        {
            triggermode = (in_im->md[0].sem > 0) ? PROCESSINFO_TRIGGERMODE_SEMAPHORE
                                                 : PROCESSINFO_TRIGGERMODE_CNT0;
        }
        if (gric_milk_is_cli_call() && processinfo->loopcntMax == 1 && max_frames != 1)
        {
            processinfo->loopcntMax = -1;
        }
    }

    processinfo_waitoninputstream_init(processinfo, in_im, triggermode, -1);
}

/**
 * gric_milk_instance_name() - Resolve active FPS or processinfo instance name.
 * @fallback:    Default name when FPS/processinfo names are unset.
 * @processinfo: Active PROCESSINFO handle (may be NULL).
 *
 * Return: Non-NULL instance name string.
 */
static inline const char *gric_milk_instance_name(
    const char        *fallback,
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
    return fallback;
}

#endif /* GRIC_MILK_UNIT_HELPERS_H */
