/**
 * @file gric_milk_stream.h
 * @brief Shared ImageStreamIO validation, frame-drop, and slice helpers for Milk adapters.
 */

#ifndef GRIC_MILK_STREAM_H
#define GRIC_MILK_STREAM_H

#include "fps.h"
#include "processinfo.h"
#include <ImageStreamIO/ImageStreamIO.h>
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#if defined(__has_include) && __has_include("milk_runnable.h")
#ifndef GRIC_HAS_MILK_RUNNABLE
#define GRIC_HAS_MILK_RUNNABLE 1
#endif
#include "milk_runnable.h"
#define GRIC_COMPUTE_FN_DECL(fn_name) static errno_t fn_name(const MILK_RUNNABLE *self)
#define GRIC_CMDDATA                  (self->rt->cmddata)
#define GRIC_PROCINFO_INIT            MILK_PROCINFO_INIT(self)
#define GRIC_PROCINFO_LOOPSTART       MILK_PROCINFO_LOOPSTART(self)
#define GRIC_PROCINFO_END             MILK_PROCINFO_END(self)
#else
#define GRIC_COMPUTE_FN_DECL(fn_name) static errno_t fn_name(void)
#define GRIC_CMDDATA                  CLIcmddata
#define GRIC_PROCINFO_INIT            INSERT_STD_PROCINFO_COMPUTEFUNC_INIT
#define GRIC_PROCINFO_LOOPSTART       INSERT_STD_PROCINFO_COMPUTEFUNC_LOOPSTART
#define GRIC_PROCINFO_END             INSERT_STD_PROCINFO_COMPUTEFUNC_END
#endif

/**
 * struct GricMilkStreamGuard - Initialized input stream invariants and frame counters.
 */
typedef struct GricMilkStreamGuard
{
    uint64_t ndim;
    uint64_t initial_cnt0;
    uint64_t last_cnt0;
    int      elem_size;
    uint8_t  datatype;
    int      has_last_cnt0;
} GricMilkStreamGuard;

/**
 * gric_milk_stream_ysize() - Safely resolve 1D/2D/3D stream height.
 * @img: Connected ImageStreamIO image structure.
 *
 * Return: Stream height along axis 1, or 1 for 1D streams.
 */
static inline uint64_t gric_milk_stream_ysize(
    const IMAGE *img)
{
    if (img->md[0].naxis >= 2 && img->md[0].size[1] > 0)
    {
        return (uint64_t)img->md[0].size[1];
    }
    return 1ULL;
}

/**
 * gric_milk_guard_init() - Record initial input stream dimensions and datatype.
 * @guard:         Output guard structure to initialize.
 * @img:           Connected ImageStreamIO input stream.
 * @expected_ndim: Expected elements per 2D slice (xsize * ysize).
 *
 * Return: 0 on valid stream metadata, non-zero on invalid datatype or empty dimension.
 */
static inline errno_t gric_milk_guard_init(
    GricMilkStreamGuard *guard,
    const IMAGE         *img,
    uint64_t             expected_ndim)
{
    uint8_t dt = (uint8_t)img->md[0].datatype;
    int esz = ImageStreamIO_typesize(dt);
    if (esz <= 0 || expected_ndim == 0 || img->array.raw == NULL)
    {
        return 1;
    }

    guard->ndim = expected_ndim;
    guard->initial_cnt0 = __atomic_load_n(&img->md[0].cnt0, __ATOMIC_ACQUIRE);
    guard->last_cnt0 = 0;
    guard->elem_size = esz;
    guard->datatype = dt;
    guard->has_last_cnt0 = 0;
    return 0;
}

/**
 * gric_milk_wait_write_clear() - Spin briefly until producer clears md[0].write.
 * @img: Input ImageStreamIO stream.
 *
 * Return: 0 once md[0].write == 0, non-zero if producer remains mid-write.
 */
static inline int gric_milk_wait_write_clear(
    const IMAGE *img)
{
    for (int spin = 0; spin < 2000; spin++)
    {
        if (__atomic_load_n(&img->md[0].write, __ATOMIC_ACQUIRE) == 0)
        {
            return 0;
        }
#if defined(__x86_64__) || defined(__i386__)
        __builtin_ia32_pause();
#endif
    }
    return (__atomic_load_n(&img->md[0].write, __ATOMIC_ACQUIRE) == 0) ? 0 : 1;
}

/**
 * gric_milk_drain_semaphores() - Drain queued triggers when frame dropping is enabled.
 * @img:         Input ImageStreamIO stream.
 * @processinfo: Active ProcessInfo handle (may be NULL).
 */
static inline void gric_milk_drain_semaphores(
    IMAGE             *img,
    const PROCESSINFO *processinfo)
{
    if (img->md[0].shared == 0 || img->md[0].sem <= 0)
    {
        return;
    }

    int sem_idx = 0;
    if (processinfo != NULL && processinfo->triggersem >= 0 &&
        processinfo->triggersem < img->md[0].sem)
    {
        sem_idx = processinfo->triggersem;
    }

    while (ImageStreamIO_semtrywait(img, sem_idx) == 0)
    {
        /* Advance to most recently posted frame */
    }
}

/**
 * gric_milk_prepare_frame() - Validate live stream remap, drop backlog, and resolve slice.
 * @guard:            Stream guard initialized at loop startup.
 * @img:              Input ImageStreamIO stream.
 * @processinfo:      Active ProcessInfo handle (may be NULL).
 * @allow_frame_drop: Non-zero to drain queued semaphores and process latest cnt0.
 * @out_raw_slice:    Output pointer to current frame slice data.
 * @out_slice_idx:    Output validated circular buffer slice index.
 * @out_cnt0:         Output current cnt0 frame counter.
 *
 * Return: 1 when ready to process, 0 to skip duplicate/torn wakeup, -1 on remap error.
 */
static inline int gric_milk_prepare_frame(
    GricMilkStreamGuard *guard,
    IMAGE               *img,
    const PROCESSINFO   *processinfo,
    uint64_t             allow_frame_drop,
    const void         **out_raw_slice,
    uint32_t            *out_slice_idx,
    uint64_t            *out_cnt0)
{
    if (allow_frame_drop != 0)
    {
        gric_milk_drain_semaphores(img, processinfo);
    }

    uint8_t cur_dt = (uint8_t)img->md[0].datatype;
    int cur_esz = ImageStreamIO_typesize(cur_dt);
    uint64_t cur_dim = (uint64_t)img->md[0].size[0] * gric_milk_stream_ysize(img);
    if (cur_dt != guard->datatype || cur_esz != guard->elem_size ||
        cur_dim != guard->ndim || img->array.raw == NULL)
    {
        fprintf(stderr,
                "Error: Stream '%s' remapped incompatibly (dim=%llu dt=%u, expected %llu/%u)\n",
                img->md[0].name, (unsigned long long)cur_dim, (unsigned)cur_dt,
                (unsigned long long)guard->ndim, (unsigned)guard->datatype);
        return -1;
    }

    if (img->md[0].shared != 0 && gric_milk_wait_write_clear(img) != 0)
    {
        return 0;
    }

    uint64_t cnt0 = __atomic_load_n(&img->md[0].cnt0, __ATOMIC_ACQUIRE);
    if (img->md[0].shared != 0 && guard->has_last_cnt0 && cnt0 == guard->last_cnt0)
    {
        return 0;
    }

    uint32_t slice_idx = 0;
    if (img->md[0].naxis == 3 && img->md[0].size[2] > 1)
    {
        uint64_t raw_cnt1 = __atomic_load_n(&img->md[0].cnt1, __ATOMIC_ACQUIRE);
        uint32_t depth = img->md[0].size[2];
        slice_idx = (raw_cnt1 < (uint64_t)depth) ? (uint32_t)raw_cnt1
                                                 : (uint32_t)(raw_cnt1 % (uint64_t)depth);
    }

    guard->last_cnt0 = cnt0;
    guard->has_last_cnt0 = 1;
    *out_slice_idx = slice_idx;
    *out_cnt0 = cnt0;
    *out_raw_slice = (const char *)img->array.raw +
                     ((size_t)slice_idx * (size_t)guard->ndim * (size_t)guard->elem_size);
    return 1;
}

/**
 * gric_milk_compute_lag() - Compute stream lag relative to initial_cnt0.
 * @guard:            Stream guard tracking initial_cnt0.
 * @img:              Input ImageStreamIO stream.
 * @frames_processed: Number of frames processed in this session.
 *
 * Return: Non-negative frame lag count.
 */
static inline long gric_milk_compute_lag(
    const GricMilkStreamGuard *guard,
    const IMAGE               *img,
    uint64_t                   frames_processed)
{
    uint64_t cur_cnt0 = __atomic_load_n(&img->md[0].cnt0, __ATOMIC_ACQUIRE);
    uint64_t produced = (cur_cnt0 >= guard->initial_cnt0)
                            ? (cur_cnt0 - guard->initial_cnt0)
                            : 0;
    return (produced > frames_processed) ? (long)(produced - frames_processed) : 0L;
}

/**
 * gric_milk_write_slice_idx() - Query validated ring-buffer write slice index.
 * @img: Input ImageStreamIO stream.
 *
 * Return: Validated write slice index in [0, size[2] - 1], or 0 for 1D/2D streams.
 */
static inline long gric_milk_write_slice_idx(
    const IMAGE *img)
{
    if (img->md[0].naxis == 3 && img->md[0].size[2] > 1)
    {
        uint64_t raw_cnt1 = __atomic_load_n(&img->md[0].cnt1, __ATOMIC_ACQUIRE);
        uint32_t depth = img->md[0].size[2];
        return (raw_cnt1 < (uint64_t)depth) ? (long)raw_cnt1
                                            : (long)(raw_cnt1 % (uint64_t)depth);
    }
    return 0L;
}

/**
 * gric_milk_setup_cli_loop() - Bind CLI ProcessInfo trigger stream and loop limits.
 * @processinfo: Active ProcessInfo handle (may be NULL).
 * @fps:         Active local/shared FPS handle (dcfpsptr, may be NULL).
 * @cmdsettings: Active CLI command settings.
 * @in_img:      Connected input ImageStreamIO stream.
 * @stream_name: Input stream name.
 * @max_frames:  Configured .max_frames parameter (0 = unbounded).
 */
static inline void gric_milk_setup_cli_loop(
    PROCESSINFO *processinfo,
    FPS         *fps,
    CMDSETTINGS *cmdsettings,
    IMAGE       *in_img,
    const char  *stream_name,
    uint64_t     max_frames)
{
    if (processinfo == NULL || cmdsettings == NULL || in_img == NULL)
    {
        return;
    }

    int tmode = cmdsettings->triggermode;
    int sem_req = cmdsettings->semindexrequested;
    if (in_img->md[0].shared != 0 && tmode == PROCESSINFO_TRIGGERMODE_IMMEDIATE)
    {
        tmode = (in_img->md[0].sem > 0) ? PROCESSINFO_TRIGGERMODE_SEMAPHORE
                                        : PROCESSINFO_TRIGGERMODE_CNT0;
        sem_req = -1;
    }

    long loop_max = processinfo->loopcntMax;
    if (in_img->md[0].shared != 0 && loop_max == 1 && max_frames != 1)
    {
        loop_max = -1;
    }

    cmdsettings->triggermode = tmode;
    cmdsettings->procinfo_loopcntMax = loop_max;
    processinfo->triggermode = tmode;
    processinfo->loopcntMax = loop_max;
    strncpy(processinfo->triggerstreamname, stream_name,
            sizeof(processinfo->triggerstreamname) - 1);
    processinfo->triggerstreamname[sizeof(processinfo->triggerstreamname) - 1] = '\0';

    if (fps != NULL)
    {
        fps->cmdset.triggermode = tmode;
        fps->cmdset.procinfo_loopcntMax = loop_max;
        if (fps->cmdset.triggermodeptr != NULL)
        {
            *fps->cmdset.triggermodeptr = tmode;
        }
        if (fps->cmdset.procinfo_loopcntMax_ptr != NULL)
        {
            *fps->cmdset.procinfo_loopcntMax_ptr = loop_max;
        }
    }

    processinfo_waitoninputstream_init(processinfo, in_img, tmode, sem_req);
}

#endif /* GRIC_MILK_STREAM_H */
