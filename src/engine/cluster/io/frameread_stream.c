/**
 * @file frameread_stream.c
 * @brief ImageStreamIO format reader implementation.
 */

#define _POSIX_C_SOURCE 200809L
#include "frameread_internal.h"

#ifdef USE_IMAGESTREAMIO
#include <ImageStreamIO/ImageStreamIO.h>
#include <ImageStreamIO/ImageStruct.h>
#include <errno.h>
#include <limits.h>
#include <semaphore.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define _DATATYPE_UINT8  1
#define _DATATYPE_INT8   2
#define _DATATYPE_UINT16 3
#define _DATATYPE_INT16  4
#define _DATATYPE_UINT32 5
#define _DATATYPE_INT32  6
#define _DATATYPE_UINT64 7
#define _DATATYPE_INT64  8
#define _DATATYPE_FLOAT  9
#define _DATATYPE_DOUBLE 10

int stream_can_borrow = 0;
static int stream_sem_idx = -1;

#define STREAM_COPY_TYPED(SRC_TYPE, FIELD)                                      \
    do                                                                          \
    {                                                                           \
        const SRC_TYPE *sptr = ((const SRC_TYPE *)stream_image.array.FIELD) +   \
                               offset;                                          \
        if (frame_struct->is_double)                                            \
        {                                                                       \
            double *dptr = (double *)frame_struct->data;                        \
            for (long ii = 0; ii < nelements; ii++)                             \
            {                                                                   \
                dptr[ii] = (double)sptr[ii];                                    \
            }                                                                   \
        }                                                                       \
        else                                                                    \
        {                                                                       \
            float *fptr = (float *)frame_struct->data;                          \
            for (long ii = 0; ii < nelements; ii++)                             \
            {                                                                   \
                fptr[ii] = (float)sptr[ii];                                     \
            }                                                                   \
        }                                                                       \
    } while (0)

/**
 * copy_stream_slice() - Copy or convert one SHM slice into @frame_struct->data.
 */
static int copy_stream_slice(
    Frame *frame_struct,
    int    dtype,
    long   offset,
    long   nelements)
{
    if (dtype == _DATATYPE_FLOAT && !frame_struct->is_double)
    {
        memcpy(frame_struct->data, ((const float *)stream_image.array.F) + offset,
               (size_t)nelements * sizeof(float));
        return 0;
    }
    if (dtype == _DATATYPE_DOUBLE && frame_struct->is_double)
    {
        memcpy(frame_struct->data, ((const double *)stream_image.array.D) + offset,
               (size_t)nelements * sizeof(double));
        return 0;
    }

    switch (dtype)
    {
    case _DATATYPE_FLOAT:
        STREAM_COPY_TYPED(float, F);
        break;
    case _DATATYPE_DOUBLE:
        STREAM_COPY_TYPED(double, D);
        break;
    case _DATATYPE_UINT8:
        STREAM_COPY_TYPED(uint8_t, UI8);
        break;
    case _DATATYPE_UINT16:
        STREAM_COPY_TYPED(uint16_t, UI16);
        break;
    case _DATATYPE_INT16:
        STREAM_COPY_TYPED(int16_t, SI16);
        break;
    case _DATATYPE_UINT32:
        STREAM_COPY_TYPED(uint32_t, UI32);
        break;
    case _DATATYPE_INT32:
        STREAM_COPY_TYPED(int32_t, SI32);
        break;
    default:
        fprintf(stderr, "Unsupported stream datatype: %d\n", dtype);
        return -1;
    }
    return 0;
}

/**
 * wait_for_stream_frame() - Block up to 1s until md[0].cnt0 advances past last_cnt0.
 */
static int wait_for_stream_frame(void)
{
    int has_sem = (stream_image.md[0].sem > 0 && stream_sem_idx >= 0 &&
                   stream_image.semptr != NULL &&
                   stream_image.semptr[stream_sem_idx] != NULL);
    struct timespec poll_start;
    clock_gettime(CLOCK_MONOTONIC, &poll_start);

    while (stream_image.md[0].cnt0 <= last_cnt0)
    {
        if (has_sem)
        {
            while (sem_trywait(stream_image.semptr[stream_sem_idx]) == 0)
            {
            }
            if (stream_image.md[0].cnt0 > last_cnt0)
            {
                break;
            }

            struct timespec t0;
            struct timespec t1;
            struct timespec ts;
            clock_gettime(CLOCK_MONOTONIC, &t0);
            clock_gettime(CLOCK_REALTIME, &ts);
            ts.tv_sec += 1;

            int ret = sem_timedwait(stream_image.semptr[stream_sem_idx], &ts);
            clock_gettime(CLOCK_MONOTONIC, &t1);
            cumulative_wait_time_sec += (t1.tv_sec - t0.tv_sec) +
                                        (t1.tv_nsec - t0.tv_nsec) / 1e9;

            if (ret == -1)
            {
                if (errno == ETIMEDOUT)
                {
                    fprintf(stderr, "Stream timeout (1s). Ending.\n");
                    return -1;
                }
                if (errno == EINTR)
                {
                    continue;
                }
                perror("sem_timedwait");
                return -1;
            }
        }
        else
        {
            struct timespec req = {0, 1000000L};
            struct timespec now;
            nanosleep(&req, NULL);
            clock_gettime(CLOCK_MONOTONIC, &now);
            double waited = (now.tv_sec - poll_start.tv_sec) +
                            (now.tv_nsec - poll_start.tv_nsec) / 1e9;
            if (waited >= 1.0 && stream_image.md[0].cnt0 <= last_cnt0)
            {
                cumulative_wait_time_sec += waited;
                fprintf(stderr, "Stream timeout (1s, polling). Ending.\n");
                return -1;
            }
        }
    }
    return 0;
}

/**
 * init_stream() - Initialize the ImageStreamIO shared memory frame reader.
 * @stream_name: Name of the shared memory stream to connect to.
 *
 * Return: 0 on success, or -1 on failure.
 */
int init_stream(
    char *stream_name)
{
    if (ImageStreamIO_read_sharedmem_image_toIMAGE(stream_name, &stream_image) != 0)
    {
        fprintf(stderr, "Error connecting to stream %s\n", stream_name);
        return -1;
    }

    frame_width = stream_image.md[0].size[0];
    frame_height = (stream_image.md[0].naxis >= 2) ? stream_image.md[0].size[1] : 1;

    if (stream_image.md[0].naxis > 2)
    {
        stream_depth = stream_image.md[0].size[2];
        is_3d = 1;
        if (stream_depth <= 0 || stream_image.md[0].cnt1 >= (uint64_t)stream_depth)
        {
            fprintf(stderr, "Error: Invalid 3D stream geometry (depth=%ld, cnt1=%lu)\n",
                    stream_depth, (unsigned long)stream_image.md[0].cnt1);
            ImageStreamIO_closeIm(&stream_image);
            return -1;
        }
    }
    else
    {
        stream_depth = 1;
        is_3d = 0;
    }

    stream_sem_idx = -1;
    if (stream_image.md[0].sem > 0 && stream_image.semptr != NULL)
    {
        int idx = ImageStreamIO_getsemwaitindex(&stream_image, 0);
        if (idx >= 0 && idx < (int)stream_image.md[0].sem && stream_image.semptr[idx] != NULL)
        {
            stream_sem_idx = idx;
        }
    }

    num_frames = LONG_MAX;
    is_stream_mode = 1;

    last_cnt0 = stream_image.md[0].cnt0;
    current_read_slice = is_3d ? (long)stream_image.md[0].cnt1 : 0;
    current_write_slice = current_read_slice;
    first_stream_frame = 1;
    stream_read_counter = 0;

    int dtype = stream_image.md[0].datatype;
    if (is_3d && stream_depth > 1 &&
        ((dtype == _DATATYPE_FLOAT && !frameread_use_double) ||
         (dtype == _DATATYPE_DOUBLE && frameread_use_double)))
    {
        stream_can_borrow = 1;
    }
    else
    {
        stream_can_borrow = 0;
    }

    printf("Connected to stream %s (%ld x %ld x %ld)\n", stream_name, frame_width,
           frame_height, stream_depth);

    return 0;
}

/**
 * getframe_stream() - Retrieve a frame from the shared memory stream.
 * @frame_struct: Pointer to the Frame struct to populate.
 * @index:        Zero-based index of the frame to retrieve.
 *
 * Return: 0 on success, or -1 on failure.
 */
int getframe_stream(
    Frame *frame_struct,
    long   index)
{
    long nelements = frame_width * frame_height;

    if (index != stream_read_counter)
    {
        return -1;
    }

    if (cnt2sync_enabled)
    {
        stream_image.md[0].cnt2++;
    }

    if (wait_for_stream_frame() != 0)
    {
        return -1;
    }

    last_cnt0++;
    stream_read_counter++;

    frame_struct->cnt0 = stream_image.md[0].cnt0;
    frame_struct->atime = stream_image.md[0].atime;

    if (is_3d)
    {
        current_read_slice = (current_read_slice + 1) % stream_depth;
    }
    else
    {
        current_read_slice = 0;
    }

    {
        uint64_t actual_stream_cnt0 = stream_image.md[0].cnt0;
        uint64_t raw_cnt1 = stream_image.md[0].cnt1;
        if (is_3d)
        {
            if (raw_cnt1 >= (uint64_t)stream_depth)
            {
                fprintf(stderr, "\nError: Invalid 3D stream cnt1 (%lu >= %ld).\n",
                        (unsigned long)raw_cnt1, stream_depth);
                return -1;
            }
            long lag = (long)(actual_stream_cnt0 - last_cnt0);
            if (lag >= stream_depth)
            {
                fprintf(stderr,
                        "\nError: Circular buffer overrun. Lag (%ld) exceeds depth (%ld). "
                        "Stopping.\n", lag, stream_depth);
                return -1;
            }
        }
        current_write_slice = is_3d ? (long)raw_cnt1 : 0;
    }

    long offset = current_read_slice * nelements;
    int dtype = stream_image.md[0].datatype;

    if (stream_can_borrow)
    {
        if (dtype == _DATATYPE_FLOAT)
        {
            frame_struct->data = ((float *)stream_image.array.F) + offset;
        }
        else
        {
            frame_struct->data = ((double *)stream_image.array.D) + offset;
        }
        frame_struct->is_mmap = 1;
        return 0;
    }

    return copy_stream_slice(frame_struct, dtype, offset, nelements);
}

/**
 * close_stream() - Close resources associated with the ImageStreamIO frame reader.
 */
void close_stream(void)
{
    if (is_stream_mode)
    {
        if (stream_sem_idx >= 0 && stream_image.semReadPID != NULL &&
            stream_image.md != NULL && stream_sem_idx < (int)stream_image.md[0].sem)
        {
            stream_image.semReadPID[stream_sem_idx] = 0;
        }
        ImageStreamIO_closeIm(&stream_image);
    }
    stream_sem_idx = -1;
    is_stream_mode = 0;
    stream_can_borrow = 0;
}

/**
 * reset_stream() - Reset the ImageStreamIO frame reader.
 */
void reset_stream(void)
{
    /* Stream mode is real-time and doesn't support rewinding */
}

#endif // USE_IMAGESTREAMIO
