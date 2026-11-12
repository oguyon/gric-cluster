/**
 * @file knn_loader.c
 * @brief Loader for Pass 1 clustering artifacts into KnnModel resident structure.
 *
 * Implements disk artifact loading, format parsing, and in-memory model population.
 * Functions in this file load binary and ASCII cluster membership tables, memory-map or
 * load anchor coordinate arrays, recover anchor vectors from raw dataset files when needed,
 * calculate per-frame anchor radii, and load precomputed k-NN reference graphs.
 */

#define _POSIX_C_SOURCE 200809L
#include "knn_loader.h"
#include "knn_parser.h"
#include "knn_cache.h"
#include "knn_reader.h"
#include "knn_tree.h"
#include "gric_bin_io.h"
#include "gric_hash.h"
#include "framedistance.h"
#include <ctype.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef USE_CFITSIO
#include <fitsio.h>
#endif

#ifdef USE_CUDA
#include "knn_cuda_ivf.h"
#endif

/**
 * check_is_fits() - Check if filename has a FITS extension.
 * @filename: Path to the input dataset.
 *
 * Return: 1 if FITS, 0 otherwise.
 */
static int check_is_fits(
    const char *filename)
{
    if (filename == NULL)
    {
        return 0;
    }

    size_t len = strlen(filename);
    if (len >= 5 && strcasecmp(filename + len - 5, ".fits") == 0)
    {
        return 1;
    }
    if (len >= 8 && strcasecmp(filename + len - 8, ".fits.gz") == 0)
    {
        return 1;
    }

    return 0;
}

/**
 * calc_euclidean_dist() - Euclidean distance between two coordinate vectors
 * @a:         First vector.
 * @b:         Second vector.
 * @n:         Vector length in elements.
 * @is_double: 1 for double precision, 0 for single-precision float.
 *
 * Return: Euclidean L2 distance.
 */
static inline double calc_euclidean_dist(
    const void *restrict a,
    const void *restrict b,
    long                 n,
    int                  is_double)
{
    if (is_double)
    {
        return framedist_double((const double *)a, (const double *)b, n);
    }
    return framedist_float((const float *)a, (const float *)b, n);
}

/**
 * reconstruct_anchors_from_input() - Recover anchor coordinate vectors from dataset file
 * @input_data_path: Path to dataset file (FITS or binary/ASCII).
 * @model:           Pointer to KnnModel with loaded cluster membership.
 *
 * When precomputed anchors.bin is not present, reads each cluster's representative
 * anchor frame directly from the original dataset file by seeking to its representative
 * index. Supports FITS cubes and ASCII/binary datasets.
 *
 * Return: 0 on success, or -1 on failure.
 */
static int reconstruct_anchors_from_input(
    const char *input_data_path,
    KnnModel   *model)
{
#ifdef USE_CFITSIO
    if (model->is_fits_input)
    {
        int status = 0;
        fitsfile *fptr = NULL;
        fits_open_file(&fptr, input_data_path, READONLY, &status);
        if (status == 0 && fptr != NULL)
        {
            int bitpix = 0, naxis = 0;
            long naxes[3] = {0, 0, 0};
            fits_get_img_param(fptr, 3, &bitpix, &naxis, naxes, &status);
            if (status == 0 && naxis >= 2)
            {
                model->frame_width = naxes[0];
                model->frame_height = naxes[1];
                model->frame_elements = model->frame_width * model->frame_height;
                size_t elem_size = model->is_double ? sizeof(double) : sizeof(float);
                int dtype = model->is_double ? TDOUBLE : TFLOAT;
                for (int c = 0; c < model->num_clusters; c++)
                {
                    model->clusters[c].anchor_data =
                        malloc((size_t)model->frame_elements * elem_size);
                    if (model->clusters[c].anchor_data == NULL)
                    {
                        fits_close_file(fptr, &status);
                        return -1;
                    }
                    long f_anchor = (model->clusters[c].num_members > 0) ?
                                    (long)model->clusters[c].members[0].frame_id : 0;
                    if (f_anchor < 0 || (naxis >= 3 && naxes[2] > 0 && f_anchor >= naxes[2]))
                    {
                        f_anchor = 0;
                    }
                    long fpixel[3] = {1, 1, f_anchor + 1};
                    fits_read_pix(fptr, dtype, fpixel, model->frame_elements, NULL,
                                  model->clusters[c].anchor_data, NULL, &status);
                }
                fits_close_file(fptr, &status);
                return (status == 0) ? 0 : -1;
            }
            fits_close_file(fptr, &status);
        }
    }
#endif // USE_CFITSIO
    if (model->total_dataset_frames <= 0)
    {
        return -1;
    }
    FILE *f = fopen(input_data_path, "r");
    if (f == NULL)
    {
        return -1;
    }
    char line_buf[65536];
    long elements_detected = 0;
    while (fgets(line_buf, sizeof(line_buf), f) != NULL)
    {
        if (line_buf[0] == '#' || line_buf[0] == '\n' || line_buf[0] == '\0')
        {
            continue;
        }
        char *ptr = line_buf;
        while (*ptr != '\0')
        {
            while (isspace((unsigned char)*ptr))
            {
                ptr++;
            }
            if (*ptr == '\0')
            {
                break;
            }
            elements_detected++;
            while (*ptr != '\0' && !isspace((unsigned char)*ptr))
            {
                ptr++;
            }
        } // while (*ptr != '\0')
        break;
    } // while detecting dimension
    if (elements_detected <= 0)
    {
        fclose(f);
        return -1;
    }
    model->frame_width = elements_detected;
    model->frame_height = 1;
    model->frame_elements = elements_detected;
    rewind(f);
    uint64_t *offsets = (uint64_t *)calloc((size_t)model->total_dataset_frames, sizeof(uint64_t));
    if (offsets == NULL)
    {
        fclose(f);
        return -1;
    }
    long frame_idx = 0;
    off_t cur_offset = ftello(f);
    while (frame_idx < model->total_dataset_frames && fgets(line_buf, sizeof(line_buf), f) != NULL)
    {
        if (line_buf[0] != '#' && line_buf[0] != '\n' && line_buf[0] != '\0')
        {
            offsets[frame_idx++] = (uint64_t)cur_offset;
        }
        cur_offset = ftello(f);
    }
    size_t elem_size = model->is_double ? sizeof(double) : sizeof(float);
    for (int c = 0; c < model->num_clusters; c++)
    {
        model->clusters[c].anchor_data = malloc((size_t)model->frame_elements * elem_size);
        if (model->clusters[c].anchor_data == NULL)
        {
            free(offsets);
            fclose(f);
            return -1;
        }
        long f_anchor = (model->clusters[c].num_members > 0) ?
                        (long)model->clusters[c].members[0].frame_id : 0;
        if (f_anchor < 0 || f_anchor >= model->total_dataset_frames || f_anchor >= frame_idx)
        {
            f_anchor = 0;
        }
        fseeko(f, (off_t)offsets[f_anchor], SEEK_SET);
        if (model->is_double)
        {
            double *dptr = (double *)model->clusters[c].anchor_data;
            for (long k = 0; k < model->frame_elements; k++)
            {
                if (fscanf(f, "%lf", &dptr[k]) != 1)
                {
                    dptr[k] = 0.0;
                }
            }
        }
        else
        {
            float *fptr = (float *)model->clusters[c].anchor_data;
            for (long k = 0; k < model->frame_elements; k++)
            {
                if (fscanf(f, "%f", &fptr[k]) != 1)
                {
                    fptr[k] = 0.0f;
                }
            }
        }
    } // for (int c = 0; ...)
    free(offsets);
    fclose(f);
    return 0;
}

/**
 * load_anchors() - Load cluster anchor vectors from directory or fallback to dataset
 * @cluster_dir:     Directory containing Pass 1 outputs.
 * @input_data_path: Original dataset path.
 * @model:           Pointer to KnnModel to populate with anchor vectors.
 *
 * Attempts to load precomputed binary anchor vectors from anchors.bin. If not found or
 * invalid, falls back to ASCII anchors.txt. If no anchor file exists, reconstructs
 * anchors directly from the raw dataset frames via reconstruct_anchors_from_input().
 *
 * Return: 0 on success, or -1 on error.
 */
static int load_anchors(
    const char *cluster_dir,
    const char *input_data_path,
    KnnModel   *model)
{
    int M = model->num_clusters;
    char path[2048];

    // Try binary anchors.bin first
    snprintf(path, sizeof(path), "%s/anchors.bin", cluster_dir);
    FILE *a_bin = fopen(path, "rb");
    if (a_bin != NULL)
    {
        gric_bin_header_t hdr;
        char *comment = NULL;
        if (gric_bin_read_header(a_bin, &hdr, &comment) == 0)
        {
            model->frame_width = (hdr.ndim > 1) ? (long)hdr.dims[1] : 1;
            model->frame_height = 1;
            model->frame_elements = model->frame_width * model->frame_height;

            size_t total_elements = (size_t)M * (size_t)model->frame_elements;
            int ok = 1;

            if (!model->is_double && hdr.data_type == GRIC_BIN_DTYPE_FLOAT32)
            {
                size_t exp_bytes = hdr.header_bytes + total_elements * sizeof(float);
                int fd_a = fileno(a_bin);
                struct stat st_a;
                void *a_mmap = MAP_FAILED;

                if (fd_a >= 0 && fstat(fd_a, &st_a) == 0 && (size_t)st_a.st_size >= exp_bytes)
                {
                    a_mmap = mmap(NULL, (size_t)st_a.st_size, PROT_READ, MAP_SHARED, fd_a, 0);
                    if (a_mmap != MAP_FAILED)
                    {
                        posix_madvise(a_mmap, (size_t)st_a.st_size, POSIX_MADV_WILLNEED);
                        model->anchor_mmap_addr = a_mmap;
                        model->anchor_mmap_size = (size_t)st_a.st_size;
                        model->anchor_matrix = (char *)a_mmap + hdr.header_bytes;
                    }
                }

                if (model->anchor_matrix == NULL)
                {
                    model->anchor_matrix = malloc(total_elements * sizeof(float));
                    if (model->anchor_matrix == NULL ||
                        fread(model->anchor_matrix, sizeof(float), total_elements, a_bin) !=
                        total_elements)
                    {
                        ok = 0;
                    }
                }

                if (ok)
                {
                    float *base = (float *)model->anchor_matrix;
                    for (int c = 0; c < M; c++)
                    {
                        model->clusters[c].anchor_data =
                            base + (size_t)c * (size_t)model->frame_elements;
                    }
                }
            }
            else if (model->is_double && hdr.data_type == GRIC_BIN_DTYPE_FLOAT64)
            {
                size_t exp_bytes = hdr.header_bytes + total_elements * sizeof(double);
                int fd_a = fileno(a_bin);
                struct stat st_a;
                void *a_mmap = MAP_FAILED;

                if (fd_a >= 0 && fstat(fd_a, &st_a) == 0 && (size_t)st_a.st_size >= exp_bytes)
                {
                    a_mmap = mmap(NULL, (size_t)st_a.st_size, PROT_READ, MAP_SHARED, fd_a, 0);
                    if (a_mmap != MAP_FAILED)
                    {
                        posix_madvise(a_mmap, (size_t)st_a.st_size, POSIX_MADV_WILLNEED);
                        model->anchor_mmap_addr = a_mmap;
                        model->anchor_mmap_size = (size_t)st_a.st_size;
                        model->anchor_matrix = (char *)a_mmap + hdr.header_bytes;
                    }
                }

                if (model->anchor_matrix == NULL)
                {
                    model->anchor_matrix = malloc(total_elements * sizeof(double));
                    if (model->anchor_matrix == NULL ||
                        fread(model->anchor_matrix, sizeof(double), total_elements, a_bin) !=
                        total_elements)
                    {
                        ok = 0;
                    }
                }

                if (ok)
                {
                    double *base = (double *)model->anchor_matrix;
                    for (int c = 0; c < M; c++)
                    {
                        model->clusters[c].anchor_data =
                            base + (size_t)c * (size_t)model->frame_elements;
                    }
                }
            }
            else if (hdr.data_type == GRIC_BIN_DTYPE_FLOAT32)
            {
                /* File is float32, model requested double */
                model->anchor_matrix = malloc(total_elements * sizeof(double));
                float *fbuf = (float *)malloc(total_elements * sizeof(float));
                if (model->anchor_matrix != NULL && fbuf != NULL &&
                    fread(fbuf, sizeof(float), total_elements, a_bin) == total_elements)
                {
                    double *base = (double *)model->anchor_matrix;
                    for (size_t k = 0; k < total_elements; k++)
                    {
                        base[k] = (double)fbuf[k];
                    }
                    for (int c = 0; c < M; c++)
                    {
                        model->clusters[c].anchor_data =
                            base + (size_t)c * (size_t)model->frame_elements;
                    }
                }
                else
                {
                    ok = 0;
                }
                if (fbuf != NULL)
                {
                    free(fbuf);
                }
            }
            else
            {
                /* File is float64, model requested float32 */
                model->anchor_matrix = malloc(total_elements * sizeof(float));
                double *dbuf = (double *)malloc(total_elements * sizeof(double));
                if (model->anchor_matrix != NULL && dbuf != NULL &&
                    fread(dbuf, sizeof(double), total_elements, a_bin) == total_elements)
                {
                    float *base = (float *)model->anchor_matrix;
                    for (size_t k = 0; k < total_elements; k++)
                    {
                        base[k] = (float)dbuf[k];
                    }
                    for (int c = 0; c < M; c++)
                    {
                        model->clusters[c].anchor_data =
                            base + (size_t)c * (size_t)model->frame_elements;
                    }
                }
                else
                {
                    ok = 0;
                }
                if (dbuf != NULL)
                {
                    free(dbuf);
                }
            }

            if (!ok && model->anchor_matrix != NULL)
            {
                if (model->anchor_mmap_addr != NULL)
                {
                    munmap(model->anchor_mmap_addr, model->anchor_mmap_size);
                    model->anchor_mmap_addr = NULL;
                    model->anchor_mmap_size = 0;
                }
                else
                {
                    free(model->anchor_matrix);
                }
                model->anchor_matrix = NULL;
            }

            if (comment != NULL) free(comment);
            fclose(a_bin);
            if (ok) return 0;
        }
        if (comment != NULL) free(comment);
        fclose(a_bin);
    }

    // Try FITS second
    snprintf(path, sizeof(path), "%s/anchors.fits", cluster_dir);

#ifdef USE_CFITSIO
    int status = 0;
    fitsfile *fptr = NULL;
    fits_open_file(&fptr, path, READONLY, &status);
    if (status == 0 && fptr != NULL)
    {
        int bitpix = 0;
        int naxis = 0;
        long naxes[3] = {0, 0, 0};
        fits_get_img_param(fptr, 3, &bitpix, &naxis, naxes, &status);

        if (status == 0 && naxis >= 2)
        {
            model->frame_width = naxes[0];
            model->frame_height = naxes[1];
            model->frame_elements = model->frame_width * model->frame_height;

            size_t elem_size = model->is_double ? sizeof(double) : sizeof(float);
            model->anchor_matrix =
                malloc((size_t)M * (size_t)model->frame_elements * elem_size);
            if (model->anchor_matrix == NULL)
            {
                fits_close_file(fptr, &status);
                return -1;
            }

            char *base = (char *)model->anchor_matrix;
            int dtype = model->is_double ? TDOUBLE : TFLOAT;
            for (int c = 0; c < M; c++)
            {
                model->clusters[c].anchor_data =
                    base + (size_t)c * (size_t)model->frame_elements * elem_size;

                long fpixel[3] = {1, 1, c + 1};
                fits_read_pix(fptr, dtype, fpixel, model->frame_elements, NULL,
                              model->clusters[c].anchor_data, NULL, &status);
            } // for (int c = 0; ...)

            fits_close_file(fptr, &status);
            return 0;
        } // if (status == 0)

        fits_close_file(fptr, &status);
    }
#endif // USE_CFITSIO

    // Try anchors.txt
    snprintf(path, sizeof(path), "%s/anchors.txt", cluster_dir);
    FILE *f = fopen(path, "r");
    if (f != NULL)
    {
        char line_buf[65536];
        long elements_detected = 0;

        if (fgets(line_buf, sizeof(line_buf), f) != NULL)
        {
            char *ptr = line_buf;
            while (*ptr != '\0')
            {
                while (isspace((unsigned char)*ptr))
                {
                    ptr++;
                }
                if (*ptr == '\0')
                {
                    break;
                }
                elements_detected++;
                while (*ptr != '\0' && !isspace((unsigned char)*ptr))
                {
                    ptr++;
                }
            }
        }

        if (elements_detected > 0)
        {
            model->frame_width = elements_detected;
            model->frame_height = 1;
            model->frame_elements = elements_detected;
            rewind(f);

            setvbuf(f, NULL, _IOFBF, 65536);
            size_t elem_size = model->is_double ? sizeof(double) : sizeof(float);
            model->anchor_matrix =
                malloc((size_t)M * (size_t)model->frame_elements * elem_size);
            if (model->anchor_matrix == NULL)
            {
                fclose(f);
                return -1;
            }

            char  *base = (char *)model->anchor_matrix;
            char  *line = NULL;
            size_t line_cap = 0;

            for (int c = 0; c < M; c++)
            {
                void *anchor_dest =
                    base + (size_t)c * (size_t)model->frame_elements * elem_size;
                model->clusters[c].anchor_data = anchor_dest;

                if (getline(&line, &line_cap, f) > 0)
                {
                    char *ptr = line;
                    if (model->is_double)
                    {
                        double *dptr = (double *)anchor_dest;
                        for (long k = 0; k < model->frame_elements; k++)
                        {
                            while (*ptr != '\0' && isspace((unsigned char)*ptr))
                            {
                                ptr++;
                            }
                            if (*ptr == '\0')
                            {
                                dptr[k] = 0.0;
                                continue;
                            }
                            char *endptr = NULL;
                            dptr[k] = strtod(ptr, &endptr);
                            ptr = (endptr != ptr) ? endptr : ptr + 1;
                        }
                    }
                    else
                    {
                        float *fptr = (float *)anchor_dest;
                        for (long k = 0; k < model->frame_elements; k++)
                        {
                            while (*ptr != '\0' && isspace((unsigned char)*ptr))
                            {
                                ptr++;
                            }
                            if (*ptr == '\0')
                            {
                                fptr[k] = 0.0f;
                                continue;
                            }
                            char *endptr = NULL;
                            fptr[k] = strtof(ptr, &endptr);
                            ptr = (endptr != ptr) ? endptr : ptr + 1;
                        }
                    }
                }
            } // for (int c = 0; ...)

            if (line != NULL)
            {
                free(line);
            }
            fclose(f);
            return 0;
        }
        fclose(f);
    } // if (f != NULL)

    // Fallback: Reconstruct anchors directly from original dataset
    return reconstruct_anchors_from_input(input_data_path, model);
}

/**
 * compute_exact_frame_anchor_radii() - Compute distance to cluster anchor for each frame
 * @input_data_path: Path to dataset file.
 * @model:           Pointer to KnnModel with populated anchors and assignments.
 *
 * Iterates through all dataset frames, reads each frame vector, and computes the exact
 * Euclidean distance to its assigned cluster anchor. Stores the computed distance into
 * model->frame_anchor_dists for tight triangular inequality metric pruning during search.
 *
 * Return: 0 on success, or -1 on error.
 */
static int compute_exact_frame_anchor_radii(
    const char *input_data_path,
    KnnModel   *model)
{
    KnnFrameReader reader;
    if (knn_reader_open(&reader, input_data_path, model->total_dataset_frames,
                        model->frame_width, model->frame_height, model->is_double) != 0)
    {
        return -1;
    }

    long N = model->total_dataset_frames;
    long elem = model->frame_elements;
    int is_double = model->is_double;
    size_t elem_size = is_double ? sizeof(double) : sizeof(float);

    if (reader.memory_data != NULL)
    {
        const char *mem = (const char *)reader.memory_data;
        size_t frame_stride = (size_t)elem * elem_size;

#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
        for (long i = 0; i < N; i++)
        {
            int c = model->frame_cluster_map[i];
            if (c >= 0 && c < model->num_clusters)
            {
                const void *f_ptr = mem + (size_t)i * frame_stride;
                double r = calc_euclidean_dist(
                    f_ptr,
                    model->clusters[c].anchor_data,
                    elem,
                    is_double);
                model->frame_r_anchor[i] = (float)r;
            }
        }
    }
    else
    {
        void *fbuf = malloc((size_t)elem * elem_size);
        if (fbuf == NULL)
        {
            knn_reader_close(&reader);
            return -1;
        }

        for (long i = 0; i < N; i++)
        {
            if (knn_reader_read_frame(&reader, i, fbuf) == 0)
            {
                int c = model->frame_cluster_map[i];
                if (c >= 0 && c < model->num_clusters)
                {
                    double r = calc_euclidean_dist(
                        fbuf,
                        model->clusters[c].anchor_data,
                        elem,
                        is_double);
                    model->frame_r_anchor[i] = (float)r;
                }
            }
        }
        free(fbuf);
    }

    knn_reader_close(&reader);

    /* Update each cluster's member radii, enclosing radius, and sort */
#if defined(_OPENMP)
#pragma omp parallel for schedule(dynamic)
#endif
    for (int c = 0; c < model->num_clusters; c++)
    {
        double max_r = 0.0;
        int num_m = model->clusters[c].num_members;
        MemberMeta *mems = model->clusters[c].members;

        for (int m = 0; m < num_m; m++)
        {
            uint32_t fid = mems[m].frame_id;
            float r = model->frame_r_anchor[fid];
            mems[m].r_anchor = r;
            if ((double)r > max_r)
            {
                max_r = (double)r;
            }
        }

        model->clusters[c].radius = max_r;

        if (num_m > 1)
        {
            qsort(mems,
                  (size_t)num_m,
                  sizeof(MemberMeta),
                  knn_compare_member_meta_radii);
        }
    }

    return 0;
}

/**
 * load_knn_graph() - Opportunistically load pre-computed k-NN graph of dataset A
 * @cluster_dir:     Path to the cluster directory.
 * @input_data_path: Path to dataset input file.
 * @model:           Pointer to KnnModel.
 *
 * Searches for pre-computed graph files (knn_indices.bin, knn_distances.bin,
 * knn_mutual_dists.bin) in the cluster directory or dataset directory. If found,
 * memory-maps them into model to accelerate cross-dataset graph routing.
 *
 * Return: 0 if loaded or not present (non-fatal), or -1 on critical parse error.
 */
static int load_knn_graph(
    const char *cluster_dir,
    const char *input_data_path,
    KnnModel   *model)
{
    model->has_knn_graph = 0;
    model->graph_k = 0;
    model->graph_indices = NULL;
    model->graph_distances = NULL;
    model->graph_mutual_dists = NULL;
    model->graph_idx_mmap_addr = NULL;
    model->graph_idx_mmap_size = 0;
    model->graph_dst_mmap_addr = NULL;
    model->graph_dst_mmap_size = 0;
    model->graph_mut_mmap_addr = NULL;
    model->graph_mut_mmap_size = 0;

    if (cluster_dir == NULL || model == NULL || model->total_dataset_frames <= 0)
    {
        return 0;
    }

    char idx_path[2048];
    char dst_path[2048];
    snprintf(idx_path, sizeof(idx_path), "%s/knn_indices.bin", cluster_dir);
    snprintf(dst_path, sizeof(dst_path), "%s/knn_distances.bin", cluster_dir);

    FILE *fp_idx = fopen(idx_path, "rb");
    FILE *fp_dst = fopen(dst_path, "rb");
    if (fp_idx == NULL || fp_dst == NULL)
    {
        if (fp_idx != NULL)
        {
            fclose(fp_idx);
        }
        if (fp_dst != NULL)
        {
            fclose(fp_dst);
        }
        return 0;
    }

    gric_bin_header_t hdr_idx;
    gric_bin_header_t hdr_dst;
    if (gric_bin_read_header(fp_idx, &hdr_idx, NULL) != 0 ||
        gric_bin_read_header(fp_dst, &hdr_dst, NULL) != 0)
    {
        fclose(fp_idx);
        fclose(fp_dst);
        return 0;
    }

    if (hdr_idx.ndim < 2 || hdr_dst.ndim < 2 ||
        hdr_idx.dims[0] != (uint64_t)model->total_dataset_frames ||
        hdr_dst.dims[0] != (uint64_t)model->total_dataset_frames ||
        hdr_idx.dims[1] != hdr_dst.dims[1] ||
        hdr_idx.dims[1] == 0)
    {
        fclose(fp_idx);
        fclose(fp_dst);
        return 0;
    }

    uint64_t n_frames = hdr_idx.dims[0];
    uint64_t graph_k = hdr_idx.dims[1];
    uint64_t total_elems = n_frames * graph_k;

    int fd_idx = fileno(fp_idx);
    int fd_dst = fileno(fp_dst);
    struct stat st_idx, st_dst;
    size_t exp_idx_bytes = hdr_idx.header_bytes + total_elems * sizeof(uint32_t);
    size_t exp_dst_bytes = hdr_dst.header_bytes + total_elems * sizeof(float);

    if (fd_idx >= 0 && fd_dst >= 0 &&
        fstat(fd_idx, &st_idx) == 0 && fstat(fd_dst, &st_dst) == 0 &&
        (size_t)st_idx.st_size >= exp_idx_bytes &&
        (size_t)st_dst.st_size >= exp_dst_bytes)
    {
        void *mmap_idx = mmap(NULL, (size_t)st_idx.st_size, PROT_READ, MAP_SHARED, fd_idx, 0);
        void *mmap_dst = mmap(NULL, (size_t)st_dst.st_size, PROT_READ, MAP_SHARED, fd_dst, 0);
        if (mmap_idx != MAP_FAILED && mmap_dst != MAP_FAILED)
        {
            posix_madvise(mmap_idx, (size_t)st_idx.st_size, POSIX_MADV_WILLNEED);
            posix_madvise(mmap_dst, (size_t)st_dst.st_size, POSIX_MADV_WILLNEED);
            model->graph_idx_mmap_addr = mmap_idx;
            model->graph_idx_mmap_size = (size_t)st_idx.st_size;
            model->graph_dst_mmap_addr = mmap_dst;
            model->graph_dst_mmap_size = (size_t)st_dst.st_size;
            model->graph_indices = (uint32_t *)((char *)mmap_idx + hdr_idx.header_bytes);
            model->graph_distances = (float *)((char *)mmap_dst + hdr_dst.header_bytes);
            model->has_knn_graph = 1;
            model->graph_k = (int)graph_k;
        }
        else
        {
            if (mmap_idx != MAP_FAILED)
            {
                munmap(mmap_idx, (size_t)st_idx.st_size);
            }
            if (mmap_dst != MAP_FAILED)
            {
                munmap(mmap_dst, (size_t)st_dst.st_size);
            }
        }
    }

    if (!model->has_knn_graph)
    {
        uint32_t *indices = (uint32_t *)malloc(total_elems * sizeof(uint32_t));
        float    *distances = (float *)malloc(total_elems * sizeof(float));
        if (indices == NULL || distances == NULL)
        {
            if (indices != NULL)
            {
                free(indices);
            }
            if (distances != NULL)
            {
                free(distances);
            }
            fclose(fp_idx);
            fclose(fp_dst);
            return 0;
        }

        size_t r_idx = fread(indices, sizeof(uint32_t), total_elems, fp_idx);
        size_t r_dst = fread(distances, sizeof(float), total_elems, fp_dst);
        if (r_idx != total_elems || r_dst != total_elems)
        {
            free(indices);
            free(distances);
            fclose(fp_idx);
            fclose(fp_dst);
            return 0;
        }

        model->has_knn_graph = 1;
        model->graph_k = (int)graph_k;
        model->graph_indices = indices;
        model->graph_distances = distances;
    }

    fclose(fp_idx);
    fclose(fp_dst);

    printf("  k-NN Metric Graph:   Loaded %llu frames x %llu neighbors from cluster directory%s\n",
           (unsigned long long)n_frames, (unsigned long long)graph_k,
           (model->graph_idx_mmap_addr != NULL) ? " (zero-copy)" : "");

    /* Opportunistically load precomputed mutual distances */
    char mut_path[2048];
    snprintf(mut_path, sizeof(mut_path), "%s/knn_mutual_dists.bin", cluster_dir);
    FILE *fp_mut = fopen(mut_path, "rb");
    if (fp_mut != NULL)
    {
        gric_bin_header_t hdr_mut;
        if (gric_bin_read_header(fp_mut, &hdr_mut, NULL) == 0)
        {
            uint64_t m_pairs = (graph_k * (graph_k - 1)) / 2;
            if (hdr_mut.ndim >= 2 &&
                hdr_mut.dims[0] == n_frames &&
                hdr_mut.dims[1] == m_pairs)
            {
                uint64_t total_mut = n_frames * m_pairs;
                size_t exp_mut_bytes = hdr_mut.header_bytes + total_mut * sizeof(float);
                int fd_mut = fileno(fp_mut);
                struct stat st_mut;

                if (fd_mut >= 0 && fstat(fd_mut, &st_mut) == 0 &&
                    (size_t)st_mut.st_size >= exp_mut_bytes)
                {
                    void *mmap_mut = mmap(NULL, (size_t)st_mut.st_size, PROT_READ,
                                          MAP_SHARED, fd_mut, 0);
                    if (mmap_mut != MAP_FAILED)
                    {
                        model->graph_mut_mmap_addr = mmap_mut;
                        model->graph_mut_mmap_size = (size_t)st_mut.st_size;
                        model->graph_mutual_dists =
                            (float *)((char *)mmap_mut + hdr_mut.header_bytes);
                        printf("  k-NN Mutual Dists:   Loaded %llu frames x %llu pairs from %s "
                               "(zero-copy)\n",
                               (unsigned long long)n_frames, (unsigned long long)m_pairs,
                               mut_path);
                    }
                }

                if (model->graph_mutual_dists == NULL)
                {
                    float *mut_dists = (float *)malloc(total_mut * sizeof(float));
                    if (mut_dists != NULL)
                    {
                        if (fread(mut_dists, sizeof(float), total_mut, fp_mut) == total_mut)
                        {
                            model->graph_mutual_dists = mut_dists;
                            printf("  k-NN Mutual Dists:   Loaded %llu frames x %llu pairs "
                                   "from %s\n",
                                   (unsigned long long)n_frames, (unsigned long long)m_pairs,
                                   mut_path);
                        }
                        else
                        {
                            free(mut_dists);
                        }
                    }
                }
            }
        }
        fclose(fp_mut);
    }

    /* If mutual distances missing on disk, compute and cache them */
    if (model->graph_mutual_dists == NULL && input_data_path != NULL && graph_k >= 2)
    {
        KnnFrameReader rdr;
        if (knn_reader_open(&rdr, input_data_path, (long)n_frames,
                            model->frame_width, model->frame_height, model->is_double) == 0)
        {
            long elem = model->frame_elements;
            size_t elem_size = model->is_double ? sizeof(double) : sizeof(float);
            size_t total_bytes = (size_t)n_frames * (size_t)elem * elem_size;
            if (total_bytes <= 1024ULL * 1024ULL * 1024ULL) // 1 GB allocation threshold
            {
                void *frames = malloc(total_bytes);
                if (frames != NULL)
                {
                    for (long f = 0; f < (long)n_frames; f++)
                    {
                        knn_reader_read_frame(&rdr, f,
                            (char *)frames + (size_t)f * (size_t)elem * elem_size);
                    }

                    uint64_t m_pairs = (graph_k * (graph_k - 1)) / 2;
                    uint64_t total_mut = n_frames * m_pairs;
                    float *mut_dists = (float *)calloc(total_mut, sizeof(float));
                    if (mut_dists != NULL)
                    {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic)
#endif
                        for (long u = 0; u < (long)n_frames; u++)
                        {
                            for (int i = 0; i < (int)graph_k; i++)
                            {
                                long id_i = (long)model->graph_indices[u * (long)graph_k + i];
                                if (id_i < 0 || id_i >= (long)n_frames)
                                {
                                    continue;
                                }
                                const void *f_i =
                                    (const char *)frames + (size_t)id_i * (size_t)elem * elem_size;

                                for (int j = i + 1; j < (int)graph_k; j++)
                                {
                                    long id_j = (long)model->graph_indices[u * (long)graph_k + j];
                                    if (id_j < 0 || id_j >= (long)n_frames)
                                    {
                                        continue;
                                    }
                                    const void *f_j = (const char *)frames +
                                        (size_t)id_j * (size_t)elem * elem_size;

                                    double d = calc_euclidean_dist(
                                        f_i, f_j, elem, model->is_double
                                    );

                                    long pair_idx = (long)i * (long)graph_k -
                                        ((long)i * (long)(i + 1)) / 2 + (long)(j - i - 1);
                                    mut_dists[(uint64_t)u * m_pairs + (uint64_t)pair_idx] =
                                        (float)d;
                                }
                            }
                        } // for (long u = 0; ...)

                        model->graph_mutual_dists = mut_dists;
                        printf("  k-NN Mutual Dists:   Computed %llu frames x %llu pairs\n",
                               (unsigned long long)n_frames, (unsigned long long)m_pairs);

                        FILE *fp_w = fopen(mut_path, "wb");
                        if (fp_w != NULL)
                        {
                            gric_bin_header_t hdr_w;
                            memset(&hdr_w, 0, sizeof(hdr_w));
                            hdr_w.file_type = GRIC_BIN_TYPE_GENERIC;
                            hdr_w.data_type = GRIC_BIN_DTYPE_FLOAT32;
                            hdr_w.flags = GRIC_BIN_FLAG_ROW_MAJOR;
                            hdr_w.ndim = 2;
                            hdr_w.dims[0] = n_frames;
                            hdr_w.dims[1] = m_pairs;
                            hdr_w.num_elements = total_mut;
                            hdr_w.data_bytes = total_mut * sizeof(float);
                            if (gric_bin_write_header(fp_w, &hdr_w,
                                                      "k-NN mutual distances [N x k*(k-1)/2]") == 0)
                            {
                                fwrite(mut_dists, sizeof(float), total_mut, fp_w);
                            }
                            fclose(fp_w);
                        }
                    }
                    free(frames);
                }
            }
            knn_reader_close(&rdr);
        }
    }

    return 0;
}

/**
 * knn_model_load() - Load Pass 1 clustering artifacts and prepare resident model
 * @cluster_dir:     Directory containing Pass 1 artifacts.
 * @input_data_path: Path to the input dataset.
 * @model:           Pointer to KnnModel to initialize.
 * @use_double:      1 for double-precision coordinates, 0 for single-precision float.
 *
 * Loads cluster membership tables (binary or text), anchor vectors, cluster radii,
 * inter-cluster distance bounds, and optionally pre-computed k-NN graphs. Prepares
 * the resident KnnModel structure for subsequent search queries.
 *
 * Return: 0 on success, or -1 on error.
 */
int knn_model_load(
    const char *cluster_dir,
    const char *input_data_path,
    KnnModel   *model,
    int         use_double)
{
    if (cluster_dir == NULL || input_data_path == NULL || model == NULL)
    {
        return -1;
    }

    memset(model, 0, sizeof(KnnModel));
    model->is_double = use_double;
    model->is_fits_input = check_is_fits(input_data_path);

    char memb_path[2048];
    snprintf(memb_path, sizeof(memb_path), "%s/frame_membership.bin", cluster_dir);
    if (knn_parse_membership_file(memb_path, model) != 0)
    {
        snprintf(memb_path, sizeof(memb_path), "%s/frame_membership.txt", cluster_dir);
        if (knn_parse_membership_file(memb_path, model) != 0)
        {
            return -1;
        }
    }

    knn_parse_radii_file(cluster_dir, model);

    char log_path[2048];
    snprintf(log_path, sizeof(log_path), "%s/cluster_run.log", cluster_dir);
    knn_parse_cluster_log(log_path, model);

    long total_members = 0;
    for (int c = 0; c < model->num_clusters; c++)
    {
        total_members += (long)model->clusters[c].num_members;
        if (model->clusters[c].radius <= 0.0 && model->model_rlim > 0.0)
        {
            model->clusters[c].radius = model->model_rlim;
        }
    }
    model->avg_cluster_size = (model->num_clusters > 0)
                              ? (double)total_members / (double)model->num_clusters
                              : 1.0;

    if (knn_parse_dcc_file(cluster_dir, model) != 0)
    {
        knn_model_free(model);
        return -1;
    }

    if (load_anchors(cluster_dir, input_data_path, model) != 0)
    {
        knn_model_free(model);
        return -1;
    }

    /* Compute exact pairwise inter-cluster anchor distances if not already loaded from DCC */
    if (model->dcc_matrix == NULL || model->dcc_sq16 == NULL)
    {
        size_t M = (size_t)model->num_clusters;
        if (model->dcc_matrix == NULL)
        {
            model->dcc_matrix = (double *)malloc(M * M * sizeof(double));
        }
        if (model->dcc_matrix != NULL)
        {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic)
#endif
            for (int i = 0; i < model->num_clusters; i++)
            {
                model->dcc_matrix[(size_t)i * M + (size_t)i] = 0.0;
                for (int j = i + 1; j < model->num_clusters; j++)
                {
                    double d = calc_euclidean_dist(
                        model->clusters[i].anchor_data,
                        model->clusters[j].anchor_data,
                        model->frame_elements,
                        model->is_double);
                    model->dcc_matrix[(size_t)i * M + (size_t)j] = d;
                    model->dcc_matrix[(size_t)j * M + (size_t)i] = d;
                }
            }
        }

        double s = (model->model_rlim > 0.0) ? (16384.0 / model->model_rlim) : 1000.0;
        model->dcc_sq16_scale = s;
        model->dcc_sq16_inv_scale = 1.0 / s;
        if (model->dcc_sq16 == NULL)
        {
            model->dcc_sq16 = (uint16_t *)malloc(M * M * sizeof(uint16_t));
        }
        if (model->dcc_sq16 != NULL && model->dcc_matrix != NULL)
        {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for (int i = 0; i < model->num_clusters; i++)
            {
                model->dcc_sq16[(size_t)i * M + (size_t)i] = 0;
                for (int j = i + 1; j < model->num_clusters; j++)
                {
                    double d = model->dcc_matrix[(size_t)i * M + (size_t)j];
                    uint16_t q = (d <= 0.0) ? 0 :
                        ((d * s >= 65534.0) ? 65534 : (uint16_t)(d * s + 0.5));
                    model->dcc_sq16[(size_t)i * M + (size_t)j] = q;
                    model->dcc_sq16[(size_t)j * M + (size_t)i] = q;
                }
            }
        }
    }

    /* Compute exact frame-to-anchor distances and exact cluster enclosing radii */
    if (compute_exact_frame_anchor_radii(input_data_path, model) != 0)
    {
        knn_model_free(model);
        return -1;
    }

    if (knn_build_cluster_graph(model) != 0)
    {
        knn_model_free(model);
        return -1;
    }

    /* Populate fast lookup pointer arrays for shared cluster locator */
    model->anchor_ptrs =
        (const void **)malloc((size_t)model->num_clusters * sizeof(const void *));
    model->cluster_radii =
        (double *)malloc((size_t)model->num_clusters * sizeof(double));
    model->cluster_radii_sq16 =
        (uint16_t *)malloc((size_t)model->num_clusters * sizeof(uint16_t));
    if (model->anchor_ptrs != NULL && model->cluster_radii != NULL)
    {
        double scale = (model->dcc_sq16_scale > 0.0) ? model->dcc_sq16_scale :
                       ((model->model_rlim > 0.0) ? (16384.0 / model->model_rlim) : 1000.0);
        for (int c = 0; c < model->num_clusters; c++)
        {
            model->anchor_ptrs[c] = model->clusters[c].anchor_data;
            model->cluster_radii[c] = model->clusters[c].radius;
            if (model->cluster_radii_sq16 != NULL)
            {
                model->cluster_radii_sq16[c] =
                    (uint16_t)(model->clusters[c].radius * scale + 0.5);
            }
        }
    }

    /* Opportunistically load precomputed k-NN graph of dataset A */
    load_knn_graph(cluster_dir, input_data_path, model);

    return 0;
}

/**
 * knn_model_free() - Clean up resident KnnModel allocations
 * @model: Pointer to KnnModel to release.
 *
 * Deallocates anchor matrices, unmaps memory-mapped files (anchors, graphs, quantization
 * caches), frees cluster arrays, member lists, and resets the KnnModel structure.
 */
void knn_model_free(
    KnnModel *model)
{
    if (model == NULL)
    {
        return;
    }

    knn_free_cluster_graph(model);

    if (model->anchor_matrix != NULL)
    {
        if (model->anchor_mmap_addr != NULL)
        {
            munmap(model->anchor_mmap_addr, model->anchor_mmap_size);
            model->anchor_mmap_addr = NULL;
            model->anchor_mmap_size = 0;
        }
        else
        {
            free(model->anchor_matrix);
        }
        model->anchor_matrix = NULL;
    }
    else if (model->clusters != NULL)
    {
        for (int c = 0; c < model->num_clusters; c++)
        {
            if (model->clusters[c].anchor_data != NULL)
            {
                free(model->clusters[c].anchor_data);
                model->clusters[c].anchor_data = NULL;
            }
        }
    }

    if (model->clusters != NULL)
    {
        for (int c = 0; c < model->num_clusters; c++)
        {
            if (model->clusters[c].members != NULL)
            {
                free(model->clusters[c].members);
                model->clusters[c].members = NULL;
            }
            if (model->clusters[c].rabitq_meta != NULL)
            {
                free(model->clusters[c].rabitq_meta);
                model->clusters[c].rabitq_meta = NULL;
            }
        } // for (int c = 0; ...)
        free(model->clusters);
        model->clusters = NULL;
    }

    if (model->dcc_matrix != NULL)
    {
        free(model->dcc_matrix);
        model->dcc_matrix = NULL;
    }

    if (model->frame_cluster_map != NULL)
    {
        free(model->frame_cluster_map);
        model->frame_cluster_map = NULL;
    }

    if (model->frame_r_anchor != NULL)
    {
        free(model->frame_r_anchor);
        model->frame_r_anchor = NULL;
    }

    if (model->graph_indices != NULL)
    {
        if (model->graph_idx_mmap_addr != NULL)
        {
            munmap(model->graph_idx_mmap_addr, model->graph_idx_mmap_size);
            model->graph_idx_mmap_addr = NULL;
            model->graph_idx_mmap_size = 0;
        }
        else
        {
            free(model->graph_indices);
        }
        model->graph_indices = NULL;
    }

    if (model->graph_distances != NULL)
    {
        if (model->graph_dst_mmap_addr != NULL)
        {
            munmap(model->graph_dst_mmap_addr, model->graph_dst_mmap_size);
            model->graph_dst_mmap_addr = NULL;
            model->graph_dst_mmap_size = 0;
        }
        else
        {
            free(model->graph_distances);
        }
        model->graph_distances = NULL;
    }

    if (model->graph_mutual_dists != NULL)
    {
        if (model->graph_mut_mmap_addr != NULL)
        {
            munmap(model->graph_mut_mmap_addr, model->graph_mut_mmap_size);
            model->graph_mut_mmap_addr = NULL;
            model->graph_mut_mmap_size = 0;
        }
        else
        {
            free(model->graph_mutual_dists);
        }
        model->graph_mutual_dists = NULL;
    }

    if (model->anchor_ptrs != NULL)
    {
        free((void *)model->anchor_ptrs);
        model->anchor_ptrs = NULL;
    }

    if (model->cluster_radii != NULL)
    {
        free(model->cluster_radii);
        model->cluster_radii = NULL;
    }

    if (model->dcc_sq16 != NULL)
    {
        free(model->dcc_sq16);
        model->dcc_sq16 = NULL;
    }

    if (model->cluster_radii_sq16 != NULL)
    {
        free(model->cluster_radii_sq16);
        model->cluster_radii_sq16 = NULL;
    }

    if (model->sq8_dataset_buffer != NULL)
    {
        free(model->sq8_dataset_buffer);
        model->sq8_dataset_buffer = NULL;
    }

    if (model->anchor_sq8_buffer != NULL)
    {
        free(model->anchor_sq8_buffer);
        model->anchor_sq8_buffer = NULL;
    }

    if (model->sq16_dataset_buffer != NULL)
    {
        free(model->sq16_dataset_buffer);
        model->sq16_dataset_buffer = NULL;
    }

    if (model->sq16_transposed_buffer != NULL)
    {
        free(model->sq16_transposed_buffer);
        model->sq16_transposed_buffer = NULL;
    }

    if (model->anchor_sq16_buffer != NULL)
    {
        free(model->anchor_sq16_buffer);
        model->anchor_sq16_buffer = NULL;
    }

    if (model->eq16_dataset_buffer != NULL)
    {
        free(model->eq16_dataset_buffer);
        model->eq16_dataset_buffer = NULL;
    }

    if (model->anchor_eq16_buffer != NULL)
    {
        free(model->anchor_eq16_buffer);
        model->anchor_eq16_buffer = NULL;
    }

    if (model->eq16_transposed_buffer != NULL)
    {
        free(model->eq16_transposed_buffer);
        model->eq16_transposed_buffer = NULL;
    }

    if (model->rq8_dataset_buffer != NULL)
    {
        free(model->rq8_dataset_buffer);
        model->rq8_dataset_buffer = NULL;
    }

    if (model->rq8_transposed_buffer != NULL)
    {
        free(model->rq8_transposed_buffer);
        model->rq8_transposed_buffer = NULL;
    }

    if (model->frame_to_cluster_pos != NULL)
    {
        free(model->frame_to_cluster_pos);
        model->frame_to_cluster_pos = NULL;
    }

    if (model->pq_codebook != NULL)
    {
        pq_codebook_free(model->pq_codebook);
        model->pq_codebook = NULL;
    }

    if (model->pq_dataset_buffer != NULL)
    {
        free(model->pq_dataset_buffer);
        model->pq_dataset_buffer = NULL;
    }

    if (model->pq_transposed_buffer != NULL)
    {
        free(model->pq_transposed_buffer);
        model->pq_transposed_buffer = NULL;
    }

    rabitq_free_params(&model->rabitq_params);

    if (model->rabitq_meta_buffer != NULL)
    {
        free(model->rabitq_meta_buffer);
        model->rabitq_meta_buffer = NULL;
    }

    if (model->rabitq_dataset_buffer != NULL)
    {
        free(model->rabitq_dataset_buffer);
        model->rabitq_dataset_buffer = NULL;
    }

    if (model->rabitq_transposed_buffer != NULL)
    {
        free(model->rabitq_transposed_buffer);
        model->rabitq_transposed_buffer = NULL;
    }

    if (model->dataset_mmap_addr != NULL)
    {
        munmap(model->dataset_mmap_addr, model->dataset_mmap_size);
        model->dataset_mmap_addr = NULL;
        model->dataset_buffer = NULL;
    }
    else if (model->dataset_buffer != NULL)
    {
        free(model->dataset_buffer);
        model->dataset_buffer = NULL;
    }

    if (model->ivf_dataset_buffer != NULL)
    {
        free(model->ivf_dataset_buffer);
        model->ivf_dataset_buffer = NULL;
    }

    if (model->has_profile)
    {
        gric_profile_free(&model->profile);
        model->has_profile = 0;
    }

    if (model->frame_to_unique_map != NULL)
    {
        free(model->frame_to_unique_map);
        model->frame_to_unique_map = NULL;
    }

    if (model->warm_ids != NULL)
    {
        free(model->warm_ids);
        model->warm_ids = NULL;
    }

    if (model->warm_cnt != NULL)
    {
        free(model->warm_cnt);
        model->warm_cnt = NULL;
    }
#ifdef USE_CUDA
    knn_cuda_model_free(model);
#endif
}

