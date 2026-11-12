/**
 * @file dimdensity_loader.c
 * @brief Out-of-core and memory loader for k-NN distance datasets.
 */

#define _POSIX_C_SOURCE 200809L
#include "dimdensity_loader.h"
#include "gric_bin_io.h"
#include <ctype.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef USE_CFITSIO
#include <fitsio.h>
#endif

/**
 * is_strict_int_tok() - Return 1 if token is a pure base-10 integer (no '.' or exponent).
 */
static int is_strict_int_tok(
    const char *s,
    size_t      len)
{
    size_t pos = 0;
    if (len == 0)
    {
        return 0;
    }
    if (s[0] == '+' || s[0] == '-')
    {
        pos++;
        if (pos >= len)
        {
            return 0;
        }
    }
    for (; pos < len; pos++)
    {
        if (!isdigit((unsigned char)s[pos]))
        {
            return 0;
        }
    }
    return 1;
}

/**
 * compare_doubles() - Qsort comparator for sorting neighbor distances.
 * @a: Pointer to first double.
 * @b: Pointer to second double.
 *
 * Return: -1 if *a < *b, 1 if *a > *b, 0 if equal.
 */
static int compare_doubles(
    const void *a,
    const void *b)
{
    double da = *(const double *)a;
    double db = *(const double *)b;
    if (da < db)
    {
        return -1;
    }
    if (da > db)
    {
        return 1;
    }
    return 0;
}

/**
 * sort_distance_rows() - Ensure each sample row has ascending distances.
 * @data: Pointer to KnnDistanceData.
 */
static void sort_distance_rows(
    KnnDistanceData *data)
{
    if (data == NULL || data->distances == NULL || data->k_available <= 1)
    {
        return;
    }

    uint64_t n = data->num_samples;
    int      k = data->k_available;

#pragma omp parallel for schedule(static)
    for (uint64_t i = 0; i < n; i++)
    {
        double *row = &data->distances[i * (uint64_t)k];
        int     sorted = 1;
        for (int j = 1; j < k; j++)
        {
            if (row[j] < row[j - 1])
            {
                sorted = 0;
                break;
            }
        }
        if (!sorted)
        {
            qsort(row, (size_t)k, sizeof(double), compare_doubles);
        }
    }
}

/**
 * is_directory_path() - Check if a given path is a directory.
 * @path: Filesystem path to inspect.
 *
 * Return: 1 if directory, 0 otherwise.
 */
static int is_directory_path(
    const char *path)
{
    struct stat st;
    if (stat(path, &st) == 0 && S_ISDIR(st.st_mode))
    {
        return 1;
    }
    return 0;
}

/**
 * resolve_input_file() - Resolve actual distance file path from file or dir.
 * @input_path: User-provided input path.
 * @resolved:   Buffer to store resolved path.
 * @max_len:    Maximum buffer size.
 *
 * Return: 0 on success, -1 on error.
 */
static int resolve_input_file(
    const char *input_path,
    char       *resolved,
    size_t      max_len)
{
    if (input_path == NULL || resolved == NULL || max_len == 0)
    {
        return -1;
    }

    if (is_directory_path(input_path))
    {
        // Try candidate files in directory
        const char *candidates[] = {
            "knn_distances.bin",
            "knn_distances.fits",
            "knn_k10_distances.fits",
            "knn_results.txt",
            NULL
        };

        for (int i = 0; candidates[i] != NULL; i++)
        {
            snprintf(resolved, max_len, "%s/%s", input_path, candidates[i]);
            struct stat st;
            if (stat(resolved, &st) == 0 && S_ISREG(st.st_mode))
            {
                return 0;
            }
        }

        fprintf(stderr, "Error: No k-NN distance file found in directory '%s'\n", input_path);
        return -1;
    }

    struct stat st;
    if (stat(input_path, &st) == 0)
    {
        snprintf(resolved, max_len, "%s", input_path);
        return 0;
    }

    fprintf(stderr, "Error: Cannot access input path '%s'\n", input_path);
    return -1;
}

/**
 * load_bin_distances() - Load distances from GRIC binary file.
 * @path:    Path to binary file.
 * @data:    Pointer to KnnDistanceData structure.
 * @verbose: Verbosity level.
 *
 * Return: 0 on success, -1 on error.
 */
static int load_bin_distances(
    const char      *path,
    KnnDistanceData *data,
    int              verbose)
{
    FILE *fp = fopen(path, "rb");
    if (fp == NULL)
    {
        fprintf(stderr, "Error: Could not open binary file '%s'\n", path);
        return -1;
    }

    gric_bin_header_t hdr;
    char *comment = NULL;
    if (gric_bin_read_header(fp, &hdr, &comment) != 0)
    {
        fprintf(stderr, "Error: Invalid GRIC binary header in '%s'\n", path);
        fclose(fp);
        return -1;
    }

    if (comment != NULL)
    {
        if (verbose >= 2)
        {
            printf("  Binary Header Comment: %s\n", comment);
        }
        free(comment);
    }

    if (hdr.ndim < 2 || hdr.dims[0] == 0 || hdr.dims[1] == 0)
    {
        fprintf(stderr, "Error: Binary file must be at least 2D [N x k]\n");
        fclose(fp);
        return -1;
    }

    uint64_t n = hdr.dims[0];
    int k = (int)hdr.dims[1];
    uint64_t total = n * (uint64_t)k;

    data->distances = (double *)malloc(total * sizeof(double));
    if (data->distances == NULL)
    {
        fprintf(stderr, "Error: Memory allocation failure for %lu distances\n",
                (unsigned long)total);
        fclose(fp);
        return -1;
    }

    if (hdr.data_type == GRIC_BIN_DTYPE_FLOAT32)
    {
        float *f32_buf = (float *)malloc(total * sizeof(float));
        if (f32_buf == NULL)
        {
            free(data->distances);
            data->distances = NULL;
            fclose(fp);
            return -1;
        }

        size_t nread = fread(f32_buf, sizeof(float), total, fp);
        if (nread != total)
        {
            fprintf(stderr, "Error: Truncated binary read (expected %lu, got %zu)\n",
                    (unsigned long)total, nread);
            free(f32_buf);
            free(data->distances);
            data->distances = NULL;
            fclose(fp);
            return -1;
        }

        for (uint64_t i = 0; i < total; i++)
        {
            data->distances[i] = (double)f32_buf[i];
        }
        free(f32_buf);
    }
    else if (hdr.data_type == GRIC_BIN_DTYPE_FLOAT64)
    {
        size_t nread = fread(data->distances, sizeof(double), total, fp);
        if (nread != total)
        {
            fprintf(stderr, "Error: Truncated binary read (expected %lu, got %zu)\n",
                    (unsigned long)total, nread);
            free(data->distances);
            data->distances = NULL;
            fclose(fp);
            return -1;
        }
    }
    else
    {
        fprintf(stderr, "Error: Unsupported binary data type %d\n", hdr.data_type);
        free(data->distances);
        data->distances = NULL;
        fclose(fp);
        return -1;
    }

    fclose(fp);
    data->num_samples = n;
    data->k_available = k;
    data->is_fits = 0;
    data->resolved_path = strdup(path);

    sort_distance_rows(data);
    return 0;
}

#ifdef USE_CFITSIO
/**
 * load_fits_distances() - Load distances from FITS file.
 * @path:    Path to FITS file.
 * @data:    Pointer to KnnDistanceData structure.
 * @verbose: Verbosity level.
 *
 * Return: 0 on success, -1 on error.
 */
static int load_fits_distances(
    const char      *path,
    KnnDistanceData *data,
    int              verbose)
{
    int status = 0;
    fitsfile *fptr = NULL;

    fits_open_file(&fptr, path, READONLY, &status);
    if (status != 0 || fptr == NULL)
    {
        fprintf(stderr, "Error: Could not open FITS file '%s' (status %d)\n", path, status);
        return -1;
    }

    int naxis = 0;
    long naxes[3] = {0, 0, 0};
    fits_get_img_dim(fptr, &naxis, &status);
    fits_get_img_size(fptr, 2, naxes, &status);

    if (status != 0 || naxis < 2 || naxes[0] <= 0 || naxes[1] <= 0)
    {
        fprintf(stderr, "Error: Invalid 2D image dimensions in FITS file '%s'\n", path);
        fits_close_file(fptr, &status);
        return -1;
    }

    // FITS convention: naxes[0] is width (k), naxes[1] is height (N)
    int k = (int)naxes[0];
    uint64_t n = (uint64_t)naxes[1];
    uint64_t total = n * (uint64_t)k;

    data->distances = (double *)malloc(total * sizeof(double));
    if (data->distances == NULL)
    {
        fprintf(stderr, "Error: Memory allocation failure for FITS distances\n");
        fits_close_file(fptr, &status);
        return -1;
    }

    long fpixel[2] = {1, 1};
    fits_read_pix(fptr, TDOUBLE, fpixel, (long)total, NULL, data->distances, NULL, &status);
    fits_close_file(fptr, &status);

    if (status != 0)
    {
        fprintf(stderr, "Error: Failed to read FITS pixel data (status %d)\n", status);
        free(data->distances);
        data->distances = NULL;
        return -1;
    }

    data->num_samples = n;
    data->k_available = k;
    data->is_fits = 1;
    data->resolved_path = strdup(path);

    if (verbose >= 2)
    {
        printf("  Loaded FITS: %lu samples, %d neighbors per sample\n",
               (unsigned long)n, k);
    }

    sort_distance_rows(data);
    return 0;
}
#endif // USE_CFITSIO

/**
 * detect_ascii_layout() - Classify first data row into (has_id, is_paired, k_detected).
 */
static void detect_ascii_layout(
    const char *line_start,
    int        *has_id,
    int        *is_paired,
    int        *k_out)
{
    const char *tok_ptr[4096];
    size_t      tok_len[4096];
    int         ntok = 0;
    const char *cur = line_start;

    while (*cur != '\0' && ntok < 4096)
    {
        while (isspace((unsigned char)*cur))
        {
            cur++;
        }
        if (*cur == '\0' || *cur == '#')
        {
            break;
        }
        const char *beg = cur;
        while (*cur != '\0' && !isspace((unsigned char)*cur))
        {
            cur++;
        }
        tok_ptr[ntok] = beg;
        tok_len[ntok] = (size_t)(cur - beg);
        ntok++;
    }

    *has_id = 0;
    *is_paired = 0;
    *k_out = ntok;
    if (ntok <= 1)
    {
        return;
    }

    int tok0_int = is_strict_int_tok(tok_ptr[0], tok_len[0]);
    if (tok0_int && ntok >= 3 && (ntok - 1) % 2 == 0)
    {
        int odd_all_int = 1;
        int even_any_flt = 0;
        for (int t = 1; t < ntok; t += 2)
        {
            if (!is_strict_int_tok(tok_ptr[t], tok_len[t]))
            {
                odd_all_int = 0;
                break;
            }
            if (!is_strict_int_tok(tok_ptr[t + 1], tok_len[t + 1]))
            {
                even_any_flt = 1;
            }
        }
        if (odd_all_int && even_any_flt)
        {
            *has_id = 1;
            *is_paired = 1;
            *k_out = (ntok - 1) / 2;
            return;
        }
    }

    if (tok0_int && ntok >= 2 && ntok % 2 == 0)
    {
        int even_all_int = 1;
        int odd_all_flt = 1;
        for (int t = 0; t < ntok; t += 2)
        {
            if (!is_strict_int_tok(tok_ptr[t], tok_len[t]))
            {
                even_all_int = 0;
                break;
            }
            if (is_strict_int_tok(tok_ptr[t + 1], tok_len[t + 1]))
            {
                odd_all_flt = 0;
            }
        }
        if (even_all_int && odd_all_flt)
        {
            *has_id = 0;
            *is_paired = 1;
            *k_out = ntok / 2;
            return;
        }
    }

    if (tok0_int && !is_strict_int_tok(tok_ptr[1], tok_len[1]))
    {
        *has_id = 1;
        *is_paired = 0;
        *k_out = ntok - 1;
    }
}

/**
 * load_ascii_distances() - Load distances from formatted ASCII text table.
 * @path:    Path to ASCII file.
 * @data:    Pointer to KnnDistanceData structure.
 * @verbose: Verbosity level.
 *
 * Return: 0 on success, -1 on error.
 */
static int load_ascii_distances(
    const char      *path,
    KnnDistanceData *data,
    int              verbose)
{
    FILE *fp = fopen(path, "r");
    if (fp == NULL)
    {
        fprintf(stderr, "Error: Could not open ASCII file '%s'\n", path);
        return -1;
    }

    char     line[65536];
    uint64_t count = 0;
    int      k_detected = 0;
    int      has_id = 0;
    int      is_paired = 0;

    while (fgets(line, sizeof(line), fp) != NULL)
    {
        char *p = line;
        while (isspace((unsigned char)*p))
        {
            p++;
        }
        if (*p == '#' || *p == '\0')
        {
            continue;
        }
        if (k_detected == 0)
        {
            detect_ascii_layout(p, &has_id, &is_paired, &k_detected);
        }
        count++;
    }

    if (count == 0 || k_detected <= 0)
    {
        fprintf(stderr, "Error: No valid sample rows found in ASCII file '%s'\n", path);
        fclose(fp);
        return -1;
    }

    rewind(fp);
    uint64_t total = count * (uint64_t)k_detected;
    data->distances = (double *)malloc(total * sizeof(double));
    if (data->distances == NULL)
    {
        fprintf(stderr, "Error: Memory allocation failure for ASCII distances\n");
        fclose(fp);
        return -1;
    }

    uint64_t row_idx = 0;
    while (fgets(line, sizeof(line), fp) != NULL && row_idx < count)
    {
        char *cur = line;
        while (isspace((unsigned char)*cur))
        {
            cur++;
        }
        if (*cur == '#' || *cur == '\0')
        {
            continue;
        }

        char *end = NULL;
        if (has_id)
        {
            (void)strtod(cur, &end);
            if (end == cur)
            {
                continue;
            }
            cur = end;
        }

        double *row_dist = &data->distances[row_idx * (uint64_t)k_detected];
        for (int j = 0; j < k_detected; j++)
        {
            if (is_paired)
            {
                (void)strtod(cur, &end);
                if (end == cur)
                {
                    row_dist[j] = 0.0;
                    continue;
                }
                cur = end;
            }
            double val = strtod(cur, &end);
            row_dist[j] = (end != cur) ? val : 0.0;
            cur = end;
        }
        row_idx++;
    }

    fclose(fp);
    data->num_samples = row_idx;
    data->k_available = k_detected;
    data->is_fits = 0;
    data->resolved_path = strdup(path);

    if (verbose >= 2)
    {
        printf("  Loaded ASCII: %lu samples, %d neighbors per sample\n",
               (unsigned long)data->num_samples, data->k_available);
    }

    sort_distance_rows(data);
    return 0;
}

/**
 * dimdensity_load_distances() - Load k-NN distance matrix from file or dir.
 * @input_path: File or directory path.
 * @data:       Destination KnnDistanceData structure.
 * @verbose:    Verbosity level.
 *
 * Return: 0 on success, -1 on error.
 */
int dimdensity_load_distances(
    const char      *input_path,
    KnnDistanceData *data,
    int              verbose)
{
    if (input_path == NULL || data == NULL)
    {
        return -1;
    }

    memset(data, 0, sizeof(KnnDistanceData));
    char resolved[4096];
    if (resolve_input_file(input_path, resolved, sizeof(resolved)) != 0)
    {
        return -1;
    }

    if (verbose >= 1)
    {
        printf("Loading k-NN distances from: %s\n", resolved);
    }

    size_t len = strlen(resolved);

    // Check .fits
    if ((len >= 5 && strcasecmp(resolved + len - 5, ".fits") == 0) ||
        (len >= 8 && strcasecmp(resolved + len - 8, ".fits.gz") == 0))
    {
#ifdef USE_CFITSIO
        return load_fits_distances(resolved, data, verbose);
#else
        fprintf(stderr, "Error: CFITSIO support not compiled in for '%s'\n", resolved);
        return -1;
#endif
    }

    // Check .bin
    if (len >= 4 && strcasecmp(resolved + len - 4, ".bin") == 0)
    {
        return load_bin_distances(resolved, data, verbose);
    }

    // Default to ASCII table
    return load_ascii_distances(resolved, data, verbose);
}

/**
 * dimdensity_free_distances() - Free KnnDistanceData allocations.
 * @data: Pointer to KnnDistanceData structure.
 */
void dimdensity_free_distances(
    KnnDistanceData *data)
{
    if (data == NULL)
    {
        return;
    }

    if (data->distances != NULL)
    {
        free(data->distances);
        data->distances = NULL;
    }
    if (data->resolved_path != NULL)
    {
        free(data->resolved_path);
        data->resolved_path = NULL;
    }
    data->num_samples = 0;
    data->k_available = 0;
}
