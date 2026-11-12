/**
 * @file bin2ascii.c
 * @brief Utility to decode self-describing GRIC binary files into ASCII tables or stdout.
 */

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <stdint.h>
#include "gric_bin_io.h"

/**
 * is_valid_float_fmt() - Validate strict single float printf specifier.
 */
static int is_valid_float_fmt(
    const char *fmt)
{
    if (fmt == NULL || fmt[0] != '%')
    {
        return 0;
    }
    const char *p = fmt + 1;
    while (*p == '+' || *p == '-' || *p == '0' || *p == ' ' || *p == '#')
    {
        p++;
    }
    size_t width_digits = 0;
    while (isdigit((unsigned char)*p))
    {
        p++;
        width_digits++;
        if (width_digits > 4)
        {
            return 0;
        }
    }
    if (*p == '.')
    {
        p++;
        size_t prec_digits = 0;
        while (isdigit((unsigned char)*p))
        {
            p++;
            prec_digits++;
            if (prec_digits > 4)
            {
                return 0;
            }
        }
        if (prec_digits == 0)
        {
            return 0;
        }
    }
    if (*p != 'e' && *p != 'E' && *p != 'f' && *p != 'F' &&
        *p != 'g' && *p != 'G' && *p != 'a' && *p != 'A')
    {
        return 0;
    }
    return (p[1] == '\0') ? 1 : 0;
}

/**
 * decode_binary_rows() - Stream-decode binary rows into buffered ASCII output.
 */
static int decode_binary_rows(
    FILE                 *in_fp,
    FILE                 *out_fp,
    gric_bin_data_type_t  dtype,
    size_t                nrows,
    size_t                ncols,
    int                   write_index,
    const char           *custom_fmt)
{
    size_t elem_sz = gric_bin_data_type_size(dtype);
    if (dtype == (gric_bin_data_type_t)8)
    {
        elem_sz = 1;
    }
    if (elem_sz == 0 || ncols == 0)
    {
        fprintf(stderr, "Error: Unsupported binary data type code %u\n", (unsigned int)dtype);
        return 1;
    }

    size_t line_cap = ncols * 36 + 64;
    void  *rbuf = malloc(ncols * elem_sz);
    char  *lbuf = (char *)malloc(line_cap);
    if (rbuf == NULL || lbuf == NULL)
    {
        free(rbuf);
        free(lbuf);
        fprintf(stderr, "Error: Out of memory allocating row decode buffers\n");
        return 1;
    }

    int rc = 0;
    for (size_t r = 0; r < nrows; r++)
    {
        if (fread(rbuf, elem_sz, ncols, in_fp) != ncols)
        {
            fprintf(stderr, "Error: Truncated binary payload at row %zu / %zu\n", r, nrows);
            rc = 1;
            break;
        }
        size_t pos = 0;
        if (write_index)
        {
            int n = snprintf(lbuf + pos, line_cap - pos, "%zu ", r);
            if (n > 0)
            {
                pos += (size_t)n;
            }
        }
        for (size_t c = 0; c < ncols; c++)
        {
            if (pos + 48 >= line_cap)
            {
                line_cap *= 2;
                char *nl = (char *)realloc(lbuf, line_cap);
                if (nl == NULL)
                {
                    rc = 1;
                    break;
                }
                lbuf = nl;
            }
            int n = 0;
            if (custom_fmt != NULL)
            {
                double dv = 0.0;
                if (dtype == GRIC_BIN_DTYPE_FLOAT32)
                {
                    dv = (double)((const float *)rbuf)[c];
                }
                else if (dtype == GRIC_BIN_DTYPE_FLOAT64)
                {
                    dv = ((const double *)rbuf)[c];
                }
                else if (dtype == GRIC_BIN_DTYPE_UINT32)
                {
                    dv = (double)((const uint32_t *)rbuf)[c];
                }
                else if (dtype == GRIC_BIN_DTYPE_INT32)
                {
                    dv = (double)((const int32_t *)rbuf)[c];
                }
                else if (dtype == GRIC_BIN_DTYPE_UINT16)
                {
                    dv = (double)((const uint16_t *)rbuf)[c];
                }
                else if (dtype == GRIC_BIN_DTYPE_INT16)
                {
                    dv = (double)((const int16_t *)rbuf)[c];
                }
                else if (dtype == GRIC_BIN_DTYPE_UINT8)
                {
                    dv = (double)((const uint8_t *)rbuf)[c];
                }
                else
                {
                    dv = (double)((const int8_t *)rbuf)[c];
                }
                n = snprintf(lbuf + pos, line_cap - pos, custom_fmt, dv);
            }
            else if (dtype == GRIC_BIN_DTYPE_FLOAT32)
            {
                n = snprintf(lbuf + pos, line_cap - pos, "%.6f",
                             (double)((const float *)rbuf)[c]);
            }
            else if (dtype == GRIC_BIN_DTYPE_FLOAT64)
            {
                n = snprintf(lbuf + pos, line_cap - pos, "%.10f", ((const double *)rbuf)[c]);
            }
            else if (dtype == GRIC_BIN_DTYPE_UINT32)
            {
                n = snprintf(lbuf + pos, line_cap - pos, "%u", ((const uint32_t *)rbuf)[c]);
            }
            else if (dtype == GRIC_BIN_DTYPE_INT32)
            {
                n = snprintf(lbuf + pos, line_cap - pos, "%d", ((const int32_t *)rbuf)[c]);
            }
            else if (dtype == GRIC_BIN_DTYPE_UINT16)
            {
                n = snprintf(lbuf + pos, line_cap - pos, "%u",
                             (unsigned int)((const uint16_t *)rbuf)[c]);
            }
            else if (dtype == GRIC_BIN_DTYPE_INT16)
            {
                n = snprintf(lbuf + pos, line_cap - pos, "%d",
                             (int)((const int16_t *)rbuf)[c]);
            }
            else if (dtype == GRIC_BIN_DTYPE_UINT8)
            {
                n = snprintf(lbuf + pos, line_cap - pos, "%u",
                             (unsigned int)((const uint8_t *)rbuf)[c]);
            }
            else
            {
                n = snprintf(lbuf + pos, line_cap - pos, "%d",
                             (int)((const int8_t *)rbuf)[c]);
            }
            if (n < 0 || (size_t)n >= line_cap - pos)
            {
                rc = 1;
                break;
            }
            pos += (size_t)n;
            lbuf[pos++] = (c + 1 < ncols) ? ' ' : '\n';
        }
        if (rc != 0 || fwrite(lbuf, 1, pos, out_fp) != pos)
        {
            rc = 1;
            break;
        }
    }

    free(rbuf);
    free(lbuf);
    return rc;
}

/**
 * print_usage() - Print command-line help for gric-bin2ascii.
 * @prog: Executable name.
 */
static void print_usage(
    const char *prog)
{
    printf("\033[1;36mGRIC Binary-to-ASCII Decoder (gric-bin2ascii)\033[0m\n\n");
    printf("Usage:\n");
    printf("  %s <input.bin> [output.txt] [options]\n\n", prog);
    printf("Options:\n");
    printf("  -header, --header   Include explanatory header comments at start of ASCII file\n");
    printf("  -index, --index     Prepend row / anchor index as first column (0-indexed)\n");
    printf("  -no-index           Do not prepend row index (default for non-anchors)\n");
    printf("  -info, -i           Display header metadata summary without decoding payload\n");
    printf("  -fmt <specifier>    Custom printf formatting specifier (e.g. '%%.8f', '%%g')\n");
    printf("  -v, --verbose       Print decoding summary to stderr\n");
    printf("  -h, --help          Display this help message\n\n");
    printf("Notes:\n");
    printf("  If [output.txt] is omitted or '-', decoded ASCII is piped directly to stdout.\n");
    printf("  Anchors, radii, and membership include index column by default (0-indexed).\n\n");
    printf("Examples:\n");
    printf("  %s spiral.bin -info\n", prog);
    printf("  %s anchors.bin anchors.txt -header\n", prog);
    printf("  %s cluster_radii.bin cluster_radii.txt -header\n", prog);
    printf("  %s frame_membership.bin frame_membership.txt -header\n", prog);
    printf("  %s spiral.bin spiral_reconstructed.txt -header\n", prog);
    printf("  %s dcc.bin - | head -n 10\n", prog);
}

/**
 * write_ascii_header() - Write informative comment header to ASCII output stream.
 * @out:         Destination file stream.
 * @hdr:         GRIC binary header metadata.
 * @comment:     Optional comment string embedded in binary file.
 * @filename:    Optional input filename for type heuristics.
 * @write_index: Non-zero if row/anchor/cluster index is prepended as column 0.
 */
static void write_ascii_header(
    FILE                    *out,
    const gric_bin_header_t *hdr,
    const char              *comment,
    const char              *filename,
    int                      write_index)
{
    if (out == NULL || hdr == NULL)
    {
        return;
    }

    fprintf(out, "# ========================================================\n");
    fprintf(out, "# GRIC Clustering Output (Decoded ASCII)\n");
    if (comment != NULL && comment[0] != '\0')
    {
        fprintf(out, "# Description : %s\n", comment);
    }
    fprintf(out, "# File Type   : %s (type_id: %u)\n",
            gric_bin_file_type_str((gric_bin_file_type_t)hdr->file_type),
            hdr->file_type);
    fprintf(out, "# Data Type   : %s\n",
            gric_bin_data_type_str((gric_bin_data_type_t)hdr->data_type));

    if (hdr->ndim == 1)
    {
        fprintf(out, "# Shape       : [%llu elements]\n",
                (unsigned long long)hdr->dims[0]);
    }
    else if (hdr->ndim == 2)
    {
        fprintf(out, "# Shape       : [%llu rows x %llu columns]\n",
                (unsigned long long)hdr->dims[0],
                (unsigned long long)hdr->dims[1]);
    }
    else
    {
        fprintf(out, "# Dimensions  : %u\n", hdr->ndim);
    }

    switch ((gric_bin_file_type_t)hdr->file_type)
    {
        case GRIC_BIN_TYPE_ANCHORS:
            fprintf(out,
                    "# Content     : Cluster centroids (coordinates)\n"
                    "# Layout      : 1 row per cluster centroid, space-separated coordinates\n");
            if (write_index)
            {
                fprintf(out,
                        "# Columns     : anchor_idx dim_0 .. dim_%llu\n",
                        (unsigned long long)(hdr->dims[1] > 0 ? hdr->dims[1] - 1 : 0));
            }
            else
            {
                fprintf(out,
                        "# Columns     : dim_0 .. dim_%llu\n",
                        (unsigned long long)(hdr->dims[1] > 0 ? hdr->dims[1] - 1 : 0));
            }
            break;
        case GRIC_BIN_TYPE_DCC:
            fprintf(out,
                    "# Content     : Pairwise inter-cluster distance matrix\n"
                    "# Layout      : Symmetric %llu x %llu matrix, entry (i,j) = dist(Ci, Cj)\n"
                    "# Columns     : cluster_0 .. cluster_%llu\n",
                    (unsigned long long)hdr->dims[0],
                    (unsigned long long)hdr->dims[1],
                    (unsigned long long)(hdr->dims[1] > 0 ? hdr->dims[1] - 1 : 0));
            break;
        case GRIC_BIN_TYPE_COUNTS:
            fprintf(out,
                    "# Content     : Cluster visitor counts\n"
                    "# Layout      : 1 row per cluster (integer count of assigned points)\n"
                    "# Column      : sample_count\n");
            break;
        case GRIC_BIN_TYPE_MEMBERSHIP:
            fprintf(out,
                    "# Content     : Sample cluster assignment IDs\n"
                    "# Layout      : 1 row per sample\n");
            if (write_index)
            {
                fprintf(out,
                        "# Columns     : sample_idx cluster_id\n");
            }
            else
            {
                fprintf(out,
                        "# Column      : cluster_id\n");
            }
            break;
        case GRIC_BIN_TYPE_COORDINATES:
            fprintf(out,
                    "# Content     : Input sample coordinates\n"
                    "# Layout      : 1 row per sample, space-separated coordinates\n"
                    "# Columns     : dim_0 .. dim_%llu\n",
                    (unsigned long long)(hdr->dims[1] > 0 ? hdr->dims[1] - 1 : 0));
            break;
        case GRIC_BIN_TYPE_EVALS:
            fprintf(out,
                    "# Content     : Distance evaluation counts\n"
                    "# Layout      : 1 row per sample or cluster\n");
            break;
        case GRIC_BIN_TYPE_GENERIC:
        default:
            if ((comment != NULL && strstr(comment, "radii") != NULL) ||
                (filename != NULL && strstr(filename, "radii") != NULL))
            {
                fprintf(out,
                        "# Content     : Maximum cluster radii\n"
                        "# Layout      : 1 row per cluster (distance threshold rlim)\n");
                if (write_index)
                {
                    fprintf(out,
                            "# Columns     : cluster_idx radius\n");
                }
                else
                {
                    fprintf(out,
                            "# Column      : radius\n");
                }
            }
            else
            {
                fprintf(out,
                        "# Content     : Data matrix\n"
                        "# Layout      : Row-major values separated by spaces\n");
            }
            break;
    }
    fprintf(out, "# ========================================================\n");
}

int main(
    int   argc,
    char *argv[])
{
    if (argc < 2)
    {
        print_usage(argv[0]);
        return (argc == 1) ? 0 : 1;
    }

    const char *input_path = NULL;
    const char *output_path = NULL;
    const char *custom_fmt = NULL;
    int info_only = 0;
    int verbose = 0;
    int write_header = 0;
    int write_index = -1;

    for (int i = 1; i < argc; i++)
    {
        if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0)
        {
            print_usage(argv[0]);
            return 0;
        }
        else if (strcmp(argv[i], "-header") == 0 || strcmp(argv[i], "--header") == 0)
        {
            write_header = 1;
        }
        else if (strcmp(argv[i], "-index") == 0 || strcmp(argv[i], "--index") == 0)
        {
            write_index = 1;
        }
        else if (strcmp(argv[i], "-no-index") == 0)
        {
            write_index = 0;
        }
        else if (strcmp(argv[i], "-info") == 0 || strcmp(argv[i], "-i") == 0)
        {
            info_only = 1;
        }
        else if (strcmp(argv[i], "-v") == 0 || strcmp(argv[i], "--verbose") == 0)
        {
            verbose = 1;
        }
        else if (strcmp(argv[i], "-fmt") == 0)
        {
            if (i + 1 >= argc)
            {
                fprintf(stderr, "Error: -fmt requires a format specifier.\n");
                return 1;
            }
            custom_fmt = argv[++i];
            if (!is_valid_float_fmt(custom_fmt))
            {
                fprintf(stderr, "Error: Invalid -fmt specifier '%s'\n", custom_fmt);
                return 1;
            }
        }
        else if (argv[i][0] != '-')
        {
            if (input_path == NULL)
            {
                input_path = argv[i];
            }
            else if (output_path == NULL)
            {
                output_path = argv[i];
            }
        }
    }

    if (input_path == NULL)
    {
        fprintf(stderr, "Error: Input binary file <input.bin> is required.\n");
        return 1;
    }

    FILE *in_fp = fopen(input_path, "rb");
    if (in_fp == NULL)
    {
        fprintf(stderr, "Error: Cannot open input file '%s'\n", input_path);
        return 1;
    }

    gric_bin_header_t hdr;
    char *comment = NULL;
    if (gric_bin_read_header(in_fp, &hdr, &comment) != 0)
    {
        fclose(in_fp);
        fprintf(stderr, "Error: '%s' is not a valid GRIC binary file.\n", input_path);
        return 1;
    }

    if (info_only)
    {
        gric_bin_print_header_info(stdout, &hdr, comment);
        if (comment != NULL)
        {
            free(comment);
        }
        fclose(in_fp);
        return 0;
    }

    if (write_index == -1)
    {
        int is_anchors = (hdr.file_type == GRIC_BIN_TYPE_ANCHORS ||
                          (input_path != NULL && strstr(input_path, "anchors") != NULL));
        int is_radii = ((comment != NULL && strstr(comment, "radii") != NULL) ||
                        (input_path != NULL && strstr(input_path, "radii") != NULL));
        int is_membership = (hdr.file_type == GRIC_BIN_TYPE_MEMBERSHIP ||
                             (input_path != NULL && strstr(input_path, "membership") != NULL));

        write_index = (is_anchors || is_radii || is_membership) ? 1 : 0;
    }

    FILE *out_fp = stdout;
    int close_out = 0;
    if (output_path != NULL && strcmp(output_path, "-") != 0)
    {
        out_fp = fopen(output_path, "w");
        if (out_fp == NULL)
        {
            if (comment != NULL) free(comment);
            fclose(in_fp);
            fprintf(stderr, "Error: Cannot open output file '%s' for writing.\n", output_path);
            return 1;
        }
        close_out = 1;
    }

    char *iobuf = (char *)malloc(1024 * 1024);
    if (iobuf != NULL)
    {
        setvbuf(out_fp, iobuf, _IOFBF, 1024 * 1024);
    }

    size_t nrows = (hdr.dims[0] > 0) ? (size_t)hdr.dims[0] : 1;
    size_t ncols = 1;
    for (uint16_t ax = 1; ax < hdr.ndim && ax < 4; ax++)
    {
        if (hdr.dims[ax] > 0)
        {
            ncols *= (size_t)hdr.dims[ax];
        }
    }
    size_t total_elements = (size_t)hdr.num_elements;
    if (nrows * ncols != total_elements)
    {
        if (ncols == 0)
        {
            ncols = 1;
        }
        nrows = total_elements / ncols;
    }

    gric_bin_data_type_t dtype = (gric_bin_data_type_t)hdr.data_type;
    if (write_header)
    {
        write_ascii_header(out_fp, &hdr, comment, input_path, write_index);
    }

    int rc = decode_binary_rows(in_fp, out_fp, dtype, nrows, ncols, write_index, custom_fmt);
    if (fflush(out_fp) != 0 || ferror(out_fp))
    {
        rc = 1;
    }

    if (comment != NULL)
    {
        free(comment);
    }
    fclose(in_fp);
    if (close_out && fclose(out_fp) != 0)
    {
        rc = 1;
    }
    free(iobuf);

    if (verbose && rc == 0)
    {
        fprintf(stderr, "Decoded %lu rows x %lu cols (%lu elements) from '%s'\n",
                (unsigned long)nrows, (unsigned long)ncols,
                (unsigned long)total_elements, input_path);
    }
    return rc;
}
