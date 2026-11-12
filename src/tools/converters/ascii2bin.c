/**
 * @file ascii2bin.c
 * @brief Utility to encode ASCII tables and coordinates into self-describing GRIC binary format.
 */

#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <ctype.h>
#include <stdint.h>
#include "gric_bin_io.h"

#define STREAM_CHUNK_ELEMS 65536U

typedef struct
{
    const char           *input_path;
    const char           *output_path;
    char                  auto_output_path[1024];
    const char           *type_str;
    const char           *comment_str;
    gric_bin_data_type_t  dtype;
    int                   explicit_dim;
    int                   verbose;
    int                   has_index;
} Ascii2BinConfig;

/**
 * print_usage() - Print command-line help for gric-ascii2bin.
 * @prog: Executable name.
 */
static void print_usage(
    const char *prog)
{
    printf("\033[1;36mGRIC ASCII-to-Binary Converter (gric-ascii2bin)\033[0m\n\n");
    printf("Usage:\n");
    printf("  %s <input.txt> <output.bin> [options]\n\n", prog);
    printf("Options:\n");
    printf("  -type <type>        Semantic type: anchors, dcc, membership, counts, coords\n");
    printf("  -has-index          Skip first column (e.g. anchor_idx or row index)\n");
    printf("  -no-index           Do not skip first column\n");
    printf("  -double             Encode floating-point as float64 (default: float32)\n");
    printf("  -uint32             Encode as unsigned 32-bit integers\n");
    printf("  -int32              Encode as signed 32-bit integers\n");
    printf("  -uint16, -sq16      Encode as unsigned 16-bit integers (SQ16)\n");
    printf("  -int16, -eq16       Encode as signed 16-bit integers (EQ16)\n");
    printf("  -dim <D>            Explicit column count (default: auto-detected)\n");
    printf("  -comment <text>     Embed description string in header\n");
    printf("  -v, --verbose       Print verbose encoding details\n");
    printf("  -h, --help          Display this help message\n\n");
    printf("Examples:\n");
    printf("  %s 2Dspiral.txt spiral.bin -type coords\n", prog);
    printf("  %s dcc.txt dcc.bin -type dcc -double\n", prog);
    printf("  %s frame_membership.txt membership.bin -type membership -uint32\n", prog);
}

/**
 * count_tokens_in_line() - Count whitespace-separated numbers in a line.
 * @line: Input string.
 *
 * Return: Number of numeric tokens.
 */
static size_t count_tokens_in_line(
    const char *line)
{
    size_t count = 0;
    const char *p = line;

    while (*p != '\0')
    {
        while (*p != '\0' && isspace((unsigned char)*p))
        {
            p++;
        }
        if (*p == '\0' || *p == '#' || (p[0] == '/' && p[1] == '/'))
        {
            break;
        }
        count++;
        while (*p != '\0' && !isspace((unsigned char)*p))
        {
            p++;
        }
    }

    return count;
}

/**
 * parse_cli_args() - Parse CLI options into Ascii2BinConfig.
 * @argc: Argument count.
 * @argv: Argument vector.
 * @cfg:  Config structure to populate.
 *
 * Return: 0 on success, 1 on error, 2 if help displayed.
 */
static int parse_cli_args(
    int              argc,
    char            *argv[],
    Ascii2BinConfig *cfg)
{
    memset(cfg, 0, sizeof(Ascii2BinConfig));
    cfg->dtype = GRIC_BIN_DTYPE_FLOAT32;
    cfg->has_index = -1;

    for (int ii = 1; ii < argc; ii++)
    {
        if (strcmp(argv[ii], "-h") == 0 || strcmp(argv[ii], "--help") == 0)
        {
            print_usage(argv[0]);
            return 2;
        }
        if (strcmp(argv[ii], "-v") == 0 || strcmp(argv[ii], "--verbose") == 0)
        {
            cfg->verbose = 1;
        }
        else if (strcmp(argv[ii], "-has-index") == 0 || strcmp(argv[ii], "--has-index") == 0)
        {
            cfg->has_index = 1;
        }
        else if (strcmp(argv[ii], "-no-index") == 0)
        {
            cfg->has_index = 0;
        }
        else if (strcmp(argv[ii], "-double") == 0)
        {
            cfg->dtype = GRIC_BIN_DTYPE_FLOAT64;
        }
        else if (strcmp(argv[ii], "-uint32") == 0)
        {
            cfg->dtype = GRIC_BIN_DTYPE_UINT32;
        }
        else if (strcmp(argv[ii], "-int32") == 0)
        {
            cfg->dtype = GRIC_BIN_DTYPE_INT32;
        }
        else if (strcmp(argv[ii], "-uint16") == 0 || strcmp(argv[ii], "-sq16") == 0)
        {
            cfg->dtype = GRIC_BIN_DTYPE_UINT16;
        }
        else if (strcmp(argv[ii], "-int16") == 0 || strcmp(argv[ii], "-eq16") == 0)
        {
            cfg->dtype = GRIC_BIN_DTYPE_INT16;
        }
        else if (strcmp(argv[ii], "-type") == 0 && ii + 1 < argc)
        {
            cfg->type_str = argv[++ii];
        }
        else if (strcmp(argv[ii], "-comment") == 0 && ii + 1 < argc)
        {
            cfg->comment_str = argv[++ii];
        }
        else if (strcmp(argv[ii], "-dim") == 0 && ii + 1 < argc)
        {
            cfg->explicit_dim = atoi(argv[++ii]);
        }
        else if (argv[ii][0] != '-')
        {
            if (cfg->input_path == NULL)
            {
                cfg->input_path = argv[ii];
            }
            else if (cfg->output_path == NULL)
            {
                cfg->output_path = argv[ii];
            }
        }
    }

    if (cfg->input_path != NULL && cfg->output_path == NULL)
    {
        const char *last_slash = strrchr(cfg->input_path, '/');
        const char *dot = strrchr(cfg->input_path, '.');
        if (dot != NULL && (last_slash == NULL || dot > last_slash + 1))
        {
            int stem_len = (int)(dot - cfg->input_path);
            snprintf(cfg->auto_output_path, sizeof(cfg->auto_output_path),
                     "%.*s.bin", stem_len, cfg->input_path);
        }
        else
        {
            snprintf(cfg->auto_output_path, sizeof(cfg->auto_output_path),
                     "%s.bin", cfg->input_path);
        }
        cfg->output_path = cfg->auto_output_path;
    }
    else if (cfg->output_path != NULL)
    {
        const char *last_slash = strrchr(cfg->output_path, '/');
        const char *dot = strrchr(cfg->output_path, '.');
        if (dot == NULL || (last_slash != NULL && dot <= last_slash + 1))
        {
            snprintf(cfg->auto_output_path, sizeof(cfg->auto_output_path),
                     "%s.bin", cfg->output_path);
            cfg->output_path = cfg->auto_output_path;
        }
    }

    if (cfg->input_path == NULL || cfg->output_path == NULL)
    {
        fprintf(stderr, "Error: <input.txt> is required.\n");
        return 1;
    }
    return 0;
}

/**
 * infer_file_type() - Deduce semantic file type from type argument or filename.
 * @cfg:   Configuration options.
 * @ncols: Detected column count.
 *
 * Return: Inferred gric_bin_file_type_t enum value.
 */
static gric_bin_file_type_t infer_file_type(
    const Ascii2BinConfig *cfg,
    size_t                 ncols)
{
    gric_bin_file_type_t ftype = gric_bin_file_type_from_str(cfg->type_str);
    if (ftype != GRIC_BIN_TYPE_GENERIC)
    {
        return ftype;
    }
    if (strstr(cfg->input_path, "dcc") != NULL)
    {
        return GRIC_BIN_TYPE_DCC;
    }
    if (strstr(cfg->input_path, "anchor") != NULL || strstr(cfg->input_path, "centroid") != NULL)
    {
        return GRIC_BIN_TYPE_ANCHORS;
    }
    if (strstr(cfg->input_path, "membership") != NULL || strstr(cfg->input_path, "assign") != NULL)
    {
        return GRIC_BIN_TYPE_MEMBERSHIP;
    }
    if (strstr(cfg->input_path, "count") != NULL)
    {
        return GRIC_BIN_TYPE_COUNTS;
    }
    if (ncols >= 2)
    {
        return GRIC_BIN_TYPE_COORDINATES;
    }
    return GRIC_BIN_TYPE_GENERIC;
}

/**
 * store_typed_elem() - Store one parsed double into a typed chunk buffer at @idx.
 */
static inline void store_typed_elem(
    void                 *chunk_buf,
    gric_bin_data_type_t  dtype,
    size_t                idx,
    double                val)
{
    if (dtype == GRIC_BIN_DTYPE_FLOAT32)
    {
        ((float *)chunk_buf)[idx] = (float)val;
    }
    else if (dtype == GRIC_BIN_DTYPE_FLOAT64)
    {
        ((double *)chunk_buf)[idx] = val;
    }
    else if (dtype == GRIC_BIN_DTYPE_UINT32)
    {
        ((uint32_t *)chunk_buf)[idx] = (uint32_t)val;
    }
    else if (dtype == GRIC_BIN_DTYPE_INT32)
    {
        ((int32_t *)chunk_buf)[idx] = (int32_t)val;
    }
    else if (dtype == GRIC_BIN_DTYPE_UINT16)
    {
        ((uint16_t *)chunk_buf)[idx] = (uint16_t)val;
    }
    else if (dtype == GRIC_BIN_DTYPE_INT16)
    {
        ((int16_t *)chunk_buf)[idx] = (int16_t)val;
    }
}

/**
 * stream_row_tokens() - Parse one data line directly into @chunk_buf, flushing when full.
 */
static int stream_row_tokens(
    const char           *p,
    size_t                ncols,
    int                   has_index,
    gric_bin_data_type_t  dtype,
    size_t                elem_sz,
    void                 *chunk_buf,
    size_t               *chunk_used,
    size_t               *num_elements,
    FILE                 *out_fp)
{
    char *endptr = NULL;
    if (has_index)
    {
        (void)strtod(p, &endptr);
        if (endptr == p)
        {
            return 0;
        }
        p = endptr;
    }

    size_t parsed = 0;
    for (size_t cc = 0; cc < ncols; cc++)
    {
        double val = strtod(p, &endptr);
        if (p == endptr)
        {
            break;
        }
        p = endptr;
        store_typed_elem(chunk_buf, dtype, *chunk_used, val);
        (*chunk_used)++;
        (*num_elements)++;
        parsed++;

        if (*chunk_used == STREAM_CHUNK_ELEMS)
        {
            if (fwrite(chunk_buf, elem_sz, STREAM_CHUNK_ELEMS, out_fp) != STREAM_CHUNK_ELEMS)
            {
                return -1;
            }
            *chunk_used = 0;
        }
    }
    return (parsed > 0) ? 1 : 0;
}

/**
 * populate_bin_header() - Fill GRIC binary header metadata for @nrows x @ncols payload.
 */
static void populate_bin_header(
    gric_bin_header_t    *hdr,
    const Ascii2BinConfig *cfg,
    gric_bin_file_type_t  ftype,
    size_t                nrows,
    size_t                ncols,
    size_t                num_elements,
    size_t                elem_sz)
{
    memset(hdr, 0, sizeof(*hdr));
    memcpy(hdr->magic, GRIC_BIN_MAGIC, 4);
    hdr->version = GRIC_BIN_VERSION;
    hdr->endian = GRIC_BIN_ENDIAN_LITTLE;
    size_t comment_len = (cfg->comment_str != NULL) ? strlen(cfg->comment_str) : 0;
    hdr->header_bytes = (uint16_t)(GRIC_BIN_HEADER_DEFAULT_SIZE + comment_len);
    hdr->file_type = (uint8_t)ftype;
    hdr->data_type = (uint8_t)cfg->dtype;
    hdr->flags = GRIC_BIN_FLAG_ROW_MAJOR;
    hdr->num_elements = num_elements;
    hdr->data_bytes = num_elements * elem_sz;
    hdr->ndim = (ncols == 1) ? 1 : 2;
    hdr->dims[0] = nrows;
    if (ncols > 1)
    {
        hdr->dims[1] = ncols;
    }
}

/**
 * convert_ascii_to_bin() - Single-pass streaming converter from ASCII table to GRIC .bin.
 * @cfg: Converter options.
 *
 * Return: 0 on success, non-zero on error.
 */
static int convert_ascii_to_bin(
    Ascii2BinConfig *cfg)
{
    size_t elem_sz = gric_bin_data_type_size(cfg->dtype);
    if (elem_sz == 0)
    {
        fprintf(stderr, "Error: Unsupported output data type\n");
        return 1;
    }

    FILE *in_fp = fopen(cfg->input_path, "r");
    if (in_fp == NULL)
    {
        fprintf(stderr, "Error: Cannot open input file '%s'\n", cfg->input_path);
        return 1;
    }

    char  *in_iobuf = (char *)malloc(1024 * 1024);
    if (in_iobuf != NULL)
    {
        setvbuf(in_fp, in_iobuf, _IOFBF, 1024 * 1024);
    }

    char  *line = NULL;
    size_t line_cap = 0;
    size_t ncols = (cfg->explicit_dim > 0) ? (size_t)cfg->explicit_dim : 0;
    size_t nrows = 0;
    size_t num_elements = 0;
    size_t chunk_used = 0;
    FILE  *out_fp = NULL;
    void  *chunk_buf = malloc(STREAM_CHUNK_ELEMS * elem_sz);
    int    rc = 0;

    if (chunk_buf == NULL)
    {
        fclose(in_fp);
        free(in_iobuf);
        return 1;
    }

    gric_bin_header_t hdr;
    gric_bin_file_type_t ftype = GRIC_BIN_TYPE_GENERIC;

    while (getline(&line, &line_cap, in_fp) != -1)
    {
        char *p = line;
        while (*p != '\0' && isspace((unsigned char)*p))
        {
            p++;
        }
        if (*p == '\0')
        {
            continue;
        }
        if (*p == '#' || (p[0] == '/' && p[1] == '/'))
        {
            if (cfg->has_index == -1 && (strstr(p, "anchor_idx") != NULL ||
                                         strstr(p, "cluster_idx") != NULL ||
                                         strstr(p, "row_idx") != NULL ||
                                         strstr(p, "sample_idx") != NULL))
            {
                cfg->has_index = 1;
            }
            continue;
        }
        if (cfg->has_index == -1)
        {
            cfg->has_index = 0;
        }

        if (out_fp == NULL)
        {
            size_t total = count_tokens_in_line(p);
            if (total == 0 || (cfg->has_index && total <= 1))
            {
                continue;
            }
            if (ncols == 0)
            {
                ncols = cfg->has_index ? (total - 1) : total;
            }
            ftype = infer_file_type(cfg, ncols);
            populate_bin_header(&hdr, cfg, ftype, 0, ncols, 0, elem_sz);
            out_fp = fopen(cfg->output_path, "wb");
            if (out_fp == NULL || gric_bin_write_header(out_fp, &hdr, cfg->comment_str) != 0)
            {
                fprintf(stderr, "Error: Cannot create output file '%s'\n", cfg->output_path);
                rc = 1;
                break;
            }
        }

        int step = stream_row_tokens(p, ncols, cfg->has_index, cfg->dtype, elem_sz,
                                     chunk_buf, &chunk_used, &num_elements, out_fp);
        if (step < 0)
        {
            rc = 1;
            break;
        }
        if (step > 0)
        {
            nrows++;
        }
    }

    free(line);
    fclose(in_fp);
    free(in_iobuf);

    if (rc == 0 && (out_fp == NULL || num_elements == 0 || nrows == 0))
    {
        fprintf(stderr, "Error: Failed to parse input file '%s'\n", cfg->input_path);
        rc = 1;
    }
    if (rc == 0 && chunk_used > 0 &&
        fwrite(chunk_buf, elem_sz, chunk_used, out_fp) != chunk_used)
    {
        rc = 1;
    }
    free(chunk_buf);

    if (rc == 0)
    {
        if (num_elements % nrows == 0)
        {
            ncols = num_elements / nrows;
        }
        populate_bin_header(&hdr, cfg, ftype, nrows, ncols, num_elements, elem_sz);
        if (fflush(out_fp) != 0 || fseek(out_fp, 0, SEEK_SET) != 0 ||
            gric_bin_write_header(out_fp, &hdr, cfg->comment_str) != 0)
        {
            rc = 1;
        }
    }
    if (out_fp != NULL && fclose(out_fp) != 0)
    {
        rc = 1;
    }
    if (rc == 0 && cfg->verbose)
    {
        printf("Successfully encoded '%s' -> '%s'\n", cfg->input_path, cfg->output_path);
        gric_bin_print_header_info(stdout, &hdr, cfg->comment_str);
    }
    return rc;
}

int main(
    int   argc,
    char *argv[])
{
    if (argc < 2)
    {
        print_usage(argv[0]);
        return 0;
    }

    Ascii2BinConfig cfg;
    int parse_rc = parse_cli_args(argc, argv, &cfg);
    if (parse_rc != 0)
    {
        return (parse_rc == 2) ? 0 : 1;
    }

    return convert_ascii_to_bin(&cfg);
}
