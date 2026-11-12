/**
 * @file mktestseq.c
 * @brief Synthetic sequence coordinate generator tool.
 */

#define _POSIX_C_SOURCE 200809L
#include "gric_gen_patterns.h"
#include "gric_bin_header.h"
#include "gric_bin_io.h"
#include "cli_colors.h"
#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

void print_args_on_error(
    int   argc,
    char *argv[])
{
    fprintf(stderr, "\nProgram arguments:\n");
    for (int i = 0; i < argc; i++)
    {
        fprintf(stderr, "  argv[%d] = \"%s\"\n", i, argv[i]);
    }
    fprintf(stderr, "\n");
} // print_args_on_error

static void print_usage(
    const char *progname)
{
    fprintf(stderr, "Usage: %s <N> <output_file> <pattern> [options]\n", progname);
} // print_usage

static void print_help(
    const char *progname)
{
    printf("%sNAME%s\n", ansi_bold_cyan, ansi_reset);
    printf("  %sgric-mktxtseq%s - Synthetic sequence generator for testing\n\n",
           ansi_bold_green, ansi_reset);

    printf("%sUSAGE%s\n", ansi_bold_cyan, ansi_reset);
    printf("  %s%s%s %s<N>%s %s<output_file>%s %s<pattern>%s %s[options]%s\n\n", ansi_bold_green,
           progname, ansi_reset, ansi_color_magenta, ansi_reset, ansi_color_magenta, ansi_reset,
           ansi_color_magenta, ansi_reset, ansi_color_grey, ansi_reset);

    printf("%sDESCRIPTION%s\n", ansi_bold_cyan, ansi_reset);
    printf("  Generates synthetic coordinate sequences (walk, spiral, circle, etc.).\n\n");

    printf("%sOPTIONS%s\n", ansi_bold_cyan, ansi_reset);
    printf("  %s-repeat%s %s<M>%s          Repeat the pattern M times\n", ansi_color_green,
           ansi_reset, ansi_color_magenta, ansi_reset);
    printf("  %s-noise%s %s<R>%s           Add random noise with radius R to each point\n",
           ansi_color_green, ansi_reset, ansi_color_magenta, ansi_reset);
    printf("  %s-shuffle%s             Shuffle the order of generated points\n",
           ansi_color_green, ansi_reset);
    printf("  %s-seed%s %s<S>%s            Random seed for reproducible sequences\n\n",
           ansi_color_green, ansi_reset, ansi_color_magenta, ansi_reset);
    printf("  Patterns:\n");
    printf("    %s[ND]random%s         Uniform random in hypercube (%sdefault:%s%s 2D%s)\n",
           ansi_color_green, ansi_reset, ansi_color_cyan, ansi_reset, ansi_color_cyan, ansi_reset);
    printf("    %s[ND]sphere%s         Random points on unit hypersphere surface\n",
           ansi_color_green, ansi_reset);
    printf("    %s[ND]walk[S]%s        Random walk (%sS = step size%s, %sdefault:%s%s 0.1%s)\n",
           ansi_color_green, ansi_reset, ansi_color_grey, ansi_reset, ansi_color_cyan, ansi_reset,
           ansi_color_cyan, ansi_reset);
    printf("    %s[ND]spiral[L]%s      Spiral (%sL = loops%s, %sdefault:%s%s 2.0%s)\n",
           ansi_color_green, ansi_reset, ansi_color_grey, ansi_reset, ansi_color_cyan, ansi_reset,
           ansi_color_cyan, ansi_reset);
    printf("    %s[ND]circle[P]%s      Circle (%sP = period%s)\n\n",
           ansi_color_green, ansi_reset, ansi_color_grey, ansi_reset);

    printf("%sEXAMPLES%s\n", ansi_bold_cyan, ansi_reset);
    printf("  %s$%s %s%s%s 1000 test_walk.txt 2Dwalk\n", ansi_color_grey, ansi_reset,
           ansi_bold_green, progname, ansi_reset);
    cli_print_color_mode();
} // print_help

/**
 * write_sequence_output() - Write generated coordinates to binary or ASCII file.
 * @f:            Open file pointer.
 * @final_buffer: Array of generated coordinate values.
 * @total_points: Total number of frames / points.
 * @dim:          Dimensionality of points.
 * @is_bin_out:   Non-zero if binary format (.bin), zero for plain text.
 *
 * Return: 0 on success, non-zero on failure.
 */
static int write_sequence_output(
    FILE         *f,
    const double *final_buffer,
    long          total_points,
    int           dim,
    int           is_bin_out)
{
    if (is_bin_out)
    {
        gric_bin_header_t hdr;
        memset(&hdr, 0, sizeof(hdr));
        hdr.file_type = GRIC_BIN_TYPE_COORDINATES;
        hdr.data_type = GRIC_BIN_DTYPE_FLOAT32;
        hdr.flags = GRIC_BIN_FLAG_ROW_MAJOR;
        hdr.ndim = 2;
        hdr.dims[0] = (uint64_t)total_points;
        hdr.dims[1] = (uint64_t)dim;
        hdr.num_elements = (uint64_t)total_points * (uint64_t)dim;
        hdr.data_bytes = hdr.num_elements * sizeof(float);

        if (gric_bin_write_header(f, &hdr, "Generated synthetic sequence") != 0)
        {
            fprintf(stderr, "Error: Failed to write GRIC binary header\n");
            return 1;
        }

        float *fbuf = (float *)malloc(hdr.num_elements * sizeof(float));
        if (fbuf == NULL)
        {
            fprintf(stderr, "Error: Out of memory writing binary sequence\n");
            return 1;
        }
        for (long i = 0; i < total_points * dim; i++)
        {
            fbuf[i] = (float)final_buffer[i];
        }
        if (fwrite(fbuf, sizeof(float), hdr.num_elements, f) != hdr.num_elements)
        {
            free(fbuf);
            return 1;
        }
        free(fbuf);
    }
    else
    {
        for (long i = 0; i < total_points; i++)
        {
            for (int d = 0; d < dim; d++)
            {
                fprintf(f, "%.6f%s", final_buffer[i * dim + d],
                        (d == dim - 1) ? "" : " ");
            }
            fprintf(f, "\n");
        }
    }

    return 0;
} // write_sequence_output

static void parse_pattern_spec(
    const char      *raw_pattern,
    long             n_points,
    GeneratorConfig *config)
{
    char pat_buf[128];
    snprintf(pat_buf, sizeof(pat_buf), "%s", raw_pattern ? raw_pattern : "2Drandom");
    char *pattern_str = pat_buf;

    config->type = GEN_RANDOM;
    config->dim = 2;
    config->param = 0.0;

    char *dim_end = strchr(pattern_str, 'D');
    if (dim_end != NULL)
    {
        *dim_end = '\0';
        config->dim = atoi(pattern_str);
        pattern_str = dim_end + 1;
    }
    if (config->dim < 1)
    {
        config->dim = 2;
    }

    if (strncmp(pattern_str, "randexp", 7) == 0 || strncmp(pattern_str, "randExp", 7) == 0)
    {
        config->type = GEN_RAND_EXP;
    }
    else if (strncmp(pattern_str, "random", 6) == 0)
    {
        config->type = GEN_RANDOM;
    }
    else if (strncmp(pattern_str, "sphere", 6) == 0)
    {
        config->type = GEN_SPHERE;
    }
    else if (strncmp(pattern_str, "walk", 4) == 0)
    {
        config->type = GEN_WALK;
        config->param = pattern_str[4] ? atof(pattern_str + 4) : 0.1;
    }
    else if (strncmp(pattern_str, "circle", 6) == 0)
    {
        config->type = GEN_CIRCLE;
        config->param = pattern_str[6] ? atof(pattern_str + 6) : (double)n_points;
    }
    else if (strncmp(pattern_str, "spiral", 6) == 0)
    {
        config->type = GEN_SPIRAL;
        config->param = pattern_str[6] ? atof(pattern_str + 6) : 2.0;
    }
    else if (strncmp(pattern_str, "star", 4) == 0)
    {
        config->type = GEN_STAR;
        config->param = pattern_str[4] ? atof(pattern_str + 4) : 20.0;
    }
    else if (strncmp(pattern_str, "concentric_dense", 16) == 0)
    {
        config->type = GEN_CONCENTRIC_DENSE;
        config->param = pattern_str[16] ? atof(pattern_str + 16) : 10.0;
    }
    else if (strncmp(pattern_str, "concentric", 10) == 0)
    {
        config->type = GEN_CONCENTRIC;
        config->param = pattern_str[10] ? atof(pattern_str + 10) : 5.0;
    }
    else if (strncmp(pattern_str, "tree", 4) == 0)
    {
        config->type = GEN_TREE;
        config->param = pattern_str[4] ? atof(pattern_str + 4) : 0.0;
        if (config->dim < 5)
        {
            config->dim = 5;
        }
    }
} // parse_pattern_spec

int main(
    int   argc,
    char *argv[])
{
    cli_colors_init();

    // Check for help option early
    for (int i = 1; i < argc; i++)
    {
        if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0)
        {
            print_help(argv[0]);
            return 0;
        }
    }

    if (argc < 3)
    {
        fprintf(stderr, "Error: Missing required arguments.\n");
        print_usage(argv[0]);
        print_args_on_error(argc, argv);
        return 1;
    }

    long n_points = atol(argv[1]);
    char *filename = argv[2];
    const char *pattern_str = "2Drandom";

    long   repeats = 1;
    double noise_radius = 0.0;
    int    shuffle = 0;
    unsigned int seed = 0;
    int    seed_specified = 0;

    // Parse arguments
    for (int i = 3; i < argc; i++)
    {
        if (strcmp(argv[i], "-repeat") == 0)
        {
            if (i + 1 >= argc)
            {
                fprintf(stderr, "Error: -repeat requires an integer count\n");
                return 1;
            }
            repeats = atol(argv[++i]);
        }
        else if (strcmp(argv[i], "-noise") == 0)
        {
            if (i + 1 >= argc)
            {
                fprintf(stderr, "Error: -noise requires a float radius\n");
                return 1;
            }
            noise_radius = atof(argv[++i]);
        }
        else if (strcmp(argv[i], "-shuffle") == 0)
        {
            shuffle = 1;
        }
        else if (strcmp(argv[i], "-seed") == 0 || strcmp(argv[i], "-s") == 0)
        {
            if (i + 1 >= argc)
            {
                fprintf(stderr, "Error: %s requires an integer seed\n", argv[i]);
                return 1;
            }
            seed = (unsigned int)strtoul(argv[++i], NULL, 10);
            seed_specified = 1;
        }
        else if (argv[i][0] == '-')
        {
            fprintf(stderr, "Error: Unknown option: %s\n", argv[i]);
            return 1;
        }
        else
        {
            pattern_str = argv[i];
        }
    }

    if (n_points <= 0 || repeats <= 0)
    {
        fprintf(stderr, "Error: N and repeat count must be positive integers.\n");
        return 1;
    }

    GeneratorConfig config;
    parse_pattern_spec(pattern_str, n_points, &config);

    int is_bin_out = 0;
    const char *ext = strrchr(filename, '.');
    if (ext != NULL && strcmp(ext, ".bin") == 0)
    {
        is_bin_out = 1;
    }
    else if (ext == NULL)
    {
        is_bin_out = 1;
    }

    FILE *f = fopen(filename, is_bin_out ? "wb" : "w");
    if (!f)
    {
        perror("Failed to open output file");
        return 1;
    }

    if (seed_specified)
    {
        gric_gen_seed((uint64_t)seed);
    }
    else
    {
        srand((unsigned int)time(NULL));
    }

    long total_points = n_points * repeats;

    double *base_buffer = (double *)malloc((size_t)n_points * (size_t)config.dim * sizeof(double));
    double *current_walk = (double *)calloc((size_t)config.dim, sizeof(double));
    if (base_buffer == NULL || current_walk == NULL)
    {
        fprintf(stderr, "Error: Out of memory allocating sequence buffer\n");
        free(base_buffer);
        free(current_walk);
        fclose(f);
        return 1;
    }

    for (long i = 0; i < n_points; i++)
    {
        double *pt = &base_buffer[i * config.dim];
        switch (config.type)
        {
            case GEN_WALK:
                gen_walk_point(current_walk, config.param, config.dim);
                memcpy(pt, current_walk, (size_t)config.dim * sizeof(double));
                break;
            case GEN_CIRCLE:
                gen_circle_point(pt, i, config.param, config.dim);
                break;
            case GEN_SPIRAL:
                gen_spiral_point(pt, i, n_points, config.param, config.dim);
                break;
            case GEN_SPHERE:
                gen_sphere_point(pt, config.dim);
                break;
            case GEN_STAR:
                gen_star_point(pt, i, n_points, config.param, config.dim);
                break;
            case GEN_CONCENTRIC:
                gen_concentric_point(pt, i, n_points, config.param, config.dim);
                break;
            case GEN_TREE:
                gen_tree_point(pt, i, n_points, config.param, config.dim);
                break;
            case GEN_CONCENTRIC_DENSE:
                gen_concentric_dense_point(pt, i, n_points, config.param, config.dim);
                break;
            case GEN_RAND_EXP:
                gen_randexp_point(pt, config.dim);
                break;
            case GEN_RANDOM:
            default:
                gen_random_point(pt, config.dim);
                break;
        }
    }
    free(current_walk);

    double *final_buffer =
        (double *)malloc((size_t)total_points * (size_t)config.dim * sizeof(double));
    if (final_buffer == NULL)
    {
        fprintf(stderr, "Error: Out of memory allocating output sequence buffer\n");
        free(base_buffer);
        fclose(f);
        return 1;
    }

    for (long r = 0; r < repeats; r++)
    {
        for (long i = 0; i < n_points; i++)
        {
            long dest_idx = r * n_points + i;
            for (int d = 0; d < config.dim; d++)
            {
                double val = base_buffer[i * config.dim + d];
                if (noise_radius > 0.0)
                {
                    val += (2.0 * rand_double() - 1.0) * noise_radius; // Uniform noise
                }
                final_buffer[dest_idx * config.dim + d] = val;
            }
        }
    }
    free(base_buffer);

    if (shuffle)
    {
        for (long i = total_points - 1; i > 0; i--)
        {
            long j = (long)(rand_double() * (double)(i + 1));
            for (int d = 0; d < config.dim; d++)
            {
                double temp = final_buffer[i * config.dim + d];
                final_buffer[i * config.dim + d] = final_buffer[j * config.dim + d];
                final_buffer[j * config.dim + d] = temp;
            }
        }
    }

    int write_status = write_sequence_output(
        f, final_buffer, total_points, config.dim, is_bin_out);
    free(final_buffer);
    fclose(f);
    return write_status;
}
