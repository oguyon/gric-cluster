/**
 * @file mkclusteredfile.c
 * @brief Clustered output file reconstruction utility.
 *
 * Reconstructs a full clustered file by matching the original frame coordinates with
 * their cluster membership assignments.
 *
 * Main Functions:
 * - main: Entry point of the reconstruction tool.
 */
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "cli_colors.h"



static void print_usage(const char *progname)
{
    fprintf(stderr, "Usage: %s <input_file> <membership_file> <output_file> [options]\n",
            progname);
} // print_usage



void print_help(const char *progname)
{
    printf("%sNAME%s\n", ansi_bold_cyan, ansi_reset);
    printf("  %sgric-mkclusteredfile%s - Reconstructs clustered files from membership lists\n\n",
           ansi_bold_green, ansi_reset);

    printf("%sUSAGE%s\n", ansi_bold_cyan, ansi_reset);
    printf("  %s%s%s %s<input_file>%s %s<membership_file>%s %s<output_file>%s %s[options]%s\n\n",
           ansi_bold_green, progname, ansi_reset, ansi_color_magenta, ansi_reset,
           ansi_color_magenta, ansi_reset, ansi_color_magenta, ansi_reset, ansi_color_grey,
           ansi_reset);

    printf("%sDESCRIPTION%s\n", ansi_bold_cyan, ansi_reset);
    printf("  Reconstructs a clustered output file from the original input coordinates\n");
    printf("  and a frame_membership.txt file.\n");
    printf("  It infers anchors as the first frame encountered for each cluster ID.\n\n");

    printf("%sOPTIONS%s\n", ansi_bold_cyan, ansi_reset);
    printf("  %s-rlim%s %s<val>%s          Specify radius limit to write to header\n",
           ansi_color_green, ansi_reset, ansi_color_magenta, ansi_reset);
    printf("  %s-h, --help%s           Show this help message\n\n", ansi_color_green, ansi_reset);
    printf("  Arguments:\n");
    printf("    %s<input_file>%s       Input coordinates file\n",
           ansi_color_magenta, ansi_reset);
    printf("    %s<membership_file>%s  Frame membership file (index cluster_id)\n",
           ansi_color_magenta, ansi_reset);
    printf("    %s<output_file>%s      Output clustered filename\n\n",
           ansi_color_magenta, ansi_reset);

    printf("%sEXAMPLES%s\n", ansi_bold_cyan, ansi_reset);
    printf("  %s$%s %s%s%s input.txt membership.txt output_clustered.txt\n", ansi_color_grey,
           ansi_reset, ansi_bold_green, progname, ansi_reset);
    cli_print_color_mode();
} // print_help

static int count_membership_clusters(
    FILE *f_memb,
    int  *out_total,
    int  *out_active)
{
    int   cap = 1024;
    char *seen = (char *)calloc((size_t)cap, sizeof(char));
    if (seen == NULL)
    {
        return -1;
    }

    int  max_cid = -1;
    int  active_c = 0;
    char line[1024];
    while (fgets(line, sizeof(line), f_memb) != NULL)
    {
        if (line[0] == '#')
        {
            continue;
        }
        long m_idx = 0;
        int  m_id = -1;
        if (sscanf(line, "%ld %d", &m_idx, &m_id) == 2 && m_id >= 0)
        {
            if (m_id >= cap)
            {
                int   new_cap = m_id + 1024;
                char *grown = (char *)realloc(seen, (size_t)new_cap);
                if (grown == NULL)
                {
                    free(seen);
                    return -1;
                }
                memset(grown + cap, 0, (size_t)(new_cap - cap));
                seen = grown;
                cap = new_cap;
            }
            if (!seen[m_id])
            {
                seen[m_id] = 1;
                active_c++;
            }
            if (m_id > max_cid)
            {
                max_cid = m_id;
            }
        }
    }

    free(seen);
    rewind(f_memb);
    *out_total = (max_cid >= 0) ? (max_cid + 1) : 0;
    *out_active = active_c;
    return 0;
}

static int reconstruct_clustered_stream(
    FILE *f_in,
    FILE *f_memb,
    FILE *f_out,
    int   init_cap)
{
    int   max_cluster_id = (init_cap > 1000) ? init_cap : 1000;
    char *cluster_seen = (char *)calloc((size_t)max_cluster_id, sizeof(char));
    if (cluster_seen == NULL)
    {
        perror("Memory allocation failed");
        return -1;
    }

    char line_in[4096];
    char line_memb[1024];
    long current_frame_idx = 0;
    int  has_pending = 0;
    long pending_idx = -1;
    int  pending_id = -1;

    while (fgets(line_in, sizeof(line_in), f_in) != NULL)
    {
        char *p = line_in;
        while (isspace((unsigned char)*p))
        {
            p++;
        }
        if (*p == '\0' || *p == '#')
        {
            continue;
        }

        size_t len = strlen(line_in);
        while (len > 0 && (line_in[len - 1] == '\n' || line_in[len - 1] == '\r'))
        {
            line_in[--len] = '\0';
        }

        int m_id = -1;
        int found_memb = 0;
        if (has_pending && pending_idx == current_frame_idx)
        {
            m_id = pending_id;
            found_memb = 1;
            has_pending = 0;
        }
        else if (!has_pending || pending_idx < current_frame_idx)
        {
            has_pending = 0;
            while (fgets(line_memb, sizeof(line_memb), f_memb) != NULL)
            {
                if (line_memb[0] == '#')
                {
                    continue;
                }
                long m_idx = 0;
                int  parsed_id = -1;
                if (sscanf(line_memb, "%ld %d", &m_idx, &parsed_id) == 2)
                {
                    if (m_idx == current_frame_idx)
                    {
                        m_id = parsed_id;
                        found_memb = 1;
                        break;
                    }
                    if (m_idx > current_frame_idx)
                    {
                        has_pending = 1;
                        pending_idx = m_idx;
                        pending_id = parsed_id;
                        break;
                    }
                }
            }
        }

        if (!found_memb && !has_pending && feof(f_memb))
        {
            break;
        }

        if (m_id >= 0)
        {
            if (m_id >= max_cluster_id)
            {
                int   new_max = m_id + 1000;
                char *new_seen = (char *)realloc(cluster_seen, (size_t)new_max);
                if (new_seen == NULL)
                {
                    fprintf(stderr, "Memory realloc failed for clusters.\n");
                    free(cluster_seen);
                    return -1;
                }
                memset(new_seen + max_cluster_id, 0, (size_t)(new_max - max_cluster_id));
                cluster_seen = new_seen;
                max_cluster_id = new_max;
            }
            if (!cluster_seen[m_id])
            {
                fprintf(f_out, "# NEWCLUSTER %d %ld %s\n", m_id, current_frame_idx, p);
                cluster_seen[m_id] = 1;
            }
        }

        fprintf(f_out, "%ld %d %s\n", current_frame_idx, m_id, p);
        current_frame_idx++;
    }

    free(cluster_seen);
    return 0;
}

int main(
    int   argc,
    char *argv[])
{
    cli_colors_init();
    char  *input_fname = NULL;
    char  *memb_fname = NULL;
    char  *out_fname = NULL;
    double rlim = -1.0;

    for (int arg_idx = 1; arg_idx < argc; arg_idx++)
    {
        if (strcmp(argv[arg_idx], "-h") == 0 || strcmp(argv[arg_idx], "--help") == 0)
        {
            print_help(argv[0]);
            return 0;
        }
        if (strcmp(argv[arg_idx], "-rlim") == 0)
        {
            if (arg_idx + 1 >= argc)
            {
                fprintf(stderr, "Error: -rlim requires an argument.\n");
                return 1;
            }
            rlim = atof(argv[++arg_idx]);
        }
        else if (argv[arg_idx][0] == '-')
        {
            fprintf(stderr, "Error: Unknown option %s\n", argv[arg_idx]);
            print_usage(argv[0]);
            return 1;
        }
        else if (!input_fname)
        {
            input_fname = argv[arg_idx];
        }
        else if (!memb_fname)
        {
            memb_fname = argv[arg_idx];
        }
        else if (!out_fname)
        {
            out_fname = argv[arg_idx];
        }
        else
        {
            fprintf(stderr, "Error: Too many arguments.\n");
            print_usage(argv[0]);
            return 1;
        }
    }

    if (!input_fname || !memb_fname || !out_fname)
    {
        fprintf(stderr, "Error: Missing required arguments.\n");
        print_usage(argv[0]);
        return 1;
    }

    FILE *f_in = fopen(input_fname, "r");
    FILE *f_memb = f_in ? fopen(memb_fname, "r") : NULL;
    FILE *f_out = f_memb ? fopen(out_fname, "w") : NULL;
    if (!f_in || !f_memb || !f_out)
    {
        perror("Error opening file");
        if (f_in)
        {
            fclose(f_in);
        }
        if (f_memb)
        {
            fclose(f_memb);
        }
        return 1;
    }

    int total_c = 0;
    int active_c = 0;
    if (count_membership_clusters(f_memb, &total_c, &active_c) == 0)
    {
        fprintf(f_out, "# Stats:\n# Total Clusters %d\n# Actual clusters: %d\n",
                total_c, active_c);
    }
    if (rlim >= 0.0)
    {
        fprintf(f_out, "# Parameters:\n# rlim %f\n", rlim);
    }

    int rc = reconstruct_clustered_stream(f_in, f_memb, f_out, total_c + 16);
    fclose(f_in);
    fclose(f_memb);
    fclose(f_out);
    if (rc == 0)
    {
        printf("Successfully created %s\n", out_fname);
    }
    return (rc == 0) ? 0 : 1;
}
