/**
 * @file plot_log_parser.c
 * @brief Parser implementation for coordinate clustering log and membership files.
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "format/gric_bin_header.h"
#include "plot_internal.h"

/**
 * plot_is_comment_or_blank() - Check whether an input line is blank or starts with '#'.
 * @line: Null-terminated line string.
 *
 * Return: 1 if blank or comment, 0 otherwise.
 */
int plot_is_comment_or_blank(
    const char *line)
{
    if (line == NULL)
    {
        return 1;
    }
    while (*line == ' ' || *line == '\t' || *line == '\r' || *line == '\n')
    {
        line++;
    }
    return (*line == '\0' || *line == '#');
}

/**
 * plot_open_membership() - Open resolved ASCII or binary membership stream.
 * @memb_filename: Path to membership file (.txt or .bin).
 * @is_bin:        1 if binary GRIC file, 0 if ASCII text file.
 * @dtype_out:     Receives binary data type enum when @is_bin is non-zero.
 *
 * Return: Open FILE pointer positioned at payload start, or NULL on error.
 */
FILE *plot_open_membership(
    const char *memb_filename,
    int         is_bin,
    int        *dtype_out)
{
    FILE *fp = fopen(memb_filename, is_bin ? "rb" : "r");
    if (fp == NULL)
    {
        return NULL;
    }
    if (!is_bin)
    {
        if (dtype_out != NULL)
        {
            *dtype_out = 0;
        }
        return fp;
    }

    gric_bin_header_t hdr;
    if (fread(&hdr, sizeof(hdr), 1, fp) != 1 ||
        memcmp(hdr.magic, GRIC_BIN_MAGIC, 4) != 0 ||
        hdr.header_bytes < sizeof(hdr) ||
        fseek(fp, (long)hdr.header_bytes, SEEK_SET) != 0)
    {
        fclose(fp);
        return NULL;
    }
    if (dtype_out != NULL)
    {
        *dtype_out = (int)hdr.data_type;
    }
    return fp;
}

/**
 * plot_next_membership() - Read next cluster assignment from ASCII or binary stream.
 * @fp:      Open membership FILE stream.
 * @is_bin:  Non-zero if reading binary payload.
 * @dtype:   Binary data type enum.
 * @cid_out: Receives decoded cluster ID.
 *
 * Return: 0 on success, -1 on EOF or parse error.
 */
int plot_next_membership(
    FILE *fp,
    int   is_bin,
    int   dtype,
    int  *cid_out)
{
    if (is_bin)
    {
        if (dtype == GRIC_BIN_DTYPE_UINT32)
        {
            uint32_t v = 0;
            if (fread(&v, sizeof(v), 1, fp) != 1)
            {
                return -1;
            }
            *cid_out = (int)v;
            return 0;
        }
        if (dtype == GRIC_BIN_DTYPE_INT32)
        {
            int32_t v = 0;
            if (fread(&v, sizeof(v), 1, fp) != 1)
            {
                return -1;
            }
            *cid_out = (int)v;
            return 0;
        }
        return -1;
    }

    char lm[1024];
    while (fgets(lm, sizeof(lm), fp) != NULL)
    {
        if (plot_is_comment_or_blank(lm))
        {
            continue;
        }
        long idx = 0;
        int  cid = -1;
        if (sscanf(lm, "%ld %d", &idx, &cid) == 2 || sscanf(lm, "%d", &cid) == 1)
        {
            *cid_out = cid;
            return 0;
        }
    }
    return -1;
}

/**
 * resolve_membership_file() - Locate frame_membership.txt or frame_membership.bin.
 * @log_filename: Path to clustering log file.
 * @data:         PlotData structure updated with resolved path and format flags.
 *
 * Return: Open membership FILE pointer positioned at payload start, or NULL.
 */
static FILE *resolve_membership_file(
    const char *log_filename,
    PlotData   *data)
{
    char log_dir[4096] = {0};
    strncpy(log_dir, log_filename, sizeof(log_dir) - 1);
    char *slash = strrchr(log_dir, '/');
    if (slash != NULL)
    {
        *slash = '\0';
    }
    else
    {
        log_dir[0] = '\0';
    }

    const char *names[2] = {"frame_membership.txt", "frame_membership.bin"};
    for (int b = 0; b < 2; b++)
    {
        char cand[8256];
        for (int pass = 0; pass < 3; pass++)
        {
            if (pass == 0)
            {
                if (data->output_dir[0] != '\0')
                {
                    snprintf(cand, sizeof(cand), "%s/%s", data->output_dir, names[b]);
                }
                else
                {
                    snprintf(cand, sizeof(cand), "%s", names[b]);
                }
            }
            else if (pass == 1 && log_dir[0] != '\0')
            {
                snprintf(cand, sizeof(cand), "%s/%s", log_dir, names[b]);
            }
            else if (pass == 2 && log_dir[0] != '\0' && data->output_dir[0] != '\0')
            {
                snprintf(cand, sizeof(cand), "%s/%s/%s", log_dir, data->output_dir, names[b]);
            }
            else
            {
                continue;
            }

            int    dtype = 0;
            size_t clen = strlen(cand);
            FILE  *fp = (clen < sizeof(data->memb_filename))
                            ? plot_open_membership(cand, b, &dtype)
                            : NULL;
            if (fp != NULL)
            {
                memcpy(data->memb_filename, cand, clen + 1);
                data->memb_is_bin = b;
                data->memb_dtype = dtype;
                return fp;
            }
        }
    }
    return NULL;
}

/**
 * @brief Parse the coordinate clustering log and membership files.
 *
 * This function opens the log file to extract clustering parameters and statistics.
 * It also opens the membership and points files to load anchors and compute the number
 * of samples per cluster.
 *
 * @param points_filename Path to the points coordinate file.
 * @param log_filename    Path to the clustering log file.
 * @param data            Pointer to the PlotData structure to populate.
 *
 * @return 0 on success, 1 on failure.
 */
int parse_input_data(
    const char *points_filename,
    const char *log_filename,
    PlotData   *data)
{
    data->rlim = 0.0;
    data->dprob = 0.01;
    data->maxcl = 1000;
    data->maxim = 100000;
    data->gprob = 0;
    data->te4 = 0;
    data->te5 = 0;
    data->output_dir[0] = '\0';
    data->dcc_filename[0] = '\0';
    data->memb_filename[0] = '\0';
    data->memb_is_bin = 0;
    data->memb_dtype = 0;
    data->total_frames = 0;
    data->total_clusters = 0;
    data->total_dists = 0;
    data->num_anchors = 0;
    data->num_stats = 0;

    memset(data->hist_data, 0, sizeof(data->hist_data));
    memset(data->cluster_query_counts, 0, sizeof(data->cluster_query_counts));
    memset(data->samples_per_cluster, 0, sizeof(data->samples_per_cluster));

    printf("Reading log file: %s\n", log_filename);

    /* Open and parse the log file */
    {
        FILE *flog = fopen(log_filename, "r");
        if (flog == NULL)
        {
            fprintf(stderr, "Error: Could not open log file %s\n", log_filename);
            return 1;
        }

        int hist_parsing = 0;
        int queries_parsing = 0;
        char line[4096];

        while (fgets(line, sizeof(line), flog) != NULL)
        {
            if (hist_parsing != 0)
            {
                if (strncmp(line, "STATS_DIST_HIST_END", 19) == 0)
                {
                    hist_parsing = 0;
                }
                else
                {
                    int k;
                    long c, p;
                    if (sscanf(line, "%d %ld %ld", &k, &c, &p) >= 2 && k >= 0 && k < 10000)
                    {
                        data->hist_data[k] = c;
                    }
                }
                continue;
            } // if (hist_parsing != 0)

            if (queries_parsing != 0)
            {
                if (strncmp(line, "STATS_CLUSTER_QUERIES_END", 25) == 0)
                {
                    queries_parsing = 0;
                }
                else
                {
                    int k;
                    long q;
                    if (sscanf(line, "%d %ld", &k, &q) == 2 && k >= 0 && k < 10000)
                    {
                        data->cluster_query_counts[k] = q;
                    }
                }
                continue;
            } // if (queries_parsing != 0)

            if (strncmp(line, "OUTPUT_DIR: ", 12) == 0)
            {
                strncpy(data->output_dir, line + 12, sizeof(data->output_dir) - 1);
                data->output_dir[sizeof(data->output_dir) - 1] = '\0';
                size_t len = strlen(data->output_dir);
                if (len > 0 && data->output_dir[len - 1] == '\n')
                {
                    data->output_dir[len - 1] = '\0';
                }
            }
            else if (strncmp(line, "OUTPUT_FILE: ", 13) == 0)
            {
                if (strstr(line, "dcc.txt") != NULL)
                {
                    strncpy(data->dcc_filename, line + 13, sizeof(data->dcc_filename) - 1);
                    data->dcc_filename[sizeof(data->dcc_filename) - 1] = '\0';
                    size_t len = strlen(data->dcc_filename);
                    if (len > 0 && data->dcc_filename[len - 1] == '\n')
                    {
                        data->dcc_filename[len - 1] = '\0';
                    }
                }
            }
            else if (strncmp(line, "PARAM_RLIM: ", 12) == 0)
            {
                sscanf(line + 12, "%lf", &data->rlim);
            }
            else if (strncmp(line, "PARAM_DPROB: ", 13) == 0)
            {
                sscanf(line + 13, "%lf", &data->dprob);
            }
            else if (strncmp(line, "PARAM_MAXCL: ", 13) == 0)
            {
                sscanf(line + 13, "%d", &data->maxcl);
            }
            else if (strncmp(line, "PARAM_MAXIM: ", 13) == 0)
            {
                sscanf(line + 13, "%ld", &data->maxim);
            }
            else if (strncmp(line, "PARAM_GPROB: ", 13) == 0)
            {
                sscanf(line + 13, "%d", &data->gprob);
            }
            else if (strncmp(line, "PARAM_TE4: ", 11) == 0)
            {
                sscanf(line + 11, "%d", &data->te4);
            }
            else if (strncmp(line, "PARAM_TE5: ", 11) == 0)
            {
                sscanf(line + 11, "%d", &data->te5);
            }
            else if (strncmp(line, "STATS_DIST_HIST_START", 21) == 0)
            {
                hist_parsing = 1;
            }
            else if (strncmp(line, "STATS_CLUSTER_QUERIES_START", 27) == 0)
            {
                queries_parsing = 1;
            }
            else if (strncmp(line, "STATS_", 6) == 0)
            {
                char *k = line + 6;
                char *v = strchr(k, ':');
                if (v != NULL)
                {
                    *v = '\0';
                    v++;
                    if (strcmp(k, "CLUSTERS") == 0)
                    {
                        data->total_clusters = atol(v);
                    }
                    else if (strcmp(k, "FRAMES") == 0)
                    {
                        data->total_frames = atol(v);
                    }
                    else if (strcmp(k, "DISTS") == 0)
                    {
                        data->total_dists = atol(v);
                    }
                }
            }
        } // while (fgets(line, sizeof(line), flog) != NULL)
        fclose(flog);
    } // Open and parse the log file

    /* Validate and adjust dcc_filename if relative to log directory */
    if (data->dcc_filename[0] != '\0')
    {
        FILE *f_dcc = fopen(data->dcc_filename, "r");
        if (f_dcc != NULL)
        {
            fclose(f_dcc);
        }
        else
        {
            char log_copy[4096];
            strncpy(log_copy, log_filename, sizeof(log_copy) - 1);
            log_copy[sizeof(log_copy) - 1] = '\0';
            char *slash = strrchr(log_copy, '/');
            if (slash != NULL)
            {
                *slash = '\0';
                char alt_dcc[8192];
                snprintf(alt_dcc, sizeof(alt_dcc), "%s/dcc.txt", log_copy);
                f_dcc = fopen(alt_dcc, "r");
                if (f_dcc != NULL)
                {
                    fclose(f_dcc);
                    strncpy(data->dcc_filename, alt_dcc, sizeof(data->dcc_filename) - 1);
                    data->dcc_filename[sizeof(data->dcc_filename) - 1] = '\0';
                }
            }
        }
    }

    printf("Log loaded: %ld frames, %ld clusters\n", data->total_frames, data->total_clusters);

    /* Construct the stats lines */
    {
        snprintf(data->stats[0].text, 255, "%ld fr -> %ld cl (%ld dist)",
                 data->total_frames, data->total_clusters, data->total_dists);
        char p_str[1024];
        int po = snprintf(p_str, 1023, "Params: R=%.3f", data->rlim);
        if (data->dprob != 0.01)
        {
            po += snprintf(p_str + po, 1023 - po, ", dprob=%.3f", data->dprob);
        }
        if (data->gprob != 0)
        {
            po += snprintf(p_str + po, 1023 - po, ", gprob=ON");
        }
        if (data->te4 != 0)
        {
            po += snprintf(p_str + po, 1023 - po, ", te4=ON");
        }
        if (data->te5 != 0)
        {
            po += snprintf(p_str + po, 1023 - po, ", te5=ON");
        }
        strncpy(data->stats[1].text, p_str, 255);
        data->stats[1].text[255] = '\0';
        data->num_stats = 2;
    } // Construct the stats lines

    printf("Reading points: %s\n", points_filename);

    /* Process points and membership to populate anchors and samples per cluster */
    {
        FILE *f_pts = fopen(points_filename, "r");
        if (f_pts == NULL)
        {
            fprintf(stderr, "Error: Could not open points file %s\n", points_filename);
            return 1;
        }

        FILE *f_memb = resolve_membership_file(log_filename, data);
        if (f_memb == NULL)
        {
            fprintf(stderr, "Error: Could not open membership file in %s\n",
                    data->output_dir[0] ? data->output_dir : ".");
            fclose(f_pts);
            return 1;
        }
        printf("Reading membership: %s\n", data->memb_filename);

        char *cluster_seen = calloc(10000, 1);
        if (cluster_seen == NULL)
        {
            fprintf(stderr, "Error: Memory allocation failed for cluster_seen\n");
            fclose(f_pts);
            fclose(f_memb);
            return 1;
        }

        char lp[4096];
        long frame_count = 0;

        while (fgets(lp, sizeof(lp), f_pts) != NULL)
        {
            if (plot_is_comment_or_blank(lp))
            {
                continue;
            }
            int cid = -1;
            if (plot_next_membership(f_memb, data->memb_is_bin, data->memb_dtype, &cid) != 0)
            {
                break;
            }
            if (cid >= 0 && cid < 10000)
            {
                data->samples_per_cluster[cid]++;
                if (cluster_seen[cid] == 0 && data->num_anchors < 10000)
                {
                    data->anchors[data->num_anchors] = (Anchor){cid, 0.0, 0.0};
                    sscanf(lp, "%lf %lf", &data->anchors[data->num_anchors].x,
                           &data->anchors[data->num_anchors].y);
                    data->num_anchors++;
                    cluster_seen[cid] = 1;
                }
            }
            frame_count++;
            if (frame_count % 10000 == 0)
            {
                printf("\rProcessing frames: %ld / %ld", frame_count, data->total_frames);
                fflush(stdout);
            }
        } // while reading files
        printf("\rProcessing frames: %ld / %ld [DONE]\n", frame_count, data->total_frames);

        free(cluster_seen);
        fclose(f_pts);
        fclose(f_memb);
    } // Process points and membership

    return 0;
}
