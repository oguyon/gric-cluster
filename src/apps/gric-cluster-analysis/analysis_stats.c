/**
 * @file analysis_stats.c
 * @brief Statistical metrics, entropy, lifetimes, and spatial spread computations.
 */

#include "analysis_state.h"
#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void init_state(
    AnalysisState *state)
{
    memset(state, 0, sizeof(AnalysisState));
    state->time_clustering_ms = -1.0;
    state->time_output_ms = -1.0;
    state->rlim = -1.0;
    state->dprob = -1.0;
    state->maxcl = -1;
    state->maxim = -1;

    state->dist_hist = calloc(MAX_HISTOGRAM_LIMIT, sizeof(long));
    state->pruned_hist = calloc(MAX_HISTOGRAM_LIMIT, sizeof(long));
    state->query_hist = calloc(MAX_HISTOGRAM_LIMIT, sizeof(long));
} // init_state

void free_state(
    AnalysisState *state)
{
    if (state->dist_hist != NULL)
    {
        free(state->dist_hist);
    }
    if (state->pruned_hist != NULL)
    {
        free(state->pruned_hist);
    }
    if (state->query_hist != NULL)
    {
        free(state->query_hist);
    }
    if (state->assignments != NULL)
    {
        free(state->assignments);
    }
    if (state->cluster_sizes != NULL)
    {
        free(state->cluster_sizes);
    }
    if (state->birth_frames != NULL)
    {
        free(state->birth_frames);
    }
    if (state->death_frames != NULL)
    {
        free(state->death_frames);
    }
    if (state->transition_matrix != NULL)
    {
        free(state->transition_matrix);
    }
    if (state->dcc_matrix != NULL)
    {
        free(state->dcc_matrix);
    }
    if (state->dcc_measured != NULL)
    {
        free(state->dcc_measured);
    }
} // free_state

void compute_derived_stats(
    AnalysisState *state)
{
    if (state->num_clusters <= 0)
    {
        return;
    }

    int    n = state->num_clusters;
    size_t nn = (size_t)n * (size_t)n;
    state->cluster_sizes = calloc((size_t)n, sizeof(long));
    state->birth_frames = malloc((size_t)n * sizeof(long));
    state->death_frames = malloc((size_t)n * sizeof(long));
    state->transition_matrix = calloc(nn, sizeof(long));
    if (state->cluster_sizes == NULL || state->birth_frames == NULL ||
        state->death_frames == NULL || state->transition_matrix == NULL)
    {
        return;
    }

    for (int i = 0; i < n; i++)
    {
        state->birth_frames[i] = -1;
        state->death_frames[i] = -1;
    }

    long valid_assigned = 0;
    for (long t = 0; t < state->assignments_count; t++)
    {
        int c = state->assignments[t];
        if (c >= 0 && c < n)
        {
            state->cluster_sizes[c]++;
            valid_assigned++;
            if (state->birth_frames[c] == -1)
            {
                state->birth_frames[c] = t;
            }
            state->death_frames[c] = t;

            if (t > 0)
            {
                int prev_c = state->assignments[t - 1];
                if (prev_c >= 0 && prev_c < n)
                {
                    state->transition_matrix[(size_t)prev_c * (size_t)n + (size_t)c]++;
                }
            }
        }
    }

    double entropy = 0.0;
    long   denom = (valid_assigned > 0) ? valid_assigned : state->assignments_count;
    for (int i = 0; i < n; i++)
    {
        if (state->cluster_sizes[i] > 0 && denom > 0)
        {
            double p = (double)state->cluster_sizes[i] / (double)denom;
            if (p > 0.0)
            {
                entropy -= p * log2(p);
            }
        }
    }

    state->shannon_entropy = entropy;
    if (n > 1)
    {
        state->normalized_entropy = entropy / log2((double)n);
    }
    else
    {
        state->normalized_entropy = 0.0;
    }
} // compute_derived_stats

double compute_euclidean_distance(
    const double *restrict p1,
    const double *restrict p2,
    int                    dim)
{
    double sum = 0.0;
    for (int k = 0; k < dim; k++)
    {
        double diff = p1[k] - p2[k];
        sum += diff * diff;
    }
    return sqrt(sum);
} // compute_euclidean_distance

static double *load_anchor_matrix(
    FILE *f_anc,
    int   n,
    int  *out_dim)
{
    int  dim = 0;
    char first_line[65536];
    int  found_first = 0;
    while (fgets(first_line, sizeof(first_line), f_anc) != NULL)
    {
        char *q = first_line;
        while (isspace((unsigned char)*q))
        {
            q++;
        }
        if (*q != '\0' && *q != '#')
        {
            found_first = 1;
            break;
        }
    }
    if (!found_first || n <= 0)
    {
        return NULL;
    }
    rewind(f_anc);

    for (char *p = first_line, *prev = NULL; *p != '\0'; p++)
    {
        if (!isspace((unsigned char)*p))
        {
            if (prev == NULL)
            {
                dim++;
                prev = p;
            }
        }
        else
        {
            prev = NULL;
        }
    }
    if (dim == 0)
    {
        return NULL;
    }

    double *anchors = calloc((size_t)n * (size_t)dim, sizeof(double));
    if (anchors == NULL)
    {
        return NULL;
    }

    int anc_idx = 0;
    while (anc_idx < n && fgets(first_line, sizeof(first_line), f_anc) != NULL)
    {
        if (first_line[0] == '#')
        {
            continue;
        }
        char *token = strtok(first_line, " \t\r\n");
        if (token == NULL)
        {
            continue;
        }
        for (int k = 0; k < dim && token != NULL; k++)
        {
            anchors[(size_t)anc_idx * (size_t)dim + (size_t)k] = atof(token);
            token = strtok(NULL, " \t\r\n");
        }
        anc_idx++;
    }
    *out_dim = dim;
    return anchors;
}

int analyze_spatial_spread(
    const char    *points_file,
    const char    *anchors_file,
    AnalysisState *state)
{
    FILE *f_pts = fopen(points_file, "r");
    FILE *f_anc = fopen(anchors_file, "r");
    if (f_pts == NULL || f_anc == NULL)
    {
        if (f_pts != NULL)
        {
            fclose(f_pts);
        }
        if (f_anc != NULL)
        {
            fclose(f_anc);
        }
        return -1;
    }

    int     n = state->num_clusters;
    int     dim = 0;
    double *anchors = load_anchor_matrix(f_anc, n, &dim);
    fclose(f_anc);
    if (anchors == NULL)
    {
        fclose(f_pts);
        return -1;
    }

    double *cluster_dist_sum = calloc((size_t)n, sizeof(double));
    double *cluster_dist_sq_sum = calloc((size_t)n, sizeof(double));
    double *cluster_dist_max = calloc((size_t)n, sizeof(double));
    long   *cluster_counts_computed = calloc((size_t)n, sizeof(long));

    double *point_coords = malloc((size_t)dim * sizeof(double));
    if (cluster_dist_sum == NULL || cluster_dist_sq_sum == NULL ||
        cluster_dist_max == NULL || cluster_counts_computed == NULL ||
        point_coords == NULL)
    {
        free(anchors);
        free(cluster_dist_sum);
        free(cluster_dist_sq_sum);
        free(cluster_dist_max);
        free(cluster_counts_computed);
        free(point_coords);
        fclose(f_pts);
        return -1;
    }

    long frame_idx = 0;
    char point_line[65536];
    while (fgets(point_line, sizeof(point_line), f_pts) != NULL)
    {
        if (point_line[0] == '#')
        {
            continue;
        }

        if (frame_idx >= state->assignments_count)
        {
            break;
        }

        char *token = strtok(point_line, " \t\r\n");
        for (int k = 0; k < dim && token != NULL; k++)
        {
            point_coords[k] = atof(token);
            token = strtok(NULL, " \t\r\n");
        }

        int assigned_c = state->assignments[frame_idx];
        if (assigned_c >= 0 && assigned_c < n)
        {
            double d = compute_euclidean_distance(
                point_coords, &anchors[(size_t)assigned_c * (size_t)dim], dim);
            cluster_dist_sum[assigned_c] += d;
            cluster_dist_sq_sum[assigned_c] += (d * d);
            if (d > cluster_dist_max[assigned_c])
            {
                cluster_dist_max[assigned_c] = d;
            }
            cluster_counts_computed[assigned_c]++;
        }
        frame_idx++;
    }
    fclose(f_pts);

    printf("\n%s--- Cluster Spatial Spread Analysis ---%s\n", ansi_bold_cyan, ansi_reset);
    printf("Dimensions: %d\n", dim);
    printf("  %5s | %10s | %10s | %10s | %10s\n",
           "ID", "Count", "Mean Dist", "Max Dist", "Std Dev");
    for (int i = 0; i < n; i++)
    {
        long cnt = cluster_counts_computed[i];
        if (cnt > 0)
        {
            double mean = cluster_dist_sum[i] / (double)cnt;
            double variance = (cluster_dist_sq_sum[i] / (double)cnt) - (mean * mean);
            if (variance < 0.0)
            {
                variance = 0.0;
            }
            double std_dev = sqrt(variance);
            printf("  %5d | %10ld | %10.5f | %10.5f | %10.5f\n",
                   i, cnt, mean, cluster_dist_max[i], std_dev);
        }
    }

    free(anchors);
    free(cluster_dist_sum);
    free(cluster_dist_sq_sum);
    free(cluster_dist_max);
    free(cluster_counts_computed);
    free(point_coords);
    return 0;
} // analyze_spatial_spread
