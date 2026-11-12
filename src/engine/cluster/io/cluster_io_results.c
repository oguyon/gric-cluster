/**
 * @file cluster_io_results.c
 * @brief Results serialization for the core clustering engine.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>

#ifdef USE_CFITSIO
#include <fitsio.h>
#endif

#ifdef USE_PNG
#include "png_io.h"
#endif

#include "cluster_io.h"
#include "cluster_dcc.h"
#include "common.h"
#include "frameread.h"
#include "gric_bin_io.h"

static inline long get_tracked_frames(
    const ClusterConfig *cfg,
    const ClusterState  *st)
{
    long n = st->telemetry.total_frames_processed;
    if (n > cfg->input.maxnbfr)
    {
        n = cfg->input.maxnbfr;
    }
    return (n < 0 || st->assignments == NULL) ? 0 : n;
}

/**
 * write_dcc_results() - Export pairwise inter-cluster distance matrix (DCC).
 * @out_dir: Output directory path.
 * @config:  Active clustering configuration.
 * @state:   Active clustering state holding DCC distance buffers.
 *
 * Purpose & Context ("What is this used for?"):
 * Invoked at the end of clustering by write_results() to serialize the pairwise cluster
 * centroid distance matrix to disk (in ASCII, binary, or FITS). Used for post-hoc analysis,
 * topological trajectory exploration, and k-NN graph routing.
 */
static void write_dcc_results(
    const char          *out_dir,
    const ClusterConfig *config,
    const ClusterState  *state)
{
    if (!config->output.output_dcc)
    {
        return;
    }

    char out_path[4096];
    printf("Writing dcc.bin\n");
    snprintf(out_path, sizeof(out_path), "%s/dcc.bin", out_dir);
    FILE *dcc_bin_fp = fopen(out_path, "wb");
    if (dcc_bin_fp != NULL)
    {
        gric_bin_header_t dcc_hdr;
        memset(&dcc_hdr, 0, sizeof(dcc_hdr));
        dcc_hdr.file_type = GRIC_BIN_TYPE_DCC;
        dcc_hdr.flags = GRIC_BIN_FLAG_ROW_MAJOR;
        dcc_hdr.ndim = 2;
        dcc_hdr.dims[0] = state->num_clusters;
        dcc_hdr.dims[1] = state->num_clusters;
        dcc_hdr.num_elements = (uint64_t)state->num_clusters * (uint64_t)state->num_clusters;

        if (config->output.dcc_sq16_output || config->optim.use_sq16)
        {
            dcc_hdr.data_type = GRIC_BIN_DTYPE_UINT16;
            dcc_hdr.data_bytes = dcc_hdr.num_elements * sizeof(uint16_t);
            char comment[128];
            double s = (state->scratch.dcc_sq16_scale > 0.0)
                ? state->scratch.dcc_sq16_scale
                : (16384.0 / config->algo.rlim);
            snprintf(comment, sizeof(comment), "DCC SQ16 scale=%.6f", s);
            if (gric_bin_write_header(dcc_bin_fp, &dcc_hdr, comment) == 0)
            {
                uint16_t *dcc_buf = malloc(dcc_hdr.num_elements * sizeof(uint16_t));
                if (dcc_buf != NULL)
                {
                    for (int i = 0; i < state->num_clusters; i++)
                    {
                        for (int j = 0; j < state->num_clusters; j++)
                        {
                            if (state->scratch.dcc_sq16_rows != NULL)
                            {
                                dcc_buf[i * state->num_clusters + j] =
                                    dcc_get_sq16(state, i, j);
                            }
                            else
                            {
                                double d = dcc_get_dist(state, i, j);
                                uint16_t q = (d <= 0.0) ? 0 :
                                    ((d * s >= 65534.0) ? 65534 : (uint16_t)(d * s + 0.5));
                                dcc_buf[i * state->num_clusters + j] = q;
                            }
                        }
                    }
                    fwrite(dcc_buf, sizeof(uint16_t), dcc_hdr.num_elements, dcc_bin_fp);
                    free(dcc_buf);
                }
            }
        }
        else if (config->algo.use_double)
        {
            dcc_hdr.data_type = GRIC_BIN_DTYPE_FLOAT64;
            dcc_hdr.data_bytes = dcc_hdr.num_elements * sizeof(double);
            if (gric_bin_write_header(dcc_bin_fp, &dcc_hdr, "DCC distance matrix") == 0)
            {
                double *dcc_buf = malloc(dcc_hdr.num_elements * sizeof(double));
                if (dcc_buf != NULL)
                {
                    for (int i = 0; i < state->num_clusters; i++)
                    {
                        for (int j = 0; j < state->num_clusters; j++)
                        {
                            double d = dcc_get_dist(state, i, j);
                            dcc_buf[i * state->num_clusters + j] = (d >= 0) ? d : 0.0;
                        }
                    }
                    fwrite(dcc_buf, sizeof(double), dcc_hdr.num_elements, dcc_bin_fp);
                    free(dcc_buf);
                }
            }
        }
        else
        {
            dcc_hdr.data_type = GRIC_BIN_DTYPE_FLOAT32;
            dcc_hdr.data_bytes = dcc_hdr.num_elements * sizeof(float);
            if (gric_bin_write_header(dcc_bin_fp, &dcc_hdr, "DCC distance matrix") == 0)
            {
                float *dcc_buf = malloc(dcc_hdr.num_elements * sizeof(float));
                if (dcc_buf != NULL)
                {
                    for (int i = 0; i < state->num_clusters; i++)
                    {
                        for (int j = 0; j < state->num_clusters; j++)
                        {
                            double d = dcc_get_dist(state, i, j);
                            dcc_buf[i * state->num_clusters + j] = (d >= 0) ? (float)d : 0.0f;
                        }
                    }
                    fwrite(dcc_buf, sizeof(float), dcc_hdr.num_elements, dcc_bin_fp);
                    free(dcc_buf);
                }
            }
        }
        fclose(dcc_bin_fp);
    }

    if (!config->output.no_txt)
    {
        printf("Writing dcc.txt\n");
        snprintf(out_path, sizeof(out_path), "%s/dcc.txt", out_dir);
        FILE *dcc_out = fopen(out_path, "w");
        if (dcc_out != NULL)
        {
            char buf[65536];
            setvbuf(dcc_out, buf, _IOFBF, sizeof(buf));
            for (int i = 0; i < state->num_clusters; i++)
            {
                for (int j = 0; j < state->num_clusters; j++)
                {
                    double d = dcc_get_dist(state, i, j);
                    if (dcc_is_measured(state, i, j) && d >= 0)
                    {
                        fprintf(dcc_out, "%d %d %.6f\n", i, j, d);
                    }
                }
            }
            fclose(dcc_out);
        }

        if (config->optim.sparse_dcc_mode)
        {
            printf("Writing dccmin.txt\n");
            snprintf(out_path, sizeof(out_path), "%s/dccmin.txt", out_dir);
            FILE *dccmin_out = fopen(out_path, "w");
            if (dccmin_out != NULL)
            {
                char buf[65536];
                setvbuf(dccmin_out, buf, _IOFBF, sizeof(buf));
                for (int i = 0; i < state->num_clusters; i++)
                {
                    for (int j = 0; j < state->num_clusters; j++)
                    {
                        double d_min = dcc_get_min(state, i, j);
                        if (d_min > 0.0)
                        {
                            fprintf(dccmin_out, "%d %d %.6f\n", i, j, d_min);
                        }
                    }
                }
                fclose(dccmin_out);
            }
        }
    }
} // write_dcc_results

/**
 * write_transition_matrix_results() - Export cluster Markov transition matrix.
 * @out_dir: Output directory path.
 * @config:  Active clustering configuration.
 * @state:   Active clustering state holding transition matrix.
 *
 * Purpose & Context ("What is this used for?"):
 * Invoked by write_results() to export empirical transition probabilities between clusters,
 * used for temporal sequence prediction and trajectory modeling.
 */
static void write_transition_matrix_results(
    const char          *out_dir,
    const ClusterConfig *config,
    const ClusterState  *state)
{
    if (!config->output.output_tm || state->transition_matrix == NULL)
    {
        return;
    }

    char out_path[4096];
    printf("Writing transition_matrix.txt\n");
    snprintf(out_path, sizeof(out_path), "%s/transition_matrix.txt", out_dir);
    FILE *tm_out = fopen(out_path, "w");
    if (tm_out != NULL)
    {
        for (int i = 0; i < state->num_clusters; i++)
        {
            for (int j = 0; j < state->num_clusters; j++)
            {
                long val = state->transition_matrix[i * config->algo.maxnbclust + j];
                if (val > 0)
                {
                    fprintf(tm_out, "%d %d %ld\n", i, j, val);
                }
            }
        }
        fclose(tm_out);
    }
} // write_transition_matrix_results

/**
 * write_anchors_results() - Export cluster centroid anchor coordinates to disk.
 * @out_dir:   Output directory path.
 * @config:    Active clustering configuration specifying output formats.
 * @state:     Active clustering state holding cluster anchors.
 * @width:     Frame width in pixels.
 * @height:    Frame height in pixels.
 * @nelements: Total scalar elements per frame vector.
 *
 * Purpose & Context ("What is this used for?"):
 * Primary model export routine. Invoked by write_results() to serialize all discovered cluster
 * anchor vectors to ASCII, FITS, or binary (.clusterdat/anchors.bin) for k-NN search.
 */
static void write_anchors_results(
    const char          *out_dir,
    const ClusterConfig *config,
    const ClusterState  *state,
    long                 width,
    long                 height,
    long                 nelements)
{
    if (!config->output.output_anchors)
    {
        return;
    }

    char out_path[4096];
    printf("Writing anchors.bin\n");
    snprintf(out_path, sizeof(out_path), "%s/anchors.bin", out_dir);
    FILE *a_bin_fp = fopen(out_path, "wb");
    if (a_bin_fp != NULL)
    {
        gric_bin_header_t a_hdr;
        memset(&a_hdr, 0, sizeof(a_hdr));
        a_hdr.file_type = GRIC_BIN_TYPE_ANCHORS;
        a_hdr.data_type = GRIC_BIN_DTYPE_FLOAT32;
        a_hdr.flags = GRIC_BIN_FLAG_ROW_MAJOR;
        a_hdr.ndim = (nelements > 1) ? 2 : 1;
        a_hdr.dims[0] = state->num_clusters;
        a_hdr.dims[1] = nelements;
        a_hdr.num_elements = (uint64_t)state->num_clusters * (uint64_t)nelements;
        if (config->algo.use_double)
        {
            a_hdr.data_type = GRIC_BIN_DTYPE_FLOAT64;
            a_hdr.data_bytes = a_hdr.num_elements * sizeof(double);
            if (gric_bin_write_header(a_bin_fp, &a_hdr, "Cluster centroids") == 0)
            {
                for (int i = 0; i < state->num_clusters; i++)
                {
                    fwrite(state->clusters[i].anchor.data, sizeof(double),
                           (size_t)nelements, a_bin_fp);
                }
            }
        }
        else
        {
            a_hdr.data_type = GRIC_BIN_DTYPE_FLOAT32;
            a_hdr.data_bytes = a_hdr.num_elements * sizeof(float);
            if (gric_bin_write_header(a_bin_fp, &a_hdr, "Cluster centroids") == 0)
            {
                if (state->anchor_matrix_float != NULL)
                {
                    fwrite(state->anchor_matrix_float, sizeof(float),
                           a_hdr.num_elements, a_bin_fp);
                }
                else
                {
                    for (int i = 0; i < state->num_clusters; i++)
                    {
                        fwrite(state->clusters[i].anchor.data, sizeof(float),
                               (size_t)nelements, a_bin_fp);
                    }
                }
            }
        }
        fclose(a_bin_fp);
    }

    printf("Writing anchors\n");
    if (config->output.pngout_mode)
    {
#ifdef USE_PNG
        for (int i = 0; i < state->num_clusters; i++)
        {
            snprintf(out_path, sizeof(out_path), "%s/anchor_%04d.png", out_dir, i);
            write_png_frame_typed(out_path, state->clusters[i].anchor.data,
                                  state->clusters[i].anchor.is_double, width, height);
        }
#else
        fprintf(stderr, "Warning: PNG output requested but not compiled in.\n");
#endif
    }
    else if (!config->output.no_txt &&
             (is_ascii_input_mode() || is_stream_input_mode() || height == 1) &&
             !config->output.fitsout_mode)
    {
        snprintf(out_path, sizeof(out_path), "%s/anchors.txt", out_dir);
        FILE *afptr = fopen(out_path, "w");
        if (afptr != NULL)
        {
            char buf[65536];
            setvbuf(afptr, buf, _IOFBF, sizeof(buf));
            for (int i = 0; i < state->num_clusters; i++)
            {
                const Frame *anc = &state->clusters[i].anchor;
                for (long k = 0; k < nelements; k++)
                {
                    double v = anc->is_double
                                   ? ((const double *)anc->data)[k]
                                   : (double)((const float *)anc->data)[k];
                    fprintf(afptr, "%f ", v);
                }
                fprintf(afptr, "\n");
            }
            fclose(afptr);
        }
    }
    else
    {
#ifdef USE_CFITSIO
        int status = 0;
        fitsfile *afptr;
        snprintf(out_path, sizeof(out_path), "!%s/anchors.fits", out_dir);
        fits_create_file(&afptr, out_path, &status);
        long naxes[3] = {width, height, state->num_clusters};
        int bitpix = config->algo.use_double ? DOUBLE_IMG : FLOAT_IMG;
        fits_create_img(afptr, bitpix, 3, naxes, &status);

        for (int i = 0; i < state->num_clusters; i++)
        {
            long fpixel[3] = {1, 1, i + 1};
            int dtype = state->clusters[i].anchor.is_double ? TDOUBLE : TFLOAT;
            fits_write_pix(afptr, dtype, fpixel, nelements,
                           state->clusters[i].anchor.data, &status);
        }
        fits_close_file(afptr, &status);
#else
        fprintf(stderr,
                "Warning: FITS output requested but not compiled in. Saving as ASCII.\n");
        snprintf(out_path, sizeof(out_path), "%s/anchors.txt", out_dir);
        FILE *afptr = fopen(out_path, "w");
        if (afptr != NULL)
        {
            for (int i = 0; i < state->num_clusters; i++)
            {
                for (long k = 0; k < nelements; k++)
                {
                    double v = config->algo.use_double ?
                        ((double *)state->clusters[i].anchor.data)[k] :
                        (double)((float *)state->clusters[i].anchor.data)[k];
                    fprintf(afptr, "%f ", v);
                }
                fprintf(afptr, "\n");
            }
            fclose(afptr);
        }
#endif
    }
} // write_anchors_results

/**
 * write_counts_results() - Export per-cluster member frame count statistics.
 * @out_dir:        Output directory path.
 * @config:         Active clustering configuration.
 * @state:          Active clustering state.
 * @cluster_counts: Array of member frame counts per cluster.
 *
 * Purpose & Context ("What is this used for?"):
 * Invoked by write_results() to output population counts for all clusters to ASCII or
 * binary (.clusterdat/cluster_counts.bin), reflecting relative cluster densities.
 */
static void write_counts_results(
    const char          *out_dir,
    const ClusterConfig *config,
    const ClusterState  *state,
    const int           *cluster_counts)
{
    if (!config->output.output_counts)
    {
        return;
    }

    char out_path[4096];
    printf("Writing cluster_counts.bin\n");
    snprintf(out_path, sizeof(out_path), "%s/cluster_counts.bin", out_dir);
    FILE *cnt_bin_fp = fopen(out_path, "wb");
    if (cnt_bin_fp != NULL)
    {
        gric_bin_header_t cnt_hdr;
        memset(&cnt_hdr, 0, sizeof(cnt_hdr));
        cnt_hdr.file_type = GRIC_BIN_TYPE_COUNTS;
        cnt_hdr.data_type = GRIC_BIN_DTYPE_UINT32;
        cnt_hdr.flags = GRIC_BIN_FLAG_ROW_MAJOR;
        cnt_hdr.ndim = 1;
        cnt_hdr.dims[0] = state->num_clusters;
        cnt_hdr.num_elements = state->num_clusters;
        cnt_hdr.data_bytes = cnt_hdr.num_elements * sizeof(uint32_t);

        if (gric_bin_write_header(cnt_bin_fp, &cnt_hdr, "Cluster counts") == 0)
        {
            uint32_t *cnt_buf = malloc(cnt_hdr.num_elements * sizeof(uint32_t));
            if (cnt_buf != NULL)
            {
                for (int c = 0; c < state->num_clusters; c++)
                {
                    cnt_buf[c] = (uint32_t)cluster_counts[c];
                }
                fwrite(cnt_buf, sizeof(uint32_t), cnt_hdr.num_elements, cnt_bin_fp);
                free(cnt_buf);
            }
        }
        fclose(cnt_bin_fp);
    }

    if (!config->output.no_txt)
    {
        printf("Writing cluster_counts.txt\n");
        snprintf(out_path, sizeof(out_path), "%s/cluster_counts.txt", out_dir);
        FILE *count_out = fopen(out_path, "w");
        if (count_out != NULL)
        {
            char buf[65536];
            setvbuf(count_out, buf, _IOFBF, sizeof(buf));
            for (int c = 0; c < state->num_clusters; c++)
            {
                fprintf(count_out, "Cluster %d: %d frames\n", c, cluster_counts[c]);
            }
            fclose(count_out);
        }
    }
} // write_counts_results

/**
 * write_membership_results() - Export frame-to-cluster assignment trajectory.
 * @out_dir: Output directory path.
 * @config:  Active clustering configuration.
 * @state:   Active clustering state holding assignment arrays.
 *
 * Purpose & Context ("What is this used for?"):
 * Invoked by write_results() to output frame-by-frame cluster assignment indices to
 * ASCII or binary (.clusterdat/frame_membership.bin), recording temporal trajectory paths.
 */
static void write_membership_results(
    const char          *out_dir,
    const ClusterConfig *config,
    const ClusterState  *state)
{
    if (!config->output.output_membership)
    {
        return;
    }

    long max_tracked = get_tracked_frames(config, state);
    char out_path[4096];
    printf("Writing frame_membership.bin\n");
    snprintf(out_path, sizeof(out_path), "%s/frame_membership.bin", out_dir);
    FILE *mem_bin_fp = fopen(out_path, "wb");
    if (mem_bin_fp != NULL)
    {
        gric_bin_header_t mem_hdr;
        memset(&mem_hdr, 0, sizeof(mem_hdr));
        mem_hdr.file_type = GRIC_BIN_TYPE_MEMBERSHIP;
        mem_hdr.data_type = GRIC_BIN_DTYPE_UINT32;
        mem_hdr.flags = GRIC_BIN_FLAG_ROW_MAJOR;
        mem_hdr.ndim = 1;
        mem_hdr.dims[0] = (uint64_t)max_tracked;
        mem_hdr.num_elements = (uint64_t)max_tracked;
        mem_hdr.data_bytes = mem_hdr.num_elements * sizeof(uint32_t);

        if (gric_bin_write_header(mem_bin_fp, &mem_hdr, "Frame membership") == 0)
        {
            uint32_t *mem_buf = malloc((mem_hdr.num_elements > 0 ? mem_hdr.num_elements : 1) *
                                       sizeof(uint32_t));
            if (mem_buf != NULL)
            {
                for (long f = 0; f < max_tracked; f++)
                {
                    mem_buf[f] = (state->assignments[f] >= 0) ?
                                 (uint32_t)state->assignments[f] : 0;
                }
                if (mem_hdr.num_elements > 0)
                {
                    fwrite(mem_buf, sizeof(uint32_t), mem_hdr.num_elements, mem_bin_fp);
                }
                free(mem_buf);
            }
        }
        fclose(mem_bin_fp);
    }
} // write_membership_results

/**
 * write_radii_results() - Export maximum and RMS radii for each cluster.
 * @out_dir:        Output directory path.
 * @config:         Active clustering configuration.
 * @state:          Active clustering state holding cluster assignments.
 * @cluster_counts: Array of member counts per cluster.
 *
 * Purpose & Context ("What is this used for?"):
 * Invoked by write_results() to save cluster bounding radii (.clusterdat/cluster_radii.bin),
 * used by downstream k-NN search for conservative triangular inequality metric pruning.
 */
static void write_radii_results(
    const char          *out_dir,
    const ClusterConfig *config,
    const ClusterState  *state,
    const int           *cluster_counts)
{
    double *cluster_max_radii = calloc((size_t)state->num_clusters, sizeof(double));
    if (cluster_max_radii == NULL)
    {
        return;
    }

    long max_tracked = get_tracked_frames(config, state);
    for (long f = 0; f < max_tracked; f++)
    {
        int c = state->assignments[f];
        if (c >= 0 && c < state->num_clusters && state->frame_infos &&
            state->frame_infos[f].cluster_indices && state->frame_infos[f].distances)
        {
            double d = 0.0;
            for (int i = 0; i < state->frame_infos[f].num_dists; i++)
            {
                if (state->frame_infos[f].cluster_indices[i] == c)
                {
                    d = state->frame_infos[f].distances[i];
                    break;
                }
            }
            if (d > cluster_max_radii[c])
            {
                cluster_max_radii[c] = d;
            }
        }
    }

    char out_path[4096];
    snprintf(out_path, sizeof(out_path), "%s/cluster_radii.bin", out_dir);
    FILE *rad_bin_fp = fopen(out_path, "wb");
    if (rad_bin_fp != NULL)
    {
        gric_bin_header_t rad_hdr;
        memset(&rad_hdr, 0, sizeof(rad_hdr));
        rad_hdr.file_type = GRIC_BIN_TYPE_GENERIC;
        rad_hdr.data_type = GRIC_BIN_DTYPE_FLOAT32;
        rad_hdr.flags = GRIC_BIN_FLAG_ROW_MAJOR;
        rad_hdr.ndim = 1;
        rad_hdr.dims[0] = state->num_clusters;
        rad_hdr.num_elements = state->num_clusters;
        rad_hdr.data_bytes = rad_hdr.num_elements * sizeof(float);

        if (gric_bin_write_header(rad_bin_fp, &rad_hdr, "Cluster max radii") == 0)
        {
            float *rad_buf = malloc(rad_hdr.num_elements * sizeof(float));
            if (rad_buf != NULL)
            {
                for (int c = 0; c < state->num_clusters; c++)
                {
                    rad_buf[c] = (float)cluster_max_radii[c];
                }
                fwrite(rad_buf, sizeof(float), rad_hdr.num_elements, rad_bin_fp);
                free(rad_buf);
            }
        }
        fclose(rad_bin_fp);
    }

    if (!config->output.no_txt)
    {
        snprintf(out_path, sizeof(out_path), "%s/cluster_radii.txt", out_dir);
        FILE *radii_out = fopen(out_path, "w");
        if (radii_out != NULL)
        {
            char buf[65536];
            setvbuf(radii_out, buf, _IOFBF, sizeof(buf));
            fprintf(radii_out, "# cluster_id member_count max_radius\n");
            for (int c = 0; c < state->num_clusters; c++)
            {
                fprintf(radii_out, "%d %d %.6f\n",
                        c, cluster_counts[c], cluster_max_radii[c]);
            }
            fclose(radii_out);
        }
    }
    free(cluster_max_radii);
} // write_radii_results

/**
 * struct ClusterFrameBuckets - Frame indices grouped contiguously by cluster.
 * @offsets:       Prefix-sum offsets into @frame_indices for each cluster (size num_clusters + 1).
 * @frame_indices: Contiguous array of frame indices sorted by cluster ID (size total_frames).
 */
typedef struct
{
    long *offsets;
    long *frame_indices;
} ClusterFrameBuckets;

/**
 * create_cluster_frame_buckets() - Group frame indices by cluster in O(N) using counting sort.
 * @state:          Clustering state containing assignment array.
 * @cluster_counts: Frame counts per cluster.
 *
 * Return: Allocated ClusterFrameBuckets, or NULL on allocation error or empty state.
 */
static ClusterFrameBuckets *create_cluster_frame_buckets(
    const ClusterConfig *config,
    const ClusterState  *state,
    const int           *cluster_counts)
{
    if (state == NULL || cluster_counts == NULL || state->num_clusters <= 0)
    {
        return NULL;
    }

    ClusterFrameBuckets *buckets = malloc(sizeof(ClusterFrameBuckets));
    if (buckets == NULL)
    {
        return NULL;
    }

    long total_frames = get_tracked_frames(config, state);
    buckets->offsets = malloc((size_t)(state->num_clusters + 1) * sizeof(long));
    buckets->frame_indices = (total_frames > 0) ?
        malloc((size_t)total_frames * sizeof(long)) : NULL;

    if (buckets->offsets == NULL || (total_frames > 0 && buckets->frame_indices == NULL))
    {
        free(buckets->offsets);
        free(buckets->frame_indices);
        free(buckets);
        return NULL;
    }

    long *cursor = malloc((size_t)state->num_clusters * sizeof(long));
    if (cursor == NULL)
    {
        free(buckets->offsets);
        free(buckets->frame_indices);
        free(buckets);
        return NULL;
    }

    buckets->offsets[0] = 0;
    for (int c = 0; c < state->num_clusters; c++)
    {
        buckets->offsets[c + 1] = buckets->offsets[c] + cluster_counts[c];
        cursor[c] = buckets->offsets[c];
    }

    for (long f = 0; f < total_frames; f++)
    {
        int c = state->assignments[f];
        if (c >= 0 && c < state->num_clusters)
        {
            buckets->frame_indices[cursor[c]++] = f;
        }
    }

    free(cursor);
    return buckets;
}

/**
 * free_cluster_frame_buckets() - Release resources allocated by create_cluster_frame_buckets.
 * @buckets: Pointer to ClusterFrameBuckets to release.
 */
static void free_cluster_frame_buckets(
    ClusterFrameBuckets *buckets)
{
    if (buckets != NULL)
    {
        free(buckets->offsets);
        free(buckets->frame_indices);
        free(buckets);
    }
}

#ifdef USE_PNG
/**
 * write_clusters_and_averages_png() - Export cluster member frames and averages as PNG files.
 * @out_dir:        Target output directory.
 * @config:         Active ClusterConfig.
 * @state:          Active ClusterState.
 * @cluster_counts: Frame counts per cluster.
 * @buckets:        Pre-bucketed frame indices per cluster.
 * @width:          Image width in pixels.
 * @height:         Image height in pixels.
 * @nelements:      Pixel count per frame.
 * @avg_buffer:     Preallocated scratch buffer for computing frame averages.
 */
static void write_clusters_and_averages_png(
    const char                *out_dir,
    const ClusterConfig       *config,
    const ClusterState        *state,
    const int                 *cluster_counts,
    const ClusterFrameBuckets *buckets,
    long                       width,
    long                       height,
    long                       nelements,
    double                    *avg_buffer)
{
    char out_path[4096];

    for (int c = 0; c < state->num_clusters; c++)
    {
        if (cluster_counts[c] == 0)
        {
            continue;
        }

        if (config->output.output_clusters)
        {
            char cluster_dir[1024];
            snprintf(cluster_dir, sizeof(cluster_dir), "%s/cluster_%04d", out_dir, c);
            safe_mkdir(cluster_dir);
        }

        if (config->output.average_mode && avg_buffer != NULL)
        {
            memset(avg_buffer, 0, (size_t)nelements * sizeof(double));
        }

        long num_members = (buckets != NULL) ? (long)cluster_counts[c] :
                           get_tracked_frames(config, state);
        long offset = (buckets != NULL) ? buckets->offsets[c] : 0;

        for (long j = 0; j < num_members; j++)
        {
            long f = (buckets != NULL) ? buckets->frame_indices[offset + j] : j;
            if (buckets == NULL && state->assignments[f] != c)
            {
                continue;
            }

            Frame *fr = getframe_at(f);
            if (fr != NULL)
            {
                if (config->output.output_clusters)
                {
                    char cluster_dir[1024];
                    snprintf(cluster_dir, sizeof(cluster_dir), "%s/cluster_%04d", out_dir, c);
                    snprintf(out_path, sizeof(out_path), "%s/frame%05ld.png", cluster_dir, f);
                    write_png_frame_typed(out_path, fr->data, fr->is_double, width, height);
                }
                if (config->output.average_mode && avg_buffer != NULL)
                {
                    for (long k = 0; k < nelements; k++)
                    {
                        double v = fr->is_double ?
                            ((double *)fr->data)[k] : (double)((float *)fr->data)[k];
                        avg_buffer[k] += v;
                    }
                }
                free_frame(fr);
            }
        }

        if (config->output.average_mode && avg_buffer != NULL)
        {
            for (long k = 0; k < nelements; k++)
            {
                avg_buffer[k] /= cluster_counts[c];
            }
            snprintf(out_path, sizeof(out_path), "%s/average_%04d.png", out_dir, c);
            write_png_frame(out_path, avg_buffer, width, height);
        }
    }
}
#endif // USE_PNG

/**
 * write_clusters_and_averages_ascii() - Export cluster member frames and averages to ASCII text.
 * @out_dir:        Target output directory.
 * @config:         Active ClusterConfig.
 * @state:          Active ClusterState.
 * @cluster_counts: Frame counts per cluster.
 * @buckets:        Pre-bucketed frame indices per cluster.
 * @nelements:      Total elements per frame.
 * @avg_buffer:     Preallocated scratch buffer for frame averages.
 */
static void write_clusters_and_averages_ascii(
    const char                *out_dir,
    const ClusterConfig       *config,
    const ClusterState        *state,
    const int                 *cluster_counts,
    const ClusterFrameBuckets *buckets,
    long                       nelements,
    double                    *avg_buffer)
{
    char out_path[4096];
    char abuf[65536];
    FILE *avg_file = NULL;

    if (config->output.average_mode)
    {
        snprintf(out_path, sizeof(out_path), "%s/average.txt", out_dir);
        avg_file = fopen(out_path, "w");
        if (avg_file != NULL)
        {
            setvbuf(avg_file, abuf, _IOFBF, sizeof(abuf));
        }
    }

    for (int c = 0; c < state->num_clusters; c++)
    {
        if (cluster_counts[c] == 0)
        {
            if (avg_file != NULL)
            {
                for (long k = 0; k < nelements; k++)
                {
                    fprintf(avg_file, "0.0 ");
                }
                fprintf(avg_file, "\n");
            }
            continue;
        }

        char cbuf[65536];
        FILE *cfptr = NULL;
        if (config->output.output_clusters)
        {
            char fname[1024];
            snprintf(fname, sizeof(fname), "%s/cluster_%d.txt", out_dir, c);
            cfptr = fopen(fname, "w");
            if (cfptr != NULL)
            {
                setvbuf(cfptr, cbuf, _IOFBF, sizeof(cbuf));
            }
        }

        if (config->output.average_mode && avg_buffer != NULL)
        {
            memset(avg_buffer, 0, (size_t)nelements * sizeof(double));
        }

        long num_members = (buckets != NULL) ? (long)cluster_counts[c] :
                           get_tracked_frames(config, state);
        long offset = (buckets != NULL) ? buckets->offsets[c] : 0;

        for (long j = 0; j < num_members; j++)
        {
            long f = (buckets != NULL) ? buckets->frame_indices[offset + j] : j;
            if (buckets == NULL && state->assignments[f] != c)
            {
                continue;
            }

            Frame *fr = getframe_at(f);
            if (fr != NULL)
            {
                for (long k = 0; k < nelements; k++)
                {
                    double v = fr->is_double ?
                        ((double *)fr->data)[k] : (double)((float *)fr->data)[k];
                    if (cfptr != NULL)
                    {
                        fprintf(cfptr, "%f ", v);
                    }
                    if (config->output.average_mode && avg_buffer != NULL)
                    {
                        avg_buffer[k] += v;
                    }
                }
                if (cfptr != NULL)
                {
                    fprintf(cfptr, "\n");
                }
                free_frame(fr);
            }
        }

        if (cfptr != NULL)
        {
            fclose(cfptr);
        }

        if (avg_file != NULL && avg_buffer != NULL)
        {
            for (long k = 0; k < nelements; k++)
            {
                fprintf(avg_file, "%f ", avg_buffer[k] / cluster_counts[c]);
            }
            fprintf(avg_file, "\n");
        }
    }

    if (avg_file != NULL)
    {
        fclose(avg_file);
    }
}

#ifdef USE_CFITSIO
/**
 * write_clusters_and_averages_fits() - Export cluster cubes and average images as FITS.
 * @out_dir:        Target output directory.
 * @config:         Active ClusterConfig.
 * @state:          Active ClusterState.
 * @cluster_counts: Frame counts per cluster.
 * @buckets:        Pre-bucketed frame indices per cluster.
 * @width:          Image width in pixels.
 * @height:         Image height in pixels.
 * @nelements:      Pixel count per frame.
 * @avg_buffer:     Preallocated scratch buffer for frame averages.
 */
static void write_clusters_and_averages_fits(
    const char                *out_dir,
    const ClusterConfig       *config,
    const ClusterState        *state,
    const int                 *cluster_counts,
    const ClusterFrameBuckets *buckets,
    long                       width,
    long                       height,
    long                       nelements,
    double                    *avg_buffer)
{
    char out_path[4096];
    int status = 0;
    fitsfile *avg_ptr = NULL;

    if (config->output.average_mode)
    {
        snprintf(out_path, sizeof(out_path), "!%s/average.fits", out_dir);
        fits_create_file(&avg_ptr, out_path, &status);
        long anaxes[3] = {width, height, state->num_clusters};
        fits_create_img(avg_ptr, DOUBLE_IMG, 3, anaxes, &status);
    }

    for (int c = 0; c < state->num_clusters; c++)
    {
        if (cluster_counts[c] == 0)
        {
            continue;
        }

        fitsfile *cfptr = NULL;
        if (config->output.output_clusters)
        {
            char fname[1024];
            snprintf(fname, sizeof(fname), "!%s/cluster_%d.fits", out_dir, c);
            fits_create_file(&cfptr, fname, &status);
            long cnaxes[3] = {width, height, cluster_counts[c]};
            int bitpix = config->algo.use_double ? DOUBLE_IMG : FLOAT_IMG;
            fits_create_img(cfptr, bitpix, 3, cnaxes, &status);
        }

        if (config->output.average_mode && avg_buffer != NULL)
        {
            memset(avg_buffer, 0, (size_t)nelements * sizeof(double));
        }

        int fr_count = 0;
        long num_members = (buckets != NULL) ? (long)cluster_counts[c] :
                           get_tracked_frames(config, state);
        long offset = (buckets != NULL) ? buckets->offsets[c] : 0;

        for (long j = 0; j < num_members; j++)
        {
            long f = (buckets != NULL) ? buckets->frame_indices[offset + j] : j;
            if (buckets == NULL && state->assignments[f] != c)
            {
                continue;
            }

            Frame *fr = getframe_at(f);
            if (fr != NULL)
            {
                if (cfptr != NULL)
                {
                    long fpixel[3] = {1, 1, fr_count + 1};
                    int dtype = fr->is_double ? TDOUBLE : TFLOAT;
                    fits_write_pix(cfptr, dtype, fpixel, nelements, fr->data, &status);
                }
                if (config->output.average_mode && avg_buffer != NULL)
                {
                    for (long k = 0; k < nelements; k++)
                    {
                        double v = fr->is_double ?
                            ((double *)fr->data)[k] : (double)((float *)fr->data)[k];
                        avg_buffer[k] += v;
                    }
                }
                free_frame(fr);
                fr_count++;
            }
        }

        if (cfptr != NULL)
        {
            fits_close_file(cfptr, &status);
        }

        if (config->output.average_mode && avg_ptr != NULL && avg_buffer != NULL)
        {
            for (long k = 0; k < nelements; k++)
            {
                avg_buffer[k] /= cluster_counts[c];
            }
            long fpixel[3] = {1, 1, c + 1};
            fits_write_pix(avg_ptr, TDOUBLE, fpixel, nelements, avg_buffer, &status);
        }
    }

    if (avg_ptr != NULL)
    {
        fits_close_file(avg_ptr, &status);
    }
}
#endif // USE_CFITSIO

/**
 * write_clusters_and_averages() - Export cluster data and computed averages in active formats.
 * @out_dir:        Target output directory.
 * @config:         Active ClusterConfig.
 * @state:          Active ClusterState.
 * @cluster_counts: Frame counts per cluster.
 * @width:          Image width in pixels.
 * @height:         Image height in pixels.
 * @nelements:      Total elements per frame.
 */
static void write_clusters_and_averages(
    const char          *out_dir,
    const ClusterConfig *config,
    const ClusterState  *state,
    const int           *cluster_counts,
    long                 width,
    long                 height,
    long                 nelements)
{
    ClusterFrameBuckets *buckets = create_cluster_frame_buckets(config, state, cluster_counts);
    double *avg_buffer = config->output.average_mode ?
        calloc((size_t)nelements, sizeof(double)) : NULL;

    int active_cluster_count = 0;
    for (int c = 0; c < state->num_clusters; c++)
    {
        if (cluster_counts[c] > 0)
        {
            active_cluster_count++;
        }
    }

    if (config->output.output_clusters &&
        (config->output.pngout_mode || config->output.fitsout_mode || !config->output.no_txt))
    {
        printf("Writing cluster files (%d files)\n", active_cluster_count);
    }
    if (config->output.average_mode &&
        (config->output.pngout_mode || config->output.fitsout_mode || !config->output.no_txt))
    {
        printf("Writing average cluster files\n");
    }

    if (config->output.pngout_mode)
    {
#ifdef USE_PNG
        write_clusters_and_averages_png(
            out_dir, config, state, cluster_counts, buckets, width, height, nelements, avg_buffer
        );
#endif
    }
    else if (!config->output.no_txt &&
             (is_ascii_input_mode() || is_stream_input_mode() || height == 1) &&
             !config->output.fitsout_mode)
    {
        write_clusters_and_averages_ascii(
            out_dir, config, state, cluster_counts, buckets, nelements, avg_buffer
        );
    }
    else
    {
#ifdef USE_CFITSIO
        write_clusters_and_averages_fits(
            out_dir, config, state, cluster_counts, buckets, width, height, nelements, avg_buffer
        );
#endif
    }

    free(avg_buffer);
    free_cluster_frame_buckets(buckets);
} // write_clusters_and_averages

/**
 * write_clustered_output_file() - Export reconstructed signal stream grouped by cluster.
 * @out_dir:   Output directory path.
 * @config:    Active clustering configuration.
 * @state:     Active clustering state holding assignment records.
 * @nelements: Total scalar elements per frame vector.
 */
static void write_clustered_output_file(
    const char          *out_dir,
    const ClusterConfig *config,
    const ClusterState  *state,
    long                 nelements)
{
    if (!config->output.output_clustered || config->output.no_txt)
    {
        return;
    }

    printf("Writing clustered output file\n");
    const char *slash = strrchr(config->input.fits_filename, '/');
    const char *base_name_only = slash ? (slash + 1) : config->input.fits_filename;

    char *temp_base = strdup(base_name_only);
    char *ext = strrchr(temp_base, '.');
    if (ext != NULL && strcmp(ext, ".txt") == 0)
    {
        *ext = '\0';
    }

    char *clustered_fname = malloc(strlen(out_dir) + strlen(temp_base) + 30);
    if (clustered_fname != NULL)
    {
        sprintf(clustered_fname, "%s/%s.clustered.txt", out_dir, temp_base);
        free(temp_base);
        FILE *clustered_out = fopen(clustered_fname, "w");
        if (clustered_out != NULL)
        {
            char buf[65536];
            setvbuf(clustered_out, buf, _IOFBF, sizeof(buf));
            fprintf(clustered_out, "# Parameters:\n");
            fprintf(clustered_out, "# rlim %.6f\n", config->algo.rlim);
            fprintf(clustered_out, "# dprob %.6f\n", config->algo.deltaprob);
            fprintf(clustered_out, "# maxcl %d\n", config->algo.maxnbclust);
            fprintf(clustered_out, "# maxim %ld\n", config->input.maxnbfr);
            fprintf(clustered_out, "# gprob_mode %d\n", config->optim.gprob_mode);
            fprintf(clustered_out, "# fmatcha %.2f\n", config->optim.fmatch_a);
            fprintf(clustered_out, "# fmatchb %.2f\n", config->optim.fmatch_b);

            fprintf(clustered_out, "# Stats:\n");
            fprintf(clustered_out, "# Total Clusters %d\n", state->num_clusters);
            fprintf(clustered_out,
                    "# Total Distance Computations %ld\n",
                    state->telemetry.framedist_calls);
            fprintf(clustered_out, "# Clusters Pruned %ld\n",
                    state->telemetry.clusters_pruned);

            double avg_dist = 0.0;
            if (state->telemetry.total_frames_processed > 0)
            {
                avg_dist = (double)state->telemetry.framedist_calls /
                           (double)state->telemetry.total_frames_processed;
            }
            fprintf(clustered_out, "# Avg Dist/Frame %.2f\n", avg_dist);

            if (state->telemetry.pruned_fraction_sum && state->telemetry.step_counts)
            {
                for (int k = 0; k < state->telemetry.max_steps_recorded; k++)
                {
                    if (state->telemetry.step_counts[k] > 0)
                    {
                        fprintf(clustered_out,
                                "# Pruning Step %d: %.4f\n",
                                k,
                                state->telemetry.pruned_fraction_sum[k] /
                                state->telemetry.step_counts[k]);
                    }
                    else if (k > 0 && state->telemetry.step_counts[k] == 0)
                    {
                        break;
                    }
                }
            }

            int next_new_cluster = 0;
            long max_tracked = get_tracked_frames(config, state);
            for (long i = 0; i < max_tracked; i++)
            {
                int assigned = state->assignments[i];
                if (assigned == next_new_cluster && assigned < state->num_clusters)
                {
                    const Frame *anc = &state->clusters[assigned].anchor;
                    fprintf(clustered_out, "# NEWCLUSTER %d %ld ", assigned, i);
                    for (long k = 0; k < nelements; k++)
                    {
                        double v = anc->is_double ?
                            ((const double *)anc->data)[k] :
                            (double)((const float *)anc->data)[k];
                        fprintf(clustered_out, "%f ", v);
                    }
                    fprintf(clustered_out, "\n");
                    next_new_cluster++;
                }

                Frame *fr = getframe_at(i);
                if (fr != NULL)
                {
                    fprintf(clustered_out, "%ld %d ", i, assigned);
                    for (long k = 0; k < nelements; k++)
                    {
                        double v = fr->is_double ?
                            ((double *)fr->data)[k] : (double)((float *)fr->data)[k];
                        fprintf(clustered_out, "%f ", v);
                    }
                    fprintf(clustered_out, "\n");
                    free_frame(fr);
                }
            }
            fclose(clustered_out);
        }
        free(clustered_fname);
    }
    else
    {
        free(temp_base);
    }
} // write_clustered_output_file

/**
 * write_results() - Top-level coordinator exporting all clustering outputs and artifacts.
 * @config: Active clustering configuration specifying output flags.
 * @state:  Final clustering state with anchors, memberships, radii, and DCC.
 *
 * Purpose & Context ("What is this used for?"):
 * Called at the completion of run_clustering() to orchestrate writing anchors, membership logs,
 * counts, radii, distance matrices, and summary reports to the configured output directory.
 */
void write_results(
    ClusterConfig *config,
    ClusterState  *state)
{
    char *out_dir = config->output.user_outdir ?
        strdup(config->output.user_outdir) :
        create_output_dir_name(config->input.fits_filename);
    if (!out_dir)
    {
        return;
    }

    long width = get_frame_width();
    long height = get_frame_height();
    long nelements = width * height;
    long max_tracked = get_tracked_frames(config, state);

    int *cluster_counts = calloc((size_t)state->num_clusters, sizeof(int));
    if (cluster_counts != NULL)
    {
        for (long i = 0; i < max_tracked; i++)
        {
            if (state->assignments[i] >= 0 && state->assignments[i] < state->num_clusters)
            {
                cluster_counts[state->assignments[i]]++;
            }
        }
    }

    write_dcc_results(out_dir, config, state);
    write_transition_matrix_results(out_dir, config, state);
    write_anchors_results(out_dir, config, state, width, height, nelements);
    if (cluster_counts != NULL)
    {
        write_counts_results(out_dir, config, state, cluster_counts);
    }
    write_membership_results(out_dir, config, state);
    if (cluster_counts != NULL)
    {
        write_radii_results(out_dir, config, state, cluster_counts);
        write_clusters_and_averages(out_dir, config, state, cluster_counts,
                                    width, height, nelements);
        free(cluster_counts);
    }
    write_clustered_output_file(out_dir, config, state, nelements);

    free(out_dir);
} // write_results
