/**
 * @file probe_engine.c
 * @brief Analysis engine for dataset geometry, variance, and parameter tuning.
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#ifndef _DARWIN_C_SOURCE
#define _DARWIN_C_SOURCE
#endif
#include "probe_engine.h"
#include "gric_bin_io.h"
#include "gric_bin_header.h"
#include "gric_simd.h"
#include "scalar_quant.h"
#include "cluster_locator.h"
#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <unistd.h>
#if GRIC_HAVE_AVX512_TARGET
#include <immintrin.h>
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef USE_CFITSIO
#include <fitsio.h>
#endif

#ifdef USE_IMAGESTREAMIO
#include <ImageStreamIO/ImageStreamIO.h>
#endif

typedef struct
{
    long   idx;
    double var;
} dim_var_pair_t;

static int compare_dim_var_pairs(
    const void *a,
    const void *b)
{
    const dim_var_pair_t *pa = (const dim_var_pair_t *)a;
    const dim_var_pair_t *pb = (const dim_var_pair_t *)b;
    if (pa->var > pb->var)
    {
        return -1;
    }
    if (pa->var < pb->var)
    {
        return 1;
    }
    return (pa->idx < pb->idx) ? -1 : ((pa->idx > pb->idx) ? 1 : 0);
} // compare_dim_var_pairs

#if GRIC_HAVE_AVX512_TARGET
GRIC_TARGET_AVX2
static double probe_l2_dist_avx2(
    const float *restrict a,
    const float *restrict b,
    long                  dim)
{
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    long d = 0;
    for (; d + 16 <= dim; d += 16)
    {
        __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(a + d), _mm256_loadu_ps(b + d));
        __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(a + d + 8), _mm256_loadu_ps(b + d + 8));
        acc0 = _mm256_fmadd_ps(d0, d0, acc0);
        acc1 = _mm256_fmadd_ps(d1, d1, acc1);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    __m128 lo = _mm256_castps256_ps128(acc0);
    __m128 hi = _mm256_extractf128_ps(acc0, 1);
    __m128 s4 = _mm_add_ps(lo, hi);
    s4 = _mm_hadd_ps(s4, s4);
    s4 = _mm_hadd_ps(s4, s4);
    double sum = (double)_mm_cvtss_f32(s4);
    for (; d < dim; d++)
    {
        double diff = (double)a[d] - (double)b[d];
        sum += diff * diff;
    }
    return sqrt(sum);
} // probe_l2_dist_avx2
#endif

static double probe_l2_dist_f32(
    const float *restrict a,
    const float *restrict b,
    long                  dim)
{
#if GRIC_HAVE_AVX512_TARGET
    if (gric_simd_level_fast() >= GRIC_SIMD_AVX2 && dim >= 16)
    {
        return probe_l2_dist_avx2(a, b, dim);
    }
#endif
    double sum = 0.0;
    for (long d = 0; d < dim; d++)
    {
        double diff = (double)a[d] - (double)b[d];
        sum += diff * diff;
    }
    return sqrt(sum);
} // probe_l2_dist_f32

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
 * load_ascii_data() - Ingest ASCII vector coordinates.
 */
static float *load_ascii_data(
    const char *filepath,
    long        max_samples,
    long       *out_frames,
    long       *out_dim)
{
    FILE *fp = fopen(filepath, "r");
    if (fp == NULL)
    {
        return NULL;
    }

    char line[65536];
    long dim = 0;
    long total_lines = 0;
    while (fgets(line, sizeof(line), fp) != NULL)
    {
        char *p = line;
        while (*p == ' ' || *p == '\t')
        {
            p++;
        }
        if (*p == '#' || *p == '\n' || *p == '\r' || *p == '\0')
        {
            continue;
        }
        if (dim == 0)
        {
            char *endptr = NULL;
            while (*p != '\0')
            {
                (void)strtod(p, &endptr);
                if (endptr == p)
                {
                    break;
                }
                dim++;
                p = endptr;
                while (*p == ' ' || *p == '\t' || *p == ',')
                {
                    p++;
                }
            }
            if (dim <= 0)
            {
                break;
            }
        }
        total_lines++;
        if (max_samples > 0 && total_lines >= max_samples)
        {
            break;
        }
    }

    if (dim <= 0 || total_lines <= 0)
    {
        fclose(fp);
        return NULL;
    }

    float *buffer = (float *)malloc((size_t)total_lines * (size_t)dim * sizeof(float));
    if (buffer == NULL)
    {
        fclose(fp);
        return NULL;
    }

    /* Step 3: read coordinates */
    fseek(fp, 0, SEEK_SET);
    long frame_idx = 0;
    while (fgets(line, sizeof(line), fp) && frame_idx < total_lines)
    {
        char *p = line;
        while (*p == ' ' || *p == '\t') p++;
        if (*p == '#' || *p == '\n' || *p == '\r' || *p == '\0')
        {
            continue;
        }

        float *row = buffer + frame_idx * dim;
        char *endptr = NULL;
        for (long d = 0; d < dim; d++)
        {
            row[d] = (float)strtod(p, &endptr);
            if (endptr == p)
            {
                row[d] = 0.0f;
            }
            p = endptr;
            while (*p == ' ' || *p == '\t' || *p == ',') p++;
        }
        frame_idx++;
    }

    fclose(fp);
    *out_frames = frame_idx;
    *out_dim = dim;
    return buffer;
}

/**
 * load_bin_data() - Ingest self-describing GRIC binary datasets.
 */
static float *load_bin_data(
    const char *filepath,
    long        max_samples,
    long       *out_frames,
    long       *out_width,
    long       *out_height,
    long       *out_dim,
    int        *out_is_double)
{
    FILE *fp = fopen(filepath, "rb");
    if (fp == NULL)
    {
        return NULL;
    }

    gric_bin_header_t hdr;
    char *comment = NULL;
    if (gric_bin_read_header(fp, &hdr, &comment) != 0)
    {
        fclose(fp);
        return NULL;
    }
    if (comment != NULL)
    {
        free(comment);
    }

    if (hdr.ndim < 1 || hdr.dims[0] == 0)
    {
        fclose(fp);
        return NULL;
    }
    long total_frames = (long)hdr.dims[0];
    long dim = 1;
    for (uint16_t a = 1; a < hdr.ndim && a < 4; a++)
    {
        if (hdr.dims[a] > 0)
        {
            dim *= (long)hdr.dims[a];
        }
    }
    long width = (hdr.ndim >= 2 && hdr.dims[1] > 0) ? (long)hdr.dims[1] : 1;
    long height = (hdr.ndim >= 3 && dim > width) ? (dim / width) : 1;

    long n_load = total_frames;
    if (max_samples > 0 && max_samples < n_load)
    {
        n_load = max_samples;
    }
    size_t total_elems = (size_t)n_load * (size_t)dim;

    float *buffer = (float *)malloc(total_elems * sizeof(float));
    if (buffer == NULL)
    {
        fclose(fp);
        return NULL;
    }

    size_t elem_size = (hdr.data_type == 8) ? 1 : gric_bin_data_type_size(hdr.data_type);
    if (elem_size == 0)
    {
        free(buffer);
        fclose(fp);
        return NULL;
    }
    if (hdr.data_type == GRIC_BIN_DTYPE_FLOAT32)
    {
        if (fread(buffer, sizeof(float), total_elems, fp) != total_elems)
        {
            free(buffer);
            fclose(fp);
            return NULL;
        }
    }
    else
    {
        if (hdr.data_type == GRIC_BIN_DTYPE_FLOAT64)
        {
            *out_is_double = 1;
        }
        uint8_t *raw = (uint8_t *)malloc(elem_size * total_elems);
        if (raw == NULL || fread(raw, elem_size, total_elems, fp) != total_elems)
        {
            free(raw);
            free(buffer);
            fclose(fp);
            return NULL;
        }
        for (size_t ii = 0; ii < total_elems; ii++)
        {
            switch (hdr.data_type)
            {
                case GRIC_BIN_DTYPE_FLOAT64:
                    buffer[ii] = (float)((const double *)raw)[ii];
                    break;
                case GRIC_BIN_DTYPE_UINT32:
                    buffer[ii] = (float)((const uint32_t *)raw)[ii];
                    break;
                case GRIC_BIN_DTYPE_INT32:
                    buffer[ii] = (float)((const int32_t *)raw)[ii];
                    break;
                case GRIC_BIN_DTYPE_UINT16:
                    buffer[ii] = (float)((const uint16_t *)raw)[ii];
                    break;
                case GRIC_BIN_DTYPE_INT16:
                    buffer[ii] = (float)((const int16_t *)raw)[ii];
                    break;
                case GRIC_BIN_DTYPE_UINT8:
                    buffer[ii] = (float)raw[ii];
                    break;
                case 8: /* INT8 */
                    buffer[ii] = (float)((const int8_t *)raw)[ii];
                    break;
                default:
                    free(raw);
                    free(buffer);
                    fclose(fp);
                    return NULL;
            }
        }
        free(raw);
    }

    fclose(fp);
    *out_frames = n_load;
    *out_width = width;
    *out_height = height;
    *out_dim = dim;
    return buffer;
}

#ifdef USE_CFITSIO
/**
 * load_fits_data() - Ingest FITS 2D tables or 3D cubes.
 */
static float *load_fits_data(
    const char *filepath,
    long        max_samples,
    long       *out_frames,
    long       *out_width,
    long       *out_height,
    long       *out_dim,
    int        *out_is_double)
{
    fitsfile *fptr = NULL;
    int status = 0;

    if (fits_open_file(&fptr, filepath, READONLY, &status))
    {
        return NULL;
    }

    int bitpix = 0;
    int naxis = 0;
    long naxes[4] = {0, 0, 0, 0};

    if (fits_get_img_param(fptr, 4, &bitpix, &naxis, naxes, &status))
    {
        fits_close_file(fptr, &status);
        return NULL;
    }

    if (bitpix == DOUBLE_IMG)
    {
        *out_is_double = 1;
    }

    long width = 1;
    long height = 1;
    long total_frames = 1;

    if (naxis == 1)
    {
        total_frames = naxes[0];
        width = 1;
        height = 1;
    }
    else if (naxis == 2)
    {
        /* Either N x D (vector table) or W x H (single image) */
        width = naxes[0];
        total_frames = naxes[1];
        height = 1;
    }
    else if (naxis >= 3)
    {
        width = naxes[0];
        height = naxes[1];
        total_frames = naxes[2];
    }

    long dim = width * height;
    long n_load = (max_samples > 0 && max_samples < total_frames) ? max_samples : total_frames;
    float *buffer = (float *)malloc((size_t)n_load * (size_t)dim * sizeof(float));
    if (buffer == NULL)
    {
        int cs = 0;
        fits_close_file(fptr, &cs);
        return NULL;
    }

    long fpixel[4] = {1, 1, 1, 1};
    if (fits_read_pix(fptr, TFLOAT, fpixel, n_load * dim, NULL, buffer, NULL, &status))
    {
        int cs = 0;
        free(buffer);
        fits_close_file(fptr, &cs);
        return NULL;
    }

    int close_st = 0;
    fits_close_file(fptr, &close_st);
    *out_frames = n_load;
    *out_width = width;
    *out_height = height;
    *out_dim = dim;
    return buffer;
}
#endif

/**
 * probe_profile_pruning() - Empirically evaluate TE3, TE4, and TE5 pruning.
 * @data:       Dataset samples array [num_frames * dim].
 * @num_frames: Total frame count.
 * @dim:        Dimension count.
 * @rlim:       Calibrated cluster radius.
 * @profile:    Pointer to GricProfile to update.
 */
static void probe_profile_pruning(
    const float *restrict data,
    long                  num_frames,
    long                  dim,
    double                rlim,
    GricProfile          *profile)
{
    if (data == NULL || profile == NULL || num_frames < 6 || dim < 1 || rlim <= 0.0)
    {
        profile->te3_prune_rate = 0.0;
        profile->te4_marginal_rate = 0.0;
        profile->te5_marginal_rate = 0.0;
        profile->te4_enabled = 0;
        profile->te5_enabled = 0;
        strcpy(profile->recommended_prune_mode, "3P");
        return;
    }

    int k_anchors = (int)(num_frames / 3);
    k_anchors = (k_anchors > 32) ? 32 :
        ((k_anchors < 4) ? ((num_frames > 4) ? 4 : (int)num_frames) : k_anchors);
    long *anchor_indices = (long *)malloc((size_t)k_anchors * sizeof(long));
    double *dcc = (double *)malloc((size_t)(k_anchors * k_anchors) * sizeof(double));
    if (anchor_indices == NULL || dcc == NULL)
    {
        free(anchor_indices);
        free(dcc);
        strcpy(profile->recommended_prune_mode, "3P");
        return;
    }

    for (int k = 0; k < k_anchors; k++)
    {
        double frac = (k_anchors > 1) ? (double)k / (double)(k_anchors - 1) : 0.0;
        anchor_indices[k] = (long)(frac * (double)(num_frames - 1));
    }
    for (int i = 0; i < k_anchors; i++)
    {
        const float *ai = data + anchor_indices[i] * dim;
        dcc[i * k_anchors + i] = 0.0;
        for (int j = i + 1; j < k_anchors; j++)
        {
            double dist = probe_l2_dist_f32(ai, data + anchor_indices[j] * dim, dim);
            dcc[i * k_anchors + j] = dist;
            dcc[j * k_anchors + i] = dist;
        }
    }

    int m_queries = (num_frames > 64) ? 64 : (int)num_frames;
    long total_candidates = 0, te3_pruned = 0, te4_marginal_pruned = 0, te5_marginal_pruned = 0;
    long greedy_evals = 0, entropy_evals = 0;

    double *dfc = (double *)malloc((size_t)k_anchors * sizeof(double));
    int *unpruned = (int *)malloc((size_t)k_anchors * sizeof(int));
    int *order_greedy = (int *)malloc((size_t)k_anchors * sizeof(int));
    int *order_entropy = (int *)malloc((size_t)k_anchors * sizeof(int));
    double *cand_lb = (double *)malloc((size_t)k_anchors * sizeof(double));

    if (dfc == NULL || unpruned == NULL || order_greedy == NULL ||
        order_entropy == NULL || cand_lb == NULL)
    {
        free(anchor_indices);
        free(dcc);
        free(dfc);
        free(unpruned);
        free(order_greedy);
        free(order_entropy);
        free(cand_lb);
        profile->te4_enabled = 0;
        profile->te5_enabled = 0;
        profile->entropy_enabled = 0;
        strcpy(profile->recommended_prune_mode, "3P");
        return;
    }

    for (int m = 0; m < m_queries; m++)
    {
        double frac = (m_queries > 1) ? (double)m / (double)(m_queries - 1) : 0.0;
        long q_idx = (long)(frac * (double)(num_frames - 1));
        const float *fq = data + q_idx * dim;

        /* Measure distance from query to all anchors */
        for (int k = 0; k < k_anchors; k++)
        {
            dfc[k] = probe_l2_dist_f32(fq, data + anchor_indices[k] * dim, dim);
        }

        /* Pick first anchor as closest */
        int a1 = 0;
        double min_dfc = dfc[0];
        for (int k = 1; k < k_anchors; k++)
        {
            if (dfc[k] < min_dfc)
            {
                min_dfc = dfc[k];
                a1 = k;
            }
        }

        /* Evaluate TE3 pruning relative to anchor a1 */
        int unpruned_count = 0;
        for (int k = 0; k < k_anchors; k++)
        {
            if (k == a1)
            {
                continue;
            }
            total_candidates++;
            double te3_bound = fabs(dfc[a1] - dcc[a1 * k_anchors + k]);
            if (te3_bound > rlim)
            {
                te3_pruned++;
            }
            else
            {
                unpruned[unpruned_count++] = k;
            }
        }

        /* If unpruned candidates remain and we have a second anchor, evaluate TE4 */
        int remaining_count = unpruned_count;
        if (unpruned_count > 1)
        {
            int a2 = unpruned[0];
            remaining_count = 0;

            for (int u = 1; u < unpruned_count; u++)
            {
                int k = unpruned[u];
                /* Check if anchor a2 also prunes k via TE3 */
                double te3_bound2 = fabs(dfc[a2] - dcc[a2 * k_anchors + k]);
                if (te3_bound2 > rlim)
                {
                    continue;
                }

                /* Check 4-point pruning (TE4) */
                double min_d4 = calc_min_dist_4pt(
                    dfc[a1], dfc[a2], dcc[a1 * k_anchors + a2],
                    dcc[a1 * k_anchors + k], dcc[a2 * k_anchors + k]);
                if (min_d4 > rlim)
                {
                    te4_marginal_pruned++;
                }
                else
                {
                    unpruned[remaining_count++] = k;
                }
            }

            /* If unpruned candidates remain and dim >= 3, evaluate TE5 */
            if (remaining_count > 1 && dim >= 3)
            {
                int a3 = unpruned[0];
                int final_count = 0;
                for (int u = 1; u < remaining_count; u++)
                {
                    int k = unpruned[u];
                    /* Check TE3 and TE4 with a3 */
                    double te3_bound3 = fabs(dfc[a3] - dcc[a3 * k_anchors + k]);
                    if (te3_bound3 > rlim)
                    {
                        continue;
                    }
                    double min_d4_3 = calc_min_dist_4pt(
                        dfc[a1], dfc[a3], dcc[a1 * k_anchors + a3],
                        dcc[a1 * k_anchors + k], dcc[a3 * k_anchors + k]);
                    if (min_d4_3 > rlim)
                    {
                        continue;
                    }

                    /* Check 5-point pruning (TE5) */
                    double min_d5 = calc_min_dist_5pt(
                        dfc[a1], dfc[a2], dfc[a3],
                        dcc[k * k_anchors + a1], dcc[k * k_anchors + a2],
                        dcc[k * k_anchors + a3],
                        dcc[a1 * k_anchors + a2], dcc[a1 * k_anchors + a3],
                        dcc[a2 * k_anchors + a3]);
                    if (min_d5 > rlim)
                    {
                        te5_marginal_pruned++;
                    }
                    else
                    {
                        unpruned[final_count++] = k;
                    }
                }
                remaining_count = final_count;
            }
        }

        /* Simulate greedy vs entropy candidate ordering for remaining candidates */
        if (remaining_count >= 3 && dim >= 8)
        {
            for (int u = 0; u < remaining_count; u++)
            {
                int k = unpruned[u];
                cand_lb[u] = fabs(dfc[a1] - dcc[a1 * k_anchors + k]);
                order_greedy[u] = u;
                order_entropy[u] = u;
            }

            /* Sort order_greedy by cand_lb ascending */
            for (int i = 0; i < remaining_count - 1; i++)
            {
                for (int j = i + 1; j < remaining_count; j++)
                {
                    if (cand_lb[order_greedy[j]] < cand_lb[order_greedy[i]])
                    {
                        int tmp = order_greedy[i];
                        order_greedy[i] = order_greedy[j];
                        order_greedy[j] = tmp;
                    }
                }
            }

            for (int u = 0; u < remaining_count; u++)
            {
                greedy_evals++;
                int k = unpruned[order_greedy[u]];
                if (dfc[k] <= rlim)
                {
                    break;
                }
            }

            /* Entropy ordering: select candidate closest to median lower bound */
            double med_lb = cand_lb[order_greedy[remaining_count / 2]];
            for (int i = 0; i < remaining_count - 1; i++)
            {
                for (int j = i + 1; j < remaining_count; j++)
                {
                    double diff_i = fabs(cand_lb[order_entropy[i]] - med_lb);
                    double diff_j = fabs(cand_lb[order_entropy[j]] - med_lb);
                    if (diff_j < diff_i)
                    {
                        int tmp = order_entropy[i];
                        order_entropy[i] = order_entropy[j];
                        order_entropy[j] = tmp;
                    }
                }
            }

            for (int u = 0; u < remaining_count; u++)
            {
                entropy_evals++;
                int k = unpruned[order_entropy[u]];
                if (dfc[k] <= rlim)
                {
                    break;
                }
            }
        }
    } // for (int m = 0; m < m_queries; m++)

    double te3_rate = (total_candidates > 0) ?
        ((double)te3_pruned / (double)total_candidates) : 0.0;
    double te4_marg = (total_candidates > 0) ?
        ((double)te4_marginal_pruned / (double)total_candidates) : 0.0;
    double te5_marg = (total_candidates > 0) ?
        ((double)te5_marginal_pruned / (double)total_candidates) : 0.0;

    profile->te3_prune_rate = te3_rate;
    profile->te4_marginal_rate = te4_marg;
    profile->te5_marginal_rate = te5_marg;

    double cost_dist = 2.0 * (double)dim;
    int use_te5 = (dim >= 8 && (te5_marg * cost_dist - 120.0) > 0.0 && te5_marg >= 0.03);
    int use_te4 = use_te5 || (dim >= 4 && (te4_marg * cost_dist - 40.0) > 0.0 && te4_marg >= 0.03);
    profile->te4_enabled = use_te4 ? 1 : 0;
    profile->te5_enabled = use_te5 ? 1 : 0;
    strcpy(profile->recommended_prune_mode, use_te5 ? "5P" : (use_te4 ? "4P" : "3P"));
    profile->entropy_enabled =
        (dim >= 8 && greedy_evals > 20 && (double)entropy_evals < (double)greedy_evals * 0.95) ?
        1 : 0;
    profile->entropy_gate = 0.20;

    free(anchor_indices);
    free(dcc);
    free(dfc);
    free(unpruned);
    free(order_greedy);
    free(order_entropy);
    free(cand_lb);
}

/**
 * probe_run() - Execute the complete dataset profiling pipeline.
 * @config:  Input probe configuration.
 * @results: Output results container.
 *
 * Return: 0 on success, -1 on failure.
 */
int probe_run(
    const ProbeConfig *config,
    ProbeResults      *results)
{
    if (config == NULL || results == NULL)
    {
        return -1;
    }

    memset(results, 0, sizeof(ProbeResults));
    long max_samples = config->force_all ? 0 :
        ((config->sample_limit > 0) ? config->sample_limit : 5000);

    float *data = NULL;
    long num_frames = 0;
    long width = 1;
    long height = 1;
    long dim = 0;
    int is_double = config->use_double;

    const char *ext = strrchr(config->dataset_path, '.');

    if (config->show_progress)
    {
        fprintf(stderr, "[PROBE: 10%%] Ingesting dataset frames\n");
        fflush(stderr);
    }

    char actual_path[1024];
    snprintf(actual_path, sizeof(actual_path), "%s", config->dataset_path);

    int is_bin = 0;
    if (ext != NULL && (strcasecmp(ext, ".bin") == 0 || strcasecmp(ext, ".clusterdat") == 0))
    {
        is_bin = 1;
    }
    else
    {
        char bin_candidate[1024];
        snprintf(bin_candidate, sizeof(bin_candidate), "%s.bin", config->dataset_path);
        if (access(bin_candidate, R_OK) == 0)
        {
            snprintf(actual_path, sizeof(actual_path), "%s", bin_candidate);
            is_bin = 1;
        }
        else
        {
            FILE *fp = fopen(actual_path, "rb");
            if (fp != NULL)
            {
                char magic[4];
                if (fread(magic, 1, 4, fp) == 4 && memcmp(magic, GRIC_BIN_MAGIC, 4) == 0)
                {
                    is_bin = 1;
                }
                fclose(fp);
            }
        }
    }

    if (is_bin)
    {
        data = load_bin_data(actual_path, max_samples, &num_frames,
                             &width, &height, &dim, &is_double);
    }
#ifdef USE_CFITSIO
    else if ((ext != NULL && strcasecmp(ext, ".fits") == 0) ||
             (strlen(config->dataset_path) >= 8 &&
              strcasecmp(config->dataset_path + strlen(config->dataset_path) - 8, ".fits.gz") == 0))
    {
        data = load_fits_data(config->dataset_path, max_samples, &num_frames,
                              &width, &height, &dim, &is_double);
    }
#endif
    else
    {
        data = load_ascii_data(config->dataset_path, max_samples, &num_frames, &dim);
        width = dim;
        height = 1;
    }

    if (data == NULL || num_frames <= 0 || dim <= 0)
    {
        free(data);
        return -1;
    }

    /* Initialize profile container */
    gric_profile_init(&results->profile, dim);
    if (results->profile.var_dim == NULL || results->profile.perm_dim == NULL ||
        results->profile.residual_tail == NULL)
    {
        gric_profile_free(&results->profile);
        free(data);
        return -1;
    }
    snprintf(results->profile.dataset_path, sizeof(results->profile.dataset_path),
             "%s", config->dataset_path);
    results->profile.num_frames = num_frames;
    results->profile.width = width;
    results->profile.height = height;
    results->profile.dim = dim;
    results->profile.is_image = (height > 1) ? 1 : 0;
    results->profile.is_double = is_double;

    if (config->show_progress)
    {
        fprintf(stderr, "[PROBE: 30%%] Computing coordinate statistics and ranges\n");
        fflush(stderr);
    }

    /* Step 1: Row-major cache-sequential coordinate statistics and ranges */
    double global_min = 1e30;
    double global_max = -1e30;
    double *mins = (double *)malloc((size_t)dim * sizeof(double));
    double *maxs = (double *)malloc((size_t)dim * sizeof(double));
    double *sums = (double *)calloc((size_t)dim, sizeof(double));
    double *sum_sqs = (double *)calloc((size_t)dim, sizeof(double));
    dim_var_pair_t *vpairs = (dim_var_pair_t *)malloc((size_t)dim * sizeof(dim_var_pair_t));
    if (mins == NULL || maxs == NULL || sums == NULL || sum_sqs == NULL || vpairs == NULL)
    {
        free(mins);
        free(maxs);
        free(sums);
        free(sum_sqs);
        free(vpairs);
        gric_profile_free(&results->profile);
        free(data);
        return -1;
    }

    const float *f0 = data;
    for (long d = 0; d < dim; d++)
    {
        mins[d] = (double)f0[d];
        maxs[d] = (double)f0[d];
    }
    for (long f = 1; f < num_frames; f++)
    {
        const float *row = data + f * dim;
        for (long d = 0; d < dim; d++)
        {
            double val = (double)row[d];
            if (val < mins[d])
            {
                mins[d] = val;
            }
            if (val > maxs[d])
            {
                maxs[d] = val;
            }
            double delta = val - (double)f0[d];
            sums[d] += delta;
            sum_sqs[d] += delta * delta;
        }
    }

    int dead_count = 0;
    for (long d = 0; d < dim; d++)
    {
        if (mins[d] < global_min)
        {
            global_min = mins[d];
        }
        if (maxs[d] > global_max)
        {
            global_max = maxs[d];
        }
        double var = 0.0;
        if (num_frames > 1)
        {
            var = (sum_sqs[d] - (sums[d] * sums[d]) / (double)num_frames) /
                  (double)(num_frames - 1);
            if (var < 0.0)
            {
                var = 0.0;
            }
        }
        results->profile.var_dim[d] = var;
        vpairs[d].idx = d;
        vpairs[d].var = var;
        if (var < 1e-12)
        {
            dead_count++;
        }
    }
    free(sums);
    free(sum_sqs);
    results->dead_dims_count = dead_count;

    if (config->show_progress)
    {
        fprintf(stderr, "[PROBE: 55%%] Spectral variance analysis and SQ8 calibration\n");
        fflush(stderr);
    }

    /* Step 2: Reentrant spectral variance sorting */
    qsort(vpairs, (size_t)dim, sizeof(dim_var_pair_t), compare_dim_var_pairs);
    for (long d = 0; d < dim; d++)
    {
        results->profile.perm_dim[d] = vpairs[d].idx;
    }
    free(vpairs);

    /* Step 3: Compute residual tail envelopes Omega_m */
    double accum_tail_sq = 0.0;
    for (long ii = dim - 1; ii >= 0; ii--)
    {
        long d = results->profile.perm_dim[ii];
        double range = maxs[d] - mins[d];
        accum_tail_sq += range * range;
        results->profile.residual_tail[ii] = sqrt(accum_tail_sq);
    }

    /* Step 4: Calibrate SQ8 & SQ16 quantization */
    results->profile.use_sq8 = (dim >= 32) ? 1 : 0;
    sq8_init_params(&results->profile.sq8_params, (float)global_min, (float)global_max, dim);
    results->profile.use_sq16 = (dim >= 32) ? 1 : 0;
    sq16_init_params(&results->profile.sq16_params, (float)global_min, (float)global_max, dim);

    if (config->show_progress)
    {
        fprintf(stderr, "[PROBE: 75%%] Sampling pairwise distance spectrum\n");
        fflush(stderr);
    }

    /* Step 5: Subsampled pairwise distance spectrum */
    long s_pairs = (num_frames >= 2 && num_frames < 200) ?
        (num_frames * (num_frames - 1) / 2) : ((num_frames >= 2) ? 10000 : 0);
    if (s_pairs > 10000)
    {
        s_pairs = 10000;
    }

    if (num_frames >= 2 && s_pairs > 0)
    {
        double *dist_samples = (double *)malloc((size_t)s_pairs * sizeof(double));
        long *idx_a = (long *)malloc((size_t)s_pairs * sizeof(long));
        long *idx_b = (long *)malloc((size_t)s_pairs * sizeof(long));
        if (dist_samples != NULL && idx_a != NULL && idx_b != NULL)
        {
            unsigned int seed = 42;
            for (long s = 0; s < s_pairs; s++)
            {
                long i = rand_r(&seed) % num_frames;
                long j = rand_r(&seed) % num_frames;
                while (j == i)
                {
                    j = rand_r(&seed) % num_frames;
                }
                idx_a[s] = i;
                idx_b[s] = j;
            }

#ifdef _OPENMP
            #pragma omp parallel for schedule(static)
#endif
            for (long s = 0; s < s_pairs; s++)
            {
                dist_samples[s] = probe_l2_dist_f32(
                    data + idx_a[s] * dim, data + idx_b[s] * dim, dim);
            }

            qsort(dist_samples, (size_t)s_pairs, sizeof(double), compare_doubles);
            results->profile.dist_min = dist_samples[0];
            results->profile.dist_p01 = dist_samples[(long)(s_pairs * 0.01)];
            results->profile.dist_p03 = dist_samples[(long)(s_pairs * 0.03)];
            results->profile.dist_p05 = dist_samples[(long)(s_pairs * 0.05)];
            results->profile.dist_p10 = dist_samples[(long)(s_pairs * 0.10)];
            results->profile.dist_p25 = dist_samples[(long)(s_pairs * 0.25)];
            results->profile.dist_p50 = dist_samples[(long)(s_pairs * 0.50)];
            results->profile.dist_p75 = dist_samples[(long)(s_pairs * 0.75)];
            results->profile.dist_p90 = dist_samples[(long)(s_pairs * 0.90)];
            results->profile.dist_max = dist_samples[s_pairs - 1];
            results->profile.rlim_p01 = results->profile.dist_p01;
            results->profile.rlim_p03 = results->profile.dist_p03;
        }
        free(dist_samples);
        free(idx_a);
        free(idx_b);
    }

    /* Step 6: Radius presets (Pairwise distance percentiles) */
    results->profile.rlim_fine = results->profile.dist_p05;
    results->profile.rlim_balanced = results->profile.dist_p10;
    results->profile.rlim_coarse = results->profile.dist_p25;
    results->profile.rlim_recommended = results->profile.rlim_balanced;
    strcpy(results->profile.preset_name, "balanced");

    if (config->show_progress)
    {
        fprintf(stderr, "[PROBE: 90%%] Evaluating temporal continuity and presets\n");
        fflush(stderr);
    }

    /* Step 7: Temporal autocorrelation & continuity */
    if (num_frames >= 2)
    {
        double sum_seq = 0.0;
        long seq_pairs = (num_frames < 2000) ? (num_frames - 1) : 2000;
#ifdef _OPENMP
        #pragma omp parallel for reduction(+:sum_seq) schedule(static)
#endif
        for (long t = 0; t < seq_pairs; t++)
        {
            sum_seq += probe_l2_dist_f32(data + t * dim, data + (t + 1) * dim, dim);
        }
        double d_seq = sum_seq / (double)seq_pairs;
        double cr = (results->profile.dist_p50 > 0.0) ? (d_seq / results->profile.dist_p50) : 1.0;
        results->profile.continuity_ratio = cr;
        results->noise_floor_est = d_seq / sqrt(2.0 * (double)dim);
        results->profile.noise_floor_est = results->noise_floor_est;
        results->profile.tm_mixing_coeff = (cr < 0.20) ? 0.35 : ((cr < 0.50) ? 0.15 : 0.0);
        results->profile.pred_enabled = (cr < 0.50) ? 1 : 0;
        if (cr < 0.50)
        {
            int hz = (int)(15.0 / (cr + 0.01));
            results->profile.pred_len = 2;
            results->profile.pred_h = (hz > 2000) ? 2000 : ((hz < 100) ? 100 : hz);
        }
        if (results->profile.rlim_balanced > 0.0)
        {
            double eta = results->profile.noise_floor_est / results->profile.rlim_balanced;
            double c = (eta > 0.25) ? ((1.0 + (eta - 0.25) > 1.5) ? 1.5 : 1.0 + (eta - 0.25)) : 1.0;
            results->profile.soft_bayesian_enabled = (eta > 0.25) ? 1 : 0;
            results->profile.soft_bayesian_sigma_coeff = c;
        }
    } // if (num_frames >= 2)

    int use_tiles = (results->profile.is_image && width >= 16 && height >= 16);
    results->profile.tiles_x = use_tiles ? 2 : 1;
    results->profile.tiles_y = use_tiles ? 2 : 1;

    probe_profile_pruning(data, num_frames, dim, results->profile.rlim_balanced,
                          &results->profile);

#ifdef _OPENMP
    results->profile.ncpu = omp_get_max_threads();
#elif defined(_SC_NPROCESSORS_ONLN)
    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    results->profile.ncpu = (ncpu > 0) ? (int)ncpu : 4;
#elif defined(_SC_NPROCESSORS_CONF)
    long ncpu = sysconf(_SC_NPROCESSORS_CONF);
    results->profile.ncpu = (ncpu > 0) ? (int)ncpu : 4;
#else
    results->profile.ncpu = 4;
#endif

    int est_cl = (int)(num_frames * 0.15);
    est_cl = (est_cl < 100) ? 100 : ((est_cl > 10000) ? 10000 : est_cl);
    results->profile.recommended_maxcl = est_cl;
    results->profile.sparse_dcc_enabled = (est_cl >= 2000) ? 1 : 0;
    results->profile.recommend_double = ((global_max - global_min) > 1e7) ? 1 : 0;

    if (config->show_progress)
    {
        fprintf(stderr, "[PROBE: 100%%] Profile calibration complete\n");
        fflush(stderr);
    }

    free(mins);
    free(maxs);
    free(data);
    return 0;
}

/**
 * probe_results_free() - Free resources in a ProbeResults.
 * @results: Pointer to ProbeResults.
 */
void probe_results_free(
    ProbeResults *results)
{
    if (results == NULL)
    {
        return;
    }

    gric_profile_free(&results->profile);
}
