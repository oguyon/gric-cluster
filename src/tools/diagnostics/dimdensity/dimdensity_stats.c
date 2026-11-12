/**
 * @file dimdensity_stats.c
 * @brief Distribution metrics, percentiles, and histogram calculations.
 */

#define _POSIX_C_SOURCE 200809L
#include "dimdensity_stats.h"
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/**
 * swap_dbl() - Swap two double elements in place.
 */
static inline void swap_dbl(
    double *a,
    double *b)
{
    double t = *a;
    *a = *b;
    *b = t;
}

/**
 * quickselect_range() - Partition @arr[@lo..@hi] so @arr[@k] holds the k-th order statistic.
 */
static void quickselect_range(
    double *arr,
    size_t  lo,
    size_t  hi,
    size_t  k)
{
    while (lo < hi)
    {
        size_t mid = lo + (hi - lo) / 2;
        if (arr[mid] < arr[lo])
        {
            swap_dbl(&arr[lo], &arr[mid]);
        }
        if (arr[hi] < arr[lo])
        {
            swap_dbl(&arr[lo], &arr[hi]);
        }
        if (arr[hi] < arr[mid])
        {
            swap_dbl(&arr[mid], &arr[hi]);
        }
        double pivot = arr[mid];

        size_t lt = lo;
        size_t i = lo;
        size_t gt = hi;
        while (i <= gt)
        {
            if (arr[i] < pivot)
            {
                swap_dbl(&arr[lt], &arr[i]);
                lt++;
                i++;
            }
            else if (arr[i] > pivot)
            {
                swap_dbl(&arr[i], &arr[gt]);
                if (gt == 0)
                {
                    break;
                }
                gt--;
            }
            else
            {
                i++;
            }
        }

        if (k < lt)
        {
            hi = lt - 1;
        }
        else if (k > gt)
        {
            lo = gt + 1;
        }
        else
        {
            return;
        }
    }
}

/**
 * compute_vector_percentiles() - Compute key percentiles in O(N) via hierarchical quickselect.
 * @src:     Source array of double values.
 * @scratch: Mutable scratch buffer of length >= @n.
 * @n:       Number of elements.
 * @pct:     Output percentiles structure.
 */
static void compute_vector_percentiles(
    const double          *src,
    double                *scratch,
    uint64_t               n,
    DimDensityPercentiles *pct)
{
    if (src == NULL || scratch == NULL || n == 0 || pct == NULL)
    {
        return;
    }

    memcpy(scratch, src, (size_t)n * sizeof(double));
    size_t i10 = (size_t)(0.10 * (double)(n - 1));
    size_t i25 = (size_t)(0.25 * (double)(n - 1));
    size_t i50 = (size_t)(0.50 * (double)(n - 1));
    size_t i75 = (size_t)(0.75 * (double)(n - 1));
    size_t i90 = (size_t)(0.90 * (double)(n - 1));

    quickselect_range(scratch, 0, (size_t)(n - 1), i50);
    quickselect_range(scratch, 0, i50, i25);
    quickselect_range(scratch, 0, i25, i10);
    quickselect_range(scratch, i50, (size_t)(n - 1), i75);
    quickselect_range(scratch, i75, (size_t)(n - 1), i90);

    pct->p10 = scratch[i10];
    pct->p25 = scratch[i25];
    pct->p50 = scratch[i50];
    pct->p75 = scratch[i75];
    pct->p90 = scratch[i90];
}

/**
 * compute_histogram() - Populate histogram bins for a given dataset.
 * @values: Array of values.
 * @n:      Number of values.
 * @min_v:  Minimum value bound.
 * @max_v:  Maximum value bound.
 * @bins:   Number of bins.
 * @hist:   Output histogram count array (size bins).
 */
static void compute_histogram(
    const double *values,
    uint64_t      n,
    double        min_v,
    double        max_v,
    int           bins,
    long         *hist)
{
    if (values == NULL || n == 0 || bins <= 0 || hist == NULL)
    {
        return;
    }

    memset(hist, 0, (size_t)bins * sizeof(long));
    double range = max_v - min_v;
    if (range <= 0.0)
    {
        hist[0] = (long)n;
        return;
    }

    double bin_width = range / (double)bins;

    for (uint64_t i = 0; i < n; i++)
    {
        double v = values[i];
        if (isnan(v))
        {
            continue;
        }

        int b = (int)((v - min_v) / bin_width);
        if (b < 0)
        {
            b = 0;
        }
        else if (b >= bins)
        {
            b = bins - 1;
        }
        hist[b]++;
    }
}

/**
 * dimdensity_compute_stats() - Compute distribution statistics and histograms.
 * @results:       Input evaluation results.
 * @stats:         Output statistics structure.
 * @num_hist_bins: Number of histogram bins to allocate (default 15).
 *
 * Return: 0 on success, -1 on error.
 */
int dimdensity_compute_stats(
    const DimDensityResults *results,
    DimDensityStats         *stats,
    int                      num_hist_bins)
{
    if (results == NULL || stats == NULL || results->num_samples == 0)
    {
        return -1;
    }

    uint64_t n = results->num_samples;
    int bins = (num_hist_bins > 0) ? num_hist_bins : 15;

    memset(stats, 0, sizeof(DimDensityStats));
    stats->hist_bins = bins;
    stats->dim_hist = (long *)calloc((size_t)bins, sizeof(long));
    stats->log_dens_hist = (long *)calloc((size_t)bins, sizeof(long));

    if (stats->dim_hist == NULL || stats->log_dens_hist == NULL)
    {
        dimdensity_free_stats(stats);
        return -1;
    }

    // 1. Compute summary stats for local dimension (Median-unbiased k-4/3 and Mean-unbiased k-2)
    double dim_sum = 0.0, dim_min = DBL_MAX, dim_max = -DBL_MAX;
    double dim_mean_unb_sum = 0.0;
    double dim_mean_unb_min = DBL_MAX, dim_mean_unb_max = -DBL_MAX;

    const double *dim_med_arr = results->local_dim_med ?
                                results->local_dim_med : results->local_dim;
    const double *dim_mean_arr = results->local_dim_mean ?
                                 results->local_dim_mean : results->local_dim;

    for (uint64_t i = 0; i < n; i++)
    {
        double d_med = dim_med_arr[i];
        dim_sum += d_med;
        if (d_med < dim_min) dim_min = d_med;
        if (d_med > dim_max) dim_max = d_med;

        double d_mean = dim_mean_arr[i];
        dim_mean_unb_sum += d_mean;
        if (d_mean < dim_mean_unb_min) dim_mean_unb_min = d_mean;
        if (d_mean > dim_mean_unb_max) dim_mean_unb_max = d_mean;
    }

    stats->dim_mean = dim_sum / (double)n;
    stats->dim_min = dim_min;
    stats->dim_max = dim_max;

    stats->dim_mean_unb_mean = dim_mean_unb_sum / (double)n;
    stats->dim_mean_unb_min = dim_mean_unb_min;
    stats->dim_mean_unb_max = dim_mean_unb_max;

    double dim_sq_sum = 0.0, dim_mean_unb_sq_sum = 0.0;
    for (uint64_t i = 0; i < n; i++)
    {
        double diff = dim_med_arr[i] - stats->dim_mean;
        dim_sq_sum += (diff * diff);

        double diff_m = dim_mean_arr[i] - stats->dim_mean_unb_mean;
        dim_mean_unb_sq_sum += (diff_m * diff_m);
    }
    stats->dim_std = (n > 1) ? sqrt(dim_sq_sum / (double)(n - 1)) : 0.0;
    stats->dim_mean_unb_std = (n > 1) ? sqrt(dim_mean_unb_sq_sum / (double)(n - 1)) : 0.0;

    // 2. Compute summary stats for density and log-density
    double dens_sum = 0.0;
    double dens_min = DBL_MAX;
    double dens_max = -DBL_MAX;

    double log_dens_sum = 0.0;
    double log_dens_min = DBL_MAX;
    double log_dens_max = -DBL_MAX;

    for (uint64_t i = 0; i < n; i++)
    {
        double f = results->density[i];
        double lf = results->log_density[i];

        dens_sum += f;
        if (f < dens_min) dens_min = f;
        if (f > dens_max) dens_max = f;

        log_dens_sum += lf;
        if (lf < log_dens_min) log_dens_min = lf;
        if (lf > log_dens_max) log_dens_max = lf;
    }

    stats->dens_mean = dens_sum / (double)n;
    stats->dens_min = dens_min;
    stats->dens_max = dens_max;

    stats->log_dens_mean = log_dens_sum / (double)n;
    stats->log_dens_min = log_dens_min;
    stats->log_dens_max = log_dens_max;

    double dens_sq_sum = 0.0;
    double log_dens_sq_sum = 0.0;
    for (uint64_t i = 0; i < n; i++)
    {
        double diff_d = results->density[i] - stats->dens_mean;
        dens_sq_sum += (diff_d * diff_d);

        double diff_ld = results->log_density[i] - stats->log_dens_mean;
        log_dens_sq_sum += (diff_ld * diff_ld);
    }
    stats->dens_std = (n > 1) ? sqrt(dens_sq_sum / (double)(n - 1)) : 0.0;
    stats->log_dens_std = (n > 1) ? sqrt(log_dens_sq_sum / (double)(n - 1)) : 0.0;

    // 3. Compute Percentiles via O(N) quickselect
    double *tmp_sort = (double *)malloc((size_t)n * sizeof(double));
    if (tmp_sort == NULL)
    {
        dimdensity_free_stats(stats);
        return -1;
    }
    compute_vector_percentiles(dim_med_arr, tmp_sort, n, &stats->dim_pct);
    compute_vector_percentiles(dim_mean_arr, tmp_sort, n, &stats->dim_mean_unb_pct);
    compute_vector_percentiles(results->density, tmp_sort, n, &stats->dens_pct);
    compute_vector_percentiles(results->log_density, tmp_sort, n, &stats->log_dens_pct);
    free(tmp_sort);

    // 4. Compute Histograms
    compute_histogram(dim_med_arr, n, stats->dim_min, stats->dim_max,
                      bins, stats->dim_hist);
    compute_histogram(results->log_density, n, stats->log_dens_min, stats->log_dens_max,
                      bins, stats->log_dens_hist);

    return 0;
}

/**
 * dimdensity_free_stats() - Free memory allocations in DimDensityStats.
 * @stats: Pointer to DimDensityStats.
 */
void dimdensity_free_stats(
    DimDensityStats *stats)
{
    if (stats == NULL)
    {
        return;
    }

    if (stats->dim_hist != NULL)
    {
        free(stats->dim_hist);
        stats->dim_hist = NULL;
    }
    if (stats->log_dens_hist != NULL)
    {
        free(stats->log_dens_hist);
        stats->log_dens_hist = NULL;
    }
}
