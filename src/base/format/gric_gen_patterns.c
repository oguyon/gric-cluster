/**
 * @file gric_gen_patterns.c
 * @brief Implementation of reusable synthetic coordinate and geometric pattern generators.
 */

#include "gric_gen_patterns.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

static uint64_t s_prng_state = 0x853c49e6748fea9bULL;
static int      s_seeded = 0;

/**
 * gric_gen_seed() - Seed the synthetic pattern PRNG for deterministic generation.
 * @seed: 64-bit seed value.
 *
 * Context: Invoked by gric-mktxtseq when the -seed flag is provided, switching
 * rand_double() to a portable SplitMix64 generator that yields bit-identical
 * values across platforms and compilers.
 */
void gric_gen_seed(
    uint64_t seed)
{
    s_prng_state = (seed != 0) ? seed : 0x853c49e6748fea9bULL;
    s_seeded = 1;
    srand((unsigned int)(seed & 0xFFFFFFFFU));
} // gric_gen_seed

/**
 * rand_double() - Generate uniform pseudorandom double in range [0.0, 1.0).
 *
 * Purpose & Context ("What is this used for?"):
 * Invoked by synthetic pattern generators to sample random numbers for geometric coordinates,
 * angles, and radii when producing test datasets for clustering and k-NN benchmarks.
 *
 * Return: Pseudorandom value between 0.0 and 1.0.
 */
double rand_double(
    void)
{
    if (!s_seeded)
    {
        return (double)rand() / (double)RAND_MAX;
    }

    s_prng_state += 0x9e3779b97f4a7c15ULL;
    uint64_t z = s_prng_state;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return (double)((z ^ (z >> 31)) >> 11) * (1.0 / 9007199254740992.0);
} // rand_double

/**
 * gen_random_point() - Generate a uniformly distributed random point in N dimensions.
 * @out: Output coordinate array [dim].
 * @dim: Number of spatial dimensions.
 *
 * Purpose & Context ("What is this used for?"):
 * Invoked by gric-mktxtseq to generate uniform hypersphere (2D/3D) or hypercube (>3D)
 * random point clouds for baseline non-clustered benchmark tests (e.g., 2Drand, 3Drand).
 */
void gen_random_point(
    double *out,
    int     dim)
{
    if (out == NULL || dim <= 0)
    {
        return;
    }
    if (dim == 3)
    {
        double r = cbrt(rand_double());
        double costheta = 1.0 - 2.0 * rand_double();
        double phi = 2.0 * M_PI * rand_double();
        double sintheta = sqrt(1.0 - costheta * costheta);
        out[0] = r * sintheta * cos(phi);
        out[1] = r * sintheta * sin(phi);
        out[2] = r * costheta;
    }
    else if (dim == 2)
    {
        double r = sqrt(rand_double());
        double theta = 2.0 * M_PI * rand_double();
        out[0] = r * cos(theta);
        out[1] = r * sin(theta);
    }
    else
    {
        for (int d = 0; d < dim; d++)
        {
            out[d] = 2.0 * rand_double() - 1.0;
        }
    }
} // gen_random_point

/**
 * gen_randexp_point() - Generate random point with exponentially decaying radial density.
 * @out: Output coordinate array [dim].
 * @dim: Number of spatial dimensions.
 *
 * Purpose & Context ("What is this used for?"):
 * Invoked by gric-mktxtseq to produce non-uniform density distributions with high-density cores
 * and sparse outer halos, testing adaptive radius scaling and density estimation.
 */
void gen_randexp_point(
    double *out,
    int     dim)
{
    if (out == NULL || dim <= 0)
    {
        return;
    }
    if (dim == 3)
    {
        double sigma = 1.0 / sqrt(-2.0 * log(0.01));
        double r;
        do
        {
            double u1;
            double u2;
            double u3;
            double u4;
            do
            {
                u1 = rand_double();
            } while (u1 <= 1e-15);
            u2 = rand_double();
            do
            {
                u3 = rand_double();
            } while (u3 <= 1e-15);
            u4 = rand_double();

            double z0 = sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * u2);
            double z1 = sqrt(-2.0 * log(u1)) * sin(2.0 * M_PI * u2);
            double z2 = sqrt(-2.0 * log(u3)) * cos(2.0 * M_PI * u4);

            out[0] = z0 * sigma;
            out[1] = z1 * sigma;
            out[2] = z2 * sigma;

            r = sqrt(out[0] * out[0] + out[1] * out[1] + out[2] * out[2]);
        } while (r > 1.0);
    }
    else
    {
        gen_random_point(out, dim);
    }
} // gen_randexp_point

/**
 * rand_normal() - Sample a standard normal N(0, 1) variate via Box-Muller transform.
 *
 * Return: Standard normal variate with clamped uniform input u1 >= 1e-15.
 */
static double rand_normal(
    void)
{
    double u1 = rand_double();
    if (u1 < 1e-15)
    {
        u1 = 1e-15;
    }
    double u2 = rand_double();
    return sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * u2);
}

/**
 * gen_sphere_point() - Generate a point on the surface of an N-dimensional unit sphere.
 * @out: Output coordinate array [dim].
 * @dim: Number of spatial dimensions.
 *
 * Purpose & Context ("What is this used for?"):
 * Invoked by synthetic benchmark generators to sample points strictly on spherical manifold
 * boundaries, testing topological continuity and surface clustering.
 */
void gen_sphere_point(
    double *out,
    int     dim)
{
    if (out == NULL || dim <= 0)
    {
        return;
    }
    if (dim == 3)
    {
        double costheta = 1.0 - 2.0 * rand_double();
        double phi = 2.0 * M_PI * rand_double();
        double sintheta = sqrt(1.0 - costheta * costheta);
        out[0] = sintheta * cos(phi);
        out[1] = sintheta * sin(phi);
        out[2] = costheta;
    }
    else if (dim == 2)
    {
        double theta = 2.0 * M_PI * rand_double();
        out[0] = cos(theta);
        out[1] = sin(theta);
    }
    else
    {
        double sum_sq = 0.0;
        for (int d = 0; d < dim; d++)
        {
            double z = rand_normal();
            out[d] = z;
            sum_sq += z * z;
        }
        double norm = (sum_sq > 1e-30) ? sqrt(sum_sq) : 1.0;
        for (int d = 0; d < dim; d++)
        {
            out[d] /= norm;
        }
    }
} // gen_sphere_point

/**
 * gen_circle_point() - Generate trajectory point along a circular periodic orbit.
 * @out:    Output coordinate array [dim].
 * @index:  Current sample index.
 * @period: Number of samples per full cycle revolution.
 * @dim:    Number of dimensions (>= 2).
 *
 * Purpose & Context ("What is this used for?"):
 * Invoked by gric-mktxtseq to generate 2D circular periodic trajectory datasets,
 * testing manifold continuity, temporal prediction (gprob), and cycle tracking.
 */
void gen_circle_point(
    double *out,
    long    index,
    double  period,
    int     dim)
{
    if (out == NULL || dim <= 0)
    {
        return;
    }
    if (period <= 0.0)
    {
        period = 1.0;
    }
    double theta = 2.0 * M_PI * (double)index / period;
    out[0] = cos(theta);
    if (dim >= 2)
    {
        out[1] = sin(theta);
    }
    for (int d = 2; d < dim; d++)
    {
        out[d] = 0.0;
    }
} // gen_circle_point

/**
 * gen_spiral_point() - Generate trajectory point along an Archimedean spiral manifold.
 * @out:          Output coordinate array [dim].
 * @index:        Current point index along trajectory.
 * @total_points: Total points in trajectory.
 * @loops:        Number of spiral revolutions.
 * @dim:          Number of spatial dimensions (2 or 3).
 *
 * Purpose & Context ("What is this used for?"):
 * Invoked by gric-mktxtseq to generate 2Dspiral and 3Dspiral benchmark datasets,
 * testing multi-scale manifold clustering, radius preservation, and nearest-neighbor search.
 */
void gen_spiral_point(
    double *out,
    long    index,
    long    total_points,
    double  loops,
    int     dim)
{
    if (out == NULL || dim <= 0)
    {
        return;
    }
    double t = (total_points > 0) ? ((double)index / (double)total_points) : 0.0;
    if (dim == 3)
    {
        double raw_x = 0.15 * t * cos(2.0 * M_PI * loops * t);
        double raw_y = 0.15 * t * sin(2.0 * M_PI * loops * t);
        double raw_z = 2.0 * t - 1.0;

        double cos60 = 0.5000000000000000;
        double sin60 = 0.8660254037844386;
        double cos30 = 0.8660254037844386;
        double sin30 = 0.5000000000000000;

        double x1 = raw_x * cos60 + raw_z * sin60;
        double z1 = -raw_x * sin60 + raw_z * cos60;
        double y1 = raw_y;

        out[0] = x1;
        out[1] = y1 * cos30 - z1 * sin30;
        out[2] = y1 * sin30 + z1 * cos30;

        for (int d = 3; d < dim; d++)
        {
            out[d] = 0.0;
        }
    }
    else
    {
        double r = t;
        double theta = 2.0 * M_PI * loops * t;
        out[0] = r * cos(theta);
        if (dim >= 2)
        {
            out[1] = r * sin(theta);
        }
        for (int d = 2; d < dim; d++)
        {
            out[d] = 0.0;
        }
    }
} // gen_spiral_point

/**
 * gen_star_point() - Generate point along radiating star manifold arms.
 * @out:          Output coordinate array [dim].
 * @index:        Current point index.
 * @total_points: Total points in dataset.
 * @spokes:       Number of radiating spoke arms.
 * @dim:          Number of spatial dimensions.
 *
 * Purpose & Context ("What is this used for?"):
 * Invoked by gric-mktxtseq to produce star-shaped manifold datasets (3Dstar) to evaluate
 * cluster formation at branching singularities and spoke intersections.
 */
void gen_star_point(
    double *out,
    long    index,
    long    total_points,
    double  spokes,
    int     dim)
{
    (void)total_points;
    if (out == NULL || dim <= 0)
    {
        return;
    }
    int num_spokes = (spokes > 0.0) ? (int)spokes : 20;
    int spoke_idx = (int)(index % num_spokes);

    if (spoke_idx == 0)
    {
        for (int d = 0; d < dim; d++)
        {
            out[d] = 0.0;
        }
        return;
    }

    double phi = acos(1.0 - 2.0 * (double)spoke_idx / (double)num_spokes);
    double theta = M_PI * (1.0 + sqrt(5.0)) * (double)spoke_idx;

    double ux = sin(phi) * cos(theta);
    double uy = sin(phi) * sin(theta);
    double uz = cos(phi);

    double R = 1.0 + 0.5 * (double)spoke_idx;

    out[0] = R * ux;
    if (dim >= 2)
    {
        out[1] = R * uy;
    }
    if (dim >= 3)
    {
        out[2] = R * uz;
    }
    for (int d = 3; d < dim; d++)
    {
        out[d] = 0.0;
    }
} // gen_star_point

/**
 * gen_concentric_point() - Generate point in concentric spherical or circular shells.
 * @out:          Output coordinate array [dim].
 * @index:        Current point index.
 * @total_points: Total points in dataset.
 * @shells:       Number of nested concentric shells.
 * @dim:          Number of spatial dimensions.
 *
 * Purpose & Context ("What is this used for?"):
 * Invoked by synthetic generators to evaluate cluster boundary isolation and distance
 * separation between non-intersecting concentric manifold layers.
 */
void gen_concentric_point(
    double *out,
    long    index,
    long    total_points,
    double  shells,
    int     dim)
{
    (void)total_points;
    if (out == NULL || dim <= 0)
    {
        return;
    }
    int num_shells = (shells > 0.0) ? (int)shells : 5;
    int clusters_per_shell = 10;
    int total_clusters = num_shells * clusters_per_shell + 1;

    int cluster_idx = (int)(index % total_clusters);

    if (cluster_idx == 0)
    {
        for (int d = 0; d < dim; d++)
        {
            out[d] = 0.0;
        }
        return;
    }

    int shell_idx = (cluster_idx - 1) / clusters_per_shell;
    int in_shell_idx = (cluster_idx - 1) % clusters_per_shell;

    double R = 1.5 + 1.0 * (double)shell_idx;
    double theta = 2.0 * M_PI * (double)in_shell_idx / (double)clusters_per_shell;

    out[0] = R * cos(theta);
    if (dim >= 2)
    {
        out[1] = R * sin(theta);
    }
    for (int d = 2; d < dim; d++)
    {
        out[d] = 0.0;
    }
} // gen_concentric_point

/**
 * gen_tree_point() - Generate point along a recursive branching binary tree manifold.
 * @out:          Output coordinate array [dim].
 * @index:        Current point index.
 * @total_points: Total points in dataset.
 * @unused_param: Unused parameter for uniform signature matching.
 * @dim:          Number of spatial dimensions.
 *
 * Purpose & Context ("What is this used for?"):
 * Invoked by synthetic generators to test hierarchical manifold clustering and graph
 * exploration over branching tree networks.
 */
void gen_tree_point(
    double *out,
    long    index,
    long    total_points,
    double  unused_param,
    int     dim)
{
    (void)total_points;
    (void)unused_param;
    if (out == NULL || dim <= 0)
    {
        return;
    }
    int tree_dim = (dim < 5) ? dim : 5;
    if (index % 100 == 0)
    {
        int parent_idx = (int)((index / 100) % 31);
        int L = 0;
        int level_start = 0;
        while (L < 4 && parent_idx >= level_start + (1 << L))
        {
            level_start += (1 << L);
            L++;
        }
        int path_val = parent_idx - level_start;

        for (int d = 0; d < tree_dim; d++)
        {
            if (d < L)
            {
                int bit = (path_val >> (L - 1 - d)) & 1;
                out[d] = (bit == 0 ? -2.0 : 2.0);
            }
            else if (d == L)
            {
                out[d] = -1.0;
            }
            else
            {
                out[d] = 0.0;
            }
        }
    }
    else
    {
        int leaf_idx = (int)(index % 32);
        for (int d = 0; d < tree_dim; d++)
        {
            int bit = (leaf_idx >> (4 - d)) & 1;
            out[d] = (bit == 0 ? -2.0 : 2.0);
        }
    }

    for (int d = 5; d < dim; d++)
    {
        out[d] = 0.0;
    }
} // gen_tree_point

/**
 * gen_concentric_dense_point() - Generate point in concentric shells with high density gradients.
 * @out:          Output coordinate array [dim].
 * @index:        Current point index.
 * @total_points: Total points in dataset.
 * @shells:       Number of nested concentric shells.
 * @dim:          Number of spatial dimensions.
 *
 * Purpose & Context ("What is this used for?"):
 * Invoked by synthetic generators to test entropy gating and candidate pruning under
 * severe non-uniform spatial density conditions.
 */
void gen_concentric_dense_point(
    double *out,
    long    index,
    long    total_points,
    double  shells,
    int     dim)
{
    (void)total_points;
    if (out == NULL || dim <= 0)
    {
        return;
    }
    int num_shells = (shells > 0.0) ? (int)shells : 10;
    int clusters_per_shell = 30;
    int total_clusters = num_shells * clusters_per_shell + 1;

    int cluster_idx = (int)(index % total_clusters);

    if (cluster_idx == 0)
    {
        for (int d = 0; d < dim; d++)
        {
            out[d] = 0.0;
        }
        return;
    }

    int shell_idx = (cluster_idx - 1) / clusters_per_shell;
    int in_shell_idx = (cluster_idx - 1) % clusters_per_shell;

    double R = 1.5 + 1.0 * (double)shell_idx;
    double theta = 2.0 * M_PI * (double)in_shell_idx / (double)clusters_per_shell;

    out[0] = R * cos(theta);
    if (dim >= 2)
    {
        out[1] = R * sin(theta);
    }
    for (int d = 2; d < dim; d++)
    {
        out[d] = 0.0;
    }
} // gen_concentric_dense_point

/**
 * gen_walk_point() - Step a Brownian random walk within a unit bounding ball.
 * @current:   In-out coordinate array [dim] updated with new random step.
 * @step_size: Maximum distance step per iteration.
 * @dim:       Number of spatial dimensions.
 *
 * Purpose & Context ("What is this used for?"):
 * Invoked by gric-mktxtseq to generate continuous random-walk benchmark datasets,
 * simulating diffusion processes and drift in continuous time series.
 */
void gen_walk_point(
    double *current,
    double  step_size,
    int     dim)
{
    if (current == NULL || dim <= 0)
    {
        return;
    }

    double cur_stack[256];
    double *next = (dim <= 256) ? cur_stack : (double *)calloc((size_t)dim, sizeof(double));
    if (next == NULL)
    {
        return;
    }
    int attempts = 0;

    while (1)
    {
        if (dim == 3)
        {
            double costheta = 1.0 - 2.0 * rand_double();
            double phi = 2.0 * M_PI * rand_double();
            double sintheta = sqrt(1.0 - costheta * costheta);
            double dx = step_size * sintheta * cos(phi);
            double dy = step_size * sintheta * sin(phi);
            double dz = step_size * costheta;
            next[0] = current[0] + dx;
            next[1] = current[1] + dy;
            next[2] = current[2] + dz;
        }
        else if (dim == 2)
        {
            double angle = 2.0 * M_PI * rand_double();
            next[0] = current[0] + step_size * cos(angle);
            next[1] = current[1] + step_size * sin(angle);
        }
        else
        {
            double sum_sq = 0.0;
            for (int d = 0; d < dim; d++)
            {
                double z = rand_normal();
                next[d] = z;
                sum_sq += z * z;
            }
            double norm = (sum_sq > 1e-30) ? sqrt(sum_sq) : 1.0;
            for (int d = 0; d < dim; d++)
            {
                next[d] = current[d] + (next[d] / norm) * step_size;
            }
        }

        double r2 = 0.0;
        for (int d = 0; d < dim; d++)
        {
            r2 += next[d] * next[d];
        }

        if (r2 <= 1.0)
        {
            break;
        }

        attempts++;
        if (attempts > 100)
        {
            memcpy(next, current, (size_t)dim * sizeof(double));
            break;
        }
    }

    memcpy(current, next, (size_t)dim * sizeof(double));
    if (next != cur_stack)
    {
        free(next);
    }
} // gen_walk_point
