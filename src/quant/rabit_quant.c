/**
 * @file rabit_quant.c
 * @brief Randomized Bit Quantization (RaBitQ) implementation and SIMD FastScan.
 */

#include "rabit_quant.h"
#include "gric_simd.h"
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if !defined(__CUDACC__) && \
    (defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86))
#include <immintrin.h>
#endif

/**
 * rabitq_get_simd_mode() - Query active SIMD mode.
 *
 * Return: Active RaBitQSimdMode enum.
 */
RaBitQSimdMode rabitq_get_simd_mode(void)
{
    GricSimdLevel level = gric_get_simd_level();
    if (level >= GRIC_SIMD_AVX512)
    {
        return RABITQ_SIMD_AVX512;
    }
    if (level >= GRIC_SIMD_AVX2)
    {
        return RABITQ_SIMD_AVX2;
    }
    return RABITQ_SIMD_SCALAR;
}

/**
 * rabitq_get_simd_mode_str() - Get human-readable description of active SIMD mode.
 *
 * Return: Pointer to static string.
 */
const char *rabitq_get_simd_mode_str(void)
{
    RaBitQSimdMode mode = rabitq_get_simd_mode();
    switch (mode)
    {
        case RABITQ_SIMD_AVX512:
            return "AVX-512";
        case RABITQ_SIMD_AVX2:
            return "AVX2";
        default:
            return "Scalar";
    }
}

/**
 * rabitq_compute_pad_dim() - Compute smallest power of 2 >= dim (min 64).
 * @dim: Original vector dimension.
 *
 * Return: Padded dimension as power of 2.
 */
long rabitq_compute_pad_dim(
    long dim)
{
    long pad = 1;
    while (pad < dim)
    {
        pad <<= 1;
    }
    if (pad < 64)
    {
        pad = 64;
    }
    return pad;
}

/**
 * splitmix64_next() - Generate deterministic pseudo-random 64-bit integer.
 * @state: Pointer to 64-bit generator state.
 *
 * Return: Next pseudo-random uint64_t.
 */
static inline uint64_t splitmix64_next(
    uint64_t *state)
{
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

/**
 * rabitq_init_params() - Initialize RaBitQ parameters and random sign-flip vector.
 * @params: Pointer to RaBitQParams struct to initialize.
 * @dim:    Input vector dimension.
 * @bits:   Bit depth (1 or 2).
 * @seed:   Deterministic random seed.
 *
 * Return: 0 on success, -1 on failure.
 */
int rabitq_init_params(
    RaBitQParams *params,
    long          dim,
    int           bits,
    uint64_t      seed)
{
    if (params == NULL || dim <= 0)
    {
        return -1;
    }

    if (bits != 1 && bits != 2)
    {
        bits = 2;
    }

    long dim_pad = rabitq_compute_pad_dim(dim);
    float *sign_flips = (float *)malloc((size_t)dim_pad * sizeof(float));
    if (sign_flips == NULL)
    {
        return -1;
    }

    uint64_t init_seed = (seed != 0) ? seed : RABITQ_DEFAULT_SEED;
    uint64_t rng = init_seed;
    for (long i = 0; i < dim_pad; i++)
    {
        uint64_t r = splitmix64_next(&rng);
        sign_flips[i] = (r & 1) ? 1.0f : -1.0f;
    } // for (long i = 0; i < dim_pad; i++)

    params->dim = dim;
    params->dim_pad = dim_pad;
    params->bits = bits;
    params->seed = init_seed;
    params->sign_flips = sign_flips;
    params->code_bytes_per_vec = (size_t)((dim_pad * bits + 7) / 8);

    return 0;
}

/**
 * rabitq_free_params() - Free allocated sign-flip vector in params.
 * @params: Pointer to initialized RaBitQParams.
 */
void rabitq_free_params(
    RaBitQParams *params)
{
    if (params == NULL)
    {
        return;
    }
    if (params->sign_flips != NULL)
    {
        free(params->sign_flips);
        params->sign_flips = NULL;
    }
}

#if GRIC_HAVE_AVX512_TARGET
/**
 * fwht_in_place_float_avx512() - In-place Fast Walsh-Hadamard Transform using AVX-512.
 * @data: Float buffer of length N (N must be a power of 2 >= 16).
 * @n:    Length of buffer.
 */
GRIC_TARGET_AVX512
static void fwht_in_place_float_avx512(
    float *restrict data,
    long            n)
{
    for (long len = 1; len < n; len <<= 1)
    {
        long step = len << 1;
        for (long i = 0; i < n; i += step)
        {
            long j = 0;
            for (; j <= len - 16; j += 16)
            {
                __m512 u = _mm512_loadu_ps(&data[i + j]);
                __m512 v = _mm512_loadu_ps(&data[i + len + j]);
                __m512 add = _mm512_add_ps(u, v);
                __m512 sub = _mm512_sub_ps(u, v);
                _mm512_storeu_ps(&data[i + j], add);
                _mm512_storeu_ps(&data[i + len + j], sub);
            }
            for (; j < len; j++)
            {
                float u = data[i + j];
                float v = data[i + len + j];
                data[i + j] = u + v;
                data[i + len + j] = u - v;
            }
        } // for (long i = 0; i < n; i += step)
    } // for (long len = 1; len < n; len <<= 1)

    float norm_factor = 1.0f / sqrtf((float)n);
    long k = 0;
    __m512 v_norm = _mm512_set1_ps(norm_factor);
    for (; k <= n - 16; k += 16)
    {
        __m512 val = _mm512_loadu_ps(&data[k]);
        _mm512_storeu_ps(&data[k], _mm512_mul_ps(val, v_norm));
    }
    for (; k < n; k++)
    {
        data[k] *= norm_factor;
    }
}

/**
 * rabitq_apply_signs_float_avx512() - Apply random sign flips using AVX-512.
 * @src:   Input float array [dim].
 * @signs: Sign flip array (+1.0f or -1.0f) [dim].
 * @dst:   Output float array [dim].
 * @dim:   Number of elements.
 */
GRIC_TARGET_AVX512
static void rabitq_apply_signs_float_avx512(
    const float *restrict src,
    const float *restrict signs,
    float       *restrict dst,
    long                  dim)
{
    long i = 0;
    for (; i <= dim - 16; i += 16)
    {
        __m512 v_src = _mm512_loadu_ps(&src[i]);
        __m512 v_sgn = _mm512_loadu_ps(&signs[i]);
        _mm512_storeu_ps(&dst[i], _mm512_mul_ps(v_src, v_sgn));
    }
    for (; i < dim; i++)
    {
        dst[i] = src[i] * signs[i];
    }
}
#endif // GRIC_HAVE_AVX512_TARGET

#if GRIC_HAVE_AVX2_TARGET
/**
 * fwht_in_place_float_avx2() - In-place Fast Walsh-Hadamard Transform using AVX2.
 */
GRIC_TARGET_AVX2
static void fwht_in_place_float_avx2(
    float *restrict data,
    long            n)
{
    for (long len = 1; len < n; len <<= 1)
    {
        long step = len << 1;
        for (long i = 0; i < n; i += step)
        {
            long j = 0;
            for (; j <= len - 8; j += 8)
            {
                __m256 u = _mm256_loadu_ps(&data[i + j]);
                __m256 v = _mm256_loadu_ps(&data[i + len + j]);
                _mm256_storeu_ps(&data[i + j], _mm256_add_ps(u, v));
                _mm256_storeu_ps(&data[i + len + j], _mm256_sub_ps(u, v));
            }
            for (; j < len; j++)
            {
                float u = data[i + j];
                float v = data[i + len + j];
                data[i + j] = u + v;
                data[i + len + j] = u - v;
            }
        }
    }

    float norm_factor = 1.0f / sqrtf((float)n);
    long k = 0;
    __m256 v_norm = _mm256_set1_ps(norm_factor);
    for (; k <= n - 8; k += 8)
    {
        __m256 val = _mm256_loadu_ps(&data[k]);
        _mm256_storeu_ps(&data[k], _mm256_mul_ps(val, v_norm));
    }
    for (; k < n; k++)
    {
        data[k] *= norm_factor;
    }
}

/**
 * rabitq_apply_signs_float_avx2() - Apply random sign flips using AVX2.
 */
GRIC_TARGET_AVX2
static void rabitq_apply_signs_float_avx2(
    const float *restrict src,
    const float *restrict signs,
    float       *restrict dst,
    long                  dim)
{
    long i = 0;
    for (; i <= dim - 8; i += 8)
    {
        __m256 v_src = _mm256_loadu_ps(&src[i]);
        __m256 v_sgn = _mm256_loadu_ps(&signs[i]);
        _mm256_storeu_ps(&dst[i], _mm256_mul_ps(v_src, v_sgn));
    }
    for (; i < dim; i++)
    {
        dst[i] = src[i] * signs[i];
    }
}
#endif // GRIC_HAVE_AVX2_TARGET

/**
 * fwht_in_place_float() - In-place Fast Walsh-Hadamard Transform on float array.
 * @data: Float buffer of length N (N must be a power of 2).
 * @n:    Length of buffer.
 */
static void fwht_in_place_float(
    float *restrict data,
    long            n)
{
    GricSimdLevel level = gric_get_simd_level();
#if GRIC_HAVE_AVX512_TARGET
    if (level >= GRIC_SIMD_AVX512 && n >= 16)
    {
        fwht_in_place_float_avx512(data, n);
        return;
    }
#endif
#if GRIC_HAVE_AVX2_TARGET
    if (level >= GRIC_SIMD_AVX2 && n >= 8)
    {
        fwht_in_place_float_avx2(data, n);
        return;
    }
#endif
    (void)level;
    for (long len = 1; len < n; len <<= 1)
    {
        long step = len << 1;
        for (long i = 0; i < n; i += step)
        {
            for (long j = 0; j < len; j++)
            {
                float u = data[i + j];
                float v = data[i + len + j];
                data[i + j] = u + v;
                data[i + len + j] = u - v;
            }
        }
    }

    float norm_factor = 1.0f / sqrtf((float)n);
    for (long k = 0; k < n; k++)
    {
        data[k] *= norm_factor;
    }
}

/**
 * rabitq_rotate_vector_float() - Apply random sign flips and FWHT to single-precision vector.
 * @src:    Input float array [params->dim].
 * @dst:    Output float buffer [params->dim_pad].
 * @params: Initialized RaBitQParams.
 */
void rabitq_rotate_vector_float(
    const float        *restrict src,
    float              *restrict dst,
    const RaBitQParams *restrict params)
{
    long dim = params->dim;
    long dim_pad = params->dim_pad;
    const float *signs = params->sign_flips;
    GricSimdLevel level = gric_get_simd_level();

    long i = 0;
#if GRIC_HAVE_AVX512_TARGET
    if (level >= GRIC_SIMD_AVX512 && dim >= 16)
    {
        rabitq_apply_signs_float_avx512(src, signs, dst, dim);
        i = dim;
    }
    else
#endif
#if GRIC_HAVE_AVX2_TARGET
    if (level >= GRIC_SIMD_AVX2 && dim >= 8)
    {
        rabitq_apply_signs_float_avx2(src, signs, dst, dim);
        i = dim;
    }
    else
#endif
    {
        (void)level;
        for (; i < dim; i++)
        {
            dst[i] = src[i] * signs[i];
        }
    }
    for (; i < dim_pad; i++)
    {
        dst[i] = 0.0f;
    }

    fwht_in_place_float(dst, dim_pad);
}

/**
 * rabitq_rotate_vector_double() - Apply random sign flips and FWHT to double-precision vector.
 * @src:    Input double array [params->dim].
 * @dst:    Output float buffer [params->dim_pad].
 * @params: Initialized RaBitQParams.
 */
void rabitq_rotate_vector_double(
    const double       *restrict src,
    float              *restrict dst,
    const RaBitQParams *restrict params)
{
    long dim = params->dim;
    long dim_pad = params->dim_pad;
    const float *signs = params->sign_flips;

    long i = 0;
    for (; i < dim; i++)
    {
        dst[i] = (float)src[i] * signs[i];
    }
    for (; i < dim_pad; i++)
    {
        dst[i] = 0.0f;
    }

    fwht_in_place_float(dst, dim_pad);
}

/**
 * rabitq_quantize_rotated_float() - Quantize rotated float vector into bit codes and metadata.
 * @rotated: Rotated float vector [dim_pad].
 * @codes:   Output packed bit array [code_bytes_per_vec].
 * @meta:    Output compact metadata struct.
 * @params:  Initialized RaBitQParams.
 */
void rabitq_quantize_rotated_float(
    const float        *restrict rotated,
    uint8_t            *restrict codes,
    RaBitQMeta         *restrict meta,
    const RaBitQParams *restrict params)
{
    long dim_pad = params->dim_pad;
    int bits = params->bits;
    memset(codes, 0, params->code_bytes_per_vec);

    float norm_sq = 0.0f;
    for (long i = 0; i < dim_pad; i++)
    {
        norm_sq += rotated[i] * rotated[i];
    }
    float norm = sqrtf(norm_sq);
    meta->norm = norm;

    if (norm <= 1e-12f)
    {
        meta->recon_scale = 0.0f;
        meta->err_norm = 0.0f;
        return;
    }

    if (bits == 1)
    {
        float l1_sum = 0.0f;
        for (long i = 0; i < dim_pad; i++)
        {
            float v = rotated[i];
            if (v >= 0.0f)
            {
                codes[i >> 3] |= (uint8_t)(1 << (i & 7));
                l1_sum += v;
            }
            else
            {
                l1_sum -= v;
            }
        } // for (long i = 0; i < dim_pad; i++)

        float alpha = l1_sum / (float)dim_pad;
        meta->recon_scale = alpha;

        float recon_norm_sq = alpha * alpha * (float)dim_pad;
        float diff_sq = norm_sq - recon_norm_sq;
        meta->err_norm = (diff_sq > 0.0f) ? sqrtf(diff_sq) : 0.0f;
    }
    else
    {
        // 2-bit Extended RaBitQ: sign bit (bit 0) and magnitude bit (bit 1)
        float sigma = norm / sqrtf((float)dim_pad);
        float gamma = 0.6745f * sigma;

        float dot_sum = 0.0f;
        float energy_sum = 0.0f;

        for (long i = 0; i < dim_pad; i++)
        {
            float v = rotated[i];
            uint8_t sign_bit = (v >= 0.0f) ? 1 : 0;
            float abs_v = fabsf(v);
            uint8_t mag_bit = (abs_v > gamma) ? 1 : 0;

            uint8_t c2 = sign_bit | (mag_bit << 1);
            long byte_idx = i >> 2;
            long shift = (i & 3) << 1;
            codes[byte_idx] |= (uint8_t)(c2 << shift);

            float level = (mag_bit ? 3.0f : 1.0f) * (sign_bit ? 1.0f : -1.0f);
            dot_sum += v * level;
            energy_sum += level * level;
        } // for (long i = 0; i < dim_pad; i++)

        float beta = (energy_sum > 0.0f) ? (dot_sum / energy_sum) : 0.0f;
        meta->recon_scale = beta;

        float recon_norm_sq = beta * beta * energy_sum;
        float diff_sq = norm_sq - recon_norm_sq;
        meta->err_norm = (diff_sq > 0.0f) ? sqrtf(diff_sq) : 0.0f;
    }
}

/**
 * rabitq_quantize_vector_float() - End-to-end rotation and quantization of float vector.
 * @src:    Input float vector [dim].
 * @codes:  Output packed codes.
 * @meta:   Output metadata.
 * @params: Initialized RaBitQParams.
 */
void rabitq_quantize_vector_float(
    const float        *restrict src,
    uint8_t            *restrict codes,
    RaBitQMeta         *restrict meta,
    const RaBitQParams *restrict params)
{
    float rotated_stack[1024];
    float *rotated = (params->dim_pad <= 1024)
                         ? rotated_stack
                         : (float *)malloc((size_t)params->dim_pad * sizeof(float));
    if (rotated == NULL)
    {
        return;
    }
    rabitq_rotate_vector_float(src, rotated, params);
    rabitq_quantize_rotated_float(rotated, codes, meta, params);
    if (rotated != rotated_stack)
    {
        free(rotated);
    }
}

/**
 * rabitq_quantize_vector_double() - End-to-end rotation and quantization of double vector.
 * @src:    Input double vector [dim].
 * @codes:  Output packed codes.
 * @meta:   Output metadata.
 * @params: Initialized RaBitQParams.
 */
void rabitq_quantize_vector_double(
    const double       *restrict src,
    uint8_t            *restrict codes,
    RaBitQMeta         *restrict meta,
    const RaBitQParams *restrict params)
{
    float rotated_stack[1024];
    float *rotated = (params->dim_pad <= 1024)
                         ? rotated_stack
                         : (float *)malloc((size_t)params->dim_pad * sizeof(float));
    if (rotated == NULL)
    {
        return;
    }
    rabitq_rotate_vector_double(src, rotated, params);
    rabitq_quantize_rotated_float(rotated, codes, meta, params);
    if (rotated != rotated_stack)
    {
        free(rotated);
    }
}

/**
 * rabitq_build_query_lut() - Build 4-dim nibble lookup table for FastScan ADC.
 * @rotated_query: Rotated query float vector [dim_pad].
 * @q_norm:        Query Euclidean norm ||q||.
 * @params:        Initialized RaBitQParams.
 * @out_lut:       Output RaBitQLookupTable struct to populate.
 *
 * Return: 0 on success, -1 on failure.
 */
int rabitq_build_query_lut(
    const float        *restrict rotated_query,
    float                        q_norm,
    const RaBitQParams *restrict params,
    RaBitQLookupTable  *restrict out_lut)
{
    if (rotated_query == NULL || params == NULL || out_lut == NULL)
    {
        return -1;
    }

    long dim_pad = params->dim_pad;
    int bits = params->bits;
    int num_nibbles = (bits == 2) ? (int)(dim_pad / 2) : (int)(dim_pad / 4);
    int8_t *lut_i8 = out_lut->lut_i8;
    if (lut_i8 == NULL)
    {
        lut_i8 = (int8_t *)malloc((size_t)num_nibbles * 16 * sizeof(int8_t));
        if (lut_i8 == NULL)
        {
            return -1;
        }
    }

    float max_abs_sum = 1e-6f;
    if (bits == 1)
    {
        for (int nb = 0; nb < num_nibbles; nb++)
        {
            const float *q = &rotated_query[(long)nb * 4];
            float sum_abs = fabsf(q[0]) + fabsf(q[1]) + fabsf(q[2]) + fabsf(q[3]);
            if (sum_abs > max_abs_sum)
            {
                max_abs_sum = sum_abs;
            }
        }
    }
    else
    {
        for (int nb = 0; nb < num_nibbles; nb++)
        {
            const float *q = &rotated_query[(long)nb * 2];
            float sum_abs = 3.0f * (fabsf(q[0]) + fabsf(q[1]));
            if (sum_abs > max_abs_sum)
            {
                max_abs_sum = sum_abs;
            }
        }
    }

    float scale = 127.0f / max_abs_sum;
    float inv_scale = max_abs_sum / 127.0f;
    static const float level_lut[4] = {-1.0f, 1.0f, -3.0f, 3.0f};

    if (bits == 1)
    {
        for (int nb = 0; nb < num_nibbles; nb++)
        {
            const float *q = &rotated_query[(long)nb * 4];
            for (int pat = 0; pat < 16; pat++)
            {
                float val = q[0] * ((pat & 1) ? 1.0f : -1.0f) +
                            q[1] * ((pat & 2) ? 1.0f : -1.0f) +
                            q[2] * ((pat & 4) ? 1.0f : -1.0f) +
                            q[3] * ((pat & 8) ? 1.0f : -1.0f);
                int32_t ival = (int32_t)roundf(val * scale);
                ival = (ival > 127) ? 127 : ((ival < -127) ? -127 : ival);
                lut_i8[nb * 16 + pat] = (int8_t)ival;
            }
        }
    }
    else
    {
        for (int nb = 0; nb < num_nibbles; nb++)
        {
            const float *q = &rotated_query[(long)nb * 2];
            for (int pat = 0; pat < 16; pat++)
            {
                float val = q[0] * level_lut[pat & 3] + q[1] * level_lut[(pat >> 2) & 3];
                int32_t ival = (int32_t)roundf(val * scale);
                ival = (ival > 127) ? 127 : ((ival < -127) ? -127 : ival);
                lut_i8[nb * 16 + pat] = (int8_t)ival;
            }
        }
    }

    out_lut->dim_pad = dim_pad;
    out_lut->num_nibbles = num_nibbles;
    out_lut->q_norm = q_norm;
    out_lut->scale = scale;
    out_lut->inv_scale = inv_scale;
    out_lut->base_offset = 0.0f;
    out_lut->lut_i8 = lut_i8;

    return 0;
}

/**
 * rabitq_free_query_lut() - Free query lookup table allocations.
 * @lut: Pointer to RaBitQLookupTable to free.
 */
void rabitq_free_query_lut(
    RaBitQLookupTable *lut)
{
    if (lut != NULL && lut->lut_i8 != NULL)
    {
        free(lut->lut_i8);
        lut->lut_i8 = NULL;
    }
}

#if GRIC_HAVE_AVX2_TARGET
#include <pthread.h>

#if defined(_MSC_VER)
__declspec(align(32)) static float rabit_sign_lut256[256][8];
__declspec(align(16)) static float rabit_level_lut4[256][4];
#else
__attribute__((aligned(32))) static float rabit_sign_lut256[256][8];
__attribute__((aligned(16))) static float rabit_level_lut4[256][4];
#endif
static pthread_once_t rabit_lut_once = PTHREAD_ONCE_INIT;

static void rabit_init_luts(void)
{
    static const float sign_tab[2] = {-1.0f, 1.0f};
    static const float level_tab[4] = {-1.0f, 1.0f, -3.0f, 3.0f};
    for (int b = 0; b < 256; b++)
    {
        for (int k = 0; k < 8; k++)
        {
            rabit_sign_lut256[b][k] = sign_tab[(b >> k) & 1];
        }
        for (int k = 0; k < 4; k++)
        {
            rabit_level_lut4[b][k] = level_tab[(b >> (k * 2)) & 3];
        }
    }
}

GRIC_TARGET_AVX2
static inline float rabit_hsum_ps_avx2(
    __m256 v)
{
    __m128 sum128 = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    sum128 = _mm_add_ps(sum128, _mm_movehl_ps(sum128, sum128));
    sum128 = _mm_add_ss(sum128, _mm_shuffle_ps(sum128, sum128, 1));
    return _mm_cvtss_f32(sum128);
}

GRIC_TARGET_AVX2
static float rabitq_dot_1bit_avx2(
    const float   *restrict rotated_query,
    const uint8_t *restrict cand_codes,
    long                    dim_pad)
{
    static const float sign_tab[2] = {-1.0f, 1.0f};
    long num_bytes = dim_pad >> 3;
    __m256 sum0 = _mm256_setzero_ps();
    __m256 sum1 = _mm256_setzero_ps();
    __m256 sum2 = _mm256_setzero_ps();
    __m256 sum3 = _mm256_setzero_ps();
    long q_idx = 0;
    long b = 0;
    for (; b <= num_bytes - 4; b += 4, q_idx += 32)
    {
        sum0 = _mm256_fmadd_ps(_mm256_loadu_ps(&rotated_query[q_idx]),
                               _mm256_load_ps(&rabit_sign_lut256[cand_codes[b + 0]][0]), sum0);
        sum1 = _mm256_fmadd_ps(_mm256_loadu_ps(&rotated_query[q_idx + 8]),
                               _mm256_load_ps(&rabit_sign_lut256[cand_codes[b + 1]][0]), sum1);
        sum2 = _mm256_fmadd_ps(_mm256_loadu_ps(&rotated_query[q_idx + 16]),
                               _mm256_load_ps(&rabit_sign_lut256[cand_codes[b + 2]][0]), sum2);
        sum3 = _mm256_fmadd_ps(_mm256_loadu_ps(&rotated_query[q_idx + 24]),
                               _mm256_load_ps(&rabit_sign_lut256[cand_codes[b + 3]][0]), sum3);
    }
    for (; b < num_bytes; b++, q_idx += 8)
    {
        sum0 = _mm256_fmadd_ps(_mm256_loadu_ps(&rotated_query[q_idx]),
                               _mm256_load_ps(&rabit_sign_lut256[cand_codes[b]][0]), sum0);
    }
    float dot_accum = rabit_hsum_ps_avx2(_mm256_add_ps(_mm256_add_ps(sum0, sum1),
                                                       _mm256_add_ps(sum2, sum3)));
    for (long i = q_idx; i < dim_pad; i++)
    {
        dot_accum += rotated_query[i] * sign_tab[(cand_codes[i >> 3] >> (i & 7)) & 1];
    }
    return dot_accum;
}

GRIC_TARGET_AVX2
static float rabitq_dot_2bit_avx2(
    const float   *restrict rotated_query,
    const uint8_t *restrict cand_codes,
    long                    dim_pad)
{
    static const float level_tab[4] = {-1.0f, 1.0f, -3.0f, 3.0f};
    long num_blocks = dim_pad >> 3;
    __m256 sum0 = _mm256_setzero_ps();
    __m256 sum1 = _mm256_setzero_ps();
    long q_idx = 0;
    long blk = 0;
    for (; blk <= num_blocks - 2; blk += 2, q_idx += 16)
    {
        __m256 lvl0 = _mm256_set_m128(_mm_load_ps(&rabit_level_lut4[cand_codes[blk * 2 + 1]][0]),
                                      _mm_load_ps(&rabit_level_lut4[cand_codes[blk * 2 + 0]][0]));
        sum0 = _mm256_fmadd_ps(_mm256_loadu_ps(&rotated_query[q_idx]), lvl0, sum0);
        __m256 lvl1 = _mm256_set_m128(_mm_load_ps(&rabit_level_lut4[cand_codes[blk * 2 + 3]][0]),
                                      _mm_load_ps(&rabit_level_lut4[cand_codes[blk * 2 + 2]][0]));
        sum1 = _mm256_fmadd_ps(_mm256_loadu_ps(&rotated_query[q_idx + 8]), lvl1, sum1);
    }
    for (; blk < num_blocks; blk++, q_idx += 8)
    {
        __m256 lvl = _mm256_set_m128(_mm_load_ps(&rabit_level_lut4[cand_codes[blk * 2 + 1]][0]),
                                     _mm_load_ps(&rabit_level_lut4[cand_codes[blk * 2 + 0]][0]));
        sum0 = _mm256_fmadd_ps(_mm256_loadu_ps(&rotated_query[q_idx]), lvl, sum0);
    }
    float dot_accum = rabit_hsum_ps_avx2(_mm256_add_ps(sum0, sum1));
    for (long i = q_idx; i < dim_pad; i++)
    {
        dot_accum += rotated_query[i] * level_tab[(cand_codes[i >> 2] >> ((i & 3) << 1)) & 3];
    }
    return dot_accum;
}
#endif // GRIC_HAVE_AVX2_TARGET

/**
 * rabitq_compute_lower_bound() - Guaranteed metric lower bound Euclidean distance.
 * @rotated_query: Rotated query float vector [dim_pad].
 * @q_norm:        Query Euclidean norm ||q||.
 * @cand_codes:    Candidate packed bit codes.
 * @cand_meta:     Candidate metadata record.
 * @params:        Initialized RaBitQParams.
 * @epsilon:       Relative relaxation factor (0.0 for exact, > 0.0 for (1+eps)-ANN).
 *
 * Return: Lower-bound distance as double.
 */
double rabitq_compute_lower_bound(
    const float             *restrict rotated_query,
    float                             q_norm,
    const uint8_t           *restrict cand_codes,
    const RaBitQMeta        *restrict cand_meta,
    const RaBitQParams      *restrict params,
    double                            epsilon)
{
    long dim_pad = params->dim_pad;
    int bits = params->bits;
    float dot_accum = 0.0f;

    static const float sign_tab[2] = {-1.0f, 1.0f};
    static const float level_tab[4] = {-1.0f, 1.0f, -3.0f, 3.0f};

#if GRIC_HAVE_AVX2_TARGET
    if (gric_get_simd_level() >= GRIC_SIMD_AVX2)
    {
        pthread_once(&rabit_lut_once, rabit_init_luts);
        dot_accum = (bits == 1) ? rabitq_dot_1bit_avx2(rotated_query, cand_codes, dim_pad)
                                : rabitq_dot_2bit_avx2(rotated_query, cand_codes, dim_pad);
    }
    else
#endif
    if (bits == 1)
    {
        long num_bytes = dim_pad >> 3;
        long q_idx = 0;
        for (long b = 0; b < num_bytes; b++, q_idx += 8)
        {
            uint8_t byte = cand_codes[b];
            dot_accum += rotated_query[q_idx + 0] * sign_tab[(byte >> 0) & 1];
            dot_accum += rotated_query[q_idx + 1] * sign_tab[(byte >> 1) & 1];
            dot_accum += rotated_query[q_idx + 2] * sign_tab[(byte >> 2) & 1];
            dot_accum += rotated_query[q_idx + 3] * sign_tab[(byte >> 3) & 1];
            dot_accum += rotated_query[q_idx + 4] * sign_tab[(byte >> 4) & 1];
            dot_accum += rotated_query[q_idx + 5] * sign_tab[(byte >> 5) & 1];
            dot_accum += rotated_query[q_idx + 6] * sign_tab[(byte >> 6) & 1];
            dot_accum += rotated_query[q_idx + 7] * sign_tab[(byte >> 7) & 1];
        }
        for (long i = q_idx; i < dim_pad; i++)
        {
            dot_accum += rotated_query[i] * sign_tab[(cand_codes[i >> 3] >> (i & 7)) & 1];
        }
    }
    else
    {
        long num_bytes = dim_pad >> 2;
        long q_idx = 0;
        for (long b = 0; b < num_bytes; b++, q_idx += 4)
        {
            uint8_t byte = cand_codes[b];
            dot_accum += rotated_query[q_idx + 0] * level_tab[byte & 3];
            dot_accum += rotated_query[q_idx + 1] * level_tab[(byte >> 2) & 3];
            dot_accum += rotated_query[q_idx + 2] * level_tab[(byte >> 4) & 3];
            dot_accum += rotated_query[q_idx + 3] * level_tab[(byte >> 6) & 3];
        }
        for (long i = q_idx; i < dim_pad; i++)
        {
            dot_accum += rotated_query[i] * level_tab[(cand_codes[i >> 2] >> ((i & 3) << 1)) & 3];
        }
    }

    double ip_est = (double)dot_accum * (double)cand_meta->recon_scale;
    double max_ip = ip_est + (double)q_norm * (double)cand_meta->err_norm;
    double dist_sq = (double)q_norm * (double)q_norm +
                     (double)cand_meta->norm * (double)cand_meta->norm - (2.0 * max_ip);
    if (dist_sq <= 0.0)
    {
        return 0.0;
    }

    double lb = sqrt(dist_sq);
    return (epsilon > 0.0) ? (lb / (1.0 + epsilon)) : lb;
}

#if GRIC_HAVE_AVX512_TARGET
/**
 * rabitq_accum_32x_avx512() - Accumulate 32-candidate RaBitQ LUT lookups using AVX-512.
 * @lut:         Precomputed query LUT [num_nibbles * 16].
 * @block_codes: Transposed candidate codes [num_nibbles * 16].
 * @num_nibbles: Total number of 4-bit nibbles.
 * @accum:       Output array of 32 accumulated dot products.
 */
GRIC_TARGET_AVX512
static void rabitq_accum_32x_avx512(
    const int8_t  *restrict lut,
    const uint8_t *restrict block_codes,
    int                     num_nibbles,
    int32_t       *restrict accum)
{
    __m512i v_acc_lo = _mm512_setzero_si512();
    __m512i v_acc_hi = _mm512_setzero_si512();
    __m512i v_acc32_0 = _mm512_setzero_si512();
    __m512i v_acc32_1 = _mm512_setzero_si512();
    const __m256i low_mask = _mm256_set1_epi8(0x0F);

    int nb = 0;
    for (; nb <= num_nibbles - 2; nb += 2)
    {
        __m256i lut256 = _mm256_loadu_si256((const __m256i *)(const void *)&lut[nb * 16]);
        __m512i v_lut = _mm512_broadcast_i64x4(lut256);

        __m256i raw256 = _mm256_loadu_si256(
            (const __m256i *)(const void *)&block_codes[nb * 16]
        );

        __m256i cand_lo256 = _mm256_and_si256(raw256, low_mask);
        __m256i cand_hi256 = _mm256_and_si256(_mm256_srli_epi16(raw256, 4), low_mask);
        __m512i v_cand = _mm512_inserti64x4(_mm512_castsi256_si512(cand_lo256), cand_hi256, 1);

        __m512i res = _mm512_shuffle_epi8(v_lut, v_cand);

        __m512i w_lo = _mm512_cvtepi8_epi16(_mm512_castsi512_si256(res));
        __m512i w_hi = _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(res, 1));

        v_acc_lo = _mm512_add_epi16(v_acc_lo, w_lo);
        v_acc_hi = _mm512_add_epi16(v_acc_hi, w_hi);

        if ((nb & 126) == 126 && nb + 2 < num_nibbles)
        {
            v_acc32_0 = _mm512_add_epi32(
                v_acc32_0, _mm512_cvtepi16_epi32(_mm512_castsi512_si256(v_acc_lo)));
            v_acc32_0 = _mm512_add_epi32(
                v_acc32_0, _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(v_acc_lo, 1)));
            v_acc32_1 = _mm512_add_epi32(
                v_acc32_1, _mm512_cvtepi16_epi32(_mm512_castsi512_si256(v_acc_hi)));
            v_acc32_1 = _mm512_add_epi32(
                v_acc32_1, _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(v_acc_hi, 1)));
            v_acc_lo = _mm512_setzero_si512();
            v_acc_hi = _mm512_setzero_si512();
        }
    } // for (; nb <= num_nibbles - 2; nb += 2)

    v_acc32_0 = _mm512_add_epi32(
        v_acc32_0, _mm512_cvtepi16_epi32(_mm512_castsi512_si256(v_acc_lo)));
    v_acc32_0 = _mm512_add_epi32(
        v_acc32_0, _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(v_acc_lo, 1)));
    v_acc32_1 = _mm512_add_epi32(
        v_acc32_1, _mm512_cvtepi16_epi32(_mm512_castsi512_si256(v_acc_hi)));
    v_acc32_1 = _mm512_add_epi32(
        v_acc32_1, _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(v_acc_hi, 1)));

    _mm512_storeu_si512((void *)&accum[0], v_acc32_0);
    _mm512_storeu_si512((void *)&accum[16], v_acc32_1);

    for (; nb < num_nibbles; nb++)
    {
        const int8_t *cur_lut = &lut[nb * 16];
        const uint8_t *cur_codes = &block_codes[nb * 16];
        for (int c = 0; c < 16; c++)
        {
            uint8_t byte_val = cur_codes[c];
            uint8_t pat_lo = byte_val & 0x0F;
            uint8_t pat_hi = (byte_val >> 4) & 0x0F;
            accum[c] += (int32_t)cur_lut[pat_lo];
            accum[c + 16] += (int32_t)cur_lut[pat_hi];
        }
    }
}
#endif // GRIC_HAVE_AVX512_TARGET

#if GRIC_HAVE_AVX2_TARGET
GRIC_TARGET_AVX2
static void rabitq_accum_32x_avx2(
    const int8_t  *restrict lut,
    const uint8_t *restrict block_codes,
    int                     num_nibbles,
    int32_t       *restrict accum)
{
    __m256i v_acc_lo = _mm256_setzero_si256();
    __m256i v_acc_hi = _mm256_setzero_si256();
    __m256i v_acc32_0 = _mm256_setzero_si256();
    __m256i v_acc32_1 = _mm256_setzero_si256();
    __m256i v_acc32_2 = _mm256_setzero_si256();
    __m256i v_acc32_3 = _mm256_setzero_si256();
    const __m256i low_mask = _mm256_set1_epi8(0x0F);

    int nb = 0;
    for (; nb <= num_nibbles - 2; nb += 2)
    {
        __m256i lut256 = _mm256_loadu_si256((const __m256i *)(const void *)&lut[nb * 16]);
        __m256i raw256 = _mm256_loadu_si256((const __m256i *)(const void *)&block_codes[nb * 16]);
        __m256i cand_lo = _mm256_and_si256(raw256, low_mask);
        __m256i cand_hi = _mm256_and_si256(_mm256_srli_epi16(raw256, 4), low_mask);
        __m256i res_lo = _mm256_shuffle_epi8(lut256, cand_lo);
        __m256i res_hi = _mm256_shuffle_epi8(lut256, cand_hi);
        __m256i w_lo0 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(res_lo));
        __m256i w_lo1 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(res_lo, 1));
        v_acc_lo = _mm256_add_epi16(v_acc_lo, _mm256_add_epi16(w_lo0, w_lo1));
        __m256i w_hi0 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(res_hi));
        __m256i w_hi1 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(res_hi, 1));
        v_acc_hi = _mm256_add_epi16(v_acc_hi, _mm256_add_epi16(w_hi0, w_hi1));

        if ((nb & 126) == 126 && nb + 2 < num_nibbles)
        {
            v_acc32_0 = _mm256_add_epi32(
                v_acc32_0, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(v_acc_lo)));
            v_acc32_1 = _mm256_add_epi32(
                v_acc32_1, _mm256_cvtepi16_epi32(_mm256_extracti128_si256(v_acc_lo, 1)));
            v_acc32_2 = _mm256_add_epi32(
                v_acc32_2, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(v_acc_hi)));
            v_acc32_3 = _mm256_add_epi32(
                v_acc32_3, _mm256_cvtepi16_epi32(_mm256_extracti128_si256(v_acc_hi, 1)));
            v_acc_lo = _mm256_setzero_si256();
            v_acc_hi = _mm256_setzero_si256();
        }
    }
    v_acc32_0 = _mm256_add_epi32(
        v_acc32_0, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(v_acc_lo)));
    v_acc32_1 = _mm256_add_epi32(
        v_acc32_1, _mm256_cvtepi16_epi32(_mm256_extracti128_si256(v_acc_lo, 1)));
    v_acc32_2 = _mm256_add_epi32(
        v_acc32_2, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(v_acc_hi)));
    v_acc32_3 = _mm256_add_epi32(
        v_acc32_3, _mm256_cvtepi16_epi32(_mm256_extracti128_si256(v_acc_hi, 1)));
    _mm256_storeu_si256((__m256i *)&accum[0], v_acc32_0);
    _mm256_storeu_si256((__m256i *)&accum[8], v_acc32_1);
    _mm256_storeu_si256((__m256i *)&accum[16], v_acc32_2);
    _mm256_storeu_si256((__m256i *)&accum[24], v_acc32_3);

    for (; nb < num_nibbles; nb++)
    {
        const int8_t *cur_lut = &lut[nb * 16];
        const uint8_t *cur_codes = &block_codes[nb * 16];
        for (int c = 0; c < 16; c++)
        {
            uint8_t byte_val = cur_codes[c];
            accum[c] += (int32_t)cur_lut[byte_val & 0x0F];
            accum[c + 16] += (int32_t)cur_lut[(byte_val >> 4) & 0x0F];
        }
    }
}

GRIC_TARGET_AVX2
static uint32_t rabitq_score_32x_avx2(
    const int32_t    *restrict accum,
    const RaBitQMeta *restrict block_meta,
    float                      q_norm,
    double                     q_norm_sq,
    float                      inv_scale,
    double                     lut_round_err,
    double                     eff_tau_sq)
{
    uint32_t pass_mask = 0;
    __m256d v_qnorm = _mm256_set1_pd((double)q_norm);
    __m256d v_qnorm_sq = _mm256_set1_pd(q_norm_sq);
    __m256d v_inv_scale = _mm256_set1_pd((double)inv_scale);
    __m256d v_lut_round_err = _mm256_set1_pd(lut_round_err);
    __m256d v_eff_tau_sq = _mm256_set1_pd(eff_tau_sq);
    __m256d v_two = _mm256_set1_pd(2.0);
    __m256d v_zero = _mm256_setzero_pd();

    for (int i = 0; i < RABITQ_FASTSCAN_BLOCK_SIZE; i += 4)
    {
        __m256d v_acc = _mm256_set_pd((double)accum[i + 3], (double)accum[i + 2],
                                      (double)accum[i + 1], (double)accum[i]);
        __m256d v_norm = _mm256_set_pd((double)block_meta[i + 3].norm,
                                       (double)block_meta[i + 2].norm,
                                       (double)block_meta[i + 1].norm,
                                       (double)block_meta[i].norm);
        __m256d v_scale = _mm256_set_pd((double)block_meta[i + 3].recon_scale,
                                        (double)block_meta[i + 2].recon_scale,
                                        (double)block_meta[i + 1].recon_scale,
                                        (double)block_meta[i].recon_scale);
        __m256d v_err = _mm256_set_pd((double)block_meta[i + 3].err_norm,
                                      (double)block_meta[i + 2].err_norm,
                                      (double)block_meta[i + 1].err_norm,
                                      (double)block_meta[i].err_norm);
        __m256d ip_est = _mm256_mul_pd(_mm256_mul_pd(v_acc, v_inv_scale), v_scale);
        __m256d max_err = _mm256_add_pd(_mm256_mul_pd(v_qnorm, v_err),
                                        _mm256_mul_pd(v_lut_round_err, v_scale));
        __m256d max_ip = _mm256_add_pd(ip_est, max_err);
        __m256d d_lb_sq = _mm256_sub_pd(_mm256_add_pd(v_qnorm_sq, _mm256_mul_pd(v_norm, v_norm)),
                                        _mm256_mul_pd(v_two, max_ip));
        __m256d pass = _mm256_or_pd(_mm256_cmp_pd(d_lb_sq, v_zero, _CMP_LT_OQ),
                                    _mm256_cmp_pd(d_lb_sq, v_eff_tau_sq, _CMP_LE_OQ));
        pass_mask |= ((uint32_t)_mm256_movemask_pd(pass) << i);
    }
    return pass_mask;
}
#endif // GRIC_HAVE_AVX2_TARGET

/**
 * rabitq_fastscan_32x() - FastScan evaluation of 32 candidates against query LUT.
 * @q_lut:       Pointer to initialized RaBitQLookupTable.
 * @block_codes: Pointer to 32 transposed candidate codes: [num_nibbles * 16 bytes].
 * @block_meta:  Pointer to array of 32 RaBitQMeta structs.
 * @tau_cutoff:  Current upper bounding distance threshold (dist <= tau).
 * @epsilon:     Slack parameter.
 *
 * Return: 32-bit bitmask where bit i is 1 if candidate i may satisfy dist <= tau.
 */
uint32_t rabitq_fastscan_32x(
    const RaBitQLookupTable *restrict q_lut,
    const uint8_t           *restrict block_codes,
    const RaBitQMeta        *restrict block_meta,
    double                            tau_cutoff,
    double                            epsilon)
{
    int num_nibbles = q_lut->num_nibbles;
    const int8_t *lut = q_lut->lut_i8;
    float inv_scale = q_lut->inv_scale;
    float q_norm = q_lut->q_norm;
    double q_norm_sq = (double)q_norm * (double)q_norm;
    double eff_tau = (epsilon > 0.0) ? (tau_cutoff * (1.0 + epsilon)) : tau_cutoff;
    double eff_tau_sq = eff_tau * eff_tau;
    GricSimdLevel level = gric_get_simd_level();

    int32_t accum[RABITQ_FASTSCAN_BLOCK_SIZE];
    memset(accum, 0, sizeof(accum));

#if GRIC_HAVE_AVX512_TARGET
    if (level >= GRIC_SIMD_AVX512)
    {
        rabitq_accum_32x_avx512(lut, block_codes, num_nibbles, accum);
    }
    else
#endif
#if GRIC_HAVE_AVX2_TARGET
    if (level >= GRIC_SIMD_AVX2)
    {
        rabitq_accum_32x_avx2(lut, block_codes, num_nibbles, accum);
    }
    else
#endif
    {
        for (int nb = 0; nb < num_nibbles; nb++)
        {
            const int8_t *cur_lut = &lut[nb * 16];
            const uint8_t *cur_codes = &block_codes[nb * 16];
            for (int c = 0; c < 16; c++)
            {
                uint8_t byte_val = cur_codes[c];
                accum[c] += (int32_t)cur_lut[byte_val & 0x0F];
                accum[c + 16] += (int32_t)cur_lut[(byte_val >> 4) & 0x0F];
            }
        }
    }

    double lut_round_err = (double)num_nibbles * 0.5 * (double)inv_scale;
#if GRIC_HAVE_AVX2_TARGET
    if (level >= GRIC_SIMD_AVX2)
    {
        return rabitq_score_32x_avx2(
            accum, block_meta, q_norm, q_norm_sq, inv_scale, lut_round_err, eff_tau_sq);
    }
#endif
    (void)level;
    uint32_t pass_mask = 0;
    for (int i = 0; i < RABITQ_FASTSCAN_BLOCK_SIZE; i++)
    {
        double ip_est = (double)accum[i] * (double)inv_scale * (double)block_meta[i].recon_scale;
        double max_err = (double)q_norm * (double)block_meta[i].err_norm +
                         lut_round_err * (double)block_meta[i].recon_scale;
        double c_norm_sq = (double)block_meta[i].norm * (double)block_meta[i].norm;
        double d_lb_sq = q_norm_sq + c_norm_sq - 2.0 * (ip_est + max_err);
        if (d_lb_sq < 0.0 || d_lb_sq <= eff_tau_sq)
        {
            pass_mask |= (1U << i);
        }
    }
    return pass_mask;
}

/**
 * rabitq_save_sidecar() - Save quantized dataset buffer, metadata, and params to .rabitq file.
 * @filepath:    Destination file path.
 * @params:      RaBitQParams.
 * @meta_array:  Metadata array [num_frames].
 * @codes_array: Packed codes buffer [num_frames * code_bytes_per_vec].
 * @num_frames:  Frame count.
 *
 * Return: 0 on success, -1 on failure.
 */
int rabitq_save_sidecar(
    const char         *filepath,
    const RaBitQParams *params,
    const RaBitQMeta   *meta_array,
    const uint8_t      *codes_array,
    long                num_frames)
{
    if (filepath == NULL || params == NULL || meta_array == NULL || codes_array == NULL ||
        num_frames <= 0 || params->dim <= 0 || params->dim_pad < params->dim ||
        params->sign_flips == NULL || (size_t)num_frames > SIZE_MAX / sizeof(RaBitQMeta) ||
        (params->code_bytes_per_vec > 0 &&
         (size_t)num_frames > SIZE_MAX / params->code_bytes_per_vec))
    {
        return -1;
    }

    FILE *f = fopen(filepath, "wb");
    if (f == NULL)
    {
        return -1;
    }

    int64_t dim64 = (int64_t)params->dim;
    int64_t dim_pad64 = (int64_t)params->dim_pad;
    int32_t bits32 = (int32_t)params->bits;
    int64_t frames64 = (int64_t)num_frames;
    uint64_t seed64 = params->seed;
    size_t total_code_bytes = (size_t)num_frames * params->code_bytes_per_vec;

    bool ok = (fwrite(RABITQ_FILE_MAGIC, 1, 8, f) == 8) &&
              (fwrite(&dim64, sizeof(int64_t), 1, f) == 1) &&
              (fwrite(&dim_pad64, sizeof(int64_t), 1, f) == 1) &&
              (fwrite(&bits32, sizeof(int32_t), 1, f) == 1) &&
              (fwrite(&frames64, sizeof(int64_t), 1, f) == 1) &&
              (fwrite(&seed64, sizeof(uint64_t), 1, f) == 1) &&
              (fwrite(params->sign_flips, sizeof(float), (size_t)params->dim_pad, f) ==
               (size_t)params->dim_pad) &&
              (fwrite(meta_array, sizeof(RaBitQMeta), (size_t)num_frames, f) ==
               (size_t)num_frames) &&
              (fwrite(codes_array, 1, total_code_bytes, f) == total_code_bytes);

    if (fclose(f) != 0 || !ok)
    {
        return -1;
    }
    return 0;
}

/**
 * rabitq_load_sidecar() - Load quantized dataset buffer, metadata, and params from .rabitq file.
 * @filepath:       Source file path.
 * @params:         Destination RaBitQParams.
 * @out_meta:       Pointer to receive allocated RaBitQMeta array.
 * @out_codes:      Pointer to receive allocated codes buffer.
 * @out_num_frames: Pointer to receive frame count.
 *
 * Return: 0 on success, -1 on failure.
 */
int rabitq_load_sidecar(
    const char    *filepath,
    RaBitQParams  *params,
    RaBitQMeta   **out_meta,
    uint8_t      **out_codes,
    long          *out_num_frames)
{
    if (filepath == NULL || params == NULL || out_meta == NULL ||
        out_codes == NULL || out_num_frames == NULL)
    {
        return -1;
    }

    FILE *f = fopen(filepath, "rb");
    if (f == NULL)
    {
        return -1;
    }

    float *sign_flips = NULL;
    RaBitQMeta *meta = NULL;
    uint8_t *codes = NULL;
    char magic[8];
    int64_t dim64 = 0, dim_pad64 = 0, frames64 = 0;
    int32_t bits32 = 0;
    uint64_t seed64 = 0;

    if (fread(magic, 1, 8, f) != 8 || memcmp(magic, RABITQ_FILE_MAGIC, 8) != 0 ||
        fread(&dim64, sizeof(int64_t), 1, f) != 1 ||
        fread(&dim_pad64, sizeof(int64_t), 1, f) != 1 ||
        fread(&bits32, sizeof(int32_t), 1, f) != 1 ||
        fread(&frames64, sizeof(int64_t), 1, f) != 1 ||
        fread(&seed64, sizeof(uint64_t), 1, f) != 1)
    {
        goto fail;
    }

    if (dim64 <= 0 || dim_pad64 < dim64 || dim_pad64 > (1LL << 30) ||
        (bits32 != 1 && bits32 != 2) || frames64 <= 0)
    {
        goto fail;
    }

    size_t code_bytes = (size_t)(((uint64_t)dim_pad64 * (uint64_t)bits32 + 7ULL) / 8ULL);
    if ((uint64_t)dim_pad64 > SIZE_MAX / sizeof(float) ||
        (uint64_t)frames64 > SIZE_MAX / sizeof(RaBitQMeta) ||
        (code_bytes > 0 && (uint64_t)frames64 > SIZE_MAX / code_bytes))
    {
        goto fail;
    }

    sign_flips = (float *)malloc((size_t)dim_pad64 * sizeof(float));
    meta = (RaBitQMeta *)malloc((size_t)frames64 * sizeof(RaBitQMeta));
    size_t total_code_bytes = (size_t)frames64 * code_bytes;
    codes = (uint8_t *)malloc(total_code_bytes > 0 ? total_code_bytes : 1);
    if (sign_flips == NULL || meta == NULL || codes == NULL)
    {
        goto fail;
    }

    if (fread(sign_flips, sizeof(float), (size_t)dim_pad64, f) != (size_t)dim_pad64 ||
        fread(meta, sizeof(RaBitQMeta), (size_t)frames64, f) != (size_t)frames64 ||
        fread(codes, 1, total_code_bytes, f) != total_code_bytes)
    {
        goto fail;
    }

    fclose(f);
    params->dim = (long)dim64;
    params->dim_pad = (long)dim_pad64;
    params->bits = (int)bits32;
    params->seed = seed64;
    params->code_bytes_per_vec = code_bytes;
    params->sign_flips = sign_flips;
    *out_meta = meta;
    *out_codes = codes;
    *out_num_frames = (long)frames64;
    return 0;

fail:
    free(codes);
    free(meta);
    free(sign_flips);
    fclose(f);
    return -1;
}
