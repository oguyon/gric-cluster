/**
 * @file gric_simd.c
 * @brief Implementation of runtime SIMD feature detection and dispatch control.
 */

#include "gric_simd.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_simd_override = -1;

/**
 * detect_hardware_simd() - Probe CPU architecture flags via compiler builtins.
 *
 * Return: Maximum hardware-supported GricSimdLevel.
 */
static GricSimdLevel detect_hardware_simd(void)
{
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#if defined(__GNUC__) || defined(__clang__)
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f") &&
        __builtin_cpu_supports("avx512bw") &&
        __builtin_cpu_supports("avx512dq") &&
        __builtin_cpu_supports("avx512vl"))
    {
        return GRIC_SIMD_AVX512;
    }

    if (__builtin_cpu_supports("avx2") &&
        __builtin_cpu_supports("fma"))
    {
        return GRIC_SIMD_AVX2;
    }
#endif
#endif
    return GRIC_SIMD_SCALAR;
}

/**
 * gric_get_simd_level() - Query effective SIMD capability level.
 *
 * Checks programmatic override, GRIC_SIMD_MODE environment variable,
 * and falls back to CPU feature probe.
 *
 * Return: Effective GricSimdLevel to use for compute kernels.
 */
int g_gric_effective_simd_level = -1;
static int g_cached_simd_level = -1;

GricSimdLevel gric_get_simd_level(void)
{
    if (g_simd_override >= 0)
    {
        g_gric_effective_simd_level = g_simd_override;
        return (GricSimdLevel)g_simd_override;
    }
    if (g_cached_simd_level >= 0)
    {
        g_gric_effective_simd_level = g_cached_simd_level;
        return (GricSimdLevel)g_cached_simd_level;
    }

    const char *env = getenv("GRIC_SIMD_MODE");
    if (env != NULL)
    {
        if (strcasecmp(env, "scalar") == 0 || strcmp(env, "0") == 0)
        {
            g_cached_simd_level = GRIC_SIMD_SCALAR;
            g_gric_effective_simd_level = GRIC_SIMD_SCALAR;
            return GRIC_SIMD_SCALAR;
        }
        if (strcasecmp(env, "avx2") == 0 || strcmp(env, "1") == 0)
        {
            g_cached_simd_level = GRIC_SIMD_AVX2;
            g_gric_effective_simd_level = GRIC_SIMD_AVX2;
            return GRIC_SIMD_AVX2;
        }
        if (strcasecmp(env, "avx512") == 0 || strcmp(env, "2") == 0)
        {
            g_cached_simd_level = GRIC_SIMD_AVX512;
            g_gric_effective_simd_level = GRIC_SIMD_AVX512;
            return GRIC_SIMD_AVX512;
        }
    }

    g_cached_simd_level = (int)detect_hardware_simd();
    g_gric_effective_simd_level = g_cached_simd_level;
    return (GricSimdLevel)g_cached_simd_level;
}

/**
 * gric_set_simd_level() - Programmatically override SIMD capability level.
 * @level: Desired SIMD level (-1 to restore automatic detection).
 */
static int g_cached_has_avx512_vnni = -1;
static int g_cached_has_avx_vnni = -1;

void gric_set_simd_level(
    int level)
{
    g_simd_override = level;
    g_cached_simd_level = level;
    g_cached_has_avx512_vnni = -1;
    g_cached_has_avx_vnni = -1;
    if (level == -1)
    {
        gric_get_simd_level();
    }
    else
    {
        g_gric_effective_simd_level = level;
    }
}

#if defined(__GNUC__) || defined(__clang__)
/**
 * gric_simd_init_ctor() - Initialize effective SIMD level at module load.
 */
__attribute__((constructor))
static void gric_simd_init_ctor(void)
{
    gric_get_simd_level();
}
#endif

/**
 * gric_simd_level_to_string() - Get human-readable description of SIMD level.
 * @level: SIMD level enum value.
 *
 * Return: Static string describing SIMD level.
 */
const char *gric_simd_level_to_string(
    GricSimdLevel level)
{
    switch (level)
    {
        case GRIC_SIMD_AVX512:
            return "AVX-512 (512-bit ZMM, F/BW/DQ/VL)";
        case GRIC_SIMD_AVX2:
            return "AVX2 (256-bit YMM, FMA)";
        case GRIC_SIMD_SCALAR:
        default:
            return "Scalar / Generic Baseline";
    }
}

/**
 * gric_has_avx512_vnni() - Check if host CPU supports AVX-512 VNNI.
 *
 * Return: true if AVX-512 VNNI is supported, false otherwise.
 */
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#if defined(__GNUC__) || defined(__clang__)
#include <cpuid.h>
#endif
#endif

bool gric_has_avx512_vnni(void)
{
    if (gric_get_simd_level() < GRIC_SIMD_AVX512)
    {
        return false;
    }

    if (g_cached_has_avx512_vnni >= 0)
    {
        return (bool)g_cached_has_avx512_vnni;
    }

    bool result = false;
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#if defined(__GNUC__) || defined(__clang__)
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    __cpuid(0, eax, ebx, ecx, edx);
    if (eax >= 7)
    {
        __cpuid_count(7, 0, eax, ebx, ecx, edx);
        bool has_vnni = (ecx & (1u << 11)) != 0;
        bool has_f    = (ebx & (1u << 16)) != 0;
        bool has_bw   = (ebx & (1u << 30)) != 0;
        result = has_vnni && has_f && has_bw;
    }
#endif
#endif
    g_cached_has_avx512_vnni = (int)result;
    return result;
}

/**
 * gric_has_avx_vnni() - Check if host CPU supports AVX-VNNI.
 *
 * Return: true if AVX-VNNI is supported, false otherwise.
 */
bool gric_has_avx_vnni(void)
{
    if (gric_get_simd_level() < GRIC_SIMD_AVX2)
    {
        return false;
    }

    if (g_cached_has_avx_vnni >= 0)
    {
        return (bool)g_cached_has_avx_vnni;
    }

    const char *disable_vnni = getenv("GRIC_DISABLE_AVX_VNNI");
    if (disable_vnni != NULL && (disable_vnni[0] == '1' || disable_vnni[0] == 'y' ||
                                 disable_vnni[0] == 'Y'))
    {
        g_cached_has_avx_vnni = 0;
        return false;
    }

    bool result = false;
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#if defined(__GNUC__) || defined(__clang__)
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    __cpuid(0, eax, ebx, ecx, edx);
    if (eax >= 7)
    {
        __cpuid_count(7, 1, eax, ebx, ecx, edx);
        result = (eax & (1u << 4)) != 0;
    }
#endif
#endif
    g_cached_has_avx_vnni = (int)result;
    return result;
}
