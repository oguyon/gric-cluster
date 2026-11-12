/**
 * @file knn_heap.c
 * @brief SIMD Bitonic Top-k Candidate Tracker & Bounded Max-Heap Implementation.
 *
 * Implements bounded top-k neighbor tracking using dual execution paths: AVX2 vectorized
 * sorted arrays for low k (k <= 64) with SIMD duplicate detection and bitmask insertion,
 * and a standard binary max-heap with logarithmic sift-up, sift-down, and heapsort extraction
 * for arbitrary k.
 */

#include "knn_heap.h"
#include "gric_compat.h"
#include "gric_simd.h"
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#endif

#if GRIC_HAVE_AVX512_TARGET
/**
 * simd_bitonic_cas_avx512() - Conditional compare-and-swap of 16 distance and ID lanes
 * @dist_a: Pointer to first distance vector.
 * @dist_b: Pointer to second distance vector.
 * @id_a:   Pointer to first ID vector.
 * @id_b:   Pointer to second ID vector.
 *
 * Compares two 16-element floating-point distance registers (dist_a and dist_b).
 * Computes element-wise minimum into dist_a and element-wise maximum into dist_b.
 * Permutes corresponding integer neighbor IDs (id_a and id_b) using the exact same
 * comparison bitmask, maintaining invariant mapping between candidates and distances.
 */
GRIC_TARGET_AVX512
static inline __attribute__((unused)) void simd_bitonic_cas_avx512(
    __m512  *restrict dist_a,
    __m512  *restrict dist_b,
    __m512i *restrict id_a,
    __m512i *restrict id_b)
{
    __m512 da = *dist_a;
    __m512 db = *dist_b;

    __mmask16 cmp = _mm512_cmp_ps_mask(da, db, _CMP_GT_OQ);
    __m512 min_d = _mm512_mask_blend_ps(cmp, da, db);
    __m512 max_d = _mm512_mask_blend_ps(cmp, db, da);

    __m512i ia = *id_a;
    __m512i ib = *id_b;
    __m512i min_i = _mm512_mask_blend_epi32(cmp, ia, ib);
    __m512i max_i = _mm512_mask_blend_epi32(cmp, ib, ia);

    *dist_a = min_d;
    *dist_b = max_d;
    *id_a = min_i;
    *id_b = max_i;
}

/**
 * knn_heap_contains_avx512() - Check if a frame_id is in heap using AVX-512.
 * @heap:     Pointer to the KnnMaxHeap structure.
 * @frame_id: Frame index to look for.
 *
 * Return: 1 if present, 0 otherwise.
 */
GRIC_TARGET_AVX512
static inline int knn_heap_contains_avx512(
    const KnnMaxHeap *heap,
    int               frame_id)
{
    __m512i v_id = _mm512_set1_epi32(frame_id);
    const __m512i *ids = (const __m512i *)heap->simd_id;
    int num_regs = heap->capacity / 16;

    for (int r = 0; r < num_regs; r++)
    {
        __mmask16 match = _mm512_cmpeq_epi32_mask(_mm512_loadu_si512(&ids[r]), v_id);
        if (match != 0)
        {
            return 1;
        }
    }

    return 0;
}

/**
 * knn_heap_push_simd_avx512() - Insert neighbor candidate using AVX-512.
 * @heap:     Pointer to the KnnMaxHeap structure.
 * @frame_id: Candidate frame index.
 * @fdist:    Computed candidate distance as float.
 *
 * Return: 1 on successful insertion, 0 if rejected or duplicate.
 */
GRIC_TARGET_AVX512
static inline int knn_heap_push_simd_avx512(
    KnnMaxHeap *heap,
    int         frame_id,
    float       fdist)
{
    __m512i v_id = _mm512_set1_epi32(frame_id);
    const __m512i *ids = (const __m512i *)heap->simd_id;
    int num_regs = heap->capacity / 16;

    for (int r = 0; r < num_regs; r++)
    {
        __mmask16 match = _mm512_cmpeq_epi32_mask(_mm512_loadu_si512(&ids[r]), v_id);
        if (match != 0)
        {
            return 0;
        }
    }

    __m512 vd = _mm512_set1_ps(fdist);
    const float *dists = heap->simd_dist;
    int pos = (heap->count < heap->k) ? heap->count : heap->capacity;

    for (int r = 0; r < num_regs; r++)
    {
        __mmask16 cmp = _mm512_cmp_ps_mask(vd, _mm512_loadu_ps(&dists[r * 16]), _CMP_LT_OQ);
        if (cmp != 0)
        {
            pos = r * 16 + gric_ctz32((uint32_t)cmp);
            break;
        }
    }

    if (heap->count < heap->k && pos > heap->count)
    {
        pos = heap->count;
    }

    if (pos >= heap->k)
    {
        return 0;
    }

    int cap = heap->capacity;
    memmove(&heap->simd_dist[pos + 1], &heap->simd_dist[pos],
            (size_t)(cap - 1 - pos) * sizeof(float));
    memmove(&heap->simd_id[pos + 1], &heap->simd_id[pos],
            (size_t)(cap - 1 - pos) * sizeof(int32_t));

    heap->simd_dist[pos] = fdist;
    heap->simd_id[pos] = frame_id;

    if (heap->count < heap->k)
    {
        heap->count++;
    }
    heap->tau = heap->simd_dist[heap->k - 1];
    return 1;
}
#endif // GRIC_HAVE_AVX512_TARGET

#if GRIC_HAVE_AVX2_TARGET
/**
 * simd_bitonic_cas() - Conditional compare-and-swap of 8 distance and ID lanes
 * @dist_a: Pointer to first distance vector.
 * @dist_b: Pointer to second distance vector.
 * @id_a:   Pointer to first ID vector.
 * @id_b:   Pointer to second ID vector.
 */
GRIC_TARGET_AVX2
static inline __attribute__((unused)) void simd_bitonic_cas(
    __m256  *restrict dist_a,
    __m256  *restrict dist_b,
    __m256i *restrict id_a,
    __m256i *restrict id_b)
{
    __m256 da = *dist_a;
    __m256 db = *dist_b;

    __m256 cmp = _mm256_cmp_ps(da, db, _CMP_GT_OQ);
    __m256 min_d = _mm256_blendv_ps(da, db, cmp);
    __m256 max_d = _mm256_blendv_ps(db, da, cmp);

    __m256 ia = _mm256_castsi256_ps(*id_a);
    __m256 ib = _mm256_castsi256_ps(*id_b);
    __m256 min_i = _mm256_blendv_ps(ia, ib, cmp);
    __m256 max_i = _mm256_blendv_ps(ib, ia, cmp);

    *dist_a = min_d;
    *dist_b = max_d;
    *id_a = _mm256_castps_si256(min_i);
    *id_b = _mm256_castps_si256(max_i);
}

/**
 * knn_heap_contains_avx2() - Check if a frame_id is in heap using AVX2.
 * @heap:     Pointer to the KnnMaxHeap structure.
 * @frame_id: Frame index to look for.
 *
 * Return: 1 if present, 0 otherwise.
 */
GRIC_TARGET_AVX2
static inline int knn_heap_contains_avx2(
    const KnnMaxHeap *heap,
    int               frame_id)
{
    __m256i v_id = _mm256_set1_epi32(frame_id);
    const __m256i *ids = (const __m256i *)heap->simd_id;
    int num_regs = heap->capacity / 8;

    for (int r = 0; r < num_regs; r++)
    {
        __m256i eq = _mm256_cmpeq_epi32(_mm256_loadu_si256(&ids[r]), v_id);
        if (!_mm256_testz_si256(eq, eq))
        {
            return 1;
        }
    }

    return 0;
}

/**
 * knn_heap_push_simd_avx2() - Insert neighbor candidate using AVX2.
 * @heap:     Pointer to the KnnMaxHeap structure.
 * @frame_id: Candidate frame index.
 * @fdist:    Computed candidate distance as float.
 *
 * Return: 1 on successful insertion, 0 if rejected or duplicate.
 */
GRIC_TARGET_AVX2
static inline int knn_heap_push_simd_avx2(
    KnnMaxHeap *heap,
    int         frame_id,
    float       fdist)
{
    __m256i v_id = _mm256_set1_epi32(frame_id);
    const __m256i *ids = (const __m256i *)heap->simd_id;
    int num_regs = heap->capacity / 8;

    for (int r = 0; r < num_regs; r++)
    {
        __m256i eq = _mm256_cmpeq_epi32(_mm256_loadu_si256(&ids[r]), v_id);
        if (!_mm256_testz_si256(eq, eq))
        {
            return 0;
        }
    }

    __m256 vd = _mm256_set1_ps(fdist);
    const float *dists = heap->simd_dist;
    int pos = (heap->count < heap->k) ? heap->count : heap->capacity;

    for (int r = 0; r < num_regs; r++)
    {
        __m256 cmp = _mm256_cmp_ps(vd, _mm256_loadu_ps(&dists[r * 8]), _CMP_LT_OQ);
        uint32_t m = (uint32_t)_mm256_movemask_ps(cmp);
        if (m != 0)
        {
            pos = r * 8 + gric_ctz32(m);
            break;
        }
    }

    if (heap->count < heap->k && pos > heap->count)
    {
        pos = heap->count;
    }

    if (pos >= heap->k)
    {
        return 0;
    }

    int cap = heap->capacity;
    memmove(&heap->simd_dist[pos + 1], &heap->simd_dist[pos],
            (size_t)(cap - 1 - pos) * sizeof(float));
    memmove(&heap->simd_id[pos + 1], &heap->simd_id[pos],
            (size_t)(cap - 1 - pos) * sizeof(int32_t));

    heap->simd_dist[pos] = fdist;
    heap->simd_id[pos] = frame_id;

    if (heap->count < heap->k)
    {
        heap->count++;
    }
    heap->tau = heap->simd_dist[heap->k - 1];
    return 1;
}
#endif // GRIC_HAVE_AVX2_TARGET

/**
 * knn_heap_init_ex() - Allocate and initialize a bounded heap with precision option
 * @heap:         Pointer to the KnnMaxHeap structure to initialize.
 * @k:            Capacity of the heap (number of nearest neighbors requested).
 * @force_double: 1 to force double-precision binary heap storage even when k <= 64.
 *
 * Return: 0 on success, or -1 on allocation failure or invalid parameters.
 */
int knn_heap_init_ex(
    KnnMaxHeap *heap,
    int         k,
    int         force_double)
{
    if (heap == NULL || k <= 0)
    {
        return -1;
    }

    heap->k = k;
    heap->count = 0;

    if (!force_double && k <= KNN_SIMD_HEAP_MAX)
    {
        int cap = 16;
        if (k > 32)
        {
            cap = 64;
        }
        else if (k > 16)
        {
            cap = 32;
        }
        heap->capacity = cap;
        heap->tau = HUGE_VALF;
        heap->data = NULL;

        for (int i = 0; i < cap; i++)
        {
            heap->simd_dist[i] = HUGE_VALF;
            heap->simd_id[i] = -1;
        }

        return 0;
    }

    heap->capacity = 0;
    heap->tau = HUGE_VALF;
    heap->data = (KnnNeighbor *)malloc((size_t)k * sizeof(KnnNeighbor));
    if (heap->data == NULL)
    {
        return -1;
    }

    return 0;
}

/**
 * knn_heap_init() - Allocate and initialize a bounded heap / SIMD candidate tracker
 * @heap: Pointer to the KnnMaxHeap structure to initialize.
 * @k:    Capacity of the heap (number of nearest neighbors requested).
 *
 * Return: 0 on success, or -1 on allocation failure or invalid parameters.
 */
int knn_heap_init(
    KnnMaxHeap *heap,
    int         k)
{
    return knn_heap_init_ex(heap, k, 0);
}

/**
 * knn_heap_free() - Free heap resources
 * @heap: Pointer to the KnnMaxHeap structure.
 *
 * Releases dynamically allocated binary heap buffer if present, and zeroes out
 * heap capacity, element count, and limit k.
 */
void knn_heap_free(
    KnnMaxHeap *heap)
{
    if (heap != NULL)
    {
        if (heap->data != NULL)
        {
            free(heap->data);
            heap->data = NULL;
        }
        heap->count = 0;
        heap->k = 0;
        heap->capacity = 0;
    }
}

/**
 * knn_heap_reset() - Reset count to 0 for reuse in next query
 * @heap: Pointer to the KnnMaxHeap structure.
 *
 * Resets candidate count to 0 and reinitializes SIMD registers with sentinel
 * values (-1 ID, HUGE_VALF distance) and threshold tau to infinity. Enables per-query
 * reuse without heap reallocation.
 */
void knn_heap_reset(
    KnnMaxHeap *heap)
{
    if (heap == NULL)
    {
        return;
    }

    heap->count = 0;
    heap->tau = HUGE_VALF;
    if (heap->capacity > 0)
    {
        for (int i = 0; i < heap->capacity; i++)
        {
            heap->simd_dist[i] = HUGE_VALF;
            heap->simd_id[i] = -1;
        }
    }
}

/**
 * knn_heap_contains() - Check if a frame_id is already in the heap
 * @heap:     Pointer to the KnnMaxHeap structure.
 * @frame_id: Frame index to look for.
 *
 * Return: 1 if present, 0 otherwise.
 */
int knn_heap_contains(
    const KnnMaxHeap *heap,
    int               frame_id)
{
    if (heap == NULL || heap->count == 0)
    {
        return 0;
    }

    if (heap->capacity > 0)
    {
        if (frame_id >= 0)
        {
#if GRIC_HAVE_AVX512_TARGET || GRIC_HAVE_AVX2_TARGET
            GricSimdLevel lvl = gric_simd_level_fast();
#if GRIC_HAVE_AVX512_TARGET
            if (lvl >= GRIC_SIMD_AVX512)
            {
                return knn_heap_contains_avx512(heap, frame_id);
            }
#endif
#if GRIC_HAVE_AVX2_TARGET
            if (lvl >= GRIC_SIMD_AVX2)
            {
                return knn_heap_contains_avx2(heap, frame_id);
            }
#endif
#endif
        }

        for (int i = 0; i < heap->count; i++)
        {
            if (heap->simd_id[i] == frame_id)
            {
                return 1;
            }
        }
        return 0;
    }

    for (int i = 0; i < heap->count; i++)
    {
        if (heap->data[i].frame_id == frame_id)
        {
            return 1;
        }
    }

    return 0;
}

/**
 * knn_heap_push() - Insert a neighbor candidate into the bounded heap / tracker
 * @heap:     Pointer to the KnnMaxHeap structure.
 * @frame_id: Candidate frame index.
 * @dist:     Computed distance between query and candidate.
 */
void knn_heap_push(
    KnnMaxHeap *heap,
    int         frame_id,
    double      dist)
{
    if (heap == NULL || heap->k <= 0 || isnan(dist))
    {
        return;
    }

    if (heap->capacity > 0)
    {
        float fdist = (float)dist;
        if (heap->count >= heap->k && fdist >= heap->tau)
        {
            return;
        }

        if (frame_id >= 0)
        {
#if GRIC_HAVE_AVX512_TARGET || GRIC_HAVE_AVX2_TARGET
            GricSimdLevel lvl = gric_simd_level_fast();
#if GRIC_HAVE_AVX512_TARGET
            if (lvl >= GRIC_SIMD_AVX512)
            {
                knn_heap_push_simd_avx512(heap, frame_id, fdist);
                return;
            }
#endif
#if GRIC_HAVE_AVX2_TARGET
            if (lvl >= GRIC_SIMD_AVX2)
            {
                knn_heap_push_simd_avx2(heap, frame_id, fdist);
                return;
            }
#endif
#endif
        }

        for (int i = 0; i < heap->count; i++)
        {
            if (heap->simd_id[i] == frame_id)
            {
                return;
            }
        }

        int pos = heap->count;
        for (int i = 0; i < heap->count; i++)
        {
            if (fdist < heap->simd_dist[i])
            {
                pos = i;
                break;
            }
        }
        if (heap->count < heap->k && pos > heap->count)
        {
            pos = heap->count;
        }
        if (pos >= heap->k)
        {
            return;
        }

        int cap = heap->capacity;
        memmove(&heap->simd_dist[pos + 1], &heap->simd_dist[pos],
                (size_t)(cap - 1 - pos) * sizeof(float));
        memmove(&heap->simd_id[pos + 1], &heap->simd_id[pos],
                (size_t)(cap - 1 - pos) * sizeof(int32_t));

        heap->simd_dist[pos] = fdist;
        heap->simd_id[pos] = frame_id;

        if (heap->count < heap->k)
        {
            heap->count++;
        }
        heap->tau = heap->simd_dist[heap->k - 1];
        return;
    }

    // Binary heap fallback for k > KNN_SIMD_HEAP_MAX or double precision
    for (int i = 0; i < heap->count; i++)
    {
        if (heap->data[i].frame_id == frame_id)
        {
            return;
        }
    }

    if (heap->count < heap->k)
    {
        int idx = heap->count;
        while (idx > 0)
        {
            int parent = (idx - 1) / 2;
            if (dist <= heap->data[parent].dist)
            {
                break;
            }
            heap->data[idx] = heap->data[parent];
            idx = parent;
        }
        heap->data[idx].frame_id = frame_id;
        heap->data[idx].dist = dist;
        heap->count++;
        if (heap->count == heap->k)
        {
            heap->tau = (float)heap->data[0].dist;
        }
    }
    else
    {
        if (dist >= heap->data[0].dist)
        {
            return;
        }

        int idx = 0;
        int n = heap->k;
        while (1)
        {
            int left = 2 * idx + 1;
            if (left >= n)
            {
                break;
            }
            int right = left + 1;
            int child = (right < n && heap->data[right].dist > heap->data[left].dist)
                        ? right : left;
            if (heap->data[child].dist <= dist)
            {
                break;
            }
            heap->data[idx] = heap->data[child];
            idx = child;
        }
        heap->data[idx].frame_id = frame_id;
        heap->data[idx].dist = dist;
        heap->tau = (float)heap->data[0].dist;
    }
}

/**
 * knn_heap_extract_sorted() - Extract elements in ascending distance order
 * @heap:          Pointer to the KnnMaxHeap structure.
 * @out_indices:   Output array for neighbor frame indices (size k).
 * @out_distances: Output array for neighbor distances (size k).
 * @k:             Requested neighbor capacity.
 *
 * Copies nearest neighbors sorted from closest to farthest into the caller's output
 * arrays. For SIMD storage, elements are already kept in sorted order. For binary
 * max-heap fallback, executes heapsort by repeatedly moving the root maximum to the end
 * and sifting down. Remaining unused slots (when count < k) are padded with -1 and -1.0.
 */
void knn_heap_extract_sorted(
    KnnMaxHeap *heap,
    int        *out_indices,
    double     *out_distances,
    int         k)
{
    if (heap == NULL || out_indices == NULL || out_distances == NULL || k <= 0)
    {
        return;
    }

    if (heap->capacity > 0)
    {
        int valid_count = (heap->count < k) ? heap->count : k;
        for (int i = 0; i < valid_count; i++)
        {
            out_indices[i] = heap->simd_id[i];
            out_distances[i] = (double)heap->simd_dist[i];
        }
        for (int i = valid_count; i < k; i++)
        {
            out_indices[i] = -1;
            out_distances[i] = -1.0;
        }
        return;
    }

    // Binary heap fallback heapsort
    while (heap->count > k)
    {
        heap->data[0] = heap->data[heap->count - 1];
        heap->count--;
        int idx = 0;
        int n = heap->count;
        while (1)
        {
            int left = 2 * idx + 1;
            int right = 2 * idx + 2;
            int largest = idx;

            if (left < n && heap->data[left].dist > heap->data[largest].dist)
            {
                largest = left;
            }
            if (right < n && heap->data[right].dist > heap->data[largest].dist)
            {
                largest = right;
            }

            if (largest != idx)
            {
                KnnNeighbor tmp = heap->data[idx];
                heap->data[idx] = heap->data[largest];
                heap->data[largest] = tmp;
                idx = largest;
            }
            else
            {
                break;
            }
        } // while (1)
    } // while (heap->count > k)

    int count = heap->count;

    for (int i = count - 1; i >= 0; i--)
    {
        out_indices[i] = heap->data[0].frame_id;
        out_distances[i] = heap->data[0].dist;

        if (i > 0)
        {
            heap->data[0] = heap->data[i];
            int idx = 0;
            int n = i;
            while (1)
            {
                int left = 2 * idx + 1;
                int right = 2 * idx + 2;
                int largest = idx;

                if (left < n && heap->data[left].dist > heap->data[largest].dist)
                {
                    largest = left;
                }
                if (right < n && heap->data[right].dist > heap->data[largest].dist)
                {
                    largest = right;
                }

                if (largest != idx)
                {
                    KnnNeighbor tmp = heap->data[idx];
                    heap->data[idx] = heap->data[largest];
                    heap->data[largest] = tmp;
                    idx = largest;
                }
                else
                {
                    break;
                }
            } // while (1)
        }
    } // for (int i = count - 1; ...)

    for (int i = count; i < k; i++)
    {
        out_indices[i] = -1;
        out_distances[i] = -1.0;
    }
}
