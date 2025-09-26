// add_bench.c
// Compare scalar vs AVX2 SIMD array addition with timing.
//
// Build (MinGW GCC on Windows):
//   # scalar baseline with no auto-vectorization
//   gcc -std=c11 -O2 -fno-tree-vectorize add_bench.c -o add_bench.exe
//
//   # SIMD build (AVX2):
//   gcc -std=c11 -O2 -mavx2 add_bench.c -o add_bench.exe
//
//   # Or build once with AVX2 enabled and run both paths:
//   gcc -std=c11 -O2 -mavx2 add_bench.c -o add_bench.exe
//
//
// Notes:
// - To *discourage* auto-vectorization of the scalar loop:
//     * GCC: compile with -fno-tree-vectorize
//
// Run:
//   ./add_bench.exe [N] [iters]
//   Defaults: N=8*1024*1024 (8M) floats, iters=10

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <immintrin.h> // AVX2
#include <time.h>

#if defined(_WIN32)
#include <windows.h>
#endif

// ---------- Timing helpers ----------
typedef struct
{
#if defined(_WIN32)
    LARGE_INTEGER start, stop, freq;
#else
    struct timespec start, stop;
#endif
} Timer;

void timer_start(Timer *t)
{
#if defined(_WIN32)
    QueryPerformanceFrequency(&t->freq);
    QueryPerformanceCounter(&t->start);
#else
    clock_gettime(CLOCK_MONOTONIC, &t->start);
#endif
}

double timer_stop_ms(Timer *t)
{
#if defined(_WIN32)
    QueryPerformanceCounter(&t->stop);
    const double dt = (double)(t->stop.QuadPart - t->start.QuadPart) * 1000.0 / (double)t->freq.QuadPart;
    return dt;
#else
    clock_gettime(CLOCK_MONOTONIC, &t->stop);
    const double sec = (double)(t->stop.tv_sec - t->start.tv_sec);
    const double nsec = (double)(t->stop.tv_nsec - t->start.tv_nsec) / 1e9;
    return (sec + nsec) * 1000.0;
#endif
}

// ---------- Utility ----------
static inline void *aligned_alloc_32(size_t bytes)
{
#if defined(_WIN32)
    return _mm_malloc(bytes, 32); // works on MinGW
#else
    // C11 aligned_alloc requires size to be multiple of alignment
    size_t aligned = (bytes + 31u) & ~((size_t)31u);
    return aligned_alloc(32, aligned);
#endif
}

static inline void aligned_free_32(void *p)
{
#if defined(_WIN32)
    _mm_free(p);
#else
    free(p);
#endif
}

// Fill array with deterministic pseudo-random floats in [0,1)
void fill_floats(float *x, size_t n, uint32_t seed)
{
    uint32_t s = seed ? seed : 1u;

    for (size_t i = 0; i < n; ++i)
    {
        s = 1664525u * s + 1013904223u;
        x[i] = (float)((s >> 8) * (1.0 / 16777216.0)); // ~U[0,1)
    }
}

// Verify two arrays are “close”
int check_equal(const float *a, const float *b, size_t n)
{
    for (size_t i = 0; i < n; ++i)
    {
        float diff = fabsf(a[i] - b[i]);

        if (diff > 1e-6f)
        {
            fprintf(stderr, "Mismatch at i=%zu: a=%g b=%g (|diff|=%g)\n", i, a[i], b[i], diff);
            return 0;
        }
    }
    return 1;
}

// ---------- Baselines ----------

// Try to discourage auto-vectorization:
//  - MSVC: loop pragma
//  - Clang: vectorize(disable)
//  - GCC: best to pass -fno-tree-vectorize at compile time
void scalar_add(const float *a, const float *b, float *out, size_t n)
{
#if defined(_MSC_VER)
#pragma loop(no_vector)
#endif
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif

    for (size_t i = 0; i < n; ++i)
    {
        out[i] = a[i] + b[i];
    }
}

// AVX2: process 8 floats per iteration, then handle tail
void simd_add_avx2(const float *a, const float *b, float *out, size_t n)
{
    size_t i = 0;
    size_t vec = n & ~((size_t)7); // floor to multiple of 8

    for (; i < vec; i += 8)
    {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);

        __m256 vs = _mm256_add_ps(va, vb);
        _mm256_storeu_ps(out + i, vs);
    }
    // tail
    for (; i < n; ++i)
    {
        out[i] = a[i] + b[i];
    }
}


int main(int argc, char **argv)
{
    size_t N = (argc > 1) ? (size_t)atoll(argv[1]) : (size_t)8 * 1024 * 1024; // 8M
    int iters = (argc > 2) ? atoi(argv[2]) : 10;

    printf("N=%zu, iters=%d\n", N, iters);

    float *a = (float *)aligned_alloc_32(N * sizeof(float));
    float *b = (float *)aligned_alloc_32(N * sizeof(float));

    float *out0 = (float *)aligned_alloc_32(N * sizeof(float));
    float *out1 = (float *)aligned_alloc_32(N * sizeof(float));

    if (!a || !b || !out0 || !out1)
    {
        fprintf(stderr, "Allocation failed\n");
        aligned_free_32(a);

        aligned_free_32(b);
        aligned_free_32(out0);
        aligned_free_32(out1);

        return 1;
    }

    fill_floats(a, N, 1234u);
    fill_floats(b, N, 5678u);

    // Warm-up
    scalar_add(a, b, out0, N);
    simd_add_avx2(a, b, out1, N);

    // Correctness check
    if (!check_equal(out0, out1, N))
    {
        fprintf(stderr, "ERROR: scalar and SIMD results differ.\n");
        aligned_free_32(a);

        aligned_free_32(b);
        aligned_free_32(out0);
        aligned_free_32(out1);

        return 2;
    }

    // Time scalar
    Timer t;
    double best_ms_scalar = 1e100;

    for (int r = 0; r < iters; ++r)
    {
        timer_start(&t);
        scalar_add(a, b, out0, N);

        double ms = timer_stop_ms(&t);

        if (ms < best_ms_scalar)
            best_ms_scalar = ms;
    }

    // Time SIMD 
    double best_ms_simd = 1e100;

    for (int r = 0; r < iters; ++r)
    {
        timer_start(&t);
        simd_add_avx2(a, b, out1, N);

        double ms = timer_stop_ms(&t);

        if (ms < best_ms_simd)
            best_ms_simd = ms;
    }

    // Final sanity check
    if (!check_equal(out0, out1, N))
    {
        fprintf(stderr, "ERROR (post-timing): results differ.\n");
    }

    // Report
    const double bytes = 3.0 * N * sizeof(float); // read a & b, write out
    const double gbps_scalar = (bytes / (1 << 30)) / (best_ms_scalar / 1000.0);
    const double gbps_simd = (bytes / (1 << 30)) / (best_ms_simd / 1000.0);

    printf("Scalar:  best %.3f ms  (%.2f GiB/s)\n", best_ms_scalar, gbps_scalar);
    printf("SIMD:    best %.3f ms  (%.2f GiB/s)\n", best_ms_simd, gbps_simd);
    printf("Speedup: %.2fx\n", best_ms_scalar / best_ms_simd);

    aligned_free_32(a);
    aligned_free_32(b);

    aligned_free_32(out0);
    aligned_free_32(out1);

    return 0;
}
