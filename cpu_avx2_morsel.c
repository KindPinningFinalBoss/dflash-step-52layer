/*
 * Native Ryzen 7 3700X (Zen 2 AVX2/FMA) Persistent CCX-Pinned Morsel Engine.
 *
 * Key design features:
 *   1. Lock-free dynamic morsel work-stealing (InterlockedExchangeAdd) in q4_worker & tmac_q2_worker.
 *   2. Pure 1-uop SIMD transpose in hsum4_i32_to_f32 (eliminates microcoded vphaddd).
 *   3. Transposed sx_t / xsum_t for 16-byte aligned loads in Q4xQ8.
 *   4. 2x smaller T-MAC LUTs ([M, ng, 32, 16] B via _mm256_broadcastsi128_si256) to fit Zen 2 L2.
 *   5. AVX2 vectorized LUT builder (eliminates scalar lrintf loop over 512 floats/group).
 *   6. Sub-stage profiling exports (cpu_profile_ffn_q4, cpu_profile_ffn_q2_tmac).
 */
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#pragma comment(lib, "Synchronization.lib")

#define MAX_WORKERS 16

typedef void (*task_fn_t)(int tid, int nthreads, void* ctx);

typedef struct {
    HANDLE threads[MAX_WORKERS];
    int n_threads;
    int pin_mode;
    volatile LONG gen;
    volatile LONG done_count;
    volatile LONG stop;
    task_fn_t fn;
    void* ctx;
} Pool;

static Pool g_pool;

static DWORD_PTR pick_affinity(int tid, int pin_mode) {
    static const int spread_8[8] = {0, 8, 2, 10, 4, 12, 6, 14};
    static const int packed_8[8] = {0, 2, 4, 6, 8, 10, 12, 14};
    if (tid < 8) {
        int core = (pin_mode == 1) ? packed_8[tid] : spread_8[tid];
        return ((DWORD_PTR)1) << core;
    }
    return ((DWORD_PTR)1) << (tid % 16);
}

typedef struct { int tid; } WorkerArg;
static WorkerArg g_wargs[MAX_WORKERS];

static DWORD WINAPI worker_proc(LPVOID lp) {
    int tid = ((WorkerArg*)lp)->tid;
    LONG last_gen = 0;
    for (;;) {
        int spins = 0;
        while (g_pool.gen == last_gen) {
            if (g_pool.stop) return 0;
            if (++spins < 1024) {
                _mm_pause();
            } else {
                LONG snap = last_gen;
                WaitOnAddress((volatile void*)&g_pool.gen, &snap, sizeof(LONG), INFINITE);
                break;
            }
        }
        if (g_pool.gen == last_gen) continue;
        last_gen = g_pool.gen;
        if (g_pool.stop) return 0;
        g_pool.fn(tid, g_pool.n_threads, g_pool.ctx);
        InterlockedIncrement(&g_pool.done_count);
    }
}

__declspec(dllexport) int pool_init(int n_threads, int pin_mode) {
    if (g_pool.n_threads > 0) return g_pool.n_threads;
    if (n_threads < 1) n_threads = 1;
    if (n_threads > MAX_WORKERS) n_threads = MAX_WORKERS;
    g_pool.n_threads = n_threads;
    g_pool.pin_mode  = pin_mode;
    g_pool.gen       = 0;
    g_pool.done_count = 0;
    g_pool.stop      = 0;

    SetThreadAffinityMask(GetCurrentThread(), pick_affinity(0, pin_mode));
    for (int t = 1; t < n_threads; ++t) {
        g_wargs[t].tid = t;
        g_pool.threads[t] = CreateThread(NULL, 0, worker_proc, &g_wargs[t], 0, NULL);
        if (g_pool.threads[t]) {
            SetThreadAffinityMask(g_pool.threads[t], pick_affinity(t, pin_mode));
        }
    }
    return n_threads;
}

/* ---- Persistent 32B-aligned scratch buffers (zero per-layer malloc/free) ---- */
typedef struct {
    void* ptr;
    size_t cap;
} ScratchBuf;

static ScratchBuf g_sb_g, g_sb_u, g_sb_xh, g_sb_xq, g_sb_sx, g_sb_xsum, g_sb_sxt, g_sb_xsumt, g_sb_luts, g_sb_sl;

static void* scratch_ensure(ScratchBuf* sb, size_t need) {
    if (need > sb->cap) {
        if (sb->ptr) _mm_free(sb->ptr);
        sb->ptr = _mm_malloc(need, 32);
        sb->cap = sb->ptr ? need : 0;
    }
    return sb->ptr;
}

static void scratch_free_all(void) {
    ScratchBuf* all[] = { &g_sb_g, &g_sb_u, &g_sb_xh, &g_sb_xq, &g_sb_sx, &g_sb_xsum, &g_sb_sxt, &g_sb_xsumt, &g_sb_luts, &g_sb_sl };
    for (size_t i = 0; i < sizeof(all) / sizeof(all[0]); ++i) {
        if (all[i]->ptr) { _mm_free(all[i]->ptr); all[i]->ptr = NULL; all[i]->cap = 0; }
    }
}

__declspec(dllexport) void pool_shutdown(void) {
    if (g_pool.n_threads > 0) {
        g_pool.stop = 1;
        MemoryBarrier();
        InterlockedIncrement(&g_pool.gen);
        WakeByAddressAll((void*)&g_pool.gen);
        for (int t = 1; t < g_pool.n_threads; ++t) {
            if (g_pool.threads[t]) {
                WaitForSingleObject(g_pool.threads[t], INFINITE);
                CloseHandle(g_pool.threads[t]);
                g_pool.threads[t] = NULL;
            }
        }
        g_pool.n_threads = 0;
    }
    scratch_free_all();
}

static void pool_run(task_fn_t fn, void* ctx) {
    if (g_pool.n_threads <= 1) {
        fn(0, 1, ctx);
        return;
    }
    g_pool.fn = fn;
    g_pool.ctx = ctx;
    g_pool.done_count = 0;
    MemoryBarrier();
    InterlockedIncrement(&g_pool.gen);
    WakeByAddressAll((void*)&g_pool.gen);
    fn(0, g_pool.n_threads, ctx);
    LONG target = g_pool.n_threads - 1;
    int spins = 0;
    while (g_pool.done_count < target) {
        if (++spins < 2048) _mm_pause();
        else SwitchToThread();
    }
}

static double now_ms(void) {
    static LARGE_INTEGER freq = {0};
    if (freq.QuadPart == 0) QueryPerformanceFrequency(&freq);
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    return (double)t.QuadPart * 1000.0 / (double)freq.QuadPart;
}

static inline float hsum_f32_avx2(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

static inline int32_t hsum_i32_avx2(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_hadd_epi32(s, s);
    s = _mm_hadd_epi32(s, s);
    return _mm_cvtsi128_si32(s);
}

/* ---- Fast in-place FWHT-256 (orthogonal, scaled by 1/16) ---- */
static void fwht256_single(float* x) {
    for (int i = 0; i < 256; i += 8) {
        float a0 = x[i+0], a1 = x[i+1], a2 = x[i+2], a3 = x[i+3];
        float a4 = x[i+4], a5 = x[i+5], a6 = x[i+6], a7 = x[i+7];
        float b0 = a0+a1, b1 = a0-a1, b2 = a2+a3, b3 = a2-a3;
        float b4 = a4+a5, b5 = a4-a5, b6 = a6+a7, b7 = a6-a7;
        float c0 = b0+b2, c1 = b1+b3, c2 = b0-b2, c3 = b1-b3;
        float c4 = b4+b6, c5 = b5+b7, c6 = b4-b6, c7 = b5-b7;
        x[i+0] = c0+c4; x[i+1] = c1+c5; x[i+2] = c2+c6; x[i+3] = c3+c7;
        x[i+4] = c0-c4; x[i+5] = c1-c5; x[i+6] = c2-c6; x[i+7] = c3-c7;
    }
    for (int len = 8; len < 256; len <<= 1) {
        int step = len << 1;
        for (int i = 0; i < 256; i += step) {
            for (int j = 0; j < len; j += 8) {
                __m256 u = _mm256_loadu_ps(x + i + j);
                __m256 v = _mm256_loadu_ps(x + i + j + len);
                _mm256_storeu_ps(x + i + j,       _mm256_add_ps(u, v));
                _mm256_storeu_ps(x + i + j + len, _mm256_sub_ps(u, v));
            }
        }
    }
    __m256 inv = _mm256_set1_ps(1.0f / 16.0f);
    for (int i = 0; i < 256; i += 8) {
        _mm256_storeu_ps(x + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), inv));
    }
}

typedef struct { float* X; int M, K; } FwhtCtx;
static void fwht_worker(int tid, int nthreads, void* vctx) {
    FwhtCtx* c = (FwhtCtx*)vctx;
    int nb = c->K / 256;
    for (int m = tid; m < c->M; m += nthreads) {
        float* row = c->X + (size_t)m * c->K;
        for (int b = 0; b < nb; ++b) fwht256_single(row + b * 256);
    }
}

__declspec(dllexport) void fwht256_batch(float* X, int M, int K) {
    if (M <= 1 || g_pool.n_threads <= 1) {
        int nb = K / 256;
        for (int m = 0; m < M; ++m) {
            float* row = X + (size_t)m * K;
            for (int b = 0; b < nb; ++b) fwht256_single(row + b * 256);
        }
        return;
    }
    FwhtCtx ctx = { X, M, K };
    pool_run(fwht_worker, &ctx);
}

/* ============================================================================
 * KERNEL 1: Q4 x Q8 AVX2 (vpmaddubsw + 1-uop transpose + transposed scales)
 * ============================================================================ */
typedef struct {
    const float* X; int M, K;
    int8_t* xq; float* sx; int32_t* xsum;
    float* sx_t; int32_t* xsum_t; /* [ng, M] transposed for aligned 16B loads */
} QxCtx;

static void qx_worker(int tid, int nthreads, void* vctx) {
    QxCtx* c = (QxCtx*)vctx;
    int ng = c->K >> 7;
    int M = c->M;
    for (int m = tid; m < M; m += nthreads) {
        const float* xr = c->X + (size_t)m * c->K;
        int8_t* qr = c->xq + (size_t)m * c->K;
        float* sr = c->sx + (size_t)m * ng;
        int32_t* smr = c->xsum + (size_t)m * ng;
        for (int g = 0; g < ng; ++g) {
            const float* xg = xr + (g << 7);
            float amax = 0.0f;
            for (int k = 0; k < 128; ++k) {
                float a = fabsf(xg[k]);
                if (a > amax) amax = a;
            }
            float s = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
            float inv = 1.0f / s;
            int32_t sum = 0;
            int8_t* qg = qr + (g << 7);
            for (int k = 0; k < 128; ++k) {
                int v = (int)lrintf(xg[k] * inv);
                if (v > 127) v = 127;
                if (v < -127) v = -127;
                qg[k] = (int8_t)v;
                sum += v;
            }
            sr[g] = s;
            smr[g] = sum;
            if (c->sx_t)   c->sx_t[(size_t)g * M + m]   = s;
            if (c->xsum_t) c->xsum_t[(size_t)g * M + m] = sum;
        }
    }
}

__declspec(dllexport) void quantize_x_q8_g128(
    const float* X, int M, int K, int8_t* xq, float* sx, int32_t* xsum)
{
    QxCtx ctx = { X, M, K, xq, sx, xsum, NULL, NULL };
    pool_run(qx_worker, &ctx);
}

static void quantize_x_q8_g128_t(
    const float* X, int M, int K,
    int8_t* xq, float* sx, int32_t* xsum, float* sx_t, int32_t* xsum_t)
{
    QxCtx ctx = { X, M, K, xq, sx, xsum, sx_t, xsum_t };
    pool_run(qx_worker, &ctx);
}

/* Pure 1-uop SIMD 4-way reduce (ZERO microcoded vphaddd!) */
static inline __m128 hsum4_i32_to_f32(
    __m256i s0, __m256i s1, __m256i s2, __m256i s3,
    __m128i sm4, float sw, __m128 sx4)
{
    __m256i t0 = _mm256_unpacklo_epi32(s0, s1), t1 = _mm256_unpackhi_epi32(s0, s1);
    __m256i t2 = _mm256_unpacklo_epi32(s2, s3), t3 = _mm256_unpackhi_epi32(s2, s3);
    __m256i p0 = _mm256_add_epi32(t0, t1),      p1 = _mm256_add_epi32(t2, t3);
    __m256i u0 = _mm256_unpacklo_epi64(p0, p1), u1 = _mm256_unpackhi_epi64(p0, p1);
    __m256i sum = _mm256_add_epi32(u0, u1);
    __m128i d4 = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
    d4 = _mm_sub_epi32(d4, _mm_slli_epi32(sm4, 3));
    return _mm_mul_ps(_mm_cvtepi32_ps(d4), _mm_mul_ps(_mm_set1_ps(sw), sx4));
}

typedef struct {
    const uint8_t* W;
    const float* S;
    const int8_t* xq;
    const float* sx;
    const int32_t* xsum;
    const float* sx_t;
    const int32_t* xsum_t;
    float* Y;
    int N, K, M, ng, n_slabs;
    volatile LONG next_slab;
} Q4Ctx;

static void q4_worker(int tid, int nthreads, void* vctx) {
    (void)tid; (void)nthreads;
    Q4Ctx* c = (Q4Ctx*)vctx;
    const int N = c->N, K = c->K, M = c->M, ng = c->ng, n_slabs = c->n_slabs;
    const __m256i m0f = _mm256_set1_epi8(0x0f);
    const __m256i ones16 = _mm256_set1_epi16(1);

    for (;;) {
        LONG slab = InterlockedExchangeAdd(&c->next_slab, 1);
        if (slab >= n_slabs) break;
        int n0 = (int)(slab << 5); /* 32-row dynamic morsel slab (~106 KiB in L2) */
        int n1 = n0 + 32;
        if (n1 > N) n1 = N;

        for (int n = n0; n < n1; ++n) {
            const uint8_t* wr = c->W + (size_t)n * (size_t)ng * 64;
            const float* sr = c->S + (size_t)n * (size_t)ng;

            for (int mb = 0; mb < M; mb += 8) {
                int mlen = M - mb;
                if (mlen > 8) mlen = 8;

                if (mlen == 8 && c->sx_t && c->xsum_t) {
                    const int8_t* x0 = c->xq + (size_t)(mb + 0) * K;
                    const int8_t* x1 = c->xq + (size_t)(mb + 1) * K;
                    const int8_t* x2 = c->xq + (size_t)(mb + 2) * K;
                    const int8_t* x3 = c->xq + (size_t)(mb + 3) * K;
                    const int8_t* x4 = c->xq + (size_t)(mb + 4) * K;
                    const int8_t* x5 = c->xq + (size_t)(mb + 5) * K;
                    const int8_t* x6 = c->xq + (size_t)(mb + 6) * K;
                    const int8_t* x7 = c->xq + (size_t)(mb + 7) * K;
                    __m128 acc_lo = _mm_setzero_ps();
                    __m128 acc_hi = _mm_setzero_ps();

                    for (int g = 0; g < ng; ++g) {
                        const uint8_t* wg = wr + (size_t)g * 64;
                        __m256i p0 = _mm256_loadu_si256((const __m256i*)(wg));
                        __m256i p1 = _mm256_loadu_si256((const __m256i*)(wg + 32));
                        __m256i u0 = _mm256_and_si256(p0, m0f);
                        __m256i u1 = _mm256_and_si256(_mm256_srli_epi16(p0, 4), m0f);
                        __m256i u2 = _mm256_and_si256(p1, m0f);
                        __m256i u3 = _mm256_and_si256(_mm256_srli_epi16(p1, 4), m0f);
                        int off = g << 7;
                        float sw = sr[g];
                        size_t gm = (size_t)g * M + mb;

                        #define DOT4_G(XP) _mm256_madd_epi16(_mm256_add_epi16( \
                            _mm256_add_epi16(_mm256_maddubs_epi16(u0, _mm256_loadu_si256((const __m256i*)((XP)+off))), \
                                             _mm256_maddubs_epi16(u1, _mm256_loadu_si256((const __m256i*)((XP)+off+32)))), \
                            _mm256_add_epi16(_mm256_maddubs_epi16(u2, _mm256_loadu_si256((const __m256i*)((XP)+off+64))), \
                                             _mm256_maddubs_epi16(u3, _mm256_loadu_si256((const __m256i*)((XP)+off+96))))), ones16)

                        __m256i d0 = DOT4_G(x0), d1 = DOT4_G(x1), d2 = DOT4_G(x2), d3 = DOT4_G(x3);
                        __m128i mlo = _mm_loadu_si128((const __m128i*)(c->xsum_t + gm));
                        __m128  vlo = _mm_loadu_ps(c->sx_t + gm);
                        acc_lo = _mm_add_ps(acc_lo, hsum4_i32_to_f32(d0, d1, d2, d3, mlo, sw, vlo));

                        __m256i d4 = DOT4_G(x4), d5 = DOT4_G(x5), d6 = DOT4_G(x6), d7 = DOT4_G(x7);
                        __m128i mhi = _mm_loadu_si128((const __m128i*)(c->xsum_t + gm + 4));
                        __m128  vhi = _mm_loadu_ps(c->sx_t + gm + 4);
                        acc_hi = _mm_add_ps(acc_hi, hsum4_i32_to_f32(d4, d5, d6, d7, mhi, sw, vhi));
                        #undef DOT4_G
                    }
                    float rlo[4], rhi[4];
                    _mm_storeu_ps(rlo, acc_lo);
                    _mm_storeu_ps(rhi, acc_hi);
                    c->Y[(size_t)(mb + 0) * N + n] = rlo[0];
                    c->Y[(size_t)(mb + 1) * N + n] = rlo[1];
                    c->Y[(size_t)(mb + 2) * N + n] = rlo[2];
                    c->Y[(size_t)(mb + 3) * N + n] = rlo[3];
                    c->Y[(size_t)(mb + 4) * N + n] = rhi[0];
                    c->Y[(size_t)(mb + 5) * N + n] = rhi[1];
                    c->Y[(size_t)(mb + 6) * N + n] = rhi[2];
                    c->Y[(size_t)(mb + 7) * N + n] = rhi[3];
                } else {
                    for (int m = mb; m < mb + mlen; ++m) {
                        const int8_t* xm = c->xq + (size_t)m * K;
                        const float* sxm = c->sx + (size_t)m * ng;
                        const int32_t* smm = c->xsum + (size_t)m * ng;
                        float acc = 0.0f;
                        for (int g = 0; g < ng; ++g) {
                            const uint8_t* wg = wr + (size_t)g * 64;
                            __m256i p0 = _mm256_loadu_si256((const __m256i*)(wg));
                            __m256i p1 = _mm256_loadu_si256((const __m256i*)(wg + 32));
                            __m256i u0 = _mm256_and_si256(p0, m0f);
                            __m256i u1 = _mm256_and_si256(_mm256_srli_epi16(p0, 4), m0f);
                            __m256i u2 = _mm256_and_si256(p1, m0f);
                            __m256i u3 = _mm256_and_si256(_mm256_srli_epi16(p1, 4), m0f);
                            int off = g << 7;
                            __m256i sm = _mm256_add_epi16(
                                _mm256_add_epi16(_mm256_maddubs_epi16(u0, _mm256_loadu_si256((const __m256i*)(xm + off + 0))),
                                                 _mm256_maddubs_epi16(u1, _mm256_loadu_si256((const __m256i*)(xm + off + 32)))),
                                _mm256_add_epi16(_mm256_maddubs_epi16(u2, _mm256_loadu_si256((const __m256i*)(xm + off + 64))),
                                                 _mm256_maddubs_epi16(u3, _mm256_loadu_si256((const __m256i*)(xm + off + 96)))));
                            acc += (float)(hsum_i32_avx2(_mm256_madd_epi16(sm, ones16)) - 8 * smm[g]) * (sr[g] * sxm[g]);
                        }
                        c->Y[(size_t)m * N + n] = acc;
                    }
                }
            }
        }
    }
}

__declspec(dllexport) void cpu_gemm_q4(
    const uint8_t* W, const float* S, const float* X, float* Y, int N, int K, int M)
{
    int ng = K >> 7;
    int8_t*  xq     = (int8_t*)scratch_ensure(&g_sb_xq,     (size_t)M * K);
    float*   sx     = (float*)scratch_ensure(&g_sb_sx,      (size_t)M * ng * sizeof(float));
    int32_t* xsum   = (int32_t*)scratch_ensure(&g_sb_xsum,  (size_t)M * ng * sizeof(int32_t));
    float*   sx_t   = (float*)scratch_ensure(&g_sb_sxt,     (size_t)ng * M * sizeof(float));
    int32_t* xsum_t = (int32_t*)scratch_ensure(&g_sb_xsumt, (size_t)ng * M * sizeof(int32_t));
    quantize_x_q8_g128_t(X, M, K, xq, sx, xsum, sx_t, xsum_t);
    Q4Ctx ctx = { W, S, xq, sx, xsum, sx_t, xsum_t, Y, N, K, M, ng, (N + 31) >> 5, 0 };
    pool_run(q4_worker, &ctx);
}

__declspec(dllexport) double cpu_bench_gemm_q4(
    const uint8_t* W, const float* S, const float* X, float* Y,
    int N, int K, int M, int warmup, int iters)
{
    int ng = K >> 7;
    int8_t*  xq     = (int8_t*)scratch_ensure(&g_sb_xq,     (size_t)M * K);
    float*   sx     = (float*)scratch_ensure(&g_sb_sx,      (size_t)M * ng * sizeof(float));
    int32_t* xsum   = (int32_t*)scratch_ensure(&g_sb_xsum,  (size_t)M * ng * sizeof(int32_t));
    float*   sx_t   = (float*)scratch_ensure(&g_sb_sxt,     (size_t)ng * M * sizeof(float));
    int32_t* xsum_t = (int32_t*)scratch_ensure(&g_sb_xsumt, (size_t)ng * M * sizeof(int32_t));
    for (int i = 0; i < warmup; ++i) {
        quantize_x_q8_g128_t(X, M, K, xq, sx, xsum, sx_t, xsum_t);
        Q4Ctx ctx = { W, S, xq, sx, xsum, sx_t, xsum_t, Y, N, K, M, ng, (N + 31) >> 5, 0 };
        pool_run(q4_worker, &ctx);
    }
    double t0 = now_ms();
    for (int i = 0; i < iters; ++i) {
        quantize_x_q8_g128_t(X, M, K, xq, sx, xsum, sx_t, xsum_t);
        Q4Ctx ctx = { W, S, xq, sx, xsum, sx_t, xsum_t, Y, N, K, M, ng, (N + 31) >> 5, 0 };
        pool_run(q4_worker, &ctx);
    }
    double t1 = now_ms();
    return (t1 - t0) / (double)iters;
}

/* ============================================================================
 * KERNEL 2: Q2_Hadamard256 T-MAC AVX2
 *   2x smaller LUTs ([M, ng, 32, 16] B via _mm256_broadcastsi128_si256)
 *   AVX2 vectorized LUT builder + 4-pair uint8 accumulation + dynamic morsels
 * ============================================================================ */
typedef struct {
    const float* X; int M, K;
    uint8_t* luts; float* sl;
} LutCtx;

static void lut_worker(int tid, int nthreads, void* vctx) {
    LutCtx* c = (LutCtx*)vctx;
    const int ng = c->K >> 6;
    const __m256 v_m3 = _mm256_set1_ps(-3.0f);
    const __m256 v_m1 = _mm256_set1_ps(-1.0f);
    const __m256 v_p1 = _mm256_set1_ps( 1.0f);
    const __m256 v_p3 = _mm256_set1_ps( 3.0f);
    const __m256 c0_lo = _mm256_setr_ps(-3.0f, -1.0f,  1.0f,  3.0f, -3.0f, -1.0f,  1.0f,  3.0f);
    const __m256 c1_lo = _mm256_setr_ps(-3.0f, -3.0f, -3.0f, -3.0f, -1.0f, -1.0f, -1.0f, -1.0f);
    const __m256 c1_hi = _mm256_setr_ps( 1.0f,  1.0f,  1.0f,  1.0f,  3.0f,  3.0f,  3.0f,  3.0f);
    const __m256 vabs  = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256i vmin = _mm256_set1_epi32(-31);
    const __m256i vmax = _mm256_set1_epi32( 31);
    const __m256i voff = _mm256_set1_epi32( 32);
    (void)v_m3; (void)v_m1; (void)v_p1; (void)v_p3;

    for (int m = tid; m < c->M; m += nthreads) {
        const float* xr = c->X + (size_t)m * c->K;
        for (int g = 0; g < ng; ++g) {
            const float* xg = xr + (g << 6);
            __m256 t_lo[32], t_hi[32];
            __m256 mvec = _mm256_setzero_ps();
            for (int p = 0; p < 32; ++p) {
                __m256 vx0 = _mm256_set1_ps(xg[p * 2]);
                __m256 vx1 = _mm256_set1_ps(xg[p * 2 + 1]);
                __m256 a = _mm256_fmadd_ps(c0_lo, vx0, _mm256_mul_ps(c1_lo, vx1));
                __m256 b = _mm256_fmadd_ps(c0_lo, vx0, _mm256_mul_ps(c1_hi, vx1));
                t_lo[p] = a; t_hi[p] = b;
                mvec = _mm256_max_ps(mvec, _mm256_max_ps(_mm256_and_ps(a, vabs), _mm256_and_ps(b, vabs)));
            }
            /* Horizontal max of mvec */
            __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(mvec), _mm256_extractf128_ps(mvec, 1));
            m4 = _mm_max_ps(m4, _mm_shuffle_ps(m4, m4, _MM_SHUFFLE(2, 3, 0, 1)));
            m4 = _mm_max_ps(m4, _mm_shuffle_ps(m4, m4, _MM_SHUFFLE(1, 0, 3, 2)));
            float amax = _mm_cvtss_f32(m4);
            float s = (amax > 1e-12f) ? (amax / 31.0f) : 1.0f;
            __m256 vinv = _mm256_set1_ps(1.0f / s);
            c->sl[(size_t)m * ng + g] = s;

            uint8_t* lg = c->luts + ((size_t)m * ng + g) * 512; /* 32 * 16 bytes! */
            for (int p = 0; p < 32; ++p) {
                __m256i i0 = _mm256_add_epi32(_mm256_max_epi32(vmin, _mm256_min_epi32(vmax, _mm256_cvtps_epi32(_mm256_mul_ps(t_lo[p], vinv)))), voff);
                __m256i i1 = _mm256_add_epi32(_mm256_max_epi32(vmin, _mm256_min_epi32(vmax, _mm256_cvtps_epi32(_mm256_mul_ps(t_hi[p], vinv)))), voff);
                __m128i p0 = _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1));
                __m128i p1 = _mm_packs_epi32(_mm256_castsi256_si128(i1), _mm256_extracti128_si256(i1, 1));
                _mm_storeu_si128((__m128i*)(lg + p * 16), _mm_packus_epi16(p0, p1));
            }
        }
    }
}

__declspec(dllexport) void build_tmac_luts_q2(
    const float* X, int M, int K, uint8_t* luts, float* sl)
{
    LutCtx ctx = { X, M, K, luts, sl };
    pool_run(lut_worker, &ctx);
}

typedef struct {
    const uint8_t* W;
    const float* S;
    const uint8_t* luts;
    const float* sl;
    float* Y;
    int N, K, M, ng, nblocks;
    volatile LONG next_blk;
} TmacCtx;

static inline void finalize_32ch(
    __m256i ev, __m256i od, const float* sw_ptr, float slm, float* acc)
{
    const __m256i bias = _mm256_set1_epi16(1024); /* 32 pairs * 32 bias */
    ev = _mm256_sub_epi16(ev, bias);
    od = _mm256_sub_epi16(od, bias);
    __m256 vsl = _mm256_set1_ps(slm);

    __m256i c_lo = _mm256_unpacklo_epi16(ev, od);
    __m256i c_hi = _mm256_unpackhi_epi16(ev, od);

    __m128i i0 = _mm256_castsi256_si128(c_lo);
    __m128i i1 = _mm256_castsi256_si128(c_hi);
    __m128i i2 = _mm256_extracti128_si256(c_lo, 1);
    __m128i i3 = _mm256_extracti128_si256(c_hi, 1);

    _mm256_storeu_ps(acc + 0,  _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(i0)), _mm256_mul_ps(vsl, _mm256_loadu_ps(sw_ptr + 0)),  _mm256_loadu_ps(acc + 0)));
    _mm256_storeu_ps(acc + 8,  _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(i1)), _mm256_mul_ps(vsl, _mm256_loadu_ps(sw_ptr + 8)),  _mm256_loadu_ps(acc + 8)));
    _mm256_storeu_ps(acc + 16, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(i2)), _mm256_mul_ps(vsl, _mm256_loadu_ps(sw_ptr + 16)), _mm256_loadu_ps(acc + 16)));
    _mm256_storeu_ps(acc + 24, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(i3)), _mm256_mul_ps(vsl, _mm256_loadu_ps(sw_ptr + 24)), _mm256_loadu_ps(acc + 24)));
}

#define BCAST128(PTR) _mm256_broadcastsi128_si256(*(const __m128i*)(PTR))

static void tmac_q2_worker(int tid, int nthreads, void* vctx) {
    (void)tid; (void)nthreads;
    TmacCtx* c = (TmacCtx*)vctx;
    const int N = c->N, M = c->M, ng = c->ng, nblocks = c->nblocks;
    const __m256i m0f   = _mm256_set1_epi8(0x0f);
    const __m256i m00ff = _mm256_set1_epi16(0x00ff);

    for (;;) {
        LONG nb0 = InterlockedExchangeAdd(&c->next_blk, 2);
        if (nb0 >= nblocks) break;
        int nb1 = (int)nb0 + 2;
        if (nb1 > nblocks) nb1 = nblocks;

        for (int nb = (int)nb0; nb < nb1; ++nb) {
            const uint8_t* wb = c->W + (size_t)nb * ng * 512;
            const float*   sb = c->S + (size_t)nb * ng * 32;

            for (int mb = 0; mb < M; mb += 4) {
                int mlen = M - mb;
                if (mlen > 4) mlen = 4;
                float acc[4][32];
                memset(acc, 0, sizeof(acc));

                if (mlen == 4) {
                    const uint8_t* lb0 = c->luts + (size_t)(mb + 0) * ng * 512;
                    const uint8_t* lb1 = c->luts + (size_t)(mb + 1) * ng * 512;
                    const uint8_t* lb2 = c->luts + (size_t)(mb + 2) * ng * 512;
                    const uint8_t* lb3 = c->luts + (size_t)(mb + 3) * ng * 512;
                    const float* sl0 = c->sl + (size_t)(mb + 0) * ng;
                    const float* sl1 = c->sl + (size_t)(mb + 1) * ng;
                    const float* sl2 = c->sl + (size_t)(mb + 2) * ng;
                    const float* sl3 = c->sl + (size_t)(mb + 3) * ng;

                    for (int g = 0; g < ng; ++g) {
                        const uint8_t* wg = wb + (size_t)g * 512;
                        const uint8_t* g0 = lb0 + (size_t)g * 512;
                        const uint8_t* g1 = lb1 + (size_t)g * 512;
                        const uint8_t* g2 = lb2 + (size_t)g * 512;
                        const uint8_t* g3 = lb3 + (size_t)g * 512;

                        __m256i e0 = _mm256_setzero_si256(), o0 = _mm256_setzero_si256();
                        __m256i e1 = _mm256_setzero_si256(), o1 = _mm256_setzero_si256();
                        __m256i e2 = _mm256_setzero_si256(), o2 = _mm256_setzero_si256();
                        __m256i e3 = _mm256_setzero_si256(), o3 = _mm256_setzero_si256();

                        for (int q = 0; q < 16; q += 2) {
                            __m256i b0 = _mm256_loadu_si256((const __m256i*)(wg + q * 32));
                            __m256i b1 = _mm256_loadu_si256((const __m256i*)(wg + (q + 1) * 32));
                            __m256i idx0 = _mm256_and_si256(b0, m0f);
                            __m256i idx1 = _mm256_and_si256(_mm256_srli_epi16(b0, 4), m0f);
                            __m256i idx2 = _mm256_and_si256(b1, m0f);
                            __m256i idx3 = _mm256_and_si256(_mm256_srli_epi16(b1, 4), m0f);
                            int off = (2 * q) * 16;
                            __m256i s;

                            s = _mm256_add_epi8(
                                _mm256_add_epi8(_mm256_shuffle_epi8(BCAST128(g0 + off +  0), idx0),
                                                _mm256_shuffle_epi8(BCAST128(g0 + off + 16), idx1)),
                                _mm256_add_epi8(_mm256_shuffle_epi8(BCAST128(g0 + off + 32), idx2),
                                                _mm256_shuffle_epi8(BCAST128(g0 + off + 48), idx3)));
                            e0 = _mm256_add_epi16(e0, _mm256_and_si256(s, m00ff));
                            o0 = _mm256_add_epi16(o0, _mm256_srli_epi16(s, 8));

                            s = _mm256_add_epi8(
                                _mm256_add_epi8(_mm256_shuffle_epi8(BCAST128(g1 + off +  0), idx0),
                                                _mm256_shuffle_epi8(BCAST128(g1 + off + 16), idx1)),
                                _mm256_add_epi8(_mm256_shuffle_epi8(BCAST128(g1 + off + 32), idx2),
                                                _mm256_shuffle_epi8(BCAST128(g1 + off + 48), idx3)));
                            e1 = _mm256_add_epi16(e1, _mm256_and_si256(s, m00ff));
                            o1 = _mm256_add_epi16(o1, _mm256_srli_epi16(s, 8));

                            s = _mm256_add_epi8(
                                _mm256_add_epi8(_mm256_shuffle_epi8(BCAST128(g2 + off +  0), idx0),
                                                _mm256_shuffle_epi8(BCAST128(g2 + off + 16), idx1)),
                                _mm256_add_epi8(_mm256_shuffle_epi8(BCAST128(g2 + off + 32), idx2),
                                                _mm256_shuffle_epi8(BCAST128(g2 + off + 48), idx3)));
                            e2 = _mm256_add_epi16(e2, _mm256_and_si256(s, m00ff));
                            o2 = _mm256_add_epi16(o2, _mm256_srli_epi16(s, 8));

                            s = _mm256_add_epi8(
                                _mm256_add_epi8(_mm256_shuffle_epi8(BCAST128(g3 + off +  0), idx0),
                                                _mm256_shuffle_epi8(BCAST128(g3 + off + 16), idx1)),
                                _mm256_add_epi8(_mm256_shuffle_epi8(BCAST128(g3 + off + 32), idx2),
                                                _mm256_shuffle_epi8(BCAST128(g3 + off + 48), idx3)));
                            e3 = _mm256_add_epi16(e3, _mm256_and_si256(s, m00ff));
                            o3 = _mm256_add_epi16(o3, _mm256_srli_epi16(s, 8));
                        }
                        const float* swg = sb + (size_t)g * 32;
                        finalize_32ch(e0, o0, swg, sl0[g], acc[0]);
                        finalize_32ch(e1, o1, swg, sl1[g], acc[1]);
                        finalize_32ch(e2, o2, swg, sl2[g], acc[2]);
                        finalize_32ch(e3, o3, swg, sl3[g], acc[3]);
                    }
                } else {
                    for (int mi = 0; mi < mlen; ++mi) {
                        const uint8_t* lbm = c->luts + (size_t)(mb + mi) * ng * 512;
                        const float* slm = c->sl + (size_t)(mb + mi) * ng;
                        for (int g = 0; g < ng; ++g) {
                            const uint8_t* wg = wb + (size_t)g * 512;
                            const uint8_t* gm = lbm + (size_t)g * 512;
                            __m256i ev = _mm256_setzero_si256(), od = _mm256_setzero_si256();
                            for (int q = 0; q < 16; q += 2) {
                                __m256i b0 = _mm256_loadu_si256((const __m256i*)(wg + q * 32));
                                __m256i b1 = _mm256_loadu_si256((const __m256i*)(wg + (q + 1) * 32));
                                __m256i idx0 = _mm256_and_si256(b0, m0f);
                                __m256i idx1 = _mm256_and_si256(_mm256_srli_epi16(b0, 4), m0f);
                                __m256i idx2 = _mm256_and_si256(b1, m0f);
                                __m256i idx3 = _mm256_and_si256(_mm256_srli_epi16(b1, 4), m0f);
                                int off = (2 * q) * 16;
                                __m256i s = _mm256_add_epi8(
                                    _mm256_add_epi8(_mm256_shuffle_epi8(BCAST128(gm + off +  0), idx0),
                                                    _mm256_shuffle_epi8(BCAST128(gm + off + 16), idx1)),
                                    _mm256_add_epi8(_mm256_shuffle_epi8(BCAST128(gm + off + 32), idx2),
                                                    _mm256_shuffle_epi8(BCAST128(gm + off + 48), idx3)));
                                ev = _mm256_add_epi16(ev, _mm256_and_si256(s, m00ff));
                                od = _mm256_add_epi16(od, _mm256_srli_epi16(s, 8));
                            }
                            finalize_32ch(ev, od, sb + (size_t)g * 32, slm[g], acc[mi]);
                        }
                    }
                }
                for (int mi = 0; mi < mlen; ++mi) {
                    memcpy(c->Y + (size_t)(mb + mi) * N + nb * 32, acc[mi], 32 * sizeof(float));
                }
            }
        }
    }
}

__declspec(dllexport) void cpu_gemm_q2_tmac(
    const uint8_t* W, const float* S, const float* X, float* Y, int N, int K, int M)
{
    int ng = K >> 6;
    uint8_t* luts = (uint8_t*)scratch_ensure(&g_sb_luts, (size_t)M * ng * 512);
    float*   sl   = (float*)scratch_ensure(&g_sb_sl,     (size_t)M * ng * sizeof(float));
    build_tmac_luts_q2(X, M, K, luts, sl);
    TmacCtx ctx = { W, S, luts, sl, Y, N, K, M, ng, N >> 5, 0 };
    pool_run(tmac_q2_worker, &ctx);
}

__declspec(dllexport) double cpu_bench_gemm_q2_tmac(
    const uint8_t* W, const float* S, const float* X, float* Y,
    int N, int K, int M, int warmup, int iters)
{
    int ng = K >> 6;
    uint8_t* luts = (uint8_t*)scratch_ensure(&g_sb_luts, (size_t)M * ng * 512);
    float*   sl   = (float*)scratch_ensure(&g_sb_sl,     (size_t)M * ng * sizeof(float));
    for (int i = 0; i < warmup; ++i) {
        build_tmac_luts_q2(X, M, K, luts, sl);
        TmacCtx ctx = { W, S, luts, sl, Y, N, K, M, ng, N >> 5, 0 };
        pool_run(tmac_q2_worker, &ctx);
    }
    double t0 = now_ms();
    for (int i = 0; i < iters; ++i) {
        build_tmac_luts_q2(X, M, K, luts, sl);
        TmacCtx ctx = { W, S, luts, sl, Y, N, K, M, ng, N >> 5, 0 };
        pool_run(tmac_q2_worker, &ctx);
    }
    double t1 = now_ms();
    return (t1 - t0) / (double)iters;
}

/* ============================================================================
 * KERNEL 3: Fused 1-Layer I_cpu FFN Benchmarks & Sub-Stage Profilers
 * ============================================================================ */
typedef struct { float* g; const float* u; size_t n; } SiluCtx;
static void silu_worker(int tid, int nthreads, void* vctx) {
    SiluCtx* c = (SiluCtx*)vctx;
    size_t chunk = (c->n + nthreads - 1) / nthreads;
    size_t i0 = (size_t)tid * chunk;
    size_t i1 = i0 + chunk;
    if (i1 > c->n) i1 = c->n;
    for (size_t i = i0; i < i1; ++i) {
        float x = c->g[i];
        c->g[i] = (x / (1.0f + expf(-x))) * c->u[i];
    }
}

static void silu_mul_par(float* g, const float* u, size_t n) {
    SiluCtx ctx = { g, u, n };
    pool_run(silu_worker, &ctx);
}

__declspec(dllexport) double cpu_profile_ffn_q4(
    const uint8_t* Wg, const float* Sg,
    const uint8_t* Wu, const float* Su,
    const uint8_t* Wd, const float* Sd,
    const float* X, float* Y,
    int H, int Icpu, int M, int warmup, int iters,
    double* out_prep_ms, double* out_gemm_ms, double* out_silu_ms)
{
    int ng_h = H >> 7, ng_i = Icpu >> 7;
    int max_k = (H > Icpu) ? H : Icpu;
    int max_ng = (ng_h > ng_i) ? ng_h : ng_i;
    float*   g      = (float*)scratch_ensure(&g_sb_g,       (size_t)M * Icpu * sizeof(float));
    float*   u      = (float*)scratch_ensure(&g_sb_u,       (size_t)M * Icpu * sizeof(float));
    int8_t*  xq     = (int8_t*)scratch_ensure(&g_sb_xq,     (size_t)M * max_k);
    float*   sx     = (float*)scratch_ensure(&g_sb_sx,      (size_t)M * max_ng * sizeof(float));
    int32_t* xsum   = (int32_t*)scratch_ensure(&g_sb_xsum,  (size_t)M * max_ng * sizeof(int32_t));
    float*   sx_t   = (float*)scratch_ensure(&g_sb_sxt,     (size_t)max_ng * M * sizeof(float));
    int32_t* xsum_t = (int32_t*)scratch_ensure(&g_sb_xsumt, (size_t)max_ng * M * sizeof(int32_t));

    double tp = 0.0, tg = 0.0, ts = 0.0;
    for (int i = 0; i < warmup + iters; ++i) {
        int rec = (i >= warmup);
        double t0 = rec ? now_ms() : 0.0;
        quantize_x_q8_g128_t(X, M, H, xq, sx, xsum, sx_t, xsum_t);
        double t1 = rec ? now_ms() : 0.0;
        Q4Ctx c1 = { Wg, Sg, xq, sx, xsum, sx_t, xsum_t, g, Icpu, H, M, ng_h, (Icpu + 31) >> 5, 0 }; pool_run(q4_worker, &c1);
        Q4Ctx c2 = { Wu, Su, xq, sx, xsum, sx_t, xsum_t, u, Icpu, H, M, ng_h, (Icpu + 31) >> 5, 0 }; pool_run(q4_worker, &c2);
        double t2 = rec ? now_ms() : 0.0;
        silu_mul_par(g, u, (size_t)M * Icpu);
        double t3 = rec ? now_ms() : 0.0;
        quantize_x_q8_g128_t(g, M, Icpu, xq, sx, xsum, sx_t, xsum_t);
        double t4 = rec ? now_ms() : 0.0;
        Q4Ctx c3 = { Wd, Sd, xq, sx, xsum, sx_t, xsum_t, Y, H, Icpu, M, ng_i, (H + 31) >> 5, 0 }; pool_run(q4_worker, &c3);
        double t5 = rec ? now_ms() : 0.0;
        if (rec) { tp += (t1 - t0) + (t4 - t3); tg += (t2 - t1) + (t5 - t4); ts += (t3 - t2); }
    }
    double inv = 1.0 / (double)iters;
    if (out_prep_ms) *out_prep_ms = tp * inv;
    if (out_gemm_ms) *out_gemm_ms = tg * inv;
    if (out_silu_ms) *out_silu_ms = ts * inv;
    return (tp + tg + ts) * inv;
}

__declspec(dllexport) double cpu_bench_ffn_q4(
    const uint8_t* Wg, const float* Sg,
    const uint8_t* Wu, const float* Su,
    const uint8_t* Wd, const float* Sd,
    const float* X, float* Y,
    int H, int Icpu, int M, int warmup, int iters)
{
    return cpu_profile_ffn_q4(Wg, Sg, Wu, Su, Wd, Sd, X, Y, H, Icpu, M, warmup, iters, NULL, NULL, NULL);
}

__declspec(dllexport) double cpu_profile_ffn_q2_tmac(
    const uint8_t* Wg, const float* Sg,
    const uint8_t* Wu, const float* Su,
    const uint8_t* Wd, const float* Sd,
    const float* X, float* Y,
    int H, int Icpu, int M, int warmup, int iters,
    double* out_prep_ms, double* out_gemm_ms, double* out_silu_ms)
{
    int ng_h = H >> 6, ng_i = Icpu >> 6;
    int max_ng = (ng_h > ng_i) ? ng_h : ng_i;
    float*   xh   = (float*)scratch_ensure(&g_sb_xh,     (size_t)M * H * sizeof(float));
    float*   g    = (float*)scratch_ensure(&g_sb_g,      (size_t)M * Icpu * sizeof(float));
    float*   u    = (float*)scratch_ensure(&g_sb_u,      (size_t)M * Icpu * sizeof(float));
    uint8_t* luts = (uint8_t*)scratch_ensure(&g_sb_luts, (size_t)M * max_ng * 512);
    float*   sl   = (float*)scratch_ensure(&g_sb_sl,     (size_t)M * max_ng * sizeof(float));

    double tp = 0.0, tg = 0.0, ts = 0.0;
    for (int i = 0; i < warmup + iters; ++i) {
        int rec = (i >= warmup);
        double t0 = rec ? now_ms() : 0.0;
        memcpy(xh, X, (size_t)M * H * sizeof(float));
        fwht256_batch(xh, M, H);
        build_tmac_luts_q2(xh, M, H, luts, sl);
        double t1 = rec ? now_ms() : 0.0;
        TmacCtx c1 = { Wg, Sg, luts, sl, g, Icpu, H, M, ng_h, Icpu >> 5, 0 }; pool_run(tmac_q2_worker, &c1);
        TmacCtx c2 = { Wu, Su, luts, sl, u, Icpu, H, M, ng_h, Icpu >> 5, 0 }; pool_run(tmac_q2_worker, &c2);
        double t2 = rec ? now_ms() : 0.0;
        silu_mul_par(g, u, (size_t)M * Icpu);
        double t3 = rec ? now_ms() : 0.0;
        fwht256_batch(g, M, Icpu);
        build_tmac_luts_q2(g, M, Icpu, luts, sl);
        double t4 = rec ? now_ms() : 0.0;
        TmacCtx c3 = { Wd, Sd, luts, sl, Y, H, Icpu, M, ng_i, H >> 5, 0 }; pool_run(tmac_q2_worker, &c3);
        double t5 = rec ? now_ms() : 0.0;
        fwht256_batch(Y, M, H);
        double t6 = rec ? now_ms() : 0.0;
        if (rec) { tp += (t1 - t0) + (t4 - t3) + (t6 - t5); tg += (t2 - t1) + (t5 - t4); ts += (t3 - t2); }
    }
    double inv = 1.0 / (double)iters;
    if (out_prep_ms) *out_prep_ms = tp * inv;
    if (out_gemm_ms) *out_gemm_ms = tg * inv;
    if (out_silu_ms) *out_silu_ms = ts * inv;
    return (tp + tg + ts) * inv;
}

__declspec(dllexport) double cpu_bench_ffn_q2_tmac(
    const uint8_t* Wg, const float* Sg,
    const uint8_t* Wu, const float* Su,
    const uint8_t* Wd, const float* Sd,
    const float* X, float* Y,
    int H, int Icpu, int M, int warmup, int iters)
{
    return cpu_profile_ffn_q2_tmac(Wg, Sg, Wu, Su, Wd, Sd, X, Y, H, Icpu, M, warmup, iters, NULL, NULL, NULL);
}

/* Contiguous sparse Q2 capsule worker (kept identical for Suite A/B parity) */
typedef struct {
    const uint8_t* capsules;
    const int32_t* active_idx;
    const float* xh;
    const float* gate_out;
    float* Y_partials;
    int H, Icpu, M, k_act, ng, cap_bytes;
} CapCtx;

static void capsule_worker(int tid, int nthreads, void* vctx) {
    CapCtx* c = (CapCtx*)vctx;
    const int H = c->H, Icpu = c->Icpu, M = c->M, ng = c->ng;
    const int qbytes = H >> 2, sbytes = ng * (int)sizeof(float);
    float* yp = c->Y_partials + (size_t)tid * M * H;
    memset(yp, 0, (size_t)M * H * sizeof(float));

    const __m256i m3 = _mm256_set1_epi32(3);
    const __m256i shifts = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
    const __m256 two = _mm256_set1_ps(2.0f);
    const __m256 three = _mm256_set1_ps(3.0f);

    for (int i = tid; i < c->k_act; i += nthreads) {
        int j = c->active_idx[i];
        const uint8_t* cap = c->capsules + (size_t)j * c->cap_bytes;
        const uint8_t* up_q = cap;
        const float*   up_s = (const float*)(cap + qbytes);
        const uint8_t* dn_q = cap + qbytes + sbytes;
        const float*   dn_s = (const float*)(cap + qbytes + sbytes + qbytes);

        float u_acc[16] = {0};
        for (int g = 0; g < ng; ++g) {
            const uint8_t* wg = up_q + (g << 4);
            __m256 gs[16];
            for (int m = 0; m < M; ++m) gs[m] = _mm256_setzero_ps();
            for (int q = 0; q < 2; ++q) {
                uint64_t pk64; memcpy(&pk64, wg + q * 8, 8);
                int k0 = (g << 6) + q * 32;
                for (int cc = 0; cc < 4; ++cc) {
                    uint32_t w16 = (uint32_t)((pk64 >> (cc * 16)) & 0xFFFFu);
                    __m256i codes = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int)w16), shifts), m3);
                    __m256 wf = _mm256_sub_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(codes), two), three);
                    int ko = k0 + cc * 8;
                    for (int m = 0; m < M; ++m) gs[m] = _mm256_fmadd_ps(wf, _mm256_loadu_ps(c->xh + (size_t)m * H + ko), gs[m]);
                }
            }
            float sc = up_s[g];
            for (int m = 0; m < M; ++m) u_acc[m] += hsum_f32_avx2(gs[m]) * sc;
        }
        float z[16];
        for (int m = 0; m < M; ++m) {
            float gv = c->gate_out[(size_t)m * Icpu + j];
            z[m] = (gv / (1.0f + expf(-gv))) * u_acc[m];
        }
        for (int g = 0; g < ng; ++g) {
            const uint8_t* wg = dn_q + (g << 4);
            float dsc = dn_s[g];
            __m256 zs[16];
            for (int m = 0; m < M; ++m) zs[m] = _mm256_set1_ps(z[m] * dsc);
            for (int q = 0; q < 2; ++q) {
                uint64_t pk64; memcpy(&pk64, wg + q * 8, 8);
                int k0 = (g << 6) + q * 32;
                for (int cc = 0; cc < 4; ++cc) {
                    uint32_t w16 = (uint32_t)((pk64 >> (cc * 16)) & 0xFFFFu);
                    __m256i codes = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int)w16), shifts), m3);
                    __m256 wf = _mm256_sub_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(codes), two), three);
                    int ko = k0 + cc * 8;
                    for (int m = 0; m < M; ++m) {
                        float* dst = yp + (size_t)m * H + ko;
                        _mm256_storeu_ps(dst, _mm256_fmadd_ps(wf, zs[m], _mm256_loadu_ps(dst)));
                    }
                }
            }
        }
    }
}

__declspec(dllexport) double cpu_bench_ffn_q2_screened(
    const uint8_t* Wg_tmac, const float* Sg_tmac,
    const uint8_t* capsules, const int32_t* active_idx,
    const float* X, float* Y,
    int H, int Icpu, int M, int k_act, int warmup, int iters)
{
    int nt = (g_pool.n_threads > 0) ? g_pool.n_threads : 1;
    int ng = H >> 6, qbytes = H >> 2, sbytes = ng * (int)sizeof(float);
    int cap_bytes = 2 * (qbytes + sbytes);
    float* xh = (float*)_mm_malloc((size_t)M * H * sizeof(float), 32);
    float* g  = (float*)_mm_malloc((size_t)M * Icpu * sizeof(float), 32);
    float* yp = (float*)_mm_malloc((size_t)nt * M * H * sizeof(float), 32);
    uint8_t* luts = (uint8_t*)_mm_malloc((size_t)M * ng * 512, 32);
    float*   sl   = (float*)_mm_malloc((size_t)M * ng * sizeof(float), 32);

    for (int it = 0; it < warmup; ++it) {
        memcpy(xh, X, (size_t)M * H * sizeof(float));
        fwht256_batch(xh, M, H);
        build_tmac_luts_q2(xh, M, H, luts, sl);
        TmacCtx cg = { Wg_tmac, Sg_tmac, luts, sl, g, Icpu, H, M, ng, Icpu >> 5, 0 }; pool_run(tmac_q2_worker, &cg);
        CapCtx ctx = { capsules, active_idx, xh, g, yp, H, Icpu, M, k_act, ng, cap_bytes };
        pool_run(capsule_worker, &ctx);
        memcpy(Y, yp, (size_t)M * H * sizeof(float));
        for (int t = 1; t < nt; ++t) {
            const float* src = yp + (size_t)t * M * H;
            for (size_t k = 0; k < (size_t)M * H; ++k) Y[k] += src[k];
        }
        fwht256_batch(Y, M, H);
    }
    double t0 = now_ms();
    for (int it = 0; it < iters; ++it) {
        memcpy(xh, X, (size_t)M * H * sizeof(float));
        fwht256_batch(xh, M, H);
        build_tmac_luts_q2(xh, M, H, luts, sl);
        TmacCtx cg = { Wg_tmac, Sg_tmac, luts, sl, g, Icpu, H, M, ng, Icpu >> 5, 0 }; pool_run(tmac_q2_worker, &cg);
        CapCtx ctx = { capsules, active_idx, xh, g, yp, H, Icpu, M, k_act, ng, cap_bytes };
        pool_run(capsule_worker, &ctx);
        memcpy(Y, yp, (size_t)M * H * sizeof(float));
        for (int t = 1; t < nt; ++t) {
            const float* src = yp + (size_t)t * M * H;
            for (size_t k = 0; k < (size_t)M * H; ++k) Y[k] += src[k];
        }
        fwht256_batch(Y, M, H);
    }
    double t1 = now_ms();
    _mm_free(xh); _mm_free(g); _mm_free(yp); _mm_free(luts); _mm_free(sl);
    return (t1 - t0) / (double)iters;
}
