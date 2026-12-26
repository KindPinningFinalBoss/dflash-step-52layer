/*
 * Native Polaris (gfx803) OpenCL INT4-g128 Wavefront-64 Coalesced GEMV/GEMM.
 *
 * Dynamically loads OpenCL.dll at runtime -- zero external OpenCL SDK headers required.
 *
 * Weight format for W [N, K] (N % 64 == 0, K % 128 == 0):
 *   Symmetric signed 4-bit q in [-8, 7], stored as unsigned nibble u = q + 8 in [0, 15].
 *   Packed layout: W_packed [N/64, K/128, 16, 64] uint32_t.
 *     Each uint32 packs 8 consecutive K nibbles (j=0..7 at bit shift j*4) for lane l = n % 64.
 *   Scale layout:  S_half   [N/64, K/128, 64] uint16_t (IEEE FP16 scale per row per 128-group).
 *   Every wavefront-64 load across l=0..63 is a contiguous 256-byte GDDR5 burst.
 */
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---- Minimal OpenCL 1.2/2.0 ABI declarations ---- */
typedef int32_t  cl_int;
typedef uint32_t cl_uint;
typedef uint64_t cl_ulong;
typedef uint64_t cl_bitfield;
typedef cl_uint  cl_bool;
typedef cl_bitfield cl_device_type;
typedef cl_bitfield cl_mem_flags;
typedef cl_bitfield cl_command_queue_properties;
typedef cl_uint  cl_platform_info;
typedef cl_uint  cl_device_info;
typedef cl_uint  cl_program_build_info;
typedef cl_uint  cl_profiling_info;
typedef intptr_t cl_context_properties;

typedef void* cl_platform_id;
typedef void* cl_device_id;
typedef void* cl_context;
typedef void* cl_command_queue;
typedef void* cl_mem;
typedef void* cl_program;
typedef void* cl_kernel;
typedef void* cl_event;

#define CL_SUCCESS                      0
#define CL_DEVICE_TYPE_GPU              (1ULL << 2)
#define CL_DEVICE_TYPE_ALL              0xFFFFFFFFULL
#define CL_PLATFORM_NAME                0x0902
#define CL_DEVICE_MAX_COMPUTE_UNITS     0x1002
#define CL_DEVICE_MAX_CLOCK_FREQUENCY   0x100C
#define CL_DEVICE_MAX_MEM_ALLOC_SIZE    0x1010
#define CL_DEVICE_GLOBAL_MEM_SIZE       0x101F
#define CL_DEVICE_LOCAL_MEM_SIZE        0x1023
#define CL_DEVICE_NAME                  0x102B
#define CL_DEVICE_VERSION               0x102F
#define CL_QUEUE_PROFILING_ENABLE       (1ULL << 1)
#define CL_MEM_READ_WRITE               (1ULL << 0)
#define CL_MEM_WRITE_ONLY               (1ULL << 1)
#define CL_MEM_READ_ONLY                (1ULL << 2)
#define CL_PROGRAM_BUILD_LOG            0x1183
#define CL_PROFILING_COMMAND_START      0x1282
#define CL_PROFILING_COMMAND_END        0x1283

#define CL_CALL __stdcall

typedef cl_int (CL_CALL *pfn_clGetPlatformIDs)(cl_uint, cl_platform_id*, cl_uint*);
typedef cl_int (CL_CALL *pfn_clGetPlatformInfo)(cl_platform_id, cl_platform_info, size_t, void*, size_t*);
typedef cl_int (CL_CALL *pfn_clGetDeviceIDs)(cl_platform_id, cl_device_type, cl_uint, cl_device_id*, cl_uint*);
typedef cl_int (CL_CALL *pfn_clGetDeviceInfo)(cl_device_id, cl_device_info, size_t, void*, size_t*);
typedef cl_context (CL_CALL *pfn_clCreateContext)(const cl_context_properties*, cl_uint, const cl_device_id*, void (CL_CALL *)(const char*, const void*, size_t, void*), void*, cl_int*);
typedef cl_int (CL_CALL *pfn_clReleaseContext)(cl_context);
typedef cl_command_queue (CL_CALL *pfn_clCreateCommandQueue)(cl_context, cl_device_id, cl_command_queue_properties, cl_int*);
typedef cl_int (CL_CALL *pfn_clReleaseCommandQueue)(cl_command_queue);
typedef cl_mem (CL_CALL *pfn_clCreateBuffer)(cl_context, cl_mem_flags, size_t, void*, cl_int*);
typedef cl_int (CL_CALL *pfn_clReleaseMemObject)(cl_mem);
typedef cl_int (CL_CALL *pfn_clEnqueueWriteBuffer)(cl_command_queue, cl_mem, cl_bool, size_t, size_t, const void*, cl_uint, const cl_event*, cl_event*);
typedef cl_int (CL_CALL *pfn_clEnqueueReadBuffer)(cl_command_queue, cl_mem, cl_bool, size_t, size_t, void*, cl_uint, const cl_event*, cl_event*);
typedef cl_program (CL_CALL *pfn_clCreateProgramWithSource)(cl_context, cl_uint, const char**, const size_t*, cl_int*);
typedef cl_int (CL_CALL *pfn_clBuildProgram)(cl_program, cl_uint, const cl_device_id*, const char*, void (CL_CALL *)(cl_program, void*), void*);
typedef cl_int (CL_CALL *pfn_clGetProgramBuildInfo)(cl_program, cl_device_id, cl_program_build_info, size_t, void*, size_t*);
typedef cl_int (CL_CALL *pfn_clReleaseProgram)(cl_program);
typedef cl_kernel (CL_CALL *pfn_clCreateKernel)(cl_program, const char*, cl_int*);
typedef cl_int (CL_CALL *pfn_clReleaseKernel)(cl_kernel);
typedef cl_int (CL_CALL *pfn_clSetKernelArg)(cl_kernel, cl_uint, size_t, const void*);
typedef cl_int (CL_CALL *pfn_clEnqueueNDRangeKernel)(cl_command_queue, cl_kernel, cl_uint, const size_t*, const size_t*, const size_t*, cl_uint, const cl_event*, cl_event*);
typedef cl_int (CL_CALL *pfn_clFinish)(cl_command_queue);
typedef cl_int (CL_CALL *pfn_clWaitForEvents)(cl_uint, const cl_event*);
typedef cl_int (CL_CALL *pfn_clGetEventProfilingInfo)(cl_event, cl_profiling_info, size_t, void*, size_t*);
typedef cl_int (CL_CALL *pfn_clReleaseEvent)(cl_event);

typedef struct {
    HMODULE dll;
    pfn_clGetPlatformIDs           clGetPlatformIDs;
    pfn_clGetPlatformInfo          clGetPlatformInfo;
    pfn_clGetDeviceIDs             clGetDeviceIDs;
    pfn_clGetDeviceInfo            clGetDeviceInfo;
    pfn_clCreateContext            clCreateContext;
    pfn_clReleaseContext           clReleaseContext;
    pfn_clCreateCommandQueue       clCreateCommandQueue;
    pfn_clReleaseCommandQueue      clReleaseCommandQueue;
    pfn_clCreateBuffer             clCreateBuffer;
    pfn_clReleaseMemObject         clReleaseMemObject;
    pfn_clEnqueueWriteBuffer       clEnqueueWriteBuffer;
    pfn_clEnqueueReadBuffer        clEnqueueReadBuffer;
    pfn_clCreateProgramWithSource  clCreateProgramWithSource;
    pfn_clBuildProgram             clBuildProgram;
    pfn_clGetProgramBuildInfo      clGetProgramBuildInfo;
    pfn_clReleaseProgram           clReleaseProgram;
    pfn_clCreateKernel             clCreateKernel;
    pfn_clReleaseKernel            clReleaseKernel;
    pfn_clSetKernelArg             clSetKernelArg;
    pfn_clEnqueueNDRangeKernel     clEnqueueNDRangeKernel;
    pfn_clFinish                   clFinish;
    pfn_clWaitForEvents            clWaitForEvents;
    pfn_clGetEventProfilingInfo    clGetEventProfilingInfo;
    pfn_clReleaseEvent             clReleaseEvent;
} OclApi;

static OclApi g_api;
static cl_platform_id   g_plat = NULL;
static cl_device_id     g_dev  = NULL;
static cl_context       g_ctx  = NULL;
static cl_command_queue g_q    = NULL;
static cl_program       g_prog = NULL;
static cl_kernel        g_k_m1       = NULL;
static cl_kernel        g_k_m1_ks    = NULL;
static cl_kernel        g_k_m16      = NULL;
static cl_kernel        g_k_m16_ks   = NULL;
static cl_kernel        g_k_m16_fast = NULL;
static cl_kernel        g_k_mt8_nr2  = NULL;
static char             g_err[8192];
static char             g_dev_info[512];
static int              g_inited = 0;

static void set_err(const char* msg, cl_int rc) {
    if (rc != 0)
        snprintf(g_err, sizeof(g_err), "%s (rc=%d)", msg, (int)rc);
    else
        snprintf(g_err, sizeof(g_err), "%s", msg);
}

static int load_api(void) {
    if (g_api.dll) return 0;
    g_api.dll = LoadLibraryA("OpenCL.dll");
    if (!g_api.dll) { set_err("Failed to load OpenCL.dll", 0); return -1; }
#define LOAD(fn) do { \
    g_api.fn = (pfn_##fn)GetProcAddress(g_api.dll, #fn); \
    if (!g_api.fn) { set_err("Missing symbol: " #fn, 0); return -2; } \
} while (0)
    LOAD(clGetPlatformIDs);
    LOAD(clGetPlatformInfo);
    LOAD(clGetDeviceIDs);
    LOAD(clGetDeviceInfo);
    LOAD(clCreateContext);
    LOAD(clReleaseContext);
    LOAD(clCreateCommandQueue);
    LOAD(clReleaseCommandQueue);
    LOAD(clCreateBuffer);
    LOAD(clReleaseMemObject);
    LOAD(clEnqueueWriteBuffer);
    LOAD(clEnqueueReadBuffer);
    LOAD(clCreateProgramWithSource);
    LOAD(clBuildProgram);
    LOAD(clGetProgramBuildInfo);
    LOAD(clReleaseProgram);
    LOAD(clCreateKernel);
    LOAD(clReleaseKernel);
    LOAD(clSetKernelArg);
    LOAD(clEnqueueNDRangeKernel);
    LOAD(clFinish);
    LOAD(clWaitForEvents);
    LOAD(clGetEventProfilingInfo);
    LOAD(clReleaseEvent);
#undef LOAD
    return 0;
}

static const char* k_opencl_src =
"#pragma OPENCL EXTENSION cl_khr_fp16 : enable\n"
"\n"
"/* 1 wavefront (64 threads) per 64 output rows, M=1 */\n"
"__kernel __attribute__((reqd_work_group_size(64, 1, 1)))\n"
"void gemv_q4_g128_m1(\n"
"    __global const uint*   __restrict__ W,\n"
"    __global const ushort* __restrict__ S,\n"
"    __global const float*  __restrict__ X,\n"
"    __global float*        __restrict__ Y,\n"
"    const int N, const int K, const int M)\n"
"{\n"
"    const int lid = get_local_id(0);\n"
"    const int nb  = get_group_id(0);\n"
"    const int ng  = K >> 7;\n"
"    __local float lx[128];\n"
"    float acc = 0.0f;\n"
"    const long base_nb = (long)nb * (long)ng;\n"
"\n"
"    for (int g = 0; g < ng; ++g) {\n"
"        const int kg = g << 7;\n"
"        lx[lid]      = X[kg + lid];\n"
"        lx[lid + 64] = X[kg + lid + 64];\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"\n"
"        const long wg_off = (base_nb + g) * 1024L + lid;\n"
"        const float scale = vload_half((base_nb + g) * 64L + lid, (const __global half*)S);\n"
"        float gacc = 0.0f;\n"
"        #pragma unroll\n"
"        for (int i = 0; i < 16; ++i) {\n"
"            const uint pk = W[wg_off + (i << 6)];\n"
"            const int ko = i << 3;\n"
"            gacc = mad((float)((int)( pk        & 15u) - 8), lx[ko + 0], gacc);\n"
"            gacc = mad((float)((int)((pk >>  4) & 15u) - 8), lx[ko + 1], gacc);\n"
"            gacc = mad((float)((int)((pk >>  8) & 15u) - 8), lx[ko + 2], gacc);\n"
"            gacc = mad((float)((int)((pk >> 12) & 15u) - 8), lx[ko + 3], gacc);\n"
"            gacc = mad((float)((int)((pk >> 16) & 15u) - 8), lx[ko + 4], gacc);\n"
"            gacc = mad((float)((int)((pk >> 20) & 15u) - 8), lx[ko + 5], gacc);\n"
"            gacc = mad((float)((int)((pk >> 24) & 15u) - 8), lx[ko + 6], gacc);\n"
"            gacc = mad((float)((int)((pk >> 28) & 15u) - 8), lx[ko + 7], gacc);\n"
"        }\n"
"        acc = mad(gacc, scale, acc);\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"    }\n"
"    const int n = (nb << 6) + lid;\n"
"    if (n < N) Y[n] = acc;\n"
"}\n"
"\n"
"/* 4 wavefronts (256 threads) per 64 output rows, K-split inside WG, M=1 */\n"
"__kernel __attribute__((reqd_work_group_size(256, 1, 1)))\n"
"void gemv_q4_g128_m1_ks(\n"
"    __global const uint*   __restrict__ W,\n"
"    __global const ushort* __restrict__ S,\n"
"    __global const float*  __restrict__ X,\n"
"    __global float*        __restrict__ Y,\n"
"    const int N, const int K, const int M)\n"
"{\n"
"    const int tid = get_local_id(0);\n"
"    const int wid = tid >> 6;\n"
"    const int lid = tid & 63;\n"
"    const int nb  = get_group_id(0);\n"
"    const int ng  = K >> 7;\n"
"    __local float lx[128];\n"
"    __local float lred[4][64];\n"
"    float acc = 0.0f;\n"
"    const long base_nb = (long)nb * (long)ng;\n"
"    const int i0 = wid << 2;\n"
"\n"
"    for (int g = 0; g < ng; ++g) {\n"
"        if (tid < 128) lx[tid] = X[(g << 7) + tid];\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"\n"
"        const long wg_off = (base_nb + g) * 1024L + lid;\n"
"        const float scale = vload_half((base_nb + g) * 64L + lid, (const __global half*)S);\n"
"        float gacc = 0.0f;\n"
"        #pragma unroll\n"
"        for (int ii = 0; ii < 4; ++ii) {\n"
"            const int i = i0 + ii;\n"
"            const uint pk = W[wg_off + (i << 6)];\n"
"            const int ko = i << 3;\n"
"            gacc = mad((float)((int)( pk        & 15u) - 8), lx[ko + 0], gacc);\n"
"            gacc = mad((float)((int)((pk >>  4) & 15u) - 8), lx[ko + 1], gacc);\n"
"            gacc = mad((float)((int)((pk >>  8) & 15u) - 8), lx[ko + 2], gacc);\n"
"            gacc = mad((float)((int)((pk >> 12) & 15u) - 8), lx[ko + 3], gacc);\n"
"            gacc = mad((float)((int)((pk >> 16) & 15u) - 8), lx[ko + 4], gacc);\n"
"            gacc = mad((float)((int)((pk >> 20) & 15u) - 8), lx[ko + 5], gacc);\n"
"            gacc = mad((float)((int)((pk >> 24) & 15u) - 8), lx[ko + 6], gacc);\n"
"            gacc = mad((float)((int)((pk >> 28) & 15u) - 8), lx[ko + 7], gacc);\n"
"        }\n"
"        acc = mad(gacc, scale, acc);\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"    }\n"
"    lred[wid][lid] = acc;\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    if (wid == 0) {\n"
"        const int n = (nb << 6) + lid;\n"
"        if (n < N) Y[n] = lred[0][lid] + lred[1][lid] + lred[2][lid] + lred[3][lid];\n"
"    }\n"
"}\n"
"\n"
"/* Fast exact (float)(u - 8) for u in 0..15: 2 VALU ops, zero int->float convert */\n"
"#define NIB_TO_F32(pk, sh) (as_float(0x4B000000u | (((pk) >> (sh)) & 15u)) - 8388616.0f)\n"
"\n"
"/* Variant 2: 2D-grid M_tile=4 x N_tile=1 (64 rows/WG, 1 wave, v_mad_f32 full-rate, NO outer unroll) */\n"
"__kernel __attribute__((reqd_work_group_size(64, 1, 1)))\n"
"void gemm_q4_g128_mt4(\n"
"    __global const uint*   __restrict__ W,\n"
"    __global const ushort* __restrict__ S,\n"
"    __global const float*  __restrict__ X,\n"
"    __global float*        __restrict__ Y,\n"
"    const int N, const int K, const int M)\n"
"{\n"
"    const int lid = get_local_id(0);\n"
"    const int nb  = get_group_id(0);\n"
"    const int m0  = get_group_id(1) << 2;\n"
"    const int ng  = K >> 7;\n"
"    __local float4 lx[128];\n"
"    float4 acc = (float4)(0.0f);\n"
"    const long base_nb = (long)nb * (long)ng;\n"
"    const int m0v = (m0+0)<M ? (m0+0) : (M-1);\n"
"    const int m1v = (m0+1)<M ? (m0+1) : (M-1);\n"
"    const int m2v = (m0+2)<M ? (m0+2) : (M-1);\n"
"    const int m3v = (m0+3)<M ? (m0+3) : (M-1);\n"
"\n"
"    for (int g = 0; g < ng; ++g) {\n"
"        const int kg = g << 7;\n"
"        lx[lid]      = (float4)(X[m0v*K+kg+lid],    X[m1v*K+kg+lid],    X[m2v*K+kg+lid],    X[m3v*K+kg+lid]);\n"
"        lx[lid + 64] = (float4)(X[m0v*K+kg+lid+64], X[m1v*K+kg+lid+64], X[m2v*K+kg+lid+64], X[m3v*K+kg+lid+64]);\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"\n"
"        const long wg_off = (base_nb + g) * 1024L + lid;\n"
"        const float scale = vload_half((base_nb + g) * 64L + lid, (const __global half*)S);\n"
"        float4 gacc = (float4)(0.0f);\n"
"        for (int i = 0; i < 16; ++i) {\n"
"            const uint pk = W[wg_off + (i << 6)];\n"
"            const int ko = i << 3;\n"
"            #pragma unroll\n"
"            for (int j = 0; j < 8; ++j) {\n"
"                gacc = mad((float4)(NIB_TO_F32(pk, j << 2)), lx[ko + j], gacc);\n"
"            }\n"
"        }\n"
"        acc = mad(gacc, (float4)(scale), acc);\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"    }\n"
"    const int n = (nb << 6) + lid;\n"
"    if (n < N) {\n"
"        if (m0+0 < M) Y[(m0+0)*N + n] = acc.x;\n"
"        if (m0+1 < M) Y[(m0+1)*N + n] = acc.y;\n"
"        if (m0+2 < M) Y[(m0+2)*N + n] = acc.z;\n"
"        if (m0+3 < M) Y[(m0+3)*N + n] = acc.w;\n"
"    }\n"
"}\n"
"\n"
"/* Variant 3: 2D-grid M_tile=4 K-split (64 rows/WG, 4 waves, v_mad_f32 full-rate) */\n"
"__kernel __attribute__((reqd_work_group_size(256, 1, 1)))\n"
"void gemm_q4_g128_mt4_ks(\n"
"    __global const uint*   __restrict__ W,\n"
"    __global const ushort* __restrict__ S,\n"
"    __global const float*  __restrict__ X,\n"
"    __global float*        __restrict__ Y,\n"
"    const int N, const int K, const int M)\n"
"{\n"
"    const int tid = get_local_id(0);\n"
"    const int wid = tid >> 6;\n"
"    const int lid = tid & 63;\n"
"    const int nb  = get_group_id(0);\n"
"    const int m0  = get_group_id(1) << 2;\n"
"    const int ng  = K >> 7;\n"
"    __local float4 lx[128];\n"
"    __local float4 lred[4][64];\n"
"    float4 acc = (float4)(0.0f);\n"
"    const long base_nb = (long)nb * (long)ng;\n"
"    const int i0 = wid << 2;\n"
"    const int m0v = (m0+0)<M ? (m0+0) : (M-1);\n"
"    const int m1v = (m0+1)<M ? (m0+1) : (M-1);\n"
"    const int m2v = (m0+2)<M ? (m0+2) : (M-1);\n"
"    const int m3v = (m0+3)<M ? (m0+3) : (M-1);\n"
"\n"
"    for (int g = 0; g < ng; ++g) {\n"
"        if (tid < 128) {\n"
"            const int kg = (g << 7) + tid;\n"
"            lx[tid] = (float4)(X[m0v*K+kg], X[m1v*K+kg], X[m2v*K+kg], X[m3v*K+kg]);\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"\n"
"        const long wg_off = (base_nb + g) * 1024L + lid;\n"
"        const float scale = vload_half((base_nb + g) * 64L + lid, (const __global half*)S);\n"
"        float4 gacc = (float4)(0.0f);\n"
"        for (int ii = 0; ii < 4; ++ii) {\n"
"            const int i = i0 + ii;\n"
"            const uint pk = W[wg_off + (i << 6)];\n"
"            const int ko = i << 3;\n"
"            #pragma unroll\n"
"            for (int j = 0; j < 8; ++j) {\n"
"                gacc = mad((float4)(NIB_TO_F32(pk, j << 2)), lx[ko + j], gacc);\n"
"            }\n"
"        }\n"
"        acc = mad(gacc, (float4)(scale), acc);\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"    }\n"
"    lred[wid][lid] = acc;\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    if (wid == 0) {\n"
"        const int n = (nb << 6) + lid;\n"
"        if (n < N) {\n"
"            float4 sum = lred[0][lid] + lred[1][lid] + lred[2][lid] + lred[3][lid];\n"
"            if (m0+0 < M) Y[(m0+0)*N + n] = sum.x;\n"
"            if (m0+1 < M) Y[(m0+1)*N + n] = sum.y;\n"
"            if (m0+2 < M) Y[(m0+2)*N + n] = sum.z;\n"
"            if (m0+3 < M) Y[(m0+3)*N + n] = sum.w;\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"/* Variant 4: 2D-grid M_tile=8 x N_tile=1 (64 rows/WG, 1 wave, reads W only 2x for M=16, v_mad_f32) */\n"
"__kernel __attribute__((reqd_work_group_size(64, 1, 1)))\n"
"void gemm_q4_g128_mt8(\n"
"    __global const uint*   __restrict__ W,\n"
"    __global const ushort* __restrict__ S,\n"
"    __global const float*  __restrict__ X,\n"
"    __global float*        __restrict__ Y,\n"
"    const int N, const int K, const int M)\n"
"{\n"
"    const int lid = get_local_id(0);\n"
"    const int nb  = get_group_id(0);\n"
"    const int m0  = get_group_id(1) << 3;\n"
"    const int ng  = K >> 7;\n"
"    __local float4 lx0[128];\n"
"    __local float4 lx1[128];\n"
"    float4 acc0 = (float4)(0.0f), acc1 = (float4)(0.0f);\n"
"    const long base_nb = (long)nb * (long)ng;\n"
"    const int mv0=(m0+0)<M?(m0+0):(M-1), mv1=(m0+1)<M?(m0+1):(M-1), mv2=(m0+2)<M?(m0+2):(M-1), mv3=(m0+3)<M?(m0+3):(M-1);\n"
"    const int mv4=(m0+4)<M?(m0+4):(M-1), mv5=(m0+5)<M?(m0+5):(M-1), mv6=(m0+6)<M?(m0+6):(M-1), mv7=(m0+7)<M?(m0+7):(M-1);\n"
"\n"
"    for (int g = 0; g < ng; ++g) {\n"
"        const int kg = g << 7;\n"
"        const int k0 = kg + lid, k1 = k0 + 64;\n"
"        lx0[lid]      = (float4)(X[mv0*K+k0], X[mv1*K+k0], X[mv2*K+k0], X[mv3*K+k0]);\n"
"        lx0[lid + 64] = (float4)(X[mv0*K+k1], X[mv1*K+k1], X[mv2*K+k1], X[mv3*K+k1]);\n"
"        lx1[lid]      = (float4)(X[mv4*K+k0], X[mv5*K+k0], X[mv6*K+k0], X[mv7*K+k0]);\n"
"        lx1[lid + 64] = (float4)(X[mv4*K+k1], X[mv5*K+k1], X[mv6*K+k1], X[mv7*K+k1]);\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"\n"
"        const long wg_off = (base_nb + g) * 1024L + lid;\n"
"        const float scale = vload_half((base_nb + g) * 64L + lid, (const __global half*)S);\n"
"        float4 g0 = (float4)(0.0f), g1 = (float4)(0.0f);\n"
"        for (int i = 0; i < 16; ++i) {\n"
"            const uint pk = W[wg_off + (i << 6)];\n"
"            const int ko = i << 3;\n"
"            #pragma unroll\n"
"            for (int j = 0; j < 8; ++j) {\n"
"                const float wf = NIB_TO_F32(pk, j << 2);\n"
"                g0 = mad((float4)(wf), lx0[ko + j], g0);\n"
"                g1 = mad((float4)(wf), lx1[ko + j], g1);\n"
"            }\n"
"        }\n"
"        acc0 = mad(g0, (float4)(scale), acc0);\n"
"        acc1 = mad(g1, (float4)(scale), acc1);\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"    }\n"
"    const int n = (nb << 6) + lid;\n"
"    if (n < N) {\n"
"        if (m0+0<M) Y[(m0+0)*N+n]=acc0.x; if (m0+1<M) Y[(m0+1)*N+n]=acc0.y; if (m0+2<M) Y[(m0+2)*N+n]=acc0.z; if (m0+3<M) Y[(m0+3)*N+n]=acc0.w;\n"
"        if (m0+4<M) Y[(m0+4)*N+n]=acc1.x; if (m0+5<M) Y[(m0+5)*N+n]=acc1.y; if (m0+6<M) Y[(m0+6)*N+n]=acc1.z; if (m0+7<M) Y[(m0+7)*N+n]=acc1.w;\n"
"    }\n"
"}\n"
"\n"
"/* Variant 5: 2D-grid M_tile=8 x N_tile=2 (128 rows/WG, v_mad_f32 full-rate, NO outer unroll) */\n"
"__kernel __attribute__((reqd_work_group_size(64, 1, 1)))\n"
"void gemm_q4_g128_mt8_nr2(\n"
"    __global const uint*   __restrict__ W,\n"
"    __global const ushort* __restrict__ S,\n"
"    __global const float*  __restrict__ X,\n"
"    __global float*        __restrict__ Y,\n"
"    const int N, const int K, const int M)\n"
"{\n"
"    const int lid = get_local_id(0);\n"
"    const int nb_tot = N >> 6;\n"
"    const int nb0 = (get_group_id(0) << 1);\n"
"    const int nb1 = nb0 + 1;\n"
"    const int ok1 = (nb1 < nb_tot);\n"
"    const int m0  = get_group_id(1) << 3;\n"
"    const int ng  = K >> 7;\n"
"    __local float4 lx0[128];\n"
"    __local float4 lx1[128];\n"
"    float4 a00 = (float4)(0.0f), a01 = (float4)(0.0f);\n"
"    float4 a10 = (float4)(0.0f), a11 = (float4)(0.0f);\n"
"    const long b0 = (long)nb0 * (long)ng;\n"
"    const long b1 = (long)(ok1 ? nb1 : nb0) * (long)ng;\n"
"    const int mv0=(m0+0)<M?(m0+0):(M-1), mv1=(m0+1)<M?(m0+1):(M-1), mv2=(m0+2)<M?(m0+2):(M-1), mv3=(m0+3)<M?(m0+3):(M-1);\n"
"    const int mv4=(m0+4)<M?(m0+4):(M-1), mv5=(m0+5)<M?(m0+5):(M-1), mv6=(m0+6)<M?(m0+6):(M-1), mv7=(m0+7)<M?(m0+7):(M-1);\n"
"\n"
"    for (int g = 0; g < ng; ++g) {\n"
"        const int kg = g << 7;\n"
"        const int k0 = kg + lid, k1 = k0 + 64;\n"
"        lx0[lid]      = (float4)(X[mv0*K+k0], X[mv1*K+k0], X[mv2*K+k0], X[mv3*K+k0]);\n"
"        lx0[lid + 64] = (float4)(X[mv0*K+k1], X[mv1*K+k1], X[mv2*K+k1], X[mv3*K+k1]);\n"
"        lx1[lid]      = (float4)(X[mv4*K+k0], X[mv5*K+k0], X[mv6*K+k0], X[mv7*K+k0]);\n"
"        lx1[lid + 64] = (float4)(X[mv4*K+k1], X[mv5*K+k1], X[mv6*K+k1], X[mv7*K+k1]);\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"\n"
"        const long off0 = (b0 + g) * 1024L + lid;\n"
"        const long off1 = (b1 + g) * 1024L + lid;\n"
"        const float s0 = vload_half((b0 + g) * 64L + lid, (const __global half*)S);\n"
"        const float s1 = ok1 ? vload_half((b1 + g) * 64L + lid, (const __global half*)S) : 0.0f;\n"
"        float4 g00 = (float4)(0.0f), g01 = (float4)(0.0f);\n"
"        float4 g10 = (float4)(0.0f), g11 = (float4)(0.0f);\n"
"\n"
"        for (int i = 0; i < 16; ++i) {\n"
"            const int io = i << 6;\n"
"            const uint p0 = W[off0 + io];\n"
"            const uint p1 = ok1 ? W[off1 + io] : 0u;\n"
"            const int ko = i << 3;\n"
"            #pragma unroll\n"
"            for (int j = 0; j < 8; ++j) {\n"
"                const float4 xv0 = lx0[ko + j];\n"
"                const float4 xv1 = lx1[ko + j];\n"
"                const int sh = j << 2;\n"
"                const float w0 = NIB_TO_F32(p0, sh);\n"
"                const float w1 = NIB_TO_F32(p1, sh);\n"
"                g00 = mad((float4)(w0), xv0, g00); g01 = mad((float4)(w0), xv1, g01);\n"
"                g10 = mad((float4)(w1), xv0, g10); g11 = mad((float4)(w1), xv1, g11);\n"
"            }\n"
"        }\n"
"        a00 = mad(g00, (float4)(s0), a00); a01 = mad(g01, (float4)(s0), a01);\n"
"        a10 = mad(g10, (float4)(s1), a10); a11 = mad(g11, (float4)(s1), a11);\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"    }\n"
"    const int n0 = (nb0 << 6) + lid;\n"
"    if (n0 < N) {\n"
"        if (m0+0<M) Y[(m0+0)*N+n0]=a00.x; if (m0+1<M) Y[(m0+1)*N+n0]=a00.y; if (m0+2<M) Y[(m0+2)*N+n0]=a00.z; if (m0+3<M) Y[(m0+3)*N+n0]=a00.w;\n"
"        if (m0+4<M) Y[(m0+4)*N+n0]=a01.x; if (m0+5<M) Y[(m0+5)*N+n0]=a01.y; if (m0+6<M) Y[(m0+6)*N+n0]=a01.z; if (m0+7<M) Y[(m0+7)*N+n0]=a01.w;\n"
"    }\n"
"    if (ok1) {\n"
"        const int n1 = (nb1 << 6) + lid;\n"
"        if (m0+0<M) Y[(m0+0)*N+n1]=a10.x; if (m0+1<M) Y[(m0+1)*N+n1]=a10.y; if (m0+2<M) Y[(m0+2)*N+n1]=a10.z; if (m0+3<M) Y[(m0+3)*N+n1]=a10.w;\n"
"        if (m0+4<M) Y[(m0+4)*N+n1]=a11.x; if (m0+5<M) Y[(m0+5)*N+n1]=a11.y; if (m0+6<M) Y[(m0+6)*N+n1]=a11.z; if (m0+7<M) Y[(m0+7)*N+n1]=a11.w;\n"
"    }\n"
"}\n";

__declspec(dllexport) const char* ocl_last_error(void) {
    return g_err;
}

__declspec(dllexport) const char* ocl_get_device_info(void) {
    return g_dev_info;
}

__declspec(dllexport) int ocl_init(int prefer_gpu) {
    if (g_inited) return 0;
    if (load_api() != 0) return -1;

    cl_uint nplat = 0;
    cl_int rc = g_api.clGetPlatformIDs(0, NULL, &nplat);
    if (rc != CL_SUCCESS || nplat == 0) { set_err("No OpenCL platforms", rc); return -2; }
    cl_platform_id plats[16];
    if (nplat > 16) nplat = 16;
    g_api.clGetPlatformIDs(nplat, plats, NULL);

    cl_device_type dtype = prefer_gpu ? CL_DEVICE_TYPE_GPU : CL_DEVICE_TYPE_ALL;
    for (cl_uint i = 0; i < nplat && !g_dev; ++i) {
        cl_uint ndev = 0;
        rc = g_api.clGetDeviceIDs(plats[i], dtype, 0, NULL, &ndev);
        if (rc == CL_SUCCESS && ndev > 0) {
            cl_device_id devs[16];
            if (ndev > 16) ndev = 16;
            g_api.clGetDeviceIDs(plats[i], dtype, ndev, devs, NULL);
            g_plat = plats[i];
            g_dev  = devs[0];
        }
    }
    if (!g_dev) { set_err("No matching OpenCL device", -1); return -3; }

    char dname[128] = {0}, dver[128] = {0};
    cl_uint cus = 0, clk = 0;
    cl_ulong gmem = 0, mmax = 0, lmem = 0;
    g_api.clGetDeviceInfo(g_dev, CL_DEVICE_NAME, sizeof(dname), dname, NULL);
    g_api.clGetDeviceInfo(g_dev, CL_DEVICE_VERSION, sizeof(dver), dver, NULL);
    g_api.clGetDeviceInfo(g_dev, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(cus), &cus, NULL);
    g_api.clGetDeviceInfo(g_dev, CL_DEVICE_MAX_CLOCK_FREQUENCY, sizeof(clk), &clk, NULL);
    g_api.clGetDeviceInfo(g_dev, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(gmem), &gmem, NULL);
    g_api.clGetDeviceInfo(g_dev, CL_DEVICE_MAX_MEM_ALLOC_SIZE, sizeof(mmax), &mmax, NULL);
    g_api.clGetDeviceInfo(g_dev, CL_DEVICE_LOCAL_MEM_SIZE, sizeof(lmem), &lmem, NULL);
    snprintf(g_dev_info, sizeof(g_dev_info),
        "%s (%s) | CU=%u @ %u MHz | Global=%.2f GiB | MaxAlloc=%.2f GiB | LDS=%llu KiB",
        dname, dver, cus, clk,
        (double)gmem / (1024.0 * 1024.0 * 1024.0),
        (double)mmax / (1024.0 * 1024.0 * 1024.0),
        (unsigned long long)(lmem / 1024ULL));

    g_ctx = g_api.clCreateContext(NULL, 1, &g_dev, NULL, NULL, &rc);
    if (!g_ctx || rc != CL_SUCCESS) { set_err("clCreateContext failed", rc); return -4; }

    g_q = g_api.clCreateCommandQueue(g_ctx, g_dev, CL_QUEUE_PROFILING_ENABLE, &rc);
    if (!g_q || rc != CL_SUCCESS) { set_err("clCreateCommandQueue failed", rc); return -5; }

    size_t len = strlen(k_opencl_src);
    g_prog = g_api.clCreateProgramWithSource(g_ctx, 1, &k_opencl_src, &len, &rc);
    if (!g_prog || rc != CL_SUCCESS) { set_err("clCreateProgramWithSource failed", rc); return -6; }

    rc = g_api.clBuildProgram(g_prog, 1, &g_dev, "-cl-mad-enable -cl-fast-relaxed-math", NULL, NULL);
    if (rc != CL_SUCCESS) {
        size_t log_sz = 0;
        g_api.clGetProgramBuildInfo(g_prog, g_dev, CL_PROGRAM_BUILD_LOG, 0, NULL, &log_sz);
        if (log_sz > sizeof(g_err) - 64) log_sz = sizeof(g_err) - 64;
        snprintf(g_err, sizeof(g_err), "clBuildProgram failed (rc=%d):\n", (int)rc);
        size_t off = strlen(g_err);
        g_api.clGetProgramBuildInfo(g_prog, g_dev, CL_PROGRAM_BUILD_LOG, sizeof(g_err) - off - 1, g_err + off, NULL);
        return -7;
    }

    g_k_m1       = g_api.clCreateKernel(g_prog, "gemv_q4_g128_m1", &rc);
    if (rc != CL_SUCCESS) { set_err("create kernel m1", rc); return -8; }
    g_k_m1_ks    = g_api.clCreateKernel(g_prog, "gemv_q4_g128_m1_ks", &rc);
    if (rc != CL_SUCCESS) { set_err("create kernel m1_ks", rc); return -8; }
    g_k_m16      = g_api.clCreateKernel(g_prog, "gemm_q4_g128_mt4", &rc);
    if (rc != CL_SUCCESS) { set_err("create kernel mt4", rc); return -8; }
    g_k_m16_ks   = g_api.clCreateKernel(g_prog, "gemm_q4_g128_mt4_ks", &rc);
    if (rc != CL_SUCCESS) { set_err("create kernel mt4_ks", rc); return -8; }
    g_k_m16_fast = g_api.clCreateKernel(g_prog, "gemm_q4_g128_mt8", &rc);
    if (rc != CL_SUCCESS) { set_err("create kernel mt8", rc); return -8; }
    g_k_mt8_nr2  = g_api.clCreateKernel(g_prog, "gemm_q4_g128_mt8_nr2", &rc);
    if (rc != CL_SUCCESS) { set_err("create kernel mt8_nr2", rc); return -8; }

    g_inited = 1;
    return 0;
}

__declspec(dllexport) void ocl_shutdown(void) {
    if (!g_inited) return;
    if (g_k_m1)       g_api.clReleaseKernel(g_k_m1);
    if (g_k_m1_ks)    g_api.clReleaseKernel(g_k_m1_ks);
    if (g_k_m16)      g_api.clReleaseKernel(g_k_m16);
    if (g_k_m16_ks)   g_api.clReleaseKernel(g_k_m16_ks);
    if (g_k_m16_fast) g_api.clReleaseKernel(g_k_m16_fast);
    if (g_k_mt8_nr2)  g_api.clReleaseKernel(g_k_mt8_nr2);
    if (g_prog)       g_api.clReleaseProgram(g_prog);
    if (g_q)          g_api.clReleaseCommandQueue(g_q);
    if (g_ctx)        g_api.clReleaseContext(g_ctx);
    g_k_m1 = g_k_m1_ks = g_k_m16 = g_k_m16_ks = g_k_m16_fast = g_k_mt8_nr2 = NULL;
    g_prog = NULL; g_q = NULL; g_ctx = NULL;
    g_inited = 0;
}

__declspec(dllexport) void* ocl_alloc_buf(uint64_t nbytes, int flags) {
    /* flags: 0=RW, 1=RO, 2=WO */
    cl_mem_flags f = CL_MEM_READ_WRITE;
    if (flags == 1) f = CL_MEM_READ_ONLY;
    else if (flags == 2) f = CL_MEM_WRITE_ONLY;
    cl_int rc = 0;
    cl_mem buf = g_api.clCreateBuffer(g_ctx, f, (size_t)nbytes, NULL, &rc);
    if (rc != CL_SUCCESS) { set_err("clCreateBuffer failed", rc); return NULL; }
    return (void*)buf;
}

__declspec(dllexport) void ocl_free_buf(void* buf) {
    if (buf) g_api.clReleaseMemObject((cl_mem)buf);
}

__declspec(dllexport) int ocl_upload(void* buf, const void* host, uint64_t nbytes, uint64_t offset) {
    cl_int rc = g_api.clEnqueueWriteBuffer(g_q, (cl_mem)buf, 1, (size_t)offset, (size_t)nbytes, host, 0, NULL, NULL);
    if (rc != CL_SUCCESS) { set_err("clEnqueueWriteBuffer failed", rc); return -1; }
    return 0;
}

__declspec(dllexport) int ocl_download(void* buf, void* host, uint64_t nbytes, uint64_t offset) {
    cl_int rc = g_api.clEnqueueReadBuffer(g_q, (cl_mem)buf, 1, (size_t)offset, (size_t)nbytes, host, 0, NULL, NULL);
    if (rc != CL_SUCCESS) { set_err("clEnqueueReadBuffer failed", rc); return -1; }
    return 0;
}

__declspec(dllexport) int ocl_finish(void) {
    cl_int rc = g_api.clFinish(g_q);
    if (rc != CL_SUCCESS) { set_err("clFinish failed", rc); return -1; }
    return 0;
}

/*
 * variant:
 *   0 = m1 (1 wave, WG=64)
 *   1 = m1_ks (4 waves K-split, WG=256)
 *   2 = m16 general (1 wave, WG=64, M in 1..16)
 *   3 = m16_ks (4 waves K-split, WG=256, fixed M=16)
 *   4 = m16_fast (1 wave transposed LDS float4, WG=64, fixed M=16)
 */
static int enqueue_gemm(void* w_buf, void* s_buf, void* x_buf, void* y_buf,
                        int N, int K, int M, int variant, cl_event* ev) {
    cl_kernel k = NULL;
    size_t lsz = 64;
    if (variant == 0)      { k = g_k_m1;       lsz = 64;  }
    else if (variant == 1) { k = g_k_m1_ks;    lsz = 256; }
    else if (variant == 2) { k = g_k_m16;      lsz = 64;  }
    else if (variant == 3) { k = g_k_m16_ks;   lsz = 256; }
    else if (variant == 4) { k = g_k_m16_fast; lsz = 64;  }
    else if (variant == 5) { k = g_k_mt8_nr2;  lsz = 64;  }
    else { set_err("invalid variant", variant); return -1; }

    cl_mem wb = (cl_mem)w_buf, sb = (cl_mem)s_buf, xb = (cl_mem)x_buf, yb = (cl_mem)y_buf;
    cl_int rc = 0;
    rc |= g_api.clSetKernelArg(k, 0, sizeof(cl_mem), &wb);
    rc |= g_api.clSetKernelArg(k, 1, sizeof(cl_mem), &sb);
    rc |= g_api.clSetKernelArg(k, 2, sizeof(cl_mem), &xb);
    rc |= g_api.clSetKernelArg(k, 3, sizeof(cl_mem), &yb);
    rc |= g_api.clSetKernelArg(k, 4, sizeof(cl_int), &N);
    rc |= g_api.clSetKernelArg(k, 5, sizeof(cl_int), &K);
    rc |= g_api.clSetKernelArg(k, 6, sizeof(cl_int), &M);
    if (rc != CL_SUCCESS) { set_err("clSetKernelArg failed", rc); return -2; }

    if (variant >= 2) {
        size_t m_tile = (variant >= 4) ? 8 : 4;
        size_t n_tile = (variant == 5) ? 128 : 64;
        size_t nblocks = (size_t)((N + (int)n_tile - 1) / (int)n_tile);
        size_t gsz[2] = { nblocks * lsz, (size_t)((M + (int)m_tile - 1) / (int)m_tile) };
        size_t lsz2[2] = { lsz, 1 };
        rc = g_api.clEnqueueNDRangeKernel(g_q, k, 2, NULL, gsz, lsz2, 0, NULL, ev);
    } else {
        size_t nblocks = (size_t)((N + 63) / 64);
        size_t gsz = nblocks * lsz;
        rc = g_api.clEnqueueNDRangeKernel(g_q, k, 1, NULL, &gsz, &lsz, 0, NULL, ev);
    }
    if (rc != CL_SUCCESS) { set_err("clEnqueueNDRangeKernel failed", rc); return -3; }
    return 0;
}

__declspec(dllexport) int ocl_gemm_q4(void* w_buf, void* s_buf, void* x_buf, void* y_buf,
                                      int N, int K, int M, int variant) {
    int rc = enqueue_gemm(w_buf, s_buf, x_buf, y_buf, N, K, M, variant, NULL);
    if (rc != 0) return rc;
    return ocl_finish();
}

__declspec(dllexport) int ocl_bench_gemm_q4(void* w_buf, void* s_buf, void* x_buf, void* y_buf,
                                            int N, int K, int M, int variant,
                                            int warmup, int iters,
                                            double* out_gpu_ms, double* out_wall_ms) {
    for (int i = 0; i < warmup; ++i) {
        int rc = enqueue_gemm(w_buf, s_buf, x_buf, y_buf, N, K, M, variant, NULL);
        if (rc != 0) return rc;
    }
    ocl_finish();

    LARGE_INTEGER freq, t0, t1;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&t0);

    cl_event* evs = (cl_event*)calloc((size_t)iters, sizeof(cl_event));
    for (int i = 0; i < iters; ++i) {
        int rc = enqueue_gemm(w_buf, s_buf, x_buf, y_buf, N, K, M, variant, &evs[i]);
        if (rc != 0) { free(evs); return rc; }
    }
    ocl_finish();
    QueryPerformanceCounter(&t1);

    double total_ns = 0.0;
    for (int i = 0; i < iters; ++i) {
        cl_ulong s_ns = 0, e_ns = 0;
        g_api.clGetEventProfilingInfo(evs[i], CL_PROFILING_COMMAND_START, sizeof(s_ns), &s_ns, NULL);
        g_api.clGetEventProfilingInfo(evs[i], CL_PROFILING_COMMAND_END, sizeof(e_ns), &e_ns, NULL);
        total_ns += (double)(e_ns - s_ns);
        g_api.clReleaseEvent(evs[i]);
    }
    free(evs);

    *out_gpu_ms  = (total_ns / 1e6) / (double)iters;
    *out_wall_ms = ((double)(t1.QuadPart - t0.QuadPart) * 1000.0 / (double)freq.QuadPart) / (double)iters;
    return 0;
}

__declspec(dllexport) int ocl_bench_pcie(void* dev_buf, void* host_buf, uint64_t nbytes, int iters,
                                         double* out_h2d_ms, double* out_d2h_ms) {
    LARGE_INTEGER freq, t0, t1;
    QueryPerformanceFrequency(&freq);
    ocl_upload(dev_buf, host_buf, nbytes, 0);
    ocl_download(dev_buf, host_buf, nbytes, 0);

    QueryPerformanceCounter(&t0);
    for (int i = 0; i < iters; ++i) {
        g_api.clEnqueueWriteBuffer(g_q, (cl_mem)dev_buf, 1, 0, (size_t)nbytes, host_buf, 0, NULL, NULL);
    }
    QueryPerformanceCounter(&t1);
    *out_h2d_ms = ((double)(t1.QuadPart - t0.QuadPart) * 1000.0 / (double)freq.QuadPart) / (double)iters;

    QueryPerformanceCounter(&t0);
    for (int i = 0; i < iters; ++i) {
        g_api.clEnqueueReadBuffer(g_q, (cl_mem)dev_buf, 1, 0, (size_t)nbytes, host_buf, 0, NULL, NULL);
    }
    QueryPerformanceCounter(&t1);
    *out_d2h_ms = ((double)(t1.QuadPart - t0.QuadPart) * 1000.0 / (double)freq.QuadPart) / (double)iters;
    return 0;
}
