#include "neugn/device_callable.cuh"

#include <cstdio>
#include <cstdlib>
#include <cuda_bf16.h>
#include <cooperative_groups.h>
#include <cstdint>
#include <cfloat>
#include <cctype>
#include <algorithm>
#include <mutex>
#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>

using namespace nvcuda;

namespace {
constexpr int DC_THREADS = 256;

constexpr int DC_ATTN_TILE_M = 16;
constexpr int DC_ATTN_TILE_N = 16;
constexpr int DC_ATTN_MAX_HEAD_DIM = 128;

// NeuGN fixed-shape attention path for the observed dominant shape:
// seq=72, head_dim=64.  Each CTA handles a 32x16 QK tile using 16x16
// WMMA fragments. This is the earlier attention32 fast path; the larger
// 32x32 experiment was removed after profiling showed it was slower.
constexpr int DC_ATTN32_TILE_M = 32;
constexpr int DC_ATTN32_TILE_N = 16;
constexpr int DC_ATTN32_WMMA_M = 16;
constexpr int DC_ATTN32_WMMA_N = 16;
constexpr int DC_ATTN32_WMMA_K = 8;
constexpr int DC_ATTN32_HEAD_DIM = 64;

constexpr int DC_64x64_BM = 64;
constexpr int DC_64x64_BN = 64;
constexpr int DC_64x64_BK = 8;
constexpr int DC_64x64_WM = 16;
constexpr int DC_64x64_WN = 16;
constexpr int DC_64x64_WARPS = 8;
constexpr int DC_64x64_FRAGS_PER_WARP = 2;

constexpr int DC_32x64_BM = 32;
constexpr int DC_32x64_BN = 64;
constexpr int DC_32x64_BK = 16;
constexpr int DC_32x64_WMMA_K = 8;
constexpr int DC_32x64_WM = 16;
constexpr int DC_32x64_WN = 16;
constexpr int DC_32x64_WARPS = 8;
constexpr int DC_32x64_APAD = 4;
constexpr int DC_32x64_BPAD = 4;

constexpr int DC_64x128_BM = 64;
constexpr int DC_64x128_BN = 128;
constexpr int DC_64x128_BK = 8;
constexpr int DC_64x128_WM = 16;
constexpr int DC_64x128_WN = 16;
constexpr int DC_64x128_WARPS = 8;
constexpr int DC_64x128_FRAGS_PER_WARP = 4;

constexpr int DC_LOWP64x128_BM = 64;
constexpr int DC_LOWP64x128_BN = 128;
constexpr int DC_LOWP64x128_BK = 16;
constexpr int DC_LOWP64x128_A_LD = DC_LOWP64x128_BK + 8;
constexpr int DC_LOWP64x128_B_LD = DC_LOWP64x128_BK + 8;
constexpr int DC_LOWP64x128_WM = 16;
constexpr int DC_LOWP64x128_WN = 16;
constexpr int DC_LOWP64x128_WARPS = 8;
constexpr int DC_LOWP64x128_FRAGS_PER_WARP = 4;
constexpr int DC_LOWP64x128_SMEM_BYTES =
    (DC_LOWP64x128_BM * DC_LOWP64x128_A_LD +
     DC_LOWP64x128_BN * DC_LOWP64x128_B_LD) * static_cast<int>(sizeof(__nv_bfloat16)) +
    DC_LOWP64x128_WARPS * DC_LOWP64x128_FRAGS_PER_WARP *
        DC_LOWP64x128_WM * DC_LOWP64x128_WN * static_cast<int>(sizeof(float));

// Panelized 3:1 warp-level fusion tile.  A 256-thread CTA is split as:
//   warps 0..5 : NeuGN Tensor Core Linear
//   warps 6..7 : DFS fill-gap
// The Linear side computes a 96x128 logical output tile.  Each of the six
// Linear warps owns one 16-row stripe and evaluates two 64-column panels
// sequentially.  This preserves the low-register 64-column accumulator shape
// while increasing the amount of NeuGN work per CTA and keeping the fused CTA
// at 8 warps for better scheduler occupancy.
constexpr int DC_LOWP_PANEL64x128_BM = 96;
constexpr int DC_LOWP_PANEL64x128_BN = 128;
constexpr int DC_LOWP_PANEL64x128_PANEL_N = 64;
constexpr int DC_LOWP_PANEL64x128_BK = 16;
constexpr int DC_LOWP_PANEL64x128_A_ROWS_PER_WARP = 16;
constexpr int DC_LOWP_PANEL64x128_A_LD = DC_LOWP_PANEL64x128_BK + 8;
constexpr int DC_LOWP_PANEL64x128_B_LD = DC_LOWP_PANEL64x128_BK + 8;
constexpr int DC_LOWP_PANEL64x128_LINEAR_WARPS = 6;
constexpr int DC_LOWP_PANEL64x128_DFS_WARPS = 2;
constexpr int DC_LOWP_PANEL64x128_FRAGS_PER_WARP = 4;
constexpr int DC_LOWP_PANEL64x128_THREADS = 256;
constexpr int DC_LOWP_PANEL64x128_BF16_PER_WARP =
    DC_LOWP_PANEL64x128_A_ROWS_PER_WARP * DC_LOWP_PANEL64x128_A_LD +
    DC_LOWP_PANEL64x128_PANEL_N * DC_LOWP_PANEL64x128_B_LD;
constexpr int DC_LOWP_PANEL64x128_C_FLOATS_PER_WARP = 16 * 16;
constexpr int DC_LOWP_PANEL64x128_SMEM_BYTES =
    DC_LOWP_PANEL64x128_LINEAR_WARPS * DC_LOWP_PANEL64x128_BF16_PER_WARP *
        static_cast<int>(sizeof(__nv_bfloat16)) +
    DC_LOWP_PANEL64x128_LINEAR_WARPS * DC_LOWP_PANEL64x128_C_FLOATS_PER_WARP *
        static_cast<int>(sizeof(float));

// Native BF16 cp.async tiles mirroring the tuned TF32 cp.async paths.
constexpr int DC_BF16_CP64x128_BM = 64;
constexpr int DC_BF16_CP64x128_BN = 128;
constexpr int DC_BF16_CP64x128_K_STAGE = 32;
constexpr int DC_BF16_CP64x128_BK = 16;
constexpr int DC_BF16_CP64x128_A_LD = DC_BF16_CP64x128_K_STAGE + 8;
constexpr int DC_BF16_CP64x128_B_LD = DC_BF16_CP64x128_K_STAGE + 8;
constexpr int DC_BF16_CP64x128_SMEM_BYTES =
    2 * (DC_BF16_CP64x128_BM * DC_BF16_CP64x128_A_LD +
         DC_BF16_CP64x128_BN * DC_BF16_CP64x128_B_LD) * static_cast<int>(sizeof(__nv_bfloat16));

constexpr int DC_BF16_CP64x256_BM = 64;
constexpr int DC_BF16_CP64x256_BN = 256;
constexpr int DC_BF16_CP64x256_K_STAGE = 32;
constexpr int DC_BF16_CP64x256_BK = 16;
constexpr int DC_BF16_CP64x256_A_LD = DC_BF16_CP64x256_K_STAGE + 8;
constexpr int DC_BF16_CP64x256_B_LD = DC_BF16_CP64x256_K_STAGE + 8;
constexpr int DC_BF16_CP64x256_SMEM_BYTES =
    2 * (DC_BF16_CP64x256_BM * DC_BF16_CP64x256_A_LD +
         DC_BF16_CP64x256_BN * DC_BF16_CP64x256_B_LD) * static_cast<int>(sizeof(__nv_bfloat16));

constexpr int DC_BF16_CP128x128_BM = 128;
constexpr int DC_BF16_CP128x128_BN = 128;
constexpr int DC_BF16_CP128x128_K_STAGE = 32;
constexpr int DC_BF16_CP128x128_BK = 16;
constexpr int DC_BF16_CP128x128_A_LD = DC_BF16_CP128x128_K_STAGE + 8;
constexpr int DC_BF16_CP128x128_B_LD = DC_BF16_CP128x128_K_STAGE + 8;
constexpr int DC_BF16_CP128x128_SMEM_BYTES =
    2 * (DC_BF16_CP128x128_BM * DC_BF16_CP128x128_A_LD +
         DC_BF16_CP128x128_BN * DC_BF16_CP128x128_B_LD) * static_cast<int>(sizeof(__nv_bfloat16));

constexpr int DC_CP64x128_BM = 64;
constexpr int DC_CP64x128_BN = 128;
constexpr int DC_CP64x128_K_STAGE = 32;
constexpr int DC_CP64x128_BK = 8;
constexpr int DC_CP64x128_A_LD = DC_CP64x128_K_STAGE + 4;
constexpr int DC_CP64x128_B_LD = DC_CP64x128_K_STAGE + 4;
constexpr int DC_CP64x128_SMEM_BYTES =
    2 * (DC_CP64x128_BM * DC_CP64x128_A_LD +
         DC_CP64x128_BN * DC_CP64x128_B_LD) * static_cast<int>(sizeof(float));


constexpr int DC_32x128_BM = 32;
constexpr int DC_32x128_BN = 128;
constexpr int DC_32x128_BK = 8;
constexpr int DC_32x128_WM = 16;
constexpr int DC_32x128_WN = 16;
constexpr int DC_32x128_WARPS = 8;
constexpr int DC_32x128_FRAGS_PER_WARP = 2;

constexpr int DC_CP64x256_BM = 64;
constexpr int DC_CP64x256_BN = 256;
constexpr int DC_CP64x256_K_STAGE = 32;
constexpr int DC_CP64x256_BK = 8;
constexpr int DC_CP64x256_A_LD = DC_CP64x256_K_STAGE + 4;
constexpr int DC_CP64x256_B_LD = DC_CP64x256_K_STAGE + 4;
constexpr int DC_CP64x256_SMEM_BYTES =
    2 * (DC_CP64x256_BM * DC_CP64x256_A_LD +
         DC_CP64x256_BN * DC_CP64x256_B_LD) * static_cast<int>(sizeof(float));

constexpr int DC_CP128x128_BM = 128;
constexpr int DC_CP128x128_BN = 128;
constexpr int DC_CP128x128_K_STAGE = 32;
constexpr int DC_CP128x128_BK = 8;
constexpr int DC_CP128x128_A_LD = DC_CP128x128_K_STAGE + 4;
constexpr int DC_CP128x128_B_LD = DC_CP128x128_K_STAGE + 4;
constexpr int DC_CP128x128_SMEM_BYTES =
    2 * (DC_CP128x128_BM * DC_CP128x128_A_LD +
         DC_CP128x128_BN * DC_CP128x128_B_LD) * static_cast<int>(sizeof(float));

// Fused FFN w13 + SwiGLU tile.  It computes two paired projections,
// gate = X * W1^T and up = X * W3^T, then stores silu(gate) * up.
// The tile covers 64 rows x 128 FFN channels.  It uses the same shared-memory
// footprint as the 64x256 cp.async GEMM path: one A stage plus two 128-column
// B stages, double-buffered.
constexpr int DC_FFN_SWIGLU_BM = 64;
constexpr int DC_FFN_SWIGLU_BN = 128;
constexpr int DC_FFN_SWIGLU_K_STAGE = 32;
constexpr int DC_FFN_SWIGLU_BK = 8;
constexpr int DC_FFN_SWIGLU_A_LD = DC_FFN_SWIGLU_K_STAGE + 4;
constexpr int DC_FFN_SWIGLU_B_LD = DC_FFN_SWIGLU_K_STAGE + 4;
constexpr int DC_FFN_SWIGLU_SMEM_BYTES =
    2 * (DC_FFN_SWIGLU_BM * DC_FFN_SWIGLU_A_LD +
         2 * DC_FFN_SWIGLU_BN * DC_FFN_SWIGLU_B_LD) * static_cast<int>(sizeof(float));

constexpr int DC_BF16_FFN_SWIGLU_BM = 64;
constexpr int DC_BF16_FFN_SWIGLU_BN = 128;
constexpr int DC_BF16_FFN_SWIGLU_K_STAGE = 32;
constexpr int DC_BF16_FFN_SWIGLU_BK = 16;
constexpr int DC_BF16_FFN_SWIGLU_A_LD = DC_BF16_FFN_SWIGLU_K_STAGE + 8;
constexpr int DC_BF16_FFN_SWIGLU_B_LD = DC_BF16_FFN_SWIGLU_K_STAGE + 8;
constexpr int DC_BF16_FFN_SWIGLU_C_TILE_FLOATS = 16 * 16;
constexpr int DC_BF16_FFN_SWIGLU_SMEM_BYTES =
    2 * (DC_BF16_FFN_SWIGLU_BM * DC_BF16_FFN_SWIGLU_A_LD +
         2 * DC_BF16_FFN_SWIGLU_BN * DC_BF16_FFN_SWIGLU_B_LD) * static_cast<int>(sizeof(__nv_bfloat16)) +
    // Reuse one 16x16 FP32 epilogue tile per warp instead of reserving one
    // scratch tile for every warp-owned fragment.  Each warp processes its
    // fragments sequentially, so a per-warp scratch tile is sufficient and
    // cuts SwiGLU dynamic shared memory by 56 KiB for the 128x128 fast path.
    DC_64x128_WARPS * DC_BF16_FFN_SWIGLU_C_TILE_FLOATS * static_cast<int>(sizeof(float));

constexpr int DC_BF16_FFN_SWIGLU128_BM = 128;
constexpr int DC_BF16_FFN_SWIGLU128_BN = 128;
constexpr int DC_BF16_FFN_SWIGLU128_K_STAGE = 32;
constexpr int DC_BF16_FFN_SWIGLU128_BK = 16;
constexpr int DC_BF16_FFN_SWIGLU128_A_LD = DC_BF16_FFN_SWIGLU128_K_STAGE + 8;
constexpr int DC_BF16_FFN_SWIGLU128_B_LD = DC_BF16_FFN_SWIGLU128_K_STAGE + 8;
constexpr int DC_BF16_FFN_SWIGLU128_WARPS = 8;
constexpr int DC_BF16_FFN_SWIGLU128_ROW_FRAGS = 4;
constexpr int DC_BF16_FFN_SWIGLU128_COL_FRAGS = 2;
constexpr int DC_BF16_FFN_SWIGLU128_FRAGS_PER_WARP =
    DC_BF16_FFN_SWIGLU128_ROW_FRAGS * DC_BF16_FFN_SWIGLU128_COL_FRAGS;
constexpr int DC_BF16_FFN_SWIGLU128_SMEM_BYTES =
    2 * (DC_BF16_FFN_SWIGLU128_BM * DC_BF16_FFN_SWIGLU128_A_LD +
         2 * DC_BF16_FFN_SWIGLU128_BN * DC_BF16_FFN_SWIGLU128_B_LD) * static_cast<int>(sizeof(__nv_bfloat16)) +
    // Same per-warp C scratch reuse as the 64x128 path.  The previous version
    // reserved WARPS * FRAGS_PER_WARP * 16 * 16 floats, pushing this kernel
    // above 120 KiB dynamic shared memory and effectively limiting occupancy.
    DC_BF16_FFN_SWIGLU128_WARPS * DC_BF16_FFN_SWIGLU_C_TILE_FLOATS * static_cast<int>(sizeof(float));

// Low-resource 128x64 SwiGLU tile.  It keeps the row tile large enough for
// Tensor Core efficiency, but halves the N tile so each warp owns only four
// accumulator fragments instead of eight.  The goal is to reduce register
// pressure and dynamic shared memory, improving scheduler residency on A100.
constexpr int DC_BF16_FFN_SWIGLU128x64_BM = 128;
constexpr int DC_BF16_FFN_SWIGLU128x64_BN = 64;
constexpr int DC_BF16_FFN_SWIGLU128x64_K_STAGE = 32;
constexpr int DC_BF16_FFN_SWIGLU128x64_BK = 16;
constexpr int DC_BF16_FFN_SWIGLU128x64_A_LD = DC_BF16_FFN_SWIGLU128x64_K_STAGE + 8;
constexpr int DC_BF16_FFN_SWIGLU128x64_B_LD = DC_BF16_FFN_SWIGLU128x64_K_STAGE + 8;
constexpr int DC_BF16_FFN_SWIGLU128x64_WARPS = 8;
constexpr int DC_BF16_FFN_SWIGLU128x64_ROW_FRAGS = 4;
constexpr int DC_BF16_FFN_SWIGLU128x64_COL_FRAGS = 1;
constexpr int DC_BF16_FFN_SWIGLU128x64_SMEM_BYTES =
    2 * (DC_BF16_FFN_SWIGLU128x64_BM * DC_BF16_FFN_SWIGLU128x64_A_LD +
         2 * DC_BF16_FFN_SWIGLU128x64_BN * DC_BF16_FFN_SWIGLU128x64_B_LD) * static_cast<int>(sizeof(__nv_bfloat16)) +
    DC_BF16_FFN_SWIGLU128x64_WARPS * DC_BF16_FFN_SWIGLU_C_TILE_FLOATS * static_cast<int>(sizeof(float));

__device__ __forceinline__ float neugn_dc_epilogue(float v, const float* b, int col, NeuGNLinearAct act) {
    if (b) v += b[col];
    return neugn_dc_apply_act(v, act);
}

// The old online low-precision selector has been removed from the runtime path.
// It converted float A/B tiles to BF16 inside every GEMM CTA and was much
// slower than the TF32 path.  Storage-lowp inference is exposed through explicit
// *_lowp launchers below, where weights/activations are already BF16.
static int neugn_dc_low_precision_mode() { return 0; }
static bool neugn_dc_low_precision_linear_allowed(
    int, int, int, NeuGNLinearAct, bool) { return false; }

// Fixed fast path: the profiled BF16/Tensor-Core configuration is now the default.
constexpr bool NEUGN_DC_DEFAULT_SWIGLU_VEC_STORE = true;
constexpr bool NEUGN_DC_DEFAULT_SWIGLU_LOWRES = true;
constexpr bool NEUGN_DC_DEFAULT_ATTN32_TILE16_128 = true;


__device__ __forceinline__ int neugn_dc_tile_m(const NeuGNDeviceCallableLinearParams& p, int bm) {
    return (p.tile_m >= 0) ? p.tile_m : static_cast<int>(blockIdx.y) * bm;
}

__device__ __forceinline__ int neugn_dc_tile_n(const NeuGNDeviceCallableLinearParams& p, int bn) {
    return (p.tile_n >= 0) ? p.tile_n : static_cast<int>(blockIdx.x) * bn;
}

__device__ __forceinline__ float neugn_dc_warp_reduce_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float4 neugn_dc_load_float4_or_scalar(const float* ptr, bool full_vec) {
    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (full_vec && ((reinterpret_cast<uintptr_t>(ptr) & 15u) == 0)) {
        v = *reinterpret_cast<const float4*>(ptr);
    } else {
        v.x = ptr[0]; v.y = ptr[1]; v.z = ptr[2]; v.w = ptr[3];
    }
    return v;
}


__device__ __host__ __forceinline__ bool neugn_dc_is_aligned_16(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 0xfu) == 0u;
}

__device__ __forceinline__ float neugn_dc_dot_vec4_dynamic(
    const float* __restrict__ a,
    const float* __restrict__ b,
    int dim,
    int lane)
{
    const int dim4 = dim >> 2;
    const float4* __restrict__ a4 = reinterpret_cast<const float4*>(a);
    const float4* __restrict__ b4 = reinterpret_cast<const float4*>(b);
    float acc = 0.0f;
#pragma unroll 4
    for (int i = lane; i < dim4; i += 32) {
        const float4 av = a4[i];
        const float4 bv = b4[i];
        acc = fmaf(av.x, bv.x, acc);
        acc = fmaf(av.y, bv.y, acc);
        acc = fmaf(av.z, bv.z, acc);
        acc = fmaf(av.w, bv.w, acc);
    }
    return acc;
}

template <int DIM>
__device__ __forceinline__ float neugn_dc_dot_vec4_fixed(
    const float* __restrict__ a,
    const float* __restrict__ b,
    int lane)
{
    static_assert((DIM % 4) == 0, "DIM must be divisible by 4");
    constexpr int DIM4 = DIM / 4;
    const float4* __restrict__ a4 = reinterpret_cast<const float4*>(a);
    const float4* __restrict__ b4 = reinterpret_cast<const float4*>(b);
    float acc = 0.0f;
#pragma unroll
    for (int i = lane; i < DIM4; i += 32) {
        const float4 av = a4[i];
        const float4 bv = b4[i];
        acc = fmaf(av.x, bv.x, acc);
        acc = fmaf(av.y, bv.y, acc);
        acc = fmaf(av.z, bv.z, acc);
        acc = fmaf(av.w, bv.w, acc);
    }
    return acc;
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ void neugn_dc_cp_async_16(void* smem_ptr, const void* gmem_ptr) {
    const unsigned smem_addr = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void neugn_dc_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

__device__ __forceinline__ void neugn_dc_cp_async_wait_all() {
    asm volatile("cp.async.wait_group 0;\n" ::);
}

template<int N>
__device__ __forceinline__ void neugn_dc_cp_async_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    if constexpr (N == 0) {
        asm volatile("cp.async.wait_group 0;\n" ::);
    } else if constexpr (N == 1) {
        asm volatile("cp.async.wait_group 1;\n" ::);
    } else if constexpr (N == 2) {
        asm volatile("cp.async.wait_group 2;\n" ::);
    } else if constexpr (N == 3) {
        asm volatile("cp.async.wait_group 3;\n" ::);
    } else {
        asm volatile("cp.async.wait_group 0;\n" ::);
    }
#endif
}

__device__ __forceinline__ float neugn_dc_fast_silu(float x) {
    // Fast, bounded SwiGLU epilogue helper.  The clamp avoids spending SFU
    // cycles on already-saturated sigmoid tails while preserving candidate
    // ordering in the useful activation range.
    const float z = fminf(fmaxf(x, -10.0f), 10.0f);
    return x * __frcp_rn(1.0f + __expf(-z));
}

__device__ __forceinline__ void neugn_dc_load_64x128_stage_cp_async(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ As,
    float* __restrict__ Bs,
    int block_m,
    int block_n,
    int tk,
    int k)
{
    constexpr int K_VEC4 = DC_CP64x128_K_STAGE / 4;
    const int tid = threadIdx.x;

    for (int vec = tid; vec < DC_CP64x128_BM * K_VEC4; vec += blockDim.x) {
        const int r = vec / K_VEC4;
        const int kk4 = vec - r * K_VEC4;
        void* dst = As + r * DC_CP64x128_A_LD + kk4 * 4;
        const void* src = x + (block_m + r) * k + tk + kk4 * 4;
        neugn_dc_cp_async_16(dst, src);
    }

    // B tile is W^T.  Original W is row-major [n,k], so each output column
    // provides a contiguous K vector.
    for (int vec = tid; vec < DC_CP64x128_BN * K_VEC4; vec += blockDim.x) {
        const int c = vec / K_VEC4;
        const int kk4 = vec - c * K_VEC4;
        void* dst = Bs + c * DC_CP64x128_B_LD + kk4 * 4;
        const void* src = w + (block_n + c) * k + tk + kk4 * 4;
        neugn_dc_cp_async_16(dst, src);
    }
}


template <int BM, int BN, int K_STAGE, int A_LD, int B_LD>
__device__ __forceinline__ void neugn_dc_load_stage_cp_async_generic(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ As,
    float* __restrict__ Bs,
    int block_m,
    int block_n,
    int tk,
    int k)
{
    constexpr int K_VEC4 = K_STAGE / 4;
    const int tid = threadIdx.x;

    for (int vec = tid; vec < BM * K_VEC4; vec += blockDim.x) {
        const int r = vec / K_VEC4;
        const int kk4 = vec - r * K_VEC4;
        void* dst = As + r * A_LD + kk4 * 4;
        const void* src = x + (block_m + r) * k + tk + kk4 * 4;
        neugn_dc_cp_async_16(dst, src);
    }

    // B is logical W^T, while W is stored as row-major [n,k].  Storing Bs as
    // [output_col][k] lets WMMA load B as col_major with leading dimension B_LD.
    for (int vec = tid; vec < BN * K_VEC4; vec += blockDim.x) {
        const int c = vec / K_VEC4;
        const int kk4 = vec - c * K_VEC4;
        void* dst = Bs + c * B_LD + kk4 * 4;
        const void* src = w + (block_n + c) * k + tk + kk4 * 4;
        neugn_dc_cp_async_16(dst, src);
    }
}


__device__ __forceinline__ void neugn_dc_load_stage_cp_async_ffn_swiglu(
    const float* __restrict__ x,
    const float* __restrict__ w13,
    float* __restrict__ As,
    float* __restrict__ Bs_gate,
    float* __restrict__ Bs_up,
    int block_m,
    int block_n,
    int tk,
    int dim,
    int ffn_dim)
{
    constexpr int K_VEC4 = DC_FFN_SWIGLU_K_STAGE / 4;
    const int tid = threadIdx.x;

    for (int vec = tid; vec < DC_FFN_SWIGLU_BM * K_VEC4; vec += blockDim.x) {
        const int r = vec / K_VEC4;
        const int kk4 = vec - r * K_VEC4;
        void* dst = As + r * DC_FFN_SWIGLU_A_LD + kk4 * 4;
        const void* src = x + (block_m + r) * dim + tk + kk4 * 4;
        neugn_dc_cp_async_16(dst, src);
    }

    for (int vec = tid; vec < DC_FFN_SWIGLU_BN * K_VEC4; vec += blockDim.x) {
        const int c = vec / K_VEC4;
        const int kk4 = vec - c * K_VEC4;
        void* dst_g = Bs_gate + c * DC_FFN_SWIGLU_B_LD + kk4 * 4;
        const void* src_g = w13 + (block_n + c) * dim + tk + kk4 * 4;
        neugn_dc_cp_async_16(dst_g, src_g);

        void* dst_u = Bs_up + c * DC_FFN_SWIGLU_B_LD + kk4 * 4;
        const void* src_u = w13 + (ffn_dim + block_n + c) * dim + tk + kk4 * 4;
        neugn_dc_cp_async_16(dst_u, src_u);
    }
}


template <int BM, int BN, int K_STAGE, int A_LD, int B_LD>
__device__ __forceinline__ void neugn_dc_load_stage_cp_async_bf16_generic(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ As,
    __nv_bfloat16* __restrict__ Bs,
    int block_m,
    int block_n,
    int tk,
    int k)
{
    constexpr int K_VEC8 = K_STAGE / 8;
    const int tid = threadIdx.x;

    for (int vec = tid; vec < BM * K_VEC8; vec += blockDim.x) {
        const int r = vec / K_VEC8;
        const int kk8 = vec - r * K_VEC8;
        void* dst = As + r * A_LD + kk8 * 8;
        const void* src = x + static_cast<unsigned long long>(block_m + r) * k + tk + kk8 * 8;
        neugn_dc_cp_async_16(dst, src);
    }

    for (int vec = tid; vec < BN * K_VEC8; vec += blockDim.x) {
        const int c = vec / K_VEC8;
        const int kk8 = vec - c * K_VEC8;
        void* dst = Bs + c * B_LD + kk8 * 8;
        const void* src = w + static_cast<unsigned long long>(block_n + c) * k + tk + kk8 * 8;
        neugn_dc_cp_async_16(dst, src);
    }
}

__device__ __forceinline__ void neugn_dc_load_stage_cp_async_bf16_ffn_swiglu(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w13,
    __nv_bfloat16* __restrict__ As,
    __nv_bfloat16* __restrict__ Bs_gate,
    __nv_bfloat16* __restrict__ Bs_up,
    int block_m,
    int block_n,
    int tk,
    int dim,
    int ffn_dim)
{
    constexpr int K_VEC8 = DC_BF16_FFN_SWIGLU_K_STAGE / 8;
    const int tid = threadIdx.x;

    for (int vec = tid; vec < DC_BF16_FFN_SWIGLU_BM * K_VEC8; vec += blockDim.x) {
        const int r = vec / K_VEC8;
        const int kk8 = vec - r * K_VEC8;
        void* dst = As + r * DC_BF16_FFN_SWIGLU_A_LD + kk8 * 8;
        const void* src = x + static_cast<unsigned long long>(block_m + r) * dim + tk + kk8 * 8;
        neugn_dc_cp_async_16(dst, src);
    }

    for (int vec = tid; vec < DC_BF16_FFN_SWIGLU_BN * K_VEC8; vec += blockDim.x) {
        const int c = vec / K_VEC8;
        const int kk8 = vec - c * K_VEC8;
        void* dst_g = Bs_gate + c * DC_BF16_FFN_SWIGLU_B_LD + kk8 * 8;
        const void* src_g = w13 + static_cast<unsigned long long>(block_n + c) * dim + tk + kk8 * 8;
        neugn_dc_cp_async_16(dst_g, src_g);

        void* dst_u = Bs_up + c * DC_BF16_FFN_SWIGLU_B_LD + kk8 * 8;
        const void* src_u = w13 + static_cast<unsigned long long>(ffn_dim + block_n + c) * dim + tk + kk8 * 8;
        neugn_dc_cp_async_16(dst_u, src_u);
    }
}

template <int BM, int BN, int K_STAGE, int A_LD, int B_LD>
__device__ __forceinline__ void neugn_dc_load_stage_cp_async_bf16_ffn_swiglu_generic(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w13,
    __nv_bfloat16* __restrict__ As,
    __nv_bfloat16* __restrict__ Bs_gate,
    __nv_bfloat16* __restrict__ Bs_up,
    int block_m,
    int block_n,
    int tk,
    int dim,
    int ffn_dim)
{
    constexpr int K_VEC8 = K_STAGE / 8;
    const int tid = threadIdx.x;

    for (int vec = tid; vec < BM * K_VEC8; vec += blockDim.x) {
        const int r = vec / K_VEC8;
        const int kk8 = vec - r * K_VEC8;
        void* dst = As + r * A_LD + kk8 * 8;
        const void* src = x + static_cast<unsigned long long>(block_m + r) * dim + tk + kk8 * 8;
        neugn_dc_cp_async_16(dst, src);
    }

    for (int vec = tid; vec < BN * K_VEC8; vec += blockDim.x) {
        const int c = vec / K_VEC8;
        const int kk8 = vec - c * K_VEC8;
        void* dst_g = Bs_gate + c * B_LD + kk8 * 8;
        const void* src_g = w13 + static_cast<unsigned long long>(block_n + c) * dim + tk + kk8 * 8;
        neugn_dc_cp_async_16(dst_g, src_g);

        void* dst_u = Bs_up + c * B_LD + kk8 * 8;
        const void* src_u = w13 + static_cast<unsigned long long>(ffn_dim + block_n + c) * dim + tk + kk8 * 8;
        neugn_dc_cp_async_16(dst_u, src_u);
    }
}
#endif


__device__ __forceinline__ void neugn_dc_store_ctx4_with_optional_bf16(
    const NeuGNDeviceCallableAttentionParams& p,
    int b, int qi, int h, int d,
    const float4& v);

__device__ void neugn_device_callable_attention_tile_tf32_smem_impl(
    const NeuGNDeviceCallableAttentionParams& p,
    void* smem_base)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BM = DC_ATTN_TILE_M;
    constexpr int BN = DC_ATTN_TILE_N;
    constexpr int BK = 8;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int q_tile_start = (p.explicit_q_tile_start >= 0) ? p.explicit_q_tile_start
                                                            : static_cast<int>(blockIdx.x) * BM;
    const int h = (p.explicit_h >= 0) ? p.explicit_h : static_cast<int>(blockIdx.y);
    const int b = (p.explicit_b >= 0) ? p.explicit_b : static_cast<int>(blockIdx.z);

    if (b >= p.batch || h >= p.q_heads || p.head_dim <= 0 || p.head_dim > DC_ATTN_MAX_HEAD_DIM) return;
    if ((p.head_dim & 15) != 0 || p.kv_heads <= 0 || (p.q_heads % p.kv_heads) != 0) return;

    int valid_seq = p.valid_rows ? p.valid_rows[b] : p.seq;
    valid_seq = valid_seq < 0 ? 0 : (valid_seq > p.seq ? p.seq : valid_seq);
    if (p.skip_invalid_q_tiles && q_tile_start >= valid_seq) return;

    const int group = p.q_heads / p.kv_heads;
    const int hk = h / group;
    if (hk >= p.kv_heads) return;

    const float scale = rsqrtf(static_cast<float>(p.head_dim));
    const int head_dim_vec = p.head_dim >> 2;

    float* smem = reinterpret_cast<float*>(smem_base);
    float* q_s = smem;                                  // [BM, head_dim]
    float* k_s = q_s + BM * p.head_dim;                 // [BN, head_dim]
    float* v_s = k_s + BN * p.head_dim;                 // [BN, head_dim]
    float* acc_s = v_s + BN * p.head_dim;               // [BM, head_dim]
    float* pv_s = acc_s + BM * p.head_dim;              // [BM, head_dim]
    float* score_s = pv_s + BM * p.head_dim;            // [BM, BN]
    float* prob_s = score_s + BM * BN;                  // [BM, BN]
    float* m_s = prob_s + BM * BN;                      // [BM]
    float* l_s = m_s + BM;                              // [BM]
    float* alpha_s = l_s + BM;                          // [BM]
    float* m_new_s = alpha_s + BM;                      // [BM]
    float* l_new_s = m_new_s + BM;                      // [BM]

    if (q_tile_start >= valid_seq) {
        for (int idx = tid; idx < BM * head_dim_vec; idx += blockDim.x) {
            const int r = idx / head_dim_vec;
            const int d = (idx - r * head_dim_vec) * 4;
            const int qi = q_tile_start + r;
            if (qi < p.seq) {
                neugn_dc_store_ctx4_with_optional_bf16(
                    p, b, qi, h, d, make_float4(0.0f, 0.0f, 0.0f, 0.0f));
            }
        }
        return;
    }

    for (int idx = tid; idx < BM * head_dim_vec; idx += blockDim.x) {
        const int r = idx / head_dim_vec;
        const int d = (idx - r * head_dim_vec) * 4;
        const int qi = q_tile_start + r;
        float4 qv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (qi < valid_seq) {
            qv = *reinterpret_cast<const float4*>(&p.q[b * p.q_batch_stride + qi * p.q_row_stride + h * p.q_head_stride + d]);
        }
        *reinterpret_cast<float4*>(&q_s[r * p.head_dim + d]) = qv;
        *reinterpret_cast<float4*>(&acc_s[r * p.head_dim + d]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        *reinterpret_cast<float4*>(&pv_s[r * p.head_dim + d]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    for (int r = tid; r < BM; r += blockDim.x) {
        m_s[r] = -FLT_MAX;
        l_s[r] = 0.0f;
        alpha_s[r] = 0.0f;
        m_new_s[r] = -FLT_MAX;
        l_new_s[r] = 0.0f;
    }
    __syncthreads();

    for (int k_tile_start = 0; k_tile_start < valid_seq; k_tile_start += BN) {
        for (int idx = tid; idx < BN * head_dim_vec; idx += blockDim.x) {
            const int c = idx / head_dim_vec;
            const int d = (idx - c * head_dim_vec) * 4;
            const int kj = k_tile_start + c;
            float4 kval = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 vval = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (kj < valid_seq) {
                kval = *reinterpret_cast<const float4*>(&p.k[b * p.k_batch_stride + kj * p.k_row_stride + hk * p.k_head_stride + d]);
                vval = *reinterpret_cast<const float4*>(&p.v[b * p.v_batch_stride + kj * p.v_row_stride + hk * p.v_head_stride + d]);
            }
            *reinterpret_cast<float4*>(&k_s[c * p.head_dim + d]) = kval;
            *reinterpret_cast<float4*>(&v_s[c * p.head_dim + d]) = vval;
        }
        __syncthreads();

        if (warp_id == 0) {
            wmma::fragment<wmma::accumulator, BM, BN, BK, float> c_frag;
            wmma::fill_fragment(c_frag, 0.0f);
#pragma unroll
            for (int kk = 0; kk < p.head_dim; kk += BK) {
                wmma::fragment<wmma::matrix_a, BM, BN, BK, wmma::precision::tf32, wmma::row_major> a_frag;
                wmma::fragment<wmma::matrix_b, BM, BN, BK, wmma::precision::tf32, wmma::col_major> b_frag;
                wmma::load_matrix_sync(a_frag, q_s + kk, p.head_dim);
                wmma::load_matrix_sync(b_frag, k_s + kk, p.head_dim);
                wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
            }
            wmma::store_matrix_sync(score_s, c_frag, BN, wmma::mem_row_major);
        }
        __syncthreads();

        if (tid < BM) {
            const int r = tid;
            const int qi = q_tile_start + r;
            const bool row_active = (qi < valid_seq);
            float tile_max = -FLT_MAX;
            float scores[BN];
#pragma unroll
            for (int c = 0; c < BN; ++c) {
                const int kj = k_tile_start + c;
                float s_val = -1.0e30f;
                if (row_active && kj < valid_seq) s_val = score_s[r * BN + c] * scale;
                scores[c] = s_val;
                tile_max = fmaxf(tile_max, s_val);
            }

            if (!row_active) {
                alpha_s[r] = 0.0f;
                m_new_s[r] = -FLT_MAX;
                l_new_s[r] = 0.0f;
#pragma unroll
                for (int c = 0; c < BN; ++c) prob_s[r * BN + c] = 0.0f;
            } else {
                const float old_m = m_s[r];
                const float new_m = fmaxf(old_m, tile_max);
                const float alpha = (old_m == -FLT_MAX) ? 0.0f : __expf(old_m - new_m);
                float tile_l = 0.0f;
#pragma unroll
                for (int c = 0; c < BN; ++c) {
                    const int kj = k_tile_start + c;
                    float pr = 0.0f;
                    if (kj < valid_seq) pr = __expf(scores[c] - new_m);
                    prob_s[r * BN + c] = pr;
                    tile_l += pr;
                }
                alpha_s[r] = alpha;
                m_new_s[r] = new_m;
                l_new_s[r] = l_s[r] * alpha + tile_l;
            }
        }
        __syncthreads();

        for (int idx = tid; idx < BM * head_dim_vec; idx += blockDim.x) {
            const int r = idx / head_dim_vec;
            const int d = (idx - r * head_dim_vec) * 4;
            const float alpha = alpha_s[r];
            float4 acc = *reinterpret_cast<float4*>(&acc_s[r * p.head_dim + d]);
            acc.x *= alpha; acc.y *= alpha; acc.z *= alpha; acc.w *= alpha;
            *reinterpret_cast<float4*>(&acc_s[r * p.head_dim + d]) = acc;
            *reinterpret_cast<float4*>(&pv_s[r * p.head_dim + d]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        __syncthreads();

        const int d_chunks = p.head_dim >> 4;
        if (warp_id < d_chunks) {
            const int d0 = warp_id * 16;
            wmma::fragment<wmma::accumulator, BM, BN, BK, float> pv_frag;
            wmma::fill_fragment(pv_frag, 0.0f);
#pragma unroll
            for (int kk = 0; kk < BN; kk += BK) {
                wmma::fragment<wmma::matrix_a, BM, BN, BK, wmma::precision::tf32, wmma::row_major> p_frag;
                wmma::fragment<wmma::matrix_b, BM, BN, BK, wmma::precision::tf32, wmma::row_major> v_frag;
                wmma::load_matrix_sync(p_frag, prob_s + kk, BN);
                wmma::load_matrix_sync(v_frag, v_s + kk * p.head_dim + d0, p.head_dim);
                wmma::mma_sync(pv_frag, p_frag, v_frag, pv_frag);
            }
            wmma::store_matrix_sync(pv_s + d0, pv_frag, p.head_dim, wmma::mem_row_major);
        }
        __syncthreads();

        for (int idx = tid; idx < BM * head_dim_vec; idx += blockDim.x) {
            const int r = idx / head_dim_vec;
            const int d = (idx - r * head_dim_vec) * 4;
            float4 acc = *reinterpret_cast<float4*>(&acc_s[r * p.head_dim + d]);
            float4 pv = *reinterpret_cast<float4*>(&pv_s[r * p.head_dim + d]);
            acc.x += pv.x; acc.y += pv.y; acc.z += pv.z; acc.w += pv.w;
            *reinterpret_cast<float4*>(&acc_s[r * p.head_dim + d]) = acc;
        }
        if (tid < BM) {
            m_s[tid] = m_new_s[tid];
            l_s[tid] = l_new_s[tid];
        }
        __syncthreads();
    }

    for (int idx = tid; idx < BM * head_dim_vec; idx += blockDim.x) {
        const int r = idx / head_dim_vec;
        const int d = (idx - r * head_dim_vec) * 4;
        const int qi = q_tile_start + r;
        if (qi < p.seq) {
            float4 out = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (qi < valid_seq && l_s[r] > 0.0f) {
                const float inv_l = __frcp_rn(l_s[r]);
                float4 acc = *reinterpret_cast<float4*>(&acc_s[r * p.head_dim + d]);
                out.x = acc.x * inv_l;
                out.y = acc.y * inv_l;
                out.z = acc.z * inv_l;
                out.w = acc.w * inv_l;
            }
            neugn_dc_store_ctx4_with_optional_bf16(p, b, qi, h, d, out);
        }
    }
#else
    (void)p; (void)smem_base;
#endif
}


__device__ __forceinline__ void neugn_dc_store_ctx4_with_optional_bf16(
    const NeuGNDeviceCallableAttentionParams& p,
    int b, int qi, int h, int d,
    const float4& v)
{
    if (!p.skip_ctx_fp32) {
        *reinterpret_cast<float4*>(&p.ctx[b * p.ctx_batch_stride + qi * p.ctx_row_stride + h * p.ctx_head_stride + d]) = v;
    }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    if (p.ctx_lowp_kind == 2 && p.ctx_lowp) {
        __nv_bfloat16* out = reinterpret_cast<__nv_bfloat16*>(p.ctx_lowp);
        const unsigned long long base = static_cast<unsigned long long>(b) * p.ctx_batch_stride +
            static_cast<unsigned long long>(qi) * p.ctx_row_stride +
            static_cast<unsigned long long>(h) * p.ctx_head_stride + d;
        out[base + 0] = __float2bfloat16(v.x);
        out[base + 1] = __float2bfloat16(v.y);
        out[base + 2] = __float2bfloat16(v.z);
        out[base + 3] = __float2bfloat16(v.w);
    }
#else
    (void)p;
#endif
}

__device__ void neugn_device_callable_attention_tile32_tf32_smem_impl(
    const NeuGNDeviceCallableAttentionParams& p,
    void* smem_base)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BM = DC_ATTN32_TILE_M;
    constexpr int BN = DC_ATTN32_TILE_N;
    constexpr int BK = DC_ATTN32_WMMA_K;
    constexpr int WM = DC_ATTN32_WMMA_M;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int q_tile_start = (p.explicit_q_tile_start >= 0) ? p.explicit_q_tile_start
                                                            : static_cast<int>(blockIdx.x) * BM;
    const int h = (p.explicit_h >= 0) ? p.explicit_h : static_cast<int>(blockIdx.y);
    const int b = (p.explicit_b >= 0) ? p.explicit_b : static_cast<int>(blockIdx.z);

    if (b >= p.batch || h >= p.q_heads || p.head_dim != DC_ATTN32_HEAD_DIM) return;
    if (p.kv_heads <= 0 || (p.q_heads % p.kv_heads) != 0) return;

    int valid_seq = p.valid_rows ? p.valid_rows[b] : p.seq;
    valid_seq = valid_seq < 0 ? 0 : (valid_seq > p.seq ? p.seq : valid_seq);
    if (p.skip_invalid_q_tiles && q_tile_start >= valid_seq) return;

    const int group = p.q_heads / p.kv_heads;
    const int hk = h / group;
    if (hk >= p.kv_heads) return;

    const float scale = rsqrtf(static_cast<float>(DC_ATTN32_HEAD_DIM));
    constexpr int HEAD_DIM = DC_ATTN32_HEAD_DIM;
    constexpr int HEAD_DIM_VEC = HEAD_DIM / 4;
    constexpr int D_CHUNKS = HEAD_DIM / 16;

    float* smem = reinterpret_cast<float*>(smem_base);
    float* q_s = smem;                                  // [BM, HEAD_DIM]
    float* k_s = q_s + BM * HEAD_DIM;                   // [BN, HEAD_DIM]
    float* v_s = k_s + BN * HEAD_DIM;                   // [BN, HEAD_DIM]
    float* acc_s = v_s + BN * HEAD_DIM;                 // [BM, HEAD_DIM]
    // Keep pv_s in the legacy tile32 implementation because this function still
    // contains the old PV scratch/add path.  The optimized tile16_128 path below
    // removes pv_s separately and is the default.
    float* pv_s = acc_s + BM * HEAD_DIM;                // [BM, HEAD_DIM]
    float* score_s = pv_s + BM * HEAD_DIM;              // [BM, BN]
    float* prob_s = score_s + BM * BN;                  // [BM, BN]
    float* m_s = prob_s + BM * BN;                      // [16]
    float* l_s = m_s + BM;                              // [16]
    float* alpha_s = l_s + BM;                          // [16]
    float* m_new_s = alpha_s + BM;                      // [16]
    float* l_new_s = m_new_s + BM;                      // [16]

    if (q_tile_start >= valid_seq) {
        for (int idx = tid; idx < BM * HEAD_DIM_VEC; idx += blockDim.x) {
            const int r = idx / HEAD_DIM_VEC;
            const int d = (idx - r * HEAD_DIM_VEC) * 4;
            const int qi = q_tile_start + r;
            if (qi < p.seq) {
                neugn_dc_store_ctx4_with_optional_bf16(
                    p, b, qi, h, d, make_float4(0.0f, 0.0f, 0.0f, 0.0f));
            }
        }
        return;
    }

    for (int idx = tid; idx < BM * HEAD_DIM_VEC; idx += blockDim.x) {
        const int r = idx / HEAD_DIM_VEC;
        const int d = (idx - r * HEAD_DIM_VEC) * 4;
        const int qi = q_tile_start + r;
        float4 qv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (qi < valid_seq) {
            qv = *reinterpret_cast<const float4*>(&p.q[b * p.q_batch_stride + qi * p.q_row_stride + h * p.q_head_stride + d]);
        }
        *reinterpret_cast<float4*>(&q_s[r * HEAD_DIM + d]) = qv;
        *reinterpret_cast<float4*>(&acc_s[r * HEAD_DIM + d]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    for (int r = tid; r < BM; r += blockDim.x) {
        m_s[r] = -FLT_MAX;
        l_s[r] = 0.0f;
        alpha_s[r] = 0.0f;
        m_new_s[r] = -FLT_MAX;
        l_new_s[r] = 0.0f;
    }
    __syncthreads();

    for (int k_tile_start = 0; k_tile_start < valid_seq; k_tile_start += BN) {
        for (int idx = tid; idx < BN * HEAD_DIM_VEC; idx += blockDim.x) {
            const int c = idx / HEAD_DIM_VEC;
            const int d = (idx - c * HEAD_DIM_VEC) * 4;
            const int kj = k_tile_start + c;
            float4 kval = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 vval = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (kj < valid_seq) {
                kval = *reinterpret_cast<const float4*>(&p.k[b * p.k_batch_stride + kj * p.k_row_stride + hk * p.k_head_stride + d]);
                vval = *reinterpret_cast<const float4*>(&p.v[b * p.v_batch_stride + kj * p.v_row_stride + hk * p.v_head_stride + d]);
            }
            *reinterpret_cast<float4*>(&k_s[c * HEAD_DIM + d]) = kval;
            *reinterpret_cast<float4*>(&v_s[c * HEAD_DIM + d]) = vval;
        }
        __syncthreads();

        // QK: two warps compute the two 16-row query groups for the
        // 32x16 score tile.  Keep this branch matched to BN=16; the removed
        // BN=32 experiment used a different 2x2 warp mapping and must not be
        // reused here because it writes past score_s when BN is 16.
        if (warp_id < 2) {
            wmma::fragment<wmma::accumulator, WM, BN, BK, float> c_frag;
            wmma::fill_fragment(c_frag, 0.0f);
            const int q_off = warp_id * WM;
#pragma unroll
            for (int kk = 0; kk < HEAD_DIM; kk += BK) {
                wmma::fragment<wmma::matrix_a, WM, BN, BK, wmma::precision::tf32, wmma::row_major> a_frag;
                wmma::fragment<wmma::matrix_b, WM, BN, BK, wmma::precision::tf32, wmma::col_major> b_frag;
                wmma::load_matrix_sync(a_frag, q_s + q_off * HEAD_DIM + kk, HEAD_DIM);
                wmma::load_matrix_sync(b_frag, k_s + kk, HEAD_DIM);
                wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
            }
            wmma::store_matrix_sync(score_s + q_off * BN, c_frag, BN, wmma::mem_row_major);
        }
        __syncthreads();

        if (tid < BM) {
            const int r = tid;
            const int qi = q_tile_start + r;
            const bool row_active = (qi < valid_seq);
            float tile_max = -FLT_MAX;
            float scores[BN];
#pragma unroll
            for (int c = 0; c < BN; ++c) {
                const int kj = k_tile_start + c;
                float s_val = -1.0e30f;
                if (row_active && kj < valid_seq) s_val = score_s[r * BN + c] * scale;
                scores[c] = s_val;
                tile_max = fmaxf(tile_max, s_val);
            }

            if (!row_active) {
                alpha_s[r] = 0.0f;
                m_new_s[r] = -FLT_MAX;
                l_new_s[r] = 0.0f;
#pragma unroll
                for (int c = 0; c < BN; ++c) prob_s[r * BN + c] = 0.0f;
            } else {
                const float old_m = m_s[r];
                const float new_m = fmaxf(old_m, tile_max);
                const float alpha = (old_m == -FLT_MAX) ? 0.0f : __expf(old_m - new_m);
                float tile_l = 0.0f;
#pragma unroll
                for (int c = 0; c < BN; ++c) {
                    const int kj = k_tile_start + c;
                    float pr = 0.0f;
                    if (kj < valid_seq) pr = __expf(scores[c] - new_m);
                    prob_s[r * BN + c] = pr;
                    tile_l += pr;
                }
                alpha_s[r] = alpha;
                m_new_s[r] = new_m;
                l_new_s[r] = l_s[r] * alpha + tile_l;
            }
        }
        __syncthreads();

        // Scale the running online-softmax accumulator in-place.  The previous
        // version also zeroed a pv_s scratch tile here, then stored PV into pv_s
        // and performed a separate pv_s -> acc_s add pass.  That scratch tile was
        // removed to reduce shared-memory footprint and CTA barrier work.
        for (int idx = tid; idx < BM * HEAD_DIM_VEC; idx += blockDim.x) {
            const int r = idx / HEAD_DIM_VEC;
            const int d = (idx - r * HEAD_DIM_VEC) * 4;
            const float alpha = alpha_s[r];
            float4 acc = *reinterpret_cast<float4*>(&acc_s[r * HEAD_DIM + d]);
            acc.x *= alpha; acc.y *= alpha; acc.z *= alpha; acc.w *= alpha;
            *reinterpret_cast<float4*>(&acc_s[r * HEAD_DIM + d]) = acc;
        }
        __syncthreads();

        // PV: all 4 warps participate: 2 query-row groups x 2 head-dim chunks.
        // Accumulate directly into acc_s: pv_frag += acc_frag, then store back.
        // This keeps Tensor Core PV intact while removing the intermediate pv_s
        // shared scratch and one full-CTA shared add pass.
        if (warp_id < 2 * D_CHUNKS) {
            constexpr int WN = DC_ATTN32_WMMA_N;
            const int rg = warp_id / D_CHUNKS;
            const int d_chunk = warp_id - rg * D_CHUNKS;
            const int q_off = rg * WM;
            const int d0 = d_chunk * 16;
            wmma::fragment<wmma::accumulator, WM, WN, BK, float> pv_frag;
            wmma::fill_fragment(pv_frag, 0.0f);
#pragma unroll
            for (int kk = 0; kk < BN; kk += BK) {
                wmma::fragment<wmma::matrix_a, WM, WN, BK, wmma::precision::tf32, wmma::row_major> p_frag;
                wmma::fragment<wmma::matrix_b, WM, WN, BK, wmma::precision::tf32, wmma::row_major> v_frag;
                wmma::load_matrix_sync(p_frag, prob_s + q_off * BN + kk, BN);
                wmma::load_matrix_sync(v_frag, v_s + kk * HEAD_DIM + d0, HEAD_DIM);
                wmma::mma_sync(pv_frag, p_frag, v_frag, pv_frag);
            }

            wmma::fragment<wmma::accumulator, WM, WN, BK, float> acc_frag;
            wmma::load_matrix_sync(acc_frag, acc_s + q_off * HEAD_DIM + d0, HEAD_DIM, wmma::mem_row_major);
#pragma unroll
            for (int i = 0; i < pv_frag.num_elements; ++i) {
                pv_frag.x[i] += acc_frag.x[i];
            }
            wmma::store_matrix_sync(acc_s + q_off * HEAD_DIM + d0, pv_frag, HEAD_DIM, wmma::mem_row_major);
        }
        __syncthreads();

        if (tid < BM) {
            m_s[tid] = m_new_s[tid];
            l_s[tid] = l_new_s[tid];
        }
        __syncthreads();
    }

    for (int idx = tid; idx < BM * HEAD_DIM_VEC; idx += blockDim.x) {
        const int r = idx / HEAD_DIM_VEC;
        const int d = (idx - r * HEAD_DIM_VEC) * 4;
        const int qi = q_tile_start + r;
        if (qi < p.seq) {
            float4 out = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (qi < valid_seq && l_s[r] > 0.0f) {
                const float inv_l = __frcp_rn(l_s[r]);
                float4 acc = *reinterpret_cast<float4*>(&acc_s[r * HEAD_DIM + d]);
                out.x = acc.x * inv_l;
                out.y = acc.y * inv_l;
                out.z = acc.z * inv_l;
                out.w = acc.w * inv_l;
            }
            neugn_dc_store_ctx4_with_optional_bf16(p, b, qi, h, d, out);
        }
    }
#else
    (void)p; (void)smem_base;
#endif
}


__device__ void neugn_device_callable_attention_tile16_tf32_smem_impl(
    const NeuGNDeviceCallableAttentionParams& p,
    void* smem_base)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BM = 16;
    constexpr int BN = DC_ATTN32_TILE_N;
    constexpr int BK = DC_ATTN32_WMMA_K;
    constexpr int WM = DC_ATTN32_WMMA_M;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int q_tile_m = (p.q_tile_m > 0) ? p.q_tile_m : DC_ATTN32_TILE_M;
    const int q_tile_start = (p.explicit_q_tile_start >= 0) ? p.explicit_q_tile_start
                                                            : static_cast<int>(blockIdx.x) * q_tile_m;
    const int h = (p.explicit_h >= 0) ? p.explicit_h : static_cast<int>(blockIdx.y);
    const int b = (p.explicit_b >= 0) ? p.explicit_b : static_cast<int>(blockIdx.z);

    if (b >= p.batch || h >= p.q_heads || p.head_dim != DC_ATTN32_HEAD_DIM) return;
    if (p.kv_heads <= 0 || (p.q_heads % p.kv_heads) != 0) return;

    int valid_seq = p.valid_rows ? p.valid_rows[b] : p.seq;
    valid_seq = valid_seq < 0 ? 0 : (valid_seq > p.seq ? p.seq : valid_seq);
    if (p.skip_invalid_q_tiles && q_tile_start >= valid_seq) return;

    const int group = p.q_heads / p.kv_heads;
    const int hk = h / group;
    if (hk >= p.kv_heads) return;

    const float scale = rsqrtf(static_cast<float>(DC_ATTN32_HEAD_DIM));
    constexpr int HEAD_DIM = DC_ATTN32_HEAD_DIM;
    constexpr int HEAD_DIM_VEC = HEAD_DIM / 4;
    constexpr int D_CHUNKS = HEAD_DIM / 16;

    float* smem = reinterpret_cast<float*>(smem_base);
    float* q_s = smem;                                  // [16, 64]
    float* k_s = q_s + BM * HEAD_DIM;                   // [16, 64]
    float* v_s = k_s + BN * HEAD_DIM;                   // [16, 64]
    float* acc_s = v_s + BN * HEAD_DIM;                 // [16, 64]
    float* score_s = acc_s + BM * HEAD_DIM;             // [16, 16]
    float* prob_s = score_s + BM * BN;                  // [16, 16]
    float* m_s = prob_s + BM * BN;                      // [16]
    float* l_s = m_s + BM;                              // [16]
    float* alpha_s = l_s + BM;                          // [16]
    float* m_new_s = alpha_s + BM;                      // [16]
    float* l_new_s = m_new_s + BM;                      // [16]

    if (q_tile_start >= valid_seq) {
        for (int idx = tid; idx < BM * HEAD_DIM_VEC; idx += blockDim.x) {
            const int r = idx / HEAD_DIM_VEC;
            const int d = (idx - r * HEAD_DIM_VEC) * 4;
            const int qi = q_tile_start + r;
            if (qi < p.seq) {
                neugn_dc_store_ctx4_with_optional_bf16(
                    p, b, qi, h, d, make_float4(0.0f, 0.0f, 0.0f, 0.0f));
            }
        }
        return;
    }

    for (int idx = tid; idx < BM * HEAD_DIM_VEC; idx += blockDim.x) {
        const int r = idx / HEAD_DIM_VEC;
        const int d = (idx - r * HEAD_DIM_VEC) * 4;
        const int qi = q_tile_start + r;
        float4 qv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (qi < valid_seq) {
            qv = *reinterpret_cast<const float4*>(&p.q[b * p.q_batch_stride + qi * p.q_row_stride + h * p.q_head_stride + d]);
        }
        *reinterpret_cast<float4*>(&q_s[r * HEAD_DIM + d]) = qv;
        *reinterpret_cast<float4*>(&acc_s[r * HEAD_DIM + d]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    for (int r = tid; r < BM; r += blockDim.x) {
        m_s[r] = -FLT_MAX;
        l_s[r] = 0.0f;
        alpha_s[r] = 0.0f;
        m_new_s[r] = -FLT_MAX;
        l_new_s[r] = 0.0f;
    }
    __syncthreads();

    for (int k_tile_start = 0; k_tile_start < valid_seq; k_tile_start += BN) {
        for (int idx = tid; idx < BN * HEAD_DIM_VEC; idx += blockDim.x) {
            const int c = idx / HEAD_DIM_VEC;
            const int d = (idx - c * HEAD_DIM_VEC) * 4;
            const int kj = k_tile_start + c;
            float4 kval = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 vval = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (kj < valid_seq) {
                kval = *reinterpret_cast<const float4*>(&p.k[b * p.k_batch_stride + kj * p.k_row_stride + hk * p.k_head_stride + d]);
                vval = *reinterpret_cast<const float4*>(&p.v[b * p.v_batch_stride + kj * p.v_row_stride + hk * p.v_head_stride + d]);
            }
            *reinterpret_cast<float4*>(&k_s[c * HEAD_DIM + d]) = kval;
            *reinterpret_cast<float4*>(&v_s[c * HEAD_DIM + d]) = vval;
        }
        __syncthreads();

        // Tail q tile: one 16-row query group is enough for seq=72's final 8 rows.
        if (warp_id == 0) {
            wmma::fragment<wmma::accumulator, WM, BN, BK, float> c_frag;
            wmma::fill_fragment(c_frag, 0.0f);
#pragma unroll
            for (int kk = 0; kk < HEAD_DIM; kk += BK) {
                wmma::fragment<wmma::matrix_a, WM, BN, BK, wmma::precision::tf32, wmma::row_major> a_frag;
                wmma::fragment<wmma::matrix_b, WM, BN, BK, wmma::precision::tf32, wmma::col_major> b_frag;
                wmma::load_matrix_sync(a_frag, q_s + kk, HEAD_DIM);
                wmma::load_matrix_sync(b_frag, k_s + kk, HEAD_DIM);
                wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
            }
            wmma::store_matrix_sync(score_s, c_frag, BN, wmma::mem_row_major);
        }
        __syncthreads();

        if (tid < BM) {
            const int r = tid;
            const int qi = q_tile_start + r;
            const bool row_active = (qi < valid_seq);
            float tile_max = -FLT_MAX;
            float scores[BN];
#pragma unroll
            for (int c = 0; c < BN; ++c) {
                const int kj = k_tile_start + c;
                float s_val = -1.0e30f;
                if (row_active && kj < valid_seq) s_val = score_s[r * BN + c] * scale;
                scores[c] = s_val;
                tile_max = fmaxf(tile_max, s_val);
            }

            if (!row_active) {
                alpha_s[r] = 0.0f;
                m_new_s[r] = -FLT_MAX;
                l_new_s[r] = 0.0f;
#pragma unroll
                for (int c = 0; c < BN; ++c) prob_s[r * BN + c] = 0.0f;
            } else {
                const float old_m = m_s[r];
                const float new_m = fmaxf(old_m, tile_max);
                const float alpha = (old_m == -FLT_MAX) ? 0.0f : __expf(old_m - new_m);
                float tile_l = 0.0f;
#pragma unroll
                for (int c = 0; c < BN; ++c) {
                    const int kj = k_tile_start + c;
                    float pr = 0.0f;
                    if (kj < valid_seq) pr = __expf(scores[c] - new_m);
                    prob_s[r * BN + c] = pr;
                    tile_l += pr;
                }
                alpha_s[r] = alpha;
                m_new_s[r] = new_m;
                l_new_s[r] = l_s[r] * alpha + tile_l;
            }
        }
        __syncthreads();

        for (int idx = tid; idx < BM * HEAD_DIM_VEC; idx += blockDim.x) {
            const int r = idx / HEAD_DIM_VEC;
            const int d = (idx - r * HEAD_DIM_VEC) * 4;
            const float alpha = alpha_s[r];
            float4 acc = *reinterpret_cast<float4*>(&acc_s[r * HEAD_DIM + d]);
            acc.x *= alpha; acc.y *= alpha; acc.z *= alpha; acc.w *= alpha;
            *reinterpret_cast<float4*>(&acc_s[r * HEAD_DIM + d]) = acc;
        }
        __syncthreads();

        // PV: four warps compute one 16-row query group x four head-dim chunks.
        // Store PV directly back into acc_s by loading the scaled accumulator
        // fragment, adding the PV fragment in registers, and storing the sum.
        // This removes the pv_s scratch tile, one vector add pass over [BM,HD],
        // and one CTA-wide barrier from the attention loop.
        if (warp_id < D_CHUNKS) {
            constexpr int WN = DC_ATTN32_WMMA_N;
            const int q_off = 0;
            const int d0 = warp_id * 16;
            wmma::fragment<wmma::accumulator, WM, WN, BK, float> pv_frag;
            wmma::fill_fragment(pv_frag, 0.0f);
#pragma unroll
            for (int kk = 0; kk < BN; kk += BK) {
                wmma::fragment<wmma::matrix_a, WM, WN, BK, wmma::precision::tf32, wmma::row_major> p_frag;
                wmma::fragment<wmma::matrix_b, WM, WN, BK, wmma::precision::tf32, wmma::row_major> v_frag;
                wmma::load_matrix_sync(p_frag, prob_s + q_off * BN + kk, BN);
                wmma::load_matrix_sync(v_frag, v_s + kk * HEAD_DIM + d0, HEAD_DIM);
                wmma::mma_sync(pv_frag, p_frag, v_frag, pv_frag);
            }
            wmma::fragment<wmma::accumulator, WM, WN, BK, float> acc_frag;
            wmma::load_matrix_sync(acc_frag, acc_s + q_off * HEAD_DIM + d0, HEAD_DIM, wmma::mem_row_major);
#pragma unroll
            for (int i = 0; i < pv_frag.num_elements; ++i) {
                pv_frag.x[i] += acc_frag.x[i];
            }
            wmma::store_matrix_sync(acc_s + q_off * HEAD_DIM + d0, pv_frag, HEAD_DIM, wmma::mem_row_major);
        }
        if (tid < BM) {
            m_s[tid] = m_new_s[tid];
            l_s[tid] = l_new_s[tid];
        }
        __syncthreads();
    }

    for (int idx = tid; idx < BM * HEAD_DIM_VEC; idx += blockDim.x) {
        const int r = idx / HEAD_DIM_VEC;
        const int d = (idx - r * HEAD_DIM_VEC) * 4;
        const int qi = q_tile_start + r;
        if (qi < p.seq) {
            float4 out = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (qi < valid_seq && l_s[r] > 0.0f) {
                const float inv_l = __frcp_rn(l_s[r]);
                float4 acc = *reinterpret_cast<float4*>(&acc_s[r * HEAD_DIM + d]);
                out.x = acc.x * inv_l;
                out.y = acc.y * inv_l;
                out.z = acc.z * inv_l;
                out.w = acc.w * inv_l;
            }
            neugn_dc_store_ctx4_with_optional_bf16(p, b, qi, h, d, out);
        }
    }
#else
    (void)p; (void)smem_base;
#endif
}


__device__ void neugn_device_callable_attention_scalar_warps_smem_impl(
    const NeuGNDeviceCallableAttentionParams& p,
    void* smem_base)
{
    const int warp_id = (static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int total_warps = (static_cast<int>(gridDim.x) * blockDim.x) >> 5;
    const int total_queries = p.batch * p.q_heads * p.seq;
    const float scale = rsqrtf(static_cast<float>(p.head_dim));
    float* shared_scores = reinterpret_cast<float*>(smem_base);
    float* warp_scores = shared_scores + ((threadIdx.x >> 5) * p.seq);

    for (int w_idx = warp_id; w_idx < total_queries; w_idx += total_warps) {
        const int i = w_idx % p.seq;
        const int h = (w_idx / p.seq) % p.q_heads;
        const int b = w_idx / (p.seq * p.q_heads);

        int valid_seq = p.valid_rows ? p.valid_rows[b] : p.seq;
        valid_seq = valid_seq < 0 ? 0 : (valid_seq > p.seq ? p.seq : valid_seq);
        if (i >= valid_seq) {
            if (!p.skip_invalid_q_tiles) {
                float* ctx_ptr0 = p.ctx + b * p.ctx_batch_stride + i * p.ctx_row_stride + h * p.ctx_head_stride;
                for (int d = lane; d < p.head_dim; d += 32) {
                    if (!p.skip_ctx_fp32) ctx_ptr0[d] = 0.0f;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                    if (p.ctx_lowp_kind == 2 && p.ctx_lowp) {
                        reinterpret_cast<__nv_bfloat16*>(p.ctx_lowp)[static_cast<unsigned long long>(b) * p.ctx_batch_stride + static_cast<unsigned long long>(i) * p.ctx_row_stride + static_cast<unsigned long long>(h) * p.ctx_head_stride + d] = __float2bfloat16(0.0f);
                    }
#endif
                }
            }
            continue;
        }

        const int hk = h / (p.q_heads / p.kv_heads);
        float row_max = -FLT_MAX;
        const float* q_ptr = p.q + b * p.q_batch_stride + i * p.q_row_stride + h * p.q_head_stride;
        const float* k_ptr = p.k + b * p.k_batch_stride + hk * p.k_head_stride;

        for (int j = 0; j < p.seq; ++j) {
            float score = -1.0e30f;
            if (j < valid_seq) {
                float acc = 0.0f;
                for (int d = lane; d < p.head_dim; d += 32) {
                    acc += q_ptr[d] * k_ptr[j * p.k_row_stride + d];
                }
                acc = neugn_dc_warp_reduce_sum(acc);
                if (lane == 0) score = acc * scale;
            }
            score = __shfl_sync(0xffffffffu, score, 0);
            if (lane == 0) warp_scores[j] = score;
            row_max = fmaxf(row_max, score);
        }

        float row_sum = 0.0f;
        for (int j = lane; j < p.seq; j += 32) {
            const float val = __expf(warp_scores[j] - row_max);
            warp_scores[j] = val;
            row_sum += val;
        }
        row_sum = neugn_dc_warp_reduce_sum(row_sum);

        const float* v_ptr = p.v + b * p.v_batch_stride + hk * p.v_head_stride;
        float* ctx_ptr = p.ctx + b * p.ctx_batch_stride + i * p.ctx_row_stride + h * p.ctx_head_stride;
        for (int d = lane; d < p.head_dim; d += 32) {
            float acc = 0.0f;
            for (int j = 0; j < valid_seq; ++j) {
                acc += warp_scores[j] * v_ptr[j * p.v_row_stride + d];
            }
            const float out_v = acc / row_sum;
            ctx_ptr[d] = out_v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            if (p.ctx_lowp_kind == 2 && p.ctx_lowp) {
                reinterpret_cast<__nv_bfloat16*>(p.ctx_lowp)[static_cast<unsigned long long>(b) * p.ctx_batch_stride + static_cast<unsigned long long>(i) * p.ctx_row_stride + static_cast<unsigned long long>(h) * p.ctx_head_stride + d] = __float2bfloat16(out_v);
            }
#endif
        }
    }
}

__global__ __launch_bounds__(DC_THREADS) void neugn_device_callable_attention_wrapper_kernel(
    NeuGNDeviceCallableAttentionParams params)
{
    extern __shared__ __align__(16) unsigned char smem_raw[];
    neugn_device_callable_attention_tile_tf32_smem_impl(params, smem_raw);
}

__global__ __launch_bounds__(DC_THREADS) void neugn_device_callable_attention32_wrapper_kernel(
    NeuGNDeviceCallableAttentionParams params)
{
    extern __shared__ __align__(16) unsigned char smem_raw[];
    const int q_start = (params.explicit_q_tile_start >= 0)
        ? params.explicit_q_tile_start
        : static_cast<int>(blockIdx.x) * DC_ATTN32_TILE_M;
    if (q_start + 16 < params.seq) {
        neugn_device_callable_attention_tile32_tf32_smem_impl(params, smem_raw);
    } else {
        neugn_device_callable_attention_tile16_tf32_smem_impl(params, smem_raw);
    }
}

__global__ __launch_bounds__(128) void neugn_device_callable_attention32_tile16_128_wrapper_kernel(
    NeuGNDeviceCallableAttentionParams params)
{
    extern __shared__ __align__(16) unsigned char smem_raw[];
    // Low-resource Tensor Core attention path: one 16-row query tile per CTA
    // and 128 threads.  This preserves the WMMA QK/PV computation in
    // neugn_device_callable_attention_tile16_tf32_smem_impl, but cuts the
    // CTA-wide barrier group from 8 warps to 4 and avoids mixing full/tail
    // query tiles inside one kernel.
    params.q_tile_m = 16;
    neugn_device_callable_attention_tile16_tf32_smem_impl(params, smem_raw);
}

__global__ __launch_bounds__(DC_THREADS) void neugn_device_callable_attention_scalar_wrapper_kernel(
    NeuGNDeviceCallableAttentionParams params)
{
    extern __shared__ __align__(16) unsigned char smem_raw[];
    neugn_device_callable_attention_scalar_warps_smem_impl(params, smem_raw);
}


__global__ __launch_bounds__(DC_THREADS) void neugn_device_callable_linear_wrapper_kernel(
    NeuGNDeviceCallableLinearParams params)
{
    neugn_device_callable_linear_tile(params);
}

__device__ void neugn_device_callable_linear_tile_gemv_rows(
    const NeuGNDeviceCallableLinearParams& p)
{
    constexpr int WARPS_PER_BLOCK = 8;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    int out_idx;
    if (p.tile_m >= 0 && p.tile_n >= 0) {
        out_idx = p.tile_m * p.n + p.tile_n + warp_id;
    } else {
        out_idx = static_cast<int>(blockIdx.x) * WARPS_PER_BLOCK + warp_id;
    }

    const int total = p.m * p.n;
    if (out_idx >= total) return;

    const int row = out_idx / p.n;
    const int col = out_idx - row * p.n;
    const float* __restrict__ x_row = p.x + row * p.k;
    const float* __restrict__ w_row = p.w + col * p.k;

    float local = 0.0f;
    const bool aligned_vec4 = ((p.k & 3) == 0) &&
        ((reinterpret_cast<uintptr_t>(x_row) & 0xfu) == 0) &&
        ((reinterpret_cast<uintptr_t>(w_row) & 0xfu) == 0);

    if (aligned_vec4) {
        const int k4 = p.k >> 2;
        const float4* __restrict__ x4 = reinterpret_cast<const float4*>(x_row);
        const float4* __restrict__ w4 = reinterpret_cast<const float4*>(w_row);
        for (int t = lane; t < k4; t += 32) {
            const float4 xv = x4[t];
            const float4 wv = w4[t];
            local = fmaf(xv.x, wv.x, local);
            local = fmaf(xv.y, wv.y, local);
            local = fmaf(xv.z, wv.z, local);
            local = fmaf(xv.w, wv.w, local);
        }
    } else {
        for (int t = lane; t < p.k; t += 32) {
            local = fmaf(x_row[t], w_row[t], local);
        }
    }

    const float acc = neugn_dc_warp_reduce_sum(local);
    if (lane == 0) {
        p.y[row * p.n + col] = neugn_dc_epilogue(acc, p.b, col, p.act);
    }
}

__device__ void neugn_device_callable_linear_tile_simt_smem(
    const NeuGNDeviceCallableLinearParams& p,
    void* smem_base)
{
    constexpr int TILE = 16;
    float* Xs = reinterpret_cast<float*>(smem_base);
    float* Ws = Xs + TILE * TILE;

    const int tid = threadIdx.x;
    const int tx = tid & (TILE - 1);
    const int ty = (tid >> 4) & (TILE - 1);

    const int block_m = neugn_dc_tile_m(p, TILE);
    const int block_n = neugn_dc_tile_n(p, TILE);
    const int row = block_m + ty;
    const int col = block_n + tx;

    float acc = 0.0f;
    for (int t = 0; t < p.k; t += TILE) {
        const int x_r = block_m + ty;
        const int x_c = t + tx;
        Xs[ty * TILE + tx] = (x_r < p.m && x_c < p.k) ? p.x[x_r * p.k + x_c] : 0.0f;

        const int w_r = block_n + ty;
        const int w_c = t + tx;
        Ws[ty * TILE + tx] = (w_r < p.n && w_c < p.k) ? p.w[w_r * p.k + w_c] : 0.0f;

        __syncthreads();
#pragma unroll
        for (int i = 0; i < TILE; ++i) {
            acc = fmaf(Xs[ty * TILE + i], Ws[tx * TILE + i], acc);
        }
        __syncthreads();
    }

    if (row < p.m && col < p.n) {
        p.y[row * p.n + col] = neugn_dc_epilogue(acc, p.b, col, p.act);
    }
}

} // namespace

__device__ void neugn_device_callable_attention_tile_tf32_smem(
    const NeuGNDeviceCallableAttentionParams& p,
    void* smem_base)
{
    neugn_device_callable_attention_tile_tf32_smem_impl(p, smem_base);
}

__device__ void neugn_device_callable_attention_scalar_warps_smem(
    const NeuGNDeviceCallableAttentionParams& p,
    void* smem_base)
{
    neugn_device_callable_attention_scalar_warps_smem_impl(p, smem_base);
}

__device__ void neugn_device_callable_linear_tile_64x64_smem(
    const NeuGNDeviceCallableLinearParams& p,
    void* smem_base)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    float* As = reinterpret_cast<float*>(smem_base);
    float* Bs = As + DC_64x64_BM * DC_64x64_BK;
    float* Cs = Bs + DC_64x64_BN * DC_64x64_BK;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int block_m = neugn_dc_tile_m(p, DC_64x64_BM);
    const int block_n = neugn_dc_tile_n(p, DC_64x64_BN);

    wmma::fragment<wmma::accumulator, DC_64x64_WM, DC_64x64_WN, DC_64x64_BK, float> c_frag[DC_64x64_FRAGS_PER_WARP];
#pragma unroll
    for (int f = 0; f < DC_64x64_FRAGS_PER_WARP; ++f) wmma::fill_fragment(c_frag[f], 0.0f);

    for (int kt = 0; kt < p.k; kt += DC_64x64_BK) {
        for (int idx = tid; idx < DC_64x64_BM * DC_64x64_BK; idx += blockDim.x) {
            const int r = idx / DC_64x64_BK;
            const int kk = idx - r * DC_64x64_BK;
            const int gm = block_m + r;
            const int gk = kt + kk;
            float v = 0.0f;
            if (gm < p.m && gk < p.k) v = p.x[gm * p.k + gk];
            As[r * DC_64x64_BK + kk] = wmma::__float_to_tf32(v);
        }
        for (int idx = tid; idx < DC_64x64_BN * DC_64x64_BK; idx += blockDim.x) {
            const int c = idx / DC_64x64_BK;
            const int kk = idx - c * DC_64x64_BK;
            const int gn = block_n + c;
            const int gk = kt + kk;
            float v = 0.0f;
            if (gn < p.n && gk < p.k) v = p.w[gn * p.k + gk];
            Bs[c * DC_64x64_BK + kk] = wmma::__float_to_tf32(v);
        }
        __syncthreads();

#pragma unroll
        for (int f = 0; f < DC_64x64_FRAGS_PER_WARP; ++f) {
            const int tile_id = warp_id + f * DC_64x64_WARPS;
            const int tile_m = tile_id >> 2;
            const int tile_n = tile_id & 3;
            wmma::fragment<wmma::matrix_a, DC_64x64_WM, DC_64x64_WN, DC_64x64_BK,
                           wmma::precision::tf32, wmma::row_major> a_frag;
            wmma::fragment<wmma::matrix_b, DC_64x64_WM, DC_64x64_WN, DC_64x64_BK,
                           wmma::precision::tf32, wmma::col_major> b_frag;
            wmma::load_matrix_sync(a_frag, As + tile_m * DC_64x64_WM * DC_64x64_BK, DC_64x64_BK);
            wmma::load_matrix_sync(b_frag, Bs + tile_n * DC_64x64_WN * DC_64x64_BK, DC_64x64_BK);
            wmma::mma_sync(c_frag[f], a_frag, b_frag, c_frag[f]);
        }
        __syncthreads();
    }

#pragma unroll
    for (int f = 0; f < DC_64x64_FRAGS_PER_WARP; ++f) {
        const int tile_id = warp_id + f * DC_64x64_WARPS;
        const int tile_m = tile_id >> 2;
        const int tile_n = tile_id & 3;
        const int tile_row = block_m + tile_m * DC_64x64_WM;
        const int tile_col = block_n + tile_n * DC_64x64_WN;
        if (p.b == nullptr && p.act == NeuGNLinearAct::None && tile_row + DC_64x64_WM <= p.m && tile_col + DC_64x64_WN <= p.n) {
            wmma::store_matrix_sync(p.y + tile_row * p.n + tile_col, c_frag[f], p.n, wmma::mem_row_major);
            continue;
        }
        float* c_tile = Cs + (warp_id * DC_64x64_FRAGS_PER_WARP + f) * DC_64x64_WM * DC_64x64_WN;
        wmma::store_matrix_sync(c_tile, c_frag[f], DC_64x64_WN, wmma::mem_row_major);
        __syncwarp();
        const int lane = threadIdx.x & 31;
        for (int idx = lane; idx < DC_64x64_WM * DC_64x64_WN; idx += 32) {
            const int rr = idx / DC_64x64_WN;
            const int cc = idx - rr * DC_64x64_WN;
            const int gr = tile_row + rr;
            const int gc = tile_col + cc;
            if (gr < p.m && gc < p.n) {
                p.y[gr * p.n + gc] = neugn_dc_epilogue(c_tile[idx], p.b, gc, p.act);
            }
        }
    }
#else
    (void)p; (void)smem_base;
#endif
}

__device__ void neugn_device_callable_linear_tile_32x64_smem(
    const NeuGNDeviceCallableLinearParams& p,
    void* smem_base)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    struct Smem32x64 {
        float As[2][DC_32x64_BM * (DC_32x64_BK + DC_32x64_APAD)];
        float Bs[2][DC_32x64_BN * (DC_32x64_BK + DC_32x64_BPAD)];
        float Cs[DC_32x64_WARPS * DC_32x64_WM * DC_32x64_WN];
    };
    Smem32x64* smem = reinterpret_cast<Smem32x64*>(smem_base);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp_id >> 2;
    const int warp_n = warp_id & 3;
    const int block_m = neugn_dc_tile_m(p, DC_32x64_BM);
    const int block_n = neugn_dc_tile_n(p, DC_32x64_BN);

    const bool load_a = tid < 128;
    const int a_row = tid >> 2;
    const int a_col = (tid & 3) << 2;
    const int gr_a = block_m + a_row;
    const int b_row = tid >> 2;
    const int b_col = (tid & 3) << 2;
    const int gc_b = block_n + b_row;

    wmma::fragment<wmma::matrix_a, DC_32x64_WM, DC_32x64_WN, DC_32x64_WMMA_K, wmma::precision::tf32, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, DC_32x64_WM, DC_32x64_WN, DC_32x64_WMMA_K, wmma::precision::tf32, wmma::col_major> b_frag;
    wmma::fragment<wmma::accumulator, DC_32x64_WM, DC_32x64_WN, DC_32x64_WMMA_K, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);

    int stage = 0;

    if (p.k > 0) {
        if (load_a) {
            float4 vA = make_float4(0.f, 0.f, 0.f, 0.f);
            if (gr_a < p.m) {
                const int gk = a_col;
                if (gk + 3 < p.k) {
                    vA = neugn_dc_load_float4_or_scalar(p.x + gr_a * p.k + gk, true);
                } else {
                    if (gk < p.k) vA.x = p.x[gr_a * p.k + gk];
                    if (gk + 1 < p.k) vA.y = p.x[gr_a * p.k + gk + 1];
                    if (gk + 2 < p.k) vA.z = p.x[gr_a * p.k + gk + 2];
                }
            }
            float* dst = smem->As[0] + a_row * (DC_32x64_BK + DC_32x64_APAD) + a_col;
            dst[0] = wmma::__float_to_tf32(vA.x); dst[1] = wmma::__float_to_tf32(vA.y);
            dst[2] = wmma::__float_to_tf32(vA.z); dst[3] = wmma::__float_to_tf32(vA.w);
        }
        {
            float4 vB = make_float4(0.f, 0.f, 0.f, 0.f);
            if (gc_b < p.n) {
                const int gk = b_col;
                if (gk + 3 < p.k) {
                    vB = neugn_dc_load_float4_or_scalar(p.w + gc_b * p.k + gk, true);
                } else {
                    if (gk < p.k) vB.x = p.w[gc_b * p.k + gk];
                    if (gk + 1 < p.k) vB.y = p.w[gc_b * p.k + gk + 1];
                    if (gk + 2 < p.k) vB.z = p.w[gc_b * p.k + gk + 2];
                }
            }
            float* dst = smem->Bs[0] + b_row * (DC_32x64_BK + DC_32x64_BPAD) + b_col;
            dst[0] = wmma::__float_to_tf32(vB.x); dst[1] = wmma::__float_to_tf32(vB.y);
            dst[2] = wmma::__float_to_tf32(vB.z); dst[3] = wmma::__float_to_tf32(vB.w);
        }
    }
    __syncthreads();

    for (int tk = 0; tk < p.k; tk += DC_32x64_BK) {
        const int next_tk = tk + DC_32x64_BK;
        float4 vA = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 vB = make_float4(0.f, 0.f, 0.f, 0.f);

        if (next_tk < p.k) {
            if (load_a) {
                const int gk = next_tk + a_col;
                if (gr_a < p.m) {
                    if (gk + 3 < p.k) {
                        vA = neugn_dc_load_float4_or_scalar(p.x + gr_a * p.k + gk, true);
                    } else {
                        if (gk < p.k) vA.x = p.x[gr_a * p.k + gk];
                        if (gk + 1 < p.k) vA.y = p.x[gr_a * p.k + gk + 1];
                        if (gk + 2 < p.k) vA.z = p.x[gr_a * p.k + gk + 2];
                    }
                }
            }
            {
                const int gk = next_tk + b_col;
                if (gc_b < p.n) {
                    if (gk + 3 < p.k) {
                        vB = neugn_dc_load_float4_or_scalar(p.w + gc_b * p.k + gk, true);
                    } else {
                        if (gk < p.k) vB.x = p.w[gc_b * p.k + gk];
                        if (gk + 1 < p.k) vB.y = p.w[gc_b * p.k + gk + 1];
                        if (gk + 2 < p.k) vB.z = p.w[gc_b * p.k + gk + 2];
                    }
                }
            }
        }

#pragma unroll
        for (int step = 0; step < DC_32x64_BK; step += DC_32x64_WMMA_K) {
            const float* a_tile = smem->As[stage] + warp_m * DC_32x64_WM * (DC_32x64_BK + DC_32x64_APAD) + step;
            const float* b_tile = smem->Bs[stage] + warp_n * DC_32x64_WN * (DC_32x64_BK + DC_32x64_BPAD) + step;
            wmma::load_matrix_sync(a_frag, a_tile, DC_32x64_BK + DC_32x64_APAD);
            wmma::load_matrix_sync(b_frag, b_tile, DC_32x64_BK + DC_32x64_BPAD);
            wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
        }

        stage ^= 1;
        if (next_tk < p.k) {
            if (load_a) {
                float* dst = smem->As[stage] + a_row * (DC_32x64_BK + DC_32x64_APAD) + a_col;
                dst[0] = wmma::__float_to_tf32(vA.x); dst[1] = wmma::__float_to_tf32(vA.y);
                dst[2] = wmma::__float_to_tf32(vA.z); dst[3] = wmma::__float_to_tf32(vA.w);
            }
            {
                float* dst = smem->Bs[stage] + b_row * (DC_32x64_BK + DC_32x64_BPAD) + b_col;
                dst[0] = wmma::__float_to_tf32(vB.x); dst[1] = wmma::__float_to_tf32(vB.y);
                dst[2] = wmma::__float_to_tf32(vB.z); dst[3] = wmma::__float_to_tf32(vB.w);
            }
        }
        __syncthreads();
    }

    const int tile_row = block_m + warp_m * DC_32x64_WM;
    const int tile_col = block_n + warp_n * DC_32x64_WN;
    if (p.b == nullptr && p.act == NeuGNLinearAct::None && tile_row + DC_32x64_WM <= p.m && tile_col + DC_32x64_WN <= p.n) {
        wmma::store_matrix_sync(p.y + tile_row * p.n + tile_col, c_frag, p.n, wmma::mem_row_major);
        return;
    }

    float* c_tile = smem->Cs + warp_id * DC_32x64_WM * DC_32x64_WN;
    wmma::store_matrix_sync(c_tile, c_frag, DC_32x64_WN, wmma::mem_row_major);
    __syncwarp();
    for (int idx = lane; idx < DC_32x64_WM * DC_32x64_WN; idx += 32) {
        const int rr = idx / DC_32x64_WN;
        const int cc = idx - rr * DC_32x64_WN;
        const int gr = tile_row + rr;
        const int gc = tile_col + cc;
        if (gr < p.m && gc < p.n) {
            p.y[gr * p.n + gc] = neugn_dc_epilogue(c_tile[idx], p.b, gc, p.act);
        }
    }
#else
    (void)p; (void)smem_base;
#endif
}

__device__ void neugn_device_callable_linear_tile_64x128_smem(
    const NeuGNDeviceCallableLinearParams& p,
    void* smem_base)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    float* As = reinterpret_cast<float*>(smem_base);
    float* Bs = As + DC_64x128_BM * DC_64x128_BK;
    float* Cs = Bs + DC_64x128_BN * DC_64x128_BK;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int block_m = neugn_dc_tile_m(p, DC_64x128_BM);
    const int block_n = neugn_dc_tile_n(p, DC_64x128_BN);

    wmma::fragment<wmma::accumulator, DC_64x128_WM, DC_64x128_WN, DC_64x128_BK, float> c_frag[DC_64x128_FRAGS_PER_WARP];
#pragma unroll
    for (int f = 0; f < DC_64x128_FRAGS_PER_WARP; ++f) wmma::fill_fragment(c_frag[f], 0.0f);

    for (int tk = 0; tk < p.k; tk += DC_64x128_BK) {
        for (int idx = tid; idx < DC_64x128_BM * DC_64x128_BK; idx += blockDim.x) {
            const int r = idx / DC_64x128_BK;
            const int kk = idx - r * DC_64x128_BK;
            const int gr = block_m + r;
            const int gk = tk + kk;
            const float v = (gr < p.m && gk < p.k) ? p.x[gr * p.k + gk] : 0.0f;
            As[idx] = wmma::__float_to_tf32(v);
        }
        for (int idx = tid; idx < DC_64x128_BN * DC_64x128_BK; idx += blockDim.x) {
            const int c = idx / DC_64x128_BK;
            const int kk = idx - c * DC_64x128_BK;
            const int gc = block_n + c;
            const int gk = tk + kk;
            const float v = (gc < p.n && gk < p.k) ? p.w[gc * p.k + gk] : 0.0f;
            Bs[c * DC_64x128_BK + kk] = wmma::__float_to_tf32(v);
        }
        __syncthreads();

#pragma unroll
        for (int f = 0; f < DC_64x128_FRAGS_PER_WARP; ++f) {
            const int tile_id = warp_id + f * DC_64x128_WARPS;
            const int tile_m = tile_id >> 3;
            const int tile_n = tile_id & 7;
            wmma::fragment<wmma::matrix_a, DC_64x128_WM, DC_64x128_WN, DC_64x128_BK, wmma::precision::tf32, wmma::row_major> a_frag;
            wmma::fragment<wmma::matrix_b, DC_64x128_WM, DC_64x128_WN, DC_64x128_BK, wmma::precision::tf32, wmma::col_major> b_frag;
            wmma::load_matrix_sync(a_frag, As + tile_m * DC_64x128_WM * DC_64x128_BK, DC_64x128_BK);
            wmma::load_matrix_sync(b_frag, Bs + tile_n * DC_64x128_WN * DC_64x128_BK, DC_64x128_BK);
            wmma::mma_sync(c_frag[f], a_frag, b_frag, c_frag[f]);
        }
        __syncthreads();
    }

#pragma unroll
    for (int f = 0; f < DC_64x128_FRAGS_PER_WARP; ++f) {
        const int tile_id = warp_id + f * DC_64x128_WARPS;
        const int tile_m = tile_id >> 3;
        const int tile_n = tile_id & 7;
        const int tile_row = block_m + tile_m * DC_64x128_WM;
        const int tile_col = block_n + tile_n * DC_64x128_WN;
        if (p.b == nullptr && p.act == NeuGNLinearAct::None && tile_row + DC_64x128_WM <= p.m && tile_col + DC_64x128_WN <= p.n) {
            wmma::store_matrix_sync(p.y + tile_row * p.n + tile_col, c_frag[f], p.n, wmma::mem_row_major);
            continue;
        }
        float* c_tile = Cs + (warp_id * DC_64x128_FRAGS_PER_WARP + f) * DC_64x128_WM * DC_64x128_WN;
        wmma::store_matrix_sync(c_tile, c_frag[f], DC_64x128_WN, wmma::mem_row_major);
        __syncwarp();
        for (int idx = lane; idx < DC_64x128_WM * DC_64x128_WN; idx += 32) {
            const int rr = idx / DC_64x128_WN;
            const int cc = idx - rr * DC_64x128_WN;
            const int gr = tile_row + rr;
            const int gc = tile_col + cc;
            if (gr < p.m && gc < p.n) {
                p.y[gr * p.n + gc] = neugn_dc_epilogue(c_tile[idx], p.b, gc, p.act);
            }
        }
    }
#else
    (void)p; (void)smem_base;
#endif
}


__device__ void neugn_device_callable_linear_tile_32x128_smem(
    const NeuGNDeviceCallableLinearParams& p,
    void* smem_base)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    float* As = reinterpret_cast<float*>(smem_base);
    float* Bs = As + DC_32x128_BM * DC_32x128_BK;
    float* Cs = Bs + DC_32x128_BN * DC_32x128_BK;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp_id >> 2;  // 0..1
    const int warp_n = warp_id & 3;   // 0..3, each warp owns two N fragments
    const int block_m = neugn_dc_tile_m(p, DC_32x128_BM);
    const int block_n = neugn_dc_tile_n(p, DC_32x128_BN);

    wmma::fragment<wmma::accumulator, DC_32x128_WM, DC_32x128_WN, DC_32x128_BK, float> c_frag[DC_32x128_FRAGS_PER_WARP];
#pragma unroll
    for (int f = 0; f < DC_32x128_FRAGS_PER_WARP; ++f) {
        wmma::fill_fragment(c_frag[f], 0.0f);
    }

    for (int tk = 0; tk < p.k; tk += DC_32x128_BK) {
        for (int idx = tid; idx < DC_32x128_BM * DC_32x128_BK; idx += blockDim.x) {
            const int r = idx / DC_32x128_BK;
            const int kk = idx - r * DC_32x128_BK;
            const int gr = block_m + r;
            const int gk = tk + kk;
            const float v = (gr < p.m && gk < p.k) ? p.x[gr * p.k + gk] : 0.0f;
            As[idx] = wmma::__float_to_tf32(v);
        }
        for (int idx = tid; idx < DC_32x128_BN * DC_32x128_BK; idx += blockDim.x) {
            const int c = idx / DC_32x128_BK;
            const int kk = idx - c * DC_32x128_BK;
            const int gc = block_n + c;
            const int gk = tk + kk;
            const float v = (gc < p.n && gk < p.k) ? p.w[gc * p.k + gk] : 0.0f;
            Bs[c * DC_32x128_BK + kk] = wmma::__float_to_tf32(v);
        }
        __syncthreads();

#pragma unroll
        for (int f = 0; f < DC_32x128_FRAGS_PER_WARP; ++f) {
            const int tile_m = warp_m;
            const int tile_n = warp_n * DC_32x128_FRAGS_PER_WARP + f;
            wmma::fragment<wmma::matrix_a, DC_32x128_WM, DC_32x128_WN, DC_32x128_BK,
                           wmma::precision::tf32, wmma::row_major> a_frag;
            wmma::fragment<wmma::matrix_b, DC_32x128_WM, DC_32x128_WN, DC_32x128_BK,
                           wmma::precision::tf32, wmma::col_major> b_frag;
            wmma::load_matrix_sync(a_frag, As + tile_m * DC_32x128_WM * DC_32x128_BK, DC_32x128_BK);
            wmma::load_matrix_sync(b_frag, Bs + tile_n * DC_32x128_WN * DC_32x128_BK, DC_32x128_BK);
            wmma::mma_sync(c_frag[f], a_frag, b_frag, c_frag[f]);
        }
        __syncthreads();
    }

#pragma unroll
    for (int f = 0; f < DC_32x128_FRAGS_PER_WARP; ++f) {
        const int tile_row = block_m + warp_m * DC_32x128_WM;
        const int tile_col = block_n + (warp_n * DC_32x128_FRAGS_PER_WARP + f) * DC_32x128_WN;
        if (p.b == nullptr && p.act == NeuGNLinearAct::None && tile_row + DC_32x128_WM <= p.m && tile_col + DC_32x128_WN <= p.n) {
            wmma::store_matrix_sync(p.y + tile_row * p.n + tile_col, c_frag[f], p.n, wmma::mem_row_major);
            continue;
        }
        float* c_tile = Cs + (warp_id * DC_32x128_FRAGS_PER_WARP + f) * DC_32x128_WM * DC_32x128_WN;
        wmma::store_matrix_sync(c_tile, c_frag[f], DC_32x128_WN, wmma::mem_row_major);
        __syncwarp();
        for (int idx = lane; idx < DC_32x128_WM * DC_32x128_WN; idx += 32) {
            const int rr = idx / DC_32x128_WN;
            const int cc = idx - rr * DC_32x128_WN;
            const int gr = tile_row + rr;
            const int gc = tile_col + cc;
            if (gr < p.m && gc < p.n) {
                p.y[gr * p.n + gc] = neugn_dc_epilogue(c_tile[idx], p.b, gc, p.act);
            }
        }
    }
#else
    (void)p; (void)smem_base;
#endif
}

__device__ void neugn_device_callable_linear_tile_64x128_cp_async_smem(
    const NeuGNDeviceCallableLinearParams& p,
    void* smem_base)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    float* smem = reinterpret_cast<float*>(smem_base);
    float* As0 = smem;
    float* As1 = As0 + DC_CP64x128_BM * DC_CP64x128_A_LD;
    float* Bs0 = As1 + DC_CP64x128_BM * DC_CP64x128_A_LD;
    float* Bs1 = Bs0 + DC_CP64x128_BN * DC_CP64x128_B_LD;
    float* As[2] = {As0, As1};
    float* Bs[2] = {Bs0, Bs1};

    const int warp_id = threadIdx.x >> 5;
    const int block_m = neugn_dc_tile_m(p, DC_CP64x128_BM);
    const int block_n = neugn_dc_tile_n(p, DC_CP64x128_BN);

    // cp.async copies full 16-byte vectors and the fast epilogue stores full
    // 16x16 WMMA fragments.  Interior tiles use the fast async path; only the
    // last partial row/column tile falls back to the guarded 64x128 WMMA tile.
    // This lets tail batches such as m=28728/34920/4248 use cp.async for almost
    // all blocks without risking out-of-bound reads or writes.
    if (block_m + DC_CP64x128_BM > p.m ||
        block_n + DC_CP64x128_BN > p.n ||
        (p.k % DC_CP64x128_K_STAGE) != 0) {
        neugn_device_callable_linear_tile_64x128_smem(p, smem_base);
        return;
    }

    wmma::fragment<wmma::accumulator, DC_64x128_WM, DC_64x128_WN, DC_CP64x128_BK, float> c_frag[DC_64x128_FRAGS_PER_WARP];
#pragma unroll
    for (int f = 0; f < DC_64x128_FRAGS_PER_WARP; ++f) wmma::fill_fragment(c_frag[f], 0.0f);

    neugn_dc_load_64x128_stage_cp_async(p.x, p.w, As[0], Bs[0], block_m, block_n, 0, p.k);
    neugn_dc_cp_async_commit();

    const int num_stages = p.k / DC_CP64x128_K_STAGE;
    for (int stage_idx = 0; stage_idx < num_stages; ++stage_idx) {
        const int smem_stage = stage_idx & 1;
        const int next_stage = smem_stage ^ 1;
        const int next_tk = (stage_idx + 1) * DC_CP64x128_K_STAGE;

        neugn_dc_cp_async_wait_all();
        __syncthreads();

        if (stage_idx + 1 < num_stages) {
            neugn_dc_load_64x128_stage_cp_async(p.x, p.w, As[next_stage], Bs[next_stage], block_m, block_n, next_tk, p.k);
            neugn_dc_cp_async_commit();
        }

#pragma unroll
        for (int kk = 0; kk < DC_CP64x128_K_STAGE; kk += DC_CP64x128_BK) {
#pragma unroll
            for (int f = 0; f < DC_64x128_FRAGS_PER_WARP; ++f) {
                const int tile_id = warp_id + f * DC_64x128_WARPS;
                const int tile_m = tile_id >> 3;
                const int tile_n = tile_id & 7;
                wmma::fragment<wmma::matrix_a, DC_64x128_WM, DC_64x128_WN, DC_CP64x128_BK, wmma::precision::tf32, wmma::row_major> a_frag;
                wmma::fragment<wmma::matrix_b, DC_64x128_WM, DC_64x128_WN, DC_CP64x128_BK, wmma::precision::tf32, wmma::col_major> b_frag;
                wmma::load_matrix_sync(a_frag, As[smem_stage] + tile_m * DC_64x128_WM * DC_CP64x128_A_LD + kk, DC_CP64x128_A_LD);
                wmma::load_matrix_sync(b_frag, Bs[smem_stage] + tile_n * DC_64x128_WN * DC_CP64x128_B_LD + kk, DC_CP64x128_B_LD);
                wmma::mma_sync(c_frag[f], a_frag, b_frag, c_frag[f]);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int f = 0; f < DC_64x128_FRAGS_PER_WARP; ++f) {
        const int tile_id = warp_id + f * DC_64x128_WARPS;
        const int tile_m = tile_id >> 3;
        const int tile_n = tile_id & 7;
        const int tile_row = block_m + tile_m * DC_64x128_WM;
        const int tile_col = block_n + tile_n * DC_64x128_WN;
        wmma::store_matrix_sync(p.y + tile_row * p.n + tile_col, c_frag[f], p.n, wmma::mem_row_major);
    }
#else
    (void)p; (void)smem_base;
#endif
}


__device__ void neugn_device_callable_linear_tile_64x256_cp_async_smem(
    const NeuGNDeviceCallableLinearParams& p,
    void* smem_base)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    float* smem = reinterpret_cast<float*>(smem_base);
    float* As0 = smem;
    float* As1 = As0 + DC_CP64x256_BM * DC_CP64x256_A_LD;
    float* Bs0 = As1 + DC_CP64x256_BM * DC_CP64x256_A_LD;
    float* Bs1 = Bs0 + DC_CP64x256_BN * DC_CP64x256_B_LD;
    float* As[2] = {As0, As1};
    float* Bs[2] = {Bs0, Bs1};

    const int warp_id = threadIdx.x >> 5;
    const int warp_row = warp_id >> 2; // 0..1
    const int warp_col = warp_id & 3;  // 0..3
    const int block_m = neugn_dc_tile_m(p, DC_CP64x256_BM);
    const int block_n = neugn_dc_tile_n(p, DC_CP64x256_BN);

    wmma::fragment<wmma::accumulator, 16, 16, DC_CP64x256_BK, float> c_frag[2][4];
#pragma unroll
    for (int fr = 0; fr < 2; ++fr) {
#pragma unroll
        for (int fc = 0; fc < 4; ++fc) {
            wmma::fill_fragment(c_frag[fr][fc], 0.0f);
        }
    }

    neugn_dc_load_stage_cp_async_generic<DC_CP64x256_BM, DC_CP64x256_BN, DC_CP64x256_K_STAGE,
        DC_CP64x256_A_LD, DC_CP64x256_B_LD>(
        p.x, p.w, As[0], Bs[0], block_m, block_n, 0, p.k);
    neugn_dc_cp_async_commit();

    const int num_stages = p.k / DC_CP64x256_K_STAGE;
    for (int stage_idx = 0; stage_idx < num_stages; ++stage_idx) {
        const int smem_stage = stage_idx & 1;
        const int next_stage = smem_stage ^ 1;
        const int next_tk = (stage_idx + 1) * DC_CP64x256_K_STAGE;

        neugn_dc_cp_async_wait_all();
        __syncthreads();

        if (stage_idx + 1 < num_stages) {
            neugn_dc_load_stage_cp_async_generic<DC_CP64x256_BM, DC_CP64x256_BN, DC_CP64x256_K_STAGE,
                DC_CP64x256_A_LD, DC_CP64x256_B_LD>(
                p.x, p.w, As[next_stage], Bs[next_stage], block_m, block_n, next_tk, p.k);
            neugn_dc_cp_async_commit();
        }

        wmma::fragment<wmma::matrix_a, 16, 16, DC_CP64x256_BK,
                       wmma::precision::tf32, wmma::row_major> a_frag[2][2];
        wmma::fragment<wmma::matrix_b, 16, 16, DC_CP64x256_BK,
                       wmma::precision::tf32, wmma::col_major> b_frag[2][4];

#pragma unroll
        for (int fr = 0; fr < 2; ++fr) {
            const float* a_tile = As[smem_stage] + (warp_row * 2 + fr) * 16 * DC_CP64x256_A_LD;
            wmma::load_matrix_sync(a_frag[0][fr], a_tile, DC_CP64x256_A_LD);
        }
#pragma unroll
        for (int fc = 0; fc < 4; ++fc) {
            const float* b_tile = Bs[smem_stage] + (warp_col * 4 + fc) * 16 * DC_CP64x256_B_LD;
            wmma::load_matrix_sync(b_frag[0][fc], b_tile, DC_CP64x256_B_LD);
        }

        constexpr int STEPS = DC_CP64x256_K_STAGE / DC_CP64x256_BK;
#pragma unroll
        for (int step = 0; step < STEPS - 1; ++step) {
            const int compute_idx = step & 1;
            const int load_idx = (step + 1) & 1;
            const int next_kk = (step + 1) * DC_CP64x256_BK;
#pragma unroll
            for (int fr = 0; fr < 2; ++fr) {
                const float* a_tile = As[smem_stage] + (warp_row * 2 + fr) * 16 * DC_CP64x256_A_LD + next_kk;
                wmma::load_matrix_sync(a_frag[load_idx][fr], a_tile, DC_CP64x256_A_LD);
            }
#pragma unroll
            for (int fc = 0; fc < 4; ++fc) {
                const float* b_tile = Bs[smem_stage] + (warp_col * 4 + fc) * 16 * DC_CP64x256_B_LD + next_kk;
                wmma::load_matrix_sync(b_frag[load_idx][fc], b_tile, DC_CP64x256_B_LD);
            }
#pragma unroll
            for (int fr = 0; fr < 2; ++fr) {
#pragma unroll
                for (int fc = 0; fc < 4; ++fc) {
                    wmma::mma_sync(c_frag[fr][fc], a_frag[compute_idx][fr], b_frag[compute_idx][fc], c_frag[fr][fc]);
                }
            }
        }
        const int last_idx = (STEPS - 1) & 1;
#pragma unroll
        for (int fr = 0; fr < 2; ++fr) {
#pragma unroll
            for (int fc = 0; fc < 4; ++fc) {
                wmma::mma_sync(c_frag[fr][fc], a_frag[last_idx][fr], b_frag[last_idx][fc], c_frag[fr][fc]);
            }
        }
        __syncthreads();
    }

    float* y_base = p.y + block_m * p.n + block_n;
    const int warp_row_offset = warp_row * 2 * 16 * p.n;
    const int warp_col_offset = warp_col * 4 * 16;
#pragma unroll
    for (int fr = 0; fr < 2; ++fr) {
#pragma unroll
        for (int fc = 0; fc < 4; ++fc) {
            const int offset = warp_row_offset + fr * 16 * p.n + warp_col_offset + fc * 16;
            wmma::store_matrix_sync(y_base + offset, c_frag[fr][fc], p.n, wmma::mem_row_major);
        }
    }
#else
    (void)p; (void)smem_base;
#endif
}


__device__ void neugn_device_callable_ffn_swiglu_tile_64x128_cp_async_smem(
    const NeuGNDeviceCallableFfnSwiGLUParams& p,
    void* smem_base)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    float* smem = reinterpret_cast<float*>(smem_base);
    float* As0 = smem;
    float* As1 = As0 + DC_FFN_SWIGLU_BM * DC_FFN_SWIGLU_A_LD;
    float* Bg0 = As1 + DC_FFN_SWIGLU_BM * DC_FFN_SWIGLU_A_LD;
    float* Bg1 = Bg0 + DC_FFN_SWIGLU_BN * DC_FFN_SWIGLU_B_LD;
    float* Bu0 = Bg1 + DC_FFN_SWIGLU_BN * DC_FFN_SWIGLU_B_LD;
    float* Bu1 = Bu0 + DC_FFN_SWIGLU_BN * DC_FFN_SWIGLU_B_LD;
    float* As[2] = {As0, As1};
    float* Bg[2] = {Bg0, Bg1};
    float* Bu[2] = {Bu0, Bu1};

    const int warp_id = threadIdx.x >> 5;
    const int block_m = (p.tile_m >= 0) ? p.tile_m : static_cast<int>(blockIdx.y) * DC_FFN_SWIGLU_BM;
    const int block_n = (p.tile_n >= 0) ? p.tile_n : static_cast<int>(blockIdx.x) * DC_FFN_SWIGLU_BN;

    wmma::fragment<wmma::accumulator, 16, 16, DC_FFN_SWIGLU_BK, float> gate_frag[DC_64x128_FRAGS_PER_WARP];
    wmma::fragment<wmma::accumulator, 16, 16, DC_FFN_SWIGLU_BK, float> up_frag[DC_64x128_FRAGS_PER_WARP];
#pragma unroll
    for (int f = 0; f < DC_64x128_FRAGS_PER_WARP; ++f) {
        wmma::fill_fragment(gate_frag[f], 0.0f);
        wmma::fill_fragment(up_frag[f], 0.0f);
    }

    neugn_dc_load_stage_cp_async_ffn_swiglu(
        p.x, p.w13, As[0], Bg[0], Bu[0], block_m, block_n, 0, p.dim, p.ffn_dim);
    neugn_dc_cp_async_commit();

    const int num_stages = p.dim / DC_FFN_SWIGLU_K_STAGE;
    for (int stage_idx = 0; stage_idx < num_stages; ++stage_idx) {
        const int smem_stage = stage_idx & 1;
        const int next_stage = smem_stage ^ 1;
        const int next_tk = (stage_idx + 1) * DC_FFN_SWIGLU_K_STAGE;

        neugn_dc_cp_async_wait_all();
        __syncthreads();

        if (stage_idx + 1 < num_stages) {
            neugn_dc_load_stage_cp_async_ffn_swiglu(
                p.x, p.w13, As[next_stage], Bg[next_stage], Bu[next_stage],
                block_m, block_n, next_tk, p.dim, p.ffn_dim);
            neugn_dc_cp_async_commit();
        }

#pragma unroll
        for (int kk = 0; kk < DC_FFN_SWIGLU_K_STAGE; kk += DC_FFN_SWIGLU_BK) {
#pragma unroll
            for (int f = 0; f < DC_64x128_FRAGS_PER_WARP; ++f) {
                const int tile_id = warp_id + f * DC_64x128_WARPS;
                const int tile_m = tile_id >> 3;
                const int tile_n = tile_id & 7;
                wmma::fragment<wmma::matrix_a, 16, 16, DC_FFN_SWIGLU_BK,
                               wmma::precision::tf32, wmma::row_major> a_frag;
                wmma::fragment<wmma::matrix_b, 16, 16, DC_FFN_SWIGLU_BK,
                               wmma::precision::tf32, wmma::col_major> bg_frag;
                wmma::fragment<wmma::matrix_b, 16, 16, DC_FFN_SWIGLU_BK,
                               wmma::precision::tf32, wmma::col_major> bu_frag;
                wmma::load_matrix_sync(a_frag,
                    As[smem_stage] + tile_m * 16 * DC_FFN_SWIGLU_A_LD + kk,
                    DC_FFN_SWIGLU_A_LD);
                wmma::load_matrix_sync(bg_frag,
                    Bg[smem_stage] + tile_n * 16 * DC_FFN_SWIGLU_B_LD + kk,
                    DC_FFN_SWIGLU_B_LD);
                wmma::load_matrix_sync(bu_frag,
                    Bu[smem_stage] + tile_n * 16 * DC_FFN_SWIGLU_B_LD + kk,
                    DC_FFN_SWIGLU_B_LD);
                wmma::mma_sync(gate_frag[f], a_frag, bg_frag, gate_frag[f]);
                wmma::mma_sync(up_frag[f], a_frag, bu_frag, up_frag[f]);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int f = 0; f < DC_64x128_FRAGS_PER_WARP; ++f) {
#pragma unroll
        for (int i = 0; i < gate_frag[f].num_elements; ++i) {
            const float g = gate_frag[f].x[i];
            gate_frag[f].x[i] = (g / (1.0f + __expf(-g))) * up_frag[f].x[i];
        }
        const int tile_id = warp_id + f * DC_64x128_WARPS;
        const int tile_m = tile_id >> 3;
        const int tile_n = tile_id & 7;
        const int tile_row = block_m + tile_m * 16;
        const int tile_col = block_n + tile_n * 16;
        wmma::store_matrix_sync(p.out + tile_row * p.ffn_dim + tile_col,
                                gate_frag[f], p.ffn_dim, wmma::mem_row_major);
    }
#else
    (void)p; (void)smem_base;
#endif
}

__device__ void neugn_device_callable_linear_tile_128x128_cp_async_smem(
    const NeuGNDeviceCallableLinearParams& p,
    void* smem_base)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    float* smem = reinterpret_cast<float*>(smem_base);
    float* As0 = smem;
    float* As1 = As0 + DC_CP128x128_BM * DC_CP128x128_A_LD;
    float* Bs0 = As1 + DC_CP128x128_BM * DC_CP128x128_A_LD;
    float* Bs1 = Bs0 + DC_CP128x128_BN * DC_CP128x128_B_LD;
    float* As[2] = {As0, As1};
    float* Bs[2] = {Bs0, Bs1};

    const int warp_id = threadIdx.x >> 5;
    const int warp_row = warp_id >> 2; // 0..1, each warp covers 64 rows
    const int warp_col = warp_id & 3;  // 0..3, each warp covers 32 cols
    const int block_m = neugn_dc_tile_m(p, DC_CP128x128_BM);
    const int block_n = neugn_dc_tile_n(p, DC_CP128x128_BN);

    wmma::fragment<wmma::accumulator, 16, 16, DC_CP128x128_BK, float> c_frag[4][2];
#pragma unroll
    for (int fr = 0; fr < 4; ++fr) {
#pragma unroll
        for (int fc = 0; fc < 2; ++fc) {
            wmma::fill_fragment(c_frag[fr][fc], 0.0f);
        }
    }

    neugn_dc_load_stage_cp_async_generic<DC_CP128x128_BM, DC_CP128x128_BN, DC_CP128x128_K_STAGE,
        DC_CP128x128_A_LD, DC_CP128x128_B_LD>(
        p.x, p.w, As[0], Bs[0], block_m, block_n, 0, p.k);
    neugn_dc_cp_async_commit();

    const int num_stages = p.k / DC_CP128x128_K_STAGE;
    for (int stage_idx = 0; stage_idx < num_stages; ++stage_idx) {
        const int smem_stage = stage_idx & 1;
        const int next_stage = smem_stage ^ 1;
        const int next_tk = (stage_idx + 1) * DC_CP128x128_K_STAGE;

        neugn_dc_cp_async_wait_all();
        __syncthreads();

        if (stage_idx + 1 < num_stages) {
            neugn_dc_load_stage_cp_async_generic<DC_CP128x128_BM, DC_CP128x128_BN, DC_CP128x128_K_STAGE,
                DC_CP128x128_A_LD, DC_CP128x128_B_LD>(
                p.x, p.w, As[next_stage], Bs[next_stage], block_m, block_n, next_tk, p.k);
            neugn_dc_cp_async_commit();
        }

#pragma unroll
        for (int kk = 0; kk < DC_CP128x128_K_STAGE; kk += DC_CP128x128_BK) {
#pragma unroll
            for (int fr = 0; fr < 4; ++fr) {
                wmma::fragment<wmma::matrix_a, 16, 16, DC_CP128x128_BK,
                               wmma::precision::tf32, wmma::row_major> a_frag;
                const float* a_tile = As[smem_stage] + (warp_row * 4 + fr) * 16 * DC_CP128x128_A_LD + kk;
                wmma::load_matrix_sync(a_frag, a_tile, DC_CP128x128_A_LD);
#pragma unroll
                for (int fc = 0; fc < 2; ++fc) {
                    wmma::fragment<wmma::matrix_b, 16, 16, DC_CP128x128_BK,
                                   wmma::precision::tf32, wmma::col_major> b_frag;
                    const float* b_tile = Bs[smem_stage] + (warp_col * 2 + fc) * 16 * DC_CP128x128_B_LD + kk;
                    wmma::load_matrix_sync(b_frag, b_tile, DC_CP128x128_B_LD);
                    wmma::mma_sync(c_frag[fr][fc], a_frag, b_frag, c_frag[fr][fc]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int fr = 0; fr < 4; ++fr) {
#pragma unroll
        for (int fc = 0; fc < 2; ++fc) {
            const int tile_row = block_m + (warp_row * 4 + fr) * 16;
            const int tile_col = block_n + (warp_col * 2 + fc) * 16;
            wmma::store_matrix_sync(p.y + tile_row * p.n + tile_col, c_frag[fr][fc], p.n, wmma::mem_row_major);
        }
    }
#else
    (void)p; (void)smem_base;
#endif
}

__device__ void neugn_device_callable_linear_tile(
    const NeuGNDeviceCallableLinearParams& p)
{
    extern __shared__ __align__(16) unsigned char smem_raw[];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    if (p.kind == NeuGNLinearKernelKind::WmmaTf32_64x256_CpAsync) {
        neugn_device_callable_linear_tile_64x256_cp_async_smem(p, smem_raw);
        return;
    }
    if (p.kind == NeuGNLinearKernelKind::WmmaTf32_128x128_CpAsync) {
        neugn_device_callable_linear_tile_128x128_cp_async_smem(p, smem_raw);
        return;
    }
    if (p.kind == NeuGNLinearKernelKind::WmmaTf32_64x128_CpAsync) {
        neugn_device_callable_linear_tile_64x128_cp_async_smem(p, smem_raw);
        return;
    }
    if (p.kind == NeuGNLinearKernelKind::WmmaTf32_64x128 ||
        p.kind == NeuGNLinearKernelKind::WmmaTf32_64x128_Tuned ||
        p.kind == NeuGNLinearKernelKind::WmmaTf32_64x128_BiasSplit ||
        p.kind == NeuGNLinearKernelKind::WmmaTf32_64x128_CpAsync_BiasSplit) {
        neugn_device_callable_linear_tile_64x128_smem(p, smem_raw);
        return;
    }
    if (p.kind == NeuGNLinearKernelKind::WmmaTf32_32x128) {
        neugn_device_callable_linear_tile_32x128_smem(p, smem_raw);
        return;
    }
    if (p.kind == NeuGNLinearKernelKind::WmmaTf32) {
        neugn_device_callable_linear_tile_32x64_smem(p, smem_raw);
        return;
    }
#endif
    if (p.kind == NeuGNLinearKernelKind::GemvRows) {
        neugn_device_callable_linear_tile_gemv_rows(p);
    } else {
        neugn_device_callable_linear_tile_simt_smem(p, smem_raw);
    }
}

__device__ void neugn_device_callable_linear_tile_64x64(
    const NeuGNDeviceCallableLinearParams& p)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    extern __shared__ __align__(16) unsigned char smem_raw[];
    neugn_device_callable_linear_tile_64x64_smem(p, smem_raw);
#else
    (void)p;
#endif
}

size_t neugn_device_callable_linear_smem_bytes(NeuGNLinearKernelKind kind) {
    if (kind == NeuGNLinearKernelKind::GemvRows) {
        return 0;
    }
    if (kind == NeuGNLinearKernelKind::Simt || kind == NeuGNLinearKernelKind::Auto) {
        return static_cast<size_t>(2 * 16 * 16) * sizeof(float);
    }
    if (kind == NeuGNLinearKernelKind::WmmaTf32_64x256_CpAsync) {
        return DC_CP64x256_SMEM_BYTES;
    }
    if (kind == NeuGNLinearKernelKind::WmmaTf32_128x128_CpAsync) {
        return DC_CP128x128_SMEM_BYTES;
    }
    if (kind == NeuGNLinearKernelKind::WmmaTf32_64x128_CpAsync) {
        return DC_CP64x128_SMEM_BYTES;
    }
    if (kind == NeuGNLinearKernelKind::WmmaTf32_64x128 ||
        kind == NeuGNLinearKernelKind::WmmaTf32_64x128_Tuned ||
        kind == NeuGNLinearKernelKind::WmmaTf32_64x128_BiasSplit ||
        kind == NeuGNLinearKernelKind::WmmaTf32_64x128_CpAsync_BiasSplit) {
        return static_cast<size_t>(DC_64x128_BM * DC_64x128_BK +
                                   DC_64x128_BN * DC_64x128_BK +
                                   DC_64x128_WARPS * DC_64x128_FRAGS_PER_WARP * DC_64x128_WM * DC_64x128_WN) * sizeof(float);
    }
    if (kind == NeuGNLinearKernelKind::WmmaTf32_32x128) {
        return static_cast<size_t>(DC_32x128_BM * DC_32x128_BK +
                                   DC_32x128_BN * DC_32x128_BK +
                                   DC_32x128_WARPS * DC_32x128_FRAGS_PER_WARP * DC_32x128_WM * DC_32x128_WN) * sizeof(float);
    }
    if (kind == NeuGNLinearKernelKind::WmmaTf32) {
        return static_cast<size_t>(2 * DC_32x64_BM * (DC_32x64_BK + DC_32x64_APAD) +
                                   2 * DC_32x64_BN * (DC_32x64_BK + DC_32x64_BPAD) +
                                   DC_32x64_WARPS * DC_32x64_WM * DC_32x64_WN) * sizeof(float);
    }
    return static_cast<size_t>(DC_64x64_BM * DC_64x64_BK +
                               DC_64x64_BN * DC_64x64_BK +
                               DC_64x64_WARPS * DC_64x64_FRAGS_PER_WARP * DC_64x64_WM * DC_64x64_WN) * sizeof(float);
}

size_t neugn_device_callable_linear_smem_bytes() {
    return neugn_device_callable_linear_smem_bytes(NeuGNLinearKernelKind::WmmaTf32_64x256_CpAsync);
}

static bool neugn_dc_current_device_supports_tf32_wmma() {
    static int cached = -1;
    if (cached >= 0) return cached != 0;
    int dev = 0;
    cudaError_t st = cudaGetDevice(&dev);
    if (st != cudaSuccess) { cached = 0; return false; }
    cudaDeviceProp prop{};
    st = cudaGetDeviceProperties(&prop, dev);
    cached = (st == cudaSuccess && prop.major >= 8) ? 1 : 0;
    return cached != 0;
}


size_t neugn_device_callable_attention_smem_bytes(int head_dim) {
    constexpr int BM = DC_ATTN_TILE_M;
    constexpr int BN = DC_ATTN_TILE_N;
    const int hd = std::max(0, head_dim);
    const int matrix_floats = 5 * BM * hd + 2 * BM * BN + 5 * BM;
    return static_cast<size_t>(matrix_floats) * sizeof(float);
}

size_t neugn_device_callable_attention32_smem_bytes() {
    constexpr int BM = DC_ATTN32_TILE_M;
    constexpr int BN = DC_ATTN32_TILE_N;
    constexpr int HD = DC_ATTN32_HEAD_DIM;
    const int matrix_floats = 5 * BM * HD + 2 * BM * BN + 5 * BM;
    return static_cast<size_t>(matrix_floats) * sizeof(float);
}

size_t neugn_device_callable_attention32_tile16_smem_bytes() {
    constexpr int BM = 16;
    constexpr int BN = DC_ATTN32_TILE_N;
    constexpr int HD = DC_ATTN32_HEAD_DIM;
    // Low-resource tile16 path stores PV directly back into acc_s.  It no
    // longer needs the extra [BM,HD] pv_s scratch buffer used by the older
    // CTA-wide attention kernel.  This cuts dynamic shared memory from about
    // 22.85KB to 18.85KB and removes one shared-memory read/add/write phase.
    const int matrix_floats = 4 * BM * HD + 2 * BM * BN + 5 * BM;
    return static_cast<size_t>(matrix_floats) * sizeof(float);
}

size_t neugn_device_callable_attention_scalar_smem_bytes(int seq) {
    return static_cast<size_t>(DC_THREADS / 32) * static_cast<size_t>(std::max(0, seq)) * sizeof(float);
}

// -----------------------------------------------------------------------------
// Optional op-level CUDA event profiling for non-linear/device-callable helper
// kernels.  Enable with NEUGN_DC_OP_PROFILE=1.  This deliberately synchronizes
// after each profiled launch and should only be used for diagnosis, not timing
// final end-to-end performance.
// -----------------------------------------------------------------------------
enum class NeuGNDCOpKind : int {
    DecoderInit = 0,
    BatchedDecoderInit,
    AttentionPackedQKV,
    RmsNorm,
    RmsNorm512Bf16,
    AddRmsNorm,
    AddRmsNorm512Bf16,
    AddRmsNormCopyRow,
    AddRmsNormCopyRow512Bf16,
    PackedSwiGLU,
    FfnSwiGLU,
    AddInplace,
    CopyRow,
    PackCandidateWeights,
    ScatterCandidateScores,
    CandidateDirectScores,
};

static const char* neugn_dc_op_kind_name(NeuGNDCOpKind kind) {
    switch (kind) {
        case NeuGNDCOpKind::DecoderInit: return "decoder_init";
        case NeuGNDCOpKind::BatchedDecoderInit: return "batched_decoder_init";
        case NeuGNDCOpKind::AttentionPackedQKV: return "attention_packed_qkv";
        case NeuGNDCOpKind::RmsNorm: return "rmsnorm";
        case NeuGNDCOpKind::RmsNorm512Bf16: return "rmsnorm512_bf16";
        case NeuGNDCOpKind::AddRmsNorm: return "add_rmsnorm";
        case NeuGNDCOpKind::AddRmsNorm512Bf16: return "add_rmsnorm512_bf16";
        case NeuGNDCOpKind::AddRmsNormCopyRow: return "add_rmsnorm_copy_row";
        case NeuGNDCOpKind::AddRmsNormCopyRow512Bf16: return "add_rmsnorm_copy_row512_bf16";
        case NeuGNDCOpKind::PackedSwiGLU: return "packed_swiglu";
        case NeuGNDCOpKind::FfnSwiGLU: return "ffn_swiglu_fused";
        case NeuGNDCOpKind::AddInplace: return "add_inplace";
        case NeuGNDCOpKind::CopyRow: return "copy_row";
        case NeuGNDCOpKind::PackCandidateWeights: return "pack_candidate_weights";
        case NeuGNDCOpKind::ScatterCandidateScores: return "scatter_candidate_scores";
        case NeuGNDCOpKind::CandidateDirectScores: return "candidate_direct_scores";
        default: return "unknown";
    }
}

struct NeuGNDCOpProfileKey {
    int op;
    int a;
    int b;
    int c;
    int d;
    bool operator==(const NeuGNDCOpProfileKey& other) const {
        return op == other.op && a == other.a && b == other.b && c == other.c && d == other.d;
    }
};

struct NeuGNDCOpProfileKeyHash {
    size_t operator()(const NeuGNDCOpProfileKey& key) const {
        uint64_t h = 1469598103934665603ull;
        auto mix = [&](uint64_t v) { h ^= v; h *= 1099511628211ull; };
        mix(static_cast<uint32_t>(key.op));
        mix(static_cast<uint32_t>(key.a));
        mix(static_cast<uint32_t>(key.b));
        mix(static_cast<uint32_t>(key.c));
        mix(static_cast<uint32_t>(key.d));
        return static_cast<size_t>(h);
    }
};

struct NeuGNDCOpProfileStats {
    long long calls = 0;
    double total_ms = 0.0;
    double logical_work = 0.0;
};

static std::mutex g_neugn_dc_op_profile_mutex;
static std::unordered_map<NeuGNDCOpProfileKey, NeuGNDCOpProfileStats, NeuGNDCOpProfileKeyHash>
    g_neugn_dc_op_profile;

static void neugn_dc_dump_op_profile() {
    std::lock_guard<std::mutex> lock(g_neugn_dc_op_profile_mutex);
    if (g_neugn_dc_op_profile.empty()) return;

    std::vector<std::pair<NeuGNDCOpProfileKey, NeuGNDCOpProfileStats>> rows;
    rows.reserve(g_neugn_dc_op_profile.size());
    for (const auto& kv : g_neugn_dc_op_profile) rows.push_back(kv);
    std::sort(rows.begin(), rows.end(), [](const auto& lhs, const auto& rhs) {
        if (lhs.second.total_ms != rhs.second.total_ms) return lhs.second.total_ms > rhs.second.total_ms;
        if (lhs.first.op != rhs.first.op) return lhs.first.op < rhs.first.op;
        if (lhs.first.a != rhs.first.a) return lhs.first.a < rhs.first.a;
        if (lhs.first.b != rhs.first.b) return lhs.first.b < rhs.first.b;
        if (lhs.first.c != rhs.first.c) return lhs.first.c < rhs.first.c;
        return lhs.first.d < rhs.first.d;
    });

    std::fprintf(stderr, "\n[NeuGN Device-Callable Op Profile]\n");
    std::fprintf(stderr,
        "op_name                        a        b        c        d      calls      total_ms       avg_us   work/µs\n");
    for (const auto& kv : rows) {
        const NeuGNDCOpProfileKey& key = kv.first;
        const NeuGNDCOpProfileStats& st = kv.second;
        const double avg_us = st.calls > 0 ? st.total_ms * 1000.0 / static_cast<double>(st.calls) : 0.0;
        const double work_per_us = st.total_ms > 0.0 ? st.logical_work / (st.total_ms * 1000.0) : 0.0;
        std::fprintf(stderr,
            "%-28s %8d %8d %8d %8d %10lld %13.4f %12.3f %9.2f\n",
            neugn_dc_op_kind_name(static_cast<NeuGNDCOpKind>(key.op)),
            key.a, key.b, key.c, key.d,
            st.calls, st.total_ms, avg_us, work_per_us);
    }
}

static bool neugn_dc_op_profile_enabled() {
    static int cached = -1;
    if (cached >= 0) return cached != 0;
    const char* env = std::getenv("NEUGN_DC_OP_PROFILE");
    if (!env) {
        cached = 0;
    } else {
        std::string v(env);
        cached = !(v == "0" || v == "false" || v == "FALSE" || v == "off" || v == "OFF") ? 1 : 0;
    }
    if (cached) {
        std::atexit(neugn_dc_dump_op_profile);
    }
    return cached != 0;
}

static void neugn_dc_record_op_profile(
    NeuGNDCOpKind op, int a, int b, int c, int d, double logical_work, float ms)
{
    NeuGNDCOpProfileKey key{static_cast<int>(op), a, b, c, d};
    std::lock_guard<std::mutex> lock(g_neugn_dc_op_profile_mutex);
    auto& st = g_neugn_dc_op_profile[key];
    st.calls += 1;
    st.total_ms += static_cast<double>(ms);
    st.logical_work += logical_work;
}

template <typename LaunchFn>
static void neugn_dc_profile_op_launch(
    NeuGNDCOpKind op, int a, int b, int c, int d, double logical_work, cudaStream_t stream, LaunchFn&& launch_fn)
{
    if (!neugn_dc_op_profile_enabled()) {
        launch_fn();
        return;
    }
    cudaEvent_t start{}, stop{};
    if (cudaEventCreate(&start) != cudaSuccess || cudaEventCreate(&stop) != cudaSuccess) {
        if (start) cudaEventDestroy(start);
        if (stop) cudaEventDestroy(stop);
        launch_fn();
        return;
    }
    cudaEventRecord(start, stream);
    launch_fn();
    cudaEventRecord(stop, stream);
    cudaEventSynchronize(stop);
    float ms = 0.0f;
    if (cudaGetLastError() == cudaSuccess) {
        cudaEventElapsedTime(&ms, start, stop);
        neugn_dc_record_op_profile(op, a, b, c, d, logical_work, ms);
    } else {
        cudaGetLastError();
    }
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
}


static int neugn_dc_max_optin_smem_bytes()
{
    static int cached = -1;
    if (cached >= 0) return cached;

    int dev = 0;
    cudaError_t st = cudaGetDevice(&dev);
    if (st != cudaSuccess) { cudaGetLastError(); cached = 0; return cached; }

    int max_optin_smem = 0;
    st = cudaDeviceGetAttribute(&max_optin_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    cached = (st == cudaSuccess) ? max_optin_smem : 0;
    if (st != cudaSuccess) cudaGetLastError();
    return cached;
}

template <typename KernelFn>
static bool neugn_dc_dynamic_smem_launch_supported(
    KernelFn kernel,
    size_t required_smem,
    int& cached_attr_smem)
{
    if (required_smem <= 48u * 1024u) return true;

    const int required = static_cast<int>(required_smem);
    if (cached_attr_smem >= required) return true;
    if (neugn_dc_max_optin_smem_bytes() < required) return false;

    cudaError_t st = cudaFuncSetAttribute(
        kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        required);
    if (st != cudaSuccess) { cudaGetLastError(); return false; }

    cached_attr_smem = required;
    return true;
}

static bool neugn_dc_attention_wrapper_smem_launch_supported(size_t required_smem) {
    static int cached_attr_smem = 0;
    return neugn_dc_dynamic_smem_launch_supported(
        neugn_device_callable_attention_wrapper_kernel,
        required_smem,
        cached_attr_smem);
}

static void launch_device_callable_batched_attention_packed_qkv_impl_cuda(
    const float* packed_qkv,
    float* ctx,
    void* ctx_lowp,
    int ctx_lowp_kind,
    int batch,
    int seq,
    int q_heads,
    int kv_heads,
    int head_dim,
    const int* valid_rows,
    cudaStream_t stream,
    int max_valid_rows)
{
    if (batch <= 0 || seq <= 0 || q_heads <= 0 || kv_heads <= 0 || head_dim <= 0) return;

    const int q_dim = q_heads * head_dim;
    const int kv_dim = kv_heads * head_dim;
    const int total_dim = q_dim + 2 * kv_dim;

    NeuGNDeviceCallableAttentionParams params{};
    params.q = packed_qkv;
    params.k = packed_qkv + q_dim;
    params.v = packed_qkv + q_dim + kv_dim;
    params.ctx = ctx;
    params.ctx_lowp = ctx_lowp;
    params.ctx_lowp_kind = ctx_lowp_kind;
    params.batch = batch;
    params.seq = seq;
    params.q_heads = q_heads;
    params.kv_heads = kv_heads;
    params.head_dim = head_dim;
    params.valid_rows = valid_rows;
    params.q_batch_stride = seq * total_dim;
    params.q_row_stride = total_dim;
    params.q_head_stride = head_dim;
    params.k_batch_stride = seq * total_dim;
    params.k_row_stride = total_dim;
    params.k_head_stride = head_dim;
    params.v_batch_stride = seq * total_dim;
    params.v_row_stride = total_dim;
    params.v_head_stride = head_dim;
    params.ctx_batch_stride = seq * q_dim;
    params.ctx_row_stride = q_dim;
    params.ctx_head_stride = head_dim;
    params.explicit_q_tile_start = -1;
    params.explicit_h = -1;
    params.explicit_b = -1;
    params.q_tile_m = 0;
    const bool bf16_ctx_available = (ctx_lowp_kind == 2 && ctx_lowp != nullptr);
    // Fixed default attention-memory optimization.
    params.skip_ctx_fp32 = bf16_ctx_available ? 1 : 0;
    params.skip_invalid_q_tiles = 1;
    const bool shrink_grid = true;
    int effective_seq = seq;
    if (shrink_grid && max_valid_rows > 0 && max_valid_rows < seq) effective_seq = max_valid_rows;
    if (effective_seq < 1) effective_seq = 1;
    static bool printed_memopt = false;
    if (!printed_memopt && (params.skip_ctx_fp32 || effective_seq < seq)) {
        printed_memopt = true;
        std::cout << "[NeuGN] attention memory optimization enabled: "
                  << "ctx_bf16_only=" << params.skip_ctx_fp32
                  << ", valid_grid_seq=" << effective_seq
                  << "/" << seq << std::endl;
    }

    const bool tf32_shape = neugn_dc_current_device_supports_tf32_wmma() &&
        head_dim <= DC_ATTN_MAX_HEAD_DIM &&
        ((head_dim & 15) == 0) &&
        ((q_heads % kv_heads) == 0) &&
        q_heads <= 65535 &&
        batch <= 65535;

    if (tf32_shape && head_dim == DC_ATTN32_HEAD_DIM && seq <= 72) {
        if (NEUGN_DC_DEFAULT_ATTN32_TILE16_128) {
            const int q_tiles16 = (effective_seq + 16 - 1) / 16;
            if (q_tiles16 > 0 && q_tiles16 <= 65535) {
                const size_t smem = neugn_device_callable_attention32_tile16_smem_bytes();
                const dim3 grid(q_tiles16, q_heads, batch);
                static bool printed_attn16 = false;
                if (!printed_attn16) {
                    printed_attn16 = true;
                    std::cout << "[NeuGN] attention32 low-resource Tensor Core path enabled by default: "
                              << "tile_m=16, threads=128, smem=" << smem << std::endl;
                }
                neugn_dc_profile_op_launch(
                    NeuGNDCOpKind::AttentionPackedQKV, batch, seq, q_heads, head_dim,
                    static_cast<double>(batch) * q_heads * seq * seq * head_dim * 2.0,
                    stream, [&]() {
                        neugn_device_callable_attention32_tile16_128_wrapper_kernel<<<grid, 128, smem, stream>>>(params);
                    });
                return;
            }
        }
        const int q_tiles32 = (effective_seq + DC_ATTN32_TILE_M - 1) / DC_ATTN32_TILE_M;
        if (q_tiles32 > 0 && q_tiles32 <= 65535) {
            const size_t smem = neugn_device_callable_attention32_smem_bytes();
            const dim3 grid(q_tiles32, q_heads, batch);
            neugn_dc_profile_op_launch(
                NeuGNDCOpKind::AttentionPackedQKV, batch, seq, q_heads, head_dim,
                static_cast<double>(batch) * q_heads * seq * seq * head_dim * 2.0,
                stream, [&]() {
                    neugn_device_callable_attention32_wrapper_kernel<<<grid, DC_THREADS, smem, stream>>>(params);
                });
            return;
        }
    }

    if (tf32_shape) {
        const int q_tiles = (effective_seq + DC_ATTN_TILE_M - 1) / DC_ATTN_TILE_M;
        if (q_tiles > 0 && q_tiles <= 65535) {
            const size_t smem = neugn_device_callable_attention_smem_bytes(head_dim);
            if (neugn_dc_attention_wrapper_smem_launch_supported(smem)) {
                const dim3 grid(q_tiles, q_heads, batch);
                neugn_dc_profile_op_launch(
                    NeuGNDCOpKind::AttentionPackedQKV, batch, seq, q_heads, head_dim,
                    static_cast<double>(batch) * q_heads * seq * seq * head_dim * 2.0,
                    stream, [&]() {
                        neugn_device_callable_attention_wrapper_kernel<<<grid, DC_THREADS, smem, stream>>>(params);
                    });
                return;
            }
        }
    }

    const int warps_needed = batch * q_heads * seq;
    const int blocks = std::min(65535, (warps_needed * 32 + DC_THREADS - 1) / DC_THREADS);
    if (blocks > 0) {
        const size_t smem = neugn_device_callable_attention_scalar_smem_bytes(seq);
        neugn_dc_profile_op_launch(
            NeuGNDCOpKind::AttentionPackedQKV, batch, seq, q_heads, head_dim,
            static_cast<double>(batch) * q_heads * seq * seq * head_dim * 2.0,
            stream, [&]() {
                neugn_device_callable_attention_scalar_wrapper_kernel<<<blocks, DC_THREADS, smem, stream>>>(params);
            });
    }
}

void launch_device_callable_batched_attention_packed_qkv_cuda(
    const float* packed_qkv,
    float* ctx,
    int batch,
    int seq,
    int q_heads,
    int kv_heads,
    int head_dim,
    const int* valid_rows,
    cudaStream_t stream,
    int max_valid_rows)
{
    launch_device_callable_batched_attention_packed_qkv_impl_cuda(
        packed_qkv, ctx, nullptr, 0, batch, seq, q_heads, kv_heads,
        head_dim, valid_rows, stream, max_valid_rows);
}

void launch_device_callable_batched_attention_packed_qkv_lowp_ctx_cuda(
    const float* packed_qkv,
    float* ctx,
    void* ctx_lowp,
    int batch,
    int seq,
    int q_heads,
    int kv_heads,
    int head_dim,
    const int* valid_rows,
    int lowp_kind,
    cudaStream_t stream,
    int max_valid_rows)
{
    launch_device_callable_batched_attention_packed_qkv_impl_cuda(
        packed_qkv, ctx, ctx_lowp, lowp_kind, batch, seq, q_heads, kv_heads,
        head_dim, valid_rows, stream, max_valid_rows);
}

static bool neugn_dc_wrapper_smem_launch_supported(size_t required_smem) {
    static int cached_max_optin = -1;
    static int cached_attr_smem = 0;
    const int required = static_cast<int>(required_smem);

    if (cached_attr_smem >= required) return true;

    if (cached_max_optin < 0) {
        int dev = 0;
        cudaError_t st = cudaGetDevice(&dev);
        if (st != cudaSuccess) { cudaGetLastError(); cached_max_optin = 0; return false; }
        int max_optin_smem = 0;
        st = cudaDeviceGetAttribute(&max_optin_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
        cached_max_optin = (st == cudaSuccess) ? max_optin_smem : 0;
        if (st != cudaSuccess) cudaGetLastError();
    }
    if (cached_max_optin < required) return false;

    // The same wrapper kernel hosts every device-callable tile.  Set the opt-in
    // size only when a larger tile is first selected; repeated cudaFuncSetAttribute
    // calls are pure host-side overhead in batched/fused inference.
    cudaError_t st = cudaFuncSetAttribute(
        neugn_device_callable_linear_wrapper_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        required);
    if (st != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    cached_attr_smem = required;
    return true;
}

static bool neugn_dc_cp_async_64x128_launch_supported() {
    return neugn_dc_wrapper_smem_launch_supported(DC_CP64x128_SMEM_BYTES);
}

static bool neugn_dc_cp_async_64x256_launch_supported() {
    return neugn_dc_wrapper_smem_launch_supported(DC_CP64x256_SMEM_BYTES);
}

static bool neugn_dc_cp_async_128x128_launch_supported() {
    return neugn_dc_wrapper_smem_launch_supported(DC_CP128x128_SMEM_BYTES);
}



static const char* neugn_dc_linear_kernel_kind_name(NeuGNLinearKernelKind kind) {
    switch (kind) {
        case NeuGNLinearKernelKind::Auto: return "auto";
        case NeuGNLinearKernelKind::Simt: return "simt";
        case NeuGNLinearKernelKind::GemvRows: return "gemv_rows";
        case NeuGNLinearKernelKind::WmmaTf32: return "wmma_tf32_32x64";
        case NeuGNLinearKernelKind::WmmaTf32_64x128: return "wmma_tf32_64x128";
        case NeuGNLinearKernelKind::WmmaTf32_64x128_Tuned: return "wmma_tf32_64x128_tuned";
        case NeuGNLinearKernelKind::WmmaTf32_32x128: return "wmma_tf32_32x128";
        case NeuGNLinearKernelKind::WmmaTf32_64x128_BiasSplit: return "wmma_tf32_64x128_bias";
        case NeuGNLinearKernelKind::WmmaTf32_64x128_CpAsync: return "wmma_tf32_64x128_cp_async";
        case NeuGNLinearKernelKind::WmmaTf32_64x256_CpAsync: return "wmma_tf32_64x256_cp_async";
        case NeuGNLinearKernelKind::WmmaTf32_128x128_CpAsync: return "wmma_tf32_128x128_cp_async";
        case NeuGNLinearKernelKind::WmmaTf32_64x128_CpAsync_SwiGLU: return "wmma_tf32_64x128_cp_async_swiglu";
        case NeuGNLinearKernelKind::WmmaBf16_64x128: return "wmma_bf16_64x128_guarded";
        case NeuGNLinearKernelKind::WmmaBf16_64x128_CpAsync: return "wmma_bf16_64x128_cp_async";
        case NeuGNLinearKernelKind::WmmaBf16_64x256_CpAsync: return "wmma_bf16_64x256_cp_async";
        case NeuGNLinearKernelKind::WmmaBf16_128x128_CpAsync: return "wmma_bf16_128x128_cp_async";
        case NeuGNLinearKernelKind::WmmaBf16_64x128_CpAsync_SwiGLU: return "wmma_bf16_64x128_cp_async_swiglu";
        case NeuGNLinearKernelKind::WmmaBf16_128x128_CpAsync_SwiGLU: return "wmma_bf16_128x128_cp_async_swiglu";
        case NeuGNLinearKernelKind::WmmaBf16_128x64_CpAsync_SwiGLU: return "wmma_bf16_128x64_cp_async_swiglu_lowres";
        case NeuGNLinearKernelKind::WmmaTf32_64x128_CpAsync_BiasSplit: return "wmma_tf32_64x128_cp_async_bias";
        default: return "unknown";
    }
}

struct NeuGNDCLinearProfileKey {
    int m;
    int k;
    int n;
    int act;
    int has_bias;
    int kind;

    bool operator==(const NeuGNDCLinearProfileKey& other) const {
        return m == other.m && k == other.k && n == other.n && act == other.act &&
               has_bias == other.has_bias && kind == other.kind;
    }
};

struct NeuGNDCLinearProfileKeyHash {
    size_t operator()(const NeuGNDCLinearProfileKey& key) const {
        uint64_t h = 1469598103934665603ull;
        auto mix = [&](uint64_t v) { h ^= v; h *= 1099511628211ull; };
        mix(static_cast<uint32_t>(key.m));
        mix(static_cast<uint32_t>(key.k));
        mix(static_cast<uint32_t>(key.n));
        mix(static_cast<uint32_t>(key.act));
        mix(static_cast<uint32_t>(key.has_bias));
        mix(static_cast<uint32_t>(key.kind));
        return static_cast<size_t>(h);
    }
};

struct NeuGNDCLinearProfileStats {
    long long calls = 0;
    double total_ms = 0.0;
    double useful_flop = 0.0;
    double tile_flop = 0.0;
};

static std::mutex g_neugn_dc_linear_profile_mutex;
static std::unordered_map<NeuGNDCLinearProfileKey, NeuGNDCLinearProfileStats, NeuGNDCLinearProfileKeyHash>
    g_neugn_dc_linear_profile;

static long long neugn_dc_ceil_div_ll(long long a, long long b) {
    return (a + b - 1) / b;
}

static double neugn_dc_linear_padded_flops(NeuGNLinearKernelKind kind, int m, int k, int n) {
    long long bm = 1, bn = 1, bk = 1;
    switch (kind) {
        case NeuGNLinearKernelKind::GemvRows:
            return 2.0 * static_cast<double>(m) * static_cast<double>(k) * static_cast<double>(n);
        case NeuGNLinearKernelKind::Simt:
        case NeuGNLinearKernelKind::Auto:
            bm = 16; bn = 16; bk = 16; break;
        case NeuGNLinearKernelKind::WmmaTf32:
            bm = DC_32x64_BM; bn = DC_32x64_BN; bk = DC_32x64_BK; break;
        case NeuGNLinearKernelKind::WmmaTf32_32x128:
            bm = DC_32x128_BM; bn = DC_32x128_BN; bk = DC_32x128_BK; break;
        case NeuGNLinearKernelKind::WmmaTf32_64x128:
        case NeuGNLinearKernelKind::WmmaTf32_64x128_Tuned:
        case NeuGNLinearKernelKind::WmmaTf32_64x128_BiasSplit:
        case NeuGNLinearKernelKind::WmmaTf32_64x128_CpAsync_BiasSplit:
            bm = DC_64x128_BM; bn = DC_64x128_BN; bk = DC_64x128_BK; break;
        case NeuGNLinearKernelKind::WmmaTf32_64x128_CpAsync:
            bm = DC_CP64x128_BM; bn = DC_CP64x128_BN; bk = DC_CP64x128_K_STAGE; break;
        case NeuGNLinearKernelKind::WmmaTf32_64x256_CpAsync:
            bm = DC_CP64x256_BM; bn = DC_CP64x256_BN; bk = DC_CP64x256_K_STAGE; break;
        case NeuGNLinearKernelKind::WmmaTf32_128x128_CpAsync:
            bm = DC_CP128x128_BM; bn = DC_CP128x128_BN; bk = DC_CP128x128_K_STAGE; break;
        case NeuGNLinearKernelKind::WmmaTf32_64x128_CpAsync_SwiGLU:
            bm = DC_FFN_SWIGLU_BM; bn = 2 * DC_FFN_SWIGLU_BN; bk = DC_FFN_SWIGLU_K_STAGE; break;
        case NeuGNLinearKernelKind::WmmaBf16_64x128:
            bm = DC_LOWP64x128_BM; bn = DC_LOWP64x128_BN; bk = DC_LOWP64x128_BK; break;
        case NeuGNLinearKernelKind::WmmaBf16_64x128_CpAsync:
            bm = DC_BF16_CP64x128_BM; bn = DC_BF16_CP64x128_BN; bk = DC_BF16_CP64x128_K_STAGE; break;
        case NeuGNLinearKernelKind::WmmaBf16_64x256_CpAsync:
            bm = DC_BF16_CP64x256_BM; bn = DC_BF16_CP64x256_BN; bk = DC_BF16_CP64x256_K_STAGE; break;
        case NeuGNLinearKernelKind::WmmaBf16_128x128_CpAsync:
            bm = DC_BF16_CP128x128_BM; bn = DC_BF16_CP128x128_BN; bk = DC_BF16_CP128x128_K_STAGE; break;
        case NeuGNLinearKernelKind::WmmaBf16_64x128_CpAsync_SwiGLU:
            bm = DC_BF16_FFN_SWIGLU_BM; bn = 2 * DC_BF16_FFN_SWIGLU_BN; bk = DC_BF16_FFN_SWIGLU_K_STAGE; break;
        case NeuGNLinearKernelKind::WmmaBf16_128x128_CpAsync_SwiGLU:
            bm = DC_BF16_FFN_SWIGLU128_BM; bn = 2 * DC_BF16_FFN_SWIGLU128_BN; bk = DC_BF16_FFN_SWIGLU128_K_STAGE; break;
        case NeuGNLinearKernelKind::WmmaBf16_128x64_CpAsync_SwiGLU:
            bm = DC_BF16_FFN_SWIGLU128x64_BM; bn = 2 * DC_BF16_FFN_SWIGLU128x64_BN; bk = DC_BF16_FFN_SWIGLU128x64_K_STAGE; break;
        default:
            bm = 16; bn = 16; bk = 16; break;
    }
    const long long mp = neugn_dc_ceil_div_ll(m, bm) * bm;
    const long long np = neugn_dc_ceil_div_ll(n, bn) * bn;
    const long long kp = neugn_dc_ceil_div_ll(k, bk) * bk;
    return 2.0 * static_cast<double>(mp) * static_cast<double>(kp) * static_cast<double>(np);
}

static void neugn_dc_dump_linear_profile() {
    std::lock_guard<std::mutex> lock(g_neugn_dc_linear_profile_mutex);
    if (g_neugn_dc_linear_profile.empty()) return;

    std::fprintf(stderr, "\n[NeuGN Device-Callable Linear Profile]\n");
    std::fprintf(stderr,
        "backend                             act bias          m        k        n      calls      total_ms       avg_us  useful_GF/s    tile_GF/s  tile_eff\n");
    for (const auto& kv : g_neugn_dc_linear_profile) {
        const NeuGNDCLinearProfileKey& key = kv.first;
        const NeuGNDCLinearProfileStats& st = kv.second;
        const double avg_us = st.calls > 0 ? st.total_ms * 1000.0 / static_cast<double>(st.calls) : 0.0;
        const double useful_gflops = st.total_ms > 0.0 ? st.useful_flop / (st.total_ms * 1.0e6) : 0.0;
        const double tile_gflops = st.total_ms > 0.0 ? st.tile_flop / (st.total_ms * 1.0e6) : 0.0;
        const double tile_eff = st.tile_flop > 0.0 ? st.useful_flop / st.tile_flop : 0.0;
        std::fprintf(stderr,
            "%-35s %3d %4d %10d %8d %8d %10lld %13.4f %12.3f %12.2f %12.2f %9.3f\n",
            neugn_dc_linear_kernel_kind_name(static_cast<NeuGNLinearKernelKind>(key.kind)),
            key.act,
            key.has_bias,
            key.m,
            key.k,
            key.n,
            st.calls,
            st.total_ms,
            avg_us,
            useful_gflops,
            tile_gflops,
            tile_eff);
    }
}

static bool neugn_dc_linear_profile_enabled() {
    static int cached = -1;
    if (cached >= 0) return cached != 0;
    const char* env = std::getenv("NEUGN_DC_LINEAR_PROFILE");
    if (!env) {
        cached = 0;
    } else {
        std::string v(env);
        cached = !(v == "0" || v == "false" || v == "FALSE" || v == "off" || v == "OFF") ? 1 : 0;
    }
    if (cached) {
        std::atexit(neugn_dc_dump_linear_profile);
    }
    return cached != 0;
}

static void neugn_dc_record_linear_profile(
    NeuGNLinearKernelKind kind,
    int m,
    int k,
    int n,
    NeuGNLinearAct act,
    bool has_bias,
    float ms)
{
    NeuGNDCLinearProfileKey key{m, k, n, static_cast<int>(act), has_bias ? 1 : 0, static_cast<int>(kind)};
    std::lock_guard<std::mutex> lock(g_neugn_dc_linear_profile_mutex);
    auto& st = g_neugn_dc_linear_profile[key];
    st.calls += 1;
    st.total_ms += static_cast<double>(ms);
    st.useful_flop += 2.0 * static_cast<double>(m) * static_cast<double>(k) * static_cast<double>(n);
    st.tile_flop += neugn_dc_linear_padded_flops(kind, m, k, n);
}

NeuGNLinearKernelKind neugn_select_device_callable_linear_kernel(
    int m,
    int k,
    int n,
    NeuGNLinearAct act,
    bool has_bias)
{
    if (m <= 0 || k <= 0 || n <= 0) return NeuGNLinearKernelKind::Auto;

    // Tiny-M candidate-only batches are latency dominated.  A warp-per-output
    // GEMV stays device-callable and avoids launching a low-occupancy WMMA tile
    // that mostly computes padded rows.
    if (m <= 4 && k <= 512 && n <= 2048) {
        return NeuGNLinearKernelKind::GemvRows;
    }

    if (!neugn_dc_current_device_supports_tf32_wmma()) return NeuGNLinearKernelKind::Simt;


    const int act_i = static_cast<int>(act);

    // Match the current host-side main path exactly: wide-N decoder FFN GEMMs
    // should use the 64x256 cp.async Tensor Core tile, not the older 64x128 tile.
    if (!has_bias && act_i == static_cast<int>(NeuGNLinearAct::None) &&
        m >= 4096 && n >= 1536 && k >= 256 &&
        (m % 64) == 0 && (n % 256) == 0 && (k % 32) == 0 &&
        neugn_dc_cp_async_64x256_launch_supported()) {
        return NeuGNLinearKernelKind::WmmaTf32_64x256_CpAsync;
    }

    // Match the host-side narrow-N main path for N=512 decoder projections.
    if (!has_bias && act_i == static_cast<int>(NeuGNLinearAct::None) &&
        m >= 4096 && n == 512 && k >= 256 &&
        (m % 128) == 0 && (n % 128) == 0 && (k % 32) == 0 &&
        neugn_dc_cp_async_128x128_launch_supported()) {
        return NeuGNLinearKernelKind::WmmaTf32_128x128_CpAsync;
    }

    // Tail batches are usually not multiples of 64/128 in M.  The 64x128
    // cp.async kernel now guards its boundary tile by falling back to the safe
    // 64x128 WMMA path, so do not reject those shapes at selector time.  This
    // specifically moves tail decoder GEMMs like m=28728/34920/4248 away from
    // the much slower 64x128_tuned path while preserving correctness.
    if (!has_bias && act_i == static_cast<int>(NeuGNLinearAct::None) &&
        m >= 4096 && n >= 512 && k >= 256 &&
        (n % 128) == 0 && (k % 32) == 0 &&
        neugn_dc_cp_async_64x128_launch_supported()) {
        return NeuGNLinearKernelKind::WmmaTf32_64x128_CpAsync;
    }

    // Bias-split cannot launch a second epilogue kernel from a future fused
    // kernel.  Keep it device-callable by computing bias in the 64x128 tile.
    if (has_bias && act_i == static_cast<int>(NeuGNLinearAct::None) &&
        n >= 4096 && m >= 64 && k >= 256) {
        return NeuGNLinearKernelKind::WmmaTf32_64x128_BiasSplit;
    }

    if (act != NeuGNLinearAct::None && n <= 1024) {
        return NeuGNLinearKernelKind::WmmaTf32;
    }

    if (!has_bias && act_i == static_cast<int>(NeuGNLinearAct::None) &&
        m >= 32768 && k >= 1024 && n <= 512) {
        return NeuGNLinearKernelKind::WmmaTf32;
    }

    if (m >= 512 && n >= 512 && k >= 256) {
        return NeuGNLinearKernelKind::WmmaTf32_64x128_Tuned;
    }

    if (m >= 256 && k <= 256 && n >= 256) {
        return NeuGNLinearKernelKind::WmmaTf32_32x128;
    }

    if (k >= 8 && n >= 16) {
        return NeuGNLinearKernelKind::WmmaTf32;
    }

    return NeuGNLinearKernelKind::Simt;
}

void launch_device_callable_linear_cuda(
    const float* x,
    const float* w,
    const float* b,
    float* y,
    int m,
    int k,
    int n,
    NeuGNLinearAct act,
    cudaStream_t stream)
{
    if (m <= 0 || k <= 0 || n <= 0) return;

    NeuGNLinearKernelKind kind = neugn_select_device_callable_linear_kernel(m, k, n, act, b != nullptr);
    NeuGNDeviceCallableLinearParams params{};
    params.x = x;
    params.w = w;
    params.b = b;
    params.y = y;
    params.m = m;
    params.k = k;
    params.n = n;
    params.act = act;
    params.tile_m = -1;
    params.tile_n = -1;
    params.kind = kind;

    int bm = DC_64x64_BM;
    int bn = DC_64x64_BN;
    if (kind == NeuGNLinearKernelKind::WmmaTf32_64x256_CpAsync) {
        bm = DC_CP64x256_BM;
        bn = DC_CP64x256_BN;
    } else if (kind == NeuGNLinearKernelKind::WmmaTf32_128x128_CpAsync) {
        bm = DC_CP128x128_BM;
        bn = DC_CP128x128_BN;
    } else if (kind == NeuGNLinearKernelKind::WmmaTf32_64x128_CpAsync ||
               kind == NeuGNLinearKernelKind::WmmaTf32_64x128 ||
               kind == NeuGNLinearKernelKind::WmmaTf32_64x128_Tuned ||
               kind == NeuGNLinearKernelKind::WmmaTf32_64x128_BiasSplit ||
               kind == NeuGNLinearKernelKind::WmmaTf32_64x128_CpAsync_BiasSplit) {
        bm = DC_64x128_BM;
        bn = DC_64x128_BN;
    } else if (kind == NeuGNLinearKernelKind::WmmaTf32_32x128) {
        bm = DC_32x128_BM;
        bn = DC_32x128_BN;
    } else if (kind == NeuGNLinearKernelKind::WmmaTf32) {
        bm = DC_32x64_BM;
        bn = DC_32x64_BN;
    } else if (kind == NeuGNLinearKernelKind::GemvRows) {
        bm = 1;
        bn = 8;
    } else {
        kind = NeuGNLinearKernelKind::Simt;
        params.kind = kind;
        bm = 16;
        bn = 16;
    }

    dim3 block(DC_THREADS);
    dim3 grid;
    if (kind == NeuGNLinearKernelKind::GemvRows) {
        grid = dim3((m * n + 7) / 8, 1, 1);
    } else {
        grid = dim3((n + bn - 1) / bn, (m + bm - 1) / bm, 1);
    }

    const size_t smem_bytes = neugn_device_callable_linear_smem_bytes(kind);
    if (smem_bytes > 48 * 1024) {
        // Required for 64x256 and 128x128 cp.async device-callable tiles.
        if (!neugn_dc_wrapper_smem_launch_supported(smem_bytes)) {
            params.kind = NeuGNLinearKernelKind::WmmaTf32_64x128_Tuned;
            kind = params.kind;
            bm = DC_64x128_BM;
            bn = DC_64x128_BN;
            grid = dim3((n + bn - 1) / bn, (m + bm - 1) / bm, 1);
        }
    }

    const size_t launch_smem = neugn_device_callable_linear_smem_bytes(kind);
    if (!neugn_dc_linear_profile_enabled()) {
        neugn_device_callable_linear_wrapper_kernel<<<grid, block, launch_smem, stream>>>(params);
        return;
    }

    cudaEvent_t start{}, stop{};
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start, stream);
    neugn_device_callable_linear_wrapper_kernel<<<grid, block, launch_smem, stream>>>(params);
    cudaEventRecord(stop, stream);
    cudaEventSynchronize(stop);
    float ms = 0.0f;
    if (cudaGetLastError() == cudaSuccess) {
        cudaEventElapsedTime(&ms, start, stop);
        neugn_dc_record_linear_profile(kind, m, k, n, act, b != nullptr, ms);
    }
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
}




// -----------------------------------------------------------------------------
// Native storage-BF16 linear / conversion kernels.  The previous BF16 and
// per-tile online-conversion paths have been removed.  Weights are converted
// once at model load time; decoder activations are materialized as BF16 by the
// norm/FFN epilogues; GEMM kernels below read BF16 global memory directly and
// use cp.async double buffering, matching the TF32 tuned path structure.
// -----------------------------------------------------------------------------

__global__ void neugn_convert_float_to_bf16_kernel(
    const float* __restrict__ in,
    __nv_bfloat16* __restrict__ out,
    int n)
{
    const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) out[idx] = __float2bfloat16(in[idx]);
}

void launch_neugn_convert_float_to_lowp_cuda(
    const float* in,
    void* out_lowp,
    int n,
    int lowp_kind,
    cudaStream_t stream)
{
    if (!in || !out_lowp || n <= 0 || lowp_kind != 2) return;
    const int threads = 256;
    const int blocks = (n + threads - 1) / threads;
    neugn_convert_float_to_bf16_kernel<<<blocks, threads, 0, stream>>>(
        in, reinterpret_cast<__nv_bfloat16*>(out_lowp), n);
}

__device__ __forceinline__ void neugn_device_callable_linear_bf16_64x128_guarded_smem(
    const NeuGNDeviceCallableLinearLowpParams& p,
    void* smem_base,
    int block_m,
    int block_n)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __nv_bfloat16* As = reinterpret_cast<__nv_bfloat16*>(smem_base);
    __nv_bfloat16* Bs = As + DC_LOWP64x128_BM * DC_LOWP64x128_A_LD;
    float* Cs = reinterpret_cast<float*>(Bs + DC_LOWP64x128_BN * DC_LOWP64x128_B_LD);
    const __nv_bfloat16* __restrict__ x = reinterpret_cast<const __nv_bfloat16*>(p.x);
    const __nv_bfloat16* __restrict__ w = reinterpret_cast<const __nv_bfloat16*>(p.w);
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    wmma::fragment<wmma::accumulator, 16, 16, DC_LOWP64x128_BK, float> c_frag[DC_LOWP64x128_FRAGS_PER_WARP];
#pragma unroll
    for (int f = 0; f < DC_LOWP64x128_FRAGS_PER_WARP; ++f) wmma::fill_fragment(c_frag[f], 0.0f);

    const bool can_vec128 =
        ((p.k & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(p.x) & 15ull) == 0ull) &&
        ((reinterpret_cast<uintptr_t>(p.w) & 15ull) == 0ull);

    for (int tk = 0; tk < p.k; tk += DC_LOWP64x128_BK) {
        if (can_vec128) {
            for (int idx = tid; idx < DC_LOWP64x128_BM * (DC_LOWP64x128_BK / 8); idx += blockDim.x) {
                const int r = idx / (DC_LOWP64x128_BK / 8);
                const int kk = (idx - r * (DC_LOWP64x128_BK / 8)) * 8;
                const int gr = block_m + r;
                const int gk = tk + kk;
                float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (gr < p.m && gk + 7 < p.k) {
                    const auto* src = reinterpret_cast<const float4*>(
                        x + static_cast<unsigned long long>(gr) * p.k + gk);
                    v = __ldg(src);
                }
                *reinterpret_cast<float4*>(As + r * DC_LOWP64x128_A_LD + kk) = v;
            }
            for (int idx = tid; idx < DC_LOWP64x128_BN * (DC_LOWP64x128_BK / 8); idx += blockDim.x) {
                const int c = idx / (DC_LOWP64x128_BK / 8);
                const int kk = (idx - c * (DC_LOWP64x128_BK / 8)) * 8;
                const int gc = block_n + c;
                const int gk = tk + kk;
                float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (gc < p.n && gk + 7 < p.k) {
                    const auto* src = reinterpret_cast<const float4*>(
                        w + static_cast<unsigned long long>(gc) * p.k + gk);
                    v = __ldg(src);
                }
                *reinterpret_cast<float4*>(Bs + c * DC_LOWP64x128_B_LD + kk) = v;
            }
        } else {
            for (int idx = tid; idx < DC_LOWP64x128_BM * DC_LOWP64x128_BK; idx += blockDim.x) {
                const int r = idx / DC_LOWP64x128_BK;
                const int kk = idx - r * DC_LOWP64x128_BK;
                const int gr = block_m + r;
                const int gk = tk + kk;
                As[r * DC_LOWP64x128_A_LD + kk] =
                    (gr < p.m && gk < p.k)
                        ? x[static_cast<unsigned long long>(gr) * p.k + gk]
                        : __float2bfloat16(0.0f);
            }
            for (int idx = tid; idx < DC_LOWP64x128_BN * DC_LOWP64x128_BK; idx += blockDim.x) {
                const int c = idx / DC_LOWP64x128_BK;
                const int kk = idx - c * DC_LOWP64x128_BK;
                const int gc = block_n + c;
                const int gk = tk + kk;
                Bs[c * DC_LOWP64x128_B_LD + kk] =
                    (gc < p.n && gk < p.k)
                        ? w[static_cast<unsigned long long>(gc) * p.k + gk]
                        : __float2bfloat16(0.0f);
            }
        }
        __syncthreads();
#pragma unroll
        for (int f = 0; f < DC_LOWP64x128_FRAGS_PER_WARP; ++f) {
            const int tile_id = warp_id + f * DC_LOWP64x128_WARPS;
            const int tile_m = tile_id >> 3;
            const int tile_n = tile_id & 7;
            wmma::fragment<wmma::matrix_a, 16, 16, DC_LOWP64x128_BK, __nv_bfloat16, wmma::row_major> a_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, DC_LOWP64x128_BK, __nv_bfloat16, wmma::col_major> b_frag;
            wmma::load_matrix_sync(a_frag, As + tile_m * 16 * DC_LOWP64x128_A_LD, DC_LOWP64x128_A_LD);
            wmma::load_matrix_sync(b_frag, Bs + tile_n * 16 * DC_LOWP64x128_B_LD, DC_LOWP64x128_B_LD);
            wmma::mma_sync(c_frag[f], a_frag, b_frag, c_frag[f]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int f = 0; f < DC_LOWP64x128_FRAGS_PER_WARP; ++f) {
        const int tile_id = warp_id + f * DC_LOWP64x128_WARPS;
        const int tile_m = tile_id >> 3;
        const int tile_n = tile_id & 7;
        const int tile_row = block_m + tile_m * 16;
        const int tile_col = block_n + tile_n * 16;
        if (p.b == nullptr && p.act == NeuGNLinearAct::None && tile_row + 16 <= p.m && tile_col + 16 <= p.n) {
            wmma::store_matrix_sync(p.y + static_cast<unsigned long long>(tile_row) * p.n + tile_col,
                                    c_frag[f], p.n, wmma::mem_row_major);
            continue;
        }
        float* c_tile = Cs + (warp_id * DC_LOWP64x128_FRAGS_PER_WARP + f) * 16 * 16;
        wmma::store_matrix_sync(c_tile, c_frag[f], 16, wmma::mem_row_major);
        __syncwarp();
        for (int idx = lane; idx < 16 * 16; idx += 32) {
            const int rr = idx / 16;
            const int cc = idx - rr * 16;
            const int gr = tile_row + rr;
            const int gc = tile_col + cc;
            if (gr < p.m && gc < p.n) {
                p.y[static_cast<unsigned long long>(gr) * p.n + gc] = neugn_dc_epilogue(c_tile[idx], p.b, gc, p.act);
            }
        }
    }
#else
    (void)p; (void)smem_base; (void)block_m; (void)block_n;
#endif
}


__device__ void neugn_device_callable_linear_lowp_bf16_guarded_tile(
    const NeuGNDeviceCallableLinearLowpParams& p,
    void* smem_base,
    unsigned int linear_block_id)
{
    const unsigned int tiles_n = static_cast<unsigned int>((p.n + DC_LOWP64x128_BN - 1) / DC_LOWP64x128_BN);
    if (tiles_n == 0u) return;
    const unsigned int tile_m = linear_block_id / tiles_n;
    const unsigned int tile_n = linear_block_id - tile_m * tiles_n;
    neugn_device_callable_linear_bf16_64x128_guarded_smem(
        p,
        smem_base,
        static_cast<int>(tile_m) * DC_LOWP64x128_BM,
        static_cast<int>(tile_n) * DC_LOWP64x128_BN);
}

int neugn_device_callable_linear_lowp_fused_threads()
{
    return DC_THREADS;
}

size_t neugn_device_callable_linear_lowp_bf16_guarded_smem_bytes()
{
    return static_cast<size_t>(DC_LOWP64x128_SMEM_BYTES);
}

unsigned int neugn_device_callable_linear_lowp_bf16_guarded_blocks(int m, int n)
{
    if (m <= 0 || n <= 0) return 0u;
    const unsigned int tiles_n = static_cast<unsigned int>((n + DC_LOWP64x128_BN - 1) / DC_LOWP64x128_BN);
    const unsigned int tiles_m = static_cast<unsigned int>((m + DC_LOWP64x128_BM - 1) / DC_LOWP64x128_BM);
    return tiles_n * tiles_m;
}




// -----------------------------------------------------------------------------
// Panelized 96x128 logical warp-level tile for the 256-thread 3:1 fusion kernel.
// This is additive.  It does not replace or modify the existing 64x128 or 64x64
// warpgroup functions.  Six Linear warps compute one logical 96x128 tile as two
// sequential 96x64 panels.  Each warp computes one 16-row stripe and four 16x16
// WMMA fragments per panel.  A/B shared tiles are private per warp, which avoids
// a 128-thread group synchronization and leaves two DFS warps independent.
// -----------------------------------------------------------------------------
__device__ __forceinline__ void neugn_device_callable_linear_bf16_panel64x64_private_warp(
    const NeuGNDeviceCallableLinearLowpParams& p,
    void* smem_base,
    int block_m,
    int panel_n,
    int warp_id,
    int lane)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __nv_bfloat16* bf16_base = reinterpret_cast<__nv_bfloat16*>(smem_base);
    __nv_bfloat16* warp_base = bf16_base + warp_id * DC_LOWP_PANEL64x128_BF16_PER_WARP;
    __nv_bfloat16* As = warp_base;
    __nv_bfloat16* Bs = As + DC_LOWP_PANEL64x128_A_ROWS_PER_WARP * DC_LOWP_PANEL64x128_A_LD;

    float* c_base = reinterpret_cast<float*>(
        bf16_base + DC_LOWP_PANEL64x128_LINEAR_WARPS * DC_LOWP_PANEL64x128_BF16_PER_WARP);
    float* c_tile = c_base + warp_id * DC_LOWP_PANEL64x128_C_FLOATS_PER_WARP;

    const __nv_bfloat16* __restrict__ x = reinterpret_cast<const __nv_bfloat16*>(p.x);
    const __nv_bfloat16* __restrict__ w = reinterpret_cast<const __nv_bfloat16*>(p.w);

    const int row0 = block_m + warp_id * 16;
    if (row0 >= p.m || panel_n >= p.n) return;

    wmma::fragment<wmma::accumulator, 16, 16, DC_LOWP_PANEL64x128_BK, float>
        c_frag[DC_LOWP_PANEL64x128_FRAGS_PER_WARP];
#pragma unroll
    for (int f = 0; f < DC_LOWP_PANEL64x128_FRAGS_PER_WARP; ++f) {
        wmma::fill_fragment(c_frag[f], 0.0f);
    }

    for (int tk = 0; tk < p.k; tk += DC_LOWP_PANEL64x128_BK) {
        for (int idx = lane;
             idx < DC_LOWP_PANEL64x128_A_ROWS_PER_WARP * DC_LOWP_PANEL64x128_BK;
             idx += 32) {
            const int r = idx / DC_LOWP_PANEL64x128_BK;
            const int kk = idx - r * DC_LOWP_PANEL64x128_BK;
            const int gr = row0 + r;
            const int gk = tk + kk;
            As[r * DC_LOWP_PANEL64x128_A_LD + kk] =
                (gr < p.m && gk < p.k)
                    ? x[static_cast<unsigned long long>(gr) * p.k + gk]
                    : __float2bfloat16(0.0f);
        }
        for (int idx = lane;
             idx < DC_LOWP_PANEL64x128_PANEL_N * DC_LOWP_PANEL64x128_BK;
             idx += 32) {
            const int c = idx / DC_LOWP_PANEL64x128_BK;
            const int kk = idx - c * DC_LOWP_PANEL64x128_BK;
            const int gc = panel_n + c;
            const int gk = tk + kk;
            Bs[c * DC_LOWP_PANEL64x128_B_LD + kk] =
                (gc < p.n && gk < p.k)
                    ? w[static_cast<unsigned long long>(gc) * p.k + gk]
                    : __float2bfloat16(0.0f);
        }

        __syncwarp();

#pragma unroll
        for (int f = 0; f < DC_LOWP_PANEL64x128_FRAGS_PER_WARP; ++f) {
            wmma::fragment<wmma::matrix_a, 16, 16,
                           DC_LOWP_PANEL64x128_BK,
                           __nv_bfloat16,
                           wmma::row_major> a_frag;
            wmma::fragment<wmma::matrix_b, 16, 16,
                           DC_LOWP_PANEL64x128_BK,
                           __nv_bfloat16,
                           wmma::col_major> b_frag;
            wmma::load_matrix_sync(a_frag, As, DC_LOWP_PANEL64x128_A_LD);
            wmma::load_matrix_sync(b_frag,
                                   Bs + f * 16 * DC_LOWP_PANEL64x128_B_LD,
                                   DC_LOWP_PANEL64x128_B_LD);
            wmma::mma_sync(c_frag[f], a_frag, b_frag, c_frag[f]);
        }

        __syncwarp();
    }

#pragma unroll
    for (int f = 0; f < DC_LOWP_PANEL64x128_FRAGS_PER_WARP; ++f) {
        const int tile_row = row0;
        const int tile_col = panel_n + f * 16;
        if (p.b == nullptr &&
            p.act == NeuGNLinearAct::None &&
            tile_row + 16 <= p.m &&
            tile_col + 16 <= p.n) {
            wmma::store_matrix_sync(
                p.y + static_cast<unsigned long long>(tile_row) * p.n + tile_col,
                c_frag[f],
                p.n,
                wmma::mem_row_major);
            continue;
        }

        wmma::store_matrix_sync(c_tile, c_frag[f], 16, wmma::mem_row_major);
        __syncwarp();
        for (int idx = lane; idx < 16 * 16; idx += 32) {
            const int rr = idx / 16;
            const int cc = idx - rr * 16;
            const int gr = tile_row + rr;
            const int gc = tile_col + cc;
            if (gr < p.m && gc < p.n) {
                p.y[static_cast<unsigned long long>(gr) * p.n + gc] =
                    neugn_dc_epilogue(c_tile[idx], p.b, gc, p.act);
            }
        }
        __syncwarp();
    }
#else
    (void)p; (void)smem_base; (void)block_m; (void)panel_n; (void)warp_id; (void)lane;
#endif
}

__device__ void neugn_device_callable_linear_lowp_bf16_guarded_tile_warpgroup4_panel64x128(
    const NeuGNDeviceCallableLinearLowpParams& p,
    void* smem_base,
    unsigned int linear_block_id)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int tid = static_cast<int>(threadIdx.x);
    if (tid >= DC_LOWP_PANEL64x128_LINEAR_WARPS * 32) return;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    if (warp_id >= DC_LOWP_PANEL64x128_LINEAR_WARPS) return;

    const unsigned int tiles_n =
        static_cast<unsigned int>((p.n + DC_LOWP_PANEL64x128_BN - 1) / DC_LOWP_PANEL64x128_BN);
    if (tiles_n == 0u) return;

    const unsigned int tile_m = linear_block_id / tiles_n;
    const unsigned int tile_n = linear_block_id - tile_m * tiles_n;
    const int block_m = static_cast<int>(tile_m) * DC_LOWP_PANEL64x128_BM;
    const int block_n = static_cast<int>(tile_n) * DC_LOWP_PANEL64x128_BN;

    neugn_device_callable_linear_bf16_panel64x64_private_warp(
        p, smem_base, block_m, block_n, warp_id, lane);
    neugn_device_callable_linear_bf16_panel64x64_private_warp(
        p, smem_base, block_m, block_n + DC_LOWP_PANEL64x128_PANEL_N, warp_id, lane);
#else
    (void)p; (void)smem_base; (void)linear_block_id;
#endif
}

int neugn_device_callable_linear_lowp_warpgroup_panel_threads()
{
    return DC_LOWP_PANEL64x128_THREADS;
}

size_t neugn_device_callable_linear_lowp_bf16_warpgroup_panel_smem_bytes()
{
    return static_cast<size_t>(DC_LOWP_PANEL64x128_SMEM_BYTES);
}

unsigned int neugn_device_callable_linear_lowp_bf16_warpgroup_panel_blocks(int m, int n)
{
    if (m <= 0 || n <= 0) return 0u;
    const unsigned int tiles_n =
        static_cast<unsigned int>((n + DC_LOWP_PANEL64x128_BN - 1) / DC_LOWP_PANEL64x128_BN);
    const unsigned int tiles_m =
        static_cast<unsigned int>((m + DC_LOWP_PANEL64x128_BM - 1) / DC_LOWP_PANEL64x128_BM);
    return tiles_n * tiles_m;
}

// -----------------------------------------------------------------------------
// Warp-group BF16 lowp linear tile for intra-block fusion.
// This is additive: the original block-scope BF16 Linear tile remains unchanged.
// A 128-thread cooperative-groups tile (4 warps) computes the same 64x128
// guarded output tile.  Synchronization is limited to the 128-thread group;
// no block-wide __syncthreads() is used, so the other 4 warps in the CTA can
// independently execute post-join DFS.
// -----------------------------------------------------------------------------
__device__ __forceinline__ void neugn_device_callable_linear_bf16_64x128_guarded_smem_warpgroup4(
    const NeuGNDeviceCallableLinearLowpParams& p,
    void* smem_base,
    int block_m,
    int block_n,
    cooperative_groups::thread_block_tile<128> linear_group)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __nv_bfloat16* As = reinterpret_cast<__nv_bfloat16*>(smem_base);
    __nv_bfloat16* Bs = As + DC_LOWP64x128_BM * DC_LOWP64x128_BK;
    float* Cs = reinterpret_cast<float*>(Bs + DC_LOWP64x128_BN * DC_LOWP64x128_BK);
    const __nv_bfloat16* __restrict__ x = reinterpret_cast<const __nv_bfloat16*>(p.x);
    const __nv_bfloat16* __restrict__ w = reinterpret_cast<const __nv_bfloat16*>(p.w);

    const int tid = static_cast<int>(linear_group.thread_rank());
    const int group_threads = static_cast<int>(linear_group.size()); // 128
    const int warp_id = tid >> 5;                                    // 0..3
    const int lane = tid & 31;
    constexpr int WARP_GROUP_WARPS = 4;
    constexpr int FRAGS_PER_WARP = 8; // 4 warps * 8 frags = 32 WMMA tiles = 64x128

    wmma::fragment<wmma::accumulator, 16, 16, DC_LOWP64x128_BK, float> c_frag[FRAGS_PER_WARP];
#pragma unroll
    for (int f = 0; f < FRAGS_PER_WARP; ++f) wmma::fill_fragment(c_frag[f], 0.0f);

    for (int tk = 0; tk < p.k; tk += DC_LOWP64x128_BK) {
        for (int idx = tid; idx < DC_LOWP64x128_BM * DC_LOWP64x128_BK; idx += group_threads) {
            const int r = idx / DC_LOWP64x128_BK;
            const int kk = idx - r * DC_LOWP64x128_BK;
            const int gr = block_m + r;
            const int gk = tk + kk;
            As[idx] = (gr < p.m && gk < p.k) ? x[static_cast<unsigned long long>(gr) * p.k + gk] : __float2bfloat16(0.0f);
        }
        for (int idx = tid; idx < DC_LOWP64x128_BN * DC_LOWP64x128_BK; idx += group_threads) {
            const int c = idx / DC_LOWP64x128_BK;
            const int kk = idx - c * DC_LOWP64x128_BK;
            const int gc = block_n + c;
            const int gk = tk + kk;
            Bs[c * DC_LOWP64x128_BK + kk] = (gc < p.n && gk < p.k) ?
                w[static_cast<unsigned long long>(gc) * p.k + gk] : __float2bfloat16(0.0f);
        }
        linear_group.sync();
#pragma unroll
        for (int f = 0; f < FRAGS_PER_WARP; ++f) {
            const int tile_id = warp_id + f * WARP_GROUP_WARPS;
            const int tile_m = tile_id >> 3;
            const int tile_n = tile_id & 7;
            wmma::fragment<wmma::matrix_a, 16, 16, DC_LOWP64x128_BK, __nv_bfloat16, wmma::row_major> a_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, DC_LOWP64x128_BK, __nv_bfloat16, wmma::col_major> b_frag;
            wmma::load_matrix_sync(a_frag, As + tile_m * 16 * DC_LOWP64x128_BK, DC_LOWP64x128_BK);
            wmma::load_matrix_sync(b_frag, Bs + tile_n * 16 * DC_LOWP64x128_BK, DC_LOWP64x128_BK);
            wmma::mma_sync(c_frag[f], a_frag, b_frag, c_frag[f]);
        }
        linear_group.sync();
    }
#pragma unroll
    for (int f = 0; f < FRAGS_PER_WARP; ++f) {
        const int tile_id = warp_id + f * WARP_GROUP_WARPS;
        const int tile_m = tile_id >> 3;
        const int tile_n = tile_id & 7;
        const int tile_row = block_m + tile_m * 16;
        const int tile_col = block_n + tile_n * 16;
        if (p.b == nullptr && p.act == NeuGNLinearAct::None && tile_row + 16 <= p.m && tile_col + 16 <= p.n) {
            wmma::store_matrix_sync(p.y + static_cast<unsigned long long>(tile_row) * p.n + tile_col,
                                    c_frag[f], p.n, wmma::mem_row_major);
            continue;
        }
        float* c_tile = Cs + (warp_id * FRAGS_PER_WARP + f) * 16 * 16;
        wmma::store_matrix_sync(c_tile, c_frag[f], 16, wmma::mem_row_major);
        __syncwarp();
        for (int idx = lane; idx < 16 * 16; idx += 32) {
            const int rr = idx / 16;
            const int cc = idx - rr * 16;
            const int gr = tile_row + rr;
            const int gc = tile_col + cc;
            if (gr < p.m && gc < p.n) {
                p.y[static_cast<unsigned long long>(gr) * p.n + gc] = neugn_dc_epilogue(c_tile[idx], p.b, gc, p.act);
            }
        }
    }
#else
    (void)p; (void)smem_base; (void)block_m; (void)block_n; (void)linear_group;
#endif
}


// -----------------------------------------------------------------------------
// Optimized warp-group BF16 lowp linear tile for --fusion-warp-level.
__device__ void neugn_device_callable_linear_lowp_bf16_guarded_tile_warpgroup4(
    const NeuGNDeviceCallableLinearLowpParams& p,
    void* smem_base,
    unsigned int linear_block_id,
    cooperative_groups::thread_block_tile<128> linear_group)
{
    const unsigned int tiles_n = static_cast<unsigned int>((p.n + DC_LOWP64x128_BN - 1) / DC_LOWP64x128_BN);
    if (tiles_n == 0u) return;
    const unsigned int tile_m = linear_block_id / tiles_n;
    const unsigned int tile_n = linear_block_id - tile_m * tiles_n;
    neugn_device_callable_linear_bf16_64x128_guarded_smem_warpgroup4(
        p,
        smem_base,
        static_cast<int>(tile_m) * DC_LOWP64x128_BM,
        static_cast<int>(tile_n) * DC_LOWP64x128_BN,
        linear_group);
}

int neugn_device_callable_linear_lowp_warpgroup_threads()
{
    return DC_THREADS;
}

__global__ __launch_bounds__(DC_THREADS) void neugn_device_callable_linear_bf16_64x128_guarded_kernel(
    NeuGNDeviceCallableLinearLowpParams p)
{
    extern __shared__ __align__(16) unsigned char smem_raw[];
    const int block_m = static_cast<int>(blockIdx.y) * DC_LOWP64x128_BM;
    const int block_n = static_cast<int>(blockIdx.x) * DC_LOWP64x128_BN;
    neugn_device_callable_linear_bf16_64x128_guarded_smem(p, smem_raw, block_m, block_n);
}

template <int BM, int BN, int K_STAGE, int BK, int A_LD, int B_LD>
__device__ __forceinline__ void neugn_device_callable_linear_bf16_cp_async_smem_impl(
    const NeuGNDeviceCallableLinearLowpParams& p,
    void* smem_base,
    int block_m,
    int block_n)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __nv_bfloat16* smem = reinterpret_cast<__nv_bfloat16*>(smem_base);
    __nv_bfloat16* As0 = smem;
    __nv_bfloat16* As1 = As0 + BM * A_LD;
    __nv_bfloat16* Bs0 = As1 + BM * A_LD;
    __nv_bfloat16* Bs1 = Bs0 + BN * B_LD;
    __nv_bfloat16* As[2] = {As0, As1};
    __nv_bfloat16* Bs[2] = {Bs0, Bs1};
    const __nv_bfloat16* x = reinterpret_cast<const __nv_bfloat16*>(p.x);
    const __nv_bfloat16* w = reinterpret_cast<const __nv_bfloat16*>(p.w);
    const int warp_id = threadIdx.x >> 5;
    const int warp_row = warp_id >> 2;
    const int warp_col = warp_id & 3;

    if (p.b != nullptr || p.act != NeuGNLinearAct::None ||
        block_m + BM > p.m || block_n + BN > p.n || (p.k % K_STAGE) != 0) {
        // Boundary/epilogue fallback.  This is intentionally rare for the
        // dominant full chunks; tails use the safe path.
        for (int rr = 0; rr < BM; rr += DC_LOWP64x128_BM) {
            for (int cc = 0; cc < BN; cc += DC_LOWP64x128_BN) {
                neugn_device_callable_linear_bf16_64x128_guarded_smem(p, smem_base, block_m + rr, block_n + cc);
            }
        }
        return;
    }

    constexpr int FRAGS_M = BM / 64;   // 1 for 64x*, 2 for 128x128
    constexpr int FRAGS_N = BN / 64;   // 2 for *x128, 4 for *x256
    wmma::fragment<wmma::accumulator, 16, 16, BK, float> c_frag[FRAGS_M * 2][FRAGS_N];
#pragma unroll
    for (int fr = 0; fr < FRAGS_M * 2; ++fr) {
#pragma unroll
        for (int fc = 0; fc < FRAGS_N; ++fc) wmma::fill_fragment(c_frag[fr][fc], 0.0f);
    }

    neugn_dc_load_stage_cp_async_bf16_generic<BM, BN, K_STAGE, A_LD, B_LD>(x, w, As[0], Bs[0], block_m, block_n, 0, p.k);
    neugn_dc_cp_async_commit();
    const int num_stages = p.k / K_STAGE;
    for (int stage_idx = 0; stage_idx < num_stages; ++stage_idx) {
        const int smem_stage = stage_idx & 1;
        const int next_stage = smem_stage ^ 1;
        const int next_tk = (stage_idx + 1) * K_STAGE;
        neugn_dc_cp_async_wait_all();
        __syncthreads();
        if (stage_idx + 1 < num_stages) {
            neugn_dc_load_stage_cp_async_bf16_generic<BM, BN, K_STAGE, A_LD, B_LD>(x, w, As[next_stage], Bs[next_stage], block_m, block_n, next_tk, p.k);
            neugn_dc_cp_async_commit();
        }
#pragma unroll
        for (int kk = 0; kk < K_STAGE; kk += BK) {
#pragma unroll
            for (int fr = 0; fr < FRAGS_M * 2; ++fr) {
                wmma::fragment<wmma::matrix_a, 16, 16, BK, __nv_bfloat16, wmma::row_major> a_frag;
                const int row_frag = warp_row * (FRAGS_M == 2 ? 4 : 2) + fr;
                wmma::load_matrix_sync(a_frag, As[smem_stage] + row_frag * 16 * A_LD + kk, A_LD);
#pragma unroll
                for (int fc = 0; fc < FRAGS_N; ++fc) {
                    wmma::fragment<wmma::matrix_b, 16, 16, BK, __nv_bfloat16, wmma::col_major> b_frag;
                    const int col_frag = warp_col * FRAGS_N + fc;
                    wmma::load_matrix_sync(b_frag, Bs[smem_stage] + col_frag * 16 * B_LD + kk, B_LD);
                    wmma::mma_sync(c_frag[fr][fc], a_frag, b_frag, c_frag[fr][fc]);
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int fr = 0; fr < FRAGS_M * 2; ++fr) {
#pragma unroll
        for (int fc = 0; fc < FRAGS_N; ++fc) {
            const int row_frag = warp_row * (FRAGS_M == 2 ? 4 : 2) + fr;
            const int col_frag = warp_col * FRAGS_N + fc;
            const int tile_row = block_m + row_frag * 16;
            const int tile_col = block_n + col_frag * 16;
            wmma::store_matrix_sync(p.y + static_cast<unsigned long long>(tile_row) * p.n + tile_col,
                                    c_frag[fr][fc], p.n, wmma::mem_row_major);
        }
    }
#else
    (void)p; (void)smem_base; (void)block_m; (void)block_n;
#endif
}

__global__ __launch_bounds__(DC_THREADS) void neugn_device_callable_linear_bf16_64x128_cp_async_kernel(NeuGNDeviceCallableLinearLowpParams p)
{
    extern __shared__ __align__(16) unsigned char smem_raw[];
    neugn_device_callable_linear_bf16_cp_async_smem_impl<DC_BF16_CP64x128_BM, DC_BF16_CP64x128_BN, DC_BF16_CP64x128_K_STAGE, DC_BF16_CP64x128_BK, DC_BF16_CP64x128_A_LD, DC_BF16_CP64x128_B_LD>(
        p, smem_raw, static_cast<int>(blockIdx.y) * DC_BF16_CP64x128_BM, static_cast<int>(blockIdx.x) * DC_BF16_CP64x128_BN);
}

__global__ __launch_bounds__(DC_THREADS) void neugn_device_callable_linear_bf16_64x256_cp_async_kernel(NeuGNDeviceCallableLinearLowpParams p)
{
    extern __shared__ __align__(16) unsigned char smem_raw[];
    neugn_device_callable_linear_bf16_cp_async_smem_impl<DC_BF16_CP64x256_BM, DC_BF16_CP64x256_BN, DC_BF16_CP64x256_K_STAGE, DC_BF16_CP64x256_BK, DC_BF16_CP64x256_A_LD, DC_BF16_CP64x256_B_LD>(
        p, smem_raw, static_cast<int>(blockIdx.y) * DC_BF16_CP64x256_BM, static_cast<int>(blockIdx.x) * DC_BF16_CP64x256_BN);
}

__global__ __launch_bounds__(DC_THREADS) void neugn_device_callable_linear_bf16_128x128_cp_async_kernel(NeuGNDeviceCallableLinearLowpParams p)
{
    extern __shared__ __align__(16) unsigned char smem_raw[];
    neugn_device_callable_linear_bf16_cp_async_smem_impl<DC_BF16_CP128x128_BM, DC_BF16_CP128x128_BN, DC_BF16_CP128x128_K_STAGE, DC_BF16_CP128x128_BK, DC_BF16_CP128x128_A_LD, DC_BF16_CP128x128_B_LD>(
        p, smem_raw, static_cast<int>(blockIdx.y) * DC_BF16_CP128x128_BM, static_cast<int>(blockIdx.x) * DC_BF16_CP128x128_BN);
}

void launch_device_callable_linear_lowp_cuda(
    const void* x_lowp,
    const void* w_lowp,
    const float* b,
    float* y,
    int m,
    int k,
    int n,
    NeuGNLinearAct act,
    int lowp_kind,
    cudaStream_t stream)
{
    if (!x_lowp || !w_lowp || !y || m <= 0 || k <= 0 || n <= 0 || lowp_kind != 2) return;

    constexpr int BF16_PREFIX_MIN_ROWS = 16384;
    dim3 block(DC_THREADS);
    const bool no_epilogue = (b == nullptr && act == NeuGNLinearAct::None);
    const bool k_ok = ((k % 32) == 0);

    auto timed_launch = [&](NeuGNLinearKernelKind profile_kind,
                            int record_m,
                            const dim3& grid,
                            size_t smem,
                            const NeuGNDeviceCallableLinearLowpParams& p_launch,
                            auto&& launcher) {
        if (!neugn_dc_linear_profile_enabled()) {
            launcher(grid, block, smem, stream, p_launch);
            return;
        }
        cudaEvent_t start{}, stop{};
        cudaEventCreate(&start); cudaEventCreate(&stop);
        cudaEventRecord(start, stream);
        launcher(grid, block, smem, stream, p_launch);
        cudaEventRecord(stop, stream);
        cudaEventSynchronize(stop);
        float ms = 0.0f;
        if (cudaGetLastError() == cudaSuccess) {
            cudaEventElapsedTime(&ms, start, stop);
            neugn_dc_record_linear_profile(profile_kind, record_m, k, n, act, b != nullptr, ms);
        }
        cudaEventDestroy(start); cudaEventDestroy(stop);
    };

    auto launch_guarded = [&](const void* x_ptr,
                              float* y_ptr,
                              int rows) {
        if (rows <= 0) return;
        NeuGNDeviceCallableLinearLowpParams p_guard{};
        p_guard.x = x_ptr;
        p_guard.w = w_lowp;
        p_guard.b = b;
        p_guard.y = y_ptr;
        p_guard.m = rows;
        p_guard.k = k;
        p_guard.n = n;
        p_guard.act = act;
        dim3 grid_guard((n + DC_LOWP64x128_BN - 1) / DC_LOWP64x128_BN,
                        (rows + DC_LOWP64x128_BM - 1) / DC_LOWP64x128_BM,
                        1);
        timed_launch(NeuGNLinearKernelKind::WmmaBf16_64x128,
                     rows,
                     grid_guard,
                     DC_LOWP64x128_SMEM_BYTES,
                     p_guard,
                     [] (dim3 g, dim3 bdim, size_t sm, cudaStream_t st, const NeuGNDeviceCallableLinearLowpParams& pp) {
                         neugn_device_callable_linear_bf16_64x128_guarded_kernel<<<g, bdim, sm, st>>>(pp);
                     });
    };

    auto launch_cp64x256 = [&](int rows) {
        if (rows <= 0) return;
        NeuGNDeviceCallableLinearLowpParams p_cp{};
        p_cp.x = x_lowp;
        p_cp.w = w_lowp;
        p_cp.b = nullptr;
        p_cp.y = y;
        p_cp.m = rows;
        p_cp.k = k;
        p_cp.n = n;
        p_cp.act = NeuGNLinearAct::None;
        const size_t smem = DC_BF16_CP64x256_SMEM_BYTES;
        static std::once_flag attr_once;
        std::call_once(attr_once, []() {
            cudaFuncSetAttribute(neugn_device_callable_linear_bf16_64x256_cp_async_kernel,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(DC_BF16_CP64x256_SMEM_BYTES));
        });
        dim3 grid(n / 256, rows / 64, 1);
        timed_launch(NeuGNLinearKernelKind::WmmaBf16_64x256_CpAsync,
                     rows,
                     grid,
                     smem,
                     p_cp,
                     [] (dim3 g, dim3 bdim, size_t sm, cudaStream_t st, const NeuGNDeviceCallableLinearLowpParams& pp) {
                         neugn_device_callable_linear_bf16_64x256_cp_async_kernel<<<g, bdim, sm, st>>>(pp);
                     });
    };

    auto launch_cp128x128 = [&](int rows) {
        if (rows <= 0) return;
        NeuGNDeviceCallableLinearLowpParams p_cp{};
        p_cp.x = x_lowp;
        p_cp.w = w_lowp;
        p_cp.b = nullptr;
        p_cp.y = y;
        p_cp.m = rows;
        p_cp.k = k;
        p_cp.n = n;
        p_cp.act = NeuGNLinearAct::None;
        const size_t smem = DC_BF16_CP128x128_SMEM_BYTES;
        static std::once_flag attr_once;
        std::call_once(attr_once, []() {
            cudaFuncSetAttribute(neugn_device_callable_linear_bf16_128x128_cp_async_kernel,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(DC_BF16_CP128x128_SMEM_BYTES));
        });
        dim3 grid(n / 128, rows / 128, 1);
        timed_launch(NeuGNLinearKernelKind::WmmaBf16_128x128_CpAsync,
                     rows,
                     grid,
                     smem,
                     p_cp,
                     [] (dim3 g, dim3 bdim, size_t sm, cudaStream_t st, const NeuGNDeviceCallableLinearLowpParams& pp) {
                         neugn_device_callable_linear_bf16_128x128_cp_async_kernel<<<g, bdim, sm, st>>>(pp);
                     });
    };

    auto launch_cp64x128 = [&](int rows) {
        if (rows <= 0) return;
        NeuGNDeviceCallableLinearLowpParams p_cp{};
        p_cp.x = x_lowp;
        p_cp.w = w_lowp;
        p_cp.b = nullptr;
        p_cp.y = y;
        p_cp.m = rows;
        p_cp.k = k;
        p_cp.n = n;
        p_cp.act = NeuGNLinearAct::None;
        const size_t smem = DC_BF16_CP64x128_SMEM_BYTES;
        static std::once_flag attr_once;
        std::call_once(attr_once, []() {
            cudaFuncSetAttribute(neugn_device_callable_linear_bf16_64x128_cp_async_kernel,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(DC_BF16_CP64x128_SMEM_BYTES));
        });
        dim3 grid(n / 128, rows / 64, 1);
        timed_launch(NeuGNLinearKernelKind::WmmaBf16_64x128_CpAsync,
                     rows,
                     grid,
                     smem,
                     p_cp,
                     [] (dim3 g, dim3 bdim, size_t sm, cudaStream_t st, const NeuGNDeviceCallableLinearLowpParams& pp) {
                         neugn_device_callable_linear_bf16_64x128_cp_async_kernel<<<g, bdim, sm, st>>>(pp);
                     });
    };

    auto launch_split_tail = [&](int prefix_rows, int tile_m) {
        const int tail_rows = m - prefix_rows;
        if (tail_rows <= 0) return;
        const __nv_bfloat16* x_tail = reinterpret_cast<const __nv_bfloat16*>(x_lowp) + static_cast<unsigned long long>(prefix_rows) * k;
        float* y_tail = y + static_cast<unsigned long long>(prefix_rows) * n;
        launch_guarded(x_tail, y_tail, tail_rows);
        (void)tile_m;
    };

    if (no_epilogue && k_ok && n >= 1024 && (n % 256) == 0) {
        const int prefix_rows = (m / 64) * 64;
        if (prefix_rows >= BF16_PREFIX_MIN_ROWS) {
            launch_cp64x256(prefix_rows);
            launch_split_tail(prefix_rows, 64);
            return;
        }
    }

    if (no_epilogue && k_ok && n == 512) {
        const int prefix_rows = (m / 128) * 128;
        if (prefix_rows >= BF16_PREFIX_MIN_ROWS) {
            launch_cp128x128(prefix_rows);
            launch_split_tail(prefix_rows, 128);
            return;
        }
    }

    if (no_epilogue && k_ok && (n % 128) == 0) {
        const int prefix_rows = (m / 64) * 64;
        if (prefix_rows >= BF16_PREFIX_MIN_ROWS) {
            launch_cp64x128(prefix_rows);
            launch_split_tail(prefix_rows, 64);
            return;
        }
    }

    launch_guarded(x_lowp, y, m);
}

// -----------------------------------------------------------------------------
// Remaining decoder device-callable baseline: init, RMSNorm/AddRMSNorm, SwiGLU,
// residual add, and candidate pack/scatter/direct scoring.
// -----------------------------------------------------------------------------
__device__ __forceinline__ float neugn_dc_block_reduce_sum_remaining(float v) {
    __shared__ float warp_sums[32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    if (lane == 0) warp_sums[warp] = v;
    __syncthreads();
    const int num_warps = (blockDim.x + 31) >> 5;
    v = (threadIdx.x < num_warps) ? warp_sums[lane] : 0.0f;
    if (warp == 0) {
        for (int offset = 16; offset > 0; offset >>= 1) {
            v += __shfl_down_sync(0xffffffffu, v, offset);
        }
        if (lane == 0) warp_sums[0] = v;
    }
    __syncthreads();
    return warp_sums[0];
}

__device__ void neugn_device_callable_decoder_init_smem(
    const NeuGNDeviceCallableDecoderInitParams& p,
    void*)
{
    const int total = p.batch * p.seq * p.dim;
    if (total <= 0) return;

    const uintptr_t align_mask = reinterpret_cast<uintptr_t>(p.graph) |
                                 reinterpret_cast<uintptr_t>(p.tok_table) |
                                 reinterpret_cast<uintptr_t>(p.node_table) |
                                 reinterpret_cast<uintptr_t>(p.type) |
                                 reinterpret_cast<uintptr_t>(p.pos) |
                                 reinterpret_cast<uintptr_t>(p.decoder_h);
    const bool vec4_ok = ((p.dim & 3) == 0) && ((align_mask & 0xfu) == 0u);

    if (vec4_ok) {
        const int dim4 = p.dim >> 2;
        const int total_vec4 = p.batch * p.seq * dim4;
        for (int vec_idx = blockIdx.x * blockDim.x + threadIdx.x;
             vec_idx < total_vec4;
             vec_idx += gridDim.x * blockDim.x) {
            const int c4 = vec_idx % dim4;
            const int row = (vec_idx / dim4) % p.seq;
            const int b = vec_idx / (p.seq * dim4);
            const int c = c4 << 2;
            float4 out;
            if (row == 0) {
                const float4 g = p.shared_graph
                    ? reinterpret_cast<const float4*>(p.graph)[c4]
                    : reinterpret_cast<const float4*>(p.graph + b * p.dim)[c4];
                const float4 type_v = reinterpret_cast<const float4*>(p.type + p.dim)[c4];
                const float4 pos_v = reinterpret_cast<const float4*>(p.pos)[c4];
                out = make_float4(g.x + type_v.x + pos_v.x,
                                  g.y + type_v.y + pos_v.y,
                                  g.z + type_v.z + pos_v.z,
                                  g.w + type_v.w + pos_v.w);
            } else {
                const int t = row - 1;
                const int64_t tok_id = p.tokens[b * p.token_stride + t];
                const int64_t sub_id = p.subnode[b * p.subnode_stride + t];
                const float4 tok_v = reinterpret_cast<const float4*>(
                    p.tok_table + tok_id * static_cast<int64_t>(p.dim))[c4];
                const float4 node_v = reinterpret_cast<const float4*>(
                    p.node_table + sub_id * static_cast<int64_t>(p.dim))[c4];
                const float4 type_v = reinterpret_cast<const float4*>(p.type)[c4];
                const float4 pos_v = reinterpret_cast<const float4*>(p.pos + row * p.dim)[c4];
                out = make_float4(tok_v.x + node_v.x + type_v.x + pos_v.x,
                                  tok_v.y + node_v.y + type_v.y + pos_v.y,
                                  tok_v.z + node_v.z + type_v.z + pos_v.z,
                                  tok_v.w + node_v.w + type_v.w + pos_v.w);
            }
            reinterpret_cast<float4*>(p.decoder_h + (b * p.seq + row) * p.dim)[c4] = out;
        }
        return;
    }

    for (int idx = blockIdx.x * blockDim.x + threadIdx.x;
         idx < total;
         idx += gridDim.x * blockDim.x) {
        const int c = idx % p.dim;
        const int row = (idx / p.dim) % p.seq;
        const int b = idx / (p.seq * p.dim);
        if (row == 0) {
            const float g = p.shared_graph ? p.graph[c] : p.graph[b * p.dim + c];
            p.decoder_h[idx] = g + p.type[p.dim + c] + p.pos[c];
        } else {
            const int t = row - 1;
            const int64_t tok_id = p.tokens[b * p.token_stride + t];
            const int64_t sub_id = p.subnode[b * p.subnode_stride + t];
            p.decoder_h[idx] = p.tok_table[tok_id * static_cast<int64_t>(p.dim) + c]
                             + p.node_table[sub_id * static_cast<int64_t>(p.dim) + c]
                             + p.type[c]
                             + p.pos[row * p.dim + c];
        }
    }
}

__device__ void neugn_device_callable_rmsnorm_smem(
    const float* x,
    const float* w,
    float* y,
    int rows,
    int dim,
    float eps,
    void*)
{
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int tid = threadIdx.x;
    const int offset = r * dim;
    float local_sq_sum = 0.0f;
    if ((dim & 3) == 0) {
        const float4* x4 = reinterpret_cast<const float4*>(x + offset);
        for (int i = tid; i < dim / 4; i += blockDim.x) {
            const float4 v = x4[i];
            local_sq_sum += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    } else {
        for (int i = tid; i < dim; i += blockDim.x) {
            const float v = x[offset + i];
            local_sq_sum += v * v;
        }
    }
    const float sum_sq = neugn_dc_block_reduce_sum_remaining(local_sq_sum);
    __shared__ float s_inv_rms;
    if (tid == 0) s_inv_rms = rsqrtf(sum_sq / static_cast<float>(dim) + eps);
    __syncthreads();
    if ((dim & 3) == 0) {
        const float4* x4 = reinterpret_cast<const float4*>(x + offset);
        const float4* w4 = reinterpret_cast<const float4*>(w);
        float4* y4 = reinterpret_cast<float4*>(y + offset);
        for (int i = tid; i < dim / 4; i += blockDim.x) {
            const float4 xv = x4[i];
            const float4 wv = w4[i];
            y4[i] = make_float4(xv.x * s_inv_rms * wv.x,
                                 xv.y * s_inv_rms * wv.y,
                                 xv.z * s_inv_rms * wv.z,
                                 xv.w * s_inv_rms * wv.w);
        }
    } else {
        for (int i = tid; i < dim; i += blockDim.x) {
            y[offset + i] = x[offset + i] * s_inv_rms * w[i];
        }
    }
}

__device__ void neugn_device_callable_add_rmsnorm_smem(
    float* x,
    const float* addend,
    const float* w,
    float* y,
    int rows,
    int dim,
    float eps,
    void*)
{
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int tid = threadIdx.x;
    const int offset = r * dim;
    float local_sq_sum = 0.0f;
    if ((dim & 3) == 0) {
        const float4* x4 = reinterpret_cast<const float4*>(x + offset);
        const float4* a4 = reinterpret_cast<const float4*>(addend + offset);
        for (int i = tid; i < dim / 4; i += blockDim.x) {
            const float4 xv = x4[i];
            const float4 av = a4[i];
            const float4 uv = make_float4(xv.x + av.x, xv.y + av.y, xv.z + av.z, xv.w + av.w);
            local_sq_sum += uv.x * uv.x + uv.y * uv.y + uv.z * uv.z + uv.w * uv.w;
        }
    } else {
        for (int i = tid; i < dim; i += blockDim.x) {
            const float u = x[offset + i] + addend[offset + i];
            local_sq_sum += u * u;
        }
    }
    const float sum_sq = neugn_dc_block_reduce_sum_remaining(local_sq_sum);
    __shared__ float s_inv_rms;
    if (tid == 0) s_inv_rms = rsqrtf(sum_sq / static_cast<float>(dim) + eps);
    __syncthreads();
    if ((dim & 3) == 0) {
        float4* x4 = reinterpret_cast<float4*>(x + offset);
        const float4* a4 = reinterpret_cast<const float4*>(addend + offset);
        const float4* w4 = reinterpret_cast<const float4*>(w);
        float4* y4 = reinterpret_cast<float4*>(y + offset);
        for (int i = tid; i < dim / 4; i += blockDim.x) {
            const float4 xv = x4[i];
            const float4 av = a4[i];
            const float4 uv = make_float4(xv.x + av.x, xv.y + av.y, xv.z + av.z, xv.w + av.w);
            x4[i] = uv;
            const float4 wv = w4[i];
            y4[i] = make_float4(uv.x * s_inv_rms * wv.x,
                                 uv.y * s_inv_rms * wv.y,
                                 uv.z * s_inv_rms * wv.z,
                                 uv.w * s_inv_rms * wv.w);
        }
    } else {
        for (int i = tid; i < dim; i += blockDim.x) {
            const float u = x[offset + i] + addend[offset + i];
            x[offset + i] = u;
            y[offset + i] = u * s_inv_rms * w[i];
        }
    }
}

__device__ void neugn_device_callable_add_rmsnorm_copy_row_smem(
    float* x,
    const float* addend,
    const float* w,
    float* y,
    float* graph_out,
    int batch,
    int seq,
    int copy_row_idx,
    int rows,
    int dim,
    float eps,
    void*)
{
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int tid = threadIdx.x;
    const int offset = r * dim;
    const int b = r / seq;
    const int row_in_seq = r - b * seq;
    const bool do_copy = (b < batch) && (row_in_seq == copy_row_idx);
    float local_sq_sum = 0.0f;
    if ((dim & 3) == 0) {
        const float4* x4 = reinterpret_cast<const float4*>(x + offset);
        const float4* a4 = reinterpret_cast<const float4*>(addend + offset);
        for (int i = tid; i < dim / 4; i += blockDim.x) {
            const float4 xv = x4[i];
            const float4 av = a4[i];
            const float4 uv = make_float4(xv.x + av.x, xv.y + av.y, xv.z + av.z, xv.w + av.w);
            local_sq_sum += uv.x * uv.x + uv.y * uv.y + uv.z * uv.z + uv.w * uv.w;
        }
    } else {
        for (int i = tid; i < dim; i += blockDim.x) {
            const float u = x[offset + i] + addend[offset + i];
            local_sq_sum += u * u;
        }
    }
    const float sum_sq = neugn_dc_block_reduce_sum_remaining(local_sq_sum);
    __shared__ float s_inv_rms;
    if (tid == 0) s_inv_rms = rsqrtf(sum_sq / static_cast<float>(dim) + eps);
    __syncthreads();
    if ((dim & 3) == 0) {
        float4* x4 = reinterpret_cast<float4*>(x + offset);
        const float4* a4 = reinterpret_cast<const float4*>(addend + offset);
        const float4* w4 = reinterpret_cast<const float4*>(w);
        float4* y4 = reinterpret_cast<float4*>(y + offset);
        float4* graph4 = reinterpret_cast<float4*>(graph_out + b * dim);
        for (int i = tid; i < dim / 4; i += blockDim.x) {
            const float4 xv = x4[i];
            const float4 av = a4[i];
            const float4 uv = make_float4(xv.x + av.x, xv.y + av.y, xv.z + av.z, xv.w + av.w);
            x4[i] = uv;
            const float4 wv = w4[i];
            const float4 norm = make_float4(uv.x * s_inv_rms * wv.x,
                                            uv.y * s_inv_rms * wv.y,
                                            uv.z * s_inv_rms * wv.z,
                                            uv.w * s_inv_rms * wv.w);
            y4[i] = norm;
            if (do_copy) graph4[i] = norm;
        }
    } else {
        for (int i = tid; i < dim; i += blockDim.x) {
            const float u = x[offset + i] + addend[offset + i];
            x[offset + i] = u;
            const float norm = u * s_inv_rms * w[i];
            y[offset + i] = norm;
            if (do_copy) graph_out[b * dim + i] = norm;
        }
    }
}

__device__ void neugn_device_callable_packed_swiglu_smem(
    const float* packed,
    float* out,
    int rows,
    int ffn_dim,
    int vectorized,
    void*)
{
    if (vectorized) {
        const int ffn_vec4 = ffn_dim >> 2;
        const int total_vec4 = rows * ffn_vec4;
        for (int vec_idx = blockIdx.x * blockDim.x + threadIdx.x;
             vec_idx < total_vec4;
             vec_idx += gridDim.x * blockDim.x) {
            const int row = vec_idx / ffn_vec4;
            const int c4 = vec_idx - row * ffn_vec4;
            const float* base = packed + row * (2 * ffn_dim) + c4 * 4;
            const float4 gate = *reinterpret_cast<const float4*>(base);
            const float4 up = *reinterpret_cast<const float4*>(base + ffn_dim);
            float4 y;
            y.x = (gate.x / (1.0f + __expf(-gate.x))) * up.x;
            y.y = (gate.y / (1.0f + __expf(-gate.y))) * up.y;
            y.z = (gate.z / (1.0f + __expf(-gate.z))) * up.z;
            y.w = (gate.w / (1.0f + __expf(-gate.w))) * up.w;
            *reinterpret_cast<float4*>(out + row * ffn_dim + c4 * 4) = y;
        }
        return;
    }

    const int total = rows * ffn_dim;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x;
         idx < total;
         idx += gridDim.x * blockDim.x) {
        const int row = idx / ffn_dim;
        const int c = idx - row * ffn_dim;
        const float* base = packed + row * (2 * ffn_dim);
        const float gate = base[c];
        const float up = base[ffn_dim + c];
        out[idx] = (gate / (1.0f + __expf(-gate))) * up;
    }
}

__device__ void neugn_device_callable_add_inplace_smem(float* a, const float* b, int n, void*) {
    const uintptr_t align_mask = reinterpret_cast<uintptr_t>(a) |
                                 reinterpret_cast<uintptr_t>(b);
    if (((n & 3) == 0) && ((align_mask & 0xfu) == 0u)) {
        const int n4 = n >> 2;
        float4* __restrict__ a4 = reinterpret_cast<float4*>(a);
        const float4* __restrict__ b4 = reinterpret_cast<const float4*>(b);
        for (int i = blockIdx.x * blockDim.x + threadIdx.x;
             i < n4;
             i += gridDim.x * blockDim.x) {
            const float4 av = a4[i];
            const float4 bv = b4[i];
            a4[i] = make_float4(av.x + bv.x, av.y + bv.y, av.z + bv.z, av.w + bv.w);
        }
        return;
    }

    if (((n & 1) == 0) && ((align_mask & 0x7u) == 0u)) {
        const int n2 = n >> 1;
        float2* __restrict__ a2 = reinterpret_cast<float2*>(a);
        const float2* __restrict__ b2 = reinterpret_cast<const float2*>(b);
        for (int i = blockIdx.x * blockDim.x + threadIdx.x;
             i < n2;
             i += gridDim.x * blockDim.x) {
            const float2 av = a2[i];
            const float2 bv = b2[i];
            a2[i] = make_float2(av.x + bv.x, av.y + bv.y);
        }
        return;
    }

    for (int i = blockIdx.x * blockDim.x + threadIdx.x;
         i < n;
         i += gridDim.x * blockDim.x) {
        a[i] += b[i];
    }
}

__device__ void neugn_device_callable_copy_row_smem(const float* in, float* out, int row_idx, int cols, void*) {
    const float* in_row = in + static_cast<unsigned long long>(row_idx) * cols;
    const uintptr_t align_mask = reinterpret_cast<uintptr_t>(in_row) |
                                 reinterpret_cast<uintptr_t>(out);
    if (((cols & 3) == 0) && ((align_mask & 0xfu) == 0u)) {
        const int cols4 = cols >> 2;
        const float4* __restrict__ in4 = reinterpret_cast<const float4*>(in_row);
        float4* __restrict__ out4 = reinterpret_cast<float4*>(out);
        for (int i = blockIdx.x * blockDim.x + threadIdx.x;
             i < cols4;
             i += gridDim.x * blockDim.x) {
            out4[i] = in4[i];
        }
        return;
    }

    if (((cols & 1) == 0) && ((align_mask & 0x7u) == 0u)) {
        const int cols2 = cols >> 1;
        const float2* __restrict__ in2 = reinterpret_cast<const float2*>(in_row);
        float2* __restrict__ out2 = reinterpret_cast<float2*>(out);
        for (int i = blockIdx.x * blockDim.x + threadIdx.x;
             i < cols2;
             i += gridDim.x * blockDim.x) {
            out2[i] = in2[i];
        }
        return;
    }

    for (int i = blockIdx.x * blockDim.x + threadIdx.x;
         i < cols;
         i += gridDim.x * blockDim.x) {
        out[i] = in_row[i];
    }
}

__device__ void neugn_device_callable_pack_candidate_output_weight_rows_smem(
    const float* w_out,
    const float* b_out,
    const uint32_t* candidate_ids,
    unsigned long long candidate_begin,
    int candidate_count,
    int vocab,
    int hidden_dim,
    float* packed_w,
    float* packed_b,
    void*)
{
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warps_per_block = blockDim.x >> 5;
    const uintptr_t align_mask = reinterpret_cast<uintptr_t>(w_out) |
                                 reinterpret_cast<uintptr_t>(packed_w);
    const bool vec4_ok = ((hidden_dim & 3) == 0) && ((align_mask & 0xfu) == 0u);

    // For normal candidate tiles, one warp owns one candidate row.  This mirrors
    // the direct-score path and avoids rereading candidate_ids once per weight
    // element.  Small candidate tiles keep the older flat copy path so all 256
    // threads can still help a single/few rows.
    if (candidate_count >= warps_per_block) {
        for (int local_candidate = static_cast<int>(blockIdx.x) * warps_per_block + warp_id;
             local_candidate < candidate_count;
             local_candidate += static_cast<int>(gridDim.x) * warps_per_block) {
            const uint32_t v = candidate_ids[candidate_begin + static_cast<unsigned long long>(local_candidate)];
            float* __restrict__ dst = packed_w + static_cast<unsigned long long>(local_candidate) * hidden_dim;
            if (vec4_ok) {
                const int hidden4 = hidden_dim >> 2;
                float4* __restrict__ dst4 = reinterpret_cast<float4*>(dst);
                if (v < static_cast<uint32_t>(vocab)) {
                    const float4* __restrict__ src4 = reinterpret_cast<const float4*>(
                        w_out + static_cast<unsigned long long>(v) * hidden_dim);
                    for (int k4 = lane; k4 < hidden4; k4 += 32) {
                        dst4[k4] = src4[k4];
                    }
                } else {
                    const float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    for (int k4 = lane; k4 < hidden4; k4 += 32) {
                        dst4[k4] = z;
                    }
                }
            } else {
                if (v < static_cast<uint32_t>(vocab)) {
                    const float* __restrict__ src = w_out + static_cast<unsigned long long>(v) * hidden_dim;
                    for (int k = lane; k < hidden_dim; k += 32) {
                        dst[k] = src[k];
                    }
                } else {
                    for (int k = lane; k < hidden_dim; k += 32) {
                        dst[k] = 0.0f;
                    }
                }
            }
            if (lane == 0) {
                packed_b[local_candidate] = (v < static_cast<uint32_t>(vocab)) ? b_out[v] : -FLT_MAX;
            }
        }
        return;
    }

    if (vec4_ok) {
        const int hidden4 = hidden_dim >> 2;
        const unsigned long long total4 = static_cast<unsigned long long>(candidate_count) *
                                          static_cast<unsigned long long>(hidden4);
        for (unsigned long long idx4 = static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
             idx4 < total4;
             idx4 += static_cast<unsigned long long>(gridDim.x) * blockDim.x) {
            const int local_candidate = static_cast<int>(idx4 / hidden4);
            const int k4 = static_cast<int>(idx4 - static_cast<unsigned long long>(local_candidate) * hidden4);
            const uint32_t v = candidate_ids[candidate_begin + static_cast<unsigned long long>(local_candidate)];
            float4 out = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (v < static_cast<uint32_t>(vocab)) {
                out = reinterpret_cast<const float4*>(
                    w_out + static_cast<unsigned long long>(v) * hidden_dim)[k4];
            }
            reinterpret_cast<float4*>(packed_w + static_cast<unsigned long long>(local_candidate) * hidden_dim)[k4] = out;
        }
    } else {
        const unsigned long long total = static_cast<unsigned long long>(candidate_count) *
                                         static_cast<unsigned long long>(hidden_dim);
        for (unsigned long long idx = static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
             idx < total;
             idx += static_cast<unsigned long long>(gridDim.x) * blockDim.x) {
            const int local_candidate = static_cast<int>(idx / hidden_dim);
            const int k = static_cast<int>(idx - static_cast<unsigned long long>(local_candidate) * hidden_dim);
            const uint32_t v = candidate_ids[candidate_begin + static_cast<unsigned long long>(local_candidate)];
            packed_w[idx] = (v < static_cast<uint32_t>(vocab)) ?
                w_out[static_cast<unsigned long long>(v) * hidden_dim + k] : 0.0f;
        }
    }

    for (int i = blockIdx.x * blockDim.x + threadIdx.x;
         i < candidate_count;
         i += gridDim.x * blockDim.x) {
        const uint32_t v = candidate_ids[candidate_begin + static_cast<unsigned long long>(i)];
        packed_b[i] = (v < static_cast<uint32_t>(vocab)) ? b_out[v] : -FLT_MAX;
    }
}

__device__ void neugn_device_callable_scatter_candidate_output_scores_from_dense_smem(
    const float* dense_scores,
    const unsigned long long* candidate_offsets,
    unsigned long long row_offset,
    int rows,
    unsigned long long candidate_begin,
    int candidate_count,
    float* candidate_scores,
    void*)
{
    const int local_row = blockIdx.x;
    if (local_row >= rows) return;
    const unsigned long long global_row = row_offset + static_cast<unsigned long long>(local_row);
    unsigned long long begin = candidate_offsets[global_row];
    unsigned long long end = candidate_offsets[global_row + 1ull];
    const unsigned long long tile_end = candidate_begin + static_cast<unsigned long long>(candidate_count);
    if (begin < candidate_begin) begin = candidate_begin;
    if (end > tile_end) end = tile_end;
    if (begin >= end) return;
    const float* row_dense = dense_scores + static_cast<unsigned long long>(local_row) *
                                           static_cast<unsigned long long>(candidate_count);
    for (unsigned long long p = begin + static_cast<unsigned long long>(threadIdx.x);
         p < end;
         p += static_cast<unsigned long long>(blockDim.x)) {
        candidate_scores[p] = row_dense[p - candidate_begin];
    }
}

__device__ void neugn_device_callable_candidate_output_direct_scores_smem(
    const float* h,
    const float* w_out,
    const float* b_out,
    const unsigned long long* candidate_offsets,
    const uint32_t* candidate_ids,
    unsigned long long row_offset,
    int rows,
    int vocab,
    int hidden_dim,
    int candidate_blocks_per_row,
    float* candidate_scores,
    void*)
{
    const int blocks_per_row = (candidate_blocks_per_row > 0) ? candidate_blocks_per_row : 1;
    const int local_row = static_cast<int>(blockIdx.x) / blocks_per_row;
    const int candidate_block = static_cast<int>(blockIdx.x) - local_row * blocks_per_row;
    if (local_row >= rows) return;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps_per_block = blockDim.x >> 5;
    const unsigned long long global_row = row_offset + static_cast<unsigned long long>(local_row);
    const unsigned long long begin = candidate_offsets[global_row];
    const unsigned long long end = candidate_offsets[global_row + 1ull];
    const float* __restrict__ h_row = h + static_cast<unsigned long long>(local_row) * hidden_dim;
    const bool h_vec4_ok = ((hidden_dim & 3) == 0) && neugn_dc_is_aligned_16(h_row) && neugn_dc_is_aligned_16(w_out);

    const unsigned long long first = begin +
        static_cast<unsigned long long>(candidate_block * warps_per_block + warp);
    const unsigned long long stride = static_cast<unsigned long long>(blocks_per_row * warps_per_block);

    // Multiple CTAs may cooperate on one row for latency-sensitive small-row
    // batches.  A candidate is still owned by exactly one warp, so no inter-CTA
    // reduction or atomic is needed and the function remains fusion-friendly.
    for (unsigned long long p = first; p < end; p += stride) {
        const uint32_t v = candidate_ids[p];
        float acc = 0.0f;
        if (v < static_cast<uint32_t>(vocab)) {
            const float* __restrict__ w_row = w_out + static_cast<unsigned long long>(v) * hidden_dim;
            if (h_vec4_ok) {
                if (hidden_dim == 256) {
                    acc = neugn_dc_dot_vec4_fixed<256>(h_row, w_row, lane);
                } else if (hidden_dim == 512) {
                    acc = neugn_dc_dot_vec4_fixed<512>(h_row, w_row, lane);
                } else if (hidden_dim == 768) {
                    acc = neugn_dc_dot_vec4_fixed<768>(h_row, w_row, lane);
                } else if (hidden_dim == 1024) {
                    acc = neugn_dc_dot_vec4_fixed<1024>(h_row, w_row, lane);
                } else {
                    acc = neugn_dc_dot_vec4_dynamic(h_row, w_row, hidden_dim, lane);
                }
            } else {
#pragma unroll 4
                for (int k = lane; k < hidden_dim; k += 32) {
                    acc = fmaf(h_row[k], w_row[k], acc);
                }
            }
            acc = neugn_dc_warp_reduce_sum(acc);
            if (lane == 0) candidate_scores[p] = acc + b_out[v];
        } else if (lane == 0) {
            candidate_scores[p] = -FLT_MAX;
        }
    }
}

__global__ void neugn_device_callable_decoder_init_wrapper_kernel(NeuGNDeviceCallableDecoderInitParams p) {
    extern __shared__ unsigned char smem[];
    neugn_device_callable_decoder_init_smem(p, smem);
}

__global__ void neugn_device_callable_rmsnorm_wrapper_kernel(
    const float* x, const float* w, float* y, int rows, int dim, float eps) {
    extern __shared__ unsigned char smem[];
    neugn_device_callable_rmsnorm_smem(x, w, y, rows, dim, eps, smem);
}

__global__ void neugn_device_callable_add_rmsnorm_wrapper_kernel(
    float* x, const float* addend, const float* w, float* y, int rows, int dim, float eps) {
    extern __shared__ unsigned char smem[];
    neugn_device_callable_add_rmsnorm_smem(x, addend, w, y, rows, dim, eps, smem);
}

__global__ void neugn_device_callable_add_rmsnorm_copy_row_wrapper_kernel(
    float* x, const float* addend, const float* w, float* y, float* graph_out,
    int batch, int seq, int copy_row_idx, int rows, int dim, float eps) {
    extern __shared__ unsigned char smem[];
    neugn_device_callable_add_rmsnorm_copy_row_smem(
        x, addend, w, y, graph_out, batch, seq, copy_row_idx, rows, dim, eps, smem);
}

__global__ void neugn_device_callable_packed_swiglu_wrapper_kernel(
    const float* packed, float* out, int rows, int ffn_dim, int vectorized) {
    extern __shared__ unsigned char smem[];
    neugn_device_callable_packed_swiglu_smem(packed, out, rows, ffn_dim, vectorized, smem);
}

__global__ __launch_bounds__(DC_THREADS) void neugn_device_callable_ffn_swiglu_wrapper_kernel(
    NeuGNDeviceCallableFfnSwiGLUParams params) {
    extern __shared__ __align__(16) unsigned char smem[];
    neugn_device_callable_ffn_swiglu_tile_64x128_cp_async_smem(params, smem);
}


// Guarded fused SwiGLU for the final non-64-aligned row tile.  The main
// prefix still uses the Tensor Core cp.async tile above; this tail kernel only
// covers at most 63 rows per forward chunk, so it avoids falling the whole
// chunk back to w13 GEMM + standalone SwiGLU.
__global__ void neugn_device_callable_ffn_swiglu_tail_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w13,
    float* __restrict__ out,
    int row_start,
    int tail_rows,
    int dim,
    int ffn_dim)
{
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int local_row = blockIdx.y;
    if (local_row >= tail_rows || col >= ffn_dim) return;

    const int row = row_start + local_row;
    const float* __restrict__ x_row = x + row * dim;
    const float* __restrict__ w_gate = w13 + col * dim;
    const float* __restrict__ w_up = w13 + (ffn_dim + col) * dim;

    float gate = 0.0f;
    float up = 0.0f;
#pragma unroll 4
    for (int kk = 0; kk < dim; ++kk) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        const float xv = wmma::__float_to_tf32(x_row[kk]);
        gate += xv * wmma::__float_to_tf32(w_gate[kk]);
        up   += xv * wmma::__float_to_tf32(w_up[kk]);
#else
        const float xv = x_row[kk];
        gate += xv * w_gate[kk];
        up   += xv * w_up[kk];
#endif
    }
    out[row * ffn_dim + col] = (gate / (1.0f + __expf(-gate))) * up;
}

__global__ void neugn_device_callable_add_inplace_wrapper_kernel(float* a, const float* b, int n) {
    extern __shared__ unsigned char smem[];
    neugn_device_callable_add_inplace_smem(a, b, n, smem);
}

__global__ void neugn_device_callable_copy_row_wrapper_kernel(const float* in, float* out, int row_idx, int cols) {
    extern __shared__ unsigned char smem[];
    neugn_device_callable_copy_row_smem(in, out, row_idx, cols, smem);
}

__global__ void neugn_device_callable_pack_candidate_output_weight_rows_wrapper_kernel(
    const float* w_out, const float* b_out, const uint32_t* candidate_ids,
    unsigned long long candidate_begin, int candidate_count, int vocab, int hidden_dim,
    float* packed_w, float* packed_b) {
    extern __shared__ unsigned char smem[];
    neugn_device_callable_pack_candidate_output_weight_rows_smem(
        w_out, b_out, candidate_ids, candidate_begin, candidate_count, vocab,
        hidden_dim, packed_w, packed_b, smem);
}

__global__ void neugn_device_callable_scatter_candidate_output_scores_from_dense_wrapper_kernel(
    const float* dense_scores, const unsigned long long* candidate_offsets,
    unsigned long long row_offset, int rows, unsigned long long candidate_begin,
    int candidate_count, float* candidate_scores) {
    extern __shared__ unsigned char smem[];
    neugn_device_callable_scatter_candidate_output_scores_from_dense_smem(
        dense_scores, candidate_offsets, row_offset, rows, candidate_begin,
        candidate_count, candidate_scores, smem);
}

__global__ void neugn_device_callable_candidate_output_direct_scores_wrapper_kernel(
    const float* h, const float* w_out, const float* b_out,
    const unsigned long long* candidate_offsets, const uint32_t* candidate_ids,
    unsigned long long row_offset, int rows, int vocab, int hidden_dim,
    int candidate_blocks_per_row, float* candidate_scores) {
    extern __shared__ unsigned char smem[];
    neugn_device_callable_candidate_output_direct_scores_smem(
        h, w_out, b_out, candidate_offsets, candidate_ids, row_offset, rows,
        vocab, hidden_dim, candidate_blocks_per_row, candidate_scores, smem);
}

void launch_device_callable_decoder_init_cuda(
    const float* graph, const int64_t* tokens, const int64_t* subnode,
    const float* tok_table, const float* node_table, const float* type, const float* pos,
    float* decoder_h, int token_len, int dim, cudaStream_t stream)
{
    if (token_len < 0 || dim <= 0) return;
    NeuGNDeviceCallableDecoderInitParams p{};
    p.graph = graph; p.tokens = tokens; p.token_stride = token_len;
    p.subnode = subnode; p.subnode_stride = token_len; p.tok_table = tok_table;
    p.node_table = node_table; p.type = type; p.pos = pos; p.decoder_h = decoder_h;
    p.batch = 1; p.token_len = token_len; p.seq = token_len + 1; p.dim = dim; p.shared_graph = 1;
    const int total = p.batch * p.seq * p.dim;
    const uintptr_t align_mask = reinterpret_cast<uintptr_t>(graph) |
                                 reinterpret_cast<uintptr_t>(tok_table) |
                                 reinterpret_cast<uintptr_t>(node_table) |
                                 reinterpret_cast<uintptr_t>(type) |
                                 reinterpret_cast<uintptr_t>(pos) |
                                 reinterpret_cast<uintptr_t>(decoder_h);
    const bool vec4_ok = ((dim & 3) == 0) && ((align_mask & 0xfu) == 0u);
    const int launch_elems = vec4_ok ? (total >> 2) : total;
    neugn_dc_profile_op_launch(
        NeuGNDCOpKind::DecoderInit, p.batch, p.seq, p.dim, p.token_len,
        static_cast<double>(p.batch) * p.seq * p.dim,
        stream, [&]() {
            neugn_device_callable_decoder_init_wrapper_kernel<<<(launch_elems + DC_THREADS - 1) / DC_THREADS, DC_THREADS, 0, stream>>>(p);
        });
}

void launch_device_callable_batched_decoder_init_shared_graph_cuda(
    const float* graph, const int64_t* tokens, int token_stride,
    const int64_t* subnode, int subnode_stride, const float* tok_table,
    const float* node_table, const float* type, const float* pos, float* decoder_h,
    int batch, int token_len, int seq, int dim, cudaStream_t stream)
{
    if (batch <= 0 || token_len < 0 || seq <= 0 || dim <= 0) return;
    NeuGNDeviceCallableDecoderInitParams p{};
    p.graph = graph; p.tokens = tokens; p.token_stride = token_stride;
    p.subnode = subnode; p.subnode_stride = subnode_stride; p.tok_table = tok_table;
    p.node_table = node_table; p.type = type; p.pos = pos; p.decoder_h = decoder_h;
    p.batch = batch; p.token_len = token_len; p.seq = seq; p.dim = dim; p.shared_graph = 1;
    const int total = batch * seq * dim;
    const uintptr_t align_mask = reinterpret_cast<uintptr_t>(graph) |
                                 reinterpret_cast<uintptr_t>(tok_table) |
                                 reinterpret_cast<uintptr_t>(node_table) |
                                 reinterpret_cast<uintptr_t>(type) |
                                 reinterpret_cast<uintptr_t>(pos) |
                                 reinterpret_cast<uintptr_t>(decoder_h);
    const bool vec4_ok = ((dim & 3) == 0) && ((align_mask & 0xfu) == 0u);
    const int launch_elems = vec4_ok ? (total >> 2) : total;
    neugn_dc_profile_op_launch(
        NeuGNDCOpKind::BatchedDecoderInit, batch, seq, dim, token_len,
        static_cast<double>(batch) * seq * dim,
        stream, [&]() {
            neugn_device_callable_decoder_init_wrapper_kernel<<<(launch_elems + DC_THREADS - 1) / DC_THREADS, DC_THREADS, 0, stream>>>(p);
        });
}


__global__ __launch_bounds__(DC_THREADS) void neugn_device_callable_rmsnorm512_bf16_kernel(
    const float* __restrict__ x, const float* __restrict__ w,
    float* __restrict__ y, __nv_bfloat16* __restrict__ y_lowp,
    int rows, float eps)
{
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const unsigned long long base = static_cast<unsigned long long>(row) * 512ull;
    const float x0 = x[base + tid];
    const float x1 = x[base + tid + 256];
    float ss = fmaf(x0, x0, x1 * x1);
    ss = neugn_dc_block_reduce_sum_remaining(ss);
    const float inv = rsqrtf(ss * (1.0f / 512.0f) + eps);
    const float y0 = x0 * inv * w[tid];
    const float y1 = x1 * inv * w[tid + 256];
    y[base + tid] = y0;
    y[base + tid + 256] = y1;
    y_lowp[base + tid] = __float2bfloat16(y0);
    y_lowp[base + tid + 256] = __float2bfloat16(y1);
}

__global__ __launch_bounds__(DC_THREADS) void neugn_device_callable_add_rmsnorm512_bf16_kernel(
    float* __restrict__ x, const float* __restrict__ addend, const float* __restrict__ w,
    float* __restrict__ y, __nv_bfloat16* __restrict__ y_lowp,
    int rows, float eps)
{
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const unsigned long long base = static_cast<unsigned long long>(row) * 512ull;
    const float u0 = x[base + tid] + addend[base + tid];
    const float u1 = x[base + tid + 256] + addend[base + tid + 256];
    x[base + tid] = u0;
    x[base + tid + 256] = u1;
    float ss = fmaf(u0, u0, u1 * u1);
    ss = neugn_dc_block_reduce_sum_remaining(ss);
    const float inv = rsqrtf(ss * (1.0f / 512.0f) + eps);
    const float y0 = u0 * inv * w[tid];
    const float y1 = u1 * inv * w[tid + 256];
    y[base + tid] = y0;
    y[base + tid + 256] = y1;
    y_lowp[base + tid] = __float2bfloat16(y0);
    y_lowp[base + tid + 256] = __float2bfloat16(y1);
}

__global__ __launch_bounds__(DC_THREADS) void neugn_device_callable_add_rmsnorm512_copy_row_bf16_kernel(
    float* __restrict__ x, const float* __restrict__ addend, const float* __restrict__ w,
    float* __restrict__ y, __nv_bfloat16* __restrict__ y_lowp,
    float* __restrict__ graph_out, __nv_bfloat16* __restrict__ graph_lowp,
    int batch, int seq, int copy_row_idx, int rows, float eps)
{
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const unsigned long long base = static_cast<unsigned long long>(row) * 512ull;
    const float u0 = x[base + tid] + addend[base + tid];
    const float u1 = x[base + tid + 256] + addend[base + tid + 256];
    x[base + tid] = u0;
    x[base + tid + 256] = u1;
    float ss = fmaf(u0, u0, u1 * u1);
    ss = neugn_dc_block_reduce_sum_remaining(ss);
    const float inv = rsqrtf(ss * (1.0f / 512.0f) + eps);
    const float y0 = u0 * inv * w[tid];
    const float y1 = u1 * inv * w[tid + 256];
    y[base + tid] = y0;
    y[base + tid + 256] = y1;
    y_lowp[base + tid] = __float2bfloat16(y0);
    y_lowp[base + tid + 256] = __float2bfloat16(y1);

    const int b = row / seq;
    const int pos = row - b * seq;
    if (b < batch && pos == copy_row_idx) {
        const unsigned long long gout = static_cast<unsigned long long>(b) * 512ull;
        graph_out[gout + tid] = y0;
        graph_out[gout + tid + 256] = y1;
        graph_lowp[gout + tid] = __float2bfloat16(y0);
        graph_lowp[gout + tid + 256] = __float2bfloat16(y1);
    }
}

template <typename LowpT>
__global__ void neugn_device_callable_rmsnorm_lowp_wrapper_kernel(
    const float* x, const float* w, float* y, LowpT* y_lowp,
    int rows, int dim, float eps)
{
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const float* xr = x + static_cast<unsigned long long>(row) * dim;
    float ss = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        const float v = xr[i];
        ss = fmaf(v, v, ss);
    }
    ss = neugn_dc_block_reduce_sum_remaining(ss);
    const float inv = rsqrtf(ss / static_cast<float>(dim) + eps);
    float* yr = y + static_cast<unsigned long long>(row) * dim;
    LowpT* ylr = y_lowp + static_cast<unsigned long long>(row) * dim;
    for (int i = tid; i < dim; i += blockDim.x) {
        const float v = xr[i] * inv * w[i];
        yr[i] = v;
        ylr[i] = static_cast<LowpT>(v);
    }
}

template <typename LowpT>
__global__ void neugn_device_callable_add_rmsnorm_lowp_wrapper_kernel(
    float* x, const float* addend, const float* w, float* y, LowpT* y_lowp,
    int rows, int dim, float eps)
{
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) return;
    const int tid = threadIdx.x;
    float* xr = x + static_cast<unsigned long long>(row) * dim;
    const float* ar = addend + static_cast<unsigned long long>(row) * dim;
    float ss = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        const float u = xr[i] + ar[i];
        xr[i] = u;
        ss = fmaf(u, u, ss);
    }
    ss = neugn_dc_block_reduce_sum_remaining(ss);
    const float inv = rsqrtf(ss / static_cast<float>(dim) + eps);
    float* yr = y + static_cast<unsigned long long>(row) * dim;
    LowpT* ylr = y_lowp + static_cast<unsigned long long>(row) * dim;
    for (int i = tid; i < dim; i += blockDim.x) {
        const float v = xr[i] * inv * w[i];
        yr[i] = v;
        ylr[i] = static_cast<LowpT>(v);
    }
}

template <typename LowpT>
__global__ void neugn_device_callable_add_rmsnorm_copy_row_lowp_wrapper_kernel(
    float* x, const float* addend, const float* w, float* y, LowpT* y_lowp,
    float* graph_out, LowpT* graph_lowp,
    int batch, int seq, int copy_row_idx, int rows, int dim, float eps)
{
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) return;
    const int tid = threadIdx.x;
    float* xr = x + static_cast<unsigned long long>(row) * dim;
    const float* ar = addend + static_cast<unsigned long long>(row) * dim;
    float ss = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        const float u = xr[i] + ar[i];
        xr[i] = u;
        ss = fmaf(u, u, ss);
    }
    ss = neugn_dc_block_reduce_sum_remaining(ss);
    const float inv = rsqrtf(ss / static_cast<float>(dim) + eps);
    const int b = row / seq;
    const int pos = row - b * seq;
    float* yr = y + static_cast<unsigned long long>(row) * dim;
    LowpT* ylr = y_lowp + static_cast<unsigned long long>(row) * dim;
    float* gr = graph_out + static_cast<unsigned long long>(b) * dim;
    LowpT* glr = graph_lowp + static_cast<unsigned long long>(b) * dim;
    for (int i = tid; i < dim; i += blockDim.x) {
        const float v = xr[i] * inv * w[i];
        yr[i] = v;
        ylr[i] = static_cast<LowpT>(v);
        if (pos == copy_row_idx && b < batch) {
            gr[i] = v;
            glr[i] = static_cast<LowpT>(v);
        }
    }
}

void launch_device_callable_rmsnorm_cuda(const float* x, const float* w, float* y, int rows, int dim, float eps, cudaStream_t stream) {
    if (rows <= 0 || dim <= 0) return;
    neugn_dc_profile_op_launch(
        NeuGNDCOpKind::RmsNorm, rows, dim, 0, 0,
        static_cast<double>(rows) * dim,
        stream, [&]() {
            neugn_device_callable_rmsnorm_wrapper_kernel<<<rows, DC_THREADS, 0, stream>>>(x, w, y, rows, dim, eps);
        });
}

void launch_device_callable_add_rmsnorm_cuda(float* x, const float* addend, const float* w, float* y, int rows, int dim, float eps, cudaStream_t stream) {
    if (rows <= 0 || dim <= 0) return;
    neugn_dc_profile_op_launch(
        NeuGNDCOpKind::AddRmsNorm, rows, dim, 0, 0,
        static_cast<double>(rows) * dim,
        stream, [&]() {
            neugn_device_callable_add_rmsnorm_wrapper_kernel<<<rows, DC_THREADS, 0, stream>>>(x, addend, w, y, rows, dim, eps);
        });
}

void launch_device_callable_add_rmsnorm_copy_row_cuda(
    float* x, const float* addend, const float* w, float* y, float* graph_out,
    int batch, int seq, int copy_row_idx, int rows, int dim, float eps, cudaStream_t stream)
{
    if (batch <= 0 || seq <= 0 || rows <= 0 || dim <= 0) return;
    neugn_dc_profile_op_launch(
        NeuGNDCOpKind::AddRmsNormCopyRow, batch, seq, rows, dim,
        static_cast<double>(rows) * dim,
        stream, [&]() {
            neugn_device_callable_add_rmsnorm_copy_row_wrapper_kernel<<<rows, DC_THREADS, 0, stream>>>(
                x, addend, w, y, graph_out, batch, seq, copy_row_idx, rows, dim, eps);
        });
}


void launch_device_callable_rmsnorm_lowp_cuda(
    const float* x, const float* w, float* y, void* y_lowp,
    int rows, int dim, float eps, int lowp_kind, cudaStream_t stream)
{
    if (rows <= 0 || dim <= 0 || !y_lowp || lowp_kind != 2) return;
    auto* yl = reinterpret_cast<__nv_bfloat16*>(y_lowp);
    if (dim == 512) {
        neugn_dc_profile_op_launch(
            NeuGNDCOpKind::RmsNorm512Bf16, rows, dim, 0, 0,
            static_cast<double>(rows) * dim,
            stream, [&]() {
                neugn_device_callable_rmsnorm512_bf16_kernel<<<rows, DC_THREADS, 0, stream>>>(x, w, y, yl, rows, eps);
            });
        return;
    }
    neugn_dc_profile_op_launch(
        NeuGNDCOpKind::RmsNorm, rows, dim, 0, 0,
        static_cast<double>(rows) * dim,
        stream, [&]() {
            neugn_device_callable_rmsnorm_lowp_wrapper_kernel<__nv_bfloat16><<<rows, DC_THREADS, 0, stream>>>(
                x, w, y, yl, rows, dim, eps);
        });
}

void launch_device_callable_add_rmsnorm_lowp_cuda(
    float* x, const float* addend, const float* w, float* y, void* y_lowp,
    int rows, int dim, float eps, int lowp_kind, cudaStream_t stream)
{
    if (rows <= 0 || dim <= 0 || !y_lowp || lowp_kind != 2) return;
    auto* yl = reinterpret_cast<__nv_bfloat16*>(y_lowp);
    if (dim == 512) {
        neugn_dc_profile_op_launch(
            NeuGNDCOpKind::AddRmsNorm512Bf16, rows, dim, 0, 0,
            static_cast<double>(rows) * dim,
            stream, [&]() {
                neugn_device_callable_add_rmsnorm512_bf16_kernel<<<rows, DC_THREADS, 0, stream>>>(x, addend, w, y, yl, rows, eps);
            });
        return;
    }
    neugn_dc_profile_op_launch(
        NeuGNDCOpKind::AddRmsNorm, rows, dim, 0, 0,
        static_cast<double>(rows) * dim,
        stream, [&]() {
            neugn_device_callable_add_rmsnorm_lowp_wrapper_kernel<__nv_bfloat16><<<rows, DC_THREADS, 0, stream>>>(
                x, addend, w, y, yl, rows, dim, eps);
        });
}

void launch_device_callable_add_rmsnorm_copy_row_lowp_cuda(
    float* x, const float* addend, const float* w, float* y, void* y_lowp,
    float* graph_out, void* graph_lowp,
    int batch, int seq, int copy_row_idx, int rows, int dim, float eps,
    int lowp_kind, cudaStream_t stream)
{
    if (batch <= 0 || seq <= 0 || rows <= 0 || dim <= 0 || !y_lowp || !graph_lowp || lowp_kind != 2) return;
    auto* yl = reinterpret_cast<__nv_bfloat16*>(y_lowp);
    auto* gl = reinterpret_cast<__nv_bfloat16*>(graph_lowp);
    if (dim == 512) {
        neugn_dc_profile_op_launch(
            NeuGNDCOpKind::AddRmsNormCopyRow512Bf16, batch, seq, rows, dim,
            static_cast<double>(rows) * dim,
            stream, [&]() {
                neugn_device_callable_add_rmsnorm512_copy_row_bf16_kernel<<<rows, DC_THREADS, 0, stream>>>(
                    x, addend, w, y, yl, graph_out, gl, batch, seq, copy_row_idx, rows, eps);
            });
        return;
    }
    neugn_dc_profile_op_launch(
        NeuGNDCOpKind::AddRmsNormCopyRow, batch, seq, rows, dim,
        static_cast<double>(rows) * dim,
        stream, [&]() {
            neugn_device_callable_add_rmsnorm_copy_row_lowp_wrapper_kernel<__nv_bfloat16><<<rows, DC_THREADS, 0, stream>>>(
                x, addend, w, y, yl, graph_out, gl, batch, seq, copy_row_idx, rows, dim, eps);
        });
}

void launch_device_callable_packed_swiglu_cuda(const float* packed, float* out, int rows, int ffn_dim, cudaStream_t stream) {
    if (rows <= 0 || ffn_dim <= 0) return;
    const uintptr_t pp = reinterpret_cast<uintptr_t>(packed);
    const uintptr_t op = reinterpret_cast<uintptr_t>(out);
    const int vectorized = ((ffn_dim % 4) == 0 && ((pp | op) & 0xfu) == 0) ? 1 : 0;
    const int elems = vectorized ? rows * (ffn_dim / 4) : rows * ffn_dim;
    neugn_dc_profile_op_launch(
        NeuGNDCOpKind::PackedSwiGLU, rows, ffn_dim, vectorized, 0,
        static_cast<double>(rows) * ffn_dim,
        stream, [&]() {
            neugn_device_callable_packed_swiglu_wrapper_kernel<<<(elems + DC_THREADS - 1) / DC_THREADS, DC_THREADS, 0, stream>>>(
                packed, out, rows, ffn_dim, vectorized);
        });
}

static bool neugn_dc_ffn_swiglu_launch_supported() {
    static int cached_max_optin = -1;
    static int cached_attr_set = 0;
    const int required = DC_FFN_SWIGLU_SMEM_BYTES;
    if (cached_attr_set >= required) return true;

    if (cached_max_optin < 0) {
        int dev = 0;
        cudaError_t st = cudaGetDevice(&dev);
        if (st != cudaSuccess) { cudaGetLastError(); cached_max_optin = 0; return false; }
        int max_optin_smem = 0;
        st = cudaDeviceGetAttribute(&max_optin_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
        cached_max_optin = (st == cudaSuccess) ? max_optin_smem : 0;
        if (st != cudaSuccess) cudaGetLastError();
    }
    if (cached_max_optin < required) return false;

    cudaError_t st = cudaFuncSetAttribute(
        neugn_device_callable_ffn_swiglu_wrapper_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        required);
    if (st != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    cached_attr_set = required;
    return true;
}

bool launch_device_callable_ffn_swiglu_cuda(
    const float* x,
    const float* w13,
    float* out,
    int rows,
    int dim,
    int ffn_dim,
    cudaStream_t stream)
{
    if (rows <= 0 || dim <= 0 || ffn_dim <= 0) return false;
    // Small tails do not provide enough work to amortize the guarded fused
    // tail path.  In the dblp profile, rows=4248 was slower with fusion than
    // the original w13 GEMM + packed_swiglu path.
    constexpr int DC_FFN_SWIGLU_MIN_ROWS = 16384;
    if (rows < DC_FFN_SWIGLU_MIN_ROWS) return false;
    if (!neugn_dc_current_device_supports_tf32_wmma()) return false;
    if ((ffn_dim % DC_FFN_SWIGLU_BN) != 0 ||
        (dim % DC_FFN_SWIGLU_K_STAGE) != 0) {
        return false;
    }
    if (!neugn_dc_ffn_swiglu_launch_supported()) return false;

    const int full_rows = (rows / DC_FFN_SWIGLU_BM) * DC_FFN_SWIGLU_BM;
    const int tail_rows = rows - full_rows;
    if (full_rows <= 0) return false;

    NeuGNDeviceCallableFfnSwiGLUParams params{};
    params.x = x;
    params.w13 = w13;
    params.out = out;
    params.rows = full_rows;
    params.dim = dim;
    params.ffn_dim = ffn_dim;
    params.tile_m = -1;
    params.tile_n = -1;

    const dim3 grid(ffn_dim / DC_FFN_SWIGLU_BN, full_rows / DC_FFN_SWIGLU_BM, 1);
    const dim3 block(DC_THREADS);
    constexpr size_t smem = DC_FFN_SWIGLU_SMEM_BYTES;

    auto launch_body = [&]() {
        neugn_device_callable_ffn_swiglu_wrapper_kernel<<<grid, block, smem, stream>>>(params);
        if (tail_rows > 0) {
            constexpr int tail_threads = 256;
            const dim3 tail_grid((ffn_dim + tail_threads - 1) / tail_threads,
                                 tail_rows,
                                 1);
            neugn_device_callable_ffn_swiglu_tail_kernel<<<tail_grid, tail_threads, 0, stream>>>(
                x, w13, out, full_rows, tail_rows, dim, ffn_dim);
        }
    };

    const bool linear_prof = neugn_dc_linear_profile_enabled();
    const bool op_prof = neugn_dc_op_profile_enabled();
    if (linear_prof || op_prof) {
        cudaEvent_t start{}, stop{};
        if (cudaEventCreate(&start) == cudaSuccess && cudaEventCreate(&stop) == cudaSuccess) {
            cudaEventRecord(start, stream);
            launch_body();
            cudaEventRecord(stop, stream);
            cudaEventSynchronize(stop);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, start, stop);
            cudaEventDestroy(start);
            cudaEventDestroy(stop);
            // Report the mathematically equivalent w13 GEMM shape.  The fused
            // path computes the Tensor Core prefix and a guarded fused tail.
            if (linear_prof) {
                neugn_dc_record_linear_profile(
                    NeuGNLinearKernelKind::WmmaTf32_64x128_CpAsync_SwiGLU,
                    rows, dim, 2 * ffn_dim, NeuGNLinearAct::None, false, ms);
            }
            if (op_prof) {
                neugn_dc_record_op_profile(
                    NeuGNDCOpKind::FfnSwiGLU, rows, dim, ffn_dim, tail_rows,
                    2.0 * static_cast<double>(rows) * dim * 2 * ffn_dim, ms);
            }
            return true;
        }
        if (start) cudaEventDestroy(start);
        if (stop) cudaEventDestroy(stop);
    }

    launch_body();
    return true;
}


struct NeuGNDeviceCallableFfnSwiGLULowpParams {
    const void* x;
    const void* w13;
    float* out;
    void* out_lowp;
    int rows;
    int dim;
    int ffn_dim;
    int vec_store;
};

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ void neugn_dc_store_bf16_pair(
    __nv_bfloat16* __restrict__ out, unsigned long long offset, float v0, float v1)
{
    // offset is guaranteed even in the full-tile SwiGLU paths because ffn_dim
    // and tile_col are multiples of 16.  Storing two BF16 values at once reduces
    // epilogue store instruction count and improves global-store coalescing.
    __nv_bfloat162 packed = __floats2bfloat162_rn(v0, v1);
    *reinterpret_cast<__nv_bfloat162*>(out + offset) = packed;
}
#endif


__global__ __launch_bounds__(DC_THREADS) void neugn_device_callable_ffn_swiglu_bf16_128x128_cp_async_kernel(
    NeuGNDeviceCallableFfnSwiGLULowpParams p)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    extern __shared__ __align__(16) unsigned char smem_raw[];
    __nv_bfloat16* smem = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    __nv_bfloat16* As0 = smem;
    __nv_bfloat16* As1 = As0 + DC_BF16_FFN_SWIGLU128_BM * DC_BF16_FFN_SWIGLU128_A_LD;
    __nv_bfloat16* Bg0 = As1 + DC_BF16_FFN_SWIGLU128_BM * DC_BF16_FFN_SWIGLU128_A_LD;
    __nv_bfloat16* Bg1 = Bg0 + DC_BF16_FFN_SWIGLU128_BN * DC_BF16_FFN_SWIGLU128_B_LD;
    __nv_bfloat16* Bu0 = Bg1 + DC_BF16_FFN_SWIGLU128_BN * DC_BF16_FFN_SWIGLU128_B_LD;
    __nv_bfloat16* Bu1 = Bu0 + DC_BF16_FFN_SWIGLU128_BN * DC_BF16_FFN_SWIGLU128_B_LD;
    float* Cs = reinterpret_cast<float*>(Bu1 + DC_BF16_FFN_SWIGLU128_BN * DC_BF16_FFN_SWIGLU128_B_LD);
    __nv_bfloat16* As[2] = {As0, As1};
    __nv_bfloat16* Bg[2] = {Bg0, Bg1};
    __nv_bfloat16* Bu[2] = {Bu0, Bu1};

    const __nv_bfloat16* __restrict__ x = reinterpret_cast<const __nv_bfloat16*>(p.x);
    const __nv_bfloat16* __restrict__ w13 = reinterpret_cast<const __nv_bfloat16*>(p.w13);
    __nv_bfloat16* __restrict__ out_lowp = reinterpret_cast<__nv_bfloat16*>(p.out_lowp);
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_row_group = warp_id >> 2;  // 0..1, each owns 4 row fragments
    const int warp_col_group = warp_id & 3;   // 0..3, each owns 2 column fragments
    const int block_m = static_cast<int>(blockIdx.y) * DC_BF16_FFN_SWIGLU128_BM;
    const int block_n = static_cast<int>(blockIdx.x) * DC_BF16_FFN_SWIGLU128_BN;

    // This fast path is launched only for full aligned tiles.  Keep a guard so
    // accidental use cannot read/write out of bounds.
    if (block_m + DC_BF16_FFN_SWIGLU128_BM > p.rows ||
        block_n + DC_BF16_FFN_SWIGLU128_BN > p.ffn_dim ||
        (p.dim % DC_BF16_FFN_SWIGLU128_K_STAGE) != 0) {
        return;
    }

    wmma::fragment<wmma::accumulator, 16, 16, DC_BF16_FFN_SWIGLU128_BK, float>
        gate_frag[DC_BF16_FFN_SWIGLU128_ROW_FRAGS][DC_BF16_FFN_SWIGLU128_COL_FRAGS];
    wmma::fragment<wmma::accumulator, 16, 16, DC_BF16_FFN_SWIGLU128_BK, float>
        up_frag[DC_BF16_FFN_SWIGLU128_ROW_FRAGS][DC_BF16_FFN_SWIGLU128_COL_FRAGS];
#pragma unroll
    for (int fr = 0; fr < DC_BF16_FFN_SWIGLU128_ROW_FRAGS; ++fr) {
#pragma unroll
        for (int fc = 0; fc < DC_BF16_FFN_SWIGLU128_COL_FRAGS; ++fc) {
            wmma::fill_fragment(gate_frag[fr][fc], 0.0f);
            wmma::fill_fragment(up_frag[fr][fc], 0.0f);
        }
    }

    neugn_dc_load_stage_cp_async_bf16_ffn_swiglu_generic<
        DC_BF16_FFN_SWIGLU128_BM, DC_BF16_FFN_SWIGLU128_BN,
        DC_BF16_FFN_SWIGLU128_K_STAGE, DC_BF16_FFN_SWIGLU128_A_LD,
        DC_BF16_FFN_SWIGLU128_B_LD>(
        x, w13, As[0], Bg[0], Bu[0], block_m, block_n, 0, p.dim, p.ffn_dim);
    neugn_dc_cp_async_commit();

    const int num_stages = p.dim / DC_BF16_FFN_SWIGLU128_K_STAGE;
    for (int stage_idx = 0; stage_idx < num_stages; ++stage_idx) {
        const int smem_stage = stage_idx & 1;
        const int next_stage = smem_stage ^ 1;
        const int next_tk = (stage_idx + 1) * DC_BF16_FFN_SWIGLU128_K_STAGE;
        neugn_dc_cp_async_wait_all();
        __syncthreads();
        if (stage_idx + 1 < num_stages) {
            neugn_dc_load_stage_cp_async_bf16_ffn_swiglu_generic<
                DC_BF16_FFN_SWIGLU128_BM, DC_BF16_FFN_SWIGLU128_BN,
                DC_BF16_FFN_SWIGLU128_K_STAGE, DC_BF16_FFN_SWIGLU128_A_LD,
                DC_BF16_FFN_SWIGLU128_B_LD>(
                x, w13, As[next_stage], Bg[next_stage], Bu[next_stage],
                block_m, block_n, next_tk, p.dim, p.ffn_dim);
            neugn_dc_cp_async_commit();
        }

#pragma unroll
        for (int kk = 0; kk < DC_BF16_FFN_SWIGLU128_K_STAGE; kk += DC_BF16_FFN_SWIGLU128_BK) {
            wmma::fragment<wmma::matrix_a, 16, 16, DC_BF16_FFN_SWIGLU128_BK, __nv_bfloat16, wmma::row_major>
                a_frag[DC_BF16_FFN_SWIGLU128_ROW_FRAGS];
            wmma::fragment<wmma::matrix_b, 16, 16, DC_BF16_FFN_SWIGLU128_BK, __nv_bfloat16, wmma::col_major>
                bg_frag[DC_BF16_FFN_SWIGLU128_COL_FRAGS];
            wmma::fragment<wmma::matrix_b, 16, 16, DC_BF16_FFN_SWIGLU128_BK, __nv_bfloat16, wmma::col_major>
                bu_frag[DC_BF16_FFN_SWIGLU128_COL_FRAGS];
#pragma unroll
            for (int fr = 0; fr < DC_BF16_FFN_SWIGLU128_ROW_FRAGS; ++fr) {
                const int row_frag = warp_row_group * DC_BF16_FFN_SWIGLU128_ROW_FRAGS + fr;
                wmma::load_matrix_sync(a_frag[fr],
                    As[smem_stage] + row_frag * 16 * DC_BF16_FFN_SWIGLU128_A_LD + kk,
                    DC_BF16_FFN_SWIGLU128_A_LD);
            }
#pragma unroll
            for (int fc = 0; fc < DC_BF16_FFN_SWIGLU128_COL_FRAGS; ++fc) {
                const int col_frag = warp_col_group * DC_BF16_FFN_SWIGLU128_COL_FRAGS + fc;
                wmma::load_matrix_sync(bg_frag[fc],
                    Bg[smem_stage] + col_frag * 16 * DC_BF16_FFN_SWIGLU128_B_LD + kk,
                    DC_BF16_FFN_SWIGLU128_B_LD);
                wmma::load_matrix_sync(bu_frag[fc],
                    Bu[smem_stage] + col_frag * 16 * DC_BF16_FFN_SWIGLU128_B_LD + kk,
                    DC_BF16_FFN_SWIGLU128_B_LD);
            }
#pragma unroll
            for (int fr = 0; fr < DC_BF16_FFN_SWIGLU128_ROW_FRAGS; ++fr) {
#pragma unroll
                for (int fc = 0; fc < DC_BF16_FFN_SWIGLU128_COL_FRAGS; ++fc) {
                    wmma::mma_sync(gate_frag[fr][fc], a_frag[fr], bg_frag[fc], gate_frag[fr][fc]);
                    wmma::mma_sync(up_frag[fr][fc], a_frag[fr], bu_frag[fc], up_frag[fr][fc]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int fr = 0; fr < DC_BF16_FFN_SWIGLU128_ROW_FRAGS; ++fr) {
#pragma unroll
        for (int fc = 0; fc < DC_BF16_FFN_SWIGLU128_COL_FRAGS; ++fc) {
            const int row_frag = warp_row_group * DC_BF16_FFN_SWIGLU128_ROW_FRAGS + fr;
            const int col_frag = warp_col_group * DC_BF16_FFN_SWIGLU128_COL_FRAGS + fc;
            const int tile_row = block_m + row_frag * 16;
            const int tile_col = block_n + col_frag * 16;
            float* c_tile = Cs + warp_id * DC_BF16_FFN_SWIGLU_C_TILE_FLOATS;
#pragma unroll
            for (int i = 0; i < gate_frag[fr][fc].num_elements; ++i) {
                const float g = gate_frag[fr][fc].x[i];
                gate_frag[fr][fc].x[i] = neugn_dc_fast_silu(g) * up_frag[fr][fc].x[i];
            }
            wmma::store_matrix_sync(c_tile, gate_frag[fr][fc], 16, wmma::mem_row_major);
            __syncwarp();
            if (p.vec_store) {
                for (int pair = lane; pair < 16 * 8; pair += 32) {
                    const int rr = pair >> 3;
                    const int cc = (pair & 7) << 1;
                    const float v0 = c_tile[rr * 16 + cc];
                    const float v1 = c_tile[rr * 16 + cc + 1];
                    const unsigned long long o = static_cast<unsigned long long>(tile_row + rr) * p.ffn_dim + tile_col + cc;
                    if (p.out) {
                        p.out[o] = v0;
                        p.out[o + 1] = v1;
                    }
                    neugn_dc_store_bf16_pair(out_lowp, o, v0, v1);
                }
            } else {
                for (int idx = lane; idx < 16 * 16; idx += 32) {
                    const int rr = idx / 16;
                    const int cc = idx - rr * 16;
                    const float v = c_tile[idx];
                    const unsigned long long o = static_cast<unsigned long long>(tile_row + rr) * p.ffn_dim + tile_col + cc;
                    if (p.out) p.out[o] = v;
                    out_lowp[o] = __float2bfloat16(v);
                }
            }
        }
    }
#else
    (void)p;
#endif
}

// Low-resource 128x64 BF16 Tensor Core SwiGLU.  It is intended for the main
// rows=36864, dim=512, ffn_dim=1536 path when NCU reports scheduler starvation
// from 210 regs/thread and 1 CTA/SM in the 128x128 kernel.
__global__ __launch_bounds__(DC_THREADS) void neugn_device_callable_ffn_swiglu_bf16_128x64_cp_async_kernel(
    NeuGNDeviceCallableFfnSwiGLULowpParams p)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    extern __shared__ __align__(16) unsigned char smem_raw[];
    __nv_bfloat16* smem = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    __nv_bfloat16* As0 = smem;
    __nv_bfloat16* As1 = As0 + DC_BF16_FFN_SWIGLU128x64_BM * DC_BF16_FFN_SWIGLU128x64_A_LD;
    __nv_bfloat16* Bg0 = As1 + DC_BF16_FFN_SWIGLU128x64_BM * DC_BF16_FFN_SWIGLU128x64_A_LD;
    __nv_bfloat16* Bg1 = Bg0 + DC_BF16_FFN_SWIGLU128x64_BN * DC_BF16_FFN_SWIGLU128x64_B_LD;
    __nv_bfloat16* Bu0 = Bg1 + DC_BF16_FFN_SWIGLU128x64_BN * DC_BF16_FFN_SWIGLU128x64_B_LD;
    __nv_bfloat16* Bu1 = Bu0 + DC_BF16_FFN_SWIGLU128x64_BN * DC_BF16_FFN_SWIGLU128x64_B_LD;
    float* Cs = reinterpret_cast<float*>(Bu1 + DC_BF16_FFN_SWIGLU128x64_BN * DC_BF16_FFN_SWIGLU128x64_B_LD);
    __nv_bfloat16* As[2] = {As0, As1};
    __nv_bfloat16* Bg[2] = {Bg0, Bg1};
    __nv_bfloat16* Bu[2] = {Bu0, Bu1};

    const __nv_bfloat16* __restrict__ x = reinterpret_cast<const __nv_bfloat16*>(p.x);
    const __nv_bfloat16* __restrict__ w13 = reinterpret_cast<const __nv_bfloat16*>(p.w13);
    __nv_bfloat16* __restrict__ out_lowp = reinterpret_cast<__nv_bfloat16*>(p.out_lowp);
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_row_group = warp_id >> 2;  // 0..1, each owns 4 row fragments
    const int warp_col_group = warp_id & 3;   // 0..3, each owns 1 column fragment
    const int block_m = static_cast<int>(blockIdx.y) * DC_BF16_FFN_SWIGLU128x64_BM;
    const int block_n = static_cast<int>(blockIdx.x) * DC_BF16_FFN_SWIGLU128x64_BN;

    // This fast path is launched only for full aligned tiles.  Keep a guard so
    // accidental use cannot read/write out of bounds.
    if (block_m + DC_BF16_FFN_SWIGLU128x64_BM > p.rows ||
        block_n + DC_BF16_FFN_SWIGLU128x64_BN > p.ffn_dim ||
        (p.dim % DC_BF16_FFN_SWIGLU128x64_K_STAGE) != 0) {
        return;
    }

    wmma::fragment<wmma::accumulator, 16, 16, DC_BF16_FFN_SWIGLU128x64_BK, float>
        gate_frag[DC_BF16_FFN_SWIGLU128x64_ROW_FRAGS][DC_BF16_FFN_SWIGLU128x64_COL_FRAGS];
    wmma::fragment<wmma::accumulator, 16, 16, DC_BF16_FFN_SWIGLU128x64_BK, float>
        up_frag[DC_BF16_FFN_SWIGLU128x64_ROW_FRAGS][DC_BF16_FFN_SWIGLU128x64_COL_FRAGS];
#pragma unroll
    for (int fr = 0; fr < DC_BF16_FFN_SWIGLU128x64_ROW_FRAGS; ++fr) {
#pragma unroll
        for (int fc = 0; fc < DC_BF16_FFN_SWIGLU128x64_COL_FRAGS; ++fc) {
            wmma::fill_fragment(gate_frag[fr][fc], 0.0f);
            wmma::fill_fragment(up_frag[fr][fc], 0.0f);
        }
    }

    neugn_dc_load_stage_cp_async_bf16_ffn_swiglu_generic<
        DC_BF16_FFN_SWIGLU128x64_BM, DC_BF16_FFN_SWIGLU128x64_BN,
        DC_BF16_FFN_SWIGLU128x64_K_STAGE, DC_BF16_FFN_SWIGLU128x64_A_LD,
        DC_BF16_FFN_SWIGLU128x64_B_LD>(
        x, w13, As[0], Bg[0], Bu[0], block_m, block_n, 0, p.dim, p.ffn_dim);
    neugn_dc_cp_async_commit();

    const int num_stages = p.dim / DC_BF16_FFN_SWIGLU128x64_K_STAGE;
    for (int stage_idx = 0; stage_idx < num_stages; ++stage_idx) {
        const int smem_stage = stage_idx & 1;
        const int next_stage = smem_stage ^ 1;
        const int next_tk = (stage_idx + 1) * DC_BF16_FFN_SWIGLU128x64_K_STAGE;
        neugn_dc_cp_async_wait_all();
        __syncthreads();
        if (stage_idx + 1 < num_stages) {
            neugn_dc_load_stage_cp_async_bf16_ffn_swiglu_generic<
                DC_BF16_FFN_SWIGLU128x64_BM, DC_BF16_FFN_SWIGLU128x64_BN,
                DC_BF16_FFN_SWIGLU128x64_K_STAGE, DC_BF16_FFN_SWIGLU128x64_A_LD,
                DC_BF16_FFN_SWIGLU128x64_B_LD>(
                x, w13, As[next_stage], Bg[next_stage], Bu[next_stage],
                block_m, block_n, next_tk, p.dim, p.ffn_dim);
            neugn_dc_cp_async_commit();
        }

#pragma unroll
        for (int kk = 0; kk < DC_BF16_FFN_SWIGLU128x64_K_STAGE; kk += DC_BF16_FFN_SWIGLU128x64_BK) {
            wmma::fragment<wmma::matrix_a, 16, 16, DC_BF16_FFN_SWIGLU128x64_BK, __nv_bfloat16, wmma::row_major>
                a_frag[DC_BF16_FFN_SWIGLU128x64_ROW_FRAGS];
            wmma::fragment<wmma::matrix_b, 16, 16, DC_BF16_FFN_SWIGLU128x64_BK, __nv_bfloat16, wmma::col_major>
                bg_frag[DC_BF16_FFN_SWIGLU128x64_COL_FRAGS];
            wmma::fragment<wmma::matrix_b, 16, 16, DC_BF16_FFN_SWIGLU128x64_BK, __nv_bfloat16, wmma::col_major>
                bu_frag[DC_BF16_FFN_SWIGLU128x64_COL_FRAGS];
#pragma unroll
            for (int fr = 0; fr < DC_BF16_FFN_SWIGLU128x64_ROW_FRAGS; ++fr) {
                const int row_frag = warp_row_group * DC_BF16_FFN_SWIGLU128x64_ROW_FRAGS + fr;
                wmma::load_matrix_sync(a_frag[fr],
                    As[smem_stage] + row_frag * 16 * DC_BF16_FFN_SWIGLU128x64_A_LD + kk,
                    DC_BF16_FFN_SWIGLU128x64_A_LD);
            }
#pragma unroll
            for (int fc = 0; fc < DC_BF16_FFN_SWIGLU128x64_COL_FRAGS; ++fc) {
                const int col_frag = warp_col_group * DC_BF16_FFN_SWIGLU128x64_COL_FRAGS + fc;
                wmma::load_matrix_sync(bg_frag[fc],
                    Bg[smem_stage] + col_frag * 16 * DC_BF16_FFN_SWIGLU128x64_B_LD + kk,
                    DC_BF16_FFN_SWIGLU128x64_B_LD);
                wmma::load_matrix_sync(bu_frag[fc],
                    Bu[smem_stage] + col_frag * 16 * DC_BF16_FFN_SWIGLU128x64_B_LD + kk,
                    DC_BF16_FFN_SWIGLU128x64_B_LD);
            }
#pragma unroll
            for (int fr = 0; fr < DC_BF16_FFN_SWIGLU128x64_ROW_FRAGS; ++fr) {
#pragma unroll
                for (int fc = 0; fc < DC_BF16_FFN_SWIGLU128x64_COL_FRAGS; ++fc) {
                    wmma::mma_sync(gate_frag[fr][fc], a_frag[fr], bg_frag[fc], gate_frag[fr][fc]);
                    wmma::mma_sync(up_frag[fr][fc], a_frag[fr], bu_frag[fc], up_frag[fr][fc]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int fr = 0; fr < DC_BF16_FFN_SWIGLU128x64_ROW_FRAGS; ++fr) {
#pragma unroll
        for (int fc = 0; fc < DC_BF16_FFN_SWIGLU128x64_COL_FRAGS; ++fc) {
            const int row_frag = warp_row_group * DC_BF16_FFN_SWIGLU128x64_ROW_FRAGS + fr;
            const int col_frag = warp_col_group * DC_BF16_FFN_SWIGLU128x64_COL_FRAGS + fc;
            const int tile_row = block_m + row_frag * 16;
            const int tile_col = block_n + col_frag * 16;
            float* c_tile = Cs + warp_id * DC_BF16_FFN_SWIGLU_C_TILE_FLOATS;
#pragma unroll
            for (int i = 0; i < gate_frag[fr][fc].num_elements; ++i) {
                const float g = gate_frag[fr][fc].x[i];
                gate_frag[fr][fc].x[i] = neugn_dc_fast_silu(g) * up_frag[fr][fc].x[i];
            }
            wmma::store_matrix_sync(c_tile, gate_frag[fr][fc], 16, wmma::mem_row_major);
            __syncwarp();
            if (p.vec_store) {
                for (int pair = lane; pair < 16 * 8; pair += 32) {
                    const int rr = pair >> 3;
                    const int cc = (pair & 7) << 1;
                    const float v0 = c_tile[rr * 16 + cc];
                    const float v1 = c_tile[rr * 16 + cc + 1];
                    const unsigned long long o = static_cast<unsigned long long>(tile_row + rr) * p.ffn_dim + tile_col + cc;
                    if (p.out) {
                        p.out[o] = v0;
                        p.out[o + 1] = v1;
                    }
                    neugn_dc_store_bf16_pair(out_lowp, o, v0, v1);
                }
            } else {
                for (int idx = lane; idx < 16 * 16; idx += 32) {
                    const int rr = idx / 16;
                    const int cc = idx - rr * 16;
                    const float v = c_tile[idx];
                    const unsigned long long o = static_cast<unsigned long long>(tile_row + rr) * p.ffn_dim + tile_col + cc;
                    if (p.out) p.out[o] = v;
                    out_lowp[o] = __float2bfloat16(v);
                }
            }
        }
    }
#else
    (void)p;
#endif
}

__global__ __launch_bounds__(DC_THREADS) void neugn_device_callable_ffn_swiglu_bf16_cp_async_kernel(
    NeuGNDeviceCallableFfnSwiGLULowpParams p)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    extern __shared__ __align__(16) unsigned char smem_raw[];
    __nv_bfloat16* smem = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    __nv_bfloat16* As0 = smem;
    __nv_bfloat16* As1 = As0 + DC_BF16_FFN_SWIGLU_BM * DC_BF16_FFN_SWIGLU_A_LD;
    __nv_bfloat16* Bg0 = As1 + DC_BF16_FFN_SWIGLU_BM * DC_BF16_FFN_SWIGLU_A_LD;
    __nv_bfloat16* Bg1 = Bg0 + DC_BF16_FFN_SWIGLU_BN * DC_BF16_FFN_SWIGLU_B_LD;
    __nv_bfloat16* Bu0 = Bg1 + DC_BF16_FFN_SWIGLU_BN * DC_BF16_FFN_SWIGLU_B_LD;
    __nv_bfloat16* Bu1 = Bu0 + DC_BF16_FFN_SWIGLU_BN * DC_BF16_FFN_SWIGLU_B_LD;
    float* Cs = reinterpret_cast<float*>(Bu1 + DC_BF16_FFN_SWIGLU_BN * DC_BF16_FFN_SWIGLU_B_LD);
    __nv_bfloat16* As[2] = {As0, As1};
    __nv_bfloat16* Bg[2] = {Bg0, Bg1};
    __nv_bfloat16* Bu[2] = {Bu0, Bu1};

    const __nv_bfloat16* __restrict__ x = reinterpret_cast<const __nv_bfloat16*>(p.x);
    const __nv_bfloat16* __restrict__ w13 = reinterpret_cast<const __nv_bfloat16*>(p.w13);
    __nv_bfloat16* __restrict__ out_lowp = reinterpret_cast<__nv_bfloat16*>(p.out_lowp);
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int block_m = static_cast<int>(blockIdx.y) * DC_BF16_FFN_SWIGLU_BM;
    const int block_n = static_cast<int>(blockIdx.x) * DC_BF16_FFN_SWIGLU_BN;

    // Safe fallback for boundary tiles; full 2048 chunks are fully cp.async.
    if (block_m + DC_BF16_FFN_SWIGLU_BM > p.rows || block_n + DC_BF16_FFN_SWIGLU_BN > p.ffn_dim ||
        (p.dim % DC_BF16_FFN_SWIGLU_K_STAGE) != 0) {
        __nv_bfloat16* Asg = reinterpret_cast<__nv_bfloat16*>(smem_raw);
        __nv_bfloat16* Bgg = Asg + DC_LOWP64x128_BM * DC_LOWP64x128_BK;
        __nv_bfloat16* Bug = Bgg + DC_LOWP64x128_BN * DC_LOWP64x128_BK;
        float* Csg = reinterpret_cast<float*>(Bug + DC_LOWP64x128_BN * DC_LOWP64x128_BK);
        wmma::fragment<wmma::accumulator, 16, 16, DC_LOWP64x128_BK, float> gate_frag[DC_LOWP64x128_FRAGS_PER_WARP];
        wmma::fragment<wmma::accumulator, 16, 16, DC_LOWP64x128_BK, float> up_frag[DC_LOWP64x128_FRAGS_PER_WARP];
#pragma unroll
        for (int f = 0; f < DC_LOWP64x128_FRAGS_PER_WARP; ++f) { wmma::fill_fragment(gate_frag[f], 0.0f); wmma::fill_fragment(up_frag[f], 0.0f); }
        for (int tk = 0; tk < p.dim; tk += DC_LOWP64x128_BK) {
            for (int idx = tid; idx < DC_LOWP64x128_BM * DC_LOWP64x128_BK; idx += blockDim.x) {
                const int r = idx / DC_LOWP64x128_BK, kk = idx - r * DC_LOWP64x128_BK;
                const int gr = block_m + r, gk = tk + kk;
                Asg[idx] = (gr < p.rows && gk < p.dim) ? x[static_cast<unsigned long long>(gr) * p.dim + gk] : __float2bfloat16(0.0f);
            }
            for (int idx = tid; idx < DC_LOWP64x128_BN * DC_LOWP64x128_BK; idx += blockDim.x) {
                const int c = idx / DC_LOWP64x128_BK, kk = idx - c * DC_LOWP64x128_BK;
                const int gc = block_n + c, gk = tk + kk;
                Bgg[c * DC_LOWP64x128_BK + kk] = (gc < p.ffn_dim && gk < p.dim) ? w13[static_cast<unsigned long long>(gc) * p.dim + gk] : __float2bfloat16(0.0f);
                Bug[c * DC_LOWP64x128_BK + kk] = (gc < p.ffn_dim && gk < p.dim) ? w13[static_cast<unsigned long long>(p.ffn_dim + gc) * p.dim + gk] : __float2bfloat16(0.0f);
            }
            __syncthreads();
#pragma unroll
            for (int f = 0; f < DC_LOWP64x128_FRAGS_PER_WARP; ++f) {
                const int tile_id = warp_id + f * DC_LOWP64x128_WARPS;
                const int tile_m = tile_id >> 3, tile_n = tile_id & 7;
                wmma::fragment<wmma::matrix_a, 16, 16, DC_LOWP64x128_BK, __nv_bfloat16, wmma::row_major> a_frag;
                wmma::fragment<wmma::matrix_b, 16, 16, DC_LOWP64x128_BK, __nv_bfloat16, wmma::col_major> bg_frag;
                wmma::fragment<wmma::matrix_b, 16, 16, DC_LOWP64x128_BK, __nv_bfloat16, wmma::col_major> bu_frag;
                wmma::load_matrix_sync(a_frag, Asg + tile_m * 16 * DC_LOWP64x128_BK, DC_LOWP64x128_BK);
                wmma::load_matrix_sync(bg_frag, Bgg + tile_n * 16 * DC_LOWP64x128_BK, DC_LOWP64x128_BK);
                wmma::load_matrix_sync(bu_frag, Bug + tile_n * 16 * DC_LOWP64x128_BK, DC_LOWP64x128_BK);
                wmma::mma_sync(gate_frag[f], a_frag, bg_frag, gate_frag[f]);
                wmma::mma_sync(up_frag[f], a_frag, bu_frag, up_frag[f]);
            }
            __syncthreads();
        }
#pragma unroll
        for (int f = 0; f < DC_LOWP64x128_FRAGS_PER_WARP; ++f) {
            const int tile_id = warp_id + f * DC_LOWP64x128_WARPS;
            const int tile_m = tile_id >> 3, tile_n = tile_id & 7;
            const int tile_row = block_m + tile_m * 16, tile_col = block_n + tile_n * 16;
            float* c_tile = Csg + warp_id * DC_BF16_FFN_SWIGLU_C_TILE_FLOATS;
#pragma unroll
            for (int i = 0; i < gate_frag[f].num_elements; ++i) { const float g = gate_frag[f].x[i]; gate_frag[f].x[i] = neugn_dc_fast_silu(g) * up_frag[f].x[i]; }
            wmma::store_matrix_sync(c_tile, gate_frag[f], 16, wmma::mem_row_major);
            __syncwarp();
            for (int idx = lane; idx < 16 * 16; idx += 32) {
                const int rr = idx / 16, cc = idx - rr * 16;
                const int gr = tile_row + rr, gc = tile_col + cc;
                if (gr < p.rows && gc < p.ffn_dim) {
                    const float v = c_tile[idx];
                    const unsigned long long o = static_cast<unsigned long long>(gr) * p.ffn_dim + gc;
                    if (p.out) p.out[o] = v;
                    out_lowp[o] = __float2bfloat16(v);
                }
            }
        }
        return;
    }

    wmma::fragment<wmma::accumulator, 16, 16, DC_BF16_FFN_SWIGLU_BK, float> gate_frag[DC_64x128_FRAGS_PER_WARP];
    wmma::fragment<wmma::accumulator, 16, 16, DC_BF16_FFN_SWIGLU_BK, float> up_frag[DC_64x128_FRAGS_PER_WARP];
#pragma unroll
    for (int f = 0; f < DC_64x128_FRAGS_PER_WARP; ++f) { wmma::fill_fragment(gate_frag[f], 0.0f); wmma::fill_fragment(up_frag[f], 0.0f); }
    neugn_dc_load_stage_cp_async_bf16_ffn_swiglu(x, w13, As[0], Bg[0], Bu[0], block_m, block_n, 0, p.dim, p.ffn_dim);
    neugn_dc_cp_async_commit();
    const int num_stages = p.dim / DC_BF16_FFN_SWIGLU_K_STAGE;
    for (int stage_idx = 0; stage_idx < num_stages; ++stage_idx) {
        const int smem_stage = stage_idx & 1, next_stage = smem_stage ^ 1, next_tk = (stage_idx + 1) * DC_BF16_FFN_SWIGLU_K_STAGE;
        neugn_dc_cp_async_wait_all(); __syncthreads();
        if (stage_idx + 1 < num_stages) { neugn_dc_load_stage_cp_async_bf16_ffn_swiglu(x, w13, As[next_stage], Bg[next_stage], Bu[next_stage], block_m, block_n, next_tk, p.dim, p.ffn_dim); neugn_dc_cp_async_commit(); }
#pragma unroll
        for (int kk = 0; kk < DC_BF16_FFN_SWIGLU_K_STAGE; kk += DC_BF16_FFN_SWIGLU_BK) {
#pragma unroll
            for (int f = 0; f < DC_64x128_FRAGS_PER_WARP; ++f) {
                const int tile_id = warp_id + f * DC_64x128_WARPS;
                const int tile_m = tile_id >> 3, tile_n = tile_id & 7;
                wmma::fragment<wmma::matrix_a, 16, 16, DC_BF16_FFN_SWIGLU_BK, __nv_bfloat16, wmma::row_major> a_frag;
                wmma::fragment<wmma::matrix_b, 16, 16, DC_BF16_FFN_SWIGLU_BK, __nv_bfloat16, wmma::col_major> bg_frag;
                wmma::fragment<wmma::matrix_b, 16, 16, DC_BF16_FFN_SWIGLU_BK, __nv_bfloat16, wmma::col_major> bu_frag;
                wmma::load_matrix_sync(a_frag, As[smem_stage] + tile_m * 16 * DC_BF16_FFN_SWIGLU_A_LD + kk, DC_BF16_FFN_SWIGLU_A_LD);
                wmma::load_matrix_sync(bg_frag, Bg[smem_stage] + tile_n * 16 * DC_BF16_FFN_SWIGLU_B_LD + kk, DC_BF16_FFN_SWIGLU_B_LD);
                wmma::load_matrix_sync(bu_frag, Bu[smem_stage] + tile_n * 16 * DC_BF16_FFN_SWIGLU_B_LD + kk, DC_BF16_FFN_SWIGLU_B_LD);
                wmma::mma_sync(gate_frag[f], a_frag, bg_frag, gate_frag[f]);
                wmma::mma_sync(up_frag[f], a_frag, bu_frag, up_frag[f]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int f = 0; f < DC_64x128_FRAGS_PER_WARP; ++f) {
        const int tile_id = warp_id + f * DC_64x128_WARPS;
        const int tile_m = tile_id >> 3, tile_n = tile_id & 7;
        const int tile_row = block_m + tile_m * 16, tile_col = block_n + tile_n * 16;
        float* c_tile = Cs + warp_id * DC_BF16_FFN_SWIGLU_C_TILE_FLOATS;
#pragma unroll
        for (int i = 0; i < gate_frag[f].num_elements; ++i) { const float g = gate_frag[f].x[i]; gate_frag[f].x[i] = neugn_dc_fast_silu(g) * up_frag[f].x[i]; }
        wmma::store_matrix_sync(c_tile, gate_frag[f], 16, wmma::mem_row_major);
        __syncwarp();
        if (p.vec_store) {
            for (int pair = lane; pair < 16 * 8; pair += 32) {
                const int rr = pair >> 3;
                const int cc = (pair & 7) << 1;
                const int gr = tile_row + rr;
                const int gc = tile_col + cc;
                const float v0 = c_tile[rr * 16 + cc];
                const float v1 = c_tile[rr * 16 + cc + 1];
                const unsigned long long o = static_cast<unsigned long long>(gr) * p.ffn_dim + gc;
                if (p.out) {
                    p.out[o] = v0;
                    p.out[o + 1] = v1;
                }
                neugn_dc_store_bf16_pair(out_lowp, o, v0, v1);
            }
        } else {
            for (int idx = lane; idx < 16 * 16; idx += 32) {
                const int rr = idx / 16, cc = idx - rr * 16;
                const int gr = tile_row + rr, gc = tile_col + cc;
                const float v = c_tile[idx];
                const unsigned long long o = static_cast<unsigned long long>(gr) * p.ffn_dim + gc;
                if (p.out) p.out[o] = v;
                out_lowp[o] = __float2bfloat16(v);
            }
        }
    }
#else
    (void)p;
#endif
}

bool launch_device_callable_ffn_swiglu_lowp_cuda(
    const void* x_lowp, const void* w13_lowp, float* out, void* out_lowp,
    int rows, int dim, int ffn_dim, int lowp_kind, cudaStream_t stream)
{
    if (!x_lowp || !w13_lowp || !out_lowp || rows <= 0 || dim <= 0 || ffn_dim <= 0 || lowp_kind != 2) return false;
    if ((dim % DC_BF16_FFN_SWIGLU_BK) != 0 || (ffn_dim % DC_BF16_FFN_SWIGLU_BN) != 0) return false;

    const bool use_lowres = NEUGN_DC_DEFAULT_SWIGLU_LOWRES &&
        dim == 512 &&
        (rows % DC_BF16_FFN_SWIGLU128x64_BM) == 0 &&
        (ffn_dim % DC_BF16_FFN_SWIGLU128x64_BN) == 0 &&
        (dim % DC_BF16_FFN_SWIGLU128x64_K_STAGE) == 0;
    // Do not select the previous 128x128 SwiGLU path by environment variable.
    // If the low-resource shape is not legal, fall back to the older general
    // 64x128 kernel for correctness on irregular row counts.
    const bool use_128x128 = false;

    const dim3 block(DC_THREADS);
    const dim3 grid = use_lowres
        ? dim3((ffn_dim + DC_BF16_FFN_SWIGLU128x64_BN - 1) / DC_BF16_FFN_SWIGLU128x64_BN,
               (rows + DC_BF16_FFN_SWIGLU128x64_BM - 1) / DC_BF16_FFN_SWIGLU128x64_BM, 1)
        : (use_128x128
            ? dim3((ffn_dim + DC_BF16_FFN_SWIGLU128_BN - 1) / DC_BF16_FFN_SWIGLU128_BN,
                   (rows + DC_BF16_FFN_SWIGLU128_BM - 1) / DC_BF16_FFN_SWIGLU128_BM, 1)
            : dim3((ffn_dim + DC_BF16_FFN_SWIGLU_BN - 1) / DC_BF16_FFN_SWIGLU_BN,
                   (rows + DC_BF16_FFN_SWIGLU_BM - 1) / DC_BF16_FFN_SWIGLU_BM, 1));
    const size_t smem = use_lowres ? DC_BF16_FFN_SWIGLU128x64_SMEM_BYTES
        : (use_128x128 ? DC_BF16_FFN_SWIGLU128_SMEM_BYTES : DC_BF16_FFN_SWIGLU_SMEM_BYTES);
    const bool vec_store = NEUGN_DC_DEFAULT_SWIGLU_VEC_STORE;
    static bool swiglu_epilogue_logged = false;
    if (!swiglu_epilogue_logged) {
        std::cout << "[NeuGN] SwiGLU Tensor Core path: "
                  << (use_lowres ? "128x64_lowres" : (use_128x128 ? "128x128" : "64x128"))
                  << ", vec_bf16_store=" << (vec_store ? 1 : 0)
                  << ", fast_silu=__expf_clamped" << std::endl;
        swiglu_epilogue_logged = true;
    }
    NeuGNDeviceCallableFfnSwiGLULowpParams p{};
    p.x = x_lowp;
    p.w13 = w13_lowp;
    p.out = out;
    p.out_lowp = out_lowp;
    p.rows = rows;
    p.dim = dim;
    p.ffn_dim = ffn_dim;
    p.vec_store = vec_store ? 1 : 0;

    auto launch_lowres_kernel = [&](const NeuGNDeviceCallableFfnSwiGLULowpParams& pp, dim3 gg) {
        static std::once_flag attr_once;
        std::call_once(attr_once, []() {
            cudaFuncSetAttribute(neugn_device_callable_ffn_swiglu_bf16_128x64_cp_async_kernel,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(DC_BF16_FFN_SWIGLU128x64_SMEM_BYTES));
        });
        neugn_device_callable_ffn_swiglu_bf16_128x64_cp_async_kernel<<<gg, block, DC_BF16_FFN_SWIGLU128x64_SMEM_BYTES, stream>>>(pp);
    };

    auto launch_general_kernel = [&](const NeuGNDeviceCallableFfnSwiGLULowpParams& pp, dim3 gg) {
        static std::once_flag attr_once;
        std::call_once(attr_once, []() {
            cudaFuncSetAttribute(neugn_device_callable_ffn_swiglu_bf16_cp_async_kernel,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(DC_BF16_FFN_SWIGLU_SMEM_BYTES));
        });
        neugn_device_callable_ffn_swiglu_bf16_cp_async_kernel<<<gg, block, DC_BF16_FFN_SWIGLU_SMEM_BYTES, stream>>>(pp);
    };

    auto launch_body = [&]() {
        if (use_lowres) {
            launch_lowres_kernel(p, grid);
        } else if (use_128x128) {
            static std::once_flag attr_once;
            std::call_once(attr_once, []() {
                cudaFuncSetAttribute(neugn_device_callable_ffn_swiglu_bf16_128x128_cp_async_kernel,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     static_cast<int>(DC_BF16_FFN_SWIGLU128_SMEM_BYTES));
            });
            neugn_device_callable_ffn_swiglu_bf16_128x128_cp_async_kernel<<<grid, block, smem, stream>>>(p);
        } else {
            launch_general_kernel(p, grid);
        }
    };

    const NeuGNLinearKernelKind prof_kind = use_lowres
        ? NeuGNLinearKernelKind::WmmaBf16_128x64_CpAsync_SwiGLU
        : (use_128x128
            ? NeuGNLinearKernelKind::WmmaBf16_128x128_CpAsync_SwiGLU
            : NeuGNLinearKernelKind::WmmaBf16_64x128_CpAsync_SwiGLU);
    const bool linear_prof = neugn_dc_linear_profile_enabled(), op_prof = neugn_dc_op_profile_enabled();
    if (linear_prof || op_prof) {
        cudaEvent_t start{}, stop{};
        if (cudaEventCreate(&start) == cudaSuccess && cudaEventCreate(&stop) == cudaSuccess) {
            cudaEventRecord(start, stream); launch_body(); cudaEventRecord(stop, stream); cudaEventSynchronize(stop);
            float ms=0.0f; cudaEventElapsedTime(&ms, start, stop); cudaEventDestroy(start); cudaEventDestroy(stop);
            if (linear_prof) neugn_dc_record_linear_profile(prof_kind, rows, dim, 2 * ffn_dim, NeuGNLinearAct::None, false, ms);
            if (op_prof) neugn_dc_record_op_profile(NeuGNDCOpKind::FfnSwiGLU, rows, dim, ffn_dim, 0, 2.0 * static_cast<double>(rows) * dim * 2 * ffn_dim, ms);
            return true;
        }
        if (start) cudaEventDestroy(start); if (stop) cudaEventDestroy(stop);
    }
    launch_body(); return true;
}

void launch_device_callable_add_inplace_cuda(float* a, const float* b, int n, cudaStream_t stream) {
    if (n <= 0) return;
    const uintptr_t align_mask = reinterpret_cast<uintptr_t>(a) |
                                 reinterpret_cast<uintptr_t>(b);
    int launch_elems = n;
    if (((n & 3) == 0) && ((align_mask & 0xfu) == 0u)) {
        launch_elems = n >> 2;
    } else if (((n & 1) == 0) && ((align_mask & 0x7u) == 0u)) {
        launch_elems = n >> 1;
    }
    neugn_dc_profile_op_launch(
        NeuGNDCOpKind::AddInplace, n, launch_elems, 0, 0,
        static_cast<double>(n),
        stream, [&]() {
            neugn_device_callable_add_inplace_wrapper_kernel<<<(launch_elems + DC_THREADS - 1) / DC_THREADS, DC_THREADS, 0, stream>>>(a, b, n);
        });
}

void launch_device_callable_copy_row_cuda(const float* in, float* out, int row_idx, int cols, cudaStream_t stream) {
    if (cols <= 0) return;
    const float* in_row = in + static_cast<unsigned long long>(row_idx) * cols;
    const uintptr_t align_mask = reinterpret_cast<uintptr_t>(in_row) |
                                 reinterpret_cast<uintptr_t>(out);
    int launch_elems = cols;
    if (((cols & 3) == 0) && ((align_mask & 0xfu) == 0u)) {
        launch_elems = cols >> 2;
    } else if (((cols & 1) == 0) && ((align_mask & 0x7u) == 0u)) {
        launch_elems = cols >> 1;
    }
    neugn_dc_profile_op_launch(
        NeuGNDCOpKind::CopyRow, cols, row_idx, launch_elems, 0,
        static_cast<double>(cols),
        stream, [&]() {
            neugn_device_callable_copy_row_wrapper_kernel<<<(launch_elems + DC_THREADS - 1) / DC_THREADS, DC_THREADS, 0, stream>>>(in, out, row_idx, cols);
        });
}

void launch_device_callable_pack_candidate_output_weight_rows_cuda(
    const float* w_out, const float* b_out, const uint32_t* candidate_ids,
    unsigned long long candidate_begin, int candidate_count, int vocab, int hidden_dim,
    float* packed_w, float* packed_b, cudaStream_t stream)
{
    if (candidate_count <= 0 || hidden_dim <= 0) return;
    const uintptr_t align_mask = reinterpret_cast<uintptr_t>(w_out) |
                                 reinterpret_cast<uintptr_t>(packed_w);
    const bool vec4_ok = ((hidden_dim & 3) == 0) && ((align_mask & 0xfu) == 0u);
    const int warps_per_block = DC_THREADS >> 5;
    unsigned long long launch_work = 0;
    if (candidate_count >= warps_per_block) {
        // Warp-per-candidate path: one CTA carries eight candidate rows.
        launch_work = static_cast<unsigned long long>(candidate_count + warps_per_block - 1) /
                      static_cast<unsigned long long>(warps_per_block);
    } else {
        // Small-candidate fallback keeps all threads busy on the weight elements.
        const unsigned long long weight_work = static_cast<unsigned long long>(candidate_count) *
            static_cast<unsigned long long>(vec4_ok ? (hidden_dim >> 2) : hidden_dim);
        const unsigned long long logical = weight_work + static_cast<unsigned long long>(candidate_count);
        launch_work = (logical + DC_THREADS - 1) / DC_THREADS;
    }
    const int grid = static_cast<int>(std::min<unsigned long long>(std::max<unsigned long long>(1ull, launch_work), 65535ull));
    neugn_dc_profile_op_launch(
        NeuGNDCOpKind::PackCandidateWeights, candidate_count, hidden_dim, vocab, grid,
        static_cast<double>(candidate_count) * hidden_dim,
        stream, [&]() {
            neugn_device_callable_pack_candidate_output_weight_rows_wrapper_kernel<<<grid, DC_THREADS, 0, stream>>>(
                w_out, b_out, candidate_ids, candidate_begin, candidate_count, vocab, hidden_dim, packed_w, packed_b);
        });
}

void launch_device_callable_scatter_candidate_output_scores_from_dense_cuda(
    const float* dense_scores, const unsigned long long* candidate_offsets,
    unsigned long long row_offset, int rows, unsigned long long candidate_begin,
    int candidate_count, float* candidate_scores, cudaStream_t stream)
{
    if (rows <= 0 || candidate_count <= 0) return;
    neugn_dc_profile_op_launch(
        NeuGNDCOpKind::ScatterCandidateScores, rows, candidate_count, 0, 0,
        static_cast<double>(candidate_count),
        stream, [&]() {
            neugn_device_callable_scatter_candidate_output_scores_from_dense_wrapper_kernel<<<rows, DC_THREADS, 0, stream>>>(
                dense_scores, candidate_offsets, row_offset, rows, candidate_begin, candidate_count, candidate_scores);
        });
}

void launch_device_callable_candidate_output_direct_scores_cuda(
    const float* h, const float* w_out, const float* b_out,
    const unsigned long long* candidate_offsets, const uint32_t* candidate_ids,
    unsigned long long row_offset, int rows, int vocab, int hidden_dim,
    float* candidate_scores, cudaStream_t stream)
{
    if (rows <= 0 || hidden_dim <= 0) return;
    int candidate_blocks_per_row = 1;
    if (rows == 1) {
        candidate_blocks_per_row = 8;
    } else if (rows <= 4) {
        candidate_blocks_per_row = 4;
    } else if (rows <= 16) {
        candidate_blocks_per_row = 2;
    }
    neugn_dc_profile_op_launch(
        NeuGNDCOpKind::CandidateDirectScores, rows, hidden_dim, candidate_blocks_per_row, vocab,
        static_cast<double>(rows) * hidden_dim,
        stream, [&]() {
            neugn_device_callable_candidate_output_direct_scores_wrapper_kernel<<<rows * candidate_blocks_per_row, DC_THREADS, 0, stream>>>(
                h, w_out, b_out, candidate_offsets, candidate_ids, row_offset, rows, vocab,
                hidden_dim, candidate_blocks_per_row, candidate_scores);
        });
}
