#pragma once

#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <mma.h>
#include <cstddef>
#include "neugn/kernels.cuh"

// Optimized device-callable NeuGN Tensor Core linear path.
//
// Contract:
//   Y = X * W^T + b
//   X: [m, k] row-major
//   W: [n, k] row-major
//   Y: [m, n] row-major
//
// The exported __device__ helpers are real tile microkernels.  A normal host
// launcher still exists so --device-callable can run today, but the same helpers
// can be invoked by a future fused join+NeuGN wrapper kernel after that kernel
// maps its CTA to an output tile and passes a shared-memory slice.

struct NeuGNDeviceCallableLinearParams {
    const float* x;        // [m, k], row-major
    const float* w;        // [n, k], row-major; used as W^T logically
    const float* b;        // [n] or nullptr
    float* y;              // [m, n], row-major
    int m;
    int k;
    int n;
    NeuGNLinearAct act;

    // Optional explicit output tile origin.  Set to -1/-1 to derive the tile
    // origin from blockIdx in the standalone wrapper kernel.  A future fused
    // kernel can set these fields and call the tile function directly.
    int tile_m;
    int tile_n;

    NeuGNLinearKernelKind kind;
};

__device__ __forceinline__ float neugn_dc_gelu(float v) {
    return 0.5f * v * (1.0f + erff(v * 0.70710678118f));
}

__device__ __forceinline__ float neugn_dc_apply_act(float v, NeuGNLinearAct act) {
    if (act == NeuGNLinearAct::Relu) return fmaxf(v, 0.0f);
    if (act == NeuGNLinearAct::Gelu) return neugn_dc_gelu(v);
    return v;
}

// Legacy compatibility tile from the first baseline.  Kept as a callable
// fallback; the optimized launcher normally selects one of the tiles below.
__device__ void neugn_device_callable_linear_tile_64x64_smem(
    const NeuGNDeviceCallableLinearParams& p,
    void* smem_base);

// Host-like stable epilogue path.  One CTA computes a 32x64 output tile with
// eight 16x16 TF32 WMMA tiles.  This is the preferred device-callable path for
// bias+activation shapes where a larger CTA has expensive scalar epilogue work.
__device__ void neugn_device_callable_linear_tile_32x64_smem(
    const NeuGNDeviceCallableLinearParams& p,
    void* smem_base);

// Host-like large batched GEMM path.  One CTA computes a 64x128 output tile;
// each of the 8 warps owns four 16x16 TF32 accumulators.
__device__ void neugn_device_callable_linear_tile_64x128_smem(
    const NeuGNDeviceCallableLinearParams& p,
    void* smem_base);

// Large-M, small-K projection path. One CTA computes a 32x128 tile and
// remains callable from another kernel. This covers the host selector's
// WmmaTf32_32x128 shape class instead of falling through to a generic tile.
__device__ void neugn_device_callable_linear_tile_32x128_smem(
    const NeuGNDeviceCallableLinearParams& p,
    void* smem_base);

// Fast no-epilogue aligned path.  Same output tile as the host 64x128 cp.async
// kernel: K is staged in chunks of 32 with a two-stage shared-memory pipeline.
// Preconditions are checked by the host launcher/selector:
//   b == nullptr, act == None, m % 64 == 0, n % 128 == 0, k % 32 == 0.
__device__ void neugn_device_callable_linear_tile_64x128_cp_async_smem(
    const NeuGNDeviceCallableLinearParams& p,
    void* smem_base);

// Device-callable versions of the host-side dominant cp.async Tensor Core
// kernels. They have the same tile shapes as the host kernels and are callable
// from a wrapper/fused kernel as long as the caller maps one CTA to one output
// tile and passes enough shared memory.
__device__ void neugn_device_callable_linear_tile_64x256_cp_async_smem(
    const NeuGNDeviceCallableLinearParams& p,
    void* smem_base);

__device__ void neugn_device_callable_linear_tile_128x128_cp_async_smem(
    const NeuGNDeviceCallableLinearParams& p,
    void* smem_base);


// Wrapper-compatible entry.  Dispatches according to p.kind and uses the whole
// kernel dynamic shared-memory region.
__device__ void neugn_device_callable_linear_tile(
    const NeuGNDeviceCallableLinearParams& p);

// Backward-compatible name used by the previous patch.
__device__ void neugn_device_callable_linear_tile_64x64(
    const NeuGNDeviceCallableLinearParams& p);


// Device-callable batched packed-QKV attention baseline.
// Contract matches launch_batched_fused_attention_packed_qkv_kernel(): packed_qkv
// stores [Q | K | V] per token with strides supplied below.  The Tensor Core
// path maps one CTA to one 16-row query tile for one (batch, q_head), identical
// to the host attention fast path.  A future fused kernel may set explicit_b,
// explicit_h, and explicit_q_tile_start and call the __device__ tile directly.
struct NeuGNDeviceCallableAttentionParams {
    const float* q;
    const float* k;
    const float* v;
    float* ctx;
    void* ctx_lowp;
    int ctx_lowp_kind;
    int batch;
    int seq;
    int q_heads;
    int kv_heads;
    int head_dim;
    const int* valid_rows;
    int q_batch_stride;
    int q_row_stride;
    int q_head_stride;
    int k_batch_stride;
    int k_row_stride;
    int k_head_stride;
    int v_batch_stride;
    int v_row_stride;
    int v_head_stride;
    int ctx_batch_stride;
    int ctx_row_stride;
    int ctx_head_stride;

    // Optional explicit CTA mapping.  Set to -1 for standalone wrapper mapping:
    //   blockIdx.x -> query tile, blockIdx.y -> q head, blockIdx.z -> batch.
    int explicit_q_tile_start;
    int explicit_h;
    int explicit_b;

    // Optional standalone wrapper query tile size override. 0 preserves the
    // historical mapping; 16 enables the low-resource attention32 path where
    // every CTA handles one 16-row query tile.
    int q_tile_m;

    // Host-selected memory-traffic controls. These are exact for valid tokens:
    // invalid/padded rows are already excluded by valid_rows masks and are never
    // consumed by candidate scoring. skip_ctx_fp32 is only enabled when the next
    // projection reads ctx_lowp.
    int skip_ctx_fp32;
    int skip_invalid_q_tiles;
};

__device__ void neugn_device_callable_attention_tile_tf32_smem(
    const NeuGNDeviceCallableAttentionParams& p,
    void* smem_base);

// Scalar warp fallback as a device-callable routine.  In wrapper mode, every
// warp processes one (batch, head, token) query with grid-stride looping.
__device__ void neugn_device_callable_attention_scalar_warps_smem(
    const NeuGNDeviceCallableAttentionParams& p,
    void* smem_base);

size_t neugn_device_callable_attention_smem_bytes(int head_dim);
size_t neugn_device_callable_attention_scalar_smem_bytes(int seq);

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
    int max_valid_rows);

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
    int max_valid_rows);




// Storage-lowp path.  Unlike the discarded online-conversion experiment, these
// launchers expect already-converted BF16 activation/weight buffers in
// global memory. Accumulation and public outputs remain FP32.
// lowp_kind: 1 = BF16 only; pass 2.
void launch_neugn_convert_float_to_lowp_cuda(
    const float* in,
    void* out_lowp,
    int n,
    int lowp_kind,
    cudaStream_t stream = 0);


struct NeuGNDeviceCallableLinearLowpParams {
    const void* x;
    const void* w;
    const float* b;
    float* y;
    int m;
    int k;
    int n;
    NeuGNLinearAct act;
};

// Exposed BF16 lowp Tensor Core tile used by block-level fused kernels.
// One CTA computes one 64x128 guarded output tile using the same WMMA device
// routine as the standalone --device-callable lowp linear launcher.
__device__ void neugn_device_callable_linear_lowp_bf16_guarded_tile(
    const NeuGNDeviceCallableLinearLowpParams& p,
    void* smem_base,
    unsigned int linear_block_id);

int neugn_device_callable_linear_lowp_fused_threads();
size_t neugn_device_callable_linear_lowp_bf16_guarded_smem_bytes();
unsigned int neugn_device_callable_linear_lowp_bf16_guarded_blocks(int m, int n);

// Warp-group BF16 lowp Tensor Core tile used by warp-level intra-block fusion.
// It is additive and does not change the original block-scope tile above.
// The first 128-thread cooperative-groups tile computes one guarded 64x128
// output tile while the second 128-thread tile can execute post-join DFS.
__device__ void neugn_device_callable_linear_lowp_bf16_guarded_tile_warpgroup4(
    const NeuGNDeviceCallableLinearLowpParams& p,
    void* smem_base,
    unsigned int linear_block_id,
    cooperative_groups::thread_block_tile<128> linear_group);

// Panelized 3:1 warp-level tile for the 256-thread fused kernel.
// It computes one 96x128 logical tile using six Linear warps and two DFS
// fill-gap warps.  Internally each Linear warp evaluates two 64-column panels
// while preserving the low-register 64-column accumulator shape.
__device__ void neugn_device_callable_linear_lowp_bf16_guarded_tile_warpgroup4_panel64x128(
    const NeuGNDeviceCallableLinearLowpParams& p,
    void* smem_base,
    unsigned int linear_block_id);

int neugn_device_callable_linear_lowp_warpgroup_panel_threads();
size_t neugn_device_callable_linear_lowp_bf16_warpgroup_panel_smem_bytes();
unsigned int neugn_device_callable_linear_lowp_bf16_warpgroup_panel_blocks(int m, int n);

int neugn_device_callable_linear_lowp_warpgroup_threads();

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
    cudaStream_t stream = 0);

// Device-callable decoder epilogue / elementwise / initialization helpers.
// These wrappers intentionally mirror the host-launched kernels in kernels.cu:
// one host launcher still exists for today's --device-callable execution, while
// the underlying __device__ functions can be invoked directly by a future fused
// join+NeuGN kernel.
struct NeuGNDeviceCallableDecoderInitParams {
    const float* graph;
    const int64_t* tokens;
    int token_stride;
    const int64_t* subnode;
    int subnode_stride;
    const float* tok_table;
    const float* node_table;
    const float* type;
    const float* pos;
    float* decoder_h;
    int batch;
    int token_len;
    int seq;
    int dim;
    int shared_graph; // 1: graph is [dim], 0: graph is [batch, dim]
};

__device__ void neugn_device_callable_decoder_init_smem(
    const NeuGNDeviceCallableDecoderInitParams& p,
    void* smem_base);

__device__ void neugn_device_callable_rmsnorm_smem(
    const float* x,
    const float* w,
    float* y,
    int rows,
    int dim,
    float eps,
    void* smem_base);

__device__ void neugn_device_callable_add_rmsnorm_smem(
    float* x,
    const float* addend,
    const float* w,
    float* y,
    int rows,
    int dim,
    float eps,
    void* smem_base);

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
    void* smem_base);

__device__ void neugn_device_callable_packed_swiglu_smem(
    const float* packed,
    float* out,
    int rows,
    int ffn_dim,
    int vectorized,
    void* smem_base);

struct NeuGNDeviceCallableFfnSwiGLUParams {
    const float* x;       // [rows, dim], row-major
    const float* w13;     // [2 * ffn_dim, dim], row-major, [gate | up]
    float* out;           // [rows, ffn_dim], row-major
    int rows;
    int dim;
    int ffn_dim;
    int tile_m;           // -1 means derive from blockIdx.y
    int tile_n;           // -1 means derive from blockIdx.x, over ffn_dim
};

__device__ void neugn_device_callable_ffn_swiglu_tile_64x128_cp_async_smem(
    const NeuGNDeviceCallableFfnSwiGLUParams& p,
    void* smem_base);

__device__ void neugn_device_callable_add_inplace_smem(
    float* a,
    const float* b,
    int n,
    void* smem_base);

__device__ void neugn_device_callable_copy_row_smem(
    const float* in,
    float* out,
    int row_idx,
    int cols,
    void* smem_base);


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
    void* smem_base);

__device__ void neugn_device_callable_scatter_candidate_output_scores_from_dense_smem(
    const float* dense_scores,
    const unsigned long long* candidate_offsets,
    unsigned long long row_offset,
    int rows,
    unsigned long long candidate_begin,
    int candidate_count,
    float* candidate_scores,
    void* smem_base);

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
    float* candidate_scores,
    void* smem_base);


void launch_device_callable_decoder_init_cuda(
    const float* graph,
    const int64_t* tokens,
    const int64_t* subnode,
    const float* tok_table,
    const float* node_table,
    const float* type,
    const float* pos,
    float* decoder_h,
    int token_len,
    int dim,
    cudaStream_t stream);

void launch_device_callable_batched_decoder_init_shared_graph_cuda(
    const float* graph,
    const int64_t* tokens,
    int token_stride,
    const int64_t* subnode,
    int subnode_stride,
    const float* tok_table,
    const float* node_table,
    const float* type,
    const float* pos,
    float* decoder_h,
    int batch,
    int token_len,
    int seq,
    int dim,
    cudaStream_t stream);

void launch_device_callable_rmsnorm_cuda(
    const float* x,
    const float* w,
    float* y,
    int rows,
    int dim,
    float eps,
    cudaStream_t stream);

void launch_device_callable_add_rmsnorm_cuda(
    float* x,
    const float* addend,
    const float* w,
    float* y,
    int rows,
    int dim,
    float eps,
    cudaStream_t stream);

void launch_device_callable_add_rmsnorm_copy_row_cuda(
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
    cudaStream_t stream);


void launch_device_callable_rmsnorm_lowp_cuda(
    const float* x,
    const float* w,
    float* y,
    void* y_lowp,
    int rows,
    int dim,
    float eps,
    int lowp_kind,
    cudaStream_t stream = 0);

void launch_device_callable_add_rmsnorm_lowp_cuda(
    float* x,
    const float* addend,
    const float* w,
    float* y,
    void* y_lowp,
    int rows,
    int dim,
    float eps,
    int lowp_kind,
    cudaStream_t stream = 0);

void launch_device_callable_add_rmsnorm_copy_row_lowp_cuda(
    float* x,
    const float* addend,
    const float* w,
    float* y,
    void* y_lowp,
    float* graph_out,
    void* graph_lowp,
    int batch,
    int seq,
    int copy_row_idx,
    int rows,
    int dim,
    float eps,
    int lowp_kind,
    cudaStream_t stream = 0);

bool launch_device_callable_ffn_swiglu_lowp_cuda(
    const void* x_lowp,
    const void* w13_lowp,
    float* out,
    void* out_lowp,
    int rows,
    int dim,
    int ffn_dim,
    int lowp_kind,
    cudaStream_t stream = 0);

void launch_device_callable_packed_swiglu_cuda(
    const float* packed,
    float* out,
    int rows,
    int ffn_dim,
    cudaStream_t stream);

void launch_device_callable_add_inplace_cuda(
    float* a,
    const float* b,
    int n,
    cudaStream_t stream);

void launch_device_callable_copy_row_cuda(
    const float* in,
    float* out,
    int row_idx,
    int cols,
    cudaStream_t stream);


void launch_device_callable_pack_candidate_output_weight_rows_cuda(
    const float* w_out,
    const float* b_out,
    const uint32_t* candidate_ids,
    unsigned long long candidate_begin,
    int candidate_count,
    int vocab,
    int hidden_dim,
    float* packed_w,
    float* packed_b,
    cudaStream_t stream);

void launch_device_callable_scatter_candidate_output_scores_from_dense_cuda(
    const float* dense_scores,
    const unsigned long long* candidate_offsets,
    unsigned long long row_offset,
    int rows,
    unsigned long long candidate_begin,
    int candidate_count,
    float* candidate_scores,
    cudaStream_t stream);

void launch_device_callable_candidate_output_direct_scores_cuda(
    const float* h,
    const float* w_out,
    const float* b_out,
    const unsigned long long* candidate_offsets,
    const uint32_t* candidate_ids,
    unsigned long long row_offset,
    int rows,
    int vocab,
    int hidden_dim,
    float* candidate_scores,
    cudaStream_t stream);


size_t neugn_device_callable_linear_smem_bytes();
size_t neugn_device_callable_linear_smem_bytes(NeuGNLinearKernelKind kind);

NeuGNLinearKernelKind neugn_select_device_callable_linear_kernel(
    int m,
    int k,
    int n,
    NeuGNLinearAct act,
    bool has_bias);

void launch_device_callable_linear_cuda(
    const float* x,
    const float* w,
    const float* b,
    float* y,
    int m,
    int k,
    int n,
    NeuGNLinearAct act,
    cudaStream_t stream);
