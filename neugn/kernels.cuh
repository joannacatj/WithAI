#pragma once

#include <cstdint>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#define NEUGN_MAX_LAYERS 64

struct NeuGNConfig {
    int num_nodes;
    int token_len;
    int dim;
    int enc_in_dim;
    int encoder_layers;
    int n_layers;
    int n_heads;
    int kv_heads;
    int kv_dim;
    int head_dim;
    int ffn_dim;
    int out_hidden_dim;
    int vocab;
    float norm_eps;
};

struct NeuGNWeights {
    float* val_emb;
    float* enc_w[NEUGN_MAX_LAYERS];
    float* enc_b[NEUGN_MAX_LAYERS];
    float* tok;
    float* node;
    float* type;
    float* pos;
    float* norm_w;
    float* attn_norm_w[NEUGN_MAX_LAYERS];
    float* ffn_norm_w[NEUGN_MAX_LAYERS];
    float* wq[NEUGN_MAX_LAYERS];
    float* wk[NEUGN_MAX_LAYERS];
    float* wv[NEUGN_MAX_LAYERS];
    float* wo[NEUGN_MAX_LAYERS];
    float* w1[NEUGN_MAX_LAYERS];
    float* w2[NEUGN_MAX_LAYERS];
    float* w3[NEUGN_MAX_LAYERS];
    // Packed decoder weights used by the device-callable Tensor Core wrapper.
    // These are aliases of NeuGNCudaModel::d_wqkv_ / d_w13_ and do not change
    // the exported model format. wqkv[l] has shape [qkv_dim, dim];
    // w13[l] has shape [2 * ffn_dim, dim].
    float* wqkv[NEUGN_MAX_LAYERS];
    float* w13[NEUGN_MAX_LAYERS];
    float* ow0;
    float* ob0;
    float* ow2;
    float* ob2;
};

struct NeuGNBuffers {
    int* deg;
    float* h;
    float* tmp;
    float* graph;
    float* masked_h;
    float* q;
    float* k;
    float* v;
    float* ctx;
    float* ffn1;
    float* ffn3;
    float* ffn_hidden;
    float* logits;
};

struct NeuGNDeviceContext {
    NeuGNConfig cfg;
    NeuGNWeights w;
    NeuGNBuffers b;
};

__device__ void forward_one_device_kernel(
    const NeuGNDeviceContext* ctx,
    const int64_t* d_src,
    const int64_t* d_dst,
    int edge_count_with_self_loops,
    const int64_t* d_feat_id,
    const int64_t* d_tokens,
    const int64_t* d_subnode,
    int valid_rows,
    float* d_logits_out
);

void launch_zero_float(float* x, int n, cudaStream_t stream = 0);
void launch_zero_int(int* x, int n, cudaStream_t stream = 0);
void launch_embedding_lookup_kernel(const int64_t* ids, const float* table, float* out, int n_ids, int dim, cudaStream_t stream = 0);
void launch_add_kernel(const float* a, const float* b, float* out, int n, cudaStream_t stream = 0);
void launch_add_inplace_kernel(float* a, const float* b, int n, cudaStream_t stream = 0);
void launch_add_row_vector_inplace(float* x, const float* vec, int rows, int cols, cudaStream_t stream = 0);
void launch_copy_kernel(const float* in, float* out, int n, cudaStream_t stream = 0);
void launch_copy_row_kernel(const float* in, float* out, int row_idx, int cols, cudaStream_t stream = 0);
void launch_repeat_row_kernel(const float* row, float* out, int batch, int dim, cudaStream_t stream = 0);

enum class NeuGNLinearAct : int {
    None = 0,
    Relu = 1,
    Gelu = 2,
};

enum class NeuGNLinearKernelKind : int {
    Auto = 0,
    WmmaTf32 = 1,          // legacy 32x64 CTA WMMA kernel; good for medium-M shapes.
    GemvRows = 2,          // warp-per-output GEMV-style kernel for tiny M.
    Simt = 3,
    WmmaTf32_64x128 = 4,   // larger CTA WMMA kernel for batched NeuGN GEMMs.
    WmmaTf32_32x128 = 5,   // wider-N CTA WMMA kernel for large-M, K-small projection GEMMs.
    WmmaTf32_64x128_Tuned = 6, // tuned default for large batched decoder GEMMs; same device Tensor Core implementation, selected more aggressively.
    WmmaTf32_64x128_BiasSplit = 7, // large-N bias-only projection: Tensor Core GEMM direct-store + separate CUDA bias epilogue.
    WmmaTf32_64x128_CpAsync = 8, // v31 fast path: cp.async double-buffered 64x128 Tensor Core kernel for aligned no-epilogue decoder GEMMs.
    WmmaTf32_64x128_CpAsync_BiasSplit = 9, // v34 large-N bias-only projection: cp.async full-column GEMM + tail SIMT + separate bias epilogue.
    WmmaTf32_64x256_CpAsync = 10, // v35 wide-N decoder GEMM: cp.async double-buffered 64x256 Tensor Core tile.
    WmmaTf32_128x128_CpAsync = 11, // v37 narrow-N decoder GEMM: cp.async double-buffered 128x128 Tensor Core tile for N=512 down/O projections.
    CublasTf32 = 12, // profiling-only key for the default cuBLAS/cuBLASGemmEx TF32 path.
    WmmaTf32_64x128_CpAsync_SwiGLU = 14, // fused FFN w13 GEMM + SwiGLU epilogue; profiling key only.
    WmmaBf16_64x128 = 15, // native storage-BF16 guarded Tensor Core linear tile, BF16 input/weight -> FP32 output.
    WmmaBf16_64x128_CpAsync = 16, // native storage-BF16 cp.async 64x128 Tensor Core tile.
    WmmaBf16_64x256_CpAsync = 17, // native storage-BF16 cp.async 64x256 Tensor Core tile for QKV/wide-N.
    WmmaBf16_128x128_CpAsync = 18, // native storage-BF16 cp.async 128x128 Tensor Core tile for N=512 projections.
    WmmaBf16_64x128_CpAsync_SwiGLU = 19, // native storage-BF16 fused FFN w13 + SwiGLU cp.async tile.
    WmmaBf16_128x128_CpAsync_SwiGLU = 20, // experimental larger-M native BF16 fused FFN w13 + SwiGLU cp.async tile.
    WmmaBf16_128x64_CpAsync_SwiGLU = 21, // low-resource BF16 fused FFN w13 + SwiGLU tile; trades more CTAs for lower register/shared pressure.
};

// 使用 cublasGemmEx + CUBLAS_COMPUTE_32F_FAST_TF32，显式触发 Ampere+ Tensor Core；旧架构自动 fallback 到 SGEMM。
void launch_linear_cublas(cublasHandle_t handle, const float* x, const float* w, const float* b, float* y, int m, int k, int n, cudaStream_t stream = 0);
void launch_linear_bias_relu_cublas(cublasHandle_t handle, const float* x, const float* w, const float* b, float* y, int m, int k, int n, cudaStream_t stream = 0);
void launch_linear_bias_gelu_cublas(cublasHandle_t handle, const float* x, const float* w, const float* b, float* y, int m, int k, int n, cudaStream_t stream = 0);
// --no-cublas path: strictly no BLAS host API. Use custom CUDA kernels only
// (GEMV for tiny single-row shapes, WMMA/TF32 Tensor Core kernels where available, SIMT fallback otherwise).
NeuGNLinearKernelKind neugn_select_linear_cuda_kernel(int m, int k, int n);
NeuGNLinearKernelKind neugn_last_linear_cuda_kernel();
const char* neugn_linear_kernel_kind_name(NeuGNLinearKernelKind kind);
void neugn_dump_linear_profile();
void launch_linear_cuda(const float* x, const float* w, const float* b, float* y, int m, int k, int n, NeuGNLinearAct act = NeuGNLinearAct::None, cudaStream_t stream = 0);
void launch_linear_cuda_forced(const float* x, const float* w, const float* b, float* y, int m, int k, int n, NeuGNLinearAct act, NeuGNLinearKernelKind kernel_kind, cudaStream_t stream = 0);
void launch_linear_bias_relu_cuda(const float* x, const float* w, const float* b, float* y, int m, int k, int n, cudaStream_t stream = 0);
void launch_linear_bias_gelu_cuda(const float* x, const float* w, const float* b, float* y, int m, int k, int n, cudaStream_t stream = 0);

// Device-callable Tensor Core baseline. The underlying WMMA tile routine is
// declared in neugn/device_callable.cuh and is called by a wrapper kernel here.
// This path is selected by --device-callable for NeuGN Linear ops.
void launch_device_callable_linear_cuda(const float* x, const float* w, const float* b, float* y, int m, int k, int n, NeuGNLinearAct act = NeuGNLinearAct::None, cudaStream_t stream = 0);
void launch_device_callable_batched_attention_packed_qkv_cuda(const float* packed_qkv, float* ctx, int batch, int seq, int q_heads, int kv_heads, int head_dim, const int* valid_rows, cudaStream_t stream = 0, int max_valid_rows = -1);
void launch_device_callable_batched_attention_packed_qkv_lowp_ctx_cuda(const float* packed_qkv, float* ctx, void* ctx_lowp, int batch, int seq, int q_heads, int kv_heads, int head_dim, const int* valid_rows, int lowp_kind, cudaStream_t stream = 0, int max_valid_rows = -1);

void launch_device_callable_decoder_init_cuda(const float* graph, const int64_t* tokens, const int64_t* subnode, const float* tok_table, const float* node_table, const float* type, const float* pos, float* decoder_h, int token_len, int dim, cudaStream_t stream = 0);
void launch_device_callable_batched_decoder_init_shared_graph_cuda(const float* graph, const int64_t* tokens, int token_stride, const int64_t* subnode, int subnode_stride, const float* tok_table, const float* node_table, const float* type, const float* pos, float* decoder_h, int batch, int token_len, int seq, int dim, cudaStream_t stream = 0);
void launch_device_callable_rmsnorm_cuda(const float* x, const float* w, float* y, int rows, int dim, float eps, cudaStream_t stream = 0);
void launch_device_callable_add_rmsnorm_cuda(float* x, const float* addend, const float* w, float* y, int rows, int dim, float eps, cudaStream_t stream = 0);
void launch_device_callable_add_rmsnorm_copy_row_cuda(float* x, const float* addend, const float* w, float* y, float* graph_out, int batch, int seq, int copy_row_idx, int rows, int dim, float eps, cudaStream_t stream = 0);
void launch_device_callable_packed_swiglu_cuda(const float* packed, float* out, int rows, int ffn_dim, cudaStream_t stream = 0);
void launch_device_callable_add_inplace_cuda(float* a, const float* b, int n, cudaStream_t stream = 0);
void launch_device_callable_copy_row_cuda(const float* in, float* out, int row_idx, int cols, cudaStream_t stream = 0);
void launch_device_callable_pack_candidate_output_weight_rows_cuda(const float* w_out, const float* b_out, const uint32_t* candidate_ids, unsigned long long candidate_begin, int candidate_count, int vocab, int hidden_dim, float* packed_w, float* packed_b, cudaStream_t stream = 0);
void launch_device_callable_scatter_candidate_output_scores_from_dense_cuda(const float* dense_scores, const unsigned long long* candidate_offsets, unsigned long long row_offset, int rows, unsigned long long candidate_begin, int candidate_count, float* candidate_scores, cudaStream_t stream = 0);
void launch_device_callable_candidate_output_direct_scores_cuda(const float* h, const float* w_out, const float* b_out, const unsigned long long* candidate_offsets, const uint32_t* candidate_ids, unsigned long long row_offset, int rows, int vocab, int hidden_dim, float* candidate_scores, cudaStream_t stream = 0);

// Native storage-lowp helpers used by NeuGNCudaModel.  These declarations live
// in kernels.cuh because neug_model.cpp is compiled by the host C++ compiler and
// does not include device_callable.cuh.  Implementations are in device_callable.cu.
// lowp_kind: 1 = BF16 only; pass 2.
void launch_neugn_convert_float_to_lowp_cuda(
    const float* in,
    void* out_lowp,
    int n,
    int lowp_kind,
    cudaStream_t stream);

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
    cudaStream_t stream);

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
    cudaStream_t stream);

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
    cudaStream_t stream);

bool launch_device_callable_ffn_swiglu_lowp_cuda(
    const void* x_lowp,
    const void* w13_lowp,
    float* out,
    void* out_lowp,
    int rows,
    int dim,
    int ffn_dim,
    int lowp_kind,
    cudaStream_t stream);


// Candidate-only output projection helpers used by --no-all.
// They keep the trained full-vocab W_out [vocab, hidden] unchanged and pack
// only W_out[candidate_id] rows for a candidate tile. The packed tile is then
// consumed by the existing launch_linear_* path, so --no-cublas still uses the
// custom Tensor Core / CUDA linear kernels.
void launch_pack_candidate_output_weight_rows(
    const float* w_out,
    const float* b_out,
    const uint32_t* candidate_ids,
    unsigned long long candidate_begin,
    int candidate_count,
    int vocab,
    int hidden_dim,
    float* packed_w,
    float* packed_b,
    cudaStream_t stream = 0
);

void launch_scatter_candidate_output_scores_from_dense(
    const float* dense_scores,
    const unsigned long long* candidate_offsets,
    unsigned long long row_offset,
    int rows,
    unsigned long long candidate_begin,
    int candidate_count,
    float* candidate_scores,
    cudaStream_t stream = 0
);

// Exact sparse candidate scorer for --no-all. One warp computes one
// dot(h[row], W_out[candidate]) and writes directly to the compact score slot.
// This avoids the BxN over-computation of the Tensor Core tile path when
// candidate sets are very sparse or disjoint.
void launch_candidate_output_direct_scores(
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
    cudaStream_t stream = 0
);

void launch_relu_kernel(float* x, int n, cudaStream_t stream = 0);
void launch_gelu_kernel(float* x, int n, cudaStream_t stream = 0);
void launch_silu_mul_kernel(float* a, const float* b, int n, cudaStream_t stream = 0);
void launch_rmsnorm_kernel(const float* x, const float* w, float* y, int rows, int dim, float eps, cudaStream_t stream = 0);
void launch_add_rmsnorm_kernel(float* x, const float* addend, const float* w, float* y, int rows, int dim, float eps, cudaStream_t stream = 0);
void launch_add_rmsnorm_copy_row_kernel(float* x, const float* addend, const float* w, float* y, float* graph_out, int batch, int seq, int copy_row_idx, int rows, int dim, float eps, cudaStream_t stream = 0);
void launch_degree_kernel(const int64_t* dst, int* deg, int e, cudaStream_t stream = 0);
void launch_gcn_aggregate_kernel(const int64_t* src, const int64_t* dst, const int* deg, const float* x, float* out, int e, int dim, cudaStream_t stream = 0);
void launch_max_pool_kernel(const float* x, float* out, int rows, int dim, cudaStream_t stream = 0);

// Query-level fused GCN encoder cache builder. It launches at most one
// cooperative CUDA kernel for the whole static query encoder:
//   embedding lookup -> degree -> per-layer aggregate + linear+bias+ReLU -> max pool -> cache copy.
// Returns false when the device cannot run cooperative kernels or the launch is rejected;
// callers should then use the legacy multi-kernel path.
bool launch_fused_query_encoder_cache_kernel(
    const NeuGNDeviceContext* ctx,
    const int64_t* src,
    const int64_t* dst,
    int edge_count_with_self_loops,
    const int64_t* feat_id,
    float* cached_graph_out,
    cudaStream_t stream = 0
);

// Fused Attention 算子
void launch_fused_attention_kernel(const float* q, const float* k, const float* v, float* ctx, int seq, int q_heads, int kv_heads, int head_dim, int valid_rows, cudaStream_t stream = 0);
void launch_batched_fused_attention_kernel(const float* q, const float* k, const float* v, float* ctx, int batch, int seq, int q_heads, int kv_heads, int head_dim, const int* valid_rows, cudaStream_t stream = 0);
void launch_batched_fused_attention_packed_qkv_kernel(const float* packed_qkv, float* ctx, int batch, int seq, int q_heads, int kv_heads, int head_dim, const int* valid_rows, cudaStream_t stream = 0);

void launch_decoder_init_kernel(const float* graph, const int64_t* tokens, const int64_t* subnode, const float* tok_table, const float* node_table, const float* type, const float* pos, float* decoder_h, int token_len, int dim, cudaStream_t stream = 0);
void launch_batched_decoder_init_kernel(const float* graph, const int64_t* tokens, int token_stride, const int64_t* subnode, int subnode_stride, const float* tok_table, const float* node_table, const float* type, const float* pos, float* decoder_h, int batch, int token_len, int seq, int dim, cudaStream_t stream = 0);
void launch_batched_decoder_init_shared_graph_kernel(const float* graph, const int64_t* tokens, int token_stride, const int64_t* subnode, int subnode_stride, const float* tok_table, const float* node_table, const float* type, const float* pos, float* decoder_h, int batch, int token_len, int seq, int dim, cudaStream_t stream = 0);
void launch_split_qkv_kernel(const float* packed, float* q, float* k, float* v, int rows, int q_dim, int kv_dim, cudaStream_t stream = 0);
void launch_packed_swiglu_kernel(const float* packed, float* out, int rows, int ffn_dim, cudaStream_t stream = 0);

// Device-callable FFN fast path. Returns true when the fused exact-shape kernel
// was launched; callers should fall back to linear(w13)+SwiGLU when it returns false.
bool launch_device_callable_ffn_swiglu_cuda(
    const float* x,
    const float* w13,
    float* out,
    int rows,
    int dim,
    int ffn_dim,
    cudaStream_t stream = 0);

void launch_batched_embedding_lookup_kernel(const int64_t* ids, int id_stride, const float* table, float* out, int batch, int rows_per_batch, int out_rows_per_batch, int out_row_offset, int dim, cudaStream_t stream = 0);
void launch_batched_add_token_aux_kernel(float* decoder_h, const float* aux, int batch, int token_len, int seq, int dim, cudaStream_t stream = 0);
void launch_batched_add_row_vector_inplace(float* x, const float* vec, int batch, int rows_per_batch, int row_offset, int rows_to_apply, int dim, cudaStream_t stream = 0);
void launch_batched_copy_graph_to_decoder_kernel(const float* graph, float* decoder_h, int batch, int seq, int dim, cudaStream_t stream = 0);
void launch_batched_add_pos_inplace(float* decoder_h, const float* pos, int batch, int seq, int dim, cudaStream_t stream = 0);
void launch_batched_degree_kernel(const int64_t* dst_packed, const int* edge_counts, int* deg, int batch, int edge_stride, int num_nodes, cudaStream_t stream = 0);
void launch_batched_gcn_aggregate_kernel(const int64_t* src_packed, const int64_t* dst_packed, const int* edge_counts, const int* deg, const float* x, float* out, int batch, int edge_stride, int num_nodes, int dim, cudaStream_t stream = 0);
void launch_batched_max_pool_kernel(const float* x, float* out, int batch, int rows, int dim, cudaStream_t stream = 0);
void launch_batched_copy_row_kernel(const float* in, float* out, int batch, int rows_per_batch, int row_idx, int dim, cudaStream_t stream = 0);
