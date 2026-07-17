#include "kernels.cuh"
#include <float.h>
#include <math.h>
#include <mma.h>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>
#include <algorithm>
#include <cooperative_groups.h>

using namespace nvcuda;
namespace cg = cooperative_groups;

__inline__ __device__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2)
        val += __shfl_down_sync(0xffffffff, val, offset);
    return val;
}

__inline__ __device__ float block_reduce_sum(float val) {
    // 移除 static，避免多次调用时的潜在状态冲突，同时加快分配
    __shared__ float shared[32]; 
    int lane = threadIdx.x & 31; // 替换 threadIdx.x % 32
    int wid = threadIdx.x >> 5;  // 替换 threadIdx.x / 32
    
    val = warp_reduce_sum(val);
    if (lane == 0) shared[wid] = val;
    __syncthreads();
    
    // 替换除法，采用位移
    val = (threadIdx.x < (blockDim.x + 31) >> 5) ? shared[lane] : 0.0f;
    if (wid == 0) val = warp_reduce_sum(val);
    return val;
}

static inline int ceil_div(int a, int b) { return (a + b - 1) / b; }

__global__ void zero_float_kernel(float* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = 0.0f;
}

__global__ void zero_int_kernel(int* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = 0;
}

__global__ void embedding_lookup_kernel(const int64_t* ids, const float* table, float* out, int n_ids, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_ids * dim) {
        int r = idx / dim;
        int c = idx % dim;
        out[idx] = table[ids[r] * dim + c];
    }
}

__global__ void add_kernel(const float* a, const float* b, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}

__global__ void add_inplace_kernel(float* a, const float* b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] += b[i];
}

__global__ void add_row_vector_kernel(float* x, const float* vec, int rows, int cols) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < rows * cols) x[idx] += vec[idx % cols];
}

// Vectorized row-bias epilogue for large output projections.
// When cols is divisible by 4/2 and row starts are aligned, this cuts down
// global-memory instruction count for the bias-only vocab projection path.
__global__ void add_row_vector_vec4_kernel(float* x, const float* vec, int rows, int cols4) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * cols4;
    if (idx < total) {
        int c4 = idx % cols4;
        float4 xv = reinterpret_cast<float4*>(x)[idx];
        float4 bv = reinterpret_cast<const float4*>(vec)[c4];
        xv.x += bv.x; xv.y += bv.y; xv.z += bv.z; xv.w += bv.w;
        reinterpret_cast<float4*>(x)[idx] = xv;
    }
}

__global__ void add_row_vector_vec2_kernel(float* x, const float* vec, int rows, int cols2) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * cols2;
    if (idx < total) {
        int c2 = idx % cols2;
        float2 xv = reinterpret_cast<float2*>(x)[idx];
        float2 bv = reinterpret_cast<const float2*>(vec)[c2];
        xv.x += bv.x; xv.y += bv.y;
        reinterpret_cast<float2*>(x)[idx] = xv;
    }
}

__global__ void add_bias_relu_kernel(float* y, const float* b, int rows, int cols) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < rows * cols) {
        float v = y[idx] + b[idx % cols];
        y[idx] = fmaxf(v, 0.0f);
    }
}

__global__ void add_bias_gelu_kernel(float* y, const float* b, int rows, int cols) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < rows * cols) {
        float v = y[idx] + b[idx % cols];
        y[idx] = 0.5f * v * (1.0f + erff(v * 0.70710678118f));
    }
}

__global__ void copy_kernel(const float* in, float* out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) out[idx] = in[idx];
}

__global__ void copy_row_kernel(const float* in, float* out, int row_idx, int cols) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < cols) out[i] = in[row_idx * cols + i];
}

__global__ void repeat_row_kernel(const float* row, float* out, int batch, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * dim;
    if (idx < total) out[idx] = row[idx % dim];
}

__global__ void relu_kernel(float* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = fmaxf(x[i], 0.0f);
}

__global__ void gelu_kernel(float* x, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float v = x[idx];
        x[idx] = 0.5f * v * (1.0f + erff(v * 0.70710678118f));
    }
}

__global__ void silu_mul_kernel(float* a, const float* b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = a[i];
        a[i] = (v / (1.0f + __expf(-v))) * b[i];
    }
}

// Float4 加速的 RMSNorm
__global__ void rmsnorm_kernel(const float* x, const float* w, float* y, int rows, int dim, float eps) {
    int r = blockIdx.x;
    int tid = threadIdx.x;
    if (r < rows) {
        float local_sq_sum = 0.0f;
        int offset = r * dim;

        if (dim % 4 == 0) {
            const float4* x4 = reinterpret_cast<const float4*>(x + offset);
            for (int i = tid; i < dim / 4; i += blockDim.x) {
                float4 v = x4[i];
                local_sq_sum += v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
            }
        } else {
            for (int i = tid; i < dim; i += blockDim.x) {
                float v = x[offset + i];
                local_sq_sum += v * v;
            }
        }

        float sum_sq = block_reduce_sum(local_sq_sum);
        __shared__ float s_inv_rms;
        if (tid == 0) s_inv_rms = rsqrtf(sum_sq / (float)dim + eps);
        __syncthreads();

        if (dim % 4 == 0) {
            const float4* x4 = reinterpret_cast<const float4*>(x + offset);
            const float4* w4 = reinterpret_cast<const float4*>(w);
            float4* y4 = reinterpret_cast<float4*>(y + offset);
            for (int i = tid; i < dim / 4; i += blockDim.x) {
                float4 xv = x4[i];
                float4 wv = w4[i];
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
}


// Fused residual add + RMSNorm. This replaces:
//   residual += addend;
//   rmsnorm(residual, weight, norm_out);
// The updated residual is written to x, and the normalized row is written to y.
// y is allowed to alias addend, which is the common NeuGN path using d_tmp_ as
// both addend input and normalized output.
__global__ void add_rmsnorm_kernel(float* x,
                                   const float* addend,
                                   const float* w,
                                   float* y,
                                   int rows,
                                   int dim,
                                   float eps) {
    int r = blockIdx.x;
    int tid = threadIdx.x;
    if (r >= rows) return;

    const int offset = r * dim;
    float local_sq_sum = 0.0f;

    if ((dim % 4) == 0) {
        const float4* x4 = reinterpret_cast<const float4*>(x + offset);
        const float4* a4 = reinterpret_cast<const float4*>(addend + offset);
        for (int i = tid; i < dim / 4; i += blockDim.x) {
            float4 xv = x4[i];
            float4 av = a4[i];
            float4 uv = make_float4(xv.x + av.x, xv.y + av.y, xv.z + av.z, xv.w + av.w);
            local_sq_sum += uv.x * uv.x + uv.y * uv.y + uv.z * uv.z + uv.w * uv.w;
        }
    } else {
        for (int i = tid; i < dim; i += blockDim.x) {
            float u = x[offset + i] + addend[offset + i];
            local_sq_sum += u * u;
        }
    }

    float sum_sq = block_reduce_sum(local_sq_sum);
    __shared__ float s_inv_rms;
    if (tid == 0) s_inv_rms = rsqrtf(sum_sq / (float)dim + eps);
    __syncthreads();

    if ((dim % 4) == 0) {
        float4* x4 = reinterpret_cast<float4*>(x + offset);
        const float4* a4 = reinterpret_cast<const float4*>(addend + offset);
        const float4* w4 = reinterpret_cast<const float4*>(w);
        float4* y4 = reinterpret_cast<float4*>(y + offset);
        for (int i = tid; i < dim / 4; i += blockDim.x) {
            float4 xv = x4[i];
            float4 av = a4[i];
            float4 uv = make_float4(xv.x + av.x, xv.y + av.y, xv.z + av.z, xv.w + av.w);
            x4[i] = uv;
            float4 wv = w4[i];
            y4[i] = make_float4(uv.x * s_inv_rms * wv.x,
                                 uv.y * s_inv_rms * wv.y,
                                 uv.z * s_inv_rms * wv.z,
                                 uv.w * s_inv_rms * wv.w);
        }
    } else {
        for (int i = tid; i < dim; i += blockDim.x) {
            float u = x[offset + i] + addend[offset + i];
            x[offset + i] = u;
            y[offset + i] = u * s_inv_rms * w[i];
        }
    }
}

// Final decoder block epilogue. It performs residual add + final RMSNorm, and
// additionally copies the selected token row into graph_out for the output MLP.
// This replaces:
//   residual += addend;
//   rmsnorm(residual, norm_w, tmp);
//   batched_copy_row(tmp, graph_out, row_idx);
__global__ void add_rmsnorm_copy_row_kernel(float* x,
                                            const float* addend,
                                            const float* w,
                                            float* y,
                                            float* graph_out,
                                            int batch,
                                            int seq,
                                            int copy_row_idx,
                                            int rows,
                                            int dim,
                                            float eps) {
    int r = blockIdx.x;
    int tid = threadIdx.x;
    if (r >= rows) return;

    const int offset = r * dim;
    const int b = r / seq;
    const int row_in_seq = r - b * seq;
    const bool do_copy = (b < batch) && (row_in_seq == copy_row_idx);
    float local_sq_sum = 0.0f;

    if ((dim % 4) == 0) {
        const float4* x4 = reinterpret_cast<const float4*>(x + offset);
        const float4* a4 = reinterpret_cast<const float4*>(addend + offset);
        for (int i = tid; i < dim / 4; i += blockDim.x) {
            float4 xv = x4[i];
            float4 av = a4[i];
            float4 uv = make_float4(xv.x + av.x, xv.y + av.y, xv.z + av.z, xv.w + av.w);
            local_sq_sum += uv.x * uv.x + uv.y * uv.y + uv.z * uv.z + uv.w * uv.w;
        }
    } else {
        for (int i = tid; i < dim; i += blockDim.x) {
            float u = x[offset + i] + addend[offset + i];
            local_sq_sum += u * u;
        }
    }

    float sum_sq = block_reduce_sum(local_sq_sum);
    __shared__ float s_inv_rms;
    if (tid == 0) s_inv_rms = rsqrtf(sum_sq / (float)dim + eps);
    __syncthreads();

    if ((dim % 4) == 0) {
        float4* x4 = reinterpret_cast<float4*>(x + offset);
        const float4* a4 = reinterpret_cast<const float4*>(addend + offset);
        const float4* w4 = reinterpret_cast<const float4*>(w);
        float4* y4 = reinterpret_cast<float4*>(y + offset);
        float4* g4 = do_copy ? reinterpret_cast<float4*>(graph_out + b * dim) : nullptr;
        for (int i = tid; i < dim / 4; i += blockDim.x) {
            float4 xv = x4[i];
            float4 av = a4[i];
            float4 uv = make_float4(xv.x + av.x, xv.y + av.y, xv.z + av.z, xv.w + av.w);
            x4[i] = uv;
            float4 wv = w4[i];
            float4 nv = make_float4(uv.x * s_inv_rms * wv.x,
                                     uv.y * s_inv_rms * wv.y,
                                     uv.z * s_inv_rms * wv.z,
                                     uv.w * s_inv_rms * wv.w);
            y4[i] = nv;
            if (do_copy) g4[i] = nv;
        }
    } else {
        for (int i = tid; i < dim; i += blockDim.x) {
            float u = x[offset + i] + addend[offset + i];
            x[offset + i] = u;
            float nv = u * s_inv_rms * w[i];
            y[offset + i] = nv;
            if (do_copy) graph_out[b * dim + i] = nv;
        }
    }
}

__global__ void degree_kernel(const int64_t* dst, int* deg, int e) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < e) atomicAdd(&deg[dst[i]], 1);
}

__global__ void gcn_aggregate_kernel(const int64_t* src, const int64_t* dst, const int* deg, const float* x, float* out, int e, int dim) {
    int edge_i = blockIdx.x;
    int d = threadIdx.x;
    if (edge_i < e && d < dim) {
        int64_t s = src[edge_i], t = dst[edge_i];
        float dsrc = rsqrtf(fmaxf((float)deg[s], 1.0f));
        float ddst = rsqrtf(fmaxf((float)deg[t], 1.0f));
        atomicAdd(&out[t * dim + d], x[s * dim + d] * dsrc * ddst);
    }
}

__global__ void max_pool_kernel(const float* x, float* out, int rows, int dim) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d < dim) {
        float m = -FLT_MAX;
        for (int r = 0; r < rows; ++r) m = fmaxf(m, x[r * dim + d]);
        out[d] = m;
    }
}

// One cooperative grid performs the complete query-level GCN encoder for the
// static query graph. The host launches this once on encoder-cache miss; later
// NeuGN batches reuse cached_graph_out.
//
// Layout follows the legacy path exactly:
//   h      : [num_nodes, max(enc_in_dim, dim)]
//   tmp    : [num_nodes, max(enc_in_dim, dim)]
//   deg    : [num_nodes]
//   graph  : [dim]
//   cached : [dim]
//
// The kernel uses grid-wide synchronization between encoder phases, which is why
// it must be launched through cudaLaunchCooperativeKernel.
__global__ void fused_query_encoder_cache_kernel(
    const NeuGNDeviceContext* __restrict__ ctx,
    const int64_t* __restrict__ src,
    const int64_t* __restrict__ dst,
    int edge_count_with_self_loops,
    const int64_t* __restrict__ feat_id,
    float* __restrict__ cached_graph_out)
{
    cg::grid_group grid = cg::this_grid();

    const NeuGNConfig cfg = ctx->cfg;
    const int num_nodes = cfg.num_nodes;
    const int enc_in_dim = cfg.enc_in_dim;
    const int dim = cfg.dim;
    const int encoder_layers = cfg.encoder_layers;

    float* __restrict__ h = ctx->b.h;
    float* __restrict__ tmp = ctx->b.tmp;
    float* __restrict__ graph = ctx->b.graph;
    int* __restrict__ deg = ctx->b.deg;
    const float* __restrict__ val_emb = ctx->w.val_emb;

    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;

    // Phase 1: value embedding lookup and degree zeroing.
    const int embed_total = num_nodes * enc_in_dim;
    for (int idx = tid; idx < embed_total; idx += stride) {
        const int row = idx / enc_in_dim;
        const int col = idx - row * enc_in_dim;
        const int64_t id = feat_id[row];
        h[idx] = val_emb[id * enc_in_dim + col];
    }
    for (int idx = tid; idx < num_nodes; idx += stride) {
        deg[idx] = 0;
    }
    grid.sync();

    // Phase 2: degree(dst). Same normalization convention as degree_kernel +
    // gcn_aggregate_kernel.
    for (int e = tid; e < edge_count_with_self_loops; e += stride) {
        const int64_t t = dst[e];
        if (t >= 0 && t < num_nodes) {
            atomicAdd(deg + static_cast<int>(t), 1);
        }
    }
    grid.sync();

    // Phase 3: each GCN layer = aggregate -> linear+bias+ReLU.
    for (int layer = 0; layer < encoder_layers; ++layer) {
        const int in_dim = (layer == 0) ? enc_in_dim : dim;
        const int agg_total = num_nodes * in_dim;

        for (int idx = tid; idx < agg_total; idx += stride) {
            tmp[idx] = 0.0f;
        }
        grid.sync();

        const int edge_dim_total = edge_count_with_self_loops * in_dim;
        for (int idx = tid; idx < edge_dim_total; idx += stride) {
            const int d = idx % in_dim;
            const int e = idx / in_dim;
            const int64_t s_node64 = src[e];
            const int64_t t_node64 = dst[e];
            if (s_node64 >= 0 && s_node64 < num_nodes &&
                t_node64 >= 0 && t_node64 < num_nodes) {
                const int s_node = static_cast<int>(s_node64);
                const int t_node = static_cast<int>(t_node64);
                const float dsrc = rsqrtf(fmaxf(static_cast<float>(deg[s_node]), 1.0f));
                const float ddst = rsqrtf(fmaxf(static_cast<float>(deg[t_node]), 1.0f));
                atomicAdd(tmp + t_node * in_dim + d, h[s_node * in_dim + d] * dsrc * ddst);
            }
        }
        grid.sync();

        const float* __restrict__ w = ctx->w.enc_w[layer];
        const float* __restrict__ b = ctx->w.enc_b[layer];
        const int linear_total = num_nodes * dim;
        for (int idx = tid; idx < linear_total; idx += stride) {
            const int row = idx / dim;
            const int col = idx - row * dim;
            const float* __restrict__ x_row = tmp + row * in_dim;
            const float* __restrict__ w_row = w + col * in_dim;
            float acc = 0.0f;
            for (int k = 0; k < in_dim; ++k) {
                acc = fmaf(x_row[k], w_row[k], acc);
            }
            const float y = acc + b[col];
            h[row * dim + col] = fmaxf(y, 0.0f);
        }
        grid.sync();
    }

    // Phase 4: max-pool over query nodes and copy to the persistent encoder cache.
    for (int d = tid; d < dim; d += stride) {
        float m = -FLT_MAX;
        for (int r = 0; r < num_nodes; ++r) {
            m = fmaxf(m, h[r * dim + d]);
        }
        graph[d] = m;
        cached_graph_out[d] = m;
    }
}

__global__ void decoder_init_kernel(
    const float* graph, const int64_t* tokens, const int64_t* subnode,
    const float* tok_table, const float* node_table,
    const float* type, const float* pos, float* decoder_h,
    int token_len, int dim)
{
    int seq = token_len + 1;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < seq * dim) {
        int row = idx / dim;
        int c = idx % dim;
        if (row == 0) {
            decoder_h[idx] = graph[c] + type[dim + c] + pos[c];
        } else {
            int t = row - 1;
            decoder_h[idx] = tok_table[tokens[t] * dim + c]
                           + node_table[subnode[t] * dim + c]
                           + type[c]
                           + pos[row * dim + c];
        }
    }
}

__global__ void batched_decoder_init_kernel(
    const float* graph, const int64_t* tokens, int token_stride,
    const int64_t* subnode, int subnode_stride,
    const float* tok_table, const float* node_table,
    const float* type, const float* pos, float* decoder_h,
    int batch, int token_len, int seq, int dim)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * seq * dim;
    if (idx < total) {
        int c = idx % dim;
        int row = (idx / dim) % seq;
        int b = idx / (seq * dim);
        if (row == 0) {
            decoder_h[idx] = graph[b * dim + c] + type[dim + c] + pos[c];
        } else {
            int t = row - 1;
            decoder_h[idx] = tok_table[tokens[b * token_stride + t] * dim + c]
                           + node_table[subnode[b * subnode_stride + t] * dim + c]
                           + type[c]
                           + pos[row * dim + c];
        }
    }
}


__global__ void batched_decoder_init_shared_graph_kernel(
    const float* graph,
    const int64_t* tokens, int token_stride,
    const int64_t* subnode, int subnode_stride,
    const float* tok_table, const float* node_table,
    const float* type, const float* pos, float* decoder_h,
    int batch, int token_len, int seq, int dim)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * seq * dim;
    if (idx < total) {
        int c = idx % dim;
        int row = (idx / dim) % seq;
        int b = idx / (seq * dim);
        if (row == 0) {
            decoder_h[idx] = graph[c] + type[dim + c] + pos[c];
        } else {
            int t = row - 1;
            decoder_h[idx] = tok_table[tokens[b * token_stride + t] * dim + c]
                           + node_table[subnode[b * subnode_stride + t] * dim + c]
                           + type[c]
                           + pos[row * dim + c];
        }
    }
}

__global__ void split_qkv_kernel(const float* packed, float* q, float* k, float* v, int rows, int q_dim, int kv_dim) {
    int total_dim = q_dim + 2 * kv_dim;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < rows * total_dim) {
        int row = idx / total_dim;
        int c = idx % total_dim;
        float val = packed[idx];
        if (c < q_dim) {
            q[row * q_dim + c] = val;
        } else if (c < q_dim + kv_dim) {
            k[row * kv_dim + (c - q_dim)] = val;
        } else {
            v[row * kv_dim + (c - q_dim - kv_dim)] = val;
        }
    }
}

__global__ void packed_swiglu_kernel(const float* packed, float* out, int rows, int ffn_dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < rows * ffn_dim) {
        int row = idx / ffn_dim;
        int c = idx % ffn_dim;
        const float* base = packed + row * (2 * ffn_dim);
        float gate = base[c];
        float up = base[ffn_dim + c];
        out[idx] = (gate / (1.0f + __expf(-gate))) * up;
    }
}

// Vectorized SwiGLU epilogue. NeuGN FFN dimensions are multiples of four in
// the exported DBLP model, so one thread handles four contiguous hidden channels
// from the same row. __expf is used intentionally on this inference/ranking path
// to reduce SFU latency in the current non-linear bottleneck.
__global__ void packed_swiglu_vec4_kernel(const float* __restrict__ packed,
                                          float* __restrict__ out,
                                          int rows, int ffn_dim) {
    int vec_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int ffn_vec4 = ffn_dim >> 2;
    int total_vec4 = rows * ffn_vec4;
    if (vec_idx < total_vec4) {
        int row = vec_idx / ffn_vec4;
        int c4 = vec_idx - row * ffn_vec4;
        const float* base = packed + row * (2 * ffn_dim) + c4 * 4;
        float4 gate = *reinterpret_cast<const float4*>(base);
        float4 up = *reinterpret_cast<const float4*>(base + ffn_dim);
        float4 y;
        y.x = (gate.x / (1.0f + __expf(-gate.x))) * up.x;
        y.y = (gate.y / (1.0f + __expf(-gate.y))) * up.y;
        y.z = (gate.z / (1.0f + __expf(-gate.z))) * up.z;
        y.w = (gate.w / (1.0f + __expf(-gate.w))) * up.w;
        *reinterpret_cast<float4*>(out + row * ffn_dim + c4 * 4) = y;
    }
}

// Batched FlashAttention-style Tensor Core attention kernel.
//
// Fast path assumptions (checked by the host launcher):
//   * SM80+ target, because it uses TF32 WMMA Tensor Core instructions;
//   * head_dim is a multiple of 16 and <= 128;
//   * q_heads is an integer multiple of kv_heads.
//
// One CTA computes a 16-row query tile for one (batch, q_head).  It streams K/V
// in 16-row tiles and keeps only the running online-softmax state in shared
// memory: row max m, denominator l, and the unnormalized output accumulator.
// No seq x seq score matrix is materialized.  QK^T and P*V are both issued via
// WMMA TF32 tensor operations; masking and online softmax remain in FP32.
static constexpr int NEUGN_ATTN_TILE_M = 16;
static constexpr int NEUGN_ATTN_TILE_N = 16;
static constexpr int NEUGN_ATTN_MAX_HEAD_DIM = 128;

__global__ __launch_bounds__(256) void batched_fused_attention_kernel_impl(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ ctx,
    int batch, int seq, int q_heads, int kv_heads, int head_dim, const int* __restrict__ valid_rows,
    int q_batch_stride, int q_row_stride, int q_head_stride,
    int k_batch_stride, int k_row_stride, int k_head_stride,
    int v_batch_stride, int v_row_stride, int v_head_stride,
    int ctx_batch_stride, int ctx_row_stride, int ctx_head_stride)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BM = NEUGN_ATTN_TILE_M;
    constexpr int BN = NEUGN_ATTN_TILE_N;
    constexpr int BK = 8;  // TF32 WMMA k dimension for m16n16k8.

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int q_tile_start = blockIdx.x * BM;
    const int h = blockIdx.y;
    const int b = blockIdx.z;

    if (b >= batch || h >= q_heads || head_dim <= 0 || head_dim > NEUGN_ATTN_MAX_HEAD_DIM) return;
    if ((head_dim & 15) != 0 || kv_heads <= 0 || (q_heads % kv_heads) != 0) return;

    int valid_seq = valid_rows ? valid_rows[b] : seq;
    valid_seq = valid_seq < 0 ? 0 : (valid_seq > seq ? seq : valid_seq);

    const int group = q_heads / kv_heads;
    const int hk = h / group;
    if (hk >= kv_heads) return;

    const float scale = rsqrtf((float)head_dim);
    const int head_dim_vec = head_dim / 4; 

    if (q_tile_start >= valid_seq) {
        for (int idx = tid; idx < BM * head_dim_vec; idx += blockDim.x) {
            const int r = idx / head_dim_vec;
            const int d = (idx - r * head_dim_vec) * 4;
            const int qi = q_tile_start + r;
            if (qi < seq) {
                *reinterpret_cast<float4*>(&ctx[b * ctx_batch_stride + qi * ctx_row_stride + h * ctx_head_stride + d]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        return;
    }

    extern __shared__ __align__(16) unsigned char smem_raw[];
    float* smem = reinterpret_cast<float*>(smem_raw);

    // Dynamic shared-memory layout
    float* q_s = smem;                                  // [BM, head_dim], row-major
    float* k_s = q_s + BM * head_dim;                   // [BN, head_dim], key-major; WMMA B col-major view
    float* v_s = k_s + BN * head_dim;                   // [BN, head_dim], row-major
    float* acc_s = v_s + BN * head_dim;                 // [BM, head_dim], unnormalized O
    float* pv_s = acc_s + BM * head_dim;                // [BM, head_dim], tile P*V
    float* score_s = pv_s + BM * head_dim;              // [BM, BN], row-major
    float* prob_s = score_s + BM * BN;                  // [BM, BN], row-major
    float* m_s = prob_s + BM * BN;                      // [BM]
    float* l_s = m_s + BM;                              // [BM]
    float* alpha_s = l_s + BM;                          // [BM]
    float* m_new_s = alpha_s + BM;                      // [BM]
    float* l_new_s = m_new_s + BM;                      // [BM]

    // Vectorized Load the Q tile once using float4
    for (int idx = tid; idx < BM * head_dim_vec; idx += blockDim.x) {
        const int r = idx / head_dim_vec;
        const int d = (idx - r * head_dim_vec) * 4;
        const int qi = q_tile_start + r;
        
        float4 qv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (qi < valid_seq) {
            qv = *reinterpret_cast<const float4*>(&q[b * q_batch_stride + qi * q_row_stride + h * q_head_stride + d]);
        }
        *reinterpret_cast<float4*>(&q_s[r * head_dim + d]) = qv;
        *reinterpret_cast<float4*>(&acc_s[r * head_dim + d]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        *reinterpret_cast<float4*>(&pv_s[r * head_dim + d]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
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
        // Vectorized Load current K/V tile using float4
        for (int idx = tid; idx < BN * head_dim_vec; idx += blockDim.x) {
            const int c = idx / head_dim_vec;
            const int d = (idx - c * head_dim_vec) * 4;
            const int kj = k_tile_start + c;
            
            float4 kval = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 vval = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (kj < valid_seq) {
                kval = *reinterpret_cast<const float4*>(&k[b * k_batch_stride + kj * k_row_stride + hk * k_head_stride + d]);
                vval = *reinterpret_cast<const float4*>(&v[b * v_batch_stride + kj * v_row_stride + hk * v_head_stride + d]);
            }
            *reinterpret_cast<float4*>(&k_s[c * head_dim + d]) = kval;
            *reinterpret_cast<float4*>(&v_s[c * head_dim + d]) = vval;
        }
        __syncthreads();

        // Tensor Core QK^T
        if (warp_id == 0) {
            wmma::fragment<wmma::accumulator, BM, BN, BK, float> c_frag;
            wmma::fill_fragment(c_frag, 0.0f);
            #pragma unroll
            for (int kk = 0; kk < head_dim; kk += BK) {
                wmma::fragment<wmma::matrix_a, BM, BN, BK, wmma::precision::tf32, wmma::row_major> a_frag;
                wmma::fragment<wmma::matrix_b, BM, BN, BK, wmma::precision::tf32, wmma::col_major> b_frag;
                wmma::load_matrix_sync(a_frag, q_s + kk, head_dim);
                wmma::load_matrix_sync(b_frag, k_s + kk, head_dim);
                wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
            }
            wmma::store_matrix_sync(score_s, c_frag, BN, wmma::mem_row_major);
        }
        __syncthreads();

        // Register-cached Softmax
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
                if (row_active && kj < valid_seq) {
                    s_val = score_s[r * BN + c] * scale;
                }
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
                    float p = 0.0f;
                    if (kj < valid_seq) p = __expf(scores[c] - new_m);
                    prob_s[r * BN + c] = p;
                    tile_l += p;
                }
                alpha_s[r] = alpha;
                m_new_s[r] = new_m;
                l_new_s[r] = l_s[r] * alpha + tile_l;
            }
        }
        __syncthreads();

        // Vectorized alpha scaling and PV reset
        for (int idx = tid; idx < BM * head_dim_vec; idx += blockDim.x) {
            const int r = idx / head_dim_vec;
            const int d = (idx - r * head_dim_vec) * 4;
            const float alpha = alpha_s[r];
            
            float4 acc = *reinterpret_cast<float4*>(&acc_s[r * head_dim + d]);
            acc.x *= alpha; acc.y *= alpha; acc.z *= alpha; acc.w *= alpha;
            *reinterpret_cast<float4*>(&acc_s[r * head_dim + d]) = acc;
            
            *reinterpret_cast<float4*>(&pv_s[r * head_dim + d]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        __syncthreads();

        // Tensor Core P*V
        const int d_chunks = head_dim >> 4;
        if (warp_id < d_chunks) {
            const int d0 = warp_id * 16;
            wmma::fragment<wmma::accumulator, BM, BN, BK, float> pv_frag;
            wmma::fill_fragment(pv_frag, 0.0f);
            #pragma unroll
            for (int kk = 0; kk < BN; kk += BK) {
                wmma::fragment<wmma::matrix_a, BM, BN, BK, wmma::precision::tf32, wmma::row_major> p_frag;
                wmma::fragment<wmma::matrix_b, BM, BN, BK, wmma::precision::tf32, wmma::row_major> v_frag;
                wmma::load_matrix_sync(p_frag, prob_s + kk, BN);
                wmma::load_matrix_sync(v_frag, v_s + kk * head_dim + d0, head_dim);
                wmma::mma_sync(pv_frag, p_frag, v_frag, pv_frag);
            }
            wmma::store_matrix_sync(pv_s + d0, pv_frag, head_dim, wmma::mem_row_major);
        }
        __syncthreads();

        // Vectorized Acc Accumulation
        for (int idx = tid; idx < BM * head_dim_vec; idx += blockDim.x) {
            const int r = idx / head_dim_vec;
            const int d = (idx - r * head_dim_vec) * 4;
            
            float4 acc = *reinterpret_cast<float4*>(&acc_s[r * head_dim + d]);
            float4 pv = *reinterpret_cast<float4*>(&pv_s[r * head_dim + d]);
            acc.x += pv.x; acc.y += pv.y; acc.z += pv.z; acc.w += pv.w;
            *reinterpret_cast<float4*>(&acc_s[r * head_dim + d]) = acc;
        }
        if (tid < BM) {
            m_s[tid] = m_new_s[tid];
            l_s[tid] = l_new_s[tid];
        }
        __syncthreads();
    }

    // Final normalization and masked-row zeroing via float4
    for (int idx = tid; idx < BM * head_dim_vec; idx += blockDim.x) {
        const int r = idx / head_dim_vec;
        const int d = (idx - r * head_dim_vec) * 4;
        const int qi = q_tile_start + r;
        
        if (qi < seq) {
            float4 out = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (qi < valid_seq && l_s[r] > 0.0f) {
                const float inv_l = __frcp_rn(l_s[r]);
                float4 acc = *reinterpret_cast<float4*>(&acc_s[r * head_dim + d]);
                out.x = acc.x * inv_l;
                out.y = acc.y * inv_l;
                out.z = acc.z * inv_l;
                out.w = acc.w * inv_l;
            }
            *reinterpret_cast<float4*>(&ctx[b * ctx_batch_stride + qi * ctx_row_stride + h * ctx_head_stride + d]) = out;
        }
    }
#endif
}

// Scalar fallback retained for unsupported head dimensions / architectures.
// This is the previous per-query warp implementation, kept byte-for-byte in
// behavior so the host launcher can preserve correctness outside the Tensor
// Core fast path.
__global__ void batched_fused_attention_scalar_kernel_impl(
    const float* q, const float* k, const float* v, float* ctx,
    int batch, int seq, int q_heads, int kv_heads, int head_dim, const int* valid_rows,
    int q_batch_stride, int q_row_stride, int q_head_stride,
    int k_batch_stride, int k_row_stride, int k_head_stride,
    int v_batch_stride, int v_row_stride, int v_head_stride,
    int ctx_batch_stride, int ctx_row_stride, int ctx_head_stride)
{
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    int total_warps = (gridDim.x * blockDim.x) / 32;
    int total_queries = batch * q_heads * seq;
    float scale = 1.0f / sqrtf((float)head_dim);

    for (int w_idx = warp_id; w_idx < total_queries; w_idx += total_warps) {
        int i = w_idx % seq;
        int h = (w_idx / seq) % q_heads;
        int b = w_idx / (seq * q_heads);

        int valid_seq = valid_rows ? valid_rows[b] : seq;
        valid_seq = valid_seq < 0 ? 0 : (valid_seq > seq ? seq : valid_seq);
        if (i >= valid_seq) {
            float* ctx_ptr0 = ctx + b * ctx_batch_stride + i * ctx_row_stride + h * ctx_head_stride;
            for (int d = lane; d < head_dim; d += 32) ctx_ptr0[d] = 0.0f;
            continue;
        }

        int hk = h / (q_heads / kv_heads);
        float row_max = -FLT_MAX;
        extern __shared__ float shared_scores[];
        float* warp_scores = shared_scores + (threadIdx.x / 32) * seq;

        const float* q_ptr = q + b * q_batch_stride + i * q_row_stride + h * q_head_stride;
        const float* k_ptr = k + b * k_batch_stride + hk * k_head_stride;

        for (int j = 0; j < seq; ++j) {
            float score = -1e30f;
            if (j < valid_seq) {
                float acc = 0.0f;
                for (int d = lane; d < head_dim; d += 32) {
                    acc += q_ptr[d] * k_ptr[j * k_row_stride + d];
                }
                acc = warp_reduce_sum(acc);
                if (lane == 0) score = acc * scale;
            }
            score = __shfl_sync(0xffffffff, score, 0);
            if (lane == 0) warp_scores[j] = score;
            row_max = fmaxf(row_max, score);
        }

        float row_sum = 0.0f;
        for (int j = lane; j < seq; j += 32) {
            float val = expf(warp_scores[j] - row_max);
            warp_scores[j] = val;
            row_sum += val;
        }
        row_sum = warp_reduce_sum(row_sum);

        const float* v_ptr = v + b * v_batch_stride + hk * v_head_stride;
        float* ctx_ptr = ctx + b * ctx_batch_stride + i * ctx_row_stride + h * ctx_head_stride;

        for (int d = lane; d < head_dim; d += 32) {
            float out_acc = 0.0f;
            for (int j = 0; j < seq; ++j) {
                out_acc += warp_scores[j] * v_ptr[j * v_row_stride + d];
            }
            ctx_ptr[d] = out_acc / fmaxf(row_sum, 1e-12f);
        }
    }
}

__global__ void fused_attention_kernel_impl(
    const float* q, const float* k, const float* v, float* ctx,
    int seq, int q_heads, int kv_heads, int head_dim, int valid_rows)
{
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    int total_warps = (gridDim.x * blockDim.x) / 32;
    int total_queries = q_heads * seq;
    float scale = 1.0f / sqrtf((float)head_dim);
    int valid_seq = valid_rows < 0 ? 0 : (valid_rows > seq ? seq : valid_rows);

    for (int w_idx = warp_id; w_idx < total_queries; w_idx += total_warps) {
        int i = w_idx % seq;
        int h = w_idx / seq;
        if (i >= valid_seq) {
            float* ctx_ptr0 = ctx + (i * q_heads + h) * head_dim;
            for (int d = lane; d < head_dim; d += 32) ctx_ptr0[d] = 0.0f;
            continue;
        }

        int hk = h / (q_heads / kv_heads);
        float row_max = -FLT_MAX;
        extern __shared__ float shared_scores[];
        float* warp_scores = shared_scores + (threadIdx.x / 32) * seq;

        const float* q_ptr = q + (i * q_heads + h) * head_dim;
        const float* k_ptr = k + hk * head_dim;

        for (int j = 0; j < seq; ++j) {
            float score = -1e30f;
            if (j < valid_seq) {
                float acc = 0.0f;
                for (int d = lane; d < head_dim; d += 32) {
                    acc += q_ptr[d] * k_ptr[j * (kv_heads * head_dim) + d];
                }
                acc = warp_reduce_sum(acc);
                if (lane == 0) score = acc * scale;
            }
            score = __shfl_sync(0xffffffff, score, 0);
            if (lane == 0) warp_scores[j] = score;
            row_max = fmaxf(row_max, score);
        }

        float row_sum = 0.0f;
        for (int j = lane; j < seq; j += 32) {
            float val = expf(warp_scores[j] - row_max);
            warp_scores[j] = val;
            row_sum += val;
        }
        row_sum = warp_reduce_sum(row_sum);

        const float* v_ptr = v + hk * head_dim;
        float* ctx_ptr = ctx + (i * q_heads + h) * head_dim;
        for (int d = lane; d < head_dim; d += 32) {
            float out_acc = 0.0f;
            for (int j = 0; j < seq; ++j) {
                out_acc += warp_scores[j] * v_ptr[j * (kv_heads * head_dim) + d];
            }
            ctx_ptr[d] = out_acc / fmaxf(row_sum, 1e-12f);
        }
    }
}

__global__ void batched_embedding_lookup_kernel(const int64_t* ids, int id_stride, const float* table, float* out, int batch, int rows_per_batch, int out_rows_per_batch, int out_row_offset, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < batch * rows_per_batch * dim) {
        int c = idx % dim, r = (idx / dim) % rows_per_batch, b = idx / (rows_per_batch * dim);
        out[(b * out_rows_per_batch + out_row_offset + r) * dim + c] = table[ids[b * id_stride + r] * dim + c];
    }
}

__global__ void batched_add_token_aux_kernel(float* decoder_h, const float* aux, int batch, int token_len, int seq, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < batch * token_len * dim) {
        int c = idx % dim, t = (idx / dim) % token_len, b = idx / (token_len * dim);
        decoder_h[(b * seq + 1 + t) * dim + c] += aux[(b * token_len + t) * dim + c];
    }
}

__global__ void batched_add_row_vector_inplace_kernel(float* x, const float* vec, int batch, int rows_per_batch, int row_offset, int rows_to_apply, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < batch * rows_to_apply * dim) {
        int c = idx % dim, r = (idx / dim) % rows_to_apply, b = idx / (rows_to_apply * dim);
        x[(b * rows_per_batch + row_offset + r) * dim + c] += vec[c];
    }
}

__global__ void batched_copy_graph_to_decoder_kernel(const float* graph, float* decoder_h, int batch, int seq, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < batch * dim) {
        int c = idx % dim, b = idx / dim;
        decoder_h[(b * seq) * dim + c] = graph[b * dim + c];
    }
}

__global__ void batched_add_pos_inplace_kernel(float* decoder_h, const float* pos, int batch, int seq, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < batch * seq * dim) decoder_h[idx] += pos[(idx / dim % seq) * dim + (idx % dim)];
}

__global__ void batched_degree_kernel(const int64_t* dst_packed, const int* edge_counts, int* deg, int batch, int edge_stride, int num_nodes) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < batch * edge_stride && (idx % edge_stride) < edge_counts[idx / edge_stride]) {
        int64_t dst = dst_packed[idx];
        if (dst >= 0 && dst < num_nodes) atomicAdd(&deg[(idx / edge_stride) * num_nodes + (int)dst], 1);
    }
}

__global__ void batched_gcn_aggregate_kernel(const int64_t* src_packed, const int64_t* dst_packed, const int* edge_counts, const int* deg, const float* x, float* out, int batch, int edge_stride, int num_nodes, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < batch * edge_stride * dim) {
        int d = idx % dim, e = (idx / dim) % edge_stride, b = idx / (dim * edge_stride);
        if (e < edge_counts[b]) {
            int64_t s = src_packed[b * edge_stride + e], t = dst_packed[b * edge_stride + e];
            if (s >= 0 && s < num_nodes && t >= 0 && t < num_nodes) {
                float dsrc = rsqrtf(fmaxf((float)deg[b * num_nodes + (int)s], 1.0f));
                float ddst = rsqrtf(fmaxf((float)deg[b * num_nodes + (int)t], 1.0f));
                atomicAdd(&out[(b * num_nodes + (int)t) * dim + d], x[(b * num_nodes + (int)s) * dim + d] * dsrc * ddst);
            }
        }
    }
}

__global__ void batched_max_pool_kernel(const float* x, float* out, int batch, int rows, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < batch * dim) {
        int d = idx % dim, b = idx / dim;
        float m = -FLT_MAX;
        for (int r = 0; r < rows; ++r) m = fmaxf(m, x[(b * rows + r) * dim + d]);
        out[b * dim + d] = m;
    }
}

__global__ void batched_copy_row_kernel(const float* in, float* out, int batch, int rows_per_batch, int row_idx, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < batch * dim) out[idx] = in[(idx / dim * rows_per_batch + row_idx) * dim + (idx % dim)];
}


__device__ __forceinline__ float neugn_apply_linear_epilogue(float v, const float* b, int col, int act) {
    if (b) v += b[col];
    if (act == static_cast<int>(NeuGNLinearAct::Relu)) {
        v = fmaxf(v, 0.0f);
    } else if (act == static_cast<int>(NeuGNLinearAct::Gelu)) {
        v = 0.5f * v * (1.0f + erff(v * 0.70710678118f));
    }
    return v;
}

// One CTA computes a 32x64 output tile using 8 warps. Each warp owns one 16x16 TF32 MMA tile.
// A = x is row-major [m, k]. B is W^T, viewed over row-major weight W [n, k] as a column-major [k, n] matrix.
__global__ __launch_bounds__(256) void linear_wmma_tf32_32x64_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ y,
    int m, int k, int n, int act)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BM = 32;
    constexpr int BN = 64;
    constexpr int BK = 16;       // 增大至 16，提升算术强度
    constexpr int WMMA_K = 8;    // WMMA 指令原生的 K 维度尺寸
    constexpr int WM = 16;
    constexpr int WN = 16;
    constexpr int WARPS_PER_BLOCK = 8;
    constexpr int APAD = 4;      // 共享内存填充，消除 Bank Conflicts
    constexpr int BPAD = 4;

    // 联合体复用 Shared Memory，节省空间以维持最高 Occupancy
    union SharedMem {
        struct {
            float As[2][BM * (BK + APAD)];
            float Bs[2][BN * (BK + BPAD)];
        } ab;
        float Cs[WARPS_PER_BLOCK * WM * WN];
    };
    __shared__ SharedMem smem;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp_id >> 2;   // 0..1
    const int warp_n = warp_id & 3;    // 0..3

    const int block_m = blockIdx.y * BM;
    const int block_n = blockIdx.x * BN;

    // A 加载的映射 (128 个线程参与，每线程加载一个 float4)
    const bool load_a = tid < 128;
    const int a_row = tid >> 2;
    const int a_col = (tid & 3) << 2;
    const int gr_a = block_m + a_row;

    // B 加载的映射 (256 个线程参与，每线程加载一个 float4)
    const int b_row = tid >> 2;
    const int b_col = (tid & 3) << 2;
    const int gc_b = block_n + b_row;

    wmma::fragment<wmma::matrix_a, WM, WN, WMMA_K, wmma::precision::tf32, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, WM, WN, WMMA_K, wmma::precision::tf32, wmma::col_major> b_frag;
    wmma::fragment<wmma::accumulator, WM, WN, WMMA_K, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);

    int stage = 0;

    // ==========================================
    // 软件流水线：Prologue (预取第 0 个 Tile)
    // ==========================================
    if (0 < k) {
        if (load_a) {
            float4 vA = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (gr_a < m) {
                if (a_col + 3 < k) {
                    if ((reinterpret_cast<uintptr_t>(&x[gr_a * k + a_col]) & 15) == 0) {
                        vA = *reinterpret_cast<const float4*>(&x[gr_a * k + a_col]);
                    } else {
                        vA.x = x[gr_a * k + a_col]; vA.y = x[gr_a * k + a_col + 1];
                        vA.z = x[gr_a * k + a_col + 2]; vA.w = x[gr_a * k + a_col + 3];
                    }
                } else {
                    if (a_col < k) vA.x = x[gr_a * k + a_col];
                    if (a_col + 1 < k) vA.y = x[gr_a * k + a_col + 1];
                    if (a_col + 2 < k) vA.z = x[gr_a * k + a_col + 2];
                }
            }
            smem.ab.As[0][a_row * (BK + APAD) + a_col + 0] = wmma::__float_to_tf32(vA.x);
            smem.ab.As[0][a_row * (BK + APAD) + a_col + 1] = wmma::__float_to_tf32(vA.y);
            smem.ab.As[0][a_row * (BK + APAD) + a_col + 2] = wmma::__float_to_tf32(vA.z);
            smem.ab.As[0][a_row * (BK + APAD) + a_col + 3] = wmma::__float_to_tf32(vA.w);
        }
        {
            float4 vB = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (gc_b < n) {
                if (b_col + 3 < k) {
                    if ((reinterpret_cast<uintptr_t>(&w[gc_b * k + b_col]) & 15) == 0) {
                        vB = *reinterpret_cast<const float4*>(&w[gc_b * k + b_col]);
                    } else {
                        vB.x = w[gc_b * k + b_col]; vB.y = w[gc_b * k + b_col + 1];
                        vB.z = w[gc_b * k + b_col + 2]; vB.w = w[gc_b * k + b_col + 3];
                    }
                } else {
                    if (b_col < k) vB.x = w[gc_b * k + b_col];
                    if (b_col + 1 < k) vB.y = w[gc_b * k + b_col + 1];
                    if (b_col + 2 < k) vB.z = w[gc_b * k + b_col + 2];
                }
            }
            smem.ab.Bs[0][b_row * (BK + BPAD) + b_col + 0] = wmma::__float_to_tf32(vB.x);
            smem.ab.Bs[0][b_row * (BK + BPAD) + b_col + 1] = wmma::__float_to_tf32(vB.y);
            smem.ab.Bs[0][b_row * (BK + BPAD) + b_col + 2] = wmma::__float_to_tf32(vB.z);
            smem.ab.Bs[0][b_row * (BK + BPAD) + b_col + 3] = wmma::__float_to_tf32(vB.w);
        }
    }
    __syncthreads();

    // ==========================================
    // 软件流水线：Main Loop
    // ==========================================
    for (int tk = 0; tk < k; tk += BK) {
        int next_tk = tk + BK;
        float4 vA = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 vB = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        // 1. 将下一次迭代需要的 Global 内存加载进寄存器（隐藏延迟）
        if (next_tk < k) {
            if (load_a) {
                int gk = next_tk + a_col;
                if (gr_a < m) {
                    if (gk + 3 < k) {
                        if ((reinterpret_cast<uintptr_t>(&x[gr_a * k + gk]) & 15) == 0) {
                            vA = *reinterpret_cast<const float4*>(&x[gr_a * k + gk]);
                        } else {
                            vA.x = x[gr_a * k + gk]; vA.y = x[gr_a * k + gk + 1];
                            vA.z = x[gr_a * k + gk + 2]; vA.w = x[gr_a * k + gk + 3];
                        }
                    } else {
                        if (gk < k) vA.x = x[gr_a * k + gk];
                        if (gk + 1 < k) vA.y = x[gr_a * k + gk + 1];
                        if (gk + 2 < k) vA.z = x[gr_a * k + gk + 2];
                    }
                }
            }
            {
                int gk = next_tk + b_col;
                if (gc_b < n) {
                    if (gk + 3 < k) {
                        if ((reinterpret_cast<uintptr_t>(&w[gc_b * k + gk]) & 15) == 0) {
                            vB = *reinterpret_cast<const float4*>(&w[gc_b * k + gk]);
                        } else {
                            vB.x = w[gc_b * k + gk]; vB.y = w[gc_b * k + gk + 1];
                            vB.z = w[gc_b * k + gk + 2]; vB.w = w[gc_b * k + gk + 3];
                        }
                    } else {
                        if (gk < k) vB.x = w[gc_b * k + gk];
                        if (gk + 1 < k) vB.y = w[gc_b * k + gk + 1];
                        if (gk + 2 < k) vB.z = w[gc_b * k + gk + 2];
                    }
                }
            }
        }

        // 2. 利用 Shared Memory 中已就绪的当前 Tile 进行计算
        #pragma unroll
        for (int step = 0; step < BK; step += WMMA_K) {
            const float* a_tile = smem.ab.As[stage] + warp_m * WM * (BK + APAD) + step;
            const float* b_tile = smem.ab.Bs[stage] + warp_n * WN * (BK + BPAD) + step;
            wmma::load_matrix_sync(a_frag, a_tile, BK + APAD);
            wmma::load_matrix_sync(b_frag, b_tile, BK + BPAD);
            wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
        }

        // 翻转缓冲区
        stage ^= 1; 

        // 3. 提交寄存器内的 Prefetch 数据到 Shared Memory 供下次迭代
        if (next_tk < k) {
            if (load_a) {
                smem.ab.As[stage][a_row * (BK + APAD) + a_col + 0] = wmma::__float_to_tf32(vA.x);
                smem.ab.As[stage][a_row * (BK + APAD) + a_col + 1] = wmma::__float_to_tf32(vA.y);
                smem.ab.As[stage][a_row * (BK + APAD) + a_col + 2] = wmma::__float_to_tf32(vA.z);
                smem.ab.As[stage][a_row * (BK + APAD) + a_col + 3] = wmma::__float_to_tf32(vA.w);
            }
            {
                smem.ab.Bs[stage][b_row * (BK + BPAD) + b_col + 0] = wmma::__float_to_tf32(vB.x);
                smem.ab.Bs[stage][b_row * (BK + BPAD) + b_col + 1] = wmma::__float_to_tf32(vB.y);
                smem.ab.Bs[stage][b_row * (BK + BPAD) + b_col + 2] = wmma::__float_to_tf32(vB.z);
                smem.ab.Bs[stage][b_row * (BK + BPAD) + b_col + 3] = wmma::__float_to_tf32(vB.w);
            }
        }
        __syncthreads();
    }

    const int tile_row = block_m + warp_m * WM;
    const int tile_col = block_n + warp_n * WN;

    // Fast path for the common NeuGN benchmark/inference GEMMs: no bias/activation
    // and a full 16x16 tile. Store the accumulator fragment directly to global
    // memory instead of bouncing through shared memory and scalar epilogue code.
    if (b == nullptr && act == static_cast<int>(NeuGNLinearAct::None) &&
        tile_row + WM <= m && tile_col + WN <= n) {
        wmma::store_matrix_sync(y + tile_row * n + tile_col, c_frag, n, wmma::mem_row_major);
        return;
    }

    // 覆盖写已使用完的 Union (Cs)，避免引入新的 Shared Memory 开销
    float* c_tile = smem.Cs + warp_id * WM * WN;
    wmma::store_matrix_sync(c_tile, c_frag, WN, wmma::mem_row_major);
    __syncwarp();

    for (int idx = lane; idx < WM * WN; idx += 32) {
        const int rr = idx / WN;
        const int cc = idx - rr * WN;
        const int gr = tile_row + rr;
        const int gc = tile_col + cc;
        if (gr < m && gc < n) {
            float v = c_tile[idx];
            y[gr * n + gc] = neugn_apply_linear_epilogue(v, b, gc, act);
        }
    }
#endif
}


// Larger CTA Tensor Core path for batched NeuGN GEMMs.
// One CTA computes a 64x128 output tile. 8 warps per CTA, each warp owns four 16x16 MMA tiles.
// This increases arithmetic work per CTA and improves X/W tile reuse compared with the baseline 32x64 kernel.
__global__ __launch_bounds__(256) void linear_wmma_tf32_64x128_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ y,
    int m, int k, int n, int act)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BM = 64;
    constexpr int BN = 128;
    constexpr int BK = 8;
    constexpr int WM = 16;
    constexpr int WN = 16;
    constexpr int WARPS_PER_BLOCK = 8;
    constexpr int FRAGS_PER_WARP = 4;

    __shared__ float As[BM * BK];
    // Bs is a column-major BK x BN tile, represented over row-major W[n,k] as BN columns of BK contiguous values.
    __shared__ float Bs[BN * BK];
    __shared__ float Cs[WARPS_PER_BLOCK * FRAGS_PER_WARP * WM * WN];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int block_m = blockIdx.y * BM;
    const int block_n = blockIdx.x * BN;

    wmma::fragment<wmma::accumulator, WM, WN, BK, float> c_frag[FRAGS_PER_WARP];
    #pragma unroll
    for (int f = 0; f < FRAGS_PER_WARP; ++f) {
        wmma::fill_fragment(c_frag[f], 0.0f);
    }

    for (int tk = 0; tk < k; tk += BK) {
        for (int idx = tid; idx < BM * BK; idx += blockDim.x) {
            const int r = idx / BK;
            const int kk = idx - r * BK;
            const int gr = block_m + r;
            const int gk = tk + kk;
            const float v = (gr < m && gk < k) ? x[gr * k + gk] : 0.0f;
            As[idx] = wmma::__float_to_tf32(v);
        }
        for (int idx = tid; idx < BN * BK; idx += blockDim.x) {
            const int c = idx / BK;
            const int kk = idx - c * BK;
            const int gc = block_n + c;
            const int gk = tk + kk;
            const float v = (gc < n && gk < k) ? w[gc * k + gk] : 0.0f;
            Bs[c * BK + kk] = wmma::__float_to_tf32(v);
        }
        __syncthreads();

        #pragma unroll
        for (int f = 0; f < FRAGS_PER_WARP; ++f) {
            const int tile_id = warp_id + f * WARPS_PER_BLOCK;  // 0..31
            const int tile_m = tile_id >> 3;                    // 0..3
            const int tile_n = tile_id & 7;                     // 0..7

            wmma::fragment<wmma::matrix_a, WM, WN, BK, wmma::precision::tf32, wmma::row_major> a_frag;
            wmma::fragment<wmma::matrix_b, WM, WN, BK, wmma::precision::tf32, wmma::col_major> b_frag;
            const float* a_tile = As + tile_m * WM * BK;
            const float* b_tile = Bs + tile_n * WN * BK;
            wmma::load_matrix_sync(a_frag, a_tile, BK);
            wmma::load_matrix_sync(b_frag, b_tile, BK);
            wmma::mma_sync(c_frag[f], a_frag, b_frag, c_frag[f]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int f = 0; f < FRAGS_PER_WARP; ++f) {
        const int tile_id = warp_id + f * WARPS_PER_BLOCK;
        const int tile_m = tile_id >> 3;
        const int tile_n = tile_id & 7;
        const int tile_row = block_m + tile_m * WM;
        const int tile_col = block_n + tile_n * WN;

        if (b == nullptr && act == static_cast<int>(NeuGNLinearAct::None) &&
            tile_row + WM <= m && tile_col + WN <= n) {
            wmma::store_matrix_sync(y + tile_row * n + tile_col, c_frag[f], n, wmma::mem_row_major);
            continue;
        }

        float* c_tile = Cs + (warp_id * FRAGS_PER_WARP + f) * WM * WN;
        wmma::store_matrix_sync(c_tile, c_frag[f], WN, wmma::mem_row_major);
        __syncwarp();

        for (int idx = lane; idx < WM * WN; idx += 32) {
            const int rr = idx / WN;
            const int cc = idx - rr * WN;
            const int gr = tile_row + rr;
            const int gc = tile_col + cc;
            if (gr < m && gc < n) {
                const float v = c_tile[idx];
                y[gr * n + gc] = neugn_apply_linear_epilogue(v, b, gc, act);
            }
        }
    }

#endif
}



// Computes only the trailing output columns that do not fill a 128-column Tensor
// Core tile.  This is used by the v34 cp.async bias-split projection path for
// vocab sizes such as 317082: the full 128-column tiles are computed by the
// cp.async Tensor Core kernel, and this SIMT tail handles the final 26 columns.
__global__ void linear_simt_tail_cols_no_epilogue_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ y,
    int m,
    int k,
    int n,
    int col_begin)
{
    const int local_col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = col_begin + local_col;
    if (row >= m || col >= n) return;

    const float* x_row = x + row * k;
    const float* w_row = w + col * k;
    float acc = 0.0f;

    int t = 0;
    for (; t + 3 < k; t += 4) {
        acc = fmaf(x_row[t + 0], w_row[t + 0], acc);
        acc = fmaf(x_row[t + 1], w_row[t + 1], acc);
        acc = fmaf(x_row[t + 2], w_row[t + 2], acc);
        acc = fmaf(x_row[t + 3], w_row[t + 3], acc);
    }
    for (; t < k; ++t) acc = fmaf(x_row[t], w_row[t], acc);

    y[row * n + col] = acc;
}

static constexpr int NEUGN_CP_ASYNC_64x128_BM = 64;
static constexpr int NEUGN_CP_ASYNC_64x128_BN = 128;
static constexpr int NEUGN_CP_ASYNC_64x128_K_STAGE = 32;
static constexpr int NEUGN_CP_ASYNC_64x128_A_LD = NEUGN_CP_ASYNC_64x128_K_STAGE + 4;
static constexpr int NEUGN_CP_ASYNC_64x128_B_LD = NEUGN_CP_ASYNC_64x128_K_STAGE + 4;
static constexpr int NEUGN_CP_ASYNC_64x128_SMEM_BYTES =
    2 * (NEUGN_CP_ASYNC_64x128_BM * NEUGN_CP_ASYNC_64x128_A_LD +
         NEUGN_CP_ASYNC_64x128_BN * NEUGN_CP_ASYNC_64x128_B_LD) * static_cast<int>(sizeof(float));

static constexpr int NEUGN_CP_ASYNC_64x256_BM = 64;
static constexpr int NEUGN_CP_ASYNC_64x256_BN = 256;
static constexpr int NEUGN_CP_ASYNC_64x256_K_STAGE = 32;
static constexpr int NEUGN_CP_ASYNC_64x256_A_LD = NEUGN_CP_ASYNC_64x256_K_STAGE + 4;
static constexpr int NEUGN_CP_ASYNC_64x256_B_LD = NEUGN_CP_ASYNC_64x256_K_STAGE + 4;
static constexpr int NEUGN_CP_ASYNC_64x256_SMEM_BYTES =
    2 * (NEUGN_CP_ASYNC_64x256_BM * NEUGN_CP_ASYNC_64x256_A_LD +
         NEUGN_CP_ASYNC_64x256_BN * NEUGN_CP_ASYNC_64x256_B_LD) * static_cast<int>(sizeof(float));

static constexpr int NEUGN_CP_ASYNC_128x128_BM = 128;
static constexpr int NEUGN_CP_ASYNC_128x128_BN = 128;
static constexpr int NEUGN_CP_ASYNC_128x128_K_STAGE = 32;
static constexpr int NEUGN_CP_ASYNC_128x128_A_LD = NEUGN_CP_ASYNC_128x128_K_STAGE + 4;
static constexpr int NEUGN_CP_ASYNC_128x128_B_LD = NEUGN_CP_ASYNC_128x128_K_STAGE + 4;
static constexpr int NEUGN_CP_ASYNC_128x128_SMEM_BYTES =
    2 * (NEUGN_CP_ASYNC_128x128_BM * NEUGN_CP_ASYNC_128x128_A_LD +
         NEUGN_CP_ASYNC_128x128_BN * NEUGN_CP_ASYNC_128x128_B_LD) * static_cast<int>(sizeof(float));

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ void neugn_cp_async_16(void* smem_ptr, const void* gmem_ptr) {
    const unsigned smem_addr = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void neugn_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

__device__ __forceinline__ void neugn_cp_async_wait_all() {
    asm volatile("cp.async.wait_group 0;\n" ::);
}

template <int BM, int BN, int K_STAGE, int A_LD, int B_LD>
__device__ __forceinline__ void neugn_load_64x128_stage_cp_async(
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

    // A tile: row-major [BM, K_STAGE] with padded leading dimension A_LD.
    // Every copy is one aligned float4.  This fast path is launched only when
    // m/n/k are tile-aligned, so no per-copy boundary predicates are needed.
    for (int vec = tid; vec < BM * K_VEC4; vec += blockDim.x) {
        const int r = vec / K_VEC4;
        const int kk4 = vec - r * K_VEC4;
        void* dst = As + r * A_LD + kk4 * 4;
        const void* src = x + (block_m + r) * k + tk + kk4 * 4;
        neugn_cp_async_16(dst, src);
    }

    // B tile is W^T.  Original weight is row-major W[n,k], so B is logically
    // column-major [K_STAGE, BN], represented as BN columns of padded K_STAGE.
    for (int vec = tid; vec < BN * K_VEC4; vec += blockDim.x) {
        const int c = vec / K_VEC4;
        const int kk4 = vec - c * K_VEC4;
        void* dst = Bs + c * B_LD + kk4 * 4;
        const void* src = w + (block_n + c) * k + tk + kk4 * 4;
        neugn_cp_async_16(dst, src);
    }
}
#endif

// Pipelined 64x128 Tensor Core path for the dominant decoder GEMMs.
// Requirements are intentionally strict: no bias/activation and tile-aligned
// M/N/K.  Remainder and epilogue-heavy shapes keep using the stable WMMA paths.
//
// Main differences from linear_wmma_tf32_64x128_kernel:
//   * global -> shared uses cp.async float4 copies;
//   * two shared-memory stages alternate as a double buffer;
//   * each async stage loads K_STAGE=32, then computes four k=8 WMMA steps;
//   * shared leading dimensions are padded to reduce bank conflict pressure;
//   * shared storage is dynamic and opt-in so the 55KB tile can launch on SM80+.
__global__ __launch_bounds__(256) void linear_wmma_tf32_64x128_cp_async_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ y,
    int m, int k, int n)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BM = NEUGN_CP_ASYNC_64x128_BM;
    constexpr int BN = NEUGN_CP_ASYNC_64x128_BN;
    constexpr int K_STAGE = NEUGN_CP_ASYNC_64x128_K_STAGE;
    constexpr int BK = 8;
    constexpr int WM = 16;
    constexpr int WN = 16;
    constexpr int WARPS_PER_BLOCK = 8;
    constexpr int FRAGS_PER_WARP = 4;
    constexpr int A_LD = NEUGN_CP_ASYNC_64x128_A_LD;
    constexpr int B_LD = NEUGN_CP_ASYNC_64x128_B_LD;

    // v32 fix: use dynamic shared memory plus opt-in instead of >48KB static
    // shared memory.  The v31 static allocation was 55,296 bytes and could
    // launch with cudaErrorInvalidValue/InvalidArgument on devices whose default
    // per-block shared memory limit is 48KB.
    extern __shared__ __align__(16) unsigned char smem_raw[];
    float* smem = reinterpret_cast<float*>(smem_raw);
    float* As0 = smem;
    float* As1 = As0 + BM * A_LD;
    float* Bs0 = As1 + BM * A_LD;
    float* Bs1 = Bs0 + BN * B_LD;
    float* As[2] = {As0, As1};
    float* Bs[2] = {Bs0, Bs1};

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;

    const int block_m = blockIdx.y * BM;
    const int block_n = blockIdx.x * BN;

    wmma::fragment<wmma::accumulator, WM, WN, BK, float> c_frag[FRAGS_PER_WARP];
    #pragma unroll
    for (int f = 0; f < FRAGS_PER_WARP; ++f) {
        wmma::fill_fragment(c_frag[f], 0.0f);
    }

    // Stage 0 prefetch.
    neugn_load_64x128_stage_cp_async<BM, BN, K_STAGE, A_LD, B_LD>(
        x, w, As[0], Bs[0], block_m, block_n, 0, k);
    neugn_cp_async_commit();

    const int num_stages = k / K_STAGE;
    for (int stage_idx = 0; stage_idx < num_stages; ++stage_idx) {
        const int smem_stage = stage_idx & 1;
        const int next_stage = smem_stage ^ 1;
        const int next_tk = (stage_idx + 1) * K_STAGE;

        neugn_cp_async_wait_all();
        __syncthreads();

        if (stage_idx + 1 < num_stages) {
            neugn_load_64x128_stage_cp_async<BM, BN, K_STAGE, A_LD, B_LD>(
                x, w, As[next_stage], Bs[next_stage], block_m, block_n, next_tk, k);
            neugn_cp_async_commit();
        }

        #pragma unroll
        for (int kk = 0; kk < K_STAGE; kk += BK) {
            #pragma unroll
            for (int f = 0; f < FRAGS_PER_WARP; ++f) {
                const int tile_id = warp_id + f * WARPS_PER_BLOCK;  // 0..31
                const int tile_m = tile_id >> 3;                    // 0..3
                const int tile_n = tile_id & 7;                     // 0..7

                wmma::fragment<wmma::matrix_a, WM, WN, BK, wmma::precision::tf32, wmma::row_major> a_frag;
                wmma::fragment<wmma::matrix_b, WM, WN, BK, wmma::precision::tf32, wmma::col_major> b_frag;
                const float* a_tile = As[smem_stage] + tile_m * WM * A_LD + kk;
                const float* b_tile = Bs[smem_stage] + tile_n * WN * B_LD + kk;
                wmma::load_matrix_sync(a_frag, a_tile, A_LD);
                wmma::load_matrix_sync(b_frag, b_tile, B_LD);
                wmma::mma_sync(c_frag[f], a_frag, b_frag, c_frag[f]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int f = 0; f < FRAGS_PER_WARP; ++f) {
        const int tile_id = warp_id + f * WARPS_PER_BLOCK;
        const int tile_m = tile_id >> 3;
        const int tile_n = tile_id & 7;
        const int tile_row = block_m + tile_m * WM;
        const int tile_col = block_n + tile_n * WN;
        wmma::store_matrix_sync(y + tile_row * n + tile_col, c_frag[f], n, wmma::mem_row_major);
    }
#endif
}

// Wider-N pipelined Tensor Core path for the dominant decoder FFN GEMMs with
// broad output dimension (N=1536/3072 in the current NeuGN export).  Compared
// with the 64x128 cp.async kernel, this CTA computes twice as many output
// columns for the same 64 rows.  It reuses the A tile across 256 columns and
// halves the CTA count on wide-N shapes.  The tradeoff is higher dynamic shared
// memory (~90KB) and more accumulator fragments per warp, so the selector only
// routes fully tiled no-epilogue wide-N decoder GEMMs here.
__global__ __launch_bounds__(256) void linear_wmma_tf32_64x256_cp_async_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ y,
    int m, int k, int n)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BM = NEUGN_CP_ASYNC_64x256_BM;
    constexpr int BN = NEUGN_CP_ASYNC_64x256_BN;
    constexpr int K_STAGE = NEUGN_CP_ASYNC_64x256_K_STAGE;
    constexpr int BK = 8;
    constexpr int WM = 16;
    constexpr int WN = 16;
    constexpr int WARPS_PER_BLOCK = 8;
    constexpr int A_LD = NEUGN_CP_ASYNC_64x256_A_LD;
    constexpr int B_LD = NEUGN_CP_ASYNC_64x256_B_LD;

    extern __shared__ __align__(16) unsigned char smem_raw[];
    float* smem = reinterpret_cast<float*>(smem_raw);
    float* As0 = smem;
    float* As1 = As0 + BM * A_LD;
    float* Bs0 = As1 + BM * A_LD;
    float* Bs1 = Bs0 + BN * B_LD;
    float* As[2] = {As0, As1};
    float* Bs[2] = {Bs0, Bs1};

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;

    const int block_m = blockIdx.y * BM;
    const int block_n = blockIdx.x * BN;

    // 2x4 的 Warp 级网格映射
    const int warp_row = warp_id >> 2; // 0..1
    const int warp_col = warp_id & 3;  // 0..3

    wmma::fragment<wmma::accumulator, WM, WN, BK, float> c_frag[2][4];
    #pragma unroll
    for (int fr = 0; fr < 2; ++fr) {
        #pragma unroll
        for (int fc = 0; fc < 4; ++fc) {
            wmma::fill_fragment(c_frag[fr][fc], 0.0f);
        }
    }

    neugn_load_64x128_stage_cp_async<BM, BN, K_STAGE, A_LD, B_LD>(
        x, w, As[0], Bs[0], block_m, block_n, 0, k);
    neugn_cp_async_commit();

    const int num_stages = k / K_STAGE;
    for (int stage_idx = 0; stage_idx < num_stages; ++stage_idx) {
        const int smem_stage = stage_idx & 1;
        const int next_stage = smem_stage ^ 1;
        const int next_tk = (stage_idx + 1) * K_STAGE;

        neugn_cp_async_wait_all();
        __syncthreads();

        if (stage_idx + 1 < num_stages) {
            neugn_load_64x128_stage_cp_async<BM, BN, K_STAGE, A_LD, B_LD>(
                x, w, As[next_stage], Bs[next_stage], block_m, block_n, next_tk, k);
            neugn_cp_async_commit();
        }

        // ==========================================
        // 核心优化：寄存器级软件流水线 (Double Buffering)
        // ==========================================
        wmma::fragment<wmma::matrix_a, WM, WN, BK, wmma::precision::tf32, wmma::row_major> a_frag[2][2];
        wmma::fragment<wmma::matrix_b, WM, WN, BK, wmma::precision::tf32, wmma::col_major> b_frag[2][4];

        // Prologue: 预加载内层循环第 0 步的数据到寄存器
        #pragma unroll
        for (int fr = 0; fr < 2; ++fr) {
            const float* a_tile = As[smem_stage] + (warp_row * 2 + fr) * WM * A_LD;
            wmma::load_matrix_sync(a_frag[0][fr], a_tile, A_LD);
        }
        #pragma unroll
        for (int fc = 0; fc < 4; ++fc) {
            const float* b_tile = Bs[smem_stage] + (warp_col * 4 + fc) * WN * B_LD;
            wmma::load_matrix_sync(b_frag[0][fc], b_tile, B_LD);
        }

        constexpr int STEPS = K_STAGE / BK;

        // Main Loop: 计算第 N 步的同时，抓取第 N+1 步的数据
        #pragma unroll
        for (int step = 0; step < STEPS - 1; ++step) {
            const int compute_idx = step & 1;
            const int load_idx = (step + 1) & 1;
            const int next_kk = (step + 1) * BK;

            // 1. 异步预取下一步的数据 (隐藏 Shared Memory 访存延迟)
            #pragma unroll
            for (int fr = 0; fr < 2; ++fr) {
                const float* a_tile = As[smem_stage] + (warp_row * 2 + fr) * WM * A_LD + next_kk;
                wmma::load_matrix_sync(a_frag[load_idx][fr], a_tile, A_LD);
            }
            #pragma unroll
            for (int fc = 0; fc < 4; ++fc) {
                const float* b_tile = Bs[smem_stage] + (warp_col * 4 + fc) * WN * B_LD + next_kk;
                wmma::load_matrix_sync(b_frag[load_idx][fc], b_tile, B_LD);
            }

            // 2. 执行当前的乘加计算 (与加载指令无缝重叠)
            #pragma unroll
            for (int fr = 0; fr < 2; ++fr) {
                #pragma unroll
                for (int fc = 0; fc < 4; ++fc) {
                    wmma::mma_sync(c_frag[fr][fc], a_frag[compute_idx][fr], b_frag[compute_idx][fc], c_frag[fr][fc]);
                }
            }
        }

        // Epilogue: 计算最后一步 (无条件分支)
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

    // ==========================================
    // 回写优化：基础偏移量提取，化乘为加
    // ==========================================
    float* y_base = y + block_m * n + block_n;
    const int warp_row_offset = warp_row * 2 * WM * n;
    const int warp_col_offset = warp_col * 4 * WN;

    #pragma unroll
    for (int fr = 0; fr < 2; ++fr) {
        #pragma unroll
        for (int fc = 0; fc < 4; ++fc) {
            // 通过偏移量加法定位写入地址，降低指令发射压力
            const int offset = warp_row_offset + (fr * WM * n) + warp_col_offset + (fc * WN);
            wmma::store_matrix_sync(y_base + offset, c_frag[fr][fc], n, wmma::mem_row_major);
        }
    }
#endif
}

// Narrow-N pipelined Tensor Core path for N=512 decoder projections.  It uses a
// 128x128 CTA tile: the same output area as 64x256, but with twice the M rows
// and half the N columns.  This reduces CTA count vs 64x128 for n=512 shapes
// and reuses the B tile across 128 rows, targeting the measured bottlenecks
//   m=36864,k=512,n=512 and m=36864,k=1536,n=512.
// 辅助内联汇编宏，用于精确控制异步流水线
#include <mma.h>
using namespace nvcuda;

#define CP_ASYNC_COMMIT_GROUP() asm volatile("cp.async.commit_group;\n" ::)
#define CP_ASYNC_WAIT_GROUP(N) asm volatile("cp.async.wait_group %0;\n" :: "n"(N))
#define CP_ASYNC_WAIT_ALL() asm volatile("cp.async.wait_all;\n" ::)

// 深度优化的异步加载内联函数：利用 src_size 支持无分支的谓词加载与自动补零
__device__ __forceinline__ void cp_async_16B_zero(void* smem_ptr, const void* global_ptr, bool pred) {
    unsigned int smem_int;
    asm volatile(
        "{\n"
        "  .reg .u64 p;\n"
        "  cvta.to.shared.u64 p, %1;\n"
        "  cvt.u32.u64 %0, p;\n"
        "}\n" : "=r"(smem_int) : "l"(smem_ptr));
    
    // 如果 pred 为 false，拷贝大小为 0，硬件会自动往 smem 填充零
    int bytes = pred ? 16 : 0;
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(smem_int), "l"(global_ptr), "r"(bytes) : "memory"
    );
}

__global__ __launch_bounds__(256) void linear_wmma_tf32_128x128_cp_async_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ y,
    int m, int k, int n)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BM = 128;
    constexpr int BN = 128;
    constexpr int BK = 16;
    constexpr int WMMA_K = 8;
    constexpr int STAGES = 4; 

    // Padding 消除 Bank Conflict
    constexpr int PAD_A = 4; 
    constexpr int PAD_B = 4; 

    // 1. Thread Block Swizzling
    const int swizzle_group = 8;
    const int block_idx = blockIdx.x;
    const int group_idx = block_idx / swizzle_group;
    const int idx_in_group = block_idx % swizzle_group;
    
    const int block_m = (group_idx * swizzle_group + idx_in_group) % (m / BM) * BM;
    const int block_n = (group_idx * swizzle_group + idx_in_group) / (m / BM) * BN;

    // 2. 带有 Padding 的 Shared Memory
    __shared__ __align__(128) float smem_As[STAGES][BM][BK + PAD_A];
    __shared__ __align__(128) float smem_Bs[STAGES][BK][BN + PAD_B];

    // 初始化寄存器累加器
    wmma::fragment<wmma::accumulator, 16, 16, WMMA_K, float> c_frag[4][2];
    #pragma unroll
    for (int fr = 0; fr < 4; ++fr) {
        #pragma unroll
        for (int fc = 0; fc < 2; ++fc) {
            wmma::fill_fragment(c_frag[fr][fc], 0.0f);
        }
    }

    const int tid = threadIdx.x;
    const int warp_idx = tid / 32;

    // 预计算加载坐标
    const int a_load_row = tid / 2;
    const int a_load_col = (tid % 2) * 8;
    const int b_load_row = tid / 16;
    const int b_load_col = (tid % 16) * 8;

    // 安全指针映射：避免越界导致全局内存段错误 (Page Fault)
    const int safe_a_row = (block_m + a_load_row < m) ? (block_m + a_load_row) : 0;
    const int safe_b_col = (block_n + b_load_col < n) ? (block_n + b_load_col) : 0;
    
    const float* a_global_base = x + safe_a_row * k + a_load_col;
    const float* b_global_base = w + b_load_row * n + safe_b_col;

    // ==========================================
    // 阶段一：Prologue (预热流水线)
    // ==========================================
    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        int tk = s * BK;
        bool valid_A = (block_m + a_load_row < m) && (tk + a_load_col < k);
        bool valid_B = (tk + b_load_row < k) && (block_n + b_load_col < n);
        
        cp_async_16B_zero(&smem_As[s][a_load_row][a_load_col], a_global_base + tk, valid_A);
        cp_async_16B_zero(&smem_Bs[s][b_load_row][b_load_col], b_global_base + tk * n, valid_B);
        
        CP_ASYNC_COMMIT_GROUP();
    }

    // ==========================================
    // 阶段二：Mainloop (主循环)
    // ==========================================
    const int num_tiles = (k + BK - 1) / BK;
    int write_stage = STAGES - 1; 
    int read_stage = 0;

    for (int tile = 0; tile < num_tiles; ++tile) {
        // 1. 无分支异步预取
        if (tile + STAGES - 1 < num_tiles) {
            int next_tk = (tile + STAGES - 1) * BK;
            bool valid_A = (block_m + a_load_row < m) && (next_tk + a_load_col < k);
            bool valid_B = (next_tk + b_load_row < k) && (block_n + b_load_col < n);
            
            cp_async_16B_zero(&smem_As[write_stage][a_load_row][a_load_col], a_global_base + next_tk, valid_A);
            cp_async_16B_zero(&smem_Bs[write_stage][b_load_row][b_load_col], b_global_base + next_tk * n, valid_B);
            
            CP_ASYNC_COMMIT_GROUP();
        }

        // 2. 阻塞并同步
        CP_ASYNC_WAIT_GROUP(STAGES - 2);
        __syncthreads();

        // 3. Tensor Core 矩阵乘
        #pragma unroll
        for (int step = 0; step < BK; step += WMMA_K) {
            wmma::fragment<wmma::matrix_a, 16, 16, WMMA_K, wmma::precision::tf32, wmma::row_major> a_frag[4];
            wmma::fragment<wmma::matrix_b, 16, 16, WMMA_K, wmma::precision::tf32, wmma::row_major> b_frag[2];

            // 带 Padding Stride 的加载 (极大降低 Bank Conflict)
            #pragma unroll
            for (int fr = 0; fr < 4; ++fr) {
                int smem_a_row = (warp_idx / 4) * 64 + fr * 16; 
                wmma::load_matrix_sync(a_frag[fr], &smem_As[read_stage][smem_a_row][step], BK + PAD_A);
            }

            #pragma unroll
            for (int fc = 0; fc < 2; ++fc) {
                int smem_b_col = (warp_idx % 4) * 32 + fc * 16;
                wmma::load_matrix_sync(b_frag[fc], &smem_Bs[read_stage][step][smem_b_col], BN + PAD_B);
            }

            // 执行张量计算
            #pragma unroll
            for (int fr = 0; fr < 4; ++fr) {
                #pragma unroll
                for (int fc = 0; fc < 2; ++fc) {
                    wmma::mma_sync(c_frag[fr][fc], a_frag[fr], b_frag[fc], c_frag[fr][fc]);
                }
            }
        }

        // 4. 利用位运算提速阶段翻转 (仅限 STAGES 是 2 的次幂)
        read_stage = (read_stage + 1) & (STAGES - 1);
        write_stage = (write_stage + 1) & (STAGES - 1);
    }

    CP_ASYNC_WAIT_ALL();
    __syncthreads();

    // ==========================================
    // 阶段三：Epilogue (回写全局内存)
    // ==========================================
    #pragma unroll
    for (int fr = 0; fr < 4; ++fr) {
        #pragma unroll
        for (int fc = 0; fc < 2; ++fc) {
            int global_row = block_m + (warp_idx / 4) * 64 + fr * 16;
            int global_col = block_n + (warp_idx % 4) * 32 + fc * 16;
            
            if (global_row < m && global_col < n) {
                float* y_ptr = y + global_row * n + global_col;
                wmma::store_matrix_sync(y_ptr, c_frag[fr][fc], n, wmma::mem_row_major);
            }
        }
    }
#endif
}

// Wider-N Tensor Core path for large-M, K-small NeuGN GEMMs such as
// [50176,128] x [384/512,128]^T.  It keeps the same M tile as the stable
// 32x64 kernel but computes twice as many output columns per CTA, reducing
// CTA scheduling overhead and reusing the A tile across 128 output columns.
__global__ __launch_bounds__(256) void linear_wmma_tf32_32x128_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ y,
    int m, int k, int n, int act)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BM = 32;
    constexpr int BN = 128;
    constexpr int BK = 16;       // 增大至 16，提升算术强度
    constexpr int WMMA_K = 8;
    constexpr int WM = 16;
    constexpr int WN = 16;
    constexpr int WARPS_PER_BLOCK = 8;
    constexpr int FRAGS_PER_WARP = 2;
    constexpr int APAD = 4;      // 消除 Bank Conflicts
    constexpr int BPAD = 4;

    // 联合体复用 Shared Memory
    union SharedMem {
        struct {
            float As[2][BM * (BK + APAD)];
            float Bs[2][BN * (BK + BPAD)];
        } ab;
        float Cs[WARPS_PER_BLOCK * FRAGS_PER_WARP * WM * WN];
    };
    __shared__ SharedMem smem;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    
    // 采用 1x2 的 Warp 级网格映射 
    // (warp_m: 0..1, warp_n: 0..3) -> 覆盖 2x8=16 个 Tile
    const int warp_m = warp_id >> 2; 
    const int warp_n = warp_id & 3;  

    const int block_m = blockIdx.y * BM;
    const int block_n = blockIdx.x * BN;

    // A 加载的映射 (128 个线程参与)
    const bool load_a = tid < 128;
    const int a_row = tid >> 2;
    const int a_col = (tid & 3) << 2;
    const int gr_a = block_m + a_row;

    wmma::fragment<wmma::accumulator, WM, WN, WMMA_K, float> c_frag[FRAGS_PER_WARP];
    #pragma unroll
    for (int f = 0; f < FRAGS_PER_WARP; ++f) {
        wmma::fill_fragment(c_frag[f], 0.0f);
    }

    int stage = 0;

    // ==========================================
    // 软件流水线：Prologue (预取第 0 个 Tile)
    // ==========================================
    if (0 < k) {
        if (load_a) {
            float4 vA = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (gr_a < m) {
                if (a_col + 3 < k) {
                    if ((reinterpret_cast<uintptr_t>(&x[gr_a * k + a_col]) & 15) == 0) {
                        vA = *reinterpret_cast<const float4*>(&x[gr_a * k + a_col]);
                    } else {
                        vA.x = x[gr_a * k + a_col]; vA.y = x[gr_a * k + a_col + 1];
                        vA.z = x[gr_a * k + a_col + 2]; vA.w = x[gr_a * k + a_col + 3];
                    }
                } else {
                    if (a_col < k) vA.x = x[gr_a * k + a_col];
                    if (a_col + 1 < k) vA.y = x[gr_a * k + a_col + 1];
                    if (a_col + 2 < k) vA.z = x[gr_a * k + a_col + 2];
                }
            }
            smem.ab.As[0][a_row * (BK + APAD) + a_col + 0] = wmma::__float_to_tf32(vA.x);
            smem.ab.As[0][a_row * (BK + APAD) + a_col + 1] = wmma::__float_to_tf32(vA.y);
            smem.ab.As[0][a_row * (BK + APAD) + a_col + 2] = wmma::__float_to_tf32(vA.z);
            smem.ab.As[0][a_row * (BK + APAD) + a_col + 3] = wmma::__float_to_tf32(vA.w);
        }
        
        // B 矩阵需要 512 次 float4 加载，每个线程执行 2 次
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            int idx = tid + i * 256;
            int b_row = idx >> 2;
            int b_col = (idx & 3) << 2;
            int gc_b = block_n + b_row;
            float4 vB = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (gc_b < n) {
                if (b_col + 3 < k) {
                    if ((reinterpret_cast<uintptr_t>(&w[gc_b * k + b_col]) & 15) == 0) {
                        vB = *reinterpret_cast<const float4*>(&w[gc_b * k + b_col]);
                    } else {
                        vB.x = w[gc_b * k + b_col]; vB.y = w[gc_b * k + b_col + 1];
                        vB.z = w[gc_b * k + b_col + 2]; vB.w = w[gc_b * k + b_col + 3];
                    }
                } else {
                    if (b_col < k) vB.x = w[gc_b * k + b_col];
                    if (b_col + 1 < k) vB.y = w[gc_b * k + b_col + 1];
                    if (b_col + 2 < k) vB.z = w[gc_b * k + b_col + 2];
                }
            }
            smem.ab.Bs[0][b_row * (BK + BPAD) + b_col + 0] = wmma::__float_to_tf32(vB.x);
            smem.ab.Bs[0][b_row * (BK + BPAD) + b_col + 1] = wmma::__float_to_tf32(vB.y);
            smem.ab.Bs[0][b_row * (BK + BPAD) + b_col + 2] = wmma::__float_to_tf32(vB.z);
            smem.ab.Bs[0][b_row * (BK + BPAD) + b_col + 3] = wmma::__float_to_tf32(vB.w);
        }
    }
    __syncthreads();

    // ==========================================
    // 软件流水线：Main Loop
    // ==========================================
    for (int tk = 0; tk < k; tk += BK) {
        int next_tk = tk + BK;
        float4 vA = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 vB[2] = { make_float4(0.0f, 0.0f, 0.0f, 0.0f), make_float4(0.0f, 0.0f, 0.0f, 0.0f) };

        // 1. 异步预取全局内存到寄存器
        if (next_tk < k) {
            if (load_a) {
                int gk = next_tk + a_col;
                if (gr_a < m) {
                    if (gk + 3 < k) {
                        if ((reinterpret_cast<uintptr_t>(&x[gr_a * k + gk]) & 15) == 0) {
                            vA = *reinterpret_cast<const float4*>(&x[gr_a * k + gk]);
                        } else {
                            vA.x = x[gr_a * k + gk]; vA.y = x[gr_a * k + gk + 1];
                            vA.z = x[gr_a * k + gk + 2]; vA.w = x[gr_a * k + gk + 3];
                        }
                    } else {
                        if (gk < k) vA.x = x[gr_a * k + gk];
                        if (gk + 1 < k) vA.y = x[gr_a * k + gk + 1];
                        if (gk + 2 < k) vA.z = x[gr_a * k + gk + 2];
                    }
                }
            }
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                int idx = tid + i * 256;
                int b_row = idx >> 2;
                int b_col = (idx & 3) << 2;
                int gc_b = block_n + b_row;
                int gk = next_tk + b_col;
                if (gc_b < n) {
                    if (gk + 3 < k) {
                        if ((reinterpret_cast<uintptr_t>(&w[gc_b * k + gk]) & 15) == 0) {
                            vB[i] = *reinterpret_cast<const float4*>(&w[gc_b * k + gk]);
                        } else {
                            vB[i].x = w[gc_b * k + gk]; vB[i].y = w[gc_b * k + gk + 1];
                            vB[i].z = w[gc_b * k + gk + 2]; vB[i].w = w[gc_b * k + gk + 3];
                        }
                    } else {
                        if (gk < k) vB[i].x = w[gc_b * k + gk];
                        if (gk + 1 < k) vB[i].y = w[gc_b * k + gk + 1];
                        if (gk + 2 < k) vB[i].z = w[gc_b * k + gk + 2];
                    }
                }
            }
        }

        // 2. 利用 Shared Memory 中已就绪的当前 Tile 进行计算
        #pragma unroll
        for (int step = 0; step < BK; step += WMMA_K) {
            wmma::fragment<wmma::matrix_a, WM, WN, WMMA_K, wmma::precision::tf32, wmma::row_major> a_frag;
            wmma::fragment<wmma::matrix_b, WM, WN, WMMA_K, wmma::precision::tf32, wmma::col_major> b_frag[FRAGS_PER_WARP];
            
            // 每个 Warp 仅需加载 1 个 A 片段
            const float* a_tile = smem.ab.As[stage] + warp_m * WM * (BK + APAD) + step;
            wmma::load_matrix_sync(a_frag, a_tile, BK + APAD);
            
            // 外积复用 A 片段
            #pragma unroll
            for (int fc = 0; fc < FRAGS_PER_WARP; ++fc) {
                const float* b_tile = smem.ab.Bs[stage] + (warp_n * 2 + fc) * WN * (BK + BPAD) + step;
                wmma::load_matrix_sync(b_frag[fc], b_tile, BK + BPAD);
                wmma::mma_sync(c_frag[fc], a_frag, b_frag[fc], c_frag[fc]);
            }
        }

        stage ^= 1; 

        // 3. 将预取的数据写入下一轮 Shared Memory
        if (next_tk < k) {
            if (load_a) {
                smem.ab.As[stage][a_row * (BK + APAD) + a_col + 0] = wmma::__float_to_tf32(vA.x);
                smem.ab.As[stage][a_row * (BK + APAD) + a_col + 1] = wmma::__float_to_tf32(vA.y);
                smem.ab.As[stage][a_row * (BK + APAD) + a_col + 2] = wmma::__float_to_tf32(vA.z);
                smem.ab.As[stage][a_row * (BK + APAD) + a_col + 3] = wmma::__float_to_tf32(vA.w);
            }
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                int idx = tid + i * 256;
                int b_row = idx >> 2;
                int b_col = (idx & 3) << 2;
                smem.ab.Bs[stage][b_row * (BK + BPAD) + b_col + 0] = wmma::__float_to_tf32(vB[i].x);
                smem.ab.Bs[stage][b_row * (BK + BPAD) + b_col + 1] = wmma::__float_to_tf32(vB[i].y);
                smem.ab.Bs[stage][b_row * (BK + BPAD) + b_col + 2] = wmma::__float_to_tf32(vB[i].z);
                smem.ab.Bs[stage][b_row * (BK + BPAD) + b_col + 3] = wmma::__float_to_tf32(vB[i].w);
            }
        }
        __syncthreads();
    }

    // ==========================================
    // Epilogue (收尾处理)
    // ==========================================
    #pragma unroll
    for (int fc = 0; fc < FRAGS_PER_WARP; ++fc) {
        const int tile_row = block_m + warp_m * WM;
        const int tile_col = block_n + (warp_n * 2 + fc) * WN;

        if (b == nullptr && act == static_cast<int>(NeuGNLinearAct::None) &&
            tile_row + WM <= m && tile_col + WN <= n) {
            wmma::store_matrix_sync(y + tile_row * n + tile_col, c_frag[fc], n, wmma::mem_row_major);
            continue;
        }

        // 复用 Shared Memory 进行标量转换
        float* c_tile = smem.Cs + (warp_id * FRAGS_PER_WARP + fc) * WM * WN;
        wmma::store_matrix_sync(c_tile, c_frag[fc], WN, wmma::mem_row_major);
        __syncwarp();

        for (int idx = lane; idx < WM * WN; idx += 32) {
            const int rr = idx / WN;
            const int cc = idx - rr * WN;
            const int gr = tile_row + rr;
            const int gc = tile_col + cc;
            if (gr < m && gc < n) {
                float v = c_tile[idx];
                y[gr * n + gc] = neugn_apply_linear_epilogue(v, b, gc, act);
            }
        }
    }
#endif
}

__global__ void linear_simt_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ y,
    int m, int k, int n, int act)
{
    // 引入 16x16 Shared Memory Tiling 消除全局内存随机读写
    constexpr int TILE = 16;
    __shared__ float Xs[TILE][TILE];
    __shared__ float Ws[TILE][TILE];

    const int row = blockIdx.y * TILE + threadIdx.y;
    const int col = blockIdx.x * TILE + threadIdx.x;

    // 使用线性线程 ID 强制保证 Global Memory 加载阶段的合并访存
    const int tid = threadIdx.y * TILE + threadIdx.x;
    const int load_y = tid / TILE;
    const int load_x = tid % TILE;

    float acc = 0.0f;

    for (int t = 0; t < k; t += TILE) {
        int x_r = blockIdx.y * TILE + load_y;
        int x_c = t + load_x;
        Xs[load_y][load_x] = (x_r < m && x_c < k) ? x[x_r * k + x_c] : 0.0f;

        int w_r = blockIdx.x * TILE + load_y; 
        int w_c = t + load_x;                 
        Ws[load_y][load_x] = (w_r < n && w_c < k) ? w[w_r * k + w_c] : 0.0f;

        __syncthreads();

        // 寄存器级循环展开点积
        #pragma unroll
        for (int i = 0; i < TILE; ++i) {
            acc = fmaf(Xs[threadIdx.y][i], Ws[threadIdx.x][i], acc);
        }
        __syncthreads();
    }

    if (row < m && col < n) {
        y[row * n + col] = neugn_apply_linear_epilogue(acc, b, col, act);
    }
}
__global__ __launch_bounds__(256) void linear_gemv_rows_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ y,
    int m, int k, int n, int act)
{
    constexpr int WARPS_PER_BLOCK = 8;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int out_idx = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    const int total = m * n;
    if (out_idx >= total) return;

    const int row = out_idx / n;
    const int col = out_idx - row * n;
    const float* x_row = x + row * k;
    const float* w_row = w + col * k;

    float local = 0.0f;
    for (int t = lane; t < k; t += 32) {
        local = fmaf(x_row[t], w_row[t], local);
    }

    const float acc = warp_reduce_sum(local);
    if (lane == 0) {
        y[row * n + col] = neugn_apply_linear_epilogue(acc, b, col, act);
    }
}

// Llama-style low-latency GEMV for decoder-like shapes: one warp computes one output
// dot product. The vec4 variant reduces loop trip count and improves memory coalescing
// when K and row starts are 16-byte aligned, which is true for NeuGN's common K=128/512.
__global__ __launch_bounds__(256) void linear_gemv_rows_vec4_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ y,
    int m, int k, int n, int act)
{
    constexpr int WARPS_PER_BLOCK = 8;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int out_idx = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    const int total = m * n;
    if (out_idx >= total) return;

    const int row = out_idx / n;
    const int col = out_idx - row * n;
    const int k4 = k >> 2;

    const float4* __restrict__ x4 = reinterpret_cast<const float4*>(x + row * k);
    const float4* __restrict__ w4 = reinterpret_cast<const float4*>(w + col * k);

    float local = 0.0f;
    for (int t = lane; t < k4; t += 32) {
        const float4 xv = x4[t];
        const float4 wv = w4[t];
        local = fmaf(xv.x, wv.x, local);
        local = fmaf(xv.y, wv.y, local);
        local = fmaf(xv.z, wv.z, local);
        local = fmaf(xv.w, wv.w, local);
    }

    const float acc = warp_reduce_sum(local);
    if (lane == 0) {
        y[row * n + col] = neugn_apply_linear_epilogue(acc, b, col, act);
    }
}
static cublasStatus_t linear_gemm_tf32(cublasHandle_t handle, const float* x, const float* w, float* y, int m, int k, int n, cudaStream_t s) {
    float alpha = 1.0f, beta = 0.0f;
    cublasSetStream(handle, s);

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 11000)
    cublasStatus_t st = cublasGemmEx(
        handle,
        CUBLAS_OP_T, CUBLAS_OP_N,
        n, m, k,
        &alpha,
        w, CUDA_R_32F, k,
        x, CUDA_R_32F, k,
        &beta,
        y, CUDA_R_32F, n,
        CUBLAS_COMPUTE_32F_FAST_TF32,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (st == CUBLAS_STATUS_SUCCESS) return st;
#endif

    return cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k, &alpha, w, k, x, k, &beta, y, n);
}

static bool neugn_current_device_supports_tf32_wmma() {
    // This function is on the hot path of launch_linear_cuda(Auto).  Do not call
    // cudaGetDevice()/cudaGetDeviceProperties() after the first query: CUDA event
    // timing includes device-idle gaps caused by host-side dispatch overhead.
    // EGSM sets the CUDA device once during startup, so process-local caching is
    // the right tradeoff here.
    static int cached_support = -1;
    if (cached_support >= 0) {
        return cached_support != 0;
    }

    int device = 0;
    cudaError_t st = cudaGetDevice(&device);
    if (st != cudaSuccess) {
        cached_support = 0;
        return false;
    }

    cudaDeviceProp prop{};
    st = cudaGetDeviceProperties(&prop, device);
    if (st != cudaSuccess) {
        cached_support = 0;
        return false;
    }

    cached_support = (prop.major >= 8) ? 1 : 0;
    return cached_support != 0;
}


static thread_local NeuGNLinearKernelKind g_neugn_last_linear_kernel_kind = NeuGNLinearKernelKind::Auto;

NeuGNLinearKernelKind neugn_last_linear_cuda_kernel() {
    return g_neugn_last_linear_kernel_kind;
}

static bool neugn_linear_autotune_enabled() {
    static int cached = -1;
    if (cached >= 0) return cached != 0;
    const char* env = std::getenv("NEUGN_LINEAR_AUTOTUNE");
    if (!env) {
        cached = 0;  // production default: no runtime autotune overhead. Set NEUGN_LINEAR_AUTOTUNE=1 to benchmark/select per shape.
    } else {
        std::string v(env);
        cached = !(v == "0" || v == "false" || v == "FALSE" || v == "off" || v == "OFF") ? 1 : 0;
    }
    return cached != 0;
}

struct NeuGNLinearTuneKey {
    int m;
    int k;
    int n;
    int act;
    int has_bias;

    bool operator==(const NeuGNLinearTuneKey& other) const {
        return m == other.m && k == other.k && n == other.n && act == other.act && has_bias == other.has_bias;
    }
};

struct NeuGNLinearTuneKeyHash {
    size_t operator()(const NeuGNLinearTuneKey& key) const {
        uint64_t h = 1469598103934665603ull;
        auto mix = [&](uint64_t v) {
            h ^= v;
            h *= 1099511628211ull;
        };
        mix(static_cast<uint32_t>(key.m));
        mix(static_cast<uint32_t>(key.k));
        mix(static_cast<uint32_t>(key.n));
        mix(static_cast<uint32_t>(key.act));
        mix(static_cast<uint32_t>(key.has_bias));
        return static_cast<size_t>(h);
    }
};

static std::mutex g_neugn_linear_tune_mutex;
static std::unordered_map<NeuGNLinearTuneKey, NeuGNLinearKernelKind, NeuGNLinearTuneKeyHash> g_neugn_linear_tune_cache;

static bool neugn_cp_async_64x128_launch_supported() {
    static int cached = -1;
    if (cached >= 0) return cached != 0;

    int dev = 0;
    cudaError_t st = cudaGetDevice(&dev);
    if (st != cudaSuccess) {
        cached = 0;
        return false;
    }

    int max_optin_smem = 0;
    st = cudaDeviceGetAttribute(&max_optin_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    if (st != cudaSuccess || max_optin_smem < NEUGN_CP_ASYNC_64x128_SMEM_BYTES) {
        cached = 0;
        return false;
    }

    st = cudaFuncSetAttribute(
        linear_wmma_tf32_64x128_cp_async_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        NEUGN_CP_ASYNC_64x128_SMEM_BYTES);
    cached = (st == cudaSuccess) ? 1 : 0;
    if (st != cudaSuccess) {
        // Clear the sticky runtime error so the caller can safely fall back to a
        // stable WMMA path rather than surfacing the failure at an unrelated kernel.
        cudaGetLastError();
    }
    return cached != 0;
}


static bool neugn_cp_async_64x256_launch_supported() {
    static int cached = -1;
    if (cached >= 0) return cached != 0;

    int dev = 0;
    cudaError_t st = cudaGetDevice(&dev);
    if (st != cudaSuccess) {
        cached = 0;
        return false;
    }

    int max_optin_smem = 0;
    st = cudaDeviceGetAttribute(&max_optin_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    if (st != cudaSuccess || max_optin_smem < NEUGN_CP_ASYNC_64x256_SMEM_BYTES) {
        cached = 0;
        return false;
    }

    st = cudaFuncSetAttribute(
        linear_wmma_tf32_64x256_cp_async_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        NEUGN_CP_ASYNC_64x256_SMEM_BYTES);
    cached = (st == cudaSuccess) ? 1 : 0;
    if (st != cudaSuccess) cudaGetLastError();
    return cached != 0;
}


static bool neugn_cp_async_128x128_launch_supported() {
    static int cached = -1;
    if (cached >= 0) return cached != 0;

    int dev = 0;
    cudaError_t st = cudaGetDevice(&dev);
    if (st != cudaSuccess) {
        cached = 0;
        return false;
    }

    int max_optin_smem = 0;
    st = cudaDeviceGetAttribute(&max_optin_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    if (st != cudaSuccess || max_optin_smem < NEUGN_CP_ASYNC_128x128_SMEM_BYTES) {
        cached = 0;
        return false;
    }

    st = cudaFuncSetAttribute(
        linear_wmma_tf32_128x128_cp_async_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        NEUGN_CP_ASYNC_128x128_SMEM_BYTES);
    cached = (st == cudaSuccess) ? 1 : 0;
    if (st != cudaSuccess) cudaGetLastError();
    return cached != 0;
}

static NeuGNLinearKernelKind neugn_static_select_linear_cuda_kernel_ex(int m, int k, int n, int act_i, bool has_bias) {
    if (m <= 0 || k <= 0 || n <= 0) return NeuGNLinearKernelKind::Auto;

    // Strict --no-cublas policy: no BLAS host API is allowed here.
    // The selector below only dispatches custom CUDA kernels.
    if (m == 1 && k <= 256 && n <= 1024) {
        return NeuGNLinearKernelKind::GemvRows;
    }

    const bool sm80 = neugn_current_device_supports_tf32_wmma();
    if (!sm80) return NeuGNLinearKernelKind::Simt;

    // v35 optimization: wide-N decoder FFN GEMMs use a 64x256 cp.async
    // Tensor Core tile.  It halves CTA count vs 64x128 and reuses the same A
    // tile across 256 output columns.  The shape guard avoids narrow-N/down
    // projection cases where the larger tile's shared-memory/register pressure
    // can reduce occupancy.
    if (!has_bias && act_i == static_cast<int>(NeuGNLinearAct::None) &&
        m >= 4096 && n >= 1536 && k >= 256 &&
        (m % 64) == 0 && (n % 256) == 0 && (k % 32) == 0 &&
        neugn_cp_async_64x256_launch_supported()) {
        return NeuGNLinearKernelKind::WmmaTf32_64x256_CpAsync;
    }

    // v37 optimization: dominant narrow-N decoder projections (N=512) use a
    // 128x128 cp.async Tensor Core tile.  It computes the same output area as
    // 64x256, but shaped for narrow output: fewer CTAs than 64x128 and better
    // B-tile reuse across twice as many M rows.
    if (!has_bias && act_i == static_cast<int>(NeuGNLinearAct::None) &&
        m >= 4096 && n == 512 && k >= 256 &&
        (m % 128) == 0 && (n % 128) == 0 && (k % 32) == 0 &&
        neugn_cp_async_128x128_launch_supported()) {
        return NeuGNLinearKernelKind::WmmaTf32_128x128_CpAsync;
    }

    // v31 optimization: dominant no-bias/no-activation decoder GEMMs use a
    // cp.async double-buffered 64x128 Tensor Core fast path.  The fast path is
    // deliberately restricted to fully tiled shapes; boundary/remainder chunks
    // keep using the stable WMMA kernels.
    if (!has_bias && act_i == static_cast<int>(NeuGNLinearAct::None) &&
        m >= 4096 && n >= 512 && k >= 256 &&
        (m % 64) == 0 && (n % 128) == 0 && (k % 32) == 0 &&
        neugn_cp_async_64x128_launch_supported()) {
        return NeuGNLinearKernelKind::WmmaTf32_64x128_CpAsync;
    }

    // v34 optimization: for the dominant full-vocab projection chunks
    // (e.g. m=512,k=512,n=317082,bias-only), compute all full 128-column tiles
    // with the cp.async Tensor Core kernel, handle only the final narrow N-tail
    // with SIMT, then add the row bias once.  This keeps the fast cp.async path
    // useful even when vocab_size is not divisible by 128.
    if (has_bias && act_i == static_cast<int>(NeuGNLinearAct::None) &&
        n >= 4096 && m >= 64 && k >= 256 &&
        (m % 64) == 0 && (k % 32) == 0 && (n / 128) > 0 &&
        neugn_cp_async_64x128_launch_supported()) {
        return NeuGNLinearKernelKind::WmmaTf32_64x128_CpAsync_BiasSplit;
    }

    // v30 optimization #1: full-vocab output projection is bias-only and large-N.
    // The old in-kernel WMMA epilogue stores accumulator fragments to shared memory
    // and lets one warp scalar-apply bias.  For N ~= data-graph vocabulary size this
    // epilogue is a measurable bottleneck.  Use Tensor Core GEMM's direct global
    // store path, then launch a simple CUDA-core row-bias epilogue.
    if (has_bias && act_i == static_cast<int>(NeuGNLinearAct::None) &&
        n >= 4096 && m >= 64 && k >= 256) {
        return NeuGNLinearKernelKind::WmmaTf32_64x128_BiasSplit;
    }

    // v30 optimization #2: activation epilogues are scalar-heavy.  On the measured
    // NeuGN shapes (e.g. GELU m=512,n=512), the larger 64x128 CTA regresses because
    // each warp owns four fragments and then scalar-walks a larger epilogue.  Keep
    // those epilogue-heavy shapes on the legacy 32x64 path until a dedicated fused
    // epilogue kernel exists.
    if (act_i != static_cast<int>(NeuGNLinearAct::None) && n <= 1024) {
        return NeuGNLinearKernelKind::WmmaTf32;
    }

    // v30 optimization #3: the profile showed the 64x128 tile is not better for
    // the large-K, narrow-N decoder down-projection at full chunk rows.  Route the
    // dominant m=36864,k=1536,n=512 class back to 32x64; keep remainder chunks on
    // 64x128 where it was faster.
    if (!has_bias && act_i == static_cast<int>(NeuGNLinearAct::None) &&
        m >= 32768 && k >= 1024 && n <= 512) {
        return NeuGNLinearKernelKind::WmmaTf32;
    }

    // Main v29/v30 path: large batched decoder GEMMs use the 64x128 CTA Tensor
    // Core kernel by default.
    if (m >= 512 && n >= 512 && k >= 256) {
        return NeuGNLinearKernelKind::WmmaTf32_64x128_Tuned;
    }

    // Large-M, small-K projection path kept for encoder/input-projection shapes.
    if (m >= 256 && k <= 256 && n >= 256) {
        return NeuGNLinearKernelKind::WmmaTf32_32x128;
    }

    if (k >= 8 && n >= 16) {
        return NeuGNLinearKernelKind::WmmaTf32;
    }
    return NeuGNLinearKernelKind::Simt;
}

static NeuGNLinearKernelKind neugn_static_select_linear_cuda_kernel(int m, int k, int n) {
    return neugn_static_select_linear_cuda_kernel_ex(
        m, k, n, static_cast<int>(NeuGNLinearAct::None), false);
}

static void neugn_launch_linear_kernel_kind(
    NeuGNLinearKernelKind kernel_kind,
    const float* x,
    const float* w,
    const float* b,
    float* y,
    int m,
    int k,
    int n,
    int act_i,
    cudaStream_t s)
{
    if (kernel_kind == NeuGNLinearKernelKind::WmmaTf32_64x128_CpAsync_BiasSplit) {
        const int n_full = (n / 128) * 128;
        if (!neugn_cp_async_64x128_launch_supported() || n_full <= 0 || (m % 64) != 0 || (k % 32) != 0) {
            dim3 grid(ceil_div(n, 128), ceil_div(m, 64));
            linear_wmma_tf32_64x128_kernel<<<grid, 256, 0, s>>>(
                x, w, nullptr, y, m, k, n, static_cast<int>(NeuGNLinearAct::None));
            if (b) launch_add_row_vector_inplace(y, b, m, n, s);
            return;
        }

        // Full 128-column tiles: cp.async Tensor Core GEMM, no bias/activation.
        dim3 full_grid(n_full / 128, m / 64);
        linear_wmma_tf32_64x128_cp_async_kernel<<<
            full_grid, 256, NEUGN_CP_ASYNC_64x128_SMEM_BYTES, s>>>(x, w, y, m, k, n);

        // Narrow tail columns, usually only vocab_size % 128 columns.  Keep this
        // separate so the hot full-tile path has no boundary predicates.
        if (n_full < n) {
            dim3 block(16, 16);
            dim3 tail_grid(ceil_div(n - n_full, block.x), ceil_div(m, block.y));
            linear_simt_tail_cols_no_epilogue_kernel<<<tail_grid, block, 0, s>>>(
                x, w, y, m, k, n, n_full);
        }
        if (b) launch_add_row_vector_inplace(y, b, m, n, s);
        return;
    }

    if (kernel_kind == NeuGNLinearKernelKind::WmmaTf32_128x128_CpAsync) {
        if (!neugn_cp_async_128x128_launch_supported()) {
            dim3 grid(ceil_div(n, 128), ceil_div(m, 64));
            linear_wmma_tf32_64x128_cp_async_kernel<<<
                grid, 256, NEUGN_CP_ASYNC_64x128_SMEM_BYTES, s>>>(x, w, y, m, k, n);
            return;
        }
        dim3 grid(n / 128, m / 128);
        linear_wmma_tf32_128x128_cp_async_kernel<<<
            grid, 256, NEUGN_CP_ASYNC_128x128_SMEM_BYTES, s>>>(x, w, y, m, k, n);
        return;
    }

    if (kernel_kind == NeuGNLinearKernelKind::WmmaTf32_64x256_CpAsync) {
        if (!neugn_cp_async_64x256_launch_supported()) {
            dim3 grid(ceil_div(n, 128), ceil_div(m, 64));
            linear_wmma_tf32_64x128_cp_async_kernel<<<
                grid, 256, NEUGN_CP_ASYNC_64x128_SMEM_BYTES, s>>>(x, w, y, m, k, n);
            return;
        }
        dim3 grid(n / 256, m / 64);
        linear_wmma_tf32_64x256_cp_async_kernel<<<
            grid, 256, NEUGN_CP_ASYNC_64x256_SMEM_BYTES, s>>>(x, w, y, m, k, n);
        return;
    }

    if (kernel_kind == NeuGNLinearKernelKind::WmmaTf32_64x128_CpAsync) {
        if (!neugn_cp_async_64x128_launch_supported()) {
            dim3 grid(ceil_div(n, 128), ceil_div(m, 64));
            linear_wmma_tf32_64x128_kernel<<<grid, 256, 0, s>>>(x, w, b, y, m, k, n, act_i);
            return;
        }
        dim3 grid(ceil_div(n, 128), ceil_div(m, 64));
        linear_wmma_tf32_64x128_cp_async_kernel<<<grid, 256, NEUGN_CP_ASYNC_64x128_SMEM_BYTES, s>>>(x, w, y, m, k, n);
        return;
    }

    if (kernel_kind == NeuGNLinearKernelKind::WmmaTf32_32x128) {
        dim3 grid(ceil_div(n, 128), ceil_div(m, 32));
        linear_wmma_tf32_32x128_kernel<<<grid, 256, 0, s>>>(x, w, b, y, m, k, n, act_i);
        return;
    }

    if (kernel_kind == NeuGNLinearKernelKind::WmmaTf32_64x128_BiasSplit) {
        dim3 grid(ceil_div(n, 128), ceil_div(m, 64));
        // BiasSplit is only selected for bias-only large-N projections.  Compute
        // the Tensor Core GEMM through the direct-store no-epilogue path, then add
        // the row bias in a bandwidth-oriented CUDA-core epilogue.
        linear_wmma_tf32_64x128_kernel<<<grid, 256, 0, s>>>(
            x, w, nullptr, y, m, k, n, static_cast<int>(NeuGNLinearAct::None));
        if (b) {
            launch_add_row_vector_inplace(y, b, m, n, s);
        }
        return;
    }

    if (kernel_kind == NeuGNLinearKernelKind::WmmaTf32_64x128 ||
        kernel_kind == NeuGNLinearKernelKind::WmmaTf32_64x128_Tuned) {
        dim3 grid(ceil_div(n, 128), ceil_div(m, 64));
        linear_wmma_tf32_64x128_kernel<<<grid, 256, 0, s>>>(x, w, b, y, m, k, n, act_i);
        return;
    }

    if (kernel_kind == NeuGNLinearKernelKind::WmmaTf32) {
        dim3 grid(ceil_div(n, 64), ceil_div(m, 32));
        linear_wmma_tf32_32x64_kernel<<<grid, 256, 0, s>>>(x, w, b, y, m, k, n, act_i);
        return;
    }

    if (kernel_kind == NeuGNLinearKernelKind::GemvRows) {
        constexpr int WARPS_PER_BLOCK = 8;
        dim3 grid(ceil_div(m * n, WARPS_PER_BLOCK));
        const bool aligned_vec4 = ((k & 3) == 0) &&
            ((reinterpret_cast<uintptr_t>(x) & 0xfu) == 0) &&
            ((reinterpret_cast<uintptr_t>(w) & 0xfu) == 0) &&
            ((reinterpret_cast<uintptr_t>(y) & 0xfu) == 0);
        if (aligned_vec4) {
            linear_gemv_rows_vec4_kernel<<<grid, 256, 0, s>>>(x, w, b, y, m, k, n, act_i);
        } else {
            linear_gemv_rows_kernel<<<grid, 256, 0, s>>>(x, w, b, y, m, k, n, act_i);
        }
        return;
    }

    dim3 block(16, 16);
    dim3 grid(ceil_div(n, block.x), ceil_div(m, block.y));
    linear_simt_kernel<<<grid, block, 0, s>>>(x, w, b, y, m, k, n, act_i);
}

static float neugn_time_linear_candidate_ms(
    NeuGNLinearKernelKind kernel_kind,
    const float* x,
    const float* w,
    const float* b,
    float* y,
    int m,
    int k,
    int n,
    int act_i,
    cudaStream_t s)
{
    constexpr int WARMUP = 2;
    constexpr int ITERS = 8;
    for (int i = 0; i < WARMUP; ++i) {
        neugn_launch_linear_kernel_kind(kernel_kind, x, w, b, y, m, k, n, act_i, s);
    }
    cudaError_t st = cudaGetLastError();
    if (st != cudaSuccess) return 1.0e30f;
    cudaStreamSynchronize(s);

    cudaEvent_t start{}, stop{};
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start, s);
    for (int i = 0; i < ITERS; ++i) {
        neugn_launch_linear_kernel_kind(kernel_kind, x, w, b, y, m, k, n, act_i, s);
    }
    cudaEventRecord(stop, s);
    cudaEventSynchronize(stop);
    st = cudaGetLastError();
    float elapsed = 1.0e30f;
    if (st == cudaSuccess) {
        cudaEventElapsedTime(&elapsed, start, stop);
        elapsed /= static_cast<float>(ITERS);
    }
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return elapsed;
}

static NeuGNLinearKernelKind neugn_autotune_linear_cuda_kernel(
    const float* x,
    const float* w,
    const float* b,
    float* y,
    int m,
    int k,
    int n,
    int act_i,
    cudaStream_t s)
{
    if (!neugn_linear_autotune_enabled()) {
        return neugn_static_select_linear_cuda_kernel_ex(m, k, n, act_i, b != nullptr);
    }

    NeuGNLinearTuneKey key{m, k, n, act_i, b ? 1 : 0};
    {
        std::lock_guard<std::mutex> lock(g_neugn_linear_tune_mutex);
        auto it = g_neugn_linear_tune_cache.find(key);
        if (it != g_neugn_linear_tune_cache.end()) return it->second;
    }

    std::vector<NeuGNLinearKernelKind> candidates;
    const bool sm80 = neugn_current_device_supports_tf32_wmma();
    if (m == 1 && k <= 256 && n <= 1024) {
        candidates.push_back(NeuGNLinearKernelKind::GemvRows);
    }
    if (sm80 && k >= 8 && n >= 16) {
        candidates.push_back(NeuGNLinearKernelKind::WmmaTf32);
        if (m >= 256 && k <= 256 && n >= 256) candidates.push_back(NeuGNLinearKernelKind::WmmaTf32_32x128);
        if (m >= 64 && n >= 128) candidates.push_back(NeuGNLinearKernelKind::WmmaTf32_64x128);
        if (b == nullptr && act_i == static_cast<int>(NeuGNLinearAct::None) &&
            m >= 4096 && n == 512 && k >= 256 &&
            (m % 128) == 0 && (n % 128) == 0 && (k % 32) == 0 &&
            neugn_cp_async_128x128_launch_supported()) {
            candidates.push_back(NeuGNLinearKernelKind::WmmaTf32_128x128_CpAsync);
        }
        if (b == nullptr && act_i == static_cast<int>(NeuGNLinearAct::None) &&
            m >= 4096 && n >= 1536 && k >= 256 &&
            (m % 64) == 0 && (n % 256) == 0 && (k % 32) == 0 &&
            neugn_cp_async_64x256_launch_supported()) {
            candidates.push_back(NeuGNLinearKernelKind::WmmaTf32_64x256_CpAsync);
        }
        if (b == nullptr && act_i == static_cast<int>(NeuGNLinearAct::None) &&
            m >= 4096 && n >= 512 && k >= 256 &&
            (m % 64) == 0 && (n % 128) == 0 && (k % 32) == 0 &&
            neugn_cp_async_64x128_launch_supported()) {
            candidates.push_back(NeuGNLinearKernelKind::WmmaTf32_64x128_CpAsync);
        }
        if (b && act_i == static_cast<int>(NeuGNLinearAct::None) && n >= 4096 && m >= 64 && k >= 256 &&
            (m % 64) == 0 && (k % 32) == 0 && (n / 128) > 0 &&
            neugn_cp_async_64x128_launch_supported()) {
            candidates.push_back(NeuGNLinearKernelKind::WmmaTf32_64x128_CpAsync_BiasSplit);
        }
        if (b && act_i == static_cast<int>(NeuGNLinearAct::None) && n >= 4096 && m >= 64 && k >= 256) {
            candidates.push_back(NeuGNLinearKernelKind::WmmaTf32_64x128_BiasSplit);
        }
    }
    if (candidates.empty()) candidates.push_back(NeuGNLinearKernelKind::Simt);

    NeuGNLinearKernelKind best = candidates.front();
    float best_ms = 1.0e30f;
    for (NeuGNLinearKernelKind c : candidates) {
        const float ms = neugn_time_linear_candidate_ms(c, x, w, b, y, m, k, n, act_i, s);
        if (ms < best_ms) {
            best_ms = ms;
            best = c;
        }
    }

    {
        std::lock_guard<std::mutex> lock(g_neugn_linear_tune_mutex);
        auto it = g_neugn_linear_tune_cache.find(key);
        if (it == g_neugn_linear_tune_cache.end()) {
            g_neugn_linear_tune_cache.emplace(key, best);
        } else {
            best = it->second;
        }
    }
    return best;
}

const char* neugn_linear_kernel_kind_name(NeuGNLinearKernelKind kind) {
    switch (kind) {
        case NeuGNLinearKernelKind::Auto: return "auto";
        case NeuGNLinearKernelKind::WmmaTf32: return "wmma_tf32_32x64";
        case NeuGNLinearKernelKind::GemvRows: return "gemv_rows_warp_vec4";
        case NeuGNLinearKernelKind::Simt: return "simt_16x16";
        case NeuGNLinearKernelKind::WmmaTf32_64x128: return "wmma_tf32_64x128";
        case NeuGNLinearKernelKind::WmmaTf32_32x128: return "wmma_tf32_32x128";
        case NeuGNLinearKernelKind::WmmaTf32_64x128_Tuned: return "wmma_tf32_64x128_tuned";
        case NeuGNLinearKernelKind::WmmaTf32_64x128_BiasSplit: return "wmma_tf32_64x128_bias_split";
        case NeuGNLinearKernelKind::WmmaTf32_64x128_CpAsync: return "wmma_tf32_64x128_cp_async";
        case NeuGNLinearKernelKind::WmmaTf32_64x256_CpAsync: return "wmma_tf32_64x256_cp_async";
        case NeuGNLinearKernelKind::WmmaTf32_128x128_CpAsync: return "wmma_tf32_128x128_cp_async";
        case NeuGNLinearKernelKind::WmmaTf32_64x128_CpAsync_BiasSplit: return "wmma_tf32_64x128_cp_async_bias_split";
        case NeuGNLinearKernelKind::CublasTf32: return "cublas_tf32";
    }
    return "unknown";
}


struct NeuGNLinearProfileKey {
    int m;
    int k;
    int n;
    int act;
    int has_bias;
    int kind;

    bool operator==(const NeuGNLinearProfileKey& other) const {
        return m == other.m && k == other.k && n == other.n && act == other.act &&
               has_bias == other.has_bias && kind == other.kind;
    }
};

struct NeuGNLinearProfileKeyHash {
    size_t operator()(const NeuGNLinearProfileKey& key) const {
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

struct NeuGNLinearProfileStats {
    long long calls = 0;
    double total_ms = 0.0;
};

static std::mutex g_neugn_linear_profile_mutex;
static std::unordered_map<NeuGNLinearProfileKey, NeuGNLinearProfileStats, NeuGNLinearProfileKeyHash> g_neugn_linear_profile;

void neugn_dump_linear_profile() {
    std::lock_guard<std::mutex> lock(g_neugn_linear_profile_mutex);
    if (g_neugn_linear_profile.empty()) return;

    std::fprintf(stderr, "\n[NeuGN Linear Profile]\n");
    std::fprintf(stderr, "backend                  act   bias          m        k        n      calls      total_ms       avg_us\n");
    for (const auto& kv : g_neugn_linear_profile) {
        const NeuGNLinearProfileKey& key = kv.first;
        const NeuGNLinearProfileStats& st = kv.second;
        const double avg_us = st.calls > 0 ? (st.total_ms * 1000.0 / static_cast<double>(st.calls)) : 0.0;
        std::fprintf(stderr,
            "%-24s %3d %6d %10d %8d %8d %10lld %13.4f %12.3f\n",
            neugn_linear_kernel_kind_name(static_cast<NeuGNLinearKernelKind>(key.kind)),
            key.act,
            key.has_bias,
            key.m,
            key.k,
            key.n,
            st.calls,
            st.total_ms,
            avg_us);
    }
}

static bool neugn_linear_profile_enabled() {
    static int cached = -1;
    if (cached >= 0) return cached != 0;
    const char* env = std::getenv("NEUGN_LINEAR_PROFILE");
    if (!env) {
        cached = 0;
    } else {
        std::string v(env);
        cached = !(v == "0" || v == "false" || v == "FALSE" || v == "off" || v == "OFF") ? 1 : 0;
    }
    if (cached) {
        std::atexit(neugn_dump_linear_profile);
    }
    return cached != 0;
}

static void neugn_record_linear_profile(
    NeuGNLinearKernelKind kind,
    int m,
    int k,
    int n,
    int act_i,
    const float* b,
    float ms)
{
    NeuGNLinearProfileKey key{m, k, n, act_i, b ? 1 : 0, static_cast<int>(kind)};
    std::lock_guard<std::mutex> lock(g_neugn_linear_profile_mutex);
    auto& st = g_neugn_linear_profile[key];
    st.calls += 1;
    st.total_ms += static_cast<double>(ms);
}

void launch_zero_float(float* x, int n, cudaStream_t s) {
    if (n <= 0) return;
    zero_float_kernel<<<ceil_div(n, 256), 256, 0, s>>>(x, n);
}

void launch_zero_int(int* x, int n, cudaStream_t s) {
    if (n <= 0) return;
    zero_int_kernel<<<ceil_div(n, 256), 256, 0, s>>>(x, n);
}

void launch_embedding_lookup_kernel(const int64_t* ids, const float* table, float* out, int n, int d, cudaStream_t s) {
    if (n <= 0 || d <= 0) return;
    embedding_lookup_kernel<<<ceil_div(n * d, 256), 256, 0, s>>>(ids, table, out, n, d);
}

void launch_add_kernel(const float* a, const float* b, float* out, int n, cudaStream_t s) {
    if (n <= 0) return;
    add_kernel<<<ceil_div(n, 256), 256, 0, s>>>(a, b, out, n);
}

void launch_add_inplace_kernel(float* a, const float* b, int n, cudaStream_t s) {
    if (n <= 0) return;
    add_inplace_kernel<<<ceil_div(n, 256), 256, 0, s>>>(a, b, n);
}

void launch_add_row_vector_inplace(float* x, const float* v, int r, int c, cudaStream_t s) {
    if (r <= 0 || c <= 0) return;
    const uintptr_t xp = reinterpret_cast<uintptr_t>(x);
    const uintptr_t vp = reinterpret_cast<uintptr_t>(v);
    if ((c % 4) == 0 && ((xp | vp) & 0xfu) == 0) {
        const int c4 = c / 4;
        add_row_vector_vec4_kernel<<<ceil_div(r * c4, 256), 256, 0, s>>>(x, v, r, c4);
        return;
    }
    if ((c % 2) == 0 && ((xp | vp) & 0x7u) == 0) {
        const int c2 = c / 2;
        add_row_vector_vec2_kernel<<<ceil_div(r * c2, 256), 256, 0, s>>>(x, v, r, c2);
        return;
    }
    add_row_vector_kernel<<<ceil_div(r * c, 256), 256, 0, s>>>(x, v, r, c);
}

void launch_copy_kernel(const float* in, float* out, int n, cudaStream_t s) {
    if (n <= 0) return;
    copy_kernel<<<ceil_div(n, 256), 256, 0, s>>>(in, out, n);
}

void launch_copy_row_kernel(const float* in, float* out, int r, int c, cudaStream_t s) {
    if (c <= 0) return;
    copy_row_kernel<<<ceil_div(c, 256), 256, 0, s>>>(in, out, r, c);
}

void launch_repeat_row_kernel(const float* row, float* out, int b, int d, cudaStream_t s) {
    if (b <= 0 || d <= 0) return;
    repeat_row_kernel<<<ceil_div(b * d, 256), 256, 0, s>>>(row, out, b, d);
}

static cublasStatus_t neugn_launch_linear_cublas_impl(
    cublasHandle_t handle,
    const float* x,
    const float* w,
    const float* b,
    float* y,
    int m,
    int k,
    int n,
    NeuGNLinearAct act,
    cudaStream_t s)
{
    cublasStatus_t st = linear_gemm_tf32(handle, x, w, y, m, k, n, s);
    if (st != CUBLAS_STATUS_SUCCESS) return st;

    const int act_i = static_cast<int>(act);
    if (act == NeuGNLinearAct::None) {
        if (b) launch_add_row_vector_inplace(y, b, m, n, s);
    } else if (act == NeuGNLinearAct::Relu) {
        add_bias_relu_kernel<<<ceil_div(m * n, 256), 256, 0, s>>>(y, b, m, n);
    } else if (act == NeuGNLinearAct::Gelu) {
        add_bias_gelu_kernel<<<ceil_div(m * n, 256), 256, 0, s>>>(y, b, m, n);
    } else {
        // Unknown activation enum: keep behavior safe by applying no extra epilogue.
        (void)act_i;
    }
    return st;
}

static void neugn_launch_linear_cublas_profiled(
    cublasHandle_t handle,
    const float* x,
    const float* w,
    const float* b,
    float* y,
    int m,
    int k,
    int n,
    NeuGNLinearAct act,
    cudaStream_t s)
{
    if (!neugn_linear_profile_enabled()) {
        neugn_launch_linear_cublas_impl(handle, x, w, b, y, m, k, n, act, s);
        return;
    }

    cudaEvent_t start{}, stop{};
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start, s);
    cublasStatus_t st = neugn_launch_linear_cublas_impl(handle, x, w, b, y, m, k, n, act, s);
    cudaEventRecord(stop, s);
    cudaEventSynchronize(stop);
    float ms = 0.0f;
    const cudaError_t last = cudaGetLastError();
    if (st == CUBLAS_STATUS_SUCCESS && last == cudaSuccess) {
        cudaEventElapsedTime(&ms, start, stop);
        neugn_record_linear_profile(
            NeuGNLinearKernelKind::CublasTf32,
            m,
            k,
            n,
            static_cast<int>(act),
            b,
            ms);
    }
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
}

void launch_linear_cublas(cublasHandle_t handle, const float* x, const float* w, const float* b, float* y, int m, int k, int n, cudaStream_t s) {
    if (m <= 0 || k <= 0 || n <= 0) return;
    neugn_launch_linear_cublas_profiled(handle, x, w, b, y, m, k, n, NeuGNLinearAct::None, s);
}

void launch_linear_bias_relu_cublas(cublasHandle_t handle, const float* x, const float* w, const float* b, float* y, int m, int k, int n, cudaStream_t s) {
    if (m <= 0 || k <= 0 || n <= 0) return;
    neugn_launch_linear_cublas_profiled(handle, x, w, b, y, m, k, n, NeuGNLinearAct::Relu, s);
}

void launch_linear_bias_gelu_cublas(cublasHandle_t handle, const float* x, const float* w, const float* b, float* y, int m, int k, int n, cudaStream_t s) {
    if (m <= 0 || k <= 0 || n <= 0) return;
    neugn_launch_linear_cublas_profiled(handle, x, w, b, y, m, k, n, NeuGNLinearAct::Gelu, s);
}

NeuGNLinearKernelKind neugn_select_linear_cuda_kernel(int m, int k, int n) {
    return neugn_static_select_linear_cuda_kernel(m, k, n);
}

void launch_linear_cuda_forced(const float* x, const float* w, const float* b, float* y, int m, int k, int n, NeuGNLinearAct act, NeuGNLinearKernelKind kernel_kind, cudaStream_t s) {
    if (m <= 0 || k <= 0 || n <= 0) return;
    const int act_i = static_cast<int>(act);

    if (kernel_kind == NeuGNLinearKernelKind::Auto) {
        kernel_kind = neugn_autotune_linear_cuda_kernel(x, w, b, y, m, k, n, act_i, s);
    }

    g_neugn_last_linear_kernel_kind = kernel_kind;

    if (!neugn_linear_profile_enabled()) {
        neugn_launch_linear_kernel_kind(kernel_kind, x, w, b, y, m, k, n, act_i, s);
        return;
    }

    cudaEvent_t start{}, stop{};
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start, s);
    neugn_launch_linear_kernel_kind(kernel_kind, x, w, b, y, m, k, n, act_i, s);
    cudaEventRecord(stop, s);
    cudaEventSynchronize(stop);
    float ms = 0.0f;
    if (cudaGetLastError() == cudaSuccess) {
        cudaEventElapsedTime(&ms, start, stop);
        neugn_record_linear_profile(kernel_kind, m, k, n, act_i, b, ms);
    }
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
}

void launch_linear_cuda(const float* x, const float* w, const float* b, float* y, int m, int k, int n, NeuGNLinearAct act, cudaStream_t s) {
    launch_linear_cuda_forced(x, w, b, y, m, k, n, act, NeuGNLinearKernelKind::Auto, s);
}

void launch_linear_bias_relu_cuda(const float* x, const float* w, const float* b, float* y, int m, int k, int n, cudaStream_t s) {
    launch_linear_cuda(x, w, b, y, m, k, n, NeuGNLinearAct::Relu, s);
}

void launch_linear_bias_gelu_cuda(const float* x, const float* w, const float* b, float* y, int m, int k, int n, cudaStream_t s) {
    launch_linear_cuda(x, w, b, y, m, k, n, NeuGNLinearAct::Gelu, s);
}



__global__ void pack_candidate_output_weight_rows_kernel(
    const float* __restrict__ w_out,
    const float* __restrict__ b_out,
    const uint32_t* __restrict__ candidate_ids,
    unsigned long long candidate_begin,
    int candidate_count,
    int vocab,
    int hidden_dim,
    float* __restrict__ packed_w,
    float* __restrict__ packed_b)
{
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

    for (int i = blockIdx.x * blockDim.x + threadIdx.x;
         i < candidate_count;
         i += gridDim.x * blockDim.x) {
        const uint32_t v = candidate_ids[candidate_begin + static_cast<unsigned long long>(i)];
        packed_b[i] = (v < static_cast<uint32_t>(vocab)) ? b_out[v] : -FLT_MAX;
    }
}

__global__ void scatter_candidate_output_scores_from_dense_kernel(
    const float* __restrict__ dense_scores,
    const unsigned long long* __restrict__ candidate_offsets,
    unsigned long long row_offset,
    int rows,
    unsigned long long candidate_begin,
    int candidate_count,
    float* __restrict__ candidate_scores)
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
    cudaStream_t stream)
{
    if (candidate_count <= 0 || hidden_dim <= 0) return;
    const unsigned long long total = static_cast<unsigned long long>(candidate_count) *
                                     static_cast<unsigned long long>(hidden_dim);
    const int block = 256;
    const int grid = std::min<unsigned long long>(ceil_div(static_cast<int>(std::min<unsigned long long>(total, 1ull << 30)), block), 65535ull);
    pack_candidate_output_weight_rows_kernel<<<std::max(1, grid), block, 0, stream>>>(
        w_out, b_out, candidate_ids, candidate_begin, candidate_count, vocab, hidden_dim, packed_w, packed_b);
}

void launch_scatter_candidate_output_scores_from_dense(
    const float* dense_scores,
    const unsigned long long* candidate_offsets,
    unsigned long long row_offset,
    int rows,
    unsigned long long candidate_begin,
    int candidate_count,
    float* candidate_scores,
    cudaStream_t stream)
{
    if (rows <= 0 || candidate_count <= 0) return;
    scatter_candidate_output_scores_from_dense_kernel<<<rows, 256, 0, stream>>>(
        dense_scores, candidate_offsets, row_offset, rows, candidate_begin, candidate_count, candidate_scores);
}

__global__ void candidate_output_direct_scores_kernel(
    const float* __restrict__ h,
    const float* __restrict__ w_out,
    const float* __restrict__ b_out,
    const unsigned long long* __restrict__ candidate_offsets,
    const uint32_t* __restrict__ candidate_ids,
    unsigned long long row_offset,
    int rows,
    int vocab,
    int hidden_dim,
    float* __restrict__ candidate_scores)
{
    const int local_row = blockIdx.x;
    if (local_row >= rows) return;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps_per_block = blockDim.x >> 5;

    const unsigned long long global_row = row_offset + static_cast<unsigned long long>(local_row);
    const unsigned long long begin = candidate_offsets[global_row];
    const unsigned long long end = candidate_offsets[global_row + 1ull];
    const float* __restrict__ h_row = h + static_cast<unsigned long long>(local_row) *
                                         static_cast<unsigned long long>(hidden_dim);

    for (unsigned long long p = begin + static_cast<unsigned long long>(warp);
         p < end;
         p += static_cast<unsigned long long>(warps_per_block)) {
        const uint32_t v = candidate_ids[p];
        float acc = 0.0f;
        if (v < static_cast<uint32_t>(vocab)) {
            const float* __restrict__ w_row = w_out + static_cast<unsigned long long>(v) *
                                                     static_cast<unsigned long long>(hidden_dim);
            for (int k = lane; k < hidden_dim; k += 32) {
                acc = fmaf(h_row[k], w_row[k], acc);
            }
            acc = warp_reduce_sum(acc);
            if (lane == 0) candidate_scores[p] = acc + b_out[v];
        } else {
            if (lane == 0) candidate_scores[p] = -FLT_MAX;
        }
    }
}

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
    cudaStream_t stream)
{
    if (rows <= 0 || hidden_dim <= 0) return;
    constexpr int kThreads = 256; // 8 warps; each warp scores one compact candidate at a time.
    candidate_output_direct_scores_kernel<<<rows, kThreads, 0, stream>>>(
        h, w_out, b_out, candidate_offsets, candidate_ids, row_offset, rows,
        vocab, hidden_dim, candidate_scores);
}

void launch_relu_kernel(float* x, int n, cudaStream_t s) { relu_kernel<<<ceil_div(n,256),256,0,s>>>(x,n); }
void launch_gelu_kernel(float* x, int n, cudaStream_t s) { gelu_kernel<<<ceil_div(n,256),256,0,s>>>(x,n); }
void launch_silu_mul_kernel(float* a, const float* b, int n, cudaStream_t s) { silu_mul_kernel<<<ceil_div(n,256),256,0,s>>>(a,b,n); }
void launch_rmsnorm_kernel(const float* x, const float* w, float* y, int r, int d, float e, cudaStream_t s) { if (r > 0 && d > 0) rmsnorm_kernel<<<r, 256, 0, s>>>(x,w,y,r,d,e); }
void launch_add_rmsnorm_kernel(float* x, const float* addend, const float* w, float* y, int r, int d, float e, cudaStream_t s) { if (r > 0 && d > 0) add_rmsnorm_kernel<<<r, 256, 0, s>>>(x,addend,w,y,r,d,e); }
void launch_add_rmsnorm_copy_row_kernel(float* x, const float* addend, const float* w, float* y, float* graph_out, int batch, int seq, int copy_row_idx, int r, int d, float e, cudaStream_t s) { if (batch > 0 && seq > 0 && r > 0 && d > 0) add_rmsnorm_copy_row_kernel<<<r, 256, 0, s>>>(x,addend,w,y,graph_out,batch,seq,copy_row_idx,r,d,e); }
void launch_degree_kernel(const int64_t* d, int* deg, int e, cudaStream_t s) { degree_kernel<<<ceil_div(e,256),256,0,s>>>(d,deg,e); }
void launch_gcn_aggregate_kernel(const int64_t* s, const int64_t* d, const int* deg, const float* x, float* out, int e, int dim, cudaStream_t st) { gcn_aggregate_kernel<<<e,dim,0,st>>>(s,d,deg,x,out,e,dim); }
void launch_max_pool_kernel(const float* x, float* out, int r, int d, cudaStream_t s) { max_pool_kernel<<<ceil_div(d,256),256,0,s>>>(x,out,r,d); }

bool launch_fused_query_encoder_cache_kernel(
    const NeuGNDeviceContext* ctx,
    const int64_t* src,
    const int64_t* dst,
    int edge_count_with_self_loops,
    const int64_t* feat_id,
    float* cached_graph_out,
    cudaStream_t stream)
{
    if (!ctx || !src || !dst || !feat_id || !cached_graph_out || edge_count_with_self_loops <= 0) {
        return false;
    }

    int device = 0;
    cudaError_t st = cudaGetDevice(&device);
    if (st != cudaSuccess) return false;

    cudaDeviceProp prop{};
    st = cudaGetDeviceProperties(&prop, device);
    if (st != cudaSuccess || !prop.cooperativeLaunch) return false;

    constexpr int block = 256;
    int active_blocks_per_sm = 0;
    st = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &active_blocks_per_sm,
        fused_query_encoder_cache_kernel,
        block,
        0);
    if (st != cudaSuccess || active_blocks_per_sm <= 0) return false;

    // Keep the grid fully resident, as required by cooperative grid sync. The
    // kernel uses grid-stride loops, so limiting the grid does not limit work.
    const int max_coop_blocks = std::max(1, active_blocks_per_sm * prop.multiProcessorCount);

    // A compact but non-trivial amount of parallelism is enough for query-size
    // GCNs. The host-side shape heuristic in NeuGNCudaModel decides whether this
    // fused path is suitable.
    const int grid = max_coop_blocks;

    const NeuGNDeviceContext* ctx_arg = ctx;
    const int64_t* src_arg = src;
    const int64_t* dst_arg = dst;
    const int64_t* feat_id_arg = feat_id;
    float* cached_graph_out_arg = cached_graph_out;
    void* args[] = {
        &ctx_arg,
        &src_arg,
        &dst_arg,
        &edge_count_with_self_loops,
        &feat_id_arg,
        &cached_graph_out_arg
    };

    st = cudaLaunchCooperativeKernel(
        reinterpret_cast<void*>(fused_query_encoder_cache_kernel),
        dim3(grid),
        dim3(block),
        args,
        0,
        stream);
    if (st != cudaSuccess) {
        // Clear any sticky launch error before the caller enters the legacy fallback path.
        (void)cudaGetLastError();
        return false;
    }
    return true;
}

void launch_decoder_init_kernel(const float* graph, const int64_t* tokens, const int64_t* subnode, const float* tok_table, const float* node_table, const float* type, const float* pos, float* decoder_h, int token_len, int dim, cudaStream_t s) {
    decoder_init_kernel<<<ceil_div((token_len+1)*dim,256),256,0,s>>>(graph,tokens,subnode,tok_table,node_table,type,pos,decoder_h,token_len,dim);
}

void launch_batched_decoder_init_kernel(const float* graph, const int64_t* tokens, int token_stride, const int64_t* subnode, int subnode_stride, const float* tok_table, const float* node_table, const float* type, const float* pos, float* decoder_h, int batch, int token_len, int seq, int dim, cudaStream_t s) {
    batched_decoder_init_kernel<<<ceil_div(batch*seq*dim,256),256,0,s>>>(graph,tokens,token_stride,subnode,subnode_stride,tok_table,node_table,type,pos,decoder_h,batch,token_len,seq,dim);
}

void launch_batched_decoder_init_shared_graph_kernel(const float* graph, const int64_t* tokens, int token_stride, const int64_t* subnode, int subnode_stride, const float* tok_table, const float* node_table, const float* type, const float* pos, float* decoder_h, int batch, int token_len, int seq, int dim, cudaStream_t s) {
    batched_decoder_init_shared_graph_kernel<<<ceil_div(batch*seq*dim,256),256,0,s>>>(graph,tokens,token_stride,subnode,subnode_stride,tok_table,node_table,type,pos,decoder_h,batch,token_len,seq,dim);
}

void launch_split_qkv_kernel(const float* packed, float* q, float* k, float* v, int rows, int q_dim, int kv_dim, cudaStream_t s) {
    split_qkv_kernel<<<ceil_div(rows*(q_dim+2*kv_dim),256),256,0,s>>>(packed,q,k,v,rows,q_dim,kv_dim);
}

void launch_packed_swiglu_kernel(const float* packed, float* out, int rows, int ffn_dim, cudaStream_t s) {
    if (rows <= 0 || ffn_dim <= 0) return;
    const uintptr_t pp = reinterpret_cast<uintptr_t>(packed);
    const uintptr_t op = reinterpret_cast<uintptr_t>(out);
    if ((ffn_dim % 4) == 0 && ((pp | op) & 0xfu) == 0) {
        packed_swiglu_vec4_kernel<<<ceil_div(rows * (ffn_dim / 4), 256), 256, 0, s>>>(packed, out, rows, ffn_dim);
        return;
    }
    packed_swiglu_kernel<<<ceil_div(rows * ffn_dim, 256), 256, 0, s>>>(packed, out, rows, ffn_dim);
}

static inline size_t neugn_batched_flash_attention_smem_bytes(int head_dim) {
    constexpr int BM = NEUGN_ATTN_TILE_M;
    constexpr int BN = NEUGN_ATTN_TILE_N;
    const int matrix_floats = 5 * BM * head_dim      // q, k, v, acc, pv
                            + 2 * BM * BN           // score, prob
                            + 5 * BM;               // m, l, alpha, m_new, l_new
    return static_cast<size_t>(matrix_floats) * sizeof(float);
}

static void launch_batched_fused_attention_strided(
    const float* q,
    const float* k,
    const float* v,
    float* ctx,
    int batch,
    int seq,
    int q_heads,
    int kv_heads,
    int head_dim,
    const int* valid_rows,
    int q_batch_stride,
    int q_row_stride,
    int q_head_stride,
    int k_batch_stride,
    int k_row_stride,
    int k_head_stride,
    int v_batch_stride,
    int v_row_stride,
    int v_head_stride,
    int ctx_batch_stride,
    int ctx_row_stride,
    int ctx_head_stride,
    cudaStream_t s)
{
    if (batch <= 0 || seq <= 0 || q_heads <= 0 || kv_heads <= 0 || head_dim <= 0) return;

    const bool flash_tf32_supported_shape =
        neugn_current_device_supports_tf32_wmma() &&
        (head_dim <= NEUGN_ATTN_MAX_HEAD_DIM) &&
        ((head_dim & 15) == 0) &&
        ((q_heads % kv_heads) == 0) &&
        (q_heads <= 65535) &&
        (batch <= 65535);

    if (flash_tf32_supported_shape) {
        const int q_tiles = ceil_div(seq, NEUGN_ATTN_TILE_M);
        if (q_tiles > 0 && q_tiles <= 65535) {
            const dim3 grid(q_tiles, q_heads, batch);
            const size_t shared_mem = neugn_batched_flash_attention_smem_bytes(head_dim);
            batched_fused_attention_kernel_impl<<<grid, 256, shared_mem, s>>>(
                q, k, v, ctx, batch, seq, q_heads, kv_heads, head_dim, valid_rows,
                q_batch_stride, q_row_stride, q_head_stride,
                k_batch_stride, k_row_stride, k_head_stride,
                v_batch_stride, v_row_stride, v_head_stride,
                ctx_batch_stride, ctx_row_stride, ctx_head_stride);
            return;
        }
    }

    int warps_needed = batch * q_heads * seq;
    int blocks = min(65535, ceil_div(warps_needed * 32, 256));
    if (blocks > 0) {
        size_t shared_mem = (256 / 32) * seq * sizeof(float);
        batched_fused_attention_scalar_kernel_impl<<<blocks, 256, shared_mem, s>>>(
            q, k, v, ctx, batch, seq, q_heads, kv_heads, head_dim, valid_rows,
            q_batch_stride, q_row_stride, q_head_stride,
            k_batch_stride, k_row_stride, k_head_stride,
            v_batch_stride, v_row_stride, v_head_stride,
            ctx_batch_stride, ctx_row_stride, ctx_head_stride);
    }
}

void launch_batched_fused_attention_kernel(const float* q, const float* k, const float* v, float* ctx, int batch, int seq, int q_heads, int kv_heads, int head_dim, const int* valid_rows, cudaStream_t s) {
    const int q_dim = q_heads * head_dim;
    const int kv_dim = kv_heads * head_dim;
    launch_batched_fused_attention_strided(
        q, k, v, ctx,
        batch, seq, q_heads, kv_heads, head_dim, valid_rows,
        seq * q_dim, q_dim, head_dim,
        seq * kv_dim, kv_dim, head_dim,
        seq * kv_dim, kv_dim, head_dim,
        seq * q_dim, q_dim, head_dim,
        s);
}

void launch_batched_fused_attention_packed_qkv_kernel(const float* packed_qkv, float* ctx, int batch, int seq, int q_heads, int kv_heads, int head_dim, const int* valid_rows, cudaStream_t s) {
    const int q_dim = q_heads * head_dim;
    const int kv_dim = kv_heads * head_dim;
    const int total_dim = q_dim + 2 * kv_dim;
    launch_batched_fused_attention_strided(
        packed_qkv,
        packed_qkv + q_dim,
        packed_qkv + q_dim + kv_dim,
        ctx,
        batch, seq, q_heads, kv_heads, head_dim, valid_rows,
        seq * total_dim, total_dim, head_dim,
        seq * total_dim, total_dim, head_dim,
        seq * total_dim, total_dim, head_dim,
        seq * q_dim, q_dim, head_dim,
        s);
}

void launch_fused_attention_kernel(const float* q, const float* k, const float* v, float* ctx, int seq, int q_heads, int kv_heads, int head_dim, int valid_rows, cudaStream_t s) {
    int warps_needed = q_heads * seq;
    int blocks = min(65535, ceil_div(warps_needed * 32, 256));
    if (blocks > 0) {
        size_t shared_mem = (256 / 32) * seq * sizeof(float);
        fused_attention_kernel_impl<<<blocks, 256, shared_mem, s>>>(q, k, v, ctx, seq, q_heads, kv_heads, head_dim, valid_rows);
    }
}

void launch_batched_embedding_lookup_kernel(const int64_t* ids, int ids_s, const float* t, float* out, int b, int rpb, int orpb, int off, int d, cudaStream_t s) { batched_embedding_lookup_kernel<<<ceil_div(b*rpb*d,256),256,0,s>>>(ids,ids_s,t,out,b,rpb,orpb,off,d); }
void launch_batched_add_token_aux_kernel(float* dh, const float* aux, int b, int tl, int seq, int d, cudaStream_t s) { batched_add_token_aux_kernel<<<ceil_div(b*tl*d,256),256,0,s>>>(dh,aux,b,tl,seq,d); }
void launch_batched_add_row_vector_inplace(float* x, const float* v, int b, int rpb, int off, int rta, int d, cudaStream_t s) { batched_add_row_vector_inplace_kernel<<<ceil_div(b*rta*d,256),256,0,s>>>(x,v,b,rpb,off,rta,d); }
void launch_batched_copy_graph_to_decoder_kernel(const float* g, float* dh, int b, int seq, int d, cudaStream_t s) { batched_copy_graph_to_decoder_kernel<<<ceil_div(b*d,256),256,0,s>>>(g,dh,b,seq,d); }
void launch_batched_add_pos_inplace(float* dh, const float* p, int b, int seq, int d, cudaStream_t s) { batched_add_pos_inplace_kernel<<<ceil_div(b*seq*d,256),256,0,s>>>(dh,p,b,seq,d); }
void launch_batched_degree_kernel(const int64_t* d_p, const int* ec, int* deg, int b, int es, int nn, cudaStream_t s) { batched_degree_kernel<<<ceil_div(b*es,256),256,0,s>>>(d_p,ec,deg,b,es,nn); }
void launch_batched_gcn_aggregate_kernel(const int64_t* sp, const int64_t* dp, const int* ec, const int* deg, const float* x, float* out, int b, int es, int nn, int d, cudaStream_t s) { batched_gcn_aggregate_kernel<<<ceil_div(b*es*d,256),256,0,s>>>(sp,dp,ec,deg,x,out,b,es,nn,d); }
void launch_batched_max_pool_kernel(const float* x, float* out, int b, int r, int d, cudaStream_t s) { batched_max_pool_kernel<<<ceil_div(b*d,256),256,0,s>>>(x,out,b,r,d); }
void launch_batched_copy_row_kernel(const float* in, float* out, int b, int rpb, int rid, int d, cudaStream_t s) { batched_copy_row_kernel<<<ceil_div(b*d,256),256,0,s>>>(in,out,b,rpb,rid,d); }
