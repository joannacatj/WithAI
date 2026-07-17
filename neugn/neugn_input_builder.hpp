#ifndef NEUGN_INPUT_BUILDER_HPP
#define NEUGN_INPUT_BUILDER_HPP

#include <cstdint>
#include <vector>
#include <cuda_runtime.h>

#include "utils/mem_pool.h"
#include "processing/plan.h"
#include "structures/hashed_trie_manager.h"

class NeuGNCudaModel;

struct NeuGNBatchInputs {
    int64_t *d_edge_src = nullptr;
    int64_t *d_edge_dst = nullptr;
    int64_t *d_feat_id = nullptr;
    int64_t *d_tokens = nullptr;
    int64_t *d_subnode = nullptr;
    int edge_stride = 0;
    int feature_stride = 0;
    int token_len = 0;
    int subnode_stride = 0;
    int batch_size = 0;
    size_t token_capacity = 0;
    size_t subnode_capacity = 0;
    // True when d_edge_src/d_edge_dst/d_feat_id point to a query-level cache,
    // not to per-batch owned allocations. NeuGN forward only needs the first
    // query graph copy because the encoder output is cached per query.
    bool graph_inputs_are_query_static = false;
    std::vector<int> edge_counts;
    std::vector<int> token_mask_len;

    ~NeuGNBatchInputs();
    NeuGNBatchInputs() = default;
    NeuGNBatchInputs(const NeuGNBatchInputs&) = delete;
    NeuGNBatchInputs& operator=(const NeuGNBatchInputs&) = delete;
    NeuGNBatchInputs(NeuGNBatchInputs&& other) noexcept;
    NeuGNBatchInputs& operator=(NeuGNBatchInputs&& other) noexcept;
    void reset();
};

void build_neugn_batch_inputs_reuse(
    const HashedTrieManager& manager,
    const Plan& plan,
    const InitialOrder& initial_order,
    PoolElem res,
    unsigned long long res_size,
    uint8_t mapped_depth,
    NeuGNCudaModel& model,
    int data_graph_vertex_count,
    NeuGNBatchInputs& out,
    cudaStream_t stream = 0,
    bool synchronize_after_build = true);

__global__ void build_neugn_batch_inputs_kernel(
    PoolElem res,
    unsigned long long res_size,
    uint8_t mapped_depth,
    Plan plan,
    InitialOrder initial_order,
    int query_vertex_count,
    int data_graph_vertex_count,
    int token_len,
    // node2sub maps each query vertex id to its cyclic node-position id.
    // query_path stores the Euler-guided query node sequence after the anchor [Cls] token.
    const int *node2sub,
    const int *query_path,
    int64_t *tokens,
    int64_t *subnode);

NeuGNBatchInputs build_neugn_batch_inputs(
    const HashedTrieManager& manager,
    const Plan& plan,
    const InitialOrder& initial_order,
    PoolElem res,
    unsigned long long res_size,
    uint8_t mapped_depth,
    NeuGNCudaModel& model,
    int data_graph_vertex_count,
    cudaStream_t stream = 0,
    bool synchronize_after_build = true);

#endif
