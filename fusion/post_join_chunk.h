#ifndef EGSM_FUSION_POST_JOIN_CHUNK_H
#define EGSM_FUSION_POST_JOIN_CHUNK_H

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <vector>

#include "utils/mem_pool.h"
#include "processing/plan.h"
#include "processing/mq_query_context.h"

namespace egsm_fusion {

struct PostJoinChunk {
    int batch_id = 0;
    int query_id = 0;
    int group_id = 0;
    // Prefix depth already materialized in the row. True post-join chunks
    // resume from this depth and DFS-complete to target_depth/query_size.
    uint8_t depth_begin = 0;
    uint8_t target_depth = 0;

    unsigned long long row_begin = 0ull;
    unsigned long long row_end = 0ull;
    unsigned long long next_row = 0ull;

    __host__ __device__ unsigned long long remaining_begin() const {
        return next_row > row_begin ? next_row : row_begin;
    }

    __host__ __device__ unsigned long long remaining_rows() const {
        const unsigned long long begin = remaining_begin();
        return row_end > begin ? (row_end - begin) : 0ull;
    }

    __host__ __device__ bool empty() const {
        return remaining_rows() == 0ull;
    }
};


struct PostJoinChunkQueue {
    std::vector<PostJoinChunk> chunks;

    void clear() { chunks.clear(); }
    bool empty() const { return chunks.empty(); }
    size_t size() const { return chunks.size(); }
    void push(const PostJoinChunk& chunk) { if (!chunk.empty()) chunks.push_back(chunk); }
};

std::vector<PostJoinChunk> make_post_join_chunks(
    int batch_id,
    int query_id,
    int group_id,
    uint8_t depth_begin,
    unsigned long long row_count,
    unsigned long long chunk_rows);

uint8_t initial_order_depth(const InitialOrder& order);

void launch_post_join_chunk_ctx(
    const MQDeviceQueryContext *qctx,
    PoolElem res,
    PoolElem new_res,
    unsigned long long max_new_res_size,
    unsigned long long *new_res_size,
    InitialOrder initial_order,
    uint8_t next_u,
    uint8_t next_u_min_off,
    uint8_t max_depth,
    bool only_one_group,
    uint32_t *pending_count,
    uint32_t *lb_triggered,
    bool stop_on_first,
    bool count_fms,
    uint32_t *find_first_flag,
    unsigned long long *fms_counter,
    const float *neug_logits,
    int neug_vocab,
    bool use_neug,
    bool partition_next_u,
    const PostJoinChunk& chunk,
    cudaStream_t stream = 0);

void launch_post_join_chunk_ctx_abort(
    const MQDeviceQueryContext *qctx,
    PoolElem res,
    PoolElem new_res,
    unsigned long long max_new_res_size,
    unsigned long long *new_res_size,
    InitialOrder initial_order,
    uint8_t next_u,
    uint8_t next_u_min_off,
    uint8_t max_depth,
    bool only_one_group,
    uint32_t *pending_count,
    uint32_t *lb_triggered,
    bool stop_on_first,
    bool count_fms,
    uint32_t *find_first_flag,
    unsigned long long *fms_counter,
    const float *neug_logits,
    int neug_vocab,
    bool use_neug,
    bool partition_next_u,
    const PostJoinChunk& chunk,
    const uint32_t *abort_flag,
    cudaStream_t stream = 0);

} // namespace egsm_fusion

extern "C" void launchFusionPostJoinChunkCtx(
    const MQDeviceQueryContext *qctx,
    PoolElem res,
    unsigned long long row_begin,
    unsigned long long row_count,
    PoolElem new_res,
    unsigned long long max_new_res_size,
    unsigned long long *new_res_size,
    InitialOrder initial_order,
    uint8_t next_u,
    uint8_t next_u_min_off,
    uint8_t max_depth,
    bool only_one_group,
    uint32_t *pending_count,
    uint32_t *lb_triggered,
    bool stop_on_first,
    bool count_fms,
    uint32_t *find_first_flag,
    unsigned long long *fms_counter,
    const float *neug_logits,
    int neug_vocab,
    bool use_neug,
    bool partition_next_u,
    cudaStream_t stream = 0);

extern "C" void launchFusionPostJoinChunkCtxAbort(
    const MQDeviceQueryContext *qctx,
    PoolElem res,
    unsigned long long row_begin,
    unsigned long long row_count,
    PoolElem new_res,
    unsigned long long max_new_res_size,
    unsigned long long *new_res_size,
    InitialOrder initial_order,
    uint8_t next_u,
    uint8_t next_u_min_off,
    uint8_t max_depth,
    bool only_one_group,
    uint32_t *pending_count,
    uint32_t *lb_triggered,
    bool stop_on_first,
    bool count_fms,
    uint32_t *find_first_flag,
    unsigned long long *fms_counter,
    const float *neug_logits,
    int neug_vocab,
    bool use_neug,
    bool partition_next_u,
    const uint32_t *abort_flag,
    cudaStream_t stream = 0);

#endif // EGSM_FUSION_POST_JOIN_CHUNK_H
