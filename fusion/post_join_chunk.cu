#include "fusion/post_join_chunk.h"

#include <algorithm>
#include <stdexcept>

namespace egsm_fusion {


std::vector<PostJoinChunk> make_post_join_chunks(
    int batch_id,
    int query_id,
    int group_id,
    uint8_t depth_begin,
    unsigned long long row_count,
    unsigned long long chunk_rows) {
    std::vector<PostJoinChunk> chunks;
    if (row_count == 0ull) return chunks;
    if (chunk_rows == 0ull) chunk_rows = row_count;

    chunks.reserve(static_cast<size_t>((row_count + chunk_rows - 1ull) / chunk_rows));
    for (unsigned long long row_begin = 0ull; row_begin < row_count; row_begin += chunk_rows) {
        const unsigned long long row_end = std::min<unsigned long long>(row_count, row_begin + chunk_rows);
        PostJoinChunk chunk;
        chunk.batch_id = batch_id;
        chunk.query_id = query_id;
        chunk.group_id = group_id;
        chunk.depth_begin = depth_begin;
        chunk.target_depth = 0u;
        chunk.row_begin = row_begin;
        chunk.row_end = row_end;
        chunk.next_row = row_begin;
        chunks.push_back(chunk);
    }
    return chunks;
}

uint8_t initial_order_depth(const InitialOrder& order) {
    uint8_t depth = 0u;
    for (uint8_t i = 0u; i < MAX_VCOUNT; ++i) {
        if (order.u[i] == UINT8_MAX) break;
        ++depth;
    }
    return depth;
}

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
    cudaStream_t stream) {
    const unsigned long long begin = chunk.remaining_begin();
    const unsigned long long rows = chunk.remaining_rows();
    if (rows == 0ull) return;

    // row_begin is intentionally passed to the kernel instead of advancing
    // the PoolElem host-side offset. The device worker still sees the original
    // absolute row id, which keeps partition_next_u and NeuGN logits row lookup
    // consistent with the non-chunked kernel.
    launchFusionPostJoinChunkCtx(
        qctx,
        res,
        begin,
        rows,
        new_res,
        max_new_res_size,
        new_res_size,
        initial_order,
        next_u,
        next_u_min_off,
        max_depth,
        only_one_group,
        pending_count,
        lb_triggered,
        stop_on_first,
        count_fms,
        find_first_flag,
        fms_counter,
        neug_logits,
        neug_vocab,
        use_neug,
        partition_next_u,
        stream);
}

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
    cudaStream_t stream) {
    const unsigned long long begin = chunk.remaining_begin();
    const unsigned long long rows = chunk.remaining_rows();
    if (rows == 0ull) return;

    launchFusionPostJoinChunkCtxAbort(
        qctx,
        res,
        begin,
        rows,
        new_res,
        max_new_res_size,
        new_res_size,
        initial_order,
        next_u,
        next_u_min_off,
        max_depth,
        only_one_group,
        pending_count,
        lb_triggered,
        stop_on_first,
        count_fms,
        find_first_flag,
        fms_counter,
        neug_logits,
        neug_vocab,
        use_neug,
        partition_next_u,
        abort_flag,
        stream);
}

} // namespace egsm_fusion
