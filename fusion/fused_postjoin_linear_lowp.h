#ifndef EGSM_FUSION_FUSED_POSTJOIN_LINEAR_LOWP_H
#define EGSM_FUSION_FUSED_POSTJOIN_LINEAR_LOWP_H

#include <cuda_runtime.h>
#include <cstdint>

#include "utils/mem_pool.h"
#include "processing/plan.h"
#include "processing/mq_query_context.h"
#include "fusion/fusion_linear_lowp.h"
#include "fusion/post_join_chunk.h"

namespace egsm_fusion {

// Block-level single-kernel fusion launcher.
// One fused kernel launch contains two disjoint CTA regions:
//   [0, linear_blocks)            : NeuGN BF16 Tensor Core Linear tiles
//   [linear_blocks, total_blocks) : true post-join DFS chunk CTAs
//
// This deliberately keeps fusion at block granularity.  The Linear CTAs reuse
// the existing device-callable BF16 WMMA tile in neugn/device_callable.cu, so
// their internal __syncthreads()/shared-memory assumptions remain intact.
void launch_fused_postjoin_linear_lowp_ctx(
    const LinearLowpParams& linear,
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
    const PostJoinChunk& chunk,
    cudaStream_t stream = 0);

// Interleaved block-level fusion launcher.
// Compared with launch_fused_postjoin_linear_lowp_ctx, this uses 8:8 wave
// scheduling: 8 Linear CTAs, then 8 post-join CTAs, repeating until one side is
// drained. It keeps the same bottom device workers but gives the CUDA scheduler
// a better chance to co-issue Tensor Core Linear CTAs and CUDA-core DFS CTAs.
void launch_fused_postjoin_linear_lowp_interleaved_ctx(
    const LinearLowpParams& linear,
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
    const PostJoinChunk& chunk,
    cudaStream_t stream = 0);

// Generic scheduled block-level fusion launcher. schedule_kind selects how CTAs
// are ordered inside one fused kernel launch:
//   0: linear-first, then post
//   1: post-first, then linear
//   2: 1 Linear : 1 Post interleaving
//   3: 2 Linear : 1 Post burst interleaving
//   4: 1 Linear : 2 Post burst interleaving
//   5: 4 Linear : 1 Post burst interleaving
//   6: 1 Linear : 4 Post burst interleaving
//   7: wavefront chunks, 8 Linear then 8 Post
//   8: wavefront chunks, 16 Linear then 4 Post
// Unknown values fall back to 1:1 interleaving.
void launch_fused_postjoin_linear_lowp_scheduled_ctx(
    const LinearLowpParams& linear,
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
    const PostJoinChunk& chunk,
    int schedule_kind,
    cudaStream_t stream = 0);


// Warp-level intra-block fusion launcher.
// One CTA is split into two 128-thread cooperative-groups tiles:
//   tile 0 / warps 0..3 : NeuGN BF16 Tensor Core Linear tile
//   tile 1 / warps 4..7 : true post-join DFS over four prefix rows
// It returns false when the shape/kind is unsupported, allowing the caller to
// fall back to block-level fusion or the original Linear launcher.
bool launch_fused_postjoin_linear_lowp_warp_ctx(
    const LinearLowpParams& linear,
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
    const PostJoinChunk& chunk,
    cudaStream_t stream = 0);


// Warp-level intra-block fusion with preemptive post-join yielding.
// The Linear warp-group sets a CTA-local done flag when its Tensor Core tile
// completes.  The DFS warp-subset polls that flag and yields without finishing
// the current row; the first unfinished row offset is written to
// d_first_unfinished_local so the host can requeue the remaining suffix of the
// PostJoinChunk.
//
// d_first_unfinished_local must be initialized by the caller to
// chunk.remaining_rows().  On return:
//   - *d_first_unfinished_local < attempted_rows  : DFS yielded at that local row
//   - *d_first_unfinished_local == remaining_rows : all attempted rows finished
// The launcher stores the number of row offsets assigned to this launch in
// h_attempted_rows when the pointer is non-null.
// Panelized warp-level intra-block fusion with a 160-thread CTA.
// Warps 0..3 compute one logical 64x128 Linear tile as two 64x64 panels;
// warp 4 runs a single-warp DFS fill-gap task.  This launcher is additive and
// allows the caller to A/B test against launch_fused_postjoin_linear_lowp_warp_preemptive_ctx.
bool launch_fused_postjoin_linear_lowp_warp_preemptive_panel_ctx(
    const LinearLowpParams& linear,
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
    const PostJoinChunk& chunk,
    unsigned long long *d_first_unfinished_local,
    unsigned long long *h_attempted_rows,
    cudaStream_t stream = 0);

bool launch_fused_postjoin_linear_lowp_warp_preemptive_ctx(
    const LinearLowpParams& linear,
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
    const PostJoinChunk& chunk,
    unsigned long long *d_first_unfinished_local,
    unsigned long long *h_attempted_rows,
    cudaStream_t stream = 0);

} // namespace egsm_fusion

#endif // EGSM_FUSION_FUSED_POSTJOIN_LINEAR_LOWP_H
