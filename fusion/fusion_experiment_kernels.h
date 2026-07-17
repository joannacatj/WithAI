#ifndef EGSM_FUSION_EXPERIMENT_KERNELS_H
#define EGSM_FUSION_EXPERIMENT_KERNELS_H

#include <cuda_runtime.h>
#include <cstdint>

#include "utils/mem_pool.h"
#include "processing/plan.h"
#include "processing/mq_query_context.h"
#include "fusion/fusion_linear_lowp.h"
#include "fusion/post_join_chunk.h"

namespace egsm_fusion {

// Experiment-only variable intra-block Warp fusion launcher.
// linear_warps + dfs_warps must equal 8 and each side must receive at least one
// warp.  Supported splits are therefore 1:7 through 7:1.
bool launch_fused_postjoin_linear_lowp_warp_split_experiment_ctx(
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
    unsigned int linear_warps,
    unsigned int dfs_warps,
    unsigned long long *d_first_unfinished_local,
    unsigned long long *h_attempted_rows,
    cudaStream_t stream = 0);

} // namespace egsm_fusion

#endif // EGSM_FUSION_EXPERIMENT_KERNELS_H
