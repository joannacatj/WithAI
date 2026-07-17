#ifndef PROCESSING_NEUGN_BFS_DFS_REALCTX_H
#define PROCESSING_NEUGN_BFS_DFS_REALCTX_H

#include "processing/neugn_bfs_dfs.h"
#include "processing/mq_query_context.h"

extern "C" void launchJoinDFSGroupKernelNeuGNCtx(
    const MQDeviceQueryContext *qctx,
    PoolElem res,
    unsigned long long int res_size,
    PoolElem new_res,
    unsigned long long int max_new_res_size,
    unsigned long long int *new_res_size,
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
    unsigned long long int *fms_counter,
    const float *neug_logits,
    int neug_vocab,
    bool use_neug,
    bool partition_next_u,
    cudaStream_t stream = 0
);




extern "C" void launchJoinDFSGroupKernelNeuGNOverlapCtx(
    const MQDeviceQueryContext *qctx,
    PoolElem res,
    unsigned long long int res_size,
    PoolElem new_res,
    unsigned long long int max_new_res_size,
    unsigned long long int *new_res_size,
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
    unsigned long long int *fms_counter,
    const float *neug_logits,
    int neug_vocab,
    bool use_neug,
    bool partition_next_u,
    cudaStream_t stream = 0
);

extern "C" void launchJoinDFSGroupKernelNeuGNCompactCtx(
    const MQDeviceQueryContext *qctx,
    PoolElem res,
    unsigned long long int res_size,
    PoolElem new_res,
    unsigned long long int max_new_res_size,
    unsigned long long int *new_res_size,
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
    unsigned long long int *fms_counter,
    const unsigned long long int *neug_candidate_offsets,
    const uint32_t *neug_candidate_ids,
    const float *neug_candidate_scores,
    const uint8_t *neug_candidate_query_u,
    const uint8_t *neug_candidate_min_off,
    bool use_neug,
    bool partition_next_u,
    cudaStream_t stream = 0
);

extern "C" void launchCollectNeuGNCompactCandidateCountsCtx(
    const MQDeviceQueryContext *qctx,
    PoolElem res,
    unsigned long long int res_size,
    InitialOrder initial_order,
    uint8_t next_u,
    uint8_t next_u_min_off,
    bool partition_next_u,
    uint32_t *candidate_counts,
    uint8_t *candidate_query_u,
    uint8_t *candidate_min_off,
    cudaStream_t stream = 0
);

extern "C" void launchFillNeuGNCompactCandidatesCtx(
    const MQDeviceQueryContext *qctx,
    PoolElem res,
    unsigned long long int res_size,
    InitialOrder initial_order,
    uint8_t next_u,
    uint8_t next_u_min_off,
    bool partition_next_u,
    const unsigned long long int *candidate_offsets,
    uint32_t *candidate_write_counts,
    uint32_t *candidate_ids,
    uint8_t *candidate_query_u,
    uint8_t *candidate_min_off,
    cudaStream_t stream = 0
);

#endif // PROCESSING_NEUGN_BFS_DFS_REALCTX_H
