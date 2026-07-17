#ifndef EGSM_FUSION_POST_JOIN_COMPONENT_DEVICE_CUH
#define EGSM_FUSION_POST_JOIN_COMPONENT_DEVICE_CUH

#include <cstdint>
#include <cooperative_groups.h>

#ifndef EGSM_FUSION_POST_JOIN_MAX_WARPS_PER_BLOCK
#define EGSM_FUSION_POST_JOIN_MAX_WARPS_PER_BLOCK 8u
#endif

// Warp-level fused kernels treat post-join as a light-weight fill task.
// Only this many DFS warps in the second 128-thread tile actually enumerate.
// Keeping it smaller than the original block-scope worker reduces shared state
// and makes the join side less likely to dominate the fused kernel.
#ifndef EGSM_FUSION_WARP_LEVEL_LIGHT_DFS_WARPS
#define EGSM_FUSION_WARP_LEVEL_LIGHT_DFS_WARPS 4u
#endif

__forceinline__ __device__ bool fusionPostJoinAbortRequested(const uint32_t *abort_flag)
{
    return abort_flag != nullptr && (*reinterpret_cast<volatile const uint32_t*>(abort_flag) != 0u);
}

__forceinline__ __device__ bool fusionPostJoinAbortWarpRequested(const uint32_t *abort_flag)
{
    const bool local_abort = fusionPostJoinAbortRequested(abort_flag);
    return __any_sync(0xffffffffu, local_abort);
}

// Device-side post-join worker shared by the standalone chunk kernel,
// overlap-friendly post join, and later fused NeuGN-linear + post-join kernels.
//
// This header is intentionally included after the realctx device helpers
// in processing/neugn_bfs_dfs_realctx.cu. Future fused kernels should include
// the same helper header set before including this file, or move those helpers
// into a common device-header in the next fusion phase.

__device__ void postJoinExpandChunkDevice(
    const MQDeviceQueryContext *qctx,
    PoolElem res,
    unsigned long long int row_begin,
    unsigned long long int row_count,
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
    unsigned int block_index_base = 0u,
    unsigned int virtual_block_override = UINT32_MAX,
    const uint32_t *abort_flag = nullptr
) {
    if (fusionPostJoinAbortRequested(abort_flag) || findFirstAlreadySet(stop_on_first, find_first_flag) || (only_one_group && *new_res_size >= max_new_res_size)) return;

    __shared__ uint32_t result_queue[EGSM_FUSION_POST_JOIN_MAX_WARPS_PER_BLOCK][MAX_VCOUNT][WARP_SIZE];
    __shared__ uint8_t queue_pos[EGSM_FUSION_POST_JOIN_MAX_WARPS_PER_BLOCK][MAX_VCOUNT];
    __shared__ uint8_t queue_size[EGSM_FUSION_POST_JOIN_MAX_WARPS_PER_BLOCK][MAX_VCOUNT];
    __shared__ uint32_t *intersection_input[EGSM_FUSION_POST_JOIN_MAX_WARPS_PER_BLOCK][MAX_ECOUNT * 2];
    __shared__ uint32_t intersection_input_sizes[EGSM_FUSION_POST_JOIN_MAX_WARPS_PER_BLOCK][MAX_ECOUNT * 2];
    __shared__ uint32_t start[EGSM_FUSION_POST_JOIN_MAX_WARPS_PER_BLOCK][MAX_VCOUNT];
    __shared__ int8_t depth[EGSM_FUSION_POST_JOIN_MAX_WARPS_PER_BLOCK];
    __shared__ int8_t initial_depth[EGSM_FUSION_POST_JOIN_MAX_WARPS_PER_BLOCK];
    __shared__ int8_t mask_index[EGSM_FUSION_POST_JOIN_MAX_WARPS_PER_BLOCK];

    __shared__ uint32_t num_partial_results[EGSM_FUSION_POST_JOIN_MAX_WARPS_PER_BLOCK][MAX_VCOUNT];
    __shared__ unsigned long long int next_partial_result_progress[EGSM_FUSION_POST_JOIN_MAX_WARPS_PER_BLOCK];
    __shared__ uint32_t *next_ptr[EGSM_FUSION_POST_JOIN_MAX_WARPS_PER_BLOCK];

    // dynamic ordering
    __shared__ InitialOrder order[EGSM_FUSION_POST_JOIN_MAX_WARPS_PER_BLOCK];
    __shared__ query_mask_t mapped_vs[EGSM_FUSION_POST_JOIN_MAX_WARPS_PER_BLOCK];
    __shared__ uint8_t min_offs[EGSM_FUSION_POST_JOIN_MAX_WARPS_PER_BLOCK][MAX_VCOUNT];

    __shared__ GraphUtils s_utils;
    __shared__ uint32_t tries_vsizes[MAX_ECOUNT * 2];

    const uint32_t warp_id = threadIdx.x / WARP_SIZE;
    const uint32_t lane_id = threadIdx.x % WARP_SIZE;
    const uint32_t runtime_warps_per_block = blockDim.x / WARP_SIZE;
    if (warp_id >= EGSM_FUSION_POST_JOIN_MAX_WARPS_PER_BLOCK) return;
    if (fusionPostJoinAbortWarpRequested(abort_flag)) return;
    const unsigned int virtual_block_idx =
        (virtual_block_override != UINT32_MAX)
            ? virtual_block_override
            : (static_cast<unsigned int>(blockIdx.x) - block_index_base);
    unsigned long long int local_warp_id =
        static_cast<unsigned long long int>(virtual_block_idx) * runtime_warps_per_block + warp_id;
    uint32_t cur_v;

    copyUtilsContextToShared(qctx, s_utils);
    // move data to shared memory
    for (uint32_t i = threadIdx.x; i < mq_num_eq_ctx(qctx) * 2; i += blockDim.x)
    {
        tries_vsizes[i] = mq_tries_ctx(qctx).compacted_vs_sizes_[i];
    }
    __syncthreads();

    if (local_warp_id >= row_count)
    {
        return;
    }

    if (fusionPostJoinAbortWarpRequested(abort_flag)) return;

    const unsigned long long int global_warp_id = row_begin + local_warp_id;

    // initialize shared data
    for (uint32_t i = lane_id; i < MAX_ECOUNT * 2; i += WARP_SIZE)
    {
        intersection_input[warp_id][i] = NULL;
        intersection_input_sizes[warp_id][i] = UINT32_MAX;
    }
    __syncwarp();

    // build order, mapped_vs, depth
    {
        if (lane_id < MAX_VCOUNT)
        {
            order[warp_id].u[lane_id] = initial_order.u[lane_id];
        }
        __syncwarp();
        query_mask_t bitmap = 0u;
        if (lane_id < mq_num_vq_ctx(qctx))
        {
            if (order[warp_id].u[lane_id] != UINT8_MAX)
            {
                bitmap = (QUERY_MASK_BIT(order[warp_id].u[lane_id]));
            }
        }
        __syncwarp();
        // reduce bitmap to get mapped_vs
        for (uint32_t i = 1; i < WARP_SIZE; i *= 2)
        {
            bitmap += __shfl_down_sync(0xffffffff, bitmap, i);
        }
        __syncwarp();
        if (lane_id == 0)
        {
            mapped_vs[warp_id] = bitmap;
            initial_depth[warp_id] = __popc(mapped_vs[warp_id]);
            depth[warp_id] = __popc(mapped_vs[warp_id]);
            mask_index[warp_id] = 0;
        }
        __syncwarp();
    }

    if (fusionPostJoinAbortRequested(abort_flag) || findFirstAlreadySet(stop_on_first, find_first_flag) || (only_one_group && *new_res_size >= max_new_res_size)) return;
    // fill in the initial partial result
    if (lane_id < depth[warp_id])
    {
        result_queue[warp_id][order[warp_id].u[lane_id]][order[warp_id].u[lane_id]] =
            C_MEMPOOL.array_[(res + global_warp_id * depth[warp_id] + lane_id) % C_MEMPOOL.capability_];
    }
    __syncwarp();
    if (lane_id < mq_num_vq_ctx(qctx))
    {
        queue_pos[warp_id][lane_id] =
            ((QUERY_MASK_BIT(lane_id)) & mapped_vs[warp_id]) ?
            lane_id : 0u;
        queue_size[warp_id][lane_id] =
            ((QUERY_MASK_BIT(lane_id)) & mapped_vs[warp_id]) ?
            lane_id + 1 : 0u;
        start[warp_id][lane_id] = 0u;
        min_offs[warp_id][lane_id] = UINT8_MAX;
        num_partial_results[warp_id][lane_id] = 0u;
    }
    __syncwarp();

    // set the intersection_input and intersection_input_sizes
    for (uint8_t i = 0u; i < depth[warp_id]; i++)
    {
        map_new_v_ctx(qctx,
            order[warp_id].u[i],
            result_queue[warp_id][order[warp_id].u[i]][queue_pos[warp_id][order[warp_id].u[i]]],
            mapped_vs[warp_id],
            intersection_input[warp_id], intersection_input_sizes[warp_id],
            s_utils,
            warp_id,
            lane_id);
    }
    __syncwarp();

    bool exit_warp = false;
    // enumeration
    while (depth[warp_id] >= initial_depth[warp_id])
    {
        __syncwarp();
        if (fusionPostJoinAbortWarpRequested(abort_flag) || findFirstAlreadySet(stop_on_first, find_first_flag) || (only_one_group && *new_res_size >= max_new_res_size)) return;
        if (order[warp_id].u[depth[warp_id]] == UINT8_MAX)
        {
            // map a new query vertex, determine arrays to be intersect.
            if (depth[warp_id] == initial_depth[warp_id])
            {
                if (exit_warp) break;
#ifdef DEBUG
                if (lane_id == 0) printf("warp_id=%d, new level depth=%d\n", warp_id, depth[warp_id]);
#endif
                if (next_u != UINT8_MAX)
                {
                    if (lane_id == 0)
                    {
                        order[warp_id].u[depth[warp_id]] = next_u;
                        min_offs[warp_id][order[warp_id].u[depth[warp_id]]] = next_u_min_off;
                        mapped_vs[warp_id] |= (QUERY_MASK_BIT(order[warp_id].u[depth[warp_id]]));
                        start[warp_id][order[warp_id].u[depth[warp_id]]] =
                            partition_next_u ? global_warp_id * WARP_SIZE : 0u;

                        if (intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]] == UINT32_MAX)
                        {
                            intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]] =
                                partition_next_u ?
                                min(tries_vsizes[min_offs[warp_id][order[warp_id].u[depth[warp_id]]]],
                                    start[warp_id][order[warp_id].u[depth[warp_id]]] + WARP_SIZE) :
                                tries_vsizes[min_offs[warp_id][order[warp_id].u[depth[warp_id]]]];
                        }
                        else if (partition_next_u)
                        {
                            intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]] =
                                min(intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]],
                                    start[warp_id][order[warp_id].u[depth[warp_id]]] + WARP_SIZE);
                        }
                    }
                    __syncwarp();
                    if (start[warp_id][order[warp_id].u[depth[warp_id]]] >= intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]])
                    {
                        break;
                    }
                }
                else
                {
                    set_next_u_ctx(qctx,
                        mapped_vs[warp_id], start[warp_id],
                        intersection_input_sizes[warp_id], tries_vsizes,
                        order[warp_id].u[depth[warp_id]], min_offs[warp_id],
                        mask_index[warp_id],
                        s_utils, warp_id, lane_id
                    );

                    __syncwarp();
                }
                if (next_u != UINT8_MAX) exit_warp = true;
            }
            else
            {
#ifdef DEBUG
                if (lane_id == 0) printf("warp_id=%d, new level depth=%d\n", warp_id, depth[warp_id]);
                __syncwarp();
#endif
                set_next_u_ctx(qctx,
                    mapped_vs[warp_id],
                    start[warp_id],
                    intersection_input_sizes[warp_id],
                    tries_vsizes,
                    order[warp_id].u[depth[warp_id]],
                    min_offs[warp_id],
                    mask_index[warp_id],
                    s_utils,
                    warp_id,
                    lane_id
                );
                __syncwarp();

                if (C_LB_ENABLE && intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]] > 1024)
                {
                    uint32_t num_warp = DIV_CEIL(intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]], 32);
                    cudaError_t cucheck_err = cudaSuccess;
                    if (lane_id == 0)
                    {
                        cucheck_err = cudaMalloc(&next_ptr[warp_id], sizeof(uint32_t) * depth[warp_id] * num_warp);
                    }
                    __shfl_sync(0xffffffff, cucheck_err, 0u);

                    if (cucheck_err == cudaSuccess)
                    {
                        for (uint32_t i = lane_id; i < num_warp; i += WARP_SIZE)
                        {
                            for (uint32_t j = 0; j < depth[warp_id]; j++)
                                next_ptr[warp_id][i * depth[warp_id] + j] = result_queue[warp_id][order[warp_id].u[j]][queue_pos[warp_id][order[warp_id].u[j]]];
                        }
                        __syncwarp();

                        if (lane_id == 0)
                        {
                            cudaStream_t s;
                            cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
                            uint8_t temp_order_u = order[warp_id].u[depth[warp_id]];
                            order[warp_id].u[depth[warp_id]] = UINT8_MAX;
                            atomicOr(lb_triggered, 1u);

                            joinDFSGroupKernelKernelNeuGN<<<DIV_CEIL(num_warp, EGSM_FUSION_POST_JOIN_MAX_WARPS_PER_BLOCK), JOIN_BLOCK_DIM, 0, s>>>(
                                qctx,
                                next_ptr[warp_id],
                                num_warp,
                                new_res,
                                max_new_res_size,
                                new_res_size,
                                order[warp_id],
                                temp_order_u,
                                min_offs[warp_id][temp_order_u],
                                max_depth,
                                only_one_group,
                                pending_count,
                                stop_on_first,
                                count_fms,
                                find_first_flag,
                                fms_counter,
                                nullptr, 0, false, true
                            );
                            cudaErrorCheckInKernel(cudaGetLastError());
                            freeMemoryNeuGN<<<1, WARP_SIZE, 0, s>>>(next_ptr[warp_id]);
                            cudaErrorCheckInKernel(cudaGetLastError());
                            cudaStreamDestroy(s);

                            order[warp_id].u[depth[warp_id]] = temp_order_u;
                            queue_pos[warp_id][order[warp_id].u[depth[warp_id]]] = queue_size[warp_id][order[warp_id].u[depth[warp_id]]];
                            start[warp_id][order[warp_id].u[depth[warp_id]]] = intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]];
                        }
                    }
                    else
                    {
                        if (lane_id == 0)
                        {
                            const char *err_str = cudaGetErrorString(cucheck_err);
                            printf("Skip load balancing due to %s at %s (%d)\n", err_str, __FILE__, __LINE__);
                        }
                    }
                    __syncwarp();
                }
            }
        }
        __syncwarp();

        if (fusionPostJoinAbortWarpRequested(abort_flag) || findFirstAlreadySet(stop_on_first, find_first_flag) || (only_one_group && *new_res_size >= max_new_res_size)) return;
        __syncwarp();

        if (queue_pos[warp_id][order[warp_id].u[depth[warp_id]]] >= queue_size[warp_id][order[warp_id].u[depth[warp_id]]])
        {
            if (start[warp_id][order[warp_id].u[depth[warp_id]]] >= intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]])
            {
                // no more intersection to do, backtrack
                if (lane_id == 0)
                {
#ifdef DEBUG
                    printf("warp_id=%d, backtrack depth %d->%d\n", warp_id, depth[warp_id], depth[warp_id] - 1);
#endif
                    queue_pos[warp_id][order[warp_id].u[depth[warp_id]]] = 0u;
                    queue_size[warp_id][order[warp_id].u[depth[warp_id]]] = 0u;
                    start[warp_id][order[warp_id].u[depth[warp_id]]] = 0u;
                }
                __syncwarp();
                unmap_u_ctx(qctx,
                    order[warp_id].u[depth[warp_id]],
                    mapped_vs[warp_id], intersection_input[warp_id], intersection_input_sizes[warp_id],
                    s_utils, warp_id, lane_id, mq_tries_ctx(qctx)
                );
                __syncwarp();
                if (lane_id == 0)
                {
                    if (intersection_input[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]] == NULL)
                    {
                        intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]] = UINT32_MAX;
                    }
                    num_partial_results[warp_id][depth[warp_id] - 1] += num_partial_results[warp_id][depth[warp_id]];

                    num_partial_results[warp_id][depth[warp_id]] = 0u;

                    mapped_vs[warp_id] &= (~(QUERY_MASK_BIT(order[warp_id].u[depth[warp_id]])));
                    order[warp_id].u[depth[warp_id]] = UINT8_MAX;

                    while (mask_index[warp_id] > 0 && ((~mapped_vs[warp_id]) & mq_plan_ctx(qctx).masks_[mask_index[warp_id] - 1]))
                    {
                        mask_index[warp_id] --;
                        //printf("unset mask %d\n", mask_index[warp_id]);
                    }
                    depth[warp_id]--;
                }
                __syncwarp();

                if (depth[warp_id] >= initial_depth[warp_id])
                {
                    if (lane_id == 0)
                    {
                        queue_pos[warp_id][order[warp_id].u[depth[warp_id]]]++;
                        //printf("depth=%d, order=%d\n", depth[warp_id], order[warp_id].u[depth[warp_id]]);
                        if (queue_pos[warp_id][order[warp_id].u[depth[warp_id]]] >= queue_size[warp_id][order[warp_id].u[depth[warp_id]]])
                        {
                            cur_v = UINT32_MAX;
                        }
                        else
                        {
                            // map a new v to u
                            cur_v = result_queue[warp_id][order[warp_id].u[depth[warp_id]]][queue_pos[warp_id][order[warp_id].u[depth[warp_id]]]];
                        }
                    }
                    __syncwarp();
                    if (fusionPostJoinAbortWarpRequested(abort_flag) || findFirstAlreadySet(stop_on_first, find_first_flag) || (only_one_group && *new_res_size >= max_new_res_size)) return;
                    cur_v = __shfl_sync(0xffffffff, cur_v, 0);
#ifdef DEBUG
                    if (lane_id == 0) printf("select vertex %d, and update its neighbors\n", cur_v);
                    __syncwarp();
#endif
                    if (cur_v == UINT32_MAX) continue;
                    if ((!C_LB_ENABLE) || depth[warp_id] - initial_depth[warp_id] <= 1 || num_partial_results[warp_id][depth[warp_id]] < 1000000)
                    {
                        map_new_v_ctx(qctx,
                            order[warp_id].u[depth[warp_id]], cur_v,
                            mapped_vs[warp_id], intersection_input[warp_id], intersection_input_sizes[warp_id],
                            s_utils, warp_id, lane_id
                        );
                    }
                    else
                    {
                        cudaError_t cucheck_err = cudaSuccess;
                        if (lane_id == 0)
                        {
                            //if (lane_id == 0) printf("xxtrigger %lu %d\n", global_warp_id, depth[warp_id]);
                            uint32_t max_size = queue_size[warp_id][order[warp_id].u[depth[warp_id]]] - queue_pos[warp_id][order[warp_id].u[depth[warp_id]]] + intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]] - start[warp_id][order[warp_id].u[depth[warp_id]]];
                            cucheck_err = cudaMalloc(&(next_ptr[warp_id]), sizeof(uint32_t) * (depth[warp_id] + 1) * max_size);
                        }
                        __shfl_sync(0xffffffff, cucheck_err, 0u);

                        if (cucheck_err == cudaSuccess)
                        {
                            // do other intersection
                            if (lane_id + queue_pos[warp_id][order[warp_id].u[depth[warp_id]]] < queue_size[warp_id][order[warp_id].u[depth[warp_id]]])
                            {
                                for (uint8_t j = 0; j < depth[warp_id]; j++)
                                {
                                    next_ptr[warp_id][lane_id * (depth[warp_id] + 1) + j] = result_queue[warp_id][order[warp_id].u[j]][queue_pos[warp_id][order[warp_id].u[j]]];
                                }
                                next_ptr[warp_id][lane_id * (depth[warp_id] + 1) + depth[warp_id]] = result_queue[warp_id][order[warp_id].u[depth[warp_id]]][queue_pos[warp_id][order[warp_id].u[depth[warp_id]]] + lane_id];
                            }
                            __syncwarp();
                            next_partial_result_progress[warp_id] = queue_size[warp_id][order[warp_id].u[depth[warp_id]]] - queue_pos[warp_id][order[warp_id].u[depth[warp_id]]];

                            while (start[warp_id][order[warp_id].u[depth[warp_id]]] < intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]])
                            {
                                if (fusionPostJoinAbortWarpRequested(abort_flag)) return;
                                bool found = false;
                                __syncwarp();
                                const uint32_t *min_array =
                                    intersection_input[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]] == NULL ?
                                    mq_tries_ctx(qctx).compacted_vs_ + min_offs[warp_id][order[warp_id].u[depth[warp_id]]] * mq_max_l_freq_ctx(qctx) :
                                    intersection_input[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]];

                                const uint32_t& elem_index = start[warp_id][order[warp_id].u[depth[warp_id]]] + lane_id;

                                const bool fms_valid_step = elem_index < intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]];
                                countEnumerationStep(count_fms, find_first_flag, fms_counter,
                    fms_valid_step ? min_array[elem_index] : 0u, fms_valid_step);

                                found = gpuIntersection_ctx(qctx,
                                    intersection_input[warp_id],
                                    intersection_input_sizes[warp_id],
                                    min_array,
                                    min_offs[warp_id][order[warp_id].u[depth[warp_id]]],
                                    start[warp_id][order[warp_id].u[depth[warp_id]]],
                                    mq_order_offs_ctx(qctx)[order[warp_id].u[depth[warp_id]]],
                                    mq_order_offs_ctx(qctx)[order[warp_id].u[depth[warp_id]] + 1],
                                    lane_id
                                );
                                __syncwarp();
                                if (found)
                                {
                                    for (uint8_t i = 0u; i < depth[warp_id]; i++)
                                    {
                                        if (result_queue[warp_id][order[warp_id].u[i]][queue_pos[warp_id][order[warp_id].u[i]]] == min_array[elem_index])
                                        {
                                            found = false;
                                            break;
                                        }
                                    }
                                }
                                __syncwarp();
                                if (found)
                                {
                                    auto group = cooperative_groups::coalesced_threads();
                                    auto rank = group.thread_rank();
                                    for (uint8_t j = 0; j < depth[warp_id]; j++)
                                    {
                                        next_ptr[warp_id][(next_partial_result_progress[warp_id] + rank) * (depth[warp_id] + 1) + j] = result_queue[warp_id][order[warp_id].u[j]][queue_pos[warp_id][order[warp_id].u[j]]];
                                    }
                                    next_ptr[warp_id][(next_partial_result_progress[warp_id] + rank) * (depth[warp_id] + 1) + depth[warp_id]] = min_array[elem_index];
                                    if (rank == 0)
                                    {
                                        next_partial_result_progress[warp_id] += group.size();
                                    }
                                }
                                __syncwarp();
                                if (lane_id == 0)
                                {
                                    start[warp_id][order[warp_id].u[depth[warp_id]]] = min(
                                        start[warp_id][order[warp_id].u[depth[warp_id]]] + WARP_SIZE,
                                        intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]]
                                    );
                                }
                                __syncwarp();
                            }
                            __syncwarp();
                            if (lane_id == 0)
                            {
                                cudaStream_t s;
                                cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
                                atomicOr(lb_triggered, 1u);

                                joinDFSGroupKernelKernelNeuGN<<<DIV_CEIL(next_partial_result_progress[warp_id], EGSM_FUSION_POST_JOIN_MAX_WARPS_PER_BLOCK), JOIN_BLOCK_DIM, 0, s>>>(
                                    qctx,
                                    next_ptr[warp_id],
                                    next_partial_result_progress[warp_id],
                                    new_res,
                                    max_new_res_size,
                                    new_res_size,
                                    order[warp_id],
                                    UINT8_MAX,
                                    UINT8_MAX,
                                    max_depth,
                                    only_one_group,
                                    pending_count,
                                    stop_on_first,
                                    count_fms,
                                    find_first_flag,
                                    fms_counter,
                                    nullptr, 0, false, false
                                );
                                cudaErrorCheckInKernel(cudaGetLastError());
                                freeMemoryNeuGN<<<1, WARP_SIZE, 0, s>>>(next_ptr[warp_id]);
                                cudaErrorCheckInKernel(cudaGetLastError());
                                cudaStreamDestroy(s);

                                queue_pos[warp_id][order[warp_id].u[depth[warp_id]]] = queue_size[warp_id][order[warp_id].u[depth[warp_id]]];
                                start[warp_id][order[warp_id].u[depth[warp_id]]] = intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]];
                                num_partial_results[warp_id][depth[warp_id]] = 0u;
                            }
                        }
                        else
                        {
                            if (lane_id == 0)
                            {
                                const char *err_str = cudaGetErrorString(cucheck_err);
                                printf("Skip load balancing due to %s at %s (%d)\n", err_str, __FILE__, __LINE__);
                            }
                            __syncwarp();
                            map_new_v_ctx(qctx,
                                order[warp_id].u[depth[warp_id]], cur_v,
                                mapped_vs[warp_id], intersection_input[warp_id], intersection_input_sizes[warp_id],
                                s_utils, warp_id, lane_id
                            );
                        }
                        __syncwarp();
                    }
                    __syncwarp();
                }
            }
            else
            {
#ifdef DEBUG
                if (lane_id == 0) printf("warp_id=%d, start=%d, intersection_size=%d\n", warp_id, start[warp_id][order[warp_id].u[depth[warp_id]]], intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]]);
                __syncwarp();
#endif
                // need to start/continue the intersection
                bool found;
                if (lane_id == 0)
                {
                    queue_pos[warp_id][order[warp_id].u[depth[warp_id]]] = 0u;
                    queue_size[warp_id][order[warp_id].u[depth[warp_id]]] = 0u;
                }
                __syncwarp();
                const uint32_t *min_array =
                    intersection_input[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]] == NULL ?
                    mq_tries_ctx(qctx).compacted_vs_ + min_offs[warp_id][order[warp_id].u[depth[warp_id]]] * mq_max_l_freq_ctx(qctx) :
                    intersection_input[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]];

                const uint32_t& elem_index = start[warp_id][order[warp_id].u[depth[warp_id]]] + lane_id;

                if (fusionPostJoinAbortWarpRequested(abort_flag) || findFirstAlreadySet(stop_on_first, find_first_flag) || (only_one_group && *new_res_size >= max_new_res_size)) return;
                const bool fms_valid_step = elem_index < intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]];
                countEnumerationStep(count_fms, find_first_flag, fms_counter,
                    fms_valid_step ? min_array[elem_index] : 0u, fms_valid_step);

                found = gpuIntersection_ctx(qctx,
                    intersection_input[warp_id],
                    intersection_input_sizes[warp_id],
                    min_array,
                    min_offs[warp_id][order[warp_id].u[depth[warp_id]]],
                    start[warp_id][order[warp_id].u[depth[warp_id]]],
                    mq_order_offs_ctx(qctx)[order[warp_id].u[depth[warp_id]]],
                    mq_order_offs_ctx(qctx)[order[warp_id].u[depth[warp_id]] + 1],
                    lane_id
                );
                __syncwarp();
                // check if the vertex has already been visited
                if (found)
                {
                    for (uint8_t i = 0u; i < depth[warp_id]; i++)
                    {
                        if (result_queue[warp_id][order[warp_id].u[i]][queue_pos[warp_id][order[warp_id].u[i]]] == min_array[elem_index])
                        {
                            found = false;
                            break;
                        }
                    }
                }
                __syncwarp();
                if (found)
                {
#ifdef DEBUG
                    printf("found %u\n", min_array[elem_index]);
#endif
                    auto group = cooperative_groups::coalesced_threads();
                    auto rank = group.thread_rank();
                    if (depth[warp_id] == max_depth - 1)
                    {
                        const uint8_t current_u = order[warp_id].u[depth[warp_id]];
                        const uint8_t final_count = static_cast<uint8_t>(group.size());
                        result_queue[warp_id][current_u][rank] = min_array[elem_index];
                        group.sync();

                        if (rank == 0)
                        {
                            const bool use_neug_for_current_depth =
                                use_neug && (depth[warp_id] == initial_depth[warp_id]);
                            sort_candidates_by_neugn_score_single_thread(
                                result_queue[warp_id][current_u],
                                final_count,
                                (use_neug_for_current_depth && neug_logits != nullptr) ? (neug_logits + global_warp_id * neug_vocab) : nullptr,
                                neug_vocab,
                                use_neug_for_current_depth);

                            for (uint8_t cand_i = 0u; cand_i < final_count; ++cand_i)
                            {
                                if (findFirstAlreadySet(stop_on_first, find_first_flag) ||
                                    (only_one_group && *new_res_size >= max_new_res_size))
                                {
                                    break;
                                }

                                const uint32_t selected_candidate = result_queue[warp_id][current_u][cand_i];
                                unsigned long long int write_pos = 0ul;
                                bool write_match = true;
                                if (stop_on_first)
                                {
                                    write_match = egsmClaimComponentMatch(find_first_flag, selected_candidate);
                                    if (write_match)
                                    {
                                        write_pos = atomicAdd(new_res_size, 1ul);
                                    }
                                }
                                else
                                {
                                    write_pos = atomicAdd(new_res_size, 1ul);
                                }
                                if (write_match && only_one_group)
                                {
                                    if (write_pos >= max_new_res_size)
                                    {
                                        atomicMin(new_res_size, max_new_res_size);
                                        continue;
                                    }
                                    for (uint32_t j = 0; j < max_depth; j++)
                                    {
                                        if (j != depth[warp_id])
                                            C_MEMPOOL.array_[(new_res + write_pos * max_depth + mq_plan_ctx(qctx).res_pos[order[warp_id].u[j]]) % C_MEMPOOL.capability_] = result_queue[warp_id][order[warp_id].u[j]][queue_pos[warp_id][order[warp_id].u[j]]];
                                        else
                                            C_MEMPOOL.array_[(new_res + write_pos * max_depth + mq_plan_ctx(qctx).res_pos[order[warp_id].u[j]]) % C_MEMPOOL.capability_] = selected_candidate;
                                    }
                                }
                            }
                        }
                    }
                    else
                    {
                        result_queue[warp_id][order[warp_id].u[depth[warp_id]]][rank] = min_array[elem_index];

                        if (0 == rank) {
                            queue_pos[warp_id][order[warp_id].u[depth[warp_id]]] = 0u;
                            queue_size[warp_id][order[warp_id].u[depth[warp_id]]] = group.size();
                        }
                    }
                }
                __syncwarp();
                if (fusionPostJoinAbortWarpRequested(abort_flag) || findFirstAlreadySet(stop_on_first, find_first_flag) || (only_one_group && *new_res_size >= max_new_res_size)) return;

                __syncwarp();
                if (lane_id == 0)
                {
                    num_partial_results[warp_id][depth[warp_id]] += 1;
                    start[warp_id][order[warp_id].u[depth[warp_id]]] = min(start[warp_id][order[warp_id].u[depth[warp_id]]] + WARP_SIZE,
                        intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]]);
#ifdef DEBUG
                    if (lane_id == 0) printf("warp_id=%d, start=%d, intersection_size=%d\n", warp_id, start[warp_id][order[warp_id].u[depth[warp_id]]], intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]]);
#endif
                }
                __syncwarp();
                if (depth[warp_id] < max_depth - 1 && queue_size[warp_id][order[warp_id].u[depth[warp_id]]] > 0)
                {
                    const bool use_neug_for_current_depth =
                        use_neug && (depth[warp_id] == initial_depth[warp_id]);
                    sort_candidates_by_neugn_score(
                        result_queue[warp_id][order[warp_id].u[depth[warp_id]]],
                        queue_size[warp_id][order[warp_id].u[depth[warp_id]]],
                        (use_neug_for_current_depth && neug_logits != nullptr) ? (neug_logits + global_warp_id * neug_vocab) : nullptr,
                        neug_vocab,
                        use_neug_for_current_depth,
                        lane_id,
                        global_warp_id,
                        static_cast<int>(depth[warp_id]),
                        order[warp_id].u[depth[warp_id]]);
                    // update intersection_input and intersection_input_sizes for unmapped vertices
                    uint32_t cur_v = result_queue[warp_id][order[warp_id].u[depth[warp_id]]][0];
#ifdef DEBUG
                    if (lane_id == 0) printf("map %d to %d\n", order[warp_id].u[depth[warp_id]], cur_v);
                    __syncwarp();
#endif
                    map_new_v_ctx(qctx,
                        order[warp_id].u[depth[warp_id]],
                        cur_v,
                        mapped_vs[warp_id],
                        intersection_input[warp_id],
                        intersection_input_sizes[warp_id],
                        s_utils,
                        warp_id,
                        lane_id
                    );
                    if (lane_id == 0)
                    {
                        depth[warp_id] ++;
#ifdef DEBUG
                        printf("next level depth: %d->%d\n", depth[warp_id] - 1, depth[warp_id]);
#endif
                    }
                }
            }
        }
        else
        {
            if (lane_id == 0)
            {
#ifdef DEBUG
                printf("move to queue_pos=%d, next candidate=%d, at depth=%d\n", queue_pos[warp_id][order[warp_id].u[depth[warp_id]]], result_queue[warp_id][order[warp_id].u[depth[warp_id]]][queue_pos[warp_id][order[warp_id].u[depth[warp_id]]]], depth[warp_id]);
#endif
                depth[warp_id] ++;
            }
        }
        __syncwarp();
    }

}

// Warp-subset copy helper for intra-block fusion.  It intentionally avoids
// block-wide __syncthreads(); only the supplied 128-thread tile participates.
__forceinline__ __device__ void copyUtilsContextToWarpGroup(
    const MQDeviceQueryContext *qctx,
    GraphUtils &s_utils,
    cooperative_groups::thread_block_tile<128> group)
{
    const uint32_t local_tid = static_cast<uint32_t>(group.thread_rank());
    const uint32_t group_size = static_cast<uint32_t>(group.size());
    if (qctx == nullptr) {
        for (uint32_t i = local_tid; i < MAX_VCOUNT * MAX_VCOUNT; i += group_size) {
            s_utils.eidx_[i] = C_UTILS.eidx_[i];
        }
        for (uint32_t i = local_tid; i < MAX_VCOUNT; i += group_size) {
            s_utils.nbrbits_[i] = C_UTILS.nbrbits_[i];
        }
        group.sync();
        return;
    }
    for (uint32_t i = local_tid; i < MAX_VCOUNT * MAX_VCOUNT; i += group_size) {
        s_utils.eidx_[i] = qctx->utils.eidx_[i];
    }
    for (uint32_t i = local_tid; i < MAX_VCOUNT; i += group_size) {
        s_utils.nbrbits_[i] = qctx->utils.nbrbits_[i];
    }
    group.sync();
}



// Preemptive-yield helper for warp-level intra-block fusion.  The Linear
// 128-thread tile sets *linear_done when its Tensor Core tile is complete.  A
// DFS warp that observes this flag records the first unfinished local row offset
// and returns.  This is additive; the original DFS paths do not call it.
__forceinline__ __device__ bool fusionPostJoinWarpSubsetShouldYield(
    volatile unsigned int *linear_done,
    unsigned long long int *first_unfinished_local,
    unsigned long long int local_warp_id,
    uint32_t lane_id)
{
    if (linear_done != nullptr && (*linear_done != 0u)) {
        if (lane_id == 0u && first_unfinished_local != nullptr) {
            atomicMin(first_unfinished_local, local_warp_id);
        }
        return true;
    }
    return false;
}

// Intra-block post-join worker.  Only one 128-thread tile participates, and
// its four local warps are mapped to four prefix rows.  This is additive: the
// original block-scope postJoinExpandChunkDevice above remains unchanged.
__device__ void postJoinExpandChunkWarpSubsetDevice(
    const MQDeviceQueryContext *qctx,
    PoolElem res,
    unsigned long long int row_begin,
    unsigned long long int row_count,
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
    unsigned int fused_block_idx,
    cooperative_groups::thread_block_tile<128> dfs_group)
{
    if (findFirstAlreadySet(stop_on_first, find_first_flag) || (only_one_group && *new_res_size >= max_new_res_size)) return;

    __shared__ uint32_t result_queue[EGSM_FUSION_POST_JOIN_MAX_WARPS_PER_BLOCK][MAX_VCOUNT][WARP_SIZE];
    __shared__ uint8_t queue_pos[EGSM_FUSION_POST_JOIN_MAX_WARPS_PER_BLOCK][MAX_VCOUNT];
    __shared__ uint8_t queue_size[EGSM_FUSION_POST_JOIN_MAX_WARPS_PER_BLOCK][MAX_VCOUNT];
    __shared__ uint32_t *intersection_input[EGSM_FUSION_POST_JOIN_MAX_WARPS_PER_BLOCK][MAX_ECOUNT * 2];
    __shared__ uint32_t intersection_input_sizes[EGSM_FUSION_POST_JOIN_MAX_WARPS_PER_BLOCK][MAX_ECOUNT * 2];
    __shared__ uint32_t start[EGSM_FUSION_POST_JOIN_MAX_WARPS_PER_BLOCK][MAX_VCOUNT];
    __shared__ int8_t depth[EGSM_FUSION_POST_JOIN_MAX_WARPS_PER_BLOCK];
    __shared__ int8_t initial_depth[EGSM_FUSION_POST_JOIN_MAX_WARPS_PER_BLOCK];
    __shared__ int8_t mask_index[EGSM_FUSION_POST_JOIN_MAX_WARPS_PER_BLOCK];

    __shared__ uint32_t num_partial_results[EGSM_FUSION_POST_JOIN_MAX_WARPS_PER_BLOCK][MAX_VCOUNT];
    __shared__ unsigned long long int next_partial_result_progress[EGSM_FUSION_POST_JOIN_MAX_WARPS_PER_BLOCK];
    __shared__ uint32_t *next_ptr[EGSM_FUSION_POST_JOIN_MAX_WARPS_PER_BLOCK];

    // dynamic ordering
    __shared__ InitialOrder order[EGSM_FUSION_POST_JOIN_MAX_WARPS_PER_BLOCK];
    __shared__ query_mask_t mapped_vs[EGSM_FUSION_POST_JOIN_MAX_WARPS_PER_BLOCK];
    __shared__ uint8_t min_offs[EGSM_FUSION_POST_JOIN_MAX_WARPS_PER_BLOCK][MAX_VCOUNT];

    __shared__ GraphUtils s_utils;
    __shared__ uint32_t tries_vsizes[MAX_ECOUNT * 2];

    const uint32_t local_tid = static_cast<uint32_t>(dfs_group.thread_rank());
    const uint32_t warp_id = local_tid / WARP_SIZE;
    const uint32_t lane_id = local_tid % WARP_SIZE;
    constexpr uint32_t runtime_warps_per_block = 4u;
    if (warp_id >= runtime_warps_per_block) return;
    unsigned long long int local_warp_id =
        static_cast<unsigned long long int>(fused_block_idx) * runtime_warps_per_block + warp_id;
    uint32_t cur_v;

    copyUtilsContextToWarpGroup(qctx, s_utils, dfs_group);
    // move data to shared memory using only the DFS warp-group
    for (uint32_t i = local_tid; i < mq_num_eq_ctx(qctx) * 2; i += static_cast<uint32_t>(dfs_group.size()))
    {
        tries_vsizes[i] = mq_tries_ctx(qctx).compacted_vs_sizes_[i];
    }
    dfs_group.sync();

    if (local_warp_id >= row_count)
    {
        return;
    }

    const unsigned long long int global_warp_id = row_begin + local_warp_id;

    // initialize shared data
    for (uint32_t i = lane_id; i < MAX_ECOUNT * 2; i += WARP_SIZE)
    {
        intersection_input[warp_id][i] = NULL;
        intersection_input_sizes[warp_id][i] = UINT32_MAX;
    }
    __syncwarp();

    // build order, mapped_vs, depth
    {
        if (lane_id < MAX_VCOUNT)
        {
            order[warp_id].u[lane_id] = initial_order.u[lane_id];
        }
        __syncwarp();
        query_mask_t bitmap = 0u;
        if (lane_id < mq_num_vq_ctx(qctx))
        {
            if (order[warp_id].u[lane_id] != UINT8_MAX)
            {
                bitmap = (QUERY_MASK_BIT(order[warp_id].u[lane_id]));
            }
        }
        __syncwarp();
        // reduce bitmap to get mapped_vs
        for (uint32_t i = 1; i < WARP_SIZE; i *= 2)
        {
            bitmap += __shfl_down_sync(0xffffffff, bitmap, i);
        }
        __syncwarp();
        if (lane_id == 0)
        {
            mapped_vs[warp_id] = bitmap;
            initial_depth[warp_id] = __popc(mapped_vs[warp_id]);
            depth[warp_id] = __popc(mapped_vs[warp_id]);
            mask_index[warp_id] = 0;
        }
        __syncwarp();
    }

    if (findFirstAlreadySet(stop_on_first, find_first_flag) || (only_one_group && *new_res_size >= max_new_res_size)) return;
    // fill in the initial partial result
    if (lane_id < depth[warp_id])
    {
        result_queue[warp_id][order[warp_id].u[lane_id]][order[warp_id].u[lane_id]] =
            C_MEMPOOL.array_[(res + global_warp_id * depth[warp_id] + lane_id) % C_MEMPOOL.capability_];
    }
    __syncwarp();
    if (lane_id < mq_num_vq_ctx(qctx))
    {
        queue_pos[warp_id][lane_id] =
            ((QUERY_MASK_BIT(lane_id)) & mapped_vs[warp_id]) ?
            lane_id : 0u;
        queue_size[warp_id][lane_id] =
            ((QUERY_MASK_BIT(lane_id)) & mapped_vs[warp_id]) ?
            lane_id + 1 : 0u;
        start[warp_id][lane_id] = 0u;
        min_offs[warp_id][lane_id] = UINT8_MAX;
        num_partial_results[warp_id][lane_id] = 0u;
    }
    __syncwarp();

    // set the intersection_input and intersection_input_sizes
    for (uint8_t i = 0u; i < depth[warp_id]; i++)
    {
        map_new_v_ctx(qctx,
            order[warp_id].u[i],
            result_queue[warp_id][order[warp_id].u[i]][queue_pos[warp_id][order[warp_id].u[i]]],
            mapped_vs[warp_id],
            intersection_input[warp_id], intersection_input_sizes[warp_id],
            s_utils,
            warp_id,
            lane_id);
    }
    __syncwarp();

    bool exit_warp = false;
    // enumeration
    while (depth[warp_id] >= initial_depth[warp_id])
    {
        __syncwarp();
        if (findFirstAlreadySet(stop_on_first, find_first_flag) || (only_one_group && *new_res_size >= max_new_res_size)) return;
        if (order[warp_id].u[depth[warp_id]] == UINT8_MAX)
        {
            // map a new query vertex, determine arrays to be intersect.
            if (depth[warp_id] == initial_depth[warp_id])
            {
                if (exit_warp) break;
#ifdef DEBUG
                if (lane_id == 0) printf("warp_id=%d, new level depth=%d\n", warp_id, depth[warp_id]);
#endif
                if (next_u != UINT8_MAX)
                {
                    if (lane_id == 0)
                    {
                        order[warp_id].u[depth[warp_id]] = next_u;
                        min_offs[warp_id][order[warp_id].u[depth[warp_id]]] = next_u_min_off;
                        mapped_vs[warp_id] |= (QUERY_MASK_BIT(order[warp_id].u[depth[warp_id]]));
                        start[warp_id][order[warp_id].u[depth[warp_id]]] =
                            partition_next_u ? global_warp_id * WARP_SIZE : 0u;

                        if (intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]] == UINT32_MAX)
                        {
                            intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]] =
                                partition_next_u ?
                                min(tries_vsizes[min_offs[warp_id][order[warp_id].u[depth[warp_id]]]],
                                    start[warp_id][order[warp_id].u[depth[warp_id]]] + WARP_SIZE) :
                                tries_vsizes[min_offs[warp_id][order[warp_id].u[depth[warp_id]]]];
                        }
                        else if (partition_next_u)
                        {
                            intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]] =
                                min(intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]],
                                    start[warp_id][order[warp_id].u[depth[warp_id]]] + WARP_SIZE);
                        }
                    }
                    __syncwarp();
                    if (start[warp_id][order[warp_id].u[depth[warp_id]]] >= intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]])
                    {
                        break;
                    }
                }
                else
                {
                    set_next_u_ctx(qctx,
                        mapped_vs[warp_id], start[warp_id],
                        intersection_input_sizes[warp_id], tries_vsizes,
                        order[warp_id].u[depth[warp_id]], min_offs[warp_id],
                        mask_index[warp_id],
                        s_utils, warp_id, lane_id
                    );

                    __syncwarp();
                }
                if (next_u != UINT8_MAX) exit_warp = true;
            }
            else
            {
#ifdef DEBUG
                if (lane_id == 0) printf("warp_id=%d, new level depth=%d\n", warp_id, depth[warp_id]);
                __syncwarp();
#endif
                set_next_u_ctx(qctx,
                    mapped_vs[warp_id],
                    start[warp_id],
                    intersection_input_sizes[warp_id],
                    tries_vsizes,
                    order[warp_id].u[depth[warp_id]],
                    min_offs[warp_id],
                    mask_index[warp_id],
                    s_utils,
                    warp_id,
                    lane_id
                );
                __syncwarp();

                if (C_LB_ENABLE && intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]] > 1024)
                {
                    uint32_t num_warp = DIV_CEIL(intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]], 32);
                    cudaError_t cucheck_err = cudaSuccess;
                    if (lane_id == 0)
                    {
                        cucheck_err = cudaMalloc(&next_ptr[warp_id], sizeof(uint32_t) * depth[warp_id] * num_warp);
                    }
                    __shfl_sync(0xffffffff, cucheck_err, 0u);

                    if (cucheck_err == cudaSuccess)
                    {
                        for (uint32_t i = lane_id; i < num_warp; i += WARP_SIZE)
                        {
                            for (uint32_t j = 0; j < depth[warp_id]; j++)
                                next_ptr[warp_id][i * depth[warp_id] + j] = result_queue[warp_id][order[warp_id].u[j]][queue_pos[warp_id][order[warp_id].u[j]]];
                        }
                        __syncwarp();

                        if (lane_id == 0)
                        {
                            cudaStream_t s;
                            cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
                            uint8_t temp_order_u = order[warp_id].u[depth[warp_id]];
                            order[warp_id].u[depth[warp_id]] = UINT8_MAX;
                            atomicOr(lb_triggered, 1u);

                            joinDFSGroupKernelKernelNeuGN<<<DIV_CEIL(num_warp, EGSM_FUSION_POST_JOIN_MAX_WARPS_PER_BLOCK), JOIN_BLOCK_DIM, 0, s>>>(
                                qctx,
                                next_ptr[warp_id],
                                num_warp,
                                new_res,
                                max_new_res_size,
                                new_res_size,
                                order[warp_id],
                                temp_order_u,
                                min_offs[warp_id][temp_order_u],
                                max_depth,
                                only_one_group,
                                pending_count,
                                stop_on_first,
                                count_fms,
                                find_first_flag,
                                fms_counter,
                                nullptr, 0, false, true
                            );
                            cudaErrorCheckInKernel(cudaGetLastError());
                            freeMemoryNeuGN<<<1, WARP_SIZE, 0, s>>>(next_ptr[warp_id]);
                            cudaErrorCheckInKernel(cudaGetLastError());
                            cudaStreamDestroy(s);

                            order[warp_id].u[depth[warp_id]] = temp_order_u;
                            queue_pos[warp_id][order[warp_id].u[depth[warp_id]]] = queue_size[warp_id][order[warp_id].u[depth[warp_id]]];
                            start[warp_id][order[warp_id].u[depth[warp_id]]] = intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]];
                        }
                    }
                    else
                    {
                        if (lane_id == 0)
                        {
                            const char *err_str = cudaGetErrorString(cucheck_err);
                            printf("Skip load balancing due to %s at %s (%d)\n", err_str, __FILE__, __LINE__);
                        }
                    }
                    __syncwarp();
                }
            }
        }
        __syncwarp();

        if (findFirstAlreadySet(stop_on_first, find_first_flag) || (only_one_group && *new_res_size >= max_new_res_size)) return;
        __syncwarp();

        if (queue_pos[warp_id][order[warp_id].u[depth[warp_id]]] >= queue_size[warp_id][order[warp_id].u[depth[warp_id]]])
        {
            if (start[warp_id][order[warp_id].u[depth[warp_id]]] >= intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]])
            {
                // no more intersection to do, backtrack
                if (lane_id == 0)
                {
#ifdef DEBUG
                    printf("warp_id=%d, backtrack depth %d->%d\n", warp_id, depth[warp_id], depth[warp_id] - 1);
#endif
                    queue_pos[warp_id][order[warp_id].u[depth[warp_id]]] = 0u;
                    queue_size[warp_id][order[warp_id].u[depth[warp_id]]] = 0u;
                    start[warp_id][order[warp_id].u[depth[warp_id]]] = 0u;
                }
                __syncwarp();
                unmap_u_ctx(qctx,
                    order[warp_id].u[depth[warp_id]],
                    mapped_vs[warp_id], intersection_input[warp_id], intersection_input_sizes[warp_id],
                    s_utils, warp_id, lane_id, mq_tries_ctx(qctx)
                );
                __syncwarp();
                if (lane_id == 0)
                {
                    if (intersection_input[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]] == NULL)
                    {
                        intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]] = UINT32_MAX;
                    }
                    num_partial_results[warp_id][depth[warp_id] - 1] += num_partial_results[warp_id][depth[warp_id]];

                    num_partial_results[warp_id][depth[warp_id]] = 0u;

                    mapped_vs[warp_id] &= (~(QUERY_MASK_BIT(order[warp_id].u[depth[warp_id]])));
                    order[warp_id].u[depth[warp_id]] = UINT8_MAX;

                    while (mask_index[warp_id] > 0 && ((~mapped_vs[warp_id]) & mq_plan_ctx(qctx).masks_[mask_index[warp_id] - 1]))
                    {
                        mask_index[warp_id] --;
                        //printf("unset mask %d\n", mask_index[warp_id]);
                    }
                    depth[warp_id]--;
                }
                __syncwarp();

                if (depth[warp_id] >= initial_depth[warp_id])
                {
                    if (lane_id == 0)
                    {
                        queue_pos[warp_id][order[warp_id].u[depth[warp_id]]]++;
                        //printf("depth=%d, order=%d\n", depth[warp_id], order[warp_id].u[depth[warp_id]]);
                        if (queue_pos[warp_id][order[warp_id].u[depth[warp_id]]] >= queue_size[warp_id][order[warp_id].u[depth[warp_id]]])
                        {
                            cur_v = UINT32_MAX;
                        }
                        else
                        {
                            // map a new v to u
                            cur_v = result_queue[warp_id][order[warp_id].u[depth[warp_id]]][queue_pos[warp_id][order[warp_id].u[depth[warp_id]]]];
                        }
                    }
                    __syncwarp();
                    if (findFirstAlreadySet(stop_on_first, find_first_flag) || (only_one_group && *new_res_size >= max_new_res_size)) return;
                    cur_v = __shfl_sync(0xffffffff, cur_v, 0);
#ifdef DEBUG
                    if (lane_id == 0) printf("select vertex %d, and update its neighbors\n", cur_v);
                    __syncwarp();
#endif
                    if (cur_v == UINT32_MAX) continue;
                    if ((!C_LB_ENABLE) || depth[warp_id] - initial_depth[warp_id] <= 1 || num_partial_results[warp_id][depth[warp_id]] < 1000000)
                    {
                        map_new_v_ctx(qctx,
                            order[warp_id].u[depth[warp_id]], cur_v,
                            mapped_vs[warp_id], intersection_input[warp_id], intersection_input_sizes[warp_id],
                            s_utils, warp_id, lane_id
                        );
                    }
                    else
                    {
                        cudaError_t cucheck_err = cudaSuccess;
                        if (lane_id == 0)
                        {
                            //if (lane_id == 0) printf("xxtrigger %lu %d\n", global_warp_id, depth[warp_id]);
                            uint32_t max_size = queue_size[warp_id][order[warp_id].u[depth[warp_id]]] - queue_pos[warp_id][order[warp_id].u[depth[warp_id]]] + intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]] - start[warp_id][order[warp_id].u[depth[warp_id]]];
                            cucheck_err = cudaMalloc(&(next_ptr[warp_id]), sizeof(uint32_t) * (depth[warp_id] + 1) * max_size);
                        }
                        __shfl_sync(0xffffffff, cucheck_err, 0u);

                        if (cucheck_err == cudaSuccess)
                        {
                            // do other intersection
                            if (lane_id + queue_pos[warp_id][order[warp_id].u[depth[warp_id]]] < queue_size[warp_id][order[warp_id].u[depth[warp_id]]])
                            {
                                for (uint8_t j = 0; j < depth[warp_id]; j++)
                                {
                                    next_ptr[warp_id][lane_id * (depth[warp_id] + 1) + j] = result_queue[warp_id][order[warp_id].u[j]][queue_pos[warp_id][order[warp_id].u[j]]];
                                }
                                next_ptr[warp_id][lane_id * (depth[warp_id] + 1) + depth[warp_id]] = result_queue[warp_id][order[warp_id].u[depth[warp_id]]][queue_pos[warp_id][order[warp_id].u[depth[warp_id]]] + lane_id];
                            }
                            __syncwarp();
                            next_partial_result_progress[warp_id] = queue_size[warp_id][order[warp_id].u[depth[warp_id]]] - queue_pos[warp_id][order[warp_id].u[depth[warp_id]]];

                            while (start[warp_id][order[warp_id].u[depth[warp_id]]] < intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]])
                            {
                                bool found = false;
                                __syncwarp();
                                const uint32_t *min_array =
                                    intersection_input[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]] == NULL ?
                                    mq_tries_ctx(qctx).compacted_vs_ + min_offs[warp_id][order[warp_id].u[depth[warp_id]]] * mq_max_l_freq_ctx(qctx) :
                                    intersection_input[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]];

                                const uint32_t& elem_index = start[warp_id][order[warp_id].u[depth[warp_id]]] + lane_id;

                                const bool fms_valid_step = elem_index < intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]];
                                countEnumerationStep(count_fms, find_first_flag, fms_counter,
                    fms_valid_step ? min_array[elem_index] : 0u, fms_valid_step);

                                found = gpuIntersection_ctx(qctx,
                                    intersection_input[warp_id],
                                    intersection_input_sizes[warp_id],
                                    min_array,
                                    min_offs[warp_id][order[warp_id].u[depth[warp_id]]],
                                    start[warp_id][order[warp_id].u[depth[warp_id]]],
                                    mq_order_offs_ctx(qctx)[order[warp_id].u[depth[warp_id]]],
                                    mq_order_offs_ctx(qctx)[order[warp_id].u[depth[warp_id]] + 1],
                                    lane_id
                                );
                                __syncwarp();
                                if (found)
                                {
                                    for (uint8_t i = 0u; i < depth[warp_id]; i++)
                                    {
                                        if (result_queue[warp_id][order[warp_id].u[i]][queue_pos[warp_id][order[warp_id].u[i]]] == min_array[elem_index])
                                        {
                                            found = false;
                                            break;
                                        }
                                    }
                                }
                                __syncwarp();
                                if (found)
                                {
                                    auto group = cooperative_groups::coalesced_threads();
                                    auto rank = group.thread_rank();
                                    for (uint8_t j = 0; j < depth[warp_id]; j++)
                                    {
                                        next_ptr[warp_id][(next_partial_result_progress[warp_id] + rank) * (depth[warp_id] + 1) + j] = result_queue[warp_id][order[warp_id].u[j]][queue_pos[warp_id][order[warp_id].u[j]]];
                                    }
                                    next_ptr[warp_id][(next_partial_result_progress[warp_id] + rank) * (depth[warp_id] + 1) + depth[warp_id]] = min_array[elem_index];
                                    if (rank == 0)
                                    {
                                        next_partial_result_progress[warp_id] += group.size();
                                    }
                                }
                                __syncwarp();
                                if (lane_id == 0)
                                {
                                    start[warp_id][order[warp_id].u[depth[warp_id]]] = min(
                                        start[warp_id][order[warp_id].u[depth[warp_id]]] + WARP_SIZE,
                                        intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]]
                                    );
                                }
                                __syncwarp();
                            }
                            __syncwarp();
                            if (lane_id == 0)
                            {
                                cudaStream_t s;
                                cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
                                atomicOr(lb_triggered, 1u);

                                joinDFSGroupKernelKernelNeuGN<<<DIV_CEIL(next_partial_result_progress[warp_id], EGSM_FUSION_POST_JOIN_MAX_WARPS_PER_BLOCK), JOIN_BLOCK_DIM, 0, s>>>(
                                    qctx,
                                    next_ptr[warp_id],
                                    next_partial_result_progress[warp_id],
                                    new_res,
                                    max_new_res_size,
                                    new_res_size,
                                    order[warp_id],
                                    UINT8_MAX,
                                    UINT8_MAX,
                                    max_depth,
                                    only_one_group,
                                    pending_count,
                                    stop_on_first,
                                    count_fms,
                                    find_first_flag,
                                    fms_counter,
                                    nullptr, 0, false, false
                                );
                                cudaErrorCheckInKernel(cudaGetLastError());
                                freeMemoryNeuGN<<<1, WARP_SIZE, 0, s>>>(next_ptr[warp_id]);
                                cudaErrorCheckInKernel(cudaGetLastError());
                                cudaStreamDestroy(s);

                                queue_pos[warp_id][order[warp_id].u[depth[warp_id]]] = queue_size[warp_id][order[warp_id].u[depth[warp_id]]];
                                start[warp_id][order[warp_id].u[depth[warp_id]]] = intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]];
                                num_partial_results[warp_id][depth[warp_id]] = 0u;
                            }
                        }
                        else
                        {
                            if (lane_id == 0)
                            {
                                const char *err_str = cudaGetErrorString(cucheck_err);
                                printf("Skip load balancing due to %s at %s (%d)\n", err_str, __FILE__, __LINE__);
                            }
                            __syncwarp();
                            map_new_v_ctx(qctx,
                                order[warp_id].u[depth[warp_id]], cur_v,
                                mapped_vs[warp_id], intersection_input[warp_id], intersection_input_sizes[warp_id],
                                s_utils, warp_id, lane_id
                            );
                        }
                        __syncwarp();
                    }
                    __syncwarp();
                }
            }
            else
            {
#ifdef DEBUG
                if (lane_id == 0) printf("warp_id=%d, start=%d, intersection_size=%d\n", warp_id, start[warp_id][order[warp_id].u[depth[warp_id]]], intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]]);
                __syncwarp();
#endif
                // need to start/continue the intersection
                bool found;
                if (lane_id == 0)
                {
                    queue_pos[warp_id][order[warp_id].u[depth[warp_id]]] = 0u;
                    queue_size[warp_id][order[warp_id].u[depth[warp_id]]] = 0u;
                }
                __syncwarp();
                const uint32_t *min_array =
                    intersection_input[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]] == NULL ?
                    mq_tries_ctx(qctx).compacted_vs_ + min_offs[warp_id][order[warp_id].u[depth[warp_id]]] * mq_max_l_freq_ctx(qctx) :
                    intersection_input[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]];

                const uint32_t& elem_index = start[warp_id][order[warp_id].u[depth[warp_id]]] + lane_id;

                if (findFirstAlreadySet(stop_on_first, find_first_flag) || (only_one_group && *new_res_size >= max_new_res_size)) return;
                const bool fms_valid_step = elem_index < intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]];
                countEnumerationStep(count_fms, find_first_flag, fms_counter,
                    fms_valid_step ? min_array[elem_index] : 0u, fms_valid_step);

                found = gpuIntersection_ctx(qctx,
                    intersection_input[warp_id],
                    intersection_input_sizes[warp_id],
                    min_array,
                    min_offs[warp_id][order[warp_id].u[depth[warp_id]]],
                    start[warp_id][order[warp_id].u[depth[warp_id]]],
                    mq_order_offs_ctx(qctx)[order[warp_id].u[depth[warp_id]]],
                    mq_order_offs_ctx(qctx)[order[warp_id].u[depth[warp_id]] + 1],
                    lane_id
                );
                __syncwarp();
                // check if the vertex has already been visited
                if (found)
                {
                    for (uint8_t i = 0u; i < depth[warp_id]; i++)
                    {
                        if (result_queue[warp_id][order[warp_id].u[i]][queue_pos[warp_id][order[warp_id].u[i]]] == min_array[elem_index])
                        {
                            found = false;
                            break;
                        }
                    }
                }
                __syncwarp();
                if (found)
                {
#ifdef DEBUG
                    printf("found %u\n", min_array[elem_index]);
#endif
                    auto group = cooperative_groups::coalesced_threads();
                    auto rank = group.thread_rank();
                    if (depth[warp_id] == max_depth - 1)
                    {
                        const uint8_t current_u = order[warp_id].u[depth[warp_id]];
                        const uint8_t final_count = static_cast<uint8_t>(group.size());
                        result_queue[warp_id][current_u][rank] = min_array[elem_index];
                        group.sync();

                        if (rank == 0)
                        {
                            const bool use_neug_for_current_depth =
                                use_neug && (depth[warp_id] == initial_depth[warp_id]);
                            sort_candidates_by_neugn_score_single_thread(
                                result_queue[warp_id][current_u],
                                final_count,
                                (use_neug_for_current_depth && neug_logits != nullptr) ? (neug_logits + global_warp_id * neug_vocab) : nullptr,
                                neug_vocab,
                                use_neug_for_current_depth);

                            for (uint8_t cand_i = 0u; cand_i < final_count; ++cand_i)
                            {
                                if (findFirstAlreadySet(stop_on_first, find_first_flag) ||
                                    (only_one_group && *new_res_size >= max_new_res_size))
                                {
                                    break;
                                }

                                const uint32_t selected_candidate = result_queue[warp_id][current_u][cand_i];
                                unsigned long long int write_pos = 0ul;
                                bool write_match = true;
                                if (stop_on_first)
                                {
                                    write_match = egsmClaimComponentMatch(find_first_flag, selected_candidate);
                                    if (write_match)
                                    {
                                        write_pos = atomicAdd(new_res_size, 1ul);
                                    }
                                }
                                else
                                {
                                    write_pos = atomicAdd(new_res_size, 1ul);
                                }
                                if (write_match && only_one_group)
                                {
                                    if (write_pos >= max_new_res_size)
                                    {
                                        atomicMin(new_res_size, max_new_res_size);
                                        continue;
                                    }
                                    for (uint32_t j = 0; j < max_depth; j++)
                                    {
                                        if (j != depth[warp_id])
                                            C_MEMPOOL.array_[(new_res + write_pos * max_depth + mq_plan_ctx(qctx).res_pos[order[warp_id].u[j]]) % C_MEMPOOL.capability_] = result_queue[warp_id][order[warp_id].u[j]][queue_pos[warp_id][order[warp_id].u[j]]];
                                        else
                                            C_MEMPOOL.array_[(new_res + write_pos * max_depth + mq_plan_ctx(qctx).res_pos[order[warp_id].u[j]]) % C_MEMPOOL.capability_] = selected_candidate;
                                    }
                                }
                            }
                        }
                    }
                    else
                    {
                        result_queue[warp_id][order[warp_id].u[depth[warp_id]]][rank] = min_array[elem_index];

                        if (0 == rank) {
                            queue_pos[warp_id][order[warp_id].u[depth[warp_id]]] = 0u;
                            queue_size[warp_id][order[warp_id].u[depth[warp_id]]] = group.size();
                        }
                    }
                }
                __syncwarp();
                if (findFirstAlreadySet(stop_on_first, find_first_flag) || (only_one_group && *new_res_size >= max_new_res_size)) return;

                __syncwarp();
                if (lane_id == 0)
                {
                    num_partial_results[warp_id][depth[warp_id]] += 1;
                    start[warp_id][order[warp_id].u[depth[warp_id]]] = min(start[warp_id][order[warp_id].u[depth[warp_id]]] + WARP_SIZE,
                        intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]]);
#ifdef DEBUG
                    if (lane_id == 0) printf("warp_id=%d, start=%d, intersection_size=%d\n", warp_id, start[warp_id][order[warp_id].u[depth[warp_id]]], intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]]);
#endif
                }
                __syncwarp();
                if (depth[warp_id] < max_depth - 1 && queue_size[warp_id][order[warp_id].u[depth[warp_id]]] > 0)
                {
                    const bool use_neug_for_current_depth =
                        use_neug && (depth[warp_id] == initial_depth[warp_id]);
                    sort_candidates_by_neugn_score(
                        result_queue[warp_id][order[warp_id].u[depth[warp_id]]],
                        queue_size[warp_id][order[warp_id].u[depth[warp_id]]],
                        (use_neug_for_current_depth && neug_logits != nullptr) ? (neug_logits + global_warp_id * neug_vocab) : nullptr,
                        neug_vocab,
                        use_neug_for_current_depth,
                        lane_id,
                        global_warp_id,
                        static_cast<int>(depth[warp_id]),
                        order[warp_id].u[depth[warp_id]]);
                    // update intersection_input and intersection_input_sizes for unmapped vertices
                    uint32_t cur_v = result_queue[warp_id][order[warp_id].u[depth[warp_id]]][0];
#ifdef DEBUG
                    if (lane_id == 0) printf("map %d to %d\n", order[warp_id].u[depth[warp_id]], cur_v);
                    __syncwarp();
#endif
                    map_new_v_ctx(qctx,
                        order[warp_id].u[depth[warp_id]],
                        cur_v,
                        mapped_vs[warp_id],
                        intersection_input[warp_id],
                        intersection_input_sizes[warp_id],
                        s_utils,
                        warp_id,
                        lane_id
                    );
                    if (lane_id == 0)
                    {
                        depth[warp_id] ++;
#ifdef DEBUG
                        printf("next level depth: %d->%d\n", depth[warp_id] - 1, depth[warp_id]);
#endif
                    }
                }
            }
        }
        else
        {
            if (lane_id == 0)
            {
#ifdef DEBUG
                printf("move to queue_pos=%d, next candidate=%d, at depth=%d\n", queue_pos[warp_id][order[warp_id].u[depth[warp_id]]], result_queue[warp_id][order[warp_id].u[depth[warp_id]]][queue_pos[warp_id][order[warp_id].u[depth[warp_id]]]], depth[warp_id]);
#endif
                depth[warp_id] ++;
            }
        }
        __syncwarp();
    }


}


__device__ void postJoinExpandChunkWarpSubsetPreemptiveDevice(
    const MQDeviceQueryContext *qctx,
    PoolElem res,
    unsigned long long int row_begin,
    unsigned long long int row_count,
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
    unsigned int fused_block_idx,
    cooperative_groups::thread_block_tile<128> dfs_group,
    volatile unsigned int *linear_done,
    unsigned long long int *first_unfinished_local)
{
    if (findFirstAlreadySet(stop_on_first, find_first_flag) || (only_one_group && *new_res_size >= max_new_res_size)) return;

    __shared__ uint32_t result_queue[EGSM_FUSION_POST_JOIN_MAX_WARPS_PER_BLOCK][MAX_VCOUNT][WARP_SIZE];
    __shared__ uint8_t queue_pos[EGSM_FUSION_POST_JOIN_MAX_WARPS_PER_BLOCK][MAX_VCOUNT];
    __shared__ uint8_t queue_size[EGSM_FUSION_POST_JOIN_MAX_WARPS_PER_BLOCK][MAX_VCOUNT];
    __shared__ uint32_t *intersection_input[EGSM_FUSION_POST_JOIN_MAX_WARPS_PER_BLOCK][MAX_ECOUNT * 2];
    __shared__ uint32_t intersection_input_sizes[EGSM_FUSION_POST_JOIN_MAX_WARPS_PER_BLOCK][MAX_ECOUNT * 2];
    __shared__ uint32_t start[EGSM_FUSION_POST_JOIN_MAX_WARPS_PER_BLOCK][MAX_VCOUNT];
    __shared__ int8_t depth[EGSM_FUSION_POST_JOIN_MAX_WARPS_PER_BLOCK];
    __shared__ int8_t initial_depth[EGSM_FUSION_POST_JOIN_MAX_WARPS_PER_BLOCK];
    __shared__ int8_t mask_index[EGSM_FUSION_POST_JOIN_MAX_WARPS_PER_BLOCK];

    __shared__ uint32_t num_partial_results[EGSM_FUSION_POST_JOIN_MAX_WARPS_PER_BLOCK][MAX_VCOUNT];
    __shared__ unsigned long long int next_partial_result_progress[EGSM_FUSION_POST_JOIN_MAX_WARPS_PER_BLOCK];
    __shared__ uint32_t *next_ptr[EGSM_FUSION_POST_JOIN_MAX_WARPS_PER_BLOCK];

    // dynamic ordering
    __shared__ InitialOrder order[EGSM_FUSION_POST_JOIN_MAX_WARPS_PER_BLOCK];
    __shared__ query_mask_t mapped_vs[EGSM_FUSION_POST_JOIN_MAX_WARPS_PER_BLOCK];
    __shared__ uint8_t min_offs[EGSM_FUSION_POST_JOIN_MAX_WARPS_PER_BLOCK][MAX_VCOUNT];

    __shared__ GraphUtils s_utils;
    __shared__ uint32_t tries_vsizes[MAX_ECOUNT * 2];

    const uint32_t local_tid = static_cast<uint32_t>(dfs_group.thread_rank());
    const uint32_t warp_id = local_tid / WARP_SIZE;
    const uint32_t lane_id = local_tid % WARP_SIZE;
    constexpr uint32_t runtime_warps_per_block = 4u;
    if (warp_id >= runtime_warps_per_block) return;
    unsigned long long int local_warp_id =
        static_cast<unsigned long long int>(fused_block_idx) * runtime_warps_per_block + warp_id;
    uint32_t cur_v;

    copyUtilsContextToWarpGroup(qctx, s_utils, dfs_group);
    // move data to shared memory using only the DFS warp-group
    for (uint32_t i = local_tid; i < mq_num_eq_ctx(qctx) * 2; i += static_cast<uint32_t>(dfs_group.size()))
    {
        tries_vsizes[i] = mq_tries_ctx(qctx).compacted_vs_sizes_[i];
    }
    dfs_group.sync();

    if (local_warp_id >= row_count)
    {
        return;
    }
    if (fusionPostJoinWarpSubsetShouldYield(linear_done, first_unfinished_local, local_warp_id, lane_id))
    {
        return;
    }

    const unsigned long long int global_warp_id = row_begin + local_warp_id;

    // initialize shared data
    for (uint32_t i = lane_id; i < MAX_ECOUNT * 2; i += WARP_SIZE)
    {
        intersection_input[warp_id][i] = NULL;
        intersection_input_sizes[warp_id][i] = UINT32_MAX;
    }
    __syncwarp();

    // build order, mapped_vs, depth
    {
        if (lane_id < MAX_VCOUNT)
        {
            order[warp_id].u[lane_id] = initial_order.u[lane_id];
        }
        __syncwarp();
        query_mask_t bitmap = 0u;
        if (lane_id < mq_num_vq_ctx(qctx))
        {
            if (order[warp_id].u[lane_id] != UINT8_MAX)
            {
                bitmap = (QUERY_MASK_BIT(order[warp_id].u[lane_id]));
            }
        }
        __syncwarp();
        // reduce bitmap to get mapped_vs
        for (uint32_t i = 1; i < WARP_SIZE; i *= 2)
        {
            bitmap += __shfl_down_sync(0xffffffff, bitmap, i);
        }
        __syncwarp();
        if (lane_id == 0)
        {
            mapped_vs[warp_id] = bitmap;
            initial_depth[warp_id] = __popc(mapped_vs[warp_id]);
            depth[warp_id] = __popc(mapped_vs[warp_id]);
            mask_index[warp_id] = 0;
        }
        __syncwarp();
    }

    if (findFirstAlreadySet(stop_on_first, find_first_flag) || (only_one_group && *new_res_size >= max_new_res_size)) return;
    // fill in the initial partial result
    if (lane_id < depth[warp_id])
    {
        result_queue[warp_id][order[warp_id].u[lane_id]][order[warp_id].u[lane_id]] =
            C_MEMPOOL.array_[(res + global_warp_id * depth[warp_id] + lane_id) % C_MEMPOOL.capability_];
    }
    __syncwarp();
    if (lane_id < mq_num_vq_ctx(qctx))
    {
        queue_pos[warp_id][lane_id] =
            ((QUERY_MASK_BIT(lane_id)) & mapped_vs[warp_id]) ?
            lane_id : 0u;
        queue_size[warp_id][lane_id] =
            ((QUERY_MASK_BIT(lane_id)) & mapped_vs[warp_id]) ?
            lane_id + 1 : 0u;
        start[warp_id][lane_id] = 0u;
        min_offs[warp_id][lane_id] = UINT8_MAX;
        num_partial_results[warp_id][lane_id] = 0u;
    }
    __syncwarp();

    // set the intersection_input and intersection_input_sizes
    for (uint8_t i = 0u; i < depth[warp_id]; i++)
    {
        map_new_v_ctx(qctx,
            order[warp_id].u[i],
            result_queue[warp_id][order[warp_id].u[i]][queue_pos[warp_id][order[warp_id].u[i]]],
            mapped_vs[warp_id],
            intersection_input[warp_id], intersection_input_sizes[warp_id],
            s_utils,
            warp_id,
            lane_id);
    }
    __syncwarp();

    bool exit_warp = false;
    // enumeration
    while (depth[warp_id] >= initial_depth[warp_id])
    {
        __syncwarp();
        if (fusionPostJoinWarpSubsetShouldYield(linear_done, first_unfinished_local, local_warp_id, lane_id)) return;
        if (findFirstAlreadySet(stop_on_first, find_first_flag) || (only_one_group && *new_res_size >= max_new_res_size)) return;
        if (order[warp_id].u[depth[warp_id]] == UINT8_MAX)
        {
            // map a new query vertex, determine arrays to be intersect.
            if (depth[warp_id] == initial_depth[warp_id])
            {
                if (exit_warp) break;
#ifdef DEBUG
                if (lane_id == 0) printf("warp_id=%d, new level depth=%d\n", warp_id, depth[warp_id]);
#endif
                if (next_u != UINT8_MAX)
                {
                    if (lane_id == 0)
                    {
                        order[warp_id].u[depth[warp_id]] = next_u;
                        min_offs[warp_id][order[warp_id].u[depth[warp_id]]] = next_u_min_off;
                        mapped_vs[warp_id] |= (QUERY_MASK_BIT(order[warp_id].u[depth[warp_id]]));
                        start[warp_id][order[warp_id].u[depth[warp_id]]] =
                            partition_next_u ? global_warp_id * WARP_SIZE : 0u;

                        if (intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]] == UINT32_MAX)
                        {
                            intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]] =
                                partition_next_u ?
                                min(tries_vsizes[min_offs[warp_id][order[warp_id].u[depth[warp_id]]]],
                                    start[warp_id][order[warp_id].u[depth[warp_id]]] + WARP_SIZE) :
                                tries_vsizes[min_offs[warp_id][order[warp_id].u[depth[warp_id]]]];
                        }
                        else if (partition_next_u)
                        {
                            intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]] =
                                min(intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]],
                                    start[warp_id][order[warp_id].u[depth[warp_id]]] + WARP_SIZE);
                        }
                    }
                    __syncwarp();
                    if (start[warp_id][order[warp_id].u[depth[warp_id]]] >= intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]])
                    {
                        break;
                    }
                }
                else
                {
                    set_next_u_ctx(qctx,
                        mapped_vs[warp_id], start[warp_id],
                        intersection_input_sizes[warp_id], tries_vsizes,
                        order[warp_id].u[depth[warp_id]], min_offs[warp_id],
                        mask_index[warp_id],
                        s_utils, warp_id, lane_id
                    );

                    __syncwarp();
                }
                if (next_u != UINT8_MAX) exit_warp = true;
            }
            else
            {
#ifdef DEBUG
                if (lane_id == 0) printf("warp_id=%d, new level depth=%d\n", warp_id, depth[warp_id]);
                __syncwarp();
#endif
                set_next_u_ctx(qctx,
                    mapped_vs[warp_id],
                    start[warp_id],
                    intersection_input_sizes[warp_id],
                    tries_vsizes,
                    order[warp_id].u[depth[warp_id]],
                    min_offs[warp_id],
                    mask_index[warp_id],
                    s_utils,
                    warp_id,
                    lane_id
                );
                __syncwarp();

                if (C_LB_ENABLE && intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]] > 1024)
                {
                    uint32_t num_warp = DIV_CEIL(intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]], 32);
                    cudaError_t cucheck_err = cudaSuccess;
                    if (lane_id == 0)
                    {
                        cucheck_err = cudaMalloc(&next_ptr[warp_id], sizeof(uint32_t) * depth[warp_id] * num_warp);
                    }
                    __shfl_sync(0xffffffff, cucheck_err, 0u);

                    if (cucheck_err == cudaSuccess)
                    {
                        for (uint32_t i = lane_id; i < num_warp; i += WARP_SIZE)
                        {
                            for (uint32_t j = 0; j < depth[warp_id]; j++)
                                next_ptr[warp_id][i * depth[warp_id] + j] = result_queue[warp_id][order[warp_id].u[j]][queue_pos[warp_id][order[warp_id].u[j]]];
                        }
                        __syncwarp();

                        if (lane_id == 0)
                        {
                            cudaStream_t s;
                            cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
                            uint8_t temp_order_u = order[warp_id].u[depth[warp_id]];
                            order[warp_id].u[depth[warp_id]] = UINT8_MAX;
                            atomicOr(lb_triggered, 1u);

                            joinDFSGroupKernelKernelNeuGN<<<DIV_CEIL(num_warp, EGSM_FUSION_POST_JOIN_MAX_WARPS_PER_BLOCK), JOIN_BLOCK_DIM, 0, s>>>(
                                qctx,
                                next_ptr[warp_id],
                                num_warp,
                                new_res,
                                max_new_res_size,
                                new_res_size,
                                order[warp_id],
                                temp_order_u,
                                min_offs[warp_id][temp_order_u],
                                max_depth,
                                only_one_group,
                                pending_count,
                                stop_on_first,
                                count_fms,
                                find_first_flag,
                                fms_counter,
                                nullptr, 0, false, true
                            );
                            cudaErrorCheckInKernel(cudaGetLastError());
                            freeMemoryNeuGN<<<1, WARP_SIZE, 0, s>>>(next_ptr[warp_id]);
                            cudaErrorCheckInKernel(cudaGetLastError());
                            cudaStreamDestroy(s);

                            order[warp_id].u[depth[warp_id]] = temp_order_u;
                            queue_pos[warp_id][order[warp_id].u[depth[warp_id]]] = queue_size[warp_id][order[warp_id].u[depth[warp_id]]];
                            start[warp_id][order[warp_id].u[depth[warp_id]]] = intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]];
                        }
                    }
                    else
                    {
                        if (lane_id == 0)
                        {
                            const char *err_str = cudaGetErrorString(cucheck_err);
                            printf("Skip load balancing due to %s at %s (%d)\n", err_str, __FILE__, __LINE__);
                        }
                    }
                    __syncwarp();
                }
            }
        }
        __syncwarp();

        if (findFirstAlreadySet(stop_on_first, find_first_flag) || (only_one_group && *new_res_size >= max_new_res_size)) return;
        __syncwarp();

        if (queue_pos[warp_id][order[warp_id].u[depth[warp_id]]] >= queue_size[warp_id][order[warp_id].u[depth[warp_id]]])
        {
            if (start[warp_id][order[warp_id].u[depth[warp_id]]] >= intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]])
            {
                // no more intersection to do, backtrack
                if (lane_id == 0)
                {
#ifdef DEBUG
                    printf("warp_id=%d, backtrack depth %d->%d\n", warp_id, depth[warp_id], depth[warp_id] - 1);
#endif
                    queue_pos[warp_id][order[warp_id].u[depth[warp_id]]] = 0u;
                    queue_size[warp_id][order[warp_id].u[depth[warp_id]]] = 0u;
                    start[warp_id][order[warp_id].u[depth[warp_id]]] = 0u;
                }
                __syncwarp();
                unmap_u_ctx(qctx,
                    order[warp_id].u[depth[warp_id]],
                    mapped_vs[warp_id], intersection_input[warp_id], intersection_input_sizes[warp_id],
                    s_utils, warp_id, lane_id, mq_tries_ctx(qctx)
                );
                __syncwarp();
                if (lane_id == 0)
                {
                    if (intersection_input[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]] == NULL)
                    {
                        intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]] = UINT32_MAX;
                    }
                    num_partial_results[warp_id][depth[warp_id] - 1] += num_partial_results[warp_id][depth[warp_id]];

                    num_partial_results[warp_id][depth[warp_id]] = 0u;

                    mapped_vs[warp_id] &= (~(QUERY_MASK_BIT(order[warp_id].u[depth[warp_id]])));
                    order[warp_id].u[depth[warp_id]] = UINT8_MAX;

                    while (mask_index[warp_id] > 0 && ((~mapped_vs[warp_id]) & mq_plan_ctx(qctx).masks_[mask_index[warp_id] - 1]))
                    {
                        mask_index[warp_id] --;
                        //printf("unset mask %d\n", mask_index[warp_id]);
                    }
                    depth[warp_id]--;
                }
                __syncwarp();

                if (depth[warp_id] >= initial_depth[warp_id])
                {
                    if (lane_id == 0)
                    {
                        queue_pos[warp_id][order[warp_id].u[depth[warp_id]]]++;
                        //printf("depth=%d, order=%d\n", depth[warp_id], order[warp_id].u[depth[warp_id]]);
                        if (queue_pos[warp_id][order[warp_id].u[depth[warp_id]]] >= queue_size[warp_id][order[warp_id].u[depth[warp_id]]])
                        {
                            cur_v = UINT32_MAX;
                        }
                        else
                        {
                            // map a new v to u
                            cur_v = result_queue[warp_id][order[warp_id].u[depth[warp_id]]][queue_pos[warp_id][order[warp_id].u[depth[warp_id]]]];
                        }
                    }
                    __syncwarp();
                    if (findFirstAlreadySet(stop_on_first, find_first_flag) || (only_one_group && *new_res_size >= max_new_res_size)) return;
                    cur_v = __shfl_sync(0xffffffff, cur_v, 0);
#ifdef DEBUG
                    if (lane_id == 0) printf("select vertex %d, and update its neighbors\n", cur_v);
                    __syncwarp();
#endif
                    if (cur_v == UINT32_MAX) continue;
                    if ((!C_LB_ENABLE) || depth[warp_id] - initial_depth[warp_id] <= 1 || num_partial_results[warp_id][depth[warp_id]] < 1000000)
                    {
                        map_new_v_ctx(qctx,
                            order[warp_id].u[depth[warp_id]], cur_v,
                            mapped_vs[warp_id], intersection_input[warp_id], intersection_input_sizes[warp_id],
                            s_utils, warp_id, lane_id
                        );
                    }
                    else
                    {
                        cudaError_t cucheck_err = cudaSuccess;
                        if (lane_id == 0)
                        {
                            //if (lane_id == 0) printf("xxtrigger %lu %d\n", global_warp_id, depth[warp_id]);
                            uint32_t max_size = queue_size[warp_id][order[warp_id].u[depth[warp_id]]] - queue_pos[warp_id][order[warp_id].u[depth[warp_id]]] + intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]] - start[warp_id][order[warp_id].u[depth[warp_id]]];
                            cucheck_err = cudaMalloc(&(next_ptr[warp_id]), sizeof(uint32_t) * (depth[warp_id] + 1) * max_size);
                        }
                        __shfl_sync(0xffffffff, cucheck_err, 0u);

                        if (cucheck_err == cudaSuccess)
                        {
                            // do other intersection
                            if (lane_id + queue_pos[warp_id][order[warp_id].u[depth[warp_id]]] < queue_size[warp_id][order[warp_id].u[depth[warp_id]]])
                            {
                                for (uint8_t j = 0; j < depth[warp_id]; j++)
                                {
                                    next_ptr[warp_id][lane_id * (depth[warp_id] + 1) + j] = result_queue[warp_id][order[warp_id].u[j]][queue_pos[warp_id][order[warp_id].u[j]]];
                                }
                                next_ptr[warp_id][lane_id * (depth[warp_id] + 1) + depth[warp_id]] = result_queue[warp_id][order[warp_id].u[depth[warp_id]]][queue_pos[warp_id][order[warp_id].u[depth[warp_id]]] + lane_id];
                            }
                            __syncwarp();
                            next_partial_result_progress[warp_id] = queue_size[warp_id][order[warp_id].u[depth[warp_id]]] - queue_pos[warp_id][order[warp_id].u[depth[warp_id]]];

                            while (start[warp_id][order[warp_id].u[depth[warp_id]]] < intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]])
                            {
                                if (fusionPostJoinWarpSubsetShouldYield(linear_done, first_unfinished_local, local_warp_id, lane_id)) return;
                                bool found = false;
                                __syncwarp();
                                const uint32_t *min_array =
                                    intersection_input[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]] == NULL ?
                                    mq_tries_ctx(qctx).compacted_vs_ + min_offs[warp_id][order[warp_id].u[depth[warp_id]]] * mq_max_l_freq_ctx(qctx) :
                                    intersection_input[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]];

                                const uint32_t& elem_index = start[warp_id][order[warp_id].u[depth[warp_id]]] + lane_id;

                                const bool fms_valid_step = elem_index < intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]];
                                countEnumerationStep(count_fms, find_first_flag, fms_counter,
                    fms_valid_step ? min_array[elem_index] : 0u, fms_valid_step);

                                found = gpuIntersection_ctx(qctx,
                                    intersection_input[warp_id],
                                    intersection_input_sizes[warp_id],
                                    min_array,
                                    min_offs[warp_id][order[warp_id].u[depth[warp_id]]],
                                    start[warp_id][order[warp_id].u[depth[warp_id]]],
                                    mq_order_offs_ctx(qctx)[order[warp_id].u[depth[warp_id]]],
                                    mq_order_offs_ctx(qctx)[order[warp_id].u[depth[warp_id]] + 1],
                                    lane_id
                                );
                                __syncwarp();
                                if (found)
                                {
                                    for (uint8_t i = 0u; i < depth[warp_id]; i++)
                                    {
                                        if (result_queue[warp_id][order[warp_id].u[i]][queue_pos[warp_id][order[warp_id].u[i]]] == min_array[elem_index])
                                        {
                                            found = false;
                                            break;
                                        }
                                    }
                                }
                                __syncwarp();
                                if (found)
                                {
                                    auto group = cooperative_groups::coalesced_threads();
                                    auto rank = group.thread_rank();
                                    for (uint8_t j = 0; j < depth[warp_id]; j++)
                                    {
                                        next_ptr[warp_id][(next_partial_result_progress[warp_id] + rank) * (depth[warp_id] + 1) + j] = result_queue[warp_id][order[warp_id].u[j]][queue_pos[warp_id][order[warp_id].u[j]]];
                                    }
                                    next_ptr[warp_id][(next_partial_result_progress[warp_id] + rank) * (depth[warp_id] + 1) + depth[warp_id]] = min_array[elem_index];
                                    if (rank == 0)
                                    {
                                        next_partial_result_progress[warp_id] += group.size();
                                    }
                                }
                                __syncwarp();
                                if (lane_id == 0)
                                {
                                    start[warp_id][order[warp_id].u[depth[warp_id]]] = min(
                                        start[warp_id][order[warp_id].u[depth[warp_id]]] + WARP_SIZE,
                                        intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]]
                                    );
                                }
                                __syncwarp();
                            }
                            __syncwarp();
                            if (lane_id == 0)
                            {
                                cudaStream_t s;
                                cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
                                atomicOr(lb_triggered, 1u);

                                joinDFSGroupKernelKernelNeuGN<<<DIV_CEIL(next_partial_result_progress[warp_id], EGSM_FUSION_POST_JOIN_MAX_WARPS_PER_BLOCK), JOIN_BLOCK_DIM, 0, s>>>(
                                    qctx,
                                    next_ptr[warp_id],
                                    next_partial_result_progress[warp_id],
                                    new_res,
                                    max_new_res_size,
                                    new_res_size,
                                    order[warp_id],
                                    UINT8_MAX,
                                    UINT8_MAX,
                                    max_depth,
                                    only_one_group,
                                    pending_count,
                                    stop_on_first,
                                    count_fms,
                                    find_first_flag,
                                    fms_counter,
                                    nullptr, 0, false, false
                                );
                                cudaErrorCheckInKernel(cudaGetLastError());
                                freeMemoryNeuGN<<<1, WARP_SIZE, 0, s>>>(next_ptr[warp_id]);
                                cudaErrorCheckInKernel(cudaGetLastError());
                                cudaStreamDestroy(s);

                                queue_pos[warp_id][order[warp_id].u[depth[warp_id]]] = queue_size[warp_id][order[warp_id].u[depth[warp_id]]];
                                start[warp_id][order[warp_id].u[depth[warp_id]]] = intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]];
                                num_partial_results[warp_id][depth[warp_id]] = 0u;
                            }
                        }
                        else
                        {
                            if (lane_id == 0)
                            {
                                const char *err_str = cudaGetErrorString(cucheck_err);
                                printf("Skip load balancing due to %s at %s (%d)\n", err_str, __FILE__, __LINE__);
                            }
                            __syncwarp();
                            map_new_v_ctx(qctx,
                                order[warp_id].u[depth[warp_id]], cur_v,
                                mapped_vs[warp_id], intersection_input[warp_id], intersection_input_sizes[warp_id],
                                s_utils, warp_id, lane_id
                            );
                        }
                        __syncwarp();
                    }
                    __syncwarp();
                }
            }
            else
            {
#ifdef DEBUG
                if (lane_id == 0) printf("warp_id=%d, start=%d, intersection_size=%d\n", warp_id, start[warp_id][order[warp_id].u[depth[warp_id]]], intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]]);
                __syncwarp();
#endif
                // need to start/continue the intersection
                if (fusionPostJoinWarpSubsetShouldYield(linear_done, first_unfinished_local, local_warp_id, lane_id)) return;
                bool found;
                if (lane_id == 0)
                {
                    queue_pos[warp_id][order[warp_id].u[depth[warp_id]]] = 0u;
                    queue_size[warp_id][order[warp_id].u[depth[warp_id]]] = 0u;
                }
                __syncwarp();
                const uint32_t *min_array =
                    intersection_input[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]] == NULL ?
                    mq_tries_ctx(qctx).compacted_vs_ + min_offs[warp_id][order[warp_id].u[depth[warp_id]]] * mq_max_l_freq_ctx(qctx) :
                    intersection_input[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]];

                const uint32_t& elem_index = start[warp_id][order[warp_id].u[depth[warp_id]]] + lane_id;

                if (findFirstAlreadySet(stop_on_first, find_first_flag) || (only_one_group && *new_res_size >= max_new_res_size)) return;
                const bool fms_valid_step = elem_index < intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]];
                countEnumerationStep(count_fms, find_first_flag, fms_counter,
                    fms_valid_step ? min_array[elem_index] : 0u, fms_valid_step);

                found = gpuIntersection_ctx(qctx,
                    intersection_input[warp_id],
                    intersection_input_sizes[warp_id],
                    min_array,
                    min_offs[warp_id][order[warp_id].u[depth[warp_id]]],
                    start[warp_id][order[warp_id].u[depth[warp_id]]],
                    mq_order_offs_ctx(qctx)[order[warp_id].u[depth[warp_id]]],
                    mq_order_offs_ctx(qctx)[order[warp_id].u[depth[warp_id]] + 1],
                    lane_id
                );
                __syncwarp();
                // check if the vertex has already been visited
                if (found)
                {
                    for (uint8_t i = 0u; i < depth[warp_id]; i++)
                    {
                        if (result_queue[warp_id][order[warp_id].u[i]][queue_pos[warp_id][order[warp_id].u[i]]] == min_array[elem_index])
                        {
                            found = false;
                            break;
                        }
                    }
                }
                __syncwarp();
                if (found)
                {
#ifdef DEBUG
                    printf("found %u\n", min_array[elem_index]);
#endif
                    auto group = cooperative_groups::coalesced_threads();
                    auto rank = group.thread_rank();
                    if (depth[warp_id] == max_depth - 1)
                    {
                        const uint8_t current_u = order[warp_id].u[depth[warp_id]];
                        const uint8_t final_count = static_cast<uint8_t>(group.size());
                        result_queue[warp_id][current_u][rank] = min_array[elem_index];
                        group.sync();

                        if (rank == 0)
                        {
                            const bool use_neug_for_current_depth =
                                use_neug && (depth[warp_id] == initial_depth[warp_id]);
                            sort_candidates_by_neugn_score_single_thread(
                                result_queue[warp_id][current_u],
                                final_count,
                                (use_neug_for_current_depth && neug_logits != nullptr) ? (neug_logits + global_warp_id * neug_vocab) : nullptr,
                                neug_vocab,
                                use_neug_for_current_depth);

                            for (uint8_t cand_i = 0u; cand_i < final_count; ++cand_i)
                            {
                                if (findFirstAlreadySet(stop_on_first, find_first_flag) ||
                                    (only_one_group && *new_res_size >= max_new_res_size))
                                {
                                    break;
                                }

                                const uint32_t selected_candidate = result_queue[warp_id][current_u][cand_i];
                                unsigned long long int write_pos = 0ul;
                                bool write_match = true;
                                if (stop_on_first)
                                {
                                    write_match = egsmClaimComponentMatch(find_first_flag, selected_candidate);
                                    if (write_match)
                                    {
                                        write_pos = atomicAdd(new_res_size, 1ul);
                                    }
                                }
                                else
                                {
                                    write_pos = atomicAdd(new_res_size, 1ul);
                                }
                                if (write_match && only_one_group)
                                {
                                    if (write_pos >= max_new_res_size)
                                    {
                                        atomicMin(new_res_size, max_new_res_size);
                                        continue;
                                    }
                                    for (uint32_t j = 0; j < max_depth; j++)
                                    {
                                        if (j != depth[warp_id])
                                            C_MEMPOOL.array_[(new_res + write_pos * max_depth + mq_plan_ctx(qctx).res_pos[order[warp_id].u[j]]) % C_MEMPOOL.capability_] = result_queue[warp_id][order[warp_id].u[j]][queue_pos[warp_id][order[warp_id].u[j]]];
                                        else
                                            C_MEMPOOL.array_[(new_res + write_pos * max_depth + mq_plan_ctx(qctx).res_pos[order[warp_id].u[j]]) % C_MEMPOOL.capability_] = selected_candidate;
                                    }
                                }
                            }
                        }
                    }
                    else
                    {
                        result_queue[warp_id][order[warp_id].u[depth[warp_id]]][rank] = min_array[elem_index];

                        if (0 == rank) {
                            queue_pos[warp_id][order[warp_id].u[depth[warp_id]]] = 0u;
                            queue_size[warp_id][order[warp_id].u[depth[warp_id]]] = group.size();
                        }
                    }
                }
                __syncwarp();
                if (findFirstAlreadySet(stop_on_first, find_first_flag) || (only_one_group && *new_res_size >= max_new_res_size)) return;

                __syncwarp();
                if (lane_id == 0)
                {
                    num_partial_results[warp_id][depth[warp_id]] += 1;
                    start[warp_id][order[warp_id].u[depth[warp_id]]] = min(start[warp_id][order[warp_id].u[depth[warp_id]]] + WARP_SIZE,
                        intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]]);
#ifdef DEBUG
                    if (lane_id == 0) printf("warp_id=%d, start=%d, intersection_size=%d\n", warp_id, start[warp_id][order[warp_id].u[depth[warp_id]]], intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]]);
#endif
                }
                __syncwarp();
                if (depth[warp_id] < max_depth - 1 && queue_size[warp_id][order[warp_id].u[depth[warp_id]]] > 0)
                {
                    const bool use_neug_for_current_depth =
                        use_neug && (depth[warp_id] == initial_depth[warp_id]);
                    sort_candidates_by_neugn_score(
                        result_queue[warp_id][order[warp_id].u[depth[warp_id]]],
                        queue_size[warp_id][order[warp_id].u[depth[warp_id]]],
                        (use_neug_for_current_depth && neug_logits != nullptr) ? (neug_logits + global_warp_id * neug_vocab) : nullptr,
                        neug_vocab,
                        use_neug_for_current_depth,
                        lane_id,
                        global_warp_id,
                        static_cast<int>(depth[warp_id]),
                        order[warp_id].u[depth[warp_id]]);
                    // update intersection_input and intersection_input_sizes for unmapped vertices
                    uint32_t cur_v = result_queue[warp_id][order[warp_id].u[depth[warp_id]]][0];
#ifdef DEBUG
                    if (lane_id == 0) printf("map %d to %d\n", order[warp_id].u[depth[warp_id]], cur_v);
                    __syncwarp();
#endif
                    map_new_v_ctx(qctx,
                        order[warp_id].u[depth[warp_id]],
                        cur_v,
                        mapped_vs[warp_id],
                        intersection_input[warp_id],
                        intersection_input_sizes[warp_id],
                        s_utils,
                        warp_id,
                        lane_id
                    );
                    if (lane_id == 0)
                    {
                        depth[warp_id] ++;
#ifdef DEBUG
                        printf("next level depth: %d->%d\n", depth[warp_id] - 1, depth[warp_id]);
#endif
                    }
                }
            }
        }
        else
        {
            if (lane_id == 0)
            {
#ifdef DEBUG
                printf("move to queue_pos=%d, next candidate=%d, at depth=%d\n", queue_pos[warp_id][order[warp_id].u[depth[warp_id]]], result_queue[warp_id][order[warp_id].u[depth[warp_id]]][queue_pos[warp_id][order[warp_id].u[depth[warp_id]]]], depth[warp_id]);
#endif
                depth[warp_id] ++;
            }
        }
        __syncwarp();
    }


}


// Lightweight warp-subset preemptive worker used only by warp-level intra-block
// fusion.  It intentionally allocates per-warp DFS shared state for
// EGSM_FUSION_WARP_LEVEL_LIGHT_DFS_WARPS warps instead of the full
// EGSM_FUSION_POST_JOIN_MAX_WARPS_PER_BLOCK block-scope footprint.  The DFS
// side is therefore a small fill task; unfinished chunk suffixes are requeued
// by the host-side preemptive path.
__device__ void postJoinExpandChunkWarpSubsetPreemptiveLightDevice(
    const MQDeviceQueryContext *qctx,
    PoolElem res,
    unsigned long long int row_begin,
    unsigned long long int row_count,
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
    unsigned int fused_block_idx,
    cooperative_groups::thread_block_tile<128> dfs_group,
    volatile unsigned int *linear_done,
    unsigned long long int *first_unfinished_local)
{
    if (findFirstAlreadySet(stop_on_first, find_first_flag) || (only_one_group && *new_res_size >= max_new_res_size)) return;

    __shared__ uint32_t result_queue[EGSM_FUSION_WARP_LEVEL_LIGHT_DFS_WARPS][MAX_VCOUNT][WARP_SIZE];
    __shared__ uint8_t queue_pos[EGSM_FUSION_WARP_LEVEL_LIGHT_DFS_WARPS][MAX_VCOUNT];
    __shared__ uint8_t queue_size[EGSM_FUSION_WARP_LEVEL_LIGHT_DFS_WARPS][MAX_VCOUNT];
    __shared__ uint32_t *intersection_input[EGSM_FUSION_WARP_LEVEL_LIGHT_DFS_WARPS][MAX_ECOUNT * 2];
    __shared__ uint32_t intersection_input_sizes[EGSM_FUSION_WARP_LEVEL_LIGHT_DFS_WARPS][MAX_ECOUNT * 2];
    __shared__ uint32_t start[EGSM_FUSION_WARP_LEVEL_LIGHT_DFS_WARPS][MAX_VCOUNT];
    __shared__ int8_t depth[EGSM_FUSION_WARP_LEVEL_LIGHT_DFS_WARPS];
    __shared__ int8_t initial_depth[EGSM_FUSION_WARP_LEVEL_LIGHT_DFS_WARPS];
    __shared__ int8_t mask_index[EGSM_FUSION_WARP_LEVEL_LIGHT_DFS_WARPS];

    __shared__ uint32_t num_partial_results[EGSM_FUSION_WARP_LEVEL_LIGHT_DFS_WARPS][MAX_VCOUNT];
    __shared__ unsigned long long int next_partial_result_progress[EGSM_FUSION_WARP_LEVEL_LIGHT_DFS_WARPS];
    __shared__ uint32_t *next_ptr[EGSM_FUSION_WARP_LEVEL_LIGHT_DFS_WARPS];

    // dynamic ordering
    __shared__ InitialOrder order[EGSM_FUSION_WARP_LEVEL_LIGHT_DFS_WARPS];
    __shared__ query_mask_t mapped_vs[EGSM_FUSION_WARP_LEVEL_LIGHT_DFS_WARPS];
    __shared__ uint8_t min_offs[EGSM_FUSION_WARP_LEVEL_LIGHT_DFS_WARPS][MAX_VCOUNT];

    __shared__ GraphUtils s_utils;
    __shared__ uint32_t tries_vsizes[MAX_ECOUNT * 2];

    const uint32_t local_tid = static_cast<uint32_t>(dfs_group.thread_rank());
    const uint32_t warp_id = local_tid / WARP_SIZE;
    const uint32_t lane_id = local_tid % WARP_SIZE;
    constexpr uint32_t runtime_warps_per_block = EGSM_FUSION_WARP_LEVEL_LIGHT_DFS_WARPS;
    if (warp_id >= runtime_warps_per_block) return;
    unsigned long long int local_warp_id =
        static_cast<unsigned long long int>(fused_block_idx) * runtime_warps_per_block + warp_id;
    uint32_t cur_v;

    copyUtilsContextToWarpGroup(qctx, s_utils, dfs_group);
    // move data to shared memory using only the DFS warp-group
    for (uint32_t i = local_tid; i < mq_num_eq_ctx(qctx) * 2; i += static_cast<uint32_t>(dfs_group.size()))
    {
        tries_vsizes[i] = mq_tries_ctx(qctx).compacted_vs_sizes_[i];
    }
    dfs_group.sync();

    if (local_warp_id >= row_count)
    {
        return;
    }
    if (fusionPostJoinWarpSubsetShouldYield(linear_done, first_unfinished_local, local_warp_id, lane_id))
    {
        return;
    }

    const unsigned long long int global_warp_id = row_begin + local_warp_id;

    // initialize shared data
    for (uint32_t i = lane_id; i < MAX_ECOUNT * 2; i += WARP_SIZE)
    {
        intersection_input[warp_id][i] = NULL;
        intersection_input_sizes[warp_id][i] = UINT32_MAX;
    }
    __syncwarp();

    // build order, mapped_vs, depth
    {
        if (lane_id < MAX_VCOUNT)
        {
            order[warp_id].u[lane_id] = initial_order.u[lane_id];
        }
        __syncwarp();
        query_mask_t bitmap = 0u;
        if (lane_id < mq_num_vq_ctx(qctx))
        {
            if (order[warp_id].u[lane_id] != UINT8_MAX)
            {
                bitmap = (QUERY_MASK_BIT(order[warp_id].u[lane_id]));
            }
        }
        __syncwarp();
        // reduce bitmap to get mapped_vs
        for (uint32_t i = 1; i < WARP_SIZE; i *= 2)
        {
            bitmap += __shfl_down_sync(0xffffffff, bitmap, i);
        }
        __syncwarp();
        if (lane_id == 0)
        {
            mapped_vs[warp_id] = bitmap;
            initial_depth[warp_id] = __popc(mapped_vs[warp_id]);
            depth[warp_id] = __popc(mapped_vs[warp_id]);
            mask_index[warp_id] = 0;
        }
        __syncwarp();
    }

    if (findFirstAlreadySet(stop_on_first, find_first_flag) || (only_one_group && *new_res_size >= max_new_res_size)) return;
    // fill in the initial partial result
    if (lane_id < depth[warp_id])
    {
        result_queue[warp_id][order[warp_id].u[lane_id]][order[warp_id].u[lane_id]] =
            C_MEMPOOL.array_[(res + global_warp_id * depth[warp_id] + lane_id) % C_MEMPOOL.capability_];
    }
    __syncwarp();
    if (lane_id < mq_num_vq_ctx(qctx))
    {
        queue_pos[warp_id][lane_id] =
            ((QUERY_MASK_BIT(lane_id)) & mapped_vs[warp_id]) ?
            lane_id : 0u;
        queue_size[warp_id][lane_id] =
            ((QUERY_MASK_BIT(lane_id)) & mapped_vs[warp_id]) ?
            lane_id + 1 : 0u;
        start[warp_id][lane_id] = 0u;
        min_offs[warp_id][lane_id] = UINT8_MAX;
        num_partial_results[warp_id][lane_id] = 0u;
    }
    __syncwarp();

    // set the intersection_input and intersection_input_sizes
    for (uint8_t i = 0u; i < depth[warp_id]; i++)
    {
        map_new_v_ctx(qctx,
            order[warp_id].u[i],
            result_queue[warp_id][order[warp_id].u[i]][queue_pos[warp_id][order[warp_id].u[i]]],
            mapped_vs[warp_id],
            intersection_input[warp_id], intersection_input_sizes[warp_id],
            s_utils,
            warp_id,
            lane_id);
    }
    __syncwarp();

    bool exit_warp = false;
    // enumeration
    while (depth[warp_id] >= initial_depth[warp_id])
    {
        __syncwarp();
        if (fusionPostJoinWarpSubsetShouldYield(linear_done, first_unfinished_local, local_warp_id, lane_id)) return;
        if (findFirstAlreadySet(stop_on_first, find_first_flag) || (only_one_group && *new_res_size >= max_new_res_size)) return;
        if (order[warp_id].u[depth[warp_id]] == UINT8_MAX)
        {
            // map a new query vertex, determine arrays to be intersect.
            if (depth[warp_id] == initial_depth[warp_id])
            {
                if (exit_warp) break;
#ifdef DEBUG
                if (lane_id == 0) printf("warp_id=%d, new level depth=%d\n", warp_id, depth[warp_id]);
#endif
                if (next_u != UINT8_MAX)
                {
                    if (lane_id == 0)
                    {
                        order[warp_id].u[depth[warp_id]] = next_u;
                        min_offs[warp_id][order[warp_id].u[depth[warp_id]]] = next_u_min_off;
                        mapped_vs[warp_id] |= (QUERY_MASK_BIT(order[warp_id].u[depth[warp_id]]));
                        start[warp_id][order[warp_id].u[depth[warp_id]]] =
                            partition_next_u ? global_warp_id * WARP_SIZE : 0u;

                        if (intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]] == UINT32_MAX)
                        {
                            intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]] =
                                partition_next_u ?
                                min(tries_vsizes[min_offs[warp_id][order[warp_id].u[depth[warp_id]]]],
                                    start[warp_id][order[warp_id].u[depth[warp_id]]] + WARP_SIZE) :
                                tries_vsizes[min_offs[warp_id][order[warp_id].u[depth[warp_id]]]];
                        }
                        else if (partition_next_u)
                        {
                            intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]] =
                                min(intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]],
                                    start[warp_id][order[warp_id].u[depth[warp_id]]] + WARP_SIZE);
                        }
                    }
                    __syncwarp();
                    if (start[warp_id][order[warp_id].u[depth[warp_id]]] >= intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]])
                    {
                        break;
                    }
                }
                else
                {
                    set_next_u_ctx(qctx,
                        mapped_vs[warp_id], start[warp_id],
                        intersection_input_sizes[warp_id], tries_vsizes,
                        order[warp_id].u[depth[warp_id]], min_offs[warp_id],
                        mask_index[warp_id],
                        s_utils, warp_id, lane_id
                    );

                    __syncwarp();
                }
                if (next_u != UINT8_MAX) exit_warp = true;
            }
            else
            {
#ifdef DEBUG
                if (lane_id == 0) printf("warp_id=%d, new level depth=%d\n", warp_id, depth[warp_id]);
                __syncwarp();
#endif
                set_next_u_ctx(qctx,
                    mapped_vs[warp_id],
                    start[warp_id],
                    intersection_input_sizes[warp_id],
                    tries_vsizes,
                    order[warp_id].u[depth[warp_id]],
                    min_offs[warp_id],
                    mask_index[warp_id],
                    s_utils,
                    warp_id,
                    lane_id
                );
                __syncwarp();

                if (C_LB_ENABLE && intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]] > 1024)
                {
                    uint32_t num_warp = DIV_CEIL(intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]], 32);
                    cudaError_t cucheck_err = cudaSuccess;
                    if (lane_id == 0)
                    {
                        cucheck_err = cudaMalloc(&next_ptr[warp_id], sizeof(uint32_t) * depth[warp_id] * num_warp);
                    }
                    __shfl_sync(0xffffffff, cucheck_err, 0u);

                    if (cucheck_err == cudaSuccess)
                    {
                        for (uint32_t i = lane_id; i < num_warp; i += WARP_SIZE)
                        {
                            for (uint32_t j = 0; j < depth[warp_id]; j++)
                                next_ptr[warp_id][i * depth[warp_id] + j] = result_queue[warp_id][order[warp_id].u[j]][queue_pos[warp_id][order[warp_id].u[j]]];
                        }
                        __syncwarp();

                        if (lane_id == 0)
                        {
                            cudaStream_t s;
                            cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
                            uint8_t temp_order_u = order[warp_id].u[depth[warp_id]];
                            order[warp_id].u[depth[warp_id]] = UINT8_MAX;
                            atomicOr(lb_triggered, 1u);

                            joinDFSGroupKernelKernelNeuGN<<<DIV_CEIL(num_warp, EGSM_FUSION_POST_JOIN_MAX_WARPS_PER_BLOCK), JOIN_BLOCK_DIM, 0, s>>>(
                                qctx,
                                next_ptr[warp_id],
                                num_warp,
                                new_res,
                                max_new_res_size,
                                new_res_size,
                                order[warp_id],
                                temp_order_u,
                                min_offs[warp_id][temp_order_u],
                                max_depth,
                                only_one_group,
                                pending_count,
                                stop_on_first,
                                count_fms,
                                find_first_flag,
                                fms_counter,
                                nullptr, 0, false, true
                            );
                            cudaErrorCheckInKernel(cudaGetLastError());
                            freeMemoryNeuGN<<<1, WARP_SIZE, 0, s>>>(next_ptr[warp_id]);
                            cudaErrorCheckInKernel(cudaGetLastError());
                            cudaStreamDestroy(s);

                            order[warp_id].u[depth[warp_id]] = temp_order_u;
                            queue_pos[warp_id][order[warp_id].u[depth[warp_id]]] = queue_size[warp_id][order[warp_id].u[depth[warp_id]]];
                            start[warp_id][order[warp_id].u[depth[warp_id]]] = intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]];
                        }
                    }
                    else
                    {
                        if (lane_id == 0)
                        {
                            const char *err_str = cudaGetErrorString(cucheck_err);
                            printf("Skip load balancing due to %s at %s (%d)\n", err_str, __FILE__, __LINE__);
                        }
                    }
                    __syncwarp();
                }
            }
        }
        __syncwarp();

        if (findFirstAlreadySet(stop_on_first, find_first_flag) || (only_one_group && *new_res_size >= max_new_res_size)) return;
        __syncwarp();

        if (queue_pos[warp_id][order[warp_id].u[depth[warp_id]]] >= queue_size[warp_id][order[warp_id].u[depth[warp_id]]])
        {
            if (start[warp_id][order[warp_id].u[depth[warp_id]]] >= intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]])
            {
                // no more intersection to do, backtrack
                if (lane_id == 0)
                {
#ifdef DEBUG
                    printf("warp_id=%d, backtrack depth %d->%d\n", warp_id, depth[warp_id], depth[warp_id] - 1);
#endif
                    queue_pos[warp_id][order[warp_id].u[depth[warp_id]]] = 0u;
                    queue_size[warp_id][order[warp_id].u[depth[warp_id]]] = 0u;
                    start[warp_id][order[warp_id].u[depth[warp_id]]] = 0u;
                }
                __syncwarp();
                unmap_u_ctx(qctx,
                    order[warp_id].u[depth[warp_id]],
                    mapped_vs[warp_id], intersection_input[warp_id], intersection_input_sizes[warp_id],
                    s_utils, warp_id, lane_id, mq_tries_ctx(qctx)
                );
                __syncwarp();
                if (lane_id == 0)
                {
                    if (intersection_input[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]] == NULL)
                    {
                        intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]] = UINT32_MAX;
                    }
                    num_partial_results[warp_id][depth[warp_id] - 1] += num_partial_results[warp_id][depth[warp_id]];

                    num_partial_results[warp_id][depth[warp_id]] = 0u;

                    mapped_vs[warp_id] &= (~(QUERY_MASK_BIT(order[warp_id].u[depth[warp_id]])));
                    order[warp_id].u[depth[warp_id]] = UINT8_MAX;

                    while (mask_index[warp_id] > 0 && ((~mapped_vs[warp_id]) & mq_plan_ctx(qctx).masks_[mask_index[warp_id] - 1]))
                    {
                        mask_index[warp_id] --;
                        //printf("unset mask %d\n", mask_index[warp_id]);
                    }
                    depth[warp_id]--;
                }
                __syncwarp();

                if (depth[warp_id] >= initial_depth[warp_id])
                {
                    if (lane_id == 0)
                    {
                        queue_pos[warp_id][order[warp_id].u[depth[warp_id]]]++;
                        //printf("depth=%d, order=%d\n", depth[warp_id], order[warp_id].u[depth[warp_id]]);
                        if (queue_pos[warp_id][order[warp_id].u[depth[warp_id]]] >= queue_size[warp_id][order[warp_id].u[depth[warp_id]]])
                        {
                            cur_v = UINT32_MAX;
                        }
                        else
                        {
                            // map a new v to u
                            cur_v = result_queue[warp_id][order[warp_id].u[depth[warp_id]]][queue_pos[warp_id][order[warp_id].u[depth[warp_id]]]];
                        }
                    }
                    __syncwarp();
                    if (findFirstAlreadySet(stop_on_first, find_first_flag) || (only_one_group && *new_res_size >= max_new_res_size)) return;
                    cur_v = __shfl_sync(0xffffffff, cur_v, 0);
#ifdef DEBUG
                    if (lane_id == 0) printf("select vertex %d, and update its neighbors\n", cur_v);
                    __syncwarp();
#endif
                    if (cur_v == UINT32_MAX) continue;
                    if ((!C_LB_ENABLE) || depth[warp_id] - initial_depth[warp_id] <= 1 || num_partial_results[warp_id][depth[warp_id]] < 1000000)
                    {
                        map_new_v_ctx(qctx,
                            order[warp_id].u[depth[warp_id]], cur_v,
                            mapped_vs[warp_id], intersection_input[warp_id], intersection_input_sizes[warp_id],
                            s_utils, warp_id, lane_id
                        );
                    }
                    else
                    {
                        cudaError_t cucheck_err = cudaSuccess;
                        if (lane_id == 0)
                        {
                            //if (lane_id == 0) printf("xxtrigger %lu %d\n", global_warp_id, depth[warp_id]);
                            uint32_t max_size = queue_size[warp_id][order[warp_id].u[depth[warp_id]]] - queue_pos[warp_id][order[warp_id].u[depth[warp_id]]] + intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]] - start[warp_id][order[warp_id].u[depth[warp_id]]];
                            cucheck_err = cudaMalloc(&(next_ptr[warp_id]), sizeof(uint32_t) * (depth[warp_id] + 1) * max_size);
                        }
                        __shfl_sync(0xffffffff, cucheck_err, 0u);

                        if (cucheck_err == cudaSuccess)
                        {
                            // do other intersection
                            if (lane_id + queue_pos[warp_id][order[warp_id].u[depth[warp_id]]] < queue_size[warp_id][order[warp_id].u[depth[warp_id]]])
                            {
                                for (uint8_t j = 0; j < depth[warp_id]; j++)
                                {
                                    next_ptr[warp_id][lane_id * (depth[warp_id] + 1) + j] = result_queue[warp_id][order[warp_id].u[j]][queue_pos[warp_id][order[warp_id].u[j]]];
                                }
                                next_ptr[warp_id][lane_id * (depth[warp_id] + 1) + depth[warp_id]] = result_queue[warp_id][order[warp_id].u[depth[warp_id]]][queue_pos[warp_id][order[warp_id].u[depth[warp_id]]] + lane_id];
                            }
                            __syncwarp();
                            next_partial_result_progress[warp_id] = queue_size[warp_id][order[warp_id].u[depth[warp_id]]] - queue_pos[warp_id][order[warp_id].u[depth[warp_id]]];

                            while (start[warp_id][order[warp_id].u[depth[warp_id]]] < intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]])
                            {
                                if (fusionPostJoinWarpSubsetShouldYield(linear_done, first_unfinished_local, local_warp_id, lane_id)) return;
                                bool found = false;
                                __syncwarp();
                                const uint32_t *min_array =
                                    intersection_input[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]] == NULL ?
                                    mq_tries_ctx(qctx).compacted_vs_ + min_offs[warp_id][order[warp_id].u[depth[warp_id]]] * mq_max_l_freq_ctx(qctx) :
                                    intersection_input[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]];

                                const uint32_t& elem_index = start[warp_id][order[warp_id].u[depth[warp_id]]] + lane_id;

                                const bool fms_valid_step = elem_index < intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]];
                                countEnumerationStep(count_fms, find_first_flag, fms_counter,
                    fms_valid_step ? min_array[elem_index] : 0u, fms_valid_step);

                                found = gpuIntersection_ctx(qctx,
                                    intersection_input[warp_id],
                                    intersection_input_sizes[warp_id],
                                    min_array,
                                    min_offs[warp_id][order[warp_id].u[depth[warp_id]]],
                                    start[warp_id][order[warp_id].u[depth[warp_id]]],
                                    mq_order_offs_ctx(qctx)[order[warp_id].u[depth[warp_id]]],
                                    mq_order_offs_ctx(qctx)[order[warp_id].u[depth[warp_id]] + 1],
                                    lane_id
                                );
                                __syncwarp();
                                if (found)
                                {
                                    for (uint8_t i = 0u; i < depth[warp_id]; i++)
                                    {
                                        if (result_queue[warp_id][order[warp_id].u[i]][queue_pos[warp_id][order[warp_id].u[i]]] == min_array[elem_index])
                                        {
                                            found = false;
                                            break;
                                        }
                                    }
                                }
                                __syncwarp();
                                if (found)
                                {
                                    auto group = cooperative_groups::coalesced_threads();
                                    auto rank = group.thread_rank();
                                    for (uint8_t j = 0; j < depth[warp_id]; j++)
                                    {
                                        next_ptr[warp_id][(next_partial_result_progress[warp_id] + rank) * (depth[warp_id] + 1) + j] = result_queue[warp_id][order[warp_id].u[j]][queue_pos[warp_id][order[warp_id].u[j]]];
                                    }
                                    next_ptr[warp_id][(next_partial_result_progress[warp_id] + rank) * (depth[warp_id] + 1) + depth[warp_id]] = min_array[elem_index];
                                    if (rank == 0)
                                    {
                                        next_partial_result_progress[warp_id] += group.size();
                                    }
                                }
                                __syncwarp();
                                if (lane_id == 0)
                                {
                                    start[warp_id][order[warp_id].u[depth[warp_id]]] = min(
                                        start[warp_id][order[warp_id].u[depth[warp_id]]] + WARP_SIZE,
                                        intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]]
                                    );
                                }
                                __syncwarp();
                            }
                            __syncwarp();
                            if (lane_id == 0)
                            {
                                cudaStream_t s;
                                cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
                                atomicOr(lb_triggered, 1u);

                                joinDFSGroupKernelKernelNeuGN<<<DIV_CEIL(next_partial_result_progress[warp_id], EGSM_FUSION_POST_JOIN_MAX_WARPS_PER_BLOCK), JOIN_BLOCK_DIM, 0, s>>>(
                                    qctx,
                                    next_ptr[warp_id],
                                    next_partial_result_progress[warp_id],
                                    new_res,
                                    max_new_res_size,
                                    new_res_size,
                                    order[warp_id],
                                    UINT8_MAX,
                                    UINT8_MAX,
                                    max_depth,
                                    only_one_group,
                                    pending_count,
                                    stop_on_first,
                                    count_fms,
                                    find_first_flag,
                                    fms_counter,
                                    nullptr, 0, false, false
                                );
                                cudaErrorCheckInKernel(cudaGetLastError());
                                freeMemoryNeuGN<<<1, WARP_SIZE, 0, s>>>(next_ptr[warp_id]);
                                cudaErrorCheckInKernel(cudaGetLastError());
                                cudaStreamDestroy(s);

                                queue_pos[warp_id][order[warp_id].u[depth[warp_id]]] = queue_size[warp_id][order[warp_id].u[depth[warp_id]]];
                                start[warp_id][order[warp_id].u[depth[warp_id]]] = intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]];
                                num_partial_results[warp_id][depth[warp_id]] = 0u;
                            }
                        }
                        else
                        {
                            if (lane_id == 0)
                            {
                                const char *err_str = cudaGetErrorString(cucheck_err);
                                printf("Skip load balancing due to %s at %s (%d)\n", err_str, __FILE__, __LINE__);
                            }
                            __syncwarp();
                            map_new_v_ctx(qctx,
                                order[warp_id].u[depth[warp_id]], cur_v,
                                mapped_vs[warp_id], intersection_input[warp_id], intersection_input_sizes[warp_id],
                                s_utils, warp_id, lane_id
                            );
                        }
                        __syncwarp();
                    }
                    __syncwarp();
                }
            }
            else
            {
#ifdef DEBUG
                if (lane_id == 0) printf("warp_id=%d, start=%d, intersection_size=%d\n", warp_id, start[warp_id][order[warp_id].u[depth[warp_id]]], intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]]);
                __syncwarp();
#endif
                // need to start/continue the intersection
                if (fusionPostJoinWarpSubsetShouldYield(linear_done, first_unfinished_local, local_warp_id, lane_id)) return;
                bool found;
                if (lane_id == 0)
                {
                    queue_pos[warp_id][order[warp_id].u[depth[warp_id]]] = 0u;
                    queue_size[warp_id][order[warp_id].u[depth[warp_id]]] = 0u;
                }
                __syncwarp();
                const uint32_t *min_array =
                    intersection_input[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]] == NULL ?
                    mq_tries_ctx(qctx).compacted_vs_ + min_offs[warp_id][order[warp_id].u[depth[warp_id]]] * mq_max_l_freq_ctx(qctx) :
                    intersection_input[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]];

                const uint32_t& elem_index = start[warp_id][order[warp_id].u[depth[warp_id]]] + lane_id;

                if (findFirstAlreadySet(stop_on_first, find_first_flag) || (only_one_group && *new_res_size >= max_new_res_size)) return;
                const bool fms_valid_step = elem_index < intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]];
                countEnumerationStep(count_fms, find_first_flag, fms_counter,
                    fms_valid_step ? min_array[elem_index] : 0u, fms_valid_step);

                found = gpuIntersection_ctx(qctx,
                    intersection_input[warp_id],
                    intersection_input_sizes[warp_id],
                    min_array,
                    min_offs[warp_id][order[warp_id].u[depth[warp_id]]],
                    start[warp_id][order[warp_id].u[depth[warp_id]]],
                    mq_order_offs_ctx(qctx)[order[warp_id].u[depth[warp_id]]],
                    mq_order_offs_ctx(qctx)[order[warp_id].u[depth[warp_id]] + 1],
                    lane_id
                );
                __syncwarp();
                // check if the vertex has already been visited
                if (found)
                {
                    for (uint8_t i = 0u; i < depth[warp_id]; i++)
                    {
                        if (result_queue[warp_id][order[warp_id].u[i]][queue_pos[warp_id][order[warp_id].u[i]]] == min_array[elem_index])
                        {
                            found = false;
                            break;
                        }
                    }
                }
                __syncwarp();
                if (found)
                {
#ifdef DEBUG
                    printf("found %u\n", min_array[elem_index]);
#endif
                    auto group = cooperative_groups::coalesced_threads();
                    auto rank = group.thread_rank();
                    if (depth[warp_id] == max_depth - 1)
                    {
                        const uint8_t current_u = order[warp_id].u[depth[warp_id]];
                        const uint8_t final_count = static_cast<uint8_t>(group.size());
                        result_queue[warp_id][current_u][rank] = min_array[elem_index];
                        group.sync();

                        if (rank == 0)
                        {
                            const bool use_neug_for_current_depth =
                                use_neug && (depth[warp_id] == initial_depth[warp_id]);
                            sort_candidates_by_neugn_score_single_thread(
                                result_queue[warp_id][current_u],
                                final_count,
                                (use_neug_for_current_depth && neug_logits != nullptr) ? (neug_logits + global_warp_id * neug_vocab) : nullptr,
                                neug_vocab,
                                use_neug_for_current_depth);

                            for (uint8_t cand_i = 0u; cand_i < final_count; ++cand_i)
                            {
                                if (findFirstAlreadySet(stop_on_first, find_first_flag) ||
                                    (only_one_group && *new_res_size >= max_new_res_size))
                                {
                                    break;
                                }

                                const uint32_t selected_candidate = result_queue[warp_id][current_u][cand_i];
                                unsigned long long int write_pos = 0ul;
                                bool write_match = true;
                                if (stop_on_first)
                                {
                                    write_match = egsmClaimComponentMatch(find_first_flag, selected_candidate);
                                    if (write_match)
                                    {
                                        write_pos = atomicAdd(new_res_size, 1ul);
                                    }
                                }
                                else
                                {
                                    write_pos = atomicAdd(new_res_size, 1ul);
                                }
                                if (write_match && only_one_group)
                                {
                                    if (write_pos >= max_new_res_size)
                                    {
                                        atomicMin(new_res_size, max_new_res_size);
                                        continue;
                                    }
                                    for (uint32_t j = 0; j < max_depth; j++)
                                    {
                                        if (j != depth[warp_id])
                                            C_MEMPOOL.array_[(new_res + write_pos * max_depth + mq_plan_ctx(qctx).res_pos[order[warp_id].u[j]]) % C_MEMPOOL.capability_] = result_queue[warp_id][order[warp_id].u[j]][queue_pos[warp_id][order[warp_id].u[j]]];
                                        else
                                            C_MEMPOOL.array_[(new_res + write_pos * max_depth + mq_plan_ctx(qctx).res_pos[order[warp_id].u[j]]) % C_MEMPOOL.capability_] = selected_candidate;
                                    }
                                }
                            }
                        }
                    }
                    else
                    {
                        result_queue[warp_id][order[warp_id].u[depth[warp_id]]][rank] = min_array[elem_index];

                        if (0 == rank) {
                            queue_pos[warp_id][order[warp_id].u[depth[warp_id]]] = 0u;
                            queue_size[warp_id][order[warp_id].u[depth[warp_id]]] = group.size();
                        }
                    }
                }
                __syncwarp();
                if (findFirstAlreadySet(stop_on_first, find_first_flag) || (only_one_group && *new_res_size >= max_new_res_size)) return;

                __syncwarp();
                if (lane_id == 0)
                {
                    num_partial_results[warp_id][depth[warp_id]] += 1;
                    start[warp_id][order[warp_id].u[depth[warp_id]]] = min(start[warp_id][order[warp_id].u[depth[warp_id]]] + WARP_SIZE,
                        intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]]);
#ifdef DEBUG
                    if (lane_id == 0) printf("warp_id=%d, start=%d, intersection_size=%d\n", warp_id, start[warp_id][order[warp_id].u[depth[warp_id]]], intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]]);
#endif
                }
                __syncwarp();
                if (depth[warp_id] < max_depth - 1 && queue_size[warp_id][order[warp_id].u[depth[warp_id]]] > 0)
                {
                    const bool use_neug_for_current_depth =
                        use_neug && (depth[warp_id] == initial_depth[warp_id]);
                    sort_candidates_by_neugn_score(
                        result_queue[warp_id][order[warp_id].u[depth[warp_id]]],
                        queue_size[warp_id][order[warp_id].u[depth[warp_id]]],
                        (use_neug_for_current_depth && neug_logits != nullptr) ? (neug_logits + global_warp_id * neug_vocab) : nullptr,
                        neug_vocab,
                        use_neug_for_current_depth,
                        lane_id,
                        global_warp_id,
                        static_cast<int>(depth[warp_id]),
                        order[warp_id].u[depth[warp_id]]);
                    // update intersection_input and intersection_input_sizes for unmapped vertices
                    uint32_t cur_v = result_queue[warp_id][order[warp_id].u[depth[warp_id]]][0];
#ifdef DEBUG
                    if (lane_id == 0) printf("map %d to %d\n", order[warp_id].u[depth[warp_id]], cur_v);
                    __syncwarp();
#endif
                    map_new_v_ctx(qctx,
                        order[warp_id].u[depth[warp_id]],
                        cur_v,
                        mapped_vs[warp_id],
                        intersection_input[warp_id],
                        intersection_input_sizes[warp_id],
                        s_utils,
                        warp_id,
                        lane_id
                    );
                    if (lane_id == 0)
                    {
                        depth[warp_id] ++;
#ifdef DEBUG
                        printf("next level depth: %d->%d\n", depth[warp_id] - 1, depth[warp_id]);
#endif
                    }
                }
            }
        }
        else
        {
            if (lane_id == 0)
            {
#ifdef DEBUG
                printf("move to queue_pos=%d, next candidate=%d, at depth=%d\n", queue_pos[warp_id][order[warp_id].u[depth[warp_id]]], result_queue[warp_id][order[warp_id].u[depth[warp_id]]][queue_pos[warp_id][order[warp_id].u[depth[warp_id]]]], depth[warp_id]);
#endif
                depth[warp_id] ++;
            }
        }
        __syncwarp();
    }


}




#ifndef EGSM_FUSION_WARP_PANEL_LINEAR_WARPS
#define EGSM_FUSION_WARP_PANEL_LINEAR_WARPS 6u
#endif

#ifndef EGSM_FUSION_WARP_PANEL_DFS_WARPS
#define EGSM_FUSION_WARP_PANEL_DFS_WARPS 2u
#endif

// 32-thread copy helper for the 256-thread 3:1 panelized warp-fusion kernel.  This
// overload is intentionally additive; the existing 128-thread helper remains
// unchanged for the old warp-level fusion path.
__forceinline__ __device__ void copyUtilsContextToWarpGroup(
    const MQDeviceQueryContext *qctx,
    GraphUtils &s_utils,
    cooperative_groups::thread_block_tile<32> group)
{
    const uint32_t local_tid = static_cast<uint32_t>(group.thread_rank());
    const uint32_t group_size = static_cast<uint32_t>(group.size());
    if (qctx == nullptr) {
        for (uint32_t i = local_tid; i < MAX_VCOUNT * MAX_VCOUNT; i += group_size) {
            s_utils.eidx_[i] = C_UTILS.eidx_[i];
        }
        for (uint32_t i = local_tid; i < MAX_VCOUNT; i += group_size) {
            s_utils.nbrbits_[i] = C_UTILS.nbrbits_[i];
        }
        group.sync();
        return;
    }
    for (uint32_t i = local_tid; i < MAX_VCOUNT * MAX_VCOUNT; i += group_size) {
        s_utils.eidx_[i] = qctx->utils.eidx_[i];
    }
    for (uint32_t i = local_tid; i < MAX_VCOUNT; i += group_size) {
        s_utils.nbrbits_[i] = qctx->utils.nbrbits_[i];
    }
    group.sync();
}

// Single-warp DFS fill-gap worker for fusedPostJoinLinearLowpWarpPreemptivePanelKernel.
// In the 3:1 256-thread panel kernel, warps 6 and 7 both call this function.
// Per-warp DFS arrays are allocated for EGSM_FUSION_WARP_PANEL_DFS_WARPS slots,
// and each physical DFS warp indexes its own slot by tile32.meta_group_rank().
__device__ void postJoinExpandChunkSingleWarpPreemptivePanelDevice(
    const MQDeviceQueryContext *qctx,
    PoolElem res,
    unsigned long long int row_begin,
    unsigned long long int row_count,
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
    unsigned int fused_block_idx,
    cooperative_groups::thread_block_tile<32> dfs_group,
    volatile unsigned int *linear_done,
    unsigned long long int *first_unfinished_local)
{
    if (findFirstAlreadySet(stop_on_first, find_first_flag) || (only_one_group && *new_res_size >= max_new_res_size)) return;

    __shared__ uint32_t result_queue[EGSM_FUSION_WARP_PANEL_DFS_WARPS][MAX_VCOUNT][WARP_SIZE];
    __shared__ uint8_t queue_pos[EGSM_FUSION_WARP_PANEL_DFS_WARPS][MAX_VCOUNT];
    __shared__ uint8_t queue_size[EGSM_FUSION_WARP_PANEL_DFS_WARPS][MAX_VCOUNT];
    __shared__ uint32_t *intersection_input[EGSM_FUSION_WARP_PANEL_DFS_WARPS][MAX_ECOUNT * 2];
    __shared__ uint32_t intersection_input_sizes[EGSM_FUSION_WARP_PANEL_DFS_WARPS][MAX_ECOUNT * 2];
    __shared__ uint32_t start[EGSM_FUSION_WARP_PANEL_DFS_WARPS][MAX_VCOUNT];
    __shared__ int8_t depth[EGSM_FUSION_WARP_PANEL_DFS_WARPS];
    __shared__ int8_t initial_depth[EGSM_FUSION_WARP_PANEL_DFS_WARPS];
    __shared__ int8_t mask_index[EGSM_FUSION_WARP_PANEL_DFS_WARPS];

    __shared__ uint32_t num_partial_results[EGSM_FUSION_WARP_PANEL_DFS_WARPS][MAX_VCOUNT];
    __shared__ unsigned long long int next_partial_result_progress[EGSM_FUSION_WARP_PANEL_DFS_WARPS];
    __shared__ uint32_t *next_ptr[EGSM_FUSION_WARP_PANEL_DFS_WARPS];

    // dynamic ordering
    __shared__ InitialOrder order[EGSM_FUSION_WARP_PANEL_DFS_WARPS];
    __shared__ query_mask_t mapped_vs[EGSM_FUSION_WARP_PANEL_DFS_WARPS];
    __shared__ uint8_t min_offs[EGSM_FUSION_WARP_PANEL_DFS_WARPS][MAX_VCOUNT];

    __shared__ GraphUtils s_utils;
    __shared__ uint32_t tries_vsizes[MAX_ECOUNT * 2];

    const uint32_t local_tid = static_cast<uint32_t>(dfs_group.thread_rank());
    const uint32_t lane_id = local_tid % WARP_SIZE;
    const uint32_t meta_rank = static_cast<uint32_t>(dfs_group.meta_group_rank());
    if (meta_rank < EGSM_FUSION_WARP_PANEL_LINEAR_WARPS) return;
    const uint32_t warp_id = meta_rank - EGSM_FUSION_WARP_PANEL_LINEAR_WARPS;
    constexpr uint32_t runtime_warps_per_block = EGSM_FUSION_WARP_PANEL_DFS_WARPS;
    if (warp_id >= runtime_warps_per_block) return;
    unsigned long long int local_warp_id =
        static_cast<unsigned long long int>(fused_block_idx) * runtime_warps_per_block + warp_id;
    uint32_t cur_v;

    copyUtilsContextToWarpGroup(qctx, s_utils, dfs_group);
    // move data to shared memory using only the DFS warp-group
    for (uint32_t i = local_tid; i < mq_num_eq_ctx(qctx) * 2; i += static_cast<uint32_t>(dfs_group.size()))
    {
        tries_vsizes[i] = mq_tries_ctx(qctx).compacted_vs_sizes_[i];
    }
    dfs_group.sync();

    if (local_warp_id >= row_count)
    {
        return;
    }
    if (fusionPostJoinWarpSubsetShouldYield(linear_done, first_unfinished_local, local_warp_id, lane_id))
    {
        return;
    }

    const unsigned long long int global_warp_id = row_begin + local_warp_id;

    // initialize shared data
    for (uint32_t i = lane_id; i < MAX_ECOUNT * 2; i += WARP_SIZE)
    {
        intersection_input[warp_id][i] = NULL;
        intersection_input_sizes[warp_id][i] = UINT32_MAX;
    }
    __syncwarp();

    // build order, mapped_vs, depth
    {
        if (lane_id < MAX_VCOUNT)
        {
            order[warp_id].u[lane_id] = initial_order.u[lane_id];
        }
        __syncwarp();
        query_mask_t bitmap = 0u;
        if (lane_id < mq_num_vq_ctx(qctx))
        {
            if (order[warp_id].u[lane_id] != UINT8_MAX)
            {
                bitmap = (QUERY_MASK_BIT(order[warp_id].u[lane_id]));
            }
        }
        __syncwarp();
        // reduce bitmap to get mapped_vs
        for (uint32_t i = 1; i < WARP_SIZE; i *= 2)
        {
            bitmap += __shfl_down_sync(0xffffffff, bitmap, i);
        }
        __syncwarp();
        if (lane_id == 0)
        {
            mapped_vs[warp_id] = bitmap;
            initial_depth[warp_id] = __popc(mapped_vs[warp_id]);
            depth[warp_id] = __popc(mapped_vs[warp_id]);
            mask_index[warp_id] = 0;
        }
        __syncwarp();
    }

    if (findFirstAlreadySet(stop_on_first, find_first_flag) || (only_one_group && *new_res_size >= max_new_res_size)) return;
    // fill in the initial partial result
    if (lane_id < depth[warp_id])
    {
        result_queue[warp_id][order[warp_id].u[lane_id]][order[warp_id].u[lane_id]] =
            C_MEMPOOL.array_[(res + global_warp_id * depth[warp_id] + lane_id) % C_MEMPOOL.capability_];
    }
    __syncwarp();
    if (lane_id < mq_num_vq_ctx(qctx))
    {
        queue_pos[warp_id][lane_id] =
            ((QUERY_MASK_BIT(lane_id)) & mapped_vs[warp_id]) ?
            lane_id : 0u;
        queue_size[warp_id][lane_id] =
            ((QUERY_MASK_BIT(lane_id)) & mapped_vs[warp_id]) ?
            lane_id + 1 : 0u;
        start[warp_id][lane_id] = 0u;
        min_offs[warp_id][lane_id] = UINT8_MAX;
        num_partial_results[warp_id][lane_id] = 0u;
    }
    __syncwarp();

    // set the intersection_input and intersection_input_sizes
    for (uint8_t i = 0u; i < depth[warp_id]; i++)
    {
        map_new_v_ctx(qctx,
            order[warp_id].u[i],
            result_queue[warp_id][order[warp_id].u[i]][queue_pos[warp_id][order[warp_id].u[i]]],
            mapped_vs[warp_id],
            intersection_input[warp_id], intersection_input_sizes[warp_id],
            s_utils,
            warp_id,
            lane_id);
    }
    __syncwarp();

    bool exit_warp = false;
    // enumeration
    while (depth[warp_id] >= initial_depth[warp_id])
    {
        __syncwarp();
        if (fusionPostJoinWarpSubsetShouldYield(linear_done, first_unfinished_local, local_warp_id, lane_id)) return;
        if (findFirstAlreadySet(stop_on_first, find_first_flag) || (only_one_group && *new_res_size >= max_new_res_size)) return;
        if (order[warp_id].u[depth[warp_id]] == UINT8_MAX)
        {
            // map a new query vertex, determine arrays to be intersect.
            if (depth[warp_id] == initial_depth[warp_id])
            {
                if (exit_warp) break;
#ifdef DEBUG
                if (lane_id == 0) printf("warp_id=%d, new level depth=%d\n", warp_id, depth[warp_id]);
#endif
                if (next_u != UINT8_MAX)
                {
                    if (lane_id == 0)
                    {
                        order[warp_id].u[depth[warp_id]] = next_u;
                        min_offs[warp_id][order[warp_id].u[depth[warp_id]]] = next_u_min_off;
                        mapped_vs[warp_id] |= (QUERY_MASK_BIT(order[warp_id].u[depth[warp_id]]));
                        start[warp_id][order[warp_id].u[depth[warp_id]]] =
                            partition_next_u ? global_warp_id * WARP_SIZE : 0u;

                        if (intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]] == UINT32_MAX)
                        {
                            intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]] =
                                partition_next_u ?
                                min(tries_vsizes[min_offs[warp_id][order[warp_id].u[depth[warp_id]]]],
                                    start[warp_id][order[warp_id].u[depth[warp_id]]] + WARP_SIZE) :
                                tries_vsizes[min_offs[warp_id][order[warp_id].u[depth[warp_id]]]];
                        }
                        else if (partition_next_u)
                        {
                            intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]] =
                                min(intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]],
                                    start[warp_id][order[warp_id].u[depth[warp_id]]] + WARP_SIZE);
                        }
                    }
                    __syncwarp();
                    if (start[warp_id][order[warp_id].u[depth[warp_id]]] >= intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]])
                    {
                        break;
                    }
                }
                else
                {
                    set_next_u_ctx(qctx,
                        mapped_vs[warp_id], start[warp_id],
                        intersection_input_sizes[warp_id], tries_vsizes,
                        order[warp_id].u[depth[warp_id]], min_offs[warp_id],
                        mask_index[warp_id],
                        s_utils, warp_id, lane_id
                    );

                    __syncwarp();
                }
                if (next_u != UINT8_MAX) exit_warp = true;
            }
            else
            {
#ifdef DEBUG
                if (lane_id == 0) printf("warp_id=%d, new level depth=%d\n", warp_id, depth[warp_id]);
                __syncwarp();
#endif
                set_next_u_ctx(qctx,
                    mapped_vs[warp_id],
                    start[warp_id],
                    intersection_input_sizes[warp_id],
                    tries_vsizes,
                    order[warp_id].u[depth[warp_id]],
                    min_offs[warp_id],
                    mask_index[warp_id],
                    s_utils,
                    warp_id,
                    lane_id
                );
                __syncwarp();

                if (C_LB_ENABLE && intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]] > 1024)
                {
                    uint32_t num_warp = DIV_CEIL(intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]], 32);
                    cudaError_t cucheck_err = cudaSuccess;
                    if (lane_id == 0)
                    {
                        cucheck_err = cudaMalloc(&next_ptr[warp_id], sizeof(uint32_t) * depth[warp_id] * num_warp);
                    }
                    __shfl_sync(0xffffffff, cucheck_err, 0u);

                    if (cucheck_err == cudaSuccess)
                    {
                        for (uint32_t i = lane_id; i < num_warp; i += WARP_SIZE)
                        {
                            for (uint32_t j = 0; j < depth[warp_id]; j++)
                                next_ptr[warp_id][i * depth[warp_id] + j] = result_queue[warp_id][order[warp_id].u[j]][queue_pos[warp_id][order[warp_id].u[j]]];
                        }
                        __syncwarp();

                        if (lane_id == 0)
                        {
                            cudaStream_t s;
                            cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
                            uint8_t temp_order_u = order[warp_id].u[depth[warp_id]];
                            order[warp_id].u[depth[warp_id]] = UINT8_MAX;
                            atomicOr(lb_triggered, 1u);

                            joinDFSGroupKernelKernelNeuGN<<<DIV_CEIL(num_warp, EGSM_FUSION_POST_JOIN_MAX_WARPS_PER_BLOCK), JOIN_BLOCK_DIM, 0, s>>>(
                                qctx,
                                next_ptr[warp_id],
                                num_warp,
                                new_res,
                                max_new_res_size,
                                new_res_size,
                                order[warp_id],
                                temp_order_u,
                                min_offs[warp_id][temp_order_u],
                                max_depth,
                                only_one_group,
                                pending_count,
                                stop_on_first,
                                count_fms,
                                find_first_flag,
                                fms_counter,
                                nullptr, 0, false, true
                            );
                            cudaErrorCheckInKernel(cudaGetLastError());
                            freeMemoryNeuGN<<<1, WARP_SIZE, 0, s>>>(next_ptr[warp_id]);
                            cudaErrorCheckInKernel(cudaGetLastError());
                            cudaStreamDestroy(s);

                            order[warp_id].u[depth[warp_id]] = temp_order_u;
                            queue_pos[warp_id][order[warp_id].u[depth[warp_id]]] = queue_size[warp_id][order[warp_id].u[depth[warp_id]]];
                            start[warp_id][order[warp_id].u[depth[warp_id]]] = intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]];
                        }
                    }
                    else
                    {
                        if (lane_id == 0)
                        {
                            const char *err_str = cudaGetErrorString(cucheck_err);
                            printf("Skip load balancing due to %s at %s (%d)\n", err_str, __FILE__, __LINE__);
                        }
                    }
                    __syncwarp();
                }
            }
        }
        __syncwarp();

        if (findFirstAlreadySet(stop_on_first, find_first_flag) || (only_one_group && *new_res_size >= max_new_res_size)) return;
        __syncwarp();

        if (queue_pos[warp_id][order[warp_id].u[depth[warp_id]]] >= queue_size[warp_id][order[warp_id].u[depth[warp_id]]])
        {
            if (start[warp_id][order[warp_id].u[depth[warp_id]]] >= intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]])
            {
                // no more intersection to do, backtrack
                if (lane_id == 0)
                {
#ifdef DEBUG
                    printf("warp_id=%d, backtrack depth %d->%d\n", warp_id, depth[warp_id], depth[warp_id] - 1);
#endif
                    queue_pos[warp_id][order[warp_id].u[depth[warp_id]]] = 0u;
                    queue_size[warp_id][order[warp_id].u[depth[warp_id]]] = 0u;
                    start[warp_id][order[warp_id].u[depth[warp_id]]] = 0u;
                }
                __syncwarp();
                unmap_u_ctx(qctx,
                    order[warp_id].u[depth[warp_id]],
                    mapped_vs[warp_id], intersection_input[warp_id], intersection_input_sizes[warp_id],
                    s_utils, warp_id, lane_id, mq_tries_ctx(qctx)
                );
                __syncwarp();
                if (lane_id == 0)
                {
                    if (intersection_input[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]] == NULL)
                    {
                        intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]] = UINT32_MAX;
                    }
                    num_partial_results[warp_id][depth[warp_id] - 1] += num_partial_results[warp_id][depth[warp_id]];

                    num_partial_results[warp_id][depth[warp_id]] = 0u;

                    mapped_vs[warp_id] &= (~(QUERY_MASK_BIT(order[warp_id].u[depth[warp_id]])));
                    order[warp_id].u[depth[warp_id]] = UINT8_MAX;

                    while (mask_index[warp_id] > 0 && ((~mapped_vs[warp_id]) & mq_plan_ctx(qctx).masks_[mask_index[warp_id] - 1]))
                    {
                        mask_index[warp_id] --;
                        //printf("unset mask %d\n", mask_index[warp_id]);
                    }
                    depth[warp_id]--;
                }
                __syncwarp();

                if (depth[warp_id] >= initial_depth[warp_id])
                {
                    if (lane_id == 0)
                    {
                        queue_pos[warp_id][order[warp_id].u[depth[warp_id]]]++;
                        //printf("depth=%d, order=%d\n", depth[warp_id], order[warp_id].u[depth[warp_id]]);
                        if (queue_pos[warp_id][order[warp_id].u[depth[warp_id]]] >= queue_size[warp_id][order[warp_id].u[depth[warp_id]]])
                        {
                            cur_v = UINT32_MAX;
                        }
                        else
                        {
                            // map a new v to u
                            cur_v = result_queue[warp_id][order[warp_id].u[depth[warp_id]]][queue_pos[warp_id][order[warp_id].u[depth[warp_id]]]];
                        }
                    }
                    __syncwarp();
                    if (findFirstAlreadySet(stop_on_first, find_first_flag) || (only_one_group && *new_res_size >= max_new_res_size)) return;
                    cur_v = __shfl_sync(0xffffffff, cur_v, 0);
#ifdef DEBUG
                    if (lane_id == 0) printf("select vertex %d, and update its neighbors\n", cur_v);
                    __syncwarp();
#endif
                    if (cur_v == UINT32_MAX) continue;
                    if ((!C_LB_ENABLE) || depth[warp_id] - initial_depth[warp_id] <= 1 || num_partial_results[warp_id][depth[warp_id]] < 1000000)
                    {
                        map_new_v_ctx(qctx,
                            order[warp_id].u[depth[warp_id]], cur_v,
                            mapped_vs[warp_id], intersection_input[warp_id], intersection_input_sizes[warp_id],
                            s_utils, warp_id, lane_id
                        );
                    }
                    else
                    {
                        cudaError_t cucheck_err = cudaSuccess;
                        if (lane_id == 0)
                        {
                            //if (lane_id == 0) printf("xxtrigger %lu %d\n", global_warp_id, depth[warp_id]);
                            uint32_t max_size = queue_size[warp_id][order[warp_id].u[depth[warp_id]]] - queue_pos[warp_id][order[warp_id].u[depth[warp_id]]] + intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]] - start[warp_id][order[warp_id].u[depth[warp_id]]];
                            cucheck_err = cudaMalloc(&(next_ptr[warp_id]), sizeof(uint32_t) * (depth[warp_id] + 1) * max_size);
                        }
                        __shfl_sync(0xffffffff, cucheck_err, 0u);

                        if (cucheck_err == cudaSuccess)
                        {
                            // do other intersection
                            if (lane_id + queue_pos[warp_id][order[warp_id].u[depth[warp_id]]] < queue_size[warp_id][order[warp_id].u[depth[warp_id]]])
                            {
                                for (uint8_t j = 0; j < depth[warp_id]; j++)
                                {
                                    next_ptr[warp_id][lane_id * (depth[warp_id] + 1) + j] = result_queue[warp_id][order[warp_id].u[j]][queue_pos[warp_id][order[warp_id].u[j]]];
                                }
                                next_ptr[warp_id][lane_id * (depth[warp_id] + 1) + depth[warp_id]] = result_queue[warp_id][order[warp_id].u[depth[warp_id]]][queue_pos[warp_id][order[warp_id].u[depth[warp_id]]] + lane_id];
                            }
                            __syncwarp();
                            next_partial_result_progress[warp_id] = queue_size[warp_id][order[warp_id].u[depth[warp_id]]] - queue_pos[warp_id][order[warp_id].u[depth[warp_id]]];

                            while (start[warp_id][order[warp_id].u[depth[warp_id]]] < intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]])
                            {
                                if (fusionPostJoinWarpSubsetShouldYield(linear_done, first_unfinished_local, local_warp_id, lane_id)) return;
                                bool found = false;
                                __syncwarp();
                                const uint32_t *min_array =
                                    intersection_input[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]] == NULL ?
                                    mq_tries_ctx(qctx).compacted_vs_ + min_offs[warp_id][order[warp_id].u[depth[warp_id]]] * mq_max_l_freq_ctx(qctx) :
                                    intersection_input[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]];

                                const uint32_t& elem_index = start[warp_id][order[warp_id].u[depth[warp_id]]] + lane_id;

                                const bool fms_valid_step = elem_index < intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]];
                                countEnumerationStep(count_fms, find_first_flag, fms_counter,
                    fms_valid_step ? min_array[elem_index] : 0u, fms_valid_step);

                                found = gpuIntersection_ctx(qctx,
                                    intersection_input[warp_id],
                                    intersection_input_sizes[warp_id],
                                    min_array,
                                    min_offs[warp_id][order[warp_id].u[depth[warp_id]]],
                                    start[warp_id][order[warp_id].u[depth[warp_id]]],
                                    mq_order_offs_ctx(qctx)[order[warp_id].u[depth[warp_id]]],
                                    mq_order_offs_ctx(qctx)[order[warp_id].u[depth[warp_id]] + 1],
                                    lane_id
                                );
                                __syncwarp();
                                if (found)
                                {
                                    for (uint8_t i = 0u; i < depth[warp_id]; i++)
                                    {
                                        if (result_queue[warp_id][order[warp_id].u[i]][queue_pos[warp_id][order[warp_id].u[i]]] == min_array[elem_index])
                                        {
                                            found = false;
                                            break;
                                        }
                                    }
                                }
                                __syncwarp();
                                if (found)
                                {
                                    auto group = cooperative_groups::coalesced_threads();
                                    auto rank = group.thread_rank();
                                    for (uint8_t j = 0; j < depth[warp_id]; j++)
                                    {
                                        next_ptr[warp_id][(next_partial_result_progress[warp_id] + rank) * (depth[warp_id] + 1) + j] = result_queue[warp_id][order[warp_id].u[j]][queue_pos[warp_id][order[warp_id].u[j]]];
                                    }
                                    next_ptr[warp_id][(next_partial_result_progress[warp_id] + rank) * (depth[warp_id] + 1) + depth[warp_id]] = min_array[elem_index];
                                    if (rank == 0)
                                    {
                                        next_partial_result_progress[warp_id] += group.size();
                                    }
                                }
                                __syncwarp();
                                if (lane_id == 0)
                                {
                                    start[warp_id][order[warp_id].u[depth[warp_id]]] = min(
                                        start[warp_id][order[warp_id].u[depth[warp_id]]] + WARP_SIZE,
                                        intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]]
                                    );
                                }
                                __syncwarp();
                            }
                            __syncwarp();
                            if (lane_id == 0)
                            {
                                cudaStream_t s;
                                cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
                                atomicOr(lb_triggered, 1u);

                                joinDFSGroupKernelKernelNeuGN<<<DIV_CEIL(next_partial_result_progress[warp_id], EGSM_FUSION_POST_JOIN_MAX_WARPS_PER_BLOCK), JOIN_BLOCK_DIM, 0, s>>>(
                                    qctx,
                                    next_ptr[warp_id],
                                    next_partial_result_progress[warp_id],
                                    new_res,
                                    max_new_res_size,
                                    new_res_size,
                                    order[warp_id],
                                    UINT8_MAX,
                                    UINT8_MAX,
                                    max_depth,
                                    only_one_group,
                                    pending_count,
                                    stop_on_first,
                                    count_fms,
                                    find_first_flag,
                                    fms_counter,
                                    nullptr, 0, false, false
                                );
                                cudaErrorCheckInKernel(cudaGetLastError());
                                freeMemoryNeuGN<<<1, WARP_SIZE, 0, s>>>(next_ptr[warp_id]);
                                cudaErrorCheckInKernel(cudaGetLastError());
                                cudaStreamDestroy(s);

                                queue_pos[warp_id][order[warp_id].u[depth[warp_id]]] = queue_size[warp_id][order[warp_id].u[depth[warp_id]]];
                                start[warp_id][order[warp_id].u[depth[warp_id]]] = intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]];
                                num_partial_results[warp_id][depth[warp_id]] = 0u;
                            }
                        }
                        else
                        {
                            if (lane_id == 0)
                            {
                                const char *err_str = cudaGetErrorString(cucheck_err);
                                printf("Skip load balancing due to %s at %s (%d)\n", err_str, __FILE__, __LINE__);
                            }
                            __syncwarp();
                            map_new_v_ctx(qctx,
                                order[warp_id].u[depth[warp_id]], cur_v,
                                mapped_vs[warp_id], intersection_input[warp_id], intersection_input_sizes[warp_id],
                                s_utils, warp_id, lane_id
                            );
                        }
                        __syncwarp();
                    }
                    __syncwarp();
                }
            }
            else
            {
#ifdef DEBUG
                if (lane_id == 0) printf("warp_id=%d, start=%d, intersection_size=%d\n", warp_id, start[warp_id][order[warp_id].u[depth[warp_id]]], intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]]);
                __syncwarp();
#endif
                // need to start/continue the intersection
                if (fusionPostJoinWarpSubsetShouldYield(linear_done, first_unfinished_local, local_warp_id, lane_id)) return;
                bool found;
                if (lane_id == 0)
                {
                    queue_pos[warp_id][order[warp_id].u[depth[warp_id]]] = 0u;
                    queue_size[warp_id][order[warp_id].u[depth[warp_id]]] = 0u;
                }
                __syncwarp();
                const uint32_t *min_array =
                    intersection_input[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]] == NULL ?
                    mq_tries_ctx(qctx).compacted_vs_ + min_offs[warp_id][order[warp_id].u[depth[warp_id]]] * mq_max_l_freq_ctx(qctx) :
                    intersection_input[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]];

                const uint32_t& elem_index = start[warp_id][order[warp_id].u[depth[warp_id]]] + lane_id;

                if (findFirstAlreadySet(stop_on_first, find_first_flag) || (only_one_group && *new_res_size >= max_new_res_size)) return;
                const bool fms_valid_step = elem_index < intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]];
                countEnumerationStep(count_fms, find_first_flag, fms_counter,
                    fms_valid_step ? min_array[elem_index] : 0u, fms_valid_step);

                found = gpuIntersection_ctx(qctx,
                    intersection_input[warp_id],
                    intersection_input_sizes[warp_id],
                    min_array,
                    min_offs[warp_id][order[warp_id].u[depth[warp_id]]],
                    start[warp_id][order[warp_id].u[depth[warp_id]]],
                    mq_order_offs_ctx(qctx)[order[warp_id].u[depth[warp_id]]],
                    mq_order_offs_ctx(qctx)[order[warp_id].u[depth[warp_id]] + 1],
                    lane_id
                );
                __syncwarp();
                // check if the vertex has already been visited
                if (found)
                {
                    for (uint8_t i = 0u; i < depth[warp_id]; i++)
                    {
                        if (result_queue[warp_id][order[warp_id].u[i]][queue_pos[warp_id][order[warp_id].u[i]]] == min_array[elem_index])
                        {
                            found = false;
                            break;
                        }
                    }
                }
                __syncwarp();
                if (found)
                {
#ifdef DEBUG
                    printf("found %u\n", min_array[elem_index]);
#endif
                    auto group = cooperative_groups::coalesced_threads();
                    auto rank = group.thread_rank();
                    if (depth[warp_id] == max_depth - 1)
                    {
                        const uint8_t current_u = order[warp_id].u[depth[warp_id]];
                        const uint8_t final_count = static_cast<uint8_t>(group.size());
                        result_queue[warp_id][current_u][rank] = min_array[elem_index];
                        group.sync();

                        if (rank == 0)
                        {
                            const bool use_neug_for_current_depth =
                                use_neug && (depth[warp_id] == initial_depth[warp_id]);
                            sort_candidates_by_neugn_score_single_thread(
                                result_queue[warp_id][current_u],
                                final_count,
                                (use_neug_for_current_depth && neug_logits != nullptr) ? (neug_logits + global_warp_id * neug_vocab) : nullptr,
                                neug_vocab,
                                use_neug_for_current_depth);

                            for (uint8_t cand_i = 0u; cand_i < final_count; ++cand_i)
                            {
                                if (findFirstAlreadySet(stop_on_first, find_first_flag) ||
                                    (only_one_group && *new_res_size >= max_new_res_size))
                                {
                                    break;
                                }

                                const uint32_t selected_candidate = result_queue[warp_id][current_u][cand_i];
                                unsigned long long int write_pos = 0ul;
                                bool write_match = true;
                                if (stop_on_first)
                                {
                                    write_match = egsmClaimComponentMatch(find_first_flag, selected_candidate);
                                    if (write_match)
                                    {
                                        write_pos = atomicAdd(new_res_size, 1ul);
                                    }
                                }
                                else
                                {
                                    write_pos = atomicAdd(new_res_size, 1ul);
                                }
                                if (write_match && only_one_group)
                                {
                                    if (write_pos >= max_new_res_size)
                                    {
                                        atomicMin(new_res_size, max_new_res_size);
                                        continue;
                                    }
                                    for (uint32_t j = 0; j < max_depth; j++)
                                    {
                                        if (j != depth[warp_id])
                                            C_MEMPOOL.array_[(new_res + write_pos * max_depth + mq_plan_ctx(qctx).res_pos[order[warp_id].u[j]]) % C_MEMPOOL.capability_] = result_queue[warp_id][order[warp_id].u[j]][queue_pos[warp_id][order[warp_id].u[j]]];
                                        else
                                            C_MEMPOOL.array_[(new_res + write_pos * max_depth + mq_plan_ctx(qctx).res_pos[order[warp_id].u[j]]) % C_MEMPOOL.capability_] = selected_candidate;
                                    }
                                }
                            }
                        }
                    }
                    else
                    {
                        result_queue[warp_id][order[warp_id].u[depth[warp_id]]][rank] = min_array[elem_index];

                        if (0 == rank) {
                            queue_pos[warp_id][order[warp_id].u[depth[warp_id]]] = 0u;
                            queue_size[warp_id][order[warp_id].u[depth[warp_id]]] = group.size();
                        }
                    }
                }
                __syncwarp();
                if (findFirstAlreadySet(stop_on_first, find_first_flag) || (only_one_group && *new_res_size >= max_new_res_size)) return;

                __syncwarp();
                if (lane_id == 0)
                {
                    num_partial_results[warp_id][depth[warp_id]] += 1;
                    start[warp_id][order[warp_id].u[depth[warp_id]]] = min(start[warp_id][order[warp_id].u[depth[warp_id]]] + WARP_SIZE,
                        intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]]);
#ifdef DEBUG
                    if (lane_id == 0) printf("warp_id=%d, start=%d, intersection_size=%d\n", warp_id, start[warp_id][order[warp_id].u[depth[warp_id]]], intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]]);
#endif
                }
                __syncwarp();
                if (depth[warp_id] < max_depth - 1 && queue_size[warp_id][order[warp_id].u[depth[warp_id]]] > 0)
                {
                    const bool use_neug_for_current_depth =
                        use_neug && (depth[warp_id] == initial_depth[warp_id]);
                    sort_candidates_by_neugn_score(
                        result_queue[warp_id][order[warp_id].u[depth[warp_id]]],
                        queue_size[warp_id][order[warp_id].u[depth[warp_id]]],
                        (use_neug_for_current_depth && neug_logits != nullptr) ? (neug_logits + global_warp_id * neug_vocab) : nullptr,
                        neug_vocab,
                        use_neug_for_current_depth,
                        lane_id,
                        global_warp_id,
                        static_cast<int>(depth[warp_id]),
                        order[warp_id].u[depth[warp_id]]);
                    // update intersection_input and intersection_input_sizes for unmapped vertices
                    uint32_t cur_v = result_queue[warp_id][order[warp_id].u[depth[warp_id]]][0];
#ifdef DEBUG
                    if (lane_id == 0) printf("map %d to %d\n", order[warp_id].u[depth[warp_id]], cur_v);
                    __syncwarp();
#endif
                    map_new_v_ctx(qctx,
                        order[warp_id].u[depth[warp_id]],
                        cur_v,
                        mapped_vs[warp_id],
                        intersection_input[warp_id],
                        intersection_input_sizes[warp_id],
                        s_utils,
                        warp_id,
                        lane_id
                    );
                    if (lane_id == 0)
                    {
                        depth[warp_id] ++;
#ifdef DEBUG
                        printf("next level depth: %d->%d\n", depth[warp_id] - 1, depth[warp_id]);
#endif
                    }
                }
            }
        }
        else
        {
            if (lane_id == 0)
            {
#ifdef DEBUG
                printf("move to queue_pos=%d, next candidate=%d, at depth=%d\n", queue_pos[warp_id][order[warp_id].u[depth[warp_id]]], result_queue[warp_id][order[warp_id].u[depth[warp_id]]][queue_pos[warp_id][order[warp_id].u[depth[warp_id]]]], depth[warp_id]);
#endif
                depth[warp_id] ++;
            }
        }
        __syncwarp();
    }


}

#endif // EGSM_FUSION_POST_JOIN_COMPONENT_DEVICE_CUH
