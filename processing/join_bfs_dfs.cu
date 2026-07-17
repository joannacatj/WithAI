
#include <cooperative_groups.h>
#include "utils/config.h"
#include "utils/types.h"
#include "utils/cuda_helpers.h"
#include "utils/globals.h"
#include "utils/mem_pool.h"
#include "graph/graph.h"
#include "structures/hashed_tries.h"
#include "processing/plan.h"
#include "processing/common.h"
#include "processing/join_bfs_dfs.h"

#ifndef EGSM_DEVICE_LB_MAX_INFLIGHT
#define EGSM_DEVICE_LB_MAX_INFLIGHT 128u
#endif

// A dynamic load-balancing job occupies two pending device launches: the child
// DFS grid and the ordered cleanup grid.  The original implementation allowed
// every parent warp to enqueue both grids at once, so a query with millions of
// partial results exhausted cudaLimitDevRuntimePendingLaunchCount.  Keep a
// conservative software budget and fall back to the parent warp when it is full.
__forceinline__ __device__ bool tryAcquireDynamicLbSlot(uint32_t *pending_count)
{
    if (pending_count == nullptr) return false;

    uint32_t observed = atomicAdd(pending_count, 0u);
    while (observed < static_cast<uint32_t>(EGSM_DEVICE_LB_MAX_INFLIGHT))
    {
        const uint32_t previous = atomicCAS(pending_count, observed, observed + 1u);
        if (previous == observed) return true;
        observed = previous;
    }
    return false;
}

__forceinline__ __device__ void releaseDynamicLbSlot(uint32_t *pending_count)
{
    if (pending_count != nullptr) atomicSub(pending_count, 1u);
}

__global__ void freeMemory(uint32_t *next_ptr, uint32_t *pending_count)
{
    if (blockIdx.x == 0 && threadIdx.x == 0)
    {
        const cudaError_t free_err = cudaFree(next_ptr);
        if (free_err != cudaSuccess)
        {
            printf("Dynamic-LB cleanup cudaFree failed: %s at %s (%d)\n",
                   cudaGetErrorString(free_err), __FILE__, __LINE__);
        }
        releaseDynamicLbSlot(pending_count);
    }
}


__forceinline__ __device__ bool findFirstAlreadySet(
    bool stop_on_first,
    uint32_t *find_first_flag
) {
    return stop_on_first && find_first_flag != nullptr && atomicAdd(find_first_flag, 0u) != 0u;
}

__forceinline__ __device__ void countEnumerationStep(
    bool count_fms,
    uint32_t *find_first_flag,
    unsigned long long int *fms_counter,
    bool valid_step
) {
    if (
        count_fms && valid_step &&
        fms_counter != nullptr &&
        (find_first_flag == nullptr || atomicAdd(find_first_flag, 0u) == 0u)
    ) {
        atomicAdd(fms_counter, 1ull);
    }
}

__global__ void joinDFSGroupKernelKernel(
    uint32_t *res,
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
    bool stop_on_first,
    bool count_fms,
    uint32_t *find_first_flag,
    unsigned long long int *fms_counter
) {
    if (findFirstAlreadySet(stop_on_first, find_first_flag) || (only_one_group && *new_res_size >= max_new_res_size)) return;

    __shared__ uint32_t result_queue[JOIN_WARP_PER_BLOCK][MAX_VCOUNT][WARP_SIZE];
    __shared__ uint8_t queue_pos[JOIN_WARP_PER_BLOCK][MAX_VCOUNT];
    __shared__ uint8_t queue_size[JOIN_WARP_PER_BLOCK][MAX_VCOUNT];
    __shared__ uint32_t *intersection_input[JOIN_WARP_PER_BLOCK][MAX_ECOUNT * 2];
    __shared__ uint32_t intersection_input_sizes[JOIN_WARP_PER_BLOCK][MAX_ECOUNT * 2];
    __shared__ uint32_t start[JOIN_WARP_PER_BLOCK][MAX_VCOUNT];
    __shared__ int8_t depth[JOIN_WARP_PER_BLOCK];
    __shared__ int8_t initial_depth[JOIN_WARP_PER_BLOCK];
    __shared__ int8_t mask_index[JOIN_WARP_PER_BLOCK];

    __shared__ uint32_t num_partial_results[JOIN_WARP_PER_BLOCK][MAX_VCOUNT];
    //__shared__ uint32_t next_partial_result_progress[JOIN_WARP_PER_BLOCK];
    //__shared__ uint32_t *next_ptr[JOIN_WARP_PER_BLOCK];

    // dynamic ordering
    __shared__ InitialOrder order[JOIN_WARP_PER_BLOCK];
    __shared__ query_mask_t mapped_vs[JOIN_WARP_PER_BLOCK];
    __shared__ uint8_t min_offs[JOIN_WARP_PER_BLOCK][MAX_VCOUNT];

    __shared__ GraphUtils s_utils;
    __shared__ uint32_t tries_vsizes[MAX_ECOUNT * 2];

    copyUtilsConstantToShared(s_utils);
    // move data to shared memory
    for (uint32_t i = threadIdx.x; i < C_NUM_EQ * 2; i += blockDim.x)
    {
        tries_vsizes[i] = tries.compacted_vs_sizes_[i];
    }
    __syncthreads();

    uint32_t warp_id = threadIdx.x / WARP_SIZE;
    unsigned long long int global_warp_id = blockIdx.x * JOIN_WARP_PER_BLOCK + warp_id;
    uint32_t lane_id = threadIdx.x % WARP_SIZE;
    uint32_t cur_v;

    if (global_warp_id >= res_size)
    {
        return;
    }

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
        if (lane_id < C_NUM_VQ)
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
    __syncwarp();
    
    if (findFirstAlreadySet(stop_on_first, find_first_flag) || (only_one_group && *new_res_size >= max_new_res_size)) return;

    // fill in the initial partial result
    if (lane_id < depth[warp_id])
    {
        result_queue[warp_id][order[warp_id].u[lane_id]][order[warp_id].u[lane_id]] = 
            res[global_warp_id * depth[warp_id] + lane_id];
    }
    __syncwarp();
    if (lane_id < C_NUM_VQ)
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
        map_new_v(
            order[warp_id].u[i],
            result_queue[warp_id][order[warp_id].u[i]][queue_pos[warp_id][order[warp_id].u[i]]],
            mapped_vs[warp_id],
            intersection_input[warp_id],
            intersection_input_sizes[warp_id],
            s_utils,
            warp_id,
            lane_id
        );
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
                        start[warp_id][order[warp_id].u[depth[warp_id]]] = global_warp_id * WARP_SIZE;

                        if (intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]] == UINT32_MAX)
                        {
                            intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]] = 
                                min(tries_vsizes[min_offs[warp_id][order[warp_id].u[depth[warp_id]]]],
                                start[warp_id][order[warp_id].u[depth[warp_id]]] + WARP_SIZE);
                        }
                        else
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
                    set_next_u(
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
                set_next_u(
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
                unmap_u(
                    order[warp_id].u[depth[warp_id]],
                    mapped_vs[warp_id], intersection_input[warp_id], intersection_input_sizes[warp_id],
                    s_utils, warp_id, lane_id, tries
                );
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

                    while (((~mapped_vs[warp_id]) & c_plan.masks_[mask_index[warp_id] - 1]) && mask_index[warp_id] > 0)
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
                    //if (depth[warp_id] - initial_depth[warp_id] <= 1 || num_partial_results[warp_id][depth[warp_id]] < 100000)
                    {
                        map_new_v(
                            order[warp_id].u[depth[warp_id]],
                            cur_v,
                            mapped_vs[warp_id], intersection_input[warp_id],
                            intersection_input_sizes[warp_id],
                            s_utils,
                            warp_id,
                            lane_id
                        );
                    }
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
                    tries.compacted_vs_ + min_offs[warp_id][order[warp_id].u[depth[warp_id]]] * C_MAX_L_FREQ :
                    intersection_input[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]];
                
                const uint32_t& elem_index = start[warp_id][order[warp_id].u[depth[warp_id]]] + lane_id;

                if (findFirstAlreadySet(stop_on_first, find_first_flag) || (only_one_group && *new_res_size >= max_new_res_size)) return;

                const bool fms_valid_step = elem_index < intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]];
                countEnumerationStep(count_fms, find_first_flag, fms_counter, fms_valid_step);

                found = gpuIntersection(
                    intersection_input[warp_id],
                    intersection_input_sizes[warp_id],
                    min_array,
                    min_offs[warp_id][order[warp_id].u[depth[warp_id]]],
                    start[warp_id][order[warp_id].u[depth[warp_id]]],
                    C_ORDER_OFFS[order[warp_id].u[depth[warp_id]]],
                    C_ORDER_OFFS[order[warp_id].u[depth[warp_id]] + 1],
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
                        unsigned long long int write_pos = 0ul;
                        bool write_match = true;
                        if (stop_on_first)
                        {
                            write_match = (atomicCAS(find_first_flag, 0u, 1u) == 0u);
                            if (write_match)
                            {
                                write_pos = atomicAdd(new_res_size, 1ul);
                            }
                        }
                        else
                        {
                            write_pos = atomicAdd(new_res_size, 1ul);
                        }
                        if (write_match && only_one_group && write_pos < max_new_res_size)
                        {
#ifdef DEBUG
                            printf("num_results=%d\n", write_pos);
                            if (rank == 0) printf("complete results: \n");
                            group.sync();
                            for (uint32_t j = 0; j < C_NUM_VQ; j++)
                            {
                                if (j != order[warp_id].u[depth[warp_id]])
                                    printf("%d\t", result_queue[warp_id][j][queue_pos[warp_id][j]]);
                                else
                                    printf("%d\t", min_array[elem_index]);
                                if (rank == 0) printf("\n");
                                group.sync();
                            }
#endif
                            if (only_one_group)
                            {
                                for (uint32_t j = 0; j < max_depth; j++)
                                {
                                    if (j != depth[warp_id])
                                        C_MEMPOOL.array_[(new_res + write_pos * max_depth + c_plan.res_pos[order[warp_id].u[j]]) % C_MEMPOOL.capability_] = result_queue[warp_id][order[warp_id].u[j]][queue_pos[warp_id][order[warp_id].u[j]]];
                                    else
                                        C_MEMPOOL.array_[(new_res + write_pos * max_depth + c_plan.res_pos[order[warp_id].u[j]]) % C_MEMPOOL.capability_] = min_array[elem_index];
                                }
                            }
                            else
                            {
                                for (uint32_t j = 0; j < max_depth; j++)
                                {
                                    if (j != depth[warp_id])
                                        C_MEMPOOL.array_[(new_res + (write_pos % max_new_res_size) * max_depth + c_plan.res_pos[order[warp_id].u[j]]) % C_MEMPOOL.capability_] = result_queue[warp_id][order[warp_id].u[j]][queue_pos[warp_id][order[warp_id].u[j]]];
                                    else
                                        C_MEMPOOL.array_[(new_res + (write_pos % max_new_res_size) * max_depth + c_plan.res_pos[order[warp_id].u[j]]) % C_MEMPOOL.capability_] = min_array[elem_index];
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
                    // update intersection_input and intersection_input_sizes for unmapped vertices
                    uint32_t cur_v = result_queue[warp_id][order[warp_id].u[depth[warp_id]]][0];
#ifdef DEBUG
                    if (lane_id == 0) printf("map %d to %d\n", order[warp_id].u[depth[warp_id]], cur_v);
                    __syncwarp();
#endif
                    map_new_v(
                        order[warp_id].u[depth[warp_id]], cur_v,
                        mapped_vs[warp_id], intersection_input[warp_id], intersection_input_sizes[warp_id],
                        s_utils, warp_id, lane_id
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


__global__ void joinDFSGroupKernel(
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
    unsigned long long int *fms_counter
) {
    if (findFirstAlreadySet(stop_on_first, find_first_flag) || (only_one_group && *new_res_size >= max_new_res_size)) return;

    __shared__ uint32_t result_queue[JOIN_WARP_PER_BLOCK][MAX_VCOUNT][WARP_SIZE];
    __shared__ uint8_t queue_pos[JOIN_WARP_PER_BLOCK][MAX_VCOUNT];
    __shared__ uint8_t queue_size[JOIN_WARP_PER_BLOCK][MAX_VCOUNT];
    __shared__ uint32_t *intersection_input[JOIN_WARP_PER_BLOCK][MAX_ECOUNT * 2];
    __shared__ uint32_t intersection_input_sizes[JOIN_WARP_PER_BLOCK][MAX_ECOUNT * 2];
    __shared__ uint32_t start[JOIN_WARP_PER_BLOCK][MAX_VCOUNT];
    __shared__ int8_t depth[JOIN_WARP_PER_BLOCK];
    __shared__ int8_t initial_depth[JOIN_WARP_PER_BLOCK];
    __shared__ int8_t mask_index[JOIN_WARP_PER_BLOCK];

    __shared__ uint32_t num_partial_results[JOIN_WARP_PER_BLOCK][MAX_VCOUNT];
    __shared__ unsigned long long int next_partial_result_progress[JOIN_WARP_PER_BLOCK];
    __shared__ uint32_t *next_ptr[JOIN_WARP_PER_BLOCK];

    // dynamic ordering
    __shared__ InitialOrder order[JOIN_WARP_PER_BLOCK];
    __shared__ query_mask_t mapped_vs[JOIN_WARP_PER_BLOCK];
    __shared__ uint8_t min_offs[JOIN_WARP_PER_BLOCK][MAX_VCOUNT];

    __shared__ GraphUtils s_utils;
    __shared__ uint32_t tries_vsizes[MAX_ECOUNT * 2];

    copyUtilsConstantToShared(s_utils);
    // move data to shared memory
    for (uint32_t i = threadIdx.x; i < C_NUM_EQ * 2; i += blockDim.x)
    {
        tries_vsizes[i] = tries.compacted_vs_sizes_[i];
    }
    __syncthreads();

    uint32_t warp_id = threadIdx.x / WARP_SIZE;
    unsigned long long int global_warp_id = blockIdx.x * JOIN_WARP_PER_BLOCK + warp_id;
    uint32_t lane_id = threadIdx.x % WARP_SIZE;
    uint32_t cur_v;

    if (global_warp_id >= res_size)
    {
        return;
    }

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
        if (lane_id < C_NUM_VQ)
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
    if (lane_id < C_NUM_VQ)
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
        map_new_v(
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
                        start[warp_id][order[warp_id].u[depth[warp_id]]] = global_warp_id * WARP_SIZE;

                        if (intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]] == UINT32_MAX)
                        {
                            intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]] = 
                                min(tries_vsizes[min_offs[warp_id][order[warp_id].u[depth[warp_id]]]],
                                start[warp_id][order[warp_id].u[depth[warp_id]]] + WARP_SIZE);
                        }
                        else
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
                    set_next_u(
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
                set_next_u(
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
                    const uint32_t num_warp = DIV_CEIL(
                        intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]],
                        WARP_SIZE
                    );

                    int slot_acquired = 0;
                    if (lane_id == 0)
                    {
                        next_ptr[warp_id] = nullptr;
                        slot_acquired = tryAcquireDynamicLbSlot(pending_count) ? 1 : 0;
                    }
                    slot_acquired = __shfl_sync(0xffffffff, slot_acquired, 0u);

                    if (slot_acquired != 0)
                    {
                        int alloc_status = static_cast<int>(cudaSuccess);
                        if (lane_id == 0)
                        {
                            const cudaError_t alloc_err = cudaMalloc(
                                &next_ptr[warp_id],
                                sizeof(uint32_t) * static_cast<size_t>(depth[warp_id]) * num_warp
                            );
                            alloc_status = static_cast<int>(alloc_err);
                            if (alloc_err != cudaSuccess)
                            {
                                printf("Skip dynamic load balancing: cudaMalloc failed: %s at %s (%d)\n",
                                       cudaGetErrorString(alloc_err), __FILE__, __LINE__);
                                releaseDynamicLbSlot(pending_count);
                            }
                        }
                        alloc_status = __shfl_sync(0xffffffff, alloc_status, 0u);

                        if (alloc_status == static_cast<int>(cudaSuccess))
                        {
                            for (uint32_t i = lane_id; i < num_warp; i += WARP_SIZE)
                            {
                                for (uint32_t j = 0; j < static_cast<uint32_t>(depth[warp_id]); j++)
                                {
                                    next_ptr[warp_id][i * depth[warp_id] + j] =
                                        result_queue[warp_id][order[warp_id].u[j]][queue_pos[warp_id][order[warp_id].u[j]]];
                                }
                            }
                            __syncwarp();

                            if (lane_id == 0)
                            {
                                bool child_launched = false;
                                bool cleanup_queued = false;
                                cudaStream_t child_stream = nullptr;
                                const uint8_t temp_order_u = order[warp_id].u[depth[warp_id]];
                                order[warp_id].u[depth[warp_id]] = UINT8_MAX;

                                const cudaError_t stream_err =
                                    cudaStreamCreateWithFlags(&child_stream, cudaStreamNonBlocking);
                                if (stream_err == cudaSuccess)
                                {
                                    joinDFSGroupKernelKernel<<<
                                        DIV_CEIL(num_warp, JOIN_WARP_PER_BLOCK),
                                        JOIN_BLOCK_DIM,
                                        0,
                                        child_stream
                                    >>>(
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
                                        fms_counter
                                    );

                                    const cudaError_t child_err = cudaGetLastError();
                                    child_launched = (child_err == cudaSuccess);
                                    if (!child_launched)
                                    {
                                        printf("Skip dynamic load balancing: child launch failed: %s at %s (%d)\n",
                                               cudaGetErrorString(child_err), __FILE__, __LINE__);
                                    }
                                    else
                                    {
                                        freeMemory<<<1, WARP_SIZE, 0, child_stream>>>(
                                            next_ptr[warp_id], pending_count
                                        );
                                        const cudaError_t cleanup_err = cudaGetLastError();
                                        cleanup_queued = (cleanup_err == cudaSuccess);
                                        if (!cleanup_queued)
                                        {
                                            // The child already owns next_ptr.  Do not process the same work
                                            // locally or free the buffer while the child may still be reading it.
                                            // Retaining one budget slot is safer than corrupting the result.
                                            printf("Dynamic-LB cleanup launch failed after child launch: %s at %s (%d); "
                                                   "buffer retained until process exit\n",
                                                   cudaGetErrorString(cleanup_err), __FILE__, __LINE__);
                                        }
                                    }

                                    const cudaError_t destroy_err = cudaStreamDestroy(child_stream);
                                    if (destroy_err != cudaSuccess)
                                    {
                                        printf("Dynamic-LB cudaStreamDestroy failed: %s at %s (%d)\n",
                                               cudaGetErrorString(destroy_err), __FILE__, __LINE__);
                                    }
                                }
                                else
                                {
                                    printf("Skip dynamic load balancing: cudaStreamCreateWithFlags failed: %s at %s (%d)\n",
                                           cudaGetErrorString(stream_err), __FILE__, __LINE__);
                                }

                                if (child_launched)
                                {
                                    atomicOr(lb_triggered, 1u);
                                    queue_pos[warp_id][temp_order_u] = queue_size[warp_id][temp_order_u];
                                    start[warp_id][temp_order_u] =
                                        intersection_input_sizes[warp_id][min_offs[warp_id][temp_order_u]];
                                    // cleanup_queued releases the software budget asynchronously.
                                    // If cleanup was not queued, keep the reservation occupied.
                                    (void)cleanup_queued;
                                }
                                else
                                {
                                    const cudaError_t free_err = cudaFree(next_ptr[warp_id]);
                                    if (free_err != cudaSuccess)
                                    {
                                        printf("Dynamic-LB rollback cudaFree failed: %s at %s (%d)\n",
                                               cudaGetErrorString(free_err), __FILE__, __LINE__);
                                    }
                                    releaseDynamicLbSlot(pending_count);
                                }

                                order[warp_id].u[depth[warp_id]] = temp_order_u;
                            }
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
                unmap_u(
                    order[warp_id].u[depth[warp_id]],
                    mapped_vs[warp_id], intersection_input[warp_id], intersection_input_sizes[warp_id],
                    s_utils, warp_id, lane_id, tries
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

                    while (((~mapped_vs[warp_id]) & c_plan.masks_[mask_index[warp_id] - 1]) && mask_index[warp_id] > 0)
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
                        map_new_v(
                            order[warp_id].u[depth[warp_id]], cur_v,
                            mapped_vs[warp_id], intersection_input[warp_id], intersection_input_sizes[warp_id],
                            s_utils, warp_id, lane_id
                        );
                    }
                    else
                    {
                        const uint32_t saved_queue_pos =
                            queue_pos[warp_id][order[warp_id].u[depth[warp_id]]];
                        const uint32_t saved_start =
                            start[warp_id][order[warp_id].u[depth[warp_id]]];

                        int slot_acquired = 0;
                        if (lane_id == 0)
                        {
                            next_ptr[warp_id] = nullptr;
                            slot_acquired = tryAcquireDynamicLbSlot(pending_count) ? 1 : 0;
                        }
                        slot_acquired = __shfl_sync(0xffffffff, slot_acquired, 0u);

                        int alloc_status = static_cast<int>(cudaErrorMemoryAllocation);
                        if (slot_acquired != 0)
                        {
                            if (lane_id == 0)
                            {
                                const uint32_t max_size =
                                    queue_size[warp_id][order[warp_id].u[depth[warp_id]]] -
                                    queue_pos[warp_id][order[warp_id].u[depth[warp_id]]] +
                                    intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]] -
                                    start[warp_id][order[warp_id].u[depth[warp_id]]];
                                const cudaError_t alloc_err = cudaMalloc(
                                    &next_ptr[warp_id],
                                    sizeof(uint32_t) * static_cast<size_t>(depth[warp_id] + 1) * max_size
                                );
                                alloc_status = static_cast<int>(alloc_err);
                                if (alloc_err != cudaSuccess)
                                {
                                    printf("Skip dynamic load balancing: cudaMalloc failed: %s at %s (%d)\n",
                                           cudaGetErrorString(alloc_err), __FILE__, __LINE__);
                                    releaseDynamicLbSlot(pending_count);
                                }
                            }
                            alloc_status = __shfl_sync(0xffffffff, alloc_status, 0u);
                        }

                        int child_launched = 0;
                        if (slot_acquired != 0 && alloc_status == static_cast<int>(cudaSuccess))
                        {
                            // Materialize the remaining work assigned to this parent warp.
                            if (lane_id + queue_pos[warp_id][order[warp_id].u[depth[warp_id]]] <
                                queue_size[warp_id][order[warp_id].u[depth[warp_id]]])
                            {
                                for (uint8_t j = 0; j < depth[warp_id]; j++)
                                {
                                    next_ptr[warp_id][lane_id * (depth[warp_id] + 1) + j] =
                                        result_queue[warp_id][order[warp_id].u[j]][queue_pos[warp_id][order[warp_id].u[j]]];
                                }
                                next_ptr[warp_id][lane_id * (depth[warp_id] + 1) + depth[warp_id]] =
                                    result_queue[warp_id][order[warp_id].u[depth[warp_id]]]
                                                [queue_pos[warp_id][order[warp_id].u[depth[warp_id]]] + lane_id];
                            }
                            __syncwarp();
                            next_partial_result_progress[warp_id] =
                                queue_size[warp_id][order[warp_id].u[depth[warp_id]]] -
                                queue_pos[warp_id][order[warp_id].u[depth[warp_id]]];

                            while (start[warp_id][order[warp_id].u[depth[warp_id]]] <
                                   intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]])
                            {
                                bool found = false;
                                __syncwarp();
                                const uint32_t *min_array =
                                    intersection_input[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]] == nullptr ?
                                    tries.compacted_vs_ +
                                        min_offs[warp_id][order[warp_id].u[depth[warp_id]]] * C_MAX_L_FREQ :
                                    intersection_input[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]];

                                const uint32_t elem_index =
                                    start[warp_id][order[warp_id].u[depth[warp_id]]] + lane_id;
                                const bool fms_valid_step =
                                    elem_index < intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]];
                                countEnumerationStep(count_fms, find_first_flag, fms_counter, fms_valid_step);

                                found = gpuIntersection(
                                    intersection_input[warp_id],
                                    intersection_input_sizes[warp_id],
                                    min_array,
                                    min_offs[warp_id][order[warp_id].u[depth[warp_id]]],
                                    start[warp_id][order[warp_id].u[depth[warp_id]]],
                                    C_ORDER_OFFS[order[warp_id].u[depth[warp_id]]],
                                    C_ORDER_OFFS[order[warp_id].u[depth[warp_id]] + 1],
                                    lane_id
                                );
                                __syncwarp();
                                if (found)
                                {
                                    for (uint8_t i = 0u; i < depth[warp_id]; i++)
                                    {
                                        if (result_queue[warp_id][order[warp_id].u[i]][queue_pos[warp_id][order[warp_id].u[i]]] ==
                                            min_array[elem_index])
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
                                    const auto rank = group.thread_rank();
                                    for (uint8_t j = 0; j < depth[warp_id]; j++)
                                    {
                                        next_ptr[warp_id][(next_partial_result_progress[warp_id] + rank) *
                                                                  (depth[warp_id] + 1) + j] =
                                            result_queue[warp_id][order[warp_id].u[j]][queue_pos[warp_id][order[warp_id].u[j]]];
                                    }
                                    next_ptr[warp_id][(next_partial_result_progress[warp_id] + rank) *
                                                              (depth[warp_id] + 1) + depth[warp_id]] = min_array[elem_index];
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
                                const unsigned long long child_rows =
                                    next_partial_result_progress[warp_id];
                                cudaStream_t child_stream = nullptr;
                                bool cleanup_queued = false;

                                if (child_rows > 0ull)
                                {
                                    const cudaError_t stream_err =
                                        cudaStreamCreateWithFlags(&child_stream, cudaStreamNonBlocking);
                                    if (stream_err == cudaSuccess)
                                    {
                                        joinDFSGroupKernelKernel<<<
                                            DIV_CEIL(child_rows, JOIN_WARP_PER_BLOCK),
                                            JOIN_BLOCK_DIM,
                                            0,
                                            child_stream
                                        >>>(
                                            next_ptr[warp_id],
                                            child_rows,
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
                                            fms_counter
                                        );

                                        const cudaError_t child_err = cudaGetLastError();
                                        child_launched = (child_err == cudaSuccess) ? 1 : 0;
                                        if (child_launched == 0)
                                        {
                                            printf("Skip dynamic load balancing: child launch failed: %s at %s (%d)\n",
                                                   cudaGetErrorString(child_err), __FILE__, __LINE__);
                                        }
                                        else
                                        {
                                            freeMemory<<<1, WARP_SIZE, 0, child_stream>>>(
                                                next_ptr[warp_id], pending_count
                                            );
                                            const cudaError_t cleanup_err = cudaGetLastError();
                                            cleanup_queued = (cleanup_err == cudaSuccess);
                                            if (!cleanup_queued)
                                            {
                                                printf("Dynamic-LB cleanup launch failed after child launch: %s at %s (%d); "
                                                       "buffer retained until process exit\n",
                                                       cudaGetErrorString(cleanup_err), __FILE__, __LINE__);
                                            }
                                        }

                                        const cudaError_t destroy_err = cudaStreamDestroy(child_stream);
                                        if (destroy_err != cudaSuccess)
                                        {
                                            printf("Dynamic-LB cudaStreamDestroy failed: %s at %s (%d)\n",
                                                   cudaGetErrorString(destroy_err), __FILE__, __LINE__);
                                        }
                                    }
                                    else
                                    {
                                        printf("Skip dynamic load balancing: cudaStreamCreateWithFlags failed: %s at %s (%d)\n",
                                               cudaGetErrorString(stream_err), __FILE__, __LINE__);
                                    }
                                }

                                if (child_launched != 0)
                                {
                                    atomicOr(lb_triggered, 1u);
                                    queue_pos[warp_id][order[warp_id].u[depth[warp_id]]] =
                                        queue_size[warp_id][order[warp_id].u[depth[warp_id]]];
                                    start[warp_id][order[warp_id].u[depth[warp_id]]] =
                                        intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]];
                                    num_partial_results[warp_id][depth[warp_id]] = 0u;
                                    (void)cleanup_queued;
                                }
                                else
                                {
                                    // Restore the parent DFS cursor because materialization advanced it.
                                    queue_pos[warp_id][order[warp_id].u[depth[warp_id]]] = saved_queue_pos;
                                    start[warp_id][order[warp_id].u[depth[warp_id]]] = saved_start;
                                    const cudaError_t free_err = cudaFree(next_ptr[warp_id]);
                                    if (free_err != cudaSuccess)
                                    {
                                        printf("Dynamic-LB rollback cudaFree failed: %s at %s (%d)\n",
                                               cudaGetErrorString(free_err), __FILE__, __LINE__);
                                    }
                                    releaseDynamicLbSlot(pending_count);
                                }
                            }
                            child_launched = __shfl_sync(0xffffffff, child_launched, 0u);
                        }

                        if (child_launched == 0)
                        {
                            map_new_v(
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
                    tries.compacted_vs_ + min_offs[warp_id][order[warp_id].u[depth[warp_id]]] * C_MAX_L_FREQ :
                    intersection_input[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]];
                
                const uint32_t& elem_index = start[warp_id][order[warp_id].u[depth[warp_id]]] + lane_id;

                if (findFirstAlreadySet(stop_on_first, find_first_flag) || (only_one_group && *new_res_size >= max_new_res_size)) return;
                const bool fms_valid_step = elem_index < intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]];
                countEnumerationStep(count_fms, find_first_flag, fms_counter, fms_valid_step);

                found = gpuIntersection(
                    intersection_input[warp_id],
                    intersection_input_sizes[warp_id],
                    min_array,
                    min_offs[warp_id][order[warp_id].u[depth[warp_id]]],
                    start[warp_id][order[warp_id].u[depth[warp_id]]],
                    C_ORDER_OFFS[order[warp_id].u[depth[warp_id]]],
                    C_ORDER_OFFS[order[warp_id].u[depth[warp_id]] + 1],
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
                        unsigned long long int write_pos = 0ul;
                        bool write_match = true;
                        if (stop_on_first)
                        {
                            write_match = (atomicCAS(find_first_flag, 0u, 1u) == 0u);
                            if (write_match)
                            {
                                write_pos = atomicAdd(new_res_size, 1ul);
                            }
                        }
                        else
                        {
                            write_pos = atomicAdd(new_res_size, 1ul);
                        }
                        if (write_match && only_one_group && write_pos < max_new_res_size)
                        {
#ifdef DEBUG
                            printf("num_results=%d\n", write_pos);
                            if (rank == 0) printf("complete results: \n");
                            group.sync();
                            for (uint32_t j = 0; j < C_NUM_VQ; j++)
                            {
                                if (j != order[warp_id].u[depth[warp_id]])
                                    printf("%d\t", result_queue[warp_id][j][queue_pos[warp_id][j]]);
                                else
                                    printf("%d\t", min_array[elem_index]);
                                if (rank == 0) printf("\n");
                                group.sync();
                            }
#endif
                            if (only_one_group)
                            {
                                for (uint32_t j = 0; j < max_depth; j++)
                                {
                                    if (j != depth[warp_id])
                                        C_MEMPOOL.array_[(new_res + write_pos * max_depth + c_plan.res_pos[order[warp_id].u[j]]) % C_MEMPOOL.capability_] = result_queue[warp_id][order[warp_id].u[j]][queue_pos[warp_id][order[warp_id].u[j]]];
                                    else
                                        C_MEMPOOL.array_[(new_res + write_pos * max_depth + c_plan.res_pos[order[warp_id].u[j]]) % C_MEMPOOL.capability_] = min_array[elem_index];
                                }
                            }
                            else
                            {
                                for (uint32_t j = 0; j < max_depth; j++)
                                {
                                    if (j != depth[warp_id])
                                        C_MEMPOOL.array_[(new_res + (write_pos % max_new_res_size) * max_depth + c_plan.res_pos[order[warp_id].u[j]]) % C_MEMPOOL.capability_] = result_queue[warp_id][order[warp_id].u[j]][queue_pos[warp_id][order[warp_id].u[j]]];
                                    else
                                        C_MEMPOOL.array_[(new_res + (write_pos % max_new_res_size) * max_depth + c_plan.res_pos[order[warp_id].u[j]]) % C_MEMPOOL.capability_] = min_array[elem_index];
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
                    // update intersection_input and intersection_input_sizes for unmapped vertices
                    uint32_t cur_v = result_queue[warp_id][order[warp_id].u[depth[warp_id]]][0];
#ifdef DEBUG
                    if (lane_id == 0) printf("map %d to %d\n", order[warp_id].u[depth[warp_id]], cur_v);
                    __syncwarp();
#endif
                    map_new_v(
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
