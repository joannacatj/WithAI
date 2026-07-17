
#include <cooperative_groups.h>
#include <cfloat>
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
#include "processing/neugn_bfs_dfs.h"

__global__ void freeMemoryNeuGN(uint32_t *next_ptr)
{
    if (blockIdx.x == 0 && threadIdx.x == 0)
    {
        cudaErrorCheckInKernel(cudaFree(next_ptr));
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


__forceinline__ __device__ float candidate_neugn_score(
    uint32_t candidate,
    const float *row_logits,
    int neug_vocab
) {
    return (row_logits != nullptr && candidate < static_cast<uint32_t>(neug_vocab)) ?
        row_logits[candidate] : -FLT_MAX;
}

#ifdef DEBUG
__device__ void print_candidates_by_neugn_score(
    const char *phase,
    const uint32_t *candidates,
    uint8_t count,
    const float *row_logits,
    int neug_vocab,
    unsigned long long int global_warp_id,
    int depth,
    uint8_t query_vertex
) {
    printf("[NeuGN][CandidateSort][%s] row=%llu depth=%d query_vertex=%u count=%u\n",
           phase, global_warp_id, depth, query_vertex, count);
    for (uint8_t i = 0; i < count; ++i) {
        const uint32_t candidate = candidates[i];
        const float score = candidate_neugn_score(candidate, row_logits, neug_vocab);
        printf("  #%02u candidate=%u score=%+.6e\n", i, candidate, score);
    }
}
#endif

__device__ void sort_candidates_by_neugn_score(
    uint32_t *candidates,
    uint8_t count,
    const float *row_logits,
    int neug_vocab,
    bool use_neug,
    uint32_t lane_id,
    unsigned long long int global_warp_id,
    int depth,
    uint8_t query_vertex
) {
    if (!use_neug || row_logits == nullptr || neug_vocab <= 0 || count <= 1) return;
    if (lane_id == 0) {
#ifdef DEBUG
        print_candidates_by_neugn_score(
            "before", candidates, count, row_logits, neug_vocab,
            global_warp_id, depth, query_vertex);
#endif
        for (uint8_t i = 1; i < count; ++i) {
            uint32_t key = candidates[i];
            float key_score = candidate_neugn_score(key, row_logits, neug_vocab);
            int j = static_cast<int>(i) - 1;
            while (j >= 0) {
                uint32_t prev = candidates[j];
                float prev_score = candidate_neugn_score(prev, row_logits, neug_vocab);
                if (prev_score > key_score || (prev_score == key_score && prev < key)) break;
                candidates[j + 1] = prev;
                --j;
            }
            candidates[j + 1] = key;
        }
#ifdef DEBUG
        print_candidates_by_neugn_score(
            "after", candidates, count, row_logits, neug_vocab,
            global_warp_id, depth, query_vertex);
#endif
    }
    __syncwarp();
}

__device__ void sort_candidates_by_neugn_score_single_thread(
    uint32_t *candidates,
    uint8_t count,
    const float *row_logits,
    int neug_vocab,
    bool use_neug
) {
    if (!use_neug || row_logits == nullptr || neug_vocab <= 0 || count <= 1) return;
    for (uint8_t i = 1; i < count; ++i) {
        uint32_t key = candidates[i];
        float key_score = candidate_neugn_score(key, row_logits, neug_vocab);
        int j = static_cast<int>(i) - 1;
        while (j >= 0) {
            uint32_t prev = candidates[j];
            float prev_score = candidate_neugn_score(prev, row_logits, neug_vocab);
            if (prev_score > key_score || (prev_score == key_score && prev < key)) break;
            candidates[j + 1] = prev;
            --j;
        }
        candidates[j + 1] = key;
    }
}


__device__ void sort_candidates_by_compact_score(
    uint32_t *candidates,
    float *scores,
    uint8_t count,
    bool use_neug,
    uint32_t lane_id
) {
    if (!use_neug || candidates == nullptr || scores == nullptr || count <= 1) return;
    if (lane_id == 0) {
        for (uint8_t i = 1; i < count; ++i) {
            const uint32_t key_candidate = candidates[i];
            const float key_score = scores[i];
            int j = static_cast<int>(i) - 1;
            while (j >= 0) {
                const uint32_t prev_candidate = candidates[j];
                const float prev_score = scores[j];
                if (prev_score > key_score || (prev_score == key_score && prev_candidate < key_candidate)) break;
                candidates[j + 1] = prev_candidate;
                scores[j + 1] = prev_score;
                --j;
            }
            candidates[j + 1] = key_candidate;
            scores[j + 1] = key_score;
        }
    }
    __syncwarp();
}

__device__ void sort_candidates_by_compact_score_single_thread(
    uint32_t *candidates,
    float *scores,
    uint8_t count,
    bool use_neug
) {
    if (!use_neug || candidates == nullptr || scores == nullptr || count <= 1) return;
    for (uint8_t i = 1; i < count; ++i) {
        const uint32_t key_candidate = candidates[i];
        const float key_score = scores[i];
        int j = static_cast<int>(i) - 1;
        while (j >= 0) {
            const uint32_t prev_candidate = candidates[j];
            const float prev_score = scores[j];
            if (prev_score > key_score || (prev_score == key_score && prev_candidate < key_candidate)) break;
            candidates[j + 1] = prev_candidate;
            scores[j + 1] = prev_score;
            --j;
        }
        candidates[j + 1] = key_candidate;
        scores[j + 1] = key_score;
    }
}

__global__ void joinDFSGroupKernelKernelNeuGN(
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
    unsigned long long int *fms_counter,
    const float *neug_logits,
    int neug_vocab,
    bool use_neug,
    bool partition_next_u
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
                                    for (uint32_t j = 0; j < max_depth; j++)
                                    {
                                        if (j != depth[warp_id])
                                            C_MEMPOOL.array_[(new_res + write_pos * max_depth + c_plan.res_pos[order[warp_id].u[j]]) % C_MEMPOOL.capability_] = result_queue[warp_id][order[warp_id].u[j]][queue_pos[warp_id][order[warp_id].u[j]]];
                                        else
                                            C_MEMPOOL.array_[(new_res + write_pos * max_depth + c_plan.res_pos[order[warp_id].u[j]]) % C_MEMPOOL.capability_] = selected_candidate;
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


__forceinline__ __device__ bool gpuCheckSingleCandidate(
    uint32_t **arrays,
    uint32_t *sizes,
    uint32_t candidate,
    uint32_t min_off,
    uint32_t offset1,
    uint32_t offset2
) {
    for (uint32_t i = offset1; i < offset2; ++i) {
        if (i == min_off) continue;
        if (sizes[i] == UINT32_MAX) {
            uint2 res = tries.HashSearch(i, candidate);
            if (res.x == UINT32_MAX) return false;
        } else {
            uint32_t pos = lower_bound(arrays[i], sizes[i], candidate);
            if (pos == UINT32_MAX || arrays[i][pos] != candidate) return false;
        }
    }
    return true;
}


template <bool FillCandidates>
__global__ void collectNeuGNCompactCandidatesKernel(
    PoolElem res,
    unsigned long long int res_size,
    InitialOrder initial_order,
    uint8_t next_u,
    uint8_t next_u_min_off,
    bool partition_next_u,
    uint32_t *candidate_counts,
    const unsigned long long int *candidate_offsets,
    uint32_t *candidate_write_counts,
    uint32_t *candidate_ids,
    uint8_t *candidate_query_u,
    uint8_t *candidate_min_off
) {
    __shared__ uint32_t result_queue[JOIN_WARP_PER_BLOCK][MAX_VCOUNT][WARP_SIZE];
    __shared__ uint8_t queue_pos[JOIN_WARP_PER_BLOCK][MAX_VCOUNT];
    __shared__ uint32_t *intersection_input[JOIN_WARP_PER_BLOCK][MAX_ECOUNT * 2];
    __shared__ uint32_t intersection_input_sizes[JOIN_WARP_PER_BLOCK][MAX_ECOUNT * 2];
    __shared__ uint32_t start[JOIN_WARP_PER_BLOCK][MAX_VCOUNT];
    __shared__ int8_t depth[JOIN_WARP_PER_BLOCK];
    __shared__ int8_t mask_index[JOIN_WARP_PER_BLOCK];
    __shared__ InitialOrder order[JOIN_WARP_PER_BLOCK];
    __shared__ query_mask_t mapped_vs[JOIN_WARP_PER_BLOCK];
    __shared__ uint8_t min_offs[JOIN_WARP_PER_BLOCK][MAX_VCOUNT];
    __shared__ GraphUtils s_utils;
    __shared__ uint32_t tries_vsizes[MAX_ECOUNT * 2];

    copyUtilsConstantToShared(s_utils);
    for (uint32_t i = threadIdx.x; i < C_NUM_EQ * 2; i += blockDim.x) {
        tries_vsizes[i] = tries.compacted_vs_sizes_[i];
    }
    __syncthreads();

    const uint32_t warp_id = threadIdx.x / WARP_SIZE;
    const uint32_t lane_id = threadIdx.x % WARP_SIZE;
    const unsigned long long int global_warp_id = blockIdx.x * JOIN_WARP_PER_BLOCK + warp_id;
    if (global_warp_id >= res_size) return;

    for (uint32_t i = lane_id; i < MAX_ECOUNT * 2; i += WARP_SIZE) {
        intersection_input[warp_id][i] = NULL;
        intersection_input_sizes[warp_id][i] = UINT32_MAX;
    }
    if (lane_id < MAX_VCOUNT) {
        order[warp_id].u[lane_id] = initial_order.u[lane_id];
    }
    __syncwarp();

    query_mask_t bitmap = 0u;
    if (lane_id < C_NUM_VQ && order[warp_id].u[lane_id] != UINT8_MAX) {
        bitmap = QUERY_MASK_BIT(order[warp_id].u[lane_id]);
    }
    __syncwarp();
    for (uint32_t i = 1; i < WARP_SIZE; i *= 2) {
        bitmap += __shfl_down_sync(0xffffffff, bitmap, i);
    }
    __syncwarp();
    if (lane_id == 0) {
        mapped_vs[warp_id] = bitmap;
        depth[warp_id] = __popc(mapped_vs[warp_id]);
        mask_index[warp_id] = 0;
    }
    __syncwarp();

    if (lane_id < depth[warp_id]) {
        result_queue[warp_id][order[warp_id].u[lane_id]][order[warp_id].u[lane_id]] =
            C_MEMPOOL.array_[(res + global_warp_id * depth[warp_id] + lane_id) % C_MEMPOOL.capability_];
    }
    if (lane_id < C_NUM_VQ) {
        queue_pos[warp_id][lane_id] = ((QUERY_MASK_BIT(lane_id)) & mapped_vs[warp_id]) ? lane_id : 0u;
        min_offs[warp_id][lane_id] = UINT8_MAX;
        start[warp_id][lane_id] = 0u;
    }
    __syncwarp();

    for (uint8_t i = 0u; i < depth[warp_id]; ++i) {
        map_new_v(
            order[warp_id].u[i],
            result_queue[warp_id][order[warp_id].u[i]][queue_pos[warp_id][order[warp_id].u[i]]],
            mapped_vs[warp_id],
            intersection_input[warp_id],
            intersection_input_sizes[warp_id],
            s_utils,
            warp_id,
            lane_id);
    }
    __syncwarp();

    uint8_t current_u = UINT8_MAX;
    uint8_t current_min_off = UINT8_MAX;
    if (next_u != UINT8_MAX) {
        if (lane_id == 0) {
            current_u = next_u;
            current_min_off = next_u_min_off;
            order[warp_id].u[depth[warp_id]] = current_u;
            min_offs[warp_id][current_u] = current_min_off;
            mapped_vs[warp_id] |= QUERY_MASK_BIT(current_u);
            start[warp_id][current_u] = partition_next_u ? global_warp_id * WARP_SIZE : 0u;
            if (intersection_input_sizes[warp_id][current_min_off] == UINT32_MAX) {
                intersection_input_sizes[warp_id][current_min_off] = partition_next_u ?
                    min(tries_vsizes[current_min_off], start[warp_id][current_u] + WARP_SIZE) :
                    tries_vsizes[current_min_off];
            } else if (partition_next_u) {
                intersection_input_sizes[warp_id][current_min_off] = min(
                    intersection_input_sizes[warp_id][current_min_off],
                    start[warp_id][current_u] + WARP_SIZE);
            }
        }
        __syncwarp();
        current_u = order[warp_id].u[depth[warp_id]];
        current_min_off = min_offs[warp_id][current_u];
    } else {
        set_next_u(
            mapped_vs[warp_id], start[warp_id], intersection_input_sizes[warp_id], tries_vsizes,
            order[warp_id].u[depth[warp_id]], min_offs[warp_id], mask_index[warp_id],
            s_utils, warp_id, lane_id);
        __syncwarp();
        current_u = order[warp_id].u[depth[warp_id]];
        current_min_off = min_offs[warp_id][current_u];
    }
    __syncwarp();

    if (lane_id == 0) {
        candidate_query_u[global_warp_id] = current_u;
        candidate_min_off[global_warp_id] = current_min_off;
        if (!FillCandidates) candidate_counts[global_warp_id] = 0u;
    }
    __syncwarp();

    if (current_u == UINT8_MAX || current_min_off == UINT8_MAX) return;
    const uint32_t input_size = intersection_input_sizes[warp_id][current_min_off];
    if (input_size == UINT32_MAX || input_size == 0u) return;
    const uint32_t *min_array = intersection_input[warp_id][current_min_off] == NULL ?
        tries.compacted_vs_ + current_min_off * C_MAX_L_FREQ :
        intersection_input[warp_id][current_min_off];

    uint32_t local_count = 0u;
    for (uint32_t idx = lane_id; idx < input_size; idx += WARP_SIZE) {
        const uint32_t candidate = min_array[idx];
        bool found = gpuCheckSingleCandidate(
            intersection_input[warp_id],
            intersection_input_sizes[warp_id],
            candidate,
            current_min_off,
            C_ORDER_OFFS[current_u],
            C_ORDER_OFFS[current_u + 1]);
        if (found) {
            for (uint8_t i = 0u; i < depth[warp_id]; ++i) {
                if (result_queue[warp_id][order[warp_id].u[i]][queue_pos[warp_id][order[warp_id].u[i]]] == candidate) {
                    found = false;
                    break;
                }
            }
        }
        if (found) {
            if (FillCandidates) {
                const uint32_t pos_in_row = atomicAdd(candidate_write_counts + global_warp_id, 1u);
                candidate_ids[candidate_offsets[global_warp_id] + pos_in_row] = candidate;
            } else {
                ++local_count;
            }
        }
    }

    if (!FillCandidates) {
        for (uint32_t offset = 16; offset > 0; offset >>= 1) {
            local_count += __shfl_down_sync(0xffffffff, local_count, offset);
        }
        if (lane_id == 0) {
            candidate_counts[global_warp_id] = local_count;
        }
    }
}

__global__ void gatherNeuGNCompactCandidateScoresKernel(
    const float *chunk_logits,
    unsigned long long int row_offset,
    unsigned long long int rows,
    int vocab,
    const unsigned long long int *candidate_offsets,
    const uint32_t *candidate_ids,
    float *candidate_scores
) {
    const unsigned long long int local_row = blockIdx.x;
    if (local_row >= rows) return;
    const unsigned long long int global_row = row_offset + local_row;
    const unsigned long long int begin = candidate_offsets[global_row];
    const unsigned long long int end = candidate_offsets[global_row + 1ull];
    const float *row_logits = chunk_logits + local_row * static_cast<unsigned long long int>(vocab);
    for (unsigned long long int i = begin + threadIdx.x; i < end; i += blockDim.x) {
        const uint32_t candidate = candidate_ids[i];
        candidate_scores[i] = candidate < static_cast<uint32_t>(vocab) ? row_logits[candidate] : -FLT_MAX;
    }
}


__global__ void joinDFSGroupKernelNeuGN(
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
    unsigned long long int row_offset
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
    unsigned long long int local_warp_id = blockIdx.x * JOIN_WARP_PER_BLOCK + warp_id;
    unsigned long long int global_warp_id = row_offset + local_warp_id;
    uint32_t lane_id = threadIdx.x % WARP_SIZE;
    uint32_t cur_v;

    if (local_warp_id >= res_size)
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

                            joinDFSGroupKernelKernelNeuGN<<<DIV_CEIL(num_warp, JOIN_WARP_PER_BLOCK), JOIN_BLOCK_DIM, 0, s>>>(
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
                                    tries.compacted_vs_ + min_offs[warp_id][order[warp_id].u[depth[warp_id]]] * C_MAX_L_FREQ :
                                    intersection_input[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]];

                                const uint32_t& elem_index = start[warp_id][order[warp_id].u[depth[warp_id]]] + lane_id;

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

                                joinDFSGroupKernelKernelNeuGN<<<DIV_CEIL(next_partial_result_progress[warp_id], JOIN_WARP_PER_BLOCK), JOIN_BLOCK_DIM, 0, s>>>(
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
                                    for (uint32_t j = 0; j < max_depth; j++)
                                    {
                                        if (j != depth[warp_id])
                                            C_MEMPOOL.array_[(new_res + write_pos * max_depth + c_plan.res_pos[order[warp_id].u[j]]) % C_MEMPOOL.capability_] = result_queue[warp_id][order[warp_id].u[j]][queue_pos[warp_id][order[warp_id].u[j]]];
                                        else
                                            C_MEMPOOL.array_[(new_res + write_pos * max_depth + c_plan.res_pos[order[warp_id].u[j]]) % C_MEMPOOL.capability_] = selected_candidate;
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

__global__ void joinDFSGroupKernelNeuGNCompact(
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
    bool partition_next_u
) {
    if (findFirstAlreadySet(stop_on_first, find_first_flag) || (only_one_group && *new_res_size >= max_new_res_size)) return;

    __shared__ uint32_t result_queue[JOIN_WARP_PER_BLOCK][MAX_VCOUNT][WARP_SIZE];
    __shared__ float compact_score_queue[JOIN_WARP_PER_BLOCK][MAX_VCOUNT][WARP_SIZE];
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

    const bool use_compact_neug = use_neug &&
        neug_candidate_offsets != nullptr &&
        neug_candidate_ids != nullptr &&
        neug_candidate_scores != nullptr &&
        neug_candidate_query_u != nullptr &&
        neug_candidate_min_off != nullptr;
    const unsigned long long int compact_begin = use_compact_neug ? neug_candidate_offsets[global_warp_id] : 0ull;
    const unsigned long long int compact_end = use_compact_neug ? neug_candidate_offsets[global_warp_id + 1ull] : 0ull;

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
                if (use_compact_neug)
                {
                    if (lane_id == 0)
                    {
                        const uint8_t compact_u = neug_candidate_query_u[global_warp_id];
                        const uint8_t compact_min_off = neug_candidate_min_off[global_warp_id];
                        order[warp_id].u[depth[warp_id]] = compact_u;
                        min_offs[warp_id][compact_u] = compact_min_off;
                        mapped_vs[warp_id] |= QUERY_MASK_BIT(compact_u);
                        start[warp_id][compact_u] = 0u;
                        intersection_input_sizes[warp_id][compact_min_off] = static_cast<uint32_t>(compact_end - compact_begin);
                    }
                    __syncwarp();
                    if (compact_begin >= compact_end)
                    {
                        break;
                    }
                }
                else if (next_u != UINT8_MAX)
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

                            joinDFSGroupKernelKernelNeuGN<<<DIV_CEIL(num_warp, JOIN_WARP_PER_BLOCK), JOIN_BLOCK_DIM, 0, s>>>(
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
                                    tries.compacted_vs_ + min_offs[warp_id][order[warp_id].u[depth[warp_id]]] * C_MAX_L_FREQ :
                                    intersection_input[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]];

                                const uint32_t& elem_index = start[warp_id][order[warp_id].u[depth[warp_id]]] + lane_id;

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

                                joinDFSGroupKernelKernelNeuGN<<<DIV_CEIL(next_partial_result_progress[warp_id], JOIN_WARP_PER_BLOCK), JOIN_BLOCK_DIM, 0, s>>>(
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

                const bool use_compact_for_current_depth =
                    use_compact_neug && (depth[warp_id] == initial_depth[warp_id]);
                if (use_compact_for_current_depth)
                {
                    const uint8_t current_u = order[warp_id].u[depth[warp_id]];
                    const uint32_t local_index = start[warp_id][current_u] + lane_id;
                    const uint32_t compact_count = intersection_input_sizes[warp_id][min_offs[warp_id][current_u]];
                    const bool valid = local_index < compact_count;
                    countEnumerationStep(count_fms, find_first_flag, fms_counter, valid);

                    if (valid)
                    {
                        const unsigned long long int compact_index = compact_begin + static_cast<unsigned long long int>(local_index);
                        const uint32_t compact_candidate = neug_candidate_ids[compact_index];
                        const float compact_score = neug_candidate_scores[compact_index];
                        auto group = cooperative_groups::coalesced_threads();
                        auto rank = group.thread_rank();

                        if (depth[warp_id] == max_depth - 1)
                        {
                            const uint8_t final_count = static_cast<uint8_t>(group.size());
                            result_queue[warp_id][current_u][rank] = compact_candidate;
                            compact_score_queue[warp_id][current_u][rank] = compact_score;
                            group.sync();

                            if (rank == 0)
                            {
                                sort_candidates_by_compact_score_single_thread(
                                    result_queue[warp_id][current_u],
                                    compact_score_queue[warp_id][current_u],
                                    final_count,
                                    true);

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
                                        for (uint32_t j = 0; j < max_depth; j++)
                                        {
                                            if (j != depth[warp_id])
                                                C_MEMPOOL.array_[(new_res + write_pos * max_depth + c_plan.res_pos[order[warp_id].u[j]]) % C_MEMPOOL.capability_] = result_queue[warp_id][order[warp_id].u[j]][queue_pos[warp_id][order[warp_id].u[j]]];
                                            else
                                                C_MEMPOOL.array_[(new_res + write_pos * max_depth + c_plan.res_pos[order[warp_id].u[j]]) % C_MEMPOOL.capability_] = selected_candidate;
                                        }
                                    }
                                }
                            }
                        }
                        else
                        {
                            result_queue[warp_id][current_u][rank] = compact_candidate;
                            compact_score_queue[warp_id][current_u][rank] = compact_score;
                            if (rank == 0) {
                                queue_pos[warp_id][current_u] = 0u;
                                queue_size[warp_id][current_u] = group.size();
                            }
                        }
                    }
                    __syncwarp();
                    if (findFirstAlreadySet(stop_on_first, find_first_flag) ||
                        (only_one_group && *new_res_size >= max_new_res_size)) return;

                    if (lane_id == 0)
                    {
                        num_partial_results[warp_id][depth[warp_id]] += 1;
                        start[warp_id][current_u] = min(
                            start[warp_id][current_u] + WARP_SIZE,
                            intersection_input_sizes[warp_id][min_offs[warp_id][current_u]]);
                    }
                    __syncwarp();

                    if (depth[warp_id] < max_depth - 1 && queue_size[warp_id][current_u] > 0)
                    {
                        sort_candidates_by_compact_score(
                            result_queue[warp_id][current_u],
                            compact_score_queue[warp_id][current_u],
                            queue_size[warp_id][current_u],
                            true,
                            lane_id);
                        uint32_t selected_v = result_queue[warp_id][current_u][0];
                        map_new_v(
                            current_u,
                            selected_v,
                            mapped_vs[warp_id],
                            intersection_input[warp_id],
                            intersection_input_sizes[warp_id],
                            s_utils,
                            warp_id,
                            lane_id);
                        if (lane_id == 0)
                        {
                            depth[warp_id]++;
                        }
                    }
                    __syncwarp();
                    continue;
                }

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
                                nullptr,
                                0,
                                false);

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
                                    for (uint32_t j = 0; j < max_depth; j++)
                                    {
                                        if (j != depth[warp_id])
                                            C_MEMPOOL.array_[(new_res + write_pos * max_depth + c_plan.res_pos[order[warp_id].u[j]]) % C_MEMPOOL.capability_] = result_queue[warp_id][order[warp_id].u[j]][queue_pos[warp_id][order[warp_id].u[j]]];
                                        else
                                            C_MEMPOOL.array_[(new_res + write_pos * max_depth + c_plan.res_pos[order[warp_id].u[j]]) % C_MEMPOOL.capability_] = selected_candidate;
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
                        nullptr,
                        0,
                        false,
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



extern "C" void launchJoinDFSGroupKernelNeuGNCompact(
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
    cudaStream_t stream
) {
    joinDFSGroupKernelNeuGNCompact<<<DIV_CEIL(res_size, JOIN_WARP_PER_BLOCK), JOIN_BLOCK_DIM, 0, stream>>>(
        res, res_size,
        new_res, max_new_res_size, new_res_size,
        initial_order, next_u, next_u_min_off,
        max_depth, only_one_group, pending_count, lb_triggered,
        stop_on_first, count_fms, find_first_flag, fms_counter,
        neug_candidate_offsets, neug_candidate_ids, neug_candidate_scores,
        neug_candidate_query_u, neug_candidate_min_off, use_neug, partition_next_u
    );
    cudaErrorCheck(cudaGetLastError());
}

extern "C" void launchCollectNeuGNCompactCandidateCounts(
    PoolElem res,
    unsigned long long int res_size,
    InitialOrder initial_order,
    uint8_t next_u,
    uint8_t next_u_min_off,
    bool partition_next_u,
    uint32_t *candidate_counts,
    uint8_t *candidate_query_u,
    uint8_t *candidate_min_off,
    cudaStream_t stream
) {
    collectNeuGNCompactCandidatesKernel<false><<<DIV_CEIL(res_size, JOIN_WARP_PER_BLOCK), JOIN_BLOCK_DIM, 0, stream>>>(
        res, res_size, initial_order, next_u, next_u_min_off, partition_next_u,
        candidate_counts, nullptr, nullptr, nullptr, candidate_query_u, candidate_min_off);
    cudaErrorCheck(cudaGetLastError());
}

extern "C" void launchFillNeuGNCompactCandidates(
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
    cudaStream_t stream
) {
    collectNeuGNCompactCandidatesKernel<true><<<DIV_CEIL(res_size, JOIN_WARP_PER_BLOCK), JOIN_BLOCK_DIM, 0, stream>>>(
        res, res_size, initial_order, next_u, next_u_min_off, partition_next_u,
        nullptr, candidate_offsets, candidate_write_counts, candidate_ids, candidate_query_u, candidate_min_off);
    cudaErrorCheck(cudaGetLastError());
}

extern "C" void launchGatherNeuGNCompactCandidateScores(
    const float *chunk_logits,
    unsigned long long int row_offset,
    unsigned long long int rows,
    int vocab,
    const unsigned long long int *candidate_offsets,
    const uint32_t *candidate_ids,
    float *candidate_scores,
    cudaStream_t stream
) {
    const dim3 grid(static_cast<unsigned int>(rows));
    gatherNeuGNCompactCandidateScoresKernel<<<grid, 256, 0, stream>>>(
        chunk_logits, row_offset, rows, vocab, candidate_offsets, candidate_ids, candidate_scores);
    cudaErrorCheck(cudaGetLastError());
}

extern "C" void launchJoinDFSGroupKernelNeuGN(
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
    cudaStream_t stream
) {
    joinDFSGroupKernelNeuGN<<<DIV_CEIL(res_size, JOIN_WARP_PER_BLOCK), JOIN_BLOCK_DIM, 0, stream>>>(
        res, res_size,
        new_res, max_new_res_size, new_res_size,
        initial_order, next_u, next_u_min_off,
        max_depth, only_one_group, pending_count, lb_triggered,
        stop_on_first, count_fms, find_first_flag, fms_counter,
        neug_logits, neug_vocab, use_neug, partition_next_u, 0ull
    );
    cudaErrorCheck(cudaGetLastError());
}

extern "C" void launchJoinDFSGroupKernelNeuGNRange(
    PoolElem res,
    unsigned long long int row_offset,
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
    cudaStream_t stream
) {
    if (row_count == 0ull) return;
    joinDFSGroupKernelNeuGN<<<DIV_CEIL(row_count, JOIN_WARP_PER_BLOCK), JOIN_BLOCK_DIM, 0, stream>>>(
        res, row_count,
        new_res, max_new_res_size, new_res_size,
        initial_order, next_u, next_u_min_off,
        max_depth, only_one_group, pending_count, lb_triggered,
        stop_on_first, count_fms, find_first_flag, fms_counter,
        neug_logits, neug_vocab, use_neug, partition_next_u, row_offset
    );
    cudaErrorCheck(cudaGetLastError());
}
