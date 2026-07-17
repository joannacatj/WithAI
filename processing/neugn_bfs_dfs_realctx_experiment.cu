
#include <cooperative_groups.h>
#include <cfloat>
#include <cuda_bf16.h>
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
#include "processing/neugn_bfs_dfs_realctx.h"
#include "neugn/device_callable.cuh"
#include "fusion/fused_postjoin_linear_lowp.h"
#include "fusion/fusion_experiment_kernels.h"



__forceinline__ __device__ const Plan& mq_plan_ctx(const MQDeviceQueryContext *qctx) {
    return qctx != nullptr ? qctx->plan : c_plan;
}
__forceinline__ __device__ const HashedTries& mq_tries_ctx(const MQDeviceQueryContext *qctx) {
    return qctx != nullptr ? qctx->tries : tries;
}
__forceinline__ __device__ uint32_t mq_num_vq_ctx(const MQDeviceQueryContext *qctx) {
    return qctx != nullptr ? qctx->num_vq : C_NUM_VQ;
}
__forceinline__ __device__ uint32_t mq_num_eq_ctx(const MQDeviceQueryContext *qctx) {
    return qctx != nullptr ? qctx->num_eq : C_NUM_EQ;
}
__forceinline__ __device__ uint32_t mq_max_l_freq_ctx(const MQDeviceQueryContext *qctx) {
    return qctx != nullptr ? qctx->max_l_freq : C_MAX_L_FREQ;
}
__forceinline__ __device__ const uint32_t* mq_order_offs_ctx(const MQDeviceQueryContext *qctx) {
    return qctx != nullptr ? qctx->order_offs : C_ORDER_OFFS;
}
__forceinline__ __device__ void copyUtilsContextToShared(const MQDeviceQueryContext *qctx, GraphUtils &s_utils) {
    if (qctx == nullptr) {
        copyUtilsConstantToShared(s_utils);
        return;
    }
    for (uint32_t i = threadIdx.x; i < MAX_VCOUNT * MAX_VCOUNT; i += blockDim.x) {
        s_utils.eidx_[i] = qctx->utils.eidx_[i];
    }
    for (uint32_t i = threadIdx.x; i < MAX_VCOUNT; i += blockDim.x) {
        s_utils.nbrbits_[i] = qctx->utils.nbrbits_[i];
    }
    __syncthreads();
}

__forceinline__ __device__ bool gpuIntersection_ctx(
    const MQDeviceQueryContext *qctx,
    uint32_t **arrays,
    uint32_t *sizes,
    const uint32_t *min_array,
    uint32_t min_off,
    uint32_t start,
    uint32_t offset1,
    uint32_t offset2,
    uint32_t lane_id
) {
    if (start + lane_id >= sizes[min_off]) return false;

    const uint32_t element_of_lane = min_array[start + lane_id];
    const HashedTries& local_tries = mq_tries_ctx(qctx);

    for (uint32_t i = offset1; i < offset2; i++) {
        if (i == min_off) continue;
        if (sizes[i] == UINT32_MAX) {
            const uint2 res = local_tries.HashSearch(i, element_of_lane);
            if (res.x == UINT32_MAX) return false;
        } else {
            const uint32_t pos = lower_bound(arrays[i], sizes[i], element_of_lane);
            if (pos == UINT32_MAX || arrays[i][pos] != element_of_lane) return false;
        }
    }
    return true;
}


// Context-aware DFS helpers used only by the realctx multi-query kernels.
// They intentionally do not touch the legacy single-query helpers in
// join_bfs_dfs.h.  When qctx is non-null, all plan/trie/query-size reads come
// from the per-query context, so q0/q1/q2 can run concurrently without racing on
// c_plan/tries/C_NUM_VQ.
__forceinline__ __device__ void set_next_u_ctx(
    const MQDeviceQueryContext *qctx,
    query_mask_t& mapped_vs,
    uint32_t start[MAX_VCOUNT],
    uint32_t intersection_input_sizes[MAX_ECOUNT * 2],
    const uint32_t tries_vsizes[MAX_ECOUNT * 2],
    uint8_t& next_order,
    uint8_t min_offs[MAX_VCOUNT],
    int8_t& mask_index,
    const GraphUtils& s_utils,
    uint32_t warp_id,
    uint32_t lane_id
) {
    const Plan& plan = mq_plan_ctx(qctx);
    const uint32_t num_vq = mq_num_vq_ctx(qctx);
    const query_mask_t valid_vs = QUERY_MASK_ALL(num_vq);

    if (lane_id == 0)
    {
        if (mask_index < 0) mask_index = 0;
        while (
            static_cast<uint8_t>(mask_index) < plan.mask_size_ &&
            (((~mapped_vs) & valid_vs & plan.masks_[static_cast<uint8_t>(mask_index)]) == 0)
        ) {
            mask_index ++;
        }
        if (static_cast<uint8_t>(mask_index) >= plan.mask_size_) {
            next_order = UINT8_MAX;
        }
    }
    __syncwarp();
    if (static_cast<uint8_t>(mask_index) >= plan.mask_size_) return;

    bool extendable = false, other_extendable;
    uint32_t can_size = UINT32_MAX, other_can_size;
    uint8_t local_min_offs = UINT8_MAX, other_local_min_offs;
    uint8_t select_v = static_cast<uint8_t>(lane_id), other_select;

    query_mask_t nbr_bits;
    uint8_t local_nbr, local_offs;
    if (lane_id < num_vq)
    {
        extendable = (
            (s_utils.nbrbits_[lane_id] & mapped_vs) &&
            ((~mapped_vs & valid_vs) & (QUERY_MASK_BIT(lane_id))) &&
            (plan.masks_[static_cast<uint8_t>(mask_index)] & (QUERY_MASK_BIT(lane_id)))
        );
    }
    __syncwarp();

    if (extendable)
    {
        nbr_bits = s_utils.nbrbits_[lane_id] & mapped_vs;
        while (nbr_bits)
        {
            local_nbr = __ffs(nbr_bits) - 1;
            nbr_bits &= (~(QUERY_MASK_BIT(local_nbr)));
            local_offs = s_utils.eidx_[lane_id * num_vq + local_nbr];
            if (local_offs != UINT8_MAX && intersection_input_sizes[local_offs] < can_size)
            {
                can_size = intersection_input_sizes[local_offs];
                local_min_offs = local_offs;
            }
        }
        nbr_bits = s_utils.nbrbits_[lane_id] & (~mapped_vs & valid_vs);
        while (nbr_bits)
        {
            local_nbr = __ffs(nbr_bits) - 1;
            nbr_bits &= (~(QUERY_MASK_BIT(local_nbr)));
            local_offs = s_utils.eidx_[lane_id * num_vq + local_nbr];
            if (local_offs != UINT8_MAX && tries_vsizes[local_offs] < can_size)
            {
                can_size = tries_vsizes[local_offs];
                local_min_offs = local_offs;
            }
        }
    }
    __syncwarp();

    if (!C_ADAPTIVE_ORDERING && lane_id < num_vq)
    {
        can_size = __popc(s_utils.nbrbits_[lane_id] & mapped_vs);
    }

    for (uint32_t i = 1; i < WARP_SIZE; i *= 2)
    {
        other_extendable = __shfl_down_sync(0xffffffff, extendable, i);
        other_can_size = __shfl_down_sync(0xffffffff, can_size, i);
        other_local_min_offs = __shfl_down_sync(0xffffffff, local_min_offs, i);
        other_select = __shfl_down_sync(0xffffffff, select_v, i);
        if (lane_id % (2 * i) == 0)
        {
            if (!other_extendable) continue;
            else if (C_ADAPTIVE_ORDERING)
            {
                if ((!extendable) || (can_size > other_can_size))
                {
                    extendable = other_extendable;
                    select_v = other_select;
                    can_size = other_can_size;
                    local_min_offs = other_local_min_offs;
                }
            }
            else
            {
                if ((!extendable) || (can_size < other_can_size))
                {
                    extendable = other_extendable;
                    select_v = other_select;
                    can_size = other_can_size;
                    local_min_offs = other_local_min_offs;
                }
            }
        }
    }
    __syncwarp();

    const bool any_extendable = __shfl_sync(0xffffffff, extendable, 0);
    if (!any_extendable) {
        if (lane_id == 0) next_order = UINT8_MAX;
        __syncwarp();
        return;
    }

    if (lane_id == 0)
    {
        next_order = select_v;
        mapped_vs |= (QUERY_MASK_BIT(select_v));
        min_offs[select_v] = local_min_offs;
        if (local_min_offs != UINT8_MAX && intersection_input_sizes[min_offs[select_v]] == UINT32_MAX)
        {
            intersection_input_sizes[min_offs[select_v]] = tries_vsizes[min_offs[select_v]];
            start[select_v] = 0u;
        }
    }
    __syncwarp();
}

__forceinline__ __device__ void map_new_v_ctx(
    const MQDeviceQueryContext *qctx,
    uint32_t u,
    uint32_t v,
    query_mask_t mapped_vs,
    uint32_t *intersection_input[MAX_ECOUNT * 2],
    uint32_t intersection_input_sizes[MAX_ECOUNT * 2],
    const GraphUtils& s_utils,
    uint32_t warp_id,
    uint32_t lane_id
) {
    const uint32_t num_vq = mq_num_vq_ctx(qctx);
    const HashedTries& local_tries = mq_tries_ctx(qctx);
    const query_mask_t valid_vs = QUERY_MASK_ALL(num_vq);
    if (
        (u < num_vq) &&
        (lane_id < num_vq) &&
        ((QUERY_MASK_BIT(lane_id)) & (~mapped_vs & valid_vs) & s_utils.nbrbits_[u])
    ) {
        const uint32_t local_off = s_utils.eidx_[u * num_vq + lane_id];
        const uint32_t reversed_local_off = s_utils.eidx_[lane_id * num_vq + u];
        if (local_off != UINT8_MAX && reversed_local_off != UINT8_MAX) {
            const uint2 res = local_tries.HashSearch(local_off, v);
            intersection_input_sizes[reversed_local_off] =
                res.x == UINT32_MAX ?
                0u : local_tries.values_[res.y][
                    (local_tries.hash_table_offs_[local_off] + res.x) * 2 + 1
                ];
            intersection_input[reversed_local_off] =
                res.x == UINT32_MAX ?
                NULL : local_tries.neighbors_[res.y] + local_tries.values_[res.y][
                    (local_tries.hash_table_offs_[local_off] + res.x) * 2
                ];
        }
    }
    __syncwarp();
}

__forceinline__ __device__ void unmap_u_ctx(
    const MQDeviceQueryContext *qctx,
    uint32_t u,
    query_mask_t mapped_vs,
    uint32_t *intersection_input[MAX_ECOUNT * 2],
    uint32_t intersection_input_sizes[MAX_ECOUNT * 2],
    const GraphUtils& s_utils,
    uint32_t warp_id,
    uint32_t lane_id,
    const HashedTries& /*unused_legacy_compat*/
) {
    const uint32_t num_vq = mq_num_vq_ctx(qctx);
    const query_mask_t valid_vs = QUERY_MASK_ALL(num_vq);
    if (
        (u < num_vq) &&
        (lane_id < num_vq) &&
        ((QUERY_MASK_BIT(lane_id)) & (~mapped_vs & valid_vs) & s_utils.nbrbits_[u])
    ) {
        const uint32_t reversed_local_off = s_utils.eidx_[lane_id * num_vq + u];
        if (reversed_local_off != UINT8_MAX) {
            intersection_input_sizes[reversed_local_off] = UINT32_MAX;
            intersection_input[reversed_local_off] = NULL;
        }
    }
    __syncwarp();
}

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
    const MQDeviceQueryContext *qctx,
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

    copyUtilsContextToShared(qctx, s_utils);
    // move data to shared memory
    for (uint32_t i = threadIdx.x; i < mq_num_eq_ctx(qctx) * 2; i += blockDim.x)
    {
        tries_vsizes[i] = mq_tries_ctx(qctx).compacted_vs_sizes_[i];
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
    __syncwarp();

    if (findFirstAlreadySet(stop_on_first, find_first_flag) || (only_one_group && *new_res_size >= max_new_res_size)) return;

    // fill in the initial partial result
    if (lane_id < depth[warp_id])
    {
        result_queue[warp_id][order[warp_id].u[lane_id]][order[warp_id].u[lane_id]] =
            res[global_warp_id * depth[warp_id] + lane_id];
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
                    //if (depth[warp_id] - initial_depth[warp_id] <= 1 || num_partial_results[warp_id][depth[warp_id]] < 100000)
                    {
                        map_new_v_ctx(qctx,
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
                    mq_tries_ctx(qctx).compacted_vs_ + min_offs[warp_id][order[warp_id].u[depth[warp_id]]] * mq_max_l_freq_ctx(qctx) :
                    intersection_input[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]];

                const uint32_t& elem_index = start[warp_id][order[warp_id].u[depth[warp_id]]] + lane_id;

                if (findFirstAlreadySet(stop_on_first, find_first_flag) || (only_one_group && *new_res_size >= max_new_res_size)) return;

                const bool fms_valid_step = elem_index < intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]];
                countEnumerationStep(count_fms, find_first_flag, fms_counter, fms_valid_step);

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
    const MQDeviceQueryContext *qctx,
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
            uint2 res = mq_tries_ctx(qctx).HashSearch(i, candidate);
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
    const MQDeviceQueryContext *qctx,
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

    copyUtilsContextToShared(qctx, s_utils);
    for (uint32_t i = threadIdx.x; i < mq_num_eq_ctx(qctx) * 2; i += blockDim.x) {
        tries_vsizes[i] = mq_tries_ctx(qctx).compacted_vs_sizes_[i];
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
    if (lane_id < mq_num_vq_ctx(qctx) && order[warp_id].u[lane_id] != UINT8_MAX) {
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
    if (lane_id < mq_num_vq_ctx(qctx)) {
        queue_pos[warp_id][lane_id] = ((QUERY_MASK_BIT(lane_id)) & mapped_vs[warp_id]) ? lane_id : 0u;
        min_offs[warp_id][lane_id] = UINT8_MAX;
        start[warp_id][lane_id] = 0u;
    }
    __syncwarp();

    for (uint8_t i = 0u; i < depth[warp_id]; ++i) {
        map_new_v_ctx(qctx,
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
        set_next_u_ctx(qctx,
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
        mq_tries_ctx(qctx).compacted_vs_ + current_min_off * mq_max_l_freq_ctx(qctx) :
        intersection_input[warp_id][current_min_off];

    uint32_t local_count = 0u;
    for (uint32_t idx = lane_id; idx < input_size; idx += WARP_SIZE) {
        const uint32_t candidate = min_array[idx];
        bool found = gpuCheckSingleCandidate(
            qctx,
            intersection_input[warp_id],
            intersection_input_sizes[warp_id],
            candidate,
            current_min_off,
            mq_order_offs_ctx(qctx)[current_u],
            mq_order_offs_ctx(qctx)[current_u + 1]);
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



#ifndef EGSM_MQ_POST_JOIN_OVERLAP_MIN_BLOCKS
#define EGSM_MQ_POST_JOIN_OVERLAP_MIN_BLOCKS 8
#endif

// Warp-level intra-block fusion is used only as a light fill-gap path.
// Important: this fused kernel calls the 64x128 warpgroup Tensor Core Linear
// tile from device_callable.cu.  That callee currently needs ~252 registers.
// With __launch_bounds__(256, 2), nvlink imposes a 128-register entry limit
// and fails with:
//   entry function ... with max regcount of 128 calls function ... with regcount of 252
// Therefore the fused kernel itself defaults to one resident CTA per SM.
// The join-side fill-gap behavior is achieved by the lightweight DFS worker
// and large-shape fallback, not by forcing the whole fused kernel below 128 regs.
// If a future 64x128 warpgroup Linear tile is rewritten below 128 regs, this
// macro can safely be raised to 2.
#ifndef EGSM_FUSION_WARP_LEVEL_MIN_BLOCKS
#define EGSM_FUSION_WARP_LEVEL_MIN_BLOCKS 1
#endif

// Large Linear shapes are better handled by the block-level fused kernel.
// This threshold is evaluated on 64x128 warpgroup tiles to avoid the 64x64
// grid blow-up observed in NCU.  Returning false from the warp launcher lets
// the existing host path fall back to block-level fusion.
#ifndef EGSM_FUSION_WARP_LEVEL_MAX_LINEAR_BLOCKS_64X128
#define EGSM_FUSION_WARP_LEVEL_MAX_LINEAR_BLOCKS_64X128 4096u
#endif

#ifndef EGSM_FUSION_WARP_LEVEL_MAX_M
#define EGSM_FUSION_WARP_LEVEL_MAX_M 16384
#endif


// Panelized 3:1 warp-level fusion path.  This path is intentionally separate
// from the existing warp-level kernels so the old implementation remains
// available for A/B tests.  The CTA shape is 256 threads:
//   warps 0..5 : panelized Tensor Core Linear, logical tile 96x128
//   warps 6..7 : single-warp DFS fill-gap tasks
#ifndef EGSM_FUSION_WARP_PANEL_MIN_BLOCKS
#define EGSM_FUSION_WARP_PANEL_MIN_BLOCKS 1
#endif

#ifndef EGSM_FUSION_WARP_PANEL_MAX_LINEAR_BLOCKS_64X128
#define EGSM_FUSION_WARP_PANEL_MAX_LINEAR_BLOCKS_64X128 EGSM_FUSION_WARP_LEVEL_MAX_LINEAR_BLOCKS_64X128
#endif

#ifndef EGSM_FUSION_WARP_PANEL_MAX_M
#define EGSM_FUSION_WARP_PANEL_MAX_M 8192
#endif

#ifndef EGSM_FUSION_WARP_PANEL_MIN_M
#define EGSM_FUSION_WARP_PANEL_MIN_M 1024
#endif

__global__ void joinDFSGroupKernelNeuGN(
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
    __shared__ unsigned long long int next_partial_result_progress[JOIN_WARP_PER_BLOCK];
    __shared__ uint32_t *next_ptr[JOIN_WARP_PER_BLOCK];

    // dynamic ordering
    __shared__ InitialOrder order[JOIN_WARP_PER_BLOCK];
    __shared__ query_mask_t mapped_vs[JOIN_WARP_PER_BLOCK];
    __shared__ uint8_t min_offs[JOIN_WARP_PER_BLOCK][MAX_VCOUNT];

    __shared__ GraphUtils s_utils;
    __shared__ uint32_t tries_vsizes[MAX_ECOUNT * 2];

    uint32_t warp_id = threadIdx.x / WARP_SIZE;
    unsigned long long int local_warp_id = blockIdx.x * JOIN_WARP_PER_BLOCK + warp_id;
    uint32_t lane_id = threadIdx.x % WARP_SIZE;
    uint32_t cur_v;

    copyUtilsContextToShared(qctx, s_utils);
    // move data to shared memory
    for (uint32_t i = threadIdx.x; i < mq_num_eq_ctx(qctx) * 2; i += blockDim.x)
    {
        tries_vsizes[i] = mq_tries_ctx(qctx).compacted_vs_sizes_[i];
    }
    __syncthreads();

    if (local_warp_id >= res_size)
    {
        return;
    }

    const unsigned long long int global_warp_id = local_warp_id;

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

                            joinDFSGroupKernelKernelNeuGN<<<DIV_CEIL(num_warp, JOIN_WARP_PER_BLOCK), JOIN_BLOCK_DIM, 0, s>>>(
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
                                countEnumerationStep(count_fms, find_first_flag, fms_counter, fms_valid_step);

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

                                joinDFSGroupKernelKernelNeuGN<<<DIV_CEIL(next_partial_result_progress[warp_id], JOIN_WARP_PER_BLOCK), JOIN_BLOCK_DIM, 0, s>>>(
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
                countEnumerationStep(count_fms, find_first_flag, fms_counter, fms_valid_step);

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
// Overlap-friendly post-join variant.
// It keeps the original full-grid / one-warp-per-row mapping, but asks ptxas
// to reduce per-thread register footprint so post join CTAs are more likely to
// co-reside with NeuGN prefix kernels.  Correctness is identical to
// joinDFSGroupKernelNeuGN because the body is intentionally the same.
#include "fusion/post_join_device.cuh"
#include "fusion/fusion_experiment_post_join_device.cuh"



namespace egsm_fusion {

__device__ __forceinline__ unsigned int egsmFusionDivUpU32(unsigned int x, unsigned int y)
{
    return (x + y - 1u) / y;
}

__device__ __forceinline__ unsigned int egsmFusionMinU32(unsigned int a, unsigned int b)
{
    return a < b ? a : b;
}

__device__ __forceinline__ void egsmFusionMapBurstSchedule(
    unsigned int slot,
    unsigned int linear_blocks,
    unsigned int post_blocks,
    unsigned int linear_burst,
    unsigned int post_burst,
    bool *run_post,
    unsigned int *logical_block,
    bool *valid)
{
    const unsigned int linear_groups = egsmFusionDivUpU32(linear_blocks, linear_burst);
    const unsigned int post_groups = egsmFusionDivUpU32(post_blocks, post_burst);
    const unsigned int paired_groups = egsmFusionMinU32(linear_groups, post_groups);
    const unsigned int cycle = linear_burst + post_burst;
    const unsigned int paired_slots = paired_groups * cycle;
    if (slot < paired_slots) {
        const unsigned int group = slot / cycle;
        const unsigned int pos = slot - group * cycle;
        if (pos < linear_burst) {
            *run_post = false;
            *logical_block = group * linear_burst + pos;
            *valid = (*logical_block < linear_blocks);
        } else {
            *run_post = true;
            *logical_block = group * post_burst + (pos - linear_burst);
            *valid = (*logical_block < post_blocks);
        }
        return;
    }

    const unsigned int tail = slot - paired_slots;
    const unsigned int linear_done = egsmFusionMinU32(linear_blocks, paired_groups * linear_burst);
    const unsigned int post_done = egsmFusionMinU32(post_blocks, paired_groups * post_burst);
    if (linear_done < linear_blocks) {
        *run_post = false;
        *logical_block = linear_done + tail;
        *valid = (*logical_block < linear_blocks);
    } else {
        *run_post = true;
        *logical_block = post_done + tail;
        *valid = (*logical_block < post_blocks);
    }
}

__device__ __forceinline__ void egsmFusionMapBlockSchedule(
    unsigned int slot,
    unsigned int linear_blocks,
    unsigned int post_blocks,
    int schedule_kind,
    bool *run_post,
    unsigned int *logical_block,
    bool *valid)
{
    *run_post = false;
    *logical_block = 0u;
    *valid = true;
    if (schedule_kind == 0) {
        if (slot < linear_blocks) {
            *run_post = false;
            *logical_block = slot;
        } else {
            *run_post = true;
            *logical_block = slot - linear_blocks;
        }
        *valid = (*run_post ? (*logical_block < post_blocks) : (*logical_block < linear_blocks));
        return;
    }
    if (schedule_kind == 1) {
        if (slot < post_blocks) {
            *run_post = true;
            *logical_block = slot;
        } else {
            *run_post = false;
            *logical_block = slot - post_blocks;
        }
        *valid = (*run_post ? (*logical_block < post_blocks) : (*logical_block < linear_blocks));
        return;
    }

    unsigned int linear_burst = 1u;
    unsigned int post_burst = 1u;
    if (schedule_kind == 3) { linear_burst = 2u; post_burst = 1u; }
    else if (schedule_kind == 4) { linear_burst = 1u; post_burst = 2u; }
    else if (schedule_kind == 5) { linear_burst = 4u; post_burst = 1u; }
    else if (schedule_kind == 6) { linear_burst = 1u; post_burst = 4u; }
    else if (schedule_kind == 7) { linear_burst = 8u; post_burst = 8u; }
    else if (schedule_kind == 8) { linear_burst = 16u; post_burst = 4u; }
    egsmFusionMapBurstSchedule(slot, linear_blocks, post_blocks, linear_burst, post_burst,
                               run_post, logical_block, valid);
}

static unsigned int egsmFusionDivUpHostU32(unsigned int x, unsigned int y)
{
    return (x + y - 1u) / y;
}

static unsigned int egsmFusionScheduledTotalBlocksHost(
    unsigned int linear_blocks,
    unsigned int post_blocks,
    int schedule_kind)
{
    if (schedule_kind == 0 || schedule_kind == 1) {
        return linear_blocks + post_blocks;
    }
    unsigned int linear_burst = 1u;
    unsigned int post_burst = 1u;
    if (schedule_kind == 3) { linear_burst = 2u; post_burst = 1u; }
    else if (schedule_kind == 4) { linear_burst = 1u; post_burst = 2u; }
    else if (schedule_kind == 5) { linear_burst = 4u; post_burst = 1u; }
    else if (schedule_kind == 6) { linear_burst = 1u; post_burst = 4u; }
    else if (schedule_kind == 7) { linear_burst = 8u; post_burst = 8u; }
    else if (schedule_kind == 8) { linear_burst = 16u; post_burst = 4u; }
    const unsigned int linear_groups = egsmFusionDivUpHostU32(linear_blocks, linear_burst);
    const unsigned int post_groups = egsmFusionDivUpHostU32(post_blocks, post_burst);
    const unsigned int paired_groups = linear_groups < post_groups ? linear_groups : post_groups;
    const unsigned int paired_slots = paired_groups * (linear_burst + post_burst);
    const unsigned int linear_done = linear_blocks < paired_groups * linear_burst ? linear_blocks : paired_groups * linear_burst;
    const unsigned int post_done = post_blocks < paired_groups * post_burst ? post_blocks : paired_groups * post_burst;
    return paired_slots + (linear_blocks - linear_done) + (post_blocks - post_done);
}

__global__ __launch_bounds__(256) void fusedPostJoinLinearLowpBlockKernel(
    LinearLowpParams linear,
    unsigned int linear_blocks,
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
    unsigned long long int *fms_counter)
{
    extern __shared__ __align__(16) unsigned char linear_smem[];

    if (static_cast<unsigned int>(blockIdx.x) < linear_blocks) {
        NeuGNDeviceCallableLinearLowpParams p{};
        p.x = linear.x_lowp;
        p.w = linear.w_lowp;
        p.b = linear.bias;
        p.y = linear.y;
        p.m = linear.m;
        p.k = linear.k;
        p.n = linear.n;
        p.act = linear.act;
        neugn_device_callable_linear_lowp_bf16_guarded_tile(
            p,
            linear_smem,
            static_cast<unsigned int>(blockIdx.x));
        return;
    }

    postJoinExpandChunkDevice(
        qctx,
        res,
        row_begin,
        row_count,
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
        nullptr,
        0,
        false,
        false,
	        linear_blocks);
	}

__global__ __launch_bounds__(256) void fusedPostJoinLinearLowpInterleavedBlockKernel(
    LinearLowpParams linear,
    unsigned int linear_blocks,
    unsigned int post_blocks,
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
    int schedule_kind)
{
    extern __shared__ __align__(16) unsigned char linear_smem[];

    const unsigned int slot = static_cast<unsigned int>(blockIdx.x);
    bool run_post = false;
    unsigned int logical_block = 0u;
    bool valid = true;
    egsmFusionMapBlockSchedule(slot, linear_blocks, post_blocks, schedule_kind,
                               &run_post, &logical_block, &valid);
    if (!valid) return;

    if (!run_post) {
        if (logical_block < linear_blocks) {
            NeuGNDeviceCallableLinearLowpParams p{};
            p.x = linear.x_lowp;
            p.w = linear.w_lowp;
            p.b = linear.bias;
            p.y = linear.y;
            p.m = linear.m;
            p.k = linear.k;
            p.n = linear.n;
            p.act = linear.act;
            neugn_device_callable_linear_lowp_bf16_guarded_tile(
                p,
                linear_smem,
                logical_block);
        }
        return;
    }

    if (logical_block < post_blocks) {
        postJoinExpandChunkDevice(
            qctx,
            res,
            row_begin,
            row_count,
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
            nullptr,
            0,
            false,
            false,
            0u,
            logical_block);
    }
}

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
    cudaStream_t stream)
{
    const unsigned long long begin = chunk.remaining_begin();
    const unsigned long long rows = chunk.remaining_rows();
    if (rows == 0ull) return;
    if (linear.lowp_kind != 2 || linear.x_lowp == nullptr || linear.w_lowp == nullptr || linear.y == nullptr ||
        linear.m <= 0 || linear.k <= 0 || linear.n <= 0) {
        return;
    }

    const int threads = neugn_device_callable_linear_lowp_fused_threads();
    if (threads != 256) return;

    const unsigned int linear_blocks =
        neugn_device_callable_linear_lowp_bf16_guarded_blocks(linear.m, linear.n);
    const unsigned int post_warps_per_block = static_cast<unsigned int>(threads / WARP_SIZE);
    const unsigned int post_blocks = static_cast<unsigned int>(DIV_CEIL(rows, static_cast<unsigned long long>(post_warps_per_block)));
    const unsigned int total_blocks = linear_blocks + post_blocks;
    if (linear_blocks == 0u || post_blocks == 0u || total_blocks == 0u) return;

    const size_t smem = neugn_device_callable_linear_lowp_bf16_guarded_smem_bytes();
    cudaFuncSetAttribute(fusedPostJoinLinearLowpBlockKernel,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(smem));

	    fusedPostJoinLinearLowpBlockKernel<<<total_blocks, threads, smem, stream>>>(
        linear,
        linear_blocks,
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
	        fms_counter);
	}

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
    cudaStream_t stream)
{
    launch_fused_postjoin_linear_lowp_scheduled_ctx(
        linear,
        qctx,
        res,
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
        chunk,
        7,
        stream);
}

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
    cudaStream_t stream)
{
    const unsigned long long begin = chunk.remaining_begin();
    const unsigned long long rows = chunk.remaining_rows();
    if (rows == 0ull) return;
    if (linear.lowp_kind != 2 || linear.x_lowp == nullptr || linear.w_lowp == nullptr || linear.y == nullptr ||
        linear.m <= 0 || linear.k <= 0 || linear.n <= 0) {
        return;
    }

    const int threads = neugn_device_callable_linear_lowp_fused_threads();
    if (threads != 256) return;

    const unsigned int linear_blocks =
        neugn_device_callable_linear_lowp_bf16_guarded_blocks(linear.m, linear.n);
    const unsigned int post_warps_per_block = static_cast<unsigned int>(threads / WARP_SIZE);
    const unsigned int post_blocks = static_cast<unsigned int>(DIV_CEIL(rows, static_cast<unsigned long long>(post_warps_per_block)));
    const unsigned int total_blocks =
        egsmFusionScheduledTotalBlocksHost(linear_blocks, post_blocks, schedule_kind);
    if (linear_blocks == 0u || post_blocks == 0u || total_blocks == 0u) return;

    const size_t smem = neugn_device_callable_linear_lowp_bf16_guarded_smem_bytes();
    cudaFuncSetAttribute(fusedPostJoinLinearLowpInterleavedBlockKernel,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(smem));

    fusedPostJoinLinearLowpInterleavedBlockKernel<<<total_blocks, threads, smem, stream>>>(
        linear,
        linear_blocks,
        post_blocks,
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
        schedule_kind);
}



__global__ __launch_bounds__(256, EGSM_FUSION_WARP_LEVEL_MIN_BLOCKS) void fusedPostJoinLinearLowpWarpKernel(
    LinearLowpParams linear,
    unsigned int linear_blocks,
    unsigned int post_blocks,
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
    unsigned long long int *fms_counter)
{
    extern __shared__ __align__(16) unsigned char linear_smem[];

    cooperative_groups::thread_block block = cooperative_groups::this_thread_block();
    cooperative_groups::thread_block_tile<128> tile128 = cooperative_groups::tiled_partition<128>(block);
    const unsigned int tile_rank = static_cast<unsigned int>(tile128.meta_group_rank());

    if (tile_rank == 0u) {
        if (static_cast<unsigned int>(blockIdx.x) < linear_blocks) {
            NeuGNDeviceCallableLinearLowpParams p{};
            p.x = linear.x_lowp;
            p.w = linear.w_lowp;
            p.b = linear.bias;
            p.y = linear.y;
            p.m = linear.m;
            p.k = linear.k;
            p.n = linear.n;
            p.act = linear.act;
            neugn_device_callable_linear_lowp_bf16_guarded_tile_warpgroup4(
                p,
                linear_smem,
                static_cast<unsigned int>(blockIdx.x),
                tile128);
        }
        return;
    }

    if (tile_rank == 1u) {
        if (static_cast<unsigned int>(blockIdx.x) < post_blocks) {
            postJoinExpandChunkWarpSubsetDevice(
                qctx,
                res,
                row_begin,
                row_count,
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
                nullptr,
                0,
                false,
                false,
                static_cast<unsigned int>(blockIdx.x),
                tile128);
        }
    }
}


__global__ __launch_bounds__(256, EGSM_FUSION_WARP_LEVEL_MIN_BLOCKS) void fusedPostJoinLinearLowpWarpPreemptiveKernel(
    LinearLowpParams linear,
    unsigned int linear_blocks,
    unsigned int post_blocks,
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
    unsigned long long int *first_unfinished_local)
{
    extern __shared__ __align__(16) unsigned char linear_smem[];
    __shared__ volatile unsigned int linear_done;

    if (threadIdx.x == 0) {
        linear_done = 0u;
    }
    __syncthreads();

    cooperative_groups::thread_block block = cooperative_groups::this_thread_block();
    cooperative_groups::thread_block_tile<128> tile128 = cooperative_groups::tiled_partition<128>(block);
    const unsigned int tile_rank = static_cast<unsigned int>(tile128.meta_group_rank());

    if (tile_rank == 0u) {
        if (static_cast<unsigned int>(blockIdx.x) < linear_blocks) {
            NeuGNDeviceCallableLinearLowpParams p{};
            p.x = linear.x_lowp;
            p.w = linear.w_lowp;
            p.b = linear.bias;
            p.y = linear.y;
            p.m = linear.m;
            p.k = linear.k;
            p.n = linear.n;
            p.act = linear.act;
            neugn_device_callable_linear_lowp_bf16_guarded_tile_warpgroup4(
                p,
                linear_smem,
                static_cast<unsigned int>(blockIdx.x),
                tile128);
        }
        tile128.sync();
        if (tile128.thread_rank() == 0) {
            __threadfence_block();
            linear_done = 1u;
        }
        return;
    }

    if (tile_rank == 1u) {
        if (static_cast<unsigned int>(blockIdx.x) < post_blocks) {
            postJoinExpandChunkWarpSubsetPreemptiveLightDevice(
                qctx,
                res,
                row_begin,
                row_count,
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
                nullptr,
                0,
                false,
                false,
                static_cast<unsigned int>(blockIdx.x),
                tile128,
                &linear_done,
                first_unfinished_local);
        }
    }
}

__global__ __launch_bounds__(256, EGSM_FUSION_WARP_PANEL_MIN_BLOCKS) void fusedPostJoinLinearLowpWarpPreemptivePanelKernel(
    LinearLowpParams linear,
    unsigned int linear_blocks,
    unsigned int post_blocks,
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
    unsigned long long int *first_unfinished_local)
{
    extern __shared__ __align__(16) unsigned char linear_smem[];
    __shared__ volatile unsigned int linear_done;
    __shared__ unsigned int linear_warps_done;

    if (threadIdx.x == 0) {
        linear_done = 0u;
        linear_warps_done = 0u;
    }
    __syncthreads();

    const unsigned int tid = static_cast<unsigned int>(threadIdx.x);
    cooperative_groups::thread_block block = cooperative_groups::this_thread_block();
    cooperative_groups::thread_block_tile<32> tile32 = cooperative_groups::tiled_partition<32>(block);

    constexpr unsigned int panel_linear_warps = 6u;
    constexpr unsigned int panel_dfs_warps = 2u;

    if (tid < panel_linear_warps * 32u) {
        if (static_cast<unsigned int>(blockIdx.x) < linear_blocks) {
            NeuGNDeviceCallableLinearLowpParams p{};
            p.x = linear.x_lowp;
            p.w = linear.w_lowp;
            p.b = linear.bias;
            p.y = linear.y;
            p.m = linear.m;
            p.k = linear.k;
            p.n = linear.n;
            p.act = linear.act;
            neugn_device_callable_linear_lowp_bf16_guarded_tile_warpgroup4_panel64x128(
                p,
                linear_smem,
                static_cast<unsigned int>(blockIdx.x));
        }
        __syncwarp();
        if ((tid & 31u) == 0u) {
            const unsigned int old = atomicAdd(&linear_warps_done, 1u);
            if (old == panel_linear_warps - 1u) {
                __threadfence_block();
                linear_done = 1u;
            }
        }
        return;
    }

    if (tid >= panel_linear_warps * 32u && tid < (panel_linear_warps + panel_dfs_warps) * 32u) {
        if (static_cast<unsigned int>(blockIdx.x) < post_blocks) {
            postJoinExpandChunkSingleWarpPreemptivePanelDevice(
                qctx,
                res,
                row_begin,
                row_count,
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
                nullptr,
                0,
                false,
                false,
                static_cast<unsigned int>(blockIdx.x),
                tile32,
                &linear_done,
                first_unfinished_local);
        }
    }
}


// -----------------------------------------------------------------------------
// Experiment-only variable warp split kernel.
// A 256-thread CTA is partitioned at runtime into L Tensor Core Linear warps
// and (8-L) DFS warps.  Each Linear warp owns one 16x128 output stripe, built
// as two private 16x64 BF16 WMMA panels.  This makes all splits 1:7 ... 7:1
// comparable without changing the legacy 4:4 and 6:2 kernels.
// -----------------------------------------------------------------------------
constexpr unsigned int EGSM_FUSION_EXPERIMENT_TOTAL_WARPS = 8u;
constexpr unsigned int EGSM_FUSION_EXPERIMENT_MAX_LINEAR_WARPS = 7u;
constexpr int EGSM_FUSION_EXPERIMENT_BN = 128;
constexpr int EGSM_FUSION_EXPERIMENT_PANEL_N = 64;
constexpr int EGSM_FUSION_EXPERIMENT_BK = 16;
constexpr int EGSM_FUSION_EXPERIMENT_A_ROWS_PER_WARP = 16;
constexpr int EGSM_FUSION_EXPERIMENT_A_LD = EGSM_FUSION_EXPERIMENT_BK + 8;
constexpr int EGSM_FUSION_EXPERIMENT_B_LD = EGSM_FUSION_EXPERIMENT_BK + 8;
constexpr int EGSM_FUSION_EXPERIMENT_FRAGS_PER_WARP = 4;
constexpr int EGSM_FUSION_EXPERIMENT_BF16_PER_WARP =
    EGSM_FUSION_EXPERIMENT_A_ROWS_PER_WARP * EGSM_FUSION_EXPERIMENT_A_LD +
    EGSM_FUSION_EXPERIMENT_PANEL_N * EGSM_FUSION_EXPERIMENT_B_LD;
constexpr int EGSM_FUSION_EXPERIMENT_C_FLOATS_PER_WARP = 16 * 16;

__device__ __forceinline__ float egsmFusionExperimentEpilogue(
    float value,
    const float* bias,
    int column,
    NeuGNLinearAct act)
{
    if (bias != nullptr) value += bias[column];
    return neugn_dc_apply_act(value, act);
}

__device__ __forceinline__ void egsmFusionExperimentLinearPanel64x64PrivateWarp(
    const LinearLowpParams& linear,
    void* smem_base,
    int block_m,
    int panel_n,
    unsigned int linear_warps,
    unsigned int warp_id,
    unsigned int lane)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __nv_bfloat16* bf16_base = reinterpret_cast<__nv_bfloat16*>(smem_base);
    __nv_bfloat16* warp_base =
        bf16_base + warp_id * EGSM_FUSION_EXPERIMENT_BF16_PER_WARP;
    __nv_bfloat16* As = warp_base;
    __nv_bfloat16* Bs =
        As + EGSM_FUSION_EXPERIMENT_A_ROWS_PER_WARP * EGSM_FUSION_EXPERIMENT_A_LD;

    float* c_base = reinterpret_cast<float*>(
        bf16_base + linear_warps * EGSM_FUSION_EXPERIMENT_BF16_PER_WARP);
    float* c_tile =
        c_base + warp_id * EGSM_FUSION_EXPERIMENT_C_FLOATS_PER_WARP;

    const __nv_bfloat16* __restrict__ x =
        reinterpret_cast<const __nv_bfloat16*>(linear.x_lowp);
    const __nv_bfloat16* __restrict__ w =
        reinterpret_cast<const __nv_bfloat16*>(linear.w_lowp);

    const int row0 = block_m + static_cast<int>(warp_id) * 16;
    if (row0 >= linear.m || panel_n >= linear.n) return;

    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16,
                           EGSM_FUSION_EXPERIMENT_BK, float>
        c_frag[EGSM_FUSION_EXPERIMENT_FRAGS_PER_WARP];
#pragma unroll
    for (int f = 0; f < EGSM_FUSION_EXPERIMENT_FRAGS_PER_WARP; ++f) {
        nvcuda::wmma::fill_fragment(c_frag[f], 0.0f);
    }

    for (int tk = 0; tk < linear.k; tk += EGSM_FUSION_EXPERIMENT_BK) {
        for (int idx = static_cast<int>(lane);
             idx < EGSM_FUSION_EXPERIMENT_A_ROWS_PER_WARP * EGSM_FUSION_EXPERIMENT_BK;
             idx += 32) {
            const int r = idx / EGSM_FUSION_EXPERIMENT_BK;
            const int kk = idx - r * EGSM_FUSION_EXPERIMENT_BK;
            const int gr = row0 + r;
            const int gk = tk + kk;
            As[r * EGSM_FUSION_EXPERIMENT_A_LD + kk] =
                (gr < linear.m && gk < linear.k)
                    ? x[static_cast<unsigned long long>(gr) * linear.k + gk]
                    : __float2bfloat16(0.0f);
        }
        for (int idx = static_cast<int>(lane);
             idx < EGSM_FUSION_EXPERIMENT_PANEL_N * EGSM_FUSION_EXPERIMENT_BK;
             idx += 32) {
            const int c = idx / EGSM_FUSION_EXPERIMENT_BK;
            const int kk = idx - c * EGSM_FUSION_EXPERIMENT_BK;
            const int gc = panel_n + c;
            const int gk = tk + kk;
            Bs[c * EGSM_FUSION_EXPERIMENT_B_LD + kk] =
                (gc < linear.n && gk < linear.k)
                    ? w[static_cast<unsigned long long>(gc) * linear.k + gk]
                    : __float2bfloat16(0.0f);
        }
        __syncwarp();

#pragma unroll
        for (int f = 0; f < EGSM_FUSION_EXPERIMENT_FRAGS_PER_WARP; ++f) {
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16,
                                   EGSM_FUSION_EXPERIMENT_BK,
                                   __nv_bfloat16,
                                   nvcuda::wmma::row_major> a_frag;
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16,
                                   EGSM_FUSION_EXPERIMENT_BK,
                                   __nv_bfloat16,
                                   nvcuda::wmma::col_major> b_frag;
            nvcuda::wmma::load_matrix_sync(
                a_frag, As, EGSM_FUSION_EXPERIMENT_A_LD);
            nvcuda::wmma::load_matrix_sync(
                b_frag,
                Bs + f * 16 * EGSM_FUSION_EXPERIMENT_B_LD,
                EGSM_FUSION_EXPERIMENT_B_LD);
            nvcuda::wmma::mma_sync(c_frag[f], a_frag, b_frag, c_frag[f]);
        }
        __syncwarp();
    }

#pragma unroll
    for (int f = 0; f < EGSM_FUSION_EXPERIMENT_FRAGS_PER_WARP; ++f) {
        const int tile_col = panel_n + f * 16;
        if (linear.bias == nullptr &&
            linear.act == NeuGNLinearAct::None &&
            row0 + 16 <= linear.m &&
            tile_col + 16 <= linear.n) {
            nvcuda::wmma::store_matrix_sync(
                linear.y + static_cast<unsigned long long>(row0) * linear.n + tile_col,
                c_frag[f],
                linear.n,
                nvcuda::wmma::mem_row_major);
            continue;
        }

        nvcuda::wmma::store_matrix_sync(
            c_tile, c_frag[f], 16, nvcuda::wmma::mem_row_major);
        __syncwarp();
        for (int idx = static_cast<int>(lane); idx < 16 * 16; idx += 32) {
            const int rr = idx / 16;
            const int cc = idx - rr * 16;
            const int gr = row0 + rr;
            const int gc = tile_col + cc;
            if (gr < linear.m && gc < linear.n) {
                linear.y[static_cast<unsigned long long>(gr) * linear.n + gc] =
                    egsmFusionExperimentEpilogue(
                        c_tile[idx], linear.bias, gc, linear.act);
            }
        }
        __syncwarp();
    }
#else
    (void)linear;
    (void)smem_base;
    (void)block_m;
    (void)panel_n;
    (void)linear_warps;
    (void)warp_id;
    (void)lane;
#endif
}

__device__ __forceinline__ void egsmFusionExperimentLinearTile(
    const LinearLowpParams& linear,
    void* smem_base,
    unsigned int linear_block_id,
    unsigned int linear_warps)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const unsigned int tid = static_cast<unsigned int>(threadIdx.x);
    const unsigned int warp_id = tid >> 5;
    const unsigned int lane = tid & 31u;
    if (warp_id >= linear_warps || linear_warps == 0u) return;

    const unsigned int tiles_n = static_cast<unsigned int>(
        (linear.n + EGSM_FUSION_EXPERIMENT_BN - 1) /
        EGSM_FUSION_EXPERIMENT_BN);
    if (tiles_n == 0u) return;

    const unsigned int tile_m = linear_block_id / tiles_n;
    const unsigned int tile_n = linear_block_id - tile_m * tiles_n;
    const int block_m = static_cast<int>(tile_m) *
        static_cast<int>(linear_warps * 16u);
    const int block_n = static_cast<int>(tile_n) * EGSM_FUSION_EXPERIMENT_BN;

    egsmFusionExperimentLinearPanel64x64PrivateWarp(
        linear, smem_base, block_m, block_n,
        linear_warps, warp_id, lane);
    egsmFusionExperimentLinearPanel64x64PrivateWarp(
        linear, smem_base, block_m,
        block_n + EGSM_FUSION_EXPERIMENT_PANEL_N,
        linear_warps, warp_id, lane);
#else
    (void)linear;
    (void)smem_base;
    (void)linear_block_id;
    (void)linear_warps;
#endif
}

__global__ __launch_bounds__(256, 1)
void fusedPostJoinLinearLowpWarpSplitExperimentKernel(
    LinearLowpParams linear,
    unsigned int linear_blocks,
    unsigned int post_blocks,
    unsigned int linear_warps,
    unsigned int dfs_warps,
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
    unsigned long long int *first_unfinished_local)
{
    extern __shared__ __align__(16) unsigned char linear_smem[];
    __shared__ volatile unsigned int linear_done;
    __shared__ unsigned int linear_warps_done;

    if (threadIdx.x == 0) {
        linear_done = 0u;
        linear_warps_done = 0u;
    }
    __syncthreads();

    const unsigned int tid = static_cast<unsigned int>(threadIdx.x);
    const unsigned int warp_id = tid >> 5;
    cooperative_groups::thread_block block = cooperative_groups::this_thread_block();
    cooperative_groups::thread_block_tile<32> tile32 =
        cooperative_groups::tiled_partition<32>(block);

    if (warp_id < linear_warps) {
        if (static_cast<unsigned int>(blockIdx.x) < linear_blocks) {
            egsmFusionExperimentLinearTile(
                linear,
                linear_smem,
                static_cast<unsigned int>(blockIdx.x),
                linear_warps);
        }
        __syncwarp();
        if ((tid & 31u) == 0u) {
            const unsigned int old = atomicAdd(&linear_warps_done, 1u);
            if (old + 1u == linear_warps) {
                __threadfence_block();
                linear_done = 1u;
            }
        }
        return;
    }

    if (warp_id < linear_warps + dfs_warps &&
        static_cast<unsigned int>(blockIdx.x) < post_blocks) {
        postJoinExpandChunkSingleWarpPreemptiveExperimentDevice(
            qctx,
            res,
            row_begin,
            row_count,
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
            nullptr,
            0,
            false,
            false,
            static_cast<unsigned int>(blockIdx.x),
            tile32,
            &linear_done,
            first_unfinished_local,
            linear_warps,
            dfs_warps);
    }
}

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
    cudaStream_t stream)
{
    const unsigned long long begin = chunk.remaining_begin();
    const unsigned long long rows = chunk.remaining_rows();
    if (h_attempted_rows != nullptr) *h_attempted_rows = 0ull;
    if (rows == 0ull || d_first_unfinished_local == nullptr) return false;
    if (linear.lowp_kind != 2 ||
        linear.x_lowp == nullptr ||
        linear.w_lowp == nullptr ||
        linear.y == nullptr ||
        linear.m <= 0 || linear.k <= 0 || linear.n <= 0) {
        return false;
    }
    if (linear_warps == 0u ||
        linear_warps > EGSM_FUSION_EXPERIMENT_MAX_LINEAR_WARPS ||
        dfs_warps == 0u ||
        linear_warps + dfs_warps != EGSM_FUSION_EXPERIMENT_TOTAL_WARPS) {
        return false;
    }

    const unsigned int tile_m = linear_warps * 16u;
    const unsigned int tiles_m = static_cast<unsigned int>(
        DIV_CEIL(static_cast<unsigned long long>(linear.m),
                 static_cast<unsigned long long>(tile_m)));
    const unsigned int tiles_n = static_cast<unsigned int>(
        DIV_CEIL(static_cast<unsigned long long>(linear.n), 128ull));
    const unsigned int linear_blocks = tiles_m * tiles_n;
    const unsigned int post_blocks = static_cast<unsigned int>(
        DIV_CEIL(rows, static_cast<unsigned long long>(dfs_warps)));
    const unsigned int total_blocks = linear_blocks;
    if (linear_blocks == 0u || post_blocks == 0u) return false;

    const unsigned long long attempted = min(
        rows,
        static_cast<unsigned long long>(total_blocks) *
            static_cast<unsigned long long>(dfs_warps));
    if (h_attempted_rows != nullptr) *h_attempted_rows = attempted;

    const size_t smem =
        static_cast<size_t>(linear_warps) *
        (static_cast<size_t>(EGSM_FUSION_EXPERIMENT_BF16_PER_WARP) *
             sizeof(__nv_bfloat16) +
         static_cast<size_t>(EGSM_FUSION_EXPERIMENT_C_FLOATS_PER_WARP) *
             sizeof(float));

    static bool carveout_set = false;
    if (!carveout_set) {
        cudaError_t carve_st = cudaFuncSetAttribute(
            fusedPostJoinLinearLowpWarpSplitExperimentKernel,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            cudaSharedmemCarveoutMaxShared);
        if (carve_st != cudaSuccess) cudaGetLastError();
        carveout_set = true;
    }
    cudaError_t attr_st = cudaFuncSetAttribute(
        fusedPostJoinLinearLowpWarpSplitExperimentKernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(smem));
    if (attr_st != cudaSuccess) {
        cudaGetLastError();
        return false;
    }

    fusedPostJoinLinearLowpWarpSplitExperimentKernel<<<
        total_blocks, 256, smem, stream>>>(
        linear,
        linear_blocks,
        post_blocks,
        linear_warps,
        dfs_warps,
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
        d_first_unfinished_local);

    cudaError_t launch_st = cudaPeekAtLastError();
    if (launch_st != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return true;
}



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
    cudaStream_t stream)
{
    const unsigned long long begin = chunk.remaining_begin();
    const unsigned long long rows = chunk.remaining_rows();
    if (h_attempted_rows != nullptr) *h_attempted_rows = 0ull;
    if (rows == 0ull || d_first_unfinished_local == nullptr) return false;
    if (linear.lowp_kind != 2 || linear.x_lowp == nullptr || linear.w_lowp == nullptr || linear.y == nullptr ||
        linear.m <= 0 || linear.k <= 0 || linear.n <= 0) {
        return false;
    }

    const int threads = neugn_device_callable_linear_lowp_warpgroup_panel_threads();
    if (threads != 256) return false;

    const unsigned int linear_blocks =
        neugn_device_callable_linear_lowp_bf16_warpgroup_panel_blocks(linear.m, linear.n);

    // Shape-adaptive guard: this panel kernel is a fill-gap path, not the heavy
    // GEMM path.  Large shapes still fall back to the existing block-level fused
    // kernel through the caller, preserving correctness while avoiding long-tail
    // warp-fusion slowdowns.
    if (linear.m < EGSM_FUSION_WARP_PANEL_MIN_M ||
        linear.m > EGSM_FUSION_WARP_PANEL_MAX_M ||
        linear_blocks > EGSM_FUSION_WARP_PANEL_MAX_LINEAR_BLOCKS_64X128) {
        return false;
    }

    constexpr unsigned int dfs_warps_per_block = 2u;
    const unsigned int post_blocks =
        static_cast<unsigned int>(DIV_CEIL(rows, static_cast<unsigned long long>(dfs_warps_per_block)));
    const unsigned int total_blocks = linear_blocks;
    if (linear_blocks == 0u || post_blocks == 0u || total_blocks == 0u) return false;

    const unsigned long long attempted =
        min(rows, static_cast<unsigned long long>(total_blocks) * static_cast<unsigned long long>(dfs_warps_per_block));
    if (h_attempted_rows != nullptr) *h_attempted_rows = attempted;

    const size_t smem = neugn_device_callable_linear_lowp_bf16_warpgroup_panel_smem_bytes();
    static bool attrs_set = false;
    if (!attrs_set) {
        cudaError_t carve_st = cudaFuncSetAttribute(fusedPostJoinLinearLowpWarpPreemptivePanelKernel,
                                                   cudaFuncAttributePreferredSharedMemoryCarveout,
                                                   cudaSharedmemCarveoutMaxShared);
        if (carve_st != cudaSuccess) {
            cudaGetLastError();
        }
        attrs_set = true;
    }

    cudaError_t attr_st = cudaFuncSetAttribute(fusedPostJoinLinearLowpWarpPreemptivePanelKernel,
                                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                                               static_cast<int>(smem));
    if (attr_st != cudaSuccess) {
        cudaGetLastError();
        return false;
    }

    fusedPostJoinLinearLowpWarpPreemptivePanelKernel<<<total_blocks, threads, smem, stream>>>(
        linear,
        linear_blocks,
        post_blocks,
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
        d_first_unfinished_local);

    cudaError_t launch_st = cudaPeekAtLastError();
    if (launch_st != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return true;
}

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
    cudaStream_t stream)
{
    const unsigned long long begin = chunk.remaining_begin();
    const unsigned long long rows = chunk.remaining_rows();
    if (h_attempted_rows != nullptr) *h_attempted_rows = 0ull;
    if (rows == 0ull || d_first_unfinished_local == nullptr) return false;
    if (linear.lowp_kind != 2 || linear.x_lowp == nullptr || linear.w_lowp == nullptr || linear.y == nullptr ||
        linear.m <= 0 || linear.k <= 0 || linear.n <= 0) {
        return false;
    }

    const int threads = neugn_device_callable_linear_lowp_warpgroup_threads();
    if (threads != 256) return false;

    const unsigned int linear_blocks =
        neugn_device_callable_linear_lowp_bf16_guarded_blocks(linear.m, linear.n); // 64x128 warpgroup tile count
    if (linear.m > EGSM_FUSION_WARP_LEVEL_MAX_M ||
        linear_blocks > EGSM_FUSION_WARP_LEVEL_MAX_LINEAR_BLOCKS_64X128) {
        return false; // large GEMMs fall back to the existing block-level fused kernel
    }
    constexpr unsigned int dfs_warps_per_block = EGSM_FUSION_WARP_LEVEL_LIGHT_DFS_WARPS;
    const unsigned int post_blocks = static_cast<unsigned int>(DIV_CEIL(rows, static_cast<unsigned long long>(dfs_warps_per_block)));
    const unsigned int total_blocks = linear_blocks;
    if (linear_blocks == 0u || post_blocks == 0u || total_blocks == 0u) return false;

    const unsigned long long attempted = min(rows, static_cast<unsigned long long>(total_blocks) * static_cast<unsigned long long>(dfs_warps_per_block));
    if (h_attempted_rows != nullptr) *h_attempted_rows = attempted;

    const size_t smem = neugn_device_callable_linear_lowp_bf16_guarded_smem_bytes();
    cudaError_t attr_st = cudaFuncSetAttribute(fusedPostJoinLinearLowpWarpPreemptiveKernel,
                                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                                               static_cast<int>(smem));
    if (attr_st != cudaSuccess) {
        cudaGetLastError();
        return false;
    }

    fusedPostJoinLinearLowpWarpPreemptiveKernel<<<total_blocks, threads, smem, stream>>>(
        linear,
        linear_blocks,
        post_blocks,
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
        d_first_unfinished_local);
    cudaError_t launch_st = cudaPeekAtLastError();
    if (launch_st != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return true;
}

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
    cudaStream_t stream)
{
    const unsigned long long begin = chunk.remaining_begin();
    const unsigned long long rows = chunk.remaining_rows();
    if (rows == 0ull) return false;
    if (linear.lowp_kind != 2 || linear.x_lowp == nullptr || linear.w_lowp == nullptr || linear.y == nullptr ||
        linear.m <= 0 || linear.k <= 0 || linear.n <= 0) {
        return false;
    }

    const int threads = neugn_device_callable_linear_lowp_warpgroup_threads();
    if (threads != 256) return false;

    const unsigned int linear_blocks =
        neugn_device_callable_linear_lowp_bf16_guarded_blocks(linear.m, linear.n); // 64x128 warpgroup tile count
    if (linear.m > EGSM_FUSION_WARP_LEVEL_MAX_M ||
        linear_blocks > EGSM_FUSION_WARP_LEVEL_MAX_LINEAR_BLOCKS_64X128) {
        return false; // large GEMMs fall back to the existing block-level fused kernel
    }
    constexpr unsigned int dfs_warps_per_block = EGSM_FUSION_WARP_LEVEL_LIGHT_DFS_WARPS;
    const unsigned int post_blocks = static_cast<unsigned int>(DIV_CEIL(rows, static_cast<unsigned long long>(dfs_warps_per_block)));
    const unsigned int total_blocks = (linear_blocks > post_blocks) ? linear_blocks : post_blocks;
    if (linear_blocks == 0u || post_blocks == 0u || total_blocks == 0u) return false;

    const size_t smem = neugn_device_callable_linear_lowp_bf16_guarded_smem_bytes();
    cudaError_t attr_st = cudaFuncSetAttribute(fusedPostJoinLinearLowpWarpKernel,
                                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                                               static_cast<int>(smem));
    if (attr_st != cudaSuccess) {
        cudaGetLastError();
        return false;
    }

    fusedPostJoinLinearLowpWarpKernel<<<total_blocks, threads, smem, stream>>>(
        linear,
        linear_blocks,
        post_blocks,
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
        fms_counter);
    cudaError_t launch_st = cudaPeekAtLastError();
    if (launch_st != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return true;
}


} // namespace egsm_fusion


__global__ __launch_bounds__(JOIN_BLOCK_DIM, EGSM_MQ_POST_JOIN_OVERLAP_MIN_BLOCKS) void joinDFSGroupKernelNeuGNChunk(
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
    const uint32_t *abort_flag
) {
    postJoinExpandChunkDevice(
        qctx, res, row_begin, row_count, new_res, max_new_res_size, new_res_size,
        initial_order, next_u, next_u_min_off, max_depth, only_one_group,
        pending_count, lb_triggered, stop_on_first, count_fms, find_first_flag,
        fms_counter, neug_logits, neug_vocab, use_neug, partition_next_u,
        0u, UINT32_MAX, abort_flag);
}

__global__ __launch_bounds__(JOIN_BLOCK_DIM, EGSM_MQ_POST_JOIN_OVERLAP_MIN_BLOCKS) void joinDFSGroupKernelNeuGNOverlap(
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
    bool partition_next_u
) {
    postJoinExpandChunkDevice(
        qctx, res, 0ull, res_size, new_res, max_new_res_size, new_res_size,
        initial_order, next_u, next_u_min_off, max_depth, only_one_group,
        pending_count, lb_triggered, stop_on_first, count_fms, find_first_flag,
        fms_counter, neug_logits, neug_vocab, use_neug, partition_next_u);
}


__global__ void joinDFSGroupKernelNeuGNCompact(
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

    copyUtilsContextToShared(qctx, s_utils);
    // move data to shared memory
    for (uint32_t i = threadIdx.x; i < mq_num_eq_ctx(qctx) * 2; i += blockDim.x)
    {
        tries_vsizes[i] = mq_tries_ctx(qctx).compacted_vs_sizes_[i];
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

                            joinDFSGroupKernelKernelNeuGN<<<DIV_CEIL(num_warp, JOIN_WARP_PER_BLOCK), JOIN_BLOCK_DIM, 0, s>>>(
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
                                countEnumerationStep(count_fms, find_first_flag, fms_counter, fms_valid_step);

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

                                joinDFSGroupKernelKernelNeuGN<<<DIV_CEIL(next_partial_result_progress[warp_id], JOIN_WARP_PER_BLOCK), JOIN_BLOCK_DIM, 0, s>>>(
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
                        map_new_v_ctx(qctx,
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
                    mq_tries_ctx(qctx).compacted_vs_ + min_offs[warp_id][order[warp_id].u[depth[warp_id]]] * mq_max_l_freq_ctx(qctx) :
                    intersection_input[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]];

                const uint32_t& elem_index = start[warp_id][order[warp_id].u[depth[warp_id]]] + lane_id;

                if (findFirstAlreadySet(stop_on_first, find_first_flag) || (only_one_group && *new_res_size >= max_new_res_size)) return;
                const bool fms_valid_step = elem_index < intersection_input_sizes[warp_id][min_offs[warp_id][order[warp_id].u[depth[warp_id]]]];
                countEnumerationStep(count_fms, find_first_flag, fms_counter, fms_valid_step);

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
    cudaStream_t stream
) {
    joinDFSGroupKernelNeuGNCompact<<<DIV_CEIL(res_size, JOIN_WARP_PER_BLOCK), JOIN_BLOCK_DIM, 0, stream>>>(
        qctx,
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
    launchJoinDFSGroupKernelNeuGNCompactCtx(nullptr, res, res_size, new_res, max_new_res_size, new_res_size,
        initial_order, next_u, next_u_min_off, max_depth, only_one_group, pending_count, lb_triggered,
        stop_on_first, count_fms, find_first_flag, fms_counter, neug_candidate_offsets, neug_candidate_ids,
        neug_candidate_scores, neug_candidate_query_u, neug_candidate_min_off, use_neug, partition_next_u, stream);
}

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
    cudaStream_t stream
) {
    collectNeuGNCompactCandidatesKernel<false><<<DIV_CEIL(res_size, JOIN_WARP_PER_BLOCK), JOIN_BLOCK_DIM, 0, stream>>>(
        qctx, res, res_size, initial_order, next_u, next_u_min_off, partition_next_u,
        candidate_counts, nullptr, nullptr, nullptr, candidate_query_u, candidate_min_off);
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
    launchCollectNeuGNCompactCandidateCountsCtx(nullptr, res, res_size, initial_order, next_u, next_u_min_off,
        partition_next_u, candidate_counts, candidate_query_u, candidate_min_off, stream);
}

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
    cudaStream_t stream
) {
    collectNeuGNCompactCandidatesKernel<true><<<DIV_CEIL(res_size, JOIN_WARP_PER_BLOCK), JOIN_BLOCK_DIM, 0, stream>>>(
        qctx, res, res_size, initial_order, next_u, next_u_min_off, partition_next_u,
        nullptr, candidate_offsets, candidate_write_counts, candidate_ids, candidate_query_u, candidate_min_off);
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
    launchFillNeuGNCompactCandidatesCtx(nullptr, res, res_size, initial_order, next_u, next_u_min_off,
        partition_next_u, candidate_offsets, candidate_write_counts, candidate_ids, candidate_query_u, candidate_min_off, stream);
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
    cudaStream_t stream
) {
    joinDFSGroupKernelNeuGN<<<DIV_CEIL(res_size, JOIN_WARP_PER_BLOCK), JOIN_BLOCK_DIM, 0, stream>>>(
        qctx,
        res, res_size,
        new_res, max_new_res_size, new_res_size,
        initial_order, next_u, next_u_min_off,
        max_depth, only_one_group, pending_count, lb_triggered,
        stop_on_first, count_fms, find_first_flag, fms_counter,
        neug_logits, neug_vocab, use_neug, partition_next_u
    );
    cudaErrorCheck(cudaGetLastError());
}

extern "C" void launchFusionPostJoinChunkCtx(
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
    cudaStream_t stream
) {
    if (row_count == 0ull) return;
    joinDFSGroupKernelNeuGNChunk<<<DIV_CEIL(row_count, JOIN_WARP_PER_BLOCK), JOIN_BLOCK_DIM, 0, stream>>>(
        qctx,
        res, row_begin, row_count,
        new_res, max_new_res_size, new_res_size,
        initial_order, next_u, next_u_min_off,
        max_depth, only_one_group, pending_count, lb_triggered,
        stop_on_first, count_fms, find_first_flag, fms_counter,
        neug_logits, neug_vocab, use_neug, partition_next_u, nullptr
    );
    cudaErrorCheck(cudaGetLastError());
}

extern "C" void launchFusionPostJoinChunkCtxAbort(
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
    const uint32_t *abort_flag,
    cudaStream_t stream
) {
    if (row_count == 0ull) return;
    joinDFSGroupKernelNeuGNChunk<<<DIV_CEIL(row_count, JOIN_WARP_PER_BLOCK), JOIN_BLOCK_DIM, 0, stream>>>(
        qctx,
        res, row_begin, row_count,
        new_res, max_new_res_size, new_res_size,
        initial_order, next_u, next_u_min_off,
        max_depth, only_one_group, pending_count, lb_triggered,
        stop_on_first, count_fms, find_first_flag, fms_counter,
        neug_logits, neug_vocab, use_neug, partition_next_u, abort_flag
    );
    cudaErrorCheck(cudaGetLastError());
}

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
    cudaStream_t stream
) {
    joinDFSGroupKernelNeuGNOverlap<<<DIV_CEIL(res_size, JOIN_WARP_PER_BLOCK), JOIN_BLOCK_DIM, 0, stream>>>(
        qctx,
        res, res_size,
        new_res, max_new_res_size, new_res_size,
        initial_order, next_u, next_u_min_off,
        max_depth, only_one_group, pending_count, lb_triggered,
        stop_on_first, count_fms, find_first_flag, fms_counter,
        neug_logits, neug_vocab, use_neug, partition_next_u
    );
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
    launchJoinDFSGroupKernelNeuGNCtx(nullptr, res, res_size, new_res, max_new_res_size, new_res_size,
        initial_order, next_u, next_u_min_off, max_depth, only_one_group, pending_count, lb_triggered,
        stop_on_first, count_fms, find_first_flag, fms_counter, neug_logits, neug_vocab, use_neug, partition_next_u, stream);
}
