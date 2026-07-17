#pragma once

// Internal implementation module for BMS2_neugn_fusion.
// Included by BMS2_neugn_fusion.cu inside namespace bms2_neugn.

__device__ __forceinline__ unsigned int fusionDivUpU32(unsigned int x, unsigned int y) {
  return (x + y - 1u) / y;
}

__device__ __forceinline__ unsigned int fusionMinU32(unsigned int a, unsigned int b) {
  return a < b ? a : b;
}

__device__ __forceinline__ void fusionMapBurstSchedule(
    unsigned int slot,
    unsigned int linear_blocks,
    unsigned int post_blocks,
    unsigned int linear_burst,
    unsigned int post_burst,
    bool* run_post,
    unsigned int* logical_block,
    bool* valid) {
  const unsigned int linear_groups = fusionDivUpU32(linear_blocks, linear_burst);
  const unsigned int post_groups = fusionDivUpU32(post_blocks, post_burst);
  const unsigned int paired_groups = fusionMinU32(linear_groups, post_groups);
  const unsigned int cycle = linear_burst + post_burst;
  const unsigned int paired_slots = paired_groups * cycle;
  if (slot < paired_slots) {
    const unsigned int group = slot / cycle;
    const unsigned int pos = slot - group * cycle;
    if (pos < linear_burst) {
      *run_post = false;
      *logical_block = group * linear_burst + pos;
      *valid = *logical_block < linear_blocks;
    } else {
      *run_post = true;
      *logical_block = group * post_burst + (pos - linear_burst);
      *valid = *logical_block < post_blocks;
    }
    return;
  }

  const unsigned int tail = slot - paired_slots;
  const unsigned int linear_done = fusionMinU32(linear_blocks, paired_groups * linear_burst);
  const unsigned int post_done = fusionMinU32(post_blocks, paired_groups * post_burst);
  if (linear_done < linear_blocks) {
    *run_post = false;
    *logical_block = linear_done + tail;
    *valid = *logical_block < linear_blocks;
  } else {
    *run_post = true;
    *logical_block = post_done + tail;
    *valid = *logical_block < post_blocks;
  }
}

__device__ __forceinline__ void fusionMapSchedule(
    unsigned int slot,
    unsigned int linear_blocks,
    unsigned int post_blocks,
    int schedule_kind,
    bool* run_post,
    unsigned int* logical_block,
    bool* valid) {
  if (schedule_kind == 0) {
    if (slot < linear_blocks) {
      *run_post = false;
      *logical_block = slot;
    } else {
      *run_post = true;
      *logical_block = slot - linear_blocks;
    }
    *valid = *run_post ? (*logical_block < post_blocks) : (*logical_block < linear_blocks);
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
    *valid = *run_post ? (*logical_block < post_blocks) : (*logical_block < linear_blocks);
    return;
  }
  unsigned int linear_burst = 1u;
  unsigned int post_burst = 1u;
  if (schedule_kind == 3) {
    linear_burst = 2u;
    post_burst = 1u;
  } else if (schedule_kind == 4) {
    linear_burst = 1u;
    post_burst = 2u;
  }
  fusionMapBurstSchedule(slot, linear_blocks, post_blocks, linear_burst, post_burst,
                         run_post, logical_block, valid);
}

unsigned int fusionScheduledBlocksHost(
    unsigned int linear_blocks,
    unsigned int post_blocks,
    int schedule_kind) {
  if (schedule_kind == 0 || schedule_kind == 1) return linear_blocks + post_blocks;
  unsigned int linear_burst = 1u;
  unsigned int post_burst = 1u;
  if (schedule_kind == 3) {
    linear_burst = 2u;
    post_burst = 1u;
  } else if (schedule_kind == 4) {
    linear_burst = 1u;
    post_burst = 2u;
  }
  const unsigned int linear_groups = (linear_blocks + linear_burst - 1u) / linear_burst;
  const unsigned int post_groups = (post_blocks + post_burst - 1u) / post_burst;
  const unsigned int paired_groups = std::min(linear_groups, post_groups);
  const unsigned int paired_slots = paired_groups * (linear_burst + post_burst);
  const unsigned int linear_done = std::min(linear_blocks, paired_groups * linear_burst);
  const unsigned int post_done = std::min(post_blocks, paired_groups * post_burst);
  return paired_slots + (linear_blocks - linear_done) + (post_blocks - post_done);
}

__global__ __launch_bounds__(256) void fusedBMS2LinearCompletionKernel(
    egsm_fusion::LinearLowpParams linear,
    unsigned int linear_blocks,
    BMS2CompletionJob completion,
    size_t completion_row_begin,
    size_t completion_row_count,
    unsigned int post_blocks,
    int schedule_kind) {
  extern __shared__ __align__(16) unsigned char linear_smem[];

  bool run_post = false;
  unsigned int logical_block = 0u;
  bool valid = true;
  fusionMapSchedule(static_cast<unsigned int>(blockIdx.x), linear_blocks, post_blocks,
                    schedule_kind, &run_post, &logical_block, &valid);
  if (!valid) return;

  if (!run_post) {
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
        p, linear_smem, logical_block);
    return;
  }

  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t warp = threadIdx.x >> 5u;
  constexpr uint32_t warps_per_block = 256u / 32u;
  const size_t local_row = static_cast<size_t>(logical_block) * warps_per_block + warp;
  if (local_row >= completion_row_count) return;
  completionWarpForRow(completion, completion_row_begin + local_row, lane);
}

struct BMS2FusionDriver {
  BMS2CompletionJob pending{};
  unsigned int post_blocks_per_linear = 8u;
  int schedule_kind = 2;
  unsigned long long fused_callbacks = 0ull;
  unsigned long long scheduled_completion_rows = 0ull;

  bool hasPendingRows() const {
    return pending.valid() && pending.remaining_rows() > 0;
  }
};

bool fusionAllowGraphReplay(void* user_data) {
  auto* driver = static_cast<BMS2FusionDriver*>(user_data);
  return driver == nullptr || !driver->hasPendingRows();
}

bool tryRunFusedBMS2Linear(
    void* user_data,
    const egsm_fusion::LinearLowpParams& linear,
    cudaStream_t stream) {
  auto* driver = static_cast<BMS2FusionDriver*>(user_data);
  if (driver == nullptr || !driver->hasPendingRows()) return false;
  if (linear.lowp_kind != 2 || linear.x_lowp == nullptr || linear.w_lowp == nullptr ||
      linear.y == nullptr || linear.m <= 0 || linear.k <= 0 || linear.n <= 0) {
    return false;
  }
  const int threads = neugn_device_callable_linear_lowp_fused_threads();
  if (threads != 256) return false;
  const unsigned int linear_blocks =
      neugn_device_callable_linear_lowp_bf16_guarded_blocks(linear.m, linear.n);
  if (linear_blocks == 0u) return false;

  constexpr size_t warps_per_block = 256u / 32u;
  const size_t max_rows = static_cast<size_t>(driver->post_blocks_per_linear) * warps_per_block;
  const size_t row_count = std::min(driver->pending.remaining_rows(), max_rows);
  if (row_count == 0) return false;
  const unsigned int post_blocks = static_cast<unsigned int>(
      (row_count + warps_per_block - 1u) / warps_per_block);
  const unsigned int total_blocks = fusionScheduledBlocksHost(
      linear_blocks, post_blocks, driver->schedule_kind);
  if (post_blocks == 0u || total_blocks == 0u) return false;

  const size_t smem = neugn_device_callable_linear_lowp_bf16_guarded_smem_bytes();
  CUDA_CHECK(cudaFuncSetAttribute(
      fusedBMS2LinearCompletionKernel,
      cudaFuncAttributeMaxDynamicSharedMemorySize,
      static_cast<int>(smem)));

  const size_t row_begin = driver->pending.scheduled_rows;
  fusedBMS2LinearCompletionKernel<<<total_blocks, threads, smem, stream>>>(
      linear, linear_blocks, driver->pending, row_begin, row_count,
      post_blocks, driver->schedule_kind);
  CUDA_CHECK(cudaGetLastError());
  driver->pending.scheduled_rows += row_count;
  driver->scheduled_completion_rows += static_cast<unsigned long long>(row_count);
  ++driver->fused_callbacks;
  return true;
}

__global__ void baselineTasksKernel(
    const uint32_t* data_ids,
    size_t task_count,
    uint32_t query_nodes,
    uint32_t query_global_begin,
    const uint32_t* query_adj_masks,
    const uint32_t* data_graph_offsets,
    const uint64_t* data_local_adj,
    const sigmo::types::candidates_t* candidates,
    uint32_t single_node_size,
    uint32_t* pair_done,
    unsigned long long* match_count) {
  const uint32_t lane = threadIdx.x & 31u;
  const size_t warp_in_block = threadIdx.x >> 5u;
  const size_t warps_per_block = blockDim.x >> 5u;
  const size_t task = static_cast<size_t>(blockIdx.x) * warps_per_block + warp_in_block;
  if (task >= task_count) return;

  const uint32_t dg = data_ids[task];
  const uint32_t data_begin = data_graph_offsets[dg];
  const uint32_t data_size = data_graph_offsets[dg + 1] - data_begin;
  const uint64_t root_mask = baseCandidateMask(candidates, single_node_size,
                                               query_global_begin,
                                               data_begin, data_size);
  const uint32_t root_count = static_cast<uint32_t>(__popcll(root_mask));
  for (uint32_t rank = lane; rank < root_count; rank += kWarpSize) {
    if (pairDone(pair_done, static_cast<uint32_t>(task))) break;
    uint64_t tmp = root_mask;
    uint32_t local = 0;
    for (uint32_t i = 0; i <= rank; ++i) {
      local = static_cast<uint32_t>(__ffsll(static_cast<long long>(tmp)) - 1);
      tmp &= (tmp - 1ull);
    }

    uint8_t mapping[kMaxQueryNodes];
#pragma unroll
    for (uint32_t i = 0; i < kMaxQueryNodes; ++i) mapping[i] = kUnmapped;
    mapping[0] = static_cast<uint8_t>(local);
    const uint64_t visited = (1ull << local);

    bool found = query_nodes == 1u;
    if (!found) {
      found = dfsFromChosenCandidate(mapping, visited, 0u, query_nodes,
                                     query_global_begin, query_adj_masks,
                                     data_begin, data_size, data_local_adj,
                                     candidates, single_node_size,
                                     pair_done, static_cast<uint32_t>(task));
    }
    if (found) {
      commitPair(pair_done, static_cast<uint32_t>(task), match_count);
      break;
    }
  }
}
