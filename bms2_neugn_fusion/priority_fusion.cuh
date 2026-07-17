#pragma once

// Internal implementation module for BMS2_neugn_fusion.
// Included by BMS2_neugn_fusion.cu inside namespace bms2_neugn.

struct PrefixTaskPriorityLess {
  __host__ __device__ bool operator()(const PrefixRow& a, const PrefixRow& b) const {
    if (a.task != b.task) return a.task < b.task;
    if (a.priority != b.priority) return a.priority > b.priority;
    return a.visited < b.visited;
  }
};

__global__ void countPrefixesPerTaskKernel(
    const PrefixRow* prefixes, size_t prefix_count,
    uint32_t* task_counts) {
  const size_t row = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row < prefix_count) atomicAdd(&task_counts[prefixes[row].task], 1u);
}

struct XQCompletionJob {
  const PrefixRow* prefixes = nullptr;
  size_t prefix_count = 0;
  uint32_t start_depth = 0;
  uint32_t query_nodes = 0;
  size_t task_count = 0;
  const unsigned long long* task_prefix_offsets = nullptr;
  const uint32_t* data_ids = nullptr;
  const uint32_t* task_query_slots = nullptr;
  const uint32_t* query_global_begins = nullptr;
  const uint32_t* query_adj_masks = nullptr;
  const uint32_t* data_graph_offsets = nullptr;
  const uint64_t* data_local_adj = nullptr;
  const sigmo::types::candidates_t* candidates = nullptr;
  uint32_t single_node_size = 0;
  uint32_t* pair_done = nullptr;
  unsigned long long* match_count = nullptr;
  uint32_t* task_cursor = nullptr;

  bool valid() const {
    return prefixes != nullptr && prefix_count > 0 && task_prefix_offsets != nullptr &&
           data_ids != nullptr && task_query_slots != nullptr &&
           query_global_begins != nullptr && query_adj_masks != nullptr &&
           data_graph_offsets != nullptr && data_local_adj != nullptr &&
           candidates != nullptr && pair_done != nullptr && match_count != nullptr &&
           task_cursor != nullptr;
  }
};

// A warp owns one query-data task and visits that task's prefixes strictly in
// descending accumulated NeuGN score.  Once one prefix succeeds, lower-priority
// prefixes are never entered.  This is the persistent equivalent of the old
// host-built priority waves, but it needs only one kernel launch.
__device__ __forceinline__ void completionWarpForPriorityTask(
    const XQCompletionJob& job, uint32_t task, uint32_t lane) {
  if (task >= job.task_count || pairDone(job.pair_done, task)) return;
  const unsigned long long row_begin = job.task_prefix_offsets[task];
  const unsigned long long row_end = job.task_prefix_offsets[task + 1u];
  const uint32_t qslot = job.task_query_slots[task];
  const uint32_t qbegin = job.query_global_begins[qslot];
  const uint32_t* qadj = xqAdjMasks(job.query_adj_masks, qslot);
  const uint32_t dg = job.data_ids[task];
  const uint32_t data_begin = job.data_graph_offsets[dg];
  const uint32_t data_size = job.data_graph_offsets[dg + 1u] - data_begin;

  for (unsigned long long row = row_begin; row < row_end; ++row) {
    if (pairDone(job.pair_done, task)) break;
    const PrefixRow prefix = job.prefixes[row];
    if (job.start_depth >= job.query_nodes) {
      if (lane == 0u) commitPair(job.pair_done, task, job.match_count);
      break;
    }

    const uint64_t root_mask = legalCandidateMask(
        prefix, job.start_depth, qbegin, qadj, data_begin, data_size,
        job.data_local_adj, job.candidates, job.single_node_size);
    const uint32_t root_count = static_cast<uint32_t>(__popcll(root_mask));
    for (uint32_t rank = lane; rank < root_count; rank += kWarpSize) {
      if (pairDone(job.pair_done, task)) break;
      uint64_t tmp = root_mask;
      uint32_t local = 0u;
      for (uint32_t i = 0; i <= rank; ++i) {
        local = static_cast<uint32_t>(__ffsll(static_cast<long long>(tmp)) - 1);
        tmp &= tmp - 1ull;
      }
      uint8_t mapping[kMaxQueryNodes];
#pragma unroll
      for (uint32_t i = 0; i < kMaxQueryNodes; ++i) mapping[i] = prefix.mapping[i];
      mapping[job.start_depth] = static_cast<uint8_t>(local);
      if (dfsFromChosenCandidate(
              mapping, prefix.visited | (1ull << local), job.start_depth,
              job.query_nodes, qbegin, qadj, data_begin, data_size,
              job.data_local_adj, job.candidates, job.single_node_size,
              job.pair_done, task)) {
        commitPair(job.pair_done, task, job.match_count);
        break;
      }
    }
  }
}

__device__ __forceinline__ void claimAndRunPriorityTask(
    const XQCompletionJob& job, uint32_t lane) {
  uint32_t task = 0u;
  if (lane == 0u) task = atomicAdd(job.task_cursor, 1u);
  task = __shfl_sync(0xffffffffu, task, 0);
  if (task < job.task_count) completionWarpForPriorityTask(job, task, lane);
}

__global__ void persistentPriorityCompletionKernel(XQCompletionJob job) {
  const uint32_t lane = threadIdx.x & 31u;
  while (true) {
    uint32_t task = 0u;
    if (lane == 0u) task = atomicAdd(job.task_cursor, 1u);
    task = __shfl_sync(0xffffffffu, task, 0);
    if (task >= job.task_count) return;
    completionWarpForPriorityTask(job, task, lane);
  }
}

// Block-level fusion: complete NeuGN Linear CTAs and BMS2 completion CTAs share
// one grid.  It is selected only for under-filled Linear grids so that DFS does
// not displace an already-saturated Tensor-Core workload.
__global__ __launch_bounds__(256) void fusedBMS2XQBlockKernel(
    egsm_fusion::LinearLowpParams linear,
    unsigned int linear_blocks,
    XQCompletionJob completion,
    unsigned int post_blocks,
    int schedule_kind) {
  extern __shared__ __align__(16) unsigned char linear_smem[];
  bool run_post = false;
  unsigned int logical_block = 0u;
  bool valid = true;
  fusionMapSchedule(static_cast<unsigned int>(blockIdx.x), linear_blocks,
                    post_blocks, schedule_kind, &run_post, &logical_block, &valid);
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
  claimAndRunPriorityTask(completion, lane);
}

// True 4+4 intra-CTA warp fusion.  Warps 0..3 cooperatively compute one
// guarded 64x128 Linear tile; warps 4..7 claim independent BMS2 priority tasks.
// Only a bounded number of small Linear grids are eligible in adaptive mode.
__global__ __launch_bounds__(256) void fusedBMS2XQWarp4x4Kernel(
    egsm_fusion::LinearLowpParams linear,
    unsigned int linear_blocks,
    unsigned int dfs_active_blocks,
    XQCompletionJob completion) {
  extern __shared__ __align__(16) unsigned char smem[];
  namespace cg = cooperative_groups;
  cg::thread_block block = cg::this_thread_block();
  cg::thread_block_tile<128> linear_group = cg::tiled_partition<128>(block);
  const uint32_t warp = threadIdx.x >> 5u;
  if (warp < 4u) {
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
        p, smem, static_cast<unsigned int>(blockIdx.x), linear_group);
    return;
  }
  if (blockIdx.x >= dfs_active_blocks) return;
  const uint32_t lane = threadIdx.x & 31u;
  claimAndRunPriorityTask(completion, lane);
}

struct XQAdaptiveFusionDriver {
  XQCompletionJob pending{};
  BMS2FusionMode mode = BMS2FusionMode::Adaptive;
  unsigned int max_post_blocks_per_linear = 8u;
  int block_schedule = 2;
  int warp_min_m = 1;
  int warp_max_m = 512;
  unsigned int warp_max_linear_blocks = 54u;
  unsigned int block_max_linear_blocks = 108u;
  unsigned int min_pending_tasks = 4u;
  size_t scheduled_task_slots = 0;
  size_t fused_task_slots_current = 0;
  unsigned long long fused_callbacks = 0ull;
  unsigned long long block_callbacks = 0ull;
  unsigned long long warp_callbacks = 0ull;

  void setPending(XQCompletionJob job) {
    pending = job;
    scheduled_task_slots = 0;
    fused_task_slots_current = 0;
  }
  size_t remainingTaskSlots() const {
    return pending.valid() && scheduled_task_slots < pending.task_count
               ? pending.task_count - scheduled_task_slots
               : 0u;
  }
  bool hasPendingTasks() const { return remainingTaskSlots() > 0u; }
  void advance(size_t task_slots) {
    scheduled_task_slots += task_slots;
    fused_task_slots_current += task_slots;
  }
  void clear() {
    pending = {};
    scheduled_task_slots = 0;
    fused_task_slots_current = 0;
  }
};

bool fusionAllowGraphReplayXQ(void* user_data) {
  auto* driver = static_cast<XQAdaptiveFusionDriver*>(user_data);
  return driver == nullptr || !driver->hasPendingTasks();
}

bool tryRunFusedBMS2AdaptiveLinear(
    void* user_data, const egsm_fusion::LinearLowpParams& linear,
    cudaStream_t stream) {
  auto* driver = static_cast<XQAdaptiveFusionDriver*>(user_data);
  if (driver == nullptr || !driver->hasPendingTasks() ||
      driver->mode == BMS2FusionMode::None) return false;
  if (linear.lowp_kind != 2 || linear.x_lowp == nullptr ||
      linear.w_lowp == nullptr || linear.y == nullptr || linear.m <= 0 ||
      linear.k <= 0 || linear.n <= 0) return false;
  const size_t remaining = driver->remainingTaskSlots();
  if (remaining < driver->min_pending_tasks) return false;

  const unsigned int linear_blocks =
      neugn_device_callable_linear_lowp_bf16_guarded_blocks(linear.m, linear.n);
  if (linear_blocks == 0u) return false;
  const bool warp_eligible =
      linear.m >= driver->warp_min_m && linear.m <= driver->warp_max_m &&
      linear_blocks <= driver->warp_max_linear_blocks;
  const bool block_eligible = linear_blocks <= driver->block_max_linear_blocks;

  BMS2FusionMode selected = BMS2FusionMode::None;
  if (driver->mode == BMS2FusionMode::Warp) {
    if (warp_eligible) selected = BMS2FusionMode::Warp;
  } else if (driver->mode == BMS2FusionMode::Block) {
    if (block_eligible) selected = BMS2FusionMode::Block;
  } else if (driver->mode == BMS2FusionMode::Adaptive) {
    if (warp_eligible && remaining >= 4u) selected = BMS2FusionMode::Warp;
    else if (block_eligible && remaining >= 8u) selected = BMS2FusionMode::Block;
  }
  if (selected == BMS2FusionMode::None) return false;

  if (selected == BMS2FusionMode::Warp) {
    const unsigned int dfs_blocks = static_cast<unsigned int>(std::min<size_t>(
        std::min<unsigned int>(linear_blocks,
                               driver->max_post_blocks_per_linear),
        (remaining + 3u) / 4u));
    if (dfs_blocks == 0u) return false;
    const size_t smem =
        neugn_device_callable_linear_lowp_bf16_guarded_smem_bytes();
    CUDA_CHECK(cudaFuncSetAttribute(
        fusedBMS2XQWarp4x4Kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(smem)));
    fusedBMS2XQWarp4x4Kernel<<<linear_blocks, 256, smem, stream>>>(
        linear, linear_blocks, dfs_blocks, driver->pending);
    CUDA_CHECK(cudaGetLastError());
    const size_t slots = std::min<size_t>(remaining,
        static_cast<size_t>(dfs_blocks) * 4u);
    driver->advance(slots);
    ++driver->warp_callbacks;
  } else {
    const unsigned int post_blocks = static_cast<unsigned int>(std::min<size_t>(
        driver->max_post_blocks_per_linear, (remaining + 7u) / 8u));
    if (post_blocks == 0u) return false;
    const unsigned int total_blocks = fusionScheduledBlocksHost(
        linear_blocks, post_blocks, driver->block_schedule);
    const size_t smem =
        neugn_device_callable_linear_lowp_bf16_guarded_smem_bytes();
    CUDA_CHECK(cudaFuncSetAttribute(
        fusedBMS2XQBlockKernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(smem)));
    fusedBMS2XQBlockKernel<<<total_blocks, 256, smem, stream>>>(
        linear, linear_blocks, driver->pending, post_blocks,
        driver->block_schedule);
    CUDA_CHECK(cudaGetLastError());
    const size_t slots = std::min<size_t>(remaining,
        static_cast<size_t>(post_blocks) * 8u);
    driver->advance(slots);
    ++driver->block_callbacks;
  }
  ++driver->fused_callbacks;
  return true;
}

struct FinishedPriorityCompletion {
  unsigned long long matches = 0ull;
  size_t fused_tasks = 0;
  size_t standalone_tasks = 0;
  double standalone_ms = 0.0;
};

FinishedPriorityCompletion finishPendingPriorityCompletion(
    XQAdaptiveFusionDriver& driver, cudaStream_t stream) {
  FinishedPriorityCompletion out;
  if (!driver.pending.valid()) return out;
  out.fused_tasks = std::min(driver.fused_task_slots_current,
                             driver.pending.task_count);
  const size_t remaining = driver.remainingTaskSlots();
  out.standalone_tasks = remaining;
  if (remaining > 0u) {
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start, stream));
    const int block = 256;
    const int grid = std::max(1, std::min<int>(
        256, static_cast<int>((remaining + 7u) / 8u)));
    persistentPriorityCompletionKernel<<<grid, block, 0, stream>>>(
        driver.pending);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stop, stream));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    out.standalone_ms = static_cast<double>(ms);
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
  } else {
    CUDA_CHECK(cudaStreamSynchronize(stream));
  }
  CUDA_CHECK(cudaMemcpy(&out.matches, driver.pending.match_count,
                        sizeof(unsigned long long), cudaMemcpyDeviceToHost));
  driver.clear();
  return out;
}

struct PreparedXQChunk {
  ChunkResult stats{};
  XQCompletionJob deferred_job{};
  bool has_deferred_job = false;
  size_t neugn_microbatches = 0;
};

void launchBaselineTasksXQ(
    const CrossQueryRuntime& query, const DeviceGraphOwner& data_graph,
    const sigmo::candidates::Candidates::CandidatesDevice& cand,
    size_t task_count, PipelineWorkspace& ws, cudaStream_t stream) {
  CUDA_CHECK(cudaMemsetAsync(ws.pair_done.get(), 0,
                             task_count * sizeof(uint32_t), stream));
  const int block = 256;
  const size_t warps = block / 32u;
  const int grid = static_cast<int>((task_count + warps - 1u) / warps);
  baselineTasksXQKernel<<<grid, block, 0, stream>>>(
      ws.data_ids.get(), ws.task_query_slots.get(), task_count,
      static_cast<uint32_t>(query.query_nodes), query.query_global_begins.get(),
      query.query_adj_masks.get(), data_graph.graph.graph_offsets,
      data_graph.local_adjacency_masks.get(), cand.candidates,
      static_cast<uint32_t>(cand.single_node_size), ws.pair_done.get(),
      ws.match_count.get());
  CUDA_CHECK(cudaGetLastError());
}
