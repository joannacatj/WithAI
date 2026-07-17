#pragma once

// Internal implementation module for BMS2_neugn_fusion.
// Included by BMS2_neugn_fusion.cu inside namespace bms2_neugn.

__device__ __forceinline__ bool pairDone(const uint32_t* pair_done, uint32_t task) {
  return atomicAdd(const_cast<uint32_t*>(&pair_done[task]), 0u) != 0u;
}

__device__ __forceinline__ bool commitPair(uint32_t* pair_done, uint32_t task,
                                           unsigned long long* match_count) {
  if (atomicCAS(&pair_done[task], 0u, 1u) == 0u) {
    atomicAdd(match_count, 1ull);
    return true;
  }
  return false;
}

struct DFSFrame {
  uint8_t depth;
  uint64_t remaining;
};

__device__ __forceinline__ uint64_t legalMaskFromMapping(
    const uint8_t* mapping,
    uint64_t visited,
    uint32_t depth,
    uint32_t query_global_begin,
    const uint32_t* query_adj_masks,
    uint32_t data_begin,
    uint32_t data_size,
    const uint64_t* data_local_adj,
    const sigmo::types::candidates_t* candidates,
    uint32_t single_node_size) {
  uint64_t mask = baseCandidateMask(candidates, single_node_size,
                                    query_global_begin + depth,
                                    data_begin, data_size);
  mask &= ~visited;
  mask &= validMaskForSize(data_size);
  const uint32_t qmask = query_adj_masks[depth];
  for (uint32_t prev = 0; prev < depth; ++prev) {
    const uint64_t adj = data_local_adj[data_begin + mapping[prev]];
    mask &= ((qmask >> prev) & 1u) ? adj : ~adj;
  }
  return mask & validMaskForSize(data_size);
}

__device__ bool dfsFromChosenCandidate(
    uint8_t* mapping,
    uint64_t visited,
    uint32_t chosen_depth,
    uint32_t query_nodes,
    uint32_t query_global_begin,
    const uint32_t* query_adj_masks,
    uint32_t data_begin,
    uint32_t data_size,
    const uint64_t* data_local_adj,
    const sigmo::types::candidates_t* candidates,
    uint32_t single_node_size,
    const uint32_t* pair_done,
    uint32_t task) {
  if (chosen_depth + 1u >= query_nodes) return true;

  DFSFrame stack[kMaxQueryNodes];
  uint32_t top = 0;
  const uint32_t first_depth = chosen_depth + 1u;
  stack[top++] = DFSFrame{
      static_cast<uint8_t>(first_depth),
      legalMaskFromMapping(mapping, visited, first_depth, query_global_begin,
                           query_adj_masks, data_begin, data_size,
                           data_local_adj, candidates, single_node_size)};

  while (top > 0) {
    if (pairDone(pair_done, task)) return false;
    DFSFrame& frame = stack[top - 1];
    const uint32_t depth = frame.depth;
    if (frame.remaining == 0ull) {
      --top;
      if (depth > first_depth) {
        const uint32_t prev_depth = depth - 1u;
        visited &= ~(1ull << mapping[prev_depth]);
        mapping[prev_depth] = kUnmapped;
      }
      continue;
    }

    const uint32_t local = static_cast<uint32_t>(__ffsll(static_cast<long long>(frame.remaining)) - 1);
    frame.remaining &= (frame.remaining - 1ull);
    mapping[depth] = static_cast<uint8_t>(local);
    visited |= (1ull << local);

    if (depth + 1u == query_nodes) return true;

    const uint32_t next_depth = depth + 1u;
    stack[top++] = DFSFrame{
        static_cast<uint8_t>(next_depth),
        legalMaskFromMapping(mapping, visited, next_depth, query_global_begin,
                             query_adj_masks, data_begin, data_size,
                             data_local_adj, candidates, single_node_size)};
  }
  return false;
}


enum class ProbeBranchResult : uint8_t {
  Exhausted = 0,
  Found = 1,
  BudgetExceeded = 2
};

enum : uint8_t {
  kProbeExhausted = 0u,
  kProbeFound = 1u,
  kProbeNeedNeuGN = 2u
};

__device__ ProbeBranchResult dfsProbeFromChosenCandidate(
    uint8_t* mapping,
    uint64_t visited,
    uint32_t chosen_depth,
    uint32_t query_nodes,
    uint32_t query_global_begin,
    const uint32_t* query_adj_masks,
    uint32_t data_begin,
    uint32_t data_size,
    const uint64_t* data_local_adj,
    const sigmo::types::candidates_t* candidates,
    uint32_t single_node_size,
    const uint32_t* pair_done,
    uint32_t task,
    uint32_t budget) {
  if (chosen_depth + 1u >= query_nodes) return ProbeBranchResult::Found;

  DFSFrame stack[kMaxQueryNodes];
  uint32_t top = 0;
  const uint32_t first_depth = chosen_depth + 1u;
  stack[top++] = DFSFrame{
      static_cast<uint8_t>(first_depth),
      legalMaskFromMapping(mapping, visited, first_depth, query_global_begin,
                           query_adj_masks, data_begin, data_size,
                           data_local_adj, candidates, single_node_size)};

  while (top > 0) {
    if (pairDone(pair_done, task)) return ProbeBranchResult::Exhausted;
    DFSFrame& frame = stack[top - 1];
    const uint32_t depth = frame.depth;
    if (frame.remaining == 0ull) {
      --top;
      if (depth > first_depth) {
        const uint32_t prev_depth = depth - 1u;
        visited &= ~(1ull << mapping[prev_depth]);
        mapping[prev_depth] = kUnmapped;
      }
      continue;
    }
    if (budget == 0u) return ProbeBranchResult::BudgetExceeded;
    --budget;

    const uint32_t local = static_cast<uint32_t>(
        __ffsll(static_cast<long long>(frame.remaining)) - 1);
    frame.remaining &= frame.remaining - 1ull;
    mapping[depth] = static_cast<uint8_t>(local);
    visited |= 1ull << local;
    if (depth + 1u == query_nodes) return ProbeBranchResult::Found;

    const uint32_t next_depth = depth + 1u;
    stack[top++] = DFSFrame{
        static_cast<uint8_t>(next_depth),
        legalMaskFromMapping(mapping, visited, next_depth, query_global_begin,
                             query_adj_masks, data_begin, data_size,
                             data_local_adj, candidates, single_node_size)};
  }
  return ProbeBranchResult::Exhausted;
}

__global__ void probeTasksXQKernel(
    const uint32_t* data_ids,
    const uint32_t* task_query_slots,
    size_t task_count,
    uint32_t query_nodes,
    const uint32_t* query_global_begins,
    const uint32_t* query_adj_masks,
    const uint32_t* data_graph_offsets,
    const uint64_t* data_local_adj,
    const sigmo::types::candidates_t* candidates,
    uint32_t single_node_size,
    uint32_t budget_per_lane,
    uint32_t* pair_done,
    uint8_t* task_status,
    unsigned long long* match_count) {
  const uint32_t lane = threadIdx.x & 31u;
  const size_t warp_in_block = threadIdx.x >> 5u;
  const size_t warps_per_block = blockDim.x >> 5u;
  const size_t task_index = static_cast<size_t>(blockIdx.x) * warps_per_block + warp_in_block;
  if (task_index >= task_count) return;
  const uint32_t task = static_cast<uint32_t>(task_index);
  const uint32_t qslot = task_query_slots[task];
  const uint32_t qbegin = query_global_begins[qslot];
  const uint32_t* qadj = query_adj_masks + static_cast<size_t>(qslot) * kMaxQueryNodes;
  const uint32_t dg = data_ids[task];
  const uint32_t data_begin = data_graph_offsets[dg];
  const uint32_t data_size = data_graph_offsets[dg + 1u] - data_begin;
  const uint64_t root_mask = baseCandidateMask(
      candidates, single_node_size, qbegin, data_begin, data_size);
  const uint32_t root_count = static_cast<uint32_t>(__popcll(root_mask));

  bool lane_found = false;
  bool lane_budget = false;
  for (uint32_t rank = lane; rank < root_count && !lane_found && !lane_budget;
       rank += kWarpSize) {
    if (pairDone(pair_done, task)) break;
    uint64_t tmp = root_mask;
    uint32_t local = 0u;
    for (uint32_t i = 0; i <= rank; ++i) {
      local = static_cast<uint32_t>(__ffsll(static_cast<long long>(tmp)) - 1);
      tmp &= tmp - 1ull;
    }
    uint8_t mapping[kMaxQueryNodes];
#pragma unroll
    for (uint32_t i = 0; i < kMaxQueryNodes; ++i) mapping[i] = kUnmapped;
    mapping[0] = static_cast<uint8_t>(local);
    const ProbeBranchResult result = dfsProbeFromChosenCandidate(
        mapping, 1ull << local, 0u, query_nodes, qbegin, qadj,
        data_begin, data_size, data_local_adj, candidates, single_node_size,
        pair_done, task, budget_per_lane);
    lane_found = result == ProbeBranchResult::Found;
    lane_budget = result == ProbeBranchResult::BudgetExceeded;
    if (lane_found) commitPair(pair_done, task, match_count);
  }

  const unsigned int active = __activemask();
  const bool found = __any_sync(active, lane_found || pairDone(pair_done, task));
  const bool budget = __any_sync(active, lane_budget);
  if (lane == 0u) {
    task_status[task] = found ? kProbeFound : (budget ? kProbeNeedNeuGN : kProbeExhausted);
  }
}

__global__ void completionKernel(
    const PrefixRow* prefixes,
    size_t prefix_count,
    uint32_t start_depth,
    uint32_t query_nodes,
    uint32_t query_global_begin,
    const uint32_t* query_adj_masks,
    const uint32_t* data_ids,
    const uint32_t* data_graph_offsets,
    const uint64_t* data_local_adj,
    const sigmo::types::candidates_t* candidates,
    uint32_t single_node_size,
    uint32_t* pair_done,
    unsigned long long* match_count) {
  const uint32_t lane = threadIdx.x & 31u;
  const size_t warp_in_block = threadIdx.x >> 5u;
  const size_t warps_per_block = blockDim.x >> 5u;
  const size_t row = static_cast<size_t>(blockIdx.x) * warps_per_block + warp_in_block;
  if (row >= prefix_count) return;

  const PrefixRow prefix = prefixes[row];
  const uint32_t task = prefix.task;
  if (pairDone(pair_done, task)) return;

  if (start_depth >= query_nodes) {
    if (lane == 0) commitPair(pair_done, task, match_count);
    return;
  }

  const uint32_t dg = data_ids[task];
  const uint32_t data_begin = data_graph_offsets[dg];
  const uint32_t data_size = data_graph_offsets[dg + 1] - data_begin;
  const uint64_t root_mask = legalCandidateMask(prefix, start_depth, query_global_begin,
                                                query_adj_masks, data_begin, data_size,
                                                data_local_adj, candidates, single_node_size);
  const uint32_t root_count = static_cast<uint32_t>(__popcll(root_mask));

  for (uint32_t rank = lane; rank < root_count; rank += kWarpSize) {
    if (pairDone(pair_done, task)) break;
    uint64_t tmp = root_mask;
    uint32_t local = 0;
    for (uint32_t i = 0; i <= rank; ++i) {
      local = static_cast<uint32_t>(__ffsll(static_cast<long long>(tmp)) - 1);
      tmp &= (tmp - 1ull);
    }

    uint8_t mapping[kMaxQueryNodes];
#pragma unroll
    for (uint32_t i = 0; i < kMaxQueryNodes; ++i) mapping[i] = prefix.mapping[i];
    mapping[start_depth] = static_cast<uint8_t>(local);
    uint64_t visited = prefix.visited | (1ull << local);

    if (dfsFromChosenCandidate(mapping, visited, start_depth, query_nodes,
                               query_global_begin, query_adj_masks,
                               data_begin, data_size, data_local_adj,
                               candidates, single_node_size,
                               pair_done, task)) {
      commitPair(pair_done, task, match_count);
      break;
    }
  }
}


struct BMS2CompletionJob {
  const PrefixRow* prefixes = nullptr;
  size_t prefix_count = 0;
  uint32_t start_depth = 0;
  uint32_t query_nodes = 0;
  uint32_t query_global_begin = 0;
  const uint32_t* query_adj_masks = nullptr;
  const uint32_t* data_ids = nullptr;
  const uint32_t* data_graph_offsets = nullptr;
  const uint64_t* data_local_adj = nullptr;
  const sigmo::types::candidates_t* candidates = nullptr;
  uint32_t single_node_size = 0;
  uint32_t* pair_done = nullptr;
  unsigned long long* match_count = nullptr;
  size_t scheduled_rows = 0;

  bool valid() const {
    return prefixes != nullptr && prefix_count > 0 && query_adj_masks != nullptr &&
           data_ids != nullptr && data_graph_offsets != nullptr && data_local_adj != nullptr &&
           candidates != nullptr && pair_done != nullptr && match_count != nullptr;
  }

  size_t remaining_rows() const {
    return scheduled_rows < prefix_count ? prefix_count - scheduled_rows : 0;
  }
};

__device__ __forceinline__ void completionWarpForRow(
    const BMS2CompletionJob& job,
    size_t row,
    uint32_t lane) {
  if (row >= job.prefix_count) return;
  const PrefixRow prefix = job.prefixes[row];
  const uint32_t task = prefix.task;
  if (pairDone(job.pair_done, task)) return;

  if (job.start_depth >= job.query_nodes) {
    if (lane == 0u) commitPair(job.pair_done, task, job.match_count);
    return;
  }

  const uint32_t dg = job.data_ids[task];
  const uint32_t data_begin = job.data_graph_offsets[dg];
  const uint32_t data_size = job.data_graph_offsets[dg + 1] - data_begin;
  const uint64_t root_mask = legalCandidateMask(
      prefix, job.start_depth, job.query_global_begin,
      job.query_adj_masks, data_begin, data_size,
      job.data_local_adj, job.candidates, job.single_node_size);
  const uint32_t root_count = static_cast<uint32_t>(__popcll(root_mask));

  for (uint32_t rank = lane; rank < root_count; rank += kWarpSize) {
    if (pairDone(job.pair_done, task)) break;
    uint64_t tmp = root_mask;
    uint32_t local = 0;
    for (uint32_t i = 0; i <= rank; ++i) {
      local = static_cast<uint32_t>(__ffsll(static_cast<long long>(tmp)) - 1);
      tmp &= (tmp - 1ull);
    }

    uint8_t mapping[kMaxQueryNodes];
#pragma unroll
    for (uint32_t i = 0; i < kMaxQueryNodes; ++i) mapping[i] = prefix.mapping[i];
    mapping[job.start_depth] = static_cast<uint8_t>(local);
    const uint64_t visited = prefix.visited | (1ull << local);

    if (dfsFromChosenCandidate(
            mapping, visited, job.start_depth, job.query_nodes,
            job.query_global_begin, job.query_adj_masks,
            data_begin, data_size, job.data_local_adj,
            job.candidates, job.single_node_size,
            job.pair_done, task)) {
      commitPair(job.pair_done, task, job.match_count);
      break;
    }
  }
}
