#pragma once

// Internal implementation module for BMS2_neugn_fusion.
// Included by BMS2_neugn_fusion.cu inside namespace bms2_neugn.

struct alignas(16) PrefixRow {
  uint64_t visited = 0ull;
  float priority = 0.0f;
  uint32_t task = 0u;
  uint8_t mapping[kMaxQueryNodes];
  uint8_t padding[2];
};
static_assert(sizeof(PrefixRow) == 48, "Unexpected PrefixRow layout");

__device__ __forceinline__ uint64_t validMaskForSize(uint32_t n) {
  return n >= 64u ? ~0ull : ((1ull << n) - 1ull);
}

__device__ __forceinline__ bool candidateContains(
    const sigmo::types::candidates_t* candidates,
    uint32_t single_node_size,
    uint32_t query_global_node,
    uint32_t data_global_node) {
  constexpr uint32_t bits = sizeof(sigmo::types::candidates_t) * 8u;
  const uint32_t word = data_global_node / bits;
  const uint32_t bit = data_global_node % bits;
  return (candidates[static_cast<size_t>(query_global_node) * single_node_size + word] &
          (static_cast<sigmo::types::candidates_t>(1u) << bit)) != 0;
}

__device__ __forceinline__ uint64_t baseCandidateMask(
    const sigmo::types::candidates_t* candidates,
    uint32_t single_node_size,
    uint32_t query_global_node,
    uint32_t data_begin,
    uint32_t data_size) {
  uint64_t mask = 0ull;
  for (uint32_t local = 0; local < data_size; ++local) {
    if (candidateContains(candidates, single_node_size, query_global_node, data_begin + local)) {
      mask |= (1ull << local);
    }
  }
  return mask;
}

__device__ __forceinline__ uint64_t legalCandidateMask(
    const PrefixRow& prefix,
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
  mask &= ~prefix.visited;
  mask &= validMaskForSize(data_size);

  const uint32_t qmask = query_adj_masks[depth];
  for (uint32_t prev = 0; prev < depth; ++prev) {
    const uint8_t mapped_local = prefix.mapping[prev];
    const uint64_t adj = data_local_adj[data_begin + mapped_local];
    if ((qmask >> prev) & 1u) {
      mask &= adj;
    } else {
      mask &= ~adj;
    }
  }
  return mask & validMaskForSize(data_size);
}

__global__ void countRootKernel(
    const uint32_t* data_ids,
    size_t task_count,
    const uint32_t* data_graph_offsets,
    uint32_t query_global_begin,
    const sigmo::types::candidates_t* candidates,
    uint32_t single_node_size,
    unsigned long long* counts) {
  const size_t task = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (task >= task_count) return;
  const uint32_t dg = data_ids[task];
  const uint32_t begin = data_graph_offsets[dg];
  const uint32_t end = data_graph_offsets[dg + 1];
  const uint64_t mask = baseCandidateMask(candidates, single_node_size, query_global_begin, begin, end - begin);
  counts[task] = static_cast<unsigned long long>(__popcll(mask));
}

__global__ void fillRootKernel(
    const uint32_t* data_ids,
    size_t task_count,
    const uint32_t* data_graph_offsets,
    uint32_t query_global_begin,
    const sigmo::types::candidates_t* candidates,
    uint32_t single_node_size,
    const unsigned long long* offsets,
    PrefixRow* out) {
  const size_t task = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (task >= task_count) return;
  const uint32_t dg = data_ids[task];
  const uint32_t begin = data_graph_offsets[dg];
  const uint32_t end = data_graph_offsets[dg + 1];
  uint64_t mask = baseCandidateMask(candidates, single_node_size, query_global_begin, begin, end - begin);
  unsigned long long write = offsets[task];
  while (mask) {
    const uint32_t local = static_cast<uint32_t>(__ffsll(static_cast<long long>(mask)) - 1);
    mask &= (mask - 1ull);
    PrefixRow row{};
    row.task = static_cast<uint32_t>(task);
    row.visited = (1ull << local);
    row.priority = 0.0f;
#pragma unroll
    for (uint32_t i = 0; i < kMaxQueryNodes; ++i) row.mapping[i] = kUnmapped;
    row.mapping[0] = static_cast<uint8_t>(local);
    out[write++] = row;
  }
}

__global__ void countNextKernel(
    const PrefixRow* prefixes,
    size_t prefix_count,
    uint32_t depth,
    const uint32_t* data_ids,
    const uint32_t* data_graph_offsets,
    uint32_t query_global_begin,
    const uint32_t* query_adj_masks,
    const uint64_t* data_local_adj,
    const sigmo::types::candidates_t* candidates,
    uint32_t single_node_size,
    unsigned long long* counts) {
  const size_t row = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= prefix_count) return;
  const PrefixRow prefix = prefixes[row];
  const uint32_t dg = data_ids[prefix.task];
  const uint32_t begin = data_graph_offsets[dg];
  const uint32_t end = data_graph_offsets[dg + 1];
  const uint64_t mask = legalCandidateMask(prefix, depth, query_global_begin, query_adj_masks,
                                           begin, end - begin, data_local_adj,
                                           candidates, single_node_size);
  counts[row] = static_cast<unsigned long long>(__popcll(mask));
}

__global__ void setLastOffsetKernel(unsigned long long* offsets, size_t n, unsigned long long total) {
  if (blockIdx.x == 0 && threadIdx.x == 0) offsets[n] = total;
}

__global__ void fillCandidateIdsKernel(
    const PrefixRow* prefixes,
    size_t prefix_count,
    uint32_t depth,
    const uint32_t* data_ids,
    const uint32_t* data_graph_offsets,
    uint32_t query_global_begin,
    const uint32_t* query_adj_masks,
    const uint64_t* data_local_adj,
    const sigmo::types::candidates_t* candidates,
    uint32_t single_node_size,
    const unsigned long long* offsets,
    uint32_t* candidate_ids) {
  const size_t row = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= prefix_count) return;
  const PrefixRow prefix = prefixes[row];
  const uint32_t dg = data_ids[prefix.task];
  const uint32_t begin = data_graph_offsets[dg];
  const uint32_t end = data_graph_offsets[dg + 1];
  uint64_t mask = legalCandidateMask(prefix, depth, query_global_begin, query_adj_masks,
                                     begin, end - begin, data_local_adj,
                                     candidates, single_node_size);
  unsigned long long write = offsets[row];
  while (mask) {
    const uint32_t local = static_cast<uint32_t>(__ffsll(static_cast<long long>(mask)) - 1);
    mask &= (mask - 1ull);
    candidate_ids[write++] = begin + local;
  }
}

__global__ void buildTokensKernel(
    const PrefixRow* prefixes,
    size_t prefix_count,
    uint32_t depth,
    const uint32_t* data_ids,
    const uint32_t* data_graph_offsets,
    const int* query_path,
    const int* node2sub,
    int query_nodes,
    int token_len,
    int64_t padding_id,
    int64_t sos_id,
    int64_t* tokens,
    int64_t* subnodes) {
  const size_t row = blockIdx.x;
  if (row >= prefix_count) return;
  const PrefixRow prefix = prefixes[row];
  const uint32_t dg = data_ids[prefix.task];
  const uint32_t data_begin = data_graph_offsets[dg];

  for (int pos = threadIdx.x; pos < token_len; pos += blockDim.x) {
    const int qnode = (pos == 0) ? static_cast<int>(depth) : query_path[pos - 1];
    subnodes[row * token_len + pos] =
        (qnode >= 0 && qnode < query_nodes) ? static_cast<int64_t>(node2sub[qnode]) : 0ll;

    int64_t token = padding_id;
    if (pos == 0 || qnode == static_cast<int>(depth)) {
      token = sos_id;
    } else if (qnode >= 0 && qnode < static_cast<int>(depth)) {
      const uint8_t local = prefix.mapping[qnode];
      if (local != kUnmapped) token = static_cast<int64_t>(data_begin + local);
    }
    tokens[row * token_len + pos] = token;
  }
}

__global__ void expandSortedKernel(
    const PrefixRow* in,
    size_t prefix_count,
    uint32_t depth,
    const uint32_t* data_ids,
    const uint32_t* data_graph_offsets,
    const unsigned long long* offsets,
    uint32_t* candidate_ids,
    float* candidate_scores,
    PrefixRow* out) {
  const size_t row = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= prefix_count) return;
  const unsigned long long begin_off = offsets[row];
  const unsigned long long end_off = offsets[row + 1];
  const uint32_t count = static_cast<uint32_t>(end_off - begin_off);

  // Per-prefix candidate counts are at most 64. Sort in place by descending score.
  for (uint32_t i = 0; i < count; ++i) {
    uint32_t best = i;
    float best_score = candidate_scores[begin_off + i];
    for (uint32_t j = i + 1; j < count; ++j) {
      const float score = candidate_scores[begin_off + j];
      if (score > best_score) {
        best = j;
        best_score = score;
      }
    }
    if (best != i) {
      const uint32_t id_tmp = candidate_ids[begin_off + i];
      candidate_ids[begin_off + i] = candidate_ids[begin_off + best];
      candidate_ids[begin_off + best] = id_tmp;
      const float score_tmp = candidate_scores[begin_off + i];
      candidate_scores[begin_off + i] = candidate_scores[begin_off + best];
      candidate_scores[begin_off + best] = score_tmp;
    }
  }

  const PrefixRow parent = in[row];
  const uint32_t dg = data_ids[parent.task];
  const uint32_t data_begin = data_graph_offsets[dg];
  for (uint32_t i = 0; i < count; ++i) {
    PrefixRow child = parent;
    const uint32_t global_v = candidate_ids[begin_off + i];
    const uint32_t local_v = global_v - data_begin;
    child.mapping[depth] = static_cast<uint8_t>(local_v);
    child.visited |= (1ull << local_v);
    child.priority += candidate_scores[begin_off + i];
    out[begin_off + i] = child;
  }
}
