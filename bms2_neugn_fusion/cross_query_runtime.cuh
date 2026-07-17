#pragma once

// Internal implementation module for BMS2_neugn_fusion.
// Included by BMS2_neugn_fusion.cu inside namespace bms2_neugn.

struct CrossQueryRuntime {
  int query_nodes = 0;
  int token_len = 0;
  size_t query_count = 0;
  std::vector<uint32_t> global_query_ids;
  std::vector<int> host_valid_token_lens;
  DeviceBuffer<int> valid_token_lens;
  DeviceBuffer<uint32_t> query_global_begins;
  DeviceBuffer<uint32_t> query_adj_masks;   // [query_count, kMaxQueryNodes]
  DeviceBuffer<int> query_paths;            // [query_count, token_len]
  DeviceBuffer<int> node2sub;               // [query_count, kMaxQueryNodes]
  DeviceBuffer<float> graph_vectors;        // [query_count, hidden_dim]
};

struct HostCrossQueryTasks {
  std::vector<uint32_t> data_ids;
  std::vector<uint32_t> query_slots;
};

CrossQueryRuntime buildCrossQueryRuntime(
    const std::vector<uint32_t>& qids,
    const std::vector<std::unique_ptr<QueryRuntime>>& runtimes,
    NeuGNCudaModel& model,
    cudaStream_t stream) {
  if (qids.empty()) throw std::runtime_error("Empty cross-query batch");
  CrossQueryRuntime out;
  out.query_count = qids.size();
  out.global_query_ids = qids;
  out.query_nodes = runtimes[qids.front()]->query_nodes;
  out.token_len = 0;
  for (uint32_t qid : qids) {
    if (runtimes[qid]->query_nodes != out.query_nodes) {
      throw std::runtime_error("Cross-query batch contains different query vertex counts");
    }
    out.token_len = std::max(out.token_len, runtimes[qid]->token_len);
  }
  out.host_valid_token_lens.resize(qids.size(), 0);

  std::vector<uint32_t> begins(qids.size(), 0u);
  std::vector<uint32_t> adj(qids.size() * kMaxQueryNodes, 0u);
  std::vector<int> paths(qids.size() * static_cast<size_t>(out.token_len), -1);
  std::vector<int> sub(qids.size() * kMaxQueryNodes, 0);
  for (size_t slot = 0; slot < qids.size(); ++slot) {
    const QueryRuntime& rt = *runtimes[qids[slot]];
    if (rt.query_nodes != out.query_nodes || rt.token_len > out.token_len) {
      throw std::runtime_error("Cross-query batch contains incompatible runtime shapes");
    }
    out.host_valid_token_lens[slot] = rt.token_len;
    begins[slot] = rt.query_global_begin;
    std::copy(rt.host_adj_masks.begin(), rt.host_adj_masks.end(),
              adj.begin() + static_cast<std::ptrdiff_t>(slot * kMaxQueryNodes));
    std::copy(rt.host_query_path.begin(), rt.host_query_path.end(),
              paths.begin() + static_cast<std::ptrdiff_t>(slot * out.token_len));
    std::copy(rt.host_node2sub.begin(), rt.host_node2sub.end(),
              sub.begin() + static_cast<std::ptrdiff_t>(slot * kMaxQueryNodes));
  }

  out.valid_token_lens.resize(out.host_valid_token_lens.size());
  out.query_global_begins.resize(begins.size());
  out.query_adj_masks.resize(adj.size());
  out.query_paths.resize(paths.size());
  out.node2sub.resize(sub.size());
  out.graph_vectors.resize(qids.size() * static_cast<size_t>(model.hidden_dim()));
  CUDA_CHECK(cudaMemcpyAsync(out.valid_token_lens.get(), out.host_valid_token_lens.data(),
                             out.host_valid_token_lens.size() * sizeof(int),
                             cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(out.query_global_begins.get(), begins.data(),
                             begins.size() * sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(out.query_adj_masks.get(), adj.data(),
                             adj.size() * sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(out.query_paths.get(), paths.data(),
                             paths.size() * sizeof(int), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(out.node2sub.get(), sub.data(),
                             sub.size() * sizeof(int), cudaMemcpyHostToDevice, stream));
  for (size_t slot = 0; slot < qids.size(); ++slot) {
    CUDA_CHECK(cudaMemcpyAsync(
        out.graph_vectors.get() + slot * static_cast<size_t>(model.hidden_dim()),
        runtimes[qids[slot]]->graph_vector.get(),
        static_cast<size_t>(model.hidden_dim()) * sizeof(float),
        cudaMemcpyDeviceToDevice, stream));
  }
  CUDA_CHECK(cudaStreamSynchronize(stream));
  return out;
}


CrossQueryRuntime buildProbeCrossQueryRuntime(
    const std::vector<uint32_t>& qids,
    const std::vector<std::unique_ptr<QueryRuntime>>& runtimes,
    cudaStream_t stream) {
  if (qids.empty()) throw std::runtime_error("Empty probe cross-query batch");
  CrossQueryRuntime out;
  out.query_count = qids.size();
  out.global_query_ids = qids;
  out.query_nodes = runtimes[qids.front()]->query_nodes;
  std::vector<uint32_t> begins(qids.size(), 0u);
  std::vector<uint32_t> adj(qids.size() * kMaxQueryNodes, 0u);
  for (size_t slot = 0; slot < qids.size(); ++slot) {
    const QueryRuntime& rt = *runtimes[qids[slot]];
    if (rt.query_nodes != out.query_nodes) {
      throw std::runtime_error("Probe batch contains different query sizes");
    }
    begins[slot] = rt.query_global_begin;
    std::copy(rt.host_adj_masks.begin(), rt.host_adj_masks.end(),
              adj.begin() + static_cast<std::ptrdiff_t>(slot * kMaxQueryNodes));
  }
  out.query_global_begins.resize(begins.size());
  out.query_adj_masks.resize(adj.size());
  CUDA_CHECK(cudaMemcpyAsync(out.query_global_begins.get(), begins.data(),
                             begins.size() * sizeof(uint32_t),
                             cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(out.query_adj_masks.get(), adj.data(),
                             adj.size() * sizeof(uint32_t),
                             cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  return out;
}

HostCrossQueryTasks buildRoundRobinCrossQueryTasks(
    const std::vector<uint32_t>& qids,
    const std::vector<std::vector<uint32_t>>& task_lists) {
  HostCrossQueryTasks out;
  std::vector<size_t> cursor(qids.size(), 0);
  size_t remaining = 0;
  for (uint32_t qid : qids) remaining += task_lists[qid].size();
  out.data_ids.reserve(remaining);
  out.query_slots.reserve(remaining);
  while (remaining > 0) {
    for (size_t slot = 0; slot < qids.size(); ++slot) {
      const auto& tasks = task_lists[qids[slot]];
      if (cursor[slot] >= tasks.size()) continue;
      out.data_ids.push_back(tasks[cursor[slot]++]);
      out.query_slots.push_back(static_cast<uint32_t>(slot));
      --remaining;
    }
  }
  return out;
}

__device__ __forceinline__ const uint32_t* xqAdjMasks(
    const uint32_t* all_masks, uint32_t query_slot) {
  return all_masks + static_cast<size_t>(query_slot) * kMaxQueryNodes;
}

__global__ void countRootXQKernel(
    const uint32_t* data_ids, const uint32_t* task_query_slots, size_t task_count,
    const uint32_t* data_graph_offsets, const uint32_t* query_global_begins,
    const sigmo::types::candidates_t* candidates, uint32_t single_node_size,
    unsigned long long* counts) {
  const size_t task = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (task >= task_count) return;
  const uint32_t qslot = task_query_slots[task];
  const uint32_t dg = data_ids[task];
  const uint32_t begin = data_graph_offsets[dg];
  const uint32_t end = data_graph_offsets[dg + 1];
  const uint64_t mask = baseCandidateMask(
      candidates, single_node_size, query_global_begins[qslot], begin, end - begin);
  counts[task] = static_cast<unsigned long long>(__popcll(mask));
}

__global__ void fillRootXQKernel(
    const uint32_t* data_ids, const uint32_t* task_query_slots, size_t task_count,
    const uint32_t* data_graph_offsets, const uint32_t* query_global_begins,
    const sigmo::types::candidates_t* candidates, uint32_t single_node_size,
    const unsigned long long* offsets, PrefixRow* out) {
  const size_t task = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (task >= task_count) return;
  const uint32_t qslot = task_query_slots[task];
  const uint32_t dg = data_ids[task];
  const uint32_t begin = data_graph_offsets[dg];
  const uint32_t end = data_graph_offsets[dg + 1];
  uint64_t mask = baseCandidateMask(
      candidates, single_node_size, query_global_begins[qslot], begin, end - begin);
  unsigned long long write = offsets[task];
  while (mask) {
    const uint32_t local = static_cast<uint32_t>(__ffsll(static_cast<long long>(mask)) - 1);
    mask &= mask - 1ull;
    PrefixRow row{};
    row.task = static_cast<uint32_t>(task);
    row.visited = 1ull << local;
    row.priority = 0.0f;
#pragma unroll
    for (uint32_t i = 0; i < kMaxQueryNodes; ++i) row.mapping[i] = kUnmapped;
    row.mapping[0] = static_cast<uint8_t>(local);
    out[write++] = row;
  }
}

__global__ void countNextXQKernel(
    const PrefixRow* prefixes, size_t prefix_count, uint32_t depth,
    const uint32_t* data_ids, const uint32_t* task_query_slots,
    const uint32_t* data_graph_offsets, const uint32_t* query_global_begins,
    const uint32_t* query_adj_masks, const uint64_t* data_local_adj,
    const sigmo::types::candidates_t* candidates, uint32_t single_node_size,
    unsigned long long* counts) {
  const size_t row = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= prefix_count) return;
  const PrefixRow prefix = prefixes[row];
  const uint32_t qslot = task_query_slots[prefix.task];
  const uint32_t dg = data_ids[prefix.task];
  const uint32_t begin = data_graph_offsets[dg];
  const uint32_t end = data_graph_offsets[dg + 1];
  const uint64_t mask = legalCandidateMask(
      prefix, depth, query_global_begins[qslot], xqAdjMasks(query_adj_masks, qslot),
      begin, end - begin, data_local_adj, candidates, single_node_size);
  counts[row] = static_cast<unsigned long long>(__popcll(mask));
}

__global__ void fillCandidateIdsXQKernel(
    const PrefixRow* prefixes, size_t prefix_count, uint32_t depth,
    const uint32_t* data_ids, const uint32_t* task_query_slots,
    const uint32_t* data_graph_offsets, const uint32_t* query_global_begins,
    const uint32_t* query_adj_masks, const uint64_t* data_local_adj,
    const sigmo::types::candidates_t* candidates, uint32_t single_node_size,
    const unsigned long long* offsets, uint32_t* candidate_ids) {
  const size_t row = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= prefix_count) return;
  const PrefixRow prefix = prefixes[row];
  const uint32_t qslot = task_query_slots[prefix.task];
  const uint32_t dg = data_ids[prefix.task];
  const uint32_t begin = data_graph_offsets[dg];
  const uint32_t end = data_graph_offsets[dg + 1];
  uint64_t mask = legalCandidateMask(
      prefix, depth, query_global_begins[qslot], xqAdjMasks(query_adj_masks, qslot),
      begin, end - begin, data_local_adj, candidates, single_node_size);
  unsigned long long write = offsets[row];
  while (mask) {
    const uint32_t local = static_cast<uint32_t>(__ffsll(static_cast<long long>(mask)) - 1);
    mask &= mask - 1ull;
    candidate_ids[write++] = begin + local;
  }
}

__global__ void buildTokensXQKernel(
    const PrefixRow* prefixes, size_t prefix_count, uint32_t depth,
    const uint32_t* data_ids, const uint32_t* task_query_slots,
    const uint32_t* data_graph_offsets, const int* query_paths,
    const int* node2sub, int query_nodes, int token_len,
    int64_t padding_id, int64_t sos_id, int64_t* tokens, int64_t* subnodes) {
  const size_t row = blockIdx.x;
  if (row >= prefix_count) return;
  const PrefixRow prefix = prefixes[row];
  const uint32_t qslot = task_query_slots[prefix.task];
  const uint32_t dg = data_ids[prefix.task];
  const uint32_t data_begin = data_graph_offsets[dg];
  const int* path = query_paths + static_cast<size_t>(qslot) * token_len;
  const int* submap = node2sub + static_cast<size_t>(qslot) * kMaxQueryNodes;
  for (int pos = threadIdx.x; pos < token_len; pos += blockDim.x) {
    const int qnode = pos == 0 ? static_cast<int>(depth) : path[pos - 1];
    subnodes[row * token_len + pos] =
        (qnode >= 0 && qnode < query_nodes) ? static_cast<int64_t>(submap[qnode]) : 0ll;
    int64_t token = padding_id;
    if (pos == 0 || qnode == static_cast<int>(depth)) token = sos_id;
    else if (qnode >= 0 && qnode < static_cast<int>(depth)) {
      const uint8_t local = prefix.mapping[qnode];
      if (local != kUnmapped) token = static_cast<int64_t>(data_begin + local);
    }
    tokens[row * token_len + pos] = token;
  }
}

__global__ void buildGraphRowsXQKernel(
    const PrefixRow* prefixes, size_t prefix_count,
    const uint32_t* task_query_slots, const float* query_graph_vectors,
    int hidden_dim, float* graph_rows) {
  const size_t row = blockIdx.x;
  if (row >= prefix_count) return;
  const uint32_t qslot = task_query_slots[prefixes[row].task];
  const float* src = query_graph_vectors + static_cast<size_t>(qslot) * hidden_dim;
  float* dst = graph_rows + row * static_cast<size_t>(hidden_dim);
  for (int i = threadIdx.x; i < hidden_dim; i += blockDim.x) dst[i] = src[i];
}

__global__ void buildRowTokenMasksXQKernel(
    const PrefixRow* prefixes, size_t prefix_count,
    const uint32_t* task_query_slots, const int* valid_token_lens,
    int* row_token_masks) {
  const size_t row = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= prefix_count) return;
  const uint32_t qslot = task_query_slots[prefixes[row].task];
  row_token_masks[row] = valid_token_lens[qslot];
}

__global__ void baselineTasksXQKernel(
    const uint32_t* data_ids, const uint32_t* task_query_slots, size_t task_count,
    uint32_t query_nodes, const uint32_t* query_global_begins,
    const uint32_t* query_adj_masks, const uint32_t* data_graph_offsets,
    const uint64_t* data_local_adj, const sigmo::types::candidates_t* candidates,
    uint32_t single_node_size, uint32_t* pair_done,
    unsigned long long* match_count) {
  const uint32_t lane = threadIdx.x & 31u;
  const size_t warp_in_block = threadIdx.x >> 5u;
  const size_t warps_per_block = blockDim.x >> 5u;
  const size_t task = static_cast<size_t>(blockIdx.x) * warps_per_block + warp_in_block;
  if (task >= task_count) return;
  const uint32_t qslot = task_query_slots[task];
  const uint32_t qbegin = query_global_begins[qslot];
  const uint32_t* qadj = xqAdjMasks(query_adj_masks, qslot);
  const uint32_t dg = data_ids[task];
  const uint32_t data_begin = data_graph_offsets[dg];
  const uint32_t data_size = data_graph_offsets[dg + 1] - data_begin;
  const uint64_t root_mask = baseCandidateMask(
      candidates, single_node_size, qbegin, data_begin, data_size);
  const uint32_t root_count = static_cast<uint32_t>(__popcll(root_mask));
  for (uint32_t rank = lane; rank < root_count; rank += kWarpSize) {
    if (pairDone(pair_done, static_cast<uint32_t>(task))) break;
    uint64_t tmp = root_mask;
    uint32_t local = 0;
    for (uint32_t i = 0; i <= rank; ++i) {
      local = static_cast<uint32_t>(__ffsll(static_cast<long long>(tmp)) - 1);
      tmp &= tmp - 1ull;
    }
    uint8_t mapping[kMaxQueryNodes];
#pragma unroll
    for (uint32_t i = 0; i < kMaxQueryNodes; ++i) mapping[i] = kUnmapped;
    mapping[0] = static_cast<uint8_t>(local);
    bool found = query_nodes == 1u;
    if (!found) {
      found = dfsFromChosenCandidate(
          mapping, 1ull << local, 0u, query_nodes, qbegin, qadj,
          data_begin, data_size, data_local_adj, candidates, single_node_size,
          pair_done, static_cast<uint32_t>(task));
    }
    if (found) {
      commitPair(pair_done, static_cast<uint32_t>(task), match_count);
      break;
    }
  }
}
