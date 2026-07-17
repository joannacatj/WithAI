#pragma once

// Internal implementation module for BMS2_neugn_fusion.
// Included by BMS2_neugn_fusion.cu inside namespace bms2_neugn.

struct ProbeHostResult {
  HostCrossQueryTasks need_neugn;
  unsigned long long found_matches = 0ull;
  size_t exhausted_tasks = 0;
  size_t need_neugn_tasks = 0;
};

ProbeHostResult runBudgetProbeXQ(
    const HostCrossQueryTasks& host_tasks,
    const CrossQueryRuntime& query,
    const DeviceGraphOwner& data_graph,
    const sigmo::candidates::Candidates::CandidatesDevice& cand,
    uint32_t budget_per_lane,
    PipelineWorkspace& ws,
    cudaStream_t stream) {
  ProbeHostResult out;
  const size_t task_count = host_tasks.data_ids.size();
  if (task_count == 0u) return out;
  ws.data_ids.resize(task_count);
  ws.task_query_slots.resize(task_count);
  ws.pair_done.resize(task_count);
  ws.probe_status.resize(task_count);
  ws.match_count.resize(1);
  CUDA_CHECK(cudaMemcpyAsync(ws.data_ids.get(), host_tasks.data_ids.data(),
                             task_count * sizeof(uint32_t),
                             cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(ws.task_query_slots.get(), host_tasks.query_slots.data(),
                             task_count * sizeof(uint32_t),
                             cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemsetAsync(ws.pair_done.get(), 0,
                             task_count * sizeof(uint32_t), stream));
  CUDA_CHECK(cudaMemsetAsync(ws.match_count.get(), 0,
                             sizeof(unsigned long long), stream));
  const int block = 256;
  const size_t warps = block / 32u;
  const int grid = static_cast<int>((task_count + warps - 1u) / warps);
  probeTasksXQKernel<<<grid, block, 0, stream>>>(
      ws.data_ids.get(), ws.task_query_slots.get(), task_count,
      static_cast<uint32_t>(query.query_nodes), query.query_global_begins.get(),
      query.query_adj_masks.get(), data_graph.graph.graph_offsets,
      data_graph.local_adjacency_masks.get(), cand.candidates,
      static_cast<uint32_t>(cand.single_node_size), budget_per_lane,
      ws.pair_done.get(), ws.probe_status.get(), ws.match_count.get());
  CUDA_CHECK(cudaGetLastError());
  std::vector<uint8_t> status(task_count, kProbeNeedNeuGN);
  CUDA_CHECK(cudaMemcpyAsync(status.data(), ws.probe_status.get(),
                             task_count * sizeof(uint8_t),
                             cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaMemcpyAsync(&out.found_matches, ws.match_count.get(),
                             sizeof(unsigned long long),
                             cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  out.need_neugn.data_ids.reserve(task_count);
  out.need_neugn.query_slots.reserve(task_count);
  for (size_t i = 0; i < task_count; ++i) {
    if (status[i] == kProbeNeedNeuGN) {
      out.need_neugn.data_ids.push_back(host_tasks.data_ids[i]);
      out.need_neugn.query_slots.push_back(host_tasks.query_slots[i]);
    } else if (status[i] == kProbeExhausted) {
      ++out.exhausted_tasks;
    }
  }
  out.need_neugn_tasks = out.need_neugn.data_ids.size();
  return out;
}

PreparedXQChunk prepareCrossQueryTaskChunkFusion(
    const HostCrossQueryTasks& host_tasks, size_t begin_task, size_t end_task,
    const CrossQueryRuntime& query, const DeviceGraphOwner& data_graph,
    const sigmo::candidates::Candidates::CandidatesDevice& cand,
    NeuGNCudaModel* model, egsm_fusion::FusionContext* fusion_ctx,
    const Args& args, PipelineWorkspace& ws, cudaStream_t stream) {
  PreparedXQChunk prepared;
  ChunkResult& result = prepared.stats;
  const size_t task_count = end_task - begin_task;
  if (task_count == 0) return prepared;
  ws.data_ids.resize(task_count);
  ws.task_query_slots.resize(task_count);
  ws.pair_done.resize(task_count);
  ws.match_count.resize(1);
  CUDA_CHECK(cudaMemcpyAsync(ws.data_ids.get(), host_tasks.data_ids.data() + begin_task,
                             task_count * sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(ws.task_query_slots.get(),
                             host_tasks.query_slots.data() + begin_task,
                             task_count * sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemsetAsync(ws.pair_done.get(), 0,
                             task_count * sizeof(uint32_t), stream));
  CUDA_CHECK(cudaMemsetAsync(ws.match_count.get(), 0,
                             sizeof(unsigned long long), stream));

  auto fallback = [&]() {
    result.used_fallback = true;
    CUDA_CHECK(cudaMemsetAsync(ws.pair_done.get(), 0,
                               task_count * sizeof(uint32_t), stream));
    CUDA_CHECK(cudaMemsetAsync(ws.match_count.get(), 0,
                               sizeof(unsigned long long), stream));
    launchBaselineTasksXQ(query, data_graph, cand, task_count, ws, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaMemcpy(&result.matches, ws.match_count.get(),
                          sizeof(unsigned long long), cudaMemcpyDeviceToHost));
  };
  if (model == nullptr) {
    fallback();
    return prepared;
  }

  const int threads = 256;
  ws.counts.resize(task_count);
  countRootXQKernel<<<static_cast<int>((task_count + threads - 1) / threads), threads, 0, stream>>>(
      ws.data_ids.get(), ws.task_query_slots.get(), task_count,
      data_graph.graph.graph_offsets, query.query_global_begins.get(),
      cand.candidates, static_cast<uint32_t>(cand.single_node_size), ws.counts.get());
  CUDA_CHECK(cudaGetLastError());
  unsigned long long prefix_count = exclusiveScanCounts(
      ws.counts, ws.offsets, ws.scan_temp, task_count, stream);
  result.max_frontier = static_cast<size_t>(prefix_count);
  if (prefix_count > args.max_prefixes) {
    if (args.strict_neugn) throw std::runtime_error("Root cross-query frontier exceeds --max-prefixes");
    fallback();
    return prepared;
  }
  if (prefix_count == 0) return prepared;
  ws.prefixes_a.resize(static_cast<size_t>(prefix_count));
  fillRootXQKernel<<<static_cast<int>((task_count + threads - 1) / threads), threads, 0, stream>>>(
      ws.data_ids.get(), ws.task_query_slots.get(), task_count,
      data_graph.graph.graph_offsets, query.query_global_begins.get(),
      cand.candidates, static_cast<uint32_t>(cand.single_node_size),
      ws.offsets.get(), ws.prefixes_a.get());
  CUDA_CHECK(cudaGetLastError());

  PrefixRow* current = ws.prefixes_a.get();
  PrefixRow* next = nullptr;
  const uint32_t effective_depth = std::min<uint32_t>(
      static_cast<uint32_t>(args.neugn_depth),
      static_cast<uint32_t>(query.query_nodes));
  for (uint32_t depth = 1u; depth < effective_depth; ++depth) {
    ws.counts.resize(static_cast<size_t>(prefix_count));
    countNextXQKernel<<<static_cast<int>((prefix_count + threads - 1) / threads), threads, 0, stream>>>(
        current, static_cast<size_t>(prefix_count), depth, ws.data_ids.get(),
        ws.task_query_slots.get(), data_graph.graph.graph_offsets,
        query.query_global_begins.get(), query.query_adj_masks.get(),
        data_graph.local_adjacency_masks.get(), cand.candidates,
        static_cast<uint32_t>(cand.single_node_size), ws.counts.get());
    CUDA_CHECK(cudaGetLastError());
    const unsigned long long candidate_total = exclusiveScanCounts(
        ws.counts, ws.offsets, ws.scan_temp,
        static_cast<size_t>(prefix_count), stream);
    result.max_frontier = std::max(result.max_frontier,
                                   static_cast<size_t>(candidate_total));
    if (candidate_total == 0ull) {
      prefix_count = 0ull;
      break;
    }
    if (candidate_total > args.max_prefixes) {
      if (args.strict_neugn) throw std::runtime_error("Cross-query prefix frontier exceeds --max-prefixes");
      fallback();
      return prepared;
    }
    ws.candidate_ids.resize(static_cast<size_t>(candidate_total));
    ws.candidate_scores.resize(static_cast<size_t>(candidate_total));
    fillCandidateIdsXQKernel<<<static_cast<int>((prefix_count + threads - 1) / threads), threads, 0, stream>>>(
        current, static_cast<size_t>(prefix_count), depth, ws.data_ids.get(),
        ws.task_query_slots.get(), data_graph.graph.graph_offsets,
        query.query_global_begins.get(), query.query_adj_masks.get(),
        data_graph.local_adjacency_masks.get(), cand.candidates,
        static_cast<uint32_t>(cand.single_node_size), ws.offsets.get(),
        ws.candidate_ids.get());
    CUDA_CHECK(cudaGetLastError());

    const size_t token_elems = static_cast<size_t>(prefix_count) * query.token_len;
    ws.tokens.resize(token_elems);
    ws.subnodes.resize(token_elems);
    buildTokensXQKernel<<<static_cast<int>(prefix_count), 128, 0, stream>>>(
        current, static_cast<size_t>(prefix_count), depth, ws.data_ids.get(),
        ws.task_query_slots.get(), data_graph.graph.graph_offsets,
        query.query_paths.get(), query.node2sub.get(), query.query_nodes,
        query.token_len, static_cast<int64_t>(model->vocab_size() - 2),
        static_cast<int64_t>(model->vocab_size() - 1), ws.tokens.get(),
        ws.subnodes.get());
    CUDA_CHECK(cudaGetLastError());
    ws.graph_rows.resize(static_cast<size_t>(prefix_count) * model->hidden_dim());
    buildGraphRowsXQKernel<<<static_cast<int>(prefix_count), 256, 0, stream>>>(
        current, static_cast<size_t>(prefix_count), ws.task_query_slots.get(),
        query.graph_vectors.get(), model->hidden_dim(), ws.graph_rows.get());
    CUDA_CHECK(cudaGetLastError());

    std::vector<unsigned long long> host_offsets(static_cast<size_t>(prefix_count) + 1u);
    std::vector<int> host_row_token_masks(static_cast<size_t>(prefix_count), query.token_len);
    ws.row_token_masks.resize(static_cast<size_t>(prefix_count));
    buildRowTokenMasksXQKernel<<<static_cast<int>((prefix_count + threads - 1) / threads),
                                 threads, 0, stream>>>(
        current, static_cast<size_t>(prefix_count), ws.task_query_slots.get(),
        query.valid_token_lens.get(), ws.row_token_masks.get());
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpyAsync(host_offsets.data(), ws.offsets.get(),
                               host_offsets.size() * sizeof(unsigned long long),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(host_row_token_masks.data(), ws.row_token_masks.get(),
                               host_row_token_masks.size() * sizeof(int),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    cudaEvent_t ev_start = nullptr;
    cudaEvent_t ev_stop = nullptr;
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_stop));
    CUDA_CHECK(cudaEventRecord(ev_start, stream));
    for (size_t row_begin = 0; row_begin < static_cast<size_t>(prefix_count);
         row_begin += args.neugn_batch_rows) {
      const size_t row_end = std::min(
          row_begin + args.neugn_batch_rows, static_cast<size_t>(prefix_count));
      const int batch_rows = static_cast<int>(row_end - row_begin);
      const unsigned long long candidate_begin = host_offsets[row_begin];
      const unsigned long long candidate_end = host_offsets[row_end];
      std::vector<int> token_masks(
          host_row_token_masks.begin() + static_cast<std::ptrdiff_t>(row_begin),
          host_row_token_masks.begin() + static_cast<std::ptrdiff_t>(row_end));
      model->forward_batch_candidates_fusion_from_precomputed_graph_device(
          fusion_ctx,
          ws.graph_rows.get() + row_begin * static_cast<size_t>(model->hidden_dim()),
          query.query_nodes,
          ws.tokens.get() + row_begin * static_cast<size_t>(query.token_len),
          query.token_len,
          ws.subnodes.get() + row_begin * static_cast<size_t>(query.token_len),
          query.token_len, token_masks, batch_rows, ws.offsets.get(),
          ws.candidate_ids.get(), row_begin, candidate_begin, candidate_end,
          ws.candidate_scores.get(), stream);
      ++prepared.neugn_microbatches;
    }
    CUDA_CHECK(cudaEventRecord(ev_stop, stream));
    CUDA_CHECK(cudaEventSynchronize(ev_stop));
    float elapsed = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&elapsed, ev_start, ev_stop));
    result.neugn_ms += static_cast<double>(elapsed);
    CUDA_CHECK(cudaEventDestroy(ev_start));
    CUDA_CHECK(cudaEventDestroy(ev_stop));

    const bool current_is_a = current == ws.prefixes_a.get();
    if (current_is_a) {
      ws.prefixes_b.resize(static_cast<size_t>(candidate_total));
      next = ws.prefixes_b.get();
    } else {
      ws.prefixes_a.resize(static_cast<size_t>(candidate_total));
      next = ws.prefixes_a.get();
    }
    expandSortedKernel<<<static_cast<int>((prefix_count + threads - 1) / threads), threads, 0, stream>>>(
        current, static_cast<size_t>(prefix_count), depth, ws.data_ids.get(),
        data_graph.graph.graph_offsets, ws.offsets.get(), ws.candidate_ids.get(),
        ws.candidate_scores.get(), next);
    CUDA_CHECK(cudaGetLastError());
    current = next;
    prefix_count = candidate_total;
  }
  if (prefix_count == 0ull) return prepared;

  thrust::device_ptr<PrefixRow> first(current);
  thrust::stable_sort(thrust::cuda::par.on(stream), first,
                      first + static_cast<size_t>(prefix_count),
                      PrefixTaskPriorityLess{});
  CUDA_CHECK(cudaGetLastError());
  ws.task_prefix_counts.resize(task_count);
  CUDA_CHECK(cudaMemsetAsync(ws.task_prefix_counts.get(), 0,
                             task_count * sizeof(uint32_t), stream));
  countPrefixesPerTaskKernel<<<static_cast<int>((prefix_count + threads - 1) / threads), threads, 0, stream>>>(
      current, static_cast<size_t>(prefix_count), ws.task_prefix_counts.get());
  CUDA_CHECK(cudaGetLastError());
  std::vector<uint32_t> host_counts(task_count, 0u);
  CUDA_CHECK(cudaMemcpyAsync(host_counts.data(), ws.task_prefix_counts.get(),
                             task_count * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  std::vector<unsigned long long> host_task_offsets(task_count + 1u, 0ull);
  for (size_t task = 0; task < task_count; ++task) {
    host_task_offsets[task + 1u] = host_task_offsets[task] + host_counts[task];
  }
  ws.task_prefix_offsets.resize(host_task_offsets.size());
  ws.completion_task_cursor.resize(1);
  CUDA_CHECK(cudaMemcpyAsync(ws.task_prefix_offsets.get(), host_task_offsets.data(),
                             host_task_offsets.size() * sizeof(unsigned long long),
                             cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemsetAsync(ws.completion_task_cursor.get(), 0,
                             sizeof(uint32_t), stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));

  prepared.deferred_job.prefixes = current;
  prepared.deferred_job.prefix_count = static_cast<size_t>(prefix_count);
  prepared.deferred_job.start_depth = effective_depth;
  prepared.deferred_job.query_nodes = static_cast<uint32_t>(query.query_nodes);
  prepared.deferred_job.task_count = task_count;
  prepared.deferred_job.task_prefix_offsets = ws.task_prefix_offsets.get();
  prepared.deferred_job.data_ids = ws.data_ids.get();
  prepared.deferred_job.task_query_slots = ws.task_query_slots.get();
  prepared.deferred_job.query_global_begins = query.query_global_begins.get();
  prepared.deferred_job.query_adj_masks = query.query_adj_masks.get();
  prepared.deferred_job.data_graph_offsets = data_graph.graph.graph_offsets;
  prepared.deferred_job.data_local_adj = data_graph.local_adjacency_masks.get();
  prepared.deferred_job.candidates = cand.candidates;
  prepared.deferred_job.single_node_size = static_cast<uint32_t>(cand.single_node_size);
  prepared.deferred_job.pair_done = ws.pair_done.get();
  prepared.deferred_job.match_count = ws.match_count.get();
  prepared.deferred_job.task_cursor = ws.completion_task_cursor.get();
  prepared.has_deferred_job = task_count > 0u;
  return prepared;
}

std::vector<std::vector<uint32_t>> buildQueryTaskLists(
    sigmo::isomorphism::mapping::GMCR& gmcr,
    uint32_t num_queries,
    uint32_t num_data_graphs,
    sigmo::cuda_backend::CudaContext& context) {
  auto dev = gmcr.getGMCRDevice();
  std::vector<uint32_t> offsets(num_data_graphs + 1, 0u);
  std::vector<uint32_t> query_ids(dev.total_query_indices, 0u);
  sigmo::cuda_backend::memcpyD2HAsync(offsets.data(), dev.data_graph_offsets,
                                     offsets.size(), context);
  if (!query_ids.empty()) {
    sigmo::cuda_backend::memcpyD2HAsync(query_ids.data(), dev.query_graph_indices,
                                       query_ids.size(), context);
  }
  context.synchronize();

  std::vector<std::vector<uint32_t>> tasks(num_queries);
  for (uint32_t dg = 0; dg < num_data_graphs; ++dg) {
    for (uint32_t idx = offsets[dg]; idx < offsets[dg + 1]; ++idx) {
      const uint32_t q = query_ids[idx];
      if (q < num_queries) tasks[q].push_back(dg);
    }
  }
  return tasks;
}
