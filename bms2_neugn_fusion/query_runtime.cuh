#pragma once

// Internal implementation module for BMS2_neugn_fusion.
// Included by BMS2_neugn_fusion.cu inside namespace bms2_neugn.

struct QueryRuntime {
  uint32_t query_global_begin = 0u;
  int query_nodes = 0;
  int token_len = 0;
  int edge_stride = 0;
  int undirected_edges = 0;
  std::vector<int> token_mask;
  std::vector<int> host_query_path;
  std::vector<int> host_node2sub;
  std::vector<uint32_t> host_adj_masks;
  DeviceBuffer<int64_t> edge_src;
  DeviceBuffer<int64_t> edge_dst;
  DeviceBuffer<int64_t> feat_id;
  DeviceBuffer<int> query_path;
  DeviceBuffer<int> node2sub;
  DeviceBuffer<uint32_t> adj_masks;
  DeviceBuffer<float> graph_vector;
};

QueryRuntime buildBaselineQueryRuntime(const sigmo::CSRGraph& query,
                                       uint32_t query_global_begin,
                                       cudaStream_t stream) {
  QueryRuntime rt;
  rt.query_global_begin = query_global_begin;
  rt.query_nodes = static_cast<int>(query.getNumNodes());
  if (rt.query_nodes <= 0 || rt.query_nodes > static_cast<int>(kMaxQueryNodes)) {
    throw std::runtime_error("Query size must be in [1, 30]");
  }

  std::vector<uint32_t> adj_masks(rt.query_nodes, 0u);
  for (int u = 0; u < rt.query_nodes; ++u) {
    uint32_t mask = 0u;
    for (uint32_t off = query.getRowOffsets()[u];
         off < query.getRowOffsets()[u + 1]; ++off) {
      const uint32_t v = query.getColumnIndices()[off];
      if (v < static_cast<uint32_t>(u)) mask |= (1u << v);
    }
    adj_masks[u] = mask;
  }

  rt.host_adj_masks = adj_masks;
  rt.adj_masks.resize(adj_masks.size());
  CUDA_CHECK(cudaMemcpyAsync(rt.adj_masks.get(), adj_masks.data(),
                             adj_masks.size() * sizeof(uint32_t),
                             cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  return rt;
}

QueryRuntime buildQueryRuntime(const sigmo::CSRGraph& query,
                               uint32_t query_global_begin,
                               NeuGNCudaModel& model,
                               cudaStream_t stream) {
  QueryRuntime rt;
  rt.query_global_begin = query_global_begin;
  rt.query_nodes = static_cast<int>(query.getNumNodes());
  if (rt.query_nodes <= 0 || rt.query_nodes > static_cast<int>(kMaxQueryNodes)) {
    throw std::runtime_error("Query size must be in [1, 30]");
  }

  const std::vector<int> path = buildSemiEulerianQueryPath(query);
  rt.token_len = 1 + static_cast<int>(path.size());
  rt.undirected_edges = static_cast<int>(query.getRowOffsets()[rt.query_nodes] / 2u);
  rt.edge_stride = rt.undirected_edges + rt.query_nodes;

  const int sub_vocab = model.subnode_vocab_size();
  const int effective_sub_vocab = sub_vocab > 0 ? sub_vocab : rt.query_nodes;
  if (effective_sub_vocab < rt.query_nodes) {
    throw std::runtime_error("NeuGN subnode vocabulary is smaller than the query");
  }
  const int pos_vocab = model.position_vocab_size();
  if (pos_vocab > 0 && rt.token_len + 1 > pos_vocab) {
    throw std::runtime_error("NeuGN position vocabulary is smaller than this query token sequence");
  }

  std::vector<int> node2sub(rt.query_nodes, 0);
  std::vector<unsigned char> assigned(rt.query_nodes, 0);
  const int node_offset = positiveMod(envIntOrDefault("NEUGN_NODE_POS_OFFSET", 0), effective_sub_vocab);
  int rank = 0;
  for (int u : path) {
    if (u < 0 || u >= rt.query_nodes || assigned[u]) continue;
    node2sub[u] = positiveMod(rank + node_offset, effective_sub_vocab);
    assigned[u] = 1;
    ++rank;
  }
  for (int u = 0; u < rt.query_nodes; ++u) {
    if (!assigned[u]) node2sub[u] = positiveMod(rank++ + node_offset, effective_sub_vocab);
  }

  std::vector<int64_t> edge_src(rt.edge_stride), edge_dst(rt.edge_stride);
  int edge_idx = 0;
  // Match the existing EGSM NeuGN input-builder semantics exactly: consume the
  // first E directed CSR entries, where E is the undirected edge count, then append self loops.
  for (int u = 0; u < rt.query_nodes && edge_idx < rt.undirected_edges; ++u) {
    for (uint32_t off = query.getRowOffsets()[u];
         off < query.getRowOffsets()[u + 1] && edge_idx < rt.undirected_edges; ++off) {
      edge_src[edge_idx] = u;
      edge_dst[edge_idx] = query.getColumnIndices()[off];
      ++edge_idx;
    }
  }
  if (edge_idx != rt.undirected_edges) {
    throw std::runtime_error("Query CSR has fewer edges than expected by the NeuGN input builder");
  }
  for (int u = 0; u < rt.query_nodes; ++u) {
    edge_src[edge_idx] = u;
    edge_dst[edge_idx] = u;
    ++edge_idx;
  }

  std::vector<int64_t> feat(rt.query_nodes);
  const int label_vocab = model.encoder_label_vocab_size();
  for (int u = 0; u < rt.query_nodes; ++u) {
    const uint32_t raw = query.getNodeLabels()[u];
    const uint32_t mapped = model.map_raw_label_to_encoder_id(raw, raw);
    if (label_vocab > 0 && mapped >= static_cast<uint32_t>(label_vocab)) {
      throw std::runtime_error("Mapped query label exceeds NeuGN encoder vocabulary");
    }
    feat[u] = mapped;
  }

  std::vector<uint32_t> adj_masks(rt.query_nodes, 0u);
  for (int u = 0; u < rt.query_nodes; ++u) {
    uint32_t mask = 0u;
    for (uint32_t off = query.getRowOffsets()[u]; off < query.getRowOffsets()[u + 1]; ++off) {
      const uint32_t v = query.getColumnIndices()[off];
      if (v < static_cast<uint32_t>(u)) mask |= (1u << v);
    }
    adj_masks[u] = mask;
  }

  rt.host_query_path = path;
  rt.host_node2sub = node2sub;
  rt.host_adj_masks = adj_masks;

  rt.edge_src.resize(edge_src.size());
  rt.edge_dst.resize(edge_dst.size());
  rt.feat_id.resize(feat.size());
  rt.query_path.resize(path.size());
  rt.node2sub.resize(node2sub.size());
  rt.adj_masks.resize(adj_masks.size());
  rt.graph_vector.resize(model.hidden_dim());

  CUDA_CHECK(cudaMemcpyAsync(rt.edge_src.get(), edge_src.data(), edge_src.size() * sizeof(int64_t), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(rt.edge_dst.get(), edge_dst.data(), edge_dst.size() * sizeof(int64_t), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(rt.feat_id.get(), feat.data(), feat.size() * sizeof(int64_t), cudaMemcpyHostToDevice, stream));
  if (!path.empty()) CUDA_CHECK(cudaMemcpyAsync(rt.query_path.get(), path.data(), path.size() * sizeof(int), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(rt.node2sub.get(), node2sub.data(), node2sub.size() * sizeof(int), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(rt.adj_masks.get(), adj_masks.data(), adj_masks.size() * sizeof(uint32_t), cudaMemcpyHostToDevice, stream));

  model.prepare_runtime_shape(rt.query_nodes, rt.token_len, rt.undirected_edges);
  model.copy_encoder_cache_to_device(rt.edge_src.get(), rt.edge_dst.get(), rt.edge_stride,
                                     rt.feat_id.get(), rt.query_nodes,
                                     rt.graph_vector.get(), stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  rt.token_mask.assign(1, rt.token_len);
  return rt;
}

struct PipelineWorkspace {
  DeviceBuffer<uint32_t> data_ids;
  DeviceBuffer<uint32_t> task_query_slots;
  DeviceBuffer<uint32_t> pair_done;
  DeviceBuffer<unsigned long long> match_count;
  DeviceBuffer<PrefixRow> prefixes_a;
  DeviceBuffer<PrefixRow> prefixes_b;
  DeviceBuffer<unsigned long long> counts;
  DeviceBuffer<unsigned long long> offsets;
  DeviceBuffer<unsigned char> scan_temp;
  DeviceBuffer<uint32_t> candidate_ids;
  DeviceBuffer<float> candidate_scores;
  DeviceBuffer<int64_t> tokens;
  DeviceBuffer<int64_t> subnodes;
  DeviceBuffer<float> graph_rows;
  DeviceBuffer<int> row_token_masks;
  DeviceBuffer<uint32_t> task_prefix_counts;
  DeviceBuffer<unsigned long long> task_prefix_offsets;
  DeviceBuffer<uint8_t> probe_status;
  DeviceBuffer<uint32_t> completion_task_cursor;
};

void launchBaselineTasks(const QueryRuntime& query,
                         const DeviceGraphOwner& data_graph,
                         const sigmo::candidates::Candidates::CandidatesDevice& cand,
                         size_t task_count,
                         PipelineWorkspace& ws,
                         cudaStream_t stream) {
  CUDA_CHECK(cudaMemsetAsync(ws.pair_done.get(), 0, task_count * sizeof(uint32_t), stream));
  const int block = 256;
  const size_t warps_per_block = block / 32;
  const int grid = static_cast<int>((task_count + warps_per_block - 1) / warps_per_block);
  baselineTasksKernel<<<grid, block, 0, stream>>>(
      ws.data_ids.get(), task_count,
      static_cast<uint32_t>(query.query_nodes), query.query_global_begin,
      query.adj_masks.get(), data_graph.graph.graph_offsets,
      data_graph.local_adjacency_masks.get(),
      cand.candidates, static_cast<uint32_t>(cand.single_node_size),
      ws.pair_done.get(), ws.match_count.get());
  CUDA_CHECK(cudaGetLastError());
}

struct ChunkResult {
  unsigned long long matches = 0ull;
  bool used_fallback = false;
  double neugn_ms = 0.0;
  size_t max_frontier = 0;
};

struct PreparedChunk {
  ChunkResult stats{};
  BMS2CompletionJob deferred_job{};
  bool has_deferred_job = false;
};

struct FinishedCompletion {
  unsigned long long matches = 0ull;
  size_t fused_rows = 0;
  size_t standalone_rows = 0;
  double standalone_ms = 0.0;
};

FinishedCompletion finishPendingCompletion(
    BMS2FusionDriver& driver,
    cudaStream_t stream) {
  FinishedCompletion out;
  if (!driver.pending.valid()) return out;

  out.fused_rows = std::min(driver.pending.scheduled_rows, driver.pending.prefix_count);
  const size_t remaining = driver.pending.remaining_rows();
  out.standalone_rows = remaining;
  if (remaining > 0) {
    cudaEvent_t ev_start = nullptr;
    cudaEvent_t ev_stop = nullptr;
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_stop));
    CUDA_CHECK(cudaEventRecord(ev_start, stream));
    const int block = 256;
    const size_t warps_per_block = block / 32;
    const int grid = static_cast<int>((remaining + warps_per_block - 1) / warps_per_block);
    completionKernel<<<grid, block, 0, stream>>>(
        driver.pending.prefixes + driver.pending.scheduled_rows,
        remaining,
        driver.pending.start_depth,
        driver.pending.query_nodes,
        driver.pending.query_global_begin,
        driver.pending.query_adj_masks,
        driver.pending.data_ids,
        driver.pending.data_graph_offsets,
        driver.pending.data_local_adj,
        driver.pending.candidates,
        driver.pending.single_node_size,
        driver.pending.pair_done,
        driver.pending.match_count);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(ev_stop, stream));
    CUDA_CHECK(cudaEventSynchronize(ev_stop));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop));
    out.standalone_ms = static_cast<double>(ms);
    CUDA_CHECK(cudaEventDestroy(ev_start));
    CUDA_CHECK(cudaEventDestroy(ev_stop));
  } else {
    CUDA_CHECK(cudaStreamSynchronize(stream));
  }

  CUDA_CHECK(cudaMemcpy(&out.matches, driver.pending.match_count,
                        sizeof(unsigned long long), cudaMemcpyDeviceToHost));
  driver.pending = {};
  return out;
}

PreparedChunk prepareBaselineTaskChunk(
    const std::vector<uint32_t>& host_data_ids,
    size_t begin_task,
    size_t end_task,
    const QueryRuntime& query,
    const DeviceGraphOwner& data_graph,
    const sigmo::candidates::Candidates::CandidatesDevice& cand,
    PipelineWorkspace& ws,
    cudaStream_t stream) {
  PreparedChunk prepared;
  const size_t task_count = end_task - begin_task;
  if (task_count == 0) return prepared;

  ws.data_ids.resize(task_count);
  ws.pair_done.resize(task_count);
  ws.match_count.resize(1);
  CUDA_CHECK(cudaMemcpyAsync(ws.data_ids.get(), host_data_ids.data() + begin_task,
                             task_count * sizeof(uint32_t),
                             cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemsetAsync(ws.pair_done.get(), 0,
                             task_count * sizeof(uint32_t), stream));
  CUDA_CHECK(cudaMemsetAsync(ws.match_count.get(), 0,
                             sizeof(unsigned long long), stream));

  launchBaselineTasks(query, data_graph, cand, task_count, ws, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  CUDA_CHECK(cudaMemcpy(&prepared.stats.matches, ws.match_count.get(),
                        sizeof(unsigned long long), cudaMemcpyDeviceToHost));
  return prepared;
}

PreparedChunk prepareTaskChunkFusion(
    const std::vector<uint32_t>& host_data_ids,
    size_t begin_task,
    size_t end_task,
    const QueryRuntime& query,
    const DeviceGraphOwner& data_graph,
    const sigmo::candidates::Candidates::CandidatesDevice& cand,
    NeuGNCudaModel* model,
    egsm_fusion::FusionContext* fusion_ctx,
    const Args& args,
    PipelineWorkspace& ws,
    cudaStream_t stream) {
  PreparedChunk prepared;
  ChunkResult& result = prepared.stats;
  const size_t task_count = end_task - begin_task;
  if (task_count == 0) return prepared;

  ws.data_ids.resize(task_count);
  ws.pair_done.resize(task_count);
  ws.match_count.resize(1);
  CUDA_CHECK(cudaMemcpyAsync(ws.data_ids.get(), host_data_ids.data() + begin_task,
                             task_count * sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemsetAsync(ws.pair_done.get(), 0, task_count * sizeof(uint32_t), stream));
  CUDA_CHECK(cudaMemsetAsync(ws.match_count.get(), 0, sizeof(unsigned long long), stream));

  auto fallback = [&]() {
    result.used_fallback = true;
    CUDA_CHECK(cudaMemsetAsync(ws.match_count.get(), 0, sizeof(unsigned long long), stream));
    launchBaselineTasks(query, data_graph, cand, task_count, ws, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaMemcpy(&result.matches, ws.match_count.get(),
                          sizeof(unsigned long long), cudaMemcpyDeviceToHost));
  };

  if (args.baseline_only || model == nullptr) {
    fallback();
    return prepared;
  }

  const int threads = 256;
  ws.counts.resize(task_count);
  countRootKernel<<<static_cast<int>((task_count + threads - 1) / threads), threads, 0, stream>>>(
      ws.data_ids.get(), task_count, data_graph.graph.graph_offsets,
      query.query_global_begin, cand.candidates,
      static_cast<uint32_t>(cand.single_node_size), ws.counts.get());
  CUDA_CHECK(cudaGetLastError());
  unsigned long long prefix_count =
      exclusiveScanCounts(ws.counts, ws.offsets, ws.scan_temp, task_count, stream);
  result.max_frontier = static_cast<size_t>(prefix_count);

  if (prefix_count > args.max_prefixes) {
    if (args.strict_neugn) {
      throw std::runtime_error("Root prefix frontier exceeds --max-prefixes");
    }
    fallback();
    return prepared;
  }
  if (prefix_count == 0) return prepared;

  ws.prefixes_a.resize(static_cast<size_t>(prefix_count));
  fillRootKernel<<<static_cast<int>((task_count + threads - 1) / threads), threads, 0, stream>>>(
      ws.data_ids.get(), task_count, data_graph.graph.graph_offsets,
      query.query_global_begin, cand.candidates,
      static_cast<uint32_t>(cand.single_node_size),
      ws.offsets.get(), ws.prefixes_a.get());
  CUDA_CHECK(cudaGetLastError());

  PrefixRow* current = ws.prefixes_a.get();
  PrefixRow* next = nullptr;
  const uint32_t effective_depth = std::min<uint32_t>(
      static_cast<uint32_t>(args.neugn_depth), static_cast<uint32_t>(query.query_nodes));

  for (uint32_t depth = 1u; depth < effective_depth; ++depth) {
    ws.counts.resize(static_cast<size_t>(prefix_count));
    countNextKernel<<<static_cast<int>((prefix_count + threads - 1) / threads), threads, 0, stream>>>(
        current, static_cast<size_t>(prefix_count), depth,
        ws.data_ids.get(), data_graph.graph.graph_offsets,
        query.query_global_begin, query.adj_masks.get(),
        data_graph.local_adjacency_masks.get(),
        cand.candidates, static_cast<uint32_t>(cand.single_node_size),
        ws.counts.get());
    CUDA_CHECK(cudaGetLastError());
    const unsigned long long candidate_total = exclusiveScanCounts(
        ws.counts, ws.offsets, ws.scan_temp,
        static_cast<size_t>(prefix_count), stream);
    result.max_frontier = std::max(
        result.max_frontier, static_cast<size_t>(candidate_total));
    if (candidate_total == 0ull) {
      prefix_count = 0ull;
      break;
    }
    if (candidate_total > args.max_prefixes) {
      if (args.strict_neugn) {
        throw std::runtime_error("NeuGN prefix frontier exceeds --max-prefixes");
      }
      fallback();
      return prepared;
    }

    ws.candidate_ids.resize(static_cast<size_t>(candidate_total));
    ws.candidate_scores.resize(static_cast<size_t>(candidate_total));
    fillCandidateIdsKernel<<<static_cast<int>((prefix_count + threads - 1) / threads), threads, 0, stream>>>(
        current, static_cast<size_t>(prefix_count), depth,
        ws.data_ids.get(), data_graph.graph.graph_offsets,
        query.query_global_begin, query.adj_masks.get(),
        data_graph.local_adjacency_masks.get(),
        cand.candidates, static_cast<uint32_t>(cand.single_node_size),
        ws.offsets.get(), ws.candidate_ids.get());
    CUDA_CHECK(cudaGetLastError());

    const size_t token_elems = static_cast<size_t>(prefix_count) * query.token_len;
    ws.tokens.resize(token_elems);
    ws.subnodes.resize(token_elems);
    buildTokensKernel<<<static_cast<int>(prefix_count), 128, 0, stream>>>(
        current, static_cast<size_t>(prefix_count), depth,
        ws.data_ids.get(), data_graph.graph.graph_offsets,
        query.query_path.get(), query.node2sub.get(),
        query.query_nodes, query.token_len,
        static_cast<int64_t>(model->vocab_size() - 2),
        static_cast<int64_t>(model->vocab_size() - 1),
        ws.tokens.get(), ws.subnodes.get());
    CUDA_CHECK(cudaGetLastError());

    ws.graph_rows.resize(static_cast<size_t>(prefix_count) * model->hidden_dim());
    launch_repeat_row_kernel(query.graph_vector.get(), ws.graph_rows.get(),
                             static_cast<int>(prefix_count),
                             model->hidden_dim(), stream);

    std::vector<int> token_masks(static_cast<size_t>(prefix_count), query.token_len);
    cudaEvent_t ev_start = nullptr;
    cudaEvent_t ev_stop = nullptr;
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_stop));
    CUDA_CHECK(cudaEventRecord(ev_start, stream));
    model->forward_batch_candidates_fusion_from_precomputed_graph_device(
        fusion_ctx,
        ws.graph_rows.get(), query.query_nodes,
        ws.tokens.get(), query.token_len,
        ws.subnodes.get(), query.token_len,
        token_masks, static_cast<int>(prefix_count),
        ws.offsets.get(), ws.candidate_ids.get(),
        0ull, 0ull, candidate_total,
        ws.candidate_scores.get(), stream);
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
        current, static_cast<size_t>(prefix_count), depth,
        ws.data_ids.get(), data_graph.graph.graph_offsets,
        ws.offsets.get(), ws.candidate_ids.get(),
        ws.candidate_scores.get(), next);
    CUDA_CHECK(cudaGetLastError());
    current = next;
    prefix_count = candidate_total;
  }

  if (prefix_count == 0ull) return prepared;

  prepared.deferred_job.prefixes = current;
  prepared.deferred_job.prefix_count = static_cast<size_t>(prefix_count);
  prepared.deferred_job.start_depth = effective_depth;
  prepared.deferred_job.query_nodes = static_cast<uint32_t>(query.query_nodes);
  prepared.deferred_job.query_global_begin = query.query_global_begin;
  prepared.deferred_job.query_adj_masks = query.adj_masks.get();
  prepared.deferred_job.data_ids = ws.data_ids.get();
  prepared.deferred_job.data_graph_offsets = data_graph.graph.graph_offsets;
  prepared.deferred_job.data_local_adj = data_graph.local_adjacency_masks.get();
  prepared.deferred_job.candidates = cand.candidates;
  prepared.deferred_job.single_node_size = static_cast<uint32_t>(cand.single_node_size);
  prepared.deferred_job.pair_done = ws.pair_done.get();
  prepared.deferred_job.match_count = ws.match_count.get();
  prepared.deferred_job.scheduled_rows = 0;
  prepared.has_deferred_job = true;
  return prepared;
}



// -----------------------------------------------------------------------------
// Cross-query NeuGN path.
// Queries are grouped by query_nodes. Token sequences are padded to the longest
// sequence in the query batch while graph vectors and valid token lengths remain
// query-specific. BMS2 candidate domains
// remain query-specific.  Prefixes from all queries in a task chunk form one
// NeuGN batch and one task-priority completion schedule.
// -----------------------------------------------------------------------------
