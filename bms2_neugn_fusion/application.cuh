#pragma once

// Top-level application orchestration. The public main() is intentionally tiny;
// this function owns loading, filtering, probing, NeuGN batching, fusion,
// completion, statistics, and reporting.

inline int runApplication(const Args& args) {
  sigmo::cuda_backend::CudaContext context{args.device_id};

  auto query_graphs = sigmo::io::loadCSRGraphsFromFile(args.query_file);
  auto data_graphs = sigmo::io::loadCSRGraphsFromFile(args.data_file);
  if (query_graphs.empty() || data_graphs.empty()) {
    throw std::runtime_error("Loaded empty query/data graph set");
  }
  if (query_graphs.size() > args.max_query_graphs) {
    query_graphs.erase(query_graphs.begin() + static_cast<std::ptrdiff_t>(args.max_query_graphs),
                       query_graphs.end());
  }
  if (data_graphs.size() > args.max_data_graphs) {
    data_graphs.erase(data_graphs.begin() + static_cast<std::ptrdiff_t>(args.max_data_graphs),
                      data_graphs.end());
  }
  for (const auto& q : query_graphs) {
    if (q.getNumNodes() == 0 || q.getNumNodes() > kMaxQueryNodes) {
      throw std::runtime_error("Every query graph must contain 1..30 vertices");
    }
  }
  std::vector<uint32_t> host_query_offsets(query_graphs.size() + 1, 0u);
  for (size_t i = 0; i < query_graphs.size(); ++i) {
    host_query_offsets[i + 1] = host_query_offsets[i] +
                                static_cast<uint32_t>(query_graphs[i].getNumNodes());
  }

  DeviceGraphOwner query_device = createDeviceCSRGraphCUDA(query_graphs, context, false);
  DeviceGraphOwner data_device = createDeviceCSRGraphCUDA(data_graphs, context, true);

  sigmo::candidates::Candidates candidates{
      context, query_device.graph.total_nodes, data_device.graph.total_nodes};
  sigmo::signature::Signature<> label_signatures{
      context, data_device.graph.total_nodes, query_device.graph.total_nodes};
  sigmo::signature::StructureSignature::ExtractionConfig structure_config{};
  sigmo::signature::StructureSignature structure_signatures{
      context, data_device.graph.total_nodes, query_device.graph.total_nodes,
      structure_config};

  const auto filter_start = std::chrono::steady_clock::now();
  label_signatures.generateDataSignatures(data_device.graph);
  label_signatures.generateQuerySignatures(query_device.graph);
  structure_signatures.generateDataStructureSignatures(data_device.graph);
  structure_signatures.generateQueryStructureSignatures(query_device.graph);
  sigmo::isomorphism::filter::filterCandidates(
      context, query_device.graph, data_device.graph,
      label_signatures, structure_signatures, candidates);
  for (size_t step = 1; step <= args.refinement_steps; ++step) {
    label_signatures.refineDataSignatures(data_device.graph, step);
    label_signatures.refineQuerySignatures(query_device.graph, step);
    sigmo::isomorphism::filter::refineCandidates(
        context, query_device.graph, data_device.graph,
        label_signatures, candidates);
  }
  context.synchronize();
  const auto filter_end = std::chrono::steady_clock::now();

  sigmo::isomorphism::mapping::GMCR gmcr{context};
  gmcr.generateGMCR(query_device.graph, data_device.graph, candidates);
  const auto task_lists = buildQueryTaskLists(
      gmcr, query_device.graph.num_graphs, data_device.graph.num_graphs, context);

  bool has_neugn_eligible_query = false;
  if (!args.skip_join && !args.baseline_only) {
    for (uint32_t qid = 0; qid < query_graphs.size(); ++qid) {
      if (!task_lists[qid].empty() &&
          query_graphs[qid].getNumNodes() >= args.neugn_min_query_vertices) {
        has_neugn_eligible_query = true;
        break;
      }
    }
  }

  // NeuGN is loaded lazily only after the BMS2 budget probe has identified
  // at least one genuinely difficult query-data task.
  std::unique_ptr<NeuGNCudaModel> model;

  unsigned long long total_matches = 0ull;
  double neugn_ms = 0.0;
  double standalone_completion_ms = 0.0;
  size_t fallback_chunks = 0;
  size_t total_chunks = 0;
  size_t max_frontier = 0;
  size_t fused_completion_tasks = 0;
  size_t standalone_completion_tasks = 0;
  size_t neugn_enabled_queries = 0;
  size_t bms2_gated_queries = 0;
  size_t neugn_query_eligible_tasks = 0;
  size_t neugn_enabled_tasks = 0;
  size_t bms2_gated_tasks = 0;
  size_t probe_found_tasks = 0;
  size_t probe_exhausted_tasks = 0;
  size_t probe_need_neugn_tasks = 0;
  double probe_ms = 0.0;
  double model_load_ms = 0.0;
  size_t probe_cross_query_batches = 0;
  size_t neugn_chunks = 0;
  size_t bms2_gated_chunks = 0;
  size_t cross_query_batches = 0;
  size_t cross_query_mixed_chunks = 0;
  size_t neugn_microbatches = 0;

  XQAdaptiveFusionDriver fusion_driver;
  fusion_driver.mode = args.fusion_mode;
  fusion_driver.max_post_blocks_per_linear = args.fusion_post_blocks_per_linear;
  fusion_driver.block_schedule = args.fusion_schedule;
  fusion_driver.warp_min_m = args.fusion_warp_min_m;
  fusion_driver.warp_max_m = args.fusion_warp_max_m;
  fusion_driver.warp_max_linear_blocks = args.fusion_warp_max_linear_blocks;
  fusion_driver.block_max_linear_blocks = args.fusion_block_max_linear_blocks;
  fusion_driver.min_pending_tasks = args.fusion_min_pending_tasks;
  egsm_fusion::FusionContext fusion_ctx{};
  fusion_ctx.enable_kernel_fusion = false;
  fusion_ctx.user_data = &fusion_driver;
  fusion_ctx.allow_cuda_graph_replay = fusionAllowGraphReplayXQ;
  fusion_ctx.try_run_fused_linear_postjoin = tryRunFusedBMS2AdaptiveLinear;

  const auto join_start = std::chrono::steady_clock::now();

  if (!args.skip_join) {
    PipelineWorkspace workspaces[2];
    size_t workspace_index = 0;

    // Query-level gate.  Queries with fewer than eight vertices keep the
    // original BMS2 worker and the large BMS2 task batch.
    for (uint32_t qid = 0; qid < query_graphs.size(); ++qid) {
      const auto& data_ids = task_lists[qid];
      if (data_ids.empty()) continue;
      const bool eligible = !args.baseline_only && has_neugn_eligible_query &&
                            query_graphs[qid].getNumNodes() >= args.neugn_min_query_vertices;
      if (eligible) continue;
      ++bms2_gated_queries;
      bms2_gated_tasks += data_ids.size();
      QueryRuntime rt = buildBaselineQueryRuntime(
          query_graphs[qid], host_query_offsets[qid], context.stream());
      for (size_t begin = 0; begin < data_ids.size(); begin += args.bms2_task_batch_size) {
        const size_t finish = std::min(begin + args.bms2_task_batch_size, data_ids.size());
        PreparedChunk prepared = prepareBaselineTaskChunk(
            data_ids, begin, finish, rt, data_device,
            candidates.getCandidatesDevice(), workspaces[workspace_index],
            context.stream());
        total_matches += prepared.stats.matches;
        ++bms2_gated_chunks;
        ++total_chunks;
        workspace_index ^= 1u;
      }
    }

    if (!args.baseline_only && has_neugn_eligible_query) {
      // ------------------------------------------------------------------
      // Pass 1: cheap BMS2 budget probe.  No NeuGN model or query encoder is
      // loaded here.  Tasks that find a match or exhaust the search within
      // the budget are completed immediately; only budget-exceeded tasks are
      // retained for the neural path.
      // ------------------------------------------------------------------
      std::vector<std::unique_ptr<QueryRuntime>> probe_runtimes(query_graphs.size());
      std::map<int, std::vector<uint32_t>> probe_shape_groups;
      std::vector<std::vector<uint32_t>> hard_task_lists(query_graphs.size());
      for (uint32_t qid = 0; qid < query_graphs.size(); ++qid) {
        if (task_lists[qid].empty() ||
            query_graphs[qid].getNumNodes() < args.neugn_min_query_vertices) continue;
        probe_runtimes[qid] = std::make_unique<QueryRuntime>(buildBaselineQueryRuntime(
            query_graphs[qid], host_query_offsets[qid], context.stream()));
        probe_shape_groups[probe_runtimes[qid]->query_nodes].push_back(qid);
        neugn_query_eligible_tasks += task_lists[qid].size();
      }

      for (auto& entry : probe_shape_groups) {
        auto& qids = entry.second;
        for (size_t qb = 0; qb < qids.size(); qb += args.query_batch_size) {
          const size_t qe = std::min(qb + args.query_batch_size, qids.size());
          std::vector<uint32_t> batch_qids(
              qids.begin() + static_cast<std::ptrdiff_t>(qb),
              qids.begin() + static_cast<std::ptrdiff_t>(qe));
          HostCrossQueryTasks host_tasks =
              buildRoundRobinCrossQueryTasks(batch_qids, task_lists);
          ++probe_cross_query_batches;
          if (args.enable_budget_probe && !host_tasks.data_ids.empty()) {
            CrossQueryRuntime probe_xq = buildProbeCrossQueryRuntime(
                batch_qids, probe_runtimes, context.stream());
            const auto probe_start = std::chrono::steady_clock::now();
            ProbeHostResult probe = runBudgetProbeXQ(
                host_tasks, probe_xq, data_device,
                candidates.getCandidatesDevice(), args.probe_budget_per_lane,
                workspaces[workspace_index], context.stream());
            const auto probe_end = std::chrono::steady_clock::now();
            probe_ms += std::chrono::duration<double, std::milli>(
                probe_end - probe_start).count();
            total_matches += probe.found_matches;
            probe_found_tasks += static_cast<size_t>(probe.found_matches);
            probe_exhausted_tasks += probe.exhausted_tasks;
            probe_need_neugn_tasks += probe.need_neugn_tasks;
            host_tasks = std::move(probe.need_neugn);
          } else {
            probe_need_neugn_tasks += host_tasks.data_ids.size();
          }
          for (size_t i = 0; i < host_tasks.data_ids.size(); ++i) {
            const uint32_t slot = host_tasks.query_slots[i];
            if (slot >= batch_qids.size()) {
              throw std::runtime_error("Probe returned an invalid query slot");
            }
            hard_task_lists[batch_qids[slot]].push_back(host_tasks.data_ids[i]);
          }
        }
      }

      size_t hard_task_total = 0u;
      for (const auto& tasks : hard_task_lists) hard_task_total += tasks.size();
      neugn_enabled_tasks = hard_task_total;

      // ------------------------------------------------------------------
      // Pass 2: load NeuGN lazily and process only the hard tasks.  Queries
      // with no surviving task never execute the graph encoder.
      // ------------------------------------------------------------------
      if (hard_task_total > 0u) {
        const auto model_start = std::chrono::steady_clock::now();
        model = std::make_unique<NeuGNCudaModel>();
        model->set_use_cublas(args.use_cublas);
        model->set_device_callable(args.device_callable);
        model->load_model(args.neugn_dir);
        if (model->vocab_size() <
            static_cast<int>(data_device.graph.total_nodes + 2)) {
          throw std::runtime_error(
              "NeuGN output vocabulary is smaller than the BMS2 batched data vertex space");
        }
        if (model->token_vocab_size() < model->vocab_size()) {
          throw std::runtime_error(
              "NeuGN token embedding vocabulary is smaller than output_dim");
        }
        const auto model_end = std::chrono::steady_clock::now();
        model_load_ms = std::chrono::duration<double, std::milli>(
            model_end - model_start).count();
        fusion_ctx.enable_kernel_fusion =
            args.fusion_mode != BMS2FusionMode::None;

        std::vector<std::unique_ptr<QueryRuntime>> runtimes(query_graphs.size());
        std::map<int, std::vector<uint32_t>> hard_shape_groups;
        for (uint32_t qid = 0; qid < query_graphs.size(); ++qid) {
          if (hard_task_lists[qid].empty()) continue;
          runtimes[qid] = std::make_unique<QueryRuntime>(buildQueryRuntime(
              query_graphs[qid], host_query_offsets[qid], *model,
              context.stream()));
          hard_shape_groups[runtimes[qid]->query_nodes].push_back(qid);
          ++neugn_enabled_queries;
        }

        for (auto& entry : hard_shape_groups) {
          auto& qids = entry.second;
          for (size_t qb = 0; qb < qids.size(); qb += args.query_batch_size) {
            const size_t qe = std::min(qb + args.query_batch_size, qids.size());
            std::vector<uint32_t> batch_qids(
                qids.begin() + static_cast<std::ptrdiff_t>(qb),
                qids.begin() + static_cast<std::ptrdiff_t>(qe));
            CrossQueryRuntime xq = buildCrossQueryRuntime(
                batch_qids, runtimes, *model, context.stream());
            HostCrossQueryTasks host_tasks = buildRoundRobinCrossQueryTasks(
                batch_qids, hard_task_lists);
            ++cross_query_batches;

            const size_t global_bucket_tasks = std::max(
                args.task_batch_size, args.global_depth_bucket_tasks);
            for (size_t begin = 0; begin < host_tasks.data_ids.size();
                 begin += global_bucket_tasks) {
              const size_t finish = std::min(
                  begin + global_bucket_tasks, host_tasks.data_ids.size());
              PipelineWorkspace& current_ws = workspaces[workspace_index];
              PreparedXQChunk prepared = prepareCrossQueryTaskChunkFusion(
                  host_tasks, begin, finish, xq, data_device,
                  candidates.getCandidatesDevice(), model.get(), &fusion_ctx,
                  args, current_ws, context.stream());

              // The current NeuGN bucket may have fused the previous bucket's
              // persistent completion tasks.  Finish the unscheduled suffix
              // before reusing that workspace.
              if (fusion_driver.pending.valid()) {
                FinishedPriorityCompletion done =
                    finishPendingPriorityCompletion(fusion_driver,
                                                    context.stream());
                total_matches += done.matches;
                fused_completion_tasks += done.fused_tasks;
                standalone_completion_tasks += done.standalone_tasks;
                standalone_completion_ms += done.standalone_ms;
              }

              total_matches += prepared.stats.matches;
              neugn_ms += prepared.stats.neugn_ms;
              neugn_microbatches += prepared.neugn_microbatches;
              max_frontier = std::max(max_frontier,
                                      prepared.stats.max_frontier);
              ++neugn_chunks;
              ++total_chunks;
              if (prepared.stats.used_fallback) ++fallback_chunks;
              bool mixed = false;
              if (finish > begin + 1u) {
                const uint32_t first_slot = host_tasks.query_slots[begin];
                for (size_t i = begin + 1u; i < finish; ++i) {
                  if (host_tasks.query_slots[i] != first_slot) {
                    mixed = true;
                    break;
                  }
                }
              }
              if (mixed) ++cross_query_mixed_chunks;
              if (prepared.has_deferred_job) {
                fusion_driver.setPending(prepared.deferred_job);
              }
              workspace_index ^= 1u;
            }
            if (fusion_driver.pending.valid()) {
              FinishedPriorityCompletion done =
                  finishPendingPriorityCompletion(fusion_driver,
                                                  context.stream());
              total_matches += done.matches;
              fused_completion_tasks += done.fused_tasks;
              standalone_completion_tasks += done.standalone_tasks;
              standalone_completion_ms += done.standalone_ms;
            }
          }
        }
      }
    }
    context.synchronize();
  }
  const auto join_end = std::chrono::steady_clock::now();

  auto host_candidates = candidates.getHostCandidates();
  CandidatesInspector inspector;
  for (size_t q = 0; q < query_device.graph.total_nodes; ++q) {
    inspector.add(host_candidates.getCandidatesCount(static_cast<sigmo::types::node_t>(q)));
  }
  inspector.finalize();

  const auto filter_ms = std::chrono::duration<double, std::milli>(filter_end - filter_start).count();
  const auto join_ms = std::chrono::duration<double, std::milli>(join_end - join_start).count();
  const auto total_ms = std::chrono::duration<double, std::milli>(join_end - filter_start).count();

  // Concise output is the default because these four values are the primary
  // experiment results. Use --verbose-stats to restore the full diagnostic
  // report when debugging batching, probing, or fusion behavior.
  std::cout << "# Matches: " << formatNumber(total_matches) << "\n";
  std::cout << "# End-to-end time (ms): " << total_ms << "\n";
  std::cout << "# NeuGN inference time (ms): " << neugn_ms << "\n";
  std::cout << "# Fusion-aware lowp Linear calls: total="
            << fusion_ctx.linear_lowp_total_calls
            << " fused=" << fusion_ctx.linear_lowp_fused_calls
            << " fallback=" << fusion_ctx.linear_lowp_fallback_calls
            << " miss=" << fusion_ctx.linear_lowp_fusion_miss_calls << "\n";

  if (args.verbose_stats) {
    std::cout << "# Run mode: " << runModeName(args.run_mode)
              << ", tuning=" << tuningProfileName(args.tuning_profile) << "\n";
    std::cout << "# Query graphs: " << query_device.graph.num_graphs
              << ", nodes=" << query_device.graph.total_nodes << "\n";
    std::cout << "# Data graphs: " << data_device.graph.num_graphs
              << ", nodes=" << data_device.graph.total_nodes << "\n";
    std::cout << "# GMCR tasks: "
              << formatNumber(gmcr.getGMCRDevice().total_query_indices) << "\n";
    std::cout << "# Total candidates: " << formatNumber(inspector.total) << "\n";
    std::cout << "# Average candidates: " << formatNumber(inspector.avg) << "\n";
    std::cout << "# Median candidates: " << formatNumber(inspector.median) << "\n";
    std::cout << "# Zero candidates: " << formatNumber(inspector.zero_count) << "\n";
    std::cout << "# Filter time (ms): " << filter_ms << "\n";
    std::cout << "# Join time (ms): " << join_ms << "\n";
    std::cout << "# Standalone completion time (ms): "
              << standalone_completion_ms << "\n";
    std::cout << "# Prefix max frontier: " << formatNumber(max_frontier) << "\n";
    std::cout << "# Task chunks: " << total_chunks << "\n";
    std::cout << "# NeuGN query gate: >= " << args.neugn_min_query_vertices
              << " vertices\n";
    std::cout << "# NeuGN-enabled queries: " << neugn_enabled_queries << "\n";
    std::cout << "# BMS2-gated queries: " << bms2_gated_queries << "\n";
    std::cout << "# NeuGN query-eligible tasks: "
              << formatNumber(neugn_query_eligible_tasks) << "\n";
    std::cout << "# NeuGN-enabled tasks after probe: "
              << formatNumber(neugn_enabled_tasks) << "\n";
    std::cout << "# BMS2-gated tasks: " << formatNumber(bms2_gated_tasks) << "\n";
    std::cout << "# Budget probe: "
              << (args.enable_budget_probe ? "enabled" : "disabled")
              << ", budget/lane=" << args.probe_budget_per_lane << "\n";
    std::cout << "# Probe found tasks: " << formatNumber(probe_found_tasks) << "\n";
    std::cout << "# Probe exhausted no-match tasks: "
              << formatNumber(probe_exhausted_tasks) << "\n";
    std::cout << "# Probe tasks sent to NeuGN: "
              << formatNumber(probe_need_neugn_tasks) << "\n";
    std::cout << "# Probe time (ms): " << probe_ms << "\n";
    std::cout << "# Probe cross-query batches: " << probe_cross_query_batches << "\n";
    std::cout << "# NeuGN model load time (ms): " << model_load_ms << "\n";
    std::cout << "# NeuGN chunks: " << neugn_chunks << "\n";
    std::cout << "# Cross-query shape batches: " << cross_query_batches << "\n";
    std::cout << "# Cross-query mixed chunks: " << cross_query_mixed_chunks << "\n";
    std::cout << "# NeuGN microbatches: " << neugn_microbatches << "\n";
    std::cout << "# BMS2-gated chunks: " << bms2_gated_chunks << "\n";
    std::cout << "# NeuGN seed task batch size: " << args.task_batch_size << "\n";
    std::cout << "# Global depth bucket tasks: "
              << args.global_depth_bucket_tasks << "\n";
    std::cout << "# BMS2-gated task batch size: "
              << args.bms2_task_batch_size << "\n";
    std::cout << "# Cross-query query batch size: "
              << args.query_batch_size << "\n";
    std::cout << "# NeuGN microbatch rows: " << args.neugn_batch_rows << "\n";
    std::cout << "# NeuGN fallback chunks: " << fallback_chunks << "\n";
    std::cout << "# Fused completion task slots: "
              << formatNumber(fused_completion_tasks) << "\n";
    std::cout << "# Standalone completion tasks: "
              << formatNumber(standalone_completion_tasks) << "\n";
    std::cout << "# Fusion callback launches: " << fusion_driver.fused_callbacks
              << " (block=" << fusion_driver.block_callbacks
              << ", warp=" << fusion_driver.warp_callbacks << ")\n";
    std::cout << "# Fusion mode: " << fusionModeName(args.fusion_mode) << "\n";
    std::cout << "# Fusion block threshold: <= "
              << args.fusion_block_max_linear_blocks
              << " Linear tiles, schedule=" << args.fusion_schedule << "\n";
    std::cout << "# Fusion warp mode: 4 Linear warps + 4 BMS2 DFS warps\n";
    std::cout << "# Fusion warp range: M=[" << args.fusion_warp_min_m << ", "
              << args.fusion_warp_max_m << "], tiles<="
              << args.fusion_warp_max_linear_blocks << "\n";
    std::cout << "# Priority completion: persistent task-local descending NeuGN score\n";
  }
  return 0;
}
