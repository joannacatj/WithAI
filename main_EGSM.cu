#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>

#include <cuda_runtime.h>

#include "utils/CLI11.hpp"
#include "utils/config.h"
#include "utils/globals.h"
#include "utils/cuda_helpers.h"
#include "utils/mem_pool.h"

#include "graph/graph.h"
#include "structures/hashed_tries.h"
#include "structures/hashed_trie_manager.h"
#include "processing/plan.h"
#include "execution/execution.h"

#ifndef EGSM_DEVICE_LB_MAX_INFLIGHT
#define EGSM_DEVICE_LB_MAX_INFLIGHT 128u
#endif

namespace egsm_batch_findfirst {

using Clock = std::chrono::high_resolution_clock;

struct Options {
    std::string query_path;
    std::string data_path;
    std::string method = "BFS-DFS";
    bool filtering_3rd = true;
    bool adaptive_ordering = true;
    bool load_balancing = true;
    bool layer_expansion = false;
    uint32_t filtering_order_start_v = UINT32_MAX;
    uint32_t gpu_num = 0u;
    int max_queries = 0;
    size_t dp_pending_launch_limit = 2048u;
};

struct QueryStats {
    double full_ms = 0.0;
    double setup_ms = 0.0;
    double match_ms = 0.0;
    unsigned long long matches = 0ull;
    unsigned long long fms = 0ull;
};

static double elapsed_ms_since(const Clock::time_point& start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

static std::vector<std::string> collect_query_files(const std::string& query_path, int max_queries) {
    namespace fs = std::filesystem;
    std::vector<std::string> files;
    fs::path qp(query_path);
    if (fs::is_directory(qp)) {
        for (const auto& entry : fs::directory_iterator(qp)) {
            if (entry.is_regular_file()) {
                files.push_back(entry.path().string());
            }
        }
        std::sort(files.begin(), files.end());
    } else if (fs::is_regular_file(qp)) {
        files.push_back(qp.string());
    }

    if (max_queries > 0 && static_cast<int>(files.size()) > max_queries) {
        files.resize(static_cast<size_t>(max_queries));
    }
    return files;
}

static bool run_one_query(
    const Graph& cached_data_graph,
    const Options& opt,
    const std::string& query_file,
    size_t query_index,
    size_t query_count,
    QueryStats& out) {
    std::cout << "\n========== [EGSM original find-first] "
              << (query_index + 1u) << " / " << query_count
              << " file=" << query_file
              << " ==========" << std::endl;

    const auto full_start = Clock::now();
    const auto setup_start = Clock::now();

    std::unordered_map<uint32_t, uint32_t> label_map;

    Graph query_graph(query_file, label_map);
    Graph data_graph(cached_data_graph, label_map);
    GraphGPU query_graph_gpu(query_graph);
    GraphGPU data_graph_gpu(data_graph);
    GraphUtils query_utils;
    query_utils.Set(query_graph);

    copyGraphMeta(query_graph, data_graph, query_utils);

    HashedTries hashed_tries{};

    TIME_INIT();
    TIME_START();
    HashedTrieManager manager(query_graph, query_graph_gpu, data_graph_gpu, hashed_tries);
    TIME_END();
    PRINT_LOCAL_TIME("Build Cuckoo Tries");

    copyTries(hashed_tries);

    TIME_START();
    manager.Filter(hashed_tries, opt.filtering_3rd, opt.filtering_order_start_v);
    TIME_END();
    PRINT_LOCAL_TIME("Filtering");

    manager.GetCardinalities(hashed_tries);
    manager.Print();

    manager.Deallocate();
    query_graph_gpu.Deallocate();
    data_graph_gpu.Deallocate();

    Plan plan(query_graph, manager.h_compacted_vs_sizes_, opt.method);
    plan.Print(query_graph);

    std::cout << '\n';
    MEM_INIT();
    PRINT_MEM_INFO("Before Allocation");

    MemPool pool{};
    pool.Alloc(MAX_RES_MEM_SPACE / sizeof(uint32_t));
    PoolElem res = pool.TryMax();
    unsigned long long int res_size = 0ull;
    unsigned long long int fms = 0ull;

    PRINT_MEM_INFO("After allocation");
    std::cout << std::endl;

    out.setup_ms = elapsed_ms_since(setup_start);

    const auto match_start = Clock::now();
    if (opt.layer_expansion) {
        matchDFSGroupLayerSchedule(manager, plan, pool, res, res_size, true, &fms);
    } else {
        matchDFSGroup(manager, plan, pool, res, res_size, true, &fms);
    }
    cudaErrorCheck(cudaDeviceSynchronize());
    out.match_ms = elapsed_ms_since(match_start);

    out.matches = res_size > 0ull ? 1ull : 0ull;
    out.fms = fms;

    std::cout << "# Matches: " << out.matches << '\n';
    std::cout << "FMS: " << out.fms << '\n';

    pool.Free();
    manager.DeallocateTries(hashed_tries);
    cudaErrorCheck(cudaDeviceSynchronize());

    out.full_ms = elapsed_ms_since(full_start);

    std::cout << "[EGSM original find-first query summary] file=" << query_file << '\n'
              << "  Full query process time (ms): " << std::fixed << std::setprecision(3) << out.full_ms << '\n'
              << "  Setup time before matching (ms): " << out.setup_ms << '\n'
              << "  Matching call wall time (ms): " << out.match_ms << '\n'
              << "  Matches: " << out.matches << '\n'
              << "  FMS: " << out.fms << '\n';

    return true;
}

} // namespace egsm_batch_findfirst

int main(int argc, char** argv) {
    egsm_batch_findfirst::Options opt;

    CLI::App app{"Original EGSM find-first runner over every query file under -q"};
    app.add_option("-q,--query", opt.query_path, "query graph file or directory")->required();
    app.add_option("-d,--data", opt.data_path, "data graph path")->required();
    app.add_option("-m,--method", opt.method, "enumeration method");
    app.add_option("--f3", opt.filtering_3rd, "enable the third filtering step or not");
    app.add_option("--f3start", opt.filtering_order_start_v, "start vertex of the third filtering step");
    app.add_option("--ao", opt.adaptive_ordering, "enable adaptive ordering or not");
    app.add_option("--lb", opt.load_balancing, "enable load balancing or not");
    app.add_option("-g,--gpu", opt.gpu_num, "gpu number");
    app.add_option("--max-queries,--mq-max-queries", opt.max_queries, "limit query files processed from -q directory; 0 means all");
    app.add_option("--dp-pending-launch-limit", opt.dp_pending_launch_limit,
                   "CUDA dynamic-parallelism pending launch limit; software throttling still caps active LB jobs");
    app.add_flag("--layer", opt.layer_expansion, "use original layer-by-layer EGSM schedule without NeuGN");

    CLI11_PARSE(app, argc, argv);

    cudaErrorCheck(cudaSetDevice(opt.gpu_num));

    // Configure the device runtime before any dynamic-parallelism work is launched.
    // The kernel also uses a conservative software budget, so this value is a
    // safety margin rather than an attempt to queue millions of child grids.
    cudaError_t pending_limit_err = cudaDeviceSetLimit(
        cudaLimitDevRuntimePendingLaunchCount,
        opt.dp_pending_launch_limit
    );
    size_t applied_pending_limit = 0u;
    if (pending_limit_err == cudaSuccess)
    {
        cudaErrorCheck(cudaDeviceGetLimit(
            &applied_pending_limit,
            cudaLimitDevRuntimePendingLaunchCount
        ));
    }
    else
    {
        std::cerr << "[EGSM dynamic parallelism] unable to set pending-launch limit to "
                  << opt.dp_pending_launch_limit << ": "
                  << cudaGetErrorString(pending_limit_err)
                  << "; continuing with the device default and software throttling"
                  << std::endl;
        (void)cudaGetLastError();
        cudaErrorCheck(cudaDeviceGetLimit(
            &applied_pending_limit,
            cudaLimitDevRuntimePendingLaunchCount
        ));
    }

    copyConfig(opt.adaptive_ordering, opt.load_balancing);

    std::vector<std::string> query_files = egsm_batch_findfirst::collect_query_files(opt.query_path, opt.max_queries);
    if (query_files.empty()) {
        std::cerr << "No query files found under: " << opt.query_path << '\n';
        return 1;
    }

    std::cout << "[EGSM original find-first setup] query_files=" << query_files.size()
              << " | data=" << opt.data_path
              << " | method=" << opt.method
              << " | layer=" << (opt.layer_expansion ? "true" : "false")
              << " | load_balancing=" << (opt.load_balancing ? "true" : "false")
              << " | dp_pending_launch_limit=" << applied_pending_limit
              << " | dp_lb_inflight_budget=" << EGSM_DEVICE_LB_MAX_INFLIGHT
              << " | calls_neugn=false"
              << std::endl;

    const auto total_start = egsm_batch_findfirst::Clock::now();

    const auto data_load_start = egsm_batch_findfirst::Clock::now();
    Graph cached_data_graph(opt.data_path);
    std::cout << "[EGSM original find-first setup] cached data graph"
              << " | vertices=" << cached_data_graph.vcount_
              << " | edges=" << cached_data_graph.ecount_
              << " | load_ms=" << std::fixed << std::setprecision(3)
              << egsm_batch_findfirst::elapsed_ms_since(data_load_start)
              << std::endl;

    double full_sum_ms = 0.0;
    double setup_sum_ms = 0.0;
    double match_sum_ms = 0.0;
    unsigned long long matches_total = 0ull;
    unsigned long long fms_total = 0ull;

    bool ok = true;
    for (size_t i = 0u; i < query_files.size(); ++i) {
        egsm_batch_findfirst::QueryStats st;
        ok = egsm_batch_findfirst::run_one_query(
            cached_data_graph,
            opt,
            query_files[i],
            i,
            query_files.size(),
            st);
        if (!ok) {
            std::cerr << "[EGSM original find-first] failed on query file: " << query_files[i] << '\n';
            break;
        }
        full_sum_ms += st.full_ms;
        setup_sum_ms += st.setup_ms;
        match_sum_ms += st.match_ms;
        matches_total += st.matches;
        fms_total += st.fms;
    }

    cudaErrorCheck(cudaDeviceSynchronize());
    const double total_ms = egsm_batch_findfirst::elapsed_ms_since(total_start);

    std::cout << "\n[EGSM original find-first global summary]\n";
    std::cout << std::fixed << std::setprecision(3);
    std::cout << "Complete original EGSM find-first total time (ms): " << total_ms << '\n';
    std::cout << "Query full process time summed (ms): " << full_sum_ms << '\n';
    std::cout << "Setup time before matching summed (ms): " << setup_sum_ms << '\n';
    std::cout << "Matching call wall time summed (ms): " << match_sum_ms << '\n';
    std::cout << "# Query instances: " << query_files.size() << '\n';
    std::cout << "# Matches total: " << matches_total << '\n';
    std::cout << "FMS total: " << fms_total << '\n';
    std::cout << "End." << std::endl;

    return ok ? 0 : 1;
}
