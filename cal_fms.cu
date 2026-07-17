#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>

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
#include "neugn/neug_model.hpp"

namespace {

using HostClock = std::chrono::high_resolution_clock;

struct RunResult {
    std::string name;
    unsigned long long matches = 0ull;
    unsigned long long fms = 0ull;
    double wall_ms = 0.0;
};

double elapsed_ms_since(const HostClock::time_point& start) {
    return std::chrono::duration<double, std::milli>(HostClock::now() - start).count();
}

void set_env_force(const std::string& key, const std::string& value) {
#if defined(_WIN32)
    _putenv_s(key.c_str(), value.c_str());
#else
    setenv(key.c_str(), value.c_str(), 1);
#endif
}

std::string ull_to_string(unsigned long long v) {
    std::ostringstream oss;
    oss << v;
    return oss.str();
}

void print_divider(const std::string& title) {
    std::cout << "\n========== " << title << " ==========" << std::endl;
}

RunResult run_plain_prefix_then_direct_findfirst(
    const HashedTrieManager& manager,
    const Graph& query_graph,
    const std::string& method,
    unsigned long long completion_chunk_rows,
    int priority_trigger_depth
) {
    print_divider("baseline: plain layer-prefix find-first, no NeuGN, then direct DFS completion");

    // Correct apples-to-apples baseline:
    //   1. use the same Plan/order as the NeuGN run;
    //   2. expand layer-by-layer until priority_trigger_depth;
    //   3. complete the remaining vertices by the same DFS completion path;
    //   4. do not call NeuGN or rewrite candidate order.
    // This isolates the effect of NeuGN candidate ordering from the effect of
    // switching the traversal from direct DFS to layer-by-layer prefix search.
    set_env_force("NEUGN_PRIORITY_COMPLETION", "1");
    set_env_force("NEUGN_PRIORITY_TRIGGER_DEPTH", std::to_string(priority_trigger_depth));
    set_env_force("NEUGN_PRIORITY_CHUNK_ROWS", ull_to_string(completion_chunk_rows));

    Plan plan(query_graph, manager.h_compacted_vs_sizes_, method);
    plan.Print(query_graph);

    MEM_INIT();
    PRINT_MEM_INFO("Before baseline allocation");

    MemPool pool{};
    pool.Alloc(MAX_RES_MEM_SPACE / sizeof(uint32_t));
    PoolElem res = pool.TryMax();
    unsigned long long res_size = 0ull;
    unsigned long long fms = 0ull;

    PRINT_MEM_INFO("After baseline allocation");

    const auto start = HostClock::now();
    matchDFSGroupLayerSchedule(manager, plan, pool, res, res_size, true, &fms);
    const double wall_ms = elapsed_ms_since(start);

    RunResult result;
    result.name = "baseline";
    result.matches = (res_size > 0ull ? 1ull : 0ull);
    result.fms = fms;
    result.wall_ms = wall_ms;

    std::cout << "[cal_fms baseline] matches=" << result.matches
              << " fms=" << result.fms
              << " wall_ms=" << std::fixed << std::setprecision(3) << result.wall_ms
              << std::defaultfloat
              << " priority_trigger_depth=" << priority_trigger_depth
              << " completion_chunk_rows=" << completion_chunk_rows
              << " order=plain-no-neugn"
              << std::endl;

    pool.Free();
    return result;
}

RunResult run_neugn_depth_then_direct_findfirst(
    const HashedTrieManager& manager,
    const Graph& query_graph,
    const std::string& method,
    NeuGNCudaModel& neug_model,
    int neug_depth,
    bool strict_memory,
    bool no_all,
    unsigned long long completion_chunk_rows,
    int priority_trigger_depth
) {
    print_divider("NeuGN-guided find-first: prefix layers then direct DFS completion");

    // Force the existing layer-schedule path to do exactly what this tool is for:
    // The Plan uses method=DFS by default, matching original EGSM find-first semantics.
    //   1. layer 0 seed expansion;
    //   2. use NeuGN candidate scoring while old_mapped < neug_depth;
    //   3. once target_depth reaches priority_trigger_depth, immediately complete
    //      all remaining query vertices with the original DFS kernel from the
    //      current frontier.
    // With a very large chunk_rows this becomes one direct DFS completion launch
    // over the whole frontier, unless the frontier itself is empty.
    set_env_force("NEUGN_PRIORITY_COMPLETION", "1");
    set_env_force("NEUGN_PRIORITY_TRIGGER_DEPTH", std::to_string(priority_trigger_depth));
    set_env_force("NEUGN_PRIORITY_CHUNK_ROWS", ull_to_string(completion_chunk_rows));

    Plan plan(query_graph, manager.h_compacted_vs_sizes_, method);
    plan.Print(query_graph);

    MEM_INIT();
    PRINT_MEM_INFO("Before NeuGN allocation");

    MemPool pool{};
    pool.Alloc(MAX_RES_MEM_SPACE / sizeof(uint32_t));
    PoolElem res = pool.TryMax();
    unsigned long long res_size = 0ull;
    unsigned long long fms = 0ull;

    PRINT_MEM_INFO("After NeuGN allocation");

    const auto start = HostClock::now();
    matchDFSGroupNeuGN(
        manager,
        plan,
        pool,
        res,
        res_size,
        neug_model,
        neug_depth,
        true,          // layer_expansion: first neug_depth layers can use NeuGN.
        strict_memory,
        true,          // find_first
        &fms,
        false,         // fusion disabled here; this tool measures ordering/FMS, not stream overlap.
        no_all);
    const double wall_ms = elapsed_ms_since(start);

    RunResult result;
    result.name = "neugn";
    result.matches = (res_size > 0ull ? 1ull : 0ull);
    result.fms = fms;
    result.wall_ms = wall_ms;

    std::cout << "[cal_fms neugn] matches=" << result.matches
              << " fms=" << result.fms
              << " wall_ms=" << std::fixed << std::setprecision(3) << result.wall_ms
              << std::defaultfloat
              << " neug_depth=" << neug_depth
              << " priority_trigger_depth=" << priority_trigger_depth
              << " completion_chunk_rows=" << completion_chunk_rows
              << std::endl;

    pool.Free();
    return result;
}

void print_summary(const RunResult* baseline, const RunResult* neugn) {
    print_divider("cal_fms summary");

    if (baseline != nullptr) {
        std::cout << "baseline_matches=" << baseline->matches
                  << " baseline_fms=" << baseline->fms
                  << " baseline_wall_ms=" << std::fixed << std::setprecision(3) << baseline->wall_ms
                  << std::defaultfloat << std::endl;
    }

    if (neugn != nullptr) {
        std::cout << "neugn_matches=" << neugn->matches
                  << " neugn_fms=" << neugn->fms
                  << " neugn_wall_ms=" << std::fixed << std::setprecision(3) << neugn->wall_ms
                  << std::defaultfloat << std::endl;
    }

    if (baseline != nullptr && neugn != nullptr) {
        const long long delta = static_cast<long long>(baseline->fms) - static_cast<long long>(neugn->fms);
        std::cout << "fms_delta_baseline_minus_neugn=" << delta << std::endl;

        if (baseline->fms > 0ull) {
            const double reduction = 100.0 * static_cast<double>(delta) / static_cast<double>(baseline->fms);
            const double ratio = static_cast<double>(neugn->fms) / static_cast<double>(baseline->fms);
            std::cout << "fms_reduction_percent=" << std::fixed << std::setprecision(3) << reduction << std::endl;
            std::cout << "fms_ratio_neugn_over_baseline=" << std::fixed << std::setprecision(6) << ratio << std::endl;
            std::cout << std::defaultfloat;
        }

        if (baseline->matches != neugn->matches) {
            std::cout << "[cal_fms warning] match existence differs between baseline and NeuGN-guided run."
                      << " This indicates a correctness issue or a timeout/early-stop semantic difference,"
                      << " not merely an FMS improvement." << std::endl;
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    CLI::App app{"Compare find-first FMS before and after NeuGN candidate ordering."};

    std::string query_path;
    std::string data_path;
    // Use DFS plan order by default, but both compared runs use the same
    // layer-by-layer prefix expansion until --priority-trigger-depth, then the
    // same DFS completion.  This avoids comparing NeuGN-prefix search against
    // a different direct-DFS traversal.
    std::string method = "DFS";
    std::string neug_dir;

    bool filtering_3rd = true;
    bool adaptive_ordering = true;
    bool load_balancing = true;
    bool strict_memory = false;
    bool no_all = false;
    bool no_cublas = false;
    bool device_callable = false;
    bool skip_baseline = false;
    bool skip_neugn = false;

    uint32_t filtering_order_start_v = UINT32_MAX;
    uint32_t gpu_num = 0u;
    int neug_depth = 4;
    int priority_trigger_depth = 4;

    // Default: one direct completion launch over the whole frontier.  This keeps
    // the measurement close to "prefix NeuGN, then DFS once to the end".
    unsigned long long completion_chunk_rows = 18446744073709551615ull;

    app.add_option("-q", query_path, "query graph path")->required();
    app.add_option("-d", data_path, "data graph path")->required();
    app.add_option("-m", method, "plan order method; default DFS. Both runs use layer-prefix + DFS completion");
    app.add_option("--f3", filtering_3rd, "enable the third filtering step or not");
    app.add_option("--f3start", filtering_order_start_v, "start vertex of the third filtering step");
    app.add_option("--ao", adaptive_ordering, "enable adaptive ordering or not");
    app.add_option("--lb", load_balancing, "enable load balancing or not");
    app.add_option("--gpu", gpu_num, "GPU number visible inside CUDA_VISIBLE_DEVICES");

    app.add_option("--neug-dir,--neugn-dir", neug_dir, "NeuGN export directory; required unless --no-neugn is set");
    app.add_option("--neug-depth,--neugn-depth", neug_depth, "number of prefix layers reranked by NeuGN");
    app.add_option("--priority-trigger-depth", priority_trigger_depth,
                   "depth at which to stop prefix expansion and complete remaining vertices by DFS");
    app.add_option("--completion-chunk-rows", completion_chunk_rows,
                   "frontier rows per direct DFS completion chunk; default is ULLONG_MAX, effectively one chunk");

    app.add_flag("--strict-memory", strict_memory, "chunk NeuGN logits buffers to reduce peak GPU memory usage");
    app.add_flag("--no-all", no_all, "use compact candidate-only NeuGN scores instead of full rows*vocab logits");
    app.add_flag("--no-cublas", no_cublas, "run NeuGN linear layers with handwritten CUDA kernels instead of cuBLAS");
    app.add_flag("--device-callable", device_callable, "route NeuGN Linear ops through device-callable WMMA/BF16 path");
    app.add_flag("--no-baseline", skip_baseline, "skip baseline run");
    app.add_flag("--no-neugn", skip_neugn, "skip NeuGN-guided run");

    CLI11_PARSE(app, argc, argv);

    const bool run_baseline = !skip_baseline;
    const bool run_neugn = !skip_neugn;

    if (!run_baseline && !run_neugn) {
        std::cerr << "Nothing to run: both --no-baseline and --no-neugn were supplied." << std::endl;
        return 1;
    }
    if (run_neugn && neug_dir.empty()) {
        std::cerr << "--neugn-dir is required for the NeuGN-guided run. Use --no-neugn to run baseline only." << std::endl;
        return 1;
    }
    if (neug_depth <= 0) {
        std::cerr << "--neugn-depth must be positive for this FMS comparison tool." << std::endl;
        return 1;
    }
    if (priority_trigger_depth <= 0) {
        priority_trigger_depth = neug_depth;
    }
    priority_trigger_depth = std::max(1, std::min(priority_trigger_depth, static_cast<int>(MAX_VCOUNT)));

    cudaSetDevice(gpu_num);
    copyConfig(adaptive_ordering, load_balancing);

    std::cout << "[cal_fms setup] query=" << query_path
              << " | data=" << data_path
              << " | method=" << method
              << " | baseline=plain-layer-prefix+dfs-completion"
              << " | neugn=neugn-layer-prefix+dfs-completion"
              << " | run_baseline=" << (run_baseline ? "true" : "false")
              << " | run_neugn=" << (run_neugn ? "true" : "false")
              << " | neug_depth=" << neug_depth
              << " | priority_trigger_depth=" << priority_trigger_depth
              << " | completion_chunk_rows=" << completion_chunk_rows
              << std::endl;

    std::unordered_map<uint32_t, uint32_t> label_map;

    Graph query_graph(query_path, label_map);
    Graph data_graph(data_path, label_map);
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
    manager.Filter(hashed_tries, filtering_3rd, filtering_order_start_v);
    TIME_END();
    PRINT_LOCAL_TIME("Filtering");

    manager.GetCardinalities(hashed_tries);
    manager.Print();

    manager.Deallocate();
    query_graph_gpu.Deallocate();
    data_graph_gpu.Deallocate();

    RunResult baseline_result;
    RunResult neug_result;
    RunResult* baseline_ptr = nullptr;
    RunResult* neug_ptr = nullptr;

    if (run_baseline) {
        baseline_result = run_plain_prefix_then_direct_findfirst(
            manager,
            query_graph,
            method,
            completion_chunk_rows,
            priority_trigger_depth);
        baseline_ptr = &baseline_result;
    }

    std::unique_ptr<NeuGNCudaModel> neug_model;
    if (run_neugn) {
        cudaSetDevice(gpu_num);
        neug_model = std::make_unique<NeuGNCudaModel>();
        neug_model->set_use_cublas(!no_cublas);
        neug_model->set_device_callable(device_callable);
        neug_model->load_model(neug_dir);

        neug_result = run_neugn_depth_then_direct_findfirst(
            manager,
            query_graph,
            method,
            *neug_model,
            neug_depth,
            strict_memory,
            no_all,
            completion_chunk_rows,
            priority_trigger_depth);
        neug_ptr = &neug_result;
    }

    print_summary(baseline_ptr, neug_ptr);

    manager.DeallocateTries(hashed_tries);
    std::cout << "End." << std::endl;
    return 0;
}
