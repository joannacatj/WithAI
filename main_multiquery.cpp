#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <memory>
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
#include "neugn/neug_model.hpp"

namespace seq_single {
using Clock = std::chrono::high_resolution_clock;

static double elapsed_ms_since(const Clock::time_point& start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

static std::vector<std::string> discover_query_files(const std::string& query_path, int max_queries) {
    namespace fs = std::filesystem;
    std::vector<std::string> qfiles;
    fs::path qp(query_path);
    if (fs::is_directory(qp)) {
        for (const auto& entry : fs::directory_iterator(qp)) {
            if (entry.is_regular_file()) {
                qfiles.push_back(entry.path().string());
            }
        }
        std::sort(qfiles.begin(), qfiles.end());
    } else {
        qfiles.push_back(query_path);
    }
    if (max_queries > 0 && static_cast<int>(qfiles.size()) > max_queries) {
        qfiles.resize(static_cast<size_t>(max_queries));
    }
    return qfiles;
}

struct RunOptions {
    std::string data_path;
    std::string method = "BFS-DFS";
    bool filtering_3rd = true;
    bool adaptive_ordering = true;
    bool load_balancing = true;
    uint32_t filtering_order_start_v = UINT32_MAX;
    bool find_first = false;
    bool strict_memory = false;
    bool layer_expansion = false;
    bool fusion = false;
    bool no_all = false;
    int neug_depth = 0;
};

struct QuerySeqStats {
    double full_wall_ms = 0.0;          // graph loading + filtering + plan + allocation + matching + cleanup
    double setup_wall_ms = 0.0;         // graph loading + filtering + plan + allocation before enumeration
    double match_call_wall_ms = 0.0;    // wall time spent inside matchDFSGroup*/matchDFSGroupNeuGN call
    unsigned long long matches = 0ull;
    unsigned long long fms = 0ull;
};

static bool run_one_query_sequential(
    const std::string& query_file,
    const RunOptions& opt,
    NeuGNCudaModel* neug_model,
    size_t query_index,
    size_t query_count,
    QuerySeqStats& out
) {
    std::cout << "\n========== [seq-single query] " << query_index << " / " << query_count
              << " file=" << query_file << " ==========" << std::endl;

    const auto query_full_start = Clock::now();
    const auto setup_start = Clock::now();

    std::unordered_map<uint32_t, uint32_t> label_map;

    /*************** read graph ***************/
    Graph query_graph(query_file, label_map);
    Graph data_graph(opt.data_path, label_map);
    GraphGPU query_graph_gpu(query_graph);
    GraphGPU data_graph_gpu(data_graph);
    GraphUtils query_utils;
    query_utils.Set(query_graph);

    copyGraphMeta(query_graph, data_graph, query_utils);

    /*************** filtering ***************/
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

    /*************** memory pool ***************/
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

    out.setup_wall_ms = elapsed_ms_since(setup_start);

    /*************** enumeration ***************/
    const auto match_start = Clock::now();
    if (neug_model == nullptr || opt.neug_depth <= 0) {
        if (opt.layer_expansion) {
            matchDFSGroupLayerSchedule(manager, plan, pool, res, res_size, opt.find_first, &fms);
        } else {
            matchDFSGroup(manager, plan, pool, res, res_size, opt.find_first, &fms);
        }
    } else {
        matchDFSGroupNeuGN(
            manager,
            plan,
            pool,
            res,
            res_size,
            *neug_model,
            opt.neug_depth,
            opt.layer_expansion,
            opt.strict_memory,
            opt.find_first,
            &fms,
            opt.fusion,
            opt.no_all);
    }
    cudaErrorCheck(cudaDeviceSynchronize());
    out.match_call_wall_ms = elapsed_ms_since(match_start);

    out.matches = opt.find_first ? (res_size > 0 ? 1ull : 0ull) : res_size;
    out.fms = opt.find_first ? fms : 0ull;

    std::cout << "# Matches: " << out.matches << '\n';
    if (opt.find_first) {
        std::cout << "FMS: " << out.fms << '\n';
    }

    pool.Free();
    manager.DeallocateTries(hashed_tries);
    cudaErrorCheck(cudaDeviceSynchronize());

    out.full_wall_ms = elapsed_ms_since(query_full_start);

    std::cout << "[seq-single query summary] file=" << query_file << '\n'
              << "  Full query process time (ms): " << std::fixed << std::setprecision(3) << out.full_wall_ms << '\n'
              << "  Setup time before matching (ms): " << out.setup_wall_ms << '\n'
              << "  Matching call wall time (ms): " << out.match_call_wall_ms << '\n'
              << "  Matches: " << out.matches << '\n';
    if (opt.find_first) {
        std::cout << "  FMS: " << out.fms << '\n';
    }

    return true;
}

} // namespace seq_single

int main(int argc, char** argv) {
    CLI::App app{"Sequential single-query runner over every query file under -q"};

    std::string query_path;
    std::string data_path;
    std::string method = "BFS-DFS";
    std::string neug_dir;
    bool filtering_3rd = true;
    bool adaptive_ordering = true;
    bool load_balancing = true;
    bool find_first = false;
    bool strict_memory = false;
    bool layer_expansion = false;
    bool no_cublas = false;
    bool fusion = false;
    bool no_all = false;
    bool device_callable = false;
    uint32_t filtering_order_start_v = UINT32_MAX;
    uint32_t gpu_num = 0u;
    int neug_depth = 0;
    int max_queries = 0;

    // Accepted for command-line compatibility with EGSM_mq_realctx; ignored here.
    int ignored_active_slots = 0;
    unsigned long long ignored_post_overlap_min_rows = 0ull;
    bool ignored_post_overlap_join = false;
    bool ignored_no_post_overlap_join = false;

    app.add_option("-q,--query", query_path, "query graph file or directory")->required();
    app.add_option("-d,--data", data_path, "data graph path")->required();
    app.add_option("-m,--method", method, "enumeration method");
    app.add_option("--f3", filtering_3rd, "enable the third filtering step or not");
    app.add_option("--f3start", filtering_order_start_v, "start vertex of the third filtering step");
    app.add_option("--ao", adaptive_ordering, "enable adaptive ordering or not");
    app.add_option("--lb", load_balancing, "enable load balancing or not");
    app.add_option("-g,--gpu", gpu_num, "gpu number");
    app.add_option("--neug-dir,--neugn-dir", neug_dir, "NeuGN export directory");
    app.add_option("--neug-depth,--neugn-depth", neug_depth, "number of groups/layers reranked by NeuGN");
    app.add_flag("--strict-memory", strict_memory, "chunk NeuGN logits buffers to reduce peak GPU memory usage");
    app.add_flag("--layer", layer_expansion, "expand query vertices one layer at a time with NeuGN reranking; bypass plan Group scheduling");
    app.add_flag("--find-first", find_first, "stop after the first complete match is found and report FMS");
    app.add_flag("--no-cublas", no_cublas, "run NeuGN linear layers with handwritten CUDA kernels instead of cuBLAS");
    app.add_flag("--fusion", fusion, "overlap chunked NeuGN inference with join expansion using CUDA streams");
    app.add_flag("--no-all", no_all, "avoid materializing full rows*vocab NeuGN logits; gather only candidate scores");
    app.add_flag("--device-callable", device_callable, "route NeuGN Linear ops through a device-callable Tensor Core WMMA baseline wrapper");
    app.add_option("--seq-max-queries,--mq-max-queries", max_queries, "Limit number of query files processed from -q directory; 0 means all");

    // Compatibility-only MQ flags. They are intentionally ignored because this executable is sequential single-query.
    app.add_option("--mq-active-slots", ignored_active_slots, "Ignored by EGSM_seq_single; accepted for command compatibility");
    app.add_option("--mq-post-overlap-min-rows", ignored_post_overlap_min_rows, "Ignored by EGSM_seq_single; accepted for command compatibility");
    app.add_flag("--mq-post-overlap-join", ignored_post_overlap_join, "Ignored by EGSM_seq_single; accepted for command compatibility");
    app.add_flag("--no-mq-post-overlap-join", ignored_no_post_overlap_join, "Ignored by EGSM_seq_single; accepted for command compatibility");

    CLI11_PARSE(app, argc, argv);

    cudaErrorCheck(cudaSetDevice(gpu_num));
    copyConfig(adaptive_ordering, load_balancing);

    std::vector<std::string> qfiles = seq_single::discover_query_files(query_path, max_queries);
    if (qfiles.empty()) {
        std::cerr << "No query files found: " << query_path << '\n';
        return 1;
    }

    std::cout << "[seq-single setup] discovered " << qfiles.size()
              << " query file(s); processing sequentially as independent single-query runs.\n";
    std::cout << "[seq-single setup] data=" << data_path
              << " | neug_depth=" << neug_depth
              << " | find_first=" << (find_first ? "true" : "false")
              << " | layer=" << (layer_expansion ? "true" : "false")
              << " | no_all=" << (no_all ? "true" : "false")
              << " | no_cublas=" << (no_cublas ? "true" : "false")
              << " | device_callable=" << (device_callable ? "true" : "false") << '\n';

    const auto global_start = seq_single::Clock::now();

    std::unique_ptr<NeuGNCudaModel> neug_model;
    double model_load_ms = 0.0;
    if (!neug_dir.empty() && neug_depth > 0) {
        const auto model_start = seq_single::Clock::now();
        neug_model = std::make_unique<NeuGNCudaModel>();
        neug_model->set_use_cublas(!no_cublas);
        neug_model->set_device_callable(device_callable);
        neug_model->load_model(neug_dir);
        cudaErrorCheck(cudaDeviceSynchronize());
        model_load_ms = seq_single::elapsed_ms_since(model_start);
        std::cout << "[seq-single setup] NeuGN model load time (ms): "
                  << std::fixed << std::setprecision(3) << model_load_ms << '\n';
    }

    seq_single::RunOptions opt;
    opt.data_path = data_path;
    opt.method = method;
    opt.filtering_3rd = filtering_3rd;
    opt.adaptive_ordering = adaptive_ordering;
    opt.load_balancing = load_balancing;
    opt.filtering_order_start_v = filtering_order_start_v;
    opt.find_first = find_first;
    opt.strict_memory = strict_memory;
    opt.layer_expansion = layer_expansion;
    opt.fusion = fusion;
    opt.no_all = no_all;
    opt.neug_depth = neug_depth;

    double query_full_sum_ms = 0.0;
    double setup_sum_ms = 0.0;
    double match_call_sum_ms = 0.0;
    unsigned long long matches_total = 0ull;
    unsigned long long fms_total = 0ull;

    bool ok = true;
    for (size_t i = 0; i < qfiles.size(); ++i) {
        seq_single::QuerySeqStats st;
        ok = seq_single::run_one_query_sequential(
            qfiles[i], opt, neug_model.get(), i, qfiles.size(), st);
        if (!ok) {
            std::cerr << "[seq-single] failed on query file: " << qfiles[i] << '\n';
            break;
        }
        query_full_sum_ms += st.full_wall_ms;
        setup_sum_ms += st.setup_wall_ms;
        match_call_sum_ms += st.match_call_wall_ms;
        matches_total += st.matches;
        fms_total += st.fms;
    }

    cudaErrorCheck(cudaDeviceSynchronize());
    const double global_wall_ms = seq_single::elapsed_ms_since(global_start);

    std::cout << "\n[seq-single global summary]\n";
    std::cout << std::fixed << std::setprecision(3);
    std::cout << "Complete sequential single-query total time (ms): " << global_wall_ms << "\n";
    std::cout << "NeuGN model load time (ms): " << model_load_ms << "\n";
    std::cout << "Query full process time summed (ms): " << query_full_sum_ms << "\n";
    std::cout << "Setup time before matching summed (ms): " << setup_sum_ms << "\n";
    std::cout << "Matching call wall time summed (ms): " << match_call_sum_ms << "\n";
    std::cout << "# Query instances: " << qfiles.size() << "\n";
    std::cout << "# Matches total: " << matches_total << "\n";
    if (find_first) {
        std::cout << "FMS total: " << fms_total << "\n";
    }
    std::cout << "End." << std::endl;

    return ok ? 0 : 1;
}
