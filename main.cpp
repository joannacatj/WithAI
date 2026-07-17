#include <algorithm>
#include <chrono>
#include <cstring>
#include <iostream>
#include <memory>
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


int main(int argc, char** argv) {
    CLI::App app{"App description"};

    std::string query_path, data_path, method = "BFS-DFS", neug_dir;
    bool filtering_3rd = true, adaptive_ordering = true, load_balancing = true;
    bool find_first = false, strict_memory = false, layer_expansion = false, no_cublas = false, fusion = false, no_all = false, device_callable = false;
    uint32_t filtering_order_start_v = UINT32_MAX;
    uint32_t gpu_num = 0u;
    int neug_depth = 0;
    app.add_option("-q", query_path, "query graph path")->required();
    app.add_option("-d", data_path, "data graph path")->required();
    app.add_option("-m", method, "enumeration method");
    app.add_option("--f3", filtering_3rd, "enable the third filtering step or not");
    app.add_option("--f3start", filtering_order_start_v, "start vertex of the third filtering step");
    app.add_option("--ao", adaptive_ordering, "enable adaptive ordering or not");
    app.add_option("--lb", load_balancing, "enable load balancing or not");
    app.add_option("--gpu", gpu_num, "gpu number");
    app.add_option("--neug-dir,--neugn-dir", neug_dir, "NeuGN export directory");
    app.add_option("--neug-depth,--neugn-depth", neug_depth, "number of groups/layers reranked by NeuGN");
    app.add_flag("--strict-memory", strict_memory, "chunk NeuGN logits buffers to reduce peak GPU memory usage");
    app.add_flag("--layer", layer_expansion, "expand query vertices one layer at a time with NeuGN reranking; bypass plan Group scheduling");
    app.add_flag("--find-first", find_first, "stop after the first complete match is found and report FMS");
    app.add_flag("--no-cublas", no_cublas, "run NeuGN linear layers with handwritten CUDA kernels instead of cuBLAS");
    app.add_flag("--fusion", fusion, "overlap chunked NeuGN inference with join expansion using CUDA streams");
    app.add_flag("--no-all", no_all, "avoid materializing full rows*vocab NeuGN logits; gather only candidate scores");
    app.add_flag("--device-callable", device_callable, "route NeuGN Linear ops through a device-callable Tensor Core WMMA baseline wrapper");

    CLI11_PARSE(app, argc, argv);

    cudaSetDevice(gpu_num);
    copyConfig(adaptive_ordering, load_balancing);

    /*************** read graph ***************/
    std::unordered_map<uint32_t, uint32_t> label_map;

    Graph query_graph(query_path, label_map);
    Graph data_graph(data_path, label_map);
    GraphGPU query_graph_gpu(query_graph);
    GraphGPU data_graph_gpu(data_graph);
    GraphUtils query_utils;
    query_utils.Set(query_graph);

    copyGraphMeta(query_graph, data_graph, query_utils);

    /*************** filtering ***************/
    HashedTries hashed_tries {};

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

    Plan plan(query_graph, manager.h_compacted_vs_sizes_, method);

    plan.Print(query_graph);

    /*************** memory pool ***************/
    std::cout << '\n';
    MEM_INIT();
    PRINT_MEM_INFO("Before Allocation");

    MemPool pool {};
    pool.Alloc(MAX_RES_MEM_SPACE / sizeof(uint32_t));
    PoolElem res = pool.TryMax();
    unsigned long long int res_size = 0;
    unsigned long long int fms = 0;

    PRINT_MEM_INFO("After allocation");
    std::cout << std::endl;;

    /*************** enumeration ***************/
    if (neug_dir.empty() || neug_depth <= 0)
    {
        if (layer_expansion)
        {
            matchDFSGroupLayerSchedule(manager, plan, pool, res, res_size, find_first, &fms);
        }
        else
        {
            matchDFSGroup(manager, plan, pool, res, res_size, find_first, &fms);
        }
    }
    else
    {
        cudaSetDevice(gpu_num);
        std::unique_ptr<NeuGNCudaModel> neug_model = std::make_unique<NeuGNCudaModel>();
        neug_model->set_use_cublas(!no_cublas);
        neug_model->set_device_callable(device_callable);
        neug_model->load_model(neug_dir);
        matchDFSGroupNeuGN(manager, plan, pool, res, res_size, *neug_model, neug_depth, layer_expansion, strict_memory, find_first, &fms, fusion, no_all);
    }

    std::cout << "# Matches: " << (find_first ? (res_size > 0 ? 1 : 0) : res_size) << '\n';
    if (find_first)
    {
        std::cout << "FMS: " << fms << '\n';
    }
    std::cout << "End." << std::endl;

    pool.Free();
    manager.DeallocateTries(hashed_tries);
}
