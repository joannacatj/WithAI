#include <algorithm>
#include <chrono>
#include <cctype>
#include <climits>
#include <cstdlib>
#include <exception>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <utility>
#include <vector>

#include "utils/globals.h"
#include "utils/helpers.h"
#include "utils/cuda_helpers.h"
#include "utils/mem_pool.h"
#include "graph/graph.h"
#include "processing/plan.h"
#include "processing/join_bfs.h"
#include "structures/hashed_tries.h"
#include "structures/hashed_trie_manager.h"
#include "processing/join_bfs_dfs.h"
#include "neugn/neug_model.hpp"


void copyConfig(
    const bool adaptive_ordering,
    const bool load_balancing
) {
    cudaErrorCheck(cudaMemcpyToSymbol(C_ADAPTIVE_ORDERING, &adaptive_ordering, sizeof(bool)));
    cudaErrorCheck(cudaMemcpyToSymbol(C_LB_ENABLE, &load_balancing, sizeof(bool)));
}

void copyGraphMeta(
    const Graph& query_graph,
    const Graph& data_graph,
    const GraphUtils& query_utils
) {
    NUM_VQ = query_graph.vcount_;
    NUM_EQ = query_graph.ecount_;
    NUM_LQ = query_graph.lcount_;
    NUM_VD = data_graph.vcount_;
    MAX_L_FREQ = data_graph.lfreq_max_;
    memcpy(EIDX, query_utils.eidx_, sizeof(uint8_t) * NUM_VQ * NUM_VQ);
    memcpy(NBRBIT, query_utils.nbrbits_, sizeof(query_mask_t) * NUM_VQ);
    cudaErrorCheck(cudaMemcpyToSymbol(C_NUM_VQ, &NUM_VQ, sizeof(uint32_t)));
    cudaErrorCheck(cudaMemcpyToSymbol(C_NUM_EQ, &NUM_EQ, sizeof(uint32_t)));
    cudaErrorCheck(cudaMemcpyToSymbol(C_NUM_LQ, &NUM_LQ, sizeof(uint32_t)));
    cudaErrorCheck(cudaMemcpyToSymbol(C_NUM_VD, &NUM_VD, sizeof(uint32_t)));
    cudaErrorCheck(cudaMemcpyToSymbol(C_MAX_L_FREQ, &MAX_L_FREQ, sizeof(uint32_t)));
    cudaErrorCheck(cudaMemcpyToSymbol(C_ORDER_OFFS, query_graph.offsets_, sizeof(uint32_t) * (NUM_VQ + 1)));
    cudaErrorCheck(cudaMemcpyToSymbol(C_UTILS, &query_utils, sizeof(GraphUtils)));
    cudaErrorCheck(cudaDeviceSynchronize());
}

void copyTries(const HashedTries& hashed_tries)
{
    cudaErrorCheck(cudaMemcpyToSymbol(tries, &hashed_tries, sizeof(HashedTries)));
}

namespace {
using HostClock = std::chrono::high_resolution_clock;

double elapsedMsSince(const HostClock::time_point& start)
{
    return std::chrono::duration<double, std::milli>(HostClock::now() - start).count();
}

void printMatchingTimingSummary(
    double matching_total_ms,
    double join_kernel_total_ms,
    bool print_neugn,
    double neugn_total_ms = 0.0,
    double neugn_input_build_ms = 0.0,
    double neugn_inference_ms = 0.0,
    double neugn_logits_copy_ms = 0.0,
    bool no_all = false
) {
    const std::streamsize old_precision = std::cout.precision();
    const std::ios::fmtflags old_flags = std::cout.flags();

    std::cout << std::fixed << std::setprecision(3);
    std::cout << "Complete matching total time (ms): "
              << matching_total_ms
              << " (host wall, end-to-end)\n";
    std::cout << "Join kernel total time (ms): "
              << join_kernel_total_ms
              << " (cuda event, join kernels only)\n";
    if (print_neugn)
    {
        std::cout << "NeuGN total time (ms): "
                  << neugn_total_ms
                  << (no_all ? " (host wall, input build + forward + compact score gather)\n"
                             : " (host wall, input build + forward + logits copy)\n");
        std::cout << "  NeuGN input build time (ms): "
                  << neugn_input_build_ms
                  << " (host wall)\n";
        std::cout << "  NeuGN model inference GPU time (ms): "
                  << neugn_inference_ms
                  << " (cuda event, forward kernels)\n";
        if (no_all)
        {
            std::cout << "  NeuGN compact score gather GPU time (ms): "
                      << neugn_logits_copy_ms
                      << " (cuda event, candidate-score gather)\n";
        }
        else
        {
            std::cout << "  NeuGN logits D2D copy GPU time (ms): "
                      << neugn_logits_copy_ms
                      << " (cuda event, output materialization)\n";
        }
    }

    std::cout.flags(old_flags);
    std::cout.precision(old_precision);
}
}


static bool isNeuGNCompatibleWithCurrentQuery(
    const HashedTrieManager& manager,
    const NeuGNCudaModel& neug_model,
    std::string& reason
) {
    std::ostringstream oss;
    bool ok = true;
    const int query_vertices = static_cast<int>(manager.query_.vcount_);
    const int expected_vocab = static_cast<int>(NUM_VD) + 2;

    // Runtime num_nodes/num_edges/token_len are now derived from the current query.
    // Only true model architectural limits remain here.
    const int subnode_vocab = neug_model.subnode_vocab_size();
    if (subnode_vocab > 0 && subnode_vocab < query_vertices) {
        if (!ok) oss << "; ";
        oss << "subnode_vocab_size=" << subnode_vocab
            << " < query_vertex_count=" << query_vertices;
        ok = false;
    }
    const int pos_vocab = neug_model.position_vocab_size();
    if (pos_vocab <= 1) {
        if (!ok) oss << "; ";
        oss << "decoder.pos_embeddings.pe is missing or too small";
        ok = false;
    }
    if (neug_model.vocab_size() != expected_vocab) {
        if (!ok) oss << "; ";
        oss << "output_dim=" << neug_model.vocab_size()
            << " != data_graph_vertex_count+2=" << expected_vocab;
        ok = false;
    }
    if (neug_model.token_vocab_size() > 0 && neug_model.token_vocab_size() < expected_vocab) {
        if (!ok) oss << "; ";
        oss << "token_vocab_size=" << neug_model.token_vocab_size()
            << " < data_graph_vertex_count+2=" << expected_vocab;
        ok = false;
    }
    const int label_vocab = neug_model.encoder_label_vocab_size();
    if (label_vocab <= 0) {
        if (!ok) oss << "; ";
        oss << "encoder.value_embedding.weight missing";
        ok = false;
    } else if (neug_model.graph_value_num() != label_vocab) {
        if (!ok) oss << "; ";
        oss << "graph_value_num=" << neug_model.graph_value_num()
            << " != encoder.value_embedding rows=" << label_vocab;
        ok = false;
    }
    for (uint32_t i = 0; i < manager.query_.vcount_ && label_vocab > 0; ++i) {
        try {
            const uint32_t raw_label = manager.query_.raw_vlabels_ ? manager.query_.raw_vlabels_[i] : manager.query_.vlabels_[i];
            (void)neug_model.map_raw_label_to_encoder_id(raw_label, manager.query_.vlabels_[i]);
        } catch (const std::exception& e) {
            if (!ok) oss << "; ";
            oss << e.what();
            ok = false;
            break;
        }
    }

    if (!ok) reason = oss.str();
    return ok;
}

void matchDFSGroup(
    const HashedTrieManager& manager,
    Plan& plan,
    MemPool& pool,
    PoolElem& res,
    unsigned long long int& res_size,
    bool find_first,
    unsigned long long int *fms
) {
    const auto matching_total_start = HostClock::now();
    TIME_INIT();

    /*************** initialization ***************/
    // copy constant variables
    cudaErrorCheck(cudaMemcpyToSymbol(c_plan, &plan, sizeof(Plan)));
    cudaErrorCheck(cudaMemcpyToSymbol(C_MEMPOOL, &pool, sizeof(MemPool)));

    // initialize temp variables
    uint8_t first_u = plan.start_vertex_id_;
    uint32_t first_min_off = manager.GetFirstMinOff(plan.start_vertex_id_);
    InitialOrder initial_order;
    memset(&initial_order, UINT8_MAX, sizeof(uint8_t) * MAX_VCOUNT);
    uint32_t *lb_triggered;
    cudaErrorCheck(cudaMalloc(&lb_triggered, sizeof(uint32_t)));
    cudaErrorCheck(cudaMemset(lb_triggered, 0u, sizeof(uint32_t)));

    // initialize results
    PoolElem new_res = pool.TryMax();
    unsigned long long int *new_res_size;
    cudaErrorCheck(cudaMalloc(&new_res_size, sizeof(unsigned long long int)));
    cudaErrorCheck(cudaMemset(new_res_size, 0u, sizeof(unsigned long long int)));

    uint32_t *find_first_flag = nullptr;
    unsigned long long int *d_fms_counter = nullptr;
    if (find_first)
    {
        cudaErrorCheck(cudaMalloc(&find_first_flag, sizeof(uint32_t)));
        cudaErrorCheck(cudaMemset(find_first_flag, 0u, sizeof(uint32_t)));
        cudaErrorCheck(cudaMalloc(&d_fms_counter, sizeof(unsigned long long int)));
        cudaErrorCheck(cudaMemset(d_fms_counter, 0u, sizeof(unsigned long long int)));
    }
    cudaErrorCheck(cudaDeviceSynchronize());

    uint32_t num_finished_groups = 0u;
    uint32_t num_mapped_vs = 1u, old_num_mapped_vs = 1u;
    unsigned long long int h_max_new_res_size = pool.GetFree();
    unsigned long long int h_new_res_size = 0ull;
    bool found_first = false;

    /*************** get the matches of the first vertex ***************/
    const unsigned long long int first_candidate_count =
        static_cast<unsigned long long int>(manager.h_compacted_vs_sizes_[first_min_off]);
    unsigned long long int num_warps = DIV_CEIL(first_candidate_count, WARP_SIZE);
    uint32_t *pending_count;
    cudaErrorCheck(cudaMalloc(&pending_count, sizeof(uint32_t)));
    cudaErrorCheck(cudaMemset(pending_count, 0u, sizeof(uint32_t)));

    const bool first_group_is_complete = find_first && (NUM_VQ == 1u);
    const unsigned long long int first_kernel_limit = first_group_is_complete ? 1ull : pool.capability_;

    // Empty-candidate guard.
    // If filtering produces no candidate vertices for the first/search-start query
    // vertex, the correct exact result is immediately #Matches = 0.  Do not launch
    // joinDFSGroupKernel with gridDim.x == 0, because CUDA reports this as
    // "invalid configuration argument".
    if (first_candidate_count == 0ull || num_warps == 0ull)
    {
        std::cout << "[EGSM empty-candidate guard] first group has zero candidate vertices"
                  << " | query_vertex=" << static_cast<unsigned int>(first_u)
                  << " | first_min_off=" << static_cast<unsigned int>(first_min_off)
                  << " | first_candidate_count=" << first_candidate_count
                  << " | return #Matches=0" << std::endl;
        res_size = 0ull;
        goto MATCH_DFS_GROUP_FINISH;
    }

    TIME_START();
    joinDFSGroupKernel<<<DIV_CEIL(num_warps, JOIN_WARP_PER_BLOCK), JOIN_BLOCK_DIM>>>(
        res, num_warps,
        new_res, first_kernel_limit, new_res_size,
        initial_order, first_u, first_min_off,
        num_mapped_vs, true, pending_count, lb_triggered,
        first_group_is_complete, find_first, find_first_flag, d_fms_counter
    );
    cudaErrorCheck(cudaGetLastError());
    cudaErrorCheck(cudaDeviceSynchronize());
    TIME_END();
    PRINT_LOCAL_TIME("Finish group " + std::to_string(num_finished_groups));

    cudaErrorCheck(cudaMemcpy(&h_new_res_size, new_res_size, sizeof(unsigned long long int), cudaMemcpyDeviceToHost));

    if (first_group_is_complete && h_new_res_size > 0ull)
    {
        res = new_res;
        res_size = 1ull;
        found_first = true;
        goto MATCH_DFS_GROUP_FINISH;
    }

    std::cout << "Group " << num_finished_groups << " # partial results: " << h_new_res_size << std::endl;
    pool.Push(h_new_res_size * num_mapped_vs);
    res = new_res;
    res_size = h_new_res_size;

    plan.AddGroup(num_finished_groups, initial_order);
    num_finished_groups ++;

    /*************** join a group at a time ***************/

    while (num_finished_groups < plan.mask_size_)
    {
        if (res_size == 0ull)
        {
            break;
        }

        cudaErrorCheck(cudaMemset(new_res_size, 0u, sizeof(unsigned long long int)));
        cudaErrorCheck(cudaDeviceSynchronize());

        new_res = pool.TryMax();
        num_mapped_vs += popc(plan.masks_[num_finished_groups]);
        h_max_new_res_size = pool.GetFree() / num_mapped_vs;

        const bool current_group_is_complete = find_first && (num_mapped_vs == NUM_VQ);
        const unsigned long long int kernel_limit = current_group_is_complete ? 1ull : h_max_new_res_size;

        TIME_START();
        joinDFSGroupKernel<<<DIV_CEIL(res_size, JOIN_WARP_PER_BLOCK), JOIN_BLOCK_DIM>>>(
            res, res_size,
            new_res, kernel_limit, new_res_size,
            initial_order, UINT8_MAX, UINT8_MAX,
            num_mapped_vs, true, pending_count, lb_triggered,
            current_group_is_complete, find_first, find_first_flag, d_fms_counter
        );
        cudaErrorCheck(cudaGetLastError());
        cudaErrorCheck(cudaDeviceSynchronize());
        TIME_END();

        cudaErrorCheck(cudaMemcpy(&h_new_res_size, new_res_size, sizeof(unsigned long long int), cudaMemcpyDeviceToHost));

        if (current_group_is_complete && h_new_res_size > 0ull)
        {
            res = new_res;
            res_size = 1ull;
            found_first = true;
            goto MATCH_DFS_GROUP_FINISH;
        }

        if (h_new_res_size >= h_max_new_res_size)
        {
            PRINT_LOCAL_TIME("Stop group " + std::to_string(num_finished_groups));
            std::cout << "Combine remaining groups." << std::endl;
            break;
        }
        
        pool.Push(h_new_res_size * num_mapped_vs);
        pool.Pop(res_size * old_num_mapped_vs);
        res = new_res;
        res_size = h_new_res_size;

        plan.AddGroup(num_finished_groups, initial_order);
        PRINT_LOCAL_TIME("Finish group " + std::to_string(num_finished_groups));
        std::cout << "Group " << num_finished_groups << " # partial results: " << h_new_res_size << std::endl;

        num_finished_groups ++;
        old_num_mapped_vs = num_mapped_vs;
    }

    /*************** join all remaining query vertices ***************/
    if (!found_first && res_size > 0ull && num_finished_groups < plan.mask_size_)
    {
        cudaErrorCheck(cudaMemset(new_res_size, 0u, sizeof(unsigned long long int)));
        cudaErrorCheck(cudaDeviceSynchronize());

        const unsigned long long int final_kernel_limit = find_first ? 1ull : h_max_new_res_size;

        TIME_START();
        joinDFSGroupKernel<<<DIV_CEIL(res_size, JOIN_WARP_PER_BLOCK), JOIN_BLOCK_DIM>>>(
            res, res_size,
            new_res, final_kernel_limit, new_res_size,
            initial_order, UINT8_MAX, UINT8_MAX,
            NUM_VQ, find_first ? true : false, pending_count, lb_triggered,
            find_first, find_first, find_first_flag, d_fms_counter
        );
        cudaErrorCheck(cudaGetLastError());
        cudaErrorCheck(cudaDeviceSynchronize());
        TIME_END();

        cudaErrorCheck(cudaMemcpy(&h_new_res_size, new_res_size, sizeof(unsigned long long int), cudaMemcpyDeviceToHost));

        PRINT_LOCAL_TIME("Finish last group");

        // pool.push(h_max_new_res_size * num_mapped_vs);
        // pool.pop(res_size * old_num_mapped_vs);
        // res = new_res;
        if (find_first && h_new_res_size > 0ull)
        {
            res = new_res;
            res_size = 1ull;
            found_first = true;
        }
        else
        {
            res_size = h_new_res_size;
        }
    }

MATCH_DFS_GROUP_FINISH:
    cudaErrorCheck(cudaDeviceSynchronize());
    const double matching_total_ms = elapsedMsSince(matching_total_start);

    std::cout << '\n';
    printMatchingTimingSummary(matching_total_ms, static_cast<double>(total_kernel), false);

    uint32_t h_lb_triggered;
    cudaErrorCheck(cudaMemcpy(&h_lb_triggered, lb_triggered, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    std::cout << "Triggered Load Balancing: " << (h_lb_triggered > 0 ? "true" : "false") << '\n';

    if (find_first && fms != nullptr)
    {
        cudaErrorCheck(cudaMemcpy(fms, d_fms_counter, sizeof(unsigned long long int), cudaMemcpyDeviceToHost));
    }

    cudaErrorCheck(cudaFree(lb_triggered));
    cudaErrorCheck(cudaFree(pending_count));
    cudaErrorCheck(cudaFree(new_res_size));
    if (find_first_flag != nullptr) cudaErrorCheck(cudaFree(find_first_flag));
    if (d_fms_counter != nullptr) cudaErrorCheck(cudaFree(d_fms_counter));
}

// Compatibility overload: some EGSM trees declare matchDFSGroup with an extra
// load-balancing / mode integer in execution.h and main.cpp. The plain EGSM
// implementation does not need this argument, so keep the existing 7-argument
// implementation and route the 8-argument symbol here to avoid link errors.
void matchDFSGroup(
    const HashedTrieManager& manager,
    Plan& plan,
    MemPool& pool,
    PoolElem& res,
    unsigned long long int& res_size,
    bool find_first,
    unsigned long long int *fms,
    int legacy_mode
) {
    (void)legacy_mode;
    matchDFSGroup(manager, plan, pool, res, res_size, find_first, fms);
}


#include "neugn/neug_model.hpp"
#include "neugn/neugn_input_builder.hpp"
#include "processing/neugn_bfs_dfs.h"

namespace {
int getNeuGNForwardBatchSize()
{
    constexpr int kDefaultNeuGNForwardBatchSize = 512;
    const char *env = std::getenv("NEUGN_FORWARD_BATCH_SIZE");
    if (env == nullptr) return kDefaultNeuGNForwardBatchSize;
    char *end = nullptr;
    long parsed = std::strtol(env, &end, 10);
    if (end == env || parsed <= 0) return kDefaultNeuGNForwardBatchSize;
    return static_cast<int>(std::min<long>(parsed, INT32_MAX));
}

size_t getNeuGNLogitsBufferLimitBytes()
{
    constexpr size_t kDefaultNeuGNLogitsBufferLimitBytes = 1024ull * 1024ull * 1024ull;
    const char *env = std::getenv("NEUGN_LOGITS_BUFFER_LIMIT_MB");
    if (env == nullptr) return kDefaultNeuGNLogitsBufferLimitBytes;
    char *end = nullptr;
    long parsed = std::strtol(env, &end, 10);
    if (end == env || parsed <= 0) return kDefaultNeuGNLogitsBufferLimitBytes;
    return static_cast<size_t>(parsed) * 1024ull * 1024ull;
}

bool envFlagEnabled(const char *name)
{
    const char *env = std::getenv(name);
    if (env == nullptr || *env == '\0') return false;
    std::string value(env);
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return value != "0" && value != "false" && value != "off" && value != "no";
}

int envIntOrDefault(const char *name, int default_value, int min_value, int max_value)
{
    const char *env = std::getenv(name);
    if (env == nullptr || *env == '\0') return default_value;
    char *end = nullptr;
    long parsed = std::strtol(env, &end, 10);
    if (end == env) return default_value;
    if (parsed < min_value) return min_value;
    if (parsed > max_value) return max_value;
    return static_cast<int>(parsed);
}


unsigned long long envULLOrDefault(const char *name, unsigned long long default_value)
{
    const char *env = std::getenv(name);
    if (env == nullptr || *env == '\0') return default_value;
    char *end = nullptr;
    unsigned long long parsed = std::strtoull(env, &end, 10);
    if (end == env) return default_value;
    return parsed;
}

unsigned long long getNeuGNBudgetMaxRows()
{
    // 0 means disabled. When enabled, NeuGN is used only for layers whose
    // current partial-result rows do not exceed this threshold. The matching
    // result remains exact because NeuGN only changes candidate ordering.
    return envULLOrDefault("NEUGN_MAX_INFER_ROWS", 0ull);
}

unsigned long long getNeuGNBudgetMinRows()
{
    // 0 means disabled. This is useful for avoiding NeuGN on tiny layers whose
    // candidate-ordering benefit is too small to amortize the forward pass.
    return envULLOrDefault("NEUGN_MIN_INFER_ROWS", 0ull);
}

bool shouldPrintNeuGNBudget()
{
    return envFlagEnabled("NEUGN_BUDGET_VERBOSE");
}
bool shouldEnableNeuGNPriorityCompletion()
{
    return envFlagEnabled("NEUGN_PRIORITY_COMPLETION");
}

unsigned long long getNeuGNPriorityCompletionChunkRows()
{
    const unsigned long long rows = envULLOrDefault("NEUGN_PRIORITY_CHUNK_ROWS", 4096ull);
    return std::max<unsigned long long>(1ull, rows);
}

uint8_t getNeuGNPriorityCompletionTriggerDepth(int default_depth)
{
    const int fallback = std::max(1, default_depth);
    const int parsed = envIntOrDefault("NEUGN_PRIORITY_TRIGGER_DEPTH", fallback, 1, static_cast<int>(NUM_VQ));
    return static_cast<uint8_t>(std::min(parsed, static_cast<int>(NUM_VQ)));
}

bool shouldPrintNeuGNPriorityCompletion()
{
    return envFlagEnabled("NEUGN_PRIORITY_VERBOSE");
}


bool allowNeuGNForRowBudget(unsigned long long rows, std::string& reason)
{
    const unsigned long long min_rows = getNeuGNBudgetMinRows();
    if (min_rows > 0ull && rows < min_rows)
    {
        std::ostringstream oss;
        oss << "budget skip: partial_results=" << rows
            << " < NEUGN_MIN_INFER_ROWS=" << min_rows;
        reason = oss.str();
        return false;
    }

    const unsigned long long max_rows = getNeuGNBudgetMaxRows();
    if (max_rows > 0ull && rows > max_rows)
    {
        std::ostringstream oss;
        oss << "budget skip: partial_results=" << rows
            << " > NEUGN_MAX_INFER_ROWS=" << max_rows;
        reason = oss.str();
        return false;
    }
    return true;
}

bool shouldDumpNeuGNIO()
{
    return envFlagEnabled("NEUGN_DUMP_IO") || envFlagEnabled("NEUGN_PRINT_IO");
}



std::string formatInt64List(const int64_t *data, int size, int limit)
{
    std::ostringstream oss;
    oss << '[';
    const int n = std::min(size, limit);
    for (int i = 0; i < n; ++i)
    {
        if (i) oss << ", ";
        oss << data[i];
    }
    if (size > n) oss << ", ... (" << size << " total)";
    oss << ']';
    return oss.str();
}

void dumpNeuGNInputsIfRequested(
    const NeuGNBatchInputs& inputs,
    const char *stage_name,
    unsigned long long global_row_offset
) {
    if (!shouldDumpNeuGNIO()) return;

    const int rows_to_print = std::min(
        inputs.batch_size,
        envIntOrDefault("NEUGN_DUMP_ROWS", 1, 1, 64));
    const int vector_limit = envIntOrDefault("NEUGN_DUMP_VECTOR_LIMIT", 32, 1, 4096);

    const int graph_rows_to_copy = inputs.graph_inputs_are_query_static ? 1 : rows_to_print;
    std::vector<int64_t> edge_src(static_cast<size_t>(graph_rows_to_copy) * inputs.edge_stride);
    std::vector<int64_t> edge_dst(static_cast<size_t>(graph_rows_to_copy) * inputs.edge_stride);
    std::vector<int64_t> feat_id(static_cast<size_t>(graph_rows_to_copy) * inputs.feature_stride);
    std::vector<int64_t> tokens(static_cast<size_t>(rows_to_print) * inputs.token_len);
    std::vector<int64_t> subnode(static_cast<size_t>(rows_to_print) * inputs.subnode_stride);

    cudaErrorCheck(cudaMemcpy(edge_src.data(), inputs.d_edge_src,
        edge_src.size() * sizeof(int64_t), cudaMemcpyDeviceToHost));
    cudaErrorCheck(cudaMemcpy(edge_dst.data(), inputs.d_edge_dst,
        edge_dst.size() * sizeof(int64_t), cudaMemcpyDeviceToHost));
    cudaErrorCheck(cudaMemcpy(feat_id.data(), inputs.d_feat_id,
        feat_id.size() * sizeof(int64_t), cudaMemcpyDeviceToHost));
    cudaErrorCheck(cudaMemcpy(tokens.data(), inputs.d_tokens,
        tokens.size() * sizeof(int64_t), cudaMemcpyDeviceToHost));
    cudaErrorCheck(cudaMemcpy(subnode.data(), inputs.d_subnode,
        subnode.size() * sizeof(int64_t), cudaMemcpyDeviceToHost));

    std::cout << "\n[NeuGN][Input] " << stage_name
              << " | batch_size=" << inputs.batch_size
              << " | printed_rows=" << rows_to_print
              << " | row_offset=" << global_row_offset << '\n';
    std::cout << "  shape: edge_index=(2, " << inputs.edge_stride
              << "), feat_id=(" << inputs.feature_stride
              << "), tokens=(" << inputs.token_len
              << "), subnode=(" << inputs.subnode_stride << ")\n";

    for (int r = 0; r < rows_to_print; ++r)
    {
        const int edge_count = r < static_cast<int>(inputs.edge_counts.size()) ? inputs.edge_counts[r] : inputs.edge_stride;
        const int mask_len = r < static_cast<int>(inputs.token_mask_len.size()) ? inputs.token_mask_len[r] : inputs.token_len;
        std::cout << "  row " << (global_row_offset + static_cast<unsigned long long>(r))
                  << " | edge_count=" << edge_count
                  << " | token_mask_len=" << mask_len << '\n';
        const size_t graph_row = inputs.graph_inputs_are_query_static ? 0u : static_cast<size_t>(r);
        std::cout << "    edge_src : " << formatInt64List(edge_src.data() + graph_row * inputs.edge_stride, inputs.edge_stride, vector_limit) << '\n';
        std::cout << "    edge_dst : " << formatInt64List(edge_dst.data() + graph_row * inputs.edge_stride, inputs.edge_stride, vector_limit) << '\n';
        std::cout << "    feat_id  : " << formatInt64List(feat_id.data() + graph_row * inputs.feature_stride, inputs.feature_stride, vector_limit) << '\n';
        std::cout << "    tokens   : " << formatInt64List(tokens.data() + static_cast<size_t>(r) * inputs.token_len, inputs.token_len, vector_limit) << '\n';
        std::cout << "    subnode  : " << formatInt64List(subnode.data() + static_cast<size_t>(r) * inputs.subnode_stride, inputs.subnode_stride, vector_limit) << '\n';
    }
}

void dumpNeuGNLogitsIfRequested(
    const float *d_logits,
    unsigned long long rows,
    int vocab,
    const char *stage_name,
    unsigned long long global_row_offset
) {
    if (!shouldDumpNeuGNIO() || d_logits == nullptr || rows == 0ull || vocab <= 0) return;

    const int rows_to_print = std::min<unsigned long long>(
        rows,
        static_cast<unsigned long long>(envIntOrDefault("NEUGN_DUMP_ROWS", 1, 1, 64)));
    const int top_k = std::min(
        vocab,
        envIntOrDefault("NEUGN_DUMP_TOPK", 10, 1, 1024));

    std::vector<float> logits(static_cast<size_t>(rows_to_print) * vocab);
    cudaErrorCheck(cudaMemcpy(logits.data(), d_logits,
        logits.size() * sizeof(float), cudaMemcpyDeviceToHost));

    std::cout << "\n[NeuGN][Output] " << stage_name
              << " | logits_shape=(" << rows << ", " << vocab << ")"
              << " | printed_rows=" << rows_to_print
              << " | top_k=" << top_k
              << " | row_offset=" << global_row_offset << '\n';

    for (int r = 0; r < rows_to_print; ++r)
    {
        std::vector<std::pair<float, int>> ranked;
        ranked.reserve(vocab);
        const float *row = logits.data() + static_cast<size_t>(r) * vocab;
        for (int v = 0; v < vocab; ++v)
        {
            ranked.emplace_back(row[v], v);
        }
        std::partial_sort(
            ranked.begin(), ranked.begin() + top_k, ranked.end(),
            [](const auto& a, const auto& b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            });

        std::cout << "  row " << (global_row_offset + static_cast<unsigned long long>(r)) << " top logits:\n";
        for (int i = 0; i < top_k; ++i)
        {
            std::cout << "    #" << std::setw(2) << (i + 1)
                      << " vertex=" << std::setw(8) << ranked[i].second
                      << " score=" << std::fixed << std::setprecision(6) << ranked[i].first << '\n';
        }
    }
    std::cout << std::defaultfloat;
}

bool buildNeuGNLogitsForCurrentRows(
    const HashedTrieManager& manager,
    const Plan& plan,
    const InitialOrder& initial_order,
    PoolElem res,
    unsigned long long int res_size,
    uint8_t mapped_depth,
    NeuGNCudaModel& neug_model,
    float *d_logits,
    double& neugn_total_ms,
    double& neugn_input_build_ms,
    double& neugn_inference_ms,
    double& neugn_logits_copy_ms,
    const char *schedule_name,
    unsigned long long int global_row_offset,
    cudaStream_t stream = 0
) {
    if (d_logits == nullptr || res_size == 0ull) return false;

    const auto neugn_total_start = HostClock::now();
    auto accumulate_neugn_total = [&]() {
        neugn_total_ms += elapsedMsSince(neugn_total_start);
    };

    cudaEvent_t inference_evt_start = nullptr;
    cudaEvent_t inference_evt_stop = nullptr;
    cudaEvent_t copy_evt_start = nullptr;
    cudaEvent_t copy_evt_stop = nullptr;
    cudaErrorCheck(cudaEventCreate(&inference_evt_start));
    cudaErrorCheck(cudaEventCreate(&inference_evt_stop));
    cudaErrorCheck(cudaEventCreate(&copy_evt_start));
    cudaErrorCheck(cudaEventCreate(&copy_evt_stop));

    try
    {
        const int forward_batch_size = getNeuGNForwardBatchSize();
        const int neug_vocab = neug_model.vocab_size();
        for (unsigned long long int row_offset = 0; row_offset < res_size; row_offset += forward_batch_size)
        {
            const unsigned long long int chunk_size = std::min<unsigned long long int>(
                static_cast<unsigned long long int>(forward_batch_size),
                res_size - row_offset);

            auto input_build_start = std::chrono::high_resolution_clock::now();
            NeuGNBatchInputs neug_inputs = build_neugn_batch_inputs(
                manager, plan, initial_order,
                res + row_offset * mapped_depth,
                chunk_size,
                mapped_depth, neug_model, NUM_VD, stream, true);
            auto input_build_end = std::chrono::high_resolution_clock::now();
            neugn_input_build_ms += std::chrono::duration<double, std::milli>(
                input_build_end - input_build_start).count();

            dumpNeuGNInputsIfRequested(
                neug_inputs, schedule_name,
                global_row_offset + row_offset);

            // Measure NeuGN forward with CUDA events so this counter reflects
            // GPU stream elapsed time for the model kernels, not host wall time.
            // The output logits materialization copy is measured separately below.
            cudaErrorCheck(cudaEventRecord(inference_evt_start, stream));
            neug_model.forward_batch_from_device(
                neug_inputs.d_edge_src, neug_inputs.d_edge_dst, neug_inputs.edge_stride,
                neug_inputs.d_feat_id, neug_inputs.feature_stride,
                neug_inputs.d_tokens, neug_inputs.token_len,
                neug_inputs.d_subnode, neug_inputs.subnode_stride,
                neug_inputs.edge_counts, neug_inputs.token_mask_len, neug_inputs.batch_size, false, stream);
            cudaErrorCheck(cudaEventRecord(inference_evt_stop, stream));
            cudaErrorCheck(cudaEventSynchronize(inference_evt_stop));
            float inference_elapsed_ms = 0.0f;
            cudaErrorCheck(cudaEventElapsedTime(
                &inference_elapsed_ms, inference_evt_start, inference_evt_stop));
            neugn_inference_ms += static_cast<double>(inference_elapsed_ms);

            cudaErrorCheck(cudaEventRecord(copy_evt_start, stream));
            cudaErrorCheck(cudaMemcpyAsync(
                d_logits + row_offset * neug_vocab,
                neug_model.device_output(),
                static_cast<size_t>(chunk_size) * neug_vocab * sizeof(float),
                cudaMemcpyDeviceToDevice,
                stream));
            cudaErrorCheck(cudaEventRecord(copy_evt_stop, stream));
            cudaErrorCheck(cudaEventSynchronize(copy_evt_stop));
            float copy_elapsed_ms = 0.0f;
            cudaErrorCheck(cudaEventElapsedTime(
                &copy_elapsed_ms, copy_evt_start, copy_evt_stop));
            neugn_logits_copy_ms += static_cast<double>(copy_elapsed_ms);

            dumpNeuGNLogitsIfRequested(
                d_logits + row_offset * neug_vocab,
                chunk_size,
                neug_vocab,
                schedule_name,
                global_row_offset + row_offset);
        }

        cudaErrorCheck(cudaEventDestroy(inference_evt_start));
        cudaErrorCheck(cudaEventDestroy(inference_evt_stop));
        cudaErrorCheck(cudaEventDestroy(copy_evt_start));
        cudaErrorCheck(cudaEventDestroy(copy_evt_stop));
        accumulate_neugn_total();
        return true;
    }
    catch (const std::exception& e)
    {
        std::cerr << "NeuGN inference skipped for this " << schedule_name
                  << " after allocation failure/error: " << e.what() << std::endl;
        cudaGetLastError();
    }

    if (inference_evt_start != nullptr) cudaEventDestroy(inference_evt_start);
    if (inference_evt_stop != nullptr) cudaEventDestroy(inference_evt_stop);
    if (copy_evt_start != nullptr) cudaEventDestroy(copy_evt_start);
    if (copy_evt_stop != nullptr) cudaEventDestroy(copy_evt_stop);
    accumulate_neugn_total();
    return false;
}


struct NeuGNJoinFusionSlot {
    float *d_logits = nullptr;
    NeuGNBatchInputs inputs;
    cudaEvent_t logits_ready = nullptr;
    cudaEvent_t inference_start = nullptr;
    cudaEvent_t inference_stop = nullptr;
    cudaEvent_t copy_start = nullptr;
    cudaEvent_t copy_stop = nullptr;
    cudaEvent_t join_start = nullptr;
    cudaEvent_t join_stop = nullptr;
    cudaEvent_t join_done = nullptr;
    unsigned long long int row_offset = 0ull;
    unsigned long long int chunk_size = 0ull;
    bool submitted = false;
    bool use_neug = false;

    void create_events()
    {
        cudaErrorCheck(cudaEventCreateWithFlags(&logits_ready, cudaEventDisableTiming));
        cudaErrorCheck(cudaEventCreate(&inference_start));
        cudaErrorCheck(cudaEventCreate(&inference_stop));
        cudaErrorCheck(cudaEventCreate(&copy_start));
        cudaErrorCheck(cudaEventCreate(&copy_stop));
        cudaErrorCheck(cudaEventCreate(&join_start));
        cudaErrorCheck(cudaEventCreate(&join_stop));
        cudaErrorCheck(cudaEventCreateWithFlags(&join_done, cudaEventDisableTiming));
    }

    void destroy_events()
    {
        if (logits_ready) cudaEventDestroy(logits_ready);
        if (inference_start) cudaEventDestroy(inference_start);
        if (inference_stop) cudaEventDestroy(inference_stop);
        if (copy_start) cudaEventDestroy(copy_start);
        if (copy_stop) cudaEventDestroy(copy_stop);
        if (join_start) cudaEventDestroy(join_start);
        if (join_stop) cudaEventDestroy(join_stop);
        if (join_done) cudaEventDestroy(join_done);
        logits_ready = inference_start = inference_stop = copy_start = copy_stop = join_start = join_stop = join_done = nullptr;
    }
};

void accumulateFusionSlotTiming(
    NeuGNJoinFusionSlot& slot,
    float& total_kernel,
    double& neugn_total_ms,
    double& neugn_inference_ms,
    double& neugn_logits_copy_ms
) {
    if (!slot.submitted) return;

    float inference_ms = 0.0f;
    float copy_ms = 0.0f;
    float join_ms = 0.0f;
    cudaErrorCheck(cudaEventElapsedTime(&inference_ms, slot.inference_start, slot.inference_stop));
    cudaErrorCheck(cudaEventElapsedTime(&copy_ms, slot.copy_start, slot.copy_stop));
    cudaErrorCheck(cudaEventElapsedTime(&join_ms, slot.join_start, slot.join_stop));

    neugn_inference_ms += static_cast<double>(inference_ms);
    neugn_logits_copy_ms += static_cast<double>(copy_ms);
    neugn_total_ms += static_cast<double>(inference_ms) + static_cast<double>(copy_ms);
    total_kernel += join_ms;
}

bool enqueueNeuGNFusionChunk(
    const HashedTrieManager& manager,
    const Plan& plan,
    const InitialOrder& initial_order,
    PoolElem res,
    unsigned long long int row_offset,
    unsigned long long int chunk_size,
    uint8_t mapped_depth,
    NeuGNCudaModel& neug_model,
    int neug_vocab,
    cudaStream_t neug_stream,
    NeuGNJoinFusionSlot& slot,
    double& neugn_total_ms,
    double& neugn_input_build_ms,
    const char *schedule_name
) {
    if (slot.submitted)
    {
        cudaErrorCheck(cudaEventSynchronize(slot.join_done));
        slot.submitted = false;
    }

    slot.row_offset = row_offset;
    slot.chunk_size = chunk_size;
    slot.use_neug = false;

    const auto input_build_start = HostClock::now();
    build_neugn_batch_inputs_reuse(
        manager, plan, initial_order,
        res + row_offset * mapped_depth,
        chunk_size,
        mapped_depth, neug_model, NUM_VD,
        slot.inputs,
        neug_stream,
        false);
    const double input_build_ms = elapsedMsSince(input_build_start);
    neugn_input_build_ms += input_build_ms;
    neugn_total_ms += input_build_ms;

    if (shouldDumpNeuGNIO())
    {
        cudaErrorCheck(cudaStreamSynchronize(neug_stream));
        dumpNeuGNInputsIfRequested(slot.inputs, schedule_name, row_offset);
    }

    cudaErrorCheck(cudaEventRecord(slot.inference_start, neug_stream));
    neug_model.forward_batch_from_device(
        slot.inputs.d_edge_src, slot.inputs.d_edge_dst, slot.inputs.edge_stride,
        slot.inputs.d_feat_id, slot.inputs.feature_stride,
        slot.inputs.d_tokens, slot.inputs.token_len,
        slot.inputs.d_subnode, slot.inputs.subnode_stride,
        slot.inputs.edge_counts, slot.inputs.token_mask_len, slot.inputs.batch_size,
        false, neug_stream);
    cudaErrorCheck(cudaEventRecord(slot.inference_stop, neug_stream));

    cudaErrorCheck(cudaEventRecord(slot.copy_start, neug_stream));
    cudaErrorCheck(cudaMemcpyAsync(
        slot.d_logits,
        neug_model.device_output(),
        static_cast<size_t>(chunk_size) * neug_vocab * sizeof(float),
        cudaMemcpyDeviceToDevice,
        neug_stream));
    cudaErrorCheck(cudaEventRecord(slot.copy_stop, neug_stream));
    cudaErrorCheck(cudaEventRecord(slot.logits_ready, neug_stream));

    slot.use_neug = true;
    slot.submitted = true;
    return true;
}

bool runNeuGNJoinFusionPipeline(
    const HashedTrieManager& manager,
    const Plan& plan,
    const InitialOrder& initial_order,
    PoolElem res,
    unsigned long long int res_size,
    uint8_t mapped_depth,
    PoolElem new_res,
    unsigned long long int kernel_limit,
    unsigned long long int *new_res_size,
    uint8_t next_u,
    uint8_t next_u_min_off,
    uint8_t target_depth,
    bool only_one_group,
    uint32_t *pending_count,
    uint32_t *lb_triggered,
    bool stop_on_first,
    bool count_fms,
    uint32_t *find_first_flag,
    unsigned long long int *d_fms_counter,
    NeuGNCudaModel& neug_model,
    int neug_vocab,
    size_t logits_rows,
    bool partition_next_u,
    unsigned long long int& h_new_res_size,
    float& total_kernel,
    double& neugn_total_ms,
    double& neugn_input_build_ms,
    double& neugn_inference_ms,
    double& neugn_logits_copy_ms,
    double& fusion_pipeline_wall_ms,
    unsigned long long int& fusion_pipeline_chunks,
    const char *schedule_name
) {
    if (res_size == 0ull || logits_rows == 0u || neug_vocab <= 0) return false;

    cudaStream_t neug_stream = nullptr;
    cudaStream_t join_stream = nullptr;
    cudaErrorCheck(cudaStreamCreateWithFlags(&neug_stream, cudaStreamNonBlocking));
    cudaErrorCheck(cudaStreamCreateWithFlags(&join_stream, cudaStreamNonBlocking));

    NeuGNJoinFusionSlot slots[2];
    bool ok = true;
    const size_t logits_row_bytes = static_cast<size_t>(neug_vocab) * sizeof(float);
    const size_t logits_bytes = logits_rows * logits_row_bytes;

    for (int i = 0; i < 2; ++i)
    {
        slots[i].create_events();
        cudaError_t alloc_status = cudaMalloc(&slots[i].d_logits, logits_bytes);
        if (alloc_status != cudaSuccess)
        {
            std::cerr << "NeuGN fusion disabled for this " << schedule_name
                      << ": cannot allocate double-buffer logits ("
                      << cudaGetErrorString(alloc_status) << ")" << std::endl;
            cudaGetLastError();
            ok = false;
            break;
        }
    }

    const auto pipeline_start = HostClock::now();

    if (ok)
    {
        const unsigned long long int num_chunks = DIV_CEIL(res_size, static_cast<unsigned long long int>(logits_rows));
        fusion_pipeline_chunks += num_chunks;

        auto submit = [&](unsigned long long int chunk_id) -> bool {
            const int slot_id = static_cast<int>(chunk_id & 1ull);
            const unsigned long long int row_offset = chunk_id * static_cast<unsigned long long int>(logits_rows);
            const unsigned long long int chunk_size = std::min<unsigned long long int>(
                static_cast<unsigned long long int>(logits_rows),
                res_size - row_offset);
            return enqueueNeuGNFusionChunk(
                manager, plan, initial_order,
                res, row_offset, chunk_size, mapped_depth,
                neug_model, neug_vocab, neug_stream,
                slots[slot_id],
                neugn_total_ms,
                neugn_input_build_ms,
                schedule_name);
        };

        try
        {
            ok = submit(0ull);

            for (unsigned long long int chunk_id = 0ull; ok && chunk_id < num_chunks; ++chunk_id)
            {
                const int cur_slot_id = static_cast<int>(chunk_id & 1ull);
                NeuGNJoinFusionSlot& cur = slots[cur_slot_id];

                const unsigned long long int next_chunk_id = chunk_id + 1ull;
                if (next_chunk_id < num_chunks)
                {
                    ok = submit(next_chunk_id);
                    if (!ok) break;
                }

                cudaErrorCheck(cudaStreamWaitEvent(join_stream, cur.logits_ready, 0));
                cudaErrorCheck(cudaEventRecord(cur.join_start, join_stream));
                launchJoinDFSGroupKernelNeuGN(
                    res + cur.row_offset * mapped_depth,
                    cur.chunk_size,
                    new_res, kernel_limit, new_res_size,
                    initial_order, next_u, next_u_min_off,
                    target_depth, only_one_group, pending_count, lb_triggered,
                    stop_on_first, count_fms, find_first_flag, d_fms_counter,
                    cur.d_logits, neug_vocab, cur.use_neug, partition_next_u,
                    join_stream);
                cudaErrorCheck(cudaEventRecord(cur.join_stop, join_stream));
                cudaErrorCheck(cudaEventRecord(cur.join_done, join_stream));
                cudaErrorCheck(cudaEventSynchronize(cur.join_done));

                accumulateFusionSlotTiming(
                    cur, total_kernel,
                    neugn_total_ms,
                    neugn_inference_ms,
                    neugn_logits_copy_ms);

                if (shouldDumpNeuGNIO())
                {
                    dumpNeuGNLogitsIfRequested(
                        cur.d_logits,
                        cur.chunk_size,
                        neug_vocab,
                        schedule_name,
                        cur.row_offset);
                }

                cudaErrorCheck(cudaMemcpy(
                    &h_new_res_size,
                    new_res_size,
                    sizeof(unsigned long long int),
                    cudaMemcpyDeviceToHost));
                if ((stop_on_first && h_new_res_size > 0ull) || h_new_res_size >= kernel_limit)
                {
                    break;
                }
            }
        }
        catch (const std::exception& e)
        {
            std::cerr << "NeuGN fusion disabled for this " << schedule_name
                      << " after allocation/fusion enqueue error: " << e.what() << std::endl;
            cudaGetLastError();
            ok = false;
        }
    }

    cudaErrorCheck(cudaStreamSynchronize(neug_stream));
    cudaErrorCheck(cudaStreamSynchronize(join_stream));
    fusion_pipeline_wall_ms += elapsedMsSince(pipeline_start);

    for (int i = 0; i < 2; ++i)
    {
        slots[i].inputs.reset();
        if (slots[i].d_logits != nullptr) cudaErrorCheck(cudaFree(slots[i].d_logits));
        slots[i].destroy_events();
    }
    cudaErrorCheck(cudaStreamDestroy(neug_stream));
    cudaErrorCheck(cudaStreamDestroy(join_stream));

    return ok;
}


struct NeuGNCompactCandidateScores {
    unsigned long long int rows = 0ull;
    unsigned long long int total_candidates = 0ull;
    unsigned long long int *d_offsets = nullptr;
    uint32_t *d_counts = nullptr;
    uint32_t *d_write_counts = nullptr;
    uint32_t *d_candidates = nullptr;
    float *d_scores = nullptr;
    std::vector<unsigned long long int> h_offsets;
    uint8_t *d_query_u = nullptr;
    uint8_t *d_min_off = nullptr;
};

void releaseNeuGNCompactCandidateScores(NeuGNCompactCandidateScores& compact)
{
    cudaFreeQuietlyTyped(compact.d_offsets);
    cudaFreeQuietlyTyped(compact.d_counts);
    cudaFreeQuietlyTyped(compact.d_write_counts);
    cudaFreeQuietlyTyped(compact.d_candidates);
    cudaFreeQuietlyTyped(compact.d_scores);
    cudaFreeQuietlyTyped(compact.d_query_u);
    cudaFreeQuietlyTyped(compact.d_min_off);
    compact = NeuGNCompactCandidateScores{};
}

bool buildNeuGNCompactCandidateScoresForCurrentRows(
    const HashedTrieManager& manager,
    const Plan& plan,
    const InitialOrder& initial_order,
    PoolElem res,
    unsigned long long int res_size,
    uint8_t mapped_depth,
    uint8_t next_u,
    uint8_t next_u_min_off,
    NeuGNCudaModel& neug_model,
    NeuGNCompactCandidateScores& compact,
    double& neugn_total_ms,
    double& neugn_input_build_ms,
    double& neugn_inference_ms,
    double& neugn_logits_copy_ms,
    const char *schedule_name,
    unsigned long long int global_row_offset,
    bool partition_next_u = false,
    cudaStream_t stream = 0
) {
    compact = NeuGNCompactCandidateScores{};
    if (res_size == 0ull) return false;

    const auto neugn_total_start = HostClock::now();
    auto accumulate_neugn_total = [&]() {
        neugn_total_ms += elapsedMsSince(neugn_total_start);
    };

    cudaEvent_t inference_evt_start = nullptr;
    cudaEvent_t inference_evt_stop = nullptr;
    cudaEvent_t gather_evt_start = nullptr;
    cudaEvent_t gather_evt_stop = nullptr;

    try
    {
        compact.rows = res_size;
        cudaErrorCheck(cudaMalloc(&compact.d_counts, static_cast<size_t>(res_size) * sizeof(uint32_t)));
        cudaErrorCheck(cudaMalloc(&compact.d_offsets, static_cast<size_t>(res_size + 1ull) * sizeof(unsigned long long int)));
        cudaErrorCheck(cudaMalloc(&compact.d_query_u, static_cast<size_t>(res_size) * sizeof(uint8_t)));
        cudaErrorCheck(cudaMalloc(&compact.d_min_off, static_cast<size_t>(res_size) * sizeof(uint8_t)));

        launchCollectNeuGNCompactCandidateCounts(
            res, res_size, initial_order, next_u, next_u_min_off, partition_next_u,
            compact.d_counts, compact.d_query_u, compact.d_min_off, stream);
        cudaErrorCheck(cudaStreamSynchronize(stream));

        std::vector<uint32_t> h_counts(static_cast<size_t>(res_size));
        cudaErrorCheck(cudaMemcpy(
            h_counts.data(), compact.d_counts,
            h_counts.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));

        std::vector<unsigned long long int> h_offsets(static_cast<size_t>(res_size) + 1u, 0ull);
        for (size_t i = 0; i < h_counts.size(); ++i)
        {
            h_offsets[i + 1] = h_offsets[i] + static_cast<unsigned long long int>(h_counts[i]);
        }
        compact.total_candidates = h_offsets.back();
        compact.h_offsets = h_offsets;
        cudaErrorCheck(cudaMemcpy(
            compact.d_offsets, h_offsets.data(),
            h_offsets.size() * sizeof(unsigned long long int), cudaMemcpyHostToDevice));

        if (compact.total_candidates == 0ull)
        {
            releaseNeuGNCompactCandidateScores(compact);
            accumulate_neugn_total();
            return false;
        }

        cudaErrorCheck(cudaMalloc(&compact.d_candidates, static_cast<size_t>(compact.total_candidates) * sizeof(uint32_t)));
        cudaErrorCheck(cudaMalloc(&compact.d_scores, static_cast<size_t>(compact.total_candidates) * sizeof(float)));
        cudaErrorCheck(cudaMalloc(&compact.d_write_counts, static_cast<size_t>(res_size) * sizeof(uint32_t)));
        cudaErrorCheck(cudaMemsetAsync(compact.d_write_counts, 0u, static_cast<size_t>(res_size) * sizeof(uint32_t), stream));

        launchFillNeuGNCompactCandidates(
            res, res_size, initial_order, next_u, next_u_min_off, partition_next_u,
            compact.d_offsets, compact.d_write_counts, compact.d_candidates,
            compact.d_query_u, compact.d_min_off, stream);
        // No host synchronization is needed here. The same stream consumes
        // compact.d_candidates later, so CUDA stream ordering preserves
        // correctness while avoiding one CPU/GPU round trip per NeuGN layer.

        cudaErrorCheck(cudaEventCreate(&inference_evt_start));
        cudaErrorCheck(cudaEventCreate(&inference_evt_stop));
        cudaErrorCheck(cudaEventCreate(&gather_evt_start));
        cudaErrorCheck(cudaEventCreate(&gather_evt_stop));

        const int forward_batch_size = getNeuGNForwardBatchSize();
        const int neug_vocab = neug_model.vocab_size();
        NeuGNBatchInputs neug_inputs;
        const bool dump_neugn_io = shouldDumpNeuGNIO();
        for (unsigned long long int row_offset = 0; row_offset < res_size; row_offset += forward_batch_size)
        {
            const unsigned long long int chunk_size = std::min<unsigned long long int>(
                static_cast<unsigned long long int>(forward_batch_size),
                res_size - row_offset);

            auto input_build_start = HostClock::now();
            build_neugn_batch_inputs_reuse(
                manager, plan, initial_order,
                res + row_offset * mapped_depth,
                chunk_size,
                mapped_depth, neug_model, NUM_VD,
                neug_inputs,
                stream,
                dump_neugn_io);
            neugn_input_build_ms += elapsedMsSince(input_build_start);

            if (dump_neugn_io)
            {
                dumpNeuGNInputsIfRequested(
                    neug_inputs, schedule_name,
                    global_row_offset + row_offset);
            }

            const unsigned long long int candidate_begin = compact.h_offsets[static_cast<size_t>(row_offset)];
            const unsigned long long int candidate_end = compact.h_offsets[static_cast<size_t>(row_offset + chunk_size)];

            cudaErrorCheck(cudaEventRecord(inference_evt_start, stream));
            neug_model.forward_batch_candidates_from_device(
                neug_inputs.d_edge_src, neug_inputs.d_edge_dst, neug_inputs.edge_stride,
                neug_inputs.d_feat_id, neug_inputs.feature_stride,
                neug_inputs.d_tokens, neug_inputs.token_len,
                neug_inputs.d_subnode, neug_inputs.subnode_stride,
                neug_inputs.edge_counts, neug_inputs.token_mask_len, neug_inputs.batch_size,
                compact.d_offsets,
                compact.d_candidates,
                row_offset,
                candidate_begin,
                candidate_end,
                compact.d_scores,
                stream);
            cudaErrorCheck(cudaEventRecord(inference_evt_stop, stream));
            cudaErrorCheck(cudaEventSynchronize(inference_evt_stop));
            float inference_elapsed_ms = 0.0f;
            cudaErrorCheck(cudaEventElapsedTime(
                &inference_elapsed_ms, inference_evt_start, inference_evt_stop));
            neugn_inference_ms += static_cast<double>(inference_elapsed_ms);

            cudaErrorCheck(cudaEventRecord(gather_evt_start, stream));
            cudaErrorCheck(cudaEventRecord(gather_evt_stop, stream));
            cudaErrorCheck(cudaEventSynchronize(gather_evt_stop));
            float gather_elapsed_ms = 0.0f;
            cudaErrorCheck(cudaEventElapsedTime(
                &gather_elapsed_ms, gather_evt_start, gather_evt_stop));
            neugn_logits_copy_ms += static_cast<double>(gather_elapsed_ms);
        }


        neug_inputs.reset();

        cudaErrorCheck(cudaEventDestroy(inference_evt_start));
        cudaErrorCheck(cudaEventDestroy(inference_evt_stop));
        cudaErrorCheck(cudaEventDestroy(gather_evt_start));
        cudaErrorCheck(cudaEventDestroy(gather_evt_stop));
        accumulate_neugn_total();
        return true;
    }
    catch (const std::exception& e)
    {
        std::cerr << "NeuGN compact candidate scoring skipped for this " << schedule_name
                  << " after allocation failure/error: " << e.what() << std::endl;
        cudaGetLastError();
    }

    if (inference_evt_start != nullptr) cudaEventDestroy(inference_evt_start);
    if (inference_evt_stop != nullptr) cudaEventDestroy(inference_evt_stop);
    if (gather_evt_start != nullptr) cudaEventDestroy(gather_evt_start);
    if (gather_evt_stop != nullptr) cudaEventDestroy(gather_evt_stop);
    releaseNeuGNCompactCandidateScores(compact);
    accumulate_neugn_total();
    return false;
}



bool buildNeuGNCompactCandidateMetadataForRows(
    PoolElem res,
    unsigned long long int res_size,
    InitialOrder initial_order,
    uint8_t next_u,
    uint8_t next_u_min_off,
    bool partition_next_u,
    NeuGNCompactCandidateScores& compact,
    cudaStream_t stream
) {
    compact = NeuGNCompactCandidateScores{};
    if (res_size == 0ull) return false;

    try
    {
        compact.rows = res_size;
        cudaErrorCheck(cudaMalloc(&compact.d_counts, static_cast<size_t>(res_size) * sizeof(uint32_t)));
        cudaErrorCheck(cudaMalloc(&compact.d_offsets, static_cast<size_t>(res_size + 1ull) * sizeof(unsigned long long int)));
        cudaErrorCheck(cudaMalloc(&compact.d_query_u, static_cast<size_t>(res_size) * sizeof(uint8_t)));
        cudaErrorCheck(cudaMalloc(&compact.d_min_off, static_cast<size_t>(res_size) * sizeof(uint8_t)));

        launchCollectNeuGNCompactCandidateCounts(
            res, res_size, initial_order, next_u, next_u_min_off, partition_next_u,
            compact.d_counts, compact.d_query_u, compact.d_min_off, stream);

        // The compact layout needs a prefix sum. Keep this host-side for now to
        // preserve the exact no-all candidate layout from the reference version.
        cudaErrorCheck(cudaStreamSynchronize(stream));

        std::vector<uint32_t> h_counts(static_cast<size_t>(res_size));
        cudaErrorCheck(cudaMemcpy(
            h_counts.data(), compact.d_counts,
            h_counts.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));

        std::vector<unsigned long long int> h_offsets(static_cast<size_t>(res_size) + 1u, 0ull);
        for (size_t i = 0; i < h_counts.size(); ++i)
        {
            h_offsets[i + 1] = h_offsets[i] + static_cast<unsigned long long int>(h_counts[i]);
        }
        compact.total_candidates = h_offsets.back();
        compact.h_offsets = h_offsets;
        cudaErrorCheck(cudaMemcpyAsync(
            compact.d_offsets, h_offsets.data(),
            h_offsets.size() * sizeof(unsigned long long int),
            cudaMemcpyHostToDevice,
            stream));

        if (compact.total_candidates == 0ull)
        {
            releaseNeuGNCompactCandidateScores(compact);
            return false;
        }

        cudaErrorCheck(cudaMalloc(&compact.d_candidates, static_cast<size_t>(compact.total_candidates) * sizeof(uint32_t)));
        cudaErrorCheck(cudaMalloc(&compact.d_scores, static_cast<size_t>(compact.total_candidates) * sizeof(float)));
        cudaErrorCheck(cudaMalloc(&compact.d_write_counts, static_cast<size_t>(res_size) * sizeof(uint32_t)));
        cudaErrorCheck(cudaMemsetAsync(compact.d_write_counts, 0u, static_cast<size_t>(res_size) * sizeof(uint32_t), stream));

        launchFillNeuGNCompactCandidates(
            res, res_size, initial_order, next_u, next_u_min_off, partition_next_u,
            compact.d_offsets, compact.d_write_counts, compact.d_candidates,
            compact.d_query_u, compact.d_min_off, stream);
        return true;
    }
    catch (const std::exception& e)
    {
        std::cerr << "NeuGN compact candidate metadata unavailable for fusion chunk: "
                  << e.what() << std::endl;
        cudaGetLastError();
        releaseNeuGNCompactCandidateScores(compact);
        return false;
    }
}

struct NeuGNCompactJoinFusionSlot {
    NeuGNBatchInputs inputs;
    NeuGNCompactCandidateScores compact;
    cudaEvent_t scores_ready = nullptr;
    cudaEvent_t inference_start = nullptr;
    cudaEvent_t inference_stop = nullptr;
    cudaEvent_t gather_start = nullptr;
    cudaEvent_t gather_stop = nullptr;
    cudaEvent_t join_start = nullptr;
    cudaEvent_t join_stop = nullptr;
    cudaEvent_t join_done = nullptr;
    unsigned long long int row_offset = 0ull;
    unsigned long long int chunk_size = 0ull;
    bool submitted = false;
    bool use_neug = false;

    void create_events()
    {
        cudaErrorCheck(cudaEventCreateWithFlags(&scores_ready, cudaEventDisableTiming));
        cudaErrorCheck(cudaEventCreate(&inference_start));
        cudaErrorCheck(cudaEventCreate(&inference_stop));
        cudaErrorCheck(cudaEventCreate(&gather_start));
        cudaErrorCheck(cudaEventCreate(&gather_stop));
        cudaErrorCheck(cudaEventCreate(&join_start));
        cudaErrorCheck(cudaEventCreate(&join_stop));
        cudaErrorCheck(cudaEventCreateWithFlags(&join_done, cudaEventDisableTiming));
    }

    void destroy_events()
    {
        if (scores_ready) cudaEventDestroy(scores_ready);
        if (inference_start) cudaEventDestroy(inference_start);
        if (inference_stop) cudaEventDestroy(inference_stop);
        if (gather_start) cudaEventDestroy(gather_start);
        if (gather_stop) cudaEventDestroy(gather_stop);
        if (join_start) cudaEventDestroy(join_start);
        if (join_stop) cudaEventDestroy(join_stop);
        if (join_done) cudaEventDestroy(join_done);
        scores_ready = inference_start = inference_stop = gather_start = gather_stop = join_start = join_stop = join_done = nullptr;
    }

    void release_buffers()
    {
        inputs.reset();
        releaseNeuGNCompactCandidateScores(compact);
        submitted = false;
        use_neug = false;
        row_offset = 0ull;
        chunk_size = 0ull;
    }
};

void accumulateCompactFusionSlotTiming(
    NeuGNCompactJoinFusionSlot& slot,
    float& total_kernel,
    double& neugn_total_ms,
    double& neugn_inference_ms,
    double& neugn_logits_copy_ms
) {
    if (!slot.submitted) return;

    float join_ms = 0.0f;
    cudaErrorCheck(cudaEventElapsedTime(&join_ms, slot.join_start, slot.join_stop));
    total_kernel += join_ms;

    if (slot.use_neug)
    {
        float inference_ms = 0.0f;
        float gather_ms = 0.0f;
        cudaErrorCheck(cudaEventElapsedTime(&inference_ms, slot.inference_start, slot.inference_stop));
        cudaErrorCheck(cudaEventElapsedTime(&gather_ms, slot.gather_start, slot.gather_stop));
        neugn_inference_ms += static_cast<double>(inference_ms);
        neugn_logits_copy_ms += static_cast<double>(gather_ms);
        neugn_total_ms += static_cast<double>(inference_ms) + static_cast<double>(gather_ms);
    }
}

bool enqueueNeuGNCompactFusionChunk(
    const HashedTrieManager& manager,
    const Plan& plan,
    const InitialOrder& initial_order,
    PoolElem res,
    unsigned long long int row_offset,
    unsigned long long int chunk_size,
    uint8_t mapped_depth,
    uint8_t next_u,
    uint8_t next_u_min_off,
    NeuGNCudaModel& neug_model,
    int neug_vocab,
    bool partition_next_u,
    cudaStream_t neug_stream,
    NeuGNCompactJoinFusionSlot& slot,
    double& neugn_total_ms,
    double& neugn_input_build_ms,
    const char *schedule_name
) {
    if (slot.submitted)
    {
        cudaErrorCheck(cudaEventSynchronize(slot.join_done));
        slot.release_buffers();
    }

    slot.row_offset = row_offset;
    slot.chunk_size = chunk_size;
    slot.use_neug = false;

    const auto metadata_start = HostClock::now();
    const bool metadata_ok = buildNeuGNCompactCandidateMetadataForRows(
        res + row_offset * mapped_depth,
        chunk_size,
        initial_order,
        next_u,
        next_u_min_off,
        partition_next_u,
        slot.compact,
        neug_stream);
    const double metadata_ms = elapsedMsSince(metadata_start);
    neugn_input_build_ms += metadata_ms;
    neugn_total_ms += metadata_ms;

    if (!metadata_ok)
    {
        // Keep the pipeline valid. The join stage will run with original ordering
        // for this chunk if compact score metadata could not be built.
        cudaErrorCheck(cudaEventRecord(slot.scores_ready, neug_stream));
        slot.use_neug = false;
        slot.submitted = true;
        return true;
    }

    const auto input_build_start = HostClock::now();
    build_neugn_batch_inputs_reuse(
        manager, plan, initial_order,
        res + row_offset * mapped_depth,
        chunk_size,
        mapped_depth, neug_model, NUM_VD,
        slot.inputs,
        neug_stream,
        false);
    const double input_build_ms = elapsedMsSince(input_build_start);
    neugn_input_build_ms += input_build_ms;
    neugn_total_ms += input_build_ms;

    if (shouldDumpNeuGNIO())
    {
        cudaErrorCheck(cudaStreamSynchronize(neug_stream));
        dumpNeuGNInputsIfRequested(slot.inputs, schedule_name, row_offset);
    }

    const unsigned long long int candidate_begin = slot.compact.h_offsets.empty() ? 0ull : slot.compact.h_offsets.front();
    const unsigned long long int candidate_end = slot.compact.h_offsets.empty() ? 0ull : slot.compact.h_offsets.back();

    cudaErrorCheck(cudaEventRecord(slot.inference_start, neug_stream));
    neug_model.forward_batch_candidates_from_device(
        slot.inputs.d_edge_src, slot.inputs.d_edge_dst, slot.inputs.edge_stride,
        slot.inputs.d_feat_id, slot.inputs.feature_stride,
        slot.inputs.d_tokens, slot.inputs.token_len,
        slot.inputs.d_subnode, slot.inputs.subnode_stride,
        slot.inputs.edge_counts, slot.inputs.token_mask_len, slot.inputs.batch_size,
        slot.compact.d_offsets,
        slot.compact.d_candidates,
        0ull,
        candidate_begin,
        candidate_end,
        slot.compact.d_scores,
        neug_stream);
    cudaErrorCheck(cudaEventRecord(slot.inference_stop, neug_stream));

    cudaErrorCheck(cudaEventRecord(slot.gather_start, neug_stream));
    cudaErrorCheck(cudaEventRecord(slot.gather_stop, neug_stream));
    cudaErrorCheck(cudaEventRecord(slot.scores_ready, neug_stream));

    slot.use_neug = true;
    slot.submitted = true;
    return true;
}

bool runNeuGNJoinCompactFusionPipeline(
    const HashedTrieManager& manager,
    const Plan& plan,
    const InitialOrder& initial_order,
    PoolElem res,
    unsigned long long int res_size,
    uint8_t mapped_depth,
    PoolElem new_res,
    unsigned long long int kernel_limit,
    unsigned long long int *new_res_size,
    uint8_t next_u,
    uint8_t next_u_min_off,
    uint8_t target_depth,
    bool only_one_group,
    uint32_t *pending_count,
    uint32_t *lb_triggered,
    bool stop_on_first,
    bool count_fms,
    uint32_t *find_first_flag,
    unsigned long long int *d_fms_counter,
    NeuGNCudaModel& neug_model,
    int neug_vocab,
    unsigned long long int chunk_rows,
    bool partition_next_u,
    unsigned long long int& h_new_res_size,
    float& total_kernel,
    double& neugn_total_ms,
    double& neugn_input_build_ms,
    double& neugn_inference_ms,
    double& neugn_logits_copy_ms,
    double& fusion_pipeline_wall_ms,
    unsigned long long int& fusion_pipeline_chunks,
    const char *schedule_name
) {
    if (res_size == 0ull || chunk_rows == 0ull || neug_vocab <= 0) return false;

    cudaStream_t neug_stream = nullptr;
    cudaStream_t join_stream = nullptr;
    cudaErrorCheck(cudaStreamCreateWithFlags(&neug_stream, cudaStreamNonBlocking));
    cudaErrorCheck(cudaStreamCreateWithFlags(&join_stream, cudaStreamNonBlocking));

    NeuGNCompactJoinFusionSlot slots[2];
    for (int i = 0; i < 2; ++i)
    {
        slots[i].create_events();
    }

    bool ok = true;
    const auto pipeline_start = HostClock::now();
    const unsigned long long int num_chunks = DIV_CEIL(res_size, chunk_rows);
    fusion_pipeline_chunks += num_chunks;

    auto submit = [&](unsigned long long int chunk_id) -> bool {
        const int slot_id = static_cast<int>(chunk_id & 1ull);
        const unsigned long long int row_offset = chunk_id * chunk_rows;
        const unsigned long long int chunk_size = std::min<unsigned long long int>(
            chunk_rows,
            res_size - row_offset);
        return enqueueNeuGNCompactFusionChunk(
            manager, plan, initial_order,
            res, row_offset, chunk_size, mapped_depth,
            next_u, next_u_min_off,
            neug_model, neug_vocab,
            partition_next_u,
            neug_stream,
            slots[slot_id],
            neugn_total_ms,
            neugn_input_build_ms,
            schedule_name);
    };

    try
    {
        ok = submit(0ull);
        for (unsigned long long int chunk_id = 0ull; ok && chunk_id < num_chunks; ++chunk_id)
        {
            const int cur_slot_id = static_cast<int>(chunk_id & 1ull);
            NeuGNCompactJoinFusionSlot& cur = slots[cur_slot_id];

            const unsigned long long int next_chunk_id = chunk_id + 1ull;
            if (next_chunk_id < num_chunks)
            {
                ok = submit(next_chunk_id);
                if (!ok) break;
            }

            cudaErrorCheck(cudaStreamWaitEvent(join_stream, cur.scores_ready, 0));
            cudaErrorCheck(cudaEventRecord(cur.join_start, join_stream));
            launchJoinDFSGroupKernelNeuGNCompact(
                res + cur.row_offset * mapped_depth,
                cur.chunk_size,
                new_res, kernel_limit, new_res_size,
                initial_order, next_u, next_u_min_off,
                target_depth, only_one_group, pending_count, lb_triggered,
                stop_on_first, count_fms, find_first_flag, d_fms_counter,
                cur.use_neug ? cur.compact.d_offsets : nullptr,
                cur.use_neug ? cur.compact.d_candidates : nullptr,
                cur.use_neug ? cur.compact.d_scores : nullptr,
                cur.use_neug ? cur.compact.d_query_u : nullptr,
                cur.use_neug ? cur.compact.d_min_off : nullptr,
                cur.use_neug,
                partition_next_u,
                join_stream);
            cudaErrorCheck(cudaEventRecord(cur.join_stop, join_stream));
            cudaErrorCheck(cudaEventRecord(cur.join_done, join_stream));
            cudaErrorCheck(cudaEventSynchronize(cur.join_done));

            accumulateCompactFusionSlotTiming(
                cur, total_kernel,
                neugn_total_ms,
                neugn_inference_ms,
                neugn_logits_copy_ms);

            if (shouldDumpNeuGNIO() && cur.use_neug)
            {
                dumpNeuGNLogitsIfRequested(
                    neug_model.device_output(),
                    cur.chunk_size,
                    neug_vocab,
                    schedule_name,
                    cur.row_offset);
            }

            cudaErrorCheck(cudaMemcpy(
                &h_new_res_size,
                new_res_size,
                sizeof(unsigned long long int),
                cudaMemcpyDeviceToHost));
            if ((stop_on_first && h_new_res_size > 0ull) || h_new_res_size >= kernel_limit)
            {
                break;
            }
        }
    }
    catch (const std::exception& e)
    {
        std::cerr << "NeuGN no-all fusion disabled for this " << schedule_name
                  << " after pipeline error: " << e.what() << std::endl;
        cudaGetLastError();
        ok = false;
    }

    cudaErrorCheck(cudaStreamSynchronize(neug_stream));
    cudaErrorCheck(cudaStreamSynchronize(join_stream));
    fusion_pipeline_wall_ms += elapsedMsSince(pipeline_start);

    for (int i = 0; i < 2; ++i)
    {
        slots[i].release_buffers();
        slots[i].destroy_events();
    }
    cudaErrorCheck(cudaStreamDestroy(neug_stream));
    cudaErrorCheck(cudaStreamDestroy(join_stream));

    return ok;
}


bool completeRemainingQueryVerticesFromPriorityFrontier(
    PoolElem frontier,
    unsigned long long int frontier_size,
    uint8_t frontier_depth,
    PoolElem output,
    unsigned long long int output_limit,
    unsigned long long int *output_size,
    InitialOrder initial_order,
    uint32_t *pending_count,
    uint32_t *lb_triggered,
    uint32_t *find_first_flag,
    unsigned long long int *d_fms_counter,
    unsigned long long int chunk_rows,
    unsigned long long int& h_output_size,
    float& total_kernel,
    unsigned long long int& chunks_tested,
    unsigned long long int& rows_tested
) {
    h_output_size = 0ull;
    chunks_tested = 0ull;
    rows_tested = 0ull;
    if (frontier == 0ull || frontier_size == 0ull || frontier_depth >= NUM_VQ)
    {
        return false;
    }

    chunk_rows = std::max<unsigned long long>(1ull, chunk_rows);
    const unsigned long long int effective_limit = std::max<unsigned long long>(1ull, output_limit);
    const bool verbose = shouldPrintNeuGNPriorityCompletion();

    if (verbose)
    {
        std::cout << "[Priority Completion] frontier=" << frontier_size
                  << " depth=" << static_cast<uint32_t>(frontier_depth)
                  << " chunk_rows=" << chunk_rows
                  << " output_limit=" << effective_limit << std::endl;
    }

    cudaEvent_t gpu_start = nullptr;
    cudaEvent_t gpu_stop = nullptr;
    cudaErrorCheck(cudaEventCreate(&gpu_start));
    cudaErrorCheck(cudaEventCreate(&gpu_stop));

    bool found = false;
    for (unsigned long long int row_begin = 0ull;
         row_begin < frontier_size;
         row_begin += chunk_rows)
    {
        const unsigned long long int chunk_size = std::min<unsigned long long int>(
            chunk_rows,
            frontier_size - row_begin);
        ++chunks_tested;
        rows_tested += chunk_size;

        cudaErrorCheck(cudaMemset(output_size, 0u, sizeof(unsigned long long int)));
        cudaErrorCheck(cudaEventRecord(gpu_start));
        joinDFSGroupKernel<<<DIV_CEIL(chunk_size, JOIN_WARP_PER_BLOCK), JOIN_BLOCK_DIM>>>(
            frontier + row_begin * frontier_depth,
            chunk_size,
            output,
            effective_limit,
            output_size,
            initial_order,
            UINT8_MAX,
            UINT8_MAX,
            NUM_VQ,
            true,
            pending_count,
            lb_triggered,
            true,
            true,
            find_first_flag,
            d_fms_counter
        );
        cudaErrorCheck(cudaGetLastError());
        cudaErrorCheck(cudaEventRecord(gpu_stop));
        cudaErrorCheck(cudaEventSynchronize(gpu_stop));
        float chunk_ms = 0.0f;
        cudaErrorCheck(cudaEventElapsedTime(&chunk_ms, gpu_start, gpu_stop));
        total_kernel += chunk_ms;

        cudaErrorCheck(cudaMemcpy(
            &h_output_size,
            output_size,
            sizeof(unsigned long long int),
            cudaMemcpyDeviceToHost));

        if (verbose)
        {
            std::cout << "[Priority Completion] chunk rows [" << row_begin
                      << ", " << (row_begin + chunk_size)
                      << ") -> matches=" << h_output_size
                      << ", kernel_ms=" << std::fixed << std::setprecision(3)
                      << chunk_ms << std::defaultfloat << std::endl;
        }

        if (h_output_size > 0ull)
        {
            found = true;
            h_output_size = 1ull;
            break;
        }
    }

    cudaErrorCheck(cudaEventDestroy(gpu_start));
    cudaErrorCheck(cudaEventDestroy(gpu_stop));
    return found;
}

uint8_t selectNeuGNLayerMinOff(
    const HashedTrieManager& manager,
    uint8_t next_u,
    const InitialOrder& initial_order,
    uint8_t mapped_depth
) {
    uint8_t best_off = UINT8_MAX;
    uint32_t best_size = UINT32_MAX;
    for (uint8_t i = 0; i < mapped_depth; ++i)
    {
        const uint8_t mapped_u = initial_order.u[i];
        if (mapped_u == UINT8_MAX) continue;
        const uint8_t off = EIDX[next_u * NUM_VQ + mapped_u];
        if (off == UINT8_MAX) continue;
        const uint32_t size = manager.h_compacted_vs_sizes_[off];
        if (size < best_size)
        {
            best_size = size;
            best_off = off;
        }
    }
    return best_off == UINT8_MAX ? manager.GetFirstMinOff(next_u) : best_off;
}

} // namespace

void matchDFSGroupLayerSchedule(
    const HashedTrieManager& manager,
    Plan& plan,
    MemPool& pool,
    PoolElem& res,
    unsigned long long int& res_size,
    bool find_first,
    unsigned long long int *fms
) {
    const auto matching_total_start = HostClock::now();
    TIME_INIT();

    cudaErrorCheck(cudaMemcpyToSymbol(c_plan, &plan, sizeof(Plan)));
    cudaErrorCheck(cudaMemcpyToSymbol(C_MEMPOOL, &pool, sizeof(MemPool)));

    InitialOrder plan_order;
    memset(&plan_order, UINT8_MAX, sizeof(uint8_t) * MAX_VCOUNT);
    for (uint8_t g = 0; g < plan.mask_size_; ++g)
    {
        plan.AddGroup(g, plan_order);
    }

    InitialOrder initial_order;
    memset(&initial_order, UINT8_MAX, sizeof(uint8_t) * MAX_VCOUNT);

    uint32_t *lb_triggered = nullptr;
    uint32_t *pending_count = nullptr;
    unsigned long long int *new_res_size = nullptr;
    uint32_t *find_first_flag = nullptr;
    unsigned long long int *d_fms_counter = nullptr;

    cudaErrorCheck(cudaMalloc(&lb_triggered, sizeof(uint32_t)));
    cudaErrorCheck(cudaMemset(lb_triggered, 0u, sizeof(uint32_t)));
    cudaErrorCheck(cudaMalloc(&pending_count, sizeof(uint32_t)));
    cudaErrorCheck(cudaMemset(pending_count, 0u, sizeof(uint32_t)));
    cudaErrorCheck(cudaMalloc(&new_res_size, sizeof(unsigned long long int)));
    cudaErrorCheck(cudaMemset(new_res_size, 0u, sizeof(unsigned long long int)));

    if (find_first)
    {
        cudaErrorCheck(cudaMalloc(&find_first_flag, sizeof(uint32_t)));
        cudaErrorCheck(cudaMemset(find_first_flag, 0u, sizeof(uint32_t)));
        cudaErrorCheck(cudaMalloc(&d_fms_counter, sizeof(unsigned long long int)));
        cudaErrorCheck(cudaMemset(d_fms_counter, 0u, sizeof(unsigned long long int)));
    }

    PoolElem new_res = pool.TryMax();
    uint8_t old_num_mapped_vs = 1u;
    bool found_first = false;
    bool priority_completion_tried = false;
    unsigned long long int h_new_res_size = 0ull;

    const uint8_t first_u = plan.start_vertex_id_;
    const uint32_t first_min_off = manager.GetFirstMinOff(first_u);
    const unsigned long long int num_warps = DIV_CEIL(manager.h_compacted_vs_sizes_[first_min_off], WARP_SIZE);
    const bool first_layer_is_complete = find_first && (NUM_VQ == 1u);
    const unsigned long long int first_kernel_limit = first_layer_is_complete ? 1ull : pool.capability_;

    TIME_START();
    joinDFSGroupKernel<<<DIV_CEIL(num_warps, JOIN_WARP_PER_BLOCK), JOIN_BLOCK_DIM>>>(
        res, num_warps,
        new_res, first_kernel_limit, new_res_size,
        initial_order, first_u, first_min_off,
        old_num_mapped_vs, true, pending_count, lb_triggered,
        first_layer_is_complete, find_first, find_first_flag, d_fms_counter);
    cudaErrorCheck(cudaGetLastError());
    cudaErrorCheck(cudaDeviceSynchronize());
    TIME_END();

    cudaErrorCheck(cudaMemcpy(&h_new_res_size, new_res_size, sizeof(unsigned long long int), cudaMemcpyDeviceToHost));
    PRINT_LOCAL_TIME("Finish layer expansion 0");
    std::cout << "[Layer 0] query_vertex=" << static_cast<uint32_t>(first_u)
              << " | old_mapped=0"
              << " | target_depth=1"
              << " | use_neug_requested=false"
              << " | use_neug_actual=false"
              << " | reason=seed expansion"
              << " | partial_results=" << h_new_res_size << std::endl;

    if (first_layer_is_complete && h_new_res_size > 0ull)
    {
        res = new_res;
        res_size = 1ull;
        found_first = true;
        goto MATCH_DFS_GROUP_LAYER_FINISH;
    }

    pool.Push(h_new_res_size * old_num_mapped_vs);
    res = new_res;
    res_size = h_new_res_size;
    initial_order.u[0] = first_u;

    while (res_size > 0ull && old_num_mapped_vs < NUM_VQ)
    {
        const uint8_t next_u = plan_order.u[old_num_mapped_vs];
        if (next_u == UINT8_MAX) break;

        const uint8_t layer_id = old_num_mapped_vs;
        const uint8_t target_depth = old_num_mapped_vs + 1u;
        const uint8_t next_u_min_off = selectNeuGNLayerMinOff(manager, next_u, initial_order, old_num_mapped_vs);
        cudaErrorCheck(cudaMemset(new_res_size, 0u, sizeof(unsigned long long int)));
        cudaErrorCheck(cudaDeviceSynchronize());

        new_res = pool.TryMax();
        const unsigned long long int h_max_new_res_size = pool.GetFree() / target_depth;
        const bool current_layer_is_complete = find_first && (target_depth == NUM_VQ);
        const unsigned long long int kernel_limit = current_layer_is_complete ? 1ull : h_max_new_res_size;

        TIME_START();
        launchJoinDFSGroupKernelNeuGN(
            res, res_size,
            new_res, kernel_limit, new_res_size,
            initial_order, next_u, next_u_min_off,
            target_depth, true, pending_count, lb_triggered,
            current_layer_is_complete, find_first, find_first_flag, d_fms_counter,
            nullptr, 0, false, false);
        cudaErrorCheck(cudaDeviceSynchronize());
        TIME_END();

        cudaErrorCheck(cudaMemcpy(&h_new_res_size, new_res_size, sizeof(unsigned long long int), cudaMemcpyDeviceToHost));

        if (current_layer_is_complete && h_new_res_size > 0ull)
        {
            res = new_res;
            res_size = 1ull;
            found_first = true;
            goto MATCH_DFS_GROUP_LAYER_FINISH;
        }

        if (h_new_res_size >= h_max_new_res_size)
        {
            PRINT_LOCAL_TIME("Stop layer expansion " + std::to_string(layer_id));
            std::cout << "[Layer " << static_cast<uint32_t>(layer_id)
                      << "] query_vertex=" << static_cast<uint32_t>(next_u)
                      << " | old_mapped=" << static_cast<uint32_t>(old_num_mapped_vs)
                      << " | target_depth=" << static_cast<uint32_t>(target_depth)
                      << " | use_neug_requested=false"
                      << " | use_neug_actual=false"
                      << " | reason=plain layer expansion"
                      << " | partial_results=" << h_new_res_size << std::endl;
            std::cout << "Layer expansion reached memory limit; combine remaining query vertices with original EGSM join." << std::endl;
            break;
        }

        pool.Push(h_new_res_size * target_depth);
        pool.Pop(res_size * old_num_mapped_vs);
        res = new_res;
        res_size = h_new_res_size;
        initial_order.u[old_num_mapped_vs] = next_u;
        old_num_mapped_vs = target_depth;

        PRINT_LOCAL_TIME("Finish layer expansion " + std::to_string(layer_id));
        std::cout << "[Layer " << static_cast<uint32_t>(layer_id)
                  << "] query_vertex=" << static_cast<uint32_t>(next_u)
                  << " | old_mapped=" << static_cast<uint32_t>(layer_id)
                  << " | target_depth=" << static_cast<uint32_t>(target_depth)
                  << " | use_neug_requested=false"
                  << " | use_neug_actual=false"
                  << " | reason=plain layer expansion"
                  << " | partial_results=" << h_new_res_size << std::endl;

        if (!priority_completion_tried
            && find_first
            && shouldEnableNeuGNPriorityCompletion()
            && target_depth >= getNeuGNPriorityCompletionTriggerDepth(4)
            && target_depth < NUM_VQ)
        {
            priority_completion_tried = true;
            const unsigned long long int chunk_rows = getNeuGNPriorityCompletionChunkRows();
            PoolElem priority_res = pool.TryMax();
            const unsigned long long int priority_limit = 1ull;
            unsigned long long int priority_matches = 0ull;
            unsigned long long int priority_chunks = 0ull;
            unsigned long long int priority_rows = 0ull;

            std::cout << "[Priority Completion] enabled after Layer "
                      << static_cast<uint32_t>(layer_id)
                      << ": frontier=" << res_size
                      << ", depth=" << static_cast<uint32_t>(old_num_mapped_vs)
                      << ", target_depth=" << static_cast<uint32_t>(NUM_VQ)
                      << ", trigger_depth=" << static_cast<uint32_t>(getNeuGNPriorityCompletionTriggerDepth(4))
                      << ", order=plain-no-neugn"
                      << ", chunk_rows=" << chunk_rows << std::endl;

            const bool priority_found = completeRemainingQueryVerticesFromPriorityFrontier(
                res,
                res_size,
                old_num_mapped_vs,
                priority_res,
                priority_limit,
                new_res_size,
                initial_order,
                pending_count,
                lb_triggered,
                find_first_flag,
                d_fms_counter,
                chunk_rows,
                priority_matches,
                total_kernel,
                priority_chunks,
                priority_rows);

            std::cout << "[Priority Completion] summary: found=" << (priority_found ? "true" : "false")
                      << ", chunks_tested=" << priority_chunks
                      << ", rows_tested=" << priority_rows
                      << ", order=plain-no-neugn" << std::endl;

            if (priority_found)
            {
                res = priority_res;
                res_size = 1ull;
                found_first = true;
                std::cout << "[Priority Completion] found first complete match; stop remaining layer expansion." << std::endl;
                goto MATCH_DFS_GROUP_LAYER_FINISH;
            }

            cudaErrorCheck(cudaMemset(new_res_size, 0u, sizeof(unsigned long long int)));
            std::cout << "[Priority Completion] no complete match found; continue normal plain layer expansion." << std::endl;
        }
    }

    if (!found_first && res_size > 0ull && old_num_mapped_vs < NUM_VQ)
    {
        cudaErrorCheck(cudaMemset(new_res_size, 0u, sizeof(unsigned long long int)));
        cudaErrorCheck(cudaDeviceSynchronize());
        new_res = pool.TryMax();
        const unsigned long long int h_max_new_res_size = pool.GetFree() / NUM_VQ;
        const unsigned long long int final_kernel_limit = find_first ? 1ull : h_max_new_res_size;

        TIME_START();
        joinDFSGroupKernel<<<DIV_CEIL(res_size, JOIN_WARP_PER_BLOCK), JOIN_BLOCK_DIM>>>(
            res, res_size,
            new_res, final_kernel_limit, new_res_size,
            initial_order, UINT8_MAX, UINT8_MAX,
            NUM_VQ, find_first ? true : false, pending_count, lb_triggered,
            find_first, find_first, find_first_flag, d_fms_counter);
        cudaErrorCheck(cudaGetLastError());
        cudaErrorCheck(cudaDeviceSynchronize());
        TIME_END();

        cudaErrorCheck(cudaMemcpy(&h_new_res_size, new_res_size, sizeof(unsigned long long int), cudaMemcpyDeviceToHost));
        PRINT_LOCAL_TIME("Finish original EGSM remaining join");
        res = new_res;
        res_size = find_first && h_new_res_size > 0ull ? 1ull : h_new_res_size;
        found_first = find_first && h_new_res_size > 0ull;
    }

MATCH_DFS_GROUP_LAYER_FINISH:
    cudaErrorCheck(cudaDeviceSynchronize());
    const double matching_total_ms = elapsedMsSince(matching_total_start);
    std::cout << '\n';
    printMatchingTimingSummary(matching_total_ms, static_cast<double>(total_kernel), false);

    uint32_t h_lb_triggered = 0u;
    cudaErrorCheck(cudaMemcpy(&h_lb_triggered, lb_triggered, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    std::cout << "Triggered Load Balancing: " << (h_lb_triggered > 0 ? "true" : "false") << '\n';

    if (find_first && fms != nullptr)
    {
        cudaErrorCheck(cudaMemcpy(fms, d_fms_counter, sizeof(unsigned long long int), cudaMemcpyDeviceToHost));
    }

    cudaErrorCheck(cudaFree(lb_triggered));
    cudaErrorCheck(cudaFree(pending_count));
    cudaErrorCheck(cudaFree(new_res_size));
    if (find_first_flag != nullptr) cudaErrorCheck(cudaFree(find_first_flag));
    if (d_fms_counter != nullptr) cudaErrorCheck(cudaFree(d_fms_counter));
}

void matchDFSGroupNeuGNLayerSchedule(
    const HashedTrieManager& manager,
    Plan& plan,
    MemPool& pool,
    PoolElem& res,
    unsigned long long int& res_size,
    NeuGNCudaModel& neug_model,
    int neug_depth,
    bool strict_memory,
    bool find_first,
    unsigned long long int *fms,
    bool fusion,
    bool no_all
) {
    const auto matching_total_start = HostClock::now();
    TIME_INIT();

    cudaErrorCheck(cudaMemcpyToSymbol(c_plan, &plan, sizeof(Plan)));
    cudaErrorCheck(cudaMemcpyToSymbol(C_MEMPOOL, &pool, sizeof(MemPool)));

    InitialOrder plan_order;
    memset(&plan_order, UINT8_MAX, sizeof(uint8_t) * MAX_VCOUNT);
    for (uint8_t g = 0; g < plan.mask_size_; ++g)
    {
        plan.AddGroup(g, plan_order);
    }

    uint8_t first_u = plan.start_vertex_id_;
    uint32_t first_min_off = manager.GetFirstMinOff(plan.start_vertex_id_);
    InitialOrder initial_order;
    memset(&initial_order, UINT8_MAX, sizeof(uint8_t) * MAX_VCOUNT);
    uint32_t *lb_triggered;
    cudaErrorCheck(cudaMalloc(&lb_triggered, sizeof(uint32_t)));
    cudaErrorCheck(cudaMemset(lb_triggered, 0u, sizeof(uint32_t)));

    PoolElem new_res = pool.TryMax();
    unsigned long long int *new_res_size;
    cudaErrorCheck(cudaMalloc(&new_res_size, sizeof(unsigned long long int)));
    cudaErrorCheck(cudaMemset(new_res_size, 0u, sizeof(unsigned long long int)));

    uint32_t *find_first_flag = nullptr;
    unsigned long long int *d_fms_counter = nullptr;
    if (find_first)
    {
        cudaErrorCheck(cudaMalloc(&find_first_flag, sizeof(uint32_t)));
        cudaErrorCheck(cudaMemset(find_first_flag, 0u, sizeof(uint32_t)));
        cudaErrorCheck(cudaMalloc(&d_fms_counter, sizeof(unsigned long long int)));
        cudaErrorCheck(cudaMemset(d_fms_counter, 0u, sizeof(unsigned long long int)));
    }

    uint32_t *pending_count;
    cudaErrorCheck(cudaMalloc(&pending_count, sizeof(uint32_t)));
    cudaErrorCheck(cudaMemset(pending_count, 0u, sizeof(uint32_t)));
    cudaErrorCheck(cudaDeviceSynchronize());

    uint8_t old_num_mapped_vs = 1u;
    unsigned long long int h_max_new_res_size = pool.GetFree();
    bool found_first = false;
    double neugn_total_ms = 0.0;
    double neugn_input_build_ms = 0.0;
    double neugn_inference_ms = 0.0;
    double neugn_logits_copy_ms = 0.0;
    double fusion_pipeline_wall_ms = 0.0;
    unsigned long long int fusion_pipeline_chunks = 0ull;
    bool priority_completion_tried = false;

    if (fusion && no_all)
    {
        std::cout << "NeuGN fusion enabled: double-buffered compact-score chunk pipeline over non-blocking CUDA streams" << std::endl;
        std::cout << "NeuGN no-all enabled: gather compact candidate scores instead of materializing rows*vocab logits" << std::endl;
    }
    else if (fusion)
    {
        std::cout << "NeuGN fusion enabled: double-buffered chunk pipeline over non-blocking CUDA streams" << std::endl;
    }
    else if (no_all)
    {
        std::cout << "NeuGN no-all enabled: gather compact candidate scores instead of materializing rows*vocab logits" << std::endl;
    }
    {
        const unsigned long long min_rows = getNeuGNBudgetMinRows();
        const unsigned long long max_rows = getNeuGNBudgetMaxRows();
        if (min_rows > 0ull || max_rows > 0ull)
        {
            std::cout << "NeuGN row budget enabled:"
                      << " min_rows=" << min_rows
                      << " max_rows=" << max_rows
                      << " (0 means disabled)" << std::endl;
        }
    }

    unsigned long long int num_warps = DIV_CEIL(manager.h_compacted_vs_sizes_[first_min_off], WARP_SIZE);
    TIME_START();
    const bool first_group_is_complete = find_first && (NUM_VQ == 1u);
    const unsigned long long int first_kernel_limit = first_group_is_complete ? 1ull : pool.capability_;
    joinDFSGroupKernel<<<DIV_CEIL(num_warps, JOIN_WARP_PER_BLOCK), JOIN_BLOCK_DIM>>>(
        res, num_warps,
        new_res, first_kernel_limit, new_res_size,
        initial_order, first_u, first_min_off,
        old_num_mapped_vs, true, pending_count, lb_triggered,
        first_group_is_complete, find_first, find_first_flag, d_fms_counter
    );
    cudaErrorCheck(cudaGetLastError());
    cudaErrorCheck(cudaDeviceSynchronize());
    TIME_END();

    unsigned long long int h_new_res_size = 0ul;
    cudaErrorCheck(cudaMemcpy(&h_new_res_size, new_res_size, sizeof(unsigned long long int), cudaMemcpyDeviceToHost));
    PRINT_LOCAL_TIME("Finish layer expansion 0");

    if (first_group_is_complete && h_new_res_size > 0ull)
    {
        res = new_res;
        res_size = 1ull;
        found_first = true;
        goto MATCH_DFS_GROUP_NEUGN_LAYER_FINISH;
    }

    std::cout << "[Layer 0] query_vertex=" << static_cast<uint32_t>(first_u)
              << " | old_mapped=0"
              << " | target_depth=1"
              << " | neug_depth=" << neug_depth
              << " | use_neug_requested=false"
              << " | use_neug_actual=false"
              << " | reason=seed expansion"
              << " | partial_results=" << h_new_res_size << std::endl;
    pool.Push(h_new_res_size * old_num_mapped_vs);
    res = new_res;
    res_size = h_new_res_size;
    initial_order.u[0] = first_u;

    while (res_size > 0ull && old_num_mapped_vs < NUM_VQ)
    {
        const uint8_t next_u = plan_order.u[old_num_mapped_vs];
        if (next_u == UINT8_MAX)
        {
            break;
        }
        // Keep initial_order as the order of vertices already materialized in `res`.
        // The next query vertex is passed separately through next_u/next_u_min_off.
        // Writing it into initial_order here would make the kernel interpret each
        // old partial-result row as if it already had target_depth columns.
        const uint8_t layer_id = old_num_mapped_vs;
        const uint8_t target_depth = old_num_mapped_vs + 1u;
        const uint8_t next_u_min_off = selectNeuGNLayerMinOff(manager, next_u, initial_order, old_num_mapped_vs);
        const bool use_neug_requested_by_depth = old_num_mapped_vs < static_cast<uint8_t>(neug_depth);
        bool use_neug_requested = use_neug_requested_by_depth;
        bool use_neug_actual_this_layer = false;
        std::string use_neug_reason = use_neug_requested_by_depth ? "requested" : "neugn_depth reached";
        if (use_neug_requested_by_depth)
        {
            std::string budget_reason;
            if (!allowNeuGNForRowBudget(res_size, budget_reason))
            {
                use_neug_requested = false;
                use_neug_reason = budget_reason;
                if (shouldPrintNeuGNBudget())
                {
                    std::cout << "[NeuGN budget] layer=" << static_cast<uint32_t>(layer_id)
                              << " skipped NeuGN: " << budget_reason << std::endl;
                }
            }
        }

        cudaErrorCheck(cudaMemset(new_res_size, 0u, sizeof(unsigned long long int)));
        cudaErrorCheck(cudaDeviceSynchronize());

        new_res = pool.TryMax();
        h_max_new_res_size = pool.GetFree() / target_depth;
        const bool current_layer_is_complete = find_first && (target_depth == NUM_VQ);
        const unsigned long long int kernel_limit = current_layer_is_complete ? 1ull : h_max_new_res_size;
        const int neug_vocab = neug_model.vocab_size();

        if (!use_neug_requested)
        {
            TIME_START();
            launchJoinDFSGroupKernelNeuGN(
                res, res_size,
                new_res, kernel_limit, new_res_size,
                initial_order, next_u, next_u_min_off,
                target_depth, true, pending_count, lb_triggered,
                current_layer_is_complete, find_first, find_first_flag, d_fms_counter,
                nullptr, neug_vocab, false, false
            );
            cudaErrorCheck(cudaDeviceSynchronize());
            TIME_END();
            cudaErrorCheck(cudaMemcpy(&h_new_res_size, new_res_size, sizeof(unsigned long long int), cudaMemcpyDeviceToHost));
        }
        else if (no_all)
        {
            if (fusion)
            {
                const int forward_batch_size = std::max(1, getNeuGNForwardBatchSize());
                const unsigned long long int compact_chunk_rows = static_cast<unsigned long long int>(forward_batch_size);
                const auto layer_fusion_start = HostClock::now();
                const float total_kernel_before_fusion_layer = total_kernel;
                const bool fusion_ok = runNeuGNJoinCompactFusionPipeline(
                    manager, plan, initial_order,
                    res, res_size, old_num_mapped_vs,
                    new_res, kernel_limit, new_res_size,
                    next_u, next_u_min_off, target_depth,
                    true, pending_count, lb_triggered,
                    current_layer_is_complete, find_first, find_first_flag, d_fms_counter,
                    neug_model, neug_vocab, compact_chunk_rows, false,
                    h_new_res_size,
                    total_kernel,
                    neugn_total_ms, neugn_input_build_ms,
                    neugn_inference_ms, neugn_logits_copy_ms,
                    fusion_pipeline_wall_ms, fusion_pipeline_chunks,
                    "layer-no-all-fusion");
                diff = HostClock::now() - layer_fusion_start;
                kernel_time = total_kernel - total_kernel_before_fusion_layer;
                if (fusion_ok)
                {
                    use_neug_actual_this_layer = true;
                    use_neug_reason = "no-all fusion pipeline active";
                }
                else
                {
                    use_neug_reason = "no-all fusion failed; fallback compact scoring";
                    cudaErrorCheck(cudaMemset(new_res_size, 0u, sizeof(unsigned long long int)));
                    cudaErrorCheck(cudaDeviceSynchronize());

                    NeuGNCompactCandidateScores compact_scores;
                    const bool use_neug = buildNeuGNCompactCandidateScoresForCurrentRows(
                        manager, plan, initial_order,
                        res,
                        res_size,
                        old_num_mapped_vs,
                        next_u,
                        next_u_min_off,
                        neug_model,
                        compact_scores,
                        neugn_total_ms,
                        neugn_input_build_ms,
                        neugn_inference_ms,
                        neugn_logits_copy_ms,
                        "layer-no-all",
                        0ull,
                        false);
                    if (use_neug)
                    {
                        use_neug_actual_this_layer = true;
                        use_neug_reason = "compact candidate scoring active";
                    }
                    else
                    {
                        use_neug_reason = "compact scoring unavailable; fallback original ordering";
                    }

                    TIME_START();
                    launchJoinDFSGroupKernelNeuGNCompact(
                        res, res_size,
                        new_res, kernel_limit, new_res_size,
                        initial_order, next_u, next_u_min_off,
                        target_depth, true, pending_count, lb_triggered,
                        current_layer_is_complete, find_first, find_first_flag, d_fms_counter,
                        use_neug ? compact_scores.d_offsets : nullptr,
                        use_neug ? compact_scores.d_candidates : nullptr,
                        use_neug ? compact_scores.d_scores : nullptr,
                        use_neug ? compact_scores.d_query_u : nullptr,
                        use_neug ? compact_scores.d_min_off : nullptr,
                        use_neug, false);
                    cudaErrorCheck(cudaDeviceSynchronize());
                    TIME_END();
                    releaseNeuGNCompactCandidateScores(compact_scores);
                    cudaErrorCheck(cudaMemcpy(&h_new_res_size, new_res_size, sizeof(unsigned long long int), cudaMemcpyDeviceToHost));
                }
            }
            else
            {
                NeuGNCompactCandidateScores compact_scores;
                const bool use_neug = buildNeuGNCompactCandidateScoresForCurrentRows(
                    manager, plan, initial_order,
                    res,
                    res_size,
                    old_num_mapped_vs,
                    next_u,
                    next_u_min_off,
                    neug_model,
                    compact_scores,
                    neugn_total_ms,
                    neugn_input_build_ms,
                    neugn_inference_ms,
                    neugn_logits_copy_ms,
                    "layer-no-all",
                    0ull,
                    false);
                if (use_neug)
                {
                    use_neug_actual_this_layer = true;
                    use_neug_reason = "compact candidate scoring active";
                }
                else
                {
                    use_neug_reason = "compact scoring unavailable; fallback original ordering";
                }

                TIME_START();
                launchJoinDFSGroupKernelNeuGNCompact(
                    res, res_size,
                    new_res, kernel_limit, new_res_size,
                    initial_order, next_u, next_u_min_off,
                    target_depth, true, pending_count, lb_triggered,
                    current_layer_is_complete, find_first, find_first_flag, d_fms_counter,
                    use_neug ? compact_scores.d_offsets : nullptr,
                    use_neug ? compact_scores.d_candidates : nullptr,
                    use_neug ? compact_scores.d_scores : nullptr,
                    use_neug ? compact_scores.d_query_u : nullptr,
                    use_neug ? compact_scores.d_min_off : nullptr,
                    use_neug, false);
                cudaErrorCheck(cudaDeviceSynchronize());
                TIME_END();
                releaseNeuGNCompactCandidateScores(compact_scores);
                cudaErrorCheck(cudaMemcpy(&h_new_res_size, new_res_size, sizeof(unsigned long long int), cudaMemcpyDeviceToHost));
            }
        }
        else if (strict_memory || fusion)
        {
            const int forward_batch_size = getNeuGNForwardBatchSize();
            const size_t logits_row_bytes = static_cast<size_t>(neug_vocab) * sizeof(float);
            size_t logits_rows = res_size;
            if (logits_row_bytes > 0)
            {
                logits_rows = std::min<unsigned long long int>(
                    res_size,
                    std::max<size_t>(1u, getNeuGNLogitsBufferLimitBytes() / logits_row_bytes));
            }
            logits_rows = std::max<size_t>(1u, std::min<size_t>(logits_rows, static_cast<size_t>(std::max(1, forward_batch_size))));

            float *d_logits = nullptr;
            while (logits_rows > 0)
            {
                const size_t logits_bytes = logits_rows * logits_row_bytes;
                cudaError_t logits_alloc_status = cudaMalloc(&d_logits, logits_bytes);
                if (logits_alloc_status == cudaSuccess)
                {
                    break;
                }
                cudaGetLastError();
                logits_rows /= 2;
            }

            if (d_logits == nullptr)
            {
                use_neug_reason = "logits allocation failed; fallback original ordering";
                std::cerr << "NeuGN inference skipped for this layer: cannot allocate chunked logits buffer" << std::endl;
                TIME_START();
                launchJoinDFSGroupKernelNeuGN(
                    res, res_size,
                    new_res, kernel_limit, new_res_size,
                    initial_order, next_u, next_u_min_off,
                    target_depth, true, pending_count, lb_triggered,
                    current_layer_is_complete, find_first, find_first_flag, d_fms_counter,
                    nullptr, neug_vocab, false, false
                );
                cudaErrorCheck(cudaDeviceSynchronize());
                TIME_END();
                cudaErrorCheck(cudaMemcpy(&h_new_res_size, new_res_size, sizeof(unsigned long long int), cudaMemcpyDeviceToHost));
            }
            else if (fusion)
            {
                cudaErrorCheck(cudaFree(d_logits));
                d_logits = nullptr;

                const auto layer_fusion_start = HostClock::now();
                const float total_kernel_before_fusion_layer = total_kernel;
                const bool fusion_ok = runNeuGNJoinFusionPipeline(
                    manager, plan, initial_order,
                    res, res_size, old_num_mapped_vs,
                    new_res, kernel_limit, new_res_size,
                    next_u, next_u_min_off, target_depth,
                    true, pending_count, lb_triggered,
                    current_layer_is_complete, find_first, find_first_flag, d_fms_counter,
                    neug_model, neug_vocab, logits_rows, false,
                    h_new_res_size,
                    total_kernel,
                    neugn_total_ms, neugn_input_build_ms,
                    neugn_inference_ms, neugn_logits_copy_ms,
                    fusion_pipeline_wall_ms, fusion_pipeline_chunks,
                    "layer-fusion");
                diff = HostClock::now() - layer_fusion_start;
                kernel_time = total_kernel - total_kernel_before_fusion_layer;
                if (fusion_ok)
                {
                    use_neug_actual_this_layer = true;
                    use_neug_reason = "fusion pipeline active";
                }
                else
                {
                    use_neug_reason = "fusion failed; fallback original ordering";
                    cudaErrorCheck(cudaMemset(new_res_size, 0u, sizeof(unsigned long long int)));
                    cudaErrorCheck(cudaDeviceSynchronize());
                    h_new_res_size = 0ull;
                    TIME_START();
                    launchJoinDFSGroupKernelNeuGN(
                        res, res_size,
                        new_res, kernel_limit, new_res_size,
                        initial_order, next_u, next_u_min_off,
                        target_depth, true, pending_count, lb_triggered,
                        current_layer_is_complete, find_first, find_first_flag, d_fms_counter,
                        nullptr, neug_vocab, false, false
                    );
                    cudaErrorCheck(cudaDeviceSynchronize());
                    TIME_END();
                    cudaErrorCheck(cudaMemcpy(&h_new_res_size, new_res_size, sizeof(unsigned long long int), cudaMemcpyDeviceToHost));
                }
            }
            else
            {
                for (unsigned long long int row_offset = 0; row_offset < res_size; row_offset += logits_rows)
                {
                    const unsigned long long int logits_chunk_size = std::min<unsigned long long int>(
                        static_cast<unsigned long long int>(logits_rows),
                        res_size - row_offset);
                    const bool use_neug = buildNeuGNLogitsForCurrentRows(
                        manager, plan, initial_order,
                        res + row_offset * old_num_mapped_vs,
                        logits_chunk_size,
                        old_num_mapped_vs,
                        neug_model,
                        d_logits,
                        neugn_total_ms,
                        neugn_input_build_ms,
                        neugn_inference_ms,
                        neugn_logits_copy_ms,
                        "layer-strict",
                        row_offset);
                    if (use_neug)
                    {
                        use_neug_actual_this_layer = true;
                        use_neug_reason = "scoring active";
                    }

                    TIME_START();
                    launchJoinDFSGroupKernelNeuGN(
                        res + row_offset * old_num_mapped_vs, logits_chunk_size,
                        new_res, kernel_limit, new_res_size,
                        initial_order, next_u, next_u_min_off,
                        target_depth, true, pending_count, lb_triggered,
                        current_layer_is_complete, find_first, find_first_flag, d_fms_counter,
                        d_logits, neug_vocab, use_neug, false
                    );
                    cudaErrorCheck(cudaDeviceSynchronize());
                    TIME_END();

                    cudaErrorCheck(cudaMemcpy(&h_new_res_size, new_res_size, sizeof(unsigned long long int), cudaMemcpyDeviceToHost));
                    if ((current_layer_is_complete && h_new_res_size > 0ull) || h_new_res_size >= h_max_new_res_size)
                    {
                        break;
                    }
                }
                cudaErrorCheck(cudaFree(d_logits));
            }
        }
        else
        {
            float *d_logits = nullptr;
            const size_t logits_bytes = static_cast<size_t>(res_size) * neug_vocab * sizeof(float);
            cudaError_t logits_alloc_status = cudaMalloc(&d_logits, logits_bytes);
            bool use_neug = false;
            if (logits_alloc_status == cudaSuccess)
            {
                use_neug = buildNeuGNLogitsForCurrentRows(
                    manager, plan, initial_order, res, res_size,
                    old_num_mapped_vs, neug_model, d_logits,
                    neugn_total_ms, neugn_input_build_ms, neugn_inference_ms, neugn_logits_copy_ms,
                    "layer", 0ull);
                if (use_neug)
                {
                    use_neug_actual_this_layer = true;
                    use_neug_reason = "scoring active";
                }
                else
                {
                    use_neug_reason = "inference unavailable; fallback original ordering";
                }
            }
            else
            {
                use_neug_reason = "logits allocation failed; fallback original ordering";
                std::cerr << "NeuGN inference skipped for this layer: cannot allocate logits buffer ("
                          << cudaGetErrorString(logits_alloc_status) << ")" << std::endl;
                cudaGetLastError();
            }

            TIME_START();
            launchJoinDFSGroupKernelNeuGN(
                res, res_size,
                new_res, kernel_limit, new_res_size,
                initial_order, next_u, next_u_min_off,
                target_depth, true, pending_count, lb_triggered,
                current_layer_is_complete, find_first, find_first_flag, d_fms_counter,
                d_logits, neug_vocab, use_neug, false
            );
            cudaErrorCheck(cudaDeviceSynchronize());
            TIME_END();
            if (d_logits != nullptr)
            {
                cudaErrorCheck(cudaFree(d_logits));
            }
            cudaErrorCheck(cudaMemcpy(&h_new_res_size, new_res_size, sizeof(unsigned long long int), cudaMemcpyDeviceToHost));
        }

        if (current_layer_is_complete && h_new_res_size > 0ull)
        {
            res = new_res;
            res_size = 1ull;
            found_first = true;
            goto MATCH_DFS_GROUP_NEUGN_LAYER_FINISH;
        }

        if (h_new_res_size >= h_max_new_res_size)
        {
            PRINT_LOCAL_TIME("Stop layer expansion " + std::to_string(layer_id));
            std::cout << "[Layer " << static_cast<uint32_t>(layer_id)
                      << "] query_vertex=" << static_cast<uint32_t>(next_u)
                      << " | old_mapped=" << static_cast<uint32_t>(old_num_mapped_vs)
                      << " | target_depth=" << static_cast<uint32_t>(target_depth)
                      << " | neug_depth=" << neug_depth
                      << " | use_neug_requested=" << (use_neug_requested ? "true" : "false")
                      << " | use_neug_actual=" << (use_neug_actual_this_layer ? "true" : "false")
                      << " | reason=" << use_neug_reason
                      << " | partial_results=" << h_new_res_size << std::endl;
            std::cout << "Layer expansion reached memory limit; combine remaining query vertices with original EGSM join." << std::endl;
            break;
        }

        pool.Push(h_new_res_size * target_depth);
        pool.Pop(res_size * old_num_mapped_vs);
        res = new_res;
        res_size = h_new_res_size;

        // The just-expanded vertex is materialized in the new partial-result rows
        // from this point onward, so it becomes part of initial_order only now.
        initial_order.u[old_num_mapped_vs] = next_u;
        old_num_mapped_vs = target_depth;

        PRINT_LOCAL_TIME("Finish layer expansion " + std::to_string(layer_id));
        std::cout << "[Layer " << static_cast<uint32_t>(layer_id)
                  << "] query_vertex=" << static_cast<uint32_t>(next_u)
                  << " | old_mapped=" << static_cast<uint32_t>(layer_id)
                  << " | target_depth=" << static_cast<uint32_t>(target_depth)
                  << " | neug_depth=" << neug_depth
                  << " | use_neug_requested=" << (use_neug_requested ? "true" : "false")
                  << " | use_neug_actual=" << (use_neug_actual_this_layer ? "true" : "false")
                  << " | reason=" << use_neug_reason
                  << " | partial_results=" << h_new_res_size << std::endl;
        if (!priority_completion_tried
            && find_first
            && shouldEnableNeuGNPriorityCompletion()
            && use_neug_actual_this_layer
            && target_depth >= getNeuGNPriorityCompletionTriggerDepth(neug_depth)
            && target_depth < NUM_VQ)
        {
            priority_completion_tried = true;
            const unsigned long long int chunk_rows = getNeuGNPriorityCompletionChunkRows();
            PoolElem priority_res = pool.TryMax();
            const unsigned long long int priority_limit = 1ull;
            unsigned long long int priority_matches = 0ull;
            unsigned long long int priority_chunks = 0ull;
            unsigned long long int priority_rows = 0ull;
            std::cout << "[Priority Completion] enabled after Layer "
                      << static_cast<uint32_t>(layer_id)
                      << ": frontier=" << res_size
                      << ", depth=" << static_cast<uint32_t>(old_num_mapped_vs)
                      << ", target_depth=" << static_cast<uint32_t>(NUM_VQ)
                      << ", trigger_depth=" << static_cast<uint32_t>(getNeuGNPriorityCompletionTriggerDepth(neug_depth))
                      << ", order=neugn-ranked"
                      << ", chunk_rows=" << chunk_rows << std::endl;

            const bool priority_found = completeRemainingQueryVerticesFromPriorityFrontier(
                res,
                res_size,
                old_num_mapped_vs,
                priority_res,
                priority_limit,
                new_res_size,
                initial_order,
                pending_count,
                lb_triggered,
                find_first_flag,
                d_fms_counter,
                chunk_rows,
                priority_matches,
                total_kernel,
                priority_chunks,
                priority_rows);

            std::cout << "[Priority Completion] summary: found=" << (priority_found ? "true" : "false")
                      << ", chunks_tested=" << priority_chunks
                      << ", rows_tested=" << priority_rows
                      << ", order=neugn-ranked" << std::endl;

            if (priority_found)
            {
                res = priority_res;
                res_size = 1ull;
                found_first = true;
                std::cout << "[Priority Completion] found first complete match; stop remaining layer expansion." << std::endl;
                goto MATCH_DFS_GROUP_NEUGN_LAYER_FINISH;
            }

            cudaErrorCheck(cudaMemset(new_res_size, 0u, sizeof(unsigned long long int)));
            std::cout << "[Priority Completion] no complete match found in prioritized frontier; continue normal layer expansion." << std::endl;
        }
    }

    if (!found_first && res_size > 0ull && old_num_mapped_vs < NUM_VQ)
    {
        cudaErrorCheck(cudaMemset(new_res_size, 0u, sizeof(unsigned long long int)));
        cudaErrorCheck(cudaDeviceSynchronize());

        new_res = pool.TryMax();
        h_max_new_res_size = pool.GetFree() / NUM_VQ;
        const unsigned long long int final_kernel_limit = find_first ? 1ull : h_max_new_res_size;

        TIME_START();
        joinDFSGroupKernel<<<DIV_CEIL(res_size, JOIN_WARP_PER_BLOCK), JOIN_BLOCK_DIM>>>(
            res, res_size,
            new_res, final_kernel_limit, new_res_size,
            initial_order, UINT8_MAX, UINT8_MAX,
            NUM_VQ, find_first ? true : false, pending_count, lb_triggered,
            find_first, find_first, find_first_flag, d_fms_counter
        );
        cudaErrorCheck(cudaGetLastError());
        cudaErrorCheck(cudaDeviceSynchronize());
        TIME_END();

        cudaErrorCheck(cudaMemcpy(&h_new_res_size, new_res_size, sizeof(unsigned long long int), cudaMemcpyDeviceToHost));
        PRINT_LOCAL_TIME("Finish original EGSM remaining join");

        if (find_first && h_new_res_size > 0ull)
        {
            res = new_res;
            res_size = 1ull;
            found_first = true;
        }
        else
        {
            res_size = h_new_res_size;
        }
    }

MATCH_DFS_GROUP_NEUGN_LAYER_FINISH:
    cudaErrorCheck(cudaDeviceSynchronize());
    const double matching_total_ms = elapsedMsSince(matching_total_start);

    std::cout << '\n';
    printMatchingTimingSummary(
        matching_total_ms,
        static_cast<double>(total_kernel),
        true,
        neugn_total_ms,
        neugn_input_build_ms,
        neugn_inference_ms,
        neugn_logits_copy_ms,
        no_all);
    if (fusion)
    {
        std::cout << "Fusion pipeline chunks: " << fusion_pipeline_chunks << '\n';
        std::cout << "Fusion pipeline wall time (ms): "
                  << std::fixed << std::setprecision(3) << fusion_pipeline_wall_ms
                  << " (host wall inside overlapped chunk pipeline)\n";
    }

    uint32_t h_lb_triggered;
    cudaErrorCheck(cudaMemcpy(&h_lb_triggered, lb_triggered, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    std::cout << "Triggered Load Balancing: " << (h_lb_triggered > 0 ? "true" : "false") << '\n';

    if (find_first && fms != nullptr)
    {
        cudaErrorCheck(cudaMemcpy(fms, d_fms_counter, sizeof(unsigned long long int), cudaMemcpyDeviceToHost));
    }

    cudaErrorCheck(cudaFree(lb_triggered));
    cudaErrorCheck(cudaFree(pending_count));
    cudaErrorCheck(cudaFree(new_res_size));
    if (find_first_flag != nullptr) cudaErrorCheck(cudaFree(find_first_flag));
    if (d_fms_counter != nullptr) cudaErrorCheck(cudaFree(d_fms_counter));
}



void matchDFSGroupNeuGN(
    const HashedTrieManager& manager,
    Plan& plan,
    MemPool& pool,
    PoolElem& res,
    unsigned long long int& res_size,
    NeuGNCudaModel& neug_model,
    int neug_depth,
    bool layer_expansion,
    bool strict_memory,
    bool find_first,
    unsigned long long int *fms,
    bool fusion,
    bool no_all
) {
    if (neug_depth <= 0)
    {
        if (layer_expansion)
        {
            matchDFSGroupLayerSchedule(manager, plan, pool, res, res_size, find_first, fms);
        }
        else
        {
            matchDFSGroup(manager, plan, pool, res, res_size, find_first, fms);
        }
        return;
    }

    std::string incompat_reason;
    if (!isNeuGNCompatibleWithCurrentQuery(manager, neug_model, incompat_reason))
    {
        std::cerr << "NeuGN disabled for this query: incompatible model/input dimensions ("
                  << incompat_reason << "). Falling back to original EGSM join.\n";
        std::cerr << "Hint: num_nodes/num_edges/token_len are now dynamic; this fallback means an architectural limit "
                  << "such as sub_node_id_size, pos_size, or vocabulary size is incompatible.\n";
        if (layer_expansion)
        {
            matchDFSGroupLayerSchedule(manager, plan, pool, res, res_size, find_first, fms);
        }
        else
        {
            matchDFSGroup(manager, plan, pool, res, res_size, find_first, fms);
        }
        return;
    }

    if (layer_expansion)
    {
        matchDFSGroupNeuGNLayerSchedule(manager, plan, pool, res, res_size, neug_model, neug_depth, strict_memory, find_first, fms, fusion, no_all);
        return;
    }

    if (fusion)
    {
        std::cerr << "NeuGN fusion is currently implemented for --layer; using the existing group schedule without stream overlap." << std::endl;
    }

    const auto matching_total_start = HostClock::now();
    TIME_INIT();

    cudaErrorCheck(cudaMemcpyToSymbol(c_plan, &plan, sizeof(Plan)));
    cudaErrorCheck(cudaMemcpyToSymbol(C_MEMPOOL, &pool, sizeof(MemPool)));

    uint8_t first_u = plan.start_vertex_id_;
    uint32_t first_min_off = manager.GetFirstMinOff(plan.start_vertex_id_);
    InitialOrder initial_order;
    memset(&initial_order, UINT8_MAX, sizeof(uint8_t) * MAX_VCOUNT);
    uint32_t *lb_triggered;
    cudaErrorCheck(cudaMalloc(&lb_triggered, sizeof(uint32_t)));
    cudaErrorCheck(cudaMemset(lb_triggered, 0u, sizeof(uint32_t)));

    PoolElem new_res = pool.TryMax();
    unsigned long long int *new_res_size;
    cudaErrorCheck(cudaMalloc(&new_res_size, sizeof(unsigned long long int)));
    cudaErrorCheck(cudaMemset(new_res_size, 0u, sizeof(unsigned long long int)));

    uint32_t *find_first_flag = nullptr;
    unsigned long long int *d_fms_counter = nullptr;
    if (find_first)
    {
        cudaErrorCheck(cudaMalloc(&find_first_flag, sizeof(uint32_t)));
        cudaErrorCheck(cudaMemset(find_first_flag, 0u, sizeof(uint32_t)));
        cudaErrorCheck(cudaMalloc(&d_fms_counter, sizeof(unsigned long long int)));
        cudaErrorCheck(cudaMemset(d_fms_counter, 0u, sizeof(unsigned long long int)));
    }
    cudaErrorCheck(cudaDeviceSynchronize());

    uint32_t num_finished_groups = 0u;
    uint32_t num_mapped_vs = 1u, old_num_mapped_vs = 1u;
    unsigned long long int h_max_new_res_size = pool.GetFree();
    bool found_first = false;
    double neugn_total_ms = 0.0;
    double neugn_input_build_ms = 0.0;
    double neugn_inference_ms = 0.0;
    double neugn_logits_copy_ms = 0.0;

    unsigned long long int num_warps = DIV_CEIL(manager.h_compacted_vs_sizes_[first_min_off], WARP_SIZE);
    uint32_t *pending_count;
    cudaErrorCheck(cudaMalloc(&pending_count, sizeof(uint32_t)));
    cudaErrorCheck(cudaMemset(pending_count, 0u, sizeof(uint32_t)));

    TIME_START();
    const bool first_group_is_complete = find_first && (NUM_VQ == 1u);
    const unsigned long long int first_kernel_limit = first_group_is_complete ? 1ull : pool.capability_;
    joinDFSGroupKernel<<<DIV_CEIL(num_warps, JOIN_WARP_PER_BLOCK), JOIN_BLOCK_DIM>>>(
        res, num_warps,
        new_res, first_kernel_limit, new_res_size,
        initial_order, first_u, first_min_off,
        num_mapped_vs, true, pending_count, lb_triggered,
        first_group_is_complete, find_first, find_first_flag, d_fms_counter
    );
    cudaErrorCheck(cudaGetLastError());
    cudaErrorCheck(cudaDeviceSynchronize());
    TIME_END();
    PRINT_LOCAL_TIME("Finish group " + std::to_string(num_finished_groups));

    unsigned long long int h_new_res_size = 0ul;
    cudaErrorCheck(cudaMemcpy(&h_new_res_size, new_res_size, sizeof(unsigned long long int), cudaMemcpyDeviceToHost));

    if (first_group_is_complete && h_new_res_size > 0ull)
    {
        res = new_res;
        res_size = 1ull;
        found_first = true;
        goto MATCH_DFS_GROUP_NEUGN_FINISH;
    }

    std::cout << "Group " << num_finished_groups << " # partial results: " << h_new_res_size << std::endl;
    pool.Push(h_new_res_size * num_mapped_vs);
    res = new_res;
    res_size = h_new_res_size;

    plan.AddGroup(num_finished_groups, initial_order);
    num_finished_groups++;

    while (num_finished_groups < plan.mask_size_)
    {
        if (res_size == 0ull)
        {
            break;
        }

        cudaErrorCheck(cudaMemset(new_res_size, 0u, sizeof(unsigned long long int)));
        cudaErrorCheck(cudaDeviceSynchronize());

        new_res = pool.TryMax();
        num_mapped_vs += popc(plan.masks_[num_finished_groups]);
        h_max_new_res_size = pool.GetFree() / num_mapped_vs;

        const bool current_group_is_complete = find_first && (num_mapped_vs == NUM_VQ);
        const unsigned long long int kernel_limit = current_group_is_complete ? 1ull : h_max_new_res_size;
        const bool use_neug_requested_by_depth = old_num_mapped_vs < static_cast<uint32_t>(neug_depth);
        bool use_neug_requested = use_neug_requested_by_depth;
        if (use_neug_requested_by_depth)
        {
            std::string budget_reason;
            if (!allowNeuGNForRowBudget(res_size, budget_reason))
            {
                use_neug_requested = false;
                if (shouldPrintNeuGNBudget())
                {
                    std::cout << "[NeuGN budget] group=" << num_finished_groups
                              << " skipped NeuGN: " << budget_reason << std::endl;
                }
            }
        }
        const int neug_vocab = neug_model.vocab_size();

        if (use_neug_requested)
        {
            if (no_all)
            {
                NeuGNCompactCandidateScores compact_scores;
                const bool use_neug = buildNeuGNCompactCandidateScoresForCurrentRows(
                    manager, plan, initial_order,
                    res,
                    res_size,
                    static_cast<uint8_t>(old_num_mapped_vs),
                    UINT8_MAX,
                    UINT8_MAX,
                    neug_model,
                    compact_scores,
                    neugn_total_ms,
                    neugn_input_build_ms,
                    neugn_inference_ms,
                    neugn_logits_copy_ms,
                    "group-no-all",
                    0ull,
                    false);

                TIME_START();
                launchJoinDFSGroupKernelNeuGNCompact(
                    res, res_size,
                    new_res, kernel_limit, new_res_size,
                    initial_order, UINT8_MAX, UINT8_MAX,
                    num_mapped_vs, true, pending_count, lb_triggered,
                    current_group_is_complete, find_first, find_first_flag, d_fms_counter,
                    use_neug ? compact_scores.d_offsets : nullptr,
                    use_neug ? compact_scores.d_candidates : nullptr,
                    use_neug ? compact_scores.d_scores : nullptr,
                    use_neug ? compact_scores.d_query_u : nullptr,
                    use_neug ? compact_scores.d_min_off : nullptr,
                    use_neug, false);
                cudaErrorCheck(cudaDeviceSynchronize());
                TIME_END();
                releaseNeuGNCompactCandidateScores(compact_scores);

                cudaErrorCheck(cudaMemcpy(&h_new_res_size, new_res_size, sizeof(unsigned long long int), cudaMemcpyDeviceToHost));
            }
            else if (strict_memory)
            {
                const int forward_batch_size = getNeuGNForwardBatchSize();
                const size_t logits_row_bytes = static_cast<size_t>(neug_vocab) * sizeof(float);
                size_t logits_rows = res_size;
                if (logits_row_bytes > 0)
                {
                    logits_rows = std::min<unsigned long long int>(
                        res_size,
                        std::max<size_t>(1u, getNeuGNLogitsBufferLimitBytes() / logits_row_bytes));
                }

                float *d_logits = nullptr;
                while (logits_rows > 0)
                {
                    const size_t logits_bytes = logits_rows * logits_row_bytes;
                    cudaError_t logits_alloc_status = cudaMalloc(&d_logits, logits_bytes);
                    if (logits_alloc_status == cudaSuccess)
                    {
                        break;
                    }
                    cudaGetLastError();
                    logits_rows /= 2;
                }

                if (d_logits == nullptr)
                {
                    std::cerr << "NeuGN inference skipped for this group: cannot allocate chunked logits buffer" << std::endl;
                    TIME_START();
                    launchJoinDFSGroupKernelNeuGN(
                        res, res_size,
                        new_res, kernel_limit, new_res_size,
                        initial_order, UINT8_MAX, UINT8_MAX,
                        num_mapped_vs, true, pending_count, lb_triggered,
                        current_group_is_complete, find_first, find_first_flag, d_fms_counter,
                        nullptr, neug_vocab, false, false
                    );
                    cudaErrorCheck(cudaDeviceSynchronize());
                    TIME_END();

                    cudaErrorCheck(cudaMemcpy(&h_new_res_size, new_res_size, sizeof(unsigned long long int), cudaMemcpyDeviceToHost));
                }
                else
                {
                    for (unsigned long long int row_offset = 0; row_offset < res_size; row_offset += logits_rows)
                    {
                        const unsigned long long int logits_chunk_size = std::min<unsigned long long int>(
                            static_cast<unsigned long long int>(logits_rows),
                            res_size - row_offset);
                        const bool use_neug = buildNeuGNLogitsForCurrentRows(
                            manager, plan, initial_order,
                            res + row_offset * old_num_mapped_vs,
                            logits_chunk_size,
                            static_cast<uint8_t>(old_num_mapped_vs),
                            neug_model,
                            d_logits,
                            neugn_total_ms,
                            neugn_input_build_ms,
                            neugn_inference_ms,
                            neugn_logits_copy_ms,
                            "group-strict",
                            row_offset);

                        TIME_START();
                        launchJoinDFSGroupKernelNeuGN(
                            res + row_offset * old_num_mapped_vs, logits_chunk_size,
                            new_res, kernel_limit, new_res_size,
                            initial_order, UINT8_MAX, UINT8_MAX,
                            num_mapped_vs, true, pending_count, lb_triggered,
                            current_group_is_complete, find_first, find_first_flag, d_fms_counter,
                            d_logits, neug_vocab, use_neug, false
                        );
                        cudaErrorCheck(cudaDeviceSynchronize());
                        TIME_END();

                        cudaErrorCheck(cudaMemcpy(&h_new_res_size, new_res_size, sizeof(unsigned long long int), cudaMemcpyDeviceToHost));
                        if ((current_group_is_complete && h_new_res_size > 0ull) || h_new_res_size >= h_max_new_res_size)
                        {
                            break;
                        }
                    }
                    cudaErrorCheck(cudaFree(d_logits));
                }
            }
            else
            {
                bool use_neug = false;
                float *d_logits = nullptr;
                const size_t logits_bytes = static_cast<size_t>(res_size) * neug_vocab * sizeof(float);
                cudaError_t logits_alloc_status = cudaMalloc(&d_logits, logits_bytes);
                if (logits_alloc_status == cudaSuccess)
                {
                    try
                    {
                        use_neug = buildNeuGNLogitsForCurrentRows(
                            manager, plan, initial_order,
                            res,
                            res_size,
                            static_cast<uint8_t>(old_num_mapped_vs),
                            neug_model,
                            d_logits,
                            neugn_total_ms,
                            neugn_input_build_ms,
                            neugn_inference_ms,
                            neugn_logits_copy_ms,
                            "group",
                            0ull);
                    }
                    catch (const std::exception& e)
                    {
                        std::cerr << "NeuGN inference skipped for this group after allocation failure/error: " << e.what() << std::endl;
                        cudaFree(d_logits);
                        cudaGetLastError();
                        d_logits = nullptr;
                        use_neug = false;
                    }
                }
                else
                {
                    std::cerr << "NeuGN inference skipped for this group: cannot allocate logits buffer ("
                              << cudaGetErrorString(logits_alloc_status) << ")" << std::endl;
                    cudaGetLastError();
                }

                TIME_START();
                launchJoinDFSGroupKernelNeuGN(
                    res, res_size,
                    new_res, kernel_limit, new_res_size,
                    initial_order, UINT8_MAX, UINT8_MAX,
                    num_mapped_vs, true, pending_count, lb_triggered,
                    current_group_is_complete, find_first, find_first_flag, d_fms_counter,
                    d_logits, neug_vocab, use_neug, false
                );
                cudaErrorCheck(cudaDeviceSynchronize());
                TIME_END();
                if (d_logits != nullptr)
                {
                    cudaErrorCheck(cudaFree(d_logits));
                }

                cudaErrorCheck(cudaMemcpy(&h_new_res_size, new_res_size, sizeof(unsigned long long int), cudaMemcpyDeviceToHost));
            }
        }
        else
        {
            TIME_START();
            launchJoinDFSGroupKernelNeuGN(
                res, res_size,
                new_res, kernel_limit, new_res_size,
                initial_order, UINT8_MAX, UINT8_MAX,
                num_mapped_vs, true, pending_count, lb_triggered,
                current_group_is_complete, find_first, find_first_flag, d_fms_counter,
                nullptr, neug_vocab, false, false
            );
            cudaErrorCheck(cudaDeviceSynchronize());
            TIME_END();

            cudaErrorCheck(cudaMemcpy(&h_new_res_size, new_res_size, sizeof(unsigned long long int), cudaMemcpyDeviceToHost));
        }

        if (current_group_is_complete && h_new_res_size > 0ull)
        {
            res = new_res;
            res_size = 1ull;
            found_first = true;
            goto MATCH_DFS_GROUP_NEUGN_FINISH;
        }

        if (h_new_res_size >= h_max_new_res_size)
        {
            PRINT_LOCAL_TIME("Stop group " + std::to_string(num_finished_groups));
            std::cout << "Combine remaining groups." << std::endl;
            break;
        }

        pool.Push(h_new_res_size * num_mapped_vs);
        pool.Pop(res_size * old_num_mapped_vs);
        res = new_res;
        res_size = h_new_res_size;

        plan.AddGroup(num_finished_groups, initial_order);
        PRINT_LOCAL_TIME("Finish group " + std::to_string(num_finished_groups));
        std::cout << "Group " << num_finished_groups << " # partial results: " << h_new_res_size << std::endl;

        num_finished_groups++;
        old_num_mapped_vs = num_mapped_vs;
    }

    if (!found_first && res_size > 0ull && num_finished_groups < plan.mask_size_)
    {
        cudaErrorCheck(cudaMemset(new_res_size, 0u, sizeof(unsigned long long int)));
        cudaErrorCheck(cudaDeviceSynchronize());

        const unsigned long long int final_kernel_limit = find_first ? 1ull : h_max_new_res_size;

        TIME_START();
        joinDFSGroupKernel<<<DIV_CEIL(res_size, JOIN_WARP_PER_BLOCK), JOIN_BLOCK_DIM>>>(
            res, res_size,
            new_res, final_kernel_limit, new_res_size,
            initial_order, UINT8_MAX, UINT8_MAX,
            NUM_VQ, find_first ? true : false, pending_count, lb_triggered,
            find_first, find_first, find_first_flag, d_fms_counter
        );
        cudaErrorCheck(cudaGetLastError());
        cudaErrorCheck(cudaDeviceSynchronize());
        TIME_END();

        cudaErrorCheck(cudaMemcpy(&h_new_res_size, new_res_size, sizeof(unsigned long long int), cudaMemcpyDeviceToHost));

        PRINT_LOCAL_TIME("Finish last group");

        if (find_first && h_new_res_size > 0ull)
        {
            res = new_res;
            res_size = 1ull;
            found_first = true;
        }
        else
        {
            res_size = h_new_res_size;
        }
    }

MATCH_DFS_GROUP_NEUGN_FINISH:
    cudaErrorCheck(cudaDeviceSynchronize());
    const double matching_total_ms = elapsedMsSince(matching_total_start);

    std::cout << '\n';
    printMatchingTimingSummary(
        matching_total_ms,
        static_cast<double>(total_kernel),
        true,
        neugn_total_ms,
        neugn_input_build_ms,
        neugn_inference_ms,
        neugn_logits_copy_ms,
        no_all);

    uint32_t h_lb_triggered;
    cudaErrorCheck(cudaMemcpy(&h_lb_triggered, lb_triggered, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    std::cout << "Triggered Load Balancing: " << (h_lb_triggered > 0 ? "true" : "false") << '\n';

    if (find_first && fms != nullptr)
    {
        cudaErrorCheck(cudaMemcpy(fms, d_fms_counter, sizeof(unsigned long long int), cudaMemcpyDeviceToHost));
    }

    cudaErrorCheck(cudaFree(lb_triggered));
    cudaErrorCheck(cudaFree(pending_count));
    cudaErrorCheck(cudaFree(new_res_size));
    if (find_first_flag != nullptr) cudaErrorCheck(cudaFree(find_first_flag));
    if (d_fms_counter != nullptr) cudaErrorCheck(cudaFree(d_fms_counter));
}
