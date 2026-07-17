// Standalone EGSM_fusion entry.
// This file owns the N-batch prefix-to-neugn_depth + true post-join chunk queue pipeline.
// It intentionally does not include or call main_multiquery_realctx.cu.
#define EGSM_FUSION_TRUE_POST_JOIN_QUEUE 1

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
#include <atomic>
#include <functional>
#include <limits>

#include <cuda_runtime.h>
#include <cub/cub.cuh>

#ifndef EGSM_ENABLE_NVTX
#define EGSM_ENABLE_NVTX 0
#endif

#if EGSM_ENABLE_NVTX
#include <nvtx3/nvToolsExt.h>
#endif

#include "utils/CLI11.hpp"
#include "utils/config.h"
#include "utils/globals.h"
#include "utils/cuda_helpers.h"
#include "utils/mem_pool.h"
#include "graph/graph.h"
#include "structures/hashed_tries.h"
#include "structures/hashed_trie_manager.h"
#include "processing/plan.h"
#include "processing/mq_query_context.h"
#include "processing/neugn_bfs_dfs_realctx.h"
#include "neugn/neug_model.hpp"
#include "fusion/post_join_chunk.h"
#include "fusion/fusion_linear_lowp.h"
#include "fusion/fused_postjoin_linear_lowp.h"
#include "fusion/fusion_experiment_config.h"
#include "fusion/fusion_experiment_kernels.h"

// Keep the original implementation available to this dedicated executable for
// utilities such as copyConfig/copyGraphMeta, NeuGNCompactCandidateScores,
// releaseNeuGNCompactCandidateScores, and model input builders.  This target is
// linked against link_mq_realctx, which intentionally excludes execution.cu to
// avoid duplicate definitions.
#include "execution/execution.cu"

namespace mq_realctx {
using Clock = std::chrono::high_resolution_clock;

static egsm_fusion::FusionContext g_neugn_fusion_ctx{};
static bool g_enable_warp_level_fusion = false;
static bool g_enable_adaptive_warp_fusion = false;
static std::atomic<unsigned long long> g_fusion_callback_calls{0ull};
static std::atomic<unsigned long long> g_fusion_queue_empty_misses{0ull};
static std::atomic<unsigned long long> g_fusion_invalid_chunk_skips{0ull};
static std::atomic<unsigned long long> g_fusion_adaptive_skip_misses{0ull};
static std::atomic<unsigned long long> g_fusion_warp_launch_fail_to_block{0ull};

// Additive experiment controller.  Legacy behavior is unchanged unless
// --fusion-test-mode is explicitly provided with block, warp, or hybrid.
static egsm_fusion::experiment::Config g_fusion_experiment_config{};
static std::atomic<unsigned long long> g_fusion_experiment_block_selected{0ull};
static std::array<std::atomic<unsigned long long>, 8> g_fusion_experiment_warp_selected{};
static std::atomic<unsigned long long> g_fusion_experiment_block_launched{0ull};
static std::array<std::atomic<unsigned long long>, 9> g_fusion_experiment_block_schedule_selected{};
static std::array<std::atomic<unsigned long long>, 9> g_fusion_experiment_block_schedule_launched{};
static std::array<std::atomic<unsigned long long>, 8> g_fusion_experiment_warp_launched{};
static std::array<std::atomic<unsigned long long>, 9> g_fusion_experiment_reason_counts{};
static std::atomic<unsigned long long> g_fusion_experiment_strict_warp_miss{0ull};

// CUDA-event elapsed time for successfully launched fused kernels only.
// Values are stored as nanoseconds so they can be accumulated atomically
// without requiring floating-point atomics or serializing worker threads.
static std::atomic<unsigned long long> g_fused_kernel_total_ns{0ull};
static std::atomic<unsigned long long> g_fused_kernel_block_ns{0ull};
static std::atomic<unsigned long long> g_fused_kernel_warp_ns{0ull};
static std::atomic<unsigned long long> g_fused_kernel_total_launches{0ull};
static std::atomic<unsigned long long> g_fused_kernel_block_launches{0ull};
static std::atomic<unsigned long long> g_fused_kernel_warp_launches{0ull};
static std::array<std::atomic<unsigned long long>, 9> g_fused_kernel_block_schedule_ns{};
static std::array<std::atomic<unsigned long long>, 8> g_fused_kernel_warp_split_ns{};

static inline unsigned long long fusion_ms_to_ns(float ms) {
    if (!(ms > 0.0f)) return 0ull;
    return static_cast<unsigned long long>(static_cast<double>(ms) * 1000000.0 + 0.5);
}

static inline double fusion_ns_to_ms(unsigned long long ns) {
    return static_cast<double>(ns) / 1000000.0;
}

static inline void record_fused_kernel_time(float elapsed_ms,
                                            bool warp_level,
                                            int block_schedule = -1,
                                            unsigned int linear_warps = 0u) {
    const unsigned long long ns = fusion_ms_to_ns(elapsed_ms);
    g_fused_kernel_total_ns.fetch_add(ns, std::memory_order_relaxed);
    g_fused_kernel_total_launches.fetch_add(1ull, std::memory_order_relaxed);

    if (warp_level) {
        g_fused_kernel_warp_ns.fetch_add(ns, std::memory_order_relaxed);
        g_fused_kernel_warp_launches.fetch_add(1ull, std::memory_order_relaxed);
        if (linear_warps > 0u && linear_warps < g_fused_kernel_warp_split_ns.size()) {
            g_fused_kernel_warp_split_ns[linear_warps].fetch_add(ns, std::memory_order_relaxed);
        }
    } else {
        g_fused_kernel_block_ns.fetch_add(ns, std::memory_order_relaxed);
        g_fused_kernel_block_launches.fetch_add(1ull, std::memory_order_relaxed);
        if (block_schedule >= 0 &&
            block_schedule < static_cast<int>(g_fused_kernel_block_schedule_ns.size())) {
            g_fused_kernel_block_schedule_ns[static_cast<size_t>(block_schedule)]
                .fetch_add(ns, std::memory_order_relaxed);
        }
    }
}

static constexpr int kFusionBlockWave88Schedule = 7;
static constexpr int kFusionQueuePopAttempts = 8;
static constexpr unsigned long long kFusionMaxRowsPerLaunch = 4096ull;

static int getFusionQueuePopAttempts() {
    return kFusionQueuePopAttempts;
}

static unsigned long long getFusionMaxRowsPerLaunch() {
    return kFusionMaxRowsPerLaunch;
}

static bool g_neugn_shape_skip_enabled = true;
static uint32_t g_neugn_shape_skip_max_vertices = 8u;
static uint32_t g_neugn_shape_skip_max_edges = 0u;
static unsigned long long g_mq_neugn_compact_max_rows = 32768ull;
static unsigned long long g_mq_neugn_compact_max_candidates = 1000000ull;
static size_t g_mq_compact_reserve_bytes = 2ull * 1024ull * 1024ull * 1024ull;

static bool has_device_memory_headroom(size_t requested_bytes, size_t reserve_bytes, const char *tag) {
    size_t free_bytes = 0, total_bytes = 0;
    cudaError_t err = cudaMemGetInfo(&free_bytes, &total_bytes);
    if (err != cudaSuccess) {
        cudaClearLastErrorQuietly();
        return false;
    }
    const bool ok = free_bytes > requested_bytes && (free_bytes - requested_bytes) >= reserve_bytes;
    if (!ok && tag != nullptr) {
        std::cerr << "[MQ memory guard] skip " << tag
                  << " requested_mb=" << std::fixed << std::setprecision(1)
                  << (static_cast<double>(requested_bytes) / 1024.0 / 1024.0)
                  << " free_mb=" << (static_cast<double>(free_bytes) / 1024.0 / 1024.0)
                  << " reserve_mb=" << (static_cast<double>(reserve_bytes) / 1024.0 / 1024.0)
                  << std::endl;
    }
    return ok;
}

static bool compact_shape_allowed(unsigned long long rows, unsigned long long candidates, const char *tag) {
    if (g_mq_neugn_compact_max_rows > 0ull && rows > g_mq_neugn_compact_max_rows) {
        if (tag) {
            std::cerr << "[MQ memory guard] skip " << tag
                      << " rows=" << rows
                      << " max_rows=" << g_mq_neugn_compact_max_rows
                      << std::endl;
        }
        return false;
    }
    if (g_mq_neugn_compact_max_candidates > 0ull && candidates > g_mq_neugn_compact_max_candidates) {
        if (tag) {
            std::cerr << "[MQ memory guard] skip " << tag
                      << " candidates=" << candidates
                      << " max_candidates=" << g_mq_neugn_compact_max_candidates
                      << std::endl;
        }
        return false;
    }
    return true;
}


static bool shouldSkipNeuGNForQueryShape(uint32_t vertices, uint32_t edges) {
    if (!g_neugn_shape_skip_enabled) return false;
    const bool vertex_hit = g_neugn_shape_skip_max_vertices > 0u &&
                            vertices <= g_neugn_shape_skip_max_vertices;
    const bool edge_hit = g_neugn_shape_skip_max_edges > 0u &&
                          edges <= g_neugn_shape_skip_max_edges;
    return vertex_hit || edge_hit;
}

// HashedTrieManager::Filter uses process-wide CUDA constant symbols
// (for example `tries`, C_NUM_VQ/C_NUM_VD and related metadata).  In the
// streaming multi-query pipeline, producer and consumer threads can refill
// different slots at the same time.  If two runtime loads enter
// HashedTrieManager::Filter concurrently, one query may overwrite those
// constant symbols while the other query's semiJoin kernel is still reading
// them, which produces invalid BIdx reads.  Keep the runtime GPU filtering
// phase serialized; CPU preload remains asynchronous.
static std::recursive_mutex& runtime_load_filter_mutex() {
    static std::recursive_mutex mu;
    return mu;
}

static void copyGraphMetaNoDeviceSync(
    const Graph& query_graph,
    const Graph& data_graph,
    const GraphUtils& query_utils
) {
    NUM_VQ = query_graph.vcount_;
    NUM_EQ = query_graph.ecount_;
    NUM_LQ = query_graph.lcount_;
    NUM_VD = data_graph.vcount_;
    MAX_L_FREQ = data_graph.lfreq_max_;
    std::memcpy(EIDX, query_utils.eidx_, sizeof(uint8_t) * NUM_VQ * NUM_VQ);
    std::memcpy(NBRBIT, query_utils.nbrbits_, sizeof(query_mask_t) * NUM_VQ);
    cudaErrorCheck(cudaMemcpyToSymbol(C_NUM_VQ, &NUM_VQ, sizeof(uint32_t)));
    cudaErrorCheck(cudaMemcpyToSymbol(C_NUM_EQ, &NUM_EQ, sizeof(uint32_t)));
    cudaErrorCheck(cudaMemcpyToSymbol(C_NUM_LQ, &NUM_LQ, sizeof(uint32_t)));
    cudaErrorCheck(cudaMemcpyToSymbol(C_NUM_VD, &NUM_VD, sizeof(uint32_t)));
    cudaErrorCheck(cudaMemcpyToSymbol(C_MAX_L_FREQ, &MAX_L_FREQ, sizeof(uint32_t)));
    cudaErrorCheck(cudaMemcpyToSymbol(C_ORDER_OFFS, query_graph.offsets_, sizeof(uint32_t) * (NUM_VQ + 1)));
    cudaErrorCheck(cudaMemcpyToSymbol(C_UTILS, &query_utils, sizeof(GraphUtils)));
}

struct NvtxScope {
    explicit NvtxScope(const std::string& name) {
#if EGSM_ENABLE_NVTX
        nvtxRangePushA(name.c_str());
#else
        (void)name;
#endif
    }
    NvtxScope(const NvtxScope&) = delete;
    NvtxScope& operator=(const NvtxScope&) = delete;
    ~NvtxScope() {
#if EGSM_ENABLE_NVTX
        nvtxRangePop();
#endif
    }
};

static std::string nvtx_bool(bool v) {
    return v ? "1" : "0";
}

static std::string nvtx_query_file_basename(const std::string& path) {
    try {
        return std::filesystem::path(path).filename().string();
    } catch (...) {
        return path;
    }
}

static std::string make_nvtx_neugn_name(
    int global_id,
    const std::string& path,
    uint8_t mapped_depth,
    uint8_t next_u,
    unsigned long long rows
) {
    std::ostringstream os;
    os << "neugn_prefix"
       << ":q=" << global_id
       << ":file=" << nvtx_query_file_basename(path)
       << ":old_depth=" << static_cast<uint32_t>(mapped_depth)
       << ":target_depth=" << static_cast<uint32_t>(mapped_depth + 1u)
       << ":next_u=" << static_cast<uint32_t>(next_u)
       << ":rows=" << rows;
    return os.str();
}

static std::string make_nvtx_neugn_chunk_name(
    int global_id,
    uint8_t mapped_depth,
    uint8_t next_u,
    unsigned long long row_offset,
    unsigned long long chunk_size,
    unsigned long long candidate_begin,
    unsigned long long candidate_end
) {
    std::ostringstream os;
    os << "neugn_forward_chunk"
       << ":q=" << global_id
       << ":old_depth=" << static_cast<uint32_t>(mapped_depth)
       << ":target_depth=" << static_cast<uint32_t>(mapped_depth + 1u)
       << ":next_u=" << static_cast<uint32_t>(next_u)
       << ":row_offset=" << row_offset
       << ":rows=" << chunk_size
       << ":candidates=" << (candidate_end >= candidate_begin ? candidate_end - candidate_begin : 0ull);
    return os.str();
}


static unsigned long long getExplicitNeuGNForwardBatchRowsFromEnv() {
    if (const char* env = std::getenv("NEUGN_FORWARD_BATCH_SIZE")) {
        if (env[0] != '\0') {
            char* end = nullptr;
            unsigned long long parsed = std::strtoull(env, &end, 10);
            if (end != env && parsed > 0ull) {
                if (parsed > static_cast<unsigned long long>(std::numeric_limits<int>::max())) {
                    throw std::runtime_error("NEUGN_FORWARD_BATCH_SIZE exceeds int limit");
                }
                return parsed;
            }
            throw std::runtime_error("invalid NEUGN_FORWARD_BATCH_SIZE; use a positive integer");
        }
    }
    return 0ull;
}

static unsigned long long getNeuGNForwardBatchRowsForRows(unsigned long long rows) {
    if (rows == 0ull) return 1ull;
    const unsigned long long explicit_batch_rows = getExplicitNeuGNForwardBatchRowsFromEnv();
    if (explicit_batch_rows > 0ull) return explicit_batch_rows;

    // Default policy: do not split NeuGN inference by a fixed row cap.  One
    // compact-scoring call forwards all currently materialized rows as a single
    // NeuGN batch.  Set NEUGN_FORWARD_BATCH_SIZE explicitly to restore chunking.
    if (rows > static_cast<unsigned long long>(std::numeric_limits<int>::max())) {
        throw std::runtime_error("NeuGN all-row batch exceeds int limit; set NEUGN_FORWARD_BATCH_SIZE to chunk it");
    }
    return rows;
}

static unsigned long long getNeuGNMergedForwardRowLimit(size_t num_tasks) {
    const unsigned long long explicit_batch_rows = getExplicitNeuGNForwardBatchRowsFromEnv();
    if (explicit_batch_rows > 0ull) {
        return explicit_batch_rows * static_cast<unsigned long long>(std::max<size_t>(1u, num_tasks));
    }
    // With the default all-row policy, each task contributes at most one chunk;
    // allow all active task chunks to be merged in a single MQ NeuGN batch.
    return std::numeric_limits<unsigned long long>::max();
}

static std::string make_nvtx_join_name(
    const char* phase,
    int global_id,
    const std::string& path,
    uint8_t old_depth,
    uint8_t target_depth,
    uint8_t next_u,
    unsigned long long old_rows,
    unsigned long long kernel_limit,
    bool has_compact,
    bool allow_fallback
) {
    std::ostringstream os;
    os << "join_layer"
       << ":phase=" << phase
       << ":q=" << global_id
       << ":file=" << nvtx_query_file_basename(path)
       << ":old_depth=" << static_cast<uint32_t>(old_depth)
       << ":target_depth=" << static_cast<uint32_t>(target_depth)
       << ":next_u=" << static_cast<uint32_t>(next_u)
       << ":rows=" << old_rows
       << ":limit=" << kernel_limit
       << ":compact=" << nvtx_bool(has_compact)
       << ":fallback_allowed=" << nvtx_bool(allow_fallback);
    return os.str();
}

static std::string make_nvtx_dfs_name(
    const char* phase,
    int global_id,
    const std::string& path,
    uint8_t old_depth,
    uint8_t target_depth,
    unsigned long long old_rows,
    unsigned long long final_limit
) {
    std::ostringstream os;
    os << "dfs_completion"
       << ":phase=" << phase
       << ":q=" << global_id
       << ":file=" << nvtx_query_file_basename(path)
       << ":from_depth=" << static_cast<uint32_t>(old_depth)
       << ":target_depth=" << static_cast<uint32_t>(target_depth)
       << ":rows=" << old_rows
       << ":limit=" << final_limit;
    return os.str();
}

static double elapsed_ms_since(const Clock::time_point& start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

template <typename T>
class BlockingQueue {
public:
    void push(T v) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            q_.push(std::move(v));
        }
        cv_.notify_one();
    }
    bool wait_pop_for(T& out, int timeout_ms) {
        std::unique_lock<std::mutex> lk(mu_);
        if (!cv_.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&] { return !q_.empty(); })) return false;
        out = std::move(q_.front());
        q_.pop();
        return true;
    }
    bool try_pop(T& out) {
        std::lock_guard<std::mutex> lk(mu_);
        if (q_.empty()) return false;
        out = std::move(q_.front());
        q_.pop();
        return true;
    }
    bool empty() const {
        std::lock_guard<std::mutex> lk(mu_);
        return q_.empty();
    }
private:
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::queue<T> q_;
};

#ifdef EGSM_FUSION_TRUE_POST_JOIN_QUEUE
struct FusionPostJoinQueueItem {
    int slot_id = -1;
    int query_id = -1;
    egsm_fusion::PostJoinChunk chunk{};
};

struct FusedLinearCallbackState {
    std::function<bool(const egsm_fusion::LinearLowpParams&, cudaStream_t)> try_run;
    std::function<bool()> allow_cuda_graph_replay;
};

static bool fused_linear_callback_bridge(
    void* user_data,
    const egsm_fusion::LinearLowpParams& linear,
    cudaStream_t stream) {
    auto* state = reinterpret_cast<FusedLinearCallbackState*>(user_data);
    if (state == nullptr || !state->try_run) return false;
    return state->try_run(linear, stream);
}

static bool fused_linear_graph_replay_bridge(void* user_data) {
    auto* state = reinterpret_cast<FusedLinearCallbackState*>(user_data);
    if (state == nullptr || !state->allow_cuda_graph_replay) return false;
    return state->allow_cuda_graph_replay();
}

static void fused_linear_graph_capture_enter_bridge(void*) {
    runtime_load_filter_mutex().lock();
}

static void fused_linear_graph_capture_leave_bridge(void*) {
    runtime_load_filter_mutex().unlock();
}


#ifdef EGSM_FUSION_TRUE_POST_JOIN_QUEUE
namespace adaptive_fusion {

enum class Kind : int {
    None = 0,
    Block = 1,
    OldWarp = 2,
    PanelWarp = 3,
};

static const char* kind_name(Kind k) {
    switch (k) {
        case Kind::Block: return "block";
        case Kind::OldWarp: return "old-warp";
        case Kind::PanelWarp: return "panel-6to2";
        case Kind::None:
        default: return "none";
    }
}

struct Decision {
    Kind kind = Kind::None;
    unsigned long long fuse_rows = 0ull;
    unsigned long long original_rows = 0ull;
    unsigned int linear_blocks = 0u;
    double pred_linear_ms = 0.0;
    double pred_dfs_ms = 0.0;
    double pred_fused_ms = 0.0;
    double pred_gain_ms = 0.0;
    int remaining_depth = 0;
};

struct RuntimeModel {
    std::mutex mu;
    // Initial values are deliberately conservative and are updated online.
    // They are based on the observed order of magnitude of dblp/test2 profiling.
    double block_ms_per_tile = 0.0028;
    double old_warp_ms_per_tile = 0.0040;
    double panel_ms_per_tile = 0.0065;
    double block_interference = 1.05;
    double old_warp_interference = 1.15;
    double panel_interference = 1.20;
    double dfs_ms_per_row_bucket[4] = {0.00018, 0.00028, 0.00055, 0.00080};
    unsigned long long observed[4] = {0ull, 0ull, 0ull, 0ull};

    static unsigned int div_up_u32(unsigned long long x, unsigned long long y) {
        return static_cast<unsigned int>((x + y - 1ull) / y);
    }

    static int bucket_for_depth(int remaining_depth) {
        if (remaining_depth <= 8) return 0;
        if (remaining_depth <= 16) return 1;
        if (remaining_depth <= 32) return 2;
        return 3;
    }

    double dfs_ms_per_row_nolock(int remaining_depth) const {
        return dfs_ms_per_row_bucket[bucket_for_depth(remaining_depth)];
    }

    static double clamp_double(double v, double lo, double hi) {
        return v < lo ? lo : (v > hi ? hi : v);
    }

    static unsigned long long clamp_ull(unsigned long long v, unsigned long long lo, unsigned long long hi) {
        if (v < lo) return lo;
        if (v > hi) return hi;
        return v;
    }

    Decision choose(const egsm_fusion::LinearLowpParams& linear,
                    const egsm_fusion::PostJoinChunk& chunk,
                    uint8_t max_depth,
                    bool warp_requested) {
        Decision best;
        best.original_rows = chunk.remaining_rows();
        best.remaining_depth = std::max<int>(1, static_cast<int>(max_depth) - static_cast<int>(chunk.depth_begin));
        if (best.original_rows == 0ull || linear.m <= 0 || linear.n <= 0 || linear.k <= 0) {
            return best;
        }

        const unsigned int n_tiles128 = div_up_u32(static_cast<unsigned long long>(linear.n), 128ull);
        const unsigned int blocks64 = div_up_u32(static_cast<unsigned long long>(linear.m), 64ull) * n_tiles128;
        const unsigned int blocks96 = div_up_u32(static_cast<unsigned long long>(linear.m), 96ull) * n_tiles128;
        const bool aggressive = false;
        const double min_gain_ms = aggressive ? -1000000.0 : 0.04;
        if (aggressive) best.pred_gain_ms = -1000000.0;

        double local_block_ms = 0.0;
        double local_old_ms = 0.0;
        double local_panel_ms = 0.0;
        double local_block_if = 1.0;
        double local_old_if = 1.0;
        double local_panel_if = 1.0;
        double local_dfs_per_row = 0.0;
        {
            std::lock_guard<std::mutex> lk(mu);
            local_block_ms = block_ms_per_tile;
            local_old_ms = old_warp_ms_per_tile;
            local_panel_ms = panel_ms_per_tile;
            local_block_if = block_interference;
            local_old_if = old_warp_interference;
            local_panel_if = panel_interference;
            local_dfs_per_row = dfs_ms_per_row_nolock(best.remaining_depth);
        }
        local_dfs_per_row = clamp_double(local_dfs_per_row, 0.00003, 0.00500);

        auto consider = [&](Kind kind, unsigned int linear_blocks, double ms_per_tile, double interference,
                            double target_load_ratio, bool supported) {
            if (!supported || linear_blocks == 0u) return;
            const double pred_linear = std::max(0.01, ms_per_tile * static_cast<double>(linear_blocks));
            unsigned long long fuse_rows = static_cast<unsigned long long>(pred_linear * target_load_ratio / local_dfs_per_row + 0.5);
            if (fuse_rows == 0ull) fuse_rows = 1ull;
            // Keep the fused part short.  The suffix is requeued, following the
            // opportune split idea: fused work should co-run, not tail-run.
            const unsigned long long max_rows_for_one_fusion = getFusionMaxRowsPerLaunch();
            fuse_rows = clamp_ull(fuse_rows, 1ull, std::min(best.original_rows, max_rows_for_one_fusion));
            const double pred_dfs = static_cast<double>(fuse_rows) * local_dfs_per_row;
            const double pred_fused = std::max(pred_linear, pred_dfs) * interference;
            const double gain = pred_dfs - std::max(0.0, pred_fused - pred_linear);
            if (gain > best.pred_gain_ms && gain >= min_gain_ms) {
                best.kind = kind;
                best.fuse_rows = fuse_rows;
                best.linear_blocks = linear_blocks;
                best.pred_linear_ms = pred_linear;
                best.pred_dfs_ms = pred_dfs;
                best.pred_fused_ms = pred_fused;
                best.pred_gain_ms = gain;
            }
        };

        // Block-level fused path remains the safety net for large or awkward shapes.
        const bool block_supported = aggressive ? (best.original_rows >= 1ull) :
            (linear.m >= 1024 && best.original_rows >= 64ull);
        consider(Kind::Block, blocks64, local_block_ms, local_block_if,
                 aggressive ? 1.25 : 0.95, block_supported);

        if (warp_requested) {
            // Old warp 64x128 usually keeps better TC ILP than the panel path.
            const bool old_supported = aggressive ?
                (linear.m <= 16384 && blocks64 <= 4096u && best.original_rows >= 1ull) :
                (linear.m >= 2048 && linear.m <= 16384 && blocks64 <= 4096u && best.original_rows >= 64ull);
            consider(Kind::OldWarp, blocks64, local_old_ms, local_old_if,
                     aggressive ? 1.05 : 0.85, old_supported);

            const bool panel_supported = aggressive ?
                (linear.m <= 24576 && blocks96 <= 4096u && best.original_rows >= 1ull) :
                (linear.m >= 2048 && linear.m <= 24576 && blocks96 <= 4096u && best.original_rows >= 64ull);
            consider(Kind::PanelWarp, blocks96, local_panel_ms, local_panel_if,
                     aggressive ? 0.95 : 0.70, panel_supported);
        }

        // Avoid using warp fusion for very large Linear shapes unless the model says it is very profitable.
        if (!aggressive && (best.kind == Kind::OldWarp || best.kind == Kind::PanelWarp) && linear.m > 12288 && best.pred_gain_ms < 0.25) {
            best.kind = Kind::Block;
            best.linear_blocks = blocks64;
            best.pred_linear_ms = std::max(0.01, local_block_ms * static_cast<double>(blocks64));
            best.fuse_rows = clamp_ull(static_cast<unsigned long long>(best.pred_linear_ms / local_dfs_per_row + 0.5), 1ull, best.original_rows);
            best.pred_dfs_ms = static_cast<double>(best.fuse_rows) * local_dfs_per_row;
            best.pred_fused_ms = std::max(best.pred_linear_ms, best.pred_dfs_ms) * local_block_if;
            best.pred_gain_ms = best.pred_dfs_ms - std::max(0.0, best.pred_fused_ms - best.pred_linear_ms);
        }

        return best;
    }

    void update_true_post(uint8_t depth_begin, uint8_t target_depth,
                          unsigned long long rows, double observed_ms) {
        if (rows == 0ull || observed_ms <= 0.0) return;
        const int remaining_depth = std::max<int>(1, static_cast<int>(target_depth) - static_cast<int>(depth_begin));
        const int b = bucket_for_depth(remaining_depth);
        const double sample = clamp_double(observed_ms / static_cast<double>(rows), 0.00001, 0.01000);
        std::lock_guard<std::mutex> lk(mu);
        dfs_ms_per_row_bucket[b] = 0.90 * dfs_ms_per_row_bucket[b] + 0.10 * sample;
    }

    void update_fused(Kind kind,
                      unsigned int linear_blocks,
                      uint8_t depth_begin,
                      uint8_t target_depth,
                      unsigned long long fused_rows,
                      double predicted_linear_ms,
                      double predicted_dfs_ms,
                      double observed_ms) {
        if (kind == Kind::None || linear_blocks == 0u || observed_ms <= 0.0) return;
        const int idx = static_cast<int>(kind);
        const double tile_sample = clamp_double(observed_ms / static_cast<double>(linear_blocks), 0.0002, 0.0500);
        const double denom = std::max(0.01, std::max(predicted_linear_ms, predicted_dfs_ms));
        const double interference_sample = clamp_double(observed_ms / denom, 0.80, 3.50);
        std::lock_guard<std::mutex> lk(mu);
        if (kind == Kind::Block) {
            block_ms_per_tile = 0.92 * block_ms_per_tile + 0.08 * tile_sample;
            block_interference = 0.92 * block_interference + 0.08 * interference_sample;
        } else if (kind == Kind::OldWarp) {
            old_warp_ms_per_tile = 0.92 * old_warp_ms_per_tile + 0.08 * tile_sample;
            old_warp_interference = 0.92 * old_warp_interference + 0.08 * interference_sample;
        } else if (kind == Kind::PanelWarp) {
            panel_ms_per_tile = 0.92 * panel_ms_per_tile + 0.08 * tile_sample;
            panel_interference = 0.92 * panel_interference + 0.08 * interference_sample;
        }
        if (fused_rows > 0ull) {
            const double dfs_residual = std::max(0.0, observed_ms - predicted_linear_ms);
            if (dfs_residual > 0.0) {
                const int remaining_depth = std::max<int>(1, static_cast<int>(target_depth) - static_cast<int>(depth_begin));
                const int b = bucket_for_depth(remaining_depth);
                const double dfs_sample = clamp_double(dfs_residual / static_cast<double>(fused_rows), 0.00001, 0.01000);
                dfs_ms_per_row_bucket[b] = 0.96 * dfs_ms_per_row_bucket[b] + 0.04 * dfs_sample;
            }
        }
        ++observed[idx];
    }
};

} // namespace adaptive_fusion
#endif

#endif

struct QueryFixedPool {
    size_t base = 0;
    size_t cap = 0;
    size_t half = 0;
    int current_buf = 0;
    QueryFixedPool() = default;
    QueryFixedPool(size_t b, size_t c) : base(b), cap(c), half(c / 2), current_buf(0) {}
    PoolElem current() const { return static_cast<PoolElem>(base + static_cast<size_t>(current_buf) * half); }
    PoolElem next() const { return static_cast<PoolElem>(base + static_cast<size_t>(1 - current_buf) * half); }
    void flip() { current_buf = 1 - current_buf; }
    unsigned long long limit_for_depth(uint8_t depth) const {
        if (depth == 0u || half == 0) return 0ull;
        return static_cast<unsigned long long>(half / static_cast<size_t>(depth));
    }
};


struct PipelineStats {
    double wall_ms = 0.0;
    double join_kernel_ms = 0.0;
    double dfs_ms = 0.0;
    double neugn_total_ms = 0.0;
    double neugn_build_ms = 0.0;
    double neugn_infer_ms = 0.0;
    double neugn_gather_ms = 0.0;
    double runtime_load_ms = 0.0;
    double prepared_wait_ms = 0.0;
    double slot_refill_wall_ms = 0.0;
    double seed_wall_ms = 0.0;
    double join_host_ms = 0.0;
    double post_host_ms = 0.0;
    double producer_wall_ms = 0.0;
    double consumer_wall_ms = 0.0;
    double producer_wait_ms = 0.0;
    double consumer_wait_ms = 0.0;
    double deferred_free_ms = 0.0;
    unsigned long long fallback_count = 0ull;
    unsigned long long priority_completion_count = 0ull;
    unsigned long long matches_total = 0ull;
    unsigned long long fms_total = 0ull;
    unsigned long long query_instances = 0ull;
};

struct QueryState {
    int id = 0;
    bool active = true;
    bool found_first = false;
    bool pending_neugn = false;      // NeuGN prefix task is currently running.
    bool neugn_ready = false;        // NeuGN prefix finished; compact scores may or may not exist.
    bool pending_join = false;
    bool pending_has_compact = false;
    bool dfs_fallback = false;
    uint8_t fallback_depth = 0u;
    InitialOrder order{};
    PoolElem res = 0ull;
    unsigned long long res_size = 0ull;
    uint8_t mapped_depth = 0u;
    NeuGNCompactCandidateScores pending_compact{};

    unsigned long long *d_new_res_size = nullptr;
    uint32_t *d_pending_count = nullptr;
    uint32_t *d_lb_triggered = nullptr;
    uint32_t *d_find_first_flag = nullptr;
    unsigned long long *d_fms_counter = nullptr;
    unsigned long long fms = 0ull;
    bool owns_device_state = true;

    void bind_device_state(unsigned long long *new_res_size,
                           uint32_t *pending_count,
                           uint32_t *lb_triggered,
                           uint32_t *find_first_flag,
                           unsigned long long *fms_counter,
                           bool find_first) {
        std::memset(&order, UINT8_MAX, sizeof(uint8_t) * MAX_VCOUNT);
        d_new_res_size = new_res_size;
        d_pending_count = pending_count;
        d_lb_triggered = lb_triggered;
        d_find_first_flag = find_first ? find_first_flag : nullptr;
        d_fms_counter = find_first ? fms_counter : nullptr;
        owns_device_state = false;
        cudaErrorCheck(cudaMemset(d_new_res_size, 0u, sizeof(unsigned long long)));
        cudaErrorCheck(cudaMemset(d_pending_count, 0u, sizeof(uint32_t)));
        cudaErrorCheck(cudaMemset(d_lb_triggered, 0u, sizeof(uint32_t)));
        if (find_first) {
            cudaErrorCheck(cudaMemset(d_find_first_flag, 0u, sizeof(uint32_t)));
            cudaErrorCheck(cudaMemset(d_fms_counter, 0u, sizeof(unsigned long long)));
        }
    }

    void init_device_state(bool find_first) {
        std::memset(&order, UINT8_MAX, sizeof(uint8_t) * MAX_VCOUNT);
        cudaErrorCheck(cudaMalloc(&d_new_res_size, sizeof(unsigned long long)));
        cudaErrorCheck(cudaMemset(d_new_res_size, 0u, sizeof(unsigned long long)));
        cudaErrorCheck(cudaMalloc(&d_pending_count, sizeof(uint32_t)));
        cudaErrorCheck(cudaMemset(d_pending_count, 0u, sizeof(uint32_t)));
        cudaErrorCheck(cudaMalloc(&d_lb_triggered, sizeof(uint32_t)));
        cudaErrorCheck(cudaMemset(d_lb_triggered, 0u, sizeof(uint32_t)));
        if (find_first) {
            cudaErrorCheck(cudaMalloc(&d_find_first_flag, sizeof(uint32_t)));
            cudaErrorCheck(cudaMemset(d_find_first_flag, 0u, sizeof(uint32_t)));
            cudaErrorCheck(cudaMalloc(&d_fms_counter, sizeof(unsigned long long)));
            cudaErrorCheck(cudaMemset(d_fms_counter, 0u, sizeof(unsigned long long)));
        }
    }
    void release() {
        if (pending_has_compact) {
            releaseNeuGNCompactCandidateScores(pending_compact);
            pending_has_compact = false;
        }
        if (owns_device_state) {
            cudaFreeQuietlyTyped(d_new_res_size);
            cudaFreeQuietlyTyped(d_pending_count);
            cudaFreeQuietlyTyped(d_lb_triggered);
            cudaFreeQuietlyTyped(d_find_first_flag);
            cudaFreeQuietlyTyped(d_fms_counter);
        }
        d_new_res_size = nullptr;
        d_pending_count = nullptr;
        d_lb_triggered = nullptr;
        d_find_first_flag = nullptr;
        d_fms_counter = nullptr;
        owns_device_state = true;
    }
};

struct QueryRuntime {
    int global_id = 0;
    std::string path;
    std::unique_ptr<Graph> query_graph;
    std::unique_ptr<Graph> data_graph;
    std::unique_ptr<HashedTrieManager> manager;
    std::unique_ptr<Plan> plan;
    HashedTries tries{};
    GraphUtils utils{};
    InitialOrder plan_order{};
    MQDeviceQueryContext h_ctx{};
    MQDeviceQueryContext *d_ctx = nullptr;
    bool owns_d_ctx = true;
    uint32_t num_vq = 0;
    uint32_t num_vd = 0;
    bool skip_neugn_by_shape = false;

    void release() {
        if (owns_d_ctx) cudaFreeQuietlyTyped(d_ctx);
        d_ctx = nullptr;
        owns_d_ctx = true;
        if (manager) {
            manager->Deallocate();
            manager->DeallocateTries(tries);
        }
        manager.reset();
        plan.reset();
        data_graph.reset();
        query_graph.reset();
    }
};


struct PreparedHostQuery {
    int global_id = -1;
    std::string path;
    std::unique_ptr<Graph> query_graph;
    std::unique_ptr<Graph> data_graph;
    double cpu_preload_ms = 0.0;
};

class PreparedQueryQueue {
public:
    explicit PreparedQueryQueue(size_t capacity) : capacity_(std::max<size_t>(1u, capacity)) {}

    void push(std::unique_ptr<PreparedHostQuery> item) {
        std::unique_lock<std::mutex> lk(mu_);
        cv_not_full_.wait(lk, [&] { return closed_ || q_.size() < capacity_; });
        if (closed_) return;
        q_.push(std::move(item));
        cv_not_empty_.notify_one();
    }

    bool wait_pop(std::unique_ptr<PreparedHostQuery>& out) {
        std::unique_lock<std::mutex> lk(mu_);
        cv_not_empty_.wait(lk, [&] { return closed_ || !q_.empty(); });
        if (q_.empty()) return false;
        out = std::move(q_.front());
        q_.pop();
        cv_not_full_.notify_one();
        return true;
    }

    void close() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            closed_ = true;
        }
        cv_not_empty_.notify_all();
        cv_not_full_.notify_all();
    }

private:
    size_t capacity_ = 1;
    bool closed_ = false;
    std::mutex mu_;
    std::condition_variable cv_not_empty_;
    std::condition_variable cv_not_full_;
    std::queue<std::unique_ptr<PreparedHostQuery>> q_;
};

struct SlotDeviceWorkspace {
    MQDeviceQueryContext *d_ctx = nullptr;
    unsigned long long *d_new_res_size = nullptr;
    uint32_t *d_pending_count = nullptr;
    uint32_t *d_lb_triggered = nullptr;
    uint32_t *d_find_first_flag = nullptr;
    unsigned long long *d_fms_counter = nullptr;
    bool find_first_enabled = false;

    void allocate(bool find_first) {
        find_first_enabled = find_first;
        cudaErrorCheck(cudaMalloc(&d_ctx, sizeof(MQDeviceQueryContext)));
        cudaErrorCheck(cudaMalloc(&d_new_res_size, sizeof(unsigned long long)));
        cudaErrorCheck(cudaMalloc(&d_pending_count, sizeof(uint32_t)));
        cudaErrorCheck(cudaMalloc(&d_lb_triggered, sizeof(uint32_t)));
        if (find_first) {
            cudaErrorCheck(cudaMalloc(&d_find_first_flag, sizeof(uint32_t)));
            cudaErrorCheck(cudaMalloc(&d_fms_counter, sizeof(unsigned long long)));
        }
        reset(find_first);
    }

    void reset(bool find_first) {
        cudaErrorCheck(cudaMemset(d_new_res_size, 0u, sizeof(unsigned long long)));
        cudaErrorCheck(cudaMemset(d_pending_count, 0u, sizeof(uint32_t)));
        cudaErrorCheck(cudaMemset(d_lb_triggered, 0u, sizeof(uint32_t)));
        if (find_first && d_find_first_flag) cudaErrorCheck(cudaMemset(d_find_first_flag, 0u, sizeof(uint32_t)));
        if (find_first && d_fms_counter) cudaErrorCheck(cudaMemset(d_fms_counter, 0u, sizeof(unsigned long long)));
    }

    void release() {
        cudaFreeQuietlyTyped(d_ctx);
        cudaFreeQuietlyTyped(d_new_res_size);
        cudaFreeQuietlyTyped(d_pending_count);
        cudaFreeQuietlyTyped(d_lb_triggered);
        cudaFreeQuietlyTyped(d_find_first_flag);
        cudaFreeQuietlyTyped(d_fms_counter);
        d_ctx = nullptr;
        d_new_res_size = nullptr;
        d_pending_count = nullptr;
        d_lb_triggered = nullptr;
        d_find_first_flag = nullptr;
        d_fms_counter = nullptr;
    }
};

struct DeferredCudaFreeList {
    mutable std::mutex mu;
    std::vector<void*> ptrs;

    void add(void* p) {
        if (!p) return;
        std::lock_guard<std::mutex> lk(mu);
        ptrs.push_back(p);
    }

    void add_compact(NeuGNCompactCandidateScores& compact) {
        add(compact.d_offsets);
        add(compact.d_counts);
        add(compact.d_write_counts);
        add(compact.d_candidates);
        add(compact.d_scores);
        add(compact.d_query_u);
        add(compact.d_min_off);
        compact = NeuGNCompactCandidateScores{};
    }

    void add_inputs(NeuGNBatchInputs& inputs) {
        if (!inputs.graph_inputs_are_query_static) {
            add(inputs.d_edge_src);
            add(inputs.d_edge_dst);
            add(inputs.d_feat_id);
        }
        add(inputs.d_tokens);
        add(inputs.d_subnode);
        inputs.d_edge_src = nullptr;
        inputs.d_edge_dst = nullptr;
        inputs.d_feat_id = nullptr;
        inputs.d_tokens = nullptr;
        inputs.d_subnode = nullptr;
        inputs.token_capacity = 0;
        inputs.subnode_capacity = 0;
        inputs.graph_inputs_are_query_static = false;
        inputs.edge_counts.clear();
        inputs.token_mask_len.clear();
    }

    size_t size() const {
        std::lock_guard<std::mutex> lk(mu);
        return ptrs.size();
    }

    std::vector<void*> take_all() {
        std::vector<void*> local;
        {
            std::lock_guard<std::mutex> lk(mu);
            local.swap(ptrs);
        }
        return local;
    }

    size_t release_taken(std::vector<void*>& local) {
        size_t released = 0u;
        for (void* p : local) {
            if (p) {
                void *raw = p;
                cudaFreeQuietly(raw);
                ++released;
            }
        }
        local.clear();
        return released;
    }

    size_t release_all() {
        auto local = take_all();
        return release_taken(local);
    }

    // Safe mid-pipeline release for long multi-query runs.  The pointers in
    // this list may have been produced by different streams.  Synchronizing the
    // device before cudaFree avoids freeing memory that is still referenced by
    // an in-flight compact/input/fallback kernel, while take_all() lets newly
    // deferred pointers remain in the list for a later batch.
    size_t release_all_synchronized() {
        auto local = take_all();
        if (local.empty()) return 0u;
        cudaError_t sync_err = cudaDeviceSynchronize();
        if (sync_err != cudaSuccess) {
            std::cerr << "[MQ deferred free batch] device sync before free reported: "
                      << cudaGetErrorString(sync_err) << std::endl;
            cudaClearLastErrorQuietly();
        }
        return release_taken(local);
    }
};

struct DeferredFreeBatchOptions {
    bool enabled = true;
    size_t alloc_threshold = 4096u;
    unsigned long long query_interval = 32ull;
};

struct PostOverlapJoinOptions {
    bool enabled = true;
    unsigned long long min_rows = 1000000ull;
    // Prefer NeuGN Linear-triggered fusion over standalone true-post DFS.
    // The standalone consumer is allowed to drain post chunks only when no
    // prefix NeuGN batch is queued or running.
    bool yield_to_neugn = true;
    unsigned int yield_sleep_us = 200u;
    // Bound a pure post-join launch. Fused callbacks may still consume a
    // larger logical chunk, but the fallback consumer runs short quanta so it
    // reaches yield points frequently and does not monopolize the GPU.
    unsigned long long plain_max_rows_per_launch = 2048ull;
    // Cooperative watchdog for standalone true-post chunks. 0 disables it.
    // When enabled, the host requests a device-side abort after this wall-time
    // budget and drops the unfinished logical chunk instead of requeueing it.
    double plain_timeout_ms = 0.0;
    unsigned int timeout_poll_us = 200u;
};

struct PriorityCompletionOptions {
    bool enabled = false;
    unsigned long long batch_rows = 4096ull;
};

static uint32_t select_first_min_off_ctx(const QueryRuntime& rt, uint8_t u) {
    // Do not call HashedTrieManager::GetFirstMinOff() here.
    // That helper depends on the process-wide EIDX/NUM_VQ globals.
    // In realctx multi-query mode those globals contain the metadata of the
    // last preloaded query, so using them for q0/q1 after preload can select
    // a wrong local edge offset or UINT8_MAX.  Compute the first min-off from
    // this query's own GraphUtils instead.
    uint32_t best_off = UINT32_MAX;
    uint32_t best_size = UINT32_MAX;
    if (u >= rt.num_vq || rt.query_graph == nullptr || rt.manager == nullptr) return UINT32_MAX;
    const uint32_t begin = rt.query_graph->offsets_[u];
    const uint32_t end = rt.query_graph->offsets_[u + 1u];
    for (uint32_t ei = begin; ei < end; ++ei) {
        const uint32_t v = rt.query_graph->neighbors_[ei];
        if (v >= rt.num_vq) continue;
        const uint8_t off8 = rt.utils.eidx_[static_cast<size_t>(u) * rt.num_vq + v];
        if (off8 == UINT8_MAX) continue;
        const uint32_t off = static_cast<uint32_t>(off8);
        const uint32_t size = rt.manager->h_compacted_vs_sizes_[off];
        if (size < best_size) {
            best_size = size;
            best_off = off;
        }
    }
    return best_off;
}

static uint8_t select_min_off_ctx(const QueryRuntime& rt, uint8_t next_u, const InitialOrder& initial_order, uint8_t mapped_depth) {
    uint8_t best_off = UINT8_MAX;
    uint32_t best_size = UINT32_MAX;
    for (uint8_t i = 0; i < mapped_depth; ++i) {
        const uint8_t mapped_u = initial_order.u[i];
        if (mapped_u == UINT8_MAX) continue;
        const uint8_t off = rt.utils.eidx_[static_cast<size_t>(next_u) * rt.num_vq + mapped_u];
        if (off == UINT8_MAX) continue;
        const uint32_t size = rt.manager->h_compacted_vs_sizes_[off];
        if (size < best_size) {
            best_size = size;
            best_off = off;
        }
    }
    return best_off == UINT8_MAX ? static_cast<uint8_t>(select_first_min_off_ctx(rt, next_u)) : best_off;
}

static bool has_edge_to_mapped_prefix_ctx(const QueryRuntime& rt, uint8_t next_u, const InitialOrder& order, uint8_t mapped_depth) {
    if (next_u == UINT8_MAX || mapped_depth == 0u) return false;
    for (uint8_t i = 0; i < mapped_depth; ++i) {
        const uint8_t mapped_u = order.u[i];
        if (mapped_u == UINT8_MAX) continue;
        if (rt.utils.eidx_[static_cast<size_t>(next_u) * rt.num_vq + mapped_u] != UINT8_MAX) {
            return true;
        }
    }
    return false;
}

static uint8_t choose_layer_next_u_ctx(const QueryRuntime& rt, const InitialOrder& order, uint8_t mapped_depth) {
    // For layer materialization, output rows are laid out by Plan::res_pos.
    // Therefore the next query vertex must be the vertex whose res_pos equals
    // mapped_depth.  This is valid for BFS plans, where each prefix layer is a
    // single connected vertex.  Large-group plans such as "nd" require in-kernel
    // dynamic ordering and cannot be safely materialized one layer at a time with
    // a single host-side InitialOrder for all rows.
    if (mapped_depth >= MAX_VCOUNT) return UINT8_MAX;
    return rt.plan_order.u[mapped_depth];
}

static void warn_if_weak_layer_choice_ctx(const QueryRuntime& rt, int qi, const char *phase, uint8_t next_u, const InitialOrder& order, uint8_t mapped_depth) {
    if (mapped_depth == 0u || next_u == UINT8_MAX) return;
    if (!has_edge_to_mapped_prefix_ctx(rt, next_u, order, mapped_depth)) {
        std::cerr << "[MQ plan warning] q=" << qi
                  << " phase=" << phase
                  << " depth=" << static_cast<uint32_t>(mapped_depth)
                  << " next_u=" << static_cast<uint32_t>(next_u)
                  << " has no edge to mapped prefix. Use -m BFS for layer-by-layer realctx prefix."
                  << std::endl;
    }
}


static const char* mq_bool_str(bool v) {
    return v ? "true" : "false";
}

static void print_mq_single_style_layer_log(
    int qi,
    const std::string& query_path,
    uint32_t layer_id,
    uint32_t query_vertex,
    uint32_t old_mapped,
    uint32_t target_depth,
    int neug_depth,
    bool use_neug_requested,
    bool use_neug_actual,
    const char *reason,
    unsigned long long partial_results,
    double host_ms,
    double kernel_ms,
    bool stopped
) {
    std::cout << "[MQ q=" << qi << " file=" << query_path << "] "
              << (stopped ? "Stop" : "Finish")
              << " layer expansion " << layer_id
              << ", time (ms): " << std::fixed << std::setprecision(3) << host_ms
              << "(host), " << std::fixed << std::setprecision(3) << kernel_ms
              << "(kernel)" << std::endl;
    std::cout << "[MQ q=" << qi << "][Layer " << layer_id << "] "
              << "query_vertex=" << query_vertex
              << " | old_mapped=" << old_mapped
              << " | target_depth=" << target_depth
              << " | neug_depth=" << neug_depth
              << " | use_neug_requested=" << mq_bool_str(use_neug_requested)
              << " | use_neug_actual=" << mq_bool_str(use_neug_actual)
              << " | reason=" << reason
              << " | partial_results=" << partial_results
              << std::endl;
}


__global__ void gather_compact_chunk_offsets_kernel(
    const unsigned long long int *row_offsets,
    unsigned long long int res_size,
    unsigned long long int forward_batch_size,
    unsigned long long int num_chunks,
    unsigned long long int *chunk_offsets
) {
    const unsigned long long int idx = static_cast<unsigned long long int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx > num_chunks) return;
    unsigned long long int row = idx * forward_batch_size;
    if (row > res_size) row = res_size;
    chunk_offsets[idx] = row_offsets[row];
}

static bool build_compact_scores_ctx(
    const QueryRuntime& rt,
    const InitialOrder& initial_order,
    PoolElem res,
    unsigned long long res_size,
    uint8_t mapped_depth,
    uint8_t next_u,
    uint8_t next_u_min_off,
    NeuGNCudaModel& neug_model,
    NeuGNCompactCandidateScores& compact,
    double& neugn_total_ms,
    double& neugn_input_build_ms,
    double& neugn_inference_ms,
    double& neugn_gather_ms,
    DeferredCudaFreeList& deferred_free,
    cudaStream_t stream
) {
    compact = NeuGNCompactCandidateScores{};
    if (res_size == 0ull) return false;

    NvtxScope nvtx_neugn_scope(make_nvtx_neugn_name(rt.global_id, rt.path, mapped_depth, next_u, res_size));
    const auto total_start = Clock::now();
    cudaEvent_t inference_evt_start = nullptr, inference_evt_stop = nullptr;
    cudaEvent_t gather_evt_start = nullptr, gather_evt_stop = nullptr;
    void *d_scan_temp_storage = nullptr;
    unsigned long long int *d_chunk_offsets = nullptr;
    try {
        if (res_size > static_cast<unsigned long long>(std::numeric_limits<int>::max())) {
            throw std::runtime_error("compact row count exceeds CUB DeviceScan int limit");
        }

        if (!compact_shape_allowed(res_size, 0ull, "single compact row cap")) {
            neugn_total_ms += elapsed_ms_since(total_start);
            return false;
        }
        const size_t row_meta_bytes =
            static_cast<size_t>(res_size) * (sizeof(uint32_t) + sizeof(unsigned long long) + sizeof(uint8_t) + sizeof(uint8_t)) +
            sizeof(unsigned long long);
        if (!has_device_memory_headroom(row_meta_bytes, g_mq_compact_reserve_bytes, "single compact row metadata")) {
            neugn_total_ms += elapsed_ms_since(total_start);
            return false;
        }

        compact.rows = res_size;
        cudaErrorThrow(cudaMalloc(&compact.d_counts, static_cast<size_t>(res_size) * sizeof(uint32_t)));
        cudaErrorThrow(cudaMalloc(&compact.d_offsets, static_cast<size_t>(res_size + 1ull) * sizeof(unsigned long long)));
        cudaErrorThrow(cudaMalloc(&compact.d_query_u, static_cast<size_t>(res_size) * sizeof(uint8_t)));
        cudaErrorThrow(cudaMalloc(&compact.d_min_off, static_cast<size_t>(res_size) * sizeof(uint8_t)));

        {
            NvtxScope nvtx_compact_count("neugn_compact_count_gpu_scan:q=" + std::to_string(rt.global_id) +
                                         ":old_depth=" + std::to_string(static_cast<uint32_t>(mapped_depth)) +
                                         ":next_u=" + std::to_string(static_cast<uint32_t>(next_u)) +
                                         ":rows=" + std::to_string(res_size));
            launchCollectNeuGNCompactCandidateCountsCtx(
                rt.d_ctx, res, res_size, initial_order, next_u, next_u_min_off, false,
                compact.d_counts, compact.d_query_u, compact.d_min_off, stream);

            // d_offsets[0] = 0; d_offsets[i + 1] = inclusive_sum(d_counts[0..i]).
            // This replaces the previous D2H counts copy + CPU prefix-sum + H2D offsets copy.
            cudaErrorThrow(cudaMemsetAsync(compact.d_offsets, 0u, sizeof(unsigned long long), stream));
            size_t scan_temp_storage_bytes = 0;
            cudaErrorThrow(cub::DeviceScan::InclusiveSum(
                nullptr,
                scan_temp_storage_bytes,
                compact.d_counts,
                compact.d_offsets + 1,
                static_cast<int>(res_size),
                stream));
            cudaErrorThrow(cudaMalloc(&d_scan_temp_storage, scan_temp_storage_bytes));
            cudaErrorThrow(cub::DeviceScan::InclusiveSum(
                d_scan_temp_storage,
                scan_temp_storage_bytes,
                compact.d_counts,
                compact.d_offsets + 1,
                static_cast<int>(res_size),
                stream));
        }

        const unsigned long long int forward_batch_size_ull = getNeuGNForwardBatchRowsForRows(res_size);
        const unsigned long long int num_forward_chunks = (res_size + forward_batch_size_ull - 1ull) / forward_batch_size_ull;
        std::vector<unsigned long long int> h_chunk_offsets(static_cast<size_t>(num_forward_chunks + 1ull), 0ull);
        cudaErrorThrow(cudaMalloc(&d_chunk_offsets, static_cast<size_t>(num_forward_chunks + 1ull) * sizeof(unsigned long long int)));
        {
            NvtxScope nvtx_chunk_offsets("neugn_compact_chunk_offsets:q=" + std::to_string(rt.global_id) +
                                         ":rows=" + std::to_string(res_size) +
                                         ":chunks=" + std::to_string(num_forward_chunks));
            const int threads = 256;
            const int blocks = static_cast<int>((num_forward_chunks + 1ull + threads - 1ull) / threads);
            gather_compact_chunk_offsets_kernel<<<blocks, threads, 0, stream>>>(
                compact.d_offsets,
                res_size,
                forward_batch_size_ull,
                num_forward_chunks,
                d_chunk_offsets);
            cudaErrorThrow(cudaGetLastError());
            cudaErrorThrow(cudaMemcpyAsync(
                h_chunk_offsets.data(),
                d_chunk_offsets,
                h_chunk_offsets.size() * sizeof(unsigned long long int),
                cudaMemcpyDeviceToHost,
                stream));
            cudaErrorThrow(cudaStreamSynchronize(stream));
        }
        compact.total_candidates = h_chunk_offsets.back();
        deferred_free.add(d_scan_temp_storage);
        d_scan_temp_storage = nullptr;
        deferred_free.add(d_chunk_offsets);
        d_chunk_offsets = nullptr;

        std::cout << "[NeuGN compact debug] file=" << rt.path
                  << " mapped_depth=" << static_cast<uint32_t>(mapped_depth)
                  << " next_u=" << static_cast<uint32_t>(next_u)
                  << " rows=" << res_size
                  << " total_candidates=" << compact.total_candidates
                  << " forward_batch_rows=" << forward_batch_size_ull
                  << " prefix_sum=gpu_cub"
                  << std::endl;
        if (compact.total_candidates == 0ull) {
            deferred_free.add_compact(compact);
            neugn_total_ms += elapsed_ms_since(total_start);
            return false;
        }
        if (!compact_shape_allowed(res_size, compact.total_candidates, "single compact candidate cap")) {
            deferred_free.add_compact(compact);
            neugn_total_ms += elapsed_ms_since(total_start);
            return false;
        }
        const size_t candidate_bytes =
            static_cast<size_t>(compact.total_candidates) * (sizeof(uint32_t) + sizeof(float)) +
            static_cast<size_t>(res_size) * sizeof(uint32_t);
        if (!has_device_memory_headroom(candidate_bytes, g_mq_compact_reserve_bytes, "single compact candidates/scores")) {
            deferred_free.add_compact(compact);
            neugn_total_ms += elapsed_ms_since(total_start);
            return false;
        }

        cudaErrorThrow(cudaMalloc(&compact.d_candidates, static_cast<size_t>(compact.total_candidates) * sizeof(uint32_t)));
        cudaErrorThrow(cudaMalloc(&compact.d_scores, static_cast<size_t>(compact.total_candidates) * sizeof(float)));
        cudaErrorThrow(cudaMalloc(&compact.d_write_counts, static_cast<size_t>(res_size) * sizeof(uint32_t)));
        cudaErrorThrow(cudaMemsetAsync(compact.d_write_counts, 0u, static_cast<size_t>(res_size) * sizeof(uint32_t), stream));
        {
            NvtxScope nvtx_compact_fill("neugn_compact_fill:q=" + std::to_string(rt.global_id) +
                                        ":old_depth=" + std::to_string(static_cast<uint32_t>(mapped_depth)) +
                                        ":next_u=" + std::to_string(static_cast<uint32_t>(next_u)) +
                                        ":rows=" + std::to_string(res_size) +
                                        ":candidates=" + std::to_string(compact.total_candidates));
            launchFillNeuGNCompactCandidatesCtx(
                rt.d_ctx, res, res_size, initial_order, next_u, next_u_min_off, false,
                compact.d_offsets, compact.d_write_counts, compact.d_candidates,
                compact.d_query_u, compact.d_min_off, stream);
        }

        cudaErrorThrow(cudaEventCreate(&inference_evt_start));
        cudaErrorThrow(cudaEventCreate(&inference_evt_stop));
        cudaErrorThrow(cudaEventCreate(&gather_evt_start));
        cudaErrorThrow(cudaEventCreate(&gather_evt_stop));

        NeuGNBatchInputs neug_inputs;
        const bool dump_neugn_io = shouldDumpNeuGNIO();
        unsigned long long int chunk_id = 0ull;
        for (unsigned long long row_offset = 0; row_offset < res_size; row_offset += forward_batch_size_ull, ++chunk_id) {
            const unsigned long long chunk_size = std::min<unsigned long long>(forward_batch_size_ull, res_size - row_offset);
            auto input_start = Clock::now();
            {
                NvtxScope nvtx_input_build("neugn_input_build:q=" + std::to_string(rt.global_id) +
                                           ":old_depth=" + std::to_string(static_cast<uint32_t>(mapped_depth)) +
                                           ":row_offset=" + std::to_string(row_offset) +
                                           ":rows=" + std::to_string(chunk_size));
                build_neugn_batch_inputs_reuse(
                    *rt.manager, *rt.plan, initial_order,
                    res + row_offset * mapped_depth, chunk_size,
                    mapped_depth, neug_model, static_cast<int>(rt.num_vd),
                    neug_inputs, stream, dump_neugn_io);
            }
            neugn_input_build_ms += elapsed_ms_since(input_start);
            if (dump_neugn_io) dumpNeuGNInputsIfRequested(neug_inputs, "realctx-mq", row_offset);

            const unsigned long long candidate_begin = h_chunk_offsets[static_cast<size_t>(chunk_id)];
            const unsigned long long candidate_end = h_chunk_offsets[static_cast<size_t>(chunk_id + 1ull)];
            NvtxScope nvtx_forward_chunk(make_nvtx_neugn_chunk_name(rt.global_id, mapped_depth, next_u, row_offset, chunk_size, candidate_begin, candidate_end));
            cudaErrorThrow(cudaEventRecord(inference_evt_start, stream));
            neug_model.forward_batch_candidates_from_device(
                neug_inputs.d_edge_src, neug_inputs.d_edge_dst, neug_inputs.edge_stride,
                neug_inputs.d_feat_id, neug_inputs.feature_stride,
                neug_inputs.d_tokens, neug_inputs.token_len,
                neug_inputs.d_subnode, neug_inputs.subnode_stride,
                neug_inputs.edge_counts, neug_inputs.token_mask_len, neug_inputs.batch_size,
                compact.d_offsets, compact.d_candidates, row_offset, candidate_begin, candidate_end,
                compact.d_scores, stream);
            cudaErrorThrow(cudaEventRecord(inference_evt_stop, stream));
            cudaErrorThrow(cudaEventSynchronize(inference_evt_stop));
            float infer_ms = 0.0f;
            cudaErrorThrow(cudaEventElapsedTime(&infer_ms, inference_evt_start, inference_evt_stop));
            neugn_inference_ms += static_cast<double>(infer_ms);
            cudaErrorThrow(cudaEventRecord(gather_evt_start, stream));
            cudaErrorThrow(cudaEventRecord(gather_evt_stop, stream));
            cudaErrorThrow(cudaEventSynchronize(gather_evt_stop));
            float gather_ms = 0.0f;
            cudaErrorThrow(cudaEventElapsedTime(&gather_ms, gather_evt_start, gather_evt_stop));
            neugn_gather_ms += static_cast<double>(gather_ms);
        }

        // Do not call NeuGNBatchInputs::reset() here.  reset() performs cudaFree
        // on d_tokens/d_subnode and previously showed up as a long blocking
        // cudaFree in the q1 prefix overlap window.  We keep the baseline's
        // synchronous NeuGN->prefix-join ordering, but defer these frees until
        // the whole realctx window finishes.
        deferred_free.add_inputs(neug_inputs);

        cudaErrorThrow(cudaEventDestroy(inference_evt_start));
        cudaErrorThrow(cudaEventDestroy(inference_evt_stop));
        cudaErrorThrow(cudaEventDestroy(gather_evt_start));
        cudaErrorThrow(cudaEventDestroy(gather_evt_stop));
        neugn_total_ms += elapsed_ms_since(total_start);
        return true;
    } catch (const std::exception& e) {
        std::cerr << "[realctx NeuGN] compact scoring skipped: " << e.what() << std::endl;
        cudaGetLastError();
    }
    if (inference_evt_start) cudaEventDestroy(inference_evt_start);
    if (inference_evt_stop) cudaEventDestroy(inference_evt_stop);
    if (gather_evt_start) cudaEventDestroy(gather_evt_start);
    if (gather_evt_stop) cudaEventDestroy(gather_evt_stop);
    deferred_free.add(d_scan_temp_storage);
    deferred_free.add(d_chunk_offsets);
    deferred_free.add_compact(compact);
    neugn_total_ms += elapsed_ms_since(total_start);
    return false;
}


__global__ void copy_adjust_compact_offsets_range_kernel(
    const unsigned long long int *src_offsets,
    unsigned long long int src_row_offset,
    unsigned long long int row_count,
    unsigned long long int dst_candidate_base,
    unsigned long long int *dst_offsets,
    unsigned long long int dst_row_base
) {
    const unsigned long long int i = static_cast<unsigned long long int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i > row_count) return;
    const unsigned long long int src_begin = src_offsets[src_row_offset];
    dst_offsets[dst_row_base + i] = dst_candidate_base + (src_offsets[src_row_offset + i] - src_begin);
}

__global__ void repeat_graph_vector_rows_kernel(
    const float *src_graph,
    int dim,
    unsigned long long int rows,
    float *dst_graph_rows,
    unsigned long long int dst_row_base
) {
    const unsigned long long int idx = static_cast<unsigned long long int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const unsigned long long int total = rows * static_cast<unsigned long long int>(dim);
    if (idx >= total) return;
    const unsigned long long int r = idx / static_cast<unsigned long long int>(dim);
    const int c = static_cast<int>(idx % static_cast<unsigned long long int>(dim));
    dst_graph_rows[(dst_row_base + r) * static_cast<unsigned long long int>(dim) + static_cast<unsigned long long int>(c)] = src_graph[c];
}

__global__ void copy_i64_matrix_rows_padded_kernel(
    const int64_t *src,
    int src_stride,
    unsigned long long int rows,
    int copy_cols,
    int64_t *dst,
    int dst_stride,
    unsigned long long int dst_row_base
) {
    const unsigned long long int idx = static_cast<unsigned long long int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const unsigned long long int total = rows * static_cast<unsigned long long int>(copy_cols);
    if (idx >= total) return;
    const unsigned long long int r = idx / static_cast<unsigned long long int>(copy_cols);
    const int c = static_cast<int>(idx % static_cast<unsigned long long int>(copy_cols));
    dst[(dst_row_base + r) * static_cast<unsigned long long int>(dst_stride) + static_cast<unsigned long long int>(c)] =
        src[r * static_cast<unsigned long long int>(src_stride) + static_cast<unsigned long long int>(c)];
}

struct MQPrefixNeuGNTask {
    int qi = -1;
    QueryRuntime *rt = nullptr;
    InitialOrder order{};
    PoolElem res = 0ull;
    unsigned long long int res_size = 0ull;
    uint8_t mapped_depth = 0u;
    uint8_t next_u = UINT8_MAX;
    uint8_t next_u_min_off = UINT8_MAX;
    NeuGNCompactCandidateScores compact{};
    std::vector<unsigned long long int> chunk_offsets;
    bool use_compact = false;
    double total_ms = 0.0;
};

struct MQPrefixNeuGNChunk {
    size_t task_idx = 0;
    unsigned long long int row_offset = 0ull;
    unsigned long long int rows = 0ull;
    unsigned long long int candidate_begin = 0ull;
    unsigned long long int candidate_end = 0ull;
};

static bool prepare_compact_candidates_ctx(
    MQPrefixNeuGNTask& task,
    std::vector<unsigned long long int>& h_chunk_offsets,
    DeferredCudaFreeList& deferred_free,
    cudaStream_t stream
) {
    NeuGNCompactCandidateScores& compact = task.compact;
    compact = NeuGNCompactCandidateScores{};
    h_chunk_offsets.clear();
    if (task.rt == nullptr || task.res_size == 0ull) return false;
    if (task.res_size > static_cast<unsigned long long>(std::numeric_limits<int>::max())) {
        throw std::runtime_error("compact row count exceeds CUB DeviceScan int limit");
    }

    void *d_scan_temp_storage = nullptr;
    unsigned long long int *d_chunk_offsets = nullptr;
    try {
        if (!compact_shape_allowed(task.res_size, 0ull, "MQ compact row cap")) {
            return false;
        }
        const size_t row_meta_bytes =
            static_cast<size_t>(task.res_size) * (sizeof(uint32_t) + sizeof(unsigned long long int) + sizeof(uint8_t) + sizeof(uint8_t)) +
            sizeof(unsigned long long int);
        if (!has_device_memory_headroom(row_meta_bytes, g_mq_compact_reserve_bytes, "MQ compact row metadata")) {
            return false;
        }

        compact.rows = task.res_size;
        cudaErrorThrow(cudaMalloc(&compact.d_counts, static_cast<size_t>(task.res_size) * sizeof(uint32_t)));
        cudaErrorThrow(cudaMalloc(&compact.d_offsets, static_cast<size_t>(task.res_size + 1ull) * sizeof(unsigned long long int)));
        cudaErrorThrow(cudaMalloc(&compact.d_query_u, static_cast<size_t>(task.res_size) * sizeof(uint8_t)));
        cudaErrorThrow(cudaMalloc(&compact.d_min_off, static_cast<size_t>(task.res_size) * sizeof(uint8_t)));

        launchCollectNeuGNCompactCandidateCountsCtx(
            task.rt->d_ctx, task.res, task.res_size, task.order, task.next_u, task.next_u_min_off, false,
            compact.d_counts, compact.d_query_u, compact.d_min_off, stream);
        cudaErrorThrow(cudaGetLastError());

        cudaErrorThrow(cudaMemsetAsync(compact.d_offsets, 0u, sizeof(unsigned long long int), stream));
        size_t scan_temp_storage_bytes = 0;
        cudaErrorThrow(cub::DeviceScan::InclusiveSum(
            nullptr,
            scan_temp_storage_bytes,
            compact.d_counts,
            compact.d_offsets + 1,
            static_cast<int>(task.res_size),
            stream));
        cudaErrorThrow(cudaMalloc(&d_scan_temp_storage, scan_temp_storage_bytes));
        cudaErrorThrow(cub::DeviceScan::InclusiveSum(
            d_scan_temp_storage,
            scan_temp_storage_bytes,
            compact.d_counts,
            compact.d_offsets + 1,
            static_cast<int>(task.res_size),
            stream));

        const unsigned long long int forward_batch_size_ull = getNeuGNForwardBatchRowsForRows(task.res_size);
        const unsigned long long int num_forward_chunks = (task.res_size + forward_batch_size_ull - 1ull) / forward_batch_size_ull;
        h_chunk_offsets.assign(static_cast<size_t>(num_forward_chunks + 1ull), 0ull);
        cudaErrorThrow(cudaMalloc(&d_chunk_offsets, static_cast<size_t>(num_forward_chunks + 1ull) * sizeof(unsigned long long int)));
        const int threads = 256;
        const int blocks = static_cast<int>((num_forward_chunks + 1ull + threads - 1ull) / threads);
        gather_compact_chunk_offsets_kernel<<<blocks, threads, 0, stream>>>(
            compact.d_offsets,
            task.res_size,
            forward_batch_size_ull,
            num_forward_chunks,
            d_chunk_offsets);
        cudaErrorThrow(cudaGetLastError());
        cudaErrorThrow(cudaMemcpyAsync(
            h_chunk_offsets.data(),
            d_chunk_offsets,
            h_chunk_offsets.size() * sizeof(unsigned long long int),
            cudaMemcpyDeviceToHost,
            stream));
        cudaErrorThrow(cudaStreamSynchronize(stream));
        compact.total_candidates = h_chunk_offsets.back();

        deferred_free.add(d_scan_temp_storage);
        d_scan_temp_storage = nullptr;
        deferred_free.add(d_chunk_offsets);
        d_chunk_offsets = nullptr;

        std::cout << "[NeuGN MQ compact debug] file=" << task.rt->path
                  << " mapped_depth=" << static_cast<uint32_t>(task.mapped_depth)
                  << " next_u=" << static_cast<uint32_t>(task.next_u)
                  << " rows=" << task.res_size
                  << " total_candidates=" << compact.total_candidates
                  << " forward_batch_rows=" << forward_batch_size_ull
                  << " prefix_sum=gpu_cub"
                  << std::endl;

        if (compact.total_candidates == 0ull) {
            deferred_free.add_compact(compact);
            return false;
        }
        if (!compact_shape_allowed(task.res_size, compact.total_candidates, "MQ compact candidate cap")) {
            deferred_free.add_compact(compact);
            return false;
        }
        const size_t candidate_bytes =
            static_cast<size_t>(compact.total_candidates) * (sizeof(uint32_t) + sizeof(float)) +
            static_cast<size_t>(task.res_size) * sizeof(uint32_t);
        if (!has_device_memory_headroom(candidate_bytes, g_mq_compact_reserve_bytes, "MQ compact candidates/scores")) {
            deferred_free.add_compact(compact);
            return false;
        }

        cudaErrorThrow(cudaMalloc(&compact.d_candidates, static_cast<size_t>(compact.total_candidates) * sizeof(uint32_t)));
        cudaErrorThrow(cudaMalloc(&compact.d_scores, static_cast<size_t>(compact.total_candidates) * sizeof(float)));
        cudaErrorThrow(cudaMalloc(&compact.d_write_counts, static_cast<size_t>(task.res_size) * sizeof(uint32_t)));
        cudaErrorThrow(cudaMemsetAsync(compact.d_write_counts, 0u, static_cast<size_t>(task.res_size) * sizeof(uint32_t), stream));
        launchFillNeuGNCompactCandidatesCtx(
            task.rt->d_ctx, task.res, task.res_size, task.order, task.next_u, task.next_u_min_off, false,
            compact.d_offsets, compact.d_write_counts, compact.d_candidates,
            compact.d_query_u, compact.d_min_off, stream);
        cudaErrorThrow(cudaGetLastError());
        return true;
    } catch (...) {
        deferred_free.add(d_scan_temp_storage);
        deferred_free.add(d_chunk_offsets);
        deferred_free.add_compact(compact);
        throw;
    }
}

static void score_mq_prefix_chunk_group(
    std::vector<MQPrefixNeuGNTask>& tasks,
    const std::vector<MQPrefixNeuGNChunk>& chunks,
    NeuGNCudaModel& neug_model,
    DeferredCudaFreeList& deferred_free,
    double& input_build_ms,
    double& inference_ms,
    double& gather_ms,
    cudaStream_t stream
) {
    if (chunks.empty()) return;

    unsigned long long int total_rows = 0ull;
    unsigned long long int total_candidates = 0ull;
    for (const auto& ch : chunks) {
        total_rows += ch.rows;
        total_candidates += (ch.candidate_end >= ch.candidate_begin) ? (ch.candidate_end - ch.candidate_begin) : 0ull;
    }
    if (total_rows == 0ull || total_candidates == 0ull) return;
    if (total_rows > static_cast<unsigned long long int>(std::numeric_limits<int>::max())) {
        throw std::runtime_error("MQ NeuGN merged prefix batch rows exceed int limit");
    }
    if (!compact_shape_allowed(total_rows, total_candidates, "MQ merged NeuGN forward cap")) {
        throw std::runtime_error("MQ merged NeuGN forward batch exceeds compact guard");
    }
    const size_t merged_basic_bytes =
        static_cast<size_t>(total_rows + 1ull) * sizeof(unsigned long long int) +
        static_cast<size_t>(total_candidates) * (sizeof(uint32_t) + sizeof(float));
    if (!has_device_memory_headroom(merged_basic_bytes, g_mq_compact_reserve_bytes, "MQ merged NeuGN forward metadata")) {
        throw std::runtime_error("insufficient memory headroom for MQ merged NeuGN forward");
    }

    unsigned long long int *d_merged_offsets = nullptr;
    uint32_t *d_merged_candidates = nullptr;
    float *d_merged_scores = nullptr;
    int64_t *d_merged_tokens = nullptr;
    int64_t *d_merged_subnode = nullptr;
    float *d_merged_graph_rows = nullptr;

    std::vector<MQPrefixNeuGNChunk> built_chunks;
    std::vector<NeuGNBatchInputs> inputs;
    std::vector<float*> chunk_graphs;
    std::vector<float*> owned_graphs;
    std::vector<float*> task_graph_cache(tasks.size(), nullptr);
    std::vector<int> merged_token_masks;
    built_chunks.reserve(chunks.size());
    inputs.reserve(chunks.size());
    chunk_graphs.reserve(chunks.size());
    owned_graphs.reserve(tasks.size());
    merged_token_masks.reserve(static_cast<size_t>(total_rows));

    try {
        int max_token_len = 0;
        int max_subnode_stride = 0;
        int max_query_nodes = 1;

        // Build each chunk with its own query shape, immediately materialize its
        // encoder graph vector, then later merge decoder rows using padding.
        // This is intentionally shape-agnostic: chunks with different query
        // vertex counts, edge counts, and token lengths can share one decoder
        // batch as long as the exported model vocabularies can cover them.
        for (const auto& ch : chunks) {
            MQPrefixNeuGNTask& task = tasks[ch.task_idx];
            NeuGNBatchInputs in;
            const auto input_start = Clock::now();
            build_neugn_batch_inputs_reuse(
                *task.rt->manager, *task.rt->plan, task.order,
                task.res + ch.row_offset * task.mapped_depth, ch.rows,
                task.mapped_depth, neug_model, static_cast<int>(task.rt->num_vd),
                in, stream, false);
            input_build_ms += elapsed_ms_since(input_start);

            max_token_len = std::max(max_token_len, in.token_len);
            max_subnode_stride = std::max(max_subnode_stride, in.subnode_stride);
            max_query_nodes = std::max(max_query_nodes, in.feature_stride);

            float *d_graph_one = task_graph_cache[ch.task_idx];
            if (d_graph_one == nullptr) {
                cudaErrorThrow(cudaMalloc(&d_graph_one, static_cast<size_t>(neug_model.hidden_dim()) * sizeof(float)));
                owned_graphs.push_back(d_graph_one);
                task_graph_cache[ch.task_idx] = d_graph_one;
                neug_model.copy_encoder_cache_to_device(
                    in.d_edge_src, in.d_edge_dst, in.edge_stride,
                    in.d_feat_id, in.feature_stride,
                    d_graph_one,
                    stream);
            }

            built_chunks.push_back(ch);
            chunk_graphs.push_back(d_graph_one);
            inputs.push_back(std::move(in));
        }

        if (max_token_len <= 0 || max_subnode_stride <= 0) {
            throw std::runtime_error("MQ NeuGN merged prefix batch has invalid padded token shape");
        }

        // Use one padded decoder shape for the whole merged batch. Padding tokens
        // and subnode ids are zero, and d_b_valid_rows restricts attention to
        // each row's original valid token length.
        cudaErrorThrow(cudaMalloc(&d_merged_offsets, static_cast<size_t>(total_rows + 1ull) * sizeof(unsigned long long int)));
        cudaErrorThrow(cudaMalloc(&d_merged_candidates, static_cast<size_t>(total_candidates) * sizeof(uint32_t)));
        cudaErrorThrow(cudaMalloc(&d_merged_scores, static_cast<size_t>(total_candidates) * sizeof(float)));
        cudaErrorThrow(cudaMalloc(&d_merged_tokens, static_cast<size_t>(total_rows) * static_cast<size_t>(max_token_len) * sizeof(int64_t)));
        cudaErrorThrow(cudaMalloc(&d_merged_subnode, static_cast<size_t>(total_rows) * static_cast<size_t>(max_subnode_stride) * sizeof(int64_t)));
        cudaErrorThrow(cudaMalloc(&d_merged_graph_rows, static_cast<size_t>(total_rows) * static_cast<size_t>(neug_model.hidden_dim()) * sizeof(float)));
        cudaErrorThrow(cudaMemsetAsync(d_merged_tokens, 0, static_cast<size_t>(total_rows) * static_cast<size_t>(max_token_len) * sizeof(int64_t), stream));
        cudaErrorThrow(cudaMemsetAsync(d_merged_subnode, 0, static_cast<size_t>(total_rows) * static_cast<size_t>(max_subnode_stride) * sizeof(int64_t), stream));

        unsigned long long int row_base = 0ull;
        unsigned long long int candidate_base = 0ull;
        for (size_t bi = 0; bi < built_chunks.size(); ++bi) {
            const MQPrefixNeuGNChunk& ch = built_chunks[bi];
            MQPrefixNeuGNTask& task = tasks[ch.task_idx];
            NeuGNBatchInputs& in = inputs[bi];
            const unsigned long long int candidate_count = ch.candidate_end - ch.candidate_begin;

            {
                const int threads = 256;
                const unsigned long long int elems = ch.rows * static_cast<unsigned long long int>(in.token_len);
                if (elems > 0ull) {
                    const int blocks = static_cast<int>((elems + threads - 1ull) / threads);
                    copy_i64_matrix_rows_padded_kernel<<<blocks, threads, 0, stream>>>(
                        in.d_tokens, in.token_len, ch.rows, in.token_len,
                        d_merged_tokens, max_token_len, row_base);
                    cudaErrorThrow(cudaGetLastError());
                }
            }
            {
                const int threads = 256;
                const unsigned long long int elems = ch.rows * static_cast<unsigned long long int>(in.subnode_stride);
                if (elems > 0ull) {
                    const int blocks = static_cast<int>((elems + threads - 1ull) / threads);
                    copy_i64_matrix_rows_padded_kernel<<<blocks, threads, 0, stream>>>(
                        in.d_subnode, in.subnode_stride, ch.rows, in.subnode_stride,
                        d_merged_subnode, max_subnode_stride, row_base);
                    cudaErrorThrow(cudaGetLastError());
                }
            }
            {
                const int threads = 256;
                const unsigned long long int elems = ch.rows * static_cast<unsigned long long int>(neug_model.hidden_dim());
                const int blocks = static_cast<int>((elems + threads - 1ull) / threads);
                repeat_graph_vector_rows_kernel<<<blocks, threads, 0, stream>>>(
                    chunk_graphs[bi],
                    neug_model.hidden_dim(),
                    ch.rows,
                    d_merged_graph_rows,
                    row_base);
                cudaErrorThrow(cudaGetLastError());
            }
            {
                const int threads = 256;
                const int blocks = static_cast<int>((ch.rows + 1ull + threads - 1ull) / threads);
                copy_adjust_compact_offsets_range_kernel<<<blocks, threads, 0, stream>>>(
                    task.compact.d_offsets,
                    ch.row_offset,
                    ch.rows,
                    candidate_base,
                    d_merged_offsets,
                    row_base);
                cudaErrorThrow(cudaGetLastError());
            }
            cudaErrorThrow(cudaMemcpyAsync(
                d_merged_candidates + candidate_base,
                task.compact.d_candidates + ch.candidate_begin,
                static_cast<size_t>(candidate_count) * sizeof(uint32_t),
                cudaMemcpyDeviceToDevice,
                stream));

            for (unsigned long long int r = 0; r < ch.rows; ++r) {
                merged_token_masks.push_back(in.token_len);
            }
            row_base += ch.rows;
            candidate_base += candidate_count;
        }

        cudaEvent_t inference_evt_start = nullptr, inference_evt_stop = nullptr;
        cudaErrorThrow(cudaEventCreate(&inference_evt_start));
        cudaErrorThrow(cudaEventCreate(&inference_evt_stop));
        cudaErrorThrow(cudaEventRecord(inference_evt_start, stream));
        neug_model.forward_batch_candidates_fusion_from_precomputed_graph_device(
            &g_neugn_fusion_ctx,
            d_merged_graph_rows,
            max_query_nodes,
            d_merged_tokens, max_token_len,
            d_merged_subnode, max_subnode_stride,
            merged_token_masks,
            static_cast<int>(total_rows),
            d_merged_offsets,
            d_merged_candidates,
            0ull,
            0ull,
            total_candidates,
            d_merged_scores,
            stream);
        cudaErrorThrow(cudaEventRecord(inference_evt_stop, stream));
        cudaErrorThrow(cudaEventSynchronize(inference_evt_stop));
        float infer_ms = 0.0f;
        cudaErrorThrow(cudaEventElapsedTime(&infer_ms, inference_evt_start, inference_evt_stop));
        inference_ms += static_cast<double>(infer_ms);
        cudaErrorThrow(cudaEventDestroy(inference_evt_start));
        cudaErrorThrow(cudaEventDestroy(inference_evt_stop));

        candidate_base = 0ull;
        for (const auto& ch : built_chunks) {
            MQPrefixNeuGNTask& task = tasks[ch.task_idx];
            const unsigned long long int candidate_count = ch.candidate_end - ch.candidate_begin;
            cudaErrorThrow(cudaMemcpyAsync(
                task.compact.d_scores + ch.candidate_begin,
                d_merged_scores + candidate_base,
                static_cast<size_t>(candidate_count) * sizeof(float),
                cudaMemcpyDeviceToDevice,
                stream));
            candidate_base += candidate_count;
        }
        cudaErrorThrow(cudaStreamSynchronize(stream));

        for (auto& in : inputs) deferred_free.add_inputs(in);
        for (float* g : owned_graphs) deferred_free.add(g);
        deferred_free.add(d_merged_offsets);
        deferred_free.add(d_merged_candidates);
        deferred_free.add(d_merged_scores);
        deferred_free.add(d_merged_tokens);
        deferred_free.add(d_merged_subnode);
        deferred_free.add(d_merged_graph_rows);
        gather_ms += 0.0;
    } catch (...) {
        for (auto& in : inputs) deferred_free.add_inputs(in);
        for (float* g : owned_graphs) deferred_free.add(g);
        deferred_free.add(d_merged_offsets);
        deferred_free.add(d_merged_candidates);
        deferred_free.add(d_merged_scores);
        deferred_free.add(d_merged_tokens);
        deferred_free.add(d_merged_subnode);
        deferred_free.add(d_merged_graph_rows);
        throw;
    }
}

static bool build_compact_scores_ctx_batch(
    std::vector<MQPrefixNeuGNTask>& tasks,
    NeuGNCudaModel& neug_model,
    double& neugn_total_ms,
    double& neugn_input_build_ms,
    double& neugn_inference_ms,
    double& neugn_gather_ms,
    DeferredCudaFreeList& deferred_free,
    cudaStream_t stream
) {
    if (tasks.empty()) return false;
    const auto total_start = Clock::now();
    bool any_compact = false;
    try {
        for (auto& task : tasks) {
            task.use_compact = prepare_compact_candidates_ctx(task, task.chunk_offsets, deferred_free, stream);
            any_compact = any_compact || task.use_compact;
        }
        if (!any_compact) {
            neugn_total_ms += elapsed_ms_since(total_start);
            return false;
        }

        std::vector<MQPrefixNeuGNChunk> all_chunks;
        for (size_t ti = 0; ti < tasks.size(); ++ti) {
            MQPrefixNeuGNTask& task = tasks[ti];
            if (!task.use_compact) continue;
            const unsigned long long int task_forward_batch_rows = getNeuGNForwardBatchRowsForRows(task.res_size);
            const unsigned long long int num_chunks = task.chunk_offsets.empty() ? 0ull : static_cast<unsigned long long int>(task.chunk_offsets.size() - 1ull);
            for (unsigned long long int ci = 0; ci < num_chunks; ++ci) {
                const unsigned long long int row_offset = ci * task_forward_batch_rows;
                const unsigned long long int rows = std::min<unsigned long long int>(task_forward_batch_rows, task.res_size - row_offset);
                const unsigned long long int cb = task.chunk_offsets[static_cast<size_t>(ci)];
                const unsigned long long int ce = task.chunk_offsets[static_cast<size_t>(ci + 1ull)];
                if (rows == 0ull || ce <= cb) continue;
                all_chunks.push_back(MQPrefixNeuGNChunk{ti, row_offset, rows, cb, ce});
            }
        }

        // Shape-agnostic grouping: do not require equal NeuGN runtime shape.
        // Each group is padded to its own max token/subnode stride before one
        // merged decoder + candidate projection forward.
        const unsigned long long int max_merged_rows = getNeuGNMergedForwardRowLimit(tasks.size());
        size_t group_begin = 0;
        while (group_begin < all_chunks.size()) {
            std::vector<MQPrefixNeuGNChunk> group;
            unsigned long long int group_rows = 0ull;
            size_t group_end = group_begin;
            for (; group_end < all_chunks.size(); ++group_end) {
                const unsigned long long int rows = all_chunks[group_end].rows;
                if (!group.empty() && group_rows + rows > max_merged_rows) break;
                group.push_back(all_chunks[group_end]);
                group_rows += rows;
            }
            if (!group.empty()) {
                score_mq_prefix_chunk_group(
                    tasks,
                    group,
                    neug_model,
                    deferred_free,
                    neugn_input_build_ms,
                    neugn_inference_ms,
                    neugn_gather_ms,
                    stream);

                std::cout << "[NeuGN MQ prefix batch] groupsize=" << group.size()
                          << " rows=" << group_rows
                          << " mode=padded_mixed_shape"
                          << std::endl;
            }
            group_begin = std::max(group_end, group_begin + 1u);
        }
        cudaErrorThrow(cudaStreamSynchronize(stream));
        const double elapsed = elapsed_ms_since(total_start);
        neugn_total_ms += elapsed;
        const double per_task_ms = elapsed / static_cast<double>(std::max<size_t>(1u, tasks.size()));
        for (auto& task : tasks) task.total_ms = per_task_ms;
        return any_compact;
    } catch (const std::exception& e) {
        std::cerr << "[realctx NeuGN MQ batch] compact scoring skipped: " << e.what() << std::endl;
        cudaGetLastError();
        for (auto& task : tasks) {
            if (task.use_compact) deferred_free.add_compact(task.compact);
            task.use_compact = false;
        }
        neugn_total_ms += elapsed_ms_since(total_start);
        return false;
    }
}

static void seed_one_query_ctx(int qi, QueryRuntime& rt, QueryState& st, QueryFixedPool& qpool, int neug_depth, bool find_first, double& join_ms_total) {
    const int log_qid = rt.global_id;
    const uint8_t first_u = rt.plan->start_vertex_id_;
    const uint32_t first_min_off = select_first_min_off_ctx(rt, first_u);
    if (first_min_off == UINT32_MAX || first_min_off >= static_cast<uint32_t>(rt.h_ctx.num_eq) * 2u) {
        std::cerr << "[MQ seed error] file=" << rt.path
                  << " first_u=" << static_cast<uint32_t>(first_u)
                  << " cannot find local first_min_off from this query context" << std::endl;
        st.active = false;
        st.res_size = 0ull;
        return;
    }
    const uint32_t first_size = rt.manager->h_compacted_vs_sizes_[first_min_off];
    // IMPORTANT: the seed join kernel enumerates the whole first candidate list
    // inside each warp (lane_id, lane_id + 32, ...).  Launching
    // ceil(first_size / 32) warps makes every seed mapping appear that many
    // times.  This is why MQ layer-0 used to be exactly 3x the single-query
    // result for first_size in (64, 96].  Use one warp per query seed, matching
    // the single-query seed semantics.
    const unsigned long long num_warps = (first_size == 0u) ? 0ull : 1ull;
    const bool first_group_complete = find_first && (rt.num_vq == 1u);
    std::cout << "[MQ seed debug] file=" << rt.path
              << " first_u=" << static_cast<uint32_t>(first_u)
              << " first_min_off=" << first_min_off
              << " first_size=" << first_size
              << " seed_warps=" << num_warps
              << " seed_warps_old_divceil=" << DIV_CEIL(first_size, WARP_SIZE)
              << std::endl;
    const unsigned long long kernel_limit = first_group_complete ? 1ull : qpool.limit_for_depth(1u);
    const PoolElem new_res = qpool.current();
    const auto seed_host_start = Clock::now();

    cudaEvent_t ev_start = nullptr, ev_stop = nullptr;
    cudaErrorCheck(cudaEventCreate(&ev_start));
    cudaErrorCheck(cudaEventCreate(&ev_stop));
    cudaErrorCheck(cudaMemset(st.d_new_res_size, 0u, sizeof(unsigned long long)));
    cudaErrorCheck(cudaEventRecord(ev_start, 0));
    launchJoinDFSGroupKernelNeuGNCtx(
        rt.d_ctx, st.res, num_warps,
        new_res, kernel_limit, st.d_new_res_size,
        st.order, first_u, first_min_off,
        1u, true, st.d_pending_count, st.d_lb_triggered,
        first_group_complete, find_first, st.d_find_first_flag, st.d_fms_counter,
        nullptr, 0, false, false, 0);
    cudaErrorCheck(cudaEventRecord(ev_stop, 0));
    cudaErrorCheck(cudaEventSynchronize(ev_stop));
    float ms = 0.0f;
    cudaErrorCheck(cudaEventElapsedTime(&ms, ev_start, ev_stop));
    const double seed_host_ms = elapsed_ms_since(seed_host_start);
    join_ms_total += static_cast<double>(ms);
    cudaErrorCheck(cudaEventDestroy(ev_start));
    cudaErrorCheck(cudaEventDestroy(ev_stop));

    unsigned long long h_new_res_size = 0ull;
    cudaErrorCheck(cudaMemcpy(&h_new_res_size, st.d_new_res_size, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    st.res = new_res;
    st.res_size = h_new_res_size;
    st.mapped_depth = 1u;
    st.order.u[0] = first_u;
    if (h_new_res_size == 0ull) st.active = false;
    if (first_group_complete && h_new_res_size > 0ull) {
        st.found_first = true;
        st.active = false;
        st.res_size = 1ull;
    }
    print_mq_single_style_layer_log(
        log_qid, rt.path, 0u, static_cast<uint32_t>(first_u), 0u, 1u, neug_depth,
        false, false, "seed expansion",
        st.res_size, seed_host_ms, static_cast<double>(ms), false);
}

enum class TaskKind { NeugPrefix, JoinLayer, Shutdown };
enum class DoneKind { NeugReady, JoinDone, ShutdownAck };
struct Task {
    TaskKind kind = TaskKind::Shutdown;
    int qid = -1;
    PoolElem res = 0ull;
    unsigned long long res_size = 0ull;
    uint8_t mapped_depth = 0u;
    uint8_t old_depth = 0u;
    uint8_t target_depth = 0u;
    uint8_t next_u = UINT8_MAX;
    uint8_t next_u_min_off = UINT8_MAX;
    InitialOrder order{};
    bool use_neug_actual = false;
    std::string phase;
};
struct Done { DoneKind kind = DoneKind::ShutdownAck; int qid = -1; bool ok = true; };

static bool run_realctx_pipeline(
    std::vector<std::unique_ptr<QueryRuntime>>& runtimes,
    MemPool& pool,
    NeuGNCudaModel& neug_model,
    int neug_depth,
    bool find_first,
    size_t per_query_pool_cap_override,
    const PostOverlapJoinOptions& overlap_opts,
    const PriorityCompletionOptions& priority_opts,
    const DeferredFreeBatchOptions& deferred_free_opts,
    bool batch_neugn,
    bool layer_post_join,
    PipelineStats* out_stats
) {
    const int qn = static_cast<int>(runtimes.size());
    if (qn <= 0) return false;
    const auto total_start = Clock::now();
    NvtxScope nvtx_pipeline_scope("mq_realctx_pipeline_resource_overlap:queries=" + std::to_string(qn));
    cudaErrorCheck(cudaMemcpyToSymbol(C_MEMPOOL, &pool, sizeof(MemPool)));

    const size_t per_query_pool_cap = per_query_pool_cap_override > 0
        ? per_query_pool_cap_override
        : (pool.capability_ / static_cast<size_t>(qn));
    std::vector<QueryState> states(static_cast<size_t>(qn));
    std::vector<QueryFixedPool> q_pools(static_cast<size_t>(qn));
    for (int i = 0; i < qn; ++i) {
        states[static_cast<size_t>(i)].id = i;
        states[static_cast<size_t>(i)].init_device_state(find_first);
        q_pools[static_cast<size_t>(i)] = QueryFixedPool(static_cast<size_t>(i) * per_query_pool_cap, per_query_pool_cap);
    }

    cudaStream_t neug_stream = nullptr;
    cudaStream_t prefix_join_stream = nullptr;
    cudaStream_t post_join_stream = nullptr;
    int least_stream_priority = 0;
    int greatest_stream_priority = 0;
    cudaErrorCheck(cudaDeviceGetStreamPriorityRange(&least_stream_priority, &greatest_stream_priority));
    // Producer NeuGN runs at the highest priority.  Prefix/post join kernels are
    // lower-priority filler kernels, so Tensor-Core-heavy inference keeps the
    // main scheduling opportunity while join expansion occupies residual slots.
    cudaErrorCheck(cudaStreamCreateWithPriority(&neug_stream, cudaStreamNonBlocking, greatest_stream_priority));
    cudaErrorCheck(cudaStreamCreateWithPriority(&prefix_join_stream, cudaStreamNonBlocking, least_stream_priority));
    cudaErrorCheck(cudaStreamCreateWithPriority(&post_join_stream, cudaStreamNonBlocking, least_stream_priority));

    double join_kernel_total_ms = 0.0;
    double dfs_total_ms = 0.0;
    double neugn_total_ms = 0.0;
    double neugn_build_ms = 0.0;
    double neugn_infer_ms = 0.0;
    double neugn_gather_ms = 0.0;
    double runtime_load_ms = 0.0;
    double prepared_wait_ms = 0.0;
    double slot_refill_wall_ms = 0.0;
    double seed_wall_ms = 0.0;
    double join_host_ms = 0.0;
    double post_host_ms = 0.0;
    double producer_wall_ms = 0.0;
    double consumer_wall_ms = 0.0;
    double producer_wait_ms = 0.0;
    double consumer_wait_ms = 0.0;
    double deferred_free_ms = 0.0;
    unsigned long long fallback_count = 0ull;
    unsigned long long priority_completion_count = 0ull;

    std::mutex state_mu;
    std::mutex stat_mu;
    std::mutex print_mu;
    BlockingQueue<int> post_ready_q;
    std::atomic<bool> producer_done{false};
    std::atomic<bool> worker_error{false};
    int current_device = 0;
    cudaErrorCheck(cudaGetDevice(&current_device));
    DeferredCudaFreeList deferred_free;
    std::cout << "[MQ post resource-overlap join] enabled="
              << (overlap_opts.enabled ? "true" : "false")
              << " | min_rows=" << overlap_opts.min_rows
              << " | full_grid=true | launch_bounds_min_blocks=EGSM_MQ_POST_JOIN_OVERLAP_MIN_BLOCKS"
              << std::endl;
    std::cout << "[MQ priority completion] enabled="
              << (priority_opts.enabled ? "true" : "false")
              << " | batch_rows=" << priority_opts.batch_rows
              << " | mode=prefix-row-batched-dfs"
              << std::endl;
    std::cout << "[MQ batch NeuGN] enabled="
              << (batch_neugn ? "true" : "false")
              << " | default=false | flag=--batch-neugn"
              << std::endl;
    std::cout << "[MQ deferred free batch] enabled="
              << (deferred_free_opts.enabled ? "true" : "false")
              << " | alloc_threshold=" << deferred_free_opts.alloc_threshold
              << " | query_interval=" << deferred_free_opts.query_interval
              << std::endl;
    std::cout << "[MQ runtime load serialization] enabled=true"
              << " | scope=copyGraphMeta+copyTries+HashedTrieManager::Filter"
              << " | reason=global CUDA constant symbols"
              << std::endl;
    std::atomic<uint32_t> prefix_pressure_host{0u};

    auto display_qid = [&](int local_qi) -> int {
        if (local_qi < 0 || local_qi >= qn) return local_qi;
        return runtimes[static_cast<size_t>(local_qi)]->global_id;
    };

    std::cout << "[MQ realctx] producer-consumer overlap=on | query_instances=" << qn
              << " | producer=whole NeuGN prefix per query | consumer=mixed post join/DFS for prefix-complete queries\n";

    // Seed all queries once.  Seed is not a NeuGN inference layer; after this,
    // the producer owns depth [1, neug_depth) for each query as one prefix unit.
    for (int i = 0; i < qn; ++i) {
        seed_one_query_ctx(i, *runtimes[static_cast<size_t>(i)], states[static_cast<size_t>(i)], q_pools[static_cast<size_t>(i)], neug_depth, find_first, join_kernel_total_ms);
        std::cout << "[MQ seed] q=" << display_qid(i) << " file=" << runtimes[static_cast<size_t>(i)]->path
                  << " partial_results=" << states[static_cast<size_t>(i)].res_size << std::endl;
    }

    auto cap_depth = [&](int qi) -> uint8_t {
        const QueryRuntime& rt = *runtimes[static_cast<size_t>(qi)];
        if (rt.skip_neugn_by_shape) return 1u;
        return static_cast<uint8_t>(std::min<int>(std::max<int>(neug_depth, 1), static_cast<int>(rt.num_vq)));
    };

    auto query_done_locked = [&](int qi) -> bool {
        const QueryState& st = states[static_cast<size_t>(qi)];
        return !(st.active && st.res_size > 0ull && st.mapped_depth < runtimes[static_cast<size_t>(qi)]->num_vq);
    };

    auto all_done = [&]() -> bool {
        std::lock_guard<std::mutex> lk(state_mu);
        for (int i = 0; i < qn; ++i) {
            if (!query_done_locked(i)) return false;
        }
        return true;
    };

    auto needs_prefix = [&](int qi) -> bool {
        std::lock_guard<std::mutex> lk(state_mu);
        const QueryState& st = states[static_cast<size_t>(qi)];
        return st.active && st.res_size > 0ull &&
               st.mapped_depth < cap_depth(qi) &&
               st.mapped_depth < runtimes[static_cast<size_t>(qi)]->num_vq;
    };

    auto needs_post = [&](int qi) -> bool {
        std::lock_guard<std::mutex> lk(state_mu);
        const QueryState& st = states[static_cast<size_t>(qi)];
        return st.active && st.res_size > 0ull &&
               st.mapped_depth >= cap_depth(qi) &&
               st.mapped_depth < runtimes[static_cast<size_t>(qi)]->num_vq;
    };

    auto run_join_layer_ctx = [&](int qi,
                                  const char *phase,
                                  bool use_neug_actual,
                                  const NeuGNCompactCandidateScores *compact,
                                  cudaStream_t stream,
                                  bool allow_fallback) -> bool {
        QueryRuntime& rt = *runtimes[static_cast<size_t>(qi)];
        QueryState snapshot;
        QueryFixedPool qpool_snapshot;
        uint8_t old_depth = 0u;
        uint8_t target_depth = 0u;
        uint8_t next_u = UINT8_MAX;
        uint8_t next_u_min_off = UINT8_MAX;
        bool force_dfs_fallback = false;
        {
            std::lock_guard<std::mutex> lk(state_mu);
            QueryState& st = states[static_cast<size_t>(qi)];
            if (!st.active || st.res_size == 0ull || st.mapped_depth >= rt.num_vq) {
                return false;
            }
            snapshot = st;
            qpool_snapshot = q_pools[static_cast<size_t>(qi)];
            old_depth = snapshot.mapped_depth;
            target_depth = static_cast<uint8_t>(old_depth + 1u);
            force_dfs_fallback = st.dfs_fallback && st.fallback_depth == old_depth;
            next_u = choose_layer_next_u_ctx(rt, snapshot.order, old_depth);
            next_u_min_off = select_min_off_ctx(rt, next_u, snapshot.order, old_depth);
            warn_if_weak_layer_choice_ctx(rt, display_qid(qi), phase, next_u, snapshot.order, old_depth);
        }

        const auto layer_host_start = Clock::now();
        const bool has_compact = use_neug_actual && compact != nullptr && compact->d_scores != nullptr;
        const bool final_layer = find_first && (target_depth == rt.num_vq);
        const unsigned long long kernel_limit = final_layer ? 1ull : std::max<unsigned long long>(1ull, qpool_snapshot.limit_for_depth(target_depth));
        const PoolElem new_res = qpool_snapshot.next();
        const std::string phase_string = phase ? std::string(phase) : std::string();
        const bool is_post_phase = (phase_string.rfind("post", 0) == 0);
        // Safety guard for find-first post materialization:
        // if the current prefix table is already as large as the next-layer materialization capacity,
        // launching one more layer can make the device counter overrun the limit and may corrupt the pool.
        // In that case, skip materialization and go directly to chunked DFS completion.
        const bool pre_fallback = force_dfs_fallback ||
                                  (allow_fallback && is_post_phase && find_first &&
                                   !has_compact && !final_layer && kernel_limit > 1ull &&
                                   snapshot.res_size >= kernel_limit);
        NvtxScope nvtx_join_scope(make_nvtx_join_name(phase, rt.global_id, rt.path, old_depth, target_depth, next_u, snapshot.res_size, kernel_limit, has_compact, allow_fallback));

        cudaEvent_t ev_start = nullptr;
        cudaEvent_t ev_stop = nullptr;
        cudaErrorCheck(cudaEventCreate(&ev_start));
        cudaErrorCheck(cudaEventCreate(&ev_stop));
        cudaErrorCheck(cudaMemsetAsync(snapshot.d_new_res_size, 0u, sizeof(unsigned long long), stream));

        const bool prefix_pressure_now = prefix_pressure_host.load(std::memory_order_acquire) != 0u;
        const bool overlap_join_launch = (!pre_fallback) && overlap_opts.enabled && is_post_phase &&
                                         !has_compact && prefix_pressure_now &&
                                         snapshot.res_size >= overlap_opts.min_rows;

        cudaErrorCheck(cudaEventRecord(ev_start, stream));
        if (pre_fallback) {
            // Intentionally no layer-materialization kernel launch.
        } else if (has_compact) {
            launchJoinDFSGroupKernelNeuGNCompactCtx(
                rt.d_ctx, snapshot.res, snapshot.res_size,
                new_res, kernel_limit, snapshot.d_new_res_size,
                snapshot.order, next_u, next_u_min_off,
                target_depth, true, snapshot.d_pending_count, snapshot.d_lb_triggered,
                final_layer, find_first, snapshot.d_find_first_flag, snapshot.d_fms_counter,
                compact->d_offsets, compact->d_candidates, compact->d_scores,
                compact->d_query_u, compact->d_min_off,
                true, false, stream);
        } else if (is_post_phase && !has_compact) {
            const unsigned long long post_chunk_rows = std::max<unsigned long long>(1ull, priority_opts.batch_rows);
            egsm_fusion::PostJoinChunkQueue post_chunk_queue;
            for (const auto& chunk : egsm_fusion::make_post_join_chunks(
                     0, display_qid(qi), 0, old_depth, snapshot.res_size, post_chunk_rows)) {
                post_chunk_queue.push(chunk);
            }
            std::cout << "[MQ post chunk queue] q=" << display_qid(qi)
                      << " phase=" << phase
                      << " old_depth=" << static_cast<uint32_t>(old_depth)
                      << " target_depth=" << static_cast<uint32_t>(target_depth)
                      << " rows=" << snapshot.res_size
                      << " chunk_rows=" << post_chunk_rows
                      << " chunks=" << post_chunk_queue.size()
                      << (overlap_join_launch ? std::string(" resource_overlap_requested=true") : std::string(""))
                      << std::endl;
            for (const auto& chunk : post_chunk_queue.chunks) {
                egsm_fusion::launch_post_join_chunk_ctx(
                    rt.d_ctx, snapshot.res,
                    new_res, kernel_limit, snapshot.d_new_res_size,
                    snapshot.order, next_u, next_u_min_off,
                    target_depth, true, snapshot.d_pending_count, snapshot.d_lb_triggered,
                    final_layer, find_first, snapshot.d_find_first_flag, snapshot.d_fms_counter,
                    nullptr, neug_model.vocab_size(), false, false, chunk, stream);
            }
        } else {
            launchJoinDFSGroupKernelNeuGNCtx(
                rt.d_ctx, snapshot.res, snapshot.res_size,
                new_res, kernel_limit, snapshot.d_new_res_size,
                snapshot.order, next_u, next_u_min_off,
                target_depth, true, snapshot.d_pending_count, snapshot.d_lb_triggered,
                final_layer, find_first, snapshot.d_find_first_flag, snapshot.d_fms_counter,
                nullptr, neug_model.vocab_size(), false, false, stream);
        }
        cudaErrorCheck(cudaEventRecord(ev_stop, stream));

        if (pre_fallback) {
            std::cout << "[" << phase << "] pre-fallback q=" << display_qid(qi)
                      << " next_u=" << static_cast<uint32_t>(next_u)
                      << " old_depth=" << static_cast<uint32_t>(old_depth)
                      << " attempted_target_depth=" << static_cast<uint32_t>(target_depth)
                      << " use_neug_actual=false"
                      << " old_rows=" << snapshot.res_size
                      << " kernel_limit=" << kernel_limit
                      << " reason=old_rows_ge_materialization_capacity"
                      << std::endl;
        } else {
            std::cout << "[" << phase << "] launch q=" << display_qid(qi)
                      << " next_u=" << static_cast<uint32_t>(next_u)
                      << " old_depth=" << static_cast<uint32_t>(old_depth)
                      << " target_depth=" << static_cast<uint32_t>(target_depth)
                      << " use_neug_actual=" << (has_compact ? "true" : "false")
                      << " old_rows=" << snapshot.res_size
                      << " kernel_limit=" << kernel_limit
                      << (overlap_join_launch ? std::string(" resource_overlap_join=on") : std::string(""))
                      << std::endl;
        }

        cudaErrorCheck(cudaStreamSynchronize(stream));
        cudaErrorCheck(cudaGetLastError());
        float kernel_ms = 0.0f;
        cudaErrorCheck(cudaEventElapsedTime(&kernel_ms, ev_start, ev_stop));
        cudaErrorCheck(cudaEventDestroy(ev_start));
        cudaErrorCheck(cudaEventDestroy(ev_stop));

        unsigned long long h_new_size = 0ull;
        if (!pre_fallback) {
            cudaErrorCheck(cudaMemcpy(&h_new_size, snapshot.d_new_res_size, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        }
        const double layer_host_ms = elapsed_ms_since(layer_host_start);

        const bool fallback = pre_fallback || (allow_fallback && (!final_layer) && kernel_limit > 0ull &&
                              (h_new_size >= kernel_limit));
        double dfs_ms_double = 0.0;
        unsigned long long final_size = h_new_size;

        const bool use_neug_requested = old_depth < cap_depth(qi);
        const char *layer_reason = has_compact
            ? "compact candidate scoring active"
            : (use_neug_requested ? "compact candidate scoring unavailable" : "neugn_depth reached");
        {
            std::lock_guard<std::mutex> lk(print_mu);
            print_mq_single_style_layer_log(
                display_qid(qi), rt.path,
                static_cast<uint32_t>(old_depth),
                static_cast<uint32_t>(next_u),
                static_cast<uint32_t>(old_depth),
                static_cast<uint32_t>(target_depth),
                neug_depth,
                use_neug_requested,
                has_compact,
                layer_reason,
                h_new_size,
                layer_host_ms,
                static_cast<double>(kernel_ms),
                fallback);
            if (fallback) {
                std::cout << "[MQ q=" << display_qid(qi) << " file=" << rt.path
                          << "] Layer expansion reached memory limit; combine remaining query vertices with original EGSM join."
                          << std::endl;
            }
        }

        if (fallback) {
            std::cout << "[MQ fallback] q=" << display_qid(qi)
                      << " phase=" << phase
                      << " depth=" << static_cast<uint32_t>(old_depth)
                      << " attempted_target_depth=" << static_cast<uint32_t>(target_depth)
                      << " old_rows=" << snapshot.res_size
                      << " materialized_rows=" << h_new_size
                      << " kernel_limit=" << kernel_limit
                      << " reason=" << (pre_fallback ? "pre_materialization_capacity_guard" : "materialization_limit")
                      << " -> context DFS completion" << std::endl;

            const unsigned long long final_limit = find_first ? 1ull : std::max<unsigned long long>(1ull, qpool_snapshot.limit_for_depth(static_cast<uint8_t>(rt.num_vq)));
            const bool fallback_chunk_stop = find_first;
            const unsigned long long fallback_batch_rows = fallback_chunk_stop
                ? std::max<unsigned long long>(1ull, priority_opts.batch_rows)
                : snapshot.res_size;
            const unsigned long long fallback_row_stride = std::max<unsigned long long>(1ull, static_cast<unsigned long long>(old_depth));
            uint32_t fallback_found_flag_host = 0u;
            bool fallback_found = false;
            unsigned long long fallback_rows_processed = 0ull;
            unsigned long long fallback_batches = 0ull;
            unsigned long long fallback_found_row_begin = 0ull;
            unsigned long long fallback_found_rows = 0ull;

            if (snapshot.d_find_first_flag) {
                cudaErrorCheck(cudaMemsetAsync(snapshot.d_find_first_flag, 0u, sizeof(uint32_t), stream));
            }

            NvtxScope nvtx_dfs_scope(make_nvtx_dfs_name(phase, rt.global_id, rt.path, old_depth, rt.num_vq, snapshot.res_size, final_limit));
            std::cout << "[MQ fallback chunk DFS] q=" << display_qid(qi)
                      << " phase=" << phase
                      << " old_depth=" << static_cast<uint32_t>(old_depth)
                      << " target_depth=" << rt.num_vq
                      << " prefix_rows=" << snapshot.res_size
                      << " batch_rows=" << fallback_batch_rows
                      << " chunk_stop=" << (fallback_chunk_stop ? "true" : "false")
                      << std::endl;

            for (unsigned long long row_begin = 0ull;
                 row_begin < snapshot.res_size && (!fallback_chunk_stop || !fallback_found);
                 row_begin += fallback_batch_rows) {
                const unsigned long long rows = std::min<unsigned long long>(fallback_batch_rows, snapshot.res_size - row_begin);
                const PoolElem chunk_res = static_cast<PoolElem>(snapshot.res + row_begin * fallback_row_stride);
                cudaEvent_t dfs_start = nullptr;
                cudaEvent_t dfs_stop = nullptr;
                cudaErrorCheck(cudaEventCreate(&dfs_start));
                cudaErrorCheck(cudaEventCreate(&dfs_stop));
                cudaErrorCheck(cudaMemsetAsync(snapshot.d_new_res_size, 0u, sizeof(unsigned long long), stream));

                NvtxScope nvtx_dfs_batch_scope("fallback_dfs_chunk:q=" + std::to_string(display_qid(qi)) +
                                               ":row_begin=" + std::to_string(row_begin) +
                                               ":rows=" + std::to_string(rows));
                cudaErrorCheck(cudaEventRecord(dfs_start, stream));
                egsm_fusion::PostJoinChunk fallback_chunk;
                fallback_chunk.batch_id = 0;
                fallback_chunk.query_id = display_qid(qi);
                fallback_chunk.group_id = 0;
                fallback_chunk.depth_begin = old_depth;
                fallback_chunk.row_begin = 0ull;
                fallback_chunk.row_end = rows;
                fallback_chunk.next_row = 0ull;
                egsm_fusion::launch_post_join_chunk_ctx(
                    rt.d_ctx, chunk_res,
                    new_res, final_limit, snapshot.d_new_res_size,
                    snapshot.order, UINT8_MAX, UINT8_MAX,
                    static_cast<uint8_t>(rt.num_vq), find_first ? true : false,
                    snapshot.d_pending_count, snapshot.d_lb_triggered,
                    find_first, find_first, snapshot.d_find_first_flag, snapshot.d_fms_counter,
                    nullptr, neug_model.vocab_size(), false, false, fallback_chunk, stream);
                cudaErrorCheck(cudaEventRecord(dfs_stop, stream));
                cudaErrorCheck(cudaStreamSynchronize(stream));

                float dfs_ms = 0.0f;
                cudaErrorCheck(cudaEventElapsedTime(&dfs_ms, dfs_start, dfs_stop));
                cudaErrorCheck(cudaEventDestroy(dfs_start));
                cudaErrorCheck(cudaEventDestroy(dfs_stop));
                dfs_ms_double += static_cast<double>(dfs_ms);
                ++fallback_batches;
                fallback_rows_processed += rows;
                cudaErrorCheck(cudaMemcpy(&final_size, snapshot.d_new_res_size, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
                if (snapshot.d_find_first_flag) {
                    cudaErrorCheck(cudaMemcpy(&fallback_found_flag_host, snapshot.d_find_first_flag, sizeof(uint32_t), cudaMemcpyDeviceToHost));
                }
                fallback_found = fallback_chunk_stop && ((final_size > 0ull) || (fallback_found_flag_host != 0u));
                if (fallback_found) {
                    fallback_found_row_begin = row_begin;
                    fallback_found_rows = rows;
                    if (final_size == 0ull) final_size = 1ull;
                }

                if (fallback_chunk_stop) {
                    std::cout << "[MQ fallback chunk done] q=" << display_qid(qi)
                              << " row_begin=" << row_begin
                              << " rows=" << rows
                              << " partial_results=" << (fallback_found ? 1ull : 0ull)
                              << " found_flag=" << static_cast<unsigned int>(fallback_found_flag_host)
                              << " early_stop=" << (fallback_found ? "true" : "false")
                              << " dfs_kernel_ms=" << std::fixed << std::setprecision(3) << static_cast<double>(dfs_ms)
                              << std::endl;
                }
            }

            if (fallback_chunk_stop && !fallback_found) {
                final_size = 0ull;
            }
            {
                std::lock_guard<std::mutex> lk(print_mu);
                std::cout << "[MQ q=" << display_qid(qi) << " file=" << rt.path
                          << "] Finish original EGSM remaining join, time (ms): "
                          << std::fixed << std::setprecision(3) << dfs_ms_double
                          << "(host), " << std::fixed << std::setprecision(3) << dfs_ms_double
                          << "(kernel)"
                          << " | chunk_stop=" << (fallback_chunk_stop ? "true" : "false")
                          << " | rows_processed=" << fallback_rows_processed
                          << " | batches=" << fallback_batches
                          << " | found_chunk_begin=" << (fallback_found ? fallback_found_row_begin : 0ull)
                          << " | found_chunk_rows=" << (fallback_found ? fallback_found_rows : 0ull)
                          << std::endl;
            }
        }

        {
            std::lock_guard<std::mutex> lk(stat_mu);
            join_kernel_total_ms += static_cast<double>(kernel_ms);
            join_host_ms += layer_host_ms;
            if (fallback) {
                dfs_total_ms += dfs_ms_double;
                ++fallback_count;
            }
        }

        bool still_needs_post = false;
        {
            std::lock_guard<std::mutex> lk(state_mu);
            QueryState& st = states[static_cast<size_t>(qi)];
            QueryFixedPool& qp = q_pools[static_cast<size_t>(qi)];
            qp.flip();
            st.res = new_res;
            st.neugn_ready = false;
            st.pending_neugn = false;
            st.pending_join = false;
            if (st.pending_has_compact) {
                releaseNeuGNCompactCandidateScores(st.pending_compact);
                st.pending_has_compact = false;
            }

            if (fallback) {
                st.dfs_fallback = true;
                st.fallback_depth = old_depth;
                st.res_size = (find_first && final_size > 0ull) ? 1ull : final_size;
                st.mapped_depth = static_cast<uint8_t>(rt.num_vq);
                st.active = false;
                st.found_first = find_first && final_size > 0ull;
            } else {
                st.res_size = final_size;
                st.mapped_depth = target_depth;
                st.order.u[old_depth] = next_u;
                if (final_size == 0ull) st.active = false;
                if (find_first && st.mapped_depth >= rt.num_vq && final_size > 0ull) {
                    st.found_first = true;
                    st.active = false;
                    st.res_size = 1ull;
                }
            }
            if (find_first && st.d_fms_counter) {
                cudaErrorCheck(cudaMemcpy(&st.fms, st.d_fms_counter, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
            }
            still_needs_post = st.active && st.res_size > 0ull &&
                               st.mapped_depth >= cap_depth(qi) &&
                               st.mapped_depth < rt.num_vq;
        }

        std::cout << (fallback ? "[MQ dfs done]" : "[MQ join done]")
                  << " q=" << display_qid(qi)
                  << " phase=" << phase
                  << " depth=" << (fallback ? rt.num_vq : static_cast<uint32_t>(target_depth))
                  << " partial_results=" << ((find_first && final_size > 0ull) ? 1ull : final_size)
                  << " join_kernel_ms=" << std::fixed << std::setprecision(3) << static_cast<double>(kernel_ms)
                  << (fallback ? (std::string(" dfs_kernel_ms=") + std::to_string(dfs_ms_double)) : std::string(""))
                  << std::endl;
        return still_needs_post;
    };


    auto run_priority_completion_ctx = [&](int qi,
                                           const char *phase,
                                           cudaStream_t stream) -> bool {
        QueryRuntime& rt = *runtimes[static_cast<size_t>(qi)];
        QueryState snapshot;
        QueryFixedPool qpool_snapshot;
        uint8_t old_depth = 0u;
        {
            std::lock_guard<std::mutex> lk(state_mu);
            QueryState& st = states[static_cast<size_t>(qi)];
            if (!st.active || st.res_size == 0ull || st.mapped_depth >= rt.num_vq) {
                return false;
            }
            snapshot = st;
            qpool_snapshot = q_pools[static_cast<size_t>(qi)];
            old_depth = snapshot.mapped_depth;
        }

        if (!priority_opts.enabled || !find_first || old_depth == 0u || old_depth >= rt.num_vq || old_depth < cap_depth(qi)) {
            return run_join_layer_ctx(qi, phase, false, nullptr, stream, true);
        }

        const auto completion_host_start = Clock::now();
        const unsigned long long batch_rows = std::max<unsigned long long>(1ull, priority_opts.batch_rows);
        const PoolElem new_res = qpool_snapshot.next();
        const unsigned long long final_limit = 1ull;
        unsigned long long final_size = 0ull;
        uint32_t found_flag_host = 0u;
        bool completion_found = false;
        unsigned long long rows_processed = 0ull;
        double dfs_ms_sum = 0.0;
        unsigned long long launched_batches = 0ull;
        unsigned long long found_row_begin = 0ull;
        unsigned long long found_rows = 0ull;

        if (snapshot.d_find_first_flag) {
            cudaErrorCheck(cudaMemsetAsync(snapshot.d_find_first_flag, 0u, sizeof(uint32_t), stream));
        }

        NvtxScope nvtx_pc_scope("priority_completion:q=" + std::to_string(display_qid(qi)) +
                                ":old_depth=" + std::to_string(static_cast<uint32_t>(old_depth)) +
                                ":target_depth=" + std::to_string(static_cast<uint32_t>(rt.num_vq)) +
                                ":prefix_rows=" + std::to_string(snapshot.res_size) +
                                ":batch_rows=" + std::to_string(batch_rows));

        std::cout << "[MQ priority completion] launch q=" << display_qid(qi)
                  << " phase=" << phase
                  << " old_depth=" << static_cast<uint32_t>(old_depth)
                  << " target_depth=" << rt.num_vq
                  << " prefix_rows=" << snapshot.res_size
                  << " batch_rows=" << batch_rows
                  << std::endl;

        for (unsigned long long row_begin = 0ull;
             row_begin < snapshot.res_size && !completion_found;
             row_begin += batch_rows) {
            const unsigned long long rows = std::min<unsigned long long>(batch_rows, snapshot.res_size - row_begin);
            const PoolElem chunk_res = static_cast<PoolElem>(snapshot.res + row_begin * static_cast<unsigned long long>(old_depth));
            cudaEvent_t dfs_start = nullptr;
            cudaEvent_t dfs_stop = nullptr;
            cudaErrorCheck(cudaEventCreate(&dfs_start));
            cudaErrorCheck(cudaEventCreate(&dfs_stop));
            cudaErrorCheck(cudaMemsetAsync(snapshot.d_new_res_size, 0u, sizeof(unsigned long long), stream));

            NvtxScope nvtx_pc_batch_scope("priority_completion_batch:q=" + std::to_string(display_qid(qi)) +
                                          ":row_begin=" + std::to_string(row_begin) +
                                          ":rows=" + std::to_string(rows));
            cudaErrorCheck(cudaEventRecord(dfs_start, stream));
            egsm_fusion::PostJoinChunk completion_chunk;
            completion_chunk.batch_id = 0;
            completion_chunk.query_id = display_qid(qi);
            completion_chunk.group_id = 0;
            completion_chunk.depth_begin = old_depth;
            completion_chunk.row_begin = 0ull;
            completion_chunk.row_end = rows;
            completion_chunk.next_row = 0ull;
            egsm_fusion::launch_post_join_chunk_ctx(
                rt.d_ctx, chunk_res,
                new_res, final_limit, snapshot.d_new_res_size,
                snapshot.order, UINT8_MAX, UINT8_MAX,
                static_cast<uint8_t>(rt.num_vq), true,
                snapshot.d_pending_count, snapshot.d_lb_triggered,
                true, true, snapshot.d_find_first_flag, snapshot.d_fms_counter,
                nullptr, neug_model.vocab_size(), false, false, completion_chunk, stream);
            cudaErrorCheck(cudaEventRecord(dfs_stop, stream));
            cudaErrorCheck(cudaStreamSynchronize(stream));

            float dfs_ms = 0.0f;
            cudaErrorCheck(cudaEventElapsedTime(&dfs_ms, dfs_start, dfs_stop));
            cudaErrorCheck(cudaEventDestroy(dfs_start));
            cudaErrorCheck(cudaEventDestroy(dfs_stop));
            dfs_ms_sum += static_cast<double>(dfs_ms);
            ++launched_batches;
            rows_processed += rows;
            cudaErrorCheck(cudaMemcpy(&final_size, snapshot.d_new_res_size, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
            if (snapshot.d_find_first_flag) {
                cudaErrorCheck(cudaMemcpy(&found_flag_host, snapshot.d_find_first_flag, sizeof(uint32_t), cudaMemcpyDeviceToHost));
            }
            completion_found = (final_size > 0ull) || (found_flag_host != 0u);
            if (completion_found) {
                found_row_begin = row_begin;
                found_rows = rows;
                if (final_size == 0ull) final_size = 1ull;
            }

            std::cout << "[MQ priority completion batch done] q=" << display_qid(qi)
                      << " row_begin=" << row_begin
                      << " rows=" << rows
                      << " partial_results=" << (completion_found ? 1ull : 0ull)
                      << " found_flag=" << static_cast<unsigned int>(found_flag_host)
                      << " early_stop=" << (completion_found ? "true" : "false")
                      << " dfs_kernel_ms=" << std::fixed << std::setprecision(3) << static_cast<double>(dfs_ms)
                      << std::endl;
        }

        {
            std::lock_guard<std::mutex> lk(stat_mu);
            dfs_total_ms += dfs_ms_sum;
            ++priority_completion_count;
        }

        {
            std::lock_guard<std::mutex> lk(state_mu);
            QueryState& st = states[static_cast<size_t>(qi)];
            QueryFixedPool& qp = q_pools[static_cast<size_t>(qi)];
            qp.flip();
            st.res = new_res;
            st.neugn_ready = false;
            st.pending_neugn = false;
            st.pending_join = false;
            if (st.pending_has_compact) {
                releaseNeuGNCompactCandidateScores(st.pending_compact);
                st.pending_has_compact = false;
            }
            st.dfs_fallback = true;
            st.fallback_depth = old_depth;
            st.res_size = completion_found ? 1ull : 0ull;
            st.mapped_depth = static_cast<uint8_t>(rt.num_vq);
            st.active = false;
            st.found_first = completion_found;
            if (st.d_fms_counter) {
                cudaErrorCheck(cudaMemcpy(&st.fms, st.d_fms_counter, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
            }
        }

        const double completion_host_ms = elapsed_ms_since(completion_host_start);
        std::cout << "[MQ priority completion done] q=" << display_qid(qi)
                  << " phase=" << phase
                  << " old_depth=" << static_cast<uint32_t>(old_depth)
                  << " target_depth=" << rt.num_vq
                  << " prefix_rows=" << snapshot.res_size
                  << " rows_processed=" << rows_processed
                  << " batches=" << launched_batches
                  << " matches=" << (completion_found ? 1ull : 0ull)
                  << " found_chunk_begin=" << (completion_found ? found_row_begin : 0ull)
                  << " found_chunk_rows=" << (completion_found ? found_rows : 0ull)
                  << " host_ms=" << std::fixed << std::setprecision(3) << completion_host_ms
                  << " dfs_kernel_ms=" << std::fixed << std::setprecision(3) << dfs_ms_sum
                  << std::endl;
        return false;
    };

    auto build_prefix_compact_snapshot = [&](int qi,
                                             PoolElem& res,
                                             unsigned long long& res_size,
                                             uint8_t& mapped_depth,
                                             uint8_t& next_u,
                                             uint8_t& next_u_min_off,
                                             InitialOrder& order) -> bool {
        std::lock_guard<std::mutex> lk(state_mu);
        QueryRuntime& rt = *runtimes[static_cast<size_t>(qi)];
        QueryState& st = states[static_cast<size_t>(qi)];
        if (!st.active || st.res_size == 0ull || st.mapped_depth >= cap_depth(qi) || st.mapped_depth >= rt.num_vq) {
            return false;
        }
        res = st.res;
        res_size = st.res_size;
        mapped_depth = st.mapped_depth;
        next_u = choose_layer_next_u_ctx(rt, st.order, mapped_depth);
        next_u_min_off = select_min_off_ctx(rt, next_u, st.order, mapped_depth);
        warn_if_weak_layer_choice_ctx(rt, display_qid(qi), "prefix-producer", next_u, st.order, mapped_depth);
        order = st.order;
        return true;
    };

    auto producer_worker = [&]() {
        NvtxScope nvtx_worker_scope("worker:producer");
        cudaErrorCheck(cudaSetDevice(current_device));
        for (int qi = 0; qi < qn && !worker_error.load(); ++qi) {
            NvtxScope nvtx_query_prefix_scope("producer_prefix:q=" + std::to_string(display_qid(qi)));
            std::cout << "[Producer] begin prefix q=" << display_qid(qi)
                      << " cap_depth=" << static_cast<uint32_t>(cap_depth(qi)) << std::endl;
            while (!worker_error.load() && needs_prefix(qi)) {
                QueryRuntime& rt = *runtimes[static_cast<size_t>(qi)];
                PoolElem res = 0ull;
                unsigned long long res_size = 0ull;
                uint8_t mapped_depth = 0u;
                uint8_t next_u = UINT8_MAX;
                uint8_t next_u_min_off = UINT8_MAX;
                InitialOrder order{};
                std::memset(&order, UINT8_MAX, sizeof(uint8_t) * MAX_VCOUNT);
                if (!build_prefix_compact_snapshot(qi, res, res_size, mapped_depth, next_u, next_u_min_off, order)) break;

                NeuGNCompactCandidateScores compact{};
                double t_ms = 0.0, b_ms = 0.0, i_ms = 0.0, g_ms = 0.0;

                prefix_pressure_host.fetch_add(1u, std::memory_order_acq_rel);

                const bool use_compact = build_compact_scores_ctx(
                    rt, order, res, res_size, mapped_depth,
                    next_u, next_u_min_off, neug_model, compact,
                    t_ms, b_ms, i_ms, g_ms, deferred_free, neug_stream);
                {
                    std::lock_guard<std::mutex> lk(stat_mu);
                    neugn_total_ms += t_ms;
                    neugn_build_ms += b_ms;
                    neugn_infer_ms += i_ms;
                    neugn_gather_ms += g_ms;
                }
                std::cout << "[Producer] NeuGN done q=" << display_qid(qi)
                          << " old_depth=" << static_cast<uint32_t>(mapped_depth)
                          << " target_depth=" << static_cast<uint32_t>(mapped_depth + 1u)
                          << " use_neug_actual=" << (use_compact ? "true" : "false")
                          << " total_ms=" << std::fixed << std::setprecision(3) << t_ms
                          << std::endl;

                run_join_layer_ctx(qi, "prefix-producer", use_compact, use_compact ? &compact : nullptr,
                                   prefix_join_stream, true);
                if (use_compact) deferred_free.add_compact(compact);

                prefix_pressure_host.fetch_sub(1u, std::memory_order_acq_rel);
            }
            if (needs_post(qi)) {
                std::cout << "[Producer] prefix complete q=" << display_qid(qi)
                          << " -> enqueue post consumer" << std::endl;
                post_ready_q.push(qi);
            } else {
                std::cout << "[Producer] finish q=" << display_qid(qi)
                          << " without post enqueue" << std::endl;
            }
        }
        producer_done.store(true);
        std::cout << "[Producer] done: no more prefix work" << std::endl;
    };

    auto consumer_worker = [&]() {
        NvtxScope nvtx_worker_scope("worker:consumer");
        cudaErrorCheck(cudaSetDevice(current_device));
        while (!worker_error.load()) {
            if (producer_done.load() && all_done()) break;
            int qi = -1;
            if (!post_ready_q.wait_pop_for(qi, 100)) continue;
            if (qi < 0 || qi >= qn) continue;
            if (!needs_post(qi)) continue;
            NvtxScope nvtx_post_step_scope("consumer_post_step:q=" + std::to_string(display_qid(qi)));
            const bool requeue = (priority_opts.enabled && find_first)
                ? run_priority_completion_ctx(qi, "post-consumer", post_join_stream)
                : run_join_layer_ctx(qi, "post-consumer", false, nullptr, post_join_stream, true);
            if (requeue) {
                // Round-robin post scheduling: each consumer iteration advances
                // one layer for one prefix-complete query.  If that layer
                // materializes too many partial matches, run_join_layer_ctx has
                // already switched this query to DFS completion and returns false.
                post_ready_q.push(qi);
            }
        }
        std::cout << "[Consumer] done: all prefix-complete post work finished" << std::endl;
    };

    std::thread producer_thread(producer_worker);
    std::thread consumer_thread(consumer_worker);
    producer_thread.join();
    consumer_thread.join();

    unsigned long long matches_total = 0ull;
    unsigned long long fms_total = 0ull;
    for (auto& st : states) {
        matches_total += st.res_size;
        fms_total += st.fms;
    }

    const double wall_ms = elapsed_ms_since(total_start);
    if (out_stats) {
        out_stats->wall_ms = wall_ms;
        out_stats->join_kernel_ms = join_kernel_total_ms;
        out_stats->dfs_ms = dfs_total_ms;
        out_stats->neugn_total_ms = neugn_total_ms;
        out_stats->neugn_build_ms = neugn_build_ms;
        out_stats->neugn_infer_ms = neugn_infer_ms;
        out_stats->neugn_gather_ms = neugn_gather_ms;
        out_stats->runtime_load_ms = runtime_load_ms;
        out_stats->prepared_wait_ms = prepared_wait_ms;
        out_stats->slot_refill_wall_ms = slot_refill_wall_ms;
        out_stats->seed_wall_ms = seed_wall_ms;
        out_stats->join_host_ms = join_host_ms;
        out_stats->post_host_ms = post_host_ms;
        out_stats->producer_wall_ms = producer_wall_ms;
        out_stats->consumer_wall_ms = consumer_wall_ms;
        out_stats->producer_wait_ms = producer_wait_ms;
        out_stats->consumer_wait_ms = consumer_wait_ms;
        out_stats->deferred_free_ms = deferred_free_ms;
        out_stats->fallback_count = fallback_count;
        out_stats->priority_completion_count = priority_completion_count;
        out_stats->matches_total = matches_total;
        out_stats->fms_total = fms_total;
        out_stats->query_instances = static_cast<unsigned long long>(qn);
    }

    std::cout << "\n[MQ realctx summary]\n";
    std::cout << "Complete heterogeneous multi-query total time (ms): " << std::fixed << std::setprecision(3) << wall_ms << "\n";
    std::cout << "Join layer kernel time summed (ms): " << join_kernel_total_ms << "\n";
    std::cout << "DFS completion kernel time summed (ms): " << dfs_total_ms << "\n";
    std::cout << "Fallback count: " << fallback_count << "\n";
    std::cout << "Priority completion count: " << priority_completion_count << "\n";
    std::cout << "NeuGN total time summed (ms): " << neugn_total_ms << "\n";
    std::cout << "  NeuGN input build time summed (ms): " << neugn_build_ms << "\n";
    std::cout << "  NeuGN model inference GPU time summed (ms): " << neugn_infer_ms << "\n";
    std::cout << "  NeuGN compact score gather GPU time summed (ms): " << neugn_gather_ms << "\n";
    std::cout << "# Query instances: " << qn << "\n";
    std::cout << "# Matches total: " << matches_total << "\n";
    std::cout << "FMS total: " << fms_total << "\n";

    if (deferred_free.size() > 0) {
        std::cout << "[MQ deferred free] releasing " << deferred_free.size()
                  << " CUDA allocations after pipeline window" << std::endl;
        {
            cudaError_t sync_err = cudaDeviceSynchronize();
            if (sync_err != cudaSuccess) {
                std::cerr << "[MQ deferred free] final device sync reported: "
                          << cudaGetErrorString(sync_err) << std::endl;
                cudaClearLastErrorQuietly();
            }
        }
        deferred_free.release_all();
    }
    for (auto& st : states) st.release();
    cudaErrorCheck(cudaStreamDestroy(neug_stream));
    cudaErrorCheck(cudaStreamDestroy(prefix_join_stream));
    cudaErrorCheck(cudaStreamDestroy(post_join_stream));
    return !worker_error.load();
}

static bool prepare_one_query_host(
    const std::string& query_path,
    const Graph& cached_data_graph,
    int global_id,
    std::unique_ptr<PreparedHostQuery>& out
) {
    auto prepared = std::make_unique<PreparedHostQuery>();
    prepared->global_id = global_id;
    prepared->path = query_path;
    const auto start = Clock::now();
    try {
        std::unordered_map<uint32_t, uint32_t> label_map;
        prepared->query_graph = std::make_unique<Graph>(query_path, label_map);
        prepared->data_graph = std::make_unique<Graph>(cached_data_graph, label_map);
        prepared->cpu_preload_ms = elapsed_ms_since(start);
        out = std::move(prepared);
        return true;
    } catch (const std::exception& e) {
        std::cerr << "[realctx async preload] failed q=" << global_id
                  << " file=" << query_path
                  << " reason=" << e.what() << "\n";
    }
    return false;
}

static bool load_one_query_runtime_from_prepared(
    std::unique_ptr<PreparedHostQuery> prepared,
    const std::string& method,
    bool filtering_3rd,
    uint32_t filtering_order_start_v,
    NeuGNCudaModel& model,
    const GraphGPU& cached_data_gpu,
    MQDeviceQueryContext *slot_d_ctx,
    std::unique_ptr<QueryRuntime>& out
) {
    if (!prepared || !prepared->query_graph || !prepared->data_graph) return false;

    // This function calls copyGraphMeta(), copyTries() and
    // HashedTrieManager::Filter().  Those paths rely on global CUDA constant
    // symbols, so concurrent slot refill can corrupt the device view of the
    // currently filtered query.  Serialize the entire GPU-side runtime load.
    std::lock_guard<std::recursive_mutex> runtime_load_lk(runtime_load_filter_mutex());

    auto rt = std::make_unique<QueryRuntime>();
    rt->global_id = prepared->global_id;
    rt->path = prepared->path;
    rt->query_graph = std::move(prepared->query_graph);
    rt->data_graph = std::move(prepared->data_graph);

    std::unique_ptr<GraphGPU> query_gpu;
    std::unique_ptr<GraphGPU> data_gpu;

    try {
        query_gpu = std::make_unique<GraphGPU>(*rt->query_graph);
        data_gpu = std::make_unique<GraphGPU>(*rt->data_graph, cached_data_gpu);
        rt->utils.Set(*rt->query_graph);
        copyGraphMetaNoDeviceSync(*rt->query_graph, *rt->data_graph, rt->utils);

        rt->manager = std::make_unique<HashedTrieManager>(*rt->query_graph, *query_gpu, *data_gpu, rt->tries);
        copyTries(rt->tries);
        rt->manager->Filter(rt->tries, filtering_3rd, filtering_order_start_v);
        rt->manager->Deallocate();
        query_gpu->Deallocate();
        data_gpu->Deallocate();
        query_gpu.reset();
        data_gpu.reset();

        rt->plan = std::make_unique<Plan>(*rt->query_graph, rt->manager->h_compacted_vs_sizes_, method);
        std::memset(&rt->plan_order, UINT8_MAX, sizeof(uint8_t) * MAX_VCOUNT);
        for (uint8_t g = 0; g < rt->plan->mask_size_; ++g) rt->plan->AddGroup(g, rt->plan_order);

        std::string reason;
        if (!isNeuGNCompatibleWithCurrentQuery(*rt->manager, model, reason)) {
            std::cerr << "[realctx load] NeuGN incompatible: " << rt->path << " | reason=" << reason << "\n";
            rt->release();
            return false;
        }

        rt->num_vq = rt->query_graph->vcount_;
        rt->num_vd = rt->data_graph->vcount_;
        rt->skip_neugn_by_shape = shouldSkipNeuGNForQueryShape(rt->query_graph->vcount_, rt->query_graph->ecount_);
        if (rt->skip_neugn_by_shape) {
            std::cout << "[NeuGN shape policy skip] q=" << rt->global_id
                      << " vertices=" << rt->query_graph->vcount_
                      << " edges=" << rt->query_graph->ecount_
                      << " max_vertices=" << g_neugn_shape_skip_max_vertices
                      << " max_edges=" << g_neugn_shape_skip_max_edges
                      << " action=direct-join-post-chunks"
                      << std::endl;
        }
        rt->h_ctx.plan = *rt->plan;
        rt->h_ctx.tries = rt->tries;
        rt->h_ctx.utils = rt->utils;
        rt->h_ctx.num_vq = rt->query_graph->vcount_;
        rt->h_ctx.num_eq = rt->query_graph->ecount_;
        rt->h_ctx.num_lq = rt->query_graph->lcount_;
        rt->h_ctx.num_vd = rt->data_graph->vcount_;
        rt->h_ctx.max_l_freq = rt->data_graph->lfreq_max_;
        std::memset(rt->h_ctx.order_offs, 0, sizeof(rt->h_ctx.order_offs));
        std::memcpy(rt->h_ctx.order_offs, rt->query_graph->offsets_, sizeof(uint32_t) * (rt->query_graph->vcount_ + 1));

        if (slot_d_ctx) {
            rt->d_ctx = slot_d_ctx;
            rt->owns_d_ctx = false;
        } else {
            rt->owns_d_ctx = true;
            cudaErrorThrow(cudaMalloc(&rt->d_ctx, sizeof(MQDeviceQueryContext)));
        }
        cudaErrorThrow(cudaMemcpy(rt->d_ctx, &rt->h_ctx, sizeof(MQDeviceQueryContext), cudaMemcpyHostToDevice));

        // Keep the constant-symbol critical section until every kernel/API issued
        // during runtime construction has completed.  This prevents the next slot
        // from overwriting `tries` or graph metadata while semiJoin is still using
        // them.
        cudaErrorThrow(cudaDeviceSynchronize());

        out = std::move(rt);
        return true;
    } catch (const std::exception& e) {
        std::cerr << "[realctx load] failed q=" << rt->global_id
                  << " file=" << rt->path
                  << " reason=" << e.what() << "\n";
        if (query_gpu) query_gpu->Deallocate();
        if (data_gpu) data_gpu->Deallocate();
        if (rt) rt->release();
        cudaClearLastErrorQuietly();
        out.reset();
        return false;
    }
}


static bool load_one_query_runtime(
    const std::string& query_path,
    const Graph& cached_data_graph,
    const GraphGPU& cached_data_gpu,
    int global_id,
    const std::string& method,
    bool filtering_3rd,
    uint32_t filtering_order_start_v,
    NeuGNCudaModel& model,
    std::unique_ptr<QueryRuntime>& out
) {
    std::unique_ptr<PreparedHostQuery> prepared;
    if (!prepare_one_query_host(query_path, cached_data_graph, global_id, prepared)) return false;
    return load_one_query_runtime_from_prepared(
        std::move(prepared), method, filtering_3rd, filtering_order_start_v,
        model, cached_data_gpu, nullptr, out);
}


static bool run_realctx_streaming_pipeline(
    const std::vector<std::string>& qfiles,
    const Graph& cached_data_graph,
    const GraphGPU& cached_data_gpu,
    const std::string& method,
    bool filtering_3rd,
    uint32_t filtering_order_start_v,
    MemPool& pool,
    NeuGNCudaModel& neug_model,
    int neug_depth,
    bool find_first,
    size_t active_slot_count,
    size_t per_slot_pool_cap,
    const PostOverlapJoinOptions& overlap_opts,
    const PriorityCompletionOptions& priority_opts,
    const DeferredFreeBatchOptions& deferred_free_opts,
    bool batch_neugn,
    bool layer_post_join,
    bool async_preload,
    size_t async_preload_buffer,
    size_t async_preload_threads,
    PipelineStats* out_stats
) {
    const size_t total_queries = qfiles.size();
    const int qn = static_cast<int>(active_slot_count);
    if (total_queries == 0 || qn <= 0) return false;

    const auto total_start = Clock::now();
    NvtxScope nvtx_pipeline_scope("mq_realctx_streaming_resource_overlap:queries=" + std::to_string(total_queries) +
                                  ":slots=" + std::to_string(qn));
    cudaErrorCheck(cudaMemcpyToSymbol(C_MEMPOOL, &pool, sizeof(MemPool)));

    std::vector<std::unique_ptr<QueryRuntime>> runtimes(static_cast<size_t>(qn));
    std::vector<QueryState> states(static_cast<size_t>(qn));
    std::vector<QueryFixedPool> q_pools(static_cast<size_t>(qn));
    std::vector<bool> slot_occupied(static_cast<size_t>(qn), false);
    for (int i = 0; i < qn; ++i) {
        states[static_cast<size_t>(i)].id = i;
        q_pools[static_cast<size_t>(i)] = QueryFixedPool(static_cast<size_t>(i) * per_slot_pool_cap, per_slot_pool_cap);
    }

    cudaStream_t neug_stream = nullptr;
    cudaStream_t prefix_join_stream = nullptr;
    cudaStream_t post_join_stream = nullptr;
    int least_stream_priority = 0;
    int greatest_stream_priority = 0;
    cudaErrorCheck(cudaDeviceGetStreamPriorityRange(&least_stream_priority, &greatest_stream_priority));
    cudaErrorCheck(cudaStreamCreateWithPriority(&neug_stream, cudaStreamNonBlocking, greatest_stream_priority));
    cudaErrorCheck(cudaStreamCreateWithPriority(&prefix_join_stream, cudaStreamNonBlocking, least_stream_priority));
    cudaErrorCheck(cudaStreamCreateWithPriority(&post_join_stream, cudaStreamNonBlocking, least_stream_priority));

    cudaStream_t post_abort_stream = nullptr;
    uint32_t *h_post_chunk_abort_flag = nullptr;
    uint32_t *d_post_chunk_abort_flag = nullptr;
    bool post_chunk_abort_flag_mapped = false;
    if (overlap_opts.plain_timeout_ms > 0.0) {
        cudaErrorCheck(cudaStreamCreateWithFlags(&post_abort_stream, cudaStreamNonBlocking));
        cudaError_t host_alloc_err = cudaHostAlloc(
            reinterpret_cast<void**>(&h_post_chunk_abort_flag),
            sizeof(uint32_t),
            cudaHostAllocMapped);
        if (host_alloc_err == cudaSuccess) {
            *h_post_chunk_abort_flag = 0u;
            cudaError_t map_err = cudaHostGetDevicePointer(
                reinterpret_cast<void**>(&d_post_chunk_abort_flag),
                h_post_chunk_abort_flag,
                0);
            if (map_err == cudaSuccess) {
                post_chunk_abort_flag_mapped = true;
            } else {
                cudaClearLastErrorQuietly();
                cudaErrorCheck(cudaFreeHost(h_post_chunk_abort_flag));
                h_post_chunk_abort_flag = nullptr;
                d_post_chunk_abort_flag = nullptr;
            }
        } else {
            cudaClearLastErrorQuietly();
        }
        if (d_post_chunk_abort_flag == nullptr) {
            cudaErrorCheck(cudaMalloc(&d_post_chunk_abort_flag, sizeof(uint32_t)));
            cudaErrorCheck(cudaMemsetAsync(d_post_chunk_abort_flag, 0, sizeof(uint32_t), post_abort_stream));
            cudaErrorCheck(cudaStreamSynchronize(post_abort_stream));
        }
    }

    double join_kernel_total_ms = 0.0;
    double dfs_total_ms = 0.0;
    double neugn_total_ms = 0.0;
    double neugn_build_ms = 0.0;
    double neugn_infer_ms = 0.0;
    double neugn_gather_ms = 0.0;
    double runtime_load_ms = 0.0;
    double prepared_wait_ms = 0.0;
    double slot_refill_wall_ms = 0.0;
    double seed_wall_ms = 0.0;
    double join_host_ms = 0.0;
    double post_host_ms = 0.0;
    double producer_wall_ms = 0.0;
    double consumer_wall_ms = 0.0;
    double producer_wait_ms = 0.0;
    double consumer_wait_ms = 0.0;
    double deferred_free_ms = 0.0;
    unsigned long long fallback_count = 0ull;
    unsigned long long priority_completion_count = 0ull;
    unsigned long long matches_total = 0ull;
    unsigned long long fms_total = 0ull;
    unsigned long long query_instances_done = 0ull;

    std::mutex state_mu;
    std::mutex stat_mu;
    std::mutex print_mu;
    std::mutex load_mu;
    BlockingQueue<int> prefix_ready_q;
    BlockingQueue<int> post_ready_q;
#ifdef EGSM_FUSION_TRUE_POST_JOIN_QUEUE
    BlockingQueue<FusionPostJoinQueueItem> fusion_post_chunk_q;
    adaptive_fusion::RuntimeModel adaptive_warp_model;
    // Number of post-join chunks that are still queued/not consumed for each slot.
    std::vector<unsigned long long> fusion_post_pending(static_cast<size_t>(qn), 0ull);
    // Number of post-join/fused chunks that have already been launched on a CUDA stream
    // and may still be touching this slot's runtime/context/pool.  A slot must not be
    // released/reused until this counter reaches zero.
    std::vector<unsigned long long> fusion_post_inflight(static_cast<size_t>(qn), 0ull);
    // A find-first chunk has found a match, so no new chunks for this query should be
    // launched.  The actual slot release is deferred until fusion_post_inflight == 0.
    std::vector<bool> fusion_post_found_pending_release(static_cast<size_t>(qn), false);

    // --layer post mode is also chunked.  All chunks of the same materialization
    // layer append into the same next pool buffer and share one d_new_res_size
    // counter.  The slot is committed to the next layer only after pending == 0
    // and inflight == 0.
    std::vector<bool> fusion_post_layer_overflow_pending(static_cast<size_t>(qn), false);
    std::vector<uint8_t> fusion_post_layer_depth(static_cast<size_t>(qn), 0u);
    std::vector<uint8_t> fusion_post_layer_target_depth(static_cast<size_t>(qn), 0u);
    std::vector<uint8_t> fusion_post_layer_next_u(static_cast<size_t>(qn), UINT8_MAX);
    std::vector<uint8_t> fusion_post_layer_next_u_min_off(static_cast<size_t>(qn), UINT8_MAX);
    std::vector<PoolElem> fusion_post_layer_new_res(static_cast<size_t>(qn), 0ull);
    std::vector<unsigned long long> fusion_post_layer_kernel_limit(static_cast<size_t>(qn), 0ull);
    std::vector<unsigned long long> fusion_post_layer_old_rows(static_cast<size_t>(qn), 0ull);
#endif
    std::atomic<bool> producer_done{false};
    std::atomic<bool> worker_error{false};
    std::atomic<unsigned long long> completed_queries{0ull};
    size_t next_query_index = 0;
    int current_device = 0;
    cudaErrorCheck(cudaGetDevice(&current_device));
    DeferredCudaFreeList deferred_free;
    std::mutex deferred_release_mu;
    std::atomic<uint32_t> prefix_pressure_host{0u};

    std::vector<SlotDeviceWorkspace> slot_workspaces(static_cast<size_t>(qn));
    for (int i = 0; i < qn; ++i) {
        slot_workspaces[static_cast<size_t>(i)].allocate(find_first);
    }

    std::unique_ptr<PreparedQueryQueue> prepared_queue;
    std::vector<std::thread> preload_threads;
    std::atomic<bool> preload_error{false};
    std::atomic<size_t> preload_next_index{0};
    std::atomic<size_t> preload_workers_remaining{0};
    if (async_preload) {
        prepared_queue = std::make_unique<PreparedQueryQueue>(std::max<size_t>(1u, async_preload_buffer));
        const size_t worker_count = std::max<size_t>(1u, std::min<size_t>(async_preload_threads, total_queries));
        preload_workers_remaining.store(worker_count, std::memory_order_release);
        preload_threads.reserve(worker_count);
        for (size_t worker_id = 0; worker_id < worker_count; ++worker_id) {
            preload_threads.emplace_back([&, worker_id]() {
                NvtxScope nvtx_preload_scope("worker:cpu-async-preload:" + std::to_string(worker_id));
                while (!worker_error.load(std::memory_order_acquire)) {
                    const size_t idx = preload_next_index.fetch_add(1u, std::memory_order_acq_rel);
                    if (idx >= total_queries) break;
                    std::unique_ptr<PreparedHostQuery> prepared;
                    if (!prepare_one_query_host(qfiles[idx], cached_data_graph, static_cast<int>(idx), prepared)) {
                        preload_error.store(true, std::memory_order_release);
                        worker_error.store(true, std::memory_order_release);
                        if (prepared_queue) prepared_queue->close();
                        break;
                    }
                    prepared_queue->push(std::move(prepared));
                }
                if (preload_workers_remaining.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
                    if (prepared_queue) prepared_queue->close();
                }
            });
        }
    }

    std::cout << "[MQ post resource-overlap join] enabled="
              << (overlap_opts.enabled ? "true" : "false")
              << " | min_rows=" << overlap_opts.min_rows
              << " | full_grid=true | launch_bounds_min_blocks=EGSM_MQ_POST_JOIN_OVERLAP_MIN_BLOCKS"
              << std::endl;
    std::cout << "[MQ priority completion] enabled="
              << (priority_opts.enabled ? "true" : "false")
              << " | batch_rows=" << priority_opts.batch_rows
              << " | mode=prefix-row-batched-dfs"
              << std::endl;
    std::cout << "[MQ batch NeuGN] enabled="
              << (batch_neugn ? "true" : "false")
              << " | default=false | flag=--batch-neugn"
              << std::endl;
    std::cout << "[MQ deferred free batch] enabled="
              << (deferred_free_opts.enabled ? "true" : "false")
              << " | alloc_threshold=" << deferred_free_opts.alloc_threshold
              << " | query_interval=" << deferred_free_opts.query_interval
              << std::endl;
    std::cout << "[MQ runtime load serialization] enabled=true"
              << " | scope=copyGraphMeta+copyTries+HashedTrieManager::Filter"
              << " | reason=global CUDA constant symbols"
              << std::endl;
    std::cout << "[MQ realctx] producer-consumer overlap=on | scheduling=streaming-slot-reuse"
              << " | total_query_instances=" << total_queries
              << " | active_slots=" << qn
              << " | async_preload=" << (async_preload ? "on" : "off")
              << " | preload_buffer=" << async_preload_buffer
              << " | preload_threads=" << (async_preload ? async_preload_threads : 0u)
              << " | persistent_slot_workspace=on"
              << " | post_layer=" << (layer_post_join ? "on" : "off")
              << " | producer=prefix queue | consumer=post queue with immediate slot refill\n";

    auto display_qid = [&](int local_qi) -> int {
        if (local_qi < 0 || local_qi >= qn) return local_qi;
        if (!runtimes[static_cast<size_t>(local_qi)]) return local_qi;
        return runtimes[static_cast<size_t>(local_qi)]->global_id;
    };

    auto cap_depth = [&](int qi) -> uint8_t {
        if (qi < 0 || qi >= qn || !runtimes[static_cast<size_t>(qi)]) return 0u;
        const QueryRuntime& rt = *runtimes[static_cast<size_t>(qi)];
        if (rt.skip_neugn_by_shape) return 1u;
        return static_cast<uint8_t>(std::min<int>(std::max<int>(neug_depth, 1), static_cast<int>(rt.num_vq)));
    };

    auto maybe_release_deferred_free = [&](const char* reason, unsigned long long done_now, bool force) {
        if (!force && !deferred_free_opts.enabled) return;
        const size_t pending_before = deferred_free.size();
        if (pending_before == 0u) return;
        const bool threshold_due = deferred_free_opts.alloc_threshold > 0u &&
                                   pending_before >= deferred_free_opts.alloc_threshold;
        const bool interval_due = deferred_free_opts.query_interval > 0ull &&
                                  done_now > 0ull &&
                                  (done_now % deferred_free_opts.query_interval == 0ull);
        if (!force && !threshold_due && !interval_due) return;

        if (force) {
            std::unique_lock<std::mutex> release_lk(deferred_release_mu);
            const size_t pending_now = deferred_free.size();
            if (pending_now == 0u) return;
            {
                std::lock_guard<std::mutex> plk(print_mu);
                std::cout << "[MQ deferred free batch] begin reason=" << reason
                          << " completed=" << done_now << "/" << total_queries
                          << " pending=" << pending_now
                          << " force=true" << std::endl;
            }
            const auto free_start = Clock::now();
            const size_t released = deferred_free.release_all_synchronized();
            const double free_ms = elapsed_ms_since(free_start);
            {
                std::lock_guard<std::mutex> lk(stat_mu);
                deferred_free_ms += free_ms;
            }
            {
                std::lock_guard<std::mutex> plk(print_mu);
                std::cout << "[MQ deferred free batch] done reason=" << reason
                          << " released=" << released
                          << " remaining=" << deferred_free.size()
                          << " sync_free_ms=" << std::fixed << std::setprecision(3)
                          << free_ms << std::endl;
            }
            return;
        }

        if (!deferred_release_mu.try_lock()) return;
        std::unique_lock<std::mutex> release_lk(deferred_release_mu, std::adopt_lock);
        const size_t pending_now = deferred_free.size();
        const bool threshold_due_now = deferred_free_opts.alloc_threshold > 0u &&
                                       pending_now >= deferred_free_opts.alloc_threshold;
        const bool interval_due_now = deferred_free_opts.query_interval > 0ull &&
                                      done_now > 0ull &&
                                      (done_now % deferred_free_opts.query_interval == 0ull);
        if (pending_now == 0u || (!threshold_due_now && !interval_due_now)) return;
        {
            std::lock_guard<std::mutex> plk(print_mu);
            std::cout << "[MQ deferred free batch] begin reason=" << reason
                      << " completed=" << done_now << "/" << total_queries
                      << " pending=" << pending_now
                      << " threshold_due=" << (threshold_due_now ? "true" : "false")
                      << " interval_due=" << (interval_due_now ? "true" : "false")
                      << std::endl;
        }
        const auto free_start = Clock::now();
        const size_t released = deferred_free.release_all_synchronized();
        const double free_ms = elapsed_ms_since(free_start);
        {
            std::lock_guard<std::mutex> lk(stat_mu);
            deferred_free_ms += free_ms;
        }
        {
            std::lock_guard<std::mutex> plk(print_mu);
            std::cout << "[MQ deferred free batch] done reason=" << reason
                      << " released=" << released
                      << " remaining=" << deferred_free.size()
                      << " sync_free_ms=" << std::fixed << std::setprecision(3)
                      << free_ms << std::endl;
        }
    };

    auto query_done_locked = [&](int qi) -> bool {
        if (qi < 0 || qi >= qn || !slot_occupied[static_cast<size_t>(qi)] || !runtimes[static_cast<size_t>(qi)]) return true;
        const QueryState& st = states[static_cast<size_t>(qi)];
        return !(st.active && st.res_size > 0ull && st.mapped_depth < runtimes[static_cast<size_t>(qi)]->num_vq);
    };

    auto needs_prefix = [&](int qi) -> bool {
        std::lock_guard<std::mutex> lk(state_mu);
        if (qi < 0 || qi >= qn || !slot_occupied[static_cast<size_t>(qi)] || !runtimes[static_cast<size_t>(qi)]) return false;
        const QueryState& st = states[static_cast<size_t>(qi)];
        return st.active && st.res_size > 0ull &&
               st.mapped_depth < cap_depth(qi) &&
               st.mapped_depth < runtimes[static_cast<size_t>(qi)]->num_vq;
    };

    auto needs_post = [&](int qi) -> bool {
        std::lock_guard<std::mutex> lk(state_mu);
        if (qi < 0 || qi >= qn || !slot_occupied[static_cast<size_t>(qi)] || !runtimes[static_cast<size_t>(qi)]) return false;
        const QueryState& st = states[static_cast<size_t>(qi)];
        return st.active && st.res_size > 0ull &&
               st.mapped_depth >= cap_depth(qi) &&
               st.mapped_depth < runtimes[static_cast<size_t>(qi)]->num_vq;
    };

#ifdef EGSM_FUSION_TRUE_POST_JOIN_QUEUE
    auto enqueue_true_post_join_chunks = [&](int qi, const char* phase) -> bool {
        QueryRuntime* rt_ptr = nullptr;
        unsigned long long prefix_rows = 0ull;
        uint8_t old_depth = 0u;
        int global_qid = -1;
        {
            std::lock_guard<std::mutex> lk(state_mu);
            if (qi < 0 || qi >= qn || !slot_occupied[static_cast<size_t>(qi)] || !runtimes[static_cast<size_t>(qi)]) return false;
            QueryState& st = states[static_cast<size_t>(qi)];
            QueryRuntime& rt = *runtimes[static_cast<size_t>(qi)];
            if (!st.active || st.res_size == 0ull || st.mapped_depth < cap_depth(qi) || st.mapped_depth >= rt.num_vq) return false;
            rt_ptr = &rt;
            prefix_rows = st.res_size;
            old_depth = st.mapped_depth;
            global_qid = rt.global_id;
            fusion_post_pending[static_cast<size_t>(qi)] = 0ull;
            fusion_post_inflight[static_cast<size_t>(qi)] = 0ull;
            fusion_post_found_pending_release[static_cast<size_t>(qi)] = false;
            fusion_post_layer_overflow_pending[static_cast<size_t>(qi)] = false;
            fusion_post_layer_depth[static_cast<size_t>(qi)] = 0u;
            fusion_post_layer_target_depth[static_cast<size_t>(qi)] = 0u;
            fusion_post_layer_next_u[static_cast<size_t>(qi)] = UINT8_MAX;
            fusion_post_layer_next_u_min_off[static_cast<size_t>(qi)] = UINT8_MAX;
            fusion_post_layer_new_res[static_cast<size_t>(qi)] = 0ull;
            fusion_post_layer_kernel_limit[static_cast<size_t>(qi)] = 0ull;
            fusion_post_layer_old_rows[static_cast<size_t>(qi)] = 0ull;
        }

        const unsigned long long chunk_rows = std::max<unsigned long long>(1ull, priority_opts.batch_rows);
        std::vector<egsm_fusion::PostJoinChunk> chunks = egsm_fusion::make_post_join_chunks(
            qi, global_qid, 0, old_depth, prefix_rows, chunk_rows);

        {
            std::lock_guard<std::mutex> lk(state_mu);
            if (qi < 0 || qi >= qn || !slot_occupied[static_cast<size_t>(qi)] || !runtimes[static_cast<size_t>(qi)] ||
                runtimes[static_cast<size_t>(qi)]->global_id != global_qid) return false;
            fusion_post_pending[static_cast<size_t>(qi)] = static_cast<unsigned long long>(chunks.size());
            fusion_post_inflight[static_cast<size_t>(qi)] = 0ull;
            fusion_post_found_pending_release[static_cast<size_t>(qi)] = false;
        }

        {
            std::lock_guard<std::mutex> plk(print_mu);
            std::cout << "[EGSM_fusion true-post enqueue] q=" << global_qid
                      << " phase=" << phase
                      << " old_depth=" << static_cast<uint32_t>(old_depth)
                      << " target_depth=" << (rt_ptr ? rt_ptr->num_vq : 0u)
                      << " prefix_rows=" << prefix_rows
                      << " chunk_rows=" << chunk_rows
                      << " chunks=" << chunks.size()
                      << std::endl;
        }

        for (const auto& chunk : chunks) {
            FusionPostJoinQueueItem item;
            item.slot_id = qi;
            item.query_id = global_qid;
            item.chunk = chunk;
            fusion_post_chunk_q.push(item);
        }
        return !chunks.empty();
    };
#endif


    auto enqueue_post_layer_chunks = [&](int qi, const char* phase) -> bool {
        if (!layer_post_join) return false;
        if (qi < 0 || qi >= qn) return false;

        QueryRuntime* rt_ptr = nullptr;
        QueryState snapshot;
        QueryFixedPool qpool_snapshot;
        uint8_t old_depth = 0u;
        uint8_t target_depth = 0u;
        uint8_t next_u = UINT8_MAX;
        uint8_t next_u_min_off = UINT8_MAX;
        unsigned long long old_rows = 0ull;
        unsigned long long kernel_limit = 0ull;
        PoolElem new_res = 0ull;
        int global_qid = -1;
        bool force_direct_fallback = false;

        {
            std::lock_guard<std::mutex> lk(state_mu);
            if (!slot_occupied[static_cast<size_t>(qi)] || !runtimes[static_cast<size_t>(qi)]) return false;
            QueryRuntime& rt = *runtimes[static_cast<size_t>(qi)];
            QueryState& st = states[static_cast<size_t>(qi)];
            if (!st.active || st.res_size == 0ull || st.mapped_depth < cap_depth(qi) || st.mapped_depth >= rt.num_vq) return false;

            // A layer is already being materialized chunk by chunk for this slot.
            // Do not enqueue a duplicate copy of the same layer.
            if (fusion_post_pending[static_cast<size_t>(qi)] != 0ull ||
                fusion_post_inflight[static_cast<size_t>(qi)] != 0ull) {
                return true;
            }

            snapshot = st;
            qpool_snapshot = q_pools[static_cast<size_t>(qi)];
            rt_ptr = &rt;
            global_qid = rt.global_id;
            old_depth = st.mapped_depth;
            target_depth = static_cast<uint8_t>(old_depth + 1u);
            old_rows = st.res_size;
            next_u = choose_layer_next_u_ctx(rt, st.order, old_depth);
            next_u_min_off = select_min_off_ctx(rt, next_u, st.order, old_depth);
            warn_if_weak_layer_choice_ctx(rt, display_qid(qi), "post-layer-enqueue", next_u, st.order, old_depth);

            const bool final_layer = find_first && (target_depth == rt.num_vq);
            kernel_limit = final_layer ? 1ull : std::max<unsigned long long>(1ull, qpool_snapshot.limit_for_depth(target_depth));
            new_res = qpool_snapshot.next();

            // Same guard as the overlap post-layer path: if materializing one more
            // layer would fill the layer buffer immediately, skip materialization and
            // let run_join_layer_ctx perform a direct chunked DFS completion.
            force_direct_fallback = find_first && (!final_layer) && kernel_limit > 1ull && old_rows >= kernel_limit;
            if (force_direct_fallback) {
                st.dfs_fallback = true;
                st.fallback_depth = old_depth;
            }
        }

        if (force_direct_fallback) {
            post_ready_q.push(qi);
            std::lock_guard<std::mutex> plk(print_mu);
            std::cout << "[EGSM_fusion post-layer enqueue fallback] q=" << global_qid
                      << " phase=" << phase
                      << " old_depth=" << static_cast<uint32_t>(old_depth)
                      << " attempted_target_depth=" << static_cast<uint32_t>(target_depth)
                      << " old_rows=" << old_rows
                      << " kernel_limit=" << kernel_limit
                      << " reason=old_rows_ge_materialization_capacity"
                      << std::endl;
            return true;
        }

        cudaErrorCheck(cudaMemset(snapshot.d_new_res_size, 0u, sizeof(unsigned long long)));
        if (snapshot.d_find_first_flag) {
            cudaErrorCheck(cudaMemset(snapshot.d_find_first_flag, 0u, sizeof(uint32_t)));
        }

        const unsigned long long chunk_rows = std::max<unsigned long long>(1ull, priority_opts.batch_rows);
        std::vector<egsm_fusion::PostJoinChunk> chunks = egsm_fusion::make_post_join_chunks(
            qi, global_qid, 0, old_depth, old_rows, chunk_rows);
        for (auto& chunk : chunks) {
            chunk.target_depth = target_depth;
        }

        {
            std::lock_guard<std::mutex> lk(state_mu);
            if (!slot_occupied[static_cast<size_t>(qi)] || !runtimes[static_cast<size_t>(qi)] ||
                runtimes[static_cast<size_t>(qi)]->global_id != global_qid) return false;
            QueryState& st = states[static_cast<size_t>(qi)];
            if (!st.active || st.mapped_depth != old_depth) return false;

            fusion_post_pending[static_cast<size_t>(qi)] = static_cast<unsigned long long>(chunks.size());
            fusion_post_inflight[static_cast<size_t>(qi)] = 0ull;
            fusion_post_found_pending_release[static_cast<size_t>(qi)] = false;
            fusion_post_layer_overflow_pending[static_cast<size_t>(qi)] = false;
            fusion_post_layer_depth[static_cast<size_t>(qi)] = old_depth;
            fusion_post_layer_target_depth[static_cast<size_t>(qi)] = target_depth;
            fusion_post_layer_next_u[static_cast<size_t>(qi)] = next_u;
            fusion_post_layer_next_u_min_off[static_cast<size_t>(qi)] = next_u_min_off;
            fusion_post_layer_new_res[static_cast<size_t>(qi)] = new_res;
            fusion_post_layer_kernel_limit[static_cast<size_t>(qi)] = kernel_limit;
            fusion_post_layer_old_rows[static_cast<size_t>(qi)] = old_rows;
        }

        {
            std::lock_guard<std::mutex> plk(print_mu);
            std::cout << "[EGSM_fusion post-layer enqueue] q=" << global_qid
                      << " phase=" << phase
                      << " old_depth=" << static_cast<uint32_t>(old_depth)
                      << " target_depth=" << static_cast<uint32_t>(target_depth)
                      << " next_u=" << static_cast<uint32_t>(next_u)
                      << " old_rows=" << old_rows
                      << " chunk_rows=" << chunk_rows
                      << " chunks=" << chunks.size()
                      << " kernel_limit=" << kernel_limit
                      << std::endl;
        }

        for (const auto& chunk : chunks) {
            FusionPostJoinQueueItem item;
            item.slot_id = qi;
            item.query_id = global_qid;
            item.chunk = chunk;
            fusion_post_chunk_q.push(item);
        }
        return !chunks.empty();
    };

    auto run_join_layer_ctx = [&](int qi,
                                  const char *phase,
                                  bool use_neug_actual,
                                  const NeuGNCompactCandidateScores *compact,
                                  cudaStream_t stream,
                                  bool allow_fallback) -> bool {
        QueryRuntime& rt = *runtimes[static_cast<size_t>(qi)];
        QueryState snapshot;
        QueryFixedPool qpool_snapshot;
        uint8_t old_depth = 0u;
        uint8_t target_depth = 0u;
        uint8_t next_u = UINT8_MAX;
        uint8_t next_u_min_off = UINT8_MAX;
        bool force_dfs_fallback = false;
        {
            std::lock_guard<std::mutex> lk(state_mu);
            QueryState& st = states[static_cast<size_t>(qi)];
            if (!st.active || st.res_size == 0ull || st.mapped_depth >= rt.num_vq) {
                return false;
            }
            snapshot = st;
            qpool_snapshot = q_pools[static_cast<size_t>(qi)];
            old_depth = snapshot.mapped_depth;
            target_depth = static_cast<uint8_t>(old_depth + 1u);
            force_dfs_fallback = st.dfs_fallback && st.fallback_depth == old_depth;
            next_u = choose_layer_next_u_ctx(rt, snapshot.order, old_depth);
            next_u_min_off = select_min_off_ctx(rt, next_u, snapshot.order, old_depth);
            warn_if_weak_layer_choice_ctx(rt, display_qid(qi), phase, next_u, snapshot.order, old_depth);
        }

        const auto layer_host_start = Clock::now();
        const bool has_compact = use_neug_actual && compact != nullptr && compact->d_scores != nullptr;
        const bool final_layer = find_first && (target_depth == rt.num_vq);
        const unsigned long long kernel_limit = final_layer ? 1ull : std::max<unsigned long long>(1ull, qpool_snapshot.limit_for_depth(target_depth));
        const PoolElem new_res = qpool_snapshot.next();
        const std::string phase_string = phase ? std::string(phase) : std::string();
        const bool is_post_phase = (phase_string.rfind("post", 0) == 0);
        // Safety guard for find-first post materialization:
        // if the current prefix table is already as large as the next-layer materialization capacity,
        // launching one more layer can make the device counter overrun the limit and may corrupt the pool.
        // In that case, skip materialization and go directly to chunked DFS completion.
        const bool pre_fallback = force_dfs_fallback ||
                                  (allow_fallback && is_post_phase && find_first &&
                                   !has_compact && !final_layer && kernel_limit > 1ull &&
                                   snapshot.res_size >= kernel_limit);
        NvtxScope nvtx_join_scope(make_nvtx_join_name(phase, rt.global_id, rt.path, old_depth, target_depth, next_u, snapshot.res_size, kernel_limit, has_compact, allow_fallback));

        cudaEvent_t ev_start = nullptr;
        cudaEvent_t ev_stop = nullptr;
        cudaErrorCheck(cudaEventCreate(&ev_start));
        cudaErrorCheck(cudaEventCreate(&ev_stop));
        cudaErrorCheck(cudaMemsetAsync(snapshot.d_new_res_size, 0u, sizeof(unsigned long long), stream));

        const bool prefix_pressure_now = prefix_pressure_host.load(std::memory_order_acquire) != 0u;
        const bool overlap_join_launch = (!pre_fallback) && overlap_opts.enabled && is_post_phase &&
                                         !has_compact && prefix_pressure_now &&
                                         snapshot.res_size >= overlap_opts.min_rows;

        cudaErrorCheck(cudaEventRecord(ev_start, stream));
        if (pre_fallback) {
            // Intentionally no layer-materialization kernel launch.
        } else if (has_compact) {
            launchJoinDFSGroupKernelNeuGNCompactCtx(
                rt.d_ctx, snapshot.res, snapshot.res_size,
                new_res, kernel_limit, snapshot.d_new_res_size,
                snapshot.order, next_u, next_u_min_off,
                target_depth, true, snapshot.d_pending_count, snapshot.d_lb_triggered,
                final_layer, find_first, snapshot.d_find_first_flag, snapshot.d_fms_counter,
                compact->d_offsets, compact->d_candidates, compact->d_scores,
                compact->d_query_u, compact->d_min_off,
                true, false, stream);
        } else if (is_post_phase && !has_compact) {
            const unsigned long long post_chunk_rows = std::max<unsigned long long>(1ull, priority_opts.batch_rows);
            egsm_fusion::PostJoinChunkQueue post_chunk_queue;
            for (const auto& chunk : egsm_fusion::make_post_join_chunks(
                     0, display_qid(qi), 0, old_depth, snapshot.res_size, post_chunk_rows)) {
                post_chunk_queue.push(chunk);
            }
            std::cout << "[MQ post chunk queue] q=" << display_qid(qi)
                      << " phase=" << phase
                      << " old_depth=" << static_cast<uint32_t>(old_depth)
                      << " target_depth=" << static_cast<uint32_t>(target_depth)
                      << " rows=" << snapshot.res_size
                      << " chunk_rows=" << post_chunk_rows
                      << " chunks=" << post_chunk_queue.size()
                      << (overlap_join_launch ? std::string(" resource_overlap_requested=true") : std::string(""))
                      << std::endl;
            for (const auto& chunk : post_chunk_queue.chunks) {
                egsm_fusion::launch_post_join_chunk_ctx(
                    rt.d_ctx, snapshot.res,
                    new_res, kernel_limit, snapshot.d_new_res_size,
                    snapshot.order, next_u, next_u_min_off,
                    target_depth, true, snapshot.d_pending_count, snapshot.d_lb_triggered,
                    final_layer, find_first, snapshot.d_find_first_flag, snapshot.d_fms_counter,
                    nullptr, neug_model.vocab_size(), false, false, chunk, stream);
            }
        } else {
            launchJoinDFSGroupKernelNeuGNCtx(
                rt.d_ctx, snapshot.res, snapshot.res_size,
                new_res, kernel_limit, snapshot.d_new_res_size,
                snapshot.order, next_u, next_u_min_off,
                target_depth, true, snapshot.d_pending_count, snapshot.d_lb_triggered,
                final_layer, find_first, snapshot.d_find_first_flag, snapshot.d_fms_counter,
                nullptr, neug_model.vocab_size(), false, false, stream);
        }
        cudaErrorCheck(cudaEventRecord(ev_stop, stream));

        if (pre_fallback) {
            std::cout << "[" << phase << "] pre-fallback q=" << display_qid(qi)
                      << " next_u=" << static_cast<uint32_t>(next_u)
                      << " old_depth=" << static_cast<uint32_t>(old_depth)
                      << " attempted_target_depth=" << static_cast<uint32_t>(target_depth)
                      << " use_neug_actual=false"
                      << " old_rows=" << snapshot.res_size
                      << " kernel_limit=" << kernel_limit
                      << " reason=old_rows_ge_materialization_capacity"
                      << std::endl;
        } else {
            std::cout << "[" << phase << "] launch q=" << display_qid(qi)
                      << " next_u=" << static_cast<uint32_t>(next_u)
                      << " old_depth=" << static_cast<uint32_t>(old_depth)
                      << " target_depth=" << static_cast<uint32_t>(target_depth)
                      << " use_neug_actual=" << (has_compact ? "true" : "false")
                      << " old_rows=" << snapshot.res_size
                      << " kernel_limit=" << kernel_limit
                      << (overlap_join_launch ? std::string(" resource_overlap_join=on") : std::string(""))
                      << std::endl;
        }

        cudaErrorCheck(cudaStreamSynchronize(stream));
        cudaErrorCheck(cudaGetLastError());
        float kernel_ms = 0.0f;
        cudaErrorCheck(cudaEventElapsedTime(&kernel_ms, ev_start, ev_stop));
        cudaErrorCheck(cudaEventDestroy(ev_start));
        cudaErrorCheck(cudaEventDestroy(ev_stop));

        unsigned long long h_new_size = 0ull;
        if (!pre_fallback) {
            cudaErrorCheck(cudaMemcpy(&h_new_size, snapshot.d_new_res_size, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        }
        const double layer_host_ms = elapsed_ms_since(layer_host_start);

        const bool fallback = pre_fallback || (allow_fallback && (!final_layer) && kernel_limit > 0ull &&
                              (h_new_size >= kernel_limit));
        double dfs_ms_double = 0.0;
        unsigned long long final_size = h_new_size;

        const bool use_neug_requested = old_depth < cap_depth(qi);
        const char *layer_reason = has_compact
            ? "compact candidate scoring active"
            : (use_neug_requested ? "compact candidate scoring unavailable" : "neugn_depth reached");
        {
            std::lock_guard<std::mutex> lk(print_mu);
            print_mq_single_style_layer_log(
                display_qid(qi), rt.path,
                static_cast<uint32_t>(old_depth),
                static_cast<uint32_t>(next_u),
                static_cast<uint32_t>(old_depth),
                static_cast<uint32_t>(target_depth),
                neug_depth,
                use_neug_requested,
                has_compact,
                layer_reason,
                h_new_size,
                layer_host_ms,
                static_cast<double>(kernel_ms),
                fallback);
            if (fallback) {
                std::cout << "[MQ q=" << display_qid(qi) << " file=" << rt.path
                          << "] Layer expansion reached memory limit; combine remaining query vertices with original EGSM join."
                          << std::endl;
            }
        }

        if (fallback) {
            std::cout << "[MQ fallback] q=" << display_qid(qi)
                      << " phase=" << phase
                      << " depth=" << static_cast<uint32_t>(old_depth)
                      << " attempted_target_depth=" << static_cast<uint32_t>(target_depth)
                      << " old_rows=" << snapshot.res_size
                      << " materialized_rows=" << h_new_size
                      << " kernel_limit=" << kernel_limit
                      << " reason=" << (pre_fallback ? "pre_materialization_capacity_guard" : "materialization_limit")
                      << " -> context DFS completion" << std::endl;

            const unsigned long long final_limit = find_first ? 1ull : std::max<unsigned long long>(1ull, qpool_snapshot.limit_for_depth(static_cast<uint8_t>(rt.num_vq)));
            const bool fallback_chunk_stop = find_first;
            const unsigned long long fallback_batch_rows = fallback_chunk_stop
                ? std::max<unsigned long long>(1ull, priority_opts.batch_rows)
                : snapshot.res_size;
            const unsigned long long fallback_row_stride = std::max<unsigned long long>(1ull, static_cast<unsigned long long>(old_depth));
            uint32_t fallback_found_flag_host = 0u;
            bool fallback_found = false;
            unsigned long long fallback_rows_processed = 0ull;
            unsigned long long fallback_batches = 0ull;
            unsigned long long fallback_found_row_begin = 0ull;
            unsigned long long fallback_found_rows = 0ull;

            if (snapshot.d_find_first_flag) {
                cudaErrorCheck(cudaMemsetAsync(snapshot.d_find_first_flag, 0u, sizeof(uint32_t), stream));
            }

            NvtxScope nvtx_dfs_scope(make_nvtx_dfs_name(phase, rt.global_id, rt.path, old_depth, rt.num_vq, snapshot.res_size, final_limit));
            std::cout << "[MQ fallback chunk DFS] q=" << display_qid(qi)
                      << " phase=" << phase
                      << " old_depth=" << static_cast<uint32_t>(old_depth)
                      << " target_depth=" << rt.num_vq
                      << " prefix_rows=" << snapshot.res_size
                      << " batch_rows=" << fallback_batch_rows
                      << " chunk_stop=" << (fallback_chunk_stop ? "true" : "false")
                      << std::endl;

            for (unsigned long long row_begin = 0ull;
                 row_begin < snapshot.res_size && (!fallback_chunk_stop || !fallback_found);
                 row_begin += fallback_batch_rows) {
                const unsigned long long rows = std::min<unsigned long long>(fallback_batch_rows, snapshot.res_size - row_begin);
                const PoolElem chunk_res = static_cast<PoolElem>(snapshot.res + row_begin * fallback_row_stride);
                cudaEvent_t dfs_start = nullptr;
                cudaEvent_t dfs_stop = nullptr;
                cudaErrorCheck(cudaEventCreate(&dfs_start));
                cudaErrorCheck(cudaEventCreate(&dfs_stop));
                cudaErrorCheck(cudaMemsetAsync(snapshot.d_new_res_size, 0u, sizeof(unsigned long long), stream));

                NvtxScope nvtx_dfs_batch_scope("fallback_dfs_chunk:q=" + std::to_string(display_qid(qi)) +
                                               ":row_begin=" + std::to_string(row_begin) +
                                               ":rows=" + std::to_string(rows));
                cudaErrorCheck(cudaEventRecord(dfs_start, stream));
                egsm_fusion::PostJoinChunk fallback_chunk;
                fallback_chunk.batch_id = 0;
                fallback_chunk.query_id = display_qid(qi);
                fallback_chunk.group_id = 0;
                fallback_chunk.depth_begin = old_depth;
                fallback_chunk.row_begin = 0ull;
                fallback_chunk.row_end = rows;
                fallback_chunk.next_row = 0ull;
                egsm_fusion::launch_post_join_chunk_ctx(
                    rt.d_ctx, chunk_res,
                    new_res, final_limit, snapshot.d_new_res_size,
                    snapshot.order, UINT8_MAX, UINT8_MAX,
                    static_cast<uint8_t>(rt.num_vq), find_first ? true : false,
                    snapshot.d_pending_count, snapshot.d_lb_triggered,
                    find_first, find_first, snapshot.d_find_first_flag, snapshot.d_fms_counter,
                    nullptr, neug_model.vocab_size(), false, false, fallback_chunk, stream);
                cudaErrorCheck(cudaEventRecord(dfs_stop, stream));
                cudaErrorCheck(cudaStreamSynchronize(stream));

                float dfs_ms = 0.0f;
                cudaErrorCheck(cudaEventElapsedTime(&dfs_ms, dfs_start, dfs_stop));
                cudaErrorCheck(cudaEventDestroy(dfs_start));
                cudaErrorCheck(cudaEventDestroy(dfs_stop));
                dfs_ms_double += static_cast<double>(dfs_ms);
                ++fallback_batches;
                fallback_rows_processed += rows;
                cudaErrorCheck(cudaMemcpy(&final_size, snapshot.d_new_res_size, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
                if (snapshot.d_find_first_flag) {
                    cudaErrorCheck(cudaMemcpy(&fallback_found_flag_host, snapshot.d_find_first_flag, sizeof(uint32_t), cudaMemcpyDeviceToHost));
                }
                fallback_found = fallback_chunk_stop && ((final_size > 0ull) || (fallback_found_flag_host != 0u));
                if (fallback_found) {
                    fallback_found_row_begin = row_begin;
                    fallback_found_rows = rows;
                    if (final_size == 0ull) final_size = 1ull;
                }

                if (fallback_chunk_stop) {
                    std::cout << "[MQ fallback chunk done] q=" << display_qid(qi)
                              << " row_begin=" << row_begin
                              << " rows=" << rows
                              << " partial_results=" << (fallback_found ? 1ull : 0ull)
                              << " found_flag=" << static_cast<unsigned int>(fallback_found_flag_host)
                              << " early_stop=" << (fallback_found ? "true" : "false")
                              << " dfs_kernel_ms=" << std::fixed << std::setprecision(3) << static_cast<double>(dfs_ms)
                              << std::endl;
                }
            }

            if (fallback_chunk_stop && !fallback_found) {
                final_size = 0ull;
            }
            {
                std::lock_guard<std::mutex> lk(print_mu);
                std::cout << "[MQ q=" << display_qid(qi) << " file=" << rt.path
                          << "] Finish original EGSM remaining join, time (ms): "
                          << std::fixed << std::setprecision(3) << dfs_ms_double
                          << "(host), " << std::fixed << std::setprecision(3) << dfs_ms_double
                          << "(kernel)"
                          << " | chunk_stop=" << (fallback_chunk_stop ? "true" : "false")
                          << " | rows_processed=" << fallback_rows_processed
                          << " | batches=" << fallback_batches
                          << " | found_chunk_begin=" << (fallback_found ? fallback_found_row_begin : 0ull)
                          << " | found_chunk_rows=" << (fallback_found ? fallback_found_rows : 0ull)
                          << std::endl;
            }
        }

        {
            std::lock_guard<std::mutex> lk(stat_mu);
            join_kernel_total_ms += static_cast<double>(kernel_ms);
            join_host_ms += layer_host_ms;
            if (fallback) {
                dfs_total_ms += dfs_ms_double;
                ++fallback_count;
            }
        }

        bool still_needs_post = false;
        {
            std::lock_guard<std::mutex> lk(state_mu);
            QueryState& st = states[static_cast<size_t>(qi)];
            QueryFixedPool& qp = q_pools[static_cast<size_t>(qi)];
            qp.flip();
            st.res = new_res;
            st.neugn_ready = false;
            st.pending_neugn = false;
            st.pending_join = false;
            if (st.pending_has_compact) {
                releaseNeuGNCompactCandidateScores(st.pending_compact);
                st.pending_has_compact = false;
            }

            if (fallback) {
                st.dfs_fallback = true;
                st.fallback_depth = old_depth;
                st.res_size = (find_first && final_size > 0ull) ? 1ull : final_size;
                st.mapped_depth = static_cast<uint8_t>(rt.num_vq);
                st.active = false;
                st.found_first = find_first && final_size > 0ull;
            } else {
                st.res_size = final_size;
                st.mapped_depth = target_depth;
                st.order.u[old_depth] = next_u;
                if (final_size == 0ull) st.active = false;
                if (find_first && st.mapped_depth >= rt.num_vq && final_size > 0ull) {
                    st.found_first = true;
                    st.active = false;
                    st.res_size = 1ull;
                }
            }
            if (find_first && st.d_fms_counter) {
                cudaErrorCheck(cudaMemcpy(&st.fms, st.d_fms_counter, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
            }
            still_needs_post = st.active && st.res_size > 0ull &&
                               st.mapped_depth >= cap_depth(qi) &&
                               st.mapped_depth < rt.num_vq;
        }

        std::cout << (fallback ? "[MQ dfs done]" : "[MQ join done]")
                  << " q=" << display_qid(qi)
                  << " phase=" << phase
                  << " depth=" << (fallback ? rt.num_vq : static_cast<uint32_t>(target_depth))
                  << " partial_results=" << ((find_first && final_size > 0ull) ? 1ull : final_size)
                  << " join_kernel_ms=" << std::fixed << std::setprecision(3) << static_cast<double>(kernel_ms)
                  << (fallback ? (std::string(" dfs_kernel_ms=") + std::to_string(dfs_ms_double)) : std::string(""))
                  << std::endl;
        return still_needs_post;
    };


    auto run_priority_completion_ctx = [&](int qi,
                                           const char *phase,
                                           cudaStream_t stream) -> bool {
        QueryRuntime& rt = *runtimes[static_cast<size_t>(qi)];
        QueryState snapshot;
        QueryFixedPool qpool_snapshot;
        uint8_t old_depth = 0u;
        {
            std::lock_guard<std::mutex> lk(state_mu);
            QueryState& st = states[static_cast<size_t>(qi)];
            if (!st.active || st.res_size == 0ull || st.mapped_depth >= rt.num_vq) {
                return false;
            }
            snapshot = st;
            qpool_snapshot = q_pools[static_cast<size_t>(qi)];
            old_depth = snapshot.mapped_depth;
        }

        if (!priority_opts.enabled || !find_first || old_depth == 0u || old_depth >= rt.num_vq || old_depth < cap_depth(qi)) {
            return run_join_layer_ctx(qi, phase, false, nullptr, stream, true);
        }

        const auto completion_host_start = Clock::now();
        const unsigned long long batch_rows = std::max<unsigned long long>(1ull, priority_opts.batch_rows);
        const PoolElem new_res = qpool_snapshot.next();
        const unsigned long long final_limit = 1ull;
        unsigned long long final_size = 0ull;
        uint32_t found_flag_host = 0u;
        bool completion_found = false;
        unsigned long long rows_processed = 0ull;
        double dfs_ms_sum = 0.0;
        unsigned long long launched_batches = 0ull;
        unsigned long long found_row_begin = 0ull;
        unsigned long long found_rows = 0ull;

        if (snapshot.d_find_first_flag) {
            cudaErrorCheck(cudaMemsetAsync(snapshot.d_find_first_flag, 0u, sizeof(uint32_t), stream));
        }

        NvtxScope nvtx_pc_scope("priority_completion:q=" + std::to_string(display_qid(qi)) +
                                ":old_depth=" + std::to_string(static_cast<uint32_t>(old_depth)) +
                                ":target_depth=" + std::to_string(static_cast<uint32_t>(rt.num_vq)) +
                                ":prefix_rows=" + std::to_string(snapshot.res_size) +
                                ":batch_rows=" + std::to_string(batch_rows));

        std::cout << "[MQ priority completion] launch q=" << display_qid(qi)
                  << " phase=" << phase
                  << " old_depth=" << static_cast<uint32_t>(old_depth)
                  << " target_depth=" << rt.num_vq
                  << " prefix_rows=" << snapshot.res_size
                  << " batch_rows=" << batch_rows
                  << std::endl;

        for (unsigned long long row_begin = 0ull;
             row_begin < snapshot.res_size && !completion_found;
             row_begin += batch_rows) {
            const unsigned long long rows = std::min<unsigned long long>(batch_rows, snapshot.res_size - row_begin);
            const PoolElem chunk_res = static_cast<PoolElem>(snapshot.res + row_begin * static_cast<unsigned long long>(old_depth));
            cudaEvent_t dfs_start = nullptr;
            cudaEvent_t dfs_stop = nullptr;
            cudaErrorCheck(cudaEventCreate(&dfs_start));
            cudaErrorCheck(cudaEventCreate(&dfs_stop));
            cudaErrorCheck(cudaMemsetAsync(snapshot.d_new_res_size, 0u, sizeof(unsigned long long), stream));

            NvtxScope nvtx_pc_batch_scope("priority_completion_batch:q=" + std::to_string(display_qid(qi)) +
                                          ":row_begin=" + std::to_string(row_begin) +
                                          ":rows=" + std::to_string(rows));
            cudaErrorCheck(cudaEventRecord(dfs_start, stream));
            egsm_fusion::PostJoinChunk completion_chunk;
            completion_chunk.batch_id = 0;
            completion_chunk.query_id = display_qid(qi);
            completion_chunk.group_id = 0;
            completion_chunk.depth_begin = old_depth;
            completion_chunk.row_begin = 0ull;
            completion_chunk.row_end = rows;
            completion_chunk.next_row = 0ull;
            egsm_fusion::launch_post_join_chunk_ctx(
                rt.d_ctx, chunk_res,
                new_res, final_limit, snapshot.d_new_res_size,
                snapshot.order, UINT8_MAX, UINT8_MAX,
                static_cast<uint8_t>(rt.num_vq), true,
                snapshot.d_pending_count, snapshot.d_lb_triggered,
                true, true, snapshot.d_find_first_flag, snapshot.d_fms_counter,
                nullptr, neug_model.vocab_size(), false, false, completion_chunk, stream);
            cudaErrorCheck(cudaEventRecord(dfs_stop, stream));
            cudaErrorCheck(cudaStreamSynchronize(stream));

            float dfs_ms = 0.0f;
            cudaErrorCheck(cudaEventElapsedTime(&dfs_ms, dfs_start, dfs_stop));
            cudaErrorCheck(cudaEventDestroy(dfs_start));
            cudaErrorCheck(cudaEventDestroy(dfs_stop));
            dfs_ms_sum += static_cast<double>(dfs_ms);
            ++launched_batches;
            rows_processed += rows;
            cudaErrorCheck(cudaMemcpy(&final_size, snapshot.d_new_res_size, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
            if (snapshot.d_find_first_flag) {
                cudaErrorCheck(cudaMemcpy(&found_flag_host, snapshot.d_find_first_flag, sizeof(uint32_t), cudaMemcpyDeviceToHost));
            }
            completion_found = (final_size > 0ull) || (found_flag_host != 0u);
            if (completion_found) {
                found_row_begin = row_begin;
                found_rows = rows;
                if (final_size == 0ull) final_size = 1ull;
            }

            std::cout << "[MQ priority completion batch done] q=" << display_qid(qi)
                      << " row_begin=" << row_begin
                      << " rows=" << rows
                      << " partial_results=" << (completion_found ? 1ull : 0ull)
                      << " found_flag=" << static_cast<unsigned int>(found_flag_host)
                      << " early_stop=" << (completion_found ? "true" : "false")
                      << " dfs_kernel_ms=" << std::fixed << std::setprecision(3) << static_cast<double>(dfs_ms)
                      << std::endl;
        }

        {
            std::lock_guard<std::mutex> lk(stat_mu);
            dfs_total_ms += dfs_ms_sum;
            ++priority_completion_count;
        }

        {
            std::lock_guard<std::mutex> lk(state_mu);
            QueryState& st = states[static_cast<size_t>(qi)];
            QueryFixedPool& qp = q_pools[static_cast<size_t>(qi)];
            qp.flip();
            st.res = new_res;
            st.neugn_ready = false;
            st.pending_neugn = false;
            st.pending_join = false;
            if (st.pending_has_compact) {
                releaseNeuGNCompactCandidateScores(st.pending_compact);
                st.pending_has_compact = false;
            }
            st.dfs_fallback = true;
            st.fallback_depth = old_depth;
            st.res_size = completion_found ? 1ull : 0ull;
            st.mapped_depth = static_cast<uint8_t>(rt.num_vq);
            st.active = false;
            st.found_first = completion_found;
            if (st.d_fms_counter) {
                cudaErrorCheck(cudaMemcpy(&st.fms, st.d_fms_counter, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
            }
        }

        const double completion_host_ms = elapsed_ms_since(completion_host_start);
        std::cout << "[MQ priority completion done] q=" << display_qid(qi)
                  << " phase=" << phase
                  << " old_depth=" << static_cast<uint32_t>(old_depth)
                  << " target_depth=" << rt.num_vq
                  << " prefix_rows=" << snapshot.res_size
                  << " rows_processed=" << rows_processed
                  << " batches=" << launched_batches
                  << " matches=" << (completion_found ? 1ull : 0ull)
                  << " found_chunk_begin=" << (completion_found ? found_row_begin : 0ull)
                  << " found_chunk_rows=" << (completion_found ? found_rows : 0ull)
                  << " host_ms=" << std::fixed << std::setprecision(3) << completion_host_ms
                  << " dfs_kernel_ms=" << std::fixed << std::setprecision(3) << dfs_ms_sum
                  << std::endl;
        return false;
    };

    auto build_prefix_compact_snapshot = [&](int qi,
                                             PoolElem& res,
                                             unsigned long long& res_size,
                                             uint8_t& mapped_depth,
                                             uint8_t& next_u,
                                             uint8_t& next_u_min_off,
                                             InitialOrder& order) -> bool {
        std::lock_guard<std::mutex> lk(state_mu);
        QueryRuntime& rt = *runtimes[static_cast<size_t>(qi)];
        QueryState& st = states[static_cast<size_t>(qi)];
        if (!st.active || st.res_size == 0ull || st.mapped_depth >= cap_depth(qi) || st.mapped_depth >= rt.num_vq) {
            return false;
        }
        res = st.res;
        res_size = st.res_size;
        mapped_depth = st.mapped_depth;
        next_u = choose_layer_next_u_ctx(rt, st.order, mapped_depth);
        next_u_min_off = select_min_off_ctx(rt, next_u, st.order, mapped_depth);
        warn_if_weak_layer_choice_ctx(rt, display_qid(qi), "prefix-producer", next_u, st.order, mapped_depth);
        order = st.order;
        return true;
    };



    auto complete_slot_no_refill = [&](int qi, const char* reason) {
        if (qi < 0 || qi >= qn) return;
        int global_id = -1;
        std::string path;
        unsigned long long matches = 0ull;
        unsigned long long fms = 0ull;
        {
            std::lock_guard<std::mutex> lk(state_mu);
            if (!slot_occupied[static_cast<size_t>(qi)] || !runtimes[static_cast<size_t>(qi)]) return;
            global_id = runtimes[static_cast<size_t>(qi)]->global_id;
            path = runtimes[static_cast<size_t>(qi)]->path;
            matches = states[static_cast<size_t>(qi)].res_size;
            fms = states[static_cast<size_t>(qi)].fms;
#ifdef EGSM_FUSION_TRUE_POST_JOIN_QUEUE
            fusion_post_pending[static_cast<size_t>(qi)] = 0ull;
            fusion_post_inflight[static_cast<size_t>(qi)] = 0ull;
            fusion_post_found_pending_release[static_cast<size_t>(qi)] = false;
            fusion_post_layer_overflow_pending[static_cast<size_t>(qi)] = false;
            fusion_post_layer_depth[static_cast<size_t>(qi)] = 0u;
            fusion_post_layer_target_depth[static_cast<size_t>(qi)] = 0u;
            fusion_post_layer_next_u[static_cast<size_t>(qi)] = UINT8_MAX;
            fusion_post_layer_next_u_min_off[static_cast<size_t>(qi)] = UINT8_MAX;
            fusion_post_layer_new_res[static_cast<size_t>(qi)] = 0ull;
            fusion_post_layer_kernel_limit[static_cast<size_t>(qi)] = 0ull;
            fusion_post_layer_old_rows[static_cast<size_t>(qi)] = 0ull;
#endif
            slot_occupied[static_cast<size_t>(qi)] = false;
        }
        {
            std::lock_guard<std::mutex> lk(stat_mu);
            matches_total += matches;
            fms_total += fms;
            ++query_instances_done;
        }
        states[static_cast<size_t>(qi)].release();
        if (runtimes[static_cast<size_t>(qi)]) {
            runtimes[static_cast<size_t>(qi)]->release();
            runtimes[static_cast<size_t>(qi)].reset();
        }
        const unsigned long long done_now = completed_queries.fetch_add(1ull, std::memory_order_acq_rel) + 1ull;
        {
            std::lock_guard<std::mutex> plk(print_mu);
            std::cout << "[MQ stream slot release] slot=" << qi
                      << " q=" << global_id
                      << " file=" << path
                      << " reason=" << reason
                      << " completed=" << done_now << "/" << total_queries
                      << " matches=" << matches
                      << " fms=" << fms
                      << std::endl;
        }
        maybe_release_deferred_free(reason, done_now, false);
    };

    std::function<bool(int)> refill_slot_until_scheduled;
    refill_slot_until_scheduled = [&](int qi) -> bool {
        const auto refill_start = Clock::now();
        bool refill_recorded = false;
        auto record_refill_wall = [&]() {
            if (refill_recorded) return;
            refill_recorded = true;
            std::lock_guard<std::mutex> lk(stat_mu);
            slot_refill_wall_ms += elapsed_ms_since(refill_start);
        };
        while (!worker_error.load(std::memory_order_acquire)) {
            std::unique_ptr<PreparedHostQuery> prepared;
            size_t global_idx = 0;
            std::string qf;
            if (async_preload) {
                const auto wait_start = Clock::now();
                if (!prepared_queue || !prepared_queue->wait_pop(prepared)) {
                    record_refill_wall();
                    return false;
                }
                {
                    std::lock_guard<std::mutex> lk(stat_mu);
                    prepared_wait_ms += elapsed_ms_since(wait_start);
                }
                if (!prepared) {
                    record_refill_wall();
                    return false;
                }
                global_idx = static_cast<size_t>(prepared->global_id);
                qf = prepared->path;
            } else {
                std::lock_guard<std::mutex> load_lk(load_mu);
                if (next_query_index >= total_queries) {
                    record_refill_wall();
                    return false;
                }
                global_idx = next_query_index++;
                qf = qfiles[global_idx];
                if (!prepare_one_query_host(qf, cached_data_graph, static_cast<int>(global_idx), prepared)) {
                    worker_error.store(true, std::memory_order_release);
                    record_refill_wall();
                    return false;
                }
            }

            {
                std::lock_guard<std::mutex> plk(print_mu);
                std::cout << "\n========== [realctx stream load slot] slot=" << qi
                          << " global_q=" << global_idx
                          << " file=" << qf
                          << " cpu_preload_ms=" << std::fixed << std::setprecision(3)
                          << (prepared ? prepared->cpu_preload_ms : 0.0)
                          << " ==========" << std::endl;
            }

            std::unique_ptr<QueryRuntime> rt;
            const auto gpu_load_start = Clock::now();
            bool loaded_runtime = false;
            for (int load_attempt = 0; load_attempt < 2 && !loaded_runtime; ++load_attempt) {
                std::unique_ptr<PreparedHostQuery> attempt_prepared;
                if (load_attempt == 0) {
                    attempt_prepared = std::move(prepared);
                } else {
                    if (!prepare_one_query_host(qf, cached_data_graph, static_cast<int>(global_idx), attempt_prepared)) {
                        break;
                    }
                }

                loaded_runtime = load_one_query_runtime_from_prepared(
                    std::move(attempt_prepared), method, filtering_3rd, filtering_order_start_v,
                    neug_model, cached_data_gpu, slot_workspaces[static_cast<size_t>(qi)].d_ctx, rt);
                if (!loaded_runtime && load_attempt == 0) {
                    maybe_release_deferred_free("runtime-load-retry", completed_queries.load(std::memory_order_acquire), true);
                }
            }
            if (!loaded_runtime) {
                std::cerr << "[realctx streaming] failed to load prepared query after retry: " << qf << "\n";
                worker_error.store(true, std::memory_order_release);
                record_refill_wall();
                return false;
            }
            const double gpu_load_ms = elapsed_ms_since(gpu_load_start);
            {
                std::lock_guard<std::mutex> lk(stat_mu);
                runtime_load_ms += gpu_load_ms;
            }
            slot_workspaces[static_cast<size_t>(qi)].reset(find_first);
            {
                std::lock_guard<std::mutex> lk(state_mu);
                runtimes[static_cast<size_t>(qi)] = std::move(rt);
                states[static_cast<size_t>(qi)] = QueryState{};
                states[static_cast<size_t>(qi)].id = qi;
                states[static_cast<size_t>(qi)].bind_device_state(
                    slot_workspaces[static_cast<size_t>(qi)].d_new_res_size,
                    slot_workspaces[static_cast<size_t>(qi)].d_pending_count,
                    slot_workspaces[static_cast<size_t>(qi)].d_lb_triggered,
                    slot_workspaces[static_cast<size_t>(qi)].d_find_first_flag,
                    slot_workspaces[static_cast<size_t>(qi)].d_fms_counter,
                    find_first);
                q_pools[static_cast<size_t>(qi)] = QueryFixedPool(static_cast<size_t>(qi) * per_slot_pool_cap, per_slot_pool_cap);
                slot_occupied[static_cast<size_t>(qi)] = true;
#ifdef EGSM_FUSION_TRUE_POST_JOIN_QUEUE
                fusion_post_pending[static_cast<size_t>(qi)] = 0ull;
                fusion_post_inflight[static_cast<size_t>(qi)] = 0ull;
                fusion_post_found_pending_release[static_cast<size_t>(qi)] = false;
#endif
            }

            double seed_join_ms = 0.0;
            const auto seed_start = Clock::now();
            seed_one_query_ctx(qi, *runtimes[static_cast<size_t>(qi)], states[static_cast<size_t>(qi)],
                               q_pools[static_cast<size_t>(qi)], neug_depth, find_first, seed_join_ms);
            {
                std::lock_guard<std::mutex> lk(stat_mu);
                join_kernel_total_ms += seed_join_ms;
                seed_wall_ms += elapsed_ms_since(seed_start);
            }
            {
                std::lock_guard<std::mutex> plk(print_mu);
                std::cout << "[MQ stream seed] slot=" << qi
                          << " q=" << display_qid(qi)
                          << " gpu_load_ms=" << std::fixed << std::setprecision(3) << gpu_load_ms
                          << " partial_results=" << states[static_cast<size_t>(qi)].res_size
                          << std::endl;
            }

            if (needs_prefix(qi)) {
                prefix_ready_q.push(qi);
                record_refill_wall();
                return true;
            }
            if (needs_post(qi)) {
#ifdef EGSM_FUSION_TRUE_POST_JOIN_QUEUE
                if (layer_post_join) {
                    if (enqueue_post_layer_chunks(qi, "seed-prefix-complete")) {
                        record_refill_wall();
                        return true;
                    }
                    complete_slot_no_refill(qi, "post-layer-empty");
                    continue;
                }
                if (enqueue_true_post_join_chunks(qi, "seed-prefix-complete")) {
                    record_refill_wall();
                    return true;
                }
                complete_slot_no_refill(qi, "post-empty");
                continue;
#else
                post_ready_q.push(qi);
                record_refill_wall();
                return true;
#endif
            }
            complete_slot_no_refill(qi, "seed-finished");
            // Continue the loop: if this seed produced no work, immediately reuse
            // the same slot for the next query instead of leaving the GPU slot idle.
        }
        record_refill_wall();
        return false;
    };

    auto complete_and_refill_slot = [&](int qi, const char* reason) {
        complete_slot_no_refill(qi, reason);
        if (completed_queries.load(std::memory_order_acquire) < total_queries) {
            refill_slot_until_scheduled(qi);
        }
    };

#ifdef EGSM_FUSION_TRUE_POST_JOIN_QUEUE
    auto run_true_post_join_chunk = [&](const FusionPostJoinQueueItem& item, cudaStream_t stream) {
        const int qi = item.slot_id;
        if (qi < 0 || qi >= qn) return;

        QueryRuntime* rt_ptr = nullptr;
        QueryState snapshot;
        QueryFixedPool qpool_snapshot;
        uint8_t old_depth = item.chunk.depth_begin;
        bool valid = false;
        {
            std::lock_guard<std::mutex> lk(state_mu);
            if (slot_occupied[static_cast<size_t>(qi)] &&
                runtimes[static_cast<size_t>(qi)] &&
                runtimes[static_cast<size_t>(qi)]->global_id == item.query_id) {
                QueryState& st = states[static_cast<size_t>(qi)];
                if (!fusion_post_found_pending_release[static_cast<size_t>(qi)] &&
                    st.active && st.res_size > 0ull && st.mapped_depth == item.chunk.depth_begin && st.mapped_depth < runtimes[static_cast<size_t>(qi)]->num_vq) {
                    rt_ptr = runtimes[static_cast<size_t>(qi)].get();
                    snapshot = st;
                    qpool_snapshot = q_pools[static_cast<size_t>(qi)];
                    old_depth = snapshot.mapped_depth;
                    ++fusion_post_inflight[static_cast<size_t>(qi)];
                    valid = true;
                }
            }
        }
        if (!valid || !rt_ptr) return;

        const auto post_host_start = Clock::now();
        auto record_post_host = [&]() {
            std::lock_guard<std::mutex> lk(stat_mu);
            post_host_ms += elapsed_ms_since(post_host_start);
        };
        QueryRuntime& rt = *rt_ptr;
        const PoolElem new_res = qpool_snapshot.next();
        const unsigned long long final_limit = 1ull;
        FusionPostJoinQueueItem launch_item = item;
        FusionPostJoinQueueItem requeue_item = item;
        bool requeue_remaining = false;
        unsigned long long requeue_next_row = item.chunk.row_end;
        const unsigned long long original_chunk_remaining_rows = item.chunk.remaining_rows();
        const unsigned long long plain_quantum = overlap_opts.plain_max_rows_per_launch;
        if (plain_quantum > 0ull && original_chunk_remaining_rows > plain_quantum) {
            const unsigned long long begin = item.chunk.remaining_begin();
            launch_item.chunk.row_begin = begin;
            launch_item.chunk.next_row = begin;
            launch_item.chunk.row_end = begin + plain_quantum;
            requeue_next_row = launch_item.chunk.row_end;
            requeue_item.chunk.next_row = requeue_next_row;
            requeue_remaining = !requeue_item.chunk.empty();
        }
        unsigned long long final_size = 0ull;
        uint32_t found_flag_host = 0u;

        cudaEvent_t dfs_start = nullptr;
        cudaEvent_t dfs_stop = nullptr;
        cudaErrorCheck(cudaEventCreate(&dfs_start));
        cudaErrorCheck(cudaEventCreate(&dfs_stop));
        cudaErrorCheck(cudaMemsetAsync(snapshot.d_new_res_size, 0u, sizeof(unsigned long long), stream));
        if (snapshot.d_find_first_flag) {
            cudaErrorCheck(cudaMemsetAsync(snapshot.d_find_first_flag, 0u, sizeof(uint32_t), stream));
        }

        NvtxScope nvtx_true_post_scope("fusion_true_post_chunk:q=" + std::to_string(item.query_id) +
                                       ":row_begin=" + std::to_string(launch_item.chunk.row_begin) +
                                       ":rows=" + std::to_string(launch_item.chunk.row_end - launch_item.chunk.row_begin));

        const bool timeout_enabled = overlap_opts.plain_timeout_ms > 0.0 && d_post_chunk_abort_flag != nullptr;
        if (timeout_enabled) {
            if (post_chunk_abort_flag_mapped) {
                *h_post_chunk_abort_flag = 0u;
                std::atomic_thread_fence(std::memory_order_seq_cst);
            } else {
                cudaErrorCheck(cudaMemsetAsync(d_post_chunk_abort_flag, 0, sizeof(uint32_t), stream));
            }
        }

        cudaErrorCheck(cudaEventRecord(dfs_start, stream));
        if (timeout_enabled) {
            egsm_fusion::launch_post_join_chunk_ctx_abort(
                rt.d_ctx, snapshot.res,
                new_res, final_limit, snapshot.d_new_res_size,
                snapshot.order, UINT8_MAX, UINT8_MAX,
                static_cast<uint8_t>(rt.num_vq), true,
                snapshot.d_pending_count, snapshot.d_lb_triggered,
                true, true, snapshot.d_find_first_flag, snapshot.d_fms_counter,
                nullptr, neug_model.vocab_size(), false, false, launch_item.chunk,
                d_post_chunk_abort_flag, stream);
        } else {
            egsm_fusion::launch_post_join_chunk_ctx(
                rt.d_ctx, snapshot.res,
                new_res, final_limit, snapshot.d_new_res_size,
                snapshot.order, UINT8_MAX, UINT8_MAX,
                static_cast<uint8_t>(rt.num_vq), true,
                snapshot.d_pending_count, snapshot.d_lb_triggered,
                true, true, snapshot.d_find_first_flag, snapshot.d_fms_counter,
                nullptr, neug_model.vocab_size(), false, false, launch_item.chunk, stream);
        }
        cudaErrorCheck(cudaEventRecord(dfs_stop, stream));

        bool chunk_timed_out = false;
        if (timeout_enabled) {
            const auto watchdog_start = Clock::now();
            while (true) {
                cudaError_t event_status = cudaEventQuery(dfs_stop);
                if (event_status == cudaSuccess) break;
                if (event_status != cudaErrorNotReady) {
                    cudaErrorCheck(event_status);
                }
                const double waited_ms = elapsed_ms_since(watchdog_start);
                if (!chunk_timed_out && waited_ms >= overlap_opts.plain_timeout_ms) {
                    chunk_timed_out = true;
                    if (post_chunk_abort_flag_mapped) {
                        *h_post_chunk_abort_flag = 1u;
                        std::atomic_thread_fence(std::memory_order_seq_cst);
                    } else {
                        cudaErrorCheck(cudaMemsetAsync(d_post_chunk_abort_flag, 1, sizeof(uint32_t), post_abort_stream));
                        cudaErrorCheck(cudaStreamSynchronize(post_abort_stream));
                    }
                }
                if (overlap_opts.timeout_poll_us > 0u) {
                    std::this_thread::sleep_for(std::chrono::microseconds(overlap_opts.timeout_poll_us));
                } else {
                    std::this_thread::yield();
                }
            }
            cudaErrorCheck(cudaStreamSynchronize(stream));
        } else {
            cudaErrorCheck(cudaStreamSynchronize(stream));
        }

        if (chunk_timed_out) {
            requeue_remaining = false;
        }

        float dfs_ms = 0.0f;
        cudaErrorCheck(cudaEventElapsedTime(&dfs_ms, dfs_start, dfs_stop));
        cudaErrorCheck(cudaEventDestroy(dfs_start));
        cudaErrorCheck(cudaEventDestroy(dfs_stop));
        if (g_enable_adaptive_warp_fusion && !chunk_timed_out) {
            adaptive_warp_model.update_true_post(item.chunk.depth_begin,
                                                static_cast<uint8_t>(rt.num_vq),
                                                item.chunk.remaining_rows(),
                                                static_cast<double>(dfs_ms));
        }

        cudaErrorCheck(cudaMemcpy(&final_size, snapshot.d_new_res_size, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        if (snapshot.d_find_first_flag) {
            cudaErrorCheck(cudaMemcpy(&found_flag_host, snapshot.d_find_first_flag, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        }
        const bool found = (final_size > 0ull) || (found_flag_host != 0u);

        bool complete_query = false;
        const char* complete_reason = nullptr;
        {
            std::lock_guard<std::mutex> lk(stat_mu);
            dfs_total_ms += static_cast<double>(dfs_ms);
        }

        {
            std::lock_guard<std::mutex> lk(state_mu);
            if (!slot_occupied[static_cast<size_t>(qi)] ||
                !runtimes[static_cast<size_t>(qi)] ||
                runtimes[static_cast<size_t>(qi)]->global_id != item.query_id) {
                record_post_host();
                return;
            }

            QueryState& st = states[static_cast<size_t>(qi)];
            if (fusion_post_pending[static_cast<size_t>(qi)] > 0ull) {
                --fusion_post_pending[static_cast<size_t>(qi)];
            }
            if (fusion_post_inflight[static_cast<size_t>(qi)] > 0ull) {
                --fusion_post_inflight[static_cast<size_t>(qi)];
            }
            const unsigned long long inflight_after = fusion_post_inflight[static_cast<size_t>(qi)];

            if (found) {
                requeue_remaining = false;
                fusion_post_pending[static_cast<size_t>(qi)] = 0ull;
                fusion_post_found_pending_release[static_cast<size_t>(qi)] = true;
                q_pools[static_cast<size_t>(qi)].flip();
                st.res = new_res;
                st.res_size = 1ull;
                st.mapped_depth = static_cast<uint8_t>(rt.num_vq);
                st.active = false;
                st.found_first = true;
                st.dfs_fallback = true;
                st.fallback_depth = old_depth;
                if (st.d_fms_counter) {
                    cudaErrorCheck(cudaMemcpy(&st.fms, st.d_fms_counter, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
                }
                if (inflight_after == 0ull) {
                    complete_query = true;
                    complete_reason = "post-chunk-found";
                }
            } else if (fusion_post_found_pending_release[static_cast<size_t>(qi)]) {
                requeue_remaining = false;
                if (inflight_after == 0ull) {
                    complete_query = true;
                    complete_reason = "post-chunk-found-drained";
                }
            } else if (requeue_remaining) {
                // The standalone post consumer is intentionally time-sliced.
                // The popped logical chunk was accounted as one pending unit;
                // add one unit for the unfinished suffix that will be requeued.
                ++fusion_post_pending[static_cast<size_t>(qi)];
            } else if (fusion_post_pending[static_cast<size_t>(qi)] == 0ull && inflight_after == 0ull) {
                st.res_size = 0ull;
                st.mapped_depth = static_cast<uint8_t>(rt.num_vq);
                st.active = false;
                st.found_first = false;
                st.dfs_fallback = true;
                st.fallback_depth = old_depth;
                if (st.d_fms_counter) {
                    cudaErrorCheck(cudaMemcpy(&st.fms, st.d_fms_counter, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
                }
                complete_query = true;
                complete_reason = "post-chunks-exhausted";
            }
        }

        if (requeue_remaining) {
            fusion_post_chunk_q.push(requeue_item);
        }

        {
            std::lock_guard<std::mutex> plk(print_mu);
            std::cout << "[EGSM_fusion true-post chunk done] q=" << item.query_id
                      << " row_begin=" << launch_item.chunk.row_begin
                      << " rows=" << (launch_item.chunk.row_end - launch_item.chunk.row_begin)
                      << " original_rows=" << original_chunk_remaining_rows
                      << " target_depth=" << rt.num_vq
                      << " found=" << (found ? "true" : "false")
                      << " found_flag=" << static_cast<unsigned int>(found_flag_host)
                      << " timed_out=" << (chunk_timed_out ? "true" : "false")
                      << " timeout_ms=" << std::fixed << std::setprecision(3) << overlap_opts.plain_timeout_ms
                      << " dfs_kernel_ms=" << std::fixed << std::setprecision(3) << static_cast<double>(dfs_ms);
            if (requeue_remaining) {
                std::cout << " requeue_next_row=" << requeue_next_row
                          << " requeue_rows=" << requeue_item.chunk.remaining_rows();
            }
            std::cout << std::endl;
        }

        record_post_host();
        if (complete_query) {
            {
                std::lock_guard<std::mutex> lk(stat_mu);
                ++priority_completion_count;
            }
            complete_and_refill_slot(qi, complete_reason);
        }
    };
#endif



#ifdef EGSM_FUSION_TRUE_POST_JOIN_QUEUE
    auto run_post_layer_chunk_with_optional_linear = [&](const FusionPostJoinQueueItem& item,
                                                         const egsm_fusion::LinearLowpParams* linear,
                                                         cudaStream_t stream) -> bool {
        if (!layer_post_join) return false;
        const bool has_linear = (linear != nullptr);
        const int qi = item.slot_id;
        if (qi < 0 || qi >= qn) return false;

        QueryRuntime* rt_ptr = nullptr;
        QueryState snapshot;
        QueryFixedPool qpool_snapshot;
        PoolElem new_res = 0ull;
        uint8_t old_depth = item.chunk.depth_begin;
        uint8_t target_depth = item.chunk.target_depth;
        uint8_t next_u = UINT8_MAX;
        uint8_t next_u_min_off = UINT8_MAX;
        unsigned long long kernel_limit = 0ull;
        int global_qid = item.query_id;
        bool valid = false;

        {
            std::lock_guard<std::mutex> lk(state_mu);
            if (slot_occupied[static_cast<size_t>(qi)] &&
                runtimes[static_cast<size_t>(qi)] &&
                runtimes[static_cast<size_t>(qi)]->global_id == item.query_id) {
                QueryRuntime& rt = *runtimes[static_cast<size_t>(qi)];
                QueryState& st = states[static_cast<size_t>(qi)];
                if (!fusion_post_found_pending_release[static_cast<size_t>(qi)] &&
                    !fusion_post_layer_overflow_pending[static_cast<size_t>(qi)] &&
                    st.active && st.res_size > 0ull &&
                    st.mapped_depth == item.chunk.depth_begin &&
                    fusion_post_layer_depth[static_cast<size_t>(qi)] == item.chunk.depth_begin &&
                    fusion_post_layer_target_depth[static_cast<size_t>(qi)] == item.chunk.target_depth &&
                    item.chunk.remaining_rows() > 0ull) {
                    rt_ptr = &rt;
                    snapshot = st;
                    qpool_snapshot = q_pools[static_cast<size_t>(qi)];
                    old_depth = item.chunk.depth_begin;
                    target_depth = item.chunk.target_depth;
                    next_u = fusion_post_layer_next_u[static_cast<size_t>(qi)];
                    next_u_min_off = fusion_post_layer_next_u_min_off[static_cast<size_t>(qi)];
                    new_res = fusion_post_layer_new_res[static_cast<size_t>(qi)];
                    kernel_limit = fusion_post_layer_kernel_limit[static_cast<size_t>(qi)];
                    global_qid = rt.global_id;
                    ++fusion_post_inflight[static_cast<size_t>(qi)];
                    valid = true;
                }
            }
        }
        if (!valid || rt_ptr == nullptr) return false;

        QueryRuntime& rt = *rt_ptr;
        const bool final_layer = find_first && (target_depth == rt.num_vq);
        cudaEvent_t ev_start = nullptr;
        cudaEvent_t ev_stop = nullptr;
        cudaErrorCheck(cudaEventCreate(&ev_start));
        cudaErrorCheck(cudaEventCreate(&ev_stop));

        bool launched_warp_level = false;
        NvtxScope nvtx_layer_chunk_scope(std::string(has_linear ? "fused_post_layer_chunk:q=" : "post_layer_chunk:q=") +
                                         std::to_string(global_qid) +
                                         ":old_depth=" + std::to_string(static_cast<uint32_t>(old_depth)) +
                                         ":target_depth=" + std::to_string(static_cast<uint32_t>(target_depth)) +
                                         ":row_begin=" + std::to_string(item.chunk.row_begin) +
                                         ":rows=" + std::to_string(item.chunk.row_end - item.chunk.row_begin));

        cudaErrorCheck(cudaEventRecord(ev_start, stream));
        if (has_linear) {
            const bool request_warp_level = g_enable_warp_level_fusion;
            if (request_warp_level) {
                launched_warp_level = egsm_fusion::launch_fused_postjoin_linear_lowp_warp_ctx(
                    *linear,
                    rt.d_ctx,
                    snapshot.res,
                    new_res,
                    kernel_limit,
                    snapshot.d_new_res_size,
                    snapshot.order,
                    next_u,
                    next_u_min_off,
                    target_depth,
                    true,
                    snapshot.d_pending_count,
                    snapshot.d_lb_triggered,
                    final_layer,
                    find_first,
                    snapshot.d_find_first_flag,
                    snapshot.d_fms_counter,
                    item.chunk,
                    stream);
            }
            if (!launched_warp_level) {
                egsm_fusion::launch_fused_postjoin_linear_lowp_scheduled_ctx(
                    *linear,
                    rt.d_ctx,
                    snapshot.res,
                    new_res,
                    kernel_limit,
                    snapshot.d_new_res_size,
                    snapshot.order,
                    next_u,
                    next_u_min_off,
                    target_depth,
                    true,
                    snapshot.d_pending_count,
                    snapshot.d_lb_triggered,
                    final_layer,
                    find_first,
                    snapshot.d_find_first_flag,
                    snapshot.d_fms_counter,
                    item.chunk,
                    kFusionBlockWave88Schedule,
                    stream);
            }
        } else {
            egsm_fusion::launch_post_join_chunk_ctx(
                rt.d_ctx,
                snapshot.res,
                new_res,
                kernel_limit,
                snapshot.d_new_res_size,
                snapshot.order,
                next_u,
                next_u_min_off,
                target_depth,
                true,
                snapshot.d_pending_count,
                snapshot.d_lb_triggered,
                final_layer,
                find_first,
                snapshot.d_find_first_flag,
                snapshot.d_fms_counter,
                nullptr,
                neug_model.vocab_size(),
                false,
                false,
                item.chunk,
                stream);
        }
        cudaErrorCheck(cudaEventRecord(ev_stop, stream));
        cudaErrorCheck(cudaStreamSynchronize(stream));
        cudaErrorCheck(cudaGetLastError());

        float kernel_ms = 0.0f;
        cudaErrorCheck(cudaEventElapsedTime(&kernel_ms, ev_start, ev_stop));
        cudaErrorCheck(cudaEventDestroy(ev_start));
        cudaErrorCheck(cudaEventDestroy(ev_stop));

        // The no-linear branch is a plain post-join kernel and must not be
        // included in fused-kernel timing.
        if (has_linear) {
            record_fused_kernel_time(kernel_ms,
                                     launched_warp_level,
                                     launched_warp_level ? -1 : kFusionBlockWave88Schedule,
                                     0u);
        }

        unsigned long long h_new_size = 0ull;
        uint32_t found_flag_host = 0u;
        cudaErrorCheck(cudaMemcpy(&h_new_size, snapshot.d_new_res_size, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        if (snapshot.d_find_first_flag) {
            cudaErrorCheck(cudaMemcpy(&found_flag_host, snapshot.d_find_first_flag, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        }
        const bool found = final_layer && find_first && ((h_new_size > 0ull) || (found_flag_host != 0u));
        const bool overflow = (!final_layer) && kernel_limit > 0ull && h_new_size >= kernel_limit;

        bool complete_query = false;
        bool enqueue_next_layer = false;
        bool request_fallback = false;
        const char* complete_reason = nullptr;
        unsigned long long visible_results = h_new_size;
        unsigned long long pending_after = 0ull;
        unsigned long long inflight_after = 0ull;

        {
            std::lock_guard<std::mutex> lk(state_mu);
            if (!slot_occupied[static_cast<size_t>(qi)] ||
                !runtimes[static_cast<size_t>(qi)] ||
                runtimes[static_cast<size_t>(qi)]->global_id != global_qid) {
                return true;
            }

            QueryState& st = states[static_cast<size_t>(qi)];
            QueryFixedPool& qp = q_pools[static_cast<size_t>(qi)];
            if (fusion_post_pending[static_cast<size_t>(qi)] > 0ull) {
                --fusion_post_pending[static_cast<size_t>(qi)];
            }
            if (fusion_post_inflight[static_cast<size_t>(qi)] > 0ull) {
                --fusion_post_inflight[static_cast<size_t>(qi)];
            }
            if (found) {
                fusion_post_pending[static_cast<size_t>(qi)] = 0ull;
                fusion_post_found_pending_release[static_cast<size_t>(qi)] = true;
            }
            if (overflow) {
                fusion_post_pending[static_cast<size_t>(qi)] = 0ull;
                fusion_post_layer_overflow_pending[static_cast<size_t>(qi)] = true;
                st.dfs_fallback = true;
                st.fallback_depth = old_depth;
            }

            pending_after = fusion_post_pending[static_cast<size_t>(qi)];
            inflight_after = fusion_post_inflight[static_cast<size_t>(qi)];

            if (pending_after == 0ull && inflight_after == 0ull) {
                if (fusion_post_layer_overflow_pending[static_cast<size_t>(qi)]) {
                    fusion_post_found_pending_release[static_cast<size_t>(qi)] = false;
                    fusion_post_layer_overflow_pending[static_cast<size_t>(qi)] = false;
                    request_fallback = true;
                } else {
                    qp.flip();
                    st.res = new_res;
                    st.neugn_ready = false;
                    st.pending_neugn = false;
                    st.pending_join = false;
                    st.res_size = found ? 1ull : h_new_size;
                    visible_results = st.res_size;
                    st.mapped_depth = target_depth;
                    st.order.u[old_depth] = next_u;
                    st.dfs_fallback = false;
                    st.fallback_depth = 0u;

                    fusion_post_found_pending_release[static_cast<size_t>(qi)] = false;
                    fusion_post_layer_depth[static_cast<size_t>(qi)] = 0u;
                    fusion_post_layer_target_depth[static_cast<size_t>(qi)] = 0u;
                    fusion_post_layer_next_u[static_cast<size_t>(qi)] = UINT8_MAX;
                    fusion_post_layer_next_u_min_off[static_cast<size_t>(qi)] = UINT8_MAX;
                    fusion_post_layer_new_res[static_cast<size_t>(qi)] = 0ull;
                    fusion_post_layer_kernel_limit[static_cast<size_t>(qi)] = 0ull;
                    fusion_post_layer_old_rows[static_cast<size_t>(qi)] = 0ull;

                    if (st.res_size == 0ull) {
                        st.active = false;
                        complete_query = true;
                        complete_reason = has_linear
                            ? (launched_warp_level ? "warp-fused-post-layer-empty" : "block-fused-post-layer-empty")
                            : "post-layer-empty";
                    } else if (find_first && st.mapped_depth >= rt.num_vq) {
                        st.found_first = true;
                        st.active = false;
                        st.res_size = 1ull;
                        visible_results = 1ull;
                        complete_query = true;
                        complete_reason = has_linear
                            ? (launched_warp_level ? "warp-fused-post-layer-found" : "block-fused-post-layer-found")
                            : "post-layer-found";
                    } else if (st.mapped_depth >= rt.num_vq) {
                        st.active = false;
                        complete_query = true;
                        complete_reason = has_linear
                            ? (launched_warp_level ? "warp-fused-post-layer-complete" : "block-fused-post-layer-complete")
                            : "post-layer-complete";
                    } else {
                        enqueue_next_layer = st.active && st.res_size > 0ull && st.mapped_depth >= cap_depth(qi) && st.mapped_depth < rt.num_vq;
                    }
                }
            }

            if (find_first && st.d_fms_counter) {
                cudaErrorCheck(cudaMemcpy(&st.fms, st.d_fms_counter, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
            }
        }

        {
            std::lock_guard<std::mutex> lk(stat_mu);
            join_kernel_total_ms += static_cast<double>(kernel_ms);
        }

        {
            std::lock_guard<std::mutex> plk(print_mu);
            if (has_linear) {
                std::cout << (launched_warp_level ? "[EGSM_fusion warp-fused TC-linear+post layer chunk done] q=" : "[EGSM_fusion block-fused TC-linear+post layer chunk done] q=");
            } else {
                std::cout << "[EGSM_fusion post-layer chunk done] q=";
            }
            std::cout << global_qid
                      << " old_depth=" << static_cast<uint32_t>(old_depth)
                      << " target_depth=" << static_cast<uint32_t>(target_depth)
                      << " next_u=" << static_cast<uint32_t>(next_u)
                      << " row_begin=" << item.chunk.row_begin
                      << " rows=" << (item.chunk.row_end - item.chunk.row_begin)
                      << " accumulated_rows=" << visible_results
                      << " pending=" << pending_after
                      << " inflight=" << inflight_after
                      << " found_flag=" << static_cast<unsigned int>(found_flag_host)
                      << " overflow=" << (overflow ? "true" : "false")
                      << " kernel_ms=" << std::fixed << std::setprecision(3) << static_cast<double>(kernel_ms);
            if (has_linear) {
                std::cout << " linear_shape=(" << linear->m << "," << linear->k << "," << linear->n << ")";
            }
            std::cout << std::endl;

            if (request_fallback) {
                std::cout << "[EGSM_fusion post-layer chunk overflow] q=" << global_qid
                          << " old_depth=" << static_cast<uint32_t>(old_depth)
                          << " attempted_target_depth=" << static_cast<uint32_t>(target_depth)
                          << " accumulated_rows=" << h_new_size
                          << " kernel_limit=" << kernel_limit
                          << " -> requeue-for-dfs-fallback"
                          << std::endl;
            }
        }

        if (request_fallback) {
            post_ready_q.push(qi);
        } else if (enqueue_next_layer) {
            enqueue_post_layer_chunks(qi, has_linear ? "fused-post-layer-next" : "post-layer-next");
        } else if (complete_query) {
            if (find_first) {
                std::lock_guard<std::mutex> lk(stat_mu);
                ++priority_completion_count;
            }
            complete_and_refill_slot(qi, complete_reason);
        }
        return true;
    };

#endif

#ifdef EGSM_FUSION_TRUE_POST_JOIN_QUEUE
    FusedLinearCallbackState fused_linear_cb_state;
    fused_linear_cb_state.try_run = [&](const egsm_fusion::LinearLowpParams& linear, cudaStream_t stream) -> bool {
        g_fusion_callback_calls.fetch_add(1ull, std::memory_order_relaxed);
        const int pop_attempts = getFusionQueuePopAttempts();
        // This is intentionally best-effort: if the post queue is empty,
        // run_linear_lowp_or_fused falls back to the original lowp Linear.
        // --layer mode fuses exactly one post-layer chunk with this Linear.
        // A whole layer is represented by multiple chunks in fusion_post_chunk_q;
        // the state is committed only after all chunks of that layer drain.
        if (layer_post_join) {
            for (int attempt = 0; attempt < pop_attempts; ++attempt) {
                FusionPostJoinQueueItem layer_item;
                if (!fusion_post_chunk_q.try_pop(layer_item)) {
                    g_fusion_queue_empty_misses.fetch_add(1ull, std::memory_order_relaxed);
                    return false;
                }
                if (run_post_layer_chunk_with_optional_linear(layer_item, &linear, stream)) return true;
            }
            g_fusion_invalid_chunk_skips.fetch_add(1ull, std::memory_order_relaxed);
            return false;
        }
        for (int attempt = 0; attempt < pop_attempts; ++attempt) {
            FusionPostJoinQueueItem item;
            if (!fusion_post_chunk_q.try_pop(item)) {
                g_fusion_queue_empty_misses.fetch_add(1ull, std::memory_order_relaxed);
                return false;
            }

            const int qi = item.slot_id;
            if (qi < 0 || qi >= qn) {
                g_fusion_invalid_chunk_skips.fetch_add(1ull, std::memory_order_relaxed);
                continue;
            }

            QueryRuntime* rt_ptr = nullptr;
            QueryState snapshot;
            QueryFixedPool qpool_snapshot;
            uint8_t old_depth = item.chunk.depth_begin;
            bool valid = false;
            {
                std::lock_guard<std::mutex> lk(state_mu);
                if (slot_occupied[static_cast<size_t>(qi)] &&
                    runtimes[static_cast<size_t>(qi)] &&
                    runtimes[static_cast<size_t>(qi)]->global_id == item.query_id) {
                    QueryState& st = states[static_cast<size_t>(qi)];
                    if (!fusion_post_found_pending_release[static_cast<size_t>(qi)] &&
                        st.active && st.res_size > 0ull &&
                        st.mapped_depth == item.chunk.depth_begin &&
                        st.mapped_depth < runtimes[static_cast<size_t>(qi)]->num_vq) {
                        rt_ptr = runtimes[static_cast<size_t>(qi)].get();
                        snapshot = st;
                        qpool_snapshot = q_pools[static_cast<size_t>(qi)];
                        old_depth = snapshot.mapped_depth;
                        ++fusion_post_inflight[static_cast<size_t>(qi)];
                        valid = true;
                    }
                }
            }
            if (!valid || rt_ptr == nullptr) {
                g_fusion_invalid_chunk_skips.fetch_add(1ull, std::memory_order_relaxed);
                continue;
            }

            QueryRuntime& rt = *rt_ptr;
            adaptive_fusion::Decision adaptive_decision;
            adaptive_fusion::Kind adaptive_kind = adaptive_fusion::Kind::None;
            FusionPostJoinQueueItem launch_item = item;
            const bool experiment_enabled = g_fusion_experiment_config.enabled();
            egsm_fusion::experiment::Decision experiment_decision{};
            if (experiment_enabled) {
                const int remaining_depth = std::max<int>(
                    1,
                    static_cast<int>(rt.num_vq) -
                        static_cast<int>(item.chunk.depth_begin));
                experiment_decision = egsm_fusion::experiment::choose_launch(
                    g_fusion_experiment_config,
                    linear.m,
                    linear.k,
                    linear.n,
                    item.chunk.remaining_rows(),
                    remaining_depth);
                const int reason_index = static_cast<int>(experiment_decision.reason);
                if (reason_index >= 0 &&
                    reason_index < static_cast<int>(g_fusion_experiment_reason_counts.size())) {
                    g_fusion_experiment_reason_counts[static_cast<size_t>(reason_index)]
                        .fetch_add(1ull, std::memory_order_relaxed);
                }
                if (experiment_decision.kind == egsm_fusion::experiment::LaunchKind::Block) {
                    g_fusion_experiment_block_selected.fetch_add(1ull, std::memory_order_relaxed);
                    if (experiment_decision.block_schedule >= 0 &&
                        experiment_decision.block_schedule < static_cast<int>(g_fusion_experiment_block_schedule_selected.size())) {
                        g_fusion_experiment_block_schedule_selected[
                            static_cast<size_t>(experiment_decision.block_schedule)]
                            .fetch_add(1ull, std::memory_order_relaxed);
                    }
                    adaptive_kind = adaptive_fusion::Kind::Block;
                } else {
                    const unsigned int linear_warps = experiment_decision.split.linear_warps;
                    if (linear_warps < g_fusion_experiment_warp_selected.size()) {
                        g_fusion_experiment_warp_selected[linear_warps]
                            .fetch_add(1ull, std::memory_order_relaxed);
                    }
                    adaptive_kind = adaptive_fusion::Kind::PanelWarp;
                }
            }
            const bool adaptive_enabled = !experiment_enabled &&
                g_enable_adaptive_warp_fusion && g_enable_warp_level_fusion;
            if (adaptive_enabled) {
                adaptive_decision = adaptive_warp_model.choose(linear, item.chunk, static_cast<uint8_t>(rt.num_vq), true);
                adaptive_kind = adaptive_decision.kind;
                if (adaptive_kind == adaptive_fusion::Kind::None || adaptive_decision.fuse_rows == 0ull) {
                    {
                        std::lock_guard<std::mutex> lk(state_mu);
                        if (qi >= 0 && qi < qn && fusion_post_inflight[static_cast<size_t>(qi)] > 0ull) {
                            --fusion_post_inflight[static_cast<size_t>(qi)];
                        }
                    }
                    g_fusion_adaptive_skip_misses.fetch_add(1ull, std::memory_order_relaxed);
                    fusion_post_chunk_q.push(item);
                    {
                        std::lock_guard<std::mutex> plk(print_mu);
                        std::cout << "[EGSM_fusion adaptive-fusion skip] q=" << item.query_id
                                  << " linear_shape=(" << linear.m << "," << linear.k << "," << linear.n << ")"
                                  << " post_rows=" << item.chunk.remaining_rows()
                                  << " remaining_depth=" << (static_cast<int>(rt.num_vq) - static_cast<int>(item.chunk.depth_begin))
                                  << " reason=no-profitable-fusion" << std::endl;
                    }
                    return false;
                }
                const unsigned long long begin = item.chunk.remaining_begin();
                const unsigned long long original_rows = item.chunk.remaining_rows();
                const unsigned long long fuse_rows = std::min<unsigned long long>(adaptive_decision.fuse_rows, original_rows);
                launch_item.chunk.row_begin = begin;
                launch_item.chunk.next_row = begin;
                launch_item.chunk.row_end = begin + fuse_rows;
            }
            const PoolElem new_res = qpool_snapshot.next();
            const unsigned long long final_limit = 1ull;
            unsigned long long final_size = 0ull;
            uint32_t found_flag_host = 0u;

            cudaEvent_t fused_start = nullptr;
            cudaEvent_t fused_stop = nullptr;
            cudaErrorCheck(cudaEventCreate(&fused_start));
            cudaErrorCheck(cudaEventCreate(&fused_stop));
            cudaErrorCheck(cudaMemsetAsync(snapshot.d_new_res_size, 0u, sizeof(unsigned long long), stream));
            if (snapshot.d_find_first_flag) {
                cudaErrorCheck(cudaMemsetAsync(snapshot.d_find_first_flag, 0u, sizeof(uint32_t), stream));
            }

            bool launched_warp_level = false;
            bool launched_block_level = false;
            unsigned long long *d_first_unfinished_local = nullptr;
            const unsigned long long original_chunk_remaining_rows = item.chunk.remaining_rows();
            const unsigned long long chunk_remaining_rows = launch_item.chunk.remaining_rows();
            unsigned long long attempted_rows_by_warp_fusion = 0ull;
            unsigned long long first_unfinished_local = chunk_remaining_rows;
            const bool selected_warp_path = experiment_enabled
                ? (experiment_decision.kind == egsm_fusion::experiment::LaunchKind::Warp)
                : (adaptive_enabled &&
                   (adaptive_kind == adaptive_fusion::Kind::OldWarp ||
                    adaptive_kind == adaptive_fusion::Kind::PanelWarp));
            if (selected_warp_path && chunk_remaining_rows > 0ull) {
                cudaErrorCheck(cudaMalloc(&d_first_unfinished_local, sizeof(unsigned long long)));
                cudaErrorCheck(cudaMemcpyAsync(d_first_unfinished_local,
                                               &chunk_remaining_rows,
                                               sizeof(unsigned long long),
                                               cudaMemcpyHostToDevice,
                                               stream));
            }

            NvtxScope nvtx_fused_scope(std::string(selected_warp_path ? "warp_fused_tc_linear_postjoin:q=" : "block_fused_tc_linear_postjoin:q=") +
                                       std::to_string(item.query_id) +
                                       ":row_begin=" + std::to_string(launch_item.chunk.row_begin) +
                                       ":rows=" + std::to_string(launch_item.chunk.row_end - launch_item.chunk.row_begin));

            cudaErrorCheck(cudaEventRecord(fused_start, stream));
            if (selected_warp_path && d_first_unfinished_local != nullptr) {
                if (experiment_enabled) {
                    launched_warp_level =
                        egsm_fusion::launch_fused_postjoin_linear_lowp_warp_split_experiment_ctx(
                            linear,
                            rt.d_ctx,
                            snapshot.res,
                            new_res,
                            final_limit,
                            snapshot.d_new_res_size,
                            snapshot.order,
                            UINT8_MAX,
                            UINT8_MAX,
                            static_cast<uint8_t>(rt.num_vq),
                            true,
                            snapshot.d_pending_count,
                            snapshot.d_lb_triggered,
                            true,
                            true,
                            snapshot.d_find_first_flag,
                            snapshot.d_fms_counter,
                            launch_item.chunk,
                            experiment_decision.split.linear_warps,
                            experiment_decision.split.dfs_warps,
                            d_first_unfinished_local,
                            &attempted_rows_by_warp_fusion,
                            stream);
                } else if (adaptive_kind == adaptive_fusion::Kind::PanelWarp) {
#ifndef EGSM_FUSION_WARP_LEVEL_DISABLE_PANEL_KERNEL
                    launched_warp_level =
                        egsm_fusion::launch_fused_postjoin_linear_lowp_warp_preemptive_panel_ctx(
                            linear,
                            rt.d_ctx,
                            snapshot.res,
                            new_res,
                            final_limit,
                            snapshot.d_new_res_size,
                            snapshot.order,
                            UINT8_MAX,
                            UINT8_MAX,
                            static_cast<uint8_t>(rt.num_vq),
                            true,
                            snapshot.d_pending_count,
                            snapshot.d_lb_triggered,
                            true,
                            true,
                            snapshot.d_find_first_flag,
                            snapshot.d_fms_counter,
                            launch_item.chunk,
                            d_first_unfinished_local,
                            &attempted_rows_by_warp_fusion,
                            stream);
#endif
                } else {
                    launched_warp_level =
                        egsm_fusion::launch_fused_postjoin_linear_lowp_warp_preemptive_ctx(
                            linear,
                            rt.d_ctx,
                            snapshot.res,
                            new_res,
                            final_limit,
                            snapshot.d_new_res_size,
                            snapshot.order,
                            UINT8_MAX,
                            UINT8_MAX,
                            static_cast<uint8_t>(rt.num_vq),
                            true,
                            snapshot.d_pending_count,
                            snapshot.d_lb_triggered,
                            true,
                            true,
                            snapshot.d_find_first_flag,
                            snapshot.d_fms_counter,
                            launch_item.chunk,
                            d_first_unfinished_local,
                            &attempted_rows_by_warp_fusion,
                            stream);
                }
                if (experiment_enabled && launched_warp_level) {
                    const unsigned int linear_warps =
                        experiment_decision.split.linear_warps;
                    if (linear_warps < g_fusion_experiment_warp_launched.size()) {
                        g_fusion_experiment_warp_launched[linear_warps]
                            .fetch_add(1ull, std::memory_order_relaxed);
                    }
                }
            }
            const bool strict_warp_miss =
                experiment_enabled && selected_warp_path &&
                g_fusion_experiment_config.mode ==
                    egsm_fusion::experiment::Mode::WarpOnly;
            if (!launched_warp_level && strict_warp_miss) {
                g_fusion_experiment_strict_warp_miss.fetch_add(1ull, std::memory_order_relaxed);
                if (d_first_unfinished_local != nullptr) {
                    cudaErrorCheck(cudaFree(d_first_unfinished_local));
                    d_first_unfinished_local = nullptr;
                }
                cudaErrorCheck(cudaEventRecord(fused_stop, stream));
                cudaErrorCheck(cudaStreamSynchronize(stream));
                cudaErrorCheck(cudaEventDestroy(fused_start));
                cudaErrorCheck(cudaEventDestroy(fused_stop));
                {
                    std::lock_guard<std::mutex> lk(state_mu);
                    if (qi >= 0 && qi < qn && fusion_post_inflight[static_cast<size_t>(qi)] > 0ull) {
                        --fusion_post_inflight[static_cast<size_t>(qi)];
                    }
                }
                fusion_post_chunk_q.push(item);
                return false;
            }
            if (!launched_warp_level) {
                if (selected_warp_path) {
                    g_fusion_warp_launch_fail_to_block.fetch_add(1ull, std::memory_order_relaxed);
                }
                if (d_first_unfinished_local != nullptr) {
                    cudaErrorCheck(cudaFree(d_first_unfinished_local));
                    d_first_unfinished_local = nullptr;
                }
                launched_block_level = true;
                egsm_fusion::launch_fused_postjoin_linear_lowp_scheduled_ctx(
                    linear,
                    rt.d_ctx,
                    snapshot.res,
                    new_res,
                    final_limit,
                    snapshot.d_new_res_size,
                    snapshot.order,
                    UINT8_MAX,
                    UINT8_MAX,
                    static_cast<uint8_t>(rt.num_vq),
                    true,
                    snapshot.d_pending_count,
                    snapshot.d_lb_triggered,
                    true,
                    true,
                    snapshot.d_find_first_flag,
                    snapshot.d_fms_counter,
                    launch_item.chunk,
                    experiment_enabled
                        ? experiment_decision.block_schedule
                        : kFusionBlockWave88Schedule,
                    stream);
                if (experiment_enabled) {
                    g_fusion_experiment_block_launched.fetch_add(1ull, std::memory_order_relaxed);
                    if (experiment_decision.block_schedule >= 0 &&
                        experiment_decision.block_schedule < static_cast<int>(g_fusion_experiment_block_schedule_launched.size())) {
                        g_fusion_experiment_block_schedule_launched[
                            static_cast<size_t>(experiment_decision.block_schedule)]
                            .fetch_add(1ull, std::memory_order_relaxed);
                    }
                }
                if (adaptive_enabled) {
                    adaptive_kind = adaptive_fusion::Kind::Block;
                    const unsigned int n_tiles128 = static_cast<unsigned int>((static_cast<unsigned long long>(linear.n) + 127ull) / 128ull);
                    adaptive_decision.linear_blocks = static_cast<unsigned int>((static_cast<unsigned long long>(linear.m) + 63ull) / 64ull) * n_tiles128;
                }
            }
            cudaErrorCheck(cudaEventRecord(fused_stop, stream));
            cudaErrorCheck(cudaStreamSynchronize(stream));

            float fused_ms = 0.0f;
            cudaErrorCheck(cudaEventElapsedTime(&fused_ms, fused_start, fused_stop));
            cudaErrorCheck(cudaEventDestroy(fused_start));
            cudaErrorCheck(cudaEventDestroy(fused_stop));

            // Count only a successfully launched fused kernel.  Queue
            // management, memset, host scheduling, memcpy and fallback-only
            // work are outside this CUDA-event interval or excluded here.
            if (launched_warp_level || launched_block_level) {
                const int timed_block_schedule =
                    (!launched_warp_level && experiment_enabled)
                        ? experiment_decision.block_schedule
                        : (!launched_warp_level ? kFusionBlockWave88Schedule : -1);
                const unsigned int timed_linear_warps =
                    (launched_warp_level && experiment_enabled)
                        ? experiment_decision.split.linear_warps
                        : 0u;
                record_fused_kernel_time(fused_ms,
                                         launched_warp_level,
                                         timed_block_schedule,
                                         timed_linear_warps);
            }

            if (adaptive_enabled && adaptive_kind != adaptive_fusion::Kind::None) {
                adaptive_warp_model.update_fused(adaptive_kind,
                                                 adaptive_decision.linear_blocks,
                                                 launch_item.chunk.depth_begin,
                                                 static_cast<uint8_t>(rt.num_vq),
                                                 launch_item.chunk.remaining_rows(),
                                                 adaptive_decision.pred_linear_ms,
                                                 adaptive_decision.pred_dfs_ms,
                                                 static_cast<double>(fused_ms));
            }

            if (launched_warp_level && d_first_unfinished_local != nullptr) {
                cudaErrorCheck(cudaMemcpy(&first_unfinished_local,
                                          d_first_unfinished_local,
                                          sizeof(unsigned long long),
                                          cudaMemcpyDeviceToHost));
                cudaErrorCheck(cudaFree(d_first_unfinished_local));
                d_first_unfinished_local = nullptr;
            }

            cudaErrorCheck(cudaMemcpy(&final_size, snapshot.d_new_res_size, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
            if (snapshot.d_find_first_flag) {
                cudaErrorCheck(cudaMemcpy(&found_flag_host, snapshot.d_find_first_flag, sizeof(uint32_t), cudaMemcpyDeviceToHost));
            }
            const bool found = (final_size > 0ull) || (found_flag_host != 0u);

            bool requeue_remaining = false;
            FusionPostJoinQueueItem requeue_item = item;
            const unsigned long long launch_begin = launch_item.chunk.remaining_begin();
            unsigned long long requeue_next_row = launch_item.chunk.row_end;
            if (adaptive_enabled && !found && launch_item.chunk.row_end < item.chunk.row_end) {
                requeue_item.chunk.next_row = launch_item.chunk.row_end;
                requeue_remaining = !requeue_item.chunk.empty();
            }
            if (launched_warp_level && !found && chunk_remaining_rows > 0ull) {
                unsigned long long unfinished_local = chunk_remaining_rows;
                if (first_unfinished_local < unfinished_local) {
                    unfinished_local = first_unfinished_local;
                } else if (attempted_rows_by_warp_fusion < chunk_remaining_rows) {
                    unfinished_local = attempted_rows_by_warp_fusion;
                }
                if (unfinished_local < chunk_remaining_rows) {
                    requeue_next_row = launch_begin + unfinished_local;
                    requeue_item.chunk.next_row = requeue_next_row;
                    requeue_remaining = !requeue_item.chunk.empty();
                }
            }

            bool complete_query = false;
            const char* complete_reason = nullptr;
            {
                std::lock_guard<std::mutex> lk(state_mu);
                if (!slot_occupied[static_cast<size_t>(qi)] ||
                    !runtimes[static_cast<size_t>(qi)] ||
                    runtimes[static_cast<size_t>(qi)]->global_id != item.query_id) {
                    return true; // Linear was still computed; the stale chunk was consumed.
                }

                QueryState& st = states[static_cast<size_t>(qi)];
                if (fusion_post_pending[static_cast<size_t>(qi)] > 0ull) {
                    --fusion_post_pending[static_cast<size_t>(qi)];
                }
                if (fusion_post_inflight[static_cast<size_t>(qi)] > 0ull) {
                    --fusion_post_inflight[static_cast<size_t>(qi)];
                }
                const unsigned long long inflight_after = fusion_post_inflight[static_cast<size_t>(qi)];

                if (found) {
                    fusion_post_pending[static_cast<size_t>(qi)] = 0ull;
                    fusion_post_found_pending_release[static_cast<size_t>(qi)] = true;
                    q_pools[static_cast<size_t>(qi)].flip();
                    st.res = new_res;
                    st.res_size = 1ull;
                    st.mapped_depth = static_cast<uint8_t>(rt.num_vq);
                    st.active = false;
                    st.found_first = true;
                    st.dfs_fallback = true;
                    st.fallback_depth = old_depth;
                    if (st.d_fms_counter) {
                        cudaErrorCheck(cudaMemcpy(&st.fms, st.d_fms_counter, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
                    }
                    if (inflight_after == 0ull) {
                        complete_query = true;
                        complete_reason = launched_warp_level ? "warp-fused-post-chunk-found" : "block-fused-post-chunk-found";
                    }
                    requeue_remaining = false;
                } else if (fusion_post_found_pending_release[static_cast<size_t>(qi)]) {
                    requeue_remaining = false;
                    if (inflight_after == 0ull) {
                        complete_query = true;
                        complete_reason = launched_warp_level ? "warp-fused-post-chunk-found-drained" : "block-fused-post-chunk-found-drained";
                    }
                } else if (requeue_remaining) {
                    // The warp-level fused kernel intentionally yielded the DFS
                    // side when the Linear warp-group completed.  Reinsert the
                    // unfinished suffix as a post-join chunk.  We first removed
                    // the popped chunk from pending; adding this suffix keeps the
                    // query live without forcing the Linear call to wait for DFS.
                    ++fusion_post_pending[static_cast<size_t>(qi)];
                } else if (fusion_post_pending[static_cast<size_t>(qi)] == 0ull && inflight_after == 0ull) {
                    st.res_size = 0ull;
                    st.mapped_depth = static_cast<uint8_t>(rt.num_vq);
                    st.active = false;
                    st.found_first = false;
                    st.dfs_fallback = true;
                    st.fallback_depth = old_depth;
                    if (st.d_fms_counter) {
                        cudaErrorCheck(cudaMemcpy(&st.fms, st.d_fms_counter, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
                    }
                    complete_query = true;
                    complete_reason = launched_warp_level ? "warp-fused-post-chunks-exhausted" : "block-fused-post-chunks-exhausted";
                }
            }

            if (requeue_remaining) {
                fusion_post_chunk_q.push(requeue_item);
            }

            {
                std::lock_guard<std::mutex> plk(print_mu);
                std::cout << (launched_warp_level ? "[EGSM_fusion warp-fused TC-linear+post chunk done] q=" : "[EGSM_fusion block-fused TC-linear+post chunk done] q=") << item.query_id
                          << " row_begin=" << launch_item.chunk.row_begin
                          << " rows=" << (launch_item.chunk.row_end - launch_item.chunk.row_begin)
                          << " original_rows=" << original_chunk_remaining_rows
                          << " target_depth=" << rt.num_vq
                          << " found=" << (found ? "true" : "false")
                          << " found_flag=" << static_cast<unsigned int>(found_flag_host)
                          << " fused_kernel_ms=" << std::fixed << std::setprecision(3) << static_cast<double>(fused_ms)
                          << " linear_shape=(" << linear.m << "," << linear.k << "," << linear.n << ")";
                if (adaptive_enabled) {
                    std::cout << " adaptive_kind=" << adaptive_fusion::kind_name(adaptive_kind)
                              << " pred_linear_ms=" << std::fixed << std::setprecision(3) << adaptive_decision.pred_linear_ms
                              << " pred_dfs_ms=" << adaptive_decision.pred_dfs_ms
                              << " pred_gain_ms=" << adaptive_decision.pred_gain_ms
                              << " opportune_rows=" << adaptive_decision.fuse_rows;
                }
                if (launched_warp_level) {
                    std::cout << " attempted_rows=" << attempted_rows_by_warp_fusion
                              << " first_unfinished_local=" << first_unfinished_local;
                }
                if (requeue_remaining) {
                    std::cout << " requeue_next_row=" << requeue_next_row
                              << " requeue_rows=" << requeue_item.chunk.remaining_rows();
                }
                std::cout << std::endl;
            }

            if (complete_query) {
                {
                    std::lock_guard<std::mutex> lk(stat_mu);
                    ++priority_completion_count;
                }
                complete_and_refill_slot(qi, complete_reason);
            }
            return true;
        }
        return false;
    };
    fused_linear_cb_state.allow_cuda_graph_replay = [&]() -> bool {
        // Only replay/capture the pure NeuGN decoder when no post-join chunk is
        // available.  If a chunk exists, the Linear callback must stay dynamic so
        // adaptive block/warp/panel fusion can consume the current post-join work.
        return fusion_post_chunk_q.empty();
    };

    g_neugn_fusion_ctx.enable_kernel_fusion = true;
    g_neugn_fusion_ctx.user_data = &fused_linear_cb_state;
    g_neugn_fusion_ctx.allow_cuda_graph_replay = fused_linear_graph_replay_bridge;
    g_neugn_fusion_ctx.enter_cuda_graph_capture_region = fused_linear_graph_capture_enter_bridge;
    g_neugn_fusion_ctx.leave_cuda_graph_capture_region = fused_linear_graph_capture_leave_bridge;
    g_neugn_fusion_ctx.try_run_fused_linear_postjoin = fused_linear_callback_bridge;
#endif

    // Validate a prefix NeuGN task after batched inference and before launching
    // the join layer.  The prefix-ready queue may contain stale or duplicate slot
    // ids when a slot is requeued quickly.  Without this guard a stale task can
    // expand a query that has already reached neug_depth and has already been
    // handed to the true post-join queue.
    auto prefix_task_still_current = [&](const MQPrefixNeuGNTask& task) -> bool {
        const int qi = task.qi;
        std::lock_guard<std::mutex> lk(state_mu);
        if (qi < 0 || qi >= qn) return false;
        if (!slot_occupied[static_cast<size_t>(qi)] || !runtimes[static_cast<size_t>(qi)]) return false;
        if (runtimes[static_cast<size_t>(qi)].get() != task.rt) return false;
        const QueryState& st = states[static_cast<size_t>(qi)];
        if (!st.active || st.res_size == 0ull) return false;
        if (st.res != task.res || st.res_size != task.res_size) return false;
        if (st.mapped_depth != task.mapped_depth) return false;
        if (st.mapped_depth >= cap_depth(qi)) return false;
        if (st.mapped_depth >= runtimes[static_cast<size_t>(qi)]->num_vq) return false;
        return true;
    };

    // Fill the initial active slots only.  Subsequent query loading is triggered
    // by per-slot completion, so q2 can start as soon as q0 finishes, without
    // waiting for q1.
    for (int qi = 0; qi < qn && !worker_error.load(); ++qi) {
        refill_slot_until_scheduled(qi);
    }

    auto producer_worker = [&]() {
        NvtxScope nvtx_worker_scope("worker:streaming-producer");
        const auto producer_start = Clock::now();
        auto record_producer_wait = [&](const Clock::time_point& wait_start) {
            std::lock_guard<std::mutex> lk(stat_mu);
            producer_wait_ms += elapsed_ms_since(wait_start);
        };
        cudaErrorCheck(cudaSetDevice(current_device));
        while (!worker_error.load(std::memory_order_acquire)) {
            if (completed_queries.load(std::memory_order_acquire) >= total_queries) break;
            int first_qi = -1;
            {
                const auto wait_start = Clock::now();
                if (!prefix_ready_q.wait_pop_for(first_qi, 100)) {
                    record_producer_wait(wait_start);
                    continue;
                }
                record_producer_wait(wait_start);
            }

            std::vector<int> batch_qis;
            std::vector<unsigned char> seen_slot(static_cast<size_t>(qn), 0u);
            auto try_add_prefix_slot = [&](int cand_qi) {
                if (cand_qi < 0 || cand_qi >= qn) return;
                if (seen_slot[static_cast<size_t>(cand_qi)]) return;
                if (!needs_prefix(cand_qi)) return;
                seen_slot[static_cast<size_t>(cand_qi)] = 1u;
                batch_qis.push_back(cand_qi);
            };
            try_add_prefix_slot(first_qi);
            if (batch_neugn) {
                for (int drain = 1; drain < qn; ++drain) {
                    int extra_qi = -1;
                    const auto wait_start = Clock::now();
                    if (!prefix_ready_q.wait_pop_for(extra_qi, 0)) {
                        record_producer_wait(wait_start);
                        break;
                    }
                    record_producer_wait(wait_start);
                    try_add_prefix_slot(extra_qi);
                }
            }
            if (batch_qis.empty()) continue;

            std::vector<MQPrefixNeuGNTask> tasks;
            tasks.reserve(batch_qis.size());
            for (int qi : batch_qis) {
                if (!needs_prefix(qi)) continue;
                PoolElem res = 0ull;
                unsigned long long res_size = 0ull;
                uint8_t mapped_depth = 0u;
                uint8_t next_u = UINT8_MAX;
                uint8_t next_u_min_off = UINT8_MAX;
                InitialOrder order{};
                std::memset(&order, UINT8_MAX, sizeof(uint8_t) * MAX_VCOUNT);
                if (!build_prefix_compact_snapshot(qi, res, res_size, mapped_depth, next_u, next_u_min_off, order)) continue;
                MQPrefixNeuGNTask task;
                task.qi = qi;
                task.rt = runtimes[static_cast<size_t>(qi)].get();
                task.order = order;
                task.res = res;
                task.res_size = res_size;
                task.mapped_depth = mapped_depth;
                task.next_u = next_u;
                task.next_u_min_off = next_u_min_off;
                tasks.push_back(std::move(task));
            }
            if (tasks.empty()) continue;

            std::cout << "[Producer] begin "
                      << (batch_neugn ? "MQ prefix batch" : "single-query prefix")
                      << " slots=";
            for (size_t i = 0; i < tasks.size(); ++i) {
                if (i) std::cout << ",";
                std::cout << tasks[i].qi << "(q=" << display_qid(tasks[i].qi)
                          << ",d=" << static_cast<uint32_t>(tasks[i].mapped_depth) << ")";
            }
            std::cout << std::endl;

            prefix_pressure_host.fetch_add(static_cast<unsigned int>(tasks.size()), std::memory_order_acq_rel);
            if (batch_neugn) {
                double t_ms = 0.0, b_ms = 0.0, i_ms = 0.0, g_ms = 0.0;
                build_compact_scores_ctx_batch(tasks, neug_model, t_ms, b_ms, i_ms, g_ms, deferred_free, neug_stream);
                {
                    std::lock_guard<std::mutex> lk(stat_mu);
                    neugn_total_ms += t_ms;
                    neugn_build_ms += b_ms;
                    neugn_infer_ms += i_ms;
                    neugn_gather_ms += g_ms;
                }
            } else {
                for (auto& task : tasks) {
                    double t_ms = 0.0, b_ms = 0.0, i_ms = 0.0, g_ms = 0.0;
                    task.use_compact = build_compact_scores_ctx(
                        *task.rt, task.order, task.res, task.res_size, task.mapped_depth,
                        task.next_u, task.next_u_min_off, neug_model, task.compact,
                        t_ms, b_ms, i_ms, g_ms, deferred_free, neug_stream);
                    task.total_ms = t_ms;
                    {
                        std::lock_guard<std::mutex> lk(stat_mu);
                        neugn_total_ms += t_ms;
                        neugn_build_ms += b_ms;
                        neugn_infer_ms += i_ms;
                        neugn_gather_ms += g_ms;
                    }
                }
            }

            for (auto& task : tasks) {
                const int qi = task.qi;
                std::cout << "[Producer] NeuGN done slot=" << qi
                          << " q=" << display_qid(qi)
                          << " old_depth=" << static_cast<uint32_t>(task.mapped_depth)
                          << " target_depth=" << static_cast<uint32_t>(task.mapped_depth + 1u)
                          << " use_neug_actual=" << (task.use_compact ? "true" : "false")
                          << " total_ms=" << std::fixed << std::setprecision(3) << task.total_ms
                          << std::endl;

                if (!prefix_task_still_current(task)) {
                    if (task.use_compact) deferred_free.add_compact(task.compact);
                    std::lock_guard<std::mutex> plk(print_mu);
                    std::cout << "[Producer] skip stale prefix task slot=" << qi
                              << " q=" << display_qid(qi)
                              << " snapshot_depth=" << static_cast<uint32_t>(task.mapped_depth)
                              << " reason=slot/depth/frontier changed"
                              << std::endl;
                    continue;
                }

                run_join_layer_ctx(qi, "prefix-producer", task.use_compact, task.use_compact ? &task.compact : nullptr,
                                   prefix_join_stream, true);
                if (task.use_compact) deferred_free.add_compact(task.compact);

                if (needs_prefix(qi)) {
                    prefix_ready_q.push(qi);
                } else if (needs_post(qi)) {
                    std::cout << "[Producer] prefix complete slot=" << qi
                              << " q=" << display_qid(qi)
#ifdef EGSM_FUSION_TRUE_POST_JOIN_QUEUE
                              << (layer_post_join ? " -> enqueue layer-by-layer post join" : " -> enqueue true post-join chunks") << std::endl;
                    if (layer_post_join) {
                        if (!enqueue_post_layer_chunks(qi, "prefix-complete")) {
                            complete_and_refill_slot(qi, "post-layer-empty");
                        }
                    } else if (!enqueue_true_post_join_chunks(qi, "prefix-complete")) {
                        complete_and_refill_slot(qi, "post-empty");
                    }
#else
                              << " -> enqueue post consumer" << std::endl;
                    post_ready_q.push(qi);
#endif
                } else {
                    std::cout << "[Producer] finish slot=" << qi
                              << " q=" << display_qid(qi)
                              << " without post enqueue" << std::endl;
                    complete_and_refill_slot(qi, "prefix-finished");
                }
            }
            prefix_pressure_host.fetch_sub(static_cast<unsigned int>(tasks.size()), std::memory_order_acq_rel);
        }
        producer_done.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(stat_mu);
            producer_wall_ms += elapsed_ms_since(producer_start);
        }
        std::cout << "[Producer] done: no more prefix work" << std::endl;
    };

    auto consumer_worker = [&]() {
        NvtxScope nvtx_worker_scope("worker:streaming-consumer");
        const auto consumer_start = Clock::now();
        auto record_consumer_wait = [&](const Clock::time_point& wait_start) {
            std::lock_guard<std::mutex> lk(stat_mu);
            consumer_wait_ms += elapsed_ms_since(wait_start);
        };
        auto neugn_prefix_work_pending = [&]() -> bool {
            return (!producer_done.load(std::memory_order_acquire)) &&
                   (prefix_pressure_host.load(std::memory_order_acquire) != 0u ||
                    !prefix_ready_q.empty());
        };
        auto yield_post_consumer_to_neugn = [&]() {
            const auto wait_start = Clock::now();
            const unsigned int sleep_us = overlap_opts.yield_sleep_us;
            if (sleep_us > 0u) {
                std::this_thread::sleep_for(std::chrono::microseconds(sleep_us));
            } else {
                std::this_thread::yield();
            }
            record_consumer_wait(wait_start);
        };
        cudaErrorCheck(cudaSetDevice(current_device));
        while (!worker_error.load(std::memory_order_acquire)) {
            if (completed_queries.load(std::memory_order_acquire) >= total_queries) break;
#ifdef EGSM_FUSION_TRUE_POST_JOIN_QUEUE
            if (layer_post_join) {
                // post_ready_q is reserved for direct DFS fallback requests.
                // Normal --layer post work is chunked in fusion_post_chunk_q.
                int fallback_qi = -1;
                if (post_ready_q.try_pop(fallback_qi)) {
                    if (fallback_qi < 0 || fallback_qi >= qn) continue;
                    if (!needs_post(fallback_qi)) continue;
                    NvtxScope nvtx_fallback_scope("consumer_post_layer_fallback:slot=" + std::to_string(fallback_qi) + ":q=" + std::to_string(display_qid(fallback_qi)));
                    const bool requeue = run_join_layer_ctx(fallback_qi, "post-layer-fallback", false, nullptr, post_join_stream, true);
                    if (requeue) {
                        enqueue_post_layer_chunks(fallback_qi, "post-layer-after-fallback-requeue");
                    } else {
                        complete_and_refill_slot(fallback_qi, "post-layer-fallback-finished");
                    }
                    continue;
                }

                if (overlap_opts.yield_to_neugn && neugn_prefix_work_pending()) {
                    yield_post_consumer_to_neugn();
                    continue;
                }
                FusionPostJoinQueueItem layer_item;
                {
                    const auto wait_start = Clock::now();
                    if (!fusion_post_chunk_q.wait_pop_for(layer_item, 100)) {
                        record_consumer_wait(wait_start);
                        continue;
                    }
                    record_consumer_wait(wait_start);
                }
                if (completed_queries.load(std::memory_order_acquire) >= total_queries) break;
                if (overlap_opts.yield_to_neugn && neugn_prefix_work_pending()) {
                    fusion_post_chunk_q.push(layer_item);
                    yield_post_consumer_to_neugn();
                    continue;
                }
                run_post_layer_chunk_with_optional_linear(layer_item, nullptr, post_join_stream);
            } else {
                if (overlap_opts.yield_to_neugn && neugn_prefix_work_pending()) {
                    yield_post_consumer_to_neugn();
                    continue;
                }
                FusionPostJoinQueueItem item;
                {
                    const auto wait_start = Clock::now();
                    if (!fusion_post_chunk_q.wait_pop_for(item, 100)) {
                        record_consumer_wait(wait_start);
                        continue;
                    }
                    record_consumer_wait(wait_start);
                }
                if (completed_queries.load(std::memory_order_acquire) >= total_queries) break;
                if (overlap_opts.yield_to_neugn && neugn_prefix_work_pending()) {
                    fusion_post_chunk_q.push(item);
                    yield_post_consumer_to_neugn();
                    continue;
                }
                run_true_post_join_chunk(item, post_join_stream);
            }
#else
            int qi = -1;
            {
                const auto wait_start = Clock::now();
                if (!post_ready_q.wait_pop_for(qi, 100)) {
                    record_consumer_wait(wait_start);
                    continue;
                }
                record_consumer_wait(wait_start);
            }
            if (qi < 0 || qi >= qn) continue;
            if (!needs_post(qi)) continue;
            NvtxScope nvtx_post_step_scope("consumer_post_step:slot=" + std::to_string(qi) + ":q=" + std::to_string(display_qid(qi)));
            const bool requeue = (priority_opts.enabled && find_first)
                ? run_priority_completion_ctx(qi, "post-consumer", post_join_stream)
                : run_join_layer_ctx(qi, "post-consumer", false, nullptr, post_join_stream, true);
            if (requeue) {
                post_ready_q.push(qi);
            } else {
                complete_and_refill_slot(qi, "post-finished");
            }
#endif
        }
        {
            std::lock_guard<std::mutex> lk(stat_mu);
            consumer_wall_ms += elapsed_ms_since(consumer_start);
        }
        std::cout << "[Consumer] done: all streaming post work finished" << std::endl;
    };

    std::thread producer_thread(producer_worker);
    std::thread consumer_thread(consumer_worker);
    producer_thread.join();
    consumer_thread.join();
    if (prepared_queue) prepared_queue->close();
    for (auto& th : preload_threads) {
        if (th.joinable()) th.join();
    }
    maybe_release_deferred_free("streaming-final", completed_queries.load(std::memory_order_acquire), true);

    const double wall_ms = elapsed_ms_since(total_start);
    const double accounted_primary_ms = neugn_total_ms + join_kernel_total_ms + dfs_total_ms;
    const double wall_unaccounted_primary_ms = wall_ms - accounted_primary_ms;
    if (out_stats) {
        out_stats->wall_ms = wall_ms;
        out_stats->join_kernel_ms = join_kernel_total_ms;
        out_stats->dfs_ms = dfs_total_ms;
        out_stats->neugn_total_ms = neugn_total_ms;
        out_stats->neugn_build_ms = neugn_build_ms;
        out_stats->neugn_infer_ms = neugn_infer_ms;
        out_stats->neugn_gather_ms = neugn_gather_ms;
        out_stats->runtime_load_ms = runtime_load_ms;
        out_stats->prepared_wait_ms = prepared_wait_ms;
        out_stats->slot_refill_wall_ms = slot_refill_wall_ms;
        out_stats->seed_wall_ms = seed_wall_ms;
        out_stats->join_host_ms = join_host_ms;
        out_stats->post_host_ms = post_host_ms;
        out_stats->producer_wall_ms = producer_wall_ms;
        out_stats->consumer_wall_ms = consumer_wall_ms;
        out_stats->producer_wait_ms = producer_wait_ms;
        out_stats->consumer_wait_ms = consumer_wait_ms;
        out_stats->deferred_free_ms = deferred_free_ms;
        out_stats->fallback_count = fallback_count;
        out_stats->priority_completion_count = priority_completion_count;
        out_stats->matches_total = matches_total;
        out_stats->fms_total = fms_total;
        out_stats->query_instances = query_instances_done;
    }

    std::cout << "\n[MQ realctx streaming summary]\n";
    std::cout << "Complete streaming heterogeneous multi-query total time (ms): " << std::fixed << std::setprecision(3) << wall_ms << "\n";
    std::cout << "Join layer kernel time summed (ms): " << join_kernel_total_ms << "\n";
    std::cout << "DFS completion kernel time summed (ms): " << dfs_total_ms << "\n";
    std::cout << "Fallback count: " << fallback_count << "\n";
    std::cout << "Priority completion count: " << priority_completion_count << "\n";
    std::cout << "NeuGN total time summed (ms): " << neugn_total_ms << "\n";
    std::cout << "  NeuGN input build time summed (ms): " << neugn_build_ms << "\n";
    std::cout << "  NeuGN model inference GPU time summed (ms): " << neugn_infer_ms << "\n";
    std::cout << "  NeuGN compact score gather GPU time summed (ms): " << neugn_gather_ms << "\n";
    std::cout << "Pipeline timing breakdown (summed across workers/slots where noted):\n";
    std::cout << "  Primary accounted time, NeuGN+join_kernel+DFS_kernel (ms): " << accounted_primary_ms << "\n";
    std::cout << "  Wall minus primary accounted time (ms): " << wall_unaccounted_primary_ms << "\n";
    std::cout << "  Runtime load/filter time summed (ms): " << runtime_load_ms << "\n";
    std::cout << "  Async prepared-query wait time summed (ms): " << prepared_wait_ms << "\n";
    std::cout << "  Slot refill wall time summed (ms): " << slot_refill_wall_ms << "\n";
    std::cout << "  Seed expansion wall time summed (ms): " << seed_wall_ms << "\n";
    std::cout << "  Join host wall time summed (ms): " << join_host_ms << "\n";
    std::cout << "  True post-join host wall time summed (ms): " << post_host_ms << "\n";
    std::cout << "  Deferred CUDA free/sync time summed (ms): " << deferred_free_ms << "\n";
    std::cout << "  Producer thread wall time (ms): " << producer_wall_ms << "\n";
    std::cout << "  Producer prefix-queue wait time summed (ms): " << producer_wait_ms << "\n";
    std::cout << "  Consumer thread wall time (ms): " << consumer_wall_ms << "\n";
    std::cout << "  Consumer post-queue wait time summed (ms): " << consumer_wait_ms << "\n";
    std::cout << "# Query instances: " << query_instances_done << "\n";
    std::cout << "# Matches total: " << matches_total << "\n";
    std::cout << "FMS total: " << fms_total << "\n";

    for (int qi = 0; qi < qn; ++qi) {
        states[static_cast<size_t>(qi)].release();
        if (runtimes[static_cast<size_t>(qi)]) {
            runtimes[static_cast<size_t>(qi)]->release();
            runtimes[static_cast<size_t>(qi)].reset();
        }
        slot_workspaces[static_cast<size_t>(qi)].release();
    }
    if (post_chunk_abort_flag_mapped && h_post_chunk_abort_flag != nullptr) {
        cudaErrorCheck(cudaFreeHost(h_post_chunk_abort_flag));
        h_post_chunk_abort_flag = nullptr;
        d_post_chunk_abort_flag = nullptr;
    } else if (d_post_chunk_abort_flag != nullptr) {
        cudaFreeQuietlyTyped(d_post_chunk_abort_flag);
    }
    if (post_abort_stream != nullptr) {
        cudaErrorCheck(cudaStreamDestroy(post_abort_stream));
    }
    cudaErrorCheck(cudaStreamDestroy(neug_stream));
    cudaErrorCheck(cudaStreamDestroy(prefix_join_stream));
    cudaErrorCheck(cudaStreamDestroy(post_join_stream));
    return !worker_error.load(std::memory_order_acquire);
}

} // namespace mq_realctx

int main(int argc, char **argv) {
    std::string query_path;
    std::string data_path;
    // Multi-query realctx materializes prefix layers one at a time.
    // The default must therefore use a one-vertex-per-layer plan.
    // The legacy "nd" plan puts most vertices into one large group; using
    // plan_order.u[depth] under that plan can select weakly constrained vertices
    // such as 26 -> 0 and explode partial matches.
    std::string method = "BFS-DFS";
    std::string neug_dir;
    int gpu_num = 0;
    int neug_depth = 4;
    int pool_mult = 1;
    int mq_pool_mb = 2048;
    int max_queries = 0;
    int active_slots = 0;
    bool post_overlap_join = true;
    bool no_post_overlap_join = false;
    bool mq_windowed = false;
    bool mq_async_preload = true;
    bool no_mq_async_preload = false;
    int mq_preload_buffer = 0;
    int mq_preload_threads = 0;
    unsigned long long post_overlap_min_rows = 1000000ull;
    bool mq_post_consumer_yield_to_neugn = true;
    bool no_mq_post_consumer_yield_to_neugn = false;
    unsigned int mq_post_consumer_yield_us = 200u;
    unsigned long long mq_post_consumer_max_plain_rows = 2048ull;
    double mq_post_chunk_timeout_ms = 0.0;
    unsigned int mq_post_chunk_timeout_poll_us = 200u;
    bool priority_completion = false;
    unsigned long long priority_completion_batch_rows = 4096ull;
    bool batch_neugn = false;
    bool fusion_warp_level = false;
    bool fusion_warp_level_adaptive = false;
    std::string fusion_test_mode = "legacy";
    std::string fusion_block_schedule = "wave-8-8";
    std::string fusion_warp_ratio = "4-4";
    double fusion_hybrid_dfs_weight = 8.0;
    double fusion_hybrid_min_dfs_fill = 0.20;
    double fusion_hybrid_min_post_coverage = 0.05;
    int fusion_hybrid_max_m = 24576;
    unsigned int fusion_hybrid_max_linear_blocks = 4096u;
    unsigned int fusion_hybrid_min_linear_blocks = 2u;
    bool no_mq_deferred_free_batch = false;
    size_t mq_deferred_free_threshold = 4096u;
    unsigned long long mq_deferred_free_query_interval = 32ull;
    bool no_neugn_shape_skip = false;
    uint32_t neugn_shape_skip_max_vertices = 8u;
    uint32_t neugn_shape_skip_max_edges = 0u;
    unsigned long long mq_neugn_compact_max_rows = 32768ull;
    unsigned long long mq_neugn_compact_max_candidates = 1000000ull;
    int mq_compact_reserve_mb = 2048;
    bool find_first = false;
    bool adaptive_ordering = false;
    bool load_balancing = false;
    bool filtering_3rd = true;
    uint32_t filtering_order_start_v = 0;
    bool layer_post_join=false, ignored_no_cublas=false, ignored_no_all=false, ignored_device_callable=false;

    CLI::App app{"EGSM real heterogeneous multi-query context executable"};
    app.add_option("-q,--query", query_path, "Query graph file or directory")->required();
    app.add_option("-d,--data", data_path, "Data graph file")->required();
    app.add_option("--neugn-dir", neug_dir, "NeuGN CUDA export directory")->required();
    app.add_option("--neugn-depth", neug_depth, "NeuGN prefix depth");
    app.add_option("--mq-pool-mult", pool_mult, "Per-query pool multiplier");
    app.add_option("--mq-pool-mb", mq_pool_mb, "Per-slot MQ result pool size in MiB; 0 restores legacy MAX_RES_MEM_SPACE per slot");
    app.add_option("--mq-max-queries", max_queries, "Limit number of real query files loaded from directory; 0 means all");
    app.add_option("--mq-active-slots", active_slots, "Number of query runtimes/pools kept on GPU at once; 0 means auto=min(3, query_count)");
    app.add_flag("--mq-post-overlap-join", post_overlap_join, "Enable resource-shaped post join variant while prefix pressure is active");
    app.add_flag("--no-mq-post-overlap-join", no_post_overlap_join, "Disable resource-shaped post join variant");
    app.add_flag("--mq-windowed", mq_windowed, "Use legacy windowed slot reuse; default is fully streaming slot reuse");
    app.add_flag("--mq-async-preload", mq_async_preload, "Enable CPU-side async preload of the next query in streaming mode");
    app.add_flag("--no-mq-async-preload", no_mq_async_preload, "Disable CPU-side async preload; load query host graphs on slot refill");
    app.add_option("--mq-preload-buffer", mq_preload_buffer, "Prepared host-query queue capacity; 0 means min(total_queries, active_slots*8)");
    app.add_option("--mq-preload-threads", mq_preload_threads, "CPU host-query preload worker count; 0 means auto=min(8, active_slots*2, CPU cores)");
    app.add_option("--mq-post-overlap-min-rows", post_overlap_min_rows, "Only use resource-shaped post join for layers with at least this many rows");
    app.add_flag("--mq-post-consumer-yield-to-neugn", mq_post_consumer_yield_to_neugn, "Make standalone true-post consumer yield while prefix NeuGN work is queued/running so Linear callbacks get first chance to fuse post chunks");
    app.add_flag("--no-mq-post-consumer-yield-to-neugn", no_mq_post_consumer_yield_to_neugn, "Let standalone true-post consumer drain chunks even while prefix NeuGN work is queued/running");
    app.add_option("--mq-post-consumer-yield-us", mq_post_consumer_yield_us, "Sleep/yield interval used when standalone post consumer yields to NeuGN work; 0 uses std::this_thread::yield");
    app.add_option("--mq-post-consumer-max-plain-rows", mq_post_consumer_max_plain_rows, "Maximum prefix rows per standalone true-post kernel launch; 0 disables splitting. Fused Linear callbacks are not limited by this option");
    app.add_option("--mq-post-chunk-timeout-ms", mq_post_chunk_timeout_ms, "Standalone true-post logical chunk watchdog in milliseconds; 0 disables timeout/abandon");
    app.add_option("--mq-post-chunk-timeout-poll-us", mq_post_chunk_timeout_poll_us, "Host polling interval for the standalone true-post chunk watchdog; 0 uses std::this_thread::yield");
    app.add_flag("--mq-priority-completion", priority_completion, "After NeuGN prefix depth, complete remaining DFS in prefix-priority row batches and stop at the first full match; requires --find-first");
    app.add_option("--mq-priority-completion-batch-rows", priority_completion_batch_rows, "Prefix rows per priority-completion DFS batch");
    app.add_flag("--batch-neugn", batch_neugn, "Enable multi-query NeuGN prefix batching; default is off and each prefix task is scored independently");
    app.add_flag("--fusion-warp-level", fusion_warp_level, "Use warp-level intra-block NeuGN Linear + true post-join fusion when a post chunk is available; falls back to block-level fusion if unsupported");
    app.add_flag("--fusion-warp-level-adaptive", fusion_warp_level_adaptive, "Enable adaptive warp/block/no-fusion selector with opportune post-DFS row splitting; requires --fusion-warp-level");
    app.add_option("--fusion-test-mode", fusion_test_mode, "Additive fusion experiment mode: legacy|block|warp|hybrid. hybrid chooses Block/Warp from the current Linear and DFS workload");
    app.add_option("--fusion-block-schedule", fusion_block_schedule, "Pure Block-fusion CTA schedule: linear-first|post-first|1-1|2-1|1-2|4-1|1-4|8-8|16-4. Hybrid selects this automatically");
    app.add_option("--fusion-warp-ratio", fusion_warp_ratio, "Pure Warp split, Linear:DFS warps: 1-7|2-6|3-5|4-4|5-3|6-2|7-1. Hybrid evaluates all splits automatically");
    app.add_option("--fusion-hybrid-dfs-weight", fusion_hybrid_dfs_weight, "Hybrid auto-selector DFS work weight used when matching the Linear:DFS warp ratio");
    app.add_option("--fusion-hybrid-min-dfs-fill", fusion_hybrid_min_dfs_fill, "Hybrid minimum predicted occupancy of the selected DFS warp slots before choosing Warp fusion");
    app.add_option("--fusion-hybrid-min-post-coverage", fusion_hybrid_min_post_coverage, "Hybrid minimum fraction of the queued post rows assigned to one Warp-fusion launch");
    app.add_option("--fusion-hybrid-max-m", fusion_hybrid_max_m, "Hybrid uses Block fusion when Linear m exceeds this value");
    app.add_option("--fusion-hybrid-max-linear-blocks", fusion_hybrid_max_linear_blocks, "Hybrid uses Block fusion when the selected Warp split needs more Linear CTAs than this value");
    app.add_option("--fusion-hybrid-min-linear-blocks", fusion_hybrid_min_linear_blocks, "Hybrid uses Block fusion when the selected Warp split has fewer CTAs than this value");
    app.add_option("--mq-deferred-free-threshold", mq_deferred_free_threshold, "Release deferred CUDA allocations in batches once this many pointers are queued; 0 means release by query interval only");
    app.add_option("--mq-deferred-free-query-interval", mq_deferred_free_query_interval, "Release deferred CUDA allocations every N completed queries in streaming mode; 0 disables interval-based release");
    app.add_flag("--no-mq-deferred-free-batch", no_mq_deferred_free_batch, "Disable mid-pipeline batched release of deferred CUDA allocations");
    app.add_flag("--no-neugn-shape-skip", no_neugn_shape_skip, "Disable query-shape policy that skips NeuGN for small/easy query graphs");
    app.add_option("--neugn-shape-skip-max-vertices", neugn_shape_skip_max_vertices, "Skip NeuGN when query vertices <= this value; 0 disables vertex threshold");
    app.add_option("--neugn-shape-skip-max-edges", neugn_shape_skip_max_edges, "Skip NeuGN when query edges <= this value; 0 disables edge threshold");
    app.add_option("--mq-neugn-compact-max-rows", mq_neugn_compact_max_rows, "Skip NeuGN compact scoring when the current prefix row count exceeds this value; 0 disables this guard");
    app.add_option("--mq-neugn-compact-max-candidates", mq_neugn_compact_max_candidates, "Skip NeuGN compact scoring when compact candidate count exceeds this value; 0 disables this guard");
    app.add_option("--mq-compact-reserve-mb", mq_compact_reserve_mb, "Required free-memory reserve after compact-scoring allocations, in MiB");
    app.add_option("-g,--gpu", gpu_num, "GPU id");
    app.add_option("-m,--method", method, "Plan method");
    app.add_flag("--find-first", find_first, "Stop after first match");
    app.add_flag("--adaptive-ordering", adaptive_ordering, "legacy config flag");
    app.add_flag("--load-balancing", load_balancing, "legacy config flag; disabled by default for realctx overlap");
    app.add_flag("--filtering-3rd", filtering_3rd, "legacy filtering flag");
    app.add_option("--filtering-order-start-v", filtering_order_start_v, "legacy filtering option");
    app.add_flag("--layer", layer_post_join, "After NeuGN prefix depth, continue post join layer-by-layer until a layer materialization overflows, then fall back to one DFS completion");
    app.add_flag("--no-cublas", ignored_no_cublas, "accepted; model is forced no-cublas");
    app.add_flag("--no-all", ignored_no_all, "accepted; compact scores are used");
    app.add_flag("--device-callable", ignored_device_callable, "accepted; device-callable kernels are used");
    CLI11_PARSE(app, argc, argv);

    cudaErrorCheck(cudaSetDevice(gpu_num));
    MEM_INIT();
    // Disable legacy device-side load balancing by default in this first realctx
    // target.  The child kernels also need qctx; the direct launch path is the
    // primary validation path for heterogeneous overlap.
    copyConfig(adaptive_ordering, load_balancing);

    if (no_post_overlap_join) post_overlap_join = false;
    if (no_mq_post_consumer_yield_to_neugn) mq_post_consumer_yield_to_neugn = false;
    if (no_mq_async_preload) mq_async_preload = false;
    mq_realctx::g_neugn_shape_skip_enabled = !no_neugn_shape_skip;
    mq_realctx::g_neugn_shape_skip_max_vertices = neugn_shape_skip_max_vertices;
    mq_realctx::g_neugn_shape_skip_max_edges = neugn_shape_skip_max_edges;
    mq_realctx::g_mq_neugn_compact_max_rows = mq_neugn_compact_max_rows;
    mq_realctx::g_mq_neugn_compact_max_candidates = mq_neugn_compact_max_candidates;
    mq_realctx::g_mq_compact_reserve_bytes = static_cast<size_t>(std::max(0, mq_compact_reserve_mb)) * 1024ull * 1024ull;
    try {
        mq_realctx::g_fusion_experiment_config.mode =
            egsm_fusion::experiment::parse_mode(fusion_test_mode);
        mq_realctx::g_fusion_experiment_config.block_schedule =
            egsm_fusion::experiment::parse_block_schedule(fusion_block_schedule);
        mq_realctx::g_fusion_experiment_config.warp_split =
            egsm_fusion::experiment::parse_warp_split(fusion_warp_ratio);
        mq_realctx::g_fusion_experiment_config.hybrid_dfs_weight =
            std::max(0.01, fusion_hybrid_dfs_weight);
        mq_realctx::g_fusion_experiment_config.hybrid_min_dfs_fill =
            std::clamp(fusion_hybrid_min_dfs_fill, 0.0, 1.0);
        mq_realctx::g_fusion_experiment_config.hybrid_min_post_coverage =
            std::clamp(fusion_hybrid_min_post_coverage, 0.0, 1.0);
        mq_realctx::g_fusion_experiment_config.hybrid_max_m =
            std::max(1, fusion_hybrid_max_m);
        mq_realctx::g_fusion_experiment_config.hybrid_max_linear_blocks =
            std::max(1u, fusion_hybrid_max_linear_blocks);
        mq_realctx::g_fusion_experiment_config.hybrid_min_linear_blocks =
            std::max(1u, fusion_hybrid_min_linear_blocks);
    } catch (const std::exception& e) {
        std::cerr << "Fusion experiment argument error: " << e.what() << "\n";
        return 1;
    }
    if (mq_realctx::g_fusion_experiment_config.enabled() && layer_post_join) {
        std::cerr << "[fusion experiment] --layer keeps the original layer-fusion dispatcher; "
                  << "the new block/warp/hybrid experiment dispatcher applies to the default true-post DFS path.\n";
    }
    if (fusion_warp_level_adaptive && !fusion_warp_level) {
        std::cerr << "--fusion-warp-level-adaptive requires --fusion-warp-level; enabling --fusion-warp-level automatically.\n";
        fusion_warp_level = true;
    }
    mq_realctx::g_enable_warp_level_fusion = fusion_warp_level;
    mq_realctx::g_enable_adaptive_warp_fusion = fusion_warp_level_adaptive;
    if (mq_windowed && batch_neugn) {
        std::cerr << "--batch-neugn is implemented for streaming slot reuse; it is ignored with --mq-windowed.\n";
        batch_neugn = false;
    }
    if (priority_completion && !find_first) {
        std::cerr << "--mq-priority-completion requires --find-first because it intentionally stops after the first complete match.\n";
        return 1;
    }
    if (priority_completion_batch_rows == 0ull) priority_completion_batch_rows = 1ull;
    if (mq_post_chunk_timeout_ms < 0.0) mq_post_chunk_timeout_ms = 0.0;
    mq_realctx::PostOverlapJoinOptions overlap_opts;
    overlap_opts.enabled = post_overlap_join;
    overlap_opts.min_rows = post_overlap_min_rows;
    overlap_opts.yield_to_neugn = mq_post_consumer_yield_to_neugn;
    overlap_opts.yield_sleep_us = mq_post_consumer_yield_us;
    overlap_opts.plain_max_rows_per_launch = mq_post_consumer_max_plain_rows;
    overlap_opts.plain_timeout_ms = mq_post_chunk_timeout_ms;
    overlap_opts.timeout_poll_us = mq_post_chunk_timeout_poll_us;
    mq_realctx::PriorityCompletionOptions priority_opts;
    priority_opts.enabled = priority_completion;
    priority_opts.batch_rows = std::max<unsigned long long>(1ull, priority_completion_batch_rows);
    mq_realctx::DeferredFreeBatchOptions deferred_free_opts;
    deferred_free_opts.enabled = !no_mq_deferred_free_batch;
    deferred_free_opts.alloc_threshold = mq_deferred_free_threshold;
    deferred_free_opts.query_interval = mq_deferred_free_query_interval;

    namespace fs = std::filesystem;
    std::vector<std::string> qfiles;
    fs::path qp(query_path);
    if (fs::is_directory(qp)) {
        for (const auto& entry : fs::directory_iterator(qp)) if (entry.is_regular_file()) qfiles.push_back(entry.path().string());
        std::sort(qfiles.begin(), qfiles.end());
    } else {
        qfiles.push_back(query_path);
    }
    if (max_queries > 0 && static_cast<int>(qfiles.size()) > max_queries) qfiles.resize(static_cast<size_t>(max_queries));
    if (qfiles.empty()) {
        std::cerr << "No query files found: " << query_path << "\n";
        return 1;
    }
    std::cout << "[EGSM_fusion setup] discovered " << qfiles.size() << " real query files; device contexts will be loaded per active window.\n";

    auto model = std::make_unique<NeuGNCudaModel>();
    model->set_use_cublas(false);
    model->set_device_callable(true);
    model->load_model(neug_dir);

    const size_t total_queries = qfiles.size();
    size_t active_slot_count = 0;
    if (active_slots <= 0) {
        active_slot_count = std::min<size_t>(3u, total_queries);
    } else {
        active_slot_count = std::min<size_t>(static_cast<size_t>(active_slots), total_queries);
    }
    if (active_slot_count == 0) {
        std::cerr << "[EGSM_fusion setup] active slot count is zero.\n";
        return 1;
    }

    const size_t effective_preload_buffer = mq_preload_buffer > 0
        ? std::min<size_t>(total_queries, static_cast<size_t>(mq_preload_buffer))
        : std::min<size_t>(total_queries, std::max<size_t>(active_slot_count, active_slot_count * 8u));
    const unsigned int hw_threads_raw = std::thread::hardware_concurrency();
    const size_t hw_threads = hw_threads_raw > 0u ? static_cast<size_t>(hw_threads_raw) : 8u;
    const size_t auto_preload_threads = std::min<size_t>(
        total_queries,
        std::min<size_t>(8u, std::min<size_t>(hw_threads, std::max<size_t>(2u, active_slot_count * 2u))));
    const size_t effective_preload_threads = mq_preload_threads > 0
        ? std::min<size_t>(total_queries, static_cast<size_t>(mq_preload_threads))
        : auto_preload_threads;

    std::cout << "[EGSM_fusion setup] total_query_files=" << total_queries
              << " | active_slots=" << active_slot_count
              << " | scheduling=" << (mq_windowed ? "windowed-slot-reuse" : "streaming-slot-reuse")
	              << " | async_preload=" << ((!mq_windowed && mq_async_preload) ? "on" : "off")
	              << " | preload_buffer=" << effective_preload_buffer
	              << " | preload_threads=" << ((!mq_windowed && mq_async_preload) ? effective_preload_threads : 0u)
	              << " | fusion_warp_level=" << (fusion_warp_level ? "on" : "off")
	              << " | fusion_warp_adaptive=" << (fusion_warp_level_adaptive ? "on" : "off")
	              << " | fusion_adaptive_choices=block,old-warp,panel-warp"
                  << " | fusion_test_mode=" << egsm_fusion::experiment::mode_name(mq_realctx::g_fusion_experiment_config.mode)
                  << " | fusion_block_schedule="
                  << (mq_realctx::g_fusion_experiment_config.mode == egsm_fusion::experiment::Mode::Hybrid
                          ? "workload-auto"
                          : egsm_fusion::experiment::block_schedule_name(mq_realctx::g_fusion_experiment_config.block_schedule))
                  << " | fusion_warp_ratio="
                  << egsm_fusion::experiment::warp_split_name(
                         mq_realctx::g_fusion_experiment_config.warp_split)
                  << " | fusion_hybrid_policy=workload-auto"
                  << " | fusion_hybrid_dfs_weight="
                  << mq_realctx::g_fusion_experiment_config.hybrid_dfs_weight
                  << " | fusion_hybrid_min_dfs_fill="
                  << mq_realctx::g_fusion_experiment_config.hybrid_min_dfs_fill
                  << " | fusion_hybrid_min_post_coverage="
                  << mq_realctx::g_fusion_experiment_config.hybrid_min_post_coverage
                  << " | fusion_hybrid_max_m="
                  << mq_realctx::g_fusion_experiment_config.hybrid_max_m
                  << " | fusion_hybrid_linear_blocks=["
                  << mq_realctx::g_fusion_experiment_config.hybrid_min_linear_blocks
                  << ","
                  << mq_realctx::g_fusion_experiment_config.hybrid_max_linear_blocks
                  << "]"
	              << " | fusion_pop_attempts=" << mq_realctx::getFusionQueuePopAttempts()
	              << " | neugn_shape_skip=" << (mq_realctx::g_neugn_shape_skip_enabled ? "on" : "off")
                      << " | skip_max_vertices=" << mq_realctx::g_neugn_shape_skip_max_vertices
                      << " | skip_max_edges=" << mq_realctx::g_neugn_shape_skip_max_edges
                      << " | compact_max_rows=" << mq_realctx::g_mq_neugn_compact_max_rows
                      << " | compact_max_candidates=" << mq_realctx::g_mq_neugn_compact_max_candidates
                      << " | compact_reserve_mb=" << (mq_realctx::g_mq_compact_reserve_bytes / 1024ull / 1024ull)
                      << " | post_layer=" << (layer_post_join ? "on" : "off")
                      << " | post_consumer_yield_to_neugn=" << (overlap_opts.yield_to_neugn ? "on" : "off")
                      << " | post_consumer_yield_us=" << overlap_opts.yield_sleep_us
                      << " | post_consumer_max_plain_rows=" << overlap_opts.plain_max_rows_per_launch
                      << " | post_chunk_timeout_ms=" << overlap_opts.plain_timeout_ms
                      << " | post_chunk_timeout_poll_us=" << overlap_opts.timeout_poll_us
                      << "\n";

    const auto data_cache_start = mq_realctx::Clock::now();
    auto cached_data_graph = std::make_unique<Graph>(data_path);
    std::cout << "[EGSM_fusion setup] cached data graph once"
              << " | vertices=" << cached_data_graph->vcount_
              << " | edges=" << cached_data_graph->ecount_
              << " | load_ms=" << std::fixed << std::setprecision(3)
              << mq_realctx::elapsed_ms_since(data_cache_start) << "\n";

    const auto data_gpu_cache_start = mq_realctx::Clock::now();
    auto cached_data_gpu = std::make_unique<GraphGPU>(*cached_data_graph);
    std::cout << "[EGSM_fusion setup] cached data graph GPU structure once"
              << " | gpu_cache_ms=" << std::fixed << std::setprecision(3)
              << mq_realctx::elapsed_ms_since(data_gpu_cache_start) << "\n";

    PRINT_MEM_INFO("Before realctx MQ allocation");
    MemPool pool{};
    const size_t legacy_pool_bytes = MAX_RES_MEM_SPACE;
    const size_t configured_pool_bytes = mq_pool_mb > 0
        ? static_cast<size_t>(mq_pool_mb) * 1024ull * 1024ull
        : legacy_pool_bytes;
    const size_t base_pool_cap = std::max<size_t>(1024u, configured_pool_bytes / sizeof(uint32_t));
    const size_t per_slot_pool_cap = base_pool_cap * static_cast<size_t>(std::max(1, pool_mult));
    const size_t total_pool_cap = per_slot_pool_cap * active_slot_count;
    std::cout << "[EGSM_fusion setup] total_pool_capacity_uint32=" << total_pool_cap
              << " | per_slot_pool_capacity_uint32=" << per_slot_pool_cap
              << " | per_slot_pool_mb=" << (per_slot_pool_cap * sizeof(uint32_t) / 1024ull / 1024ull)
              << " | active_slots=" << active_slot_count
              << " | total_queries=" << total_queries << "\n";
    pool.Alloc(total_pool_cap);
    cudaErrorCheck(cudaMemcpyToSymbol(C_MEMPOOL, &pool, sizeof(MemPool)));
    PRINT_MEM_INFO("After realctx MQ allocation");

    const auto all_start = mq_realctx::Clock::now();
    mq_realctx::PipelineStats total_stats{};
    bool ok = true;

    if (!mq_windowed) {
        ok = mq_realctx::run_realctx_streaming_pipeline(
            qfiles, *cached_data_graph, *cached_data_gpu, method, filtering_3rd, filtering_order_start_v,
            pool, *model, neug_depth, find_first,
            active_slot_count, per_slot_pool_cap, overlap_opts, priority_opts, deferred_free_opts, batch_neugn, layer_post_join,
            mq_async_preload, effective_preload_buffer, effective_preload_threads,
            &total_stats);
    } else {
        for (size_t window_begin = 0; window_begin < total_queries && ok; window_begin += active_slot_count) {
            const size_t window_end = std::min<size_t>(window_begin + active_slot_count, total_queries);
            const size_t window_size = window_end - window_begin;
            std::cout << "\n========== [realctx window] queries " << window_begin
                      << ".." << (window_end - 1)
                      << " | active_slots_used=" << window_size
                      << " / " << active_slot_count << " ==========" << std::endl;

            std::vector<std::unique_ptr<mq_realctx::QueryRuntime>> runtimes;
            runtimes.reserve(window_size);
            const auto preload_start = mq_realctx::Clock::now();
            for (size_t wi = window_begin; wi < window_end; ++wi) {
                const auto& qf = qfiles[wi];
                std::cout << "\n========== [realctx load slot] global_q=" << wi
                          << " file=" << qf << " ==========" << std::endl;
                std::unique_ptr<mq_realctx::QueryRuntime> rt;
                if (!mq_realctx::load_one_query_runtime(
                        qf, *cached_data_graph, *cached_data_gpu, static_cast<int>(wi), method, filtering_3rd,
                        filtering_order_start_v, *model, rt)) {
                    std::cerr << "[EGSM_fusion setup] failed to load query: " << qf << "\n";
                    for (auto& r : runtimes) r->release();
                    ok = false;
                    break;
                }
                runtimes.push_back(std::move(rt));
            }
            std::cout << "[realctx window] preload_ms=" << std::fixed << std::setprecision(3)
                      << mq_realctx::elapsed_ms_since(preload_start)
                      << " | loaded=" << runtimes.size() << "\n";
            if (!ok) break;

            mq_realctx::PipelineStats window_stats{};
            ok = mq_realctx::run_realctx_pipeline(
                runtimes, pool, *model, neug_depth, find_first,
                per_slot_pool_cap, overlap_opts, priority_opts, deferred_free_opts, false, layer_post_join, &window_stats);

            total_stats.wall_ms += window_stats.wall_ms;
            total_stats.join_kernel_ms += window_stats.join_kernel_ms;
            total_stats.dfs_ms += window_stats.dfs_ms;
            total_stats.neugn_total_ms += window_stats.neugn_total_ms;
            total_stats.neugn_build_ms += window_stats.neugn_build_ms;
            total_stats.neugn_infer_ms += window_stats.neugn_infer_ms;
            total_stats.neugn_gather_ms += window_stats.neugn_gather_ms;
            total_stats.runtime_load_ms += window_stats.runtime_load_ms;
            total_stats.prepared_wait_ms += window_stats.prepared_wait_ms;
            total_stats.slot_refill_wall_ms += window_stats.slot_refill_wall_ms;
            total_stats.seed_wall_ms += window_stats.seed_wall_ms;
            total_stats.join_host_ms += window_stats.join_host_ms;
            total_stats.post_host_ms += window_stats.post_host_ms;
            total_stats.producer_wall_ms += window_stats.producer_wall_ms;
            total_stats.consumer_wall_ms += window_stats.consumer_wall_ms;
            total_stats.producer_wait_ms += window_stats.producer_wait_ms;
            total_stats.consumer_wait_ms += window_stats.consumer_wait_ms;
            total_stats.deferred_free_ms += window_stats.deferred_free_ms;
            total_stats.fallback_count += window_stats.fallback_count;
            total_stats.priority_completion_count += window_stats.priority_completion_count;
            total_stats.matches_total += window_stats.matches_total;
            total_stats.fms_total += window_stats.fms_total;
            total_stats.query_instances += window_stats.query_instances;

            {
                cudaError_t sync_err = cudaDeviceSynchronize();
                if (sync_err != cudaSuccess) {
                    std::cerr << "[realctx window] sync before release reported: "
                              << cudaGetErrorString(sync_err) << std::endl;
                    cudaClearLastErrorQuietly();
                }
            }
            for (auto& rt : runtimes) rt->release();
            runtimes.clear();
            {
                cudaError_t sync_err = cudaDeviceSynchronize();
                if (sync_err != cudaSuccess) {
                    std::cerr << "[realctx window] sync after release reported: "
                              << cudaGetErrorString(sync_err) << std::endl;
                    cudaClearLastErrorQuietly();
                }
            }
            PRINT_MEM_INFO("After realctx window release");
        }
    }

    const double all_wall_ms = mq_realctx::elapsed_ms_since(all_start);
    std::cout << "\n[EGSM_fusion global summary]\n";
    std::cout << "Complete fusion pipeline total time (ms): " << std::fixed << std::setprecision(3) << all_wall_ms << "\n";
    std::cout << "Window pipeline wall time summed (ms): " << total_stats.wall_ms << "\n";
    std::cout << "Join layer kernel time summed (ms): " << total_stats.join_kernel_ms << "\n";
    std::cout << "DFS completion kernel time summed (ms): " << total_stats.dfs_ms << "\n";
    std::cout << "Fallback count: " << total_stats.fallback_count << "\n";
    std::cout << "Priority completion count: " << total_stats.priority_completion_count << "\n";
    std::cout << "NeuGN total time summed (ms): " << total_stats.neugn_total_ms << "\n";
    std::cout << "  NeuGN input build time summed (ms): " << total_stats.neugn_build_ms << "\n";
    std::cout << "  NeuGN model inference GPU time summed (ms): " << total_stats.neugn_infer_ms << "\n";
    std::cout << "  NeuGN compact score gather GPU time summed (ms): " << total_stats.neugn_gather_ms << "\n";
    const double global_primary_accounted_ms =
        total_stats.neugn_total_ms + total_stats.join_kernel_ms + total_stats.dfs_ms;
    std::cout << "Pipeline timing breakdown (summed across workers/slots where noted):\n";
    std::cout << "  Primary accounted time, NeuGN+join_kernel+DFS_kernel (ms): "
              << global_primary_accounted_ms << "\n";
    std::cout << "  Complete wall minus primary accounted time (ms): "
              << (all_wall_ms - global_primary_accounted_ms) << "\n";
    std::cout << "  Runtime load/filter time summed (ms): " << total_stats.runtime_load_ms << "\n";
    std::cout << "  Async prepared-query wait time summed (ms): " << total_stats.prepared_wait_ms << "\n";
    std::cout << "  Slot refill wall time summed (ms): " << total_stats.slot_refill_wall_ms << "\n";
    std::cout << "  Seed expansion wall time summed (ms): " << total_stats.seed_wall_ms << "\n";
    std::cout << "  Join host wall time summed (ms): " << total_stats.join_host_ms << "\n";
    std::cout << "  True post-join host wall time summed (ms): " << total_stats.post_host_ms << "\n";
    std::cout << "  Deferred CUDA free/sync time summed (ms): " << total_stats.deferred_free_ms << "\n";
    std::cout << "  Producer thread wall time (ms): " << total_stats.producer_wall_ms << "\n";
    std::cout << "  Producer prefix-queue wait time summed (ms): " << total_stats.producer_wait_ms << "\n";
    std::cout << "  Consumer thread wall time (ms): " << total_stats.consumer_wall_ms << "\n";
    std::cout << "  Consumer post-queue wait time summed (ms): " << total_stats.consumer_wait_ms << "\n";
    std::cout << "# Query instances: " << total_stats.query_instances << "\n";
    std::cout << "# Matches total: " << total_stats.matches_total << "\n";
    std::cout << "FMS total: " << total_stats.fms_total << "\n";
    std::cout << "NeuGN fusion-aware lowp Linear calls: total=" << mq_realctx::g_neugn_fusion_ctx.linear_lowp_total_calls
              << " fallback=" << mq_realctx::g_neugn_fusion_ctx.linear_lowp_fallback_calls
              << " fused=" << mq_realctx::g_neugn_fusion_ctx.linear_lowp_fused_calls
              << " fusion_miss=" << mq_realctx::g_neugn_fusion_ctx.linear_lowp_fusion_miss_calls << "\n";
#ifdef EGSM_FUSION_TRUE_POST_JOIN_QUEUE
    std::cout << "NeuGN fusion callback detail: callbacks=" << mq_realctx::g_fusion_callback_calls.load(std::memory_order_relaxed)
              << " queue_empty=" << mq_realctx::g_fusion_queue_empty_misses.load(std::memory_order_relaxed)
              << " invalid_chunk=" << mq_realctx::g_fusion_invalid_chunk_skips.load(std::memory_order_relaxed)
              << " adaptive_skip=" << mq_realctx::g_fusion_adaptive_skip_misses.load(std::memory_order_relaxed)
              << " warp_fail_to_block=" << mq_realctx::g_fusion_warp_launch_fail_to_block.load(std::memory_order_relaxed)
              << " block_schedule="
              << (mq_realctx::g_fusion_experiment_config.mode == egsm_fusion::experiment::Mode::Hybrid
                      ? "workload-auto"
                      : egsm_fusion::experiment::block_schedule_name(mq_realctx::g_fusion_experiment_config.block_schedule))
              << " pop_attempts=" << mq_realctx::getFusionQueuePopAttempts()
              << " max_rows_per_launch=" << mq_realctx::getFusionMaxRowsPerLaunch()
              << "\n";
    if (mq_realctx::g_fusion_experiment_config.enabled()) {
        std::cout << "Fusion experiment detail: mode="
                  << egsm_fusion::experiment::mode_name(
                         mq_realctx::g_fusion_experiment_config.mode)
                  << " policy=workload-auto"
                  << " configured_warp_ratio="
                  << egsm_fusion::experiment::warp_split_name(
                         mq_realctx::g_fusion_experiment_config.warp_split)
                  << " selected_block="
                  << mq_realctx::g_fusion_experiment_block_selected.load(
                         std::memory_order_relaxed)
                  << " launched_block="
                  << mq_realctx::g_fusion_experiment_block_launched.load(
                         std::memory_order_relaxed)
                  << " strict_warp_miss="
                  << mq_realctx::g_fusion_experiment_strict_warp_miss.load(
                         std::memory_order_relaxed)
                  << "\n";
        std::cout << "Fusion block schedule detail:";
        for (int schedule = 0; schedule < 9; ++schedule) {
            std::cout << " selected_"
                      << egsm_fusion::experiment::block_schedule_name(schedule)
                      << "="
                      << mq_realctx::g_fusion_experiment_block_schedule_selected[
                             static_cast<size_t>(schedule)]
                             .load(std::memory_order_relaxed)
                      << " launched_"
                      << egsm_fusion::experiment::block_schedule_name(schedule)
                      << "="
                      << mq_realctx::g_fusion_experiment_block_schedule_launched[
                             static_cast<size_t>(schedule)]
                             .load(std::memory_order_relaxed);
        }
        std::cout << "\n";
        std::cout << "Fusion warp split detail:";
        for (unsigned int linear_warps = 1u; linear_warps <= 7u; ++linear_warps) {
            const unsigned int dfs_warps = 8u - linear_warps;
            std::cout << " selected_" << linear_warps << "-" << dfs_warps << "="
                      << mq_realctx::g_fusion_experiment_warp_selected[linear_warps]
                             .load(std::memory_order_relaxed)
                      << " launched_" << linear_warps << "-" << dfs_warps << "="
                      << mq_realctx::g_fusion_experiment_warp_launched[linear_warps]
                             .load(std::memory_order_relaxed);
        }
        std::cout << "\n";
        std::cout << "Fusion hybrid decision reasons:";
        for (int reason = 0; reason < 9; ++reason) {
            std::cout << " "
                      << egsm_fusion::experiment::decision_reason_name(
                             static_cast<egsm_fusion::experiment::DecisionReason>(reason))
                      << "="
                      << mq_realctx::g_fusion_experiment_reason_counts[
                             static_cast<size_t>(reason)]
                             .load(std::memory_order_relaxed);
        }
        std::cout << "\n";
    }
#endif

    const unsigned long long fused_total_ns =
        mq_realctx::g_fused_kernel_total_ns.load(std::memory_order_relaxed);
    const unsigned long long fused_block_ns =
        mq_realctx::g_fused_kernel_block_ns.load(std::memory_order_relaxed);
    const unsigned long long fused_warp_ns =
        mq_realctx::g_fused_kernel_warp_ns.load(std::memory_order_relaxed);
    const unsigned long long fused_total_launches =
        mq_realctx::g_fused_kernel_total_launches.load(std::memory_order_relaxed);
    const unsigned long long fused_block_launches =
        mq_realctx::g_fused_kernel_block_launches.load(std::memory_order_relaxed);
    const unsigned long long fused_warp_launches =
        mq_realctx::g_fused_kernel_warp_launches.load(std::memory_order_relaxed);

    std::cout << "\n[Experiment timing summary]\n";
    std::cout << "Total pipeline wall time (ms): "
              << std::fixed << std::setprecision(6) << all_wall_ms << "\n";
    std::cout << "Fused kernel GPU time summed (ms): "
              << std::fixed << std::setprecision(6)
              << mq_realctx::fusion_ns_to_ms(fused_total_ns) << "\n";
    std::cout << "Block fused kernel GPU time summed (ms): "
              << mq_realctx::fusion_ns_to_ms(fused_block_ns) << "\n";
    std::cout << "Warp fused kernel GPU time summed (ms): "
              << mq_realctx::fusion_ns_to_ms(fused_warp_ns) << "\n";
    std::cout << "Fused kernel launch count: " << fused_total_launches << "\n";
    std::cout << "Block fused kernel launch count: " << fused_block_launches << "\n";
    std::cout << "Warp fused kernel launch count: " << fused_warp_launches << "\n";
    std::cout << "Fused kernel average GPU time (ms): "
              << (fused_total_launches == 0ull
                      ? 0.0
                      : mq_realctx::fusion_ns_to_ms(fused_total_ns) /
                            static_cast<double>(fused_total_launches))
              << "\n";

    if (mq_realctx::g_fusion_experiment_config.enabled()) {
        std::cout << "Fused block schedule GPU time detail:";
        for (int schedule = 0; schedule < 9; ++schedule) {
            std::cout << " "
                      << egsm_fusion::experiment::block_schedule_name(schedule)
                      << "="
                      << mq_realctx::fusion_ns_to_ms(
                             mq_realctx::g_fused_kernel_block_schedule_ns[
                                 static_cast<size_t>(schedule)]
                                 .load(std::memory_order_relaxed));
        }
        std::cout << "\n";

        std::cout << "Fused warp split GPU time detail:";
        for (unsigned int linear_warps = 1u; linear_warps <= 7u; ++linear_warps) {
            std::cout << " " << linear_warps << "-" << (8u - linear_warps)
                      << "="
                      << mq_realctx::fusion_ns_to_ms(
                             mq_realctx::g_fused_kernel_warp_split_ns[linear_warps]
                                 .load(std::memory_order_relaxed));
        }
        std::cout << "\n";
    }

    if (cached_data_gpu) cached_data_gpu->Deallocate();
    pool.Free();
    std::cout << "End." << std::endl;
    return ok ? 0 : 1;
}
