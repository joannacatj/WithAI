#ifndef EGSM_FUSION_EXPERIMENT_CONFIG_H
#define EGSM_FUSION_EXPERIMENT_CONFIG_H

#include <algorithm>
#include <cmath>
#include <cctype>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace egsm_fusion {
namespace experiment {

enum class Mode : int {
    Legacy = 0,
    BlockOnly = 1,
    WarpOnly = 2,
    Hybrid = 3,
};

enum class LaunchKind : int {
    Block = 0,
    Warp = 1,
};

enum class DecisionReason : int {
    ExplicitBlock = 0,
    ExplicitWarp = 1,
    AutoWarpBalanced = 2,
    AutoBlockInvalidShape = 3,
    AutoBlockLargeLinear = 4,
    AutoBlockTooManyTiles = 5,
    AutoBlockInsufficientConcurrency = 6,
    AutoBlockDfsUnderfilled = 7,
    AutoBlockLowCoverage = 8,
};

struct WarpSplit {
    unsigned int linear_warps = 4u;
    unsigned int dfs_warps = 4u;
};

struct Config {
    Mode mode = Mode::Legacy;
    int block_schedule = 7; // legacy default: wave-8-8
    WarpSplit warp_split{};

    // Hybrid is workload-driven.  It evaluates all seven warp splits, chooses
    // the split that best matches the current Linear/DFS work ratio, and then
    // selects Warp or Block according to feasibility and expected overlap.
    double hybrid_dfs_weight = 8.0;
    double hybrid_min_dfs_fill = 0.20;
    double hybrid_min_post_coverage = 0.05;
    int hybrid_max_m = 24576;
    unsigned int hybrid_max_linear_blocks = 4096u;
    unsigned int hybrid_min_linear_blocks = 2u;

    bool enabled() const { return mode != Mode::Legacy; }
};

struct Decision {
    LaunchKind kind = LaunchKind::Block;
    WarpSplit split{};
    // Pure Block uses Config::block_schedule. Hybrid derives this from the
    // current Linear/DFS workload whenever it selects the Block path.
    int block_schedule = 7;
    DecisionReason reason = DecisionReason::ExplicitBlock;
    unsigned int linear_blocks = 0u;
    unsigned long long attempted_rows = 0ull;
    double desired_linear_share = 0.5;
    double dfs_fill = 0.0;
    double post_coverage = 0.0;
    double score = 0.0;
};

inline std::string normalize_token(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) {
        if (c == '_' || c == ':' || c == '/' || std::isspace(c)) return '-';
        return static_cast<char>(std::tolower(c));
    });
    while (value.find("--") != std::string::npos) {
        value.replace(value.find("--"), 2, "-");
    }
    if (!value.empty() && value.front() == '-') value.erase(value.begin());
    if (!value.empty() && value.back() == '-') value.pop_back();
    return value;
}

inline Mode parse_mode(const std::string& raw) {
    const std::string v = normalize_token(raw);
    if (v.empty() || v == "legacy" || v == "default") return Mode::Legacy;
    if (v == "block" || v == "block-only" || v == "pure-block") return Mode::BlockOnly;
    if (v == "warp" || v == "warp-only" || v == "pure-warp") return Mode::WarpOnly;
    if (v == "hybrid" || v == "block-warp" || v == "mixed" || v == "auto") {
        return Mode::Hybrid;
    }
    throw std::invalid_argument(
        "invalid --fusion-test-mode: " + raw +
        " (expected legacy|block|warp|hybrid)");
}

inline int parse_block_schedule(const std::string& raw) {
    const std::string v = normalize_token(raw);
    if (v == "0" || v == "linear-first") return 0;
    if (v == "1" || v == "post-first") return 1;
    if (v == "2" || v == "1-1" || v == "alternate-1-1") return 2;
    if (v == "3" || v == "2-1" || v == "linear2-post1") return 3;
    if (v == "4" || v == "1-2" || v == "linear1-post2") return 4;
    if (v == "5" || v == "4-1" || v == "linear4-post1") return 5;
    if (v == "6" || v == "1-4" || v == "linear1-post4") return 6;
    if (v == "7" || v == "8-8" || v == "wave-8-8") return 7;
    if (v == "8" || v == "16-4" || v == "wave-16-4") return 8;
    throw std::invalid_argument(
        "invalid --fusion-block-schedule: " + raw +
        " (expected linear-first|post-first|1-1|2-1|1-2|4-1|1-4|8-8|16-4)");
}

inline WarpSplit parse_warp_split(const std::string& raw) {
    const std::string v = normalize_token(raw);
    for (unsigned int linear = 1u; linear <= 7u; ++linear) {
        const unsigned int dfs = 8u - linear;
        const std::string canonical =
            std::to_string(linear) + "-" + std::to_string(dfs);
        const std::string compact =
            std::to_string(linear) + std::to_string(dfs);
        const std::string named =
            "linear" + std::to_string(linear) + "-post" + std::to_string(dfs);
        if (v == canonical || v == compact || v == named) {
            return WarpSplit{linear, dfs};
        }
    }
    throw std::invalid_argument(
        "invalid --fusion-warp-ratio: " + raw +
        " (expected 1-7|2-6|3-5|4-4|5-3|6-2|7-1; Linear warps first)");
}

inline const char* mode_name(Mode mode) {
    switch (mode) {
        case Mode::BlockOnly: return "block";
        case Mode::WarpOnly: return "warp";
        case Mode::Hybrid: return "hybrid-auto";
        case Mode::Legacy:
        default: return "legacy";
    }
}

inline const char* block_schedule_name(int schedule) {
    switch (schedule) {
        case 0: return "linear-first";
        case 1: return "post-first";
        case 2: return "1-1";
        case 3: return "2-1";
        case 4: return "1-2";
        case 5: return "4-1";
        case 6: return "1-4";
        case 7: return "wave-8-8";
        case 8: return "wave-16-4";
        default: return "invalid";
    }
}

inline std::string warp_split_name(WarpSplit split) {
    return std::to_string(split.linear_warps) + "-" +
           std::to_string(split.dfs_warps);
}

inline const char* decision_reason_name(DecisionReason reason) {
    switch (reason) {
        case DecisionReason::ExplicitBlock: return "explicit-block";
        case DecisionReason::ExplicitWarp: return "explicit-warp";
        case DecisionReason::AutoWarpBalanced: return "auto-warp-balanced";
        case DecisionReason::AutoBlockInvalidShape: return "auto-block-invalid-shape";
        case DecisionReason::AutoBlockLargeLinear: return "auto-block-large-linear";
        case DecisionReason::AutoBlockTooManyTiles: return "auto-block-too-many-tiles";
        case DecisionReason::AutoBlockInsufficientConcurrency: return "auto-block-low-concurrency";
        case DecisionReason::AutoBlockDfsUnderfilled: return "auto-block-dfs-underfilled";
        case DecisionReason::AutoBlockLowCoverage: return "auto-block-low-coverage";
        default: return "unknown";
    }
}

inline unsigned int div_up_u32(unsigned long long x, unsigned long long y) {
    return static_cast<unsigned int>((x + y - 1ull) / y);
}


inline int choose_hybrid_block_schedule(
    double desired_linear_share,
    unsigned int estimated_linear_blocks,
    unsigned long long post_rows)
{
    // Map the current work balance to an existing CTA ordering.  The wave
    // variants are preferred only when both sides have enough work to sustain
    // a coarse wave; small launches use the finer-grained ratios.
    const bool large_launch =
        estimated_linear_blocks >= 16u && post_rows >= 16ull;
    if (desired_linear_share >= 0.90) return 0; // linear-first
    if (desired_linear_share <= 0.10) return 1; // post-first
    if (desired_linear_share >= 0.74) return large_launch ? 8 : 5; // 16:4 or 4:1
    if (desired_linear_share >= 0.58) return 3; // 2:1
    if (desired_linear_share <= 0.26) return 6; // 1:4
    if (desired_linear_share <= 0.42) return 4; // 1:2
    return large_launch ? 7 : 2; // 8:8 or 1:1
}

inline Decision make_warp_decision(
    WarpSplit split,
    int linear_m,
    int linear_n,
    unsigned long long post_rows,
    DecisionReason reason)
{
    Decision d;
    d.kind = LaunchKind::Warp;
    d.split = split;
    d.reason = reason;
    if (linear_m <= 0 || linear_n <= 0 || post_rows == 0ull ||
        split.linear_warps == 0u || split.dfs_warps == 0u) {
        d.kind = LaunchKind::Block;
        d.reason = DecisionReason::AutoBlockInvalidShape;
        return d;
    }
    const unsigned int tiles_m = div_up_u32(
        static_cast<unsigned long long>(linear_m),
        static_cast<unsigned long long>(split.linear_warps * 16u));
    const unsigned int tiles_n = div_up_u32(
        static_cast<unsigned long long>(linear_n), 128ull);
    d.linear_blocks = tiles_m * tiles_n;
    const unsigned long long capacity =
        static_cast<unsigned long long>(d.linear_blocks) * split.dfs_warps;
    d.attempted_rows = std::min(post_rows, capacity);
    d.dfs_fill = capacity == 0ull
        ? 0.0
        : static_cast<double>(d.attempted_rows) / static_cast<double>(capacity);
    d.post_coverage = post_rows == 0ull
        ? 0.0
        : static_cast<double>(d.attempted_rows) / static_cast<double>(post_rows);
    return d;
}

inline Decision choose_launch(
    const Config& cfg,
    int linear_m,
    int linear_k,
    int linear_n,
    unsigned long long post_rows,
    int remaining_depth)
{
    if (cfg.mode == Mode::BlockOnly || cfg.mode == Mode::Legacy) {
        Decision d;
        d.kind = LaunchKind::Block;
        d.block_schedule = cfg.block_schedule;
        d.reason = DecisionReason::ExplicitBlock;
        return d;
    }
    if (cfg.mode == Mode::WarpOnly) {
        return make_warp_decision(
            cfg.warp_split,
            linear_m,
            linear_n,
            post_rows,
            DecisionReason::ExplicitWarp);
    }

    Decision block;
    block.kind = LaunchKind::Block;
    block.reason = DecisionReason::AutoBlockInvalidShape;
    if (linear_m <= 0 || linear_k <= 0 || linear_n <= 0 || post_rows == 0ull) {
        return block;
    }

    const unsigned int stripes_m = div_up_u32(
        static_cast<unsigned long long>(linear_m), 16ull);
    const unsigned int tiles_n = div_up_u32(
        static_cast<unsigned long long>(linear_n), 128ull);
    const unsigned int tiles_k = div_up_u32(
        static_cast<unsigned long long>(linear_k), 16ull);
    const double linear_work = std::max(
        1.0,
        static_cast<double>(stripes_m) *
            static_cast<double>(tiles_n) *
            static_cast<double>(tiles_k));
    const double dfs_work = std::max(
        1.0,
        static_cast<double>(post_rows) *
            static_cast<double>(std::max(1, remaining_depth)) *
            std::max(0.01, cfg.hybrid_dfs_weight));
    const double desired_linear_share = linear_work / (linear_work + dfs_work);
    const unsigned int estimated_block_linear_blocks =
        div_up_u32(static_cast<unsigned long long>(linear_m), 64ull) * tiles_n;
    const int automatic_block_schedule = choose_hybrid_block_schedule(
        desired_linear_share,
        estimated_block_linear_blocks,
        post_rows);
    block.block_schedule = automatic_block_schedule;
    block.desired_linear_share = desired_linear_share;

    Decision best;
    best.score = -1.0;
    for (unsigned int linear_warps = 1u; linear_warps <= 7u; ++linear_warps) {
        const WarpSplit split{linear_warps, 8u - linear_warps};
        Decision candidate = make_warp_decision(
            split,
            linear_m,
            linear_n,
            post_rows,
            DecisionReason::AutoWarpBalanced);
        candidate.desired_linear_share = desired_linear_share;
        candidate.block_schedule = automatic_block_schedule;
        if (candidate.linear_blocks == 0u) continue;

        const double actual_linear_share =
            static_cast<double>(linear_warps) / 8.0;
        const double ratio_score = std::max(
            0.0,
            1.0 - 2.0 * std::abs(actual_linear_share - desired_linear_share));
        const double useful_stripes =
            static_cast<double>(stripes_m) * static_cast<double>(tiles_n);
        const double allocated_stripes =
            static_cast<double>(candidate.linear_blocks) * linear_warps;
        const double padding_efficiency = allocated_stripes <= 0.0
            ? 0.0
            : std::min(1.0, useful_stripes / allocated_stripes);
        candidate.score =
            0.55 * ratio_score +
            0.20 * candidate.dfs_fill +
            0.15 * candidate.post_coverage +
            0.10 * padding_efficiency;
        if (candidate.score > best.score) best = candidate;
    }

    if (best.score < 0.0) return block;
    if (linear_m > cfg.hybrid_max_m) {
        best.kind = LaunchKind::Block;
        best.reason = DecisionReason::AutoBlockLargeLinear;
        return best;
    }
    if (best.linear_blocks > cfg.hybrid_max_linear_blocks) {
        best.kind = LaunchKind::Block;
        best.reason = DecisionReason::AutoBlockTooManyTiles;
        return best;
    }
    if (best.linear_blocks < cfg.hybrid_min_linear_blocks) {
        best.kind = LaunchKind::Block;
        best.reason = DecisionReason::AutoBlockInsufficientConcurrency;
        return best;
    }
    if (best.dfs_fill < cfg.hybrid_min_dfs_fill) {
        best.kind = LaunchKind::Block;
        best.reason = DecisionReason::AutoBlockDfsUnderfilled;
        return best;
    }
    if (best.post_coverage < cfg.hybrid_min_post_coverage) {
        best.kind = LaunchKind::Block;
        best.reason = DecisionReason::AutoBlockLowCoverage;
        return best;
    }
    return best;
}

} // namespace experiment
} // namespace egsm_fusion

#endif // EGSM_FUSION_EXPERIMENT_CONFIG_H
