#pragma once

// User-facing configuration for BMS2_neugn_fusion.
// Normal runs need only --mode and --tuning. Legacy fine-grained flags remain
// available as advanced overrides for reproducibility.

constexpr uint32_t kWarpSize = 32;
constexpr uint32_t kMaxQueryNodes = 30;
constexpr uint32_t kMaxDataGraphNodes = 64;
constexpr uint8_t kUnmapped = 0xffu;

enum class BMS2FusionMode {
  None,
  Block,
  Warp,
  Adaptive
};

enum class RunMode {
  Auto,
  BMS2,
  NeuGN,
  Block,
  Warp
};

enum class TuningProfile {
  Safe,
  Balanced,
  Throughput
};

inline const char* fusionModeName(BMS2FusionMode mode) {
  switch (mode) {
    case BMS2FusionMode::None: return "none";
    case BMS2FusionMode::Block: return "block";
    case BMS2FusionMode::Warp: return "warp";
    case BMS2FusionMode::Adaptive: return "adaptive";
  }
  return "unknown";
}

inline const char* runModeName(RunMode mode) {
  switch (mode) {
    case RunMode::Auto: return "auto";
    case RunMode::BMS2: return "bms2";
    case RunMode::NeuGN: return "neugn";
    case RunMode::Block: return "block";
    case RunMode::Warp: return "warp";
  }
  return "unknown";
}

inline const char* tuningProfileName(TuningProfile profile) {
  switch (profile) {
    case TuningProfile::Safe: return "safe";
    case TuningProfile::Balanced: return "balanced";
    case TuningProfile::Throughput: return "throughput";
  }
  return "unknown";
}

struct Args {
  std::string data_file;
  std::string query_file;
  std::string neugn_dir;

  RunMode run_mode = RunMode::Auto;
  TuningProfile tuning_profile = TuningProfile::Balanced;

  size_t max_data_graphs = std::numeric_limits<size_t>::max();
  size_t max_query_graphs = std::numeric_limits<size_t>::max();
  size_t refinement_steps = 0;

  // Batch and workspace values. Normally selected by --tuning.
  size_t task_batch_size = 128;
  size_t bms2_task_batch_size = 8192;
  size_t query_batch_size = 16;
  size_t neugn_batch_rows = 2048;
  size_t global_depth_bucket_tasks = 4096;
  size_t max_prefixes = 131'072;

  int neugn_depth = 4;
  size_t neugn_min_query_vertices = 8;
  int device_id = 0;

  bool skip_join = false;
  bool baseline_only = false;
  bool strict_neugn = false;
  bool use_cublas = false;
  bool device_callable = true;
  bool print_config_only = false;
  bool verbose_stats = false;

  // Fusion values. Normally selected by --mode.
  unsigned int fusion_post_blocks_per_linear = 8;
  int fusion_schedule = 2;
  int fusion_warp_min_m = 1;
  int fusion_warp_max_m = 512;
  unsigned int fusion_warp_max_linear_blocks = 54;
  unsigned int fusion_block_max_linear_blocks = 108;
  unsigned int fusion_min_pending_tasks = 4;
  BMS2FusionMode fusion_mode = BMS2FusionMode::Adaptive;

  bool enable_budget_probe = true;
  uint32_t probe_budget_per_lane = 64;
};

inline RunMode parseRunMode(const std::string& value) {
  if (value == "auto") return RunMode::Auto;
  if (value == "bms2") return RunMode::BMS2;
  if (value == "neugn") return RunMode::NeuGN;
  if (value == "block") return RunMode::Block;
  if (value == "warp") return RunMode::Warp;
  throw std::runtime_error("--mode must be auto|bms2|neugn|block|warp");
}

inline TuningProfile parseTuningProfile(const std::string& value) {
  if (value == "safe") return TuningProfile::Safe;
  if (value == "balanced") return TuningProfile::Balanced;
  if (value == "throughput") return TuningProfile::Throughput;
  throw std::runtime_error("--tuning must be safe|balanced|throughput");
}

inline BMS2FusionMode parseFusionMode(const std::string& value) {
  if (value == "none") return BMS2FusionMode::None;
  if (value == "block") return BMS2FusionMode::Block;
  if (value == "warp") return BMS2FusionMode::Warp;
  if (value == "adaptive") return BMS2FusionMode::Adaptive;
  throw std::runtime_error("--fusion-mode must be none|block|warp|adaptive");
}

inline void applyTuningProfile(Args& args, TuningProfile profile) {
  args.tuning_profile = profile;
  switch (profile) {
    case TuningProfile::Safe:
      args.task_batch_size = 64;
      args.bms2_task_batch_size = 4096;
      args.query_batch_size = 8;
      args.neugn_batch_rows = 512;
      args.global_depth_bucket_tasks = 1024;
      args.max_prefixes = 32'768;
      args.fusion_post_blocks_per_linear = 4;
      args.fusion_warp_max_linear_blocks = 27;
      args.fusion_block_max_linear_blocks = 54;
      break;
    case TuningProfile::Balanced:
      args.task_batch_size = 128;
      args.bms2_task_batch_size = 8192;
      args.query_batch_size = 16;
      args.neugn_batch_rows = 2048;
      args.global_depth_bucket_tasks = 4096;
      args.max_prefixes = 131'072;
      args.fusion_post_blocks_per_linear = 8;
      args.fusion_warp_max_linear_blocks = 54;
      args.fusion_block_max_linear_blocks = 108;
      break;
    case TuningProfile::Throughput:
      args.task_batch_size = 256;
      args.bms2_task_batch_size = 16'384;
      args.query_batch_size = 32;
      args.neugn_batch_rows = 4096;
      args.global_depth_bucket_tasks = 8192;
      args.max_prefixes = 262'144;
      args.fusion_post_blocks_per_linear = 16;
      args.fusion_warp_max_linear_blocks = 54;
      args.fusion_block_max_linear_blocks = 108;
      break;
  }
}

inline void applyRunMode(Args& args, RunMode mode) {
  args.run_mode = mode;
  args.baseline_only = false;
  args.enable_budget_probe = true;
  switch (mode) {
    case RunMode::Auto:
      args.fusion_mode = BMS2FusionMode::Adaptive;
      break;
    case RunMode::BMS2:
      args.baseline_only = true;
      args.fusion_mode = BMS2FusionMode::None;
      break;
    case RunMode::NeuGN:
      args.enable_budget_probe = false;
      args.fusion_mode = BMS2FusionMode::None;
      break;
    case RunMode::Block:
      args.fusion_mode = BMS2FusionMode::Block;
      break;
    case RunMode::Warp:
      args.fusion_mode = BMS2FusionMode::Warp;
      break;
  }
}

inline void printUsage() {
  std::cout
      << "Usage: BMS2_neugn_fusion -D <data.dat> -Q <query.dat> [--neugn-dir DIR] [options]\n\n"
      << "Primary options:\n"
      << "  -D, -d, --data PATH       BMS2 data .dat file\n"
      << "  -Q, -q, --query PATH      BMS2 query .dat file\n"
      << "  --neugn-dir PATH          CUDA-exported NeuGN model directory\n"
      << "  -i, --iterations N        BMS2 candidate refinement steps\n"
      << "  --mode MODE               auto|bms2|neugn|block|warp (default: auto)\n"
      << "  --tuning PROFILE          safe|balanced|throughput (default: balanced)\n"
      << "  --query-gate N            NeuGN query-size gate (default: 8)\n"
      << "  --neugn-depth N           NeuGN prefix depth (default: 4)\n"
      << "  --probe-budget N          BMS2 probe states/lane; 0 disables (default: 64)\n"
      << "  --device N                CUDA device id\n"
      << "  --print-config            Print the resolved configuration and exit\n"
      << "  --verbose-stats           Print the full diagnostic report\n"
      << "  --advanced-help           Show all reproducibility/tuning overrides\n"
      << "  -h, --help                Show this help\n\n"
      << "Typical command:\n"
      << "  BMS2_neugn_fusion -D data.dat -Q query.dat --neugn-dir MODEL -i 6 --mode auto\n";
}

inline void printAdvancedUsage() {
  printUsage();
  std::cout
      << "\nAdvanced overrides (legacy command lines remain valid):\n"
      << "  --task-batch-size N\n"
      << "  --bms2-task-batch-size N\n"
      << "  --query-batch-size N\n"
      << "  --neugn-batch-rows N\n"
      << "  --global-depth-bucket-tasks N\n"
      << "  --max-prefixes N\n"
      << "  --max-data-graphs N\n"
      << "  --max-query-graphs N\n"
      << "  --strict-neugn\n"
      << "  --fusion-mode none|block|warp|adaptive\n"
      << "  --fusion-post-blocks N\n"
      << "  --fusion-schedule N\n"
      << "  --fusion-warp-min-m N\n"
      << "  --fusion-warp-max-m N\n"
      << "  --fusion-warp-max-blocks N\n"
      << "  --fusion-block-max-blocks N\n"
      << "  --fusion-min-pending-tasks N\n"
      << "  --no-budget-probe\n"
      << "  --baseline\n"
      << "  --skip-join\n"
      << "  --no-cublas, --device-callable, --find-first, -p, -c MODE\n";
}

inline void printEffectiveConfig(const Args& args) {
  std::cout
      << "mode=" << runModeName(args.run_mode) << "\n"
      << "tuning=" << tuningProfileName(args.tuning_profile) << "\n"
      << "query_gate=" << args.neugn_min_query_vertices << "\n"
      << "neugn_depth=" << args.neugn_depth << "\n"
      << "probe_budget=" << (args.enable_budget_probe ? args.probe_budget_per_lane : 0u) << "\n"
      << "fusion_mode=" << fusionModeName(args.fusion_mode) << "\n"
      << "query_batch_size=" << args.query_batch_size << "\n"
      << "neugn_seed_task_batch_size=" << args.task_batch_size << "\n"
      << "bms2_task_batch_size=" << args.bms2_task_batch_size << "\n"
      << "global_depth_bucket_tasks=" << args.global_depth_bucket_tasks << "\n"
      << "neugn_batch_rows=" << args.neugn_batch_rows << "\n"
      << "max_prefixes=" << args.max_prefixes << "\n";
}

inline Args parseArgs(int argc, char** argv) {
  Args args;

  // Pass 1: resolve the two grouped profiles independently of option order.
  RunMode requested_mode = RunMode::Auto;
  TuningProfile requested_tuning = TuningProfile::Balanced;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if ((a == "--mode" || a == "--tuning") && i + 1 >= argc) {
      throw std::runtime_error("Missing value for " + a);
    }
    if (a == "--mode") requested_mode = parseRunMode(argv[++i]);
    else if (a == "--tuning") requested_tuning = parseTuningProfile(argv[++i]);
  }
  applyTuningProfile(args, requested_tuning);
  applyRunMode(args, requested_mode);

  // Pass 2: parse paths, common controls, and optional advanced overrides.
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto requireValue = [&](const char* opt) -> std::string {
      if (i + 1 >= argc) throw std::runtime_error(std::string("Missing value for ") + opt);
      return argv[++i];
    };

    if (a == "-D" || a == "-d" || a == "--data") {
      args.data_file = requireValue(a.c_str());
    } else if (a == "-Q" || a == "-q" || a == "--query") {
      args.query_file = requireValue(a.c_str());
    } else if (a == "--neugn-dir") {
      args.neugn_dir = requireValue(a.c_str());
    } else if (a == "--mode" || a == "--tuning") {
      (void)requireValue(a.c_str());
    } else if (a == "--query-gate" || a == "--neugn-min-query-vertices") {
      args.neugn_min_query_vertices = static_cast<size_t>(std::stoull(requireValue(a.c_str())));
    } else if (a == "--neugn-depth") {
      args.neugn_depth = std::stoi(requireValue(a.c_str()));
    } else if (a == "--probe-budget") {
      args.probe_budget_per_lane = static_cast<uint32_t>(std::stoul(requireValue(a.c_str())));
      args.enable_budget_probe = args.probe_budget_per_lane != 0u;
    } else if (a == "-i" || a == "--iterations") {
      args.refinement_steps = static_cast<size_t>(std::stoull(requireValue(a.c_str())));
    } else if (a == "--device") {
      args.device_id = std::stoi(requireValue(a.c_str()));
    } else if (a == "--print-config") {
      args.print_config_only = true;
    } else if (a == "--verbose-stats") {
      args.verbose_stats = true;
    } else if (a == "--advanced-help") {
      printAdvancedUsage();
      std::exit(0);
    } else if (a == "-h" || a == "--help") {
      printUsage();
      std::exit(0);

    // Advanced/reproducibility overrides.
    } else if (a == "--task-batch-size") {
      args.task_batch_size = static_cast<size_t>(std::stoull(requireValue(a.c_str())));
    } else if (a == "--bms2-task-batch-size") {
      args.bms2_task_batch_size = static_cast<size_t>(std::stoull(requireValue(a.c_str())));
    } else if (a == "--query-batch-size") {
      args.query_batch_size = static_cast<size_t>(std::stoull(requireValue(a.c_str())));
    } else if (a == "--neugn-batch-rows") {
      args.neugn_batch_rows = static_cast<size_t>(std::stoull(requireValue(a.c_str())));
    } else if (a == "--global-depth-bucket-tasks") {
      args.global_depth_bucket_tasks = static_cast<size_t>(std::stoull(requireValue(a.c_str())));
    } else if (a == "--max-prefixes") {
      args.max_prefixes = static_cast<size_t>(std::stoull(requireValue(a.c_str())));
    } else if (a == "--max-data-graphs") {
      args.max_data_graphs = static_cast<size_t>(std::stoull(requireValue(a.c_str())));
    } else if (a == "--max-query-graphs") {
      args.max_query_graphs = static_cast<size_t>(std::stoull(requireValue(a.c_str())));
    } else if (a == "--strict-neugn") {
      args.strict_neugn = true;
    } else if (a == "--fusion-mode") {
      args.fusion_mode = parseFusionMode(requireValue(a.c_str()));
    } else if (a == "--fusion-post-blocks") {
      args.fusion_post_blocks_per_linear = static_cast<unsigned int>(std::stoul(requireValue(a.c_str())));
    } else if (a == "--fusion-schedule") {
      args.fusion_schedule = std::stoi(requireValue(a.c_str()));
    } else if (a == "--fusion-warp-min-m") {
      args.fusion_warp_min_m = std::stoi(requireValue(a.c_str()));
    } else if (a == "--fusion-warp-max-m") {
      args.fusion_warp_max_m = std::stoi(requireValue(a.c_str()));
    } else if (a == "--fusion-warp-max-blocks") {
      args.fusion_warp_max_linear_blocks = static_cast<unsigned int>(std::stoul(requireValue(a.c_str())));
    } else if (a == "--fusion-block-max-blocks") {
      args.fusion_block_max_linear_blocks = static_cast<unsigned int>(std::stoul(requireValue(a.c_str())));
    } else if (a == "--fusion-min-pending-tasks") {
      args.fusion_min_pending_tasks = static_cast<unsigned int>(std::stoul(requireValue(a.c_str())));
    } else if (a == "--no-budget-probe") {
      args.enable_budget_probe = false;
    } else if (a == "--fusion-warp-level") {
      args.fusion_mode = BMS2FusionMode::Warp;
    } else if (a == "--fusion-warp-level-adaptive") {
      args.fusion_mode = BMS2FusionMode::Adaptive;
    } else if (a == "--baseline") {
      args.baseline_only = true;
      args.run_mode = RunMode::BMS2;
      args.fusion_mode = BMS2FusionMode::None;
    } else if (a == "--skip-join") {
      args.skip_join = true;
    } else if (a == "--no-cublas") {
      args.use_cublas = false;
    } else if (a == "--device-callable") {
      args.device_callable = true;
    } else if (a == "--find-first" || a == "-p") {
      // Compatibility no-op. This executable is find-first only.
    } else if (a == "-c" || a == "--candidate-domain") {
      (void)requireValue(a.c_str());
    } else if (a == "--find-all") {
      throw std::runtime_error("BMS2_neugn_fusion implements find-first only");
    } else {
      throw std::runtime_error("Unknown argument: " + a);
    }
  }

  if (!args.print_config_only && (args.data_file.empty() || args.query_file.empty())) {
    throw std::runtime_error("Missing -D <data.dat> or -Q <query.dat>");
  }
  if (!args.baseline_only && !args.skip_join && !args.print_config_only && args.neugn_dir.empty()) {
    throw std::runtime_error("--neugn-dir is required unless --mode bms2 or --skip-join is used");
  }
  if (args.neugn_depth < 1 || args.neugn_depth > static_cast<int>(kMaxQueryNodes)) {
    throw std::runtime_error("--neugn-depth must be in [1, 30]");
  }
  if (args.neugn_min_query_vertices < 1 ||
      args.neugn_min_query_vertices > static_cast<size_t>(kMaxQueryNodes)) {
    throw std::runtime_error("--query-gate must be in [1, 30]");
  }
  if (args.task_batch_size == 0 || args.bms2_task_batch_size == 0 ||
      args.query_batch_size == 0 || args.neugn_batch_rows == 0 ||
      args.global_depth_bucket_tasks == 0 || args.max_prefixes == 0) {
    throw std::runtime_error("Resolved batch/workspace sizes must be positive");
  }
  if (args.fusion_post_blocks_per_linear == 0u ||
      args.fusion_schedule < 0 || args.fusion_schedule > 4 ||
      args.fusion_warp_min_m < 1 || args.fusion_warp_max_m < args.fusion_warp_min_m ||
      args.fusion_warp_max_linear_blocks == 0u ||
      args.fusion_block_max_linear_blocks == 0u ||
      args.fusion_min_pending_tasks == 0u) {
    throw std::runtime_error("Invalid advanced fusion thresholds");
  }
  if (args.enable_budget_probe && args.probe_budget_per_lane == 0u) {
    throw std::runtime_error("Probe budget must be positive when probing is enabled");
  }
  return args;
}
