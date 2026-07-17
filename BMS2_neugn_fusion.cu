#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <locale>
#include <memory>
#include <numeric>
#include <queue>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <cub/cub.cuh>
#include <thrust/device_ptr.h>
#include <thrust/sort.h>
#include <thrust/system/cuda/execution_policy.h>

#include "candidates.hpp"
#include "cuda_runtime_abstraction.hpp"
#include "graph.hpp"
#include "gmcr.hpp"
#include "io.hpp"
#include "isomorphism.hpp"
#include "signature.hpp"

#include "neugn/neug_model.hpp"
#include "neugn/kernels.cuh"
#include "neugn/device_callable.cuh"
#include "fusion/fusion_linear_lowp.h"

namespace bms2_neugn {
#include "bms2_neugn_fusion/config.cuh"
#include "bms2_neugn_fusion/memory_graph.cuh"
#include "bms2_neugn_fusion/prefix_kernels.cuh"
#include "bms2_neugn_fusion/dfs_kernels.cuh"
#include "bms2_neugn_fusion/fusion_kernels.cuh"
#include "bms2_neugn_fusion/query_tokenizer.cuh"
#include "bms2_neugn_fusion/query_runtime.cuh"
#include "bms2_neugn_fusion/cross_query_runtime.cuh"
#include "bms2_neugn_fusion/priority_fusion.cuh"
#include "bms2_neugn_fusion/probe_pipeline.cuh"
#include "bms2_neugn_fusion/application.cuh"
}  // namespace bms2_neugn

int main(int argc, char** argv) {
  try {
    const bms2_neugn::Args args = bms2_neugn::parseArgs(argc, argv);
    if (args.print_config_only) {
      bms2_neugn::printEffectiveConfig(args);
      return 0;
    }
    return bms2_neugn::runApplication(args);
  } catch (const std::exception& e) {
    std::cerr << "[BMS2+NeuGN+Fusion][CUDA] Error: " << e.what() << "\n";
    return 2;
  }
}
