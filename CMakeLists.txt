cmake_minimum_required(VERSION 3.10)
project(EGSM LANGUAGES CUDA CXX)
set(CMAKE_VERBOSE_MAKEFILE on)

set(CMAKE_CXX_COMPILER g++)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED True)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED True)
set(CMAKE_BUILD_TYPE RELEASE)

include_directories(${PROJECT_SOURCE_DIR})
include_directories(/usr/local/cuda-12.6/include)

add_library(nd SHARED 
    utils/nucleus/bucket.cpp
    utils/nucleus/hierarchy.cpp utils/nucleus/k3-4.cpp
    utils/nucleus/kcore.cpp utils/nucleus/ktruss.cpp
    utils/nucleus/nd_interface.cpp utils/nucleus/util.cpp
    utils/nucleus/bucket.h utils/nucleus/nd_interface.h
    utils/nucleus/nd.h)

set_target_properties(nd PROPERTIES
    POSITION_INDEPENDENT_CODE ON)

add_library(link STATIC
    utils/CLI11.hpp utils/config.h
    utils/cuda_helpers.h utils/helpers.h
    utils/globals.h utils/globals.cu
    utils/mem_pool.h utils/mem_pool.cu
    utils/search.cuh utils/types.h
    
    structures/hashed_trie_manager_kernel.h
    structures/hashed_trie_manager_kernel.cu
    structures/hashed_trie_manager.h
    structures/hashed_trie_manager.cu
    structures/hashed_tries.h
    structures/hashed_tries.cu
    
    processing/common.h
    processing/join_bfs_dfs.h
    processing/join_bfs_dfs.cu
    processing/neugn_bfs_dfs.h
    processing/neugn_bfs_dfs.cu
    processing/join_bfs.h
    processing/join_bfs.cu
    processing/plan.h
    processing/plan.cu

    fusion/fusion_linear_lowp.h
    fusion/fusion_linear_lowp.cu
    fusion/fused_postjoin_linear_lowp.h
    
    graph/graph_gpu.h
    graph/graph_gpu.cu
    
    execution/execution.h execution/execution.cu
    neugn/neugn_input_builder.hpp
    neugn/neugn_input_builder.cu
    neugn/neug_model.hpp
    neugn/neug_model.cpp
    neugn/tensor_io.hpp
    neugn/tensor_io.cpp
    neugn/device_callable.cuh
    neugn/device_callable.cu
    neugn/kernels.cuh
    neugn/kernels.cu)

set_target_properties(link PROPERTIES
    CUDA_ARCHITECTURES "80"
    CUDA_SEPARABLE_COMPILATION ON
    POSITION_INDEPENDENT_CODE ON)

# Maximum number of CUDA Dynamic Parallelism DFS load-balancing jobs that may
# be in flight at the same time.  join_bfs_dfs.cu falls back to parent-warp DFS
# when this software budget is exhausted.
set(EGSM_DEVICE_LB_MAX_INFLIGHT "128" CACHE STRING
    "Maximum number of dynamic DFS load-balancing jobs concurrently in flight")
target_compile_definitions(link PRIVATE
    EGSM_DEVICE_LB_MAX_INFLIGHT=${EGSM_DEVICE_LB_MAX_INFLIGHT})

target_compile_options(link PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:
    --generate-line-info
    --expt-relaxed-constexpr
    -Xptxas=\"-v\"
    -DTHRUST_IGNORE_CUB_VERSION_CHECK
    >)

add_executable(EGSM
    main.cpp
    graph/graph.h
    graph/graph.cpp
    graph/operations.h
    graph/operations.cpp)

set_target_properties(EGSM PROPERTIES
    CUDA_ARCHITECTURES "80"
    CUDA_SEPARABLE_COMPILATION ON
    POSITION_INDEPENDENT_CODE ON)

target_compile_options(EGSM PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:
    --generate-line-info
    --expt-relaxed-constexpr
    -Xptxas=\"-v\"
    -DTHRUST_IGNORE_CUB_VERSION_CHECK
    >)

# Force all objects from the EGSM CUDA/C++ static archive to be linked.
# Some CUDA host-launcher symbols are referenced from C++ objects in the same
# archive; using --whole-archive avoids archive extraction/order issues.
target_link_libraries(EGSM PUBLIC -Wl,--whole-archive link -Wl,--no-whole-archive nd cublas)


# FMS comparison utility: baseline original find-first vs NeuGN-guided prefix + direct DFS completion.
add_executable(cal_fms
    cal_fms.cu
    graph/graph.h
    graph/graph.cpp
    graph/operations.h
    graph/operations.cpp)

set_target_properties(cal_fms PROPERTIES
    CUDA_ARCHITECTURES "80"
    CUDA_SEPARABLE_COMPILATION ON
    POSITION_INDEPENDENT_CODE ON)

target_compile_options(cal_fms PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:
    --generate-line-info
    --expt-relaxed-constexpr
    -Xptxas="-v"
    -DTHRUST_IGNORE_CUB_VERSION_CHECK
    >)

target_link_libraries(cal_fms PUBLIC -Wl,--whole-archive link -Wl,--no-whole-archive nd cublas)

# Sequential single-query baseline over every query file in -q.
# This executable intentionally does not use the realctx producer-consumer
# overlap path; it repeatedly runs the original single-query EGSM flow and
# reports aggregate end-to-end wall time.
add_executable(EGSM_seq_single
    main_multiquery.cpp
    graph/graph.h
    graph/graph.cpp
    graph/operations.h
    graph/operations.cpp)

set_target_properties(EGSM_seq_single PROPERTIES
    CUDA_ARCHITECTURES "80"
    CUDA_SEPARABLE_COMPILATION ON
    POSITION_INDEPENDENT_CODE ON)

target_compile_options(EGSM_seq_single PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:
    --generate-line-info
    --expt-relaxed-constexpr
    -Xptxas="-v"
    -DTHRUST_IGNORE_CUB_VERSION_CHECK
    >)

target_link_libraries(EGSM_seq_single PUBLIC -Wl,--whole-archive link -Wl,--no-whole-archive nd cublas)

# Original EGSM find-first runner over every query file under -q.
# Dynamic-parallelism load balancing is throttled inside join_bfs_dfs.cu so
# large partial-result frontiers cannot exhaust the device pending-launch queue.
add_executable(EGSM_batch_findfirst
    main_EGSM.cu
    graph/graph.h
    graph/graph.cpp
    graph/operations.h
    graph/operations.cpp)

set_target_properties(EGSM_batch_findfirst PROPERTIES
    CUDA_ARCHITECTURES "80"
    CUDA_SEPARABLE_COMPILATION ON
    POSITION_INDEPENDENT_CODE ON)

target_compile_options(EGSM_batch_findfirst PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:
    --generate-line-info
    --expt-relaxed-constexpr
    -Xptxas="-v"
    -DTHRUST_IGNORE_CUB_VERSION_CHECK
    >)

target_compile_definitions(EGSM_batch_findfirst PRIVATE
    EGSM_DEVICE_LB_MAX_INFLIGHT=${EGSM_DEVICE_LB_MAX_INFLIGHT})

target_link_libraries(EGSM_batch_findfirst PUBLIC
    -Wl,--whole-archive link -Wl,--no-whole-archive nd cublas)

# Standalone multi-query stream-pipeline prototype. It keeps the original EGSM
# executable untouched. main_multiquery_pipeline.cu includes execution.cu inside
# its own translation unit, so this companion library intentionally excludes
# execution/execution.cu to avoid duplicate symbols.
# Dedicated heterogeneous real-query multi-query target.  This does not replace
# EGSM or EGSM_mq_pipeline.  It uses context-aware NeuGN/join kernels so several
# real query graphs can be preloaded and scheduled concurrently without racing on
# c_plan/tries/C_ORDER_OFFS/C_UTILS.
add_library(link_mq_realctx STATIC
    utils/CLI11.hpp utils/config.h utils/cuda_helpers.h utils/helpers.h
    utils/globals.h utils/globals.cu
    utils/mem_pool.h utils/mem_pool.cu
    utils/search.cuh utils/types.h

    structures/hashed_trie_manager_kernel.h
    structures/hashed_trie_manager_kernel.cu
    structures/hashed_trie_manager.h
    structures/hashed_trie_manager.cu
    structures/hashed_tries.h
    structures/hashed_tries.cu

    processing/common.h
    processing/mq_query_context.h
    processing/join_bfs_dfs.h
    processing/join_bfs_dfs.cu
    processing/neugn_bfs_dfs_realctx.h
    processing/neugn_bfs_dfs_realctx.cu
    processing/join_bfs.h
    processing/join_bfs.cu
    processing/plan.h
    processing/plan.cu

    fusion/post_join_chunk.h
    fusion/post_join_chunk.cu
    fusion/post_join_device.cuh
    fusion/fusion_linear_lowp.h
    fusion/fusion_linear_lowp.cu
    fusion/fused_postjoin_linear_lowp.h

    graph/graph_gpu.h
    graph/graph_gpu.cu

    neugn/neugn_input_builder.hpp
    neugn/neugn_input_builder.cu
    neugn/neug_model.hpp
    neugn/neug_model.cpp
    neugn/tensor_io.hpp
    neugn/tensor_io.cpp
    neugn/device_callable.cuh
    neugn/device_callable.cu
    neugn/kernels.cuh
    neugn/kernels.cu)

set_target_properties(link_mq_realctx PROPERTIES
    CUDA_ARCHITECTURES "80"
    CUDA_SEPARABLE_COMPILATION ON
    POSITION_INDEPENDENT_CODE ON)

target_compile_definitions(link_mq_realctx PRIVATE
    EGSM_DEVICE_LB_MAX_INFLIGHT=${EGSM_DEVICE_LB_MAX_INFLIGHT})

set(EGSM_MQ_POST_JOIN_OVERLAP_MIN_BLOCKS "8" CACHE STRING "__launch_bounds__ minBlocksPerSM for resource-shaped MQ post join overlap variant")

target_compile_options(link_mq_realctx PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:
    --generate-line-info
    --expt-relaxed-constexpr
    -Xptxas=\"-v\"
    -DTHRUST_IGNORE_CUB_VERSION_CHECK
    -DEGSM_MQ_POST_JOIN_OVERLAP_MIN_BLOCKS=${EGSM_MQ_POST_JOIN_OVERLAP_MIN_BLOCKS}
    >)

add_executable(EGSM_mq_realctx
    main_multiquery_realctx.cu
    graph/graph.h
    graph/graph.cpp
    graph/operations.h
    graph/operations.cpp)

set_target_properties(EGSM_mq_realctx PROPERTIES
    CUDA_ARCHITECTURES "80"
    CUDA_SEPARABLE_COMPILATION ON
    POSITION_INDEPENDENT_CODE ON)

target_compile_options(EGSM_mq_realctx PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:
    --generate-line-info
    --expt-relaxed-constexpr
    -Xptxas=\"-v\"
    -DTHRUST_IGNORE_CUB_VERSION_CHECK
    >)

option(EGSM_ENABLE_NVTX "Enable NVTX annotations for EGSM_mq_realctx profiling" ON)
if(EGSM_ENABLE_NVTX)
    find_path(EGSM_NVTX3_INCLUDE_DIR
        NAMES nvtx3/nvToolsExt.h
        HINTS
            /usr/local/cuda/include
            /usr/local/cuda-12.8/include
            /usr/local/cuda-12.6/include
            $ENV{CUDA_HOME}/include
            $ENV{CUDA_PATH}/include)
    if(EGSM_NVTX3_INCLUDE_DIR)
        message(STATUS "NVTX v3 enabled for EGSM_mq_realctx: ${EGSM_NVTX3_INCLUDE_DIR}")
        target_include_directories(EGSM_mq_realctx PRIVATE ${EGSM_NVTX3_INCLUDE_DIR})
        target_compile_definitions(EGSM_mq_realctx PRIVATE EGSM_ENABLE_NVTX=1)
    else()
        message(WARNING "NVTX requested but nvtx3/nvToolsExt.h was not found; building EGSM_mq_realctx without NVTX ranges.")
        target_compile_definitions(EGSM_mq_realctx PRIVATE EGSM_ENABLE_NVTX=0)
    endif()
else()
    target_compile_definitions(EGSM_mq_realctx PRIVATE EGSM_ENABLE_NVTX=0)
endif()

target_link_libraries(EGSM_mq_realctx PUBLIC -Wl,--whole-archive link_mq_realctx -Wl,--no-whole-archive nd cublas)

# Dedicated fusion entry.  main_fusion.cu owns the prefix-to-neugn_depth
# pipeline and true post-join chunk queue; it does not include main_multiquery_realctx.cu.
add_executable(EGSM_fusion
    main_fusion.cu
    graph/graph.h
    graph/graph.cpp
    graph/operations.h
    graph/operations.cpp)

set_target_properties(EGSM_fusion PROPERTIES
    CUDA_ARCHITECTURES "80"
    CUDA_SEPARABLE_COMPILATION ON
    POSITION_INDEPENDENT_CODE ON)

target_compile_options(EGSM_fusion PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:
    --generate-line-info
    --expt-relaxed-constexpr
    -Xptxas="-v"
    -DTHRUST_IGNORE_CUB_VERSION_CHECK
    >)

if(EGSM_ENABLE_NVTX AND EGSM_NVTX3_INCLUDE_DIR)
    target_include_directories(EGSM_fusion PRIVATE ${EGSM_NVTX3_INCLUDE_DIR})
    target_compile_definitions(EGSM_fusion PRIVATE EGSM_ENABLE_NVTX=1)
else()
    target_compile_definitions(EGSM_fusion PRIVATE EGSM_ENABLE_NVTX=0)
endif()

target_link_libraries(EGSM_fusion PUBLIC -Wl,--whole-archive link_mq_realctx -Wl,--no-whole-archive nd cublas)

# -----------------------------------------------------------------------------
# Additive kernel-fusion experiment target.
# The original link_mq_realctx library and EGSM_fusion executable above remain
# unchanged.  This variant replaces only the realctx fusion translation unit
# and uses main_fusion_experiment.cu, so all legacy code paths and CLI flags are
# preserved independently.
get_target_property(EGSM_MQ_EXPERIMENT_SOURCES link_mq_realctx SOURCES)
list(FILTER EGSM_MQ_EXPERIMENT_SOURCES EXCLUDE
    REGEX "(^|/)processing/neugn_bfs_dfs_realctx\\.cu$")
list(APPEND EGSM_MQ_EXPERIMENT_SOURCES
    processing/neugn_bfs_dfs_realctx_experiment.cu
    fusion/fusion_experiment_config.h
    fusion/fusion_experiment_kernels.h
    fusion/fusion_experiment_post_join_device.cuh)

add_library(link_mq_realctx_experiment STATIC
    ${EGSM_MQ_EXPERIMENT_SOURCES})

set_target_properties(link_mq_realctx_experiment PROPERTIES
    CUDA_ARCHITECTURES "80"
    CUDA_SEPARABLE_COMPILATION ON
    POSITION_INDEPENDENT_CODE ON)

target_compile_definitions(link_mq_realctx_experiment PRIVATE
    EGSM_DEVICE_LB_MAX_INFLIGHT=${EGSM_DEVICE_LB_MAX_INFLIGHT})

target_compile_options(link_mq_realctx_experiment PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:
    --generate-line-info
    --expt-relaxed-constexpr
    -Xptxas="-v"
    -DTHRUST_IGNORE_CUB_VERSION_CHECK
    -DEGSM_MQ_POST_JOIN_OVERLAP_MIN_BLOCKS=${EGSM_MQ_POST_JOIN_OVERLAP_MIN_BLOCKS}
    >)

add_executable(EGSM_fusion_experiment
    main_fusion_experiment.cu
    graph/graph.h
    graph/graph.cpp
    graph/operations.h
    graph/operations.cpp)

set_target_properties(EGSM_fusion_experiment PROPERTIES
    CUDA_ARCHITECTURES "80"
    CUDA_SEPARABLE_COMPILATION ON
    POSITION_INDEPENDENT_CODE ON)

target_compile_options(EGSM_fusion_experiment PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:
    --generate-line-info
    --expt-relaxed-constexpr
    -Xptxas="-v"
    -DTHRUST_IGNORE_CUB_VERSION_CHECK
    >)

if(EGSM_ENABLE_NVTX AND EGSM_NVTX3_INCLUDE_DIR)
    target_include_directories(EGSM_fusion_experiment PRIVATE ${EGSM_NVTX3_INCLUDE_DIR})
    target_compile_definitions(EGSM_fusion_experiment PRIVATE EGSM_ENABLE_NVTX=1)
else()
    target_compile_definitions(EGSM_fusion_experiment PRIVATE EGSM_ENABLE_NVTX=0)
endif()

target_link_libraries(EGSM_fusion_experiment PUBLIC
    -Wl,--whole-archive link_mq_realctx_experiment -Wl,--no-whole-archive
    nd cublas)

# -----------------------------------------------------------------------------
# BMS2 + NeuGN entry for the BMS2 batched .dat workload.
#
# This target keeps the existing EGSM executables unchanged.  It reuses the
# NeuGN inference implementation from this repository, while the filtering,
# refinement, GMCR task generation, induced matching semantics, and per-pair
# find-first completion follow BMS2.
#
# The server target is NVIDIA A100 (SM 80), matching the other EGSM targets.
add_executable(BMS2_neugn
    BMS2_neugn.cu
    neugn/neug_model.cpp
    neugn/tensor_io.cpp
    neugn/kernels.cu
    neugn/device_callable.cu
    fusion/fusion_linear_lowp.cu)

target_include_directories(BMS2_neugn PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/bms2/include)

target_compile_definitions(BMS2_neugn PRIVATE
    SIGMO_BACKEND_CUDA=1
    SIGMO_ALLOCATION=1)

set_target_properties(BMS2_neugn PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    CUDA_STANDARD 20
    CUDA_STANDARD_REQUIRED ON
    CUDA_ARCHITECTURES "80"
    CUDA_SEPARABLE_COMPILATION ON
    POSITION_INDEPENDENT_CODE ON)

target_compile_options(BMS2_neugn PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:
        --generate-line-info
        --expt-relaxed-constexpr
        -Xptxas=-v
        -DTHRUST_IGNORE_CUB_VERSION_CHECK
    >
    $<$<COMPILE_LANGUAGE:CXX>:-O3>)

target_link_libraries(BMS2_neugn PRIVATE cublas)

# -----------------------------------------------------------------------------
# Additive BMS2 + NeuGN fusion entry.
# The implementation is split into readable internal modules under
# bms2_neugn_fusion/. The public entry remains BMS2_neugn_fusion.cu.
add_executable(BMS2_neugn_fusion
    BMS2_neugn_fusion.cu
    bms2_neugn_fusion/config.cuh
    bms2_neugn_fusion/memory_graph.cuh
    bms2_neugn_fusion/prefix_kernels.cuh
    bms2_neugn_fusion/dfs_kernels.cuh
    bms2_neugn_fusion/fusion_kernels.cuh
    bms2_neugn_fusion/query_tokenizer.cuh
    bms2_neugn_fusion/query_runtime.cuh
    bms2_neugn_fusion/cross_query_runtime.cuh
    bms2_neugn_fusion/priority_fusion.cuh
    bms2_neugn_fusion/probe_pipeline.cuh
    bms2_neugn_fusion/application.cuh
    neugn/neug_model.cpp
    neugn/tensor_io.cpp
    neugn/kernels.cu
    neugn/device_callable.cu
    fusion/fusion_linear_lowp.cu)

target_include_directories(BMS2_neugn_fusion PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/bms2/include)

target_compile_definitions(BMS2_neugn_fusion PRIVATE
    SIGMO_BACKEND_CUDA=1
    SIGMO_ALLOCATION=1)

set_target_properties(BMS2_neugn_fusion PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    CUDA_STANDARD 20
    CUDA_STANDARD_REQUIRED ON
    CUDA_ARCHITECTURES "80"
    CUDA_SEPARABLE_COMPILATION ON
    POSITION_INDEPENDENT_CODE ON)

target_compile_options(BMS2_neugn_fusion PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:
        --generate-line-info
        --expt-relaxed-constexpr
        -Xptxas=-v
        -DTHRUST_IGNORE_CUB_VERSION_CHECK
    >
    $<$<COMPILE_LANGUAGE:CXX>:-O3>)

target_link_libraries(BMS2_neugn_fusion PRIVATE cublas)
