#pragma once

#include "candidates.hpp"
#include "device.hpp"
#include "graph.hpp"
#include "pool.hpp"
#include "signature.hpp"
#include "types.hpp"
#include "utils.hpp"

#ifdef SIGMO_BACKEND_CUDA
#include "cuda_runtime_abstraction.hpp"
#else
#include <sycl/sycl.hpp>
#endif

#include <cstddef>
#include <vector>

namespace sigmo {
namespace isomorphism {
namespace mapping {

#ifdef SIGMO_BACKEND_CUDA
namespace detail {

__device__ inline uint32_t candidateCountRange(const types::candidates_t* candidates,
                                               uint32_t single_node_size,
                                               uint32_t num_bits,
                                               types::node_t source_node,
                                               uint32_t graph_start,
                                               uint32_t graph_end) {
  uint32_t count = 0;
  uint32_t start_idx = graph_start / num_bits;
  uint32_t end_idx = (graph_end + num_bits - 1) / num_bits;

  for (uint32_t i = start_idx; i < end_idx; ++i) {
    types::candidates_t mask = ~static_cast<types::candidates_t>(0);
    if (start_idx == end_idx - 1) {
      mask = (mask >> (num_bits - (graph_end - graph_start))) << (graph_start % num_bits);
    } else if (i == start_idx) {
      mask <<= (graph_start % num_bits);
    } else if (i == end_idx - 1) {
      mask >>= (num_bits - (graph_end % num_bits));
    }

    auto block = candidates[source_node * single_node_size + i] & mask;
    count += static_cast<uint32_t>(__popc(static_cast<unsigned int>(block)));
  }
  return count;
}

__global__ inline void computeValidityAndCountsKernel(const types::row_offset_t* query_graph_offsets,
                                                      const types::row_offset_t* data_graph_offsets,
                                                      uint32_t num_query_graphs,
                                                      uint32_t num_data_graphs,
                                                      const types::candidates_t* candidates,
                                                      uint32_t single_node_size,
                                                      uint32_t num_bits,
                                                      uint8_t* validity_mask,
                                                      uint32_t* data_graph_offsets_out) {
  size_t linear = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t total = static_cast<size_t>(num_query_graphs) * num_data_graphs;
  if (linear >= total) return;

  uint32_t query_graph_id = static_cast<uint32_t>(linear / num_data_graphs);
  uint32_t data_graph_id = static_cast<uint32_t>(linear % num_data_graphs);

  uint32_t num_query_nodes = query_graph_offsets[query_graph_id + 1] - query_graph_offsets[query_graph_id];
  bool is_valid = false;

  if (num_query_nodes > 1) {
    uint32_t start_data = data_graph_offsets[data_graph_id];
    uint32_t end_data = data_graph_offsets[data_graph_id + 1];
    uint32_t offset_query_nodes = query_graph_offsets[query_graph_id];

    bool add = true;
    for (uint32_t i = 0; i < num_query_nodes && add; ++i) {
      add = add && (candidateCountRange(candidates, single_node_size, num_bits,
                                        static_cast<types::node_t>(offset_query_nodes + i),
                                        start_data, end_data) > 0);
    }
    is_valid = add;
  }

  validity_mask[linear] = is_valid ? static_cast<uint8_t>(1) : static_cast<uint8_t>(0);
  if (is_valid) atomicAdd(&data_graph_offsets_out[data_graph_id + 1], 1u);
}

__global__ inline void exclusiveScanDataGraphOffsetsKernel(uint32_t* data_graph_offsets, uint32_t num_data_graphs) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  for (uint32_t i = 1; i <= num_data_graphs; ++i) {
    data_graph_offsets[i] += data_graph_offsets[i - 1];
  }
}

__global__ inline void fillQueryGraphIndicesKernel(uint32_t num_query_graphs,
                                                   uint32_t num_data_graphs,
                                                   const uint8_t* validity_mask,
                                                   uint32_t* current_offsets,
                                                   uint32_t* query_graph_indices) {
  size_t linear = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t total = static_cast<size_t>(num_query_graphs) * num_data_graphs;
  if (linear >= total) return;

  if (validity_mask[linear] == 0) return;

  uint32_t query_graph_id = static_cast<uint32_t>(linear / num_data_graphs);
  uint32_t data_graph_id = static_cast<uint32_t>(linear % num_data_graphs);
  uint32_t index = atomicAdd(&current_offsets[data_graph_id], 1u);
  query_graph_indices[index] = query_graph_id;
}

} // namespace detail
#endif

class GMCR {
private:
  struct GMCRDevice {
    uint32_t* data_graph_offsets;
    uint32_t* query_graph_indices;
    size_t total_query_indices;
  } gmcr{nullptr, nullptr, 0};

#ifdef SIGMO_BACKEND_CUDA
  cuda_backend::CudaContext& context;
#else
  sycl::queue& queue;
#endif

public:
#ifdef SIGMO_BACKEND_CUDA
  GMCR(cuda_backend::CudaContext& context) : context(context) {}
#else
  GMCR(sycl::queue& queue) : queue(queue) {}
#endif

  ~GMCR() {
    if (gmcr.data_graph_offsets) {
#ifdef SIGMO_BACKEND_CUDA
      device::memory::free(gmcr.data_graph_offsets, context);
#else
      sycl::free(gmcr.data_graph_offsets, queue);
#endif
    }
    if (gmcr.query_graph_indices) {
#ifdef SIGMO_BACKEND_CUDA
      device::memory::free(gmcr.query_graph_indices, context);
#else
      sycl::free(gmcr.query_graph_indices, queue);
#endif
    }
  }

  utils::BatchedEvent
  generateGMCR(sigmo::DeviceBatchedCSRGraph& query_graphs, sigmo::DeviceBatchedCSRGraph& data_graphs, sigmo::candidates::Candidates& candidates) {
#ifdef SIGMO_BACKEND_CUDA
    if (gmcr.data_graph_offsets) {
      device::memory::free(gmcr.data_graph_offsets, context);
      gmcr.data_graph_offsets = nullptr;
    }
    if (gmcr.query_graph_indices) {
      device::memory::free(gmcr.query_graph_indices, context);
      gmcr.query_graph_indices = nullptr;
    }

    const uint32_t total_query_graphs = static_cast<uint32_t>(query_graphs.num_graphs);
    const uint32_t total_data_graphs = static_cast<uint32_t>(data_graphs.num_graphs);
    const size_t total_pairs = static_cast<size_t>(total_query_graphs) * total_data_graphs;

    gmcr.data_graph_offsets = device::memory::malloc<uint32_t>(total_data_graphs + 1, context);
    cuda_backend::memsetAsync(gmcr.data_graph_offsets, 0, sizeof(uint32_t) * (total_data_graphs + 1), context);

    auto* validity_mask = device::memory::malloc<uint8_t>(total_pairs == 0 ? 1 : total_pairs, context);
    cuda_backend::memsetAsync(validity_mask, 0, sizeof(uint8_t) * (total_pairs == 0 ? 1 : total_pairs), context);

    if (total_pairs > 0) {
      constexpr int block_size = 256;
      int grid_size = static_cast<int>((total_pairs + block_size - 1) / block_size);
      auto candidates_device = candidates.getCandidatesDevice();

      detail::computeValidityAndCountsKernel<<<grid_size, block_size, 0, context.stream()>>>(
          query_graphs.graph_offsets,
          data_graphs.graph_offsets,
          total_query_graphs,
          total_data_graphs,
          candidates_device.candidates,
          static_cast<uint32_t>(candidates_device.single_node_size),
          static_cast<uint32_t>(candidates_device.num_bits),
          validity_mask,
          gmcr.data_graph_offsets);
      CUDA_CHECK(cudaGetLastError());
    }

    detail::exclusiveScanDataGraphOffsetsKernel<<<1, 1, 0, context.stream()>>>(gmcr.data_graph_offsets, total_data_graphs);
    CUDA_CHECK(cudaGetLastError());

    uint32_t total_query_indices_u32 = 0;
    cuda_backend::memcpyD2HAsync(&total_query_indices_u32, &gmcr.data_graph_offsets[total_data_graphs], 1, context);
    context.synchronize();

    gmcr.total_query_indices = static_cast<size_t>(total_query_indices_u32);
    gmcr.query_graph_indices = device::memory::malloc<uint32_t>(gmcr.total_query_indices == 0 ? 1 : gmcr.total_query_indices, context);

    if (gmcr.total_query_indices > 0 && total_pairs > 0) {
      auto* current_offsets = device::memory::malloc<uint32_t>(total_data_graphs + 1, context);
      cuda_backend::memcpyD2DAsync(current_offsets, gmcr.data_graph_offsets, total_data_graphs + 1, context);

      constexpr int block_size = 256;
      int grid_size = static_cast<int>((total_pairs + block_size - 1) / block_size);
      detail::fillQueryGraphIndicesKernel<<<grid_size, block_size, 0, context.stream()>>>(
          total_query_graphs,
          total_data_graphs,
          validity_mask,
          current_offsets,
          gmcr.query_graph_indices);
      CUDA_CHECK(cudaGetLastError());
      device::memory::free(current_offsets, context);
    }

    device::memory::free(validity_mask, context);
    context.synchronize();

    return utils::BatchedEvent{};
#else
    const size_t total_query_graphs = query_graphs.num_graphs;
    const size_t total_data_graphs = data_graphs.num_graphs;

    uint32_t* d_data_graph_offsets = device::memory::malloc<uint32_t>(total_data_graphs + 1, queue);
    queue.fill(d_data_graph_offsets, 0, total_data_graphs + 1).wait();

    size_t total_pairs = total_query_graphs * total_data_graphs;
    uint8_t* d_validity_mask = device::memory::malloc<uint8_t>(total_pairs, queue);

    auto k1 = queue.parallel_for(
        sycl::range<2>(total_query_graphs, total_data_graphs),
        [=, query_graphs = query_graphs, data_graphs = data_graphs, candidates = candidates.getCandidatesDevice()](sycl::item<2> item) {
          size_t query_graph_id = item.get_id(0);
          size_t data_graph_id = item.get_id(1);

          size_t num_query_nodes = query_graphs.getGraphNodes(query_graph_id);
          bool is_valid = false;

          if (num_query_nodes > 1) {
            size_t start_data = data_graphs.graph_offsets[data_graph_id];
            size_t end_data = data_graphs.graph_offsets[data_graph_id + 1];
            size_t offset_query_nodes = query_graphs.getPreviousNodes(query_graph_id);

            bool add = true;
            for (size_t i = 0; i < num_query_nodes && add; i++) {
              size_t global_query_node = offset_query_nodes + i;
              add = add && (candidates.getCandidatesCount(global_query_node, start_data, end_data) > 0);
            }
            is_valid = add;
          }

          size_t linear_idx = query_graph_id * total_data_graphs + data_graph_id;
          d_validity_mask[linear_idx] = is_valid ? 1 : 0;

          if (is_valid) {
            sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device> atomic_offset(
                d_data_graph_offsets[data_graph_id + 1]);
            atomic_offset.fetch_add(1);
          }
        });
    k1.wait();

    auto k2 = queue.single_task([=]() {
      for (size_t i = 1; i <= total_data_graphs; i++) { d_data_graph_offsets[i] += d_data_graph_offsets[i - 1]; }
    });
    k2.wait();

    uint32_t total_query_indices;
    queue.copy(&d_data_graph_offsets[total_data_graphs], &total_query_indices, 1).wait();
    gmcr.total_query_indices = total_query_indices;

    uint32_t* d_query_graph_indices = device::memory::malloc<uint32_t>(total_query_indices, queue);

    uint32_t* current_offsets = device::memory::malloc<uint32_t>(total_data_graphs + 1, queue);
    queue.copy(d_data_graph_offsets, current_offsets, total_data_graphs + 1).wait();

    auto k3 = queue.parallel_for(
        sycl::range<2>(total_query_graphs, total_data_graphs),
        [=](sycl::item<2> item) {
          size_t query_graph_id = item.get_id(0);
          size_t data_graph_id = item.get_id(1);

          size_t linear_idx = query_graph_id * total_data_graphs + data_graph_id;

          if (d_validity_mask[linear_idx] == 1) {
            sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device, sycl::access::address_space::global_space> atomic_off(
                current_offsets[data_graph_id]);
            uint32_t index = atomic_off.fetch_add(1);
            d_query_graph_indices[index] = static_cast<uint32_t>(query_graph_id);
          }
        });
    k3.wait();

    sycl::free(d_validity_mask, queue);
    sycl::free(current_offsets, queue);

    gmcr.data_graph_offsets = d_data_graph_offsets;
    gmcr.query_graph_indices = d_query_graph_indices;

    utils::BatchedEvent ret;
    ret.add(k1);
    ret.add(k2);
    ret.add(k3);
    return ret;
#endif
  }

  GMCRDevice getGMCRDevice() { return gmcr; }
};

} // namespace mapping
} // namespace isomorphism
} // namespace sigmo
