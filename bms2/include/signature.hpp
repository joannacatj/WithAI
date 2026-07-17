#pragma once

#ifdef SIGMO_BACKEND_CUDA

#include "cuda_runtime_abstraction.hpp"
#include "device.hpp"
#include "graph.hpp"
#include "types.hpp"
#include "utils.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <stdexcept>
#include <vector>

namespace sigmo {
namespace signature {

enum class Algorithm { ViewBased, PowerGraph };
enum class SignatureScope { Data, Query };

namespace detail {

template<size_t Bits>
__device__ inline void incrementLabelCountPacked(uint64_t& signature, uint8_t label, uint8_t add = 1) {
  if (label >= (64 / Bits)) return;
  const uint64_t mask = (static_cast<uint64_t>((1u << Bits) - 1u)) << (label * Bits);
  uint8_t count = static_cast<uint8_t>((signature & mask) >> (label * Bits));
  if (count < ((1u << Bits) - 1u)) {
    unsigned next = static_cast<unsigned>(count + add);
    unsigned maxv = static_cast<unsigned>((1u << Bits) - 1u);
    count = static_cast<uint8_t>(next < maxv ? next : maxv);
    signature = (signature & ~mask) | (static_cast<uint64_t>(count) << (label * Bits));
  }
}

template<size_t Bits>
__global__ void generateCSRLabelSignaturesKernel(size_t total_nodes,
                                                 const types::row_offset_t* row_offsets,
                                                 const types::col_index_t* column_indices,
                                                 const types::label_t* node_labels,
                                                 uint64_t* signatures) {
  const size_t node_id = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (node_id >= total_nodes) return;

  uint64_t sig = 0;
  const uint32_t begin = row_offsets[node_id];
  const uint32_t end = row_offsets[node_id + 1];
  for (uint32_t i = begin; i < end; ++i) {
    auto nb = column_indices[i];
    incrementLabelCountPacked<Bits>(sig, node_labels[nb], 1);
  }
  signatures[node_id] = sig;
}


template<size_t Bits>
__device__ inline uint8_t packedGet(uint64_t signature, uint8_t label) {
  if (label >= (64 / Bits)) return 0;
  return static_cast<uint8_t>((signature >> (label * Bits)) & ((1u << Bits) - 1u));
}

template<size_t Bits>
__device__ inline void packedSet(uint64_t& signature, uint8_t label, uint8_t count) {
  if (label >= (64 / Bits)) return;
  const uint64_t mask = (static_cast<uint64_t>((1u << Bits) - 1u)) << (label * Bits);
  signature = (signature & ~mask) | (static_cast<uint64_t>(count) << (label * Bits));
}

template<size_t Bits>
__global__ void refineCSRViewBasedKernel(size_t total_nodes,
                                         const types::row_offset_t* row_offsets,
                                         const types::col_index_t* column_indices,
                                         const types::label_t* node_labels,
                                         const uint64_t* old_signatures,
                                         uint64_t* signatures,
                                         uint32_t view_size,
                                         uint32_t max_labels) {
  const size_t node_id = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (node_id >= total_nodes) return;

  const types::label_t node_label = node_labels[node_id];
  uint64_t sig = signatures[node_id];

  const uint32_t begin = row_offsets[node_id];
  const uint32_t end = row_offsets[node_id + 1];
  for (uint32_t i = begin; i < end; ++i) {
    const auto nb = column_indices[i];
    const uint64_t nsig = old_signatures[nb];
    for (uint32_t l = 0; l < max_labels; ++l) {
      uint8_t add = packedGet<Bits>(nsig, static_cast<uint8_t>(l));
      if (l == static_cast<uint32_t>(node_label)) {
        add = (add > view_size) ? static_cast<uint8_t>(add - view_size) : static_cast<uint8_t>(0);
      }
      if (add > 0) incrementLabelCountPacked<Bits>(sig, static_cast<uint8_t>(l), add);
    }
  }
  signatures[node_id] = sig;
}

template<size_t Bits>
__global__ void refineCSRPowerGraphKernel(size_t total_nodes,
                                          const types::row_offset_t* row_offsets,
                                          const types::col_index_t* column_indices,
                                          const types::row_offset_t* graph_offsets,
                                          uint32_t num_graphs,
                                          const types::label_t* node_labels,
                                          uint64_t* signatures,
                                          uint64_t* old_reachables,
                                          uint32_t view_size,
                                          uint32_t max_labels) {
  const size_t node_id = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (node_id >= total_nodes) return;

  size_t lo = 0, hi = num_graphs;
  while (lo < hi) {
    size_t mid = lo + (hi - lo) / 2;
    if (node_id >= graph_offsets[mid]) lo = mid + 1;
    else hi = mid;
  }
  const size_t gid = (lo > 0) ? (lo - 1) : static_cast<size_t>(-1);
  if (gid == static_cast<size_t>(-1)) return;
  const uint32_t prev_nodes = graph_offsets[gid];
  const uint32_t graph_nodes = graph_offsets[gid + 1] - graph_offsets[gid];
  if (graph_nodes > 64) {
    signatures[node_id] = 0;
    return;
  }

  const uint32_t local = static_cast<uint32_t>(node_id - prev_nodes);
  uint64_t frontier = (1ull << local);
  uint64_t reachable = (1ull << local);

  for (uint32_t it = 0; it < view_size && frontier != 0; ++it) {
    uint64_t next_frontier = 0;
    uint64_t tmp = frontier;
    while (tmp != 0) {
      uint32_t bit = static_cast<uint32_t>(__ffsll(static_cast<long long>(tmp)) - 1);
      tmp &= (tmp - 1);
      uint32_t u = prev_nodes + bit;
      uint32_t b = row_offsets[u], e = row_offsets[u + 1];
      for (uint32_t i = b; i < e; ++i) {
        uint32_t nb_local = column_indices[i] - prev_nodes;
        uint64_t nb_mask = (1ull << nb_local);
        if ((reachable & nb_mask) == 0) {
          reachable |= nb_mask;
          next_frontier |= nb_mask;
        }
      }
    }
    frontier = next_frontier;
  }

  reachable &= ~(1ull << local);
  uint64_t new_nodes = reachable & ~old_reachables[node_id];
  old_reachables[node_id] = reachable;

  uint64_t sig = 0;
  uint64_t tmp2 = new_nodes;
  while (tmp2 != 0) {
    uint32_t bit = static_cast<uint32_t>(__ffsll(static_cast<long long>(tmp2)) - 1);
    tmp2 &= (tmp2 - 1);
    types::label_t lbl = node_labels[prev_nodes + bit];
    if (static_cast<uint32_t>(lbl) < max_labels) {
      uint8_t cur = packedGet<Bits>(sig, lbl);
      uint8_t maxv = static_cast<uint8_t>((1u << Bits) - 1u);
      if (cur < maxv) packedSet<Bits>(sig, lbl, static_cast<uint8_t>(cur + 1));
    }
  }
  signatures[node_id] = sig;
}

__device__ inline uint32_t hash32(uint32_t h) {
  h ^= h >> 16;
  h *= 0x85ebca6bU;
  h ^= h >> 13;
  h *= 0xc2b2ae35U;
  h ^= h >> 16;
  return h;
}

__device__ inline uint32_t combine_hash(uint32_t h1, uint32_t h2) {
  return h1 ^ (h2 + 0x9e3779b9U + (h1 << 6) + (h1 >> 2));
}

constexpr size_t MAX_STRUCTURE_BITS_WORDS = 32;

__device__ inline void bloomInsert3(uint64_t local_bits[4], uint32_t hash_val) {
  constexpr uint32_t num_bits = 256u;
  uint32_t h1 = hash_val;
  uint32_t h2 = hash32(h1);
  uint32_t h3 = hash32(h2);

  uint32_t idx1 = h1 % num_bits;
  uint32_t idx2 = h2 % num_bits;
  uint32_t idx3 = h3 % num_bits;

  local_bits[idx1 / 64u] |= (1ULL << (idx1 % 64u));
  local_bits[idx2 / 64u] |= (1ULL << (idx2 % 64u));
  local_bits[idx3 / 64u] |= (1ULL << (idx3 % 64u));
}

__global__ void generateCSRPathSignaturesKernel(size_t total_nodes,
                                                const types::row_offset_t* row_offsets,
                                                const types::col_index_t* column_indices,
                                                const types::label_t* node_labels,
                                                uint64_t* out_bits,
                                                size_t stride) {
  const size_t u = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (u >= total_nodes) return;

  uint64_t local_bits[4] = {0, 0, 0, 0};

  const auto lu = node_labels[u];
  const uint32_t b1 = row_offsets[u], e1 = row_offsets[u + 1];
  for (uint32_t i = b1; i < e1; ++i) {
    auto v = column_indices[i];
    auto lv = node_labels[v];
    const uint32_t b2 = row_offsets[v], e2 = row_offsets[v + 1];
    for (uint32_t j = b2; j < e2; ++j) {
      auto w = column_indices[j];
      if (w == u) continue;
      auto lw = node_labels[w];
      uint32_t h2 = combine_hash(lu, combine_hash(lv, lw));
      bloomInsert3(local_bits, hash32(h2));

      const uint32_t b3 = row_offsets[w], e3 = row_offsets[w + 1];
      for (uint32_t k = b3; k < e3; ++k) {
        auto x = column_indices[k];
        if (x == v || x == u) continue;
        auto lx = node_labels[x];
        uint32_t h3 = combine_hash(h2, lx);
        bloomInsert3(local_bits, hash32(h3));
      }
    }
  }

  for (size_t t = 0; t < 4; ++t) out_bits[u * stride + t] = local_bits[t];
}

__global__ void generateCSRCycleSignaturesKernel(size_t total_nodes,
                                                 const types::row_offset_t* row_offsets,
                                                 const types::col_index_t* column_indices,
                                                 const types::row_offset_t* graph_offsets,
                                                 uint32_t num_graphs,
                                                 const types::label_t* node_labels,
                                                 uint16_t* signatures_raw) {
  const size_t start = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (start >= total_nodes) return;

  // binary search graph id
  size_t lo = 0, hi = num_graphs;
  while (lo < hi) {
    size_t mid = lo + (hi - lo) / 2;
    if (start >= graph_offsets[mid]) lo = mid + 1;
    else hi = mid;
  }
  const size_t gid = (lo > 0) ? (lo - 1) : static_cast<size_t>(-1);
  if (gid == static_cast<size_t>(-1)) return;
  const size_t gstart = graph_offsets[gid];
  const size_t gnodes = graph_offsets[gid + 1] - gstart;
  if (gnodes > 64) {
    const size_t o = start * 4;
    signatures_raw[o + 0] = 0;
    signatures_raw[o + 1] = 0;
    signatures_raw[o + 2] = 0;
    signatures_raw[o + 3] = 0;
    return;
  }

  const auto l0 = node_labels[start];
  const size_t start_local = start - gstart;

  uint16_t count5s = 0, count5d = 0, count6s = 0, count6d = 0;

  struct Frame { uint32_t node_local; uint32_t depth; uint32_t all_same; };
  Frame stack[128];
  uint64_t masks[128];
  int top = 0;

  const uint32_t nb = row_offsets[start], ne = row_offsets[start + 1];
  for (uint32_t i = nb; i < ne && top < 128; ++i) {
    auto ng = column_indices[i];
    auto nl = ng - gstart;
    uint64_t m = (1ull << start_local) | (1ull << nl);
    stack[top] = Frame{static_cast<uint32_t>(nl), 1u, static_cast<uint32_t>(node_labels[ng] == l0)};
    masks[top] = m;
    ++top;
  }

  while (top > 0) {
    --top;
    Frame f = stack[top];
    uint64_t curm = masks[top];
    size_t curg = gstart + f.node_local;

    if (f.depth == 4 || f.depth == 5) {
      uint32_t cb = row_offsets[curg], ce = row_offsets[curg + 1];
      for (uint32_t i = cb; i < ce; ++i) {
        if (column_indices[i] == start) {
          if (f.depth == 4) {
            if (f.all_same) ++count5s; else ++count5d;
          } else {
            if (f.all_same) ++count6s; else ++count6d;
          }
        }
      }
    }

    if (f.depth < 5) {
      uint32_t cb = row_offsets[curg], ce = row_offsets[curg + 1];
      for (uint32_t i = cb; i < ce && top < 128; ++i) {
        auto ng = column_indices[i];
        auto nl = ng - gstart;
        uint64_t bit = (1ull << nl);
        if ((curm & bit) != 0) continue;
        stack[top] = Frame{static_cast<uint32_t>(nl), f.depth + 1, static_cast<uint32_t>(f.all_same && (node_labels[ng] == l0))};
        masks[top] = curm | bit;
        ++top;
      }
    }
  }

  const size_t o = start * 4;
  signatures_raw[o + 0] = static_cast<uint16_t>(count5s / 2);
  signatures_raw[o + 1] = static_cast<uint16_t>(count5d / 2);
  signatures_raw[o + 2] = static_cast<uint16_t>(count6s / 2);
  signatures_raw[o + 3] = static_cast<uint16_t>(count6d / 2);
}



template<typename CustomExtractor>
__global__ void generateCSRStructureSignaturesKernel(size_t total_nodes,
                                                     const types::row_offset_t* row_offsets,
                                                     const types::col_index_t* column_indices,
                                                     const types::label_t* node_labels,
                                                     uint64_t* signatures_raw,
                                                     size_t words_per_sig,
                                                     uint32_t enabled_extractors,
                                                     uint32_t path_depth_mask,
                                                     uint16_t cycle_count_cap,
                                                     CustomExtractor custom_extractor) {
  const size_t start = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (start >= total_nodes) return;

  uint64_t bits[MAX_STRUCTURE_BITS_WORDS] = {0};
  const auto label_start = node_labels[start];

  uint16_t count5s = 0, count5d = 0, count6s = 0, count6d = 0;

  struct Frame {
    uint32_t node;
    uint32_t depth;
    uint32_t all_same;
    uint32_t path[6];
    uint32_t path_len;
    uint32_t path_hash_l2;
  };

  Frame stack[128];
  int top = 0;

  uint32_t begin = row_offsets[start], end = row_offsets[start + 1];
  for (uint32_t i = begin; i < end && top < 128; ++i) {
    uint32_t v = column_indices[i];
    Frame f{};
    f.node = v;
    f.depth = 1;
    f.all_same = (node_labels[v] == label_start) ? 1u : 0u;
    f.path[0] = static_cast<uint32_t>(start);
    f.path[1] = v;
    f.path_len = 2;
    stack[top++] = f;
  }

  while (top > 0) {
    Frame f = stack[--top];

    if (f.depth == 4 || f.depth == 5) {
      uint32_t cb = row_offsets[f.node], ce = row_offsets[f.node + 1];
      for (uint32_t i = cb; i < ce; ++i) {
        if (column_indices[i] == start) {
          if (f.depth == 4) {
            if (f.all_same) ++count5s; else ++count5d;
          } else {
            if (f.all_same) ++count6s; else ++count6d;
          }
        }
      }
    }

    if (f.depth >= 5) { continue; }

    uint32_t cb = row_offsets[f.node], ce = row_offsets[f.node + 1];
    for (uint32_t i = cb; i < ce && top < 128; ++i) {
      uint32_t ng = column_indices[i];
      if (ng == start) { continue; }

      bool visited = false;
      for (uint32_t p = 0; p < f.path_len; ++p) {
        if (f.path[p] == ng) {
          visited = true;
          break;
        }
      }
      if (visited) { continue; }

      Frame c = f;
      c.node = ng;
      c.depth = f.depth + 1;
      c.all_same = static_cast<uint32_t>(f.all_same && (node_labels[ng] == label_start));
      c.path[c.path_len++] = ng;

      if ((enabled_extractors & 0x1u) != 0u) {
        if (c.depth == 2) {
          uint32_t h2 = combine_hash(label_start, combine_hash(node_labels[f.node], node_labels[ng]));
          if ((path_depth_mask & 0x1u) != 0u) { bloomInsert3(bits, hash32(h2)); }
          c.path_hash_l2 = h2;
        } else if (c.depth == 3) {
          uint32_t h3 = combine_hash(f.path_hash_l2, node_labels[ng]);
          if ((path_depth_mask & 0x2u) != 0u) { bloomInsert3(bits, hash32(h3)); }
        }
      }

      if constexpr (std::is_invocable_v<CustomExtractor,
                                        size_t,
                                        uint32_t,
                                        const uint32_t*,
                                        uint32_t,
                                        const types::row_offset_t*,
                                        const types::col_index_t*,
                                        const types::label_t*,
                                        uint64_t*,
                                        size_t>) {
        custom_extractor(start, c.depth, c.path, c.path_len, row_offsets, column_indices, node_labels, bits, words_per_sig);
      }

      stack[top++] = c;
    }
  }

  uint16_t c5s = static_cast<uint16_t>(count5s / 2);
  uint16_t c5d = static_cast<uint16_t>(count5d / 2);
  uint16_t c6s = static_cast<uint16_t>(count6s / 2);
  uint16_t c6d = static_cast<uint16_t>(count6d / 2);
  auto set_unary = [&](uint16_t count, uint32_t offset) {
    uint16_t capped = count > cycle_count_cap ? cycle_count_cap : count;
    for (uint16_t b = 0; b < capped; ++b) {
      uint32_t bit = offset + b;
      bits[bit / 64] |= (1ULL << (bit % 64));
    }
  };
  if ((enabled_extractors & 0x2u) != 0u) {
    set_unary(c5s, 256u + 0u);
    set_unary(c5d, 256u + 32u);
    set_unary(c6s, 256u + 64u);
    set_unary(c6d, 256u + 96u);
  }

  if constexpr (std::is_invocable_v<CustomExtractor,
                                    size_t,
                                    const types::row_offset_t*,
                                    const types::col_index_t*,
                                    const types::label_t*,
                                    uint64_t*,
                                    size_t>) {
    custom_extractor(start, row_offsets, column_indices, node_labels, bits, words_per_sig);
  }

  for (size_t i = 0; i < words_per_sig; ++i) {
    signatures_raw[start * words_per_sig + i] = bits[i];
  }
}

} // namespace detail

template<Algorithm A = Algorithm::PowerGraph, size_t Bits = 4>
class Signature {
public:
  struct SignatureDevice {
    uint64_t signature;

    SignatureDevice() : signature(0) {}
    SignatureDevice(uint64_t signature) : signature(signature) {}

    static uint16_t getMaxLabels() { return sizeof(signature) * 8 / Bits; }

    void setLabelCount(uint8_t label, uint8_t count) {
      if (label < (64 / Bits) && count < (1 << Bits)) {
        signature &= ~((static_cast<uint64_t>((1 << Bits) - 1)) << (label * Bits));
        signature |= (static_cast<uint64_t>(count) << (label * Bits));
      }
    }

    uint8_t getLabelCount(uint8_t label) const {
      if (label < (64 / Bits)) { return (signature >> (label * Bits)) & ((1 << Bits) - 1); }
      return 0;
    }

    void incrementLabelCount(uint8_t label, uint8_t add = 1) {
      if (label < (64 / Bits)) {
        uint8_t count = getLabelCount(label);
        if (count < ((1 << Bits) - 1)) {
          setLabelCount(label, count + static_cast<uint8_t>(add));
        }
      }
    }

    void clear() { signature = 0; }
  };

  Signature(cuda_backend::CudaContext& context, size_t data_nodes, size_t query_nodes)
      : context(context), data_nodes(data_nodes), query_nodes(query_nodes) {
    data_signatures = device::memory::malloc<SignatureDevice>(data_nodes, context);
    query_signatures = device::memory::malloc<SignatureDevice>(query_nodes, context);
    cuda_backend::memsetAsync(data_signatures, 0, sizeof(SignatureDevice) * data_nodes, context);
    cuda_backend::memsetAsync(query_signatures, 0, sizeof(SignatureDevice) * query_nodes, context);

    if constexpr (A == Algorithm::ViewBased) {
      tmp_buff = device::memory::malloc<SignatureDevice>(std::max(data_nodes, query_nodes), context);
      cuda_backend::memsetAsync(tmp_buff, 0, sizeof(SignatureDevice) * std::max(data_nodes, query_nodes), context);
    } else if constexpr (A == Algorithm::PowerGraph) {
      data_reachables = device::memory::malloc<uint64_t>(data_nodes, context);
      query_reachables = device::memory::malloc<uint64_t>(query_nodes, context);
      cuda_backend::memsetAsync(data_reachables, 0, sizeof(uint64_t) * data_nodes, context);
      cuda_backend::memsetAsync(query_reachables, 0, sizeof(uint64_t) * query_nodes, context);
    }

    context.synchronize();
  }

  ~Signature() {
    device::memory::free(data_signatures, context);
    device::memory::free(query_signatures, context);
    if constexpr (A == Algorithm::ViewBased) {
      if (tmp_buff) device::memory::free(tmp_buff, context);
    } else if constexpr (A == Algorithm::PowerGraph) {
      if (data_reachables) device::memory::free(data_reachables, context);
      if (query_reachables) device::memory::free(query_reachables, context);
    }
  }

  template<typename T>
  utils::BatchedEvent generateQuerySignatures(T& graphs) {
    if constexpr (std::is_same_v<std::decay_t<T>, DeviceBatchedCSRGraph>) {
      return generateCSRSignatures(graphs, SignatureScope::Query);
    } else {
      throw std::runtime_error("Unsupported graph type for Signature");
    }
  }
  template<typename T>
  utils::BatchedEvent refineQuerySignatures(T& graphs, size_t view_size = 1) {
    if constexpr (std::is_same_v<std::decay_t<T>, DeviceBatchedCSRGraph>) {
      return refineCSRSignatures(graphs, view_size, SignatureScope::Query);
    } else {
      throw std::runtime_error("Unsupported graph type for Signature");
    }
  }
  template<typename T>
  utils::BatchedEvent generateDataSignatures(T& graphs) {
    if constexpr (std::is_same_v<std::decay_t<T>, DeviceBatchedCSRGraph>) {
      return generateCSRSignatures(graphs, SignatureScope::Data);
    } else {
      throw std::runtime_error("Unsupported graph type for Signature");
    }
  }
  template<typename T>
  utils::BatchedEvent refineDataSignatures(T& graphs, size_t view_size = 1) {
    if constexpr (std::is_same_v<std::decay_t<T>, DeviceBatchedCSRGraph>) {
      return refineCSRSignatures(graphs, view_size, SignatureScope::Data);
    } else {
      throw std::runtime_error("Unsupported graph type for Signature");
    }
  }

  utils::BatchedEvent generateCSRSignatures(DeviceBatchedCSRGraph& graphs, SignatureScope s) {
    SignatureDevice* signatures = s == SignatureScope::Data ? data_signatures : query_signatures;
    const int block_size = 256;
    const int grid_size = static_cast<int>((graphs.total_nodes + block_size - 1) / block_size);
    detail::generateCSRLabelSignaturesKernel<Bits><<<grid_size, block_size, 0, context.stream()>>>(
        graphs.total_nodes, graphs.row_offsets, graphs.column_indices, graphs.node_labels, reinterpret_cast<uint64_t*>(signatures));
    CUDA_CHECK(cudaGetLastError());
    context.synchronize();
    return utils::BatchedEvent{};
  }

  utils::BatchedEvent refineCSRSignatures(DeviceBatchedCSRGraph& graphs, size_t view_size, SignatureScope s) {
    SignatureDevice* signatures = (s == SignatureScope::Data) ? data_signatures : query_signatures;
    const int block_size = 256;
    const int grid_size = static_cast<int>((graphs.total_nodes + block_size - 1) / block_size);

    if constexpr (A == Algorithm::ViewBased) {
      CUDA_CHECK(cudaMemcpyAsync(tmp_buff,
                                 signatures,
                                 sizeof(SignatureDevice) * graphs.total_nodes,
                                 cudaMemcpyDeviceToDevice,
                                 context.stream()));
      detail::refineCSRViewBasedKernel<Bits><<<grid_size, block_size, 0, context.stream()>>>(
          graphs.total_nodes,
          graphs.row_offsets,
          graphs.column_indices,
          graphs.node_labels,
          reinterpret_cast<const uint64_t*>(tmp_buff),
          reinterpret_cast<uint64_t*>(signatures),
          static_cast<uint32_t>(view_size),
          static_cast<uint32_t>(SignatureDevice::getMaxLabels()));
    } else if constexpr (A == Algorithm::PowerGraph) {
      uint64_t* reachables = (s == SignatureScope::Data) ? data_reachables : query_reachables;
      detail::refineCSRPowerGraphKernel<Bits><<<grid_size, block_size, 0, context.stream()>>>(
          graphs.total_nodes,
          graphs.row_offsets,
          graphs.column_indices,
          graphs.graph_offsets,
          graphs.num_graphs,
          graphs.node_labels,
          reinterpret_cast<uint64_t*>(signatures),
          reachables,
          static_cast<uint32_t>(view_size),
          static_cast<uint32_t>(SignatureDevice::getMaxLabels()));
    }

    CUDA_CHECK(cudaGetLastError());
    context.synchronize();
    return utils::BatchedEvent{};
  }

  SignatureDevice* getDeviceDataSignatures() const { return data_signatures; }
  SignatureDevice* getDeviceQuerySignatures() const { return query_signatures; }
  size_t getMaxLabels() const { return SignatureDevice::getMaxLabels(); }
  size_t getDataSignatureAllocationSize() const { return data_nodes * sizeof(SignatureDevice); }
  size_t getQuerySignatureAllocationSize() const { return query_nodes * sizeof(SignatureDevice); }

private:
  cuda_backend::CudaContext& context;
  size_t data_nodes;
  size_t query_nodes;
  SignatureDevice* data_signatures;
  SignatureDevice* query_signatures;
  SignatureDevice* tmp_buff = nullptr;
  uint64_t* data_reachables = nullptr;
  uint64_t* query_reachables = nullptr;
};

class PathSignature {
public:
  constexpr static size_t N = 4;
  struct PathSignatureDevice {
    uint64_t bits[N];

    void clear() {
      for (size_t i = 0; i < N; ++i) bits[i] = 0;
    }

    bool contains(const PathSignatureDevice& other) const {
      for (size_t i = 0; i < N; ++i) {
        if ((bits[i] & other.bits[i]) != other.bits[i]) { return false; }
      }
      return true;
    }
  };

  PathSignature(cuda_backend::CudaContext& context, size_t data_nodes, size_t query_nodes)
      : context(context), data_nodes(data_nodes), query_nodes(query_nodes) {
    data_path_signatures = device::memory::malloc<PathSignatureDevice>(data_nodes, context);
    query_path_signatures = device::memory::malloc<PathSignatureDevice>(query_nodes, context);
    cuda_backend::memsetAsync(data_path_signatures, 0, sizeof(PathSignatureDevice) * data_nodes, context);
    cuda_backend::memsetAsync(query_path_signatures, 0, sizeof(PathSignatureDevice) * query_nodes, context);
    context.synchronize();
  }

  ~PathSignature() {
    device::memory::free(data_path_signatures, context);
    device::memory::free(query_path_signatures, context);
  }

  template<typename T>
  utils::BatchedEvent generateQueryPathSignatures(T& graphs) {
    if constexpr (std::is_same_v<std::decay_t<T>, DeviceBatchedCSRGraph>) {
      return generateCSRPathSignatures(graphs, SignatureScope::Query);
    } else {
      throw std::runtime_error("Unsupported graph type for PathSignature");
    }
  }
  template<typename T>
  utils::BatchedEvent generateDataPathSignatures(T& graphs) {
    if constexpr (std::is_same_v<std::decay_t<T>, DeviceBatchedCSRGraph>) {
      return generateCSRPathSignatures(graphs, SignatureScope::Data);
    } else {
      throw std::runtime_error("Unsupported graph type for PathSignature");
    }
  }

  utils::BatchedEvent generateCSRPathSignatures(DeviceBatchedCSRGraph& graphs, SignatureScope s) {
    PathSignatureDevice* signatures = (s == SignatureScope::Data) ? data_path_signatures : query_path_signatures;
    const int block_size = 128;
    const int grid_size = static_cast<int>((graphs.total_nodes + block_size - 1) / block_size);
    detail::generateCSRPathSignaturesKernel<<<grid_size, block_size, 0, context.stream()>>>(
        graphs.total_nodes,
        graphs.row_offsets,
        graphs.column_indices,
        graphs.node_labels,
        reinterpret_cast<uint64_t*>(signatures),
        N);
    CUDA_CHECK(cudaGetLastError());
    context.synchronize();
    return utils::BatchedEvent{};
  }

  size_t getDataSignatureAllocationSize() const { return data_nodes * sizeof(PathSignatureDevice); }
  size_t getQuerySignatureAllocationSize() const { return query_nodes * sizeof(PathSignatureDevice); }
  PathSignatureDevice* getDeviceDataSignatures() const { return data_path_signatures; }
  PathSignatureDevice* getDeviceQuerySignatures() const { return query_path_signatures; }

private:
  cuda_backend::CudaContext& context;
  size_t data_nodes;
  size_t query_nodes;
  PathSignatureDevice* data_path_signatures;
  PathSignatureDevice* query_path_signatures;
};

class CycleSignature {
public:
  struct CycleSignatureDevice {
    uint16_t count_5_rings_same;
    uint16_t count_5_rings_diff;
    uint16_t count_6_rings_same;
    uint16_t count_6_rings_diff;

    bool contains(const CycleSignatureDevice& other) const {
      return (count_5_rings_same >= other.count_5_rings_same) && (count_5_rings_diff >= other.count_5_rings_diff)
             && (count_6_rings_same >= other.count_6_rings_same) && (count_6_rings_diff >= other.count_6_rings_diff);
    }
  };

  CycleSignature(cuda_backend::CudaContext& context, size_t data_nodes, size_t query_nodes)
      : context(context), data_nodes(data_nodes), query_nodes(query_nodes) {
    data_cycle_signatures = device::memory::malloc<CycleSignatureDevice>(data_nodes, context);
    query_cycle_signatures = device::memory::malloc<CycleSignatureDevice>(query_nodes, context);
    cuda_backend::memsetAsync(data_cycle_signatures, 0, sizeof(CycleSignatureDevice) * data_nodes, context);
    cuda_backend::memsetAsync(query_cycle_signatures, 0, sizeof(CycleSignatureDevice) * query_nodes, context);
    context.synchronize();
  }

  ~CycleSignature() {
    device::memory::free(data_cycle_signatures, context);
    device::memory::free(query_cycle_signatures, context);
  }

  template<typename T>
  utils::BatchedEvent generateQueryCycleSignatures(T& graphs) {
    if constexpr (std::is_same_v<std::decay_t<T>, DeviceBatchedCSRGraph>) {
      return generateCSRCycleSignatures(graphs, SignatureScope::Query);
    } else {
      throw std::runtime_error("Unsupported graph type for CycleSignature");
    }
  }
  template<typename T>
  utils::BatchedEvent generateDataCycleSignatures(T& graphs) {
    if constexpr (std::is_same_v<std::decay_t<T>, DeviceBatchedCSRGraph>) {
      return generateCSRCycleSignatures(graphs, SignatureScope::Data);
    } else {
      throw std::runtime_error("Unsupported graph type for CycleSignature");
    }
  }

  utils::BatchedEvent generateCSRCycleSignatures(DeviceBatchedCSRGraph& graphs, SignatureScope s) {
    CycleSignatureDevice* signatures = (s == SignatureScope::Data) ? data_cycle_signatures : query_cycle_signatures;
    const int block_size = 128;
    const int grid_size = static_cast<int>((graphs.total_nodes + block_size - 1) / block_size);
    detail::generateCSRCycleSignaturesKernel<<<grid_size, block_size, 0, context.stream()>>>(
        graphs.total_nodes,
        graphs.row_offsets,
        graphs.column_indices,
        graphs.graph_offsets,
        graphs.num_graphs,
        graphs.node_labels,
        reinterpret_cast<uint16_t*>(signatures));
    CUDA_CHECK(cudaGetLastError());
    context.synchronize();
    return utils::BatchedEvent{};
  }

  size_t getDataSignatureAllocationSize() const { return data_nodes * sizeof(CycleSignatureDevice); }
  size_t getQuerySignatureAllocationSize() const { return query_nodes * sizeof(CycleSignatureDevice); }
  CycleSignatureDevice* getDeviceDataSignatures() const { return data_cycle_signatures; }
  CycleSignatureDevice* getDeviceQuerySignatures() const { return query_cycle_signatures; }

private:
  cuda_backend::CudaContext& context;
  size_t data_nodes;
  size_t query_nodes;
  CycleSignatureDevice* data_cycle_signatures;
  CycleSignatureDevice* query_cycle_signatures;
};

class StructureSignature {
public:
  struct StructureSignatureHeader {
    uint32_t version = 1;
    uint32_t enabled_extractors = 0;
    uint32_t words_per_signature = 0;
  };

  static constexpr uint32_t EXTRACTOR_PATH = 1u << 0;
  static constexpr uint32_t EXTRACTOR_CYCLE = 1u << 1;
  static constexpr size_t PATH_BITS_WORDS = 4;
  static constexpr size_t CYCLE_BITS_WORDS = 2;
  static constexpr size_t BASE_BITS_WORDS = PATH_BITS_WORDS + CYCLE_BITS_WORDS;
  static constexpr size_t MAX_BITS_WORDS = detail::MAX_STRUCTURE_BITS_WORDS;

  struct ExtractionConfig {
    uint32_t enabled_extractors = EXTRACTOR_PATH | EXTRACTOR_CYCLE;
    uint32_t path_depth_mask = 0x3u;
    uint16_t cycle_count_cap = 32;
    uint16_t custom_feature_words = 0;
  };

  struct NoCustomExtractor {
    __device__ void operator()(size_t,
                               const types::row_offset_t*,
                               const types::col_index_t*,
                               const types::label_t*,
                               uint64_t*,
                               size_t) const {}
  };

  StructureSignature(cuda_backend::CudaContext& context,
                     size_t data_nodes,
                     size_t query_nodes,
                     const ExtractionConfig& user_config)
      : context(context), data_nodes(data_nodes), query_nodes(query_nodes), config(user_config) {
    structure_words = std::min<size_t>(MAX_BITS_WORDS, BASE_BITS_WORDS + config.custom_feature_words);
    header = {1, config.enabled_extractors, static_cast<uint32_t>(structure_words)};
    data_structure_signatures = device::memory::malloc<uint64_t>(data_nodes * structure_words, context);
    query_structure_signatures = device::memory::malloc<uint64_t>(query_nodes * structure_words, context);
    cuda_backend::memsetAsync(data_structure_signatures, 0, sizeof(uint64_t) * data_nodes * structure_words, context);
    cuda_backend::memsetAsync(query_structure_signatures, 0, sizeof(uint64_t) * query_nodes * structure_words, context);
    context.synchronize();
  }

  ~StructureSignature() {
    device::memory::free(data_structure_signatures, context);
    device::memory::free(query_structure_signatures, context);
  }

  template<typename T>
  utils::BatchedEvent generateDataStructureSignatures(T& graphs) { return generateCSRStructureSignatures(graphs, SignatureScope::Data, NoCustomExtractor{}); }

  template<typename T>
  utils::BatchedEvent generateQueryStructureSignatures(T& graphs) { return generateCSRStructureSignatures(graphs, SignatureScope::Query, NoCustomExtractor{}); }

  template<typename T, typename CustomExtractor>
  utils::BatchedEvent generateDataStructureSignatures(T& graphs, CustomExtractor custom_extractor) {
    return generateCSRStructureSignatures(graphs, SignatureScope::Data, custom_extractor);
  }

  template<typename T, typename CustomExtractor>
  utils::BatchedEvent generateQueryStructureSignatures(T& graphs, CustomExtractor custom_extractor) {
    return generateCSRStructureSignatures(graphs, SignatureScope::Query, custom_extractor);
  }

  template<typename CustomExtractor>
  utils::BatchedEvent generateCSRStructureSignatures(DeviceBatchedCSRGraph& graphs, SignatureScope s, CustomExtractor custom_extractor);

  const StructureSignatureHeader& getHeader() const { return header; }
  const ExtractionConfig& getExtractionConfig() const { return config; }
  void setExtractionConfig(const ExtractionConfig& user_config) {
    config = user_config;
    structure_words = std::min<size_t>(MAX_BITS_WORDS, BASE_BITS_WORDS + config.custom_feature_words);
    header.enabled_extractors = config.enabled_extractors;
    header.words_per_signature = static_cast<uint32_t>(structure_words);
  }
  uint64_t* getDeviceDataSignatures() const { return data_structure_signatures; }
  uint64_t* getDeviceQuerySignatures() const { return query_structure_signatures; }
  size_t getStructureWords() const { return structure_words; }
  size_t getDataSignatureAllocationSize() const { return data_nodes * structure_words * sizeof(uint64_t); }
  size_t getQuerySignatureAllocationSize() const { return query_nodes * structure_words * sizeof(uint64_t); }

private:
  cuda_backend::CudaContext& context;
  size_t data_nodes;
  size_t query_nodes;
  size_t structure_words;
  StructureSignatureHeader header;
  ExtractionConfig config;
  uint64_t* data_structure_signatures;
  uint64_t* query_structure_signatures;
};


template<typename CustomExtractor>
inline utils::BatchedEvent StructureSignature::generateCSRStructureSignatures(DeviceBatchedCSRGraph& graphs, SignatureScope s, CustomExtractor custom_extractor) {
  uint64_t* signatures = (s == SignatureScope::Data) ? data_structure_signatures : query_structure_signatures;
  const int block_size = 128;
  const int grid_size = static_cast<int>((graphs.total_nodes + block_size - 1) / block_size);
  detail::generateCSRStructureSignaturesKernel<<<grid_size, block_size, 0, context.stream()>>>(
      graphs.total_nodes,
      graphs.row_offsets,
      graphs.column_indices,
      graphs.node_labels,
      signatures,
      structure_words,
      header.enabled_extractors,
      config.path_depth_mask,
      config.cycle_count_cap,
      custom_extractor);
  CUDA_CHECK(cudaGetLastError());
  context.synchronize();
  return utils::BatchedEvent{};
}

} // namespace signature
} // namespace sigmo

#else

#include "candidates.hpp"
#include "device.hpp"
#include "types.hpp"
#include "utils.hpp"
#include "graph.hpp" 
#include <cstdint>
#ifndef SIGMO_BACKEND_CUDA
#include <sycl/sycl.hpp>
#endif

#ifndef SYCL_EXTERNAL
#define SYCL_EXTERNAL
#endif

namespace sigmo {
namespace signature {

enum class Algorithm { ViewBased, PowerGraph };
enum class SignatureScope { Data, Query };

template<Algorithm A = Algorithm::PowerGraph, size_t Bits = 4>
class Signature {

public:
  struct SignatureDevice {
    uint64_t signature;

    SignatureDevice() : signature(0) {}

    SignatureDevice(uint64_t signature) : signature(signature) {}

    SYCL_EXTERNAL static uint16_t getMaxLabels() { return sizeof(signature) * 8 / Bits; }

    SYCL_EXTERNAL void setLabelCount(uint8_t label, uint8_t count) {
      if (label < (64 / Bits) && count < (1 << Bits)) {
        signature &= ~((static_cast<uint64_t>((1 << Bits) - 1)) << (label * Bits)); // Clear the bits for the label
        signature |= (static_cast<uint64_t>(count) << (label * Bits));              // Set the new count
      }
    }

    SYCL_EXTERNAL uint8_t getLabelCount(uint8_t label) const {
      if (label < (64 / Bits)) { return (signature >> (label * Bits)) & ((1 << Bits) - 1); }
      return 0;
    }

    SYCL_EXTERNAL void incrementLabelCount(uint8_t label, uint8_t add = 1) {
      if (label < (64 / Bits)) {
        uint8_t count = getLabelCount(label);
        if (count < ((1 << Bits) - 1)) { // Ensure count does not exceed max value
          setLabelCount(label, count + static_cast<uint8_t>(add));
        }
      }
    }

    SYCL_EXTERNAL void clear() { signature = 0; }
  };

  template<typename T>
  utils::BatchedEvent generateQuerySignatures(T& graphs) {
    return generateSignatures(graphs, SignatureScope::Query);
  }

  template<typename T>
  utils::BatchedEvent refineQuerySignatures(T& graphs, size_t view_size = 1) {
    return refineSignatures(graphs, view_size, SignatureScope::Query);
  }

  template<typename T>
  utils::BatchedEvent generateDataSignatures(T& graphs) {
    return generateSignatures(graphs, SignatureScope::Data);
  }

  template<typename T>
  utils::BatchedEvent refineDataSignatures(T& graphs, size_t view_size = 1) {
    return refineSignatures(graphs, view_size, SignatureScope::Data);
  }

  template<typename T>
  utils::BatchedEvent generateSignatures(T& graphs, SignatureScope s) {
    if constexpr (std::is_same_v<std::decay_t<T>, DeviceBatchedAMGraph>) {
      return generateAMSignatures(graphs, s);
    } else if constexpr (std::is_same_v<std::decay_t<T>, DeviceBatchedCSRGraph>) {
      return generateCSRSignatures(graphs, s);
    } else {
      throw std::runtime_error("Unsupported graph type");
    }
  }

  template<typename T>
  utils::BatchedEvent refineSignatures(T& graphs, size_t view_size, SignatureScope s) {
    if constexpr (std::is_same_v<std::decay_t<T>, DeviceBatchedAMGraph>) {
      return refineAMSignatures(graphs, view_size, s);
    } else if constexpr (std::is_same_v<std::decay_t<T>, DeviceBatchedCSRGraph>) {
      return refineCSRSignatures(graphs, view_size, s);
    } else {
      throw std::runtime_error("Unsupported graph type");
    }
  }


  // TODO consider to use the shared memory to store the graph to avoid uncoallesced memory access
  utils::BatchedEvent generateAMSignatures(DeviceBatchedAMGraph& graphs, SignatureScope s) {
    utils::BatchedEvent event;
    sycl::range<1> global_range(graphs.total_nodes);
    SignatureDevice* signatures = s == SignatureScope::Data ? data_signatures : query_signatures;
    auto e = queue.submit([&](sycl::handler& cgh) {
      cgh.parallel_for<sigmo::device::kernels::GenerateQuerySignaturesKernel>(
          sycl::range<1>{graphs.total_nodes}, [=, graphs = graphs](sycl::item<1> item) {
            auto node_id = item.get_id(0);
            // Get the neighbors of the current node
            types::node_t neighbors[types::MAX_NEIGHBORS];
            graphs.getNeighbors(node_id, neighbors);
            for (types::node_t i = 0; neighbors[i] != types::NULL_NODE && i < types::MAX_NEIGHBORS; ++i) {
              auto neighbor = neighbors[i];
              signatures[node_id].incrementLabelCount(graphs.node_labels[neighbor]);
            }
          });
    });
    event.add(e);

    return event;
  }

  template<Algorithm _A = A>
  utils::BatchedEvent refineAMSignatures(DeviceBatchedAMGraph& graphs, size_t view_size, SignatureScope s);

  utils::BatchedEvent generateCSRSignatures(DeviceBatchedCSRGraph& graphs, SignatureScope s) {
    utils::BatchedEvent event;
    sycl::range<1> global_range(graphs.total_nodes);
    SignatureDevice* signatures = s == SignatureScope::Data ? data_signatures : query_signatures;

    auto e = queue.submit([&](sycl::handler& cgh) {
      auto* row_offsets = graphs.row_offsets;
      auto* column_indices = graphs.column_indices;
      auto* node_labels = graphs.node_labels;


      cgh.parallel_for<sigmo::device::kernels::GenerateDataSignaturesKernel>(global_range, [=](sycl::item<1> item) {
        auto node_id = item.get_id(0);

        uint32_t start_neighbor = row_offsets[node_id];
        uint32_t end_neighbor = row_offsets[node_id + 1];
        sigmo::types::label_t node_label = node_labels[node_id];

        for (uint32_t i = start_neighbor; i < end_neighbor; ++i) {
          auto neighbor = column_indices[i];
          signatures[node_id].incrementLabelCount(node_labels[neighbor]);
        }
      });
    });
    event.add(e);

    return event;
  }

  template<Algorithm _A = A>
  utils::BatchedEvent refineCSRSignatures(DeviceBatchedCSRGraph& graphs, size_t view_size, SignatureScope s);

#ifndef SIGMO_BACKEND_CUDA
  Signature(sycl::queue& queue, size_t data_nodes, size_t query_nodes) : queue(queue), data_nodes(data_nodes), query_nodes(query_nodes) {
    data_signatures = device::memory::malloc<SignatureDevice>(data_nodes, queue);
    query_signatures = device::memory::malloc<SignatureDevice>(query_nodes, queue);
    if constexpr (A == Algorithm::ViewBased) {
      tmp_buff = device::memory::malloc<SignatureDevice>(std::max(data_nodes, query_nodes), queue);
    } else if constexpr (A == Algorithm::PowerGraph) {
      data_reachables = device::memory::malloc<utils::detail::Bitset<uint64_t>>(data_nodes, queue);
      query_reachables = device::memory::malloc<utils::detail::Bitset<uint64_t>>(query_nodes, queue);
    }
    queue.fill(data_signatures, 0, data_nodes).wait();
    queue.fill(query_signatures, 0, query_nodes).wait();
  }
#else
  Signature(cuda_backend::CudaContext& context, size_t data_nodes, size_t query_nodes)
      : context(context), data_nodes(data_nodes), query_nodes(query_nodes) {
    data_signatures = device::memory::malloc<SignatureDevice>(data_nodes, context);
    query_signatures = device::memory::malloc<SignatureDevice>(query_nodes, context);
    if constexpr (A == Algorithm::ViewBased) {
      tmp_buff = device::memory::malloc<SignatureDevice>(std::max(data_nodes, query_nodes), context);
    } else if constexpr (A == Algorithm::PowerGraph) {
      data_reachables = device::memory::malloc<utils::detail::Bitset<uint64_t>>(data_nodes, context);
      query_reachables = device::memory::malloc<utils::detail::Bitset<uint64_t>>(query_nodes, context);
      cuda_backend::memsetAsync(data_reachables, 0, sizeof(utils::detail::Bitset<uint64_t>) * data_nodes, context);
      cuda_backend::memsetAsync(query_reachables, 0, sizeof(utils::detail::Bitset<uint64_t>) * query_nodes, context);
    }
    cuda_backend::memsetAsync(data_signatures, 0, sizeof(SignatureDevice) * data_nodes, context);
    cuda_backend::memsetAsync(query_signatures, 0, sizeof(SignatureDevice) * query_nodes, context);
    context.synchronize();
  }
#endif

  ~Signature() {
#ifndef SIGMO_BACKEND_CUDA
    sycl::free(data_signatures, queue);
    sycl::free(query_signatures, queue);
    if constexpr (A == Algorithm::ViewBased) {
      sycl::free(tmp_buff, queue);
    } else if constexpr (A == Algorithm::PowerGraph) {
      sycl::free(data_reachables, queue);
      sycl::free(query_reachables, queue);
    }
#else
    device::memory::free(data_signatures, context);
    device::memory::free(query_signatures, context);
    if constexpr (A == Algorithm::ViewBased) {
      device::memory::free(tmp_buff, context);
    } else if constexpr (A == Algorithm::PowerGraph) {
      device::memory::free(data_reachables, context);
      device::memory::free(query_reachables, context);
    }
#endif
  }

  size_t getDataSignatureAllocationSize() const {
    size_t alloc = data_nodes * sizeof(SignatureDevice);
    if constexpr (A == Algorithm::PowerGraph) {
      alloc += data_nodes * sizeof(utils::detail::Bitset<uint64_t>);
    } else if constexpr (A == Algorithm::ViewBased) {
      alloc += data_nodes * sizeof(SignatureDevice);
    }
    return alloc;
  }
  size_t getQuerySignatureAllocationSize() const {
    size_t alloc = query_nodes * sizeof(SignatureDevice);
    if constexpr (A == Algorithm::PowerGraph) {
      alloc += query_nodes * sizeof(utils::detail::Bitset<uint64_t>);
    } else if constexpr (A == Algorithm::ViewBased) {
      alloc += query_nodes * sizeof(SignatureDevice);
    }
    return alloc;
  }
  SignatureDevice* getDeviceDataSignatures() const { return data_signatures; }
  SignatureDevice* getDeviceQuerySignatures() const { return query_signatures; }
  size_t getMaxLabels() const { return SignatureDevice::getMaxLabels(); }

private:
#ifndef SIGMO_BACKEND_CUDA
  sycl::queue& queue;
#else
  cuda_backend::CudaContext& context;
#endif
  size_t data_nodes;
  size_t query_nodes;
  SignatureDevice* data_signatures;
  SignatureDevice* query_signatures;
  SignatureDevice* tmp_buff;
  utils::detail::Bitset<uint64_t>* data_reachables;
  utils::detail::Bitset<uint64_t>* query_reachables;

  template<>
  utils::BatchedEvent refineAMSignatures<Algorithm::ViewBased>(DeviceBatchedAMGraph& graphs, size_t view_size, SignatureScope s) {
    utils::BatchedEvent event;
    sycl::range<1> global_range(graphs.total_nodes);

    auto signatures = s == SignatureScope::Data ? data_signatures : query_signatures;
    auto copy_event = queue.submit([&](sycl::handler& cgh) {
      cgh.parallel_for(sycl::range<1>(graphs.total_nodes), [=, tmp_buff = this->tmp_buff](sycl::item<1> item) { tmp_buff[item] = signatures[item]; });
    });
    event.add(copy_event);
    copy_event.wait();

    auto refinement_event = queue.submit([&](sycl::handler& cgh) {
      cgh.depends_on(copy_event);
      const uint16_t max_labels_count = Signature::SignatureDevice::getMaxLabels();

      cgh.parallel_for<sigmo::device::kernels::RefineQuerySignaturesKernel>(
          sycl::range<1>{graphs.total_nodes}, [=, graphs = graphs, tmp_buff = this->tmp_buff](sycl::item<1> item) {
            auto node_id = item.get_id(0);
            // Get the neighbors of the current node
            types::node_t neighbors[types::MAX_NEIGHBORS];
            types::label_t node_label = graphs.node_labels[node_id];
            graphs.getNeighbors(node_id, neighbors);
            for (types::node_t i = 0; neighbors[i] != types::NULL_NODE && i < types::MAX_NEIGHBORS; ++i) {
              auto neighbor = neighbors[i];
              for (types::label_t l = 0; l < max_labels_count; l++) {
                auto count = tmp_buff[neighbor].getLabelCount(l);
                if (l == node_label) { count -= view_size; }
                if (count > 0) signatures[node_id].incrementLabelCount(l, count);
              }
            }
          });
    });
    event.add(refinement_event);
    return event;
  }

  template<>
  utils::BatchedEvent refineAMSignatures<Algorithm::PowerGraph>(DeviceBatchedAMGraph& graphs, size_t view_size, SignatureScope s) {
    utils::BatchedEvent event;
    sycl::range<1> global_range(graphs.total_nodes);
    const uint16_t max_labels_count = Signature::SignatureDevice::getMaxLabels();
    auto signatures = s == SignatureScope::Data ? data_signatures : query_signatures;

    auto refinement_event = queue.submit([&](sycl::handler& cgh) {
      cgh.parallel_for<sigmo::device::kernels::RefineQuerySignaturesKernel>(
          sycl::range<1>{graphs.total_nodes}, [=, graphs = graphs, tmp_buff = this->tmp_buff](sycl::item<1> item) {
            auto node_id = item.get_id(0);
            auto graph_id = graphs.getGraphId(node_id);
            auto prev_nodes = graphs.getPreviousNodes(graph_id);

            types::node_t neighbors[types::MAX_NEIGHBORS];
            utils::detail::Bitset<uint32_t> frontier, reachable;

            frontier.set(node_id - prev_nodes);
            reachable.set(node_id - prev_nodes);
            for (uint curr_iter = 0; curr_iter < view_size && !frontier.empty(); curr_iter++) {
              utils::detail::Bitset<uint32_t> next_frontier;

              for (uint idx = 0; idx < frontier.size(); idx++) {
                auto u = frontier.getSetBit(idx);
                graphs.getNeighbors(u + prev_nodes, neighbors, graph_id, prev_nodes);
                for (uint i = 0; neighbors[i] != types::NULL_NODE && i < types::MAX_NEIGHBORS; ++i) {
                  auto v = neighbors[i] - prev_nodes;
                  if (!reachable.get(v)) {
                    reachable.set(v);
                    next_frontier.set(v);
                  }
                }
              }
              frontier = next_frontier;
            }
            reachable.unset(node_id - prev_nodes);
            signatures[node_id].clear();
            for (uint idx = 0; idx < reachable.size(); idx++) {
              auto u = reachable.getSetBit(idx) + prev_nodes;
              types::label_t u_label = graphs.node_labels[u];
              signatures[node_id].incrementLabelCount(u_label);
            }
          });
    });
    event.add(refinement_event);
    return event;
  }

  template<>
  utils::BatchedEvent refineCSRSignatures<Algorithm::ViewBased>(DeviceBatchedCSRGraph& graphs, size_t view_size, SignatureScope s) {
    utils::BatchedEvent event;
    sycl::range<1> global_range(graphs.total_nodes);
    auto signatures = s == SignatureScope::Data ? data_signatures : query_signatures;
    auto tmp_buff = this->tmp_buff;

    auto copy_event = queue.submit([&](sycl::handler& cgh) {
      cgh.parallel_for(sycl::range<1>(graphs.total_nodes), [=](sycl::item<1> item) { tmp_buff[item] = signatures[item]; });
    });
    event.add(copy_event);
    auto refine_event = queue.submit([&](sycl::handler& cgh) {
      cgh.depends_on(copy_event);
      auto* row_offsets = graphs.row_offsets;
      auto* column_indices = graphs.column_indices;
      auto* node_labels = graphs.node_labels;

      cgh.parallel_for<sigmo::device::kernels::RefineDataSignaturesKernel>(global_range, [=](sycl::item<1> item) {
        auto node_id = item.get_id(0);

        uint32_t start_neighbor = row_offsets[node_id];
        uint32_t end_neighbor = row_offsets[node_id + 1];
        sigmo::types::label_t node_label = node_labels[node_id];

        for (uint32_t i = start_neighbor; i < end_neighbor; ++i) {
          auto neighbor = column_indices[i];
          for (types::label_t l = 0; l < Signature::SignatureDevice::getMaxLabels(); l++) {
            auto count = tmp_buff[neighbor].getLabelCount(l);
            if (l == node_label) { count -= view_size; }
            if (count > 0) signatures[node_id].incrementLabelCount(l, count);
          }
        }
      });
    });
    event.add(refine_event);
    return event;
  }

  template<>
  utils::BatchedEvent refineCSRSignatures<Algorithm::PowerGraph>(DeviceBatchedCSRGraph& graphs, size_t view_size, SignatureScope s) {
    utils::BatchedEvent event;
    sycl::range<1> global_range(graphs.total_nodes);
    auto signatures = s == SignatureScope::Data ? data_signatures : query_signatures;
    auto old_reachables = s == SignatureScope::Data ? data_reachables : query_reachables;

    auto refine_event = queue.submit([&](sycl::handler& cgh) {
      auto* row_offsets = graphs.row_offsets;
      auto* column_indices = graphs.column_indices;
      auto* node_labels = graphs.node_labels;

      cgh.parallel_for<sigmo::device::kernels::RefineDataSignaturesKernel>(
          global_range, [=, max_labels_count = Signature::SignatureDevice::getMaxLabels()](sycl::item<1> item) {
            auto node_id = item.get_id(0);
            auto graph_id = graphs.getGraphID(node_id);
            auto prev_nodes = graphs.getPreviousNodes(graph_id);
            utils::detail::Bitset<uint64_t> frontier, reachable;
            utils::detail::Bitset<uint64_t> old_reachable = old_reachables[node_id];


            frontier.set(node_id - prev_nodes);
            reachable.set(node_id - prev_nodes);
            for (uint curr_iter = 0; curr_iter < view_size && !frontier.empty(); curr_iter++) {
              utils::detail::Bitset<uint64_t> next_frontier;
              for (uint idx = 0; idx < frontier.size(); idx++) {
                auto u = frontier.getSetBit(idx) + prev_nodes;
                auto start_neighbor = row_offsets[u];
                auto end_neighbor = row_offsets[u + 1];
                for (auto i = start_neighbor; i < end_neighbor; ++i) {
                  auto neighbor = column_indices[i] - prev_nodes;
                  if (!reachable.get(neighbor)) {
                    reachable.set(neighbor);
                    next_frontier.set(neighbor);
                  }
                }
              }
              frontier = next_frontier;
            }
            reachable.unset(node_id - prev_nodes);
            reachable.difference(old_reachable);
            signatures[node_id].clear();
            for (uint idx = 0; idx < reachable.size(); idx++) {
              auto u = reachable.getSetBit(idx) + prev_nodes;
              types::label_t u_label = graphs.node_labels[u];
              // if (u_label == types::WILDCARD_NODE) { continue; }
              signatures[node_id].incrementLabelCount(u_label);
            }
            reachable.merge(old_reachable);
            old_reachables[node_id] = reachable;
          });
    });
    event.add(refine_event);
    return event;
  }
};


SYCL_EXTERNAL inline uint32_t hash32(uint32_t h) {
  h ^= h >> 16;
  h *= 0x85ebca6b;
  h ^= h >> 13;
  h *= 0xc2b2ae35;
  h ^= h >> 16;
  return h;
}

SYCL_EXTERNAL inline uint32_t combine_hash(uint32_t h1, uint32_t h2) {
  return h1 ^ (h2 + 0x9e3779b9 + (h1 << 6) + (h1 >> 2));
}

class PathSignature {
public:
  constexpr static size_t N = 4; // N = number of uint64_t, so N*64 = 256 bits

  struct PathSignatureDevice {
    uint64_t bits[N];
    constexpr static size_t num_bits = N * 64;

    SYCL_EXTERNAL void clear() {
      for (size_t i = 0; i < N; ++i) bits[i] = 0;
    }

    SYCL_EXTERNAL void insert(uint32_t hash_val) {
      uint32_t h1 = hash_val;
      uint32_t h2 = hash32(h1);
      uint32_t h3 = hash32(h2);

      uint32_t idx1 = h1 % num_bits;
      uint32_t idx2 = h2 % num_bits;
      uint32_t idx3 = h3 % num_bits;

      bits[idx1 / 64] |= (1ULL << (idx1 % 64));
      bits[idx2 / 64] |= (1ULL << (idx2 % 64));
      bits[idx3 / 64] |= (1ULL << (idx3 % 64));
    }

    SYCL_EXTERNAL bool contains(const PathSignatureDevice& other) const {
      for (size_t i = 0; i < N; ++i) {
        if ((bits[i] & other.bits[i]) != other.bits[i]) { return false; }
      }
      return true;
    }
  };

#ifndef SIGMO_BACKEND_CUDA
  PathSignature(sycl::queue& queue, size_t data_nodes, size_t query_nodes)
      : queue(queue), data_nodes(data_nodes), query_nodes(query_nodes) {
    data_path_signatures = device::memory::malloc<PathSignatureDevice>(data_nodes, queue);
    query_path_signatures = device::memory::malloc<PathSignatureDevice>(query_nodes, queue);

    queue.fill(data_path_signatures, (uint64_t)0, data_nodes * N);
    queue.fill(query_path_signatures, (uint64_t)0, query_nodes * N).wait();
  }
#else
  PathSignature(cuda_backend::CudaContext& context, size_t data_nodes, size_t query_nodes)
      : context(context), data_nodes(data_nodes), query_nodes(query_nodes) {
    data_path_signatures = device::memory::malloc<PathSignatureDevice>(data_nodes, context);
    query_path_signatures = device::memory::malloc<PathSignatureDevice>(query_nodes, context);
    cuda_backend::memsetAsync(data_path_signatures, 0, sizeof(PathSignatureDevice) * data_nodes, context);
    cuda_backend::memsetAsync(query_path_signatures, 0, sizeof(PathSignatureDevice) * query_nodes, context);
    context.synchronize();
  }
#endif

  ~PathSignature() {
#ifndef SIGMO_BACKEND_CUDA
    sycl::free(data_path_signatures, queue);
    sycl::free(query_path_signatures, queue);
#else
    device::memory::free(data_path_signatures, context);
    device::memory::free(query_path_signatures, context);
#endif
  }

  template<typename T>
  utils::BatchedEvent generateQueryPathSignatures(T& graphs) {
    if constexpr (std::is_same_v<std::decay_t<T>, DeviceBatchedCSRGraph>) {
      return generateCSRPathSignatures(graphs, SignatureScope::Query);
    } else {
      throw std::runtime_error("Unsupported graph type for PathSignature");
    }
  }

  template<typename T>
  utils::BatchedEvent generateDataPathSignatures(T& graphs) {
    if constexpr (std::is_same_v<std::decay_t<T>, DeviceBatchedCSRGraph>) {
      return generateCSRPathSignatures(graphs, SignatureScope::Data);
    } else {
      throw std::runtime_error("Unsupported graph type for PathSignature");
    }
  }

  utils::BatchedEvent generateCSRPathSignatures(DeviceBatchedCSRGraph& graphs, SignatureScope s) {
    utils::BatchedEvent event;
    sycl::range<1> global_range(graphs.total_nodes);
    PathSignatureDevice* signatures = (s == SignatureScope::Data) ? data_path_signatures : query_path_signatures;

    auto e = queue.submit([&](sycl::handler& cgh) {
      auto* row_offsets = graphs.row_offsets;
      auto* column_indices = graphs.column_indices;
      auto* node_labels = graphs.node_labels;

      cgh.parallel_for<sigmo::device::kernels::GenerateCSRPathSignaturesKernel>(global_range, [=](sycl::item<1> item) {
        auto node_u = item.get_id(0);
        auto label_u = node_labels[node_u];

        uint32_t start_v = row_offsets[node_u];
        uint32_t end_v = row_offsets[node_u + 1];

        for (uint32_t i = start_v; i < end_v; ++i) {
          auto node_v = column_indices[i];
          auto label_v = node_labels[node_v];

          uint32_t start_w = row_offsets[node_v];
          uint32_t end_w = row_offsets[node_v + 1];
          for (uint32_t j = start_w; j < end_w; ++j) {
            auto node_w = column_indices[j];
            if (node_w == node_u) continue; 
            auto label_w = node_labels[node_w];

            uint32_t path_hash_l2 = combine_hash(label_u, combine_hash(label_v, label_w));
            signatures[node_u].insert(hash32(path_hash_l2));

            uint32_t start_x = row_offsets[node_w];
            uint32_t end_x = row_offsets[node_w + 1];
            for (uint32_t k = start_x; k < end_x; ++k) {
              auto node_x = column_indices[k];
              if (node_x == node_v || node_x == node_u) continue; 
              auto label_x = node_labels[node_x];

              uint32_t path_hash_l3 = combine_hash(path_hash_l2, label_x);
              signatures[node_u].insert(hash32(path_hash_l3));
            }
          }
        }
      });
    });
    event.add(e);
    return event;
  }

  size_t getDataSignatureAllocationSize() const { return data_nodes * sizeof(PathSignatureDevice); }
  size_t getQuerySignatureAllocationSize() const { return query_nodes * sizeof(PathSignatureDevice); }
  PathSignatureDevice* getDeviceDataSignatures() const { return data_path_signatures; }
  PathSignatureDevice* getDeviceQuerySignatures() const { return query_path_signatures; }

private:
#ifndef SIGMO_BACKEND_CUDA
  sycl::queue& queue;
#else
  cuda_backend::CudaContext& context;
#endif
  size_t data_nodes;
  size_t query_nodes;
  PathSignatureDevice* data_path_signatures;
  PathSignatureDevice* query_path_signatures;
};


class CycleSignature {
public:
  struct CycleSignatureDevice {
    uint16_t count_5_rings_same; 
    uint16_t count_5_rings_diff; 
    uint16_t count_6_rings_same; 
    uint16_t count_6_rings_diff;

    SYCL_EXTERNAL void clear() {
      count_5_rings_same = 0;
      count_5_rings_diff = 0;
      count_6_rings_same = 0;
      count_6_rings_diff = 0;
    }

    // Check if this (data) contains other (query)
    SYCL_EXTERNAL bool contains(const CycleSignatureDevice& other) const {
      return (count_5_rings_same >= other.count_5_rings_same) && (count_5_rings_diff >= other.count_5_rings_diff)
             && (count_6_rings_same >= other.count_6_rings_same) && (count_6_rings_diff >= other.count_6_rings_diff);
    }
  };

#ifndef SIGMO_BACKEND_CUDA
  CycleSignature(sycl::queue& queue, size_t data_nodes, size_t query_nodes)
      : queue(queue), data_nodes(data_nodes), query_nodes(query_nodes) {

    data_cycle_signatures = device::memory::malloc<CycleSignatureDevice>(data_nodes, queue);
    query_cycle_signatures = device::memory::malloc<CycleSignatureDevice>(query_nodes, queue);

    // Zero-initialize
    queue.fill(data_cycle_signatures, CycleSignatureDevice{0, 0, 0, 0}, data_nodes);
    queue.fill(query_cycle_signatures, CycleSignatureDevice{0, 0, 0, 0}, query_nodes).wait();
  }
#else
  CycleSignature(cuda_backend::CudaContext& context, size_t data_nodes, size_t query_nodes)
      : context(context), data_nodes(data_nodes), query_nodes(query_nodes) {
    data_cycle_signatures = device::memory::malloc<CycleSignatureDevice>(data_nodes, context);
    query_cycle_signatures = device::memory::malloc<CycleSignatureDevice>(query_nodes, context);
    cuda_backend::memsetAsync(data_cycle_signatures, 0, sizeof(CycleSignatureDevice) * data_nodes, context);
    cuda_backend::memsetAsync(query_cycle_signatures, 0, sizeof(CycleSignatureDevice) * query_nodes, context);
    context.synchronize();
  }
#endif

  ~CycleSignature() {
#ifndef SIGMO_BACKEND_CUDA
    sycl::free(data_cycle_signatures, queue);
    sycl::free(query_cycle_signatures, queue);
#else
    device::memory::free(data_cycle_signatures, context);
    device::memory::free(query_cycle_signatures, context);
#endif
  }

  template<typename T>
  utils::BatchedEvent generateQueryCycleSignatures(T& graphs) {
    if constexpr (std::is_same_v<std::decay_t<T>, DeviceBatchedCSRGraph>) {
      return generateCSRCycleSignatures(graphs, SignatureScope::Query);
    } else {
      throw std::runtime_error("Unsupported graph type for CycleSignature");
    }
  }

  template<typename T>
  utils::BatchedEvent generateDataCycleSignatures(T& graphs) {
    if constexpr (std::is_same_v<std::decay_t<T>, DeviceBatchedCSRGraph>) {
      return generateCSRCycleSignatures(graphs, SignatureScope::Data);
    } else {
      throw std::runtime_error("Unsupported graph type for CycleSignature");
    }
  }

  utils::BatchedEvent generateCSRCycleSignatures(DeviceBatchedCSRGraph& graphs, SignatureScope s) {
    utils::BatchedEvent event;
    sycl::range<1> global_range(graphs.total_nodes);
    CycleSignatureDevice* signatures = (s == SignatureScope::Data) ? data_cycle_signatures : query_cycle_signatures;

    auto e = queue.submit([&](sycl::handler& cgh) {
      auto* row_offsets = graphs.row_offsets;
      auto* column_indices = graphs.column_indices;
      auto* graph_offsets = graphs.graph_offsets; // Need this
      auto* node_labels = graphs.node_labels;     // Need this

      cgh.parallel_for<sigmo::device::kernels::GenerateCSRCycleSignaturesKernel>(global_range, [=](sycl::item<1> item) {
        auto start_node_global = item.get_id(0);
        auto label_start_node = node_labels[start_node_global];

        // Find graph boundaries
        auto graph_id = graphs.getGraphID(start_node_global);
        auto graph_start_node = graphs.getPreviousNodes(graph_id);
        auto graph_num_nodes = graphs.getGraphNodes(graph_id);

        // ** CRITICAL ASSUMPTION **
        // This algorithm uses a uint64_t as a visited bitmask.
        // It will only work if graphs have <= 64 nodes.
        if (graph_num_nodes > 64) { return; }

        auto start_node_local = start_node_global - graph_start_node;

        uint16_t count_5_same = 0;
        uint16_t count_5_diff = 0;
        uint16_t count_6_same = 0;
        uint16_t count_6_diff = 0;

        // Stack for iterative DFS
        // {current_node_local, depth, all_labels_same_so_far}
        sycl::vec<uint32_t, 3> path_stack[128]; // Local stack, size 128
        uint64_t mask_stack[128];
        int stack_top = 0;

        // Push neighbors of start_node
        uint32_t start_v = row_offsets[start_node_global];
        uint32_t end_v = row_offsets[start_node_global + 1];

        for (uint32_t i = start_v; i < end_v; ++i) {
          auto neighbor_global = column_indices[i];
          auto neighbor_local = neighbor_global - graph_start_node;
          auto neighbor_label = node_labels[neighbor_global];

          if (stack_top < 128) {
            uint64_t visited_mask = (1ULL << start_node_local) | (1ULL << neighbor_local);
            uint32_t all_same = (neighbor_label == label_start_node) ? 1 : 0;
            path_stack[stack_top] = {neighbor_local, 1, all_same}; // depth 1
            mask_stack[stack_top] = visited_mask;
            stack_top++;
          }
        }

        while (stack_top > 0) {
          stack_top--;
          sycl::vec<uint32_t, 3> frame = path_stack[stack_top];
          uint64_t current_mask = mask_stack[stack_top];
          uint32_t current_node_local = frame[0];
          uint32_t current_depth = frame[1];
          uint32_t all_same_so_far = frame[2];
          auto current_node_global = current_node_local + graph_start_node;

          // Check for cycles
          // Path ends at depth 4 (5-cycle) or 5 (6-cycle)
          if (current_depth == 4) { // Path length 4
            uint32_t start_w = row_offsets[current_node_global];
            uint32_t end_w = row_offsets[current_node_global + 1];
            for (uint32_t i = start_w; i < end_w; ++i) {
              if (column_indices[i] == start_node_global) {
                if (all_same_so_far) {
                  count_5_same++;
                } else {
                  count_5_diff++;
                }
              }
            }
          } else if (current_depth == 5) { // Path length 5
            uint32_t start_w = row_offsets[current_node_global];
            uint32_t end_w = row_offsets[current_node_global + 1];
            for (uint32_t i = start_w; i < end_w; ++i) {
              if (column_indices[i] == start_node_global) {
                if (all_same_so_far) {
                  count_6_same++;
                } else {
                  count_6_diff++;
                }
              }
            }
          }

          // Continue traversal if not at max depth
          if (current_depth < 5) {
            uint32_t start_w = row_offsets[current_node_global];
            uint32_t end_w = row_offsets[current_node_global + 1];
            for (uint32_t i = start_w; i < end_w; ++i) {
              auto neighbor_global = column_indices[i];
              // Don't visit start_node (unless at end)
              if (neighbor_global == start_node_global) continue;

              auto neighbor_local = neighbor_global - graph_start_node;

              // If not visited
              if (!(current_mask & (1ULL << neighbor_local))) {
                if (stack_top < 128) {
                  auto neighbor_label = node_labels[neighbor_global];
                  uint32_t new_all_same = all_same_so_far && (neighbor_label == label_start_node);
                  uint64_t new_mask = current_mask | (1ULL << neighbor_local);
                  path_stack[stack_top] = {neighbor_local, current_depth + 1, new_all_same};
                  mask_stack[stack_top] = new_mask;
                  stack_top++;
                }
              }
            }
          }
        } // while stack not empty

        // Each cycle is counted twice (e.g., u->v..->u and u->..v->u)
        signatures[start_node_global].count_5_rings_same = count_5_same / 2;
        signatures[start_node_global].count_5_rings_diff = count_5_diff / 2;
        signatures[start_node_global].count_6_rings_same = count_6_same / 2;
        signatures[start_node_global].count_6_rings_diff = count_6_diff / 2;
      });
    });
    event.add(e);
    return event;
  }

  size_t getDataSignatureAllocationSize() const { return data_nodes * sizeof(CycleSignatureDevice); }
  size_t getQuerySignatureAllocationSize() const { return query_nodes * sizeof(CycleSignatureDevice); }
  CycleSignatureDevice* getDeviceDataSignatures() const { return data_cycle_signatures; }
  CycleSignatureDevice* getDeviceQuerySignatures() const { return query_cycle_signatures; }

private:
#ifndef SIGMO_BACKEND_CUDA
  sycl::queue& queue;
#else
  cuda_backend::CudaContext& context;
#endif
  size_t data_nodes;
  size_t query_nodes;
  CycleSignatureDevice* data_cycle_signatures;
  CycleSignatureDevice* query_cycle_signatures;
};

class StructureSignature {
public:
  struct StructureSignatureHeader {
    uint32_t version = 1;
    uint32_t enabled_extractors = 0;
    uint32_t words_per_signature = 0;
  };

  static constexpr uint32_t EXTRACTOR_PATH = 1u << 0;
  static constexpr uint32_t EXTRACTOR_CYCLE = 1u << 1;
  static constexpr size_t PATH_BITS_WORDS = 4;
  static constexpr size_t CYCLE_BITS_WORDS = 2;
  static constexpr size_t BASE_BITS_WORDS = PATH_BITS_WORDS + CYCLE_BITS_WORDS;
  static constexpr size_t MAX_BITS_WORDS = detail::MAX_STRUCTURE_BITS_WORDS;

  struct ExtractionConfig {
    uint32_t enabled_extractors = EXTRACTOR_PATH | EXTRACTOR_CYCLE;
    uint32_t path_depth_mask = 0x3u;
    uint16_t cycle_count_cap = 32;
    uint16_t custom_feature_words = 0;
  };

  struct NoCustomExtractor {
    SYCL_EXTERNAL void operator()(size_t,
                                  const types::row_offset_t*,
                                  const types::col_index_t*,
                                  const types::label_t*,
                                  uint64_t*,
                                  size_t) const {}
  };

#ifndef SIGMO_BACKEND_CUDA
  StructureSignature(sycl::queue& queue,
                     size_t data_nodes,
                     size_t query_nodes,
                     const ExtractionConfig& user_config)
      : queue(queue), data_nodes(data_nodes), query_nodes(query_nodes), config(user_config) {
    structure_words = std::min<size_t>(MAX_BITS_WORDS, BASE_BITS_WORDS + config.custom_feature_words);
    header = {1, config.enabled_extractors, static_cast<uint32_t>(structure_words)};
    data_structure_signatures = device::memory::malloc<uint64_t>(data_nodes * structure_words, queue);
    query_structure_signatures = device::memory::malloc<uint64_t>(query_nodes * structure_words, queue);
    queue.fill(data_structure_signatures, (uint64_t)0, data_nodes * structure_words);
    queue.fill(query_structure_signatures, (uint64_t)0, query_nodes * structure_words).wait();
  }
#else
  StructureSignature(cuda_backend::CudaContext& context,
                     size_t data_nodes,
                     size_t query_nodes,
                     const ExtractionConfig& user_config)
      : context(context), data_nodes(data_nodes), query_nodes(query_nodes), config(user_config) {
    structure_words = std::min<size_t>(MAX_BITS_WORDS, BASE_BITS_WORDS + config.custom_feature_words);
    header = {1, config.enabled_extractors, static_cast<uint32_t>(structure_words)};
    data_structure_signatures = device::memory::malloc<uint64_t>(data_nodes * structure_words, context);
    query_structure_signatures = device::memory::malloc<uint64_t>(query_nodes * structure_words, context);
    cuda_backend::memsetAsync(data_structure_signatures, 0, sizeof(uint64_t) * data_nodes * structure_words, context);
    cuda_backend::memsetAsync(query_structure_signatures, 0, sizeof(uint64_t) * query_nodes * structure_words, context);
  }
#endif

  ~StructureSignature() {
#ifndef SIGMO_BACKEND_CUDA
    sycl::free(data_structure_signatures, queue);
    sycl::free(query_structure_signatures, queue);
#else
    device::memory::free(data_structure_signatures, context);
    device::memory::free(query_structure_signatures, context);
#endif
  }

  template<typename T>
  utils::BatchedEvent generateDataStructureSignatures(T& graphs) { return generateCSRStructureSignatures(graphs, SignatureScope::Data, NoCustomExtractor{}); }

  template<typename T>
  utils::BatchedEvent generateQueryStructureSignatures(T& graphs) { return generateCSRStructureSignatures(graphs, SignatureScope::Query, NoCustomExtractor{}); }

  template<typename T, typename CustomExtractor>
  utils::BatchedEvent generateDataStructureSignatures(T& graphs, CustomExtractor custom_extractor) {
    return generateCSRStructureSignatures(graphs, SignatureScope::Data, custom_extractor);
  }

  template<typename T, typename CustomExtractor>
  utils::BatchedEvent generateQueryStructureSignatures(T& graphs, CustomExtractor custom_extractor) {
    return generateCSRStructureSignatures(graphs, SignatureScope::Query, custom_extractor);
  }

  template<typename CustomExtractor>
  utils::BatchedEvent generateCSRStructureSignatures(DeviceBatchedCSRGraph& graphs, SignatureScope s, CustomExtractor custom_extractor);

  const StructureSignatureHeader& getHeader() const { return header; }
  const ExtractionConfig& getExtractionConfig() const { return config; }
  void setExtractionConfig(const ExtractionConfig& user_config) {
    config = user_config;
    structure_words = std::min<size_t>(MAX_BITS_WORDS, BASE_BITS_WORDS + config.custom_feature_words);
    header.enabled_extractors = config.enabled_extractors;
    header.words_per_signature = static_cast<uint32_t>(structure_words);
  }
  uint64_t* getDeviceDataSignatures() const { return data_structure_signatures; }
  uint64_t* getDeviceQuerySignatures() const { return query_structure_signatures; }
  size_t getStructureWords() const { return structure_words; }
  size_t getDataSignatureAllocationSize() const { return data_nodes * structure_words * sizeof(uint64_t); }
  size_t getQuerySignatureAllocationSize() const { return query_nodes * structure_words * sizeof(uint64_t); }

private:
#ifndef SIGMO_BACKEND_CUDA
  sycl::queue& queue;
#else
  cuda_backend::CudaContext& context;
#endif
  size_t data_nodes;
  size_t query_nodes;
  size_t structure_words;
  StructureSignatureHeader header;
  ExtractionConfig config;
  uint64_t* data_structure_signatures;
  uint64_t* query_structure_signatures;
};

template<typename CustomExtractor>
inline utils::BatchedEvent StructureSignature::generateCSRStructureSignatures(DeviceBatchedCSRGraph& graphs, SignatureScope s, CustomExtractor custom_extractor) {
  utils::BatchedEvent event;
  sycl::range<1> global_range(graphs.total_nodes);
  uint64_t* signatures = (s == SignatureScope::Data) ? data_structure_signatures : query_structure_signatures;

  auto e = queue.submit([&](sycl::handler& cgh) {
    auto* row_offsets = graphs.row_offsets;
    auto* column_indices = graphs.column_indices;
    auto* node_labels = graphs.node_labels;

    cgh.parallel_for<sigmo::device::kernels::GenerateCSRStructureSignaturesKernel>(global_range, [=,
                                                                                       enabled_extractors = header.enabled_extractors,
                                                                                       path_depth_mask = config.path_depth_mask,
                                                                                       cycle_count_cap = config.cycle_count_cap,
                                                                                       words_per_sig = structure_words,
                                                                                       custom_extractor](sycl::item<1> item) {
      auto start = item.get_id(0);
      uint64_t bits[MAX_BITS_WORDS] = {0};
      auto label_start = node_labels[start];

      uint16_t count5s = 0, count5d = 0, count6s = 0, count6d = 0;

      struct Frame {
        uint32_t node;
        uint32_t depth;
        uint32_t all_same;
        uint32_t path[6];
        uint32_t path_len;
        uint32_t path_hash_l2;
      };

      auto bloom_insert3 = [&](uint32_t hash_val) {
        constexpr uint32_t num_bits = 256u;
        uint32_t h1 = hash_val;
        uint32_t h2 = hash32(h1);
        uint32_t h3 = hash32(h2);
        uint32_t idx1 = h1 % num_bits;
        uint32_t idx2 = h2 % num_bits;
        uint32_t idx3 = h3 % num_bits;
        bits[idx1 / 64] |= (1ULL << (idx1 % 64));
        bits[idx2 / 64] |= (1ULL << (idx2 % 64));
        bits[idx3 / 64] |= (1ULL << (idx3 % 64));
      };

      Frame stack[128];
      int top = 0;
      uint32_t begin = row_offsets[start], end = row_offsets[start + 1];
      for (uint32_t i = begin; i < end && top < 128; ++i) {
        uint32_t v = column_indices[i];
        Frame f{};
        f.node = v;
        f.depth = 1;
        f.all_same = (node_labels[v] == label_start) ? 1u : 0u;
        f.path[0] = start;
        f.path[1] = v;
        f.path_len = 2;
        stack[top++] = f;
      }

      while (top > 0) {
        Frame f = stack[--top];

        if (f.depth == 4 || f.depth == 5) {
          uint32_t cb = row_offsets[f.node], ce = row_offsets[f.node + 1];
          for (uint32_t i = cb; i < ce; ++i) {
            if (column_indices[i] == start) {
              if (f.depth == 4) {
                if (f.all_same) ++count5s; else ++count5d;
              } else {
                if (f.all_same) ++count6s; else ++count6d;
              }
            }
          }
        }

        if (f.depth >= 5) { continue; }

        uint32_t cb = row_offsets[f.node], ce = row_offsets[f.node + 1];
        for (uint32_t i = cb; i < ce && top < 128; ++i) {
          uint32_t ng = column_indices[i];
          if (ng == start) continue;

          bool visited = false;
          for (uint32_t p = 0; p < f.path_len; ++p) {
            if (f.path[p] == ng) {
              visited = true;
              break;
            }
          }
          if (visited) continue;

          Frame c = f;
          c.node = ng;
          c.depth = f.depth + 1;
          c.all_same = static_cast<uint32_t>(f.all_same && (node_labels[ng] == label_start));
          c.path[c.path_len++] = ng;

          if ((enabled_extractors & EXTRACTOR_PATH) != 0u) {
            if (c.depth == 2) {
              uint32_t h2 = combine_hash(label_start, combine_hash(node_labels[f.node], node_labels[ng]));
              if ((path_depth_mask & 0x1u) != 0u) { bloom_insert3(hash32(h2)); }
              c.path_hash_l2 = h2;
            } else if (c.depth == 3) {
              uint32_t h3 = combine_hash(f.path_hash_l2, node_labels[ng]);
              if ((path_depth_mask & 0x2u) != 0u) { bloom_insert3(hash32(h3)); }
            }
          }

          if constexpr (std::is_invocable_v<CustomExtractor,
                                            size_t,
                                            uint32_t,
                                            const uint32_t*,
                                            uint32_t,
                                            const types::row_offset_t*,
                                            const types::col_index_t*,
                                            const types::label_t*,
                                            uint64_t*,
                                            size_t>) {
            custom_extractor(start, c.depth, c.path, c.path_len, row_offsets, column_indices, node_labels, bits, words_per_sig);
          }

          stack[top++] = c;
        }
      }

      auto set_unary = [&](uint16_t count, uint32_t offset) {
        uint16_t capped = count > cycle_count_cap ? cycle_count_cap : count;
        for (uint16_t b = 0; b < capped; ++b) {
          uint32_t bit = offset + b;
          bits[bit / 64] |= (1ULL << (bit % 64));
        }
      };

      if ((enabled_extractors & EXTRACTOR_CYCLE) != 0u) {
        set_unary(static_cast<uint16_t>(count5s / 2), 256u + 0u);
        set_unary(static_cast<uint16_t>(count5d / 2), 256u + 32u);
        set_unary(static_cast<uint16_t>(count6s / 2), 256u + 64u);
        set_unary(static_cast<uint16_t>(count6d / 2), 256u + 96u);
      }

      if constexpr (std::is_invocable_v<CustomExtractor,
                                        size_t,
                                        const types::row_offset_t*,
                                        const types::col_index_t*,
                                        const types::label_t*,
                                        uint64_t*,
                                        size_t>) {
        custom_extractor(start, row_offsets, column_indices, node_labels, bits, words_per_sig);
      }

      for (size_t i = 0; i < words_per_sig; ++i) {
        signatures[start * words_per_sig + i] = bits[i];
      }
    });
  });

  event.add(e);
  return event;
}




} // namespace signature
} // namespace sigmo

#endif // SIGMO_BACKEND_CUDA