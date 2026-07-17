#pragma once

#include "device.hpp"
#include "types.hpp"

#include <cstdint>

#ifndef SIGMO_BACKEND_CUDA
#include <sycl/sycl.hpp>
#endif

namespace sigmo {
namespace candidates {

namespace detail {

#ifdef SIGMO_BACKEND_CUDA
inline uint32_t popcount(types::candidates_t v) {
  if constexpr (sizeof(types::candidates_t) <= sizeof(unsigned int)) {
    return static_cast<uint32_t>(__builtin_popcount(static_cast<unsigned int>(v)));
  }
  return static_cast<uint32_t>(__builtin_popcountll(static_cast<unsigned long long>(v)));
}

inline uint32_t ctz(types::candidates_t v) {
  if constexpr (sizeof(types::candidates_t) <= sizeof(unsigned int)) {
    return static_cast<uint32_t>(__builtin_ctz(static_cast<unsigned int>(v)));
  }
  return static_cast<uint32_t>(__builtin_ctzll(static_cast<unsigned long long>(v)));
}

inline void atomicOr(types::candidates_t* ptr, types::candidates_t mask) { __atomic_fetch_or(ptr, mask, __ATOMIC_RELAXED); }
inline void atomicAnd(types::candidates_t* ptr, types::candidates_t mask) { __atomic_fetch_and(ptr, mask, __ATOMIC_RELAXED); }
inline types::candidates_t atomicLoad(const types::candidates_t* ptr) { return __atomic_load_n(ptr, __ATOMIC_RELAXED); }
#else
inline uint32_t popcount(types::candidates_t v) { return sycl::popcount(v); }
inline uint32_t ctz(types::candidates_t v) { return sycl::ctz(v); }

inline void atomicOr(types::candidates_t* ptr, types::candidates_t mask) {
  sycl::atomic_ref<types::candidates_t, sycl::memory_order::relaxed, sycl::memory_scope::device> ref{*ptr};
  ref |= mask;
}

inline void atomicAnd(types::candidates_t* ptr, types::candidates_t mask) {
  sycl::atomic_ref<types::candidates_t, sycl::memory_order::relaxed, sycl::memory_scope::device> ref{*ptr};
  ref &= mask;
}

inline types::candidates_t atomicLoad(const types::candidates_t* ptr) {
  sycl::atomic_ref<types::candidates_t, sycl::memory_order::relaxed, sycl::memory_scope::device> ref{*const_cast<types::candidates_t*>(ptr)};
  return ref;
}
#endif

} // namespace detail

class Candidates {
 public:
  struct CandidatesDevice {
    types::candidates_t* candidates = nullptr;
    constexpr static types::candidates_t num_bits = sizeof(types::candidates_t) * 8;
    size_t source_nodes;
    size_t target_nodes;
    size_t single_node_size;

    CandidatesDevice() : source_nodes(0), target_nodes(0), single_node_size(0) {}

    CandidatesDevice(size_t source_nodes, size_t target_nodes)
        : source_nodes(source_nodes), target_nodes(target_nodes), single_node_size((target_nodes + (num_bits - 1)) / num_bits) {}

    size_t getAllocationSize() const { return source_nodes * single_node_size; }

    void setDataCandidates(types::candidates_t* data_candidates) { candidates = data_candidates; }

    inline void insert(types::node_t source_node, types::node_t candidate) const {
      types::candidates_t idx = candidate / num_bits;
      types::candidates_t offset = candidate % num_bits;
      candidates[source_node * this->single_node_size + idx] |= (static_cast<types::candidates_t>(1) << offset);
    }

    inline void atomicInsert(types::node_t source_node, types::node_t candidate) const {
      types::candidates_t idx = candidate / num_bits;
      types::candidates_t offset = candidate % num_bits;
      detail::atomicOr(&candidates[source_node * this->single_node_size + idx], static_cast<types::candidates_t>(1) << offset);
    }

    inline bool contains(types::node_t source_node, types::node_t candidate) const {
      types::candidates_t idx = candidate / num_bits;
      types::candidates_t offset = candidate % num_bits;
      return (candidates[source_node * this->single_node_size + idx] & (static_cast<types::candidates_t>(1) << offset)) != 0;
    }

    inline bool atomicContains(types::node_t source_node, types::node_t candidate) const {
      types::candidates_t idx = candidate / num_bits;
      types::candidates_t offset = candidate % num_bits;
      auto v = detail::atomicLoad(&candidates[source_node * this->single_node_size + idx]);
      return (v & (static_cast<types::candidates_t>(1) << offset)) != 0;
    }

    inline void remove(types::node_t source_node, types::node_t candidate) const {
      types::candidates_t idx = candidate / num_bits;
      types::candidates_t offset = candidate % num_bits;
      candidates[source_node * this->single_node_size + idx] &= ~(static_cast<types::candidates_t>(1) << offset);
    }

    inline void atomicRemove(types::node_t source_node, types::node_t candidate) const {
      types::candidates_t idx = candidate / num_bits;
      types::candidates_t offset = candidate % num_bits;
      detail::atomicAnd(&candidates[source_node * this->single_node_size + idx],
                        ~(static_cast<types::candidates_t>(1) << offset));
    }

    inline uint32_t getCandidatesCount(types::node_t source_node) const {
      uint32_t count = 0;
      for (size_t i = 0; i < single_node_size; ++i) { count += detail::popcount(candidates[source_node * single_node_size + i]); }
      return count;
    }

    inline uint32_t getCandidatesCount(types::node_t source_node, uint32_t graph_start, uint32_t graph_end) const {
      uint32_t count = 0;
      uint32_t start_idx = graph_start / num_bits;
      uint32_t end_idx = (graph_end + num_bits - 1) / num_bits;

      for (size_t i = start_idx; i < end_idx; ++i) {
        types::candidates_t mask = ~static_cast<types::candidates_t>(0);
        if (start_idx == end_idx - 1) {
          mask = (mask >> (num_bits - (graph_end - graph_start))) << (graph_start % num_bits);
        } else if (i == start_idx) {
          mask <<= (graph_start % num_bits);
        } else if (i == end_idx - 1) {
          mask >>= (num_bits - (graph_end % num_bits));
        }
        count += detail::popcount(candidates[source_node * single_node_size + i] & mask);
      }

      return count;
    }

    inline types::node_t getCandidateAt(types::node_t source_node, uint32_t idx) const {
      uint32_t count = 0;
      for (size_t i = 0; i < single_node_size; ++i) {
        types::candidates_t candidates_block = candidates[source_node * single_node_size + i];
        uint32_t block_count = detail::popcount(candidates_block);
        if (count + block_count > idx) {
          for (uint32_t bit = 0; bit < num_bits; ++bit) {
            if (candidates_block & (static_cast<types::candidates_t>(1) << bit)) {
              if (count == idx) { return i * num_bits + bit; }
              ++count;
            }
          }
        } else {
          count += block_count;
        }
      }
      return static_cast<types::node_t>(-1);
    }

    inline types::node_t getCandidateAt(types::node_t source_node, uint32_t idx, uint32_t graph_start, uint32_t graph_end) const {
      uint32_t count = 0;
      uint32_t start_idx = graph_start / num_bits;
      uint32_t end_idx = (graph_end + num_bits - 1) / num_bits;

      for (size_t i = start_idx; i < end_idx; ++i) {
        types::candidates_t mask = ~static_cast<types::candidates_t>(0);
        if (start_idx == end_idx - 1) {
          mask = (mask >> (num_bits - (graph_end - graph_start))) << (graph_start % num_bits);
        } else if (i == start_idx) {
          mask <<= (graph_start % num_bits);
        } else if (i == end_idx - 1) {
          mask >>= (num_bits - (graph_end % num_bits));
        }

        types::candidates_t candidates_block = candidates[source_node * single_node_size + i] & mask;
        uint32_t block_count = detail::popcount(candidates_block);
        if (count + block_count > idx) {
          while (candidates_block != 0) {
            uint32_t trailing_bits = detail::ctz(candidates_block);
            if (count == idx) { return i * num_bits + trailing_bits; }
            candidates_block ^= (static_cast<types::candidates_t>(1) << trailing_bits);
            ++count;
          }
        } else {
          count += block_count;
        }
      }
      return static_cast<types::node_t>(-1);
    }
  }; // struct CandidatesDevice

#ifndef SIGMO_BACKEND_CUDA
  Candidates(sycl::queue& queue, size_t source_nodes, size_t target_nodes)
      : queue(queue), candidates(source_nodes, target_nodes), host_candidates(source_nodes, target_nodes) {
    size_t alloc_size = candidates.getAllocationSize();
    candidates.candidates = sycl::malloc_device<types::candidates_t>(alloc_size, queue);
    size_t limit = 4194304;
    sycl::range<1> range(alloc_size < limit ? alloc_size : limit);

    queue
        .submit([&](sycl::handler& cgh) {
          cgh.parallel_for(range, [=, candidates = this->candidates](sycl::item<1> item) {
            for (size_t i = item.get_id(0); i < alloc_size; i += item.get_range(0)) candidates.candidates[i] = 0;
          });
        })
        .wait();
  }
#else
  Candidates(cuda_backend::CudaContext& context, size_t source_nodes, size_t target_nodes)
      : context(context), candidates(source_nodes, target_nodes), host_candidates(source_nodes, target_nodes) {
    size_t alloc_size = candidates.getAllocationSize();
    candidates.candidates = device::memory::malloc<types::candidates_t>(alloc_size, context);
    cuda_backend::memsetAsync(candidates.candidates, 0, sizeof(types::candidates_t) * alloc_size, context);
    context.synchronize();
  }
#endif

  ~Candidates() {
#ifndef SIGMO_BACKEND_CUDA
    sycl::free(candidates.candidates, queue);
#else
    device::memory::free(candidates.candidates, context);
#endif
    if (host_candidates.candidates != nullptr) delete[] host_candidates.candidates;
  }

  CandidatesDevice getHostCandidates() {
    if (device::memory::default_location == device::memory::MemoryScope::Host) { return candidates; }
    host_candidates.setDataCandidates(new types::candidates_t[candidates.source_nodes * candidates.single_node_size]);
#ifndef SIGMO_BACKEND_CUDA
    queue.copy(candidates.candidates, host_candidates.candidates, candidates.source_nodes * candidates.single_node_size).wait();
#else
    cuda_backend::memcpyD2HAsync(host_candidates.candidates, candidates.candidates,
                                 candidates.source_nodes * candidates.single_node_size, context);
    context.synchronize();
#endif
    return host_candidates;
  }

  size_t getCandidatesCount(types::node_t source_node) const { return candidates.getCandidatesCount(source_node); }
  size_t getCandidatesCount(types::node_t source_node, uint32_t graph_start, uint32_t graph_end) const {
    return candidates.getCandidatesCount(source_node, graph_start, graph_end);
  }
  size_t getAllocationSize() const { return candidates.getAllocationSize() * sizeof(types::candidates_t); }
  Candidates::CandidatesDevice getCandidatesDevice() const { return candidates; }

 private:
#ifndef SIGMO_BACKEND_CUDA
  sycl::queue& queue;
#else
  cuda_backend::CudaContext& context;
#endif
  CandidatesDevice candidates;
  CandidatesDevice host_candidates;

}; // class Candidates
} // namespace candidates
} // namespace sigmo
