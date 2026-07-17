#pragma once

#include <cstdint>
#include <stdexcept>

#ifdef SIGMO_BACKEND_CUDA
#include "cuda_runtime_abstraction.hpp"
#else
#include <sycl/sycl.hpp>
#endif

namespace sigmo {

enum class CandidatesDomain { Query, Data };
namespace device {

static struct DeviceOptions {
  size_t join_work_group_size = 128;
  size_t filter_work_group_size = 512;

} deviceOptions;

#ifndef SIGMO_BACKEND_CUDA
inline size_t getDeviceMemorySize(sycl::queue& queue) {
  return queue.get_info<sycl::info::queue::device>().get_info<sycl::info::device::global_mem_size>();
}

inline size_t getPreferredWorkGroupSize(sycl::queue& queue) { return queue.get_device().get_info<sycl::info::device::max_work_group_size>(); }
#else
inline size_t getDeviceMemorySize(const cuda_backend::CudaContext& context) {
  return cuda_backend::getDeviceMemorySize(context.deviceId());
}

inline size_t getPreferredWorkGroupSize(const cuda_backend::CudaContext& context) {
  return static_cast<size_t>(cuda_backend::getPreferredWorkGroupSize(context.deviceId()));
}
#endif

namespace kernels {

class PrefixSumKernel;
class GenerateQuerySignaturesKernel;
class RefineQuerySignaturesKernel;
class GenerateDataSignaturesKernel;
class RefineDataSignaturesKernel;

class GenerateCSRPathSignaturesKernel;
class GenerateCSRCycleSignaturesKernel;
class GenerateCSRStructureSignaturesKernel;
template<CandidatesDomain D>
class RefineCandidatesByPathKernel;
template<CandidatesDomain D>
class RefineCandidatesByCycleKernel;

template<CandidatesDomain D>
class FilterCandidatesKernel;
class FilterCandidatesKernel_v2;
template<CandidatesDomain D>
class RefineCandidatesKernel;
class RefineCandidatesKernel_v2;
class RefineCandidatesKernel_v3;
class JoinCandidatesKernel;
class JoinWildcardCandidatesKernel;
class JoinCandidates2Kernel;
class JoinCandidates3Kernel;
class JoinCandidates4Kernel;
class JoinCandidates5Kernel;
class JoinPartialCandidatesKernel;
class JoinPartialCandidates2Kernel;
class JoinWithPartialMatchesKernel;
class JoinWithPartialMatchesKernel_v2;
class JoinWithPartialMatchesKernel_v3;
} // namespace kernels

namespace memory {

enum class MemoryScope {
  Device,
  Host,
  Shared,
};

#if SIGMO_ALLOCATION == 0
constexpr MemoryScope default_location = MemoryScope::Host;
#elif SIGMO_ALLOCATION == 1
constexpr MemoryScope default_location = MemoryScope::Device;
#elif SIGMO_ALLOCATION == 2
constexpr MemoryScope default_location = MemoryScope::Shared;
#else
#error "Invalid GRAPH_LOCATION value. Must be 0 (host), 1 (device), or 2 (shared)."
#endif

template<typename T>
#ifndef SIGMO_BACKEND_CUDA
inline T* malloc(size_t count, sycl::queue& queue, MemoryScope scope = default_location) {
  if (scope == MemoryScope::Device) {
    return sycl::malloc_device<T>(count, queue);
  } else if (scope == MemoryScope::Host) {
    return sycl::malloc_host<T>(count, queue);
  } else if (scope == MemoryScope::Shared) {
    return sycl::malloc_shared<T>(count, queue);
  }
  throw std::runtime_error("Invalid memory scope");
}
#else
inline T* malloc(size_t count, const cuda_backend::CudaContext&, MemoryScope scope = default_location) {
  if (scope == MemoryScope::Device) {
    return cuda_backend::deviceMalloc<T>(count, cuda_backend::MemoryScope::Device);
  }
  if (scope == MemoryScope::Host) {
    return cuda_backend::deviceMalloc<T>(count, cuda_backend::MemoryScope::HostPinned);
  }
  if (scope == MemoryScope::Shared) {
    return cuda_backend::deviceMalloc<T>(count, cuda_backend::MemoryScope::Managed);
  }
  throw std::runtime_error("Invalid memory scope");
}
#endif

template<typename T>
#ifndef SIGMO_BACKEND_CUDA
inline void free(T* ptr, sycl::queue& queue, MemoryScope scope = default_location) {
  (void)scope;
  sycl::free(ptr, queue);
}
#else
inline void free(T* ptr, const cuda_backend::CudaContext&, MemoryScope scope = default_location) {
  if (scope == MemoryScope::Device) {
    cuda_backend::deviceFree(ptr, cuda_backend::MemoryScope::Device);
    return;
  }
  if (scope == MemoryScope::Host) {
    cuda_backend::deviceFree(ptr, cuda_backend::MemoryScope::HostPinned);
    return;
  }
  if (scope == MemoryScope::Shared) {
    cuda_backend::deviceFree(ptr, cuda_backend::MemoryScope::Managed);
    return;
  }
  throw std::runtime_error("Invalid memory scope");
}
#endif

} // namespace memory

} // namespace device
} // namespace sigmo