#pragma once

#if defined(SIGMO_BACKEND_CUDA) || defined(SIGMO_BACKEND_HIP)

#if defined(SIGMO_BACKEND_HIP)
#include <hip/hip_runtime.h>
using cudaError_t = hipError_t;
using cudaStream_t = hipStream_t;
using cudaDeviceProp = hipDeviceProp_t;
constexpr auto cudaSuccess = hipSuccess;
constexpr auto cudaMemcpyHostToDevice = hipMemcpyHostToDevice;
constexpr auto cudaMemcpyDeviceToHost = hipMemcpyDeviceToHost;
constexpr auto cudaMemcpyDeviceToDevice = hipMemcpyDeviceToDevice;
#define cudaGetErrorString hipGetErrorString
#define cudaSetDevice hipSetDevice
#define cudaStreamCreate hipStreamCreate
#define cudaStreamDestroy hipStreamDestroy
#define cudaStreamSynchronize hipStreamSynchronize
#define cudaMalloc hipMalloc
#define cudaMallocHost hipHostMalloc
#define cudaMallocManaged hipMallocManaged
#define cudaFree hipFree
#define cudaFreeHost hipHostFree
#define cudaMemcpyAsync hipMemcpyAsync
#define cudaMemsetAsync hipMemsetAsync
#define cudaGetDeviceProperties hipGetDeviceProperties
#define cudaGetLastError hipGetLastError

#ifndef __shfl_sync
#define __shfl_sync(mask, var, lane) __shfl((var), (lane))
#endif
#ifndef __shfl_down_sync
#define __shfl_down_sync(mask, var, delta) __shfl_down((var), (delta))
#endif
#ifndef __any_sync
#define __any_sync(mask, pred) __any((pred))
#endif
#endif

#if defined(SIGMO_BACKEND_CUDA) && !defined(SIGMO_BACKEND_HIP)
#include <cuda_runtime.h>
#endif

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace sigmo::cuda_backend {

inline void checkCuda(cudaError_t status, const char* expr, const char* file, int line) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string("CUDA error at ") + file + ":" + std::to_string(line) + " for " + expr + ": " +
                             cudaGetErrorString(status));
  }
}

#define CUDA_CHECK(expr) ::sigmo::cuda_backend::checkCuda((expr), #expr, __FILE__, __LINE__)

class CudaContext {
 public:
  explicit CudaContext(int device_id = 0) : device_id_(device_id), stream_(nullptr) {
    CUDA_CHECK(cudaSetDevice(device_id_));
    CUDA_CHECK(cudaStreamCreate(&stream_));
  }

  ~CudaContext() {
    if (stream_ != nullptr) {
      (void)cudaStreamDestroy(stream_);
    }
  }

  CudaContext(const CudaContext&) = delete;
  CudaContext& operator=(const CudaContext&) = delete;

  CudaContext(CudaContext&& other) noexcept : device_id_(other.device_id_), stream_(other.stream_) { other.stream_ = nullptr; }

  CudaContext& operator=(CudaContext&& other) noexcept {
    if (this != &other) {
      if (stream_ != nullptr) {
        (void)cudaStreamDestroy(stream_);
      }
      device_id_ = other.device_id_;
      stream_ = other.stream_;
      other.stream_ = nullptr;
    }
    return *this;
  }

  cudaStream_t stream() const { return stream_; }
  int deviceId() const { return device_id_; }

  void synchronize() const { CUDA_CHECK(cudaStreamSynchronize(stream_)); }

 private:
  int device_id_;
  cudaStream_t stream_;
};

enum class MemoryScope {
  Device,
  HostPinned,
  Managed,
};

template<typename T>
inline T* deviceMalloc(std::size_t count, MemoryScope scope = MemoryScope::Device) {
  T* ptr = nullptr;
  if (scope == MemoryScope::Device) {
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&ptr), sizeof(T) * count));
  } else if (scope == MemoryScope::HostPinned) {
    CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&ptr), sizeof(T) * count));
  } else {
    CUDA_CHECK(cudaMallocManaged(reinterpret_cast<void**>(&ptr), sizeof(T) * count));
  }
  return ptr;
}

inline void deviceFree(void* ptr, MemoryScope scope = MemoryScope::Device) {
  if (ptr == nullptr) {
    return;
  }
  if (scope == MemoryScope::HostPinned) {
    CUDA_CHECK(cudaFreeHost(ptr));
  } else {
    CUDA_CHECK(cudaFree(ptr));
  }
}

template<typename T>
inline void memcpyH2DAsync(T* dst, const T* src, std::size_t count, const CudaContext& ctx) {
  CUDA_CHECK(cudaMemcpyAsync(dst, src, sizeof(T) * count, cudaMemcpyHostToDevice, ctx.stream()));
}

template<typename T>
inline void memcpyD2HAsync(T* dst, const T* src, std::size_t count, const CudaContext& ctx) {
  CUDA_CHECK(cudaMemcpyAsync(dst, src, sizeof(T) * count, cudaMemcpyDeviceToHost, ctx.stream()));
}

template<typename T>
inline void memcpyD2DAsync(T* dst, const T* src, std::size_t count, const CudaContext& ctx) {
  CUDA_CHECK(cudaMemcpyAsync(dst, src, sizeof(T) * count, cudaMemcpyDeviceToDevice, ctx.stream()));
}

inline void memsetAsync(void* ptr, int value, std::size_t bytes, const CudaContext& ctx) {
  CUDA_CHECK(cudaMemsetAsync(ptr, value, bytes, ctx.stream()));
}

inline std::size_t getDeviceMemorySize(int device_id = 0) {
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, device_id));
  return static_cast<std::size_t>(prop.totalGlobalMem);
}

inline int getPreferredWorkGroupSize(int device_id = 0) {
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, device_id));
  return prop.maxThreadsPerBlock;
}

} // namespace sigmo::cuda_backend

#endif // SIGMO_BACKEND_CUDA || SIGMO_BACKEND_HIP
