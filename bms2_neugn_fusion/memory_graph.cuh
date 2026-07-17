#pragma once

// Internal implementation module for BMS2_neugn_fusion.
// Included by BMS2_neugn_fusion.cu inside namespace bms2_neugn.

struct DotSeparated : std::numpunct<char> {
 protected:
  char do_thousands_sep() const override { return '.'; }
  std::string do_grouping() const override { return "\3"; }
};

std::string formatNumber(size_t number) {
  std::stringstream ss;
  ss.imbue(std::locale(std::locale(), new DotSeparated));
  ss << number;
  return ss.str();
}

template <typename T>
class DeviceBuffer {
 public:
  DeviceBuffer() = default;
  explicit DeviceBuffer(size_t n) { resize(n); }
  ~DeviceBuffer() { reset(); }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  DeviceBuffer(DeviceBuffer&& other) noexcept : ptr_(other.ptr_), size_(other.size_) {
    other.ptr_ = nullptr;
    other.size_ = 0;
  }
  DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
    if (this != &other) {
      reset();
      ptr_ = other.ptr_;
      size_ = other.size_;
      other.ptr_ = nullptr;
      other.size_ = 0;
    }
    return *this;
  }

  void resize(size_t n) {
    if (n <= size_) return;
    reset();
    if (n > 0) CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&ptr_), n * sizeof(T)));
    size_ = n;
  }
  void reset() {
    if (ptr_) cudaFree(ptr_);
    ptr_ = nullptr;
    size_ = 0;
  }
  T* get() { return ptr_; }
  const T* get() const { return ptr_; }
  size_t size() const { return size_; }
  explicit operator bool() const { return ptr_ != nullptr; }

 private:
  T* ptr_ = nullptr;
  size_t size_ = 0;
};

struct DeviceGraphOwner {
  sigmo::DeviceBatchedCSRGraph graph{};
  DeviceBuffer<uint64_t> local_adjacency_masks;

  DeviceGraphOwner() = default;
  DeviceGraphOwner(const DeviceGraphOwner&) = delete;
  DeviceGraphOwner& operator=(const DeviceGraphOwner&) = delete;

  DeviceGraphOwner(DeviceGraphOwner&& other) noexcept
      : graph(other.graph),
        local_adjacency_masks(std::move(other.local_adjacency_masks)) {
    other.graph = {};
  }

  DeviceGraphOwner& operator=(DeviceGraphOwner&& other) noexcept {
    if (this != &other) {
      resetGraph();
      graph = other.graph;
      local_adjacency_masks = std::move(other.local_adjacency_masks);
      other.graph = {};
    }
    return *this;
  }

  ~DeviceGraphOwner() { resetGraph(); }

 private:
  void resetGraph() noexcept {
    if (graph.graph_offsets) (void)cudaFree(graph.graph_offsets);
    if (graph.row_offsets) (void)cudaFree(graph.row_offsets);
    if (graph.column_indices) (void)cudaFree(graph.column_indices);
    if (graph.node_labels) (void)cudaFree(graph.node_labels);
    if (graph.edge_labels) (void)cudaFree(graph.edge_labels);
    graph = {};
  }
};

template <typename T>
T* allocAndCopy(const std::vector<T>& host, sigmo::cuda_backend::CudaContext& context) {
  T* device_ptr = sigmo::cuda_backend::deviceMalloc<T>(host.empty() ? 1 : host.size());
  if (!host.empty()) {
    sigmo::cuda_backend::memcpyH2DAsync(device_ptr, host.data(), host.size(), context);
  } else {
    sigmo::cuda_backend::memsetAsync(device_ptr, 0, sizeof(T), context);
  }
  return device_ptr;
}

DeviceGraphOwner createDeviceCSRGraphCUDA(const std::vector<sigmo::CSRGraph>& graphs,
                                          sigmo::cuda_backend::CudaContext& context,
                                          bool build_local_adjacency) {
  size_t total_nodes = 0;
  size_t total_edges = 0;
  for (const auto& g : graphs) {
    total_nodes += g.getNumNodes();
    total_edges += g.getRowOffsets()[g.getNumNodes()];
    if (build_local_adjacency && g.getNumNodes() > kMaxDataGraphNodes) {
      throw std::runtime_error("BMS2_neugn requires every data graph to have at most 64 vertices");
    }
  }

  std::vector<sigmo::types::row_offset_t> graph_offsets(graphs.size() + 1, 0);
  std::vector<sigmo::types::row_offset_t> row_offsets(total_nodes + 1, 0);
  std::vector<sigmo::types::col_index_t> column_indices(total_edges, 0);
  std::vector<sigmo::types::label_t> node_labels(total_nodes, 0);
  std::vector<sigmo::types::label_t> edge_labels(total_edges, 0);
  std::vector<uint64_t> local_adj(build_local_adjacency ? total_nodes : 0, 0ull);

  size_t ro_offset = 0;
  size_t col_offset = 0;
  size_t node_offset = 0;

  for (size_t gid = 0; gid < graphs.size(); ++gid) {
    const auto& g = graphs[gid];
    const size_t n = g.getNumNodes();
    const size_t e = g.getRowOffsets()[n];
    graph_offsets[gid + 1] = static_cast<uint32_t>(graph_offsets[gid] + n);

    for (size_t j = 0; j < n + 1; ++j) {
      row_offsets[ro_offset + j] = static_cast<uint32_t>(g.getRowOffsets()[j] + col_offset);
    }
    for (size_t j = 0; j < e; ++j) {
      column_indices[col_offset + j] = static_cast<uint32_t>(g.getColumnIndices()[j] + node_offset);
      edge_labels[col_offset + j] = g.getEdgeLabels()[j];
    }
    for (size_t j = 0; j < n; ++j) {
      node_labels[node_offset + j] = g.getNodeLabels()[j];
      if (build_local_adjacency) {
        uint64_t mask = 0ull;
        for (uint32_t off = g.getRowOffsets()[j]; off < g.getRowOffsets()[j + 1]; ++off) {
          const uint32_t local_v = g.getColumnIndices()[off];
          if (local_v >= 64u) throw std::runtime_error("Local data vertex id exceeds 63");
          mask |= (1ull << local_v);
        }
        local_adj[node_offset + j] = mask;
      }
    }

    ro_offset += n;
    col_offset += e;
    node_offset += n;
  }

  DeviceGraphOwner out;
  out.graph.num_graphs = static_cast<uint32_t>(graphs.size());
  out.graph.total_nodes = total_nodes;
  out.graph.total_edges = total_edges;
  out.graph.graph_offsets = allocAndCopy(graph_offsets, context);
  out.graph.row_offsets = allocAndCopy(row_offsets, context);
  out.graph.column_indices = allocAndCopy(column_indices, context);
  out.graph.node_labels = allocAndCopy(node_labels, context);
  out.graph.edge_labels = allocAndCopy(edge_labels, context);
  if (build_local_adjacency) {
    out.local_adjacency_masks.resize(local_adj.size());
    CUDA_CHECK(cudaMemcpyAsync(out.local_adjacency_masks.get(), local_adj.data(),
                               local_adj.size() * sizeof(uint64_t), cudaMemcpyHostToDevice,
                               context.stream()));
  }
  context.synchronize();
  return out;
}

struct CandidatesInspector {
  std::vector<size_t> sizes;
  size_t total = 0;
  size_t avg = 0;
  size_t median = 0;
  size_t zero_count = 0;

  void add(size_t x) { sizes.push_back(x); }
  void finalize() {
    if (sizes.empty()) return;
    for (size_t x : sizes) {
      total += x;
      if (x == 0) ++zero_count;
    }
    avg = total / sizes.size();
    std::sort(sizes.begin(), sizes.end());
    median = sizes[sizes.size() / 2];
  }
};
