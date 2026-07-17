#include <algorithm>
#include <cstdint>
#include <fstream>
#include <unordered_map>

#include "utils/cuda_helpers.h"
#include "graph/graph.h"
#include "graph/graph_gpu.h"


GraphGPU::GraphGPU(const Graph& g)
: vlabels_(nullptr)
, offsets_(nullptr)
, neighbors_(nullptr)
, owns_vlabels_(true)
, owns_offsets_(true)
, owns_neighbors_(true)
{
    try {
        cudaErrorThrow(cudaMalloc(&vlabels_, sizeof(uint32_t) * g.vcount_));
        cudaErrorThrow(cudaMalloc(&offsets_, sizeof(uint32_t) * (g.vcount_ + 1)));
        cudaErrorThrow(cudaMalloc(&neighbors_, sizeof(uint32_t) * (g.ecount_ * 2 + 1)));
        cudaErrorThrow(cudaMemcpy(vlabels_, g.vlabels_, sizeof(uint32_t) * g.vcount_, cudaMemcpyHostToDevice));
        cudaErrorThrow(cudaMemcpy(offsets_, g.offsets_, sizeof(uint32_t) * (g.vcount_ + 1), cudaMemcpyHostToDevice));
        cudaErrorThrow(cudaMemcpy(neighbors_, g.neighbors_, sizeof(uint32_t) * (g.ecount_ * 2 + 1), cudaMemcpyHostToDevice));
    } catch (...) {
        Deallocate();
        cudaClearLastErrorQuietly();
        throw;
    }
}

GraphGPU::GraphGPU(const Graph& g, const GraphGPU& cached_data_gpu)
: vlabels_(nullptr)
, offsets_(cached_data_gpu.offsets_)
, neighbors_(cached_data_gpu.neighbors_)
, owns_vlabels_(true)
, owns_offsets_(false)
, owns_neighbors_(false)
{
    try {
        cudaErrorThrow(cudaMalloc(&vlabels_, sizeof(uint32_t) * g.vcount_));
        cudaErrorThrow(cudaMemcpy(vlabels_, g.vlabels_, sizeof(uint32_t) * g.vcount_, cudaMemcpyHostToDevice));
    } catch (...) {
        Deallocate();
        cudaClearLastErrorQuietly();
        throw;
    }
}


void GraphGPU::Deallocate()
{
    if (owns_vlabels_) cudaFreeQuietlyTyped(vlabels_);
    if (owns_offsets_) cudaFreeQuietlyTyped(offsets_);
    if (owns_neighbors_) cudaFreeQuietlyTyped(neighbors_);
    vlabels_ = nullptr;
    offsets_ = nullptr;
    neighbors_ = nullptr;
    owns_vlabels_ = true;
    owns_offsets_ = true;
    owns_neighbors_ = true;
}
