#ifndef GRAPH_GRAPH_GPU_H
#define GRAPH_GRAPH_GPU_H

#include <cstdint>
#include <string>
#include <unordered_map>

// for pair hash function
#include "utils/config.h"
#include "utils/nucleus/nd.h"

class Graph;

class GraphGPU
{
public:
    uint32_t *vlabels_;
    uint32_t *offsets_;
    uint32_t *neighbors_;

    bool owns_vlabels_;
    bool owns_offsets_;
    bool owns_neighbors_;
public:
    GraphGPU(const Graph& g);

    // Reuse cached device-side structure arrays for a query-local remapped data graph.
    // Only vlabels_ is copied per query; offsets_ and neighbors_ are shared globally.
    GraphGPU(const Graph& g, const GraphGPU& cached_data_gpu);


    void Deallocate();
};


#endif //GRAPH_GRAPH_GPU_H
