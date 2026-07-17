#ifndef GRAPH_GRAPH_H
#define GRAPH_GRAPH_H

#include <cstdint>
#include <string>
#include <unordered_map>

// for pair hash function
#include "utils/config.h"
#include "utils/nucleus/nd.h"


class Graph
{
public:
    uint32_t vcount_;
    uint32_t ecount_;

    // vlabels_ are EGSM-local compact label ids used by existing filtering/join code.
    // raw_vlabels_ preserve labels exactly as read from the .graph file; NeuGN uses
    // these raw labels to map into the training/export value2id label vocabulary.
    uint32_t *vlabels_;
    uint32_t *raw_vlabels_;
    uint32_t *vdegs_;
    uint32_t lcount_;
    uint32_t lfreq_max_;
    uint32_t deg_max_;

    uint32_t *offsets_;
    uint32_t *neighbors_;

    std::unordered_map<uint32_t, uint32_t> vlabel_freq_;
    std::unordered_map<std::pair<uint32_t, uint32_t>, uint32_t> elabel_freq_;
public:
    Graph(std::string path, std::unordered_map<uint32_t, uint32_t>& label_map);

    // Load a data graph once without query-local label remapping.
    // This object is used as an immutable host-side cache for multi-query runs.
    explicit Graph(std::string path);

    // Build a query-local remapped data graph from a cached raw data graph.
    // The large immutable arrays (raw labels, degrees, offsets, neighbors) are shared;
    // only vlabels_ is rebuilt for the current query's compact label ids.
    Graph(const Graph& cached_data_graph, const std::unordered_map<uint32_t, uint32_t>& label_map);

    Graph(const Graph&) = delete;
    Graph& operator=(const Graph&) = delete;
    ~Graph();

private:
    bool owns_vlabels_;
    bool owns_raw_vlabels_;
    bool owns_vdegs_;
    bool owns_offsets_;
    bool owns_neighbors_;
};



class GraphUtils
{
public:
    uint8_t eidx_[MAX_VCOUNT * MAX_VCOUNT];
    query_mask_t nbrbits_[MAX_VCOUNT];
public:
    void Set(const Graph& g);
};


#endif //GRAPH_GRAPH_H
