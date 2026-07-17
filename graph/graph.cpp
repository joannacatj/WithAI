#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <unordered_map>
#include <vector>

#include "graph/graph.h"

namespace {

void init_empty_graph(Graph& g) {
    g.vcount_ = 0u;
    g.ecount_ = 0u;
    g.vlabels_ = nullptr;
    g.raw_vlabels_ = nullptr;
    g.vdegs_ = nullptr;
    g.lcount_ = 0u;
    g.lfreq_max_ = 0u;
    g.deg_max_ = 0u;
    g.offsets_ = nullptr;
    g.neighbors_ = nullptr;
    g.vlabel_freq_.clear();
    g.elabel_freq_.clear();
}

uint32_t max_label_key_plus_one(const std::unordered_map<uint32_t, uint32_t>& freq) {
    if (freq.empty()) return 0u;
    return std::max_element(
        freq.begin(), freq.end(),
        [](const auto& a, const auto& b) { return a.first < b.first; }
    )->first + 1u;
}

uint32_t max_label_frequency(const std::unordered_map<uint32_t, uint32_t>& freq) {
    if (freq.empty()) return 0u;
    return std::max_element(
        freq.begin(), freq.end(),
        [](const auto& a, const auto& b) { return a.second < b.second; }
    )->second;
}

void add_edge_label_frequency(Graph& g, uint32_t from_id, uint32_t to_id) {
    const auto ft = std::make_pair(g.vlabels_[from_id], g.vlabels_[to_id]);
    const auto tf = std::make_pair(g.vlabels_[to_id], g.vlabels_[from_id]);
    if (g.elabel_freq_.find(ft) == g.elabel_freq_.end()) g.elabel_freq_[ft] = 0u;
    g.elabel_freq_[ft]++;
    if (g.elabel_freq_.find(tf) == g.elabel_freq_.end()) g.elabel_freq_[tf] = 0u;
    g.elabel_freq_[tf]++;
}

} // namespace

Graph::Graph(std::string path, std::unordered_map<uint32_t, uint32_t>& label_map)
: owns_vlabels_(true)
, owns_raw_vlabels_(true)
, owns_vdegs_(true)
, owns_offsets_(true)
, owns_neighbors_(true)
{
    init_empty_graph(*this);
    owns_vlabels_ = true;
    owns_raw_vlabels_ = true;
    owns_vdegs_ = true;
    owns_offsets_ = true;
    owns_neighbors_ = true;

    std::ifstream ifs(path);
    if (ifs.fail()) {
        std::cout << "File not exist!\n";
        exit(-1);
    }

    // true for the query graph, false for the data graph
    bool set_label_map = label_map.empty();

    char type;
    ifs >> type >> vcount_ >> ecount_;
    if (set_label_map && (vcount_ > MAX_VCOUNT || ecount_ > MAX_ECOUNT)) {
        std::cout << "The query graph should have at most " << MAX_VCOUNT
                  << " vertices and " << MAX_ECOUNT << " edges.\n";
        exit(-1);
    }

    vlabels_ = new uint32_t[vcount_];
    raw_vlabels_ = new uint32_t[vcount_];
    vdegs_ = new uint32_t[vcount_];
    offsets_ = new uint32_t[vcount_ + 1];
    offsets_[0] = 0u;
    neighbors_ = new uint32_t[ecount_ * 2 + 1];

    uint32_t* neighbors_offset = new uint32_t[vcount_]();

    while (ifs >> type) {
        if (type == 'v') {
            uint32_t vertex_id, degree;
            uint32_t label;
            ifs >> vertex_id >> label >> degree;
            const uint32_t raw_label = label;
            raw_vlabels_[vertex_id] = raw_label;
            if (set_label_map) {
                if (label_map.find(label) == label_map.end()) {
                    uint32_t label_map_size = label_map.size();
                    label_map[label] = label_map_size;
                }
                label = label_map.at(label);
            } else {
                if (label_map.find(label) == label_map.end()) {
                    label = label_map.size();
                } else {
                    label = label_map.at(label);
                }
            }

            vlabels_[vertex_id] = label;
            if (label < label_map.size()) {
                if (vlabel_freq_.find(label) == vlabel_freq_.end()) vlabel_freq_[label] = 0u;
                vlabel_freq_[label]++;
            }
            offsets_[vertex_id + 1] = offsets_[vertex_id] + degree;

            vdegs_[vertex_id] = degree;
            if (degree > deg_max_) deg_max_ = degree;
        } else {
            uint32_t from_id, to_id;
            ifs >> from_id >> to_id;

            uint32_t offset = offsets_[from_id] + neighbors_offset[from_id];
            neighbors_[offset] = to_id;

            offset = offsets_[to_id] + neighbors_offset[to_id];
            neighbors_[offset] = from_id;

            neighbors_offset[from_id]++;
            neighbors_offset[to_id]++;

            add_edge_label_frequency(*this, from_id, to_id);
        }
    }
    ifs.close();

    lcount_ = max_label_key_plus_one(vlabel_freq_);
    lfreq_max_ = max_label_frequency(vlabel_freq_);

    delete[] neighbors_offset;
}

Graph::Graph(std::string path)
: owns_vlabels_(true)
, owns_raw_vlabels_(true)
, owns_vdegs_(true)
, owns_offsets_(true)
, owns_neighbors_(true)
{
    init_empty_graph(*this);
    owns_vlabels_ = true;
    owns_raw_vlabels_ = true;
    owns_vdegs_ = true;
    owns_offsets_ = true;
    owns_neighbors_ = true;

    std::ifstream ifs(path);
    if (ifs.fail()) {
        std::cout << "File not exist!\n";
        exit(-1);
    }

    char type;
    ifs >> type >> vcount_ >> ecount_;

    vlabels_ = new uint32_t[vcount_];
    raw_vlabels_ = new uint32_t[vcount_];
    vdegs_ = new uint32_t[vcount_];
    offsets_ = new uint32_t[vcount_ + 1];
    offsets_[0] = 0u;
    neighbors_ = new uint32_t[ecount_ * 2 + 1];

    uint32_t* neighbors_offset = new uint32_t[vcount_]();

    while (ifs >> type) {
        if (type == 'v') {
            uint32_t vertex_id, degree, label;
            ifs >> vertex_id >> label >> degree;
            raw_vlabels_[vertex_id] = label;
            vlabels_[vertex_id] = label;
            if (vlabel_freq_.find(label) == vlabel_freq_.end()) vlabel_freq_[label] = 0u;
            vlabel_freq_[label]++;
            offsets_[vertex_id + 1] = offsets_[vertex_id] + degree;
            vdegs_[vertex_id] = degree;
            if (degree > deg_max_) deg_max_ = degree;
        } else {
            uint32_t from_id, to_id;
            ifs >> from_id >> to_id;

            uint32_t offset = offsets_[from_id] + neighbors_offset[from_id];
            neighbors_[offset] = to_id;

            offset = offsets_[to_id] + neighbors_offset[to_id];
            neighbors_[offset] = from_id;

            neighbors_offset[from_id]++;
            neighbors_offset[to_id]++;

            add_edge_label_frequency(*this, from_id, to_id);
        }
    }
    ifs.close();

    lcount_ = max_label_key_plus_one(vlabel_freq_);
    lfreq_max_ = max_label_frequency(vlabel_freq_);

    delete[] neighbors_offset;
}

Graph::Graph(const Graph& cached_data_graph, const std::unordered_map<uint32_t, uint32_t>& label_map)
: owns_vlabels_(true)
, owns_raw_vlabels_(false)
, owns_vdegs_(false)
, owns_offsets_(false)
, owns_neighbors_(false)
{
    init_empty_graph(*this);
    owns_vlabels_ = true;
    owns_raw_vlabels_ = false;
    owns_vdegs_ = false;
    owns_offsets_ = false;
    owns_neighbors_ = false;

    vcount_ = cached_data_graph.vcount_;
    ecount_ = cached_data_graph.ecount_;
    deg_max_ = cached_data_graph.deg_max_;

    vlabels_ = new uint32_t[vcount_];
    raw_vlabels_ = cached_data_graph.raw_vlabels_;
    vdegs_ = cached_data_graph.vdegs_;
    offsets_ = cached_data_graph.offsets_;
    neighbors_ = cached_data_graph.neighbors_;

    const uint32_t unknown_label = static_cast<uint32_t>(label_map.size());
    std::vector<uint32_t> label_counts(label_map.size(), 0u);
    for (uint32_t v = 0u; v < vcount_; ++v) {
        const uint32_t raw_label = raw_vlabels_[v];
        auto it = label_map.find(raw_label);
        const uint32_t compact_label = (it == label_map.end()) ? unknown_label : it->second;
        vlabels_[v] = compact_label;
        if (compact_label < label_map.size()) {
            ++label_counts[compact_label];
        }
    }
    for (uint32_t label = 0u; label < label_counts.size(); ++label) {
        if (label_counts[label] > 0u) vlabel_freq_[label] = label_counts[label];
    }

    // Keep data_graph.lcount_ query-local. The global NUM_LQ still comes from query_graph.
    lcount_ = static_cast<uint32_t>(label_map.size());
    lfreq_max_ = label_counts.empty() ? 0u : *std::max_element(label_counts.begin(), label_counts.end());

    // EGSM_fusion's realctx path only needs query-local vertex labels and
    // lfreq_max for NLF filtering.  Rebuilding edge-label frequencies would
    // scan the whole data graph once per query and is unused by downstream code.
}

Graph::~Graph()
{
    if (owns_vlabels_) delete[] vlabels_;
    if (owns_raw_vlabels_) delete[] raw_vlabels_;
    if (owns_vdegs_) delete[] vdegs_;
    if (owns_offsets_) delete[] offsets_;
    if (owns_neighbors_) delete[] neighbors_;
}


void GraphUtils::Set(const Graph& g)
{
    std::fill(eidx_, eidx_ + g.vcount_ * g.vcount_, UINT8_MAX);
    uint8_t edge_pos = 0u;

    for (uint32_t u = 0u; u < g.vcount_; u++)
    {
        for (uint32_t offset = g.offsets_[u]; offset < g.offsets_[u + 1]; offset ++)
        {
            const uint32_t u_other = g.neighbors_[offset];

            uint32_t key = u * (g.vcount_) + u_other;
            eidx_[key] = edge_pos;
            edge_pos++;
        }
    }

    for (uint32_t i = 0; i < g.vcount_; i++)
    {
        nbrbits_[i] = 0u;
        uint8_t *based = eidx_ + i * g.vcount_;
        for (uint32_t j = 0; j < g.vcount_; j++)
        {
            if (based[j] != UINT8_MAX)
            {
                nbrbits_[i] |= (QUERY_MASK_BIT(j));
            }
        }
    }
}
