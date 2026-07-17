#include "neugn/neugn_input_builder.hpp"

#include <algorithm>
#include <climits>
#include <cstdlib>
#include <functional>
#include <limits>
#include <queue>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

#include "neugn/neug_model.hpp"
#include "utils/cuda_helpers.h"

namespace {

struct QuerySequenceTemplate {
    std::vector<int> query_path;        // Euler-guided query node sequence, length = token_len - 1, padded by -1.
    std::vector<int> node2sub;          // query node id -> cyclic node-position id.
    int valid_token_len = 0;            // [Cls] token + valid Euler sequence length.
};

struct QueryStaticDeviceCache {
    const Graph* query = nullptr;
    const NeuGNCudaModel* model = nullptr;
    int query_vertex_count = 0;
    int directed_query_edge_count = 0;
    int edge_stride = 0;
    int token_len = 0;
    int subnode_vocab_size = 0;
    int position_vocab_size = 0;
    int label_vocab_size = 0;
    int node_pos_offset = 0;

    std::vector<int> h_query_path;
    std::vector<int> h_node2sub;
    std::vector<int64_t> h_edge_src;
    std::vector<int64_t> h_edge_dst;
    std::vector<int64_t> h_feat_id;

    int64_t *d_query_edge_src = nullptr;
    int64_t *d_query_edge_dst = nullptr;
    int64_t *d_query_feat_id = nullptr;
    int *d_node2sub = nullptr;
    int *d_query_path = nullptr;

    ~QueryStaticDeviceCache() { reset(); }

    void reset() {
        if (d_query_edge_src) cudaFree(d_query_edge_src);
        if (d_query_edge_dst) cudaFree(d_query_edge_dst);
        if (d_query_feat_id) cudaFree(d_query_feat_id);
        if (d_node2sub) cudaFree(d_node2sub);
        if (d_query_path) cudaFree(d_query_path);
        d_query_edge_src = nullptr;
        d_query_edge_dst = nullptr;
        d_query_feat_id = nullptr;
        d_node2sub = nullptr;
        d_query_path = nullptr;
        h_query_path.clear();
        h_node2sub.clear();
        h_edge_src.clear();
        h_edge_dst.clear();
        h_feat_id.clear();
    }

    bool matches(
        const Graph& q,
        const NeuGNCudaModel& m,
        int subnode_vocab,
        int position_vocab,
        int label_vocab,
        int node_offset) const {
        return query == &q &&
               model == &m &&
               query_vertex_count == static_cast<int>(q.vcount_) &&
               directed_query_edge_count == static_cast<int>(q.ecount_) &&
               subnode_vocab_size == subnode_vocab &&
               position_vocab_size == position_vocab &&
               label_vocab_size == label_vocab &&
               node_pos_offset == node_offset &&
               d_query_edge_src != nullptr &&
               d_query_edge_dst != nullptr &&
               d_query_feat_id != nullptr &&
               d_node2sub != nullptr;
    }

    void rebuild(
        const HashedTrieManager& manager,
        NeuGNCudaModel& m,
        int subnode_vocab,
        int position_vocab,
        int label_vocab,
        int node_offset);
};

QueryStaticDeviceCache& query_static_cache() {
    static QueryStaticDeviceCache cache;
    return cache;
}

int positive_mod(int x, int m) {
    if (m <= 0) return 0;
    int r = x % m;
    return r < 0 ? r + m : r;
}

int env_int_or_default(const char* name, int default_value) {
    const char* value = std::getenv(name);
    if (!value || !*value) return default_value;
    char* end = nullptr;
    long parsed = std::strtol(value, &end, 10);
    if (end == value) return default_value;
    if (parsed < static_cast<long>(std::numeric_limits<int>::min())) return std::numeric_limits<int>::min();
    if (parsed > static_cast<long>(std::numeric_limits<int>::max())) return std::numeric_limits<int>::max();
    return static_cast<int>(parsed);
}

std::vector<std::pair<int, int>> collect_undirected_edges(const Graph& query) {
    std::vector<std::pair<int, int>> edges;
    std::vector<std::vector<unsigned char>> seen(query.vcount_, std::vector<unsigned char>(query.vcount_, 0));

    for (uint32_t u = 0; u < query.vcount_; ++u) {
        for (uint32_t off = query.offsets_[u]; off < query.offsets_[u + 1]; ++off) {
            uint32_t v = query.neighbors_[off];
            if (v >= query.vcount_ || u == v) continue;
            uint32_t a = std::min(u, v);
            uint32_t b = std::max(u, v);
            if (!seen[a][b]) {
                seen[a][b] = 1;
                edges.emplace_back(static_cast<int>(a), static_cast<int>(b));
            }
        }
    }
    return edges;
}

void add_multiedge(
    std::vector<std::vector<std::pair<int, int>>>& adj,
    int& edge_id,
    int u,
    int v) {
    adj[u].push_back({v, edge_id});
    adj[v].push_back({u, edge_id});
    ++edge_id;
}

std::vector<int> reconstruct_shortest_path(
    int src,
    int dst,
    const std::vector<std::vector<int>>& parent) {
    if (src == dst) return {src};
    if (src < 0 || dst < 0 || src >= static_cast<int>(parent.size()) || dst >= static_cast<int>(parent.size())) return {};
    if (parent[src][dst] < 0) return {};

    std::vector<int> path;
    int cur = dst;
    path.push_back(cur);
    while (cur != src) {
        cur = parent[src][cur];
        if (cur < 0) return {};
        path.push_back(cur);
    }
    std::reverse(path.begin(), path.end());
    return path;
}

static const int MATCH_INF = std::numeric_limits<int>::max() / 4;

static void build_min_weight_matching_dp_for_odd_vertices(
    const std::vector<int>& odd_vertices,
    const std::vector<std::vector<int>>& dist,
    std::vector<int>& dp,
    std::vector<std::pair<int, int>>& choice) {
    const int odd_count = static_cast<int>(odd_vertices.size());
    const int full_states = 1 << odd_count;

    dp.assign(full_states, MATCH_INF);
    choice.assign(full_states, {-1, -1});
    dp[0] = 0;

    std::vector<int> odd_dist(odd_count * odd_count, MATCH_INF);
    for (int i = 0; i < odd_count; ++i) {
        int a = odd_vertices[i];
        for (int j = 0; j < odd_count; ++j) {
            int b = odd_vertices[j];
            odd_dist[i * odd_count + j] = dist[a][b];
        }
    }

    for (int mask = 1; mask < full_states; ++mask) {
        int first = -1;
        for (int i = 0; i < odd_count; ++i) {
            if (mask & (1 << i)) {
                first = i;
                break;
            }
        }
        if (first < 0) continue;

        int without_first = mask ^ (1 << first);
        for (int j = first + 1; j < odd_count; ++j) {
            if (!(without_first & (1 << j))) continue;

            int rest = without_first ^ (1 << j);
            if (dp[rest] >= MATCH_INF) continue;

            int d = odd_dist[first * odd_count + j];
            if (d >= MATCH_INF) continue;

            int cand = dp[rest] + d;
            if (cand < dp[mask]) {
                dp[mask] = cand;
                choice[mask] = {first, j};
            }
        }
    }
}

static std::vector<std::pair<int, int>> reconstruct_matching_from_choice(
    const std::vector<int>& odd_vertices,
    int active_mask,
    const std::vector<std::pair<int, int>>& choice) {
    std::vector<std::pair<int, int>> pairs;

    int mask = active_mask;
    while (mask) {
        auto [i, j] = choice[mask];
        if (i < 0 || j < 0) {
            pairs.clear();
            return pairs;
        }

        pairs.emplace_back(odd_vertices[i], odd_vertices[j]);
        mask ^= (1 << i);
        mask ^= (1 << j);
    }

    return pairs;
}

std::vector<std::pair<int, int>> min_weight_matching_on_odd_subset(
    const std::vector<int>& odd_vertices,
    int active_mask,
    const std::vector<std::vector<int>>& dist) {
    if (active_mask == 0) return {};

    std::vector<int> dp;
    std::vector<std::pair<int, int>> choice;

    build_min_weight_matching_dp_for_odd_vertices(
        odd_vertices,
        dist,
        dp,
        choice
    );

    if (active_mask < 0 || active_mask >= static_cast<int>(dp.size())) {
        return {};
    }

    if (dp[active_mask] >= MATCH_INF) {
        return {};
    }

    return reconstruct_matching_from_choice(
        odd_vertices,
        active_mask,
        choice
    );
}

std::vector<std::pair<int, int>> choose_edges_to_duplicate_for_semieulerian_path(
    const std::vector<int>& odd_vertices,
    const std::vector<std::vector<int>>& dist) {
    const int odd_count = static_cast<int>(odd_vertices.size());
    if (odd_count <= 2) return {};

    const int full_mask = (1 << odd_count) - 1;

    std::vector<int> dp;
    std::vector<std::pair<int, int>> choice;

    build_min_weight_matching_dp_for_odd_vertices(
        odd_vertices,
        dist,
        dp,
        choice
    );

    int best_cost = MATCH_INF;
    int best_active_mask = 0;

    // Keep exactly two odd vertices as the endpoints of the semi-Eulerian path.
    // Match all remaining odd vertices with minimum total duplicated shortest-path length.
    for (int leave_i = 0; leave_i < odd_count; ++leave_i) {
        for (int leave_j = leave_i + 1; leave_j < odd_count; ++leave_j) {
            int active_mask = full_mask ^ (1 << leave_i) ^ (1 << leave_j);
            int cost = dp[active_mask];

            if (cost < best_cost) {
                best_cost = cost;
                best_active_mask = active_mask;
            }
        }
    }

    if (best_cost >= MATCH_INF) {
        return {};
    }

    return reconstruct_matching_from_choice(
        odd_vertices,
        best_active_mask,
        choice
    );
}

std::vector<int> build_semieulerian_query_path(const Graph& query) {
    const int n = static_cast<int>(query.vcount_);
    if (n <= 0) return {};
    if (n == 1) return {0};

    std::vector<std::pair<int, int>> base_edges = collect_undirected_edges(query);
    if (base_edges.empty()) {
        std::vector<int> path;
        path.reserve(n);
        for (int u = 0; u < n; ++u) path.push_back(u);
        return path;
    }

    std::vector<int> degree(n, 0);
    for (const auto& e : base_edges) {
        ++degree[e.first];
        ++degree[e.second];
    }

    std::vector<std::vector<int>> simple_adj(n);
    for (int u = 0; u < n; ++u) {
        simple_adj[u].reserve(degree[u]);
    }

    for (const auto& e : base_edges) {
        simple_adj[e.first].push_back(e.second);
        simple_adj[e.second].push_back(e.first);
    }

    std::vector<int> odd_vertices;
    odd_vertices.reserve(n);
    for (int u = 0; u < n; ++u) {
        if (degree[u] & 1) odd_vertices.push_back(u);
    }

    std::vector<std::vector<int>> dist;
    std::vector<std::vector<int>> parent;
    std::vector<std::pair<int, int>> duplicate_pairs;

    if (odd_vertices.size() > 2) {
        dist.assign(n, std::vector<int>(n, MATCH_INF));
        parent.assign(n, std::vector<int>(n, -1));

        std::vector<int> queue_buf(n);

        for (int s : odd_vertices) {
            int head = 0;
            int tail = 0;

            dist[s][s] = 0;
            parent[s][s] = s;
            queue_buf[tail++] = s;

            while (head < tail) {
                int u = queue_buf[head++];
                int next_dist = dist[s][u] + 1;

                for (int v : simple_adj[u]) {
                    if (dist[s][v] != MATCH_INF) continue;

                    dist[s][v] = next_dist;
                    parent[s][v] = u;
                    queue_buf[tail++] = v;
                }
            }
        }

        duplicate_pairs = choose_edges_to_duplicate_for_semieulerian_path(
            odd_vertices,
            dist
        );
    }

    std::vector<std::vector<std::pair<int, int>>> multi_adj(n);
    for (int u = 0; u < n; ++u) {
        multi_adj[u].reserve(degree[u] + 2);
    }

    int edge_id = 0;
    for (const auto& e : base_edges) {
        add_multiedge(multi_adj, edge_id, e.first, e.second);
    }

    for (const auto& p : duplicate_pairs) {
        std::vector<int> shortest_path = reconstruct_shortest_path(
            p.first,
            p.second,
            parent
        );

        for (size_t i = 1; i < shortest_path.size(); ++i) {
            add_multiedge(
                multi_adj,
                edge_id,
                shortest_path[i - 1],
                shortest_path[i]
            );
        }
    }

    std::vector<int> final_degree(n, 0);
    for (int u = 0; u < n; ++u) {
        final_degree[u] = static_cast<int>(multi_adj[u].size());
    }

    std::vector<int> final_odd;
    final_odd.reserve(n);
    for (int u = 0; u < n; ++u) {
        if (final_degree[u] & 1) final_odd.push_back(u);
    }

    int start = 0;
    if (!final_odd.empty()) {
        start = final_odd.front();
    } else {
        for (int u = 0; u < n; ++u) {
            if (!multi_adj[u].empty()) {
                start = u;
                break;
            }
        }
    }

    std::vector<unsigned char> used(edge_id, 0);
    std::vector<int> cursor(n, 0);
    std::vector<int> stack;
    std::vector<int> trail;

    stack.reserve(edge_id + 1);
    trail.reserve(edge_id + 1);

    stack.push_back(start);

    while (!stack.empty()) {
        int u = stack.back();

        while (cursor[u] < static_cast<int>(multi_adj[u].size()) &&
               used[multi_adj[u][cursor[u]].second]) {
            ++cursor[u];
        }

        if (cursor[u] == static_cast<int>(multi_adj[u].size())) {
            trail.push_back(u);
            stack.pop_back();
        } else {
            auto [v, id] = multi_adj[u][cursor[u]];
            used[id] = 1;
            stack.push_back(v);
        }
    }

    std::reverse(trail.begin(), trail.end());

    // The query should be connected, but keep every query vertex addressable in the token sequence
    // when the input graph is degenerate or disconnected.
    std::vector<unsigned char> appeared(n, 0);
    for (int u : trail) {
        if (u >= 0 && u < n) appeared[u] = 1;
    }

    for (int u = 0; u < n; ++u) {
        if (!appeared[u]) trail.push_back(u);
    }

    return trail;
}

QuerySequenceTemplate build_query_sequence_template(
    const Graph& query,
    int subnode_vocab_size,
    int position_vocab_size) {
    if (subnode_vocab_size > 0 && subnode_vocab_size < static_cast<int>(query.vcount_)) {
        throw std::runtime_error("NeuGN input sanity check failed: subnode_vocab_size < query_vertex_count");
    }

    QuerySequenceTemplate tmpl;
    std::vector<int> euler_path = build_semieulerian_query_path(query);

    // token 0 is the anchor [Cls] token. Runtime token_len is now derived from the
    // current query sequence rather than from export-time fixture metadata.
    const int token_len = 1 + static_cast<int>(euler_path.size());
    if (position_vocab_size > 0 && token_len + 1 > position_vocab_size) {
        throw std::runtime_error(
            "NeuGN input sanity check failed: runtime token_len + graph token exceeds decoder.pos_embeddings.pe");
    }

    const int path_capacity = token_len - 1;
    tmpl.query_path.assign(path_capacity, -1);
    for (size_t i = 0; i < euler_path.size(); ++i) tmpl.query_path[i] = euler_path[i];
    tmpl.valid_token_len = token_len;

    const int effective_subnode_vocab = subnode_vocab_size > 0 ? subnode_vocab_size : std::max(static_cast<int>(query.vcount_), 1);
    const int offset = positive_mod(env_int_or_default("NEUGN_NODE_POS_OFFSET", 0), effective_subnode_vocab);

    tmpl.node2sub.assign(query.vcount_, 0);
    std::vector<unsigned char> assigned(query.vcount_, 0);
    int rank = 0;

    // Assign node-position ids by first appearance in the Euler-guided query sequence, then apply
    // deterministic cyclic re-indexing. This matches the paper's node-position sequence semantics:
    // every occurrence of the same query node receives the same cyclic node-position id.
    for (int u : euler_path) {
        if (u < 0 || u >= static_cast<int>(query.vcount_) || assigned[u]) continue;
        tmpl.node2sub[u] = positive_mod(rank + offset, effective_subnode_vocab);
        assigned[u] = 1;
        ++rank;
    }
    for (uint32_t u = 0; u < query.vcount_; ++u) {
        if (assigned[u]) continue;
        tmpl.node2sub[u] = positive_mod(rank + offset, effective_subnode_vocab);
        assigned[u] = 1;
        ++rank;
    }

    return tmpl;
}

void QueryStaticDeviceCache::rebuild(
    const HashedTrieManager& manager,
    NeuGNCudaModel& m,
    int subnode_vocab,
    int position_vocab,
    int label_vocab,
    int node_offset) {
    reset();

    const Graph& q = manager.query_;
    query = &q;
    model = &m;
    query_vertex_count = static_cast<int>(q.vcount_);
    directed_query_edge_count = static_cast<int>(q.ecount_);
    edge_stride = directed_query_edge_count + query_vertex_count;
    subnode_vocab_size = subnode_vocab;
    position_vocab_size = position_vocab;
    label_vocab_size = label_vocab;
    node_pos_offset = node_offset;

    QuerySequenceTemplate tmpl = build_query_sequence_template(q, subnode_vocab, position_vocab);
    h_query_path = std::move(tmpl.query_path);
    h_node2sub = std::move(tmpl.node2sub);
    token_len = tmpl.valid_token_len;

    h_edge_src.resize(edge_stride);
    h_edge_dst.resize(edge_stride);
    int idx = 0;
    // Preserve the original NeuGN input-builder semantics: q.ecount_ is the
    // number of non-self-loop edges passed to prepare_runtime_shape(), and the
    // legacy kernel filled exactly that many edge slots by scanning the query
    // adjacency in CSR order. Graph::neighbors_ stores both directions, so do
    // not materialize the full offsets_[vcount_] adjacency here; that would
    // write past edge_stride and corrupt the host heap for undirected queries.
    for (uint32_t u = 0; u < q.vcount_ && idx < directed_query_edge_count; ++u) {
        for (uint32_t off = q.offsets_[u]; off < q.offsets_[u + 1] && idx < directed_query_edge_count; ++off) {
            h_edge_src[idx] = static_cast<int64_t>(u);
            h_edge_dst[idx] = static_cast<int64_t>(q.neighbors_[off]);
            ++idx;
        }
    }
    if (idx != directed_query_edge_count) {
        throw std::runtime_error("NeuGN input sanity check failed: query CSR has fewer edges than q.ecount_");
    }
    for (int u = 0; u < query_vertex_count; ++u) {
        h_edge_src[idx] = static_cast<int64_t>(u);
        h_edge_dst[idx] = static_cast<int64_t>(u);
        ++idx;
    }

    h_feat_id.resize(query_vertex_count);
    for (int i = 0; i < query_vertex_count; ++i) {
        const uint32_t raw_label = q.raw_vlabels_ ? q.raw_vlabels_[i] : q.vlabels_[i];
        const uint32_t mapped = m.map_raw_label_to_encoder_id(raw_label, q.vlabels_[i]);
        if (static_cast<int>(mapped) >= label_vocab) {
            throw std::runtime_error("NeuGN input sanity check failed: query node label id >= graph_value_num");
        }
        h_feat_id[i] = static_cast<int64_t>(mapped);
    }

    if (edge_stride > 0) {
        cudaErrorCheck(cudaMalloc(&d_query_edge_src, static_cast<size_t>(edge_stride) * sizeof(int64_t)));
        cudaErrorCheck(cudaMalloc(&d_query_edge_dst, static_cast<size_t>(edge_stride) * sizeof(int64_t)));
        cudaErrorCheck(cudaMemcpy(d_query_edge_src, h_edge_src.data(), static_cast<size_t>(edge_stride) * sizeof(int64_t), cudaMemcpyHostToDevice));
        cudaErrorCheck(cudaMemcpy(d_query_edge_dst, h_edge_dst.data(), static_cast<size_t>(edge_stride) * sizeof(int64_t), cudaMemcpyHostToDevice));
    }
    if (query_vertex_count > 0) {
        cudaErrorCheck(cudaMalloc(&d_query_feat_id, static_cast<size_t>(query_vertex_count) * sizeof(int64_t)));
        cudaErrorCheck(cudaMemcpy(d_query_feat_id, h_feat_id.data(), static_cast<size_t>(query_vertex_count) * sizeof(int64_t), cudaMemcpyHostToDevice));

        cudaErrorCheck(cudaMalloc(&d_node2sub, h_node2sub.size() * sizeof(int)));
        cudaErrorCheck(cudaMemcpy(d_node2sub, h_node2sub.data(), h_node2sub.size() * sizeof(int), cudaMemcpyHostToDevice));
    }
    if (!h_query_path.empty()) {
        cudaErrorCheck(cudaMalloc(&d_query_path, h_query_path.size() * sizeof(int)));
        cudaErrorCheck(cudaMemcpy(d_query_path, h_query_path.data(), h_query_path.size() * sizeof(int), cudaMemcpyHostToDevice));
    }
}

}  // namespace

NeuGNBatchInputs::~NeuGNBatchInputs() { reset(); }

NeuGNBatchInputs::NeuGNBatchInputs(NeuGNBatchInputs&& o) noexcept { *this = std::move(o); }

NeuGNBatchInputs& NeuGNBatchInputs::operator=(NeuGNBatchInputs&& o) noexcept {
    if (this != &o) {
        reset();
        d_edge_src = o.d_edge_src; o.d_edge_src = nullptr;
        d_edge_dst = o.d_edge_dst; o.d_edge_dst = nullptr;
        d_feat_id = o.d_feat_id; o.d_feat_id = nullptr;
        d_tokens = o.d_tokens; o.d_tokens = nullptr;
        d_subnode = o.d_subnode; o.d_subnode = nullptr;
        edge_stride = o.edge_stride;
        feature_stride = o.feature_stride;
        token_len = o.token_len;
        subnode_stride = o.subnode_stride;
        batch_size = o.batch_size;
        token_capacity = o.token_capacity; o.token_capacity = 0;
        subnode_capacity = o.subnode_capacity; o.subnode_capacity = 0;
        graph_inputs_are_query_static = o.graph_inputs_are_query_static;
        edge_counts = std::move(o.edge_counts);
        token_mask_len = std::move(o.token_mask_len);
    }
    return *this;
}

void NeuGNBatchInputs::reset() {
    if (!graph_inputs_are_query_static) {
        if (d_edge_src) cudaFree(d_edge_src);
        if (d_edge_dst) cudaFree(d_edge_dst);
        if (d_feat_id) cudaFree(d_feat_id);
    }
    if (d_tokens) cudaFree(d_tokens);
    if (d_subnode) cudaFree(d_subnode);
    d_edge_src = d_edge_dst = d_feat_id = d_tokens = d_subnode = nullptr;
    token_capacity = 0;
    subnode_capacity = 0;
    graph_inputs_are_query_static = false;
}

__device__ uint8_t neugn_select_qnode(uint8_t mapped_depth, Plan plan, InitialOrder initial_order) {
    if (mapped_depth < MAX_VCOUNT && initial_order.u[mapped_depth] != UINT8_MAX) return initial_order.u[mapped_depth];
    query_mask_t mapped = 0u;
    for (uint8_t i = 0; i < mapped_depth && i < MAX_VCOUNT; ++i) {
        if (initial_order.u[i] != UINT8_MAX) mapped |= QUERY_MASK_BIT(initial_order.u[i]);
    }
    for (uint8_t g = 0; g < plan.mask_size_; ++g) {
        query_mask_t m = plan.masks_[g] & ~mapped;
        if (m) return (uint8_t)(__ffs((int)m) - 1);
    }
    return 0;
}

__global__ void build_neugn_batch_inputs_kernel(
    PoolElem res,
    unsigned long long res_size,
    uint8_t mapped_depth,
    Plan plan,
    InitialOrder initial_order,
    int query_vertex_count,
    int data_graph_vertex_count,
    int token_len,
    const int *node2sub,
    const int *query_path,
    int64_t *tokens,
    int64_t *subnode) {
    unsigned long long row = blockIdx.x;
    int tid = threadIdx.x;
    if (row >= res_size) return;

    uint8_t qnode = neugn_select_qnode(mapped_depth, plan, initial_order);
    const int64_t padding_id = data_graph_vertex_count;
    const int64_t sos_id = padding_id + 1;
    for (int i = tid; i < token_len; i += blockDim.x) {
        // token 0 is the anchor [Cls] token for the current query node.
        // token 1..token_len-1 follow the precomputed Euler-guided query node sequence.
        int pn = (i == 0) ? qnode : query_path[i - 1];
        subnode[row * token_len + i] = (pn >= 0 && pn < query_vertex_count) ? node2sub[pn] : 0;

        int64_t tok = padding_id;
        if (i == 0 || pn == qnode) {
            tok = sos_id;
        } else if (pn >= 0 && pn < query_vertex_count) {
            for (uint8_t d = 0; d < mapped_depth; ++d) {
                if (initial_order.u[d] == pn) {
                    tok = C_MEMPOOL.array_[(res + row * mapped_depth + plan.res_pos[pn]) % C_MEMPOOL.capability_];
                }
            }
        }
        tokens[row * token_len + i] = tok;
    }
}

static void check_field(bool ok, const std::string& field) {
    if (!ok) throw std::runtime_error("NeuGN input sanity check failed: " + field);
}

void build_neugn_batch_inputs_reuse(
    const HashedTrieManager& manager,
    const Plan& plan,
    const InitialOrder& initial_order,
    PoolElem res,
    unsigned long long res_size,
    uint8_t mapped_depth,
    NeuGNCudaModel& model,
    int data_graph_vertex_count,
    NeuGNBatchInputs& out,
    cudaStream_t stream,
    bool synchronize_after_build) {
    const int expected_token_vocab_size = data_graph_vertex_count + 2;
    check_field(model.vocab_size() == expected_token_vocab_size, "vocab_size != data_graph_vertex_count + 2");
    check_field(model.token_vocab_size() >= expected_token_vocab_size, "token_vocab_size < data_graph_vertex_count + 2");
    check_field(res_size <= static_cast<unsigned long long>(INT32_MAX), "batch_size too large");

    const int subnode_vocab = model.subnode_vocab_size();
    const int position_vocab = model.position_vocab_size();
    const int label_vocab = model.encoder_label_vocab_size();
    check_field(label_vocab > 0, "encoder.value_embedding.weight missing");
    check_field(model.graph_value_num() == label_vocab, "graph_value_num != encoder.value_embedding rows");

    const int effective_subnode_vocab = subnode_vocab > 0 ? subnode_vocab : std::max(static_cast<int>(manager.query_.vcount_), 1);
    const int node_offset = positive_mod(env_int_or_default("NEUGN_NODE_POS_OFFSET", 0), effective_subnode_vocab);

    QueryStaticDeviceCache& cache = query_static_cache();
    if (!cache.matches(manager.query_, model, subnode_vocab, position_vocab, label_vocab, node_offset)) {
        cache.rebuild(manager, model, subnode_vocab, position_vocab, label_vocab, node_offset);
    }

    const int runtime_num_nodes = cache.query_vertex_count;
    const int runtime_edge_stride = cache.edge_stride;
    const int runtime_token_len = cache.token_len;
    model.prepare_runtime_shape(runtime_num_nodes, runtime_token_len, static_cast<int>(manager.query_.ecount_));

    out.batch_size = static_cast<int>(res_size);
    out.edge_stride = runtime_edge_stride;
    out.feature_stride = runtime_num_nodes;
    out.token_len = runtime_token_len;
    out.subnode_stride = runtime_token_len;
    out.graph_inputs_are_query_static = true;

    out.edge_counts.assign(out.batch_size, runtime_edge_stride);
    out.token_mask_len.assign(out.batch_size, runtime_token_len);

    out.d_edge_src = cache.d_query_edge_src;
    out.d_edge_dst = cache.d_query_edge_dst;
    out.d_feat_id = cache.d_query_feat_id;

    const size_t token_elems = static_cast<size_t>(out.batch_size) * out.token_len;
    const size_t subnode_elems = static_cast<size_t>(out.batch_size) * out.subnode_stride;
    if (out.d_tokens == nullptr || out.token_capacity < token_elems) {
        if (out.d_tokens) cudaErrorCheck(cudaFree(out.d_tokens));
        cudaErrorCheck(cudaMalloc(&out.d_tokens, token_elems * sizeof(int64_t)));
        out.token_capacity = token_elems;
    }
    if (out.d_subnode == nullptr || out.subnode_capacity < subnode_elems) {
        if (out.d_subnode) cudaErrorCheck(cudaFree(out.d_subnode));
        cudaErrorCheck(cudaMalloc(&out.d_subnode, subnode_elems * sizeof(int64_t)));
        out.subnode_capacity = subnode_elems;
    }

    build_neugn_batch_inputs_kernel<<<out.batch_size, 128, 0, stream>>>(
        res, res_size, mapped_depth, plan, initial_order,
        runtime_num_nodes, data_graph_vertex_count, out.token_len,
        cache.d_node2sub, cache.d_query_path,
        out.d_tokens, out.d_subnode);
    cudaErrorCheck(cudaGetLastError());
    if (synchronize_after_build) {
        cudaErrorCheck(cudaStreamSynchronize(stream));
    }
}

NeuGNBatchInputs build_neugn_batch_inputs(
    const HashedTrieManager& manager,
    const Plan& plan,
    const InitialOrder& initial_order,
    PoolElem res,
    unsigned long long res_size,
    uint8_t mapped_depth,
    NeuGNCudaModel& model,
    int data_graph_vertex_count,
    cudaStream_t stream,
    bool synchronize_after_build) {
    NeuGNBatchInputs out;
    build_neugn_batch_inputs_reuse(
        manager, plan, initial_order, res, res_size, mapped_depth,
        model, data_graph_vertex_count, out, stream, synchronize_after_build);
    return out;
}
