#pragma once

// Internal implementation module for BMS2_neugn_fusion.
// Included by BMS2_neugn_fusion.cu inside namespace bms2_neugn.

unsigned long long exclusiveScanCounts(
    DeviceBuffer<unsigned long long>& counts,
    DeviceBuffer<unsigned long long>& offsets,
    DeviceBuffer<unsigned char>& scan_temp,
    size_t n,
    cudaStream_t stream) {
  if (n == 0) return 0ull;
  offsets.resize(n + 1);
  size_t temp_bytes = 0;
  CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, temp_bytes,
                                           counts.get(), offsets.get(), n, stream));
  scan_temp.resize(temp_bytes);
  CUDA_CHECK(cub::DeviceScan::ExclusiveSum(scan_temp.get(), temp_bytes,
                                           counts.get(), offsets.get(), n, stream));
  unsigned long long last_count = 0ull;
  unsigned long long last_offset = 0ull;
  CUDA_CHECK(cudaMemcpyAsync(&last_count, counts.get() + (n - 1), sizeof(last_count),
                             cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaMemcpyAsync(&last_offset, offsets.get() + (n - 1), sizeof(last_offset),
                             cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  const unsigned long long total = last_offset + last_count;
  setLastOffsetKernel<<<1, 1, 0, stream>>>(offsets.get(), n, total);
  CUDA_CHECK(cudaGetLastError());
  return total;
}

int positiveMod(int x, int m) {
  if (m <= 0) return 0;
  const int r = x % m;
  return r < 0 ? r + m : r;
}

int envIntOrDefault(const char* name, int default_value) {
  const char* value = std::getenv(name);
  if (!value || !*value) return default_value;
  char* end = nullptr;
  long parsed = std::strtol(value, &end, 10);
  if (end == value) return default_value;
  if (parsed < std::numeric_limits<int>::min()) return std::numeric_limits<int>::min();
  if (parsed > std::numeric_limits<int>::max()) return std::numeric_limits<int>::max();
  return static_cast<int>(parsed);
}

std::vector<std::pair<int, int>> collectUndirectedEdges(const sigmo::CSRGraph& query) {
  const int n = static_cast<int>(query.getNumNodes());
  std::vector<std::pair<int, int>> edges;
  std::vector<std::vector<unsigned char>> seen(n, std::vector<unsigned char>(n, 0));
  for (int u = 0; u < n; ++u) {
    for (uint32_t off = query.getRowOffsets()[u]; off < query.getRowOffsets()[u + 1]; ++off) {
      const int v = static_cast<int>(query.getColumnIndices()[off]);
      if (u == v || v < 0 || v >= n) continue;
      const int a = std::min(u, v);
      const int b = std::max(u, v);
      if (!seen[a][b]) {
        seen[a][b] = 1;
        edges.emplace_back(a, b);
      }
    }
  }
  return edges;
}

void addMultiEdge(std::vector<std::vector<std::pair<int, int>>>& adj,
                  int& edge_id, int u, int v) {
  adj[u].push_back({v, edge_id});
  adj[v].push_back({u, edge_id});
  ++edge_id;
}

constexpr int kMatchInf = std::numeric_limits<int>::max() / 4;

void buildMatchingDP(const std::vector<int>& odd_vertices,
                     const std::vector<std::vector<int>>& dist,
                     std::vector<int>& dp,
                     std::vector<std::pair<int, int>>& choice) {
  const int odd_count = static_cast<int>(odd_vertices.size());
  if (odd_count >= 25) {
    throw std::runtime_error("Query has too many odd-degree vertices for the existing NeuGN Euler tokenizer");
  }
  const int states = 1 << odd_count;
  dp.assign(states, kMatchInf);
  choice.assign(states, {-1, -1});
  dp[0] = 0;
  std::vector<int> odd_dist(odd_count * odd_count, kMatchInf);
  for (int i = 0; i < odd_count; ++i) {
    for (int j = 0; j < odd_count; ++j) {
      odd_dist[i * odd_count + j] = dist[odd_vertices[i]][odd_vertices[j]];
    }
  }
  for (int mask = 1; mask < states; ++mask) {
    int first = -1;
    for (int i = 0; i < odd_count; ++i) {
      if (mask & (1 << i)) {
        first = i;
        break;
      }
    }
    if (first < 0) continue;
    const int without_first = mask ^ (1 << first);
    for (int j = first + 1; j < odd_count; ++j) {
      if (!(without_first & (1 << j))) continue;
      const int rest = without_first ^ (1 << j);
      if (dp[rest] >= kMatchInf) continue;
      const int d = odd_dist[first * odd_count + j];
      if (d >= kMatchInf) continue;
      const int cand = dp[rest] + d;
      if (cand < dp[mask]) {
        dp[mask] = cand;
        choice[mask] = {first, j};
      }
    }
  }
}

std::vector<std::pair<int, int>> reconstructMatching(
    const std::vector<int>& odd_vertices,
    int mask,
    const std::vector<std::pair<int, int>>& choice) {
  std::vector<std::pair<int, int>> result;
  while (mask) {
    const auto [i, j] = choice[mask];
    if (i < 0 || j < 0) return {};
    result.emplace_back(odd_vertices[i], odd_vertices[j]);
    mask ^= (1 << i);
    mask ^= (1 << j);
  }
  return result;
}

std::vector<int> reconstructShortestPath(int src, int dst,
                                         const std::vector<std::vector<int>>& parent) {
  if (src == dst) return {src};
  if (parent[src][dst] < 0) return {};
  std::vector<int> path{dst};
  int cur = dst;
  while (cur != src) {
    cur = parent[src][cur];
    if (cur < 0) return {};
    path.push_back(cur);
  }
  std::reverse(path.begin(), path.end());
  return path;
}

std::vector<int> buildSemiEulerianQueryPath(const sigmo::CSRGraph& query) {
  const int n = static_cast<int>(query.getNumNodes());
  if (n <= 0) return {};
  if (n == 1) return {0};
  const auto base_edges = collectUndirectedEdges(query);
  if (base_edges.empty()) {
    std::vector<int> path(n);
    std::iota(path.begin(), path.end(), 0);
    return path;
  }

  std::vector<int> degree(n, 0);
  std::vector<std::vector<int>> simple_adj(n);
  for (const auto& [u, v] : base_edges) {
    ++degree[u];
    ++degree[v];
    simple_adj[u].push_back(v);
    simple_adj[v].push_back(u);
  }
  std::vector<int> odd;
  for (int u = 0; u < n; ++u) if (degree[u] & 1) odd.push_back(u);

  std::vector<std::vector<int>> dist;
  std::vector<std::vector<int>> parent;
  std::vector<std::pair<int, int>> duplicate_pairs;
  if (odd.size() > 2) {
    dist.assign(n, std::vector<int>(n, kMatchInf));
    parent.assign(n, std::vector<int>(n, -1));
    std::vector<int> qbuf(n);
    for (int s : odd) {
      int head = 0, tail = 0;
      dist[s][s] = 0;
      parent[s][s] = s;
      qbuf[tail++] = s;
      while (head < tail) {
        const int u = qbuf[head++];
        for (int v : simple_adj[u]) {
          if (dist[s][v] != kMatchInf) continue;
          dist[s][v] = dist[s][u] + 1;
          parent[s][v] = u;
          qbuf[tail++] = v;
        }
      }
    }

    std::vector<int> dp;
    std::vector<std::pair<int, int>> choice;
    buildMatchingDP(odd, dist, dp, choice);
    const int full = (1 << static_cast<int>(odd.size())) - 1;
    int best_cost = kMatchInf;
    int best_mask = 0;
    for (int i = 0; i < static_cast<int>(odd.size()); ++i) {
      for (int j = i + 1; j < static_cast<int>(odd.size()); ++j) {
        const int active = full ^ (1 << i) ^ (1 << j);
        if (dp[active] < best_cost) {
          best_cost = dp[active];
          best_mask = active;
        }
      }
    }
    if (best_cost < kMatchInf) duplicate_pairs = reconstructMatching(odd, best_mask, choice);
  }

  std::vector<std::vector<std::pair<int, int>>> multi_adj(n);
  int edge_id = 0;
  for (const auto& [u, v] : base_edges) addMultiEdge(multi_adj, edge_id, u, v);
  for (const auto& [u, v] : duplicate_pairs) {
    const auto path = reconstructShortestPath(u, v, parent);
    for (size_t i = 1; i < path.size(); ++i) addMultiEdge(multi_adj, edge_id, path[i - 1], path[i]);
  }

  std::vector<int> final_odd;
  for (int u = 0; u < n; ++u) if (multi_adj[u].size() & 1u) final_odd.push_back(u);
  int start = final_odd.empty() ? 0 : final_odd.front();
  if (final_odd.empty()) {
    for (int u = 0; u < n; ++u) if (!multi_adj[u].empty()) { start = u; break; }
  }

  std::vector<unsigned char> used(edge_id, 0);
  std::vector<int> cursor(n, 0), stack{start}, trail;
  while (!stack.empty()) {
    const int u = stack.back();
    while (cursor[u] < static_cast<int>(multi_adj[u].size()) &&
           used[multi_adj[u][cursor[u]].second]) ++cursor[u];
    if (cursor[u] == static_cast<int>(multi_adj[u].size())) {
      trail.push_back(u);
      stack.pop_back();
    } else {
      const auto [v, id] = multi_adj[u][cursor[u]];
      used[id] = 1;
      stack.push_back(v);
    }
  }
  std::reverse(trail.begin(), trail.end());
  std::vector<unsigned char> appeared(n, 0);
  for (int u : trail) if (u >= 0 && u < n) appeared[u] = 1;
  for (int u = 0; u < n; ++u) if (!appeared[u]) trail.push_back(u);
  return trail;
}
