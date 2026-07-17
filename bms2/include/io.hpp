#pragma once

#include "graph.hpp"
#include "pool.hpp"
#include <cctype>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace sigmo {
namespace io {

namespace detail {

inline bool isGSpanLikeLine(const std::string& line) {
  size_t i = 0;
  while (i < line.size() && std::isspace(static_cast<unsigned char>(line[i]))) ++i;
  if (i >= line.size()) return false;
  const char c = line[i];
  return c == 't' || c == 'v' || c == 'e';
}

inline bool detectGSpanLikeFile(const std::string& filename) {
  std::ifstream file(filename);
  std::string line;
  while (std::getline(file, line)) {
    size_t i = 0;
    while (i < line.size() && std::isspace(static_cast<unsigned char>(line[i]))) ++i;
    if (i >= line.size()) continue;
    if (line[i] == '#') continue;
    return isGSpanLikeLine(line);
  }
  return false;
}

inline sigmo::CSRGraph buildCSRFromGSpan(
    const std::vector<types::label_t>& node_labels,
    const std::vector<std::tuple<types::node_t, types::node_t, types::label_t>>& edges) {
  std::vector<types::row_offset_t> row_offsets(node_labels.size() + 1, 0);
  std::vector<types::col_index_t> column_indices;
  std::vector<types::label_t> edge_labels;

  for (const auto& edge : edges) {
    row_offsets[std::get<0>(edge) + 1]++;
    row_offsets[std::get<1>(edge) + 1]++;
  }

  for (size_t i = 1; i < row_offsets.size(); ++i) row_offsets[i] += row_offsets[i - 1];

  column_indices.resize(row_offsets.back());
  edge_labels.resize(row_offsets.back());
  std::vector<size_t> current_pos(node_labels.size(), 0);

  for (const auto& edge : edges) {
    const auto a = std::get<0>(edge);
    const auto b = std::get<1>(edge);
    const auto l = std::get<2>(edge);

    column_indices[row_offsets[a] + current_pos[a]] = b;
    edge_labels[row_offsets[a] + current_pos[a]] = l;
    column_indices[row_offsets[b] + current_pos[b]] = a;
    edge_labels[row_offsets[b] + current_pos[b]] = l;
    current_pos[a]++;
    current_pos[b]++;
  }

  return sigmo::CSRGraph(row_offsets, column_indices, node_labels, edge_labels, node_labels.size());
}

inline std::vector<sigmo::CSRGraph> loadCSRGraphsFromGSpanFile(const std::string& filename) {
  std::ifstream file(filename);
  if (!file) {
    throw std::runtime_error("Failed to open file: " + filename);
  }

  std::vector<sigmo::CSRGraph> graphs;
  std::vector<types::label_t> node_labels;
  std::vector<std::tuple<types::node_t, types::node_t, types::label_t>> edges;

  auto flush_graph = [&]() {
    if (!node_labels.empty()) {
      graphs.push_back(buildCSRFromGSpan(node_labels, edges));
    }
    node_labels.clear();
    edges.clear();
  };

  std::string line;
  size_t line_no = 0;
  while (std::getline(file, line)) {
    ++line_no;

    if (line.empty()) continue;
    std::istringstream iss(line);
    std::string tag;
    iss >> tag;
    if (tag.empty() || tag[0] == '#') continue;

    if (tag == "t") {
      flush_graph();
      continue;
    }

    if (tag == "v") {
      size_t node_id;
      int label;
      if (!(iss >> node_id >> label)) {
        throw std::runtime_error("Invalid gSpan node line at " + filename + ":" + std::to_string(line_no));
      }
      if (node_labels.size() <= node_id) {
        node_labels.resize(node_id + 1, 0);
      }
      node_labels[node_id] = static_cast<types::label_t>(label);
      continue;
    }

    if (tag == "e") {
      size_t u;
      size_t v;
      int label = 0;
      if (!(iss >> u >> v)) {
        throw std::runtime_error("Invalid gSpan edge line at " + filename + ":" + std::to_string(line_no));
      }
      if (iss >> label) {
        // label provided
      }
      edges.emplace_back(static_cast<types::node_t>(u), static_cast<types::node_t>(v), static_cast<types::label_t>(label));
      continue;
    }
  }

  flush_graph();
  return graphs;
}

} // namespace detail

std::vector<sigmo::AMGraph> loadAMGraphsFromLines(const std::vector<std::string>& lines) {
  std::vector<sigmo::AMGraph> query_graphs;
  for (const auto& line : lines) {
    sigmo::IntermediateGraph intermediate_graph{line};
    query_graphs.push_back(intermediate_graph.toAMGraph());
  }
  return query_graphs;
}

std::vector<AMGraph> loadAMGraphsFromFile(const std::string& filename) {
  std::ifstream file(filename);
  std::string line;
  std::vector<sigmo::AMGraph> query_graphs;
  while (std::getline(file, line)) {
    sigmo::IntermediateGraph intermediate_graph{line};
    query_graphs.push_back(intermediate_graph.toAMGraph());
  }
  return query_graphs;
}

std::vector<sigmo::CSRGraph> loadCSRGraphsFromLines(const std::vector<std::string>& lines) {
  std::vector<sigmo::CSRGraph> data_graphs;
  for (const auto& line : lines) {
    sigmo::IntermediateGraph intermediate_graph{line};
    data_graphs.push_back(intermediate_graph.toCSRGraph());
  }
  return data_graphs;
}

std::vector<CSRGraph> loadCSRGraphsFromFile(const std::string& filename) {
  if (detail::detectGSpanLikeFile(filename)) {
    return detail::loadCSRGraphsFromGSpanFile(filename);
  }

  std::ifstream file(filename);
  if (!file) {
    throw std::runtime_error("Failed to open file: " + filename);
  }

  std::string line;
  std::vector<sigmo::CSRGraph> data_graphs;
  size_t line_no = 0;
  while (std::getline(file, line)) {
    ++line_no;
    if (line.empty()) continue;
    try {
      sigmo::IntermediateGraph intermediate_graph{line};
      data_graphs.push_back(intermediate_graph.toCSRGraph());
    } catch (const std::exception& e) {
      throw std::runtime_error(
          "Failed to parse graph at " + filename + ":" + std::to_string(line_no) + " (" + e.what() + ")");
    }
  }
  return data_graphs;
}

} // namespace io
} // namespace sigmo
