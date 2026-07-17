#include "neug_model.hpp"
#include "fusion/fusion_linear_lowp.h"
#include <stdexcept>
#include <algorithm>
#include <fstream>
#include <sstream>
#include <iostream>
#include <cstdlib>
#include <string>
#include <cstdio>
#include <cmath>
#include <limits>
#include <numeric>
#include <utility>


namespace {
    void check_cuda(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
    void check_cublas(cublasStatus_t s) { if (s != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cuBLAS Error"); }

    bool env_flag_enabled(const char* name) {
        const char* value = std::getenv(name);
        return value && *value && std::string(value) != "0" && std::string(value) != "false" && std::string(value) != "FALSE";
    }

    int env_int_or_default(const char* name, int default_value) {
        const char* value = std::getenv(name);
        if (value == nullptr || *value == '\0') return default_value;
        char* end = nullptr;
        long parsed = std::strtol(value, &end, 10);
        if (end == value) return default_value;
        parsed = std::max<long>(1, std::min<long>(parsed, 1 << 20));
        return static_cast<int>(parsed);
    }

    bool env_flag_disabled(const char* name) {
        const char* value = std::getenv(name);
        return value && (std::string(value) == "0" ||
                         std::string(value) == "false" ||
                         std::string(value) == "FALSE" ||
                         std::string(value) == "off" ||
                         std::string(value) == "OFF");
    }

    bool should_try_fused_encoder_cache(
        bool use_cublas,
        int num_nodes,
        int edge_count_with_self_loops,
        int enc_in_dim,
        int dim,
        int encoder_layers)
    {
        // Explicit switches:
        //   NEUGN_FUSED_ENCODER=0       -> always use the old multi-kernel path
        //   NEUGN_FUSED_ENCODER_FORCE=1 -> try fused even if the heuristic would skip it
        if (env_flag_disabled("NEUGN_FUSED_ENCODER")) return false;
        if (env_flag_enabled("NEUGN_FUSED_ENCODER_FORCE")) return true;

        // The fused kernel is intended for the static query encoder in the --no-cublas
        // path. If cuBLAS is enabled, the old path may use vendor GEMMs for encoder
        // linear layers and should remain the default.
        if (use_cublas) return false;
        if (encoder_layers <= 0 || encoder_layers > NEUGN_MAX_LAYERS) return false;
        if (num_nodes <= 0 || edge_count_with_self_loops <= 0 || enc_in_dim <= 0 || dim <= 0) return false;

        // Query graphs in this code path are small; keep the fused scalar-linear
        // implementation on that regime. Larger cases fall back to the existing
        // tiled/Tensor-Core linear path to avoid regressions.
        const long long first_linear = static_cast<long long>(num_nodes) * enc_in_dim * dim;
        const long long rest_linear = static_cast<long long>(std::max(0, encoder_layers - 1)) *
                                      num_nodes * dim * dim;
        const long long aggregate = static_cast<long long>(encoder_layers) *
                                    edge_count_with_self_loops * std::max(enc_in_dim, dim);
        const long long work = first_linear + rest_linear + aggregate;

        const long long max_work = static_cast<long long>(env_int_or_default("NEUGN_FUSED_ENCODER_MAX_MOPS", 96)) *
                                   1000ll * 1000ll;
        return num_nodes <= 128 && dim <= 1024 && enc_in_dim <= 1024 && work <= max_work;
    }

    std::vector<float> concat_weights(const std::vector<float>& a, const std::vector<float>& b) {
        std::vector<float> out;
        out.reserve(a.size() + b.size());
        out.insert(out.end(), a.begin(), a.end());
        out.insert(out.end(), b.begin(), b.end());
        return out;
    }

    std::vector<float> concat_weights(const std::vector<float>& a, const std::vector<float>& b, const std::vector<float>& c) {
        std::vector<float> out;
        out.reserve(a.size() + b.size() + c.size());
        out.insert(out.end(), a.begin(), a.end());
        out.insert(out.end(), b.begin(), b.end());
        out.insert(out.end(), c.begin(), c.end());
        return out;
    }

    int default_lowp_storage_kind() {
        // Fixed default path: native BF16 storage-lowp inference.
        return 2;
    }


    bool precision_compare_enabled() {
        return env_flag_enabled("NEUGN_COMPARE_TF32_BF16") || env_flag_enabled("NEUGN_PRECISION_COMPARE");
    }

    int precision_compare_topk() {
        return env_int_or_default("NEUGN_COMPARE_TOPK", 5);
    }

    bool precision_compare_verbose() {
        return env_flag_enabled("NEUGN_COMPARE_VERBOSE");
    }

    struct PrecisionCompareSummary {
        bool registered = false;
        unsigned long long batches = 0;
        unsigned long long candidates = 0;
        unsigned long long finite = 0;
        unsigned long long rows = 0;
        unsigned long long top1_match = 0;
        double sum_abs = 0.0;
        double sum_sq = 0.0;
        double sum_rel = 0.0;
        double max_abs = 0.0;
        double sum_bf16 = 0.0;
        double sum_tf32 = 0.0;
        double sum_bf16_sq = 0.0;
        double sum_tf32_sq = 0.0;
        double sum_cross = 0.0;
        double topk_overlap_sum = 0.0;
        int topk = 5;
    };

    PrecisionCompareSummary& precision_compare_summary() {
        static PrecisionCompareSummary s;
        return s;
    }

    void print_precision_compare_summary() {
        auto& s = precision_compare_summary();
        if (s.batches == 0 || s.finite == 0) return;
        const double n = static_cast<double>(s.finite);
        const double mean_b = s.sum_bf16 / n;
        const double mean_t = s.sum_tf32 / n;
        const double var_b = std::max(0.0, s.sum_bf16_sq / n - mean_b * mean_b);
        const double var_t = std::max(0.0, s.sum_tf32_sq / n - mean_t * mean_t);
        const double cov = s.sum_cross / n - mean_b * mean_t;
        const double pearson = (var_b > 0.0 && var_t > 0.0) ? cov / std::sqrt(var_b * var_t) : 0.0;
        const double mean_abs = s.sum_abs / n;
        const double rmse = std::sqrt(s.sum_sq / n);
        const double mean_rel = s.sum_rel / n;
        const double top1 = s.rows ? static_cast<double>(s.top1_match) / static_cast<double>(s.rows) : 0.0;
        const double topk = s.rows ? s.topk_overlap_sum / static_cast<double>(s.rows) : 0.0;
        std::cout << "\n[NeuGN Precision Compare Summary: BF16 vs TF32 candidate scores]\n"
                  << "  batches: " << s.batches << "\n"
                  << "  candidates: " << s.candidates << " (finite: " << s.finite << ")\n"
                  << "  rows: " << s.rows << "\n"
                  << "  mean_abs_error: " << mean_abs << "\n"
                  << "  rmse: " << rmse << "\n"
                  << "  max_abs_error: " << s.max_abs << "\n"
                  << "  mean_relative_error: " << mean_rel << "\n"
                  << "  pearson: " << pearson << "\n"
                  << "  row_top1_agreement: " << top1 << "\n"
                  << "  row_top" << s.topk << "_overlap: " << topk << "\n";
    }

    void register_precision_compare_summary_once() {
        auto& s = precision_compare_summary();
        if (!s.registered) {
            std::atexit(print_precision_compare_summary);
            s.registered = true;
        }
    }

    std::vector<int> topk_indices_for_segment(
        const std::vector<float>& values,
        size_t begin,
        size_t end,
        int k)
    {
        const size_t n = end > begin ? end - begin : 0;
        if (n == 0 || k <= 0) return {};
        k = std::min<int>(k, static_cast<int>(n));
        std::vector<int> ids(static_cast<size_t>(n));
        std::iota(ids.begin(), ids.end(), 0);
        std::partial_sort(ids.begin(), ids.begin() + k, ids.end(), [&](int a, int b) {
            return values[begin + static_cast<size_t>(a)] > values[begin + static_cast<size_t>(b)];
        });
        ids.resize(static_cast<size_t>(k));
        return ids;
    }

    int topk_intersection_count(std::vector<int> a, std::vector<int> b) {
        std::sort(a.begin(), a.end());
        std::sort(b.begin(), b.end());
        int count = 0;
        size_t i = 0, j = 0;
        while (i < a.size() && j < b.size()) {
            if (a[i] == b[j]) { ++count; ++i; ++j; }
            else if (a[i] < b[j]) ++i;
            else ++j;
        }
        return count;
    }

}

NeuGNCudaModel::~NeuGNCudaModel() { clear_cuda(); }

void NeuGNCudaModel::clear_precomputed_decoder_graph() {
    if (precomputed_decoder_graph_.exec) {
        cudaGraphExecDestroy(precomputed_decoder_graph_.exec);
        precomputed_decoder_graph_.exec = nullptr;
    }
    if (precomputed_decoder_graph_.graph) {
        cudaGraphDestroy(precomputed_decoder_graph_.graph);
        precomputed_decoder_graph_.graph = nullptr;
    }
    precomputed_decoder_graph_ = PrecomputedDecoderGraphCache{};
}

void NeuGNCudaModel::free_runtime_work_buffers() {
    clear_precomputed_decoder_graph();
    auto free_p = [](void*& p) { if (p) cudaFree(p); p = nullptr; };
    free_p((void*&)d_src_); free_p((void*&)d_dst_); free_p((void*&)d_feat_id_); free_p((void*&)d_tokens_); free_p((void*&)d_subnode_);
    free_p((void*&)d_deg_); free_p((void*&)d_h_); free_p((void*&)d_tmp_); free_p((void*&)d_graph_); free_p((void*&)d_masked_h_);
    free_p((void*&)d_q_); free_p((void*&)d_k_); free_p((void*&)d_v_); free_p((void*&)d_ctx_); free_p((void*&)d_qkv_);
    free_p((void*&)d_ffn1_); free_p((void*&)d_ffn3_); free_p((void*&)d_ffn_hidden_); free_p((void*&)d_ffn13_); free_p((void*&)d_logits_);

    free_p((void*&)d_batch_logits_); free_p((void*&)d_b_deg_); free_p((void*&)d_b_edge_counts_); free_p((void*&)d_b_valid_rows_);
    free_p((void*&)d_b_h_); free_p((void*&)d_b_tmp_); free_p((void*&)d_b_graph_); free_p((void*&)d_b_masked_h_);
    free_p((void*&)d_b_q_); free_p((void*&)d_b_k_); free_p((void*&)d_b_v_); free_p((void*&)d_b_ctx_); free_p((void*&)d_b_qkv_);
    free_p((void*&)d_b_ffn1_); free_p((void*&)d_b_ffn3_); free_p((void*&)d_b_ffn_hidden_); free_p((void*&)d_b_ffn13_);
    free_p((void*&)d_b_tmp_lowp_); free_p((void*&)d_b_ctx_lowp_); free_p((void*&)d_b_graph_lowp_);
    free_p((void*&)d_b_ffn_hidden_lowp_); free_p((void*&)d_b_ffn1_lowp_);
    free_p((void*&)d_candidate_w_tile_); free_p((void*&)d_candidate_b_tile_); free_p((void*&)d_candidate_dense_scores_);
    candidate_tile_capacity_ = 0;
    candidate_dense_rows_capacity_ = 0;
    free_p((void*&)d_cached_graph_);
    encoder_cache_valid_ = false;
    encoder_cache_num_nodes_ = 0;
    encoder_cache_edge_count_ = 0;

    if (d_device_ctx_) { cudaFree(d_device_ctx_); d_device_ctx_ = nullptr; }
    d_last_output_ = nullptr;
    batch_capacity_ = 0;
    batch_work_capacity_ = 0;
}

void NeuGNCudaModel::clear_cuda() {
    free_runtime_work_buffers();
    auto free_p = [](void*& p) { if (p) cudaFree(p); p = nullptr; };
    free_p((void*&)d_val_emb_); free_p((void*&)d_tok_); free_p((void*&)d_node_); free_p((void*&)d_type_); free_p((void*&)d_pos_); free_p((void*&)d_norm_w_);
    free_p((void*&)d_ow0_); free_p((void*&)d_ob0_); free_p((void*&)d_ow2_); free_p((void*&)d_ob2_);

    for(auto& p : d_enc_w_) free_p((void*&)p); d_enc_w_.clear();
    for(auto& p : d_enc_b_) free_p((void*&)p); d_enc_b_.clear();
    for(auto& p : d_attn_norm_w_) free_p((void*&)p); d_attn_norm_w_.clear();
    for(auto& p : d_ffn_norm_w_) free_p((void*&)p); d_ffn_norm_w_.clear();
    for(auto& p : d_wq_) free_p((void*&)p); d_wq_.clear();
    for(auto& p : d_wk_) free_p((void*&)p); d_wk_.clear();
    for(auto& p : d_wv_) free_p((void*&)p); d_wv_.clear();
    for(auto& p : d_wo_) free_p((void*&)p); d_wo_.clear();
    for(auto& p : d_w1_) free_p((void*&)p); d_w1_.clear();
    for(auto& p : d_w2_) free_p((void*&)p); d_w2_.clear();
    for(auto& p : d_w3_) free_p((void*&)p); d_w3_.clear();
    for(auto& p : d_wqkv_) free_p((void*&)p); d_wqkv_.clear();
    for(auto& p : d_w13_) free_p((void*&)p); d_w13_.clear();
    clear_lowp_weights();

    if (cublas_handle_) { cublasDestroy(cublas_handle_); cublas_handle_ = nullptr; }

    num_nodes_ = 0;
    token_len_ = 0;
    max_edges_without_self_loop_ = 0;
    input_edge_capacity_ = 0;
    output_host_.clear();
    output_shape_.clear();
}

void NeuGNCudaModel::load(const std::string& export_dir) {
    load_model(export_dir);

    auto edge_all = read_binary_int64(export_dir + "/input/graph_edge_index.bin");
    if (edge_all.size() % 2 != 0) throw std::runtime_error("graph_edge_index.bin invalid");
    int raw_edges = static_cast<int>(edge_all.size() / 2);
    std::vector<int64_t> src(edge_all.begin(), edge_all.begin() + raw_edges);
    std::vector<int64_t> dst(edge_all.begin() + raw_edges, edge_all.end());

    auto feat_id = read_binary_int64(export_dir + "/input/graph_feat_id.bin");
    auto tokens = read_binary_int64(export_dir + "/input/tokens.bin");
    auto subnode = read_binary_int64(export_dir + "/input/subnode_ids.bin");
    auto token_mask_len = read_binary_int64(export_dir + "/input/token_mask_len.bin");
    set_input_from_host(src, dst, feat_id, tokens, subnode, token_mask_len);
}

void NeuGNCudaModel::load_model(const std::string& dir) {
    lowp_storage_kind_ = parse_lowp_storage_kind();
    if (lowp_storage_kind_ != 0) {
        std::fprintf(stderr, "[NeuGN] native storage-lowp BF16 cp.async enabled by default. Weights are converted once at load time; activations are stored as BF16 between GEMMs; WMMA accumulates in FP32.\n");
    }

    clear_cuda();
    check_cuda(cudaFree(0));
    if (use_cublas_) {
        check_cublas(cublasCreate(&cublas_handle_));
        check_cublas(cublasSetMathMode(cublas_handle_, CUBLAS_TF32_TENSOR_OP_MATH));
    }

    export_dir_ = dir;
    config_ = parse_config_txt(dir + "/config.txt");
    manifest_ = parse_manifest_tsv(dir + "/manifest.tsv");

    // num_nodes/token_len/num_edges are now runtime query dimensions.
    // Older exports may still contain them, but they are intentionally ignored.
    num_nodes_ = 0;
    token_len_ = 0;
    max_edges_without_self_loop_ = 0;
    input_edge_capacity_ = 0;
    dim_ = std::stoi(config_["decoder_dim"]);
    n_layers_ = std::stoi(config_["n_layers"]);
    n_heads_ = std::stoi(config_["n_heads"]);
    encoder_layers_ = std::stoi(config_["encoder_layers"]);
    norm_eps_ = std::stof(config_["norm_eps"]);
    vocab_ = std::stoi(config_["output_dim"]);
    head_dim_ = dim_ / n_heads_;
    kv_heads_ = n_heads_;
    kv_dim_ = kv_heads_ * head_dim_;
    enc_in_dim_ = (int)manifest_["encoder.value_embedding.weight"].shape[1];
    ffn_dim_ = (int)manifest_["decoder.layers.0.feed_forward.w1.weight"].shape[0];
    out_hidden_dim_ = (int)manifest_["decoder.output.0.bias"].shape[0];

    load_label_mapping();
    const int label_vocab = encoder_label_vocab_size();
    const int cfg_graph_value_num = graph_value_num();
    if (label_vocab > 0 && cfg_graph_value_num > 0 && label_vocab != cfg_graph_value_num) {
        std::ostringstream oss;
        oss << "graph_value_num=" << cfg_graph_value_num
            << " does not match encoder.value_embedding rows=" << label_vocab;
        throw std::runtime_error(oss.str());
    }

    load_resident_weights();
}


void NeuGNCudaModel::load_label_mapping() {
    raw_label_to_encoder_id_.clear();
    const std::string path = export_dir_ + "/label_mapping.tsv";
    std::ifstream in(path);
    if (!in.good()) {
        // Backward-compatible fallback for older exports. In this mode query labels
        // are assumed to already be encoder.value_embedding ids.
        return;
    }
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream iss(line);
        uint32_t raw = 0, id = 0;
        if (!(iss >> raw >> id)) continue;
        raw_label_to_encoder_id_[raw] = id;
    }
}

uint32_t NeuGNCudaModel::map_raw_label_to_encoder_id(uint32_t raw_label, uint32_t fallback_label) const {
    const int label_vocab = encoder_label_vocab_size();
    if (!raw_label_to_encoder_id_.empty()) {
        auto it = raw_label_to_encoder_id_.find(raw_label);
        if (it == raw_label_to_encoder_id_.end()) {
            std::ostringstream oss;
            oss << "NeuGN label mapping does not contain raw query label " << raw_label
                << "; export label_mapping.tsv from the same value2id mapping used for training.";
            throw std::runtime_error(oss.str());
        }
        if (label_vocab > 0 && static_cast<int>(it->second) >= label_vocab) {
            std::ostringstream oss;
            oss << "NeuGN label mapping id " << it->second
                << " for raw label " << raw_label
                << " exceeds encoder.value_embedding rows=" << label_vocab;
            throw std::runtime_error(oss.str());
        }
        return it->second;
    }
    if (label_vocab > 0 && static_cast<int>(fallback_label) >= label_vocab) {
        std::ostringstream oss;
        oss << "Query label id " << fallback_label
            << " exceeds encoder.value_embedding rows=" << label_vocab
            << ". This export has no label_mapping.tsv; re-export with export_neugn_cuda_dynamic.py.";
        throw std::runtime_error(oss.str());
    }
    return fallback_label;
}

void NeuGNCudaModel::prepare_runtime_shape(int query_num_nodes, int token_len, int directed_edges_without_self_loop) {
    if (query_num_nodes <= 0) throw std::runtime_error("NeuGN runtime shape invalid: query_num_nodes <= 0");
    if (token_len <= 0) throw std::runtime_error("NeuGN runtime shape invalid: token_len <= 0");
    if (directed_edges_without_self_loop < 0) throw std::runtime_error("NeuGN runtime shape invalid: directed_edges_without_self_loop < 0");

    const int sub_vocab = subnode_vocab_size();
    if (sub_vocab > 0 && sub_vocab < query_num_nodes) {
        throw std::runtime_error("NeuGN runtime shape invalid: subnode_vocab_size < query_vertex_count");
    }
    const int pos_vocab = position_vocab_size();
    if (pos_vocab > 0 && token_len + 1 > pos_vocab) {
        throw std::runtime_error("NeuGN runtime shape invalid: token_len + graph_token exceeds decoder.pos_embeddings.pe");
    }

    const int edge_capacity = directed_edges_without_self_loop + query_num_nodes;
    const bool runtime_buffers_ready =
        d_src_ != nullptr && d_dst_ != nullptr && d_feat_id_ != nullptr &&
        d_tokens_ != nullptr && d_subnode_ != nullptr && d_deg_ != nullptr &&
        d_h_ != nullptr && d_tmp_ != nullptr && d_graph_ != nullptr &&
        d_masked_h_ != nullptr && d_q_ != nullptr && d_k_ != nullptr &&
        d_v_ != nullptr && d_ctx_ != nullptr && d_qkv_ != nullptr &&
        d_ffn1_ != nullptr && d_ffn3_ != nullptr &&
        d_ffn_hidden_ != nullptr && d_ffn13_ != nullptr &&
        d_logits_ != nullptr && d_device_ctx_ != nullptr;
    if (query_num_nodes == num_nodes_ && token_len == token_len_ &&
        directed_edges_without_self_loop == max_edges_without_self_loop_ &&
        runtime_buffers_ready) {
        return;
    }

    free_runtime_work_buffers();
    num_nodes_ = query_num_nodes;
    token_len_ = token_len;
    max_edges_without_self_loop_ = directed_edges_without_self_loop;
    input_edge_capacity_ = edge_capacity;
    try {
        allocate_work_buffers();
        sync_device_context();
    } catch (...) {
        // Do not leave a partially allocated runtime shape looking valid.  This
        // mirrors the transactional batch-workspace fix below and allows a later
        // query to retry cleanly after temporary allocation pressure.
        free_runtime_work_buffers();
        num_nodes_ = 0;
        token_len_ = 0;
        max_edges_without_self_loop_ = 0;
        input_edge_capacity_ = 0;
        throw;
    }
}

void NeuGNCudaModel::allocate_work_buffers() {
    auto malloc_p = [](void** p, size_t s) { check_cuda(cudaMalloc(p, s)); };
    malloc_p((void**)&d_src_, input_edge_capacity_ * sizeof(int64_t));
    malloc_p((void**)&d_dst_, input_edge_capacity_ * sizeof(int64_t));
    malloc_p((void**)&d_feat_id_, num_nodes_ * sizeof(int64_t));
    malloc_p((void**)&d_tokens_, token_len_ * sizeof(int64_t));
    malloc_p((void**)&d_subnode_, token_len_ * sizeof(int64_t));
    malloc_p((void**)&d_deg_, num_nodes_ * sizeof(int));

    size_t enc_bytes = (size_t)num_nodes_ * std::max(dim_, enc_in_dim_) * sizeof(float);
    size_t dec_bytes = (size_t)(1 + token_len_) * dim_ * sizeof(float);
    malloc_p((void**)&d_h_, enc_bytes);
    malloc_p((void**)&d_tmp_, std::max(enc_bytes, dec_bytes));
    malloc_p((void**)&d_graph_, dim_ * sizeof(float));

    int seq = 1 + token_len_;
    malloc_p((void**)&d_masked_h_, (size_t)seq * dim_ * sizeof(float));
    malloc_p((void**)&d_q_, (size_t)seq * dim_ * sizeof(float));
    malloc_p((void**)&d_k_, (size_t)seq * kv_dim_ * sizeof(float));
    malloc_p((void**)&d_v_, (size_t)seq * kv_dim_ * sizeof(float));
    malloc_p((void**)&d_ctx_, (size_t)seq * dim_ * sizeof(float));
    malloc_p((void**)&d_qkv_, (size_t)seq * (dim_ + 2 * kv_dim_) * sizeof(float));
    malloc_p((void**)&d_ffn1_, (size_t)seq * ffn_dim_ * sizeof(float));
    malloc_p((void**)&d_ffn3_, (size_t)seq * ffn_dim_ * sizeof(float));
    malloc_p((void**)&d_ffn_hidden_, (size_t)seq * ffn_dim_ * sizeof(float));
    malloc_p((void**)&d_ffn13_, (size_t)seq * 2 * ffn_dim_ * sizeof(float));
    malloc_p((void**)&d_logits_, vocab_ * sizeof(float));
}


int NeuGNCudaModel::parse_lowp_storage_kind() const {
    return default_lowp_storage_kind();
}

size_t NeuGNCudaModel::lowp_storage_bytes(size_t elems) const {
    return elems * sizeof(uint16_t);
}

void NeuGNCudaModel::convert_float_to_lowp(const float* x, void* x_lowp, int n, cudaStream_t stream) {
    if (!lowp_storage_enabled() || !x || !x_lowp || n <= 0) return;
    launch_neugn_convert_float_to_lowp_cuda(x, x_lowp, n, lowp_storage_kind_, stream);
}

void* NeuGNCudaModel::make_lowp_copy_from_device_float(const float* d_float, size_t elems) {
    if (lowp_storage_kind_ == 0 || d_float == nullptr || elems == 0) return nullptr;
    void* d_lowp = nullptr;
    check_cuda(cudaMalloc(&d_lowp, lowp_storage_bytes(elems)));
    launch_neugn_convert_float_to_lowp_cuda(d_float, d_lowp, static_cast<int>(elems), lowp_storage_kind_, 0);
    check_cuda(cudaDeviceSynchronize());
    return d_lowp;
}

void* NeuGNCudaModel::upload_weight_to_lowp_device(const std::vector<float>& data) {
    if (lowp_storage_kind_ == 0 || data.empty()) return nullptr;
    float* d_tmp = upload_weight_to_device(data);
    void* d_lowp = make_lowp_copy_from_device_float(d_tmp, data.size());
    cudaFree(d_tmp);
    return d_lowp;
}

void NeuGNCudaModel::clear_lowp_weights() {
    auto free_v = [](std::vector<void*>& v) {
        for (void*& p : v) { if (p) cudaFree(p); p = nullptr; }
        v.clear();
    };
    free_v(d_wqkv_lowp_);
    free_v(d_wo_lowp_);
    free_v(d_w13_lowp_);
    free_v(d_w2_lowp_);
    if (d_ow0_lowp_) { cudaFree(d_ow0_lowp_); d_ow0_lowp_ = nullptr; }
    if (d_ow2_lowp_) { cudaFree(d_ow2_lowp_); d_ow2_lowp_ = nullptr; }
}

void NeuGNCudaModel::run_linear_lowp(const void* x_lowp, const void* w_lowp, const float* b, float* y,
                                     int m, int k, int n, NeuGNLinearAct act, cudaStream_t stream) {
    if (!lowp_storage_enabled() || !x_lowp || !w_lowp || !y) {
        std::ostringstream oss;
        oss << "run_linear_lowp preflight failed"
            << " lowp_enabled=" << (lowp_storage_enabled() ? "true" : "false")
            << " x_lowp=" << x_lowp
            << " w_lowp=" << w_lowp
            << " y=" << static_cast<const void*>(y)
            << " m=" << m << " k=" << k << " n=" << n
            << " batch_work_capacity=" << batch_work_capacity_;
        throw std::runtime_error(oss.str());
    }
    launch_device_callable_linear_lowp_cuda(x_lowp, w_lowp, b, y, m, k, n, act, lowp_storage_kind_, stream);
}

void NeuGNCudaModel::run_linear_lowp_fusion(
    egsm_fusion::FusionContext* fusion_ctx,
    const void* x_lowp,
    const void* w_lowp,
    const float* b,
    float* y,
    int m,
    int k,
    int n,
    NeuGNLinearAct act,
    cudaStream_t stream) {
    if (!lowp_storage_enabled() || !x_lowp || !w_lowp || !y) {
        std::ostringstream oss;
        oss << "run_linear_lowp_fusion preflight failed"
            << " lowp_enabled=" << (lowp_storage_enabled() ? "true" : "false")
            << " x_lowp=" << x_lowp
            << " w_lowp=" << w_lowp
            << " y=" << static_cast<const void*>(y)
            << " m=" << m << " k=" << k << " n=" << n
            << " batch_work_capacity=" << batch_work_capacity_;
        throw std::runtime_error(oss.str());
    }

    egsm_fusion::LinearLowpParams linear;
    linear.x_lowp = x_lowp;
    linear.w_lowp = w_lowp;
    linear.bias = b;
    linear.y = y;
    linear.m = m;
    linear.k = k;
    linear.n = n;
    linear.act = act;
    linear.lowp_kind = lowp_storage_kind_;

    egsm_fusion::run_linear_lowp_or_fused(fusion_ctx, linear, stream);
}

float* NeuGNCudaModel::upload_weight_to_device(const std::vector<float>& data) {
    float* d = nullptr;
    check_cuda(cudaMalloc(&d, data.size() * sizeof(float)));
    check_cuda(cudaMemcpy(d, data.data(), data.size() * sizeof(float), cudaMemcpyHostToDevice));
    return d;
}

float* NeuGNCudaModel::load_weight_to_device(const std::string& name) {
    auto data = read_binary_float32(export_dir_ + "/" + manifest_[name].relative_path);
    return upload_weight_to_device(data);
}

void NeuGNCudaModel::load_resident_weights() {
    d_val_emb_ = load_weight_to_device("encoder.value_embedding.weight");
    for(int i=0; i<encoder_layers_; ++i) {
        d_enc_w_.push_back(load_weight_to_device("encoder.convs." + std::to_string(i) + ".linear.weight"));
        d_enc_b_.push_back(load_weight_to_device("encoder.convs." + std::to_string(i) + ".linear.bias"));
    }
    d_tok_ = load_weight_to_device("decoder.tok_embeddings.weight");
    d_node_ = load_weight_to_device("decoder.node_embeddings.ne");
    d_type_ = load_weight_to_device("decoder.type_embeddings.weight");
    d_pos_ = load_weight_to_device("decoder.pos_embeddings.pe");
    d_norm_w_ = load_weight_to_device("decoder.norm.weight");

    for(int i=0; i<n_layers_; ++i) {
        std::string p = "decoder.layers." + std::to_string(i) + ".";
        d_attn_norm_w_.push_back(load_weight_to_device(p + "attention_norm.weight"));
        d_ffn_norm_w_.push_back(load_weight_to_device(p + "ffn_norm.weight"));

        auto wq_h = read_binary_float32(export_dir_ + "/" + manifest_[p + "attention.wq.weight"].relative_path);
        auto wk_h = read_binary_float32(export_dir_ + "/" + manifest_[p + "attention.wk.weight"].relative_path);
        auto wv_h = read_binary_float32(export_dir_ + "/" + manifest_[p + "attention.wv.weight"].relative_path);
        d_wq_.push_back(upload_weight_to_device(wq_h));
        d_wk_.push_back(upload_weight_to_device(wk_h));
        d_wv_.push_back(upload_weight_to_device(wv_h));
        auto wqkv_h = concat_weights(wq_h, wk_h, wv_h);
        d_wqkv_.push_back(upload_weight_to_device(wqkv_h));
        if (lowp_storage_kind_ != 0) d_wqkv_lowp_.push_back(upload_weight_to_lowp_device(wqkv_h));

        auto wo_h = read_binary_float32(export_dir_ + "/" + manifest_[p + "attention.wo.weight"].relative_path);
        d_wo_.push_back(upload_weight_to_device(wo_h));
        if (lowp_storage_kind_ != 0) d_wo_lowp_.push_back(upload_weight_to_lowp_device(wo_h));

        auto w1_h = read_binary_float32(export_dir_ + "/" + manifest_[p + "feed_forward.w1.weight"].relative_path);
        auto w3_h = read_binary_float32(export_dir_ + "/" + manifest_[p + "feed_forward.w3.weight"].relative_path);
        d_w1_.push_back(upload_weight_to_device(w1_h));
        d_w3_.push_back(upload_weight_to_device(w3_h));
        auto w13_h = concat_weights(w1_h, w3_h);
        d_w13_.push_back(upload_weight_to_device(w13_h));
        if (lowp_storage_kind_ != 0) d_w13_lowp_.push_back(upload_weight_to_lowp_device(w13_h));
        auto w2_h = read_binary_float32(export_dir_ + "/" + manifest_[p + "feed_forward.w2.weight"].relative_path);
        d_w2_.push_back(upload_weight_to_device(w2_h));
        if (lowp_storage_kind_ != 0) d_w2_lowp_.push_back(upload_weight_to_lowp_device(w2_h));
    }
    auto ow0_h = read_binary_float32(export_dir_ + "/" + manifest_["decoder.output.0.weight"].relative_path);
    d_ow0_ = upload_weight_to_device(ow0_h);
    if (lowp_storage_kind_ != 0) d_ow0_lowp_ = upload_weight_to_lowp_device(ow0_h);
    d_ob0_ = load_weight_to_device("decoder.output.0.bias");
    auto ow2_h = read_binary_float32(export_dir_ + "/" + manifest_["decoder.output.2.weight"].relative_path);
    d_ow2_ = upload_weight_to_device(ow2_h);
    if (lowp_storage_kind_ != 0) d_ow2_lowp_ = upload_weight_to_lowp_device(ow2_h);
    d_ob2_ = load_weight_to_device("decoder.output.2.bias");
}

void NeuGNCudaModel::sync_device_context() {
    host_ctx_.cfg.num_nodes = num_nodes_;
    host_ctx_.cfg.token_len = token_len_;
    host_ctx_.cfg.dim = dim_;
    host_ctx_.cfg.enc_in_dim = enc_in_dim_;
    host_ctx_.cfg.encoder_layers = encoder_layers_;
    host_ctx_.cfg.n_layers = n_layers_;
    host_ctx_.cfg.n_heads = n_heads_;
    host_ctx_.cfg.kv_heads = kv_heads_;
    host_ctx_.cfg.kv_dim = kv_dim_;
    host_ctx_.cfg.head_dim = head_dim_;
    host_ctx_.cfg.ffn_dim = ffn_dim_;
    host_ctx_.cfg.out_hidden_dim = out_hidden_dim_;
    host_ctx_.cfg.vocab = vocab_;
    host_ctx_.cfg.norm_eps = norm_eps_;

    host_ctx_.w.val_emb = d_val_emb_;
    for(int i=0; i<encoder_layers_ && i<NEUGN_MAX_LAYERS; ++i) {
        host_ctx_.w.enc_w[i] = d_enc_w_[i];
        host_ctx_.w.enc_b[i] = d_enc_b_[i];
    }
    host_ctx_.w.tok = d_tok_;
    host_ctx_.w.node = d_node_;
    host_ctx_.w.type = d_type_;
    host_ctx_.w.pos = d_pos_;
    host_ctx_.w.norm_w = d_norm_w_;

    for(int i=0; i<n_layers_ && i<NEUGN_MAX_LAYERS; ++i) {
        host_ctx_.w.attn_norm_w[i] = d_attn_norm_w_[i];
        host_ctx_.w.ffn_norm_w[i] = d_ffn_norm_w_[i];
        host_ctx_.w.wq[i] = d_wq_[i];
        host_ctx_.w.wk[i] = d_wk_[i];
        host_ctx_.w.wv[i] = d_wv_[i];
        host_ctx_.w.wo[i] = d_wo_[i];
        host_ctx_.w.w1[i] = d_w1_[i];
        host_ctx_.w.w2[i] = d_w2_[i];
        host_ctx_.w.w3[i] = d_w3_[i];
        host_ctx_.w.wqkv[i] = (i < static_cast<int>(d_wqkv_.size())) ? d_wqkv_[i] : nullptr;
        host_ctx_.w.w13[i] = (i < static_cast<int>(d_w13_.size())) ? d_w13_[i] : nullptr;
    }

    host_ctx_.w.ow0 = d_ow0_;
    host_ctx_.w.ob0 = d_ob0_;
    host_ctx_.w.ow2 = d_ow2_;
    host_ctx_.w.ob2 = d_ob2_;

    host_ctx_.b.deg = d_deg_;
    host_ctx_.b.h = d_h_;
    host_ctx_.b.tmp = d_tmp_;
    host_ctx_.b.graph = d_graph_;
    host_ctx_.b.masked_h = d_masked_h_;
    host_ctx_.b.q = d_q_;
    host_ctx_.b.k = d_k_;
    host_ctx_.b.v = d_v_;
    host_ctx_.b.ctx = d_ctx_;
    host_ctx_.b.ffn1 = d_ffn1_;
    host_ctx_.b.ffn3 = d_ffn3_;
    host_ctx_.b.ffn_hidden = d_ffn_hidden_;
    host_ctx_.b.logits = d_logits_;

    if (!d_device_ctx_) check_cuda(cudaMalloc(&d_device_ctx_, sizeof(NeuGNDeviceContext)));
    check_cuda(cudaMemcpy(d_device_ctx_, &host_ctx_, sizeof(NeuGNDeviceContext), cudaMemcpyHostToDevice));
}

const NeuGNDeviceContext* NeuGNCudaModel::get_device_context() {
    sync_device_context();
    return d_device_ctx_;
}


void NeuGNCudaModel::run_linear(const float* x, const float* w, const float* b, float* y, int m, int k, int n, cudaStream_t stream) {
    if (use_cublas_) {
        ::launch_linear_cublas(cublas_handle_, x, w, b, y, m, k, n, stream);
    } else if (device_callable_) {
        launch_device_callable_linear_cuda(x, w, b, y, m, k, n, NeuGNLinearAct::None, stream);
    } else {
        launch_linear_cuda(x, w, b, y, m, k, n, NeuGNLinearAct::None, stream);
    }
}

void NeuGNCudaModel::run_linear_bias_relu(const float* x, const float* w, const float* b, float* y, int m, int k, int n, cudaStream_t stream) {
    if (use_cublas_) {
        ::launch_linear_bias_relu_cublas(cublas_handle_, x, w, b, y, m, k, n, stream);
    } else if (device_callable_) {
        launch_device_callable_linear_cuda(x, w, b, y, m, k, n, NeuGNLinearAct::Relu, stream);
    } else {
        launch_linear_bias_relu_cuda(x, w, b, y, m, k, n, stream);
    }
}

void NeuGNCudaModel::run_linear_bias_gelu(const float* x, const float* w, const float* b, float* y, int m, int k, int n, cudaStream_t stream) {
    if (use_cublas_) {
        ::launch_linear_bias_gelu_cublas(cublas_handle_, x, w, b, y, m, k, n, stream);
    } else if (device_callable_) {
        launch_device_callable_linear_cuda(x, w, b, y, m, k, n, NeuGNLinearAct::Gelu, stream);
    } else {
        launch_linear_bias_gelu_cuda(x, w, b, y, m, k, n, stream);
    }
}

void NeuGNCudaModel::invalidate_encoder_cache() {
    encoder_cache_valid_ = false;
    encoder_cache_num_nodes_ = 0;
    encoder_cache_edge_count_ = 0;
}

void NeuGNCudaModel::ensure_encoder_cache_capacity() {
    if (!d_cached_graph_) {
        check_cuda(cudaMalloc(&d_cached_graph_, static_cast<size_t>(dim_) * sizeof(float)));
    }
}

void NeuGNCudaModel::compute_encoder_cache_from_device(
    const int64_t* src,
    const int64_t* dst,
    int edge_count_with_self_loops,
    const int64_t* feat_id,
    int feature_stride,
    cudaStream_t stream)
{
    if (feature_stride != num_nodes_) {
        throw std::runtime_error("NeuGN encoder cache input feature stride does not match runtime num_nodes");
    }
    if (edge_count_with_self_loops < num_nodes_) {
        throw std::runtime_error("NeuGN encoder cache edge count is smaller than self-loop count");
    }

    ensure_encoder_cache_capacity();

    if (encoder_cache_valid_ &&
        encoder_cache_num_nodes_ == num_nodes_ &&
        encoder_cache_edge_count_ == edge_count_with_self_loops)
    {
        if (env_flag_enabled("NEUGN_ENCODER_CACHE_PROFILE")) {
            std::cerr << "[NeuGN] encoder cache hit: nodes=" << num_nodes_
                      << ", edges_with_self_loops=" << edge_count_with_self_loops << std::endl;
        }
        return;
    }

    if (env_flag_enabled("NEUGN_ENCODER_CACHE_PROFILE")) {
        std::cerr << "[NeuGN] encoder cache miss: nodes=" << num_nodes_
                  << ", edges_with_self_loops=" << edge_count_with_self_loops << std::endl;
    }

    if (should_try_fused_encoder_cache(
            use_cublas_,
            num_nodes_,
            edge_count_with_self_loops,
            enc_in_dim_,
            dim_,
            encoder_layers_)) {
        // d_device_ctx_ carries all resident encoder weights and work buffers.
        // It is normally current after prepare_runtime_shape(), but synchronizing
        // here makes this path robust against future buffer/context edits.
        sync_device_context();
        const bool launched = launch_fused_query_encoder_cache_kernel(
            d_device_ctx_,
            src,
            dst,
            edge_count_with_self_loops,
            feat_id,
            d_cached_graph_,
            stream);
        if (launched) {
            if (env_flag_enabled("NEUGN_ENCODER_CACHE_PROFILE")) {
                std::cerr << "[NeuGN] encoder cache built with fused cooperative kernel" << std::endl;
            }
            encoder_cache_valid_ = true;
            encoder_cache_num_nodes_ = num_nodes_;
            encoder_cache_edge_count_ = edge_count_with_self_loops;
            return;
        }
        if (env_flag_enabled("NEUGN_ENCODER_CACHE_PROFILE")) {
            std::cerr << "[NeuGN] fused encoder launch unavailable; falling back to legacy encoder kernels" << std::endl;
        }
    }

    launch_embedding_lookup_kernel(feat_id, d_val_emb_, d_h_, num_nodes_, enc_in_dim_, stream);
    if (encoder_layers_ > 0) {
        launch_zero_int(d_deg_, num_nodes_, stream);
        launch_degree_kernel(dst, d_deg_, edge_count_with_self_loops, stream);
    }
    for (int l = 0; l < encoder_layers_; ++l) {
        const int id = (l == 0) ? enc_in_dim_ : dim_;
        launch_zero_float(d_tmp_, num_nodes_ * id, stream);
        launch_gcn_aggregate_kernel(src, dst, d_deg_, d_h_, d_tmp_, edge_count_with_self_loops, id, stream);
        run_linear_bias_relu(d_tmp_, d_enc_w_[l], d_enc_b_[l], d_h_, num_nodes_, id, dim_, stream);
    }
    launch_max_pool_kernel(d_h_, d_graph_, num_nodes_, dim_, stream);
    launch_copy_kernel(d_graph_, d_cached_graph_, dim_, stream);

    encoder_cache_valid_ = true;
    encoder_cache_num_nodes_ = num_nodes_;
    encoder_cache_edge_count_ = edge_count_with_self_loops;
}

void NeuGNCudaModel::forward_one_device(const int64_t* src, const int64_t* dst, int ec, const int64_t* fid, const int64_t* tok, const int64_t* sub, int vr, float* out) {
    int seq = 1 + token_len_;
    int qkv_dim = dim_ + 2 * kv_dim_;

    launch_embedding_lookup_kernel(fid, d_val_emb_, d_h_, num_nodes_, enc_in_dim_);
    if (encoder_layers_ > 0) {
        launch_zero_int(d_deg_, num_nodes_);
        launch_degree_kernel(dst, d_deg_, ec);
    }
    for(int l=0; l<encoder_layers_; ++l) {
        int id = (l==0) ? enc_in_dim_ : dim_;
        launch_zero_float(d_tmp_, num_nodes_ * id);
        launch_gcn_aggregate_kernel(src, dst, d_deg_, d_h_, d_tmp_, ec, id);
        run_linear_bias_relu(d_tmp_, d_enc_w_[l], d_enc_b_[l], d_h_, num_nodes_, id, dim_);
    }

    launch_max_pool_kernel(d_h_, d_graph_, num_nodes_, dim_);
    if (device_callable_) {
        launch_device_callable_decoder_init_cuda(d_graph_, tok, sub, d_tok_, d_node_, d_type_, d_pos_, d_masked_h_, token_len_, dim_);
    } else {
        launch_decoder_init_kernel(d_graph_, tok, sub, d_tok_, d_node_, d_type_, d_pos_, d_masked_h_, token_len_, dim_);
    }

    for(int l=0; l<n_layers_; ++l) {
        if (device_callable_) {
            launch_device_callable_rmsnorm_cuda(d_masked_h_, d_attn_norm_w_[l], d_tmp_, seq, dim_, norm_eps_);
        } else {
            launch_rmsnorm_kernel(d_masked_h_, d_attn_norm_w_[l], d_tmp_, seq, dim_, norm_eps_);
        }
        run_linear(d_tmp_, d_wqkv_[l], nullptr, d_qkv_, seq, dim_, qkv_dim);
        // Keep the single-row diagnostic path on the legacy attention launcher so
        // the explicit valid_rows argument remains exact. The batched production
        // path below uses the device-callable packed-QKV attention.
        launch_split_qkv_kernel(d_qkv_, d_q_, d_k_, d_v_, seq, dim_, kv_dim_);
        launch_fused_attention_kernel(d_q_, d_k_, d_v_, d_ctx_, seq, n_heads_, kv_heads_, head_dim_, vr);

        run_linear(d_ctx_, d_wo_[l], nullptr, d_tmp_, seq, dim_, dim_);
        if (device_callable_) {
            launch_device_callable_add_inplace_cuda(d_masked_h_, d_tmp_, seq * dim_);
        } else {
            launch_add_inplace_kernel(d_masked_h_, d_tmp_, seq * dim_);
        }

        if (device_callable_) {
            launch_device_callable_rmsnorm_cuda(d_masked_h_, d_ffn_norm_w_[l], d_tmp_, seq, dim_, norm_eps_);
        } else {
            launch_rmsnorm_kernel(d_masked_h_, d_ffn_norm_w_[l], d_tmp_, seq, dim_, norm_eps_);
        }
        bool ffn_fused = false;
        const bool split_ffn_for_lowp = false;
        if (device_callable_ && !split_ffn_for_lowp) {
            ffn_fused = launch_device_callable_ffn_swiglu_cuda(
                d_tmp_, d_w13_[l], d_ffn_hidden_, seq, dim_, ffn_dim_);
        }
        if (!ffn_fused) {
            run_linear(d_tmp_, d_w13_[l], nullptr, d_ffn13_, seq, dim_, 2 * ffn_dim_);
            if (device_callable_) {
                launch_device_callable_packed_swiglu_cuda(d_ffn13_, d_ffn_hidden_, seq, ffn_dim_);
            } else {
                launch_packed_swiglu_kernel(d_ffn13_, d_ffn_hidden_, seq, ffn_dim_);
            }
        }
        run_linear(d_ffn_hidden_, d_w2_[l], nullptr, d_tmp_, seq, ffn_dim_, dim_);
        if (device_callable_) {
            launch_device_callable_add_inplace_cuda(d_masked_h_, d_tmp_, seq * dim_);
        } else {
            launch_add_inplace_kernel(d_masked_h_, d_tmp_, seq * dim_);
        }
    }
    if (device_callable_) {
        launch_device_callable_rmsnorm_cuda(d_masked_h_, d_norm_w_, d_tmp_, seq, dim_, norm_eps_);
    } else {
        launch_rmsnorm_kernel(d_masked_h_, d_norm_w_, d_tmp_, seq, dim_, norm_eps_);
    }
    if (device_callable_) {
        launch_device_callable_copy_row_cuda(d_tmp_, d_graph_, 1, dim_);
    } else {
        launch_copy_row_kernel(d_tmp_, d_graph_, 1, dim_);
    }
    run_linear_bias_gelu(d_graph_, d_ow0_, d_ob0_, d_ffn1_, 1, dim_, out_hidden_dim_);
    run_linear(d_ffn1_, d_ow2_, d_ob2_, out, 1, out_hidden_dim_, vocab_);
}

void NeuGNCudaModel::set_input_from_host_edge_index(
    const std::vector<int64_t>& edge_index_2row_flat,
    const std::vector<int64_t>& feat_id,
    const std::vector<int64_t>& tokens,
    const std::vector<int64_t>& subnode_ids,
    const std::vector<int64_t>& token_mask_len
) {
    if (edge_index_2row_flat.size() % 2 != 0) throw std::runtime_error("edge_index_2row_flat size must be even");
    int e = static_cast<int>(edge_index_2row_flat.size() / 2);
    std::vector<int64_t> src(edge_index_2row_flat.begin(), edge_index_2row_flat.begin() + e);
    std::vector<int64_t> dst(edge_index_2row_flat.begin() + e, edge_index_2row_flat.end());
    set_input_from_host(src, dst, feat_id, tokens, subnode_ids, token_mask_len);
}

void NeuGNCudaModel::set_input_from_host(const std::vector<int64_t>& s, const std::vector<int64_t>& d, const std::vector<int64_t>& f, const std::vector<int64_t>& t, const std::vector<int64_t>& sub, const std::vector<int64_t>& mask) {
    if (s.size() != d.size()) throw std::runtime_error("edge src/dst sizes differ");
    if (f.empty()) throw std::runtime_error("feat_id is empty");
    if (t.empty()) throw std::runtime_error("tokens is empty");
    if (sub.size() < t.size()) throw std::runtime_error("subnode_ids too short");
    if (mask.empty()) throw std::runtime_error("token_mask_len is empty");
    prepare_runtime_shape(static_cast<int>(f.size()), static_cast<int>(t.size()), static_cast<int>(s.size()));

    auto copy = [](void* dst, const void* src, size_t sz) { check_cuda(cudaMemcpy(dst, src, sz, cudaMemcpyHostToDevice)); };
    std::vector<int64_t> s_sl = s, d_sl = d;
    for(int i=0; i<num_nodes_; ++i) { s_sl.push_back(i); d_sl.push_back(i); }
    if ((int)s_sl.size() > input_edge_capacity_ || (int)d_sl.size() > input_edge_capacity_) throw std::runtime_error("edge list exceeds allocated capacity");
    copy(d_src_, s_sl.data(), s_sl.size() * sizeof(int64_t));
    copy(d_dst_, d_sl.data(), d_sl.size() * sizeof(int64_t));
    copy(d_feat_id_, f.data(), (size_t)num_nodes_ * sizeof(int64_t));
    copy(d_tokens_, t.data(), (size_t)token_len_ * sizeof(int64_t));
    copy(d_subnode_, sub.data(), (size_t)token_len_ * sizeof(int64_t));
    token_mask_len_h_ = mask;
}

void NeuGNCudaModel::forward_full_model() {
    forward_one_device(d_src_, d_dst_, (int)max_edges_without_self_loop_ + num_nodes_, d_feat_id_, d_tokens_, d_subnode_, (int)token_mask_len_h_[0] + 1, d_logits_);
    output_host_.resize(vocab_);
    check_cuda(cudaMemcpy(output_host_.data(), d_logits_, vocab_ * sizeof(float), cudaMemcpyDeviceToHost));
    d_last_output_ = d_logits_;
    output_shape_ = {1, 1, vocab_};
}

void NeuGNCudaModel::ensure_batch_output_capacity(int b) {
    if (b <= 0) throw std::runtime_error("NeuGN batch output capacity requested with b <= 0");
    if (b <= batch_capacity_ && d_batch_logits_ != nullptr) return;

    // Reset the capacity before reallocating.  If cudaMalloc throws, the next
    // call must not treat a partially constructed workspace as valid.
    batch_capacity_ = 0;
    if (d_batch_logits_) {
        check_cuda(cudaFree(d_batch_logits_));
        d_batch_logits_ = nullptr;
    }
    try {
        check_cuda(cudaMalloc(&d_batch_logits_, static_cast<size_t>(b) * vocab_ * sizeof(float)));
        batch_capacity_ = b;
    } catch (...) {
        if (d_batch_logits_) cudaFree(d_batch_logits_);
        d_batch_logits_ = nullptr;
        batch_capacity_ = 0;
        throw;
    }
}

void NeuGNCudaModel::ensure_batch_work_capacity(int b) {
    if (b <= 0) throw std::runtime_error("NeuGN batch work capacity requested with b <= 0");

    const bool fp32_ready =
        d_b_deg_ != nullptr && d_b_edge_counts_ != nullptr && d_b_valid_rows_ != nullptr &&
        d_b_h_ != nullptr && d_b_tmp_ != nullptr && d_b_graph_ != nullptr &&
        d_b_masked_h_ != nullptr && d_b_q_ != nullptr && d_b_k_ != nullptr &&
        d_b_v_ != nullptr && d_b_ctx_ != nullptr && d_b_qkv_ != nullptr &&
        d_b_ffn1_ != nullptr && d_b_ffn3_ != nullptr &&
        d_b_ffn_hidden_ != nullptr && d_b_ffn13_ != nullptr;
    const bool lowp_ready =
        lowp_storage_kind_ == 0 ||
        (d_b_tmp_lowp_ != nullptr && d_b_ctx_lowp_ != nullptr &&
         d_b_graph_lowp_ != nullptr && d_b_ffn_hidden_lowp_ != nullptr &&
         d_b_ffn1_lowp_ != nullptr);

    if (b <= batch_work_capacity_ && fp32_ready && lowp_ready) return;

    clear_precomputed_decoder_graph();
    auto free_p = [](void*& p) {
        if (p) cudaFree(p);
        p = nullptr;
    };
    auto clear_all = [&]() {
        free_p((void*&)d_b_deg_); free_p((void*&)d_b_edge_counts_); free_p((void*&)d_b_valid_rows_);
        free_p((void*&)d_b_h_); free_p((void*&)d_b_tmp_); free_p((void*&)d_b_graph_);
        free_p((void*&)d_b_masked_h_); free_p((void*&)d_b_q_); free_p((void*&)d_b_k_);
        free_p((void*&)d_b_v_); free_p((void*&)d_b_ctx_); free_p((void*&)d_b_qkv_);
        free_p((void*&)d_b_ffn1_); free_p((void*&)d_b_ffn3_);
        free_p((void*&)d_b_ffn_hidden_); free_p((void*&)d_b_ffn13_);
        free_p((void*&)d_b_tmp_lowp_); free_p((void*&)d_b_ctx_lowp_);
        free_p((void*&)d_b_graph_lowp_); free_p((void*&)d_b_ffn_hidden_lowp_);
        free_p((void*&)d_b_ffn1_lowp_);
    };

    // This assignment is deliberately before the first free/allocation.  The
    // old code left the previous positive capacity in place when a cudaMalloc
    // failed midway.  A later call then returned early with null BF16 buffers;
    // the RMSNorm kernel wrote through the null output pointer and the illegal
    // access surfaced at an unrelated cudaEventCreate in the join thread.
    batch_work_capacity_ = 0;
    clear_all();

    auto malloc_p = [](void** p, size_t s) {
        if (s == 0) throw std::runtime_error("NeuGN attempted to allocate a zero-sized batch workspace");
        check_cuda(cudaMalloc(p, s));
    };

    const int seq = 1 + token_len_;
    const int enc_id = std::max(dim_, enc_in_dim_);
    try {
        malloc_p((void**)&d_b_deg_, static_cast<size_t>(b) * num_nodes_ * sizeof(int));
        malloc_p((void**)&d_b_edge_counts_, static_cast<size_t>(b) * sizeof(int));
        malloc_p((void**)&d_b_valid_rows_, static_cast<size_t>(b) * sizeof(int));
        malloc_p((void**)&d_b_h_, static_cast<size_t>(b) * num_nodes_ * enc_id * sizeof(float));
        malloc_p((void**)&d_b_tmp_, static_cast<size_t>(b) * std::max(num_nodes_ * enc_id, seq * dim_) * sizeof(float));
        malloc_p((void**)&d_b_graph_, static_cast<size_t>(b) * dim_ * sizeof(float));
        malloc_p((void**)&d_b_masked_h_, static_cast<size_t>(b) * seq * dim_ * sizeof(float));
        malloc_p((void**)&d_b_q_, static_cast<size_t>(b) * seq * dim_ * sizeof(float));
        malloc_p((void**)&d_b_k_, static_cast<size_t>(b) * seq * kv_dim_ * sizeof(float));
        malloc_p((void**)&d_b_v_, static_cast<size_t>(b) * seq * kv_dim_ * sizeof(float));
        malloc_p((void**)&d_b_ctx_, static_cast<size_t>(b) * seq * dim_ * sizeof(float));
        malloc_p((void**)&d_b_qkv_, static_cast<size_t>(b) * seq * (dim_ + 2 * kv_dim_) * sizeof(float));
        malloc_p((void**)&d_b_ffn1_, static_cast<size_t>(b) * seq * ffn_dim_ * sizeof(float));
        malloc_p((void**)&d_b_ffn3_, static_cast<size_t>(b) * seq * ffn_dim_ * sizeof(float));
        malloc_p((void**)&d_b_ffn_hidden_, static_cast<size_t>(b) * seq * ffn_dim_ * sizeof(float));
        malloc_p((void**)&d_b_ffn13_, static_cast<size_t>(b) * seq * 2 * ffn_dim_ * sizeof(float));
        if (lowp_storage_kind_ != 0) {
            const size_t lsz = sizeof(uint16_t);
            malloc_p((void**)&d_b_tmp_lowp_, static_cast<size_t>(b) * seq * dim_ * lsz);
            malloc_p((void**)&d_b_ctx_lowp_, static_cast<size_t>(b) * seq * dim_ * lsz);
            malloc_p((void**)&d_b_graph_lowp_, static_cast<size_t>(b) * dim_ * lsz);
            malloc_p((void**)&d_b_ffn_hidden_lowp_, static_cast<size_t>(b) * seq * ffn_dim_ * lsz);
            malloc_p((void**)&d_b_ffn1_lowp_, static_cast<size_t>(b) * out_hidden_dim_ * lsz);
        }
        batch_work_capacity_ = b;
    } catch (...) {
        clear_all();
        batch_work_capacity_ = 0;
        throw;
    }
}

void NeuGNCudaModel::upload_batch_valid_rows(
    const std::vector<int>& token_mask_len,
    int b,
    int& max_valid_rows,
    bool& all_rows_full,
    cudaStream_t stream)
{
    if (b <= 0) {
        max_valid_rows = 0;
        all_rows_full = false;
        return;
    }
    if (d_b_valid_rows_ == nullptr) {
        throw std::runtime_error("NeuGN valid_rows device buffer is not allocated");
    }
    h_b_valid_rows_.resize(static_cast<size_t>(b));
    max_valid_rows = 0;
    const bool has_mask = static_cast<int>(token_mask_len.size()) >= b;
    for (int i = 0; i < b; ++i) {
        const int v = (has_mask ? token_mask_len[static_cast<size_t>(i)] : token_len_) + 1;
        h_b_valid_rows_[static_cast<size_t>(i)] = v;
        if (v > max_valid_rows) max_valid_rows = v;
    }
    all_rows_full = false;
    check_cuda(cudaMemcpyAsync(d_b_valid_rows_,
                               h_b_valid_rows_.data(),
                               static_cast<size_t>(b) * sizeof(int),
                               cudaMemcpyHostToDevice,
                               stream));
}

void NeuGNCudaModel::forward_batch_from_device(const int64_t* sp, const int64_t* dp, int es, const int64_t* fid, int fs, const int64_t* tok, int ts, const int64_t* sub, int ss, const std::vector<int>& ec, const std::vector<int>& tm, int b, bool copy_h, cudaStream_t stream) {
    if (fs <= 0 || ts <= 0 || es < fs) throw std::runtime_error("NeuGN batch input has invalid dynamic shape");
    prepare_runtime_shape(fs, ts, es - fs);
    ensure_batch_output_capacity(b);
    ensure_batch_work_capacity(b);
    int seq = 1 + token_len_;
    int qkv_dim = dim_ + 2 * kv_dim_;
    int max_valid_rows = 0;
    bool all_rows_full = false;
    upload_batch_valid_rows(tm, b, max_valid_rows, all_rows_full, stream);
    const int* valid_rows_ptr = all_rows_full ? nullptr : d_b_valid_rows_;

    // The query graph and node labels are identical for every row in this batch
    // and across all partial-result chunks for a single EGSM query. Run the GCN
    // encoder once, cache its pooled graph feature, then broadcast it to the
    // current decoder batch. Decoder tokens/subnode ids still differ per row.
    const int edge_count = ec.empty() ? es : ec[0];
    compute_encoder_cache_from_device(sp, dp, edge_count, fid, fs, stream);
    // The cached graph vector is identical for all rows in this batch.  Initialize
    // the decoder directly from d_cached_graph_ and avoid the repeat_row kernel.
    if (device_callable_) {
        launch_device_callable_batched_decoder_init_shared_graph_cuda(d_cached_graph_, tok, ts, sub, ss, d_tok_, d_node_, d_type_, d_pos_, d_b_masked_h_, b, token_len_, seq, dim_, stream);
    } else {
        launch_batched_decoder_init_shared_graph_kernel(d_cached_graph_, tok, ts, sub, ss, d_tok_, d_node_, d_type_, d_pos_, d_b_masked_h_, b, token_len_, seq, dim_, stream);
    }

    const int rows = b * seq;
    if (n_layers_ > 0) {
        // Initial attention norm for layer 0. Subsequent attention norms are
        // fused with the previous layer's FFN residual add.
        if (lowp_storage_enabled()) {
            launch_device_callable_rmsnorm_lowp_cuda(
                d_b_masked_h_, d_attn_norm_w_[0], d_b_tmp_, d_b_tmp_lowp_,
                rows, dim_, norm_eps_, lowp_storage_kind_, stream);
        } else if (device_callable_) {
            launch_device_callable_rmsnorm_cuda(d_b_masked_h_, d_attn_norm_w_[0], d_b_tmp_, rows, dim_, norm_eps_, stream);
        } else {
            launch_rmsnorm_kernel(d_b_masked_h_, d_attn_norm_w_[0], d_b_tmp_, rows, dim_, norm_eps_, stream);
        }
    }

    for(int l=0; l<n_layers_; ++l) {
        if (lowp_storage_enabled()) {
            run_linear_lowp(d_b_tmp_lowp_, d_wqkv_lowp_[l], nullptr, d_b_qkv_, rows, dim_, qkv_dim, NeuGNLinearAct::None, stream);
        } else {
            run_linear(d_b_tmp_, d_wqkv_[l], nullptr, d_b_qkv_, rows, dim_, qkv_dim, stream);
        }
        // Attention now reads Q/K/V directly from the packed qkv projection. This
        // removes the split_qkv materialization kernel and its extra global traffic.
        if (device_callable_ && lowp_storage_enabled()) {
            launch_device_callable_batched_attention_packed_qkv_lowp_ctx_cuda(
                d_b_qkv_, d_b_ctx_, d_b_ctx_lowp_, b, seq, n_heads_, kv_heads_,
                head_dim_, valid_rows_ptr, lowp_storage_kind_, stream, max_valid_rows);
        } else if (device_callable_) {
            launch_device_callable_batched_attention_packed_qkv_cuda(d_b_qkv_, d_b_ctx_, b, seq, n_heads_, kv_heads_, head_dim_, valid_rows_ptr, stream, max_valid_rows);
        } else {
            launch_batched_fused_attention_packed_qkv_kernel(d_b_qkv_, d_b_ctx_, b, seq, n_heads_, kv_heads_, head_dim_, valid_rows_ptr, stream);
        }

        if (lowp_storage_enabled()) {
            if (!device_callable_) convert_float_to_lowp(d_b_ctx_, d_b_ctx_lowp_, rows * dim_, stream);
            run_linear_lowp(d_b_ctx_lowp_, d_wo_lowp_[l], nullptr, d_b_tmp_, rows, dim_, dim_, NeuGNLinearAct::None, stream);
        } else {
            run_linear(d_b_ctx_, d_wo_[l], nullptr, d_b_tmp_, rows, dim_, dim_, stream);
        }
        // Fuse residual add after attention with the FFN RMSNorm.
        if (lowp_storage_enabled()) {
            launch_device_callable_add_rmsnorm_lowp_cuda(
                d_b_masked_h_, d_b_tmp_, d_ffn_norm_w_[l], d_b_tmp_, d_b_tmp_lowp_,
                rows, dim_, norm_eps_, lowp_storage_kind_, stream);
        } else if (device_callable_) {
            launch_device_callable_add_rmsnorm_cuda(d_b_masked_h_, d_b_tmp_, d_ffn_norm_w_[l], d_b_tmp_, rows, dim_, norm_eps_, stream);
        } else {
            launch_add_rmsnorm_kernel(d_b_masked_h_, d_b_tmp_, d_ffn_norm_w_[l], d_b_tmp_, rows, dim_, norm_eps_, stream);
        }

        bool ffn_fused = false;
        if (lowp_storage_enabled()) {
            ffn_fused = launch_device_callable_ffn_swiglu_lowp_cuda(
                d_b_tmp_lowp_, d_w13_lowp_[l], nullptr, d_b_ffn_hidden_lowp_,
                rows, dim_, ffn_dim_, lowp_storage_kind_, stream);
            if (!ffn_fused) {
                throw std::runtime_error("storage-lowp fused FFN failed to launch; refusing to fall back to online conversion or split SwiGLU");
            }
        } else if (device_callable_) {
            ffn_fused = launch_device_callable_ffn_swiglu_cuda(
                d_b_tmp_, d_w13_[l], d_b_ffn_hidden_, rows, dim_, ffn_dim_, stream);
        }
        if (!ffn_fused) {
            run_linear(d_b_tmp_, d_w13_[l], nullptr, d_b_ffn13_, rows, dim_, 2 * ffn_dim_, stream);
            if (device_callable_) {
                launch_device_callable_packed_swiglu_cuda(d_b_ffn13_, d_b_ffn_hidden_, rows, ffn_dim_, stream);
            } else {
                launch_packed_swiglu_kernel(d_b_ffn13_, d_b_ffn_hidden_, rows, ffn_dim_, stream);
            }
        }
        if (lowp_storage_enabled()) {
            run_linear_lowp(d_b_ffn_hidden_lowp_, d_w2_lowp_[l], nullptr, d_b_tmp_, rows, ffn_dim_, dim_, NeuGNLinearAct::None, stream);
        } else {
            run_linear(d_b_ffn_hidden_, d_w2_[l], nullptr, d_b_tmp_, rows, ffn_dim_, dim_, stream);
        }

        if (l + 1 < n_layers_) {
            // Fuse FFN residual add with next layer's attention RMSNorm.
            if (lowp_storage_enabled()) {
                launch_device_callable_add_rmsnorm_lowp_cuda(
                    d_b_masked_h_, d_b_tmp_, d_attn_norm_w_[l + 1], d_b_tmp_, d_b_tmp_lowp_,
                    rows, dim_, norm_eps_, lowp_storage_kind_, stream);
            } else if (device_callable_) {
                launch_device_callable_add_rmsnorm_cuda(d_b_masked_h_, d_b_tmp_, d_attn_norm_w_[l + 1], d_b_tmp_, rows, dim_, norm_eps_, stream);
            } else {
                launch_add_rmsnorm_kernel(d_b_masked_h_, d_b_tmp_, d_attn_norm_w_[l + 1], d_b_tmp_, rows, dim_, norm_eps_, stream);
            }
        } else {
            // Fuse final FFN residual add, final RMSNorm, and CLS/token row copy
            // into the graph vector consumed by the output MLP.
            if (lowp_storage_enabled()) {
                launch_device_callable_add_rmsnorm_copy_row_lowp_cuda(
                    d_b_masked_h_, d_b_tmp_, d_norm_w_, d_b_tmp_, d_b_tmp_lowp_,
                    d_b_graph_, d_b_graph_lowp_, b, seq, 1, rows, dim_, norm_eps_,
                    lowp_storage_kind_, stream);
            } else if (device_callable_) {
                launch_device_callable_add_rmsnorm_copy_row_cuda(d_b_masked_h_, d_b_tmp_, d_norm_w_, d_b_tmp_, d_b_graph_, b, seq, 1, rows, dim_, norm_eps_, stream);
            } else {
                launch_add_rmsnorm_copy_row_kernel(d_b_masked_h_, d_b_tmp_, d_norm_w_, d_b_tmp_, d_b_graph_, b, seq, 1, rows, dim_, norm_eps_, stream);
            }
        }
    }
    if (lowp_storage_enabled()) {
        run_linear_lowp(d_b_graph_lowp_, d_ow0_lowp_, d_ob0_, d_b_ffn1_, b, dim_, out_hidden_dim_, NeuGNLinearAct::Gelu, stream);
        convert_float_to_lowp(d_b_ffn1_, d_b_ffn1_lowp_, b * out_hidden_dim_, stream);
        run_linear_lowp(d_b_ffn1_lowp_, d_ow2_lowp_, d_ob2_, d_batch_logits_, b, out_hidden_dim_, vocab_, NeuGNLinearAct::None, stream);
    } else {
        run_linear_bias_gelu(d_b_graph_, d_ow0_, d_ob0_, d_b_ffn1_, b, dim_, out_hidden_dim_, stream);
        run_linear(d_b_ffn1_, d_ow2_, d_ob2_, d_batch_logits_, b, out_hidden_dim_, vocab_, stream);
    }

    d_last_output_ = d_batch_logits_;
    output_shape_ = {b, 1, vocab_};

    if (copy_h) {
        output_host_.resize((size_t)b * vocab_);
        check_cuda(cudaMemcpyAsync(output_host_.data(), d_batch_logits_, (size_t)b * vocab_ * sizeof(float), cudaMemcpyDeviceToHost, stream));
        check_cuda(cudaStreamSynchronize(stream));
    }
}



int NeuGNCudaModel::candidate_output_tile_size() const {
    constexpr int kDefaultTile = 256;
    const char* env = std::getenv("NEUGN_CANDIDATE_OUTPUT_TILE_SIZE");
    if (env == nullptr) return kDefaultTile;
    char* end = nullptr;
    long parsed = std::strtol(env, &end, 10);
    if (end == env || parsed <= 0) return kDefaultTile;
    return static_cast<int>(std::min<long>(parsed, 4096));
}

int NeuGNCudaModel::candidate_output_tensorcore_max_overcompute() const {
    // The tiled Tensor Core path computes [batch_size, tile_candidates] and then
    // scatters only the row-local compact slots.  Its over-compute factor is
    // approximately batch_size when each compact candidate belongs to exactly one
    // row.  Use it only for small batches by default; force it with
    // NEUGN_CANDIDATE_OUTPUT_MODE=tensorcore when profiling the TC path.
    return env_int_or_default("NEUGN_CANDIDATE_TC_MAX_OVERCOMPUTE", 8);
}

bool NeuGNCudaModel::candidate_output_force_tensorcore() const {
    const char* mode = std::getenv("NEUGN_CANDIDATE_OUTPUT_MODE");
    return mode != nullptr && (std::string(mode) == "tensorcore" || std::string(mode) == "tc");
}

bool NeuGNCudaModel::candidate_output_force_direct() const {
    const char* mode = std::getenv("NEUGN_CANDIDATE_OUTPUT_MODE");
    return mode != nullptr && (std::string(mode) == "direct" || std::string(mode) == "sparse");
}

void NeuGNCudaModel::ensure_candidate_output_capacity(int batch_size, int tile_n) {
    if (tile_n <= 0 || batch_size <= 0) return;
    auto free_p = [](void*& p) {
        if (p) cudaFree(p);
        p = nullptr;
    };

    if (tile_n > candidate_tile_capacity_ || d_candidate_w_tile_ == nullptr || d_candidate_b_tile_ == nullptr) {
        candidate_tile_capacity_ = 0;
        free_p((void*&)d_candidate_w_tile_);
        free_p((void*&)d_candidate_b_tile_);
        try {
            check_cuda(cudaMalloc(&d_candidate_w_tile_, static_cast<size_t>(tile_n) * out_hidden_dim_ * sizeof(float)));
            check_cuda(cudaMalloc(&d_candidate_b_tile_, static_cast<size_t>(tile_n) * sizeof(float)));
            candidate_tile_capacity_ = tile_n;
        } catch (...) {
            free_p((void*&)d_candidate_w_tile_);
            free_p((void*&)d_candidate_b_tile_);
            candidate_tile_capacity_ = 0;
            throw;
        }
    }

    const size_t dense_elems = static_cast<size_t>(batch_size) * static_cast<size_t>(tile_n);
    if (dense_elems > static_cast<size_t>(candidate_dense_rows_capacity_) || d_candidate_dense_scores_ == nullptr) {
        candidate_dense_rows_capacity_ = 0;
        free_p((void*&)d_candidate_dense_scores_);
        try {
            check_cuda(cudaMalloc(&d_candidate_dense_scores_, dense_elems * sizeof(float)));
            if (dense_elems > static_cast<size_t>(std::numeric_limits<int>::max())) {
                throw std::runtime_error("NeuGN candidate dense workspace exceeds int capacity");
            }
            candidate_dense_rows_capacity_ = static_cast<int>(dense_elems);
        } catch (...) {
            free_p((void*&)d_candidate_dense_scores_);
            candidate_dense_rows_capacity_ = 0;
            throw;
        }
    }
}

void NeuGNCudaModel::run_candidate_output_projection(
    const float* h,
    int batch_size,
    const unsigned long long* d_candidate_offsets,
    const uint32_t* d_candidate_ids,
    unsigned long long row_offset,
    unsigned long long candidate_begin,
    unsigned long long candidate_end,
    float* d_candidate_scores,
    cudaStream_t stream)
{
    if (batch_size <= 0 || candidate_end <= candidate_begin) return;
    if (d_candidate_offsets == nullptr || d_candidate_ids == nullptr || d_candidate_scores == nullptr) {
        throw std::runtime_error("NeuGN candidate-only projection received null compact candidate buffers");
    }

    // Candidate-only scoring is usually extremely sparse: each compact candidate
    // belongs to a single partial-result row.  The packed Tensor Core path computes
    // a dense [batch_size, tile_candidates] matrix and then scatters only the
    // row-local slots, so it can over-compute by roughly batch_size.  Keep
    // --device-callable as a wrapper/device-function switch only; do not let it
    // implicitly force the packed dense Tensor Core candidate path.
    //
    // Default: direct sparse candidate scoring.
    // Force dense TC:   NEUGN_CANDIDATE_OUTPUT_MODE=tensorcore or tc
    // Heuristic auto:   NEUGN_CANDIDATE_OUTPUT_MODE=auto
    // Force direct:     NEUGN_CANDIDATE_OUTPUT_MODE=direct or sparse
    const bool force_tc = candidate_output_force_tensorcore();
    const bool force_direct = candidate_output_force_direct();
    const char* cand_mode = std::getenv("NEUGN_CANDIDATE_OUTPUT_MODE");
    const bool auto_tc = cand_mode != nullptr && std::string(cand_mode) == "auto";
    const int tc_max_overcompute = std::max(1, candidate_output_tensorcore_max_overcompute());
    const bool use_tensorcore_dense = force_tc || (auto_tc && !force_direct && batch_size <= tc_max_overcompute);
    const bool use_direct_sparse = !use_tensorcore_dense;
    if (use_direct_sparse) {
        if (device_callable_) {
            launch_device_callable_candidate_output_direct_scores_cuda(
                h,
                d_ow2_,
                d_ob2_,
                d_candidate_offsets,
                d_candidate_ids,
                row_offset,
                batch_size,
                vocab_,
                out_hidden_dim_,
                d_candidate_scores,
                stream);
        } else {
            launch_candidate_output_direct_scores(
                h,
                d_ow2_,
                d_ob2_,
                d_candidate_offsets,
                d_candidate_ids,
                row_offset,
                batch_size,
                vocab_,
                out_hidden_dim_,
                d_candidate_scores,
                stream);
        }
        return;
    }

    const int tile_size = std::max(1, candidate_output_tile_size());
    for (unsigned long long tile_begin = candidate_begin; tile_begin < candidate_end;) {
        const unsigned long long remaining = candidate_end - tile_begin;
        const int tile_n = static_cast<int>(std::min<unsigned long long>(
            static_cast<unsigned long long>(tile_size), remaining));

        ensure_candidate_output_capacity(batch_size, tile_n);

        if (device_callable_) {
            launch_device_callable_pack_candidate_output_weight_rows_cuda(
                d_ow2_,
                d_ob2_,
                d_candidate_ids,
                tile_begin,
                tile_n,
                vocab_,
                out_hidden_dim_,
                d_candidate_w_tile_,
                d_candidate_b_tile_,
                stream);
        } else {
            launch_pack_candidate_output_weight_rows(
                d_ow2_,
                d_ob2_,
                d_candidate_ids,
                tile_begin,
                tile_n,
                vocab_,
                out_hidden_dim_,
                d_candidate_w_tile_,
                d_candidate_b_tile_,
                stream);
        }

        run_linear(
            h,
            d_candidate_w_tile_,
            d_candidate_b_tile_,
            d_candidate_dense_scores_,
            batch_size,
            out_hidden_dim_,
            tile_n,
            stream);

        if (device_callable_) {
            launch_device_callable_scatter_candidate_output_scores_from_dense_cuda(
                d_candidate_dense_scores_,
                d_candidate_offsets,
                row_offset,
                batch_size,
                tile_begin,
                tile_n,
                d_candidate_scores,
                stream);
        } else {
            launch_scatter_candidate_output_scores_from_dense(
                d_candidate_dense_scores_,
                d_candidate_offsets,
                row_offset,
                batch_size,
                tile_begin,
                tile_n,
                d_candidate_scores,
                stream);
        }

        tile_begin += static_cast<unsigned long long>(tile_n);
    }
}


void NeuGNCudaModel::forward_batch_candidates_tf32_reference_from_device(
    const int64_t* sp,
    const int64_t* dp,
    int es,
    const int64_t* fid,
    int fs,
    const int64_t* tok,
    int ts,
    const int64_t* sub,
    int ss,
    const std::vector<int>& ec,
    const std::vector<int>& tm,
    int b,
    const unsigned long long* d_candidate_offsets,
    const uint32_t* d_candidate_ids,
    unsigned long long row_offset,
    unsigned long long candidate_begin,
    unsigned long long candidate_end,
    float* d_candidate_scores,
    cudaStream_t stream)
{
    if (fs <= 0 || ts <= 0 || es < fs) throw std::runtime_error("NeuGN TF32 reference input has invalid dynamic shape");
    prepare_runtime_shape(fs, ts, es - fs);
    ensure_batch_work_capacity(b);
    const int seq = 1 + token_len_;
    const int qkv_dim = dim_ + 2 * kv_dim_;

    int max_valid_rows = 0;
    bool all_rows_full = false;
    upload_batch_valid_rows(tm, b, max_valid_rows, all_rows_full, stream);
    const int* valid_rows_ptr = all_rows_full ? nullptr : d_b_valid_rows_;

    const int edge_count = ec.empty() ? es : ec[0];
    compute_encoder_cache_from_device(sp, dp, edge_count, fid, fs, stream);
    if (device_callable_) {
        launch_device_callable_batched_decoder_init_shared_graph_cuda(d_cached_graph_, tok, ts, sub, ss, d_tok_, d_node_, d_type_, d_pos_, d_b_masked_h_, b, token_len_, seq, dim_, stream);
    } else {
        launch_batched_decoder_init_shared_graph_kernel(d_cached_graph_, tok, ts, sub, ss, d_tok_, d_node_, d_type_, d_pos_, d_b_masked_h_, b, token_len_, seq, dim_, stream);
    }

    const int rows = b * seq;
    if (n_layers_ > 0) {
        if (device_callable_) {
            launch_device_callable_rmsnorm_cuda(d_b_masked_h_, d_attn_norm_w_[0], d_b_tmp_, rows, dim_, norm_eps_, stream);
        } else {
            launch_rmsnorm_kernel(d_b_masked_h_, d_attn_norm_w_[0], d_b_tmp_, rows, dim_, norm_eps_, stream);
        }
    }

    for (int l = 0; l < n_layers_; ++l) {
        run_linear(d_b_tmp_, d_wqkv_[l], nullptr, d_b_qkv_, rows, dim_, qkv_dim, stream);
        if (device_callable_) {
            launch_device_callable_batched_attention_packed_qkv_cuda(d_b_qkv_, d_b_ctx_, b, seq, n_heads_, kv_heads_, head_dim_, valid_rows_ptr, stream, max_valid_rows);
        } else {
            launch_batched_fused_attention_packed_qkv_kernel(d_b_qkv_, d_b_ctx_, b, seq, n_heads_, kv_heads_, head_dim_, valid_rows_ptr, stream);
        }
        run_linear(d_b_ctx_, d_wo_[l], nullptr, d_b_tmp_, rows, dim_, dim_, stream);

        if (device_callable_) {
            launch_device_callable_add_rmsnorm_cuda(d_b_masked_h_, d_b_tmp_, d_ffn_norm_w_[l], d_b_tmp_, rows, dim_, norm_eps_, stream);
        } else {
            launch_add_rmsnorm_kernel(d_b_masked_h_, d_b_tmp_, d_ffn_norm_w_[l], d_b_tmp_, rows, dim_, norm_eps_, stream);
        }

        bool ffn_fused = false;
        if (device_callable_) {
            ffn_fused = launch_device_callable_ffn_swiglu_cuda(d_b_tmp_, d_w13_[l], d_b_ffn_hidden_, rows, dim_, ffn_dim_, stream);
        }
        if (!ffn_fused) {
            run_linear(d_b_tmp_, d_w13_[l], nullptr, d_b_ffn13_, rows, dim_, 2 * ffn_dim_, stream);
            if (device_callable_) launch_device_callable_packed_swiglu_cuda(d_b_ffn13_, d_b_ffn_hidden_, rows, ffn_dim_, stream);
            else launch_packed_swiglu_kernel(d_b_ffn13_, d_b_ffn_hidden_, rows, ffn_dim_, stream);
        }
        run_linear(d_b_ffn_hidden_, d_w2_[l], nullptr, d_b_tmp_, rows, ffn_dim_, dim_, stream);

        if (l + 1 < n_layers_) {
            if (device_callable_) {
                launch_device_callable_add_rmsnorm_cuda(d_b_masked_h_, d_b_tmp_, d_attn_norm_w_[l + 1], d_b_tmp_, rows, dim_, norm_eps_, stream);
            } else {
                launch_add_rmsnorm_kernel(d_b_masked_h_, d_b_tmp_, d_attn_norm_w_[l + 1], d_b_tmp_, rows, dim_, norm_eps_, stream);
            }
        } else {
            if (device_callable_) {
                launch_device_callable_add_rmsnorm_copy_row_cuda(d_b_masked_h_, d_b_tmp_, d_norm_w_, d_b_tmp_, d_b_graph_, b, seq, 1, rows, dim_, norm_eps_, stream);
            } else {
                launch_add_rmsnorm_copy_row_kernel(d_b_masked_h_, d_b_tmp_, d_norm_w_, d_b_tmp_, d_b_graph_, b, seq, 1, rows, dim_, norm_eps_, stream);
            }
        }
    }

    run_linear_bias_gelu(d_b_graph_, d_ow0_, d_ob0_, d_b_ffn1_, b, dim_, out_hidden_dim_, stream);
    run_candidate_output_projection(
        d_b_ffn1_, b, d_candidate_offsets, d_candidate_ids, row_offset,
        candidate_begin, candidate_end, d_candidate_scores, stream);
}

void NeuGNCudaModel::compare_tf32_bf16_candidate_scores(
    const std::vector<float>& bf16_scores,
    const std::vector<float>& tf32_scores,
    const unsigned long long* d_candidate_offsets,
    unsigned long long row_offset,
    int batch_size,
    unsigned long long candidate_begin,
    unsigned long long candidate_end,
    cudaStream_t stream)
{
    if (bf16_scores.size() != tf32_scores.size() || bf16_scores.empty()) return;
    register_precision_compare_summary_once();
    auto& summary = precision_compare_summary();
    summary.topk = precision_compare_topk();

    std::vector<unsigned long long> offsets(static_cast<size_t>(batch_size) + 1u);
    check_cuda(cudaMemcpyAsync(offsets.data(), d_candidate_offsets + row_offset,
                               offsets.size() * sizeof(unsigned long long),
                               cudaMemcpyDeviceToHost, stream));
    check_cuda(cudaStreamSynchronize(stream));

    unsigned long long finite = 0;
    double sum_abs = 0.0, sum_sq = 0.0, sum_rel = 0.0, max_abs = 0.0;
    double sum_b = 0.0, sum_t = 0.0, sum_b2 = 0.0, sum_t2 = 0.0, sum_bt = 0.0;

    for (size_t i = 0; i < bf16_scores.size(); ++i) {
        const float b = bf16_scores[i];
        const float t = tf32_scores[i];
        if (!std::isfinite(b) || !std::isfinite(t)) continue;
        const double bd = static_cast<double>(b);
        const double td = static_cast<double>(t);
        const double diff = bd - td;
        const double ad = std::fabs(diff);
        sum_abs += ad;
        sum_sq += diff * diff;
        sum_rel += ad / (std::fabs(td) + 1e-6);
        max_abs = std::max(max_abs, ad);
        sum_b += bd;
        sum_t += td;
        sum_b2 += bd * bd;
        sum_t2 += td * td;
        sum_bt += bd * td;
        ++finite;
    }

    unsigned long long rows_with_candidates = 0;
    unsigned long long top1_match = 0;
    double topk_overlap_sum = 0.0;
    const int topk = summary.topk;
    for (int r = 0; r < batch_size; ++r) {
        const unsigned long long abs_begin = std::max(offsets[static_cast<size_t>(r)], candidate_begin);
        const unsigned long long abs_end = std::min(offsets[static_cast<size_t>(r + 1)], candidate_end);
        if (abs_end <= abs_begin) continue;
        const size_t begin = static_cast<size_t>(abs_begin - candidate_begin);
        const size_t end = static_cast<size_t>(abs_end - candidate_begin);
        const auto bf16_top = topk_indices_for_segment(bf16_scores, begin, end, topk);
        const auto tf32_top = topk_indices_for_segment(tf32_scores, begin, end, topk);
        if (bf16_top.empty() || tf32_top.empty()) continue;
        ++rows_with_candidates;
        if (bf16_top.front() == tf32_top.front()) ++top1_match;
        const int denom = std::min<int>(static_cast<int>(std::min(bf16_top.size(), tf32_top.size())), topk);
        if (denom > 0) {
            topk_overlap_sum += static_cast<double>(topk_intersection_count(bf16_top, tf32_top)) /
                                static_cast<double>(denom);
        }
    }

    summary.batches += 1;
    summary.candidates += static_cast<unsigned long long>(bf16_scores.size());
    summary.finite += finite;
    summary.rows += rows_with_candidates;
    summary.top1_match += top1_match;
    summary.sum_abs += sum_abs;
    summary.sum_sq += sum_sq;
    summary.sum_rel += sum_rel;
    summary.max_abs = std::max(summary.max_abs, max_abs);
    summary.sum_bf16 += sum_b;
    summary.sum_tf32 += sum_t;
    summary.sum_bf16_sq += sum_b2;
    summary.sum_tf32_sq += sum_t2;
    summary.sum_cross += sum_bt;
    summary.topk_overlap_sum += topk_overlap_sum;

    if (precision_compare_verbose() && finite > 0) {
        const double n = static_cast<double>(finite);
        const double mean_abs = sum_abs / n;
        const double rmse = std::sqrt(sum_sq / n);
        const double mean_rel = sum_rel / n;
        const double top1 = rows_with_candidates ? static_cast<double>(top1_match) / rows_with_candidates : 0.0;
        const double topk_overlap = rows_with_candidates ? topk_overlap_sum / rows_with_candidates : 0.0;
        std::cout << "[NeuGN precision compare batch] rows=" << batch_size
                  << " candidates=" << bf16_scores.size()
                  << " mean_abs=" << mean_abs
                  << " rmse=" << rmse
                  << " max_abs=" << max_abs
                  << " mean_rel=" << mean_rel
                  << " top1=" << top1
                  << " top" << topk << "=" << topk_overlap << "\n";
    }
}

void NeuGNCudaModel::forward_batch_candidates_from_device(
    const int64_t* sp,
    const int64_t* dp,
    int es,
    const int64_t* fid,
    int fs,
    const int64_t* tok,
    int ts,
    const int64_t* sub,
    int ss,
    const std::vector<int>& ec,
    const std::vector<int>& tm,
    int b,
    const unsigned long long* d_candidate_offsets,
    const uint32_t* d_candidate_ids,
    unsigned long long row_offset,
    unsigned long long candidate_begin,
    unsigned long long candidate_end,
    float* d_candidate_scores,
    cudaStream_t stream)
{
    if (fs <= 0 || ts <= 0 || es < fs) throw std::runtime_error("NeuGN batch input has invalid dynamic shape");
    prepare_runtime_shape(fs, ts, es - fs);
    ensure_batch_work_capacity(b);
    int seq = 1 + token_len_;
    int qkv_dim = dim_ + 2 * kv_dim_;
    int max_valid_rows = 0;
    bool all_rows_full = false;
    upload_batch_valid_rows(tm, b, max_valid_rows, all_rows_full, stream);
    const int* valid_rows_ptr = all_rows_full ? nullptr : d_b_valid_rows_;

    const int edge_count = ec.empty() ? es : ec[0];
    compute_encoder_cache_from_device(sp, dp, edge_count, fid, fs, stream);
    if (device_callable_) {
        launch_device_callable_batched_decoder_init_shared_graph_cuda(d_cached_graph_, tok, ts, sub, ss, d_tok_, d_node_, d_type_, d_pos_, d_b_masked_h_, b, token_len_, seq, dim_, stream);
    } else {
        launch_batched_decoder_init_shared_graph_kernel(d_cached_graph_, tok, ts, sub, ss, d_tok_, d_node_, d_type_, d_pos_, d_b_masked_h_, b, token_len_, seq, dim_, stream);
    }

    const int rows = b * seq;
    if (n_layers_ > 0) {
        if (lowp_storage_enabled()) {
            launch_device_callable_rmsnorm_lowp_cuda(
                d_b_masked_h_, d_attn_norm_w_[0], d_b_tmp_, d_b_tmp_lowp_,
                rows, dim_, norm_eps_, lowp_storage_kind_, stream);
        } else if (device_callable_) {
            launch_device_callable_rmsnorm_cuda(d_b_masked_h_, d_attn_norm_w_[0], d_b_tmp_, rows, dim_, norm_eps_, stream);
        } else {
            launch_rmsnorm_kernel(d_b_masked_h_, d_attn_norm_w_[0], d_b_tmp_, rows, dim_, norm_eps_, stream);
        }
    }

    for(int l=0; l<n_layers_; ++l) {
        if (lowp_storage_enabled()) {
            run_linear_lowp(d_b_tmp_lowp_, d_wqkv_lowp_[l], nullptr, d_b_qkv_, rows, dim_, qkv_dim, NeuGNLinearAct::None, stream);
        } else {
            run_linear(d_b_tmp_, d_wqkv_[l], nullptr, d_b_qkv_, rows, dim_, qkv_dim, stream);
        }
        if (device_callable_ && lowp_storage_enabled()) {
            launch_device_callable_batched_attention_packed_qkv_lowp_ctx_cuda(
                d_b_qkv_, d_b_ctx_, d_b_ctx_lowp_, b, seq, n_heads_, kv_heads_,
                head_dim_, valid_rows_ptr, lowp_storage_kind_, stream, max_valid_rows);
        } else if (device_callable_) {
            launch_device_callable_batched_attention_packed_qkv_cuda(d_b_qkv_, d_b_ctx_, b, seq, n_heads_, kv_heads_, head_dim_, valid_rows_ptr, stream, max_valid_rows);
        } else {
            launch_batched_fused_attention_packed_qkv_kernel(d_b_qkv_, d_b_ctx_, b, seq, n_heads_, kv_heads_, head_dim_, valid_rows_ptr, stream);
        }

        if (lowp_storage_enabled()) {
            if (!device_callable_) convert_float_to_lowp(d_b_ctx_, d_b_ctx_lowp_, rows * dim_, stream);
            run_linear_lowp(d_b_ctx_lowp_, d_wo_lowp_[l], nullptr, d_b_tmp_, rows, dim_, dim_, NeuGNLinearAct::None, stream);
        } else {
            run_linear(d_b_ctx_, d_wo_[l], nullptr, d_b_tmp_, rows, dim_, dim_, stream);
        }
        if (lowp_storage_enabled()) {
            launch_device_callable_add_rmsnorm_lowp_cuda(
                d_b_masked_h_, d_b_tmp_, d_ffn_norm_w_[l], d_b_tmp_, d_b_tmp_lowp_,
                rows, dim_, norm_eps_, lowp_storage_kind_, stream);
        } else if (device_callable_) {
            launch_device_callable_add_rmsnorm_cuda(d_b_masked_h_, d_b_tmp_, d_ffn_norm_w_[l], d_b_tmp_, rows, dim_, norm_eps_, stream);
        } else {
            launch_add_rmsnorm_kernel(d_b_masked_h_, d_b_tmp_, d_ffn_norm_w_[l], d_b_tmp_, rows, dim_, norm_eps_, stream);
        }

        bool ffn_fused = false;
        if (lowp_storage_enabled()) {
            ffn_fused = launch_device_callable_ffn_swiglu_lowp_cuda(
                d_b_tmp_lowp_, d_w13_lowp_[l], nullptr, d_b_ffn_hidden_lowp_,
                rows, dim_, ffn_dim_, lowp_storage_kind_, stream);
            if (!ffn_fused) {
                throw std::runtime_error("storage-lowp fused FFN failed to launch; refusing to fall back to online conversion or split SwiGLU");
            }
        } else if (device_callable_) {
            ffn_fused = launch_device_callable_ffn_swiglu_cuda(
                d_b_tmp_, d_w13_[l], d_b_ffn_hidden_, rows, dim_, ffn_dim_, stream);
        }
        if (!ffn_fused) {
            run_linear(d_b_tmp_, d_w13_[l], nullptr, d_b_ffn13_, rows, dim_, 2 * ffn_dim_, stream);
            if (device_callable_) {
                launch_device_callable_packed_swiglu_cuda(d_b_ffn13_, d_b_ffn_hidden_, rows, ffn_dim_, stream);
            } else {
                launch_packed_swiglu_kernel(d_b_ffn13_, d_b_ffn_hidden_, rows, ffn_dim_, stream);
            }
        }
        if (lowp_storage_enabled()) {
            run_linear_lowp(d_b_ffn_hidden_lowp_, d_w2_lowp_[l], nullptr, d_b_tmp_, rows, ffn_dim_, dim_, NeuGNLinearAct::None, stream);
        } else {
            run_linear(d_b_ffn_hidden_, d_w2_[l], nullptr, d_b_tmp_, rows, ffn_dim_, dim_, stream);
        }

        if (l + 1 < n_layers_) {
            if (lowp_storage_enabled()) {
                launch_device_callable_add_rmsnorm_lowp_cuda(
                    d_b_masked_h_, d_b_tmp_, d_attn_norm_w_[l + 1], d_b_tmp_, d_b_tmp_lowp_,
                    rows, dim_, norm_eps_, lowp_storage_kind_, stream);
            } else if (device_callable_) {
                launch_device_callable_add_rmsnorm_cuda(d_b_masked_h_, d_b_tmp_, d_attn_norm_w_[l + 1], d_b_tmp_, rows, dim_, norm_eps_, stream);
            } else {
                launch_add_rmsnorm_kernel(d_b_masked_h_, d_b_tmp_, d_attn_norm_w_[l + 1], d_b_tmp_, rows, dim_, norm_eps_, stream);
            }
        } else {
            if (lowp_storage_enabled()) {
                launch_device_callable_add_rmsnorm_copy_row_lowp_cuda(
                    d_b_masked_h_, d_b_tmp_, d_norm_w_, d_b_tmp_, d_b_tmp_lowp_,
                    d_b_graph_, d_b_graph_lowp_, b, seq, 1, rows, dim_, norm_eps_,
                    lowp_storage_kind_, stream);
            } else if (device_callable_) {
                launch_device_callable_add_rmsnorm_copy_row_cuda(d_b_masked_h_, d_b_tmp_, d_norm_w_, d_b_tmp_, d_b_graph_, b, seq, 1, rows, dim_, norm_eps_, stream);
            } else {
                launch_add_rmsnorm_copy_row_kernel(d_b_masked_h_, d_b_tmp_, d_norm_w_, d_b_tmp_, d_b_graph_, b, seq, 1, rows, dim_, norm_eps_, stream);
            }
        }
    }

    if (lowp_storage_enabled()) {
        run_linear_lowp(d_b_graph_lowp_, d_ow0_lowp_, d_ob0_, d_b_ffn1_, b, dim_, out_hidden_dim_, NeuGNLinearAct::Gelu, stream);
    } else {
        run_linear_bias_gelu(d_b_graph_, d_ow0_, d_ob0_, d_b_ffn1_, b, dim_, out_hidden_dim_, stream);
    }
    run_candidate_output_projection(
        d_b_ffn1_,
        b,
        d_candidate_offsets,
        d_candidate_ids,
        row_offset,
        candidate_begin,
        candidate_end,
        d_candidate_scores,
        stream);

    d_last_output_ = nullptr;
    output_shape_ = {b, 1, static_cast<int64_t>(candidate_end - candidate_begin)};
    output_host_.clear();

    if (lowp_storage_enabled() && precision_compare_enabled() && candidate_end > candidate_begin) {
        const size_t candidate_count = static_cast<size_t>(candidate_end - candidate_begin);
        std::vector<float> bf16_scores(candidate_count);
        std::vector<float> tf32_scores(candidate_count);
        check_cuda(cudaMemcpyAsync(bf16_scores.data(), d_candidate_scores + candidate_begin,
                                   candidate_count * sizeof(float), cudaMemcpyDeviceToHost, stream));
        check_cuda(cudaStreamSynchronize(stream));

        forward_batch_candidates_tf32_reference_from_device(
            sp, dp, es, fid, fs, tok, ts, sub, ss, ec, tm, b,
            d_candidate_offsets, d_candidate_ids, row_offset, candidate_begin,
            candidate_end, d_candidate_scores, stream);

        check_cuda(cudaMemcpyAsync(tf32_scores.data(), d_candidate_scores + candidate_begin,
                                   candidate_count * sizeof(float), cudaMemcpyDeviceToHost, stream));
        check_cuda(cudaStreamSynchronize(stream));

        compare_tf32_bf16_candidate_scores(
            bf16_scores, tf32_scores, d_candidate_offsets, row_offset, b,
            candidate_begin, candidate_end, stream);

        check_cuda(cudaMemcpyAsync(d_candidate_scores + candidate_begin, bf16_scores.data(),
                                   candidate_count * sizeof(float), cudaMemcpyHostToDevice, stream));
        check_cuda(cudaStreamSynchronize(stream));
    }
}

void NeuGNCudaModel::copy_encoder_cache_to_device(
    const int64_t* d_e_src,
    const int64_t* d_e_dst,
    int e_stride,
    const int64_t* d_f_id,
    int f_stride,
    float* d_graph_out,
    cudaStream_t stream)
{
    if (d_graph_out == nullptr) throw std::runtime_error("NeuGN encoder cache output buffer is null");
    if (f_stride <= 0 || e_stride < f_stride) throw std::runtime_error("NeuGN encoder cache input has invalid dynamic shape");
    if (num_nodes_ != f_stride) {
        throw std::runtime_error("NeuGN encoder cache requested before matching runtime shape was prepared");
    }
    // Different EGSM queries can share the same (num_nodes, edge_count) shape but
    // have different topology or labels.  The ordinary single-query path keeps
    // its encoder cache.  This MQ helper deliberately invalidates before each
    // copy so a cross-query batch never reuses another query's graph vector.
    invalidate_encoder_cache();
    compute_encoder_cache_from_device(d_e_src, d_e_dst, e_stride, d_f_id, f_stride, stream);
    check_cuda(cudaMemcpyAsync(d_graph_out, d_cached_graph_, static_cast<size_t>(dim_) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
}

void NeuGNCudaModel::forward_batch_candidates_from_precomputed_graph_device(
    const float* d_graph_rows,
    int runtime_num_nodes,
    const int64_t* tok,
    int ts,
    const int64_t* sub,
    int ss,
    const std::vector<int>& tm,
    int b,
    const unsigned long long* d_candidate_offsets,
    const uint32_t* d_candidate_ids,
    unsigned long long row_offset,
    unsigned long long candidate_begin,
    unsigned long long candidate_end,
    float* d_candidate_scores,
    cudaStream_t stream)
{
    if (d_graph_rows == nullptr) throw std::runtime_error("NeuGN precomputed graph batch is null");
    if (runtime_num_nodes <= 0) throw std::runtime_error("NeuGN precomputed graph batch has invalid runtime_num_nodes");
    if (ts <= 0 || ss <= 0 || b <= 0) throw std::runtime_error("NeuGN precomputed graph batch has invalid dynamic shape");
    if (ss != ts) throw std::runtime_error("NeuGN precomputed graph batch expects padded token and subnode strides to match");
    if (static_cast<int>(tm.size()) < b) throw std::runtime_error("NeuGN precomputed graph batch token mask is shorter than batch size");
    // The encoder has already been evaluated per source query.  Prepare only a
    // decoder/output runtime shape for the padded mixed-query batch.  Self-loop
    // encoder capacity is irrelevant here, so the directed edge count is zero.
    prepare_runtime_shape(runtime_num_nodes, ts, 0);
    ensure_batch_work_capacity(b);
    int seq = 1 + token_len_;
    int qkv_dim = dim_ + 2 * kv_dim_;
    int max_valid_rows = 0;
    bool all_rows_full = false;
    upload_batch_valid_rows(tm, b, max_valid_rows, all_rows_full, stream);
    const int* valid_rows_ptr = all_rows_full ? nullptr : d_b_valid_rows_;

    // d_graph_rows contains one encoder graph vector per decoder row.  Use the
    // generic batched decoder initializer even when device-callable kernels are
    // enabled; subsequent attention/linear/FFN kernels still use the selected
    // device-callable path.
    launch_batched_decoder_init_kernel(d_graph_rows, tok, ts, sub, ss, d_tok_, d_node_, d_type_, d_pos_, d_b_masked_h_, b, token_len_, seq, dim_, stream);

    const int rows = b * seq;
    if (n_layers_ > 0) {
        if (lowp_storage_enabled()) {
            launch_device_callable_rmsnorm_lowp_cuda(
                d_b_masked_h_, d_attn_norm_w_[0], d_b_tmp_, d_b_tmp_lowp_,
                rows, dim_, norm_eps_, lowp_storage_kind_, stream);
        } else if (device_callable_) {
            launch_device_callable_rmsnorm_cuda(d_b_masked_h_, d_attn_norm_w_[0], d_b_tmp_, rows, dim_, norm_eps_, stream);
        } else {
            launch_rmsnorm_kernel(d_b_masked_h_, d_attn_norm_w_[0], d_b_tmp_, rows, dim_, norm_eps_, stream);
        }
    }

    for(int l=0; l<n_layers_; ++l) {
        if (lowp_storage_enabled()) {
            run_linear_lowp(d_b_tmp_lowp_, d_wqkv_lowp_[l], nullptr, d_b_qkv_, rows, dim_, qkv_dim, NeuGNLinearAct::None, stream);
        } else {
            run_linear(d_b_tmp_, d_wqkv_[l], nullptr, d_b_qkv_, rows, dim_, qkv_dim, stream);
        }
        if (device_callable_ && lowp_storage_enabled()) {
            launch_device_callable_batched_attention_packed_qkv_lowp_ctx_cuda(
                d_b_qkv_, d_b_ctx_, d_b_ctx_lowp_, b, seq, n_heads_, kv_heads_,
                head_dim_, valid_rows_ptr, lowp_storage_kind_, stream, max_valid_rows);
        } else if (device_callable_) {
            launch_device_callable_batched_attention_packed_qkv_cuda(d_b_qkv_, d_b_ctx_, b, seq, n_heads_, kv_heads_, head_dim_, valid_rows_ptr, stream, max_valid_rows);
        } else {
            launch_batched_fused_attention_packed_qkv_kernel(d_b_qkv_, d_b_ctx_, b, seq, n_heads_, kv_heads_, head_dim_, valid_rows_ptr, stream);
        }

        if (lowp_storage_enabled()) {
            if (!device_callable_) convert_float_to_lowp(d_b_ctx_, d_b_ctx_lowp_, rows * dim_, stream);
            run_linear_lowp(d_b_ctx_lowp_, d_wo_lowp_[l], nullptr, d_b_tmp_, rows, dim_, dim_, NeuGNLinearAct::None, stream);
        } else {
            run_linear(d_b_ctx_, d_wo_[l], nullptr, d_b_tmp_, rows, dim_, dim_, stream);
        }
        if (lowp_storage_enabled()) {
            launch_device_callable_add_rmsnorm_lowp_cuda(
                d_b_masked_h_, d_b_tmp_, d_ffn_norm_w_[l], d_b_tmp_, d_b_tmp_lowp_,
                rows, dim_, norm_eps_, lowp_storage_kind_, stream);
        } else if (device_callable_) {
            launch_device_callable_add_rmsnorm_cuda(d_b_masked_h_, d_b_tmp_, d_ffn_norm_w_[l], d_b_tmp_, rows, dim_, norm_eps_, stream);
        } else {
            launch_add_rmsnorm_kernel(d_b_masked_h_, d_b_tmp_, d_ffn_norm_w_[l], d_b_tmp_, rows, dim_, norm_eps_, stream);
        }

        bool ffn_fused = false;
        if (lowp_storage_enabled()) {
            ffn_fused = launch_device_callable_ffn_swiglu_lowp_cuda(
                d_b_tmp_lowp_, d_w13_lowp_[l], nullptr, d_b_ffn_hidden_lowp_,
                rows, dim_, ffn_dim_, lowp_storage_kind_, stream);
            if (!ffn_fused) {
                throw std::runtime_error("storage-lowp fused FFN failed to launch; refusing to fall back to online conversion or split SwiGLU");
            }
        } else if (device_callable_) {
            ffn_fused = launch_device_callable_ffn_swiglu_cuda(
                d_b_tmp_, d_w13_[l], d_b_ffn_hidden_, rows, dim_, ffn_dim_, stream);
        }
        if (!ffn_fused) {
            run_linear(d_b_tmp_, d_w13_[l], nullptr, d_b_ffn13_, rows, dim_, 2 * ffn_dim_, stream);
            if (device_callable_) {
                launch_device_callable_packed_swiglu_cuda(d_b_ffn13_, d_b_ffn_hidden_, rows, ffn_dim_, stream);
            } else {
                launch_packed_swiglu_kernel(d_b_ffn13_, d_b_ffn_hidden_, rows, ffn_dim_, stream);
            }
        }
        if (lowp_storage_enabled()) {
            run_linear_lowp(d_b_ffn_hidden_lowp_, d_w2_lowp_[l], nullptr, d_b_tmp_, rows, ffn_dim_, dim_, NeuGNLinearAct::None, stream);
        } else {
            run_linear(d_b_ffn_hidden_, d_w2_[l], nullptr, d_b_tmp_, rows, ffn_dim_, dim_, stream);
        }

        if (l + 1 < n_layers_) {
            if (lowp_storage_enabled()) {
                launch_device_callable_add_rmsnorm_lowp_cuda(
                    d_b_masked_h_, d_b_tmp_, d_attn_norm_w_[l + 1], d_b_tmp_, d_b_tmp_lowp_,
                    rows, dim_, norm_eps_, lowp_storage_kind_, stream);
            } else if (device_callable_) {
                launch_device_callable_add_rmsnorm_cuda(d_b_masked_h_, d_b_tmp_, d_attn_norm_w_[l + 1], d_b_tmp_, rows, dim_, norm_eps_, stream);
            } else {
                launch_add_rmsnorm_kernel(d_b_masked_h_, d_b_tmp_, d_attn_norm_w_[l + 1], d_b_tmp_, rows, dim_, norm_eps_, stream);
            }
        } else {
            if (lowp_storage_enabled()) {
                launch_device_callable_add_rmsnorm_copy_row_lowp_cuda(
                    d_b_masked_h_, d_b_tmp_, d_norm_w_, d_b_tmp_, d_b_tmp_lowp_,
                    d_b_graph_, d_b_graph_lowp_, b, seq, 1, rows, dim_, norm_eps_,
                    lowp_storage_kind_, stream);
            } else if (device_callable_) {
                launch_device_callable_add_rmsnorm_copy_row_cuda(d_b_masked_h_, d_b_tmp_, d_norm_w_, d_b_tmp_, d_b_graph_, b, seq, 1, rows, dim_, norm_eps_, stream);
            } else {
                launch_add_rmsnorm_copy_row_kernel(d_b_masked_h_, d_b_tmp_, d_norm_w_, d_b_tmp_, d_b_graph_, b, seq, 1, rows, dim_, norm_eps_, stream);
            }
        }
    }

    if (lowp_storage_enabled()) {
        run_linear_lowp(d_b_graph_lowp_, d_ow0_lowp_, d_ob0_, d_b_ffn1_, b, dim_, out_hidden_dim_, NeuGNLinearAct::Gelu, stream);
    } else {
        run_linear_bias_gelu(d_b_graph_, d_ow0_, d_ob0_, d_b_ffn1_, b, dim_, out_hidden_dim_, stream);
    }
    run_candidate_output_projection(
        d_b_ffn1_,
        b,
        d_candidate_offsets,
        d_candidate_ids,
        row_offset,
        candidate_begin,
        candidate_end,
        d_candidate_scores,
        stream);

    d_last_output_ = nullptr;
    output_shape_ = {b, 1, static_cast<int64_t>(candidate_end - candidate_begin)};
    output_host_.clear();
}

bool NeuGNCudaModel::precomputed_decoder_graph_matches(
    const float* graph_rows,
    const int64_t* tokens,
    int token_stride,
    const int64_t* subnodes,
    int sub_stride,
    const int* valid_rows,
    int runtime_num_nodes,
    int batch_size,
    int seq,
    int rows,
    int max_valid_rows) const
{
    const auto& g = precomputed_decoder_graph_;
    return g.exec != nullptr &&
           g.graph_rows == graph_rows &&
           g.tokens == tokens &&
           g.subnodes == subnodes &&
           g.valid_rows == valid_rows &&
           g.runtime_num_nodes == runtime_num_nodes &&
           g.token_stride == token_stride &&
           g.sub_stride == sub_stride &&
           g.batch_size == batch_size &&
           g.seq == seq &&
           g.rows == rows &&
           g.max_valid_rows == max_valid_rows &&
           g.lowp_kind == lowp_storage_kind_ &&
           g.device_callable == device_callable_ &&
           g.lowp == lowp_storage_enabled();
}

void NeuGNCudaModel::launch_precomputed_decoder_core(
    egsm_fusion::FusionContext* fusion_ctx,
    bool use_linear_fusion,
    const float* graph_rows,
    const int64_t* tokens,
    int token_stride,
    const int64_t* subnodes,
    int sub_stride,
    int batch_size,
    const int* valid_rows,
    int max_valid_rows,
    cudaStream_t stream)
{
    const int seq = 1 + token_len_;
    const int rows = batch_size * seq;
    const int qkv_dim = dim_ + 2 * kv_dim_;

    launch_batched_decoder_init_kernel(
        graph_rows, tokens, token_stride, subnodes, sub_stride,
        d_tok_, d_node_, d_type_, d_pos_, d_b_masked_h_,
        batch_size, token_len_, seq, dim_, stream);

    if (n_layers_ > 0) {
        if (lowp_storage_enabled()) {
            launch_device_callable_rmsnorm_lowp_cuda(
                d_b_masked_h_, d_attn_norm_w_[0], d_b_tmp_, d_b_tmp_lowp_,
                rows, dim_, norm_eps_, lowp_storage_kind_, stream);
        } else if (device_callable_) {
            launch_device_callable_rmsnorm_cuda(d_b_masked_h_, d_attn_norm_w_[0], d_b_tmp_, rows, dim_, norm_eps_, stream);
        } else {
            launch_rmsnorm_kernel(d_b_masked_h_, d_attn_norm_w_[0], d_b_tmp_, rows, dim_, norm_eps_, stream);
        }
    }

    for (int l = 0; l < n_layers_; ++l) {
        if (lowp_storage_enabled()) {
            if (use_linear_fusion) {
                run_linear_lowp_fusion(fusion_ctx, d_b_tmp_lowp_, d_wqkv_lowp_[l], nullptr, d_b_qkv_, rows, dim_, qkv_dim, NeuGNLinearAct::None, stream);
            } else {
                run_linear_lowp(d_b_tmp_lowp_, d_wqkv_lowp_[l], nullptr, d_b_qkv_, rows, dim_, qkv_dim, NeuGNLinearAct::None, stream);
            }
        } else {
            run_linear(d_b_tmp_, d_wqkv_[l], nullptr, d_b_qkv_, rows, dim_, qkv_dim, stream);
        }

        if (device_callable_ && lowp_storage_enabled()) {
            launch_device_callable_batched_attention_packed_qkv_lowp_ctx_cuda(
                d_b_qkv_, d_b_ctx_, d_b_ctx_lowp_, batch_size, seq, n_heads_, kv_heads_,
                head_dim_, valid_rows, lowp_storage_kind_, stream, max_valid_rows);
        } else if (device_callable_) {
            launch_device_callable_batched_attention_packed_qkv_cuda(
                d_b_qkv_, d_b_ctx_, batch_size, seq, n_heads_, kv_heads_, head_dim_,
                valid_rows, stream, max_valid_rows);
        } else {
            launch_batched_fused_attention_packed_qkv_kernel(
                d_b_qkv_, d_b_ctx_, batch_size, seq, n_heads_, kv_heads_, head_dim_,
                valid_rows, stream);
        }

        if (lowp_storage_enabled()) {
            if (!device_callable_) convert_float_to_lowp(d_b_ctx_, d_b_ctx_lowp_, rows * dim_, stream);
            if (use_linear_fusion) {
                run_linear_lowp_fusion(fusion_ctx, d_b_ctx_lowp_, d_wo_lowp_[l], nullptr, d_b_tmp_, rows, dim_, dim_, NeuGNLinearAct::None, stream);
            } else {
                run_linear_lowp(d_b_ctx_lowp_, d_wo_lowp_[l], nullptr, d_b_tmp_, rows, dim_, dim_, NeuGNLinearAct::None, stream);
            }
        } else {
            run_linear(d_b_ctx_, d_wo_[l], nullptr, d_b_tmp_, rows, dim_, dim_, stream);
        }

        if (lowp_storage_enabled()) {
            launch_device_callable_add_rmsnorm_lowp_cuda(
                d_b_masked_h_, d_b_tmp_, d_ffn_norm_w_[l], d_b_tmp_, d_b_tmp_lowp_,
                rows, dim_, norm_eps_, lowp_storage_kind_, stream);
        } else if (device_callable_) {
            launch_device_callable_add_rmsnorm_cuda(d_b_masked_h_, d_b_tmp_, d_ffn_norm_w_[l], d_b_tmp_, rows, dim_, norm_eps_, stream);
        } else {
            launch_add_rmsnorm_kernel(d_b_masked_h_, d_b_tmp_, d_ffn_norm_w_[l], d_b_tmp_, rows, dim_, norm_eps_, stream);
        }

        bool ffn_fused = false;
        if (lowp_storage_enabled()) {
            ffn_fused = launch_device_callable_ffn_swiglu_lowp_cuda(
                d_b_tmp_lowp_, d_w13_lowp_[l], nullptr, d_b_ffn_hidden_lowp_,
                rows, dim_, ffn_dim_, lowp_storage_kind_, stream);
            if (!ffn_fused) {
                throw std::runtime_error("storage-lowp fused FFN failed to launch; refusing to fall back to online conversion or split SwiGLU");
            }
        } else if (device_callable_) {
            ffn_fused = launch_device_callable_ffn_swiglu_cuda(
                d_b_tmp_, d_w13_[l], d_b_ffn_hidden_, rows, dim_, ffn_dim_, stream);
        }
        if (!ffn_fused) {
            run_linear(d_b_tmp_, d_w13_[l], nullptr, d_b_ffn13_, rows, dim_, 2 * ffn_dim_, stream);
            if (device_callable_) {
                launch_device_callable_packed_swiglu_cuda(d_b_ffn13_, d_b_ffn_hidden_, rows, ffn_dim_, stream);
            } else {
                launch_packed_swiglu_kernel(d_b_ffn13_, d_b_ffn_hidden_, rows, ffn_dim_, stream);
            }
        }

        if (lowp_storage_enabled()) {
            if (use_linear_fusion) {
                run_linear_lowp_fusion(fusion_ctx, d_b_ffn_hidden_lowp_, d_w2_lowp_[l], nullptr, d_b_tmp_, rows, ffn_dim_, dim_, NeuGNLinearAct::None, stream);
            } else {
                run_linear_lowp(d_b_ffn_hidden_lowp_, d_w2_lowp_[l], nullptr, d_b_tmp_, rows, ffn_dim_, dim_, NeuGNLinearAct::None, stream);
            }
        } else {
            run_linear(d_b_ffn_hidden_, d_w2_[l], nullptr, d_b_tmp_, rows, ffn_dim_, dim_, stream);
        }

        if (l + 1 < n_layers_) {
            if (lowp_storage_enabled()) {
                launch_device_callable_add_rmsnorm_lowp_cuda(
                    d_b_masked_h_, d_b_tmp_, d_attn_norm_w_[l + 1], d_b_tmp_, d_b_tmp_lowp_,
                    rows, dim_, norm_eps_, lowp_storage_kind_, stream);
            } else if (device_callable_) {
                launch_device_callable_add_rmsnorm_cuda(d_b_masked_h_, d_b_tmp_, d_attn_norm_w_[l + 1], d_b_tmp_, rows, dim_, norm_eps_, stream);
            } else {
                launch_add_rmsnorm_kernel(d_b_masked_h_, d_b_tmp_, d_attn_norm_w_[l + 1], d_b_tmp_, rows, dim_, norm_eps_, stream);
            }
        } else {
            if (lowp_storage_enabled()) {
                launch_device_callable_add_rmsnorm_copy_row_lowp_cuda(
                    d_b_masked_h_, d_b_tmp_, d_norm_w_, d_b_tmp_, d_b_tmp_lowp_,
                    d_b_graph_, d_b_graph_lowp_, batch_size, seq, 1, rows, dim_, norm_eps_,
                    lowp_storage_kind_, stream);
            } else if (device_callable_) {
                launch_device_callable_add_rmsnorm_copy_row_cuda(
                    d_b_masked_h_, d_b_tmp_, d_norm_w_, d_b_tmp_, d_b_graph_,
                    batch_size, seq, 1, rows, dim_, norm_eps_, stream);
            } else {
                launch_add_rmsnorm_copy_row_kernel(
                    d_b_masked_h_, d_b_tmp_, d_norm_w_, d_b_tmp_, d_b_graph_,
                    batch_size, seq, 1, rows, dim_, norm_eps_, stream);
            }
        }
    }

    if (lowp_storage_enabled()) {
        if (use_linear_fusion) {
            run_linear_lowp_fusion(fusion_ctx, d_b_graph_lowp_, d_ow0_lowp_, d_ob0_, d_b_ffn1_, batch_size, dim_, out_hidden_dim_, NeuGNLinearAct::Gelu, stream);
        } else {
            run_linear_lowp(d_b_graph_lowp_, d_ow0_lowp_, d_ob0_, d_b_ffn1_, batch_size, dim_, out_hidden_dim_, NeuGNLinearAct::Gelu, stream);
        }
    } else {
        run_linear_bias_gelu(d_b_graph_, d_ow0_, d_ob0_, d_b_ffn1_, batch_size, dim_, out_hidden_dim_, stream);
    }
}

bool NeuGNCudaModel::try_launch_precomputed_decoder_graph(
    egsm_fusion::FusionContext* fusion_ctx,
    const float* graph_rows,
    const int64_t* tokens,
    int token_stride,
    const int64_t* subnodes,
    int sub_stride,
    int batch_size,
    const int* valid_rows,
    int runtime_num_nodes,
    int seq,
    int rows,
    int max_valid_rows,
    cudaStream_t stream)
{
    if (!lowp_storage_enabled() || batch_size <= 0 || n_layers_ <= 0) return false;
    cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &capture_status) != cudaSuccess ||
        capture_status != cudaStreamCaptureStatusNone) {
        cudaGetLastError();
        return false;
    }
    if (precomputed_decoder_graph_matches(
            graph_rows, tokens, token_stride, subnodes, sub_stride, valid_rows,
            runtime_num_nodes, batch_size, seq, rows, max_valid_rows)) {
        check_cuda(cudaGraphLaunch(precomputed_decoder_graph_.exec, stream));
        return true;
    }

    clear_precomputed_decoder_graph();
    bool capture_region_entered = false;
    if (fusion_ctx != nullptr && fusion_ctx->enter_cuda_graph_capture_region != nullptr) {
        fusion_ctx->enter_cuda_graph_capture_region(fusion_ctx->user_data);
        capture_region_entered = true;
    }
    auto leave_capture_region = [&]() {
        if (capture_region_entered &&
            fusion_ctx != nullptr &&
            fusion_ctx->leave_cuda_graph_capture_region != nullptr) {
            fusion_ctx->leave_cuda_graph_capture_region(fusion_ctx->user_data);
            capture_region_entered = false;
        }
    };
    // The MQ pipeline may preload the next query and build HashedTrie/CUB
    // workspaces while this producer stream captures the NeuGN decoder.  Those
    // operations use cudaMalloc/cudaDeviceSynchronize on other/default streams,
    // so Global/ThreadLocal capture modes can reject them even though they are
    // not part of this graph.  Relaxed mode keeps the graph limited to `stream`
    // and allows the rest of the pipeline to keep running.
    cudaError_t begin_status = cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed);
    if (begin_status != cudaSuccess) {
        leave_capture_region();
        return false;
    }

    cudaGraph_t captured_graph = nullptr;
    try {
        launch_precomputed_decoder_core(
            nullptr, false, graph_rows, tokens, token_stride, subnodes, sub_stride,
            batch_size, valid_rows, max_valid_rows, stream);
    } catch (...) {
        cudaStreamEndCapture(stream, &captured_graph);
        if (captured_graph) cudaGraphDestroy(captured_graph);
        cudaGetLastError();
        leave_capture_region();
        return false;
    }

    cudaError_t end_status = cudaStreamEndCapture(stream, &captured_graph);
    leave_capture_region();
    if (end_status != cudaSuccess || captured_graph == nullptr) {
        if (captured_graph) cudaGraphDestroy(captured_graph);
        cudaGetLastError();
        return false;
    }

    cudaGraphExec_t captured_exec = nullptr;
    cudaError_t instantiate_status = cudaGraphInstantiate(&captured_exec, captured_graph, nullptr, nullptr, 0);
    if (instantiate_status != cudaSuccess || captured_exec == nullptr) {
        cudaGraphDestroy(captured_graph);
        cudaGetLastError();
        return false;
    }

    precomputed_decoder_graph_.graph = captured_graph;
    precomputed_decoder_graph_.exec = captured_exec;
    precomputed_decoder_graph_.graph_rows = graph_rows;
    precomputed_decoder_graph_.tokens = tokens;
    precomputed_decoder_graph_.subnodes = subnodes;
    precomputed_decoder_graph_.valid_rows = valid_rows;
    precomputed_decoder_graph_.runtime_num_nodes = runtime_num_nodes;
    precomputed_decoder_graph_.token_stride = token_stride;
    precomputed_decoder_graph_.sub_stride = sub_stride;
    precomputed_decoder_graph_.batch_size = batch_size;
    precomputed_decoder_graph_.seq = seq;
    precomputed_decoder_graph_.rows = rows;
    precomputed_decoder_graph_.max_valid_rows = max_valid_rows;
    precomputed_decoder_graph_.lowp_kind = lowp_storage_kind_;
    precomputed_decoder_graph_.device_callable = device_callable_;
    precomputed_decoder_graph_.lowp = lowp_storage_enabled();

    check_cuda(cudaGraphLaunch(precomputed_decoder_graph_.exec, stream));
    return true;
}

void NeuGNCudaModel::forward_batch_candidates_fusion_from_precomputed_graph_device(
    egsm_fusion::FusionContext* fusion_ctx,
    const float* d_graph_rows,
    int runtime_num_nodes,
    const int64_t* tok,
    int ts,
    const int64_t* sub,
    int ss,
    const std::vector<int>& tm,
    int b,
    const unsigned long long* d_candidate_offsets,
    const uint32_t* d_candidate_ids,
    unsigned long long row_offset,
    unsigned long long candidate_begin,
    unsigned long long candidate_end,
    float* d_candidate_scores,
    cudaStream_t stream)
{
    if (d_graph_rows == nullptr) throw std::runtime_error("NeuGN precomputed graph batch is null");
    if (runtime_num_nodes <= 0) throw std::runtime_error("NeuGN precomputed graph batch has invalid runtime_num_nodes");
    if (ts <= 0 || ss <= 0 || b <= 0) throw std::runtime_error("NeuGN precomputed graph batch has invalid dynamic shape");
    if (ss != ts) throw std::runtime_error("NeuGN precomputed graph batch expects padded token and subnode strides to match");
    if (static_cast<int>(tm.size()) < b) throw std::runtime_error("NeuGN precomputed graph batch token mask is shorter than batch size");
    // The encoder has already been evaluated per source query.  Prepare only a
    // decoder/output runtime shape for the padded mixed-query batch.  Self-loop
    // encoder capacity is irrelevant here, so the directed edge count is zero.
    prepare_runtime_shape(runtime_num_nodes, ts, 0);
    ensure_batch_work_capacity(b);
    int seq = 1 + token_len_;
    int max_valid_rows = 0;
    bool all_rows_full = false;
    upload_batch_valid_rows(tm, b, max_valid_rows, all_rows_full, stream);
    const int* valid_rows_ptr = all_rows_full ? nullptr : d_b_valid_rows_;
    const int rows = b * seq;

    bool graph_replayed = false;
    const bool graph_allowed =
        fusion_ctx != nullptr &&
        fusion_ctx->enable_kernel_fusion &&
        fusion_ctx->allow_cuda_graph_replay != nullptr &&
        fusion_ctx->allow_cuda_graph_replay(fusion_ctx->user_data);
    if (graph_allowed) {
        graph_replayed = try_launch_precomputed_decoder_graph(
            fusion_ctx,
            d_graph_rows, tok, ts, sub, ss, b, valid_rows_ptr,
            runtime_num_nodes, seq, rows, max_valid_rows, stream);
        if (graph_replayed) {
            const unsigned long long linear_calls =
                lowp_storage_enabled() ? static_cast<unsigned long long>(n_layers_) * 3ull + 1ull : 0ull;
            fusion_ctx->linear_lowp_total_calls += linear_calls;
            fusion_ctx->linear_lowp_fallback_calls += linear_calls;
        }
    }
    if (!graph_replayed) {
        launch_precomputed_decoder_core(
            fusion_ctx,
            true,
            d_graph_rows,
            tok,
            ts,
            sub,
            ss,
            b,
            valid_rows_ptr,
            max_valid_rows,
            stream);
    }
    run_candidate_output_projection(
        d_b_ffn1_,
        b,
        d_candidate_offsets,
        d_candidate_ids,
        row_offset,
        candidate_begin,
        candidate_end,
        d_candidate_scores,
        stream);

    d_last_output_ = nullptr;
    output_shape_ = {b, 1, static_cast<int64_t>(candidate_end - candidate_begin)};
    output_host_.clear();
}

void NeuGNCudaModel::save_output(const std::string& path) const {
    if (output_host_.empty()) throw std::runtime_error("No host output available. Run forward with copy_to_host=true first.");
    write_binary_float32(path, output_host_);
}

std::vector<float> NeuGNCudaModel::first_values(int k) const {
    int n = std::min<int>(k, static_cast<int>(output_host_.size()));
    return std::vector<float>(output_host_.begin(), output_host_.begin() + n);
}
