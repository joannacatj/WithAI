#pragma once

#include "tensor_io.hpp"
#include "kernels.cuh"
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <string>
#include <unordered_map>
#include <vector>
#include <cstdint>

namespace egsm_fusion { struct FusionContext; }

class NeuGNCudaModel {
public:
    NeuGNCudaModel() = default;
    ~NeuGNCudaModel();

    NeuGNCudaModel(const NeuGNCudaModel&) = delete;
    NeuGNCudaModel& operator=(const NeuGNCudaModel&) = delete;

    void load(const std::string& export_dir);
    void load_model(const std::string& export_dir);
    void set_use_cublas(bool use_cublas) { use_cublas_ = use_cublas; }
    bool use_cublas() const { return use_cublas_; }
    void set_device_callable(bool device_callable) { device_callable_ = device_callable; }
    bool device_callable() const { return device_callable_; }
    void set_input_from_host(const std::vector<int64_t>& e_src, const std::vector<int64_t>& e_dst, const std::vector<int64_t>& f_id, const std::vector<int64_t>& tokens, const std::vector<int64_t>& sub_ids, const std::vector<int64_t>& t_mask);

    void set_input_from_host_edge_index(
        const std::vector<int64_t>& edge_index_2row_flat,
        const std::vector<int64_t>& feat_id,
        const std::vector<int64_t>& tokens,
        const std::vector<int64_t>& subnode_ids,
        const std::vector<int64_t>& token_mask_len
    );

    void forward_full_model();
    void forward_batch_from_device(const int64_t* d_e_src, const int64_t* d_e_dst, int e_stride, const int64_t* d_f_id, int f_stride, const int64_t* d_tokens, int t_stride, const int64_t* d_sub, int s_stride, const std::vector<int>& e_counts, const std::vector<int>& t_masks, int batch_size, bool copy_to_host = true, cudaStream_t stream = 0);

    // Candidate-only output projection for --no-all. This keeps all trained
    // full-vocab output parameters unchanged, but computes only scores for
    // compact candidate slots [candidate_begin, candidate_end). The final
    // projection is performed as tiled dense GEMMs over packed W_out rows, so
    // --no-cublas still uses the custom Tensor Core/CUDA linear path.
    void forward_batch_candidates_from_device(
        const int64_t* d_e_src, const int64_t* d_e_dst, int e_stride,
        const int64_t* d_f_id, int f_stride,
        const int64_t* d_tokens, int t_stride,
        const int64_t* d_sub, int s_stride,
        const std::vector<int>& e_counts,
        const std::vector<int>& t_masks,
        int batch_size,
        const unsigned long long* d_candidate_offsets,
        const uint32_t* d_candidate_ids,
        unsigned long long row_offset,
        unsigned long long candidate_begin,
        unsigned long long candidate_end,
        float* d_candidate_scores,
        cudaStream_t stream = 0);

    // Multi-query prefix batching support.  A caller may precompute one encoder
    // graph vector per row and then run the decoder/output projection as one
    // larger batch.  This keeps the single-query path unchanged while allowing
    // EGSM_mq_realctx to merge NeuGN prefix chunks from multiple active slots.
    int hidden_dim() const { return dim_; }
    void copy_encoder_cache_to_device(
        const int64_t* d_e_src, const int64_t* d_e_dst, int e_stride,
        const int64_t* d_f_id, int f_stride,
        float* d_graph_out,
        cudaStream_t stream = 0);

    void forward_batch_candidates_from_precomputed_graph_device(
        const float* d_graph_rows,
        int runtime_num_nodes,
        const int64_t* d_tokens, int t_stride,
        const int64_t* d_sub, int s_stride,
        const std::vector<int>& t_masks,
        int batch_size,
        const unsigned long long* d_candidate_offsets,
        const uint32_t* d_candidate_ids,
        unsigned long long row_offset,
        unsigned long long candidate_begin,
        unsigned long long candidate_end,
        float* d_candidate_scores,
        cudaStream_t stream = 0);

    // Fusion-aware version used only by main_fusion.cu.  The original
    // forward_batch_candidates_from_precomputed_graph_device remains unchanged
    // and is still used by main_multiquery_realctx.cu.
    void forward_batch_candidates_fusion_from_precomputed_graph_device(
        egsm_fusion::FusionContext* fusion_ctx,
        const float* d_graph_rows,
        int runtime_num_nodes,
        const int64_t* d_tokens, int t_stride,
        const int64_t* d_sub, int s_stride,
        const std::vector<int>& t_masks,
        int batch_size,
        const unsigned long long* d_candidate_offsets,
        const uint32_t* d_candidate_ids,
        unsigned long long row_offset,
        unsigned long long candidate_begin,
        unsigned long long candidate_end,
        float* d_candidate_scores,
        cudaStream_t stream = 0);

    void save_output(const std::string& path) const;
    std::vector<float> first_values(int k) const;

    const std::vector<int64_t>& output_shape() const { return output_shape_; }
    const std::vector<float>& output_values() const { return output_host_; }
    const float* device_output() const { return d_last_output_; }

    // Runtime shape. These values are set dynamically for the current query, not read from the export config.
    int num_nodes() const { return num_nodes_; }
    int token_len() const { return token_len_; }
    int vocab_size() const { return vocab_; }
    int max_edges_without_self_loops() const { return max_edges_without_self_loop_; }
    int max_edges_with_self_loops() const { return input_edge_capacity_; }

    // Prepare model work buffers for the current query.
    // directed_edges_without_self_loop is manager.query_.ecount_; self loops are appended internally.
    void prepare_runtime_shape(int query_num_nodes, int token_len, int directed_edges_without_self_loop);

    int token_vocab_size() const {
        auto it = manifest_.find("decoder.tok_embeddings.weight");
        if (it == manifest_.end() || it->second.shape.empty()) return 0;
        return static_cast<int>(it->second.shape[0]);
    }
    int subnode_vocab_size() const {
        auto it = manifest_.find("decoder.node_embeddings.ne");
        if (it == manifest_.end() || it->second.shape.empty()) return 0;
        return static_cast<int>(it->second.shape[0]);
    }
    int encoder_label_vocab_size() const {
        auto it = manifest_.find("encoder.value_embedding.weight");
        if (it == manifest_.end() || it->second.shape.empty()) return 0;
        return static_cast<int>(it->second.shape[0]);
    }
    int graph_value_num() const {
        auto it = config_.find("graph_value_num");
        if (it != config_.end()) return std::stoi(it->second);
        return encoder_label_vocab_size();
    }
    bool has_label_mapping() const { return !raw_label_to_encoder_id_.empty(); }
    uint32_t map_raw_label_to_encoder_id(uint32_t raw_label, uint32_t fallback_label) const;
    int position_vocab_size() const {
        // decoder.pos_embeddings.pe may be exported either as [pos_size, dim]
        // or as [1, pos_size, dim]. The CUDA kernels consume the flattened
        // buffer as a [pos_size, dim] table, so the capacity is the
        // second-to-last dimension when present, not blindly shape[0].
        auto it = manifest_.find("decoder.pos_embeddings.pe");
        if (it != manifest_.end() && !it->second.shape.empty()) {
            const auto& sh = it->second.shape;
            if (sh.size() >= 2) return static_cast<int>(sh[sh.size() - 2]);
            return static_cast<int>(sh[0]);
        }
        // Backward/alternative export fallback: some exports keep only pos_size
        // in config.txt. This is a capacity hint, not a query-size field.
        auto cfg = config_.find("pos_size");
        if (cfg != config_.end()) return std::stoi(cfg->second);
        return 0;
    }

    const NeuGNDeviceContext* get_device_context();

private:
    std::unordered_map<std::string, std::string> config_;
    std::unordered_map<std::string, TensorInfo> manifest_;
    std::unordered_map<uint32_t, uint32_t> raw_label_to_encoder_id_;
    std::string export_dir_;

    // Current runtime query shape. Exported config no longer fixes these values.
    int num_nodes_ = 0, token_len_ = 0, vocab_ = 0, max_edges_without_self_loop_ = 0, input_edge_capacity_ = 0;
    int dim_ = 0, enc_in_dim_ = 0, n_layers_ = 0, n_heads_ = 0, kv_heads_ = 0, kv_dim_ = 0, head_dim_ = 0, encoder_layers_ = 0, ffn_dim_ = 0, out_hidden_dim_ = 0;
    float norm_eps_ = 1e-5f;

    std::vector<int64_t> token_mask_len_h_;
    std::vector<int> h_b_valid_rows_;
    std::vector<float> output_host_;
    std::vector<int64_t> output_shape_;
    float* d_last_output_ = nullptr;

    int64_t *d_src_ = nullptr, *d_dst_ = nullptr, *d_feat_id_ = nullptr, *d_tokens_ = nullptr, *d_subnode_ = nullptr;
    int *d_deg_ = nullptr;
    float *d_h_ = nullptr, *d_tmp_ = nullptr, *d_graph_ = nullptr, *d_masked_h_ = nullptr;
    float *d_q_ = nullptr, *d_k_ = nullptr, *d_v_ = nullptr, *d_ctx_ = nullptr, *d_qkv_ = nullptr;
    float *d_ffn1_ = nullptr, *d_ffn3_ = nullptr, *d_ffn_hidden_ = nullptr, *d_ffn13_ = nullptr, *d_logits_ = nullptr;

    float *d_val_emb_ = nullptr, *d_tok_ = nullptr, *d_node_ = nullptr, *d_type_ = nullptr, *d_pos_ = nullptr, *d_norm_w_ = nullptr, *d_ow0_ = nullptr, *d_ob0_ = nullptr, *d_ow2_ = nullptr, *d_ob2_ = nullptr;
    std::vector<float*> d_enc_w_, d_enc_b_, d_attn_norm_w_, d_ffn_norm_w_, d_wq_, d_wk_, d_wv_, d_wo_, d_w1_, d_w2_, d_w3_;
    std::vector<float*> d_wqkv_, d_w13_;

    // Native storage-lowp decoder path.  These are BF16 copies created once
    // at model load time.  They replace the slow per-tile online conversion path.
    int lowp_storage_kind_ = 0; // 0=off, 2=BF16
    std::vector<void*> d_wqkv_lowp_, d_wo_lowp_, d_w13_lowp_, d_w2_lowp_;
    void *d_ow0_lowp_ = nullptr, *d_ow2_lowp_ = nullptr;


    int batch_capacity_ = 0, batch_work_capacity_ = 0;
    float *d_batch_logits_ = nullptr, *d_b_h_ = nullptr, *d_b_tmp_ = nullptr, *d_b_graph_ = nullptr, *d_b_masked_h_ = nullptr;
    float *d_b_q_ = nullptr, *d_b_k_ = nullptr, *d_b_v_ = nullptr, *d_b_ctx_ = nullptr, *d_b_qkv_ = nullptr;
    float *d_b_ffn1_ = nullptr, *d_b_ffn3_ = nullptr, *d_b_ffn_hidden_ = nullptr, *d_b_ffn13_ = nullptr;
    void *d_b_tmp_lowp_ = nullptr, *d_b_ctx_lowp_ = nullptr, *d_b_graph_lowp_ = nullptr;
    void *d_b_ffn_hidden_lowp_ = nullptr, *d_b_ffn1_lowp_ = nullptr;

    int *d_b_deg_ = nullptr, *d_b_edge_counts_ = nullptr, *d_b_valid_rows_ = nullptr;

    // Work buffers for candidate-only output projection. d_candidate_w_tile_
    // stores packed W_out[candidate_id] rows with shape [tile_n, out_hidden_dim_];
    // d_candidate_dense_scores_ stores temporary dense scores [batch, tile_n].
    float *d_candidate_w_tile_ = nullptr, *d_candidate_b_tile_ = nullptr, *d_candidate_dense_scores_ = nullptr;
    int candidate_tile_capacity_ = 0;
    int candidate_dense_rows_capacity_ = 0;

    // Query-level encoder cache. For a fixed EGSM query, graph topology and node labels
    // do not change across partial rows, groups, or layer steps. Cache the pooled GCN
    // encoder output [dim] once and reuse it for all batched decoder calls.
    float *d_cached_graph_ = nullptr;
    bool encoder_cache_valid_ = false;
    int encoder_cache_num_nodes_ = 0;
    int encoder_cache_edge_count_ = 0;

    NeuGNDeviceContext host_ctx_{};
    NeuGNDeviceContext* d_device_ctx_ = nullptr;
    cublasHandle_t cublas_handle_ = nullptr;
    bool use_cublas_ = true;
    bool device_callable_ = false;

    void sync_device_context();
    void clear_cuda();
    void allocate_work_buffers();
    void free_runtime_work_buffers();
    void load_resident_weights();
    void load_label_mapping();
    float* load_weight_to_device(const std::string& name);
    float* upload_weight_to_device(const std::vector<float>& data);
    void ensure_batch_output_capacity(int b);
    void ensure_batch_work_capacity(int b);
    void upload_batch_valid_rows(const std::vector<int>& token_mask_len, int b, int& max_valid_rows, bool& all_rows_full, cudaStream_t stream);
    void invalidate_encoder_cache();
    void ensure_encoder_cache_capacity();
    void compute_encoder_cache_from_device(const int64_t* src, const int64_t* dst, int edge_count_with_self_loops, const int64_t* feat_id, int feature_stride, cudaStream_t stream = 0);
    void forward_one_device(const int64_t* src, const int64_t* dst, int ec, const int64_t* fid, const int64_t* tok, const int64_t* sub, int vr, float* out);
    void ensure_candidate_output_capacity(int batch_size, int tile_n);
    int candidate_output_tile_size() const;
    int candidate_output_tensorcore_max_overcompute() const;
    bool candidate_output_force_tensorcore() const;
    bool candidate_output_force_direct() const;
    void run_candidate_output_projection(
        const float* h,
        int batch_size,
        const unsigned long long* d_candidate_offsets,
        const uint32_t* d_candidate_ids,
        unsigned long long row_offset,
        unsigned long long candidate_begin,
        unsigned long long candidate_end,
        float* d_candidate_scores,
        cudaStream_t stream = 0);

    void forward_batch_candidates_tf32_reference_from_device(
        const int64_t* d_e_src, const int64_t* d_e_dst, int e_stride,
        const int64_t* d_f_id, int f_stride,
        const int64_t* d_tokens, int t_stride,
        const int64_t* d_sub, int s_stride,
        const std::vector<int>& e_counts,
        const std::vector<int>& t_masks,
        int batch_size,
        const unsigned long long* d_candidate_offsets,
        const uint32_t* d_candidate_ids,
        unsigned long long row_offset,
        unsigned long long candidate_begin,
        unsigned long long candidate_end,
        float* d_candidate_scores,
        cudaStream_t stream = 0);

    void compare_tf32_bf16_candidate_scores(
        const std::vector<float>& bf16_scores,
        const std::vector<float>& tf32_scores,
        const unsigned long long* d_candidate_offsets,
        unsigned long long row_offset,
        int batch_size,
        unsigned long long candidate_begin,
        unsigned long long candidate_end,
        cudaStream_t stream = 0);

    struct PrecomputedDecoderGraphCache {
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        const float* graph_rows = nullptr;
        const int64_t* tokens = nullptr;
        const int64_t* subnodes = nullptr;
        const int* valid_rows = nullptr;
        int runtime_num_nodes = 0;
        int token_stride = 0;
        int sub_stride = 0;
        int batch_size = 0;
        int seq = 0;
        int rows = 0;
        int max_valid_rows = 0;
        int lowp_kind = 0;
        bool device_callable = false;
        bool lowp = false;
    };
    PrecomputedDecoderGraphCache precomputed_decoder_graph_;

    void clear_precomputed_decoder_graph();
    bool precomputed_decoder_graph_matches(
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
        int max_valid_rows) const;
    void launch_precomputed_decoder_core(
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
        cudaStream_t stream);
    bool try_launch_precomputed_decoder_graph(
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
        cudaStream_t stream);

    int parse_lowp_storage_kind() const;
    bool lowp_storage_enabled() const { return lowp_storage_kind_ != 0 && device_callable_ && !use_cublas_; }
    size_t lowp_storage_bytes(size_t elems) const;
    void* make_lowp_copy_from_device_float(const float* d_float, size_t elems);
    void* upload_weight_to_lowp_device(const std::vector<float>& data);
    void clear_lowp_weights();

    void run_linear_lowp(const void* x_lowp, const void* w_lowp, const float* b, float* y, int m, int k, int n, NeuGNLinearAct act, cudaStream_t stream = 0);
    void run_linear_lowp_fusion(egsm_fusion::FusionContext* fusion_ctx, const void* x_lowp, const void* w_lowp, const float* b, float* y, int m, int k, int n, NeuGNLinearAct act, cudaStream_t stream = 0);
    void convert_float_to_lowp(const float* x, void* x_lowp, int n, cudaStream_t stream = 0);

    void run_linear(const float* x, const float* w, const float* b, float* y, int m, int k, int n, cudaStream_t stream = 0);
    void run_linear_bias_relu(const float* x, const float* w, const float* b, float* y, int m, int k, int n, cudaStream_t stream = 0);
    void run_linear_bias_gelu(const float* x, const float* w, const float* b, float* y, int m, int k, int n, cudaStream_t stream = 0);
};
