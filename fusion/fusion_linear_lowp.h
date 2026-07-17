#ifndef EGSM_FUSION_LINEAR_LOWP_H
#define EGSM_FUSION_LINEAR_LOWP_H

#include <cuda_runtime.h>
#include <cstdint>

#include "neugn/kernels.cuh"

namespace egsm_fusion {

struct LinearLowpParams {
    const void* x_lowp = nullptr;
    const void* w_lowp = nullptr;
    const float* bias = nullptr;
    float* y = nullptr;

    int m = 0;
    int k = 0;
    int n = 0;

    NeuGNLinearAct act = NeuGNLinearAct::None;
    int lowp_kind = 0;
};

// Host-side fusion context for the NeuGN Linear interception path.
// main_fusion.cu installs try_run_fused_linear_postjoin.  Other executables do
// not install it and continue to use the original fallback path.
struct FusionContext {
    bool enable_kernel_fusion = false;

    unsigned long long linear_lowp_total_calls = 0ull;
    unsigned long long linear_lowp_fallback_calls = 0ull;
    unsigned long long linear_lowp_fused_calls = 0ull;
    unsigned long long linear_lowp_fusion_miss_calls = 0ull;

    void* user_data = nullptr;
    bool (*allow_cuda_graph_replay)(void* user_data) = nullptr;
    void (*enter_cuda_graph_capture_region)(void* user_data) = nullptr;
    void (*leave_cuda_graph_capture_region)(void* user_data) = nullptr;
    bool (*try_run_fused_linear_postjoin)(
        void* user_data,
        const LinearLowpParams& linear,
        cudaStream_t stream) = nullptr;
};

void run_linear_lowp_or_fused(
    FusionContext* fusion_ctx,
    const LinearLowpParams& linear,
    cudaStream_t stream = 0);

} // namespace egsm_fusion

#endif // EGSM_FUSION_LINEAR_LOWP_H
