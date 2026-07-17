#include "fusion/fusion_linear_lowp.h"

#include <stdexcept>

namespace egsm_fusion {

void run_linear_lowp_or_fused(
    FusionContext* fusion_ctx,
    const LinearLowpParams& linear,
    cudaStream_t stream) {
    if (linear.x_lowp == nullptr || linear.w_lowp == nullptr || linear.y == nullptr ||
        linear.m <= 0 || linear.k <= 0 || linear.n <= 0) {
        throw std::runtime_error("run_linear_lowp_or_fused received invalid LinearLowpParams");
    }

    if (fusion_ctx != nullptr) {
        ++fusion_ctx->linear_lowp_total_calls;
    }

    if (fusion_ctx != nullptr &&
        fusion_ctx->enable_kernel_fusion &&
        fusion_ctx->try_run_fused_linear_postjoin != nullptr) {
        const bool fused = fusion_ctx->try_run_fused_linear_postjoin(
            fusion_ctx->user_data,
            linear,
            stream);
        if (fused) {
            ++fusion_ctx->linear_lowp_fused_calls;
            return;
        }
        ++fusion_ctx->linear_lowp_fusion_miss_calls;
    }

    if (fusion_ctx != nullptr) {
        ++fusion_ctx->linear_lowp_fallback_calls;
    }

    launch_device_callable_linear_lowp_cuda(
        linear.x_lowp,
        linear.w_lowp,
        linear.bias,
        linear.y,
        linear.m,
        linear.k,
        linear.n,
        linear.act,
        linear.lowp_kind,
        stream);
}

} // namespace egsm_fusion
