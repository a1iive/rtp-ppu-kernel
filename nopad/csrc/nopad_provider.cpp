#include <c10/core/DeviceGuard.h>
#include <pybind11/pybind11.h>
#include <torch/python.h>

#include <limits>
// The upstream grouped INT8 implementation uses ComputeBlockInfoKernelRuntime.
#include "jit_kernels/impls/fp8_gemm.hpp"
#include "jit_kernels/impls/m_grouped_int8_gemm.hpp"

namespace {

void grouped_int8_nopad(
    const std::pair<torch::Tensor, torch::Tensor>& a,
    const std::pair<torch::Tensor, torch::Tensor>& b,
    const torch::Tensor& output,
    const torch::Tensor& expert_ids,
    const torch::Tensor& expert_rows) {
    const auto& [lhs, lhs_scales] = a;
    const auto& [rhs, rhs_scales] = b;
    TORCH_CHECK(lhs.is_cuda(), "INT8 no-pad requires the PPU device");
    const c10::DeviceGuard device(lhs.device());
    TORCH_CHECK(lhs.dim() == 2 && rhs.dim() == 3 && output.dim() == 2,
                "expected [M,K], [E,N,K] and [M,N]");
    const auto m = lhs.size(0);
    const auto k = lhs.size(1);
    const auto e = rhs.size(0);
    const auto n = rhs.size(1);
    for (const auto* tensor : {&lhs, &lhs_scales, &rhs, &rhs_scales, &output,
                               &expert_ids, &expert_rows}) {
        TORCH_CHECK(tensor->device() == lhs.device() && tensor->is_contiguous(),
                    "all operands must be contiguous and on the same PPU device");
    }
    TORCH_CHECK(e > 0 && n > 0 && k > 0 &&
                    m <= std::numeric_limits<int>::max() &&
                    e <= std::numeric_limits<int>::max() &&
                    n <= std::numeric_limits<int>::max() &&
                    k <= std::numeric_limits<int>::max(),
                "invalid INT8 no-pad dimensions");
    TORCH_CHECK(rhs.size(2) == k && output.size(0) == m && output.size(1) == n &&
                    lhs_scales.sizes() == at::IntArrayRef({m, 1}) &&
                    rhs_scales.sizes() == at::IntArrayRef({e, n, 1}) &&
                    expert_ids.sizes() == at::IntArrayRef({m}) &&
                    expert_rows.sizes() == at::IntArrayRef({e}),
                "INT8 no-pad tensor layouts disagree");
    TORCH_CHECK(lhs.scalar_type() == at::kChar && rhs.scalar_type() == at::kChar &&
                    lhs_scales.scalar_type() == at::kFloat && rhs_scales.scalar_type() == at::kFloat &&
                    output.scalar_type() == at::kBFloat16 &&
                    expert_ids.scalar_type() == at::kInt && expert_rows.scalar_type() == at::kInt,
                "expected INT8 operands, FP32 scales, BF16 output and int32 routing metadata");
    if (m == 0) {
        return;
    }
    TORCH_CHECK(deep_gemm::device_runtime->get_arch_major() == 8,
                "unsupported PPU compute capability");
    deep_gemm::m_grouped_gemm_int8_int8_bf16_nt_nopad_impl(
        lhs, lhs_scales, rhs, rhs_scales, output, expert_ids,
        static_cast<int>(m), static_cast<int>(n), static_cast<int>(k),
        static_cast<int>(e), expert_rows, std::nullopt);
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("init", [](const std::string& library_root, const std::string& sdk_home) {
        deep_gemm::Compiler::prepare_init(library_root, sdk_home);
        deep_gemm::KernelRuntime::prepare_init(sdk_home);
        deep_gemm::IncludeParser::prepare_init(library_root);
    });
    m.def("grouped_int8_nopad", &grouped_int8_nopad);
    m.def("get_num_sms", [] { return deep_gemm::device_runtime->get_num_sms(); });
    m.def("set_num_sms", [](int num_sms) { deep_gemm::device_runtime->set_num_sms(num_sms); });
}
