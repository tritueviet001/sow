// ---------------------------------------------------------------------------------------------
// sow_tmix_a_gate_bf16 -- bf16 build of rwkv7_tmix_a_gate_bf16.cpp
//
// Vendored from BlinkDL/RWKV-LM, RWKV-v7/train_temp/cuda/rwkv7_tmix_a_gate_bf16.cpp (Apache-2.0, see NOTICE).
// // Replaces in the sow block: a = sigmoid(a0 + (xa@a1)@a2)
//
// bf16 is the dtype upstream ships -- these kernels were written for it. The 2.1 tree previously
// ran an fp16 port of the same sources; that port was retired because fp16's 5-bit exponent cannot
// hold this model's residual stream (RUNS.md 8). bf16 carries fp32's 8-bit exponent, so the cmix
// / recurrence activation that overflowed fp16 cannot overflow here.
//
// Two deviations from upstream, both dtype-independent, carried over from the retired fp16 port:
//  1. atomic_add_float2() issues two component-wise atomics instead of one atomicAdd(float2*),
//     which CUDA only provides for sm_90+. Targets sm_86 (RTX 3060); sm_75 (T4) has no bf16 and
//     never loads this extension.
//  2. the recurrence `y` / `dy` stay fp32 (the post-recurrence activation), matching the Python
//     buffer contract of the fp32 reference arm.
//
// The registered library name is sow_tmix_a_gate_bf16 (torch.ops symbols are global).
// ---------------------------------------------------------------------------------------------
#include <torch/extension.h>

#include <vector>

torch::Tensor tmix_a_gate_forward_cuda(
    torch::Tensor a0,
    torch::Tensor a12);

std::vector<torch::Tensor> tmix_a_gate_backward_cuda(
    torch::Tensor grad_out,
    torch::Tensor a0,
    torch::Tensor a12);

namespace {

void check_bf16_cuda(const torch::Tensor& x, const char* name) {
    TORCH_CHECK(x.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(x.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(x.scalar_type() == torch::kBFloat16, name, " must be bf16");
}

} // namespace

torch::Tensor forward(torch::Tensor a0, torch::Tensor a12) {
    check_bf16_cuda(a0, "a0");
    check_bf16_cuda(a12, "a12");
    TORCH_CHECK(a12.dim() == 3, "a12 must have shape [B, T, C]");
    TORCH_CHECK(a0.numel() == a12.size(2), "a0 must have C elements");
    return tmix_a_gate_forward_cuda(a0, a12);
}

std::vector<torch::Tensor> backward(torch::Tensor grad_out, torch::Tensor a0, torch::Tensor a12) {
    check_bf16_cuda(grad_out, "grad_out");
    check_bf16_cuda(a0, "a0");
    check_bf16_cuda(a12, "a12");
    TORCH_CHECK(a12.dim() == 3, "a12 must have shape [B, T, C]");
    TORCH_CHECK(grad_out.sizes() == a12.sizes(), "grad_out shape mismatch");
    TORCH_CHECK(a0.numel() == a12.size(2), "a0 must have C elements");
    return tmix_a_gate_backward_cuda(grad_out, a0, a12);
}


TORCH_LIBRARY(sow_tmix_a_gate_bf16, m) {
    m.def("forward(Tensor a0, Tensor a12) -> Tensor");
    m.def("backward(Tensor grad_out, Tensor a0, Tensor a12) -> Tensor[]");
}

TORCH_LIBRARY_IMPL(sow_tmix_a_gate_bf16, CUDA, m) {
    m.impl("forward", &forward);
    m.impl("backward", &backward);
}
