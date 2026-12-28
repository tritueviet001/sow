// ---------------------------------------------------------------------------------------------
// sow_tmix_vres_gate_bf16 -- bf16 build of rwkv7_tmix_vres_gate_bf16_v1.cpp
//
// Vendored from BlinkDL/RWKV-LM, RWKV-v7/train_temp/cuda/rwkv7_tmix_vres_gate_bf16_v1.cpp (Apache-2.0, see NOTICE).
// // Replaces in the sow block: v = v + (v_first - v) * sigmoid(v0 + (xv@v1)@v2)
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
// The registered library name is sow_tmix_vres_gate_bf16 (torch.ops symbols are global).
// ---------------------------------------------------------------------------------------------
#include <torch/extension.h>

#include <vector>

torch::Tensor tmix_vres_gate_forward_cuda(
    torch::Tensor v,
    torch::Tensor v_first,
    torch::Tensor v0,
    torch::Tensor v12);

std::vector<torch::Tensor> tmix_vres_gate_backward_cuda(
    torch::Tensor grad_out,
    torch::Tensor v,
    torch::Tensor v_first,
    torch::Tensor v0,
    torch::Tensor v12);

namespace {

void check_bf16_cuda(const torch::Tensor& x, const char* name) {
    TORCH_CHECK(x.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(x.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(x.scalar_type() == torch::kBFloat16, name, " must be bf16");
}

} // namespace

torch::Tensor forward(
    torch::Tensor v,
    torch::Tensor v_first,
    torch::Tensor v0,
    torch::Tensor v12) {
    check_bf16_cuda(v, "v");
    check_bf16_cuda(v_first, "v_first");
    check_bf16_cuda(v0, "v0");
    check_bf16_cuda(v12, "v12");
    TORCH_CHECK(v.dim() == 3, "v must have shape [B, T, C]");
    TORCH_CHECK(v_first.sizes() == v.sizes(), "v_first shape mismatch");
    TORCH_CHECK(v12.sizes() == v.sizes(), "v12 shape mismatch");
    TORCH_CHECK(v0.numel() == v.size(2), "v0 must have C elements");
    return tmix_vres_gate_forward_cuda(v, v_first, v0, v12);
}

std::vector<torch::Tensor> backward(
    torch::Tensor grad_out,
    torch::Tensor v,
    torch::Tensor v_first,
    torch::Tensor v0,
    torch::Tensor v12) {
    check_bf16_cuda(grad_out, "grad_out");
    check_bf16_cuda(v, "v");
    check_bf16_cuda(v_first, "v_first");
    check_bf16_cuda(v0, "v0");
    check_bf16_cuda(v12, "v12");
    TORCH_CHECK(v.dim() == 3, "v must have shape [B, T, C]");
    TORCH_CHECK(grad_out.sizes() == v.sizes(), "grad_out shape mismatch");
    TORCH_CHECK(v_first.sizes() == v.sizes(), "v_first shape mismatch");
    TORCH_CHECK(v12.sizes() == v.sizes(), "v12 shape mismatch");
    TORCH_CHECK(v0.numel() == v.size(2), "v0 must have C elements");
    return tmix_vres_gate_backward_cuda(grad_out, v, v_first, v0, v12);
}


TORCH_LIBRARY(sow_tmix_vres_gate_bf16, m) {
    m.def("forward(Tensor v, Tensor v_first, Tensor v0, Tensor v12) -> Tensor");
    m.def("backward(Tensor grad_out, Tensor v, Tensor v_first, Tensor v0, Tensor v12) -> Tensor[]");
}

TORCH_LIBRARY_IMPL(sow_tmix_vres_gate_bf16, CUDA, m) {
    m.impl("forward", &forward);
    m.impl("backward", &backward);
}
