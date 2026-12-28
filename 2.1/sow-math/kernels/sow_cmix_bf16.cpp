// ---------------------------------------------------------------------------------------------
// sow_cmix_bf16 -- bf16 build of rwkv7_cmix_bf16_v5.cpp
//
// Vendored from BlinkDL/RWKV-LM, RWKV-v7/train_temp/cuda/rwkv7_cmix_bf16_v5.cpp (Apache-2.0, see NOTICE).
// // Replaces in the sow block: the whole SowChannelMix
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
// The registered library name is sow_cmix_bf16 (torch.ops symbols are global).
// ---------------------------------------------------------------------------------------------
#include <torch/extension.h>

#include <vector>

std::vector<torch::Tensor> cmix_layer_forward_v5_cuda(
    torch::Tensor x,
    torch::Tensor x_k,
    torch::Tensor key_weight,
    torch::Tensor value_weight);
std::vector<torch::Tensor> cmix_layer_backward_v5_cuda(
    torch::Tensor grad_out,
    torch::Tensor x,
    torch::Tensor x_k,
    torch::Tensor key_weight,
    torch::Tensor value_weight,
    torch::Tensor mixed,
    torch::Tensor act);
torch::Tensor cmix_mix_forward_v5_cuda(torch::Tensor x, torch::Tensor x_k);
std::vector<torch::Tensor> cmix_mix_backward_v5_cuda(torch::Tensor grad_out, torch::Tensor x, torch::Tensor x_k);

namespace {

void check_f32_cuda(const torch::Tensor& x, const char* name) {
    TORCH_CHECK(x.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(x.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, name, " must be fp32");
}

void check_bf16_cuda(const torch::Tensor& x, const char* name) {
    TORCH_CHECK(x.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(x.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(x.scalar_type() == torch::kBFloat16, name, " must be bf16");
}

} // namespace

std::vector<torch::Tensor> cmix_layer_forward_v5(
    torch::Tensor x,
    torch::Tensor x_k,
    torch::Tensor key_weight,
    torch::Tensor value_weight) {
    check_bf16_cuda(x, "x");
    check_bf16_cuda(x_k, "x_k");
    check_bf16_cuda(key_weight, "key_weight");
    check_bf16_cuda(value_weight, "value_weight");
    TORCH_CHECK(x.dim() == 3, "x must have shape [B, T, C]");
    TORCH_CHECK(x_k.dim() == 1, "x_k must have shape [C]");
    TORCH_CHECK(key_weight.dim() == 2, "key_weight must have shape [4C, C]");
    TORCH_CHECK(value_weight.dim() == 2, "value_weight must have shape [C, 4C]");
    TORCH_CHECK((x.size(2) % 2) == 0, "cmix v5 currently requires even C");
    TORCH_CHECK(x.size(2) == x_k.size(0), "channel size mismatch for x_k");
    TORCH_CHECK(key_weight.size(1) == x.size(2), "key_weight input dim mismatch");
    TORCH_CHECK(value_weight.size(1) == key_weight.size(0), "value_weight input dim mismatch");
    return cmix_layer_forward_v5_cuda(x, x_k, key_weight, value_weight);
}

std::vector<torch::Tensor> cmix_layer_backward_v5(
    torch::Tensor grad_out,
    torch::Tensor x,
    torch::Tensor x_k,
    torch::Tensor key_weight,
    torch::Tensor value_weight,
    torch::Tensor mixed,
    torch::Tensor act) {
    check_bf16_cuda(grad_out, "grad_out");
    check_bf16_cuda(x, "x");
    check_bf16_cuda(x_k, "x_k");
    check_bf16_cuda(key_weight, "key_weight");
    check_bf16_cuda(value_weight, "value_weight");
    check_bf16_cuda(mixed, "mixed");
    check_f32_cuda(act, "act");
    TORCH_CHECK((x.size(2) % 2) == 0, "cmix v5 currently requires even C");
    return cmix_layer_backward_v5_cuda(grad_out, x, x_k, key_weight, value_weight, mixed, act);
}

TORCH_LIBRARY(sow_cmix_bf16, m) {
    m.def("forward", cmix_layer_forward_v5);
    m.def("backward", cmix_layer_backward_v5);
}
