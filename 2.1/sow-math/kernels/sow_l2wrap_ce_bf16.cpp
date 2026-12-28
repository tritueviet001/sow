// ---------------------------------------------------------------------------------------------
// sow_l2wrap_ce_bf16 -- bf16 build of rwkv7_l2wrap_ce_bf16_v2.cpp
//
// Vendored from BlinkDL/RWKV-LM, RWKV-v7/train_temp/cuda/rwkv7_l2wrap_ce_bf16_v2.cpp (Apache-2.0, see NOTICE).
// // Replaces in the sow block: chunked_ce_loss (cross-entropy + the L2Wrap auxiliary term)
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
// The registered library name is sow_l2wrap_ce_bf16 (torch.ops symbols are global).
// ---------------------------------------------------------------------------------------------
#include <torch/extension.h>

#include <vector>

std::vector<torch::Tensor> l2wrap_ce_forward_v2_cuda(torch::Tensor logits, torch::Tensor targets, int64_t vocab);
torch::Tensor l2wrap_ce_backward_v2_cuda(
    torch::Tensor grad_loss,
    torch::Tensor logits,
    torch::Tensor targets,
    torch::Tensor lse,
    torch::Tensor max_vals,
    torch::Tensor argmax,
    int64_t vocab);

namespace {

void check_cuda_contiguous(const torch::Tensor& x, const char* name) {
    TORCH_CHECK(x.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(x.is_contiguous(), name, " must be contiguous");
}

int64_t check_logits_targets(const torch::Tensor& logits, const torch::Tensor& targets) {
    check_cuda_contiguous(logits, "logits");
    check_cuda_contiguous(targets, "targets");
    TORCH_CHECK(logits.dim() >= 2, "logits must have at least 2 dims");
    TORCH_CHECK(logits.size(-1) > 0, "vocab must be positive");
    TORCH_CHECK(
        logits.scalar_type() == torch::kBFloat16 || logits.scalar_type() == torch::kFloat32,
        "logits must be bf16 or fp32");
    TORCH_CHECK(targets.scalar_type() == torch::kLong, "targets must be int64");
    const int64_t vocab = logits.size(-1);
    TORCH_CHECK(targets.numel() == logits.numel() / vocab, "targets shape mismatch");
    return vocab;
}

} // namespace

std::vector<torch::Tensor> forward(torch::Tensor logits, torch::Tensor targets) {
    const int64_t vocab = check_logits_targets(logits, targets);
    return l2wrap_ce_forward_v2_cuda(logits, targets, vocab);
}

torch::Tensor backward(
    torch::Tensor grad_loss,
    torch::Tensor logits,
    torch::Tensor targets,
    torch::Tensor lse,
    torch::Tensor max_vals,
    torch::Tensor argmax) {
    const int64_t vocab = check_logits_targets(logits, targets);
    check_cuda_contiguous(grad_loss, "grad_loss");
    check_cuda_contiguous(lse, "lse");
    check_cuda_contiguous(max_vals, "max_vals");
    check_cuda_contiguous(argmax, "argmax");
    TORCH_CHECK(grad_loss.scalar_type() == torch::kFloat32, "grad_loss must be fp32");
    TORCH_CHECK(lse.scalar_type() == torch::kFloat32, "lse must be fp32");
    TORCH_CHECK(max_vals.scalar_type() == torch::kFloat32, "max_vals must be fp32");
    TORCH_CHECK(argmax.scalar_type() == torch::kInt, "argmax must be int32");
    const int64_t rows = logits.numel() / vocab;
    TORCH_CHECK(grad_loss.numel() == 1, "grad_loss must be scalar");
    TORCH_CHECK(lse.numel() == rows, "lse shape mismatch");
    TORCH_CHECK(max_vals.numel() == rows, "max_vals shape mismatch");
    TORCH_CHECK(argmax.numel() == rows, "argmax shape mismatch");
    return l2wrap_ce_backward_v2_cuda(grad_loss, logits, targets, lse, max_vals, argmax, vocab);
}


TORCH_LIBRARY(sow_l2wrap_ce_bf16, m) {
    m.def("forward(Tensor logits, Tensor targets) -> Tensor[]");
    m.def("backward(Tensor grad_loss, Tensor logits, Tensor targets, Tensor lse, Tensor max_vals, Tensor argmax) -> Tensor");
}

TORCH_LIBRARY_IMPL(sow_l2wrap_ce_bf16, CUDA, m) {
    m.impl("forward", &forward);
    m.impl("backward", &backward);
}
