// TEMP DIAG: reproduce the partial-write seen in the trainer's LoRA backward.
// Run with SOW_POISON=1 so any element a producer fails to cover stays NaN.
#include "ops.h"
#include "core.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
using namespace sow;

static Tensor* leaf(std::vector<int64_t> sh, float* h) {
  Tensor* t = new Tensor(); t->dev_ = Dev::CUDA; t->shape = sh; t->numel = Tensor::volume(sh);
  t->leaf = true; t->owns = true; SOW_CUDA(cudaMalloc(&t->d, sizeof(float) * (size_t)t->numel));
  t->from_host(h); register_leaf(t); return t;
}

static void dump(const char* nm, Tensor* g) {
  std::vector<float> h((size_t)g->numel); g->grad->to_host(h.data());
  int64_t cols = g->dim(g->ndim() - 1), rows = g->numel / cols;
  printf("%s [%lld x %lld]: NaN pattern per row (count of NaN in row: first rows)\n", nm,
         (long long)rows, (long long)cols);
  for (int64_t r = 0; r < rows; r++) {
    int cn = 0; for (int64_t c = 0; c < cols; c++) if (h[r * cols + c] != h[r * cols + c]) cn++;
    if (r < 4 || r > rows - 4 || cn) {
      printf("  row %3lld: nan=%d", (long long)r, cn);
      if (r < 3) { for (int64_t c = 0; c < std::min<int64_t>(cols, 12); c++)
                     printf(" %s", h[r * cols + c] != h[r * cols + c] ? "N" : "."); }
      printf("\n");
    }
  }
}

int main() {
  init_device(0);
  const int64_t M = 128, K = 32, N = 256;
  std::vector<float> a((size_t)M * K), b((size_t)K * N);
  for (size_t i = 0; i < a.size(); i++) a[i] = 0.01f * (float)(i % 7);
  for (size_t i = 0; i < b.size(); i++) b[i] = 0.02f * (float)(i % 5);
  Tensor* A = leaf({M, K}, a.data());
  Tensor* B = leaf({K, N}, b.data());
  A->zero_grad(); B->zero_grad();

  Tensor* out = matmul(A, B);
  out->zero_grad();
  std::vector<float> ones((size_t)out->numel, 1.f);
  out->grad->from_host(ones.data());
  backward_seeded(out);

  dump("dA", A); dump("dB", B);
  printf("done\n");
  return 0;
}
