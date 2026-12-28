// sow-math 2.2 — gradient + gemm validation harness.
// Verifies the cuBLAS row-major recipe and every autograd op's backward against
// central finite differences. The BitNet ternary STE backward is NOT FD-checkable
// (rounding makes the true derivative != STE); it is checked by forward values
// against a CPU reference + by the shared matmul-backward path.
#include "core.h"
#include "ops.h"
#include "wkv7.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <cmath>
#include <vector>
#include <functional>
#include <algorithm>

using namespace sow;

static Tensor* rand_leaf(std::vector<int64_t> shape, double scale = 1.0, double offset = 0.0) {
  int64_t n = Tensor::volume(shape);
  std::vector<float> h((size_t)n);
  for (auto& x : h) x = (float)(randn_f() * scale + offset);
  return param_from_host(shape, h.data());
}
static void set_elem(Tensor* t, int64_t idx, float v) {
  cudaMemcpy(t->d + idx, &v, 4, cudaMemcpyHostToDevice);
}

// generic gradient check: central finite differences vs analytic backward.
// Pass gate is the standard combined bound |num-ana| <= atol + rtol*max(|num|,|ana|),
// because float32 central-difference carries ~1e-3 absolute error and cannot resolve
// a relative bound on near-zero gradients. Returns max normalised error seen.
static double gc_run(const char* name, const std::vector<Tensor*>& ins,
                     std::function<Tensor*()> fwd,
                     double atol = 3e-3, double rtol = 5e-2) {
  free_step();
  Tensor* probe = fwd();
  auto oshape = probe->shape;
  Tensor* G = rand_leaf(oshape);            // fixed cotangent
  free_step();

  for (auto t : ins) t->zero_grad();
  Tensor* out = fwd();
  out->zero_grad();
  kern::axpy(1.f, G, out->grad);            // seed out->grad = G
  backward_seeded(out);

  std::vector<std::vector<float>> A(ins.size());
  for (size_t i = 0; i < ins.size(); i++) {
    A[i].resize((size_t)ins[i]->numel);
    ins[i]->grad->to_host(A[i].data());
  }

  double maxrel = 0; int bad = 0; int64_t worst_e = -1; size_t worst_i = 0;
  double w_num = 0, w_ana = 0;
  for (size_t i = 0; i < ins.size(); i++) {
    int64_t n = ins[i]->numel;
    std::vector<float> orig((size_t)n); ins[i]->to_host(orig.data());
    for (int64_t e = 0; e < n; e++) {
      float o = orig[e];
      float ep = 1e-3f * std::max(1.0f, std::fabs(o));
      set_elem(ins[i], e, o + ep); free_step(); double lp = kern::dot(fwd(), G);
      set_elem(ins[i], e, o - ep); free_step(); double lm = kern::dot(fwd(), G);
      set_elem(ins[i], e, o);
      double num = (lp - lm) / (2.0 * ep);
      double an = A[i][e];
      double adiff = std::fabs(num - an);
      double den = std::max(atol, std::max(std::fabs(num), std::fabs(an)));
      double rel = adiff / den;
      if (rel > maxrel) { maxrel = rel; worst_e = e; worst_i = i; w_num = num; w_ana = an; }
      if (adiff > atol + rtol * std::max(std::fabs(num), std::fabs(an))) bad++;
    }
  }
  free_step();
  printf("[gc] %-14s maxrel=%.3e  bad=%d %s\n", name, maxrel, bad,
         bad ? "  <-- FAIL" : "  ok");
  if (bad) printf("     worst: input[%zu].elem=%lld  num=%.5e  ana=%.5e\n",
                  worst_i, (long long)worst_e, w_num, w_ana);
  return bad;
}

// ---- cuBLAS row-major recipe check ---------------------------------------
static void gemm_cpu(int M, int N, int K, const float* A, bool tA, const float* B,
                     bool tB, float* C) {
  for (int m = 0; m < M; m++)
    for (int n = 0; n < N; n++) {
      double acc = 0;
      for (int k = 0; k < K; k++) {
        double av = tA ? A[(int64_t)k * M + m] : A[(int64_t)m * K + k];
        double bv = tB ? B[(int64_t)n * K + k] : B[(int64_t)k * N + n];
        acc += av * bv;
      }
      C[(int64_t)m * N + n] = (float)acc;
    }
}
static int test_gemm() {
  int fails = 0; int M = 3, N = 4, K = 5;
  bool combos[4][2] = {{false,false},{false,true},{true,false},{true,true}};
  for (auto& c : combos) {
    bool tA = c[0], tB = c[1];
    std::vector<float> A((size_t)(tA ? K * M : M * K)), B((size_t)(tB ? N * K : K * N));
    for (auto& x : A) x = randn_f();
    for (auto& x : B) x = randn_f();
    float *dA, *dB, *dC;
    cudaMalloc(&dA, 4 * A.size()); cudaMalloc(&dB, 4 * B.size()); cudaMalloc(&dC, 4 * M * N);
    cudaMemcpy(dA, A.data(), 4 * A.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dB, B.data(), 4 * B.size(), cudaMemcpyHostToDevice);
    linalg::gemm(M, N, K, dA, tA, dB, tB, dC);
    std::vector<float> hC((size_t)M * N); cudaMemcpy(hC.data(), dC, 4 * M * N, cudaMemcpyDeviceToHost);
    std::vector<float> ref((size_t)M * N);
    gemm_cpu(M, N, K, A.data(), tA, B.data(), tB, ref.data());
    double maxerr = 0;
    for (int64_t i = 0; i < (int64_t)M * N; i++)
      maxerr = std::max(maxerr, (double)std::fabs(hC[i] - ref[i]));
    bool ok = maxerr < 1e-3;
    printf("[gemm] tA=%d tB=%d maxerr=%.2e %s\n", tA, tB, maxerr, ok ? "ok" : "FAIL");
    if (!ok) fails++;
    cudaFree(dA); cudaFree(dB); cudaFree(dC);
  }
  return fails;
}

// ---- CPU reference for the BitNet b1.58 fake-quant (shared by fwd + bwd) --
static void cpu_actquant(const std::vector<float>& x, int64_t rows, int64_t Cin,
                        std::vector<float>& xq) {
  xq = x;
  for (int64_t r = 0; r < rows; r++) {
    float amax = 1e-5f; for (int64_t c = 0; c < Cin; c++) amax = std::max(amax, std::fabs(x[(size_t)r * Cin + c]));
    float s = 127.f / amax;
    for (int64_t c = 0; c < Cin; c++) {
      float q = std::nearbyint(x[(size_t)r * Cin + c] * s); q = std::min(127.f, std::max(-128.f, q));
      xq[(size_t)r * Cin + c] = q / s;
    }
  }
}
static void cpu_weff(const std::vector<float>& W, std::vector<float>& Weff) {
  Weff = W;
  float wsum = 0; for (auto v : W) wsum += std::fabs(v);
  float wsc = std::max(wsum / (float)W.size(), 1e-5f);
  for (auto& v : Weff) { float c = std::nearbyint(v / wsc); c = std::min(1.f, std::max(-1.f, c)); v = c * wsc; }
}

// ---- ternary forward value check (vs CPU reference) ----------------------
static int test_ternary_fwd() {
  int64_t rows = 4, Cin = 6, Cout = 5;
  std::vector<float> x((size_t)rows * Cin), W((size_t)Cout * Cin);
  for (auto& v : x) v = randn_f();
  for (auto& v : W) v = randn_f() * 0.3f;
  Tensor* xt = param_from_host({rows, Cin}, x.data());
  Tensor* Wt = param_from_host({Cout, Cin}, W.data());
  Tensor* y = ternary_linear(xt, Wt);
  std::vector<float> hy((size_t)rows * Cout); y->to_host(hy.data());
  std::vector<float> xq, Weff; cpu_actquant(x, rows, Cin, xq); cpu_weff(W, Weff);
  double maxerr = 0;
  for (int64_t r = 0; r < rows; r++) for (int64_t o = 0; o < Cout; o++) {
    double acc = 0; for (int64_t c = 0; c < Cin; c++) acc += (double)xq[r * Cin + c] * Weff[o * Cin + c];
    maxerr = std::max(maxerr, std::fabs(acc - hy[r * Cout + o]));
  }
  bool ok = maxerr < 2e-3;
  printf("[ternary-fwd] maxerr=%.2e %s\n", maxerr, ok ? "ok" : "FAIL");
  return ok ? 0 : 1;
}

// ---- ternary backward vs the explicit CPU products -----------------------
// Finite differences cannot check the STE (the quantizer is piecewise constant, so the FD slope
// is zero wherever the analytic gradient is not), so this compares against the analytic
// reference directly: dW = g^T @ xq, dx = g @ Weff. rows/Cin/Cout are pairwise distinct so an
// operand/transpose swap cannot pass by accident -- it is exactly the bug that made every
// ffn.value.weight gradient wrong while the forward stayed exact.
static int test_ternary_bwd() {
  int64_t rows = 5, Cin = 7, Cout = 4;
  std::vector<float> x((size_t)rows * Cin), W((size_t)Cout * Cin), G((size_t)rows * Cout);
  for (auto& v : x) v = randn_f();
  for (auto& v : W) v = randn_f() * 0.3f;
  for (auto& v : G) v = randn_f();
  Tensor* xt = param_from_host({rows, Cin}, x.data());
  Tensor* Wt = param_from_host({Cout, Cin}, W.data());
  Tensor* gt = param_from_host({rows, Cout}, G.data());
  Tensor* y = ternary_linear(xt, Wt);
  y->zero_grad(); kern::copy(gt, y->grad);
  backward_seeded(y);

  std::vector<float> xq, Weff; cpu_actquant(x, rows, Cin, xq); cpu_weff(W, Weff);
  std::vector<float> dWr((size_t)Cout * Cin), dxr((size_t)rows * Cin);
  for (int64_t o = 0; o < Cout; o++) for (int64_t c = 0; c < Cin; c++) {
    double acc = 0; for (int64_t r = 0; r < rows; r++) acc += (double)G[r * Cout + o] * xq[r * Cin + c];
    dWr[o * Cin + c] = (float)acc;
  }
  for (int64_t r = 0; r < rows; r++) for (int64_t c = 0; c < Cin; c++) {
    double acc = 0; for (int64_t o = 0; o < Cout; o++) acc += (double)G[r * Cout + o] * Weff[o * Cin + c];
    dxr[r * Cin + c] = (float)acc;
  }
  std::vector<float> hW((size_t)Cout * Cin), hx((size_t)rows * Cin);
  Wt->grad->to_host(hW.data()); xt->grad->to_host(hx.data());
  double worstW = 0, worstX = 0;
  auto chk = [&](const std::vector<float>& a, const std::vector<float>& b, double& worst) {
    for (size_t i = 0; i < a.size(); i++) {
      double den = std::max(1e-4, (double)std::max(std::fabs(a[i]), std::fabs(b[i])));
      worst = std::max(worst, std::fabs(a[i] - b[i]) / den);
    }
  };
  chk(hW, dWr, worstW); chk(hx, dxr, worstX);
  double worst = std::max(worstW, worstX);
  bool ok = worst < 5e-2;
  printf("[ternary-bwd] dW rel=%.2e dx rel=%.2e %s\n", worstW, worstX, ok ? "ok" : "FAIL");
  return ok ? 0 : 1;
}

int main() {
  seed_rng(20261025);
  init_device(0);
  int fails = 0;

  fails += test_gemm();

  // elementwise / broadcast
  { Tensor* a = rand_leaf({2, 3, 4}); Tensor* b = rand_leaf({2, 3, 4});
    fails += (gc_run("add", {a, b}, [&]{ return tadd(a, b); }) > 0); }
  { Tensor* a = rand_leaf({2, 3, 4}); Tensor* b = rand_leaf({2, 3, 4});
    fails += (gc_run("mul", {a, b}, [&]{ return mul(a, b); }) > 0); }
  { Tensor* a = rand_leaf({2, 3, 4}); Tensor* s = rand_leaf({4});
    fails += (gc_run("add_vec", {a, s}, [&]{ return badd_vec(a, s); }) > 0); }
  { Tensor* a = rand_leaf({2, 3, 4}); Tensor* s = rand_leaf({4});
    fails += (gc_run("mul_vec", {a, s}, [&]{ return mul_vec(a, s); }) > 0); }
  { Tensor* a = rand_leaf({2, 3, 4});
    fails += (gc_run("sigmoid", {a}, [&]{ return tsigmoid(a); }) > 0); }
  { Tensor* a = rand_leaf({2, 3, 4});
    fails += (gc_run("tanh", {a}, [&]{ return ttanh(a); }) > 0); }
  { Tensor* a = rand_leaf({2, 3, 4});
    fails += (gc_run("softplus-0.5", {a}, [&]{ return softplus_neg_05(a); }) > 0); }
  { Tensor* a = rand_leaf({2, 3, 4});
    fails += (gc_run("relu^2", {a}, [&]{ return relu_sq(a); }) > 0); }

  // gemm ops
  { Tensor* A = rand_leaf({3, 4}); Tensor* B = rand_leaf({4, 5});
    fails += (gc_run("matmul", {A, B}, [&]{ return matmul(A, B); }) > 0); }
  // LoRA shape pattern: a [B,T,C] view sitting on top of [B*T,C] matmuls. The view
  // hands its own (differently shaped) gradient to the tensor below it, so this locks
  // the invariant that a gradient accumulator always carries the shape of the tensor it
  // belongs to -- otherwise a backward op reading dim(0)/dim(1) of the gradient runs
  // the GEMM with the wrong extent.
  { int B = 1, T = 4, C = 3, D = 2;
    Tensor* x = rand_leaf({B, T, C}); Tensor* wA = rand_leaf({C, D}); Tensor* wB = rand_leaf({D, C});
    fails += (gc_run("lora-chain", {x, wA, wB}, [&]{
        Tensor* h1 = matmul(tview(x, {(int64_t)B * T, (int64_t)C}), wA);
        return tview(matmul(ttanh(h1), wB), {B, T, C}); }) > 0); }
  { Tensor* x = rand_leaf({3, 4}); Tensor* W = rand_leaf({5, 4});
    fails += (gc_run("linear", {x, W}, [&]{ return linear(x, W); }) > 0); }

  // norms / shapes
  { Tensor* x = rand_leaf({2, 5, 8}); Tensor* w = rand_leaf({8}); Tensor* b = rand_leaf({8});
    fails += (gc_run("layernorm", {x, w, b}, [&]{ return layernorm(x, w, b); }) > 0); }
  { Tensor* x = rand_leaf({2, 5, 8}); Tensor* w = rand_leaf({8}); Tensor* b = rand_leaf({8});
    fails += (gc_run("groupnorm", {x, w, b}, [&]{ return groupnorm(x, w, b, 2, 1e-5f); }) > 0); }
  { Tensor* x = rand_leaf({2, 6, 8}); Tensor* mix = rand_leaf({8});
    fails += (gc_run("time_shift", {x, mix}, [&]{ return time_shift(x, mix); }) > 0); }
  { Tensor* k = rand_leaf({2, 6, 8}); Tensor* kk = rand_leaf({8});
    fails += (gc_run("l2norm_head", {k, kk}, [&]{ return l2norm_head(k, kk, 2, 6, 2, 4); }) > 0); }

  // recurrence (WKV-7)  B,T,H,N,chunk.
  // Inputs are conditioned to match a real RWKV block: raw time-decay `w` must sit
  // deep negative so that wi = exp(-exp(w)) ~ 1 (backward divides by wi; anything
  // larger overflows the state unroll in float32 over T steps and both the analytic
  // grad and the central FD become numerical garbage that just *disagree*).
  { int B = 2, T = 8, H = 2, N = 4, ch = 8; std::vector<int64_t> s{B, T, H, N};
    Tensor* r = rand_leaf(s, 0.6); Tensor* w = rand_leaf(s, 0.5, -4.0); Tensor* k = rand_leaf(s, 0.8);
    Tensor* v = rand_leaf(s, 0.8); Tensor* a = rand_leaf(s, 0.4); Tensor* b = rand_leaf(s, 0.4);
    fails += (gc_run("recurrence", {r, w, k, v, a, b},
                     [&]{ return recurrence(r, w, k, v, a, b, B, T, H, N, ch); }) > 0); }

  fails += test_ternary_fwd();
  fails += test_ternary_bwd();

  printf("\n==== %s (%d failing checks) ====\n", fails ? "FAILURES" : "ALL GREEN", fails);
  return fails ? 1 : 0;
}
