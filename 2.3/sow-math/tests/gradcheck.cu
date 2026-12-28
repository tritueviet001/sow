// sow-math 2.2 — gradient + gemm validation harness.
// Verifies the cuBLAS row-major recipe and every autograd op's backward against
// central finite differences. The BitNet ternary STE backward is NOT FD-checkable
// (rounding makes the true derivative != STE); it is checked by forward values
// against a CPU reference + by the shared matmul-backward path.
#include "core.h"
#include "ops.h"
#include "wkv7.h"
#include "model.h"
#include "adafactor.h"
#include "adamw.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <cmath>
#include <vector>
#include <functional>
#include <map>
#include <string>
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
static void cpu_weff(const std::vector<float>& W, std::vector<float>& Weff, float* wsc_out = nullptr) {
  Weff = W;
  float wsum = 0; for (auto v : W) wsum += std::fabs(v);
  float wsc = std::max(wsum / (float)W.size(), 1e-5f);
  if (wsc_out) *wsc_out = wsc;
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

// ---- int8 master (PLAN 12.2 P3 items 1 and 2a) -------------------------------
// Four claims, because they break for four unrelated reasons.
//  [idem] encode is a PROJECTION: encoding a decoded master gives back the same codes AND the same
//         scales, byte for byte. absmax/127 is what buys that; a mean-based scale has no fixed point
//         (mean|q*s| = s*mean|q|, so every requantise would shrink the row by ~0,5). This is what
//         makes a resume and a zero-magnitude step safe, so it is checked on the bytes, not on a
//         tolerance -- a 1e-6 tolerance here would pass the very drift the property forbids.
//  [fwd]  the engine's int8 forward equals a CPU reference built from the DECODED master. That path
//         decodes codes into Weff and then ternarises Weff IN PLACE, so this checks the in-place
//         pass, which is the one part of item 1 that could be wrong while both kernels are right.
//  [flip] the fraction of ternary codes that move because the master is int8 rather than fp32. That
//         is the entire quality risk of item 1, stated as a number you can look at; whether it is
//         affordable is gate G3's question, not this gate's.
//  [drift] item 2a: an update below half a code must still LAND. Cheaper here than in
//         tests/int8_master.py [shadow], which measures it through a whole training run.
static int test_tern8() {
  const int64_t D = 128, rows = 64, n = D * D;
  std::vector<float> W((size_t)n), x((size_t)rows * D);
  for (auto& v : W) v = randn_f() * 0.02f;                 // the scale an initialised backbone has
  for (auto& v : x) v = randn_f();

  auto codes = [&](Tensor* t, std::vector<int8_t>& q, std::vector<float>& s) {
    q.resize((size_t)t->numel); s.resize((size_t)t->dim(0));
    cudaMemcpy(q.data(), t->q, (size_t)t->numel, cudaMemcpyDeviceToHost);
    cudaMemcpy(s.data(), t->qs, sizeof(float) * (size_t)t->dim(0), cudaMemcpyDeviceToHost);
  };
  Tensor* W8 = param_from_host({D, D}, W.data());
  tern8_quantize(W8);
  std::vector<int8_t> q; std::vector<float> s; codes(W8, q, s);
  std::vector<float> dec((size_t)n);
  for (int64_t r = 0; r < D; r++) for (int64_t c = 0; c < D; c++)
    dec[(size_t)r * D + c] = (float)q[(size_t)r * D + c] * s[r];

  // --- [idem]
  Tensor* W8b = param_from_host({D, D}, dec.data());
  tern8_quantize(W8b);
  std::vector<int8_t> q2; std::vector<float> s2; codes(W8b, q2, s2);
  int64_t code_diff = 0; for (int64_t i = 0; i < n; i++) if (q2[i] != q[i]) code_diff++;
  double scale_drift = 0; for (int64_t r = 0; r < D; r++)
    scale_drift = std::max(scale_drift, std::fabs((double)s2[r] - s[r]) / std::max(1e-30, (double)s[r]));
  bool idem = code_diff == 0 && scale_drift == 0.0;

  // --- [fwd]: the engine, from codes, against the CPU reference from the same decoded master
  Tensor* Xt = param_from_host({rows, D}, x.data());
  Tensor* y = ternary_linear(Xt, W8);
  std::vector<float> hy((size_t)rows * D); y->to_host(hy.data());
  std::vector<float> xq, Weff, Weff_fp;
  float scd = 0, scf = 0;
  cpu_actquant(x, rows, D, xq); cpu_weff(dec, Weff, &scd); cpu_weff(W, Weff_fp, &scf);
  double worst = 0;
  for (int64_t r = 0; r < rows; r++) for (int64_t o = 0; o < D; o++) {
    double acc = 0; for (int64_t c = 0; c < D; c++) acc += (double)xq[r * D + c] * Weff[o * D + c];
    worst = std::max(worst, std::fabs(acc - hy[r * D + o]) / std::max(1e-3, std::fabs(acc)));
  }
  // --- [flip] in the LEVEL domain: round(w/wsc), each matrix divided by its OWN mean. Comparing the
  // dequantised Weff instead would call every entry flipped, because the two matrices carry slightly
  // different means (a few 1e-5) and that scalar rides on all n values at once -- which is the error
  // this gate first reported as "69% of codes moved" while numpy on the same arithmetic said 0,4%.
  // The global scale itself is reported next to the rate so the ratio cannot hide a real drift.
  int64_t flip = 0;
  for (int64_t i = 0; i < n; i++)
    if (std::nearbyintf(dec[i] / scd) != std::nearbyintf(W[i] / scf)) flip++;
  double flip_pct = 100.0 * (double)flip / (double)n;

  bool ok = idem && worst < 2e-3 && flip_pct < 5.0;
  printf("[tern8] idem codes_diff=%lld scale_drift=%.1e | fwd rel=%.2e | flip %.2f%% of levels "
         "(scale %.3e -> %.3e, ratio %.5f) -- the quality price of item 1 %s\n",
         (long long)code_diff, scale_drift, worst, flip_pct, scf, scd, scd / scf, ok ? "ok" : "FAIL");
  if (!ok) printf("        !! flip ceiling 5%%: an int8 master that moves 1 code in 20 would not be a "
                  "storage change, it would be a retrain\n");

  // --- [drift]: item 2a, on the kernel rather than on a training run. Take the ON-GRID master and add
  //     0,2 of a code to every element EXCEPT the ones on the row's absmax (|code| = 127), which keeps
  //     the row scale bit-identical, so the only thing this comparison can be about is the codes. Round-to-nearest
  //     then has to throw the whole update away (that is the deadlock [shadow] found inside training,
  //     measured here where it costs milliseconds), and the dither has to LAND it in expectation,
  //     which is the difference between a rounding rule and a source of noise.
  std::vector<float> drift(dec);
  int64_t pinned = 0;
  for (int64_t i = 0; i < n; i++) {
    // Every |code| = 127 is pinned, not just one per row: a tie at the row max would otherwise drift
    // past it and move the SCALE, and then this could not say "the dither changed the codes only".
    if (q[i] == 127 || q[i] == -127) { pinned++; continue; }
    drift[i] += 0.2f * s[i / D];
  }
  Tensor* Wrn = param_from_host({D, D}, drift.data());
  Tensor* Wsr = param_from_host({D, D}, drift.data());
  tern8_encode(Wrn, Wrn->d, false);
  tern8_encode(Wsr, Wsr->d, true);
  std::vector<int8_t> q_rn, q_sr; std::vector<float> s_rn, s_sr;
  codes(Wrn, q_rn, s_rn); codes(Wsr, q_sr, s_sr);
  double sum_rn = 0.0, sum_sr = 0.0, scale_move = 0.0;
  int64_t moved_rn = 0, moved_sr = 0;
  for (int64_t i = 0; i < n; i++) {
    const int64_t r = i / D;
    sum_rn += (double)(q_rn[i] - q[i]);
    sum_sr += (double)(q_sr[i] - q[i]);
    if (q_rn[i] != q[i]) moved_rn++;
    if (q_sr[i] != q[i]) moved_sr++;
    scale_move = std::max(scale_move, std::fabs((double)s_sr[r] - s[r]));
  }
  // Everything here is in CODES: the wanted mean is 0,2 per drifted element, and the pinned absmax
  // elements make the row mean a hair under that.
  const double want = 0.2 * (double)(n - pinned) / (double)n;
  const double got_rn = sum_rn / (double)n, got_sr = sum_sr / (double)n;
  const bool drift_ok = std::fabs(got_rn) <= 0.1 * want && std::fabs(got_sr - want) <= 0.25 * want
                        && moved_sr > 0 && scale_move == 0.0;
  printf("[tern8-drift] update = %.4f code/element mean (%lld absmax pinned) | round-to-nearest lands "
         "%.1f%% of it (%lld codes moved), dither lands %.1f%% (%lld codes moved, mean %.4f codes) | "
         "row scale untouched %.1e %s\n",
         want, (long long)pinned, 100.0 * got_rn / want, (long long)moved_rn,
         100.0 * got_sr / want, (long long)moved_sr, got_sr, scale_move, drift_ok ? "ok" : "FAIL");
  if (!drift_ok) printf("        !! sub-quantum updates are the whole of item 2a: if the dither does not"
                        " land them the int8 master does not train (see tests/int8_master.py [shadow])\n");
  return (ok && drift_ok) ? 0 : 1;
}

// ---- grad stream (PLAN 12.2 P3 item 2b-i) -------------------------------------
// The stream replaces ONE full-matrix dW GEMM with per-slice GEMMs whose results go straight into the
// int8 master, row range by row range. Two properties have to hold, and a training run cannot check
// either of them: the atomic butterfly in the real backward moves ~4 % of a matrix's CODES between two
// identical runs (tests/int8_master.py [stream] measures that floor), so everything this arm can prove
// has to be proven here, on data the harness itself hands to the kernels.
//   [rows] tern8_encode_rows/decode_rows are the full call RESTRICTED to a row range, byte for byte,
//          and they touch nothing outside it. The reason it is not obvious: the dither is a hash of the
//          ABSOLUTE element index — a slice-local index would re-randomise the rounding at every slice
//          boundary, and the codes would still look plausible. Checked with sr=0 and sr=1.
//   [gemm] dW[r0:r0+nr,:] = g[:,r0:r0+nr]^T @ xq computed with the lda override (core.h) equals the
//          same rows of the full GEMM. The single-slice call (nr==Cout, what gs_rows>=Cout degrades to)
//          must be BIT-identical to bwd_tern's own non-stream call; a shorter m may let cublas pick a
//          different kernel, so there the bound is gc_run's combined atol+rtol — and a wrong pitch
//          would be O(operand magnitude), orders past it.
//   [bwd]  and the same comparison one level up, THROUGH bwd_tern itself on one seeded cotangent, so
//          the call site (the lda argument, the r0 offset, the engagement of the hook) is what is under
//          test rather than linalg::gemm's contract.
// staging for the [bwd] arm: the streamed slices land here
static float*  g_gsc_buf = nullptr;
static int64_t g_gsc_cin = 0;
static void gsc_collect(Tensor*, const float* dW, int64_t row0, int64_t nrows) {
  // g_gsc_buf is a DEVICE staging buffer: stream_apply gets its slice as a device pointer and
  // copies it out verbatim, exactly as the optimizer's write-back would.
  cudaMemcpy(g_gsc_buf + row0 * g_gsc_cin, dW, sizeof(float) * (size_t)nrows * g_gsc_cin,
             cudaMemcpyDeviceToDevice);
}

static int test_gstream() {
  int fails = 0;
  const int64_t Cout = 96, Cin = 64, rowsb = 33;   // rowsb odd: the last dW k-tile is ragged
  const int64_t n = Cout * Cin;
  auto mkdev = [](const std::vector<float>& h) {
    float* d = nullptr; cudaMalloc(&d, 4 * h.size());
    cudaMemcpy(d, h.data(), 4 * h.size(), cudaMemcpyHostToDevice);
    return d;
  };
  std::vector<float> w((size_t)n), w2((size_t)n), g((size_t)rowsb * Cout), xq((size_t)rowsb * Cin);
  for (auto& v : w) v = randn_f() * 0.02f;
  for (auto& v : w2) v = randn_f() * 0.05f;
  for (auto& v : g) v = randn_f();
  for (auto& v : xq) v = randn_f();

  // --- [rows]: encode a whole matrix from `w`, then re-encode three row ranges of it from the SAME
  //     data through encode_rows. The covered rows must come back byte-identical to the whole-matrix
  //     result (the dither is indexed absolutely, so a slice rounds like the whole), and the uncovered
  //     rows -- encoded from a DIFFERENT matrix `w2` -- must not have moved at all: that is the
  //     neighbour-witness, the one that fails if a kernel indexes codes or scales with the slice-local
  //     row instead of the absolute one.
  float* dw = mkdev(w);
  Tensor* Wref = nullptr;
  const int64_t R0[3] = {0, 40, 80};
  auto nr_of = [&](int64_t r0) { return std::min<int64_t>(24, Cout - r0); };
  auto covered = [&](int64_t r) {
    for (int64_t r0 : R0) if (r >= r0 && r < r0 + nr_of(r0)) return true;
    return false;
  };
  for (int sr = 0; sr < 2; sr++) {
    Tensor* Wf = param_from_host({Cout, Cin}, w.data());
    tern8_encode(Wf, Wf->d, sr != 0);
    if (sr == 0) Wref = Wf;
    std::vector<int8_t> ref((size_t)n); std::vector<float> refq((size_t)Cout);
    cudaMemcpy(ref.data(), Wf->q, (size_t)n, cudaMemcpyDeviceToHost);
    cudaMemcpy(refq.data(), Wf->qs, 4 * (size_t)Cout, cudaMemcpyDeviceToHost);

    Tensor* W = param_from_host({Cout, Cin}, w2.data());
    tern8_encode(W, W->d, sr != 0);
    std::vector<int8_t> keep((size_t)n); std::vector<float> keepq((size_t)Cout);
    cudaMemcpy(keep.data(), W->q, (size_t)n, cudaMemcpyDeviceToHost);
    cudaMemcpy(keepq.data(), W->qs, 4 * (size_t)Cout, cudaMemcpyDeviceToHost);

    for (int64_t r0 : R0) tern8_encode_rows(W, dw + r0 * Cin, r0, nr_of(r0), sr != 0);
    std::vector<int8_t> got((size_t)n); std::vector<float> gq((size_t)Cout);
    cudaMemcpy(got.data(), W->q, (size_t)n, cudaMemcpyDeviceToHost);
    cudaMemcpy(gq.data(), W->qs, 4 * (size_t)Cout, cudaMemcpyDeviceToHost);
    int64_t bad = 0, neighbours = 0;
    for (int64_t r = 0; r < Cout; r++) {
      bool in = covered(r);
      for (int64_t c = 0; c < Cin; c++)
        bad += in && (got[r * Cin + c] != ref[r * Cin + c]);
      if (!in) {
        neighbours += (gq[r] != keepq[r]);
        for (int64_t c = 0; c < Cin; c++) neighbours += (got[r * Cin + c] != keep[r * Cin + c]);
      }
    }
    bool ok = !bad && !neighbours;
    printf("[gstream-rows] sr=%d: %lld covered codes differ from the whole-matrix encode, %lld "
           "uncovered rows/codes or scales moved -- %s\n", sr, (long long)bad, (long long)neighbours,
           ok ? "ok" : "FAIL");
    if (!ok) fails++;
  }
  // decode_rows must be decode() restricted too (this is the buffer stream_apply decodes into):
  { float* dfull = mkdev(std::vector<float>((size_t)n));
    float* dsl = mkdev(std::vector<float>((size_t)n));
    tern8_decode(Wref, dfull);
    std::vector<float> hd((size_t)n); cudaMemcpy(hd.data(), dfull, 4 * (size_t)n, cudaMemcpyDeviceToHost);
    int64_t bad = 0;
    for (int64_t r0 = 0; r0 < Cout; r0 += 40) {
      int64_t nr = std::min<int64_t>(24, Cout - r0);
      cudaMemset(dsl, 0, 4 * (size_t)n);
      tern8_decode_rows(Wref, dsl, r0, nr);          // dst is indexed RELATIVE to the slice
      std::vector<float> hs((size_t)nr * Cin);
      cudaMemcpy(hs.data(), dsl, 4 * (size_t)nr * Cin, cudaMemcpyDeviceToHost);
      for (int64_t i = 0; i < nr * Cin; i++)
        bad += (hs[i] != hd[(r0 + i / Cin) * Cin + i % Cin]);
    }
    printf("[gstream-decode] %lld values differ between decode_rows and the rows of decode(): %s\n",
           (long long)bad, bad ? "FAIL" : "ok");
    if (bad) fails++;
    cudaFree(dfull); cudaFree(dsl);
  }

  // --- [gemm]: dW's row range through the lda override against the full call.
  { float *dg = mkdev(g), *dxq = mkdev(xq);
    float *dfull, *dsl;
    cudaMalloc(&dfull, 4 * (size_t)n); cudaMalloc(&dsl, 4 * (size_t)n);
    // verbatim non-stream call from bwd_tern (ops.cu:391), defaults for the strides
    linalg::gemm((int)Cout, (int)Cin, (int)rowsb, dg, true, dxq, false, dfull);
    std::vector<float> hf((size_t)n);
    cudaMemcpy(hf.data(), dfull, 4 * (size_t)n, cudaMemcpyDeviceToHost);
    // the single-slice streamed call (gs_rows >= Cout): identical shape, identical lda value -> bits
    linalg::gemm((int)Cout, (int)Cin, (int)rowsb, dg, true, dxq, false, dsl, 1.f, 0.f, (int)Cout);
    std::vector<float> hs((size_t)n);
    cudaMemcpy(hs.data(), dsl, 4 * (size_t)n, cudaMemcpyDeviceToHost);
    int64_t bitdiff = 0; for (int64_t i = 0; i < n; i++) bitdiff += (hs[i] != hf[i]);
    // and the multi-slice loop exactly as bwd_tern runs it, at CR=7 (14 slices, ragged tail). The bound
    // is gc_run's combined atol+rtol, NOT bit-exactness: a shorter m lets cublas pick another kernel,
    // which re-associates the k-sum and costs ~2e-4 relative on the cancelling elements. A wrong pitch
    // would instead land at O(the operand's magnitude) — orders past 1e-4 + 1e-3*|ref|.
    int64_t CR = 7, worst_e = -1, over = 0; double worst = 0;
    for (int64_t r0 = 0; r0 < Cout; r0 += CR) {
      int64_t nr = std::min(CR, Cout - r0);
      cudaMemset(dsl, 0, 4 * (size_t)nr * Cin);
      linalg::gemm((int)nr, (int)Cin, (int)rowsb, dg + r0, true, dxq, false, dsl, 1.f, 0.f, (int)Cout);
      std::vector<float> h((size_t)nr * Cin);
      cudaMemcpy(h.data(), dsl, 4 * (size_t)nr * Cin, cudaMemcpyDeviceToHost);
      for (int64_t i = 0; i < nr * Cin; i++) {
        const int64_t j = (r0 + i / Cin) * Cin + i % Cin;
        double a = std::fabs((double)h[i] - hf[j]);
        double bound = 1e-4 + 1e-3 * std::max(std::fabs((double)h[i]), std::fabs((double)hf[j]));
        over += a > bound;
        if (a / bound > worst) { worst = a / bound; worst_e = j; }
      }
    }
    bool ok = bitdiff == 0 && over == 0;
    printf("[gstream-gemm] single-slice bit-diffs vs full GEMM: %lld (must be 0); CR=7 x %d slices "
           "past atol+rtol: %lld (worst %.2f x the bound at element %lld) %s\n", (long long)bitdiff,
           (int)((Cout + CR - 1) / CR), (long long)over, worst, (long long)worst_e, ok ? "ok" : "FAIL");
    if (!ok) fails++;
    cudaFree(dg); cudaFree(dxq); cudaFree(dfull); cudaFree(dsl);
  }

  // --- [bwd]: the REAL call site, one leaf and one seeded cotangent, so no atomics separate the two
  //     paths. Non-streamed, bwd_tern materialises the whole dW into W->grad; streamed, it hands the
  //     same row ranges to the consumer, slice by slice. Same data in, so the two must agree to the
  //     reassociation bound. The API arms above check linalg::gemm's contract; only THIS one sees what
  //     bwd_tern actually passes to it — dropping the lda override there survives every other arm.
  {
    const int64_t Xr = rowsb;
    g_gsc_cin = Cin;
    std::vector<float> gseed((size_t)Xr * Cout);
    for (auto& v : gseed) v = randn_f();
    Tensor* G = param_from_host({Xr, Cout}, gseed.data());
    Tensor* X = param_from_host({Xr, Cin}, xq.data());
    Tensor* Wt = param_from_host({Cout, Cin}, w.data());
    tern8_quantize(Wt);
    cudaMalloc((void**)&g_gsc_buf, sizeof(float) * (size_t)n);

    set_grad_stream(false, 0, nullptr);
    Tensor* y = ternary_linear(X, Wt);
    y->zero_grad();
    kern::copy(G, y->grad);
    backward_seeded(y);
    std::vector<float> ref((size_t)n);
    Wt->grad->to_host(ref.data());
    free_step();

    cudaMemset(g_gsc_buf, 0, sizeof(float) * (size_t)n);
    set_grad_stream(true, 7, &gsc_collect);
    Tensor* y2 = ternary_linear(X, Wt);        // marks Wt->streamed; its backward must never call
    y2->zero_grad();                           // accum_grad on W — that abort IS the engagement proof
    kern::copy(G, y2->grad);
    backward_seeded(y2);
    set_grad_stream(false, 0, nullptr);

    std::vector<float> got((size_t)n);
    cudaMemcpy(got.data(), g_gsc_buf, sizeof(float) * (size_t)n, cudaMemcpyDeviceToHost);
    int64_t over = 0, worst_e = -1; double worst = 0;
    for (int64_t i = 0; i < n; i++) {
      double bound = 1e-4 + 1e-3 * std::fabs((double)ref[i]);
      double a = std::fabs((double)got[i] - ref[i]);
      over += a > bound;
      if (a / bound > worst) { worst = a / bound; worst_e = i; }
    }
    bool ok = over == 0;
    printf("[gstream-bwd] streamed slices vs the materialised dW over the same seed: %lld past "
           "atol+rtol (worst %.2f x the bound at element %lld) %s\n", (long long)over, worst,
           (long long)worst_e, ok ? "ok" : "FAIL");
    if (!ok) fails++;
    free_step();
  }
  return fails;
}

// ---- Adafactor with factored second moments (PLAN 12.2 P3 item 3) ------------
// This optimizer replaces the 4 B/param momentum of Muon on 96,9 % of the parameters with (rows+cols)
// floats per MATRIX — the -25,4 GiB that makes the S3/S4 rungs of 12.1 exist at all — so the thing
// under test is not "does it train" but "is the estimate the paper writes". A loss curve cannot tell:
// adafactor.h:26-35 records two ways 2.0/sow-math-c got this wrong, and both of them train. Eight arms:
//  [rule]   a host double mirror of the whole rule (row MEAN, column SUM, eps2 floors on both sides,
//           rho_t's floor, a/b, the update-RMS clip, decoupled decay) stepped in lockstep with
//           Adafactor::apply over every leaf of a real Model, on both branches. The mirror takes
//           rows/cols/factored/lr_scale/wd FROM the items init built, so this arm judges the
//           arithmetic; [shape] and [group] judge those choices instead, so neither is circular. The
//           same loop also runs at clip=0 (see [noclip]). Each factor vector gets a bound of its own:
//           nu_c lives on rows times the scale of nu_r (a SUM against a MEAN), and one shared bound
//           judged the column side ~1000x too tightly and read a 2,5e-7 float rounding as 11x.
//  [noclip] the identical steps with adaf_clip=0, which is the ONLY arm that sees a uniform scale
//           error in `a`/`b`: inv_clip renormalises u to RMS ~= clip, so the error cancels out of the
//           weights entirely. Measured (mutant M9, b multiplied by sqrt(rows) — exactly the sqrt(rows)
//           error 2.0 has): clip=1 leaves the weights at 0,02 x the bound and the factors at 0,02 x,
//           because `b` is transient and nothing compares it — so ONLY this arm fails, at 49 458 x.
//  [shape]  which tensors get factored, priced from the shapes by hand: ADAF_MIN_FACTOR_DIM=128 on BOTH
//           dims, and one fp32 moment per element for everything else. This is the term the memory
//           ladder's `s` is made of, and memmodel.py/train.cu's adafactor_state_bytes() code the same
//           rule — [mirror] in tests/plan_peak.py is where those three are compared at 13B.
//  [128]    the boundary itself on shapes a 2-layer model does not contain, including the ragged ones
//           (127x128, 128x127) that a one-dimension test would silently factor anyway.
//  [group]  the lr_scale and weight_decay Adafactor hands a tensor are the ones AdamW's groups give it,
//           and with opt=adafactor AdamW owns NOTHING. G3's A/B is only one-variable if this holds;
//           2.0's sow_adaf_init decayed every matrix alike, which would have made the comparison lie.
//  [t1]     step 1 is a STEP. With the factors initialised to zero, rho_1 = max(0,98, 1-1^-0,8) = 0,98
//           leaves om = 0,02, so the update term is present. What makes it a no-op is 2.0's INVERTED
//           blend (nu = (1-b2t)*nu + b2t*src with b2t = 1-t^-0,8, so b2t = 0 at t=1) — dropping only the
//           max() is a different bug and the [rule] arm is the one that catches it, measured (M1: [rule]
//           25 868 x, [t1] still ok at ratio 337; M1b, the swapped blend itself: [t1] ratio 1,0 = the
//           step moved exactly as far as decay alone, i.e. not at all). Judged on the factored branch
//           alone and not in aggregate, because a full-size item stuck at nu = 0 divides by
//           eps1 = 1e-30 and the clip turns that into sign(g): the vectors keep moving.
//  [lr0]    base_lr == 0 touches not one byte of the master, of the row scales or of the factors —
//           apply() returns before the launches. It is the cheapest exact thing in this file and it is
//           the assumption every resume gate in tests/int8_master.py is standing on.
//  [int8]   two phases, because they are two different failures. With zero grads an int8 master goes
//           decode -> update (no-op) -> encode and must come back as the SAME codes and the SAME row
//           scales, because absmax/127 makes encode a projection; then at lr=4e-3 with a uniform
//           gradient nearly every code must MOVE, because a write-back that lands nowhere passes the
//           first half with a perfect score and trains nothing (tests/int8_master.py [muon] is that
//           control for AdamW's path; this is it for adafactor.cu's, which is the one P3's 13B run uses).
//  [det]    two Models on the same seed, the same gradients, three steps each on two fresh
//           optimizers: byte-identical weights AND byte-identical factors. The reductions are
//           fixed-order trees precisely so this holds (adafactor.cu:21-25); one atomicAdd in
//           k_col_part and it does not, which would put the run-to-run floor back into [lr0] and
//           [int8] above. What it does NOT catch is a re-association that stays deterministic — that
//           one shows up as a bigger ratio in [rule], not as a failure. Measured both ways: M8 (the
//           column partials folded with atomicAdd instead of in index order, values otherwise right)
//           passes every tolerance arm at 0,01-0,02 x the bound and fails ONLY here, 14 of 14
//           factored masters; M6 (atomicAdd onto a buffer nobody zeroed) is the opposite mutant — a
//           value bug, caught by [rule]/[lr0] and not by [det], which stays green.

struct AfRef {
  int64_t rows = 0, cols = 0, n = 0;
  bool factored = false;
  std::vector<double> w, nr, nc;                 // master + the two moment estimates
};

struct AfOut {
  double worst_w = 0, worst_nu = 0;
  std::string at_w, at_nu;
  double t1_moved[2] = {0, 0}, t1_decay[2] = {0, 0};   // [0] factored, [1] full-size
};

// One step of the recipe on the host, in double, for one item — the transcription of adafactor.cu's
// six factored launches and four full-size ones. rows/cols/factored/lr_scale/wd arrive in AfRef FROM
// the items init built, so nothing here re-decides them; [shape] and [group] are the arms that judge
// those choices. `n` is the RMS denominator the engine uses: whole numel on the factored branch
// (k_clip_scale reads it.p->numel), the owned length on the other one.
static void af_step_ref(AfRef& r, const std::vector<float>& gf, double rho, double lr, double wd,
                        double eps1, double eps2, double clip, double gscale) {
  const double om = 1.0 - rho;
  std::vector<double> g(gf.size());
  for (size_t i = 0; i < g.size(); i++) g[i] = (double)gf[i] * gscale;
  const int64_t rows = r.rows, cols = r.cols;
  std::vector<double> u(g.size(), 0.0);
  double sumsq = 0.0;
  if (r.factored) {
    std::vector<double> a((size_t)rows), b((size_t)cols);
    for (int64_t i = 0; i < rows; i++) {                     // k_row_mean + k_blend_row
      double m = 0.0;
      for (int64_t j = 0; j < cols; j++) { double v = g[(size_t)i*cols + j]; m += v*v; }
      r.nr[(size_t)i] = rho*r.nr[(size_t)i] + om*(m/(double)cols + eps2);
    }
    double sum_nr = 0.0;                                     // k_sum1
    for (int64_t i = 0; i < rows; i++) sum_nr += r.nr[(size_t)i];
    for (int64_t i = 0; i < rows; i++)                       // k_make_a
      a[(size_t)i] = std::sqrt(sum_nr/(r.nr[(size_t)i] + eps1));
    for (int64_t j = 0; j < cols; j++) {                     // k_col_part + k_col_blend: a SUM, not a mean
      double s = 0.0;
      for (int64_t i = 0; i < rows; i++) { double v = g[(size_t)i*cols + j]; s += v*v; }
      r.nc[(size_t)j] = rho*r.nc[(size_t)j] + om*(s + (double)rows*eps2);
      b[(size_t)j] = 1.0/std::sqrt(r.nc[(size_t)j] + eps1);
    }
    for (int64_t i = 0; i < rows; i++)                       // k_rms_f's u^2, k_upd_f's u
      for (int64_t j = 0; j < cols; j++) {
        double v = g[(size_t)i*cols + j]*a[(size_t)i]*b[(size_t)j];
        u[(size_t)i*cols + j] = v; sumsq += v*v;
      }
  } else {                                                   // k_sq_rms_nf + k_upd_nf
    for (size_t i = 0; i < g.size(); i++) {
      r.nr[i] = rho*r.nr[i] + om*(g[i]*g[i] + eps2);
      const double v = g[i]/std::sqrt(r.nr[i] + eps1);
      u[i] = v; sumsq += v*v;
    }
  }
  double ic = 1.0;                                           // k_clip_scale
  if (clip > 0.0) {
    double ms = sumsq/(double)r.n; if (!(ms > 0.0)) ms = 0.0;
    const double q = std::sqrt(ms)/clip;
    if (q > 1.0) ic = 1.0/q;
  }
  const double dcy = 1.0 - lr*wd, kc = lr*ic;
  for (size_t i = 0; i < r.w.size(); i++) r.w[i] = r.w[i]*dcy - kc*u[i];
}

// Snapshot the model, then run `steps` applications on both sides and compare. Extracted because the
// same loop has to run at clip=1 (the recipe) AND at clip=0: the update-RMS clip renormalises u to
// RMS ~= 1, which erases any UNIFORM scale error in `a`/`b` from the weights — a column factor kept as
// a MEAN instead of a SUM (M2) is exactly that, and it is invisible on the weights while clip is on.
static void af_mirror_run(Adafactor& af, const std::vector<std::vector<float>>& G,
                          double clip, float lr, int steps, AfOut& out) {
  std::vector<AfRef> ref(af.items.size());
  std::vector<std::vector<float>> base(af.items.size());      // the weights BEFORE step 1, for [t1]
  for (size_t i = 0; i < af.items.size(); i++) {
    Adafactor::Item& it = af.items[i];
    if (!it.mine || it.len <= 0) continue;
    AfRef& r = ref[i];
    r.factored = it.factored; r.rows = it.rows; r.cols = it.cols;
    r.n = it.factored ? it.p->numel : it.len;
    r.w.resize((size_t)it.len);
    std::vector<float> h((size_t)it.p->numel);
    it.p->to_host(h.data());
    base[i].assign(h.begin() + it.off, h.begin() + it.off + it.len);
    for (int64_t k = 0; k < it.len; k++) r.w[(size_t)k] = (double)h[(size_t)(it.off + k)];
    h.resize((size_t)it.nu_r->numel);
    it.nu_r->to_host(h.data());
    r.nr.assign(h.begin(), h.end());
    if (it.factored) {
      h.resize((size_t)it.cols);
      it.nu_c->to_host(h.data());
      r.nc.assign(h.begin(), h.end());
    }
  }
  for (int step = 1; step <= steps; step++) {
    // the same rho the engine computes, in the engine's own float arithmetic
    const double rho = std::max(af.rho_inf, 1.f - std::pow((float)step, -af.beta2));
    for (size_t i = 0; i < af.items.size(); i++) {
      Adafactor::Item& it = af.items[i];
      if (!it.mine || it.len <= 0) continue;
      it.p->zero_grad();
      it.p->grad->from_host(G[i].data());
    }
    af.apply(lr, 1.f);
    for (size_t i = 0; i < af.items.size(); i++) {
      Adafactor::Item& it = af.items[i];
      AfRef& r = ref[i];
      if (r.n <= 0) continue;
      const double lr_i = (double)(lr * it.lr_scale);
      af_step_ref(r, G[i], rho, lr_i, (double)it.wd, af.eps1, af.eps2, clip, 1.0);
      std::vector<float> h((size_t)it.p->numel);
      it.p->to_host(h.data());
      double mw = 0.0;
      for (int64_t k = 0; k < it.len; k++)
        mw = std::max(mw, std::fabs((double)h[(size_t)(it.off + k)]));
      const double bw = 1e-7 + 2e-5 * mw;
      double ew = 0.0;
      for (int64_t k = 0; k < it.len; k++)
        ew = std::max(ew, std::fabs(r.w[(size_t)k] - (double)h[(size_t)(it.off + k)]));
      if (ew / bw > out.worst_w) { out.worst_w = ew / bw; out.at_w = it.name; }
      // the two factor vectors live on scales ~rows apart (a row MEAN against a column SUM, so nu_c ~
      // rows*nu_r), which is why each side gets a bound of its own: one shared bound judged the column
      // factor 2000x too tightly and reported a 2,5e-7 float rounding as 11x the tolerance.
      double rn = 0.0;
      std::vector<float> v((size_t)it.nu_r->numel);
      it.nu_r->to_host(v.data());
      double mn = 0.0, en = 0.0;
      for (size_t k = 0; k < r.nr.size(); k++) {
        mn = std::max(mn, std::fabs((double)v[k]));
        en = std::max(en, std::fabs(r.nr[k] - (double)v[k]));
      }
      rn = std::max(rn, en / (1e-9 + 2e-5 * mn));
      if (it.factored) {
        v.resize((size_t)it.cols);
        it.nu_c->to_host(v.data());
        mn = 0.0; en = 0.0;
        for (size_t k = 0; k < r.nc.size(); k++) {
          mn = std::max(mn, std::fabs((double)v[k]));
          en = std::max(en, std::fabs(r.nc[k] - (double)v[k]));
        }
        rn = std::max(rn, en / (1e-9 + 2e-5 * mn));
      }
      if (rn > out.worst_nu) { out.worst_nu = rn; out.at_nu = it.name; }
      if (step == 1) {
        const int br = r.factored ? 0 : 1;
        const double dec = lr_i * (double)it.wd;
        for (int64_t k = 0; k < it.len; k++) {
          out.t1_moved[br] += std::fabs((double)h[(size_t)(it.off + k)] - (double)base[i][(size_t)k]);
          out.t1_decay[br] += std::fabs((double)base[i][(size_t)k]) * dec;
        }
      }
    }
  }
}

static int test_adaf() {
  int fails = 0;
  Config c; c.n_layer = 2; c.n_embd = 256; c.head_size = 64; c.vocab_size = 640;
  c.ctx_len = 32; c.micro_bsz = 1; c.seed = 7;
  Model m; m.cfg = c; m.build();
  Adafactor af; std::string err;
  if (!af.init(m, err)) { printf("[adaf-init  ] init FAILED: %s\n", err.c_str()); return 1; }
  // Fixed gradients, one vector per item, in init's order — the mirror and the engine see the same g at
  // the same offset, so every disagreement below is arithmetic and not a different input.
  std::vector<std::vector<float>> G(af.items.size());
  for (size_t i = 0; i < af.items.size(); i++) {
    G[i].resize((size_t)af.items[i].p->numel);
    for (auto& v : G[i]) v = randn_f() * 0.03f;
  }
  int bad = 0;
  for (auto& it : af.items) it.p->zero_grad();   // the grad tensors are lazy (core.cu:296-300), and the
                                                 // mirror feeds gradients through them, so an absent
                                                 // grad here would be a bug and not the usual state
  for (auto& it : af.items) {
    if (!it.p->grad) bad++;
    if (it.factored && (it.off != 0 || it.len != it.p->numel)) bad++;
    if (it.len > it.p->numel) bad++;
    if (it.factored && (it.rows != it.p->dim(0) || it.cols != it.p->dim(1))) bad++;
  }
  printf("[adaf-init  ] %zu items, %ld factored, %lld B of state on this rank, t=%ld: %d that do not "
         "line up with their leaf -- %s\n", af.items.size(), af.factored_items, (long long)af.state_bytes,
         af.t, bad, bad ? "FAIL" : "ok");
  fails += !!bad;
  const float LR = 1e-3f, GSCALE = 1.f;    // one scheduled step, no global clip: the arms below are about
  const int STEPS = 8;                        // the rule, and gscale only scales it


  // --- [rule] + [t1]: the mirror twice, once on the recipe (clip=1) and once with the update-RMS clip
  //     off, because the two see different mistakes. inv_clip renormalises u to RMS ~= clip, so a
  //     UNIFORM scale error in `a`/`b` disappears from the weights while clip is on — measured on M9
  //     (b scaled by sqrt(rows)): 0,02 x the bound at clip=1 and 49 458 x at clip=0, and nothing else
  //     in this file fails. A NON-uniform one (M2, the column factor as a mean) survives the clip at
  //     2 861 x and grows to 15 087 x without it, so both arms are load-bearing for different reasons.
  AfOut o1, o0;
  af_mirror_run(af, G, 1.0, LR, STEPS, o1);
  bool rule_ok = o1.worst_w <= 1.0 && o1.worst_nu <= 1.0;
  printf("[adaf-rule ] %d steps x %zu items against the double mirror, clip=1: worst weight %.2f x the "
         "bound (@ %s), worst factor %.2f x (@ %s) -- %s\n", STEPS, af.items.size(), o1.worst_w,
         o1.at_w.c_str(), o1.worst_nu, o1.at_nu.c_str(), rule_ok ? "ok" : "FAIL");
  {
    Model mn; mn.cfg = c; mn.build();
    Adafactor an; std::string en;
    if (!an.init(mn, en)) { printf("[adaf-noclip] init FAILED: %s\n", en.c_str()); fails++; }
    else {
      an.clip = 0.f;
      af_mirror_run(an, G, 0.0, LR, STEPS, o0);
      rule_ok = rule_ok && o0.worst_w <= 1.0 && o0.worst_nu <= 1.0;
      printf("[adaf-noclip] the same %d steps with adaf_clip=0, where nothing renormalises u: worst "
             "weight %.2f x the bound (@ %s), worst factor %.2f x -- %s\n", STEPS, o0.worst_w,
             o0.at_w.c_str(), o0.worst_nu, o0.worst_w <= 1.0 ? "ok" : "FAIL");
      if (o0.worst_w > 1.0) printf("        !! THIS is the arm that sees a sqrt(rows) error on the column "
                                   "factor as the ~16x update it is (2.0/adafactor.cu:200 has it)\n");
    }
  }
  if (!rule_ok) printf("        !! the eps2 floors are the other invisible ones: without them nu_c freezes "
                       "at 0 once rho_t -> 1, and a mean column factor is off by sqrt(rows) (see "
                       "adafactor.h:16-35)\n");
  // [t1]: 2.0's blend leaves om = 1 - 1^-0,8 = 0 exactly, so a == 0 and nothing but decay moves. Judged
  // on the FACTORED branch alone: an item stuck at nu = 0 divides by eps1 = 1e-30 and the clip
  // renormalises that to sign(g), so the vectors move even when the matrices do not — measured on the
  // inverted-blend mutant, where the aggregate ratio stayed at 54x and the factored one fell to 1.
  bool t1_ok = o1.t1_moved[0] > 5.0 * o1.t1_decay[0];
  printf("[adaf-t1    ] step 1 factored: moves %.2e against decay-alone %.2e (ratio %.1f); full-size "
         "%.2e vs %.2e (ratio %.1f) -- %s\n", o1.t1_moved[0], o1.t1_decay[0],
         o1.t1_moved[0] / std::max(1e-30, o1.t1_decay[0]), o1.t1_moved[1], o1.t1_decay[1],
         o1.t1_moved[1] / std::max(1e-30, o1.t1_decay[1]), t1_ok ? "ok" : "FAIL");
  if (!t1_ok) printf("        !! rho_t = 1 - t^-beta2 WITHOUT the max(rho_inf, .) floor is 2.0's swapped "
                     "blend: step 1 of every run is a no-op and E6 is what it trains\n");
  fails += !rule_ok + !t1_ok;

  // --- [shape]: the factoring rule and the bytes it buys, priced from the shapes by hand.
  int64_t want_bytes = 0, mats = 0, vectors = 0, skipped = 0;
  for (size_t i = 0; i < af.items.size(); i++) {
    auto& it = af.items[i];
    Tensor* p = it.p;
    const bool by_hand = p->ndim() == 2 && p->dim(0) >= 128 && p->dim(1) >= 128;
    if (by_hand != it.factored) { skipped++; continue; }
    if (it.factored) mats++; else vectors++;
    want_bytes += 4 * (by_hand ? it.rows + it.cols : p->numel);
  }
  bool shape_ok = skipped == 0 && want_bytes == af.state_bytes && mats > 0 && vectors > 0;
  printf("[adaf-shape ] %lld factored (rows+cols), %lld full-size, 128 on BOTH dims: %zd disagreements "
          "with adaf_factored | state %lld B vs hand %lld B -- %s\n", (long long)mats, (long long)vectors,
         (size_t)skipped, (long long)af.state_bytes, (long long)want_bytes, shape_ok ? "ok" : "FAIL");
  if (!shape_ok) printf("        !! this number is the `s` term of 12.1 and of memmodel.adafactor_bytes; "
                        "a threshold read on one dim only moves every rung of the ladder\n");
  // the boundary itself, on shapes a 2-layer model does not contain
  {
    std::vector<float> zeros(262144, 0.f);
    const int64_t K[][2] = {{127, 128}, {128, 127}, {127, 127}, {128, 128}, {128, 2048}, {2, 4}};
    int bad = 0;
    for (auto& s : K) {
      Tensor* t = param_from_host({s[0], s[1]}, zeros.data());
      bool want = s[0] >= 128 && s[1] >= 128;
      bad += (adaf_factored(t) != want);
    }
    Tensor* v = param_from_host({256}, zeros.data());
    bad += adaf_factored(v);                       // a 1-D leaf is never factored
    printf("[adaf-128   ] 6 rectangles + 1 vector at the ADAF_MIN_FACTOR_DIM boundary: %d wrong -- %s\n",
           bad, bad ? "FAIL" : "ok");
    fails += !!bad;
  }
  fails += !shape_ok;

  // --- [group]: the same lr/wd AdamW's groups give, and AdamW owns nothing under opt=adafactor.
  {
    AdamW opt; opt.init(m, c.beta1, c.beta2, c.adam_eps, AdamW::Takes::ALL);
    AdamW none; none.init(m, c.beta1, c.beta2, c.adam_eps, AdamW::Takes::NONE);
    std::map<Tensor*, std::pair<float, float>> g;
    for (auto& it : opt.items) g[it.p] = {it.lr_scale, it.wd};
    int missing = 0, wrong = 0;
    for (auto& it : af.items) {
      auto f = g.find(it.p);
      if (f == g.end()) { missing++; continue; }
      wrong += (f->second.first != it.lr_scale) || (f->second.second != it.wd);
    }
    bool group_ok = !missing && !wrong && !opt.items.empty() && none.items.empty() && none.owned_elems() == 0;
    printf("[adaf-group ] %zu/%zu items carry AdamW's own (lr_scale, wd); Takes::NONE leaves AdamW with "
           "%lld of %lld elems -- %s\n", af.items.size() - missing, af.items.size(),
           (long long)none.owned_elems(), (long long)opt.owned_elems(), group_ok ? "ok" : "FAIL");
    if (!group_ok) printf("        !! G3 compares adamw+int8+SR against adafactor+int8+SR as ONE variable;"
                          " a different lr or decay here and it compares two recipes (adafactor.h:37-41)\n");
    fails += !group_ok;
  }

  // --- [lr0]: base_lr 0 must not touch a byte -- of the master, of the codes, or of the factors.
  {
    std::vector<std::vector<float>> w0(af.items.size()), nr0(af.items.size()), nc0(af.items.size());
    for (size_t i = 0; i < af.items.size(); i++) {
      auto& it = af.items[i];
      w0[i].resize((size_t)it.p->numel); it.p->to_host(w0[i].data());
      nr0[i].resize((size_t)it.nu_r->numel); it.nu_r->to_host(nr0[i].data());
      if (it.factored) { nc0[i].resize((size_t)it.cols); it.nu_c->to_host(nc0[i].data()); }
    }
    long t_before = af.t;
    for (size_t i = 0; i < af.items.size(); i++) af.items[i].p->grad->from_host(G[i].data());
    af.apply(0.f, GSCALE);
    int64_t moved = 0;
    for (size_t i = 0; i < af.items.size(); i++) {
      auto& it = af.items[i];
      std::vector<float> h((size_t)it.p->numel); it.p->to_host(h.data());
      moved += !std::equal(h.begin(), h.end(), w0[i].begin());
      std::vector<float> a((size_t)it.nu_r->numel); it.nu_r->to_host(a.data());
      moved += !std::equal(a.begin(), a.end(), nr0[i].begin());
      if (it.factored) {
        std::vector<float> b((size_t)it.cols); it.nu_c->to_host(b.data());
        moved += !std::equal(b.begin(), b.end(), nc0[i].begin());
      }
    }
    bool lr0_ok = moved == 0;
    printf("[adaf-lr0   ] apply(0) over %zu items: %lld tensors of master/nu_r/nu_c changed a byte, "
           "t %ld -> %ld (the step counter ages, the state does not) -- %s\n", af.items.size(),
           (long long)moved, t_before, af.t, lr0_ok ? "ok" : "FAIL");
    if (!lr0_ok) printf("        !! the lr=0 resume gates in tests/int8_master.py compare BYTES on the "
                        "strength of this skip\n");
    fails += !lr0_ok;
  }

  // --- [int8]: an int8 master through adafactor's own write-back is still the projection.
  {
    // weight_decay=0 for this arm ALONE: with g == 0 the update is exactly zero only if the decoupled
    // decay is zero too, and a decayed master is supposed to move — the backbone matrices sit in the
    // decay group, so without this the filter below would find nothing to check (measured first run:
    // "12 int8 leaves, 0 of them factored and undecayed").
    Config ci8 = c; ci8.int8_master = true; ci8.weight_decay = 0.f;
    Model mi; mi.cfg = ci8; mi.build();
    mi.use_int8_masters();          // BEFORE init: the fp32 transient apply() decodes into is sized at
                                    // init from what is int8 then, which is why train.cu builds the
                                    // optimizer after the conversion too (train.cu:912-917)
    Adafactor a2; std::string e2;
    if (!a2.init(mi, e2)) { printf("[adaf-int8  ] init FAILED: %s\n", e2.c_str()); fails++; }
    long converted = 0;
    for (auto& p : mi.params) converted += (p.t->q != nullptr);
    std::vector<Tensor*> mats;
    std::vector<std::vector<int8_t>> q0;
    std::vector<std::vector<float>> s0;
    for (auto& p : mi.params) {
      if (!p.t->q) continue;
      mats.push_back(p.t);
      q0.emplace_back((size_t)p.t->numel); s0.emplace_back((size_t)p.t->dim(0));
      cudaMemcpy(q0.back().data(), p.t->q, (size_t)p.t->numel, cudaMemcpyDeviceToHost);
      cudaMemcpy(s0.back().data(), p.t->qs, 4 * (size_t)p.t->dim(0), cudaMemcpyDeviceToHost);
      p.t->zero_grad(); p.t->grad->fill(0.f);
    }
    // Only the leaves whose group does not decay, and only the factored ones: with g == 0 the update is
    // exactly zero for those, so the ONLY thing that can move a byte is the decode -> update -> encode
    // round trip -- and absmax/127 makes that a fixed point. A decayed leaf is supposed to move.
    int64_t stepped = 0;
    std::vector<int64_t> idx;
    for (size_t j = 0; j < mats.size(); j++)
      for (auto& it : a2.items)
        if (it.p == mats[j] && it.wd == 0.f && it.factored && it.mine) { idx.push_back((int64_t)j); stepped++; }
    a2.apply(LR, GSCALE);
    int64_t diff_codes = 0, diff_scale = 0;
    for (int64_t j : idx) {
      Tensor* p = mats[j];
      std::vector<int8_t> q((size_t)p->numel);
      cudaMemcpy(q.data(), p->q, (size_t)p->numel, cudaMemcpyDeviceToHost);
      std::vector<float> s((size_t)p->dim(0));
      cudaMemcpy(s.data(), p->qs, 4 * (size_t)p->dim(0), cudaMemcpyDeviceToHost);
      for (int64_t e = 0; e < p->numel; e++) diff_codes += (q[e] != q0[j][e]);
      for (int64_t r = 0; r < p->dim(0); r++) diff_scale += (s[r] != s0[j][r]);
    }
    bool fixed_point = diff_codes == 0 && diff_scale == 0;
    // Phase B — the write-back LANDS. A projection that is never written to the leaf passes phase A
    // with the same perfect score, which is exactly why tests/int8_master.py has a [muon] arm; this is
    // that control for adafactor.cu's own path. With clip=1 the update RMS-normalises to about lr per
    // element, so lr is raised here (4e-3 against a quantum of absmax/127 ~ 5e-4) rather than the
    // gradient, and nearly every code in the matrix has to move.
    for (auto* p : mats) p->grad->fill(10.f);
    a2.apply(4e-3f, GSCALE);
    int64_t moved_codes = 0, total = 0;
    for (int64_t j : idx) {
      Tensor* p = mats[j];
      std::vector<int8_t> q((size_t)p->numel);
      cudaMemcpy(q.data(), p->q, (size_t)p->numel, cudaMemcpyDeviceToHost);
      for (int64_t e = 0; e < p->numel; e++) moved_codes += (q[e] != q0[j][e]);
      total += p->numel;
    }
    double rate = (double)moved_codes / (double)std::max<int64_t>(1, total);
    bool lands = rate > 0.9;
    bool int8_ok = converted > 0 && stepped > 0 && fixed_point && lands;
    printf("[adaf-int8  ] %ld int8 leaves, %lld factored and undecayed | g=0: %lld codes and %lld row "
           "scales differ from their own quantisation | g=10 at lr=4e-3: %.3f of %lld codes moved -- %s\n",
           converted, (long long)stepped, (long long)diff_codes, (long long)diff_scale, rate,
           (long long)total, int8_ok ? "ok" : "FAIL");
    if (!fixed_point) printf("        !! a mean-based scale has no fixed point: this is item 1's "
                             "[roundtrip] seen through THIS optimizer's write-back (adafactor.cu:324-356)\n");
    if (!lands) printf("        !! the update is being computed and thrown away — sc_w never reaches q\n");
    fails += !int8_ok;
  }

  // --- [det]: the same build, the same gradients, in a second Model -> byte-identical weights and
  //     factors. Freezes the fixed-order reductions: an atomicAdd in the moment path passes every
  //     tolerance arm above and still fails this.
  {
    // Two models on the same seed, two fresh optimizers, the same gradients, three steps each. They are
    // separate objects so the comparison cannot inherit the history of `af` above — the point is that
    // two runs of the SAME sequence land on the same bytes, which is what [lr0] and [int8] assume.
    Model mA; mA.cfg = c; mA.build();
    Model mB; mB.cfg = c; mB.build();
    Adafactor xA, xB; std::string ea, eb;
    if (!xA.init(mA, ea) || !xB.init(mB, eb)) {
      printf("[adaf-det   ] init FAILED: %s %s\n", ea.c_str(), eb.c_str()); return fails + 1;
    }
    for (int step = 1; step <= 3; step++) {
      for (size_t i = 0; i < xA.items.size(); i++) {
        xA.items[i].p->zero_grad(); xB.items[i].p->zero_grad();
        xA.items[i].p->grad->from_host(G[i].data());
        xB.items[i].p->grad->from_host(G[i].data());
      }
      xA.apply(LR, GSCALE); xB.apply(LR, GSCALE);
    }
    int64_t wdiff = 0, ndiff = 0;
    for (size_t i = 0; i < xA.items.size(); i++) {
      auto& x = xA.items[i]; auto& y = xB.items[i];
      std::vector<float> a((size_t)x.p->numel), b((size_t)y.p->numel);
      x.p->to_host(a.data()); y.p->to_host(b.data());
      x.p->to_host(a.data()); y.p->to_host(b.data());
      wdiff += !std::equal(a.begin(), a.end(), b.begin());
      std::vector<float> c1((size_t)x.nu_r->numel), c2((size_t)y.nu_r->numel);
      x.nu_r->to_host(c1.data()); y.nu_r->to_host(c2.data());
      ndiff += !std::equal(c1.begin(), c1.end(), c2.begin());
      if (x.factored) {
        std::vector<float> d1((size_t)x.cols), d2((size_t)y.cols);
        x.nu_c->to_host(d1.data()); y.nu_c->to_host(d2.data());
        ndiff += !std::equal(d1.begin(), d1.end(), d2.begin());
      }
    }
    bool det_ok = wdiff == 0 && ndiff == 0;
    printf("[adaf-det   ] two fresh runs, same seed and same gradients, 3 steps: %lld masters and %lld "
           "factor vectors that are not byte-identical -- %s\n", (long long)wdiff, (long long)ndiff,
           det_ok ? "ok" : "FAIL");
    if (!det_ok) printf("        !! the moment path has an order-dependent reduction in it; every "
                        "byte-exact arm in this file assumes it does not (adafactor.cu:21-25)\n");
    fails += !det_ok;
  }
  return fails;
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
  fails += test_tern8();
  fails += test_gstream();
  fails += test_adaf();

  printf("\n==== %s (%d failing checks) ====\n", fails ? "FAILURES" : "ALL GREEN", fails);
  return fails ? 1 : 0;
}
