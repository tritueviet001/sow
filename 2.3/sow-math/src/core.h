// sow-math 2.2 — native C/C++/CUDA training engine core.
// A minimal reverse-mode autograd over fp32 CUDA tensors, cuBLAS-backed GEMMs,
// and the buffer/graph helpers the RWKV-7 / BitNet-b1.58 trainer is built on.
//
// The computation path mirrored here is the *fp32 eager* arm of 2.1/sow-math —
// which is exactly what a Tesla T4 (sm_75, no bf16 tensor cores) runs, and the
// numeric reference the parity tests check against.
#ifndef SOW_CORE_H
#define SOW_CORE_H

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define SOW_CUDA(x)                                                                  \
  do {                                                                              \
    cudaError_t _e = (x);                                                           \
    if (_e != cudaSuccess) {                                                        \
      size_t _fr=0,_tot=0; cudaMemGetInfo(&_fr,&_tot);                               \
      fprintf(stderr, "[cuda] %s:%d %s (device free %.2f / total %.2f GB)\n",       \
              __FILE__, __LINE__, cudaGetErrorString(_e), _fr/1073741824.0, _tot/1073741824.0); \
      abort();                                                                      \
    }                                                                               \
  } while (0)

namespace sow {

enum class Dev { CPU, CUDA };

struct Node;

// ---------------------------------------------------------------------------
// Tensor: a device (or host) fp32 buffer with a shape and autograd metadata.
// ---------------------------------------------------------------------------

struct Tensor {
  float* d = nullptr;              // device pointer when dev==CUDA (owns buffer unless view)
  Dev dev_ = Dev::CUDA;
  std::vector<int64_t> shape;
  int64_t numel = 0;

  // P3 item 1 — the int8 master of a BitNet matrix: one FULL-RANGE int8 code per parameter plus one
  // fp32 scale per row. (The {-1,0,+1} ternary grid is NOT stored here: it is projected at forward time
  // by `wternary` on the decoded values, so the master keeps the resolution the optimizer updates need.)
  // `q != nullptr` means `d` is null: this leaf stores one code per
  // parameter plus ONE FP32 SCALE PER ROW (`qs[r] = absmax(row r)/127`), and costs 1 B/param where the
  // fp32 master cost 4. absmax per row — not mean per matrix, which an earlier draft of this comment
  // claimed: a mean-based scale has no fixed point (mean|q*s| = s*mean|q|, so every requantise would
  // shrink the weights), while absmax makes encode(decode(q,s)) == (q,s) bit for bit. Per-row is also
  // the property that lets item 2b requantise ONE SLICE of rows from only that slice's data.
  int8_t* q = nullptr;
  float*  qs = nullptr;            // device array: one scale per row
  int64_t qbytes = 0, qsbytes = 0; // what dev_alloc handed back, for the arena ledger

  bool leaf = false;              // parameter / input: owns its own grad accumulator
  // PLAN 12.2 P3 item 2b-i: a ternary int8 leaf whose gradient is folded into the master slice by slice
  // during backward. Set by ternary_linear, and read by accum_grad as "do not allocate `grad`" — the
  // whole point of the item is that this leaf never owns the 4 B/param accumulator.
  bool streamed = false;
  bool owns = true;              // false => shares d with base_ (a view/reshape)
  Tensor* base_ = nullptr;       // for views: the owning tensor
  Tensor* grad = nullptr;        // accumulated gradient (same shape), heap-owned
  Node* node = nullptr;          // producing op (nullptr for leaves / fresh data)
  int64_t seq = 0;               // creation order, used to topologically sort backward

  Tensor() = default;
  ~Tensor();

  Tensor(const Tensor&) = delete;
  Tensor& operator=(const Tensor&) = delete;

  int64_t ndim() const { return (int64_t)shape.size(); }
  int64_t dim(int i) const { return shape[i]; }
  Dev dev() const { return dev_; }

  static int64_t volume(const std::vector<int64_t>& s) {
    int64_t v = 1;
    for (int64_t x : s) v *= x;
    return v;
  }

  // Allocate an empty / zeroed tensor. Registered in the graph arena.
  static Tensor* empty(std::vector<int64_t> shape, bool zero);
  static Tensor* wrap(std::vector<int64_t> shape, float* dev_ptr) {
    Tensor* t = new Tensor();
    t->dev_ = Dev::CUDA; t->shape = std::move(shape);
    t->numel = volume(t->shape); t->d = dev_ptr; t->owns = false;
    return t;
  }
  void to_host(float* dst) const;
  void from_host(const float* src);
  void fill(float v);
  void zeros_() { fill(0.f); }
  // Give the fp32 payload back to the arena and set `d` to null. Only an int8 master leaf is left
  // holding nothing but codes after this, and the byte it releases is the 3 B/param P3 item 1 buys.
  void release_master();

  // Ensure the grad accumulator exists (shape == this) and is zeroed.
  void zero_grad();
  bool requires_grad() const { return leaf; }
};

// A device matrix block used by the model: n_rows x n_cols row-major fp32.
// ---------------------------------------------------------------------------
// cuBLAS context (single global handle) + GEMM helpers.
// ---------------------------------------------------------------------------
namespace linalg {
void init();
void shutdown();
// Row-major C[m,n] = alpha*op(A)op(B) + beta*C. transX flips to column-major for cublas.
// lda/ldb default to (-1): the stride each operand's own shape implies (m/k for a transposed A,
// k/n for a transposed B). A caller that hands over a SLICE of a matrix has to say so — the slice's
// rows are shorter than the matrix it was cut from, and the derived stride would then read the wrong
// pitch. That is exactly what the grad-stream dW needs (PLAN 12.2 P3 item 2b): a column-slice of the
// incoming gradient, reduced against the full micro-batch.
void gemm(int m, int n, int k, const float* A, bool tA, const float* B, bool tB,
          float* C, float alpha = 1.f, float beta = 0.f, int lda = -1, int ldb = -1);
} // namespace linalg

// ---------------------------------------------------------------------------
// Autograd graph / arena. Nodes run backward in reverse creation order.
// ---------------------------------------------------------------------------
struct Node {
  Tensor* out = nullptr;
  std::vector<Tensor*> ins;
  // backward(): reads out->grad, accumulates into each ins[i]->grad.
  void (*fn)(Node*) = nullptr;
  // Set while g_record is off: a checkpointed forward pass keeps no graph, so the walker skips it.
  bool dead = false;
  bool fired = false;              // already differentiated this step
  int64_t tseq = 0;                // arena size at registration, for windowed teardown
  // scratch pointers for the op's backward (op-specific).
  Tensor* s0 = nullptr; Tensor* s1 = nullptr; Tensor* s2 = nullptr;
  Tensor* s3 = nullptr; Tensor* s4 = nullptr; Tensor* s5 = nullptr; Tensor* s6 = nullptr;
  int64_t i0 = 0, i1 = 0, i2 = 0, i3 = 0;
  float f0 = 0.f, f1 = 0.f;
};

// Register a node so backward() can walk it. Returns the node (caller fills it).
Node* register_node(Node* n);
// Mark a tensor as a leaf/parameter for grad bookkeeping.
void register_leaf(Tensor* t);
// Allocate a data-sharing view of `base` with a new shape (arena-owned).
Tensor* make_view(Tensor* base, std::vector<int64_t> shape);

// Accumulate src into dst (creating dst->grad lazily). Handles same-shape.
void accum_grad(Tensor* dst, const Tensor* src);
// Reduce src to out_shape by summing broadcast dims and add into dst->grad.
void accum_grad_reduced(Tensor* dst, const Tensor* src);

// Run reverse-mode autodiff. Clears all non-leaf grads first if clear_first.
void backward(Tensor* loss);
// Run reverse-mode autodiff from a root whose ->grad is already seeded (for gradcheck).
void backward_seeded(Tensor* root);
// Free all transient (non-leaf) tensors + nodes from the arena.
void free_step();
// Zero every leaf's grad accumulator.
void zero_leaf_grads(const std::vector<Tensor*>& params);

// Activation checkpointing hooks. With g_record off, ops build no backward graph, so a
// block's forward can be run, its output copied out, and every scratch buffer it touched
// torn down to the mark taken before it.
extern bool g_record;
size_t arena_mark();
// `keep` protects post-mark tensors that must survive (boundary copies).
void arena_free_after(size_t mark, const std::vector<Tensor*>& keep = {});

// Device allocation with footprint accounting. An fp32-eager graph has no other way to
// tell you what a micro-batch costs before it takes the whole card down.
void* dev_alloc(size_t bytes);
// Return a dev_alloc block to the cache. `bytes` must be exactly buf_bytes() of the owning
// tensor: the size class is recomputed from it, so a mismatch would leak the block into a
// class nothing can hit.
void dev_free(void* p, size_t bytes);
size_t arena_live();        // bytes held by live buffers right now
size_t arena_peak();        // high-water mark since the last arena_reset_peak()
size_t arena_reserved();    // bytes the driver has actually given us (live + idle cache)
size_t arena_idle();        // reserved bytes sitting in the free list, ready for reuse
uint64_t arena_allocs();    // buffer requests since the last arena_reset_peak()
uint64_t arena_cache_hits();
// Start of a measured step: peak and the malloc/hit counters then describe ONE step.
void arena_reset_peak();

// Host-to-device copy through a small pinned ring instead of a blocking cudaMemcpy from pageable
// memory. `dst` is a device pointer, `src` may be freed the moment this returns.
void stage_upload(void* dst, const void* src, size_t bytes);
// 0 routes stage_upload back through the blocking pageable cudaMemcpy it replaced, so the two
// paths can be A/B-ed inside one session on the same two cards. Default 1.
void set_pin_h2d(bool on);

// Pinned host memory, which is the only thing that makes a D2H a real DMA and the only source that
// makes an H2D one. Refusal comes back as nullptr instead of as a fallback: a run that quietly kept
// its data on the card would report a `peak` that means something else.
void* host_alloc(size_t bytes);
void  host_free(void* p);
// Return a buffer a Tensor points at but the arena does not track -- a checkpoint boundary that
// lives for exactly one replay. Both halves of what ~Tensor does, in one place: a hand-managed
// buffer that skipped the first would drift the counter every memory number in PLAN.md is read off.
void  dev_release(void* d, int64_t numel);

// ---------------------------------------------------------------------------
// Small device helpers (used by ops + tests). All operate fp32.
// ---------------------------------------------------------------------------
namespace kern {
void axpy(float a, const Tensor* x, Tensor* y);      // y += a*x (same numel)
void add(float a, const Tensor* x, const Tensor* b, Tensor* y); // y = a*x + b
void copy(const Tensor* src, Tensor* dst);
float sum_all(const Tensor* x);
float dot(const Tensor* a, const Tensor* b);
// sum over all axes except the ones kept in keep_shape (broadcast reduce).
void sum_to(const Tensor* src, Tensor* dst, const std::vector<int64_t>& keep_shape);
} // namespace kern

float randn_f();          // standard normal (Box-Muller, thread-safe-ish, for init/tests)
void seed_rng(uint64_t s);


} // namespace sow

#endif
