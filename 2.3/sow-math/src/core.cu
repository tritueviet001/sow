// sow-math 2.2 core implementation: Tensor arena, cuBLAS GEMM, autograd, helpers.
#include "core.h"
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <random>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <map>

namespace sow {

// ---- global graph arena ---------------------------------------------------
static std::vector<Tensor*> g_tensors;
static std::vector<Node*> g_nodes;
static std::vector<Tensor*> g_leaves;   // params (for zero_grad bookkeeping)
static int64_t g_seq = 0;

// ---- footprint census + caching allocator ---------------------------------
bool g_record = true;
size_t arena_mark() { return g_tensors.size(); }
static size_t g_live = 0, g_peak = 0;
static size_t buf_bytes(int64_t numel) { return sizeof(float) * (size_t)(numel > 0 ? numel : 1); }

// A micro-batch makes thousands of buffers, and cudaMalloc is a synchronising driver call: at
// 191 M params / 1024 tokens it, not the arithmetic, was most of the step. So blocks are handed
// back to a cache instead of being cudaFree'd, and the next step — which asks for exactly the
// same shapes — hits.
//
// The cache is a best-fit allocator over real byte ranges (same shape as PyTorch's), not a set of
// fixed size classes: rounding every buffer up to a 2 MiB class inflated the footprint from 6.7 GB
// of real requests to 11.5 GB reserved on the 191 M / 512-token fp32 graph, because most
// activations sit just above a class boundary. Buffers are therefore cut out of the extents at
// 512 B granularity, and freeing coalesces with the neighbours on either side, so reserved tracks
// live plus the fragmentation the splitting leaves behind.
//
// Only pointers that came straight back from cudaMalloc are ever cudaFree'd, so eviction frees an
// extent only when coalescing has rebuilt it intact. And a block never spans two extents: the
// runtime checks that a cudaMemcpy/cudaMemset range stays inside one allocation, so a block that
// straddled two cudaMalloc results fails with "invalid argument" the moment it is zeroed, even
// though the addresses themselves are mapped. Every block therefore carries the extent it came
// from (`home`) and coalescing only merges neighbours inside that same extent.
static const size_t GRAIN  = (size_t)2 << 20;   // cudaMalloc extent granularity
static const size_t SEG    = (size_t)32 << 20;  // extent size for small/medium requests
static const size_t SBLOCK = 512;               // block granularity inside an extent
struct Blk { size_t size; bool free; void* home; };
static std::map<void*, Blk> g_blk;                        // by address: neighbours coalesce
static std::map<size_t, std::vector<void*> > g_idle;      // size -> free blocks (buckets never empty)
static std::vector<std::pair<void*, size_t> > g_extents;  // what cudaMalloc actually handed us
static size_t g_idle_bytes = 0, g_reserved = 0;
static uint64_t g_n_alloc = 0, g_n_hit = 0, g_n_malloc = 0;
static uint64_t g_n_out = 0, g_n_stray = 0;   // blocks handed out, and frees we could not match
static uint64_t g_n_dfree = 0;                // frees of a block that was already in the cache

static size_t round_blk(size_t bytes) {          // one buffer
  size_t sz = (bytes + SBLOCK - 1) / SBLOCK * SBLOCK;
  return sz ? sz : SBLOCK;
}
static size_t round_ext(size_t bytes) {          // one driver call
  if (bytes >= SEG) return (bytes + GRAIN - 1) / GRAIN * GRAIN;
  return SEG;                                    // pack small buffers into one big extent
}
static void idle_put(void* p, size_t sz) { g_idle[sz].push_back(p); g_idle_bytes += sz; }
static void idle_del(void* p, size_t sz) {
  std::map<size_t, std::vector<void*> >::iterator b = g_idle.find(sz);
  if (b == g_idle.end()) return;
  for (size_t i = 0; i < b->second.size(); ++i)
    if (b->second[i] == p) { b->second[i] = b->second.back(); b->second.pop_back(); break; }
  if (b->second.empty()) g_idle.erase(b);
  g_idle_bytes -= sz;
}

static void cache_evict() {                    // hand back every extent that is fully idle
  std::vector<std::pair<void*, size_t> > keep;
  for (size_t i = 0; i < g_extents.size(); ++i) {
    void* base = g_extents[i].first; size_t sz = g_extents[i].second;
    std::map<void*, Blk>::iterator it = g_blk.find(base);
    if (it == g_blk.end() || !it->second.free || it->second.size != sz) { keep.push_back(g_extents[i]); continue; }
    idle_del(base, sz); g_blk.erase(it); cudaFree(base); g_reserved -= sz;
  }
  g_extents.swap(keep);
}

void* dev_alloc(size_t bytes) {
  size_t need = round_blk(bytes);
  void* p = nullptr;
  std::map<size_t, std::vector<void*> >::iterator it = g_idle.lower_bound(need);
  if (it != g_idle.end()) {                    // smallest free block that fits
    size_t sz = it->first;
    p = it->second.back(); it->second.pop_back();
    g_idle_bytes -= sz; if (it->second.empty()) g_idle.erase(it);
    g_n_hit++;
    void* home = g_blk[p].home;
    size_t got = (sz - need >= SBLOCK) ? need : sz;
    if (sz - got >= SBLOCK) {                  // put the unused tail back in the cache
      g_blk[(char*)p + got] = Blk{ sz - got, true, home };
      idle_put((char*)p + got, sz - got);
    }
    g_blk[p] = Blk{ got, false, home };
    g_n_out++;
  }
  if (!p) {
    size_t ext = round_ext(need);
    cudaError_t e = cudaMalloc(&p, ext);
    if (e != cudaSuccess) {
      cache_evict();                            // the idle cache is all that stands between us and OOM
      ext = need;                               // then ask for exactly what we hold on to
      p = nullptr; e = cudaMalloc(&p, ext);
      if (e != cudaSuccess) {
        size_t fr = 0, tot = 0; cudaError_t q = cudaMemGetInfo(&fr, &tot);
        // Bytes, not GB, in the first clause: two Kaggle suite runs died quoting `asking 0.000 GB,
        // device free 0.000 / 0.000 GB` for what was a small request, and a reader cannot tell "the card
        // is full" from "there is no card" when every number rounds to zero and cudaMemGetInfo itself
        // failed. The second line says which of the two it was.
        fprintf(stderr, "[cuda] alloc %.3f GB = %llu B failed (%s): device free %.3f / %.3f GB\n"
                        "       engine reserved %.3f GB = in use %.3f + idle %.3f (evicted before this retry);"
                        " live %.3f GB, %llu blocks out, %llu unmatched + %llu repeated frees,"
                        " arena holds %zu tensors\n",
                bytes / 1073741824.0, (unsigned long long)bytes, cudaGetErrorString(e),
                fr / 1073741824.0, tot / 1073741824.0,
                g_reserved / 1073741824.0, (g_reserved - g_idle_bytes) / 1073741824.0,
                g_idle_bytes / 1073741824.0, g_live / 1073741824.0,
                (unsigned long long)g_n_out, (unsigned long long)g_n_stray,
                (unsigned long long)g_n_dfree, g_tensors.size());
        if (q != cudaSuccess)
          fprintf(stderr, "       and cudaMemGetInfo failed too (%s), sticky error %s: no usable context,"
                          " which is a different failure than a full card\n",
                  cudaGetErrorString(q), cudaGetErrorString(cudaPeekAtLastError()));
        abort();
      }
    }
    g_extents.push_back(std::make_pair(p, ext));
    size_t got = (ext - need >= SBLOCK) ? need : ext;
    if (ext - got >= SBLOCK) {                 // the rest of the extent stays available
      g_blk[(char*)p + got] = Blk{ ext - got, true, p };
      idle_put((char*)p + got, ext - got);
    }
    g_blk[p] = Blk{ got, false, p };
    g_reserved += ext; g_n_malloc++; g_n_out++;
  }
  g_n_alloc++;
  g_live += bytes; if (g_live > g_peak) g_peak = g_live;
  return p;
}

void dev_free(void* p, size_t bytes) {
  if (!p) return;
  (void)bytes;                                  // the block records its own extent
  std::map<void*, Blk>::iterator it = g_blk.find(p);
  if (it == g_blk.end()) { g_n_stray++; return; }
  if (it->second.free) { g_n_dfree++; return; }   // already back in the cache: do not merge twice
  it->second.free = true;
  g_n_out--;
  std::map<void*, Blk>::iterator nx = it; ++nx;  // merge with the block above, same extent only
  if (nx != g_blk.end() && nx->second.free && nx->second.home == it->second.home &&
      (char*)it->first + it->second.size == nx->first) {
    idle_del(nx->first, nx->second.size);
    it->second.size += nx->second.size; g_blk.erase(nx);
  }
  if (it != g_blk.begin()) {                     // ... and the one below
    std::map<void*, Blk>::iterator pv = it; --pv;
    if (pv->second.free && pv->second.home == it->second.home &&
        (char*)pv->first + pv->second.size == it->first) {
      idle_del(pv->first, pv->second.size);
      pv->second.size += it->second.size;
      void* base = pv->first; size_t sz = pv->second.size;
      g_blk.erase(it);
      idle_put(base, sz);
      return;
    }
  }
  idle_put(it->first, it->second.size);
}

size_t arena_live() { return g_live; }
size_t arena_peak() { return g_peak; }
size_t arena_reserved() { return g_reserved; }
size_t arena_idle() { return g_idle_bytes; }
uint64_t arena_allocs() { return g_n_alloc; }
uint64_t arena_cache_hits() { return g_n_hit; }
// A measured step starts here: peak and the malloc/hit counters describe ONE step.
void arena_reset_peak() { g_peak = g_live; g_n_alloc = g_n_hit = g_n_malloc = 0; }

// ---- pinned H2D staging ---------------------------------------------------
// A blocking cudaMemcpy from pageable memory is not a copy, it is a rendezvous: the call returns
// only once the DMA has run, and the DMA cannot run until everything queued ahead of it has. At
// accum>1 that puts the whole tail of micro-batch a-1's backward inside micro-batch a's `data`
// phase -- 197 ms host against 0,2 ms of GPU work on the 3060 at the deployed shape, ~320 ms on a
// T4 with no corpus attached at all (runs/kaggle-datawarm-t4.log). Pinned + async makes it a
// submission again: the host copies into a slot, queues the DMA and keeps launching.
//
// The ring IS the reuse rule. A slot may only be refilled once its own DMA has actually run, so
// each slot carries the event recorded right after its copy. Eight slots and two uploads per
// micro-batch (ids, CE targets) put the reuse distance four micro-batches out, which is deep
// enough that the synchronize almost never blocks -- it is there for the day it does.
//
// Slot size grows to the largest request and stays there: cudaHostAlloc is itself a synchronising
// call, so resizing every step would reintroduce the stall it removes.
namespace {
struct StageSlot { void* p = nullptr; size_t cap = 0; cudaEvent_t ev = nullptr; };
StageSlot g_stage[8];
int g_stage_next = 0;
bool g_pin_h2d = true;
} // namespace

void set_pin_h2d(bool on) { g_pin_h2d = on; }

void stage_upload(void* dst, const void* src, size_t bytes) {
  if (bytes == 0) return;
  if (!g_pin_h2d) { SOW_CUDA(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice)); return; }
  StageSlot& sl = g_stage[g_stage_next];
  g_stage_next = (g_stage_next + 1) % (int)(sizeof(g_stage) / sizeof(g_stage[0]));
  if (sl.ev) SOW_CUDA(cudaEventSynchronize(sl.ev));
  if (sl.cap < bytes) {
    if (sl.p) { cudaFreeHost(sl.p); sl.p = nullptr; sl.cap = 0; }
    if (cudaHostAlloc(&sl.p, bytes, cudaHostAllocDefault) != cudaSuccess) {
      // Pinned memory refused: the copy still has to happen, so fall back to the old blocking
      // path rather than failing a run that is hours in.
      SOW_CUDA(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice));
      return;
    }
    sl.cap = bytes;
    SOW_CUDA(cudaEventCreateWithFlags(&sl.ev, cudaEventDisableTiming));
  }
  memcpy(sl.p, src, bytes);
  SOW_CUDA(cudaMemcpyAsync(dst, sl.p, bytes, cudaMemcpyHostToDevice, nullptr));
  SOW_CUDA(cudaEventRecord(sl.ev, nullptr));
}

void* host_alloc(size_t bytes) {
  void* p = nullptr;
  if (cudaHostAlloc(&p, bytes, cudaHostAllocDefault) != cudaSuccess) {
    cudaGetLastError();          // clear it, or the next SOW_CUDA aborts naming the wrong call
    return nullptr;
  }
  return p;
}
void host_free(void* p) { if (p) cudaFreeHost(p); }

void dev_release(void* d, int64_t numel) {
  if (!d) return;
  g_live -= buf_bytes(numel);
  dev_free(d, buf_bytes(numel));
}

// ---- Tensor ---------------------------------------------------------------
Tensor::~Tensor() {
  if (owns && d) { g_live -= buf_bytes(numel); dev_free(d, buf_bytes(numel)); }
  // An int8 master leaf carries its own two allocations; the arena ledger is byte-exact, so each
  // one gives back the number of bytes dev_alloc was asked for.
  if (q)  { g_live -= qbytes;  dev_free(q, qbytes); }
  if (qs) { g_live -= qsbytes; dev_free(qs, qsbytes); }
  delete grad;   // grad is an owning heap Tensor of the same shape
}

Tensor* Tensor::empty(std::vector<int64_t> shape, bool zero) {
  Tensor* t = new Tensor();
  t->dev_ = Dev::CUDA;
  t->shape = std::move(shape);
  t->numel = volume(t->shape);
  t->d = (float*)dev_alloc(buf_bytes(t->numel));
  if (zero) SOW_CUDA(cudaMemset(t->d, 0, sizeof(float) * (size_t)t->numel));
  t->seq = ++g_seq;
  g_tensors.push_back(t);
  return t;
}

// An int8 master leaf has no fp32 payload, and the three helpers above would happily cudaMemcpy from
// or to nullptr — which on a large enough tensor reads as "invalid argument" somewhere far away.
// Naming the leaf here is what turns that into a one-line diagnosis.
static void no_master(const Tensor* t, const char* who) {
  fprintf(stderr, "[core] %s on an int8 master leaf [%lld x %lld, %lld params]: it stores codes, not "
                  "values — go through tern8_decode/tern8_encode (PLAN 12.2 P3 item 1)\n",
          who, (long long)(t->ndim() ? t->dim(0) : 0), (long long)(t->ndim() > 1 ? t->dim(1) : 0),
          (long long)t->numel);
  abort();
}
void Tensor::to_host(float* dst) const {
  if (q && !d) no_master(this, "to_host");
  SOW_CUDA(cudaMemcpy(dst, d, sizeof(float) * numel, cudaMemcpyDeviceToHost));
}
void Tensor::from_host(const float* src) {
  if (q && !d) no_master(this, "from_host");
  SOW_CUDA(cudaMemcpy(d, src, sizeof(float) * numel, cudaMemcpyHostToDevice));
}

void Tensor::release_master() {
  if (!d) return;
  if (owns) { g_live -= buf_bytes(numel); dev_free(d, buf_bytes(numel)); }
  d = nullptr;
}

__global__ void k_fill(float* x, float v, int64_t n) {
  int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
  if (i < n) x[i] = v;
}
void Tensor::fill(float v) {
  if (q && !d) no_master(this, "fill");
  int64_t b = (numel + 255) / 256;
  if (b == 0) b = 1;
  k_fill<<<b, 256>>>(d, v, numel);
}

void Tensor::zero_grad() {
  if (!grad) { grad = new Tensor(); grad->dev_ = Dev::CUDA; grad->shape = shape;
               grad->numel = numel; grad->d = (float*)dev_alloc(buf_bytes(numel)); }
  grad->fill(0.f);
}

// ---- autograd -------------------------------------------------------------
Node* register_node(Node* n) { n->dead = !g_record; n->tseq = (int64_t)g_tensors.size(); n->out->node = n; g_nodes.push_back(n); return n; }
void register_leaf(Tensor* t) { g_leaves.push_back(t); }
Tensor* make_view(Tensor* base, std::vector<int64_t> shape) {
  Tensor* o = new Tensor(); o->dev_ = base->dev_; o->shape = shape; o->numel = Tensor::volume(shape);
  o->d = base->d; o->owns = false; o->base_ = base; o->seq = ++g_seq;
  g_tensors.push_back(o); return o;
}

__global__ void k_axpy(float a, const float* x, float* y, int64_t n) {
  int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
  if (i < n) y[i] += a * x[i];
}
__global__ void k_add(float a, const float* x, const float* b, float* y, int64_t n) {
  int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
  if (i < n) y[i] = a * x[i] + b[i];
}

void accum_grad(Tensor* dst, const Tensor* src) {
  if (!dst->leaf && !dst->node) { return; }  // gradless constant
  // A streamed leaf (PLAN 12.2 P3 item 2b-i) owns NO accumulator, on purpose: bwd_tern folded its
  // slice straight into the int8 master. Reaching this line for such a leaf means one of two things,
  // and both are wrong loudly rather than wrong quietly — a second consumer of the same weight would
  // apply the update twice, and allocating the buffer here would put back the 4 B/param the item
  // removed while leaving every number looking fine.
  if (dst->streamed) {
    fprintf(stderr, "[grad_stream] accum_grad vào một lá streamed (%lld phần tử): lá đó có nhiều hơn"
                    " một consumer, hoặc op của nó không phải ternary_linear.\n",
            (long long)dst->numel);
    abort();
  }
  if (dst->numel != src->numel) {
    fprintf(stderr, "accum_grad numel mismatch %lld vs %lld\n",
            (long long)dst->numel, (long long)src->numel);
    abort();
  }
  // The accumulator always carries dst's own shape. A contributor can be a
  // differently-shaped view of the same data (a [B,T,C] gradient arriving at a
  // [B*T,C] tensor), and backward ops that read dim(0)/dim(1) off the gradient
  // must see the shape of the tensor they differentiate, not the shape of
  // whoever allocated it first.
  if (!dst->grad) {
    dst->grad = new Tensor(); dst->grad->dev_ = Dev::CUDA; dst->grad->shape = dst->shape;
    dst->grad->numel = dst->numel;
    dst->grad->d = (float*)dev_alloc(buf_bytes(dst->numel));
    SOW_CUDA(cudaMemcpy(dst->grad->d, src->d, sizeof(float)*dst->numel, cudaMemcpyDeviceToDevice));
  } else {
    int64_t b = (src->numel + 255) / 256;
    k_axpy<<<b, 256>>>(1.f, src->d, dst->grad->d, src->numel);
  }
}

// reduce src -> dst by summing all leading dims, keeping the trailing dst->ndim().
__global__ void k_sum_keep_trailing(const float* src, float* dst, int64_t R, int64_t M, int64_t add) {
  int64_t j = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
  if (j < M) {
    float s = 0.f;
    for (int64_t r = 0; r < R; ++r) s += src[r * M + j];
    if (add) atomicAdd(&dst[j], s); else dst[j] = s;
  }
}
void accum_grad_reduced(Tensor* dst, const Tensor* src) {
  int64_t M = dst->numel;
  int64_t R = src->numel / M;   // number of leading rows summed away
  if (!dst->grad) {
    dst->grad = new Tensor(); dst->grad->dev_ = Dev::CUDA; dst->grad->shape = dst->shape;
    dst->grad->numel = M; dst->grad->d = (float*)dev_alloc(buf_bytes(M));
    dst->grad->fill(0.f);
  }
  if (R == 1 && src->numel == M) { accum_grad(dst, src); return; }
  int64_t b = (M + 255) / 256;
  k_sum_keep_trailing<<<b, 256>>>(src->d, dst->grad->d, R, M, 1);
}

// General reduce used by kern::sum_to (dst->ndim kept trailing dims, overwrite).
__global__ void k_sum_over(const float* src, float* dst, int64_t R, int64_t M) {
  int64_t j = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
  if (j < M) { float s = 0.f; for (int64_t r = 0; r < R; ++r) s += src[r * M + j]; dst[j] = s; }
}

// Free only the tensors the arena created after `mark`, leaving the node list alone. Meant for the
// window of ONE backward fn: every bwd_* keeps its temporaries in locals and hands their CONTENT to
// accum_grad, so the moment the fn returns nothing outside its window can still hold one. The sums
// the walk still needs are input grads, and those are plain `new Tensor` objects that never enter
// g_tensors -- which is why this does not need a keep list. Nodes are not touched because no bwd_*
// registers one (verified by grep: every new_node call sits in a forward op).
static void arena_free_temps(size_t mark) {
  for (size_t i = g_tensors.size(); i-- > mark; ) {
    if (Tensor* t = g_tensors[i]; !t->leaf) delete t;
    g_tensors.pop_back();
  }
}

static void run_walk() {
  for (auto it = g_nodes.rbegin(); it != g_nodes.rend(); ++it) {
    Node* n = *it;
    if (n->dead || n->fired || !n->out->grad) continue;   // not in this loss's graph
    // Each node fires exactly once: a checkpointed backward re-walks the arena on every
    // block it recomputes, and the already-differentiated head must not double-count.
    n->fired = true;
    size_t m0 = g_tensors.size();
    n->fn(n);
    // `out->grad` has exactly one reader: the fn that just ran. Every consumer of `out` fires BEFORE
    // this node (the walk is reverse topological), so the sum it holds is complete, and nothing
    // downstream can want it again. Without this the walk carries one grad buffer per node until the
    // block-level teardown -- 114 of the 179 u that alpha=179 measures (SOW_OP_LIVE=1), which is the
    // ceiling of a checkpointed step.
    delete n->out->grad;
    n->out->grad = nullptr;
    arena_free_temps(m0);                                 // the fn's dx/dy/dW temporaries
  }
}
void backward_seeded(Tensor* root) { run_walk(); }  // root->grad must already be set

void backward(Tensor* loss) {
  if (!loss->grad) { loss->grad = new Tensor(); loss->grad->dev_ = Dev::CUDA;
                     loss->grad->shape = loss->shape; loss->grad->numel = loss->numel;
                     loss->grad->d = (float*)dev_alloc(buf_bytes(loss->numel)); }
  loss->grad->fill(1.f);
  run_walk();
}

void free_step() {
  for (Node* n : g_nodes) delete n;
  g_nodes.clear();
  for (Tensor* t : g_tensors) if (!t->leaf) delete t;
  g_tensors.clear();
}

// Tear down everything the arena created after `mark` (a checkpointed block's scratch),
// leaving older tensors -- the block boundaries and the graph above them -- alone.
// `keep` protects tensors created after the mark that must survive, e.g. a boundary
// copy allocated inside the same window.
void arena_free_after(size_t mark, const std::vector<Tensor*>& keep) {
  auto kp = [&](Tensor* t) { for (Tensor* q : keep) { if (q == t) return true; } return false; };
  // Node::tseq is the arena size when the node was registered. A node from the op just
  // before the mark reads exactly `mark`, so only a strictly larger one belongs to the window.
  while (!g_nodes.empty() && g_nodes.back()->tseq > (int64_t)mark) { delete g_nodes.back(); g_nodes.pop_back(); }
  for (size_t i = g_tensors.size(); i-- > mark; ) {
    if (Tensor* t = g_tensors[i]; !t->leaf && !kp(t)) delete t;
    g_tensors.pop_back();
  }
}

void zero_leaf_grads(const std::vector<Tensor*>& params) {
  for (Tensor* p : params) if (p->grad) p->grad->fill(0.f);
}

// ---- device helpers -------------------------------------------------------
namespace kern {
void axpy(float a, const Tensor* x, Tensor* y) {
  int64_t b = (x->numel + 255) / 256; k_axpy<<<b, 256>>>(a, x->d, y->d, x->numel);
}
void add(float a, const Tensor* x, const Tensor* b, Tensor* y) {
  int64_t n = std::min(x->numel, y->numel);
  int64_t blk = (n + 255) / 256; k_add<<<blk, 256>>>(a, x->d, b->d, y->d, n);
}
void copy(const Tensor* s, Tensor* d) {
  SOW_CUDA(cudaMemcpy(d->d, s->d, sizeof(float)*s->numel, cudaMemcpyDeviceToDevice));
}
__global__ void k_sum_partial(const float* x, float* out, int64_t n) {
  __shared__ float sh[256];
  int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
  sh[threadIdx.x] = (i < n) ? x[i] : 0.f;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) atomicAdd(out, sh[0]);
}
__global__ void k_dot(const float* a, const float* b, float* out, int64_t n) {
  __shared__ float sh[256];
  int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
  sh[threadIdx.x] = (i < n) ? a[i] * b[i] : 0.f;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) atomicAdd(out, sh[0]);
}
static float* g_scratch = nullptr;
static float sum_readback() {
  float h; SOW_CUDA(cudaMemcpy(&h, g_scratch, 4, cudaMemcpyDeviceToHost)); return h;
}
float sum_all(const Tensor* x) {
  if (!g_scratch) SOW_CUDA(cudaMalloc(&g_scratch, 4));
  SOW_CUDA(cudaMemset(g_scratch, 0, 4));
  int64_t b = (x->numel + 255) / 256; if (b == 0) b = 1;
  k_sum_partial<<<b, 256>>>(x->d, g_scratch, x->numel);
  return sum_readback();
}
float dot(const Tensor* a, const Tensor* b) {
  if (!g_scratch) SOW_CUDA(cudaMalloc(&g_scratch, 4));
  SOW_CUDA(cudaMemset(g_scratch, 0, 4));
  int64_t n = a->numel; int64_t blk = (n + 255) / 256; if (blk == 0) blk = 1;
  k_dot<<<blk, 256>>>(a->d, b->d, g_scratch, n);
  return sum_readback();
}
void sum_to(const Tensor* src, Tensor* dst, const std::vector<int64_t>& keep_shape) {
  int64_t M = dst->numel, R = src->numel / M;
  int64_t b = (M + 255) / 256;
  k_sum_over<<<b, 256>>>(src->d, dst->d, R, M);
}
} // namespace kern

// ---- cuBLAS ---------------------------------------------------------------
namespace linalg {
static cublasHandle_t H = nullptr;
void init() { cublasCreate(&H); cublasSetMathMode(H, CUBLAS_PEDANTIC_MATH); }
void shutdown() { if (H) cublasDestroy(H); }

// Row-major C[M,N] = op(A) op(B).  Mapped to column-major by computing
//   C_cm(=Cᵀ, N×M) = op(B)ᵀ · op(A)ᵀ.
//   operand1 = B : stored dims (tB? N,K : K,N); want op(B)ᵀ = N×K
//   operand2 = A : stored dims (tA? K,M : M,K); want op(A)ᵀ = K×M
// For tB=0 the cm view of B is already N×K (OP_N, ld=N); for tB=1 it is K×N (OP_T, ld=K).
// For tA=0 the cm view of A is K×M (OP_N, ld=K); for tA=1 it is M×K (OP_T, ld=M).
void gemm(int M, int N, int K, const float* A, bool tA, const float* B, bool tB,
          float* C, float alpha, float beta, int lda, int ldb) {
  // The derived strides are right for a WHOLE operand and wrong for a slice of one: a column-slice of
  // a matrix keeps the parent's pitch. Hence the overrides (see core.h).
  int ld1 = (ldb > 0) ? ldb : (tB ? K : N);   // B
  int ld2 = (lda > 0) ? lda : (tA ? M : K);   // A
  cublasStatus_t s = cublasSgemm(H,
              tB ? CUBLAS_OP_T : CUBLAS_OP_N,   // operand1 = B
              tA ? CUBLAS_OP_T : CUBLAS_OP_N,   // operand2 = A
              N, M, K, &alpha, B, ld1, A, ld2, &beta, C, N);
  if (s != CUBLAS_STATUS_SUCCESS)
    fprintf(stderr, "[cublas] gemm(M=%d,N=%d,K=%d tA=%d tB=%d) failed: %d\n",
            M, N, K, (int)tA, (int)tB, (int)s);
}
} // namespace linalg

// ---- RNG ------------------------------------------------------------------
static std::mt19937_64 g_rng(1234);
void seed_rng(uint64_t s) { g_rng.seed(s); }
static double gauss_pair_a, gauss_pair_b; static bool have_pair = false;
float randn_f() {
  if (have_pair) { have_pair = false; return (float)gauss_pair_b; }
  std::normal_distribution<double> nd(0.0, 1.0);
  // Box-Muller via two uniforms for reproducible ordering independent of libstdc++ impl
  double u1, u2;
  do { u1 = (g_rng() >> 11) * (1.0/9007199254740992.0); } while (u1 <= 1e-12);
  u2 = (g_rng() >> 11) * (1.0/9007199254740992.0);
  double r = std::sqrt(-2.0 * std::log(u1));
  gauss_pair_a = r * std::cos(2 * M_PI * u2);
  gauss_pair_b = r * std::sin(2 * M_PI * u2);
  have_pair = true;
  (void)nd;
  return (float)gauss_pair_a;
}

} // namespace sow
