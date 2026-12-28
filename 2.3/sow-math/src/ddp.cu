// sow-math 2.2 — 2-rank data parallel implementation. See ddp.h for the protocol.
#include "ddp.h"
#include "core.h"
#include <cuda_runtime.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <sched.h>          // sched_yield: glibc only declares it in <unistd.h> under _GNU_SOURCE,
                            // and Kaggle's nvcc does not define it — the first T4 push died on that.
#include <cstdarg>          // trace(): one formatted write per line, so two ranks cannot interleave
#include <chrono>
#include <cmath>            // std::fabs in the NS-cost cut
#include <ctime>
#include <cstdlib>          // atexit: leave the alive flag behind on a `return 2` out of main
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <cerrno>

namespace sow { namespace ddp {

static int g_world = 1, g_rank = 0;
static std::string g_job = "0";

static constexpr uint32_t MAGIC = 0x53444432u;   // "SDD2"
static constexpr int NPHASE = 6;
static constexpr int64_t CTRL_PAD = 4096;
// The pinned staging budget for the WHOLE region, both ranks' rings together: 8 M floats = 32 MB,
// which is exactly what one 16 MB window per slot cost before the ring existed. plan_window() splits
// it between the ranks and the ring positions, so raising `ring=` shrinks the window and leaves the
// footprint -- and Docker's 64 MB /dev/shm default -- alone.
static constexpr int64_t STAGE_ELEMS = 1 << 23;   // 8 M floats
// Words of slack carried by a ring position on TOP of the staging window. An int8 piece packs into
// FEWER words than the element span it covers (1 B of code + one 4 B scale per row it touches), so
// the window is never over-filled by the quantised leaves -- with one exception: a span of exactly one
// element needs ceil(1/4) + 1 = 2 words. Only the two pieces that straddle a window boundary can be
// that short, so the true over-run is <= 2 words and 64 is not a limit, it is the end of an argument.
// Both ranks read the same constant, so a position is addressed identically without a tag.
static constexpr int64_t SLOT_SLACK = 64;
static constexpr double BARRIER_TIMEOUT_S = 300.0;

struct Ctrl {
  volatile uint32_t magic;
  volatile uint64_t flag[2][NPHASE];
  volatile float scalar[2];
  // Who owns each slot and whether they are still in the run: 0 = not up yet, 1 = running,
  // 2 = left on purpose. See peer_gone() for why one of the two is not enough alone.
  volatile int64_t pid[2];
  volatile uint32_t alive[2];
  // The pipeline's only synchronisation: prod[r] counts the windows rank r has written into its own
  // ring (so the peer may read them), cons[r] counts the windows it has read OUT of the peer's ring
  // (so the peer may reuse that position). Cumulative over the run, in publish order, and both ranks
  // publish in the same order because the order comes from the layout, not from timing. A barrier
  // says "I reached this point"; a counter says "the bytes are where you can read them", which is
  // all the reader needs and what lets a copy run beside the block that follows it in backward.
  volatile uint64_t prod[2], cons[2];
  uint64_t pad[32];
};

static void*   g_map = nullptr;
static int     g_fd = -1;
static size_t  g_bytes = 0;
static Ctrl*   g_ctrl = nullptr;
static float*  g_slot[2] = {nullptr, nullptr};   // rank r's ring starts here
static int64_t g_slot_cap = 0;      // fp32 elements per ring position (the staging window)
static int64_t g_slot_stride = 0;   // ... and the distance between two positions: cap + SLOT_SLACK
static int64_t g_ring = 1;          // positions per rank: 1 => a window is drained before reuse
static int64_t g_want_ring = 2;     // ring= knob, honoured only when overlap=1
static int64_t g_chunks = 1;        // window steps per exchange phase
static float*  g_scratch = nullptr; // one window of device temp, the landing pad of a received window
static int64_t g_want_cap = 0;      // elements needed to stage a whole half in one pass
static int64_t g_shm_mb = 0;        // shm_mb= knob (0 => auto from the filesystem)
static int64_t g_win_mb = 0;        // win_mb= knob (0 => DEFAULT_WIN)
static int     g_ovl = 0;           // overlap= knob
static cudaStream_t g_cs = nullptr; // the copy stream: every pinned<->device transfer runs here
static cudaEvent_t ev_join = nullptr;      // last copy-stream work -> the compute stream
static std::vector<cudaEvent_t> ev_rel, ev_prod, ev_cons;   // per ring position

// The pipeline state of the direction currently in flight. A direction is one half of the step:
// reduce (grads, additive) or gather (weights, a plain copy). Both ranks run the same directions in
// the same order, so one cumulative counter pair serves both.
//
// A window is sendable when EVERY PIECE it covers has been named final, not when the released set
// forms a suffix: the flat order is [block 0 .. block L-1, emb, head, ln_out], and backward finalises
// head and ln_out before it has even entered block 0, so `emb` sits as a HOLE between two released
// runs. Counting the outstanding pieces per window is the same one integer per window that a bound
// would be, and it survives a hole; a bound would either send `emb` too early (wrong numbers) or hold
// every upper window back until the last block finishes (no overlap at all).
struct Dir {
  const std::vector<Piece>* send_ps = nullptr;  int64_t send_len = 0;
  const std::vector<Piece>* recv_ps = nullptr;  int64_t recv_len = 0;
  bool use_grad = false;
  int64_t sent = 0;        // windows handed to the copy stream, counting from the top of the range
  int64_t got = 0;         // windows whose peer copy has been read out (got <= sent always)
  uint64_t base_seq = 0;   // cumulative publish counter when this direction started
  std::vector<int32_t> pend;                  // per window: pieces of it still unreleased
  std::vector<char> fin;                      // per send piece: named final by some release
};
static int g_dir_id = 0;                  // 0 = idle, 1 = reduce, 2 = gather
static Dir g_dir;
static uint64_t g_pub = 0;                // windows this rank has published, cumulative
static uint64_t g_seen = 0;               // windows this rank has consumed, cumulative
static uint64_t g_ret_pub = 0;            // ... and announced, in order, once the copy finished
static uint64_t g_ret_con = 0;

static void retire();
static void pump();
static void dir_begin(int id, const std::vector<Piece>& send_ps,
                      const std::vector<Piece>& recv_ps, bool use_grad);

// SOW_DDP_TRACE=1 — the pipeline is two processes and three streams; a log line is the only way to
// see which side is waiting for what. One fputs per line, because both ranks share this stdout and a
// short write to a pipe is not interleaved. Off unless asked for, and kept because both deadlocks
// this pipeline had (see README §Bucketed exchange) were only visible as a pair of these traces:
// a stall in a counter-wait is a wall-clock number, a stall with a reason is a bug report.
static int g_trace = -1;
static void trace(const char* fmt, ...){
  if(g_trace < 0){ const char* t = getenv("SOW_DDP_TRACE"); g_trace = t && *t && strcmp(t,"0"); }
  if(!g_trace) return;
  char buf[512];
  int n = snprintf(buf, sizeof buf, "[ddp r%d] ", g_rank);
  va_list ap; va_start(ap, fmt); vsnprintf(buf+n, sizeof buf-n, fmt, ap); va_end(ap);
  fputs(buf, stdout); fflush(stdout);
}
#define TRACE(...) trace(__VA_ARGS__)

// A window's outstanding-piece count is the only thing that says why the pump stopped, and it is a
// list, so it needs a formatter that keeps the whole trace line inside the gate above.
static std::string win_list(const std::vector<int32_t>& v, int64_t lim = 24){
  std::string s;
  for(size_t i = 0; i < v.size() && (int64_t)i < lim; ++i){
    char b[16]; snprintf(b, sizeof b, "%s%d", i ? " " : "", (int)v[i]); s += b;
  }
  if((int64_t)v.size() > lim) s += " ...";
  return s;
}

static std::vector<Piece> g_own, g_peer;
static int64_t g_lo_own = 0, g_hi_own = 0, g_lo_peer = 0, g_hi_peer = 0, g_total = 0;
static int64_t g_cut = 0, g_cut_shift = 0;
static std::string g_zero_cut;      // zero_cut= : "" = midpoint, "ns" = balance the NS cost, "<k>" = element k
static int64_t g_zero_cut_at = -1;  // "<k>" resolved, so layout() never re-parses a string
// What the cut decided in NS terms, kept only so the log can say the balance out loud: a cut chosen
// by arithmetic leaves the BYTES lopsided, and a reader has to be able to see both.
static bool g_cut_by_cost = false;
static double g_cut_cost0 = 0.0, g_cut_cost_total = 0.0;
static int64_t g_cut_mats0 = 0, g_mats_total = 0;
static std::string g_cut_err;
static uint64_t g_epoch[NPHASE] = {};
static double   g_last_ms = 0.0;      // reduce_grads() only -- see gather_ms() for the other half
static double   g_barrier_ms = 0.0;   // host time spent spinning in barrier()
static int64_t  g_barrier_calls = 0;
static double   g_gather_ms = 0.0;    // gather_weights(): the half of the exchange nothing timed
static double   g_wait_ms = 0.0;      // host time waiting on a prod/cons counter, not a barrier
static int64_t  g_wait_calls = 0;
// Which side of the step a window left on. `early` means a release point named it -- the copy went
// while backward was still walking the blocks under it -- and the rest waited for reduce_grads().
// Every timing claim about the pipeline is a race on a shared card, but this count is structural: it
// says the overlap was POSSIBLE for that window, which is what the gate and the Kaggle log both read.
static int64_t  g_send_early = 0, g_send_total = 0;
static bool     g_release_turn = false;   // true only while grads_ready() is pumping
static bool     g_attached = false;
static int64_t  g_peer_pid = 0;       // the other rank, as the kernel knows it
static bool     g_hook = false;       // atexit(release) registered once per process

void set_ranks(int w, int r, const std::string& job){ g_world=w; g_rank=r; g_job=job;
  // The child is forked from rank 0, so getppid() here is the peer -- read it at once, because it
  // turns into 1 the moment that peer exits, which is exactly when we would need it.
  if(r == 1) g_peer_pid = (int64_t) getppid(); }
void set_child_pid(int64_t pid){ if(g_rank == 0) g_peer_pid = pid; }
int world(){ return g_world; }
int rank(){ return g_rank; }
bool on(){ return g_world > 1; }
bool pipelined(){ return g_world > 1 && g_ovl != 0; }
std::string job_id(){ return g_job; }
void set_shm_mb(int64_t mb){ g_shm_mb = mb; }
void set_win_mb(int64_t mb){ g_win_mb = mb; }
void set_overlap(int on){ g_ovl = on; }
void set_ring(int n){ g_want_ring = n < 1 ? 1 : n; }
void set_zero_cut(const std::string& spec){
  g_zero_cut = spec;
  g_zero_cut_at = -1;
  if(!spec.empty() && spec != "ns" && spec != "cost")
    g_zero_cut_at = strtoll(spec.c_str(), nullptr, 10);   // train.cu validates the shape of the value
}
static inline int peer_rank(){ return 1 - g_rank; }   // world is fixed at 2

static void pause_hint(){
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#endif
}

// A pid is "gone" when the kernel has no task for it, or when the task only remains as a zombie --
// unreaped because nobody in this container waits on it, while the run it belonged to is over.
// Reading /proc beats kill(p,0) here: kill() succeeds on a zombie, and rank 1 IS rank 0's child, so
// a rank that abort()s stays a live-looking zombie for as long as its parent is spinning.
static bool pid_exited(int64_t p){
  if(p <= 0) return false;
  char path[64]; snprintf(path,sizeof path,"/proc/%lld/stat",(long long)p);
  FILE* f = fopen(path,"r");
  if(!f){
    // ENOENT is the answer. Anything else -- EPERM, or a box with no /proc at all -- must NOT read
    // as "the peer died", because a false positive here kills a healthy two-card run in its first
    // step. Require /proc to be the truth before trusting its absence.
    return errno == ENOENT && access("/proc/1/stat", R_OK) == 0;
  }
  char buf[512];
  bool gone = false;
  if(fgets(buf,sizeof buf,f)){
    // Field 3 is the state letter, but field 2 (comm) can itself hold spaces and parentheses, so
    // the only safe split is after the LAST ')'.
    char* q = strrchr(buf,')');
    gone = q ? (q[1] == ' ' && q[2] == 'Z') : false;
  }
  fclose(f);
  return gone;
}

// One of these two is enough for a peer that leaves in an orderly way; neither covers the other:
// a SIGKILL (the Kaggle OOM recorder) never reaches the atexit hook, and a peer that died before
// attach() never wrote its pid into the region.
static bool peer_gone(){
  if(g_ctrl && g_ctrl->alive[peer_rank()] == 2) return true;
  return pid_exited(g_peer_pid);
}

// One hook for both ways a rank can leave: the flag the peer reads, and the name in /dev/shm.
// The name matters as much as the flag -- the region is sized from the model (1,5 GB for 191 M
// params) and /dev/shm on Kaggle is a few GB, so every failed attempt that leaks one makes the
// next attempt die on ftruncate for a reason that has nothing to do with its own arguments.
static void release(){
  if(g_ctrl) g_ctrl->alive[g_rank] = 2;
  if(g_rank == 0 && g_fd >= 0) shm_unlink(("/sow22-" + g_job).c_str());
  __sync_synchronize();
}

// One wait loop for both kinds of "the other side has not arrived yet": a barrier (a point both
// ranks must reach) and a counter (bytes the peer must have put where they can be read). Backoff,
// not a pure spin: the target box has FOUR CPUs for two ranks plus the CUDA submissions of both, and
// a spinner that never sleeps steals the very core its peer needs to make the byte arrive. 93 waits
// per step cost 164 ms of host on rank 0 (runs/kaggle-phases-t4x2.log) — some of that is the skew
// between two cards, but the part that is CPU contention is ours to fix.
// The predicate is re-evaluated every pass, so it must read the shared flag / the event, not a bool
// captured at the call.
template<class F>
static bool spin_until(F done, const char* what, double* acc, int64_t* calls){
  struct timespec t0, t; clock_gettime(CLOCK_MONOTONIC, &t0);
  int64_t spins = 0;
  while(!done()){
    pause_hint();
    if((++spins & 1023) == 0) sched_yield();
    if((spins & 8191) == 0) usleep(20);              // 8 K spins in: the peer is doing real work
    if((spins & 65535) != 0) continue;
    // The timeout is the backstop, not the answer. A rank that refused its checkpoint during resume
    // exits in the first second of the run, and the survivor then holds a GPU for five minutes to no
    // purpose -- nvidia-smi during that window shows exactly one busy card and no hint why. Ask the
    // kernel instead: it knows whether the peer is there.
    if(peer_gone()){
      fprintf(stderr,"[ddp] rank %d: rank %d is gone (it exited -- its own message above says why), "
                     "while rank %d waited for %s. Not waiting %.0f s for a peer that cannot arrive.\n",
              g_rank, peer_rank(), g_rank, what, BARRIER_TIMEOUT_S);
      fflush(stdout);
      release();
      _exit(2);
    }
    clock_gettime(CLOCK_MONOTONIC, &t);
    if((t.tv_sec-t0.tv_sec) + 1e-9*(t.tv_nsec-t0.tv_nsec) > BARRIER_TIMEOUT_S) return false;
  }
  clock_gettime(CLOCK_MONOTONIC, &t);
  if(acc) *acc += (t.tv_sec-t0.tv_sec)*1e3 + 1e-6*(t.tv_nsec-t0.tv_nsec);
  if(calls) (*calls)++;
  __sync_synchronize();
  return true;
}

// Waiting on a counter is "the peer's bytes are not here yet"; the message has to say which of the
// two sides is slow, because that is the difference between a bug and a 12 % slower card.
template<class F>
static void wait_counter(F done, const char* what){
  if(spin_until(done, what, &g_wait_ms, &g_wait_calls)) return;
  fprintf(stderr,"[ddp] rank %d: waited %.0f s for %s — the peer process died\n",
          g_rank, BARRIER_TIMEOUT_S, what);
  abort();
}

// Both ranks call this the same number of times per step, so a per-phase local counter is a
// valid epoch tag. A stalled barrier means the peer died: bound the spin and say which side.
static void barrier(int phase){
  uint64_t e = ++g_epoch[phase];
  g_ctrl->flag[g_rank][phase] = e;
  __sync_synchronize();
  int ph = phase;
  if(spin_until([&]{ return g_ctrl->flag[peer_rank()][ph] >= e;}, "barrier",
                &g_barrier_ms, &g_barrier_calls)) return;
  fprintf(stderr,"[ddp] rank %d: barrier phase %d waited %.0f s for rank %d (its flag is "
                 "%llu, need %llu) — the peer process died\n",
          g_rank, phase, BARRIER_TIMEOUT_S, peer_rank(),
          (unsigned long long)g_ctrl->flag[peer_rank()][phase], (unsigned long long)e);
  abort();
}

// The one cut point of the flat vector, moved out of any tensor that must stay whole. Spans of
// distinct tensors cannot overlap, so a span's own boundary is always a legal cut — the only way out
// is a tensor covering the whole model, which the caller is told about instead of silently producing
// an empty range for one rank.
static int64_t align_cut(int64_t x, const std::vector<std::pair<int64_t,int64_t>>& sp, bool& bad){
  bad = false;
  for(auto& s : sp){
    if(x > s.first && x < s.second){                 // strictly inside: this tensor would be cut
      int64_t a = s.first, b = s.second;
      x = (x - a <= b - x) ? a : b;                  // nearest edge, ties to the lower one
      break;                                         // spans are disjoint, so one pass is enough
    }
  }
  if(x <= 0 || x >= g_total) bad = true;
  return x;
}

// One Newton-Schulz costs ~6*min^2*max fp32 flops — muon.cu transposes each matrix so that the SMALL
// dimension is on the outside precisely to land on that number. So the price of owning a matrix is set
// by its SHAPE, while the price of owning an element is what the midpoint balances: two different
// quantities, and a cut chosen by one is not balanced in the other. Only used to pick a cut point.
static double ns_cost(const Tensor* t){
  const double a = (double)t->dim(0), b = (double)t->dim(1);
  return (a < b ? a : b) * (a < b ? a : b) * (a < b ? b : a);
}

static bool layout(const std::vector<Tensor*>& params, const std::vector<Tensor*>& whole){
  int64_t n = 0;
  for(Tensor* t : params) n += t->numel;
  g_total = n;
  g_cut = n / g_world;                            // rank 0's half: the plain ZeRO-1 midpoint
  g_cut_shift = 0;
  g_cut_err.clear();
  g_cut_by_cost = false; g_cut_mats0 = 0; g_mats_total = 0;
  g_cut_cost0 = 0.0; g_cut_cost_total = 0.0;
  const bool by_cost = (g_zero_cut == "ns" || g_zero_cut == "cost");
  // Spans are needed whenever something must stay whole OR a cut was asked for by number: the second
  // case has to be checked against the first case's rules even under opt=adamw (empty `whole`).
  const bool cut_set = (g_world > 1 && (!whole.empty() || !g_zero_cut.empty()));
  std::vector<std::pair<int64_t,int64_t>> sp;
  std::vector<double> cost;
  if(cut_set){
    int64_t off = 0;
    for(Tensor* t : params){
      for(Tensor* w : whole) if(w == t){ sp.push_back({off, off + t->numel}); cost.push_back(ns_cost(t)); }
      off += t->numel;
    }
    if(by_cost){
      if(sp.empty()){ g_cut_err = "ddp: zero_cut=ns has nothing to balance — the matrices are cut by "
                                  "Newton-Schulz, and opt=adamw hands none to it"; return false; }
      // The boundary between two matrices that leaves the two ranks the closest possible share of the
      // NS arithmetic. Reads only the param list and the shapes — identical on every rank — so the two
      // processes pick the same number without being told it twice.
      double total = 0; for(double c : cost) total += c;
      double left = 0, best = 2.0 * total, best_left = 0;
      int64_t at = sp.front().first, best_mats = 0;   // `at` starts where rank 0 owns no matrix
      for(size_t i = 0; i < sp.size(); i++){
        left += cost[i];
        const double gap = std::fabs(left - (total - left));
        if(gap < best){ best = gap; at = sp[i].second; best_left = left; best_mats = (int64_t)i + 1; }
      }
      g_cut = at;
      g_cut_by_cost = true;  g_cut_cost_total = total;
      g_cut_cost0 = best_left;  g_cut_mats0 = best_mats;  g_mats_total = (int64_t)sp.size();
    } else if(!g_zero_cut.empty()){
      // A number was asked for. No zero_cut at all means the midpoint stands: this branch is reached
      // under opt=muon too (spans exist because matrices must stay whole), so testing the empty spec
      // here is what keeps the default path on the midpoint -- the first gate run caught it landing
      // here with g_zero_cut_at = -1 and refusing its own model.
      g_cut = g_zero_cut_at;
      if(g_cut <= 0 || g_cut >= n){
        g_cut_err = "ddp: zero_cut=" + g_zero_cut + " is outside the parameter vector (0 < cut < "
                    + std::to_string((long long)n) + ")"; return false;
      }
    }
    bool bad = false;
    g_cut = align_cut(g_cut, sp, bad);            // a numeric cut can still land inside a matrix
    g_cut_shift = g_cut - n / g_world;
    if(bad){ g_cut_err = "ddp: zero_cut=" + g_zero_cut + " cannot be moved out of a whole tensor "
                         "without leaving a rank an empty range"; return false; }
  }
  // Both ranks must run the same number of window steps per phase, so the capacity comes from the
  // larger half (an odd parameter count makes the two halves differ by one element, and aligning the
  // cut can move it by thousands). See plan_chunks().
  g_want_cap = (((std::max(g_cut, n - g_cut)) + 1023) & ~1023LL);
  g_lo_own  = (n * g_rank) / g_world;   g_hi_own  = (n * (g_rank+1)) / g_world;
  g_lo_peer = (n * peer_rank()) / g_world; g_hi_peer = (n * (peer_rank()+1)) / g_world;
  if(cut_set){                                    // the chosen cut replaces the midpoint
    g_lo_own = (g_rank == 0 ? 0 : g_cut);   g_hi_own = (g_rank == 0 ? g_cut : n);
    g_lo_peer = (g_rank == 0 ? g_cut : 0);  g_hi_peer = (g_rank == 0 ? n : g_cut);
  }
  g_own.clear(); g_peer.clear();
  int64_t off = 0;
  for(Tensor* t : params){
    int64_t lo = off, hi = off + t->numel;
    if(hi > g_lo_own && lo < g_hi_own){
      int64_t a = std::max(lo, g_lo_own), b = std::min(hi, g_hi_own);
      g_own.push_back({t, a - lo, b - a, a, a - g_lo_own});
    }
    if(hi > g_lo_peer && lo < g_hi_peer){
      int64_t a = std::max(lo, g_lo_peer), b = std::min(hi, g_hi_peer);
      g_peer.push_back({t, a - lo, b - a, a, a - g_lo_peer});
    }
    off = hi;
  }
  return true;
}

static void plan_chunks(){
  int64_t bigger = std::max(g_hi_own - g_lo_own, g_hi_peer - g_lo_peer);
  g_chunks = (bigger + g_slot_cap - 1) / g_slot_cap;
}

// Staging window per ring position. Deliberately NOT derived from /dev/shm free space: the two ranks
// each compute this number independently, so anything that reads mutable system state (f_bavail, a
// knob's default) can disagree between them — rank 1 would then wait for a region size rank 0 never
// created, or map past EOF and take a SIGBUS.
//
// The default SPLITS the fixed STAGE_ELEMS budget between the two ranks and the ring positions, so the
// region is the same 32 MB whether the pipeline runs one window at a time or `ring` of them: with
// ring=1 that is the 16 MB window this file has always used, with ring=2 an 8 MB one. Smaller windows
// cost more publish/consume rounds, not more bytes -- the copies move the whole half either way.
// win_mb= overrides the window (and with it the region size, which shm_mb= then has to cover);
// shm_mb= overrides the ceiling. Both ranks get the same argv, which is what makes either safe.
static int64_t plan_window(){
  int64_t cap;
  if(g_win_mb > 0){
    cap = (g_win_mb*1024*1024)/((int64_t)sizeof(float));
  } else {
    int64_t per_rank = g_shm_mb > 0 ? (g_shm_mb*1024*1024 - CTRL_PAD)/((int64_t)sizeof(float)*2)
                                    : STAGE_ELEMS/2;
    cap = std::min(g_want_cap, std::max<int64_t>(1 << 18, per_rank/g_ring));
  }
  return std::max<int64_t>(std::min(cap, g_want_cap) & ~1023LL, 1 << 18);
}

bool attach(const std::vector<Tensor*>& params, std::string& err,
            const std::vector<Tensor*>& whole){
  if(g_world != 2){ err = "ddp: only world=2 is implemented (a Kaggle GPU session is exactly 2 T4)"; return false; }
  if(!layout(params, whole)){
    // layout() had a specific reason (a zero_cut that is not a number, or one that has no matrices to
    // balance) — that sentence is the one that tells the user what to change, not the generic one.
    if(!g_cut_err.empty()){ err = g_cut_err; return false; }
    err = "ddp: a tensor that must stay whole spans the middle of the model, so no cut point leaves "
          "both ranks a non-empty range — this model cannot be split by whole tensor";
    return false;
  }
  if(g_want_cap == 0){ err = "ddp: empty param vector"; return false; }
  // The ring depth has to be decided before the window is sized (it splits the staging budget) and
  // before the region is sized (it multiplies it). Both ranks read the same argv, so both agree.
  g_ring = g_ovl ? std::max<int64_t>(2, g_want_ring) : 1;
  g_slot_cap = plan_window();
  g_slot_stride = g_slot_cap + SLOT_SLACK;
  g_bytes = (size_t)CTRL_PAD + (size_t)g_slot_stride*4*2*(size_t)g_ring;
  plan_chunks();
  // Say out loud what a cut chosen by arithmetic costs in bytes: the two halves are no longer equal,
  // so one rank now pushes the LARGER half every phase while the other pushes the smaller. That is the
  // price of moving Newton-Schulz off the busy card, and a log that only printed the ranges would let
  // a reader miss it — which is exactly how "split the matrices" got written down as if it were free.
  if(g_cut_by_cost && g_rank == 0){
    const int64_t mid = g_total / g_world, mid_push = g_total - mid;
    const int64_t mid_chunks = (std::max(mid, g_total - mid) + g_slot_cap - 1) / g_slot_cap;
    printf("[ddp] zero_cut=ns: cut at %lld (midpoint %lld, moved %s%lld) — %lld of %lld matrices and "
           "%.1f%% of the Newton-Schulz cost to rank 0; halves %lld vs %lld params, so rank 0 pushes "
           "%lld elements per phase (midpoint: %lld) over %lld window steps (midpoint: %lld)\n",
           (long long)g_cut, (long long)mid, g_cut_shift > 0 ? "+" : "-",
           (long long)(g_cut_shift > 0 ? g_cut_shift : -g_cut_shift),
           (long long)g_cut_mats0, (long long)g_mats_total,
           100.0 * g_cut_cost0 / g_cut_cost_total,
           (long long)g_cut, (long long)(g_total - g_cut),
           (long long)(g_total - g_cut), (long long)mid_push,
           (long long)g_chunks, (long long)mid_chunks);
    fflush(stdout);
  }
  std::string name = "/sow22-" + g_job;

  if(g_rank == 0){
    shm_unlink(name.c_str());                       // clear anything a crashed run left behind
    g_fd = shm_open(name.c_str(), O_CREAT|O_RDWR|O_EXCL, 0666);
    if(g_fd < 0){ err = "ddp: rank 0 could not create " + name + ": " + strerror(errno); return false; }
    if(ftruncate(g_fd, (off_t)g_bytes) != 0){
      err = "ddp: ftruncate " + name + " to " + std::to_string(g_bytes/1048576) + " MB failed: "
            + strerror(errno) + " (raise shm_mb= or free /dev/shm; the region is "
            + std::to_string(g_ring) + " window(s) x 2 ranks x "
            + std::to_string(g_slot_cap*4/1048576) + " MB, so lower win_mb= or ring= too)";
      return false;
    }
    g_map = mmap(nullptr, g_bytes, PROT_READ|PROT_WRITE, MAP_SHARED, g_fd, 0);
    if(g_map == MAP_FAILED){ err = "ddp: mmap failed"; return false; }
    g_ctrl = (Ctrl*)g_map;
    memset(g_map, 0, g_bytes);                      // a fresh region is zero; make it explicit
    g_ctrl->magic = MAGIC;
    __sync_synchronize();
  } else {
    // Rank 0 creates and sizes the region; a rank that maps it before ftruncate would take a
    // SIGBUS on the first page past EOF, so wait for the size as well as for the name.
    struct timespec t0, t; clock_gettime(CLOCK_MONOTONIC, &t0);
    struct stat st;
    bool ready = false;
    while(!ready){
      g_fd = shm_open(name.c_str(), O_RDWR, 0666);
      if(g_fd >= 0 && fstat(g_fd, &st) == 0 && st.st_size >= (off_t)g_bytes) ready = true;
      else if(g_fd >= 0){ close(g_fd); g_fd = -1; }
      clock_gettime(CLOCK_MONOTONIC, &t);
      if(!ready){
        if((t.tv_sec-t0.tv_sec) > 60.0){ err = "ddp: rank 1 never saw a sized " + name; return false; }
        usleep(2000);
      }
    }
    g_map = mmap(nullptr, g_bytes, PROT_READ|PROT_WRITE, MAP_SHARED, g_fd, 0);
    if(g_map == MAP_FAILED){ err = "ddp: mmap failed"; return false; }
    g_ctrl = (Ctrl*)g_map;
    int spins = 0;
    while(g_ctrl->magic != MAGIC){                  // rank 0 zeroes it; wait for that
      pause_hint();
      if((++spins & 8191) == 0){
        sched_yield();
        if(peer_gone()){
          fprintf(stderr,"[ddp] rank %d: rank %d died while creating %s.\n",g_rank,peer_rank(),
                  name.c_str());
          fflush(stdout); release(); _exit(2);
        }
      }
    }
    __sync_synchronize();
  }

  // Announce ourselves before the first barrier: from here on, a peer that stops can be told apart
  // from a peer that is merely slow.
  g_ctrl->pid[g_rank] = (int64_t) getpid();
  g_ctrl->alive[g_rank] = 1;
  __sync_synchronize();
  if(!g_hook){ atexit(release); g_hook = true; }    // covers a `return 2` out of main

  if(cudaHostRegister(g_map, g_bytes, cudaHostRegisterDefault) != cudaSuccess){
    err = "ddp: cudaHostRegister failed — pinned staging unavailable"; return false;
  }
  g_slot[0] = (float*)((char*)g_map + CTRL_PAD);
  g_slot[1] = g_slot[0] + (size_t)g_ring*g_slot_stride;  // rank r's ring is R positions of the stride
  SOW_CUDA(cudaMalloc((void**)&g_scratch, sizeof(float)*(size_t)g_slot_cap));
  // A NON-BLOCKING stream, or the legacy default stream would implicitly synchronise with it and the
  // whole point -- a copy that runs while the compute stream is busy -- would vanish without a warning.
  SOW_CUDA(cudaStreamCreateWithFlags(&g_cs, cudaStreamNonBlocking));
  SOW_CUDA(cudaEventCreateWithFlags(&ev_join, cudaEventDisableTiming));
  ev_rel.resize((size_t)g_ring); ev_prod.resize((size_t)g_ring); ev_cons.resize((size_t)g_ring);
  for(int64_t p = 0; p < g_ring; ++p){
    SOW_CUDA(cudaEventCreateWithFlags(&ev_rel[p],  cudaEventDisableTiming));
    SOW_CUDA(cudaEventCreateWithFlags(&ev_prod[p], cudaEventDisableTiming));
    SOW_CUDA(cudaEventCreateWithFlags(&ev_cons[p], cudaEventDisableTiming));
  }
  barrier(0);                                       // both sides in, region live
  g_attached = true;
  char al[96]; al[0] = 0;
  if(g_cut_shift) snprintf(al, sizeof al, "  (cut moved %s%lld elements so no whole tensor is split)",
                           g_cut_shift > 0 ? "+" : "-", (long long)(g_cut_shift > 0 ? g_cut_shift
                                                                                     : -g_cut_shift));
  printf("[ddp] rank %d/%d on %s: %.1f MB pinned staging (%lld-element window x %lld iters x %lld "
         "ring%s), own [%lld,%lld) peer [%lld,%lld), %zu+%zu pieces%s\n",
         g_rank, g_world, name.c_str(), g_bytes/1048576.0,
         (long long)g_slot_cap, (long long)g_chunks, (long long)g_ring,
         g_ring > 1 ? ", copy stream" : "",
         (long long)g_lo_own, (long long)g_hi_own, (long long)g_lo_peer, (long long)g_hi_peer,
         g_own.size(), g_peer.size(), al);
  fflush(stdout);
  return true;
}

void detach(){
  if(!g_attached) return;
  release();                                        // a clean end, and no name left in /dev/shm
  // The copies are the peer's business as much as ours: destroying the stream while one is in flight
  // would fail the destroy and leave the region registered. Nothing calls this mid-step, so a sync is
  // cheap and it is the difference between a clean exit and a leaked /dev/shm file.
  cudaDeviceSynchronize();
  for(cudaEvent_t& e : ev_rel)  if(e) cudaEventDestroy(e);
  for(cudaEvent_t& e : ev_prod) if(e) cudaEventDestroy(e);
  for(cudaEvent_t& e : ev_cons) if(e) cudaEventDestroy(e);
  ev_rel.clear(); ev_prod.clear(); ev_cons.clear();
  if(ev_join){ cudaEventDestroy(ev_join); ev_join = nullptr; }
  if(g_cs){ cudaStreamDestroy(g_cs); g_cs = nullptr; }
  cudaHostUnregister(g_map);
  if(g_scratch){ cudaFree(g_scratch); g_scratch = nullptr; }
  munmap(g_map, g_bytes);
  close(g_fd); g_fd = -1;
  g_attached = false; g_map = nullptr; g_ctrl = nullptr;
  g_dir = Dir(); g_dir_id = 0;
}

__global__ void k_gadd_avg(float* g, const float* peer, int64_t n, float inv){
  int64_t i = blockIdx.x*(int64_t)blockDim.x + threadIdx.x;
  if(i < n) g[i] = (g[i] + peer[i]) * inv;
}

// Copy one window [a, a+len) of a tiled piece range into (or out of) a ring position, packed from
// index 0. The piece list covers [base, base+|range|) with no gaps, so element k of the window is the
// same flat index on both sides of the exchange — which is what lets an 8 MB window stand in for
// 382 MB. Everything runs on `st`: a pinned destination makes the transfer truly asynchronous, and
// the plain cudaMemcpy this replaced blocked the HOST on every piece of every window.
//
// The packing coordinate stays ELEMENTS even for a quantised leaf, so win_span(), the piece tables and
// the window counters do not change; only the BYTES a piece occupies in the slot do, and they shrink.
static void window(const std::vector<Piece>& ps, int64_t a, int64_t len,
                   float* slot, bool to_host, bool use_grad, cudaStream_t st){
  if(len <= 0) return;
  int64_t w0 = a, w1 = a + len, emitted = 0;
  for(const Piece& pc : ps){
    int64_t p0 = pc.pack, p1 = pc.pack + pc.len;   // piece span in PACKING coordinates (flat - base)
    int64_t s = std::max(p0, w0), e = std::min(p1, w1);
    if(e <= s) continue;
    int64_t c = e - s;
    Tensor* t = pc.t;
    int64_t eo = pc.lo + (s - p0);                 // element offset of this slice inside its tensor
    // An int8 master has no fp32 payload to copy. What identifies it on the peer is its code array
    // PLUS the scale of every row the slice touches: `qs` is per row, so shipping codes alone would
    // leave the receiver decoding the sender's bytes with the receiver's own stale scale. Codes go in
    // as bytes, the scales immediately after them (padded to a word), and the window therefore carries
    // 1 B/param + 4 B/row instead of 4 B/param -- the exchange gets cheaper exactly where P3 item 1
    // made the master cheaper.
    // The gradient side needs none of this: an int8 leaf keeps an fp32 `grad`, and train.cu puts every
    // quantised matrix in attach()'s `whole` list, so no matrix is ever split across two ranks and no
    // row scale has two owners.
    if(!use_grad && t->q){
      int64_t cols = t->dim(1);
      int64_t r0 = eo / cols, nr = (eo + c - 1) / cols - r0 + 1;
      char* cb = reinterpret_cast<char*>(slot + emitted);
      float* sc = reinterpret_cast<float*>(cb + ((c + 3) & ~3LL));
      if(to_host){
        SOW_CUDA(cudaMemcpyAsync(cb, t->q + eo, c, cudaMemcpyDeviceToHost, st));
        SOW_CUDA(cudaMemcpyAsync(sc, t->qs + r0, sizeof(float)*nr, cudaMemcpyDeviceToHost, st));
      } else {
        SOW_CUDA(cudaMemcpyAsync(t->q + eo, cb, c, cudaMemcpyHostToDevice, st));
        SOW_CUDA(cudaMemcpyAsync(t->qs + r0, sc, sizeof(float)*nr, cudaMemcpyHostToDevice, st));
      }
      emitted += (c + 3)/4 + nr;
      continue;
    }
    float* dev = (use_grad ? t->grad->d : t->d) + eo;
    float* sl  = slot + emitted;
    if(to_host){
      SOW_CUDA(cudaMemcpyAsync(sl, dev, sizeof(float)*c, cudaMemcpyDeviceToHost, st));
    } else if(use_grad){
      SOW_CUDA(cudaMemcpyAsync(g_scratch, sl, sizeof(float)*c, cudaMemcpyHostToDevice, st));
      k_gadd_avg<<<(int)((c+255)/256),256,0,st>>>(dev, g_scratch, c, 1.0f/(float)g_world);
    } else {
      // Weights are a plain overwrite, so the received window goes straight into the tensor: no
      // scratch, and the next forward reads it behind the join event.
      SOW_CUDA(cudaMemcpyAsync(dev, sl, sizeof(float)*c, cudaMemcpyHostToDevice, st));
    }
    emitted += c;
  }
}

// --------------------------------------------------------------------------- the pipeline
// Ordinal o of a direction is the o-th window COUNTED FROM THE TOP of the range, because that is the
// order the backward pass finishes blocks in (reverse creation order: last block first). Both ranks
// derive the same mapping from the layout alone, so a shared cumulative counter is enough to say
// which window a ring position holds -- no tags, no per-window handshake.
static void win_span(int64_t o, int64_t total, int64_t& a, int64_t& len){
  int64_t k = g_chunks - 1 - o;
  a = k * g_slot_cap;
  len = std::min<int64_t>(g_slot_cap, std::max<int64_t>(0, total - a));
}
static inline int64_t ring_pos(uint64_t q){ return (int64_t)(q % (uint64_t)g_ring); }
static inline float* slot_of(int r, uint64_t q){ return g_slot[r] + ring_pos(q)*g_slot_stride; }

// A piece covers the packing blocks [s/cap, (e-1)/cap]; the pipeline numbers those blocks TOP-DOWN
// (win_span), because that is the order backward finalises them. Both ends of the counting -- the
// fill in dir_begin and the tick in grads_ready -- go through here, so a piece can never be counted
// into a window the pump will not look at.
static void each_win(int64_t s, int64_t e, int delta){
  for(int64_t k = s/g_slot_cap; k <= (e-1)/g_slot_cap && k < g_chunks; ++k)
    g_dir.pend[(size_t)(g_chunks-1-k)] += delta;
}

static void dir_begin(int id, const std::vector<Piece>& send_ps,
                      const std::vector<Piece>& recv_ps, bool use_grad){
  g_dir_id = id;
  g_dir = Dir();
  g_dir.send_ps = &send_ps;
  g_dir.recv_ps = &recv_ps;
  g_dir.use_grad = use_grad;
  for(const Piece& pc : send_ps) g_dir.send_len += pc.len;
  for(const Piece& pc : recv_ps) g_dir.recv_len += pc.len;
  g_dir.base_seq = g_pub;
  // A param's grad is created lazily by the first accum_grad, and a parameter the backward never
  // touched has none at all. Create every grad this direction reads OR WRITES here, before any window
  // is handed to the copy stream: a memset enqueued after the release event would not be covered by
  // it, and the D2H would read uninitialised memory instead of the zero the old in-window
  // `zero_grad()` produced. The receive side needs it as much as the send side -- its add READS the
  // local grad, and an add ordered before the fill would mix in whatever the allocator handed back.
  if(use_grad){
    for(const Piece& pc : send_ps) if(!pc.t->grad) pc.t->zero_grad();
    for(const Piece& pc : recv_ps) if(!pc.t->grad) pc.t->zero_grad();
  }
  // Which windows a piece falls into, so a release can tick the right counters. Pieces are sorted by
  // packing coordinate and windows tile it, so a piece spans at most a couple of them.
  g_dir.pend.assign((size_t)g_chunks, 0);
  g_dir.fin.assign(send_ps.size(), 0);
  for(size_t p = 0; p < send_ps.size(); ++p)
    each_win(send_ps[p].pack, send_ps[p].pack + send_ps[p].len, 1);
  TRACE("dir_begin id=%d chunks=%lld send_len=%lld recv_len=%lld base_seq=%llu pend=%s\n",
        id, (long long)g_chunks, (long long)g_dir.send_len, (long long)g_dir.recv_len,
        (unsigned long long)g_dir.base_seq, win_list(g_dir.pend).c_str());
}

// What a release actually says: "these tensors will not be added to again". Marking the pieces that
// hold them is enough -- a window goes when nothing it covers is left unmarked -- and needs no
// assumption that the released tensors form a contiguous run, which the flat order breaks at `emb`.
void grads_ready(const std::vector<Tensor*>& ps){
  if(!pipelined() || ps.empty()) return;     // overlap=0: reduce_grads() owns the whole exchange
  if(g_dir_id != 1) dir_begin(1, g_peer, g_own, true);
  std::vector<Tensor*> k = ps;
  std::sort(k.begin(), k.end());
  const std::vector<Piece>& sp = *g_dir.send_ps;
  int hit = 0;
  for(size_t p = 0; p < sp.size(); ++p){
    if(g_dir.fin[p] || !std::binary_search(k.begin(), k.end(), sp[p].t)) continue;
    g_dir.fin[p] = 1;
    each_win(sp[p].pack, sp[p].pack + sp[p].len, -1);
    hit++;
  }
  TRACE("release %zu tensors -> sent=%lld got=%lld pend=%s prod=%llu cons=%llu (peer %llu/%llu) "
        "hits=%d\n", ps.size(), (long long)g_dir.sent, (long long)g_dir.got,
        win_list(g_dir.pend).c_str(),
        (unsigned long long)g_ctrl->prod[g_rank], (unsigned long long)g_ctrl->cons[g_rank],
        (unsigned long long)g_ctrl->prod[peer_rank()], (unsigned long long)g_ctrl->cons[peer_rank()],
        hit);
  g_release_turn = true;
  pump();
  g_release_turn = false;
}

// Announce the windows whose copies have finished. Completion on one stream is in submission order,
// so the oldest pending one is the only event that needs asking, and the counters stay monotone --
// which is what lets the peer read a counter instead of a tag.
static void retire(){
  while(g_ret_pub < g_pub){
    cudaEvent_t e = ev_prod[ring_pos(g_ret_pub)];
    if(cudaEventQuery(e) != cudaSuccess) break;
    g_ctrl->prod[g_rank] = ++g_ret_pub;
    __sync_synchronize();
    TRACE("retire prod=%llu\n", (unsigned long long)g_ret_pub);
  }
  while(g_ret_con < g_seen){
    cudaEvent_t e = ev_cons[ring_pos(g_ret_con)];
    if(cudaEventQuery(e) != cudaSuccess) break;
    g_ctrl->cons[g_rank] = ++g_ret_con;
    __sync_synchronize();
    TRACE("retire cons=%llu\n", (unsigned long long)g_ret_con);
  }
}

static void send_one(uint64_t q, int64_t a, int64_t len){
  int64_t p = ring_pos(q);
  // The gate is on the COMPUTE stream: the gradients of this window were written by the backward
  // kernels enqueued before this point, and the copy may not overtake them.
  SOW_CUDA(cudaEventRecord(ev_rel[p], 0));
  SOW_CUDA(cudaStreamWaitEvent(g_cs, ev_rel[p], 0));
  window(*g_dir.send_ps, a, len, slot_of(g_rank, q), true, g_dir.use_grad, g_cs);
  SOW_CUDA(cudaEventRecord(ev_prod[p], g_cs));
  g_pub++;
  // Only the GRADIENT windows are counted: the gather's can never be early by construction (the
  // weights they carry are produced by the step, not by a backward pass), so mixing them in would
  // report a ratio that cannot reach 1 even for a pipeline that hides everything it can.
  if(g_dir.use_grad){ g_send_total++; if(g_release_turn) g_send_early++; }
  TRACE("send q=%llu pos=%lld a=%lld len=%lld\n", (unsigned long long)q, (long long)p,
        (long long)a, (long long)len);
}

static void recv_one(uint64_t q, int64_t a, int64_t len){
  int64_t p = ring_pos(q);
  SOW_CUDA(cudaStreamWaitEvent(g_cs, ev_rel[p], 0));   // our own side of the same window, final
  window(*g_dir.recv_ps, a, len, slot_of(peer_rank(), q), false, g_dir.use_grad, g_cs);
  SOW_CUDA(cudaEventRecord(ev_cons[p], g_cs));
  g_seen++;
  TRACE("recv q=%llu pos=%lld a=%lld len=%lld\n", (unsigned long long)q, (long long)p,
        (long long)a, (long long)len);
}

// Push as far as the released pieces, the ring, and the peer's progress allow -- never waiting on the
// peer here unless there is nothing else to do. Anything left is finished by the drain.
static void pump(){
  retire();
  bool progress = true;
  while(progress){
    progress = false;
    while(g_dir.sent < g_chunks){
      if(g_dir.pend[g_dir.sent] > 0) { TRACE("pump: stop send o=%lld pend=%d\n",
                                              (long long)g_dir.sent, (int)g_dir.pend[g_dir.sent]);
                                       break; }                        // something in it is not final
      int64_t a, len; win_span(g_dir.sent, g_dir.send_len, a, len);
      uint64_t q = g_dir.base_seq + (uint64_t)g_dir.sent;
      // The position this window would land in still holds the peer's unread copy of q-g_ring.
      if(q >= (uint64_t)g_ring && g_ctrl->cons[peer_rank()] < q - (uint64_t)g_ring + 1){
        TRACE("pump: stop send q=%llu need cons[peer]>=%llu have %llu\n", (unsigned long long)q,
              (unsigned long long)(q - (uint64_t)g_ring + 1),
              (unsigned long long)g_ctrl->cons[peer_rank()]);
        break;
      }
      send_one(q, a, len); g_dir.sent++; progress = true;
    }
    // got <= sent is not a nicety: the receive waits on the release event of ITS OWN window, and an
    // ordinal that was never sent has no event of this direction at that ring position.
    if(g_dir.got < g_dir.sent && g_dir.got < g_chunks){
      int64_t a, len; win_span(g_dir.got, g_dir.recv_len, a, len);
      uint64_t q = g_dir.base_seq + (uint64_t)g_dir.got;
      if(g_ctrl->prod[peer_rank()] >= q + 1){ recv_one(q, a, len); g_dir.got++; progress = true; }
      else TRACE("pump: stop recv q=%llu need prod[peer]>=%llu have %llu (sent=%lld got=%lld)\n",
                 (unsigned long long)q, (unsigned long long)(q + 1),
                 (unsigned long long)g_ctrl->prod[peer_rank()],
                 (long long)g_dir.sent, (long long)g_dir.got);
    }
    retire();
  }
}

// Everything the direction still owes: declare every window final, keep pumping, and let the peer's
// copies land. Nothing here waits on our own copies -- the join event at the end of the caller does
// that on the GPU, which is what keeps a window that overlapped backward overlapped.
static void drain(){
  TRACE("drain: enter sent=%lld got=%lld chunks=%lld\n",
        (long long)g_dir.sent, (long long)g_dir.got, (long long)g_chunks);
  for(int32_t& x : g_dir.pend) x = 0;          // the caller says: whatever is left is final
  while(g_dir.got < g_chunks){
    int64_t before = g_dir.got + g_dir.sent;
    uint64_t p_prod = g_ctrl->prod[peer_rank()], p_cons = g_ctrl->cons[peer_rank()];
    pump();
    if(g_dir.got + g_dir.sent == before){
      // Nobody is making progress, and there are three reasons a rank can be the one that is stuck:
      // the window it must receive has not been published, the position it must send into has not been
      // read out, or OUR OWN copy has finished and nobody has announced it. The third is the one that
      // deadlocks both ranks symmetrically -- each sent its window, each retired before the copy had
      // landed, and each then waited for a prod the other side is not going to publish while it waits
      // the same way. Retiring inside the predicate makes a waiter also a publisher.
      //
      // Waiting for only the first of those deadlocks too: the peer's consume can unblock OUR send
      // while its publish is still far away. Wake on any of them, then look again.
      int64_t a, len; win_span(g_dir.got, g_dir.recv_len, a, len);
      uint64_t q = g_dir.base_seq + (uint64_t)g_dir.got;
      TRACE("drain: wait q=%llu prod=%llu cons=%llu (peer %llu/%llu)\n", (unsigned long long)q,
            (unsigned long long)g_ctrl->prod[g_rank], (unsigned long long)g_ctrl->cons[g_rank],
            (unsigned long long)p_prod, (unsigned long long)p_cons);
      wait_counter([&]{ retire(); return g_ctrl->prod[peer_rank()] >= q + 1
                           || g_ctrl->cons[peer_rank()] > p_cons
                           || g_ctrl->prod[peer_rank()] > p_prod; },
                   "the peer's exchange window");
      pump();
    }
  }
  retire();
  TRACE("drain: exit prod=%llu cons=%llu\n", (unsigned long long)g_ctrl->prod[g_rank],
        (unsigned long long)g_ctrl->cons[g_rank]);
}

// Publish everything this rank owes the peer BEFORE an exchange call returns. Without it the pipeline
// deadlocks in its first step: rank 0's last window is still in flight when its drain ends, so prod
// stops one short, and the only code that would ever retire it is the NEXT direction -- which rank 0
// can only reach after share_norm's barrier, which rank 1 never arrives at because it is still waiting
// for that prod. Nothing is lost by paying for it here: the copies waited on are the same ones the
// join event makes the compute stream wait for, so the GPU timeline is unchanged and the host had a
// barrier to wait at anyway.
//
// Each pass blocks on the OLDEST unannounced copy, and every such event was recorded in submission
// order on the copy stream, so one wait retires at least one counter -- the loop cannot spin forever,
// and it cannot depend on the peer: our own copies depend only on our own compute stream.
static void flush_announce(){
  while(g_ret_pub < g_pub || g_ret_con < g_seen){
    if(g_ret_pub < g_pub) SOW_CUDA(cudaEventSynchronize(ev_prod[ring_pos(g_ret_pub)]));
    if(g_ret_con < g_seen) SOW_CUDA(cudaEventSynchronize(ev_cons[ring_pos(g_ret_con)]));
    retire();
  }
}

void reduce_grads(){
  auto t0 = std::chrono::steady_clock::now();
  if(g_dir_id != 1) dir_begin(1, g_peer, g_own, true);
  drain();
  // The compute stream may not read these gradients (norm, clip, apply, and the next step's
  // zero_grad) before every add has run. One event, one wait: the copies that overlapped backward
  // stay overlapped, and only the tail costs a stall.
  SOW_CUDA(cudaEventRecord(ev_join, g_cs));
  SOW_CUDA(cudaStreamWaitEvent(0, ev_join, 0));
  flush_announce();
  g_dir_id = 0;
  g_last_ms = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t0).count();
}

void sync_copies(){
  if(!on() || !g_cs) return;
  SOW_CUDA(cudaStreamSynchronize(g_cs));
}

float share_norm(float gsq){
  g_ctrl->scalar[g_rank] = gsq;
  __sync_synchronize();
  barrier(3);
  return gsq + g_ctrl->scalar[peer_rank()];
}

void gather_weights(){
  auto t0 = std::chrono::steady_clock::now();
  dir_begin(2, g_own, g_peer, false);
  drain();                       // no release points here: every weight of the step is final
  SOW_CUDA(cudaEventRecord(ev_join, g_cs));
  SOW_CUDA(cudaStreamWaitEvent(0, ev_join, 0));
  flush_announce();                     // the next direction's base_seq is only agreed once we both did
  g_dir_id = 0;
  // The same number of bytes as reduce_grads, in the other direction, and until now attached to
  // nothing: `xchg 239 ms` on T4 was HALF the exchange, which is most of why the other 0,85 s looked
  // unexplainable. Both halves are timed so a log line can be read as a cost, not a riddle.
  g_gather_ms = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t0).count();
}

int64_t owned_elems(){ return g_hi_own - g_lo_own; }
int64_t window_elems(){ return g_slot_cap; }
// What window() would actually stage for this piece list. An int8 piece is whole by construction (the
// `whole` list train.cu hands attach() keeps the cut out of every quantised matrix), so pc.lo/pc.len is
// a full matrix and its row count is exact rather than rounded.
static int64_t packed_bytes(const std::vector<Piece>& ps){
  int64_t b = 0;
  for(const Piece& pc : ps){
    Tensor* t = pc.t;
    if(!t->q){ b += 4*pc.len; continue; }
    int64_t cols = t->dim(1);
    b += pc.len + 4*((pc.lo + pc.len - 1)/cols - pc.lo/cols + 1);
  }
  return b;
}
int64_t packed_peer_bytes(){ return packed_bytes(g_peer); }
// The other half of the gather. gather_weights() sends OWN and receives PEER, and the two lists are not
// mirrors of each other's composition: the quantised matrices are 44 % of the params and they all live in
// the block region, which the flat order keeps on one side of the cut, while emb+head sit on the other. So
// one number was the reason a log line went silent at the deployed shape -- it described only what arrives.
int64_t packed_own_bytes(){ return packed_bytes(g_own); }
int64_t chunk_iters(){ return g_chunks; }
int64_t ring_positions(){ return g_ring; }
int64_t sends_total(){ return g_send_total; }
int64_t sends_early(){ return g_send_early; }
double  last_exchange_ms(){ return g_last_ms; }
double  gather_ms(){ return g_gather_ms; }
double  barrier_ms(){ return g_barrier_ms; }
int64_t barrier_calls(){ return g_barrier_calls; }
double  wait_ms(){ return g_wait_ms; }
int64_t wait_calls(){ return g_wait_calls; }
void    barrier_reset(){ g_barrier_ms = 0.0; g_barrier_calls = 0; g_wait_ms = 0.0; g_wait_calls = 0;
                         g_send_early = 0; g_send_total = 0; }
void owned_range(int64_t& lo, int64_t& hi){ lo = g_lo_own; hi = g_hi_own; }
int64_t total_elems(){ return g_total; }

}} // namespace sow::ddp
