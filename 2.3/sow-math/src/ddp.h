// sow-math 2.2 — 2-rank data parallel over shared memory (no NCCL, no P2P requirement).
//
// Why not NCCL/P2P: the target is Kaggle's 2x Tesla T4. T4 has no NVLink, and PCIe peer access
// between two GPUs in that VM is not something a script kernel can rely on, while libnccl is not
// linkable there. What IS guaranteed: both ranks are processes on one host, so a /dev/shm region
// registered as pinned host memory (cudaHostRegister) gives both an H2D/D2H path at PCIe speed
// with zero extra VRAM. That is enough for ZeRO-1, which only moves half the gradient vector and
// half the weight vector per step.
//
// Protocol per step, world=2 (peer = 1-rank), all sizes in fp32 elements:
//   rank r owns the flat range [r*N/w, (r+1)*N/w)  = the params whose Adam state lives on r.
//   (one cut point, moved off a `whole` tensor if attach() was told some tensors must stay whole)
//   1. r D2H-copies the grads of the PEER's range into its own staging ring   (half a vector)
//      r H2D-copies slot[peer] and adds -> grads over its own range = mean over ranks.
//   2. r computes ||g||^2 over its own range, publishes the scalar, reads the peer's -> the
//      pre-clip norm is the norm of the FULL averaged gradient, identical on both ranks.
//   3. Adam step on its own range only  (=> m,v cost 8/w B per param per rank)
//   4. r D2H-copies its UPDATED weights into its ring; r H2D-copies slot[peer] into the
//      peer range of its own weights -> both ranks hold identical master weights.
//
// Phase 1 and phase 4 are each g_chunks staging windows, and the two ways of running them differ ONLY
// in WHEN a window is allowed to leave:
//   overlap=0  one position per rank and no release points: a window is written, published, read by
//              the peer, and only then is the next one written -- lockstep, which is exactly what the
//              two barriers this replaced used to enforce. The host blocks in a counter wait instead of
//              in a barrier, and the barrier count of a step falls to the two that norm and resume need.
//   overlap=1  a ring of `ring` positions per rank plus two cumulative counters per rank (published /
//              read out), and every copy on a non-blocking COPY stream. A window leaves as soon as the
//              pieces it holds are final, so the host does not block between windows: reduce_grads()
//              returns as soon as the last window is ENQUEUED, and one join event holds the compute
//              stream back until the copies are done. Because a window can leave before the block under
//              it has computed, the gradients of a block can be shipped while backward walks the block
//              below it -- the reason grads_ready() exists.
// Both modes run through the same state machine (dir_begin / pump / drain), so the only difference a
// test can see is timing: the bytes per step, the piece tables and the arithmetic of the add are
// identical, which is what makes dpcheck compare the two.
//
// One rule holds the whole thing up: an exchange call returns only after announcing every window it
// published or consumed (flush_announce in ddp.cu). Announcing is what lets the peer read a slot, and
// a rank that returned early would only retire again inside the NEXT direction -- behind a barrier the
// waiting peer never reaches. Both ranks doing that is the first deadlock this pipeline had.
#ifndef SOW_DDP_H
#define SOW_DDP_H
#include <cstdint>
#include <string>
#include <vector>

namespace sow {
struct Tensor;

namespace ddp {

// Filled by bind_params(): one piece per (tensor, owned-range) intersection.
struct Piece {
  Tensor* t;          // the param tensor (grad for phase 1, data for phase 4)
  int64_t lo, len;    // element range inside that tensor
  int64_t flat;       // global flat offset of the piece start
  int64_t pack;       // offset in the tiled coordinate of the LIST it belongs to (flat - list base):
                      // the two lists always pack with their own base, in both directions, so a
                      // window index means the same elements on both sides of the exchange
};

// Set from the CLI before any CUDA call (the fork that makes the ranks happens first).
void set_ranks(int world_, int rank_, const std::string& job_);
// Rank 0 hands the fork's return value in, right after fork(). Each rank needs to know the PEER's
// pid to ask the kernel whether it is still there; the shared region cannot answer that for a peer
// that died before it could write anything into the region.
void set_child_pid(int64_t pid);
// Optional staging-window override, in MB for the whole region. Both ranks must get the same
// value, which is why it comes from argv and not from anything the host is asked about later.
void set_shm_mb(int64_t mb);
// Staging window per ring position, in MB (win_mb=, default 16). It sizes BOTH sides of a copy: the
// pinned slot the peer reads and the device scratch the received window lands in before the add, so
// one number is the granularity of the pipeline. Fewer, bigger windows are not a bandwidth win (the
// bytes are the same) -- they are a win on waits, because a window costs a publish/consume round
// between two processes that share four CPUs.
void set_win_mb(int64_t mb);
// overlap=1 opens the ring: a window's copy runs on the copy stream while the compute stream is still
// busy with the block that follows it in backward order, instead of one window at a time in lockstep.
// Requires grad_ckpt=1 for the pipelined release (the checkpointed loop is the only place that says
// "this block's gradients are final"); with grad_ckpt=0 the same code runs but releases everything at
// the end of backward, i.e. it costs the ring and buys no overlap.
void set_overlap(int on);
// Ring depth per rank (ring=, default 8, only read when the exchange is pipelined). One position per
// rank means a window must be read out by the peer before the next one is written into it, which is
// today's lockstep; two means a window's D2H can be in flight while the block below it computes.
// The argument that "two already covers a ~2 ms copy against a ~10 ms block" was right about the copy
// and wrong about the step: on 2x T4 ring=2 bought +1,5 % over lockstep, ring=8 bought +4,2 %
// (runs/kaggle-dpres-t4.log), because what a deeper ring hides is not one copy but the queue of them
// that a 23-window phase builds up behind the barrier. Deeper still (ring=23 at win_mb=16, i.e. 736
// MB pinned instead of 32) releases every window early -- "23 of 23", the protocol's cleanest number
// -- and measured NO better than ring=8, so the default stays at the cheap end.
void set_ring(int n);
// Where the one cut point sits. Default is the element midpoint (`n/world`), which balances BYTES and
// nothing else. `zero_cut=<k>` puts it at element k (still snapped out of any `whole` tensor), and
// `zero_cut=ns` puts it at the matrix boundary that balances the Newton-Schulz ARITHMETIC (~min^2*max
// per matrix) instead of the element count. Both ranks compute the same number from the same param
// list, so neither needs to be told twice. Muon's update of a matrix is 15 fp32 GEMMs that only one
// rank can do, and a step is gated by whichever rank has more of that arithmetic — which is NOT the
// same question as "which rank owns more elements": the embedding and the head are the bulk of the
// parameter vector, they sit at the END of the checkpoint order, and Muon does not take them, so at
// the deployed shape the plain midpoint leaves every single matrix below it (72/72 on rank 0).
void set_zero_cut(const std::string& spec);
int world();
int rank();
bool on();                      // world > 1
bool pipelined();               // overlap= AND world>1 -- what the log line and the gate ask
std::string job_id();

// After cuda init + model build: create/attach /dev/shm/sow22-<job>, register it pinned,
// and compute this rank's owned/peer piece tables. `params` is the checkpoint order.
// `whole` names tensors that must NOT be cut by the split — Muon's matrices, whose Newton-Schulz
// iteration reads a full matrix. The cut then moves to the nearest element outside any of them, which
// is a CORRECTNESS rule and not a balancing rule: it only ever fires when the cut lands inside a
// matrix, so it leaves the arithmetic balance exactly as the cut point chose it. Bytes moved per step
// do not change either way: each rank still sends exactly the peer's range and receives its own.
// Empty `whole` reproduces the plain mid-element split of ZeRO-1, element for element.
bool attach(const std::vector<Tensor*>& params, std::string& err,
            const std::vector<Tensor*>& whole = {});
void detach();

void reduce_grads();            // phases 1+2: own-range grads become the cross-rank mean
float share_norm(float gsq);    // publishes this rank's ||g||^2 and returns the SUM over ranks
void gather_weights();          // phase 4: peer range of master weights <- peer's updated copy

// "The gradients of these tensors will not change again this step." Called from the checkpointed
// block loop as backward walks down the model, this is what releases a window: its D2H goes on the
// copy stream beside the block still computing, and the peer's matching window is added in as soon
// as it lands. Tensors no release names (the head, ln_out, the embedding, anything the forward never
// reached) are released by reduce_grads() itself, which is why leaving a block out is a lost overlap
// and never a wrong number.
//
// Callers may only release what will not be added to again: with accum>1 a leaf grad is summed over
// micro-batches, so a release in micro-batch 0 would ship a partial sum. The train loop therefore
// names blocks in the LAST micro-batch's backward only, and grads_ready() ignores itself (no
// direction is opened) when the pipeline is off.
void grads_ready(const std::vector<Tensor*>& ps);

// Block until the copy stream is idle. Training never calls it -- reduce_grads() hands the ordering
// to one join event and lets the GPU decide -- but a diagnostic that reads gradients on the HOST has
// no such event, and under overlap=1 the peer's add may still be landing while it reads.
void sync_copies();

// Introspection for plan/log lines.
int64_t owned_elems();
int64_t window_elems();         // fp32 elements staged per slot per window step
// Bytes the WEIGHT phase really moves, per direction. The grad phase is always 4 B/param -- an int8 leaf
// still owns an fp32 accumulator, and the exchange reads that, not the codes -- but a quantised matrix
// crosses as 1 B of code + 4 B for each row it touches. The two lists answer for different traffic: a rank
// sends OWN and receives PEER, and which one holds the quantised matrices is decided by where the cut
// falls, so a claim about "the gather" needs both numbers and not the one that was convenient.
int64_t packed_peer_bytes();
int64_t packed_own_bytes();      // ... the direction this rank pushes out
int64_t chunk_iters();          // window steps per exchange phase
double  last_exchange_ms();     // wall time of the most recent reduce_grads() ONLY
double  gather_ms();            // ... and of the most recent gather_weights(), the other half of
                                // the bytes, which shares no number with it until now
// Host time spent inside the barrier spin loops since the last reset, and how many barriers that
// covers. The count is not decoration: 93 waits of 1 ms (two processes sharing few cores) and 2
// waits of 50 ms (one side doing real work the other is not) are different bugs on different cards.
double  barrier_ms();
int64_t barrier_calls();
// The same two numbers for the PIPELINE's waits: host time blocked on a publish/consume counter
// instead of on a barrier. Kept apart because they mean different things -- a barrier waits for a
// POINT the peer has not reached, a counter waits for BYTES the peer has already set moving.
double  wait_ms();
int64_t wait_calls();
void    barrier_reset();
int64_t ring_positions();       // ring depth per rank (1 => a window is drained before it is reused)
// Of the GRADIENT windows published since the last reset, how many, and how many of them left on a
// RELEASE POINT -- while backward was still walking the blocks under them. That second number is the
// overlap the pipeline exists to buy, counted rather than timed, so it reads the same on one shared
// card and on 2xT4: `0 of N` means the release hook never fired and every window waited for
// reduce_grads(), whatever the ms columns say.
int64_t sends_total();
int64_t sends_early();
// The authoritative flat split — AdamW::init must shard on these numbers, not on its own copy of
// the formula, or the optimizer state and the exchange would disagree by one element.
void owned_range(int64_t& lo, int64_t& hi);
int64_t total_elems();

} // namespace ddp
} // namespace sow
#endif
