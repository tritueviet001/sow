// sow-math 2.2 — dataset implementation.
#include "data.h"
#include "vocab.h"
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <chrono>
#include <cstring>
#include <cstdio>
#include <cerrno>
#include <sstream>
#include <string>

namespace sow {

bool Dataset::open(const std::string& path, uint64_t seed, int warm, const VocabMap* vmap){
  rng.seed(seed);
  vm = (vmap && vmap->used) ? vmap : nullptr;
  // `vocab` is the row count of the embedding table and `vm->vocab_size` is the width the map
  // renumbers INTO. Equal by construction in train.cu (the map sets the config), and if they ever
  // part ways the map's own range check is over [0, vm->vocab_size) while the table has a different
  // number of rows — the exact out-of-table gather the scan below exists to catch. So this is not
  // the map's problem to notice on the caller's behalf: it is a refusal here, where both are visible.
  if(vm && (int64_t)vocab != vm->vocab_size){
    fprintf(stderr,"[data] !! vocab_size=%d but %s renumbers into V=%lld — one of the two is wrong.\n",
            vocab, vm->path.c_str(), (long long)vm->vocab_size);
    synthetic=true; return false; }
  fd = ::open(path.c_str(), O_RDONLY);
  if(fd < 0){ fprintf(stderr,"[data] cannot open %s -> synthetic\n", path.c_str());
             synthetic=true; return false; }
  struct stat st; fstat(fd,&st);
  int64_t bytes = st.st_size;
  if(bytes < 2){ ::close(fd); fd=-1; synthetic=true; return false; }
  map = mmap(nullptr, (size_t)bytes, PROT_READ, MAP_PRIVATE, fd, 0);
  if(map == MAP_FAILED){ ::close(fd); fd=-1; synthetic=true; return false; }
  p = reinterpret_cast<uint16_t*>(map);
  ntok = bytes/2;
  synthetic = false;
  // `warm` exists because a random window read through a mapping is a PAGE FAULT, and how much a
  // fault costs depends on where the file lives: on /kaggle/input the corpus mount made the `data`
  // phase 255-790 ms of a 1.7 s step with host==gpu, i.e. the card idles while the host takes
  // faults (runs/kaggle-phases-t4x2.log). It also decays over a run (770 -> 250 ms) -- the shape of
  // a cold cache, not of a fixed cost.
  //   1 = one sequential pass over the mapping, touching every page: turns the random faults into
  //       RAM reads, and costs no memory. Sequential is the only order that readahead helps.
  //   2 = copy the corpus into an anonymous buffer: no faults at all, for the price of its size.
  auto w0 = std::chrono::steady_clock::now();
  if(warm == 2){
    ram.resize((size_t)ntok);
    memcpy(ram.data(), map, (size_t)bytes);
    munmap(map,(size_t)bytes); map = nullptr;
    ::close(fd); fd = -1;
    p = ram.data();
  } else if(warm == 1){
    madvise(map, (size_t)bytes, MADV_WILLNEED);
    // The read is through a volatile pointer on purpose: on a mount that treats WILLNEED as a
    // polite hint, this pass is the part that works, and a load whose result nobody uses is exactly
    // what an optimiser deletes. One load per page, in order -- the only order readahead helps.
    const volatile char* b = (const volatile char*)map;
    for(int64_t off = 0; off < bytes; off += 4096) (void)b[off];
  }
  if(warm) warm_s = std::chrono::duration<double>(std::chrono::steady_clock::now()-w0).count();
  // A token id is an INDEX into the embedding table. Without a vocab map this engine reads the ids
  // as they are stored (2.1 renumbers a corpus through vocab_map.npz, `compact` mode; the port is
  // src/vocab.cu), and an id >= vocab_size is not an error the GPU can report -- the gather reads
  // whatever device memory sits past the table and the grad scatter WRITES into whichever tensor
  // happens to live there. The only symptom is a large gradient on a parameter that has nothing to
  // do with the batch, and a loss that depends on what the allocator recycled: measured while
  // rehearsing a save/resume leg at vocab_size=1024 against this corpus (ids reach 41693), where
  // blocks.0.ffn.value.weight carried a grad of 2.196e+03 instead of 1.1e+01 and a resumed session
  // "diverged" from the uninterrupted one by 0.03 in loss. Both vanish at a vocab that covers the
  // file, and the two sessions then agree to the last printed digit.
  // So: say it in the host, once, before the first step -- WHEN THERE IS NO MAP. A compact map makes
  // overflow impossible by construction: `fwd` is total over every uint16 id and VocabMap::load
  // refuses the file unless every entry lands in [0, vocab_size), which is the whole 65536 table
  // walked in the host rather than the 1M-token sample this scan is limited to. Scanning a mapped
  // corpus would re-read 291 MB to prove an invariant the map already proved, on a mount that charges
  // ~275 ms per random page.
  // The cost of the check is not a constant, which is why it is capped: the first PREFIX tokens are
  // read sequentially, every probe AFTER them is a random 4 KB page, and runs/kaggle-datawarm-t4.log
  // measured such a fault at ~275 ms on the /kaggle/input mount. Striding by a fixed 1 M tokens would
  // therefore bill ~140 of them (~38 s) to this corpus and ~5.000 to a 5 GB one, per process.
  // MAXPROBE spreads a fixed number of probes over whatever length the file has instead. Under
  // `warm=1` -- the default -- none of this is paid at all: the prefault pass above has already made
  // every page resident, so the scan runs out of RAM. An unmapped compact file overflows vocab_size
  // everywhere, so 128 probes cannot miss one.
  if(!vm){
    const int64_t PREFIX = 1<<20;
    const int64_t MAXPROBE = 128;
    int64_t bad = 0, seen = 0; uint16_t worst = 0;
    int64_t lim = ntok < PREFIX ? ntok : PREFIX;
    for(int64_t i=0;i<lim;i++){ seen++; if((int)p[i] >= vocab){ bad++; if(p[i]>worst) worst=p[i]; } }
    const int64_t stride = (ntok - lim) / MAXPROBE + 1;
    for(int64_t i=lim+stride/2;i<ntok;i+=stride){
      seen++; if((int)p[i] >= vocab){ bad++; if(p[i]>worst) worst=p[i]; } }
    if(bad){
      fprintf(stderr,"[data] !! %s holds %lld of %lld sampled token ids >= vocab_size=%d"
                      " (largest seen %u). The embedding would read and WRITE device memory outside"
                      " the table: gradients land on unrelated tensors and the loss depends on what"
                      " the allocator recycled. Either train through a map (vocab_map=auto takes the"
                      " vocab_map.npz sitting next to the corpus, vocab_map=<path> an explicit one)"
                      " or set a vocab_size above its largest id. -> synthetic tokens instead.\n",
              path.c_str(), (long long)bad, (long long)seen, vocab, (unsigned)worst);
      close();
      synthetic = true;
      return false;
    }
  }
  return true;
}
void Dataset::close(){
  if(map && map!=MAP_FAILED) munmap(map,(size_t)(ntok*2));
  if(fd>=0) ::close(fd);
  map=nullptr; p=nullptr; fd=-1; ram.clear(); ram.shrink_to_fit();
}
void Dataset::advance(int64_t n_calls, int B, int T){
  if(n_calls <= 0) return;
  // Counted in sample()-calls, not in raw engine draws, on purpose: uniform_int_distribution may
  // consume a variable number of draws per value, so rng.discard(k) would land the stream somewhere
  // the original run never was and the resumed run would read windows it never read the first time.
  if(synthetic || !p){
    std::uniform_int_distribution<int> d(0, vocab-1);
    for(int64_t i=0;i<n_calls*(int64_t)B*T;i++) d(rng);
    calls += n_calls;
    return;
  }
  std::uniform_int_distribution<int64_t> off(0, std::max<int64_t>(0, ntok-(int64_t)T-1));
  for(int64_t i=0;i<n_calls*(int64_t)B;i++) off(rng);
  calls += n_calls;
}

// --------------------------------------------------------------------------- sampler position
// The position of this stream is 624 words of mt19937_64 plus the counter `advance()` was built
// around. Carrying them costs ~2 KB; deriving them by replay costs one distribution draw per batch
// row per step, i.e. B * calls draws -- 20 draws per step at B=2 is nothing, but 8.800 steps x 3
// accum x 2 rows = 52.800 draws to catch up one epoch, and at ctx_len=10240 the SAME replay is what
// §C3 of PLAN.md measured as minutes of host work before the first step of a resume. The state is
// exact, so the resumed window sequence is bit-identical to the process that wrote it -- which is
// the property tests/muon_resume.py [stream] checks, and this must not weaken it.
static bool wr(FILE* f, const void* p, size_t n){ return fwrite(p,1,n,f)==n; }
static bool rr(FILE* f, void* p, size_t n){ return fread(p,1,n,f)==n; }

bool Dataset::save_state(const char* path, int world, int rank, uint64_t seed, std::string& err) const {
  std::ostringstream os;
  if(!(os << rng)) { err = std::string("save_state: mt19937_64 serialization failed"); return false; }
  std::string st = os.str();
  std::string tmp = std::string(path) + ".tmp";
  FILE* f = fopen(tmp.c_str(),"wb");
  if(!f){ err = "save_state: cannot open " + tmp + " (" + strerror(errno) + ")"; return false; }
  int32_t ver=1, sy = synthetic?1:0;
  int64_t sd=(int64_t)seed, nt=ntok; int32_t vc=vocab; int64_t cl=calls;
  bool ok = wr(f,"SDSM",4) && wr(f,&ver,4) && wr(f,&world,4) && wr(f,&rank,4)
         && wr(f,&sd,8) && wr(f,&nt,8) && wr(f,&vc,4) && wr(f,&sy,4) && wr(f,&cl,8);
  int64_t sl=(int64_t)st.size();
  ok = ok && wr(f,&sl,8) && wr(f,st.data(),(size_t)sl);
  fclose(f);
  if(!ok){ err = "save_state: short write to " + tmp; return false; }
  if(rename(tmp.c_str(),path)!=0){ err = "save_state: rename -> " + std::string(path) + " failed";
    return false; }
  return true;
}

bool Dataset::load_state(const char* path, int world, int rank, uint64_t seed, std::string& err){
  FILE* f = fopen(path,"rb");
  if(!f){ err = "cannot open"; return false; }
  char magic[4]; int32_t ver=0, sy=0, vc=0, fw=0, fr=0; int64_t sd=0, nt=0, cl=0, sl=0;
  bool ok = rr(f,magic,4) && !memcmp(magic,"SDSM",4) && rr(f,&ver,4) && rr(f,&fw,4)
         && rr(f,&fr,4) && rr(f,&sd,8) && rr(f,&nt,8) && rr(f,&vc,4) && rr(f,&sy,4)
         && rr(f,&cl,8) && rr(f,&sl,8) && sl>0 && sl<(1<<20);
  std::string st;
  if(ok){ st.resize((size_t)sl); ok = rr(f,&st[0],(size_t)sl); }
  fclose(f);
  if(!ok){ err = "truncated or corrupt header"; return false; }
  if(ver!=1){ err = "unsupported SDSM version " + std::to_string(ver); return false; }
  // Every one of these is a different stream wearing the same filename. The cheapest to get wrong
  // and the worst to miss is `ntok`: a different corpus length changes the modulus of every offset,
  // so the replay reads a sequence of windows the writer never saw and the loss curve looks fine.
  auto bad=[&](const char* what, long long want, long long got){
    err = std::string(what) + " is " + std::to_string(got) + " but this run is " +
          std::to_string(want); return false; };
  if(fw != world) return bad("world", world, fw);
  if(fr != rank ) return bad("rank", rank,  fr);
  if((uint64_t)sd != seed) return bad("seed", (long long)seed, (long long)sd);
  if(nt != ntok) return bad("corpus tokens", (long long)ntok, (long long)nt);
  if(vc != vocab) return bad("vocab_size", vocab, vc);
  if(sy != (synthetic?1:0)) return bad("synthetic mode", synthetic?1:0, sy);
  std::istringstream is(st);
  if(!(is >> rng)){ err = "state did not parse (engine/stdlib mismatch?)"; return false; }
  calls = cl;
  return true;
}
void Dataset::sample(int B, int T, std::vector<int64_t>& x, std::vector<int64_t>& y){
  x.assign((size_t)B*T,0); y.assign((size_t)B*T,0);
  calls++;    // one position step per call -- advance() counts the same unit, and save_state()
              // carries it, so a replayed stream and a restored one agree on where they are.
  if(synthetic || !p){
    std::uniform_int_distribution<int> d(0, vocab-1);
    for(int64_t i=0;i<(int64_t)B*T;i++){ x[i]=d(rng); }
    // next token = a deterministic function so a smoke run has *some* learnable signal
    for(int64_t i=0;i<(int64_t)B*T;i++) y[i]=(x[i]*31+7)%vocab;
    return;
  }
  std::uniform_int_distribution<int64_t> off(0, std::max<int64_t>(0, ntok-(int64_t)T-1));
  // The remap lives HERE and nowhere else, which is 2.1's rule for the same code (`Sampler._load`:
  // remap the buffer once, then read x and y out of the remapped buffer). advance() deliberately does
  // not go through this function -- a resumed process replays the sampler's window CHOICES, and those
  // depend on nothing but seed, B and T, so a map cannot move a resumed run's data position.
  // y is the id at s+t+1 of the SAME file, so it takes the same table entry an x id one further on
  // takes; one loop for both, because a second copy of this window walk is a copy that can drift.
  for(int b=0;b<B;b++){
    int64_t s = off(rng);
    for(int t=0;t<T;t++){
      x[(int64_t)b*T+t] = vm ? vm->remap(p[s+t])   : (int64_t)p[s+t];
      y[(int64_t)b*T+t] = vm ? vm->remap(p[s+t+1]) : (int64_t)p[s+t+1];
    }
  }
}

} // namespace sow
