// sow-math 2.2 — dataset: mmap of a uint16 token .bin, with a synthetic fallback.
#ifndef SOW_DATA_H
#define SOW_DATA_H
#include <cstdint>
#include <vector>
#include <string>
#include <random>

namespace sow {
class VocabMap;   // vocab.h — the id renumbering this dataset applies on its way out
class Dataset {
 public:
  int64_t ntok = 0;
  bool synthetic = false;
  std::mt19937_64 rng;
  uint16_t* p = nullptr;   // mapped tokens (real mode)
  int fd = -1;
  void* map = nullptr;
  int vocab = 65536;
  const VocabMap* vm = nullptr;   // null or unused: the ids leave as the file stores them
  std::vector<uint16_t> ram;   // warm=2: the corpus, copied out of the mapping
  double  warm_s = 0.0;        // how long the warm pass took (0 = no pass)

  // Open a .bin (uint16, little-endian). Returns false if file missing/unusable,
  // in which case the caller should fall back to sample_synth().
  // `warm` decides what happens to the mapping before the first sample(): see data.cu.
  // `vmap` renumbers every id sample() hands out; it is consulted in sample() and nowhere else,
  // which is the same rule 2.1's Sampler._load follows (the remap in exactly ONE place).
  bool open(const std::string& path, uint64_t seed=1234, int warm=0, const VocabMap* vmap=nullptr);
  void close();
  // Walk the sampler forward as if `n_calls` sample() calls had already happened, WITHOUT reading
  // the corpus. A resumed process seeds `rng` from the same `seed`, so without this it replays the
  // window sequence of the segment it continues instead of carrying on.
  //
  // This is the FALLBACK path. It costs one distribution draw per window per batch row, so at
  // ctx_len=10240 a 8.800-step resume walks ~2,3 tỷ draws in the host before step 1 -- see
  // save_state(), which carries the same position in 2 KB instead. `calls` counts the sample()
  // calls either way, so a loaded state and a replayed stream land on the same number.
  void advance(int64_t n_calls, int B, int T);
  int64_t calls = 0;      // sample() calls consumed by this stream = the sampler's position

  // The sampler's position is a state, not a distance. mt19937_64 is 624 words; writing them out
  // with operator<< is ~2 KB and exact, so a resume restores the window sequence BIT-IDENTICALLY
  // instead of deriving it by replay. A side file (like .mub / .vmap) because SOWC's layout must
  // stay byte-compatible for tools/sowc2pt.py and 2.1's evaluator.
  //   save:  "SDSM" | ver | world | rank | seed | ntok | vocab | synthetic | calls | state text
  //   load:  refuses (false) on any mismatch of world/rank/seed/ntok/vocab/synthetic -- a stream
  //          that silently belongs to a different corpus or seed is a resume that reads data it
  //          never read, which is exactly the failure advance() exists to prevent.
  bool save_state(const char* path, int world, int rank, uint64_t seed, std::string& err) const;
  bool load_state(const char* path, int world, int rank, uint64_t seed, std::string& err);
  // Random windows: fills x (B*T tokens) and y (B*T next-tokens).
  // real: contiguous reads; synthetic: deterministic pseudo-random ids.
  void sample(int B, int T, std::vector<int64_t>& x, std::vector<int64_t>& y);
};
} // namespace sow
#endif
