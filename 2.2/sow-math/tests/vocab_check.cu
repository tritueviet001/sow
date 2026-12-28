// vocab_check — print what src/vocab.cu read, in a form a Python gate can diff against numpy.
//
// The reader is a hand-written ZIP + DEFLATE + .npy stack, so "it loaded" proves nothing on its
// own: a decoder that silently mis-decodes half a table would still produce a full-length `fwd`.
// The hashes below are over EVERY entry, so one flipped element shows up; the remap list lets the
// gate name the exact ids it cares about (0, the largest, one the corpus never touches).
//
// Build: make vocab_check   Run: ./build/vocab_check <vocab_map.npz> [raw_id ...]
#include "vocab.h"
#include <cstdio>
#include <cstdlib>

using namespace sow;

// FNV-1a 64, fed little-endian int64 per element so the Python side can reproduce it from an
// int64 numpy array without knowing how C++ stored the int32 copy.
static unsigned long long fnv_le64(const long long* v, size_t n){
  unsigned long long h = 1469598103934665603ULL;
  for(size_t i=0;i<n;i++){
    unsigned long long x = (unsigned long long)v[i];
    for(int k=0;k<8;k++){ h ^= (x >> (k*8)) & 0xFF; h *= 1099511628211ULL; }
  }
  return h;
}

int main(int argc, char** argv){
  if(argc < 2){ fprintf(stderr, "usage: vocab_check <vocab_map.npz> [raw_id ...]\n"); return 2; }
  VocabMap vm; std::string err;
  if(!vm.load(argv[1], err)){ printf("load=0\nerror=%s\n", err.c_str()); return 1; }
  printf("load=1\nmode=%s\nsha1=%s\nvocab_sha1=%s\n", vm.mode.c_str(), vm.sha1.c_str(),
         vm.vocab_sha1.c_str());
  printf("vocab_size=%lld\nold_max=%lld\ndistinct=%lld\ncorpus_tokens=%lld\nunk=%d\nsources=%zu\n",
         (long long)vm.vocab_size, (long long)vm.old_max, (long long)vm.distinct,
         (long long)vm.corpus_tokens, vm.unk, vm.sources.size());
  for(auto& s : vm.sources) printf("source=%s\n", s.c_str());
  std::vector<long long> f(vm.fwd.begin(), vm.fwd.end()), in(vm.inv.begin(), vm.inv.end());
  printf("fwd_len=%zu\ninv_len=%zu\n", f.size(), in.size());
  long long fmin = 0, fmax = 0;
  for(size_t i=0;i<f.size();i++){ if(i==0 || f[i]<fmin) fmin=f[i]; if(i==0 || f[i]>fmax) fmax=f[i]; }
  printf("fwd_min=%lld\nfwd_max=%lld\nfwd_hash=%016llx\n", fmin, fmax, fnv_le64(f.data(), f.size()));
  if(!in.empty()) printf("inv_hash=%016llx\n", fnv_le64(in.data(), in.size()));
  for(int i=2;i<argc;i++){
    long raw = strtol(argv[i], nullptr, 10);
    if(raw < 0 || raw >= VOCAB_OLD){ printf("remap_fail=raw %ld is not a uint16 id\n", raw); continue; }
    printf("remap=%ld:%lld\n", raw, (long long)vm.remap((int32_t)raw));
  }
  return 0;
}
