// sow-math 2.2 — vocabulary compaction map (port of 2.1's sow_math_vocab.py).
//
// emb + head are 2*V*C params — 100.66 M of the 191.08 M deploy shape (52,7 %) — while the
// ADD_base_8M corpus touches 220 distinct token ids spread over the whole byte-level vocab
// (max id 41693). A map renumbers them so V is what the data actually uses, which is how 2.1
// deploys at V221 / 90.760.704 params. 2.2 had no map at all, and that is not a missing
// optimization but a missing SAFETY part: ids are read as stored, so a vocab_size under the
// largest id makes the embedding gather and — worse — scatter-WRITE outside its own table, into
// whichever tensor the allocator placed next (see the [data] refusal in data.cu).
//
// The artifact stays 2.1's `vocab_map.npz`: np.savez_compressed, i.e. a ZIP of DEFLATE'd .npy
// entries. It stays that way because it is the file every deployed V221 run cites by sha1
// (`3d817e1edcb3…`, 2.1 RUNS.md 14) and because the 2.1 evaluator reads the same file to decode.
// So this module reads it natively, with no third-party decoder: a missing zlib.h on the Kaggle
// image is a build failure exactly where it is most expensive, and the Makefile has already been
// burned by a link dependency that was not in the image (-lcuda). Everything here is host-only
// and runs once, before the fork.
#ifndef SOW_VOCAB_H
#define SOW_VOCAB_H
#include <cstdint>
#include <string>
#include <vector>

namespace sow {

// The byte-level vocab the tokenizer declares; ids in the corpus are uint16, so this is also the
// size of `fwd`. 2.1 calls it OLD_VOCAB/VOCAB_OLD and asserts the table has exactly this length.
static const int64_t VOCAB_OLD = 65536;

struct VocabMap {
  bool used = false;
  std::string path, mode, sha1;         // sha1 = identity of the MAP file (2.1's vocab_map_sha)
  std::string vocab_sha1;               // what the map's builder hashed: tokenizer/sow_vocab.txt
                                        // (2.1 scripts/vocab_usage.py:161) — NOT a corpus digest.
                                        // Recorded for provenance and never verified: the engine
                                        // has no tokenizer to hash.
  std::vector<std::string> sources;
  int64_t vocab_size = 0, old_max = 0, distinct = 0, corpus_tokens = 0;
  std::vector<int32_t> fwd;             // raw id -> compact id, VOCAB_OLD entries (compact only)
  std::vector<int64_t> inv;             // compact id -> raw id, vocab_size entries
  int32_t unk = -1;                     // what an unused raw id renumbers to

  // Every failure is a refusal, so `err` is a whole sentence with the reason and the way out.
  bool load(const std::string& p, std::string& err);
  // One raw id through the map (prefix mode: unchanged). Only valid when used.
  int32_t remap(int32_t raw) const { return fwd.empty() ? raw : fwd[raw]; }

  // `auto` = the copy sitting next to the corpus. 2.1 searched several data_pkg/ locations relative
  // to its own script; a binary has no such anchor, and 2.1's own lesson (FP32_TRACKING §V221) is
  // that on Kaggle nothing but the snapshot dir is ever in reach — the map has to travel with the
  // .bin. So this looks in exactly one place and says which when it finds nothing.
  static bool discover(const std::string& corpus_path, std::string& out);
};

// The resume guard record: SOWC's header is byte-compatible with tools/sowc2pt.py and 2.1's
// evaluator, so the map's identity cannot go into it (cfg8 is a fixed 8 ints followed by `count`).
// It goes beside the checkpoint as `<ckpt>.vmap`, the same trick AdamW's .swod and Muon's .mub use
// for state that is not the whole model. Plain text, because a provenance record that needs a
// decoder to read is not much of a record.
bool save_vocab_record(const std::string& path, const VocabMap& vm);
struct VocabRecord {
  bool present = false;
  std::string mode, sha1;
  int64_t vocab_size = 0, distinct = 0, old_max = 0, corpus_tokens = 0;
};
// Returns false only when the file exists and is not readable as a record; no file is not an error.
bool load_vocab_record(const std::string& path, VocabRecord& rec, std::string& err);

}  // namespace sow
#endif
