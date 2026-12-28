// sow-math 2.2 — vocab_map.npz reader: ZIP central directory, DEFLATE, .npy headers, CRC-32,
// SHA-1. Host-only, runs once before the fork. See vocab.h for why the engine reads the .npz
// itself instead of a converted sidecar or zlib.
#include "vocab.h"
#include <sys/stat.h>
#include <cstdlib>
#include <algorithm>
#include <cstring>
#include <cstdio>

namespace sow {
namespace {

// ---------------------------------------------------------------------------
// little-endian readers (the corpus is uint16 LE as well; this engine has only ever run on LE)
// ---------------------------------------------------------------------------
uint16_t le16(const uint8_t* p){ return (uint16_t)(p[0] | p[1] << 8); }
uint32_t le32(const uint8_t* p){ return (uint32_t)p[0] | (uint32_t)p[1] << 8
                                        | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24; }
int64_t  le64(const uint8_t* p){ int64_t v; memcpy(&v, p, 8); return v; }
// SHA-1 is the one format here that reads its words big-endian; everything else is LE.
uint32_t be32(const uint8_t* p){ return (uint32_t)p[3] | (uint32_t)p[2] << 8
                                        | (uint32_t)p[1] << 16 | (uint32_t)p[0] << 24; }

// ---------------------------------------------------------------------------
// CRC-32, the per-entry checksum ZIP carries. A flipped byte in `fwd` is precisely the failure
// this module exists to make loud, so the decoder does not get to skip the check it was handed.
// ---------------------------------------------------------------------------
uint32_t crc32(const uint8_t* d, size_t n){
  static uint32_t tab[256];
  static bool ready = false;
  if(!ready){
    for(uint32_t i=0;i<256;i++){
      uint32_t c = i;
      for(int k=0;k<8;k++) c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
      tab[i] = c;
    }
    ready = true;
  }
  uint32_t c = 0xFFFFFFFFu;
  for(size_t i=0;i<n;i++) c = tab[(c ^ d[i]) & 0xFF] ^ (c >> 8);
  return ~c;
}

// ---------------------------------------------------------------------------
// SHA-1, over a 3,6 KB file, for one purpose: to print and guard the same identity string 2.1
// prints and guards with (hashlib.sha1 of the map). Provenance, not security.
// ---------------------------------------------------------------------------
void sha1_hex(const uint8_t* d, size_t n, std::string& out){
  uint32_t h[5] = {0x67452301u, 0xEFCDAB89u, 0x98BADCFEu, 0x10325476u, 0xC3D2E1F0u};
  std::vector<uint8_t> msg(d, d + n);
  uint64_t bits = (uint64_t)n * 8;
  msg.push_back(0x80);
  while(msg.size() % 64 != 56) msg.push_back(0);
  for(int i=7;i>=0;i--) msg.push_back((uint8_t)(bits >> (i*8)));
  for(size_t off=0; off<msg.size(); off+=64){
    uint32_t w[80];
    for(int i=0;i<16;i++) w[i] = be32(&msg[off + (size_t)i*4]);
    for(int i=16;i<80;i++){ uint32_t v = w[i-3]^w[i-8]^w[i-14]^w[i-16]; w[i] = (v<<1)|(v>>31); }
    uint32_t a=h[0], b=h[1], c=h[2], dd=h[3], e=h[4];
    for(int i=0;i<80;i++){
      uint32_t f, k;
      if(i<20){ f=(b&c)|((~b)&dd); k=0x5A827999u; }
      else if(i<40){ f=b^c^dd; k=0x6ED9EBA1u; }
      else if(i<60){ f=(b&c)|(b&dd)|(c&dd); k=0x8F1BBCDCu; }
      else { f=b^c^dd; k=0xCA62C1D6u; }
      uint32_t t = ((a<<5)|(a>>27)) + f + e + k + w[i];
      e=dd; dd=c; c=(b<<30)|(b>>2); b=a; a=t;
    }
    h[0]+=a; h[1]+=b; h[2]+=c; h[3]+=dd; h[4]+=e;
  }
  char buf[41];
  for(int i=0;i<5;i++) snprintf(buf + i*8, 9, "%08x", h[i]);
  out.assign(buf, 40);
}

// ---------------------------------------------------------------------------
// DEFLATE (RFC 1951). The bit reader keeps an absolute bit position instead of a buffered word
// because a stored block has to abandon the rest of the byte it started in, and a reader that has
// already read ahead cannot say where that byte ended. Bit-at-a-time is slower than needed for a
// 3,6 KB map and is here because it is obvious: the gate diffs every entry against numpy.
// ---------------------------------------------------------------------------
struct Bits {
  const uint8_t* d; size_t nbytes; size_t bp = 0;
  bool bit(int& v){
    if(bp >= nbytes*8) return false;
    v = (d[bp >> 3] >> (bp & 7)) & 1; bp++; return true;
  }
  bool take(int k, uint32_t& v){
    v = 0;
    for(int i=0;i<k;i++){ int b; if(!bit(b)) return false; v |= (uint32_t)b << i; }
    return true;
  }
  void align(){ bp = ((bp + 7) / 8) * 8; }
  bool byte_at(size_t& out) const { out = bp / 8; return bp % 8 == 0 && out <= nbytes; }
};

// Canonical Huffman, symbols allocated in (length, value) order — the one rule DEFLATE states, and
// the reason no table travels with the data: decoding walks lengths and compares a running "first
// code" against the count at each length.
struct Huff {
  int cnt[16] = {0};
  std::vector<int> sym;                       // symbols sorted by (length, value)
  bool build(const std::vector<int>& L){
    for(int i=0;i<16;i++) cnt[i] = 0;
    int maxb = 0, idx = 0;
    for(size_t s=0;s<L.size();s++){
      if(L[s] < 0 || L[s] > 15) return false;
      if(L[s]){ cnt[L[s]]++; if(L[s] > maxb) maxb = L[s]; idx++; }
    }
    sym.assign(L.size(), -1);
    int at = 0;
    for(int len=1; len<=maxb; len++)
      for(size_t s=0;s<L.size();s++) if(L[s] == len) sym[at++] = (int)s;
    // An empty tree is legal (nothing in the block uses it). Anything else has to be complete, or
    // the decoder would have bit patterns that mean nothing and could not tell so to anyone.
    if(idx){ int left = 1;
      for(int len=1; len<=maxb; len++){ left <<= 1; left -= cnt[len]; if(left < 0) return false; }
      if(left != 0) return false;
    }
    return true;
  }
};

bool huff_decode(Bits& b, const Huff& h, int& out){
  int code = 0, first = 0, index = 0;
  for(int len=1; len<=15; len++){
    int bit; if(!b.bit(bit)) return false;
    code |= bit;
    int c = h.cnt[len];
    if(code - first < c){ out = h.sym[index + (code - first)]; return true; }
    index += c; first = (first + c) << 1; code <<= 1;
  }
  return false;
}

const int LBASE[29]  = {3,4,5,6,7,8,9,10,11,13,15,17,19,23,27,31,35,43,51,59,67,83,99,115,131,163,195,227,258};
const int LEXTRA[29] = {0,0,0,0,0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3,4,4,4,4,5,5,5,5,0};
const int DBASE[30]  = {1,2,3,4,5,7,9,13,17,25,33,49,65,97,129,193,257,385,513,769,1025,1537,2049,
                        3073,4097,6145,8193,12289,16385,24577};
const int DEXTRA[30] = {0,0,0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13};
const int CLEN_ORDER[19] = {16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1,15};

bool inflate_raw(const uint8_t* src, size_t n, std::vector<uint8_t>& out, size_t limit){
  Bits b{src, n};
  out.reserve(std::min(limit, (size_t)(1u << 22)));
  Huff lit, dist;
  // A stream that decodes past its declared length is corrupt, and saying so needs a bound:
  // without one, a garbage length code inflates into the OOM killer instead of into an error.
  auto room = [&](size_t need){ return out.size() + need <= limit; };
  for(;;){
    uint32_t last, type;
    if(!b.take(1, last) || !b.take(2, type)) return false;
    if(type == 3) return false;
    if(type == 0){                                   // stored
      b.align();
      uint32_t len, nlen;
      if(!b.take(16, len) || !b.take(16, nlen)) return false;
      if((len ^ nlen) != 0xFFFFu) return false;      // the complement is the block's own checksum
      size_t start; if(!b.byte_at(start) || start + len > n) return false;
      if(!room(len)) return false;
      out.insert(out.end(), src + start, src + start + len);
      b.bp = (start + len) * 8;
      if(last) break;
      continue;
    }
    if(type == 1){                                   // fixed trees
      std::vector<int> L(288);
      for(int i=0;i<288;i++) L[i] = (i<144) ? 8 : (i<256) ? 9 : (i<280) ? 7 : 8;
      // 32 distance codes of 5 bits, not 30: the alphabet has to fill the space or the tree is
      // incomplete. The two codes past DBASE/DEXTRA name no distance and are refused on use.
      std::vector<int> D(32, 5);
      if(!lit.build(L) || !dist.build(D)) return false;
    } else {                                         // dynamic
      uint32_t hlit, hdist, hclen;
      if(!b.take(5, hlit) || !b.take(5, hdist) || !b.take(4, hclen)) return false;
      int nlit = (int)hlit + 257, ndist = (int)hdist + 1, nclen = (int)hclen + 4;
      std::vector<int> cl(19, 0);
      for(int i=0;i<nclen;i++){ uint32_t v; if(!b.take(3, v)) return false; cl[CLEN_ORDER[i]] = (int)v; }
      Huff cltree; if(!cltree.build(cl)) return false;
      std::vector<int> L(nlit + ndist, 0);
      for(int i=0; i < nlit + ndist; ){
        int s; if(!huff_decode(b, cltree, s)) return false;
        if(s < 16){ L[i++] = s; continue; }
        int rep, extra, base = 0;
        if(s == 16){ if(i == 0) return false; rep = 3; extra = 2; base = L[i-1]; }
        else if(s == 17){ rep = 3; extra = 3; }
        else { rep = 11; extra = 7; }
        uint32_t v; if(!b.take(extra, v)) return false;
        rep += (int)v;
        if(i + rep > (int)L.size()) return false;
        while(rep--) L[i++] = base;
      }
      std::vector<int> LD(L.begin(), L.begin() + nlit), DD(L.begin() + nlit, L.end());
      if(!lit.build(LD) || !dist.build(DD)) return false;
    }
    for(;;){
      int s; if(!huff_decode(b, lit, s)) return false;
      if(s < 256){ if(!room(1)) return false; out.push_back((uint8_t)s); continue; }
      if(s == 256) break;
      s -= 257; if(s >= 29) return false;
      uint32_t v;
      if(!b.take(LEXTRA[s], v)) return false;
      int len = LBASE[s] + (int)v;
      int ds; if(!huff_decode(b, dist, ds)) return false;
      if(ds >= 30) return false;
      if(!b.take(DEXTRA[ds], v)) return false;
      size_t back = (size_t)(DBASE[ds] + (int)v);
      if(back > out.size()) return false;            // a match before the window has anything in it
      if(!room((size_t)len)) return false;
      size_t from = out.size() - back;
      for(int k=0;k<len;k++) out.push_back(out[from + (size_t)k]);   // overlaps, so element by element
    }
    if(last) break;
  }
  return true;
}

// ---------------------------------------------------------------------------
// ZIP, the container np.savez_compressed writes: one DEFLATE'd .npy entry per array.
// ---------------------------------------------------------------------------
struct ZipEntry {
  std::string name; uint16_t method; uint32_t csize, usize, crc; size_t data;
};

bool zip_entries(const std::vector<uint8_t>& blob, std::vector<ZipEntry>& out, std::string& err){
  size_t n = blob.size();
  if(n < 22){ err = "too short to be a zip"; return false; }
  size_t eocd = 0, lo = n > 65557 ? n - 65557 : 0;
  bool found = false;
  for(size_t i = n - 22;; i--){
    if(le32(&blob[i]) == 0x06054B50u){ eocd = i; found = true; break; }
    if(i == lo) break;
  }
  if(!found){ err = "no end-of-central-directory record: this is not a zip/.npz"; return false; }
  uint16_t nent = le16(&blob[eocd + 10]);
  size_t p = le32(&blob[eocd + 16]);
  for(uint16_t e=0; e<nent; e++){
    if(p + 46 > n || le32(&blob[p]) != 0x02014B50u){ err = "central directory truncated"; return false; }
    ZipEntry z;
    z.method = le16(&blob[p + 10]);
    z.crc    = le32(&blob[p + 16]);
    z.csize  = le32(&blob[p + 20]);
    z.usize  = le32(&blob[p + 24]);
    uint16_t nlen = le16(&blob[p + 28]), elen = le16(&blob[p + 30]), clen = le16(&blob[p + 32]);
    uint32_t lho = le32(&blob[p + 42]);
    z.name.assign((const char*)&blob[p + 46], nlen);
    if((size_t)lho + 30 > n || le32(&blob[lho]) != 0x04034B50u){
      err = "bad local header for " + z.name; return false; }
    uint16_t lnlen = le16(&blob[lho + 26]), llelen = le16(&blob[lho + 28]);
    z.data = (size_t)lho + 30 + lnlen + llelen;
    if(z.data + z.csize > n){ err = "entry data past the end of file: " + z.name; return false; }
    if(z.method != 0 && z.method != 8){
      err = "entry '" + z.name + "' uses compression method " + std::to_string(z.method)
          + " (this reader knows stored and deflate only)"; return false; }
    out.push_back(z);
    p += 46 + (size_t)nlen + elen + clen;
  }
  return true;
}

bool zip_read(const std::vector<uint8_t>& blob, const ZipEntry& z, std::vector<uint8_t>& data,
              std::string& err){
  data.clear();
  if(z.method == 0) data.assign(blob.begin() + z.data, blob.begin() + z.data + z.csize);
  else if(!inflate_raw(&blob[z.data], z.csize, data, z.usize)){
    err = "entry '" + z.name + "' failed to inflate (" + std::to_string(z.csize) + " compressed -> "
        + std::to_string(z.usize) + " declared)";
    return false;
  }
  if(data.size() != (size_t)z.usize){
    err = "entry '" + z.name + "' inflated to " + std::to_string(data.size()) + " bytes, its header "
        "says " + std::to_string(z.usize);
    return false;
  }
  uint32_t got = crc32(data.data(), data.size());
  if(got != z.crc){
    char a[12], bb[12]; snprintf(a, 12, "%08x", got); snprintf(bb, 12, "%08x", z.crc);
    err = "entry '" + z.name + "' fails its CRC-32 (" + a + " computed, " + bb
        + " stored): the map is corrupt";
    return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// .npy — magic, version, an ASCII dict header, then the raw buffer. Only the dtypes numpy writes
// for these arrays: little-endian int64, UCS4 strings (<U), and byte strings (|S).
// ---------------------------------------------------------------------------
struct Npy {
  std::string descr; std::vector<int64_t> shape; const uint8_t* data = nullptr; size_t bytes = 0;
  int64_t count() const { int64_t c = 1; for(int64_t s : shape) c *= s; return shape.empty() ? 1 : c; }
  size_t esize() const {
    if(descr == "<i8" || descr == "<u8") return 8;
    if(descr.size() > 2 && descr[0] == '<' && descr[1] == 'U') return 4;   // one uint32 per code point
    if(descr.size() > 2 && (descr[0] == '|' || descr[0] == '<') && descr[1] == 'S')
      return (size_t)strtoul(descr.c_str() + 2, nullptr, 10);
    return 0;
  }
};

bool npy_parse(const std::vector<uint8_t>& d, Npy& a, std::string& err){
  if(d.size() < 10 || memcmp(d.data(), "\x93NUMPY", 6)){ err = "not an .npy array"; return false; }
  uint8_t ver = d[6];
  size_t hstart; uint32_t hlen;
  if(ver == 1){ hlen = le16(&d[8]); hstart = 10; }
  else if(ver == 2 || ver == 3){ hlen = le32(&d[8]); hstart = 12; }
  else { err = "unsupported .npy version " + std::to_string(ver); return false; }
  if(hstart + hlen > d.size()){ err = ".npy header runs past the end of its entry"; return false; }
  std::string hdr((const char*)&d[hstart], hlen);
  // Both keys are 10 characters including the delimiter they end with, so the value starts at
  // find()+10. Getting this one short makes the shape parse see '(' as a dimension of 0 and the
  // loop below spin until the box runs out of RAM — which is what it did the first time.
  size_t q = hdr.find("'descr': '");
  if(q == std::string::npos){ err = ".npy header carries no descr"; return false; }
  q += 10; a.descr = hdr.substr(q, hdr.find('\'', q) - q);
  a.shape.clear();
  size_t sp = hdr.find("'shape': (");
  if(sp != std::string::npos){
    sp += 10; std::string s = hdr.substr(sp, hdr.find(')', sp) - sp);
    const char* cs = s.c_str();
    size_t i = 0;
    for(;;){
      while(i < s.size() && (s[i] == ' ' || s[i] == ',')) i++;
      if(i >= s.size()) break;
      char* endp = nullptr;
      long long v = strtoll(cs + i, &endp, 10);
      if(endp == cs + i) break;                // not a number: stop instead of spinning on it
      a.shape.push_back(v);
      if(a.shape.size() > 8){ err = ".npy shape has more than 8 dimensions"; return false; }
      i = (size_t)(endp - cs);
    }
  }
  a.bytes = (size_t)a.count() * a.esize();
  if(!a.esize()){ err = "unsupported .npy dtype '" + a.descr + "'"; return false; }
  if(hstart + hlen + a.bytes > d.size()){ err = ".npy data runs past the end of its entry"; return false; }
  a.data = &d[hstart + hlen];
  return true;
}

// A numpy scalar is 0-d and a 1-element array is (1,); the map's fields have been written both
// ways across versions, and either is the same number.
bool npy_one_i64(const Npy& a, int64_t& v){
  if(a.descr != "<i8" || a.count() != 1) return false;
  v = le64(a.data); return true;
}

std::vector<std::string> npy_strings(const Npy& a){
  std::vector<std::string> out;
  if(!(a.descr.size() > 2 && a.descr[0] == '<' && a.descr[1] == 'U')
     && !(a.descr.size() > 2 && (a.descr[0] == '|' || a.descr[0] == '<') && a.descr[1] == 'S'))
    return out;
  size_t w = a.esize();
  for(int64_t i=0;i<a.count();i++){
    std::string s;
    if(a.descr[1] == 'U'){
      size_t width = (size_t)strtoul(a.descr.c_str() + 2, nullptr, 10);
      for(size_t k=0;k<width;k++){
        uint32_t cp = le32(a.data + (size_t)i*width*4 + k*4);
        if(!cp) continue;                            // numpy pads a <U<n> with zero code points
        s.push_back(cp < 0x80 ? (char)cp : '?');     // paths and digests are ASCII; '?' says otherwise
      }
    } else {
      s.assign((const char*)(a.data + (size_t)i*w), w);
      size_t z = s.find('\0'); if(z != std::string::npos) s.resize(z);
    }
    if(!s.empty()) out.push_back(s);
  }
  (void)w;
  return out;
}

}  // namespace

// ---------------------------------------------------------------------------
// VocabMap
// ---------------------------------------------------------------------------
bool VocabMap::load(const std::string& p, std::string& err){
  err.clear();
  FILE* f = fopen(p.c_str(), "rb");
  if(!f){ err = "[vocab] cannot open " + p + " — pass vocab_map=<path> to a vocab_map.npz, or "
                                          "vocab_map=none to train on the raw ids"; return false; }
  struct stat st;
  if(fstat(fileno(f), &st) != 0){ fclose(f); err = "[vocab] stat failed on " + p; return false; }
  std::vector<uint8_t> blob((size_t)st.st_size);
  if(fread(blob.data(), 1, blob.size(), f) != blob.size()){
    fclose(f); err = "[vocab] short read on " + p; return false; }
  fclose(f);
  sha1_hex(blob.data(), blob.size(), sha1);

  std::vector<ZipEntry> entries;
  if(!zip_entries(blob, entries, err)){ err = "[vocab] " + p + ": " + err; return false; }

  const char* need[] = {"mode", "vocab_size", "old_max", "distinct", "corpus_tokens", "vocab_sha1"};
  std::vector<uint8_t> d;
  auto find_entry = [&](const char* key) -> const ZipEntry* {
    for(auto& e : entries) if(e.name == std::string(key) + ".npy") return &e;
    return nullptr;
  };
  for(const char* key : need){
    const ZipEntry* z = find_entry(key);
    if(!z){ err = "[vocab] " + p + " carries no '" + key + "' array — that is not a vocab_map.npz "
                                   "as 2.1's scripts/vocab_usage.py writes it"; return false; }
    Npy a;
    if(!zip_read(blob, *z, d, err) || !npy_parse(d, a, err)){
      err = "[vocab] " + p + "/" + key + ": " + err; return false; }
    if(key == std::string("mode")) mode = npy_strings(a).empty() ? "" : npy_strings(a)[0];
    else if(key == std::string("vocab_size")){ if(!npy_one_i64(a, vocab_size)) vocab_size = -1; }
    else if(key == std::string("old_max")){ if(!npy_one_i64(a, old_max)) old_max = -1; }
    else if(key == std::string("distinct")){ if(!npy_one_i64(a, distinct)) distinct = -1; }
    else if(key == std::string("corpus_tokens")){ if(!npy_one_i64(a, corpus_tokens)) corpus_tokens = -1; }
    else { auto s = npy_strings(a); vocab_sha1 = s.empty() ? "" : s[0]; }
  }
  if(mode != "prefix" && mode != "compact"){
    err = "[vocab] " + p + ": unknown mode '" + mode + "' (prefix | compact)"; return false; }
  if(vocab_size <= 0 || vocab_size > VOCAB_OLD){
    err = "[vocab] " + p + ": vocab_size " + std::to_string(vocab_size) + " is outside (0, "
        + std::to_string(VOCAB_OLD) + "]"; return false; }
  if(corpus_tokens <= 0){
    err = "[vocab] " + p + ": corpus_tokens " + std::to_string(corpus_tokens) + " is not a token count";
    return false; }
  path = p;

  const ZipEntry* zf = find_entry("fwd");
  const ZipEntry* zi = find_entry("inv");
  const ZipEntry* zs = find_entry("sources");
  if(zs){ Npy a; if(zip_read(blob, *zs, d, err) && npy_parse(d, a, err)) sources = npy_strings(a);
          err.clear(); }

  if(mode == "compact"){
    if(!zf || !zi){
      err = "[vocab] " + p + ": mode=compact without " + (zf ? "inv" : "fwd")
          + " — 2.1 writes both tables for a compact map"; return false; }
    Npy a;
    if(!zip_read(blob, *zf, d, err) || !npy_parse(d, a, err)){
      err = "[vocab] " + p + "/fwd: " + err; return false; }
    if(a.descr != "<i8" || a.shape.size() != 1 || a.shape[0] != VOCAB_OLD){
      std::string sh; for(int64_t x : a.shape){ if(!sh.empty()) sh += ","; sh += std::to_string(x); }
      err = "[vocab] " + p + ": fwd is dtype '" + a.descr + "' shape (" + sh + "), want <i8 ("
          + std::to_string(VOCAB_OLD) + ",) — every uint16 id needs one entry"; return false; }
    fwd.resize((size_t)VOCAB_OLD);
    for(int64_t i=0;i<VOCAB_OLD;i++) fwd[(size_t)i] = (int32_t)le64(a.data + (size_t)i*8);
    if(!zip_read(blob, *zi, d, err) || !npy_parse(d, a, err)){
      err = "[vocab] " + p + "/inv: " + err; return false; }
    if(a.descr != "<i8" || a.shape.size() != 1 || a.shape[0] != vocab_size){
      err = "[vocab] " + p + ": inv holds " + std::to_string(a.count()) + " entries, want "
          "vocab_size " + std::to_string(vocab_size); return false; }
    inv.resize((size_t)vocab_size);
    for(int64_t i=0;i<vocab_size;i++) inv[(size_t)i] = le64(a.data + (size_t)i*8);

    // Every renumbered id has to land inside the table it will index — that is the whole defect
    // this port exists to close, so it is checked rather than trusted.
    std::vector<int64_t> hist((size_t)vocab_size, 0);
    for(size_t i=0;i<fwd.size();i++){
      if(fwd[i] < 0 || fwd[i] >= vocab_size){
        err = "[vocab] " + p + ": fwd[" + std::to_string(i) + "] = " + std::to_string(fwd[i])
            + " is outside [0, " + std::to_string(vocab_size) + ") — the embedding would gather "
            "outside its own table"; return false; }
      hist[fwd[i]]++;
    }
    unk = 0; for(int32_t v=1; v<vocab_size; v++) if(hist[v] > hist[unk]) unk = v;
    // fwd and inv have to be ONE mapping. Every raw id the corpus never uses collapses onto `unk`,
    // and the fill slot carries no raw id of its own (the deployed map renumbers the 220 ids the
    // corpus touches to 0..219, sends everything else to 220, and inv[220] is 0), so the round
    // trip can only be asserted for the ids that are NOT the fill — which is all of the real ones.
    for(int64_t r=0;r<VOCAB_OLD;r++){
      if(fwd[(size_t)r] == unk) continue;
      if(inv[fwd[(size_t)r]] != r){
        err = "[vocab] " + p + ": fwd and inv disagree at raw id " + std::to_string(r) + " ("
            + std::to_string(fwd[(size_t)r]) + " maps to " + std::to_string(inv[fwd[(size_t)r]])
            + ", want itself): the two tables are not one mapping"; return false; }
    }
  } else {
    // prefix: ids pass through and V = max_id + 1, so a table could only contradict that.
    if(zf || zi){ err = "[vocab] " + p + ": mode=prefix carries a " + (zf?"fwd":"inv") + " table";
                  return false; }
    if(vocab_size != old_max + 1){
      err = "[vocab] " + p + ": mode=prefix declares vocab_size " + std::to_string(vocab_size)
          + " with old_max " + std::to_string(old_max) + " — prefix means V = max_id + 1"; return false; }
    unk = -1;
  }
  used = true;
  return true;
}

bool VocabMap::discover(const std::string& corpus_path, std::string& out){
  size_t slash = corpus_path.find_last_of('/');
  out = (slash == std::string::npos ? std::string(".") : corpus_path.substr(0, slash))
        + "/vocab_map.npz";
  struct stat st;
  return stat(out.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

bool save_vocab_record(const std::string& path, const VocabMap& vm){
  std::string tmp = path + ".tmp";
  FILE* f = fopen(tmp.c_str(), "w");
  if(!f){ fprintf(stderr, "save_vocab_record: cannot open %s\n", tmp.c_str()); return false; }
  fprintf(f,
    "# sow-math 2.2 — the vocab map this checkpoint was trained through. A resume loading a\n"
    "# different map renumbers different ids, and a loss curve cannot show that it happened.\n"
    "mode=%s\nvocab_size=%lld\ndistinct=%lld\nold_max=%lld\ncorpus_tokens=%lld\nsha1=%s\n"
    "map=%s\nvocab_sha1=%s\n",
    vm.mode.c_str(), (long long)vm.vocab_size, (long long)vm.distinct, (long long)vm.old_max,
    (long long)vm.corpus_tokens, vm.sha1.c_str(), vm.path.c_str(), vm.vocab_sha1.c_str());
  fclose(f);
  if(rename(tmp.c_str(), path.c_str()) != 0){
    fprintf(stderr, "save_vocab_record: rename -> %s failed\n", path.c_str()); return false; }
  return true;
}

bool load_vocab_record(const std::string& path, VocabRecord& rec, std::string& err){
  err.clear();
  FILE* f = fopen(path.c_str(), "r");
  if(!f) return true;                                     // absent is a fact, not an error
  rec.present = true;
  char line[1024];
  while(fgets(line, sizeof(line), f)){
    if(line[0] == '#' || line[0] == '\n') continue;
    char* eq = strchr(line, '=');
    if(!eq) continue;
    *eq = 0;
    std::string k(line), v(eq + 1);
    while(!v.empty() && (v.back() == '\n' || v.back() == '\r')) v.pop_back();
    if(k == "mode") rec.mode = v;
    else if(k == "vocab_size") rec.vocab_size = strtoll(v.c_str(), nullptr, 10);
    else if(k == "distinct") rec.distinct = strtoll(v.c_str(), nullptr, 10);
    else if(k == "old_max") rec.old_max = strtoll(v.c_str(), nullptr, 10);
    else if(k == "corpus_tokens") rec.corpus_tokens = strtoll(v.c_str(), nullptr, 10);
    else if(k == "sha1") rec.sha1 = v;
  }
  fclose(f);
  if(rec.mode.empty() || rec.sha1.size() != 40){
    err = "[vocab] " + path + " is not a readable map record (mode and a 40-hex-digit sha1 are "
          "required)";
    rec.present = false;
    return false;
  }
  return true;
}

}  // namespace sow
