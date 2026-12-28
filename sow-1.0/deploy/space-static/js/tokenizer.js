// Port of engines/tokenizer/sow_tokenizer.py's TRIE_TOKENIZER — a byte-level trie that
// always matches the longest known token, same semantics as the Python trie
// (find_longest walks children while a match exists, keeps the last node that carried
// a value). Vocab comes from sow_vocab.json ([[id, base64(bytes)], ...], written by
// deploy/export_web_weights.py straight from TRIE_TOKENIZER.idx2token, so it can't drift
// from the Python vocab parsing.

function b64ToBytes(b64) {
  // Must check for *Node*, not just a `Buffer` global: several mobile in-app browsers
  // (Zalo/Messenger/Facebook webviews, common on Vietnamese Android devices) inject their
  // own partial Node-compat polyfills into page scope, so `typeof Buffer !== "undefined"`
  // was true there too — and their `Buffer.from(b64, "base64")` doesn't decode correctly,
  // breaking the tokenizer only on those mobile browsers ("byte(s) is not iterable" later,
  // when the resulting bogus value gets iterated). atob() is the real, universal path.
  if (typeof process !== "undefined" && process.versions?.node) {
    return new Uint8Array(Buffer.from(b64, "base64"));
  }
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

class TrieNode {
  constructor() {
    this.children = new Map(); // byte -> TrieNode
    this.token = null;         // [id, bytes] once a token ends here
  }
}

export class Tokenizer {
  constructor(vocabPairs) {
    this.idx2token = new Map(); // id -> Uint8Array
    this.root = new TrieNode();
    for (const [id, b64] of vocabPairs) {
      const bytes = b64ToBytes(b64);
      this.idx2token.set(id, bytes);
      let node = this.root;
      for (const byte of bytes) {
        if (!node.children.has(byte)) node.children.set(byte, new TrieNode());
        node = node.children.get(byte);
      }
      node.token = [id, bytes];
    }
  }

  // Longest-match tokenization of raw bytes -> array of token ids.
  encodeBytes(bytes) {
    const ids = [];
    let idx = 0;
    while (idx < bytes.length) {
      let node = this.root, i = idx, best = null, bestEnd = idx;
      while (node.children.has(bytes[i])) {
        node = node.children.get(bytes[i]);
        i++;
        if (node.token) { best = node.token; bestEnd = i; }
        if (i === bytes.length) break;
      }
      if (best === null) throw new Error(`tokenizer: no match at byte offset ${idx}`);
      ids.push(best[0]);
      idx = bestEnd;
    }
    return ids;
  }

  encode(str) {
    return this.encodeBytes(new TextEncoder().encode(str));
  }

  // ids -> raw bytes (may hold a partial UTF-8 sequence at the end — see decodeIncremental).
  decodeBytes(ids) {
    let total = 0;
    const parts = ids.map((id) => {
      const b = this.idx2token.get(id);
      total += b.length;
      return b;
    });
    const out = new Uint8Array(total);
    let off = 0;
    for (const p of parts) { out.set(p, off); off += p.length; }
    return out;
  }
}

export async function loadTokenizer(vocabUrl) {
  const pairs = await (typeof fetch !== "undefined"
    ? fetch(vocabUrl).then((r) => r.json())
    : import("node:fs/promises").then((fs) => fs.readFile(vocabUrl, "utf-8")).then(JSON.parse));
  return new Tokenizer(pairs);
}

// Holds partial UTF-8 bytes across streamed tokens, like the try/except in app.py's
// respond() and the incremental decoder in sow_ternary_chat_session.py.
export class IncrementalUtf8Decoder {
  constructor() { this.buf = []; }
  push(bytes) {
    if (!bytes) return ""; // defensive: an out-of-range sampled id has no vocab entry
    for (const b of bytes) this.buf.push(b);
    const arr = new Uint8Array(this.buf);
    try {
      const text = new TextDecoder("utf-8", { fatal: true }).decode(arr);
      this.buf = [];
      return text;
    } catch {
      return ""; // wait for more bytes
    }
  }
}
