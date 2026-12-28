#!/usr/bin/env python3
"""smub — decoder for the Muon momentum side file (`<checkpoint>.mub`, `<...>.mub.rN` per rank).

    "SMUB" | i32 ver | i64 muon_t | i64 step | i64 tokens | i32 cnt
           | (ver>=2 only) i32 world | i32 rank
           | { i32 name_len | name | i64 numel | f32[numel] } * cnt

ver 1 predates `world=2` and has no world/rank pair, so its slices start 8 bytes earlier — which is
exactly the kind of difference a second, hand-written parser gets wrong (it read `world` as a name
length and then an 8-byte numel off the middle of a float array). Both test scripts call this one,
and it walks the WHOLE file so a truncated or padded one cannot pass.
"""
import struct

MAGIC = b"SMUB"


def parse(path):
    """({name: raw float32 bytes}, meta) with meta = dict(ver, muon_t, step, tokens, world, rank)."""
    blob = open(path, "rb").read()
    if blob[:4] != MAGIC:
        raise ValueError("%s is not a .mub (magic %r)" % (path, blob[:4]))
    o = 4
    ver, = struct.unpack_from("<i", blob, o); o += 4
    if ver not in (1, 2):
        raise ValueError("%s: unknown SMUB version %d" % (path, ver))
    muon_t, step, tokens = struct.unpack_from("<qqq", blob, o); o += 24
    cnt, = struct.unpack_from("<i", blob, o); o += 4
    world, rank = (1, 0) if ver == 1 else struct.unpack_from("<ii", blob, o)
    if ver == 2:
        o += 8
    out = {}
    for _ in range(cnt):
        nl, = struct.unpack_from("<i", blob, o); o += 4
        if nl < 0 or o + nl > len(blob):
            raise ValueError("%s: name length %d at offset %d runs past the file" % (path, nl, o))
        nm = blob[o:o + nl].decode(); o += nl
        n, = struct.unpack_from("<q", blob, o); o += 8
        if n <= 0 or o + 4 * n > len(blob):
            raise ValueError("%s: slice %s claims %d floats at offset %d" % (path, nm, n, o))
        out[nm] = blob[o:o + 4 * n]; o += 4 * n
    if o != len(blob):
        raise ValueError("%s: %d trailing bytes after %d slices" % (path, len(blob) - o, cnt))
    return out, {"ver": ver, "muon_t": int(muon_t), "step": int(step), "tokens": int(tokens),
                 "world": int(world), "rank": int(rank), "cnt": int(cnt)}
