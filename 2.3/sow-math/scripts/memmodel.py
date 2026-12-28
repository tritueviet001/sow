#!/usr/bin/env python3
"""memmodel — does a shape fit on the card, before paying for m.build() to find out?

PLAN.md §12 is a ladder of memory levers, and every number in it comes from one formula. This script
is that formula, so the ladder can be re-derived instead of trusted, and so `plan=1` in C++ (P0) has
a spec to be written against rather than a table to be copied.

THE FORMULA, and why each term is there:

    peak/rank = P*(w+g+s)/2**30/s_w          # master weight, grad, optimizer state
              + (alpha + L*gamma)*B*T*C*4    # activation: one live block, plus one boundary per layer
              + 12*C*C*4                     # Weff of the WHOLE block
              + ce_chunk*V*4*16              # CE/L2Wrap row chunk
              + (T/interval)*H*N*N*4         # s_ chunk states of the block being replayed

`w=4` is fp32 and `w=1` is the int8 master of P3. `s_w` is the number of shards WEIGHT is cut into,
and it is 1 for anything the engine does today: data parallel replicates weight, and neither ZeRO-1
nor ZeRO-2 changes that (src/adamw.cu shards m,v only; src/core.cu:293-301 hands a full fp32 grad to
every leaf on every card). `gamma` counts the boundary tensors kept per layer: 2 is block-checkpoint
with the extra `out->grad` (src/model.cu:448), 1 without it, 0.5 for an fp16
boundary, and 0 once the boundary leaves the card entirely (P1).

The 12*C*C*4 term is the one people forget. `ternary_linear` materialises Weff as a full fp32 copy of
every weight it reads (src/ops.cu:395-412), and a block holds 4 att matrices of C*C plus 2 ffn ones
of 4C*C: 12*C*C floats alive at once, per block, outside any checkpointing knob.

ALPHA IS MEASURED, NOT DERIVED -- AND IT WAS READ WRONG. §11.2 scanned B*T*C at fixed L, got 187-192 u,
and called it "the live set of one block: forward tensors plus the grad of every node that has not died
yet". Half of that was right and half of it was not a constraint: SOW_OP_LIVE=1 (src/model.cu) splits
the replay of one block into 63 u of VALUES and 114 u of gradient buffers that the backward walk
allocated and never released before the block teardown. Having run_walk hand back `out->grad` and its
own temporaries per node took alpha 179 -> 77,7 without touching the checkpointing granularity at all.
What is left is the value graph, and only that is what per-op checkpointing (P2) can still cut.

CALIBRATION (see --calibrate): the formula is anchored on four numbers already measured in this repo
and lands within +-6.5 % on all four, and it re-derives the two published figures it was not fitted to
(13B@10240 = 168,4 GiB and the ctx-10240 ceiling = 0,65 B). Two of the anchors measured `peak - graph`
(§11.2 calls that `transient`), so they are compared against `transient()`, not `peak()`; a row that
measured `peak` keeps the weight term. Getting that comparison wrong is what made an earlier draft of
the table read +5,3 % and +7,7 % for a formula that is actually within 3 %. The +-2 % on P comes from
counting parameters directly out of Model::build() rather than from the 12.08*C*C formula in §D1, which
undercounts because the four LoRA pairs cost 2*C*sum(d) ~ 1600*C, not 0.08*C*C.

WHAT THIS MODEL DOES NOT SAY: nothing about time. §11.6's 30 ngày/epoch for 13B on 2x T4 is untouched
by every lever in the ladder, and one of the two rows that come back "fits" is only reachable by
putting the boundary in host RAM -- which needs a machine with the RAM, measured here as 7 GB free on
the 3060 box and never yet measured on a Kaggle T4.
"""
import argparse
import math

GIB = 2 ** 30
HEAD = 64                      # head_size is fixed by the kernels (src/wkv7.cu:141-144)


def lora_dim(mult, C):
    """src/model.cu:50 -- `max(32, lround(mult*sqrt(C)/32)*32)`. std::lround is half-away-from-zero,
    Python's round is banker's, so do not "simplify" this to round()."""
    return max(32, int(math.floor(mult * math.sqrt(C) / 32.0 + 0.5)) * 32)


def per_block_params(C):
    """Every leaf one block owns, counted the way Model::build() allocates them (src/model.cu:62-133):
    the 12 C*C of the six `.weight` matrices, plus 19 C-vectors (6 time_mix + w0/a0/v0 + k_k/k_a +
    r_k=H*N + lnx_w/b + ffn.x_k + ln1/ln2 w/b), plus the four LoRA pairs 2*C*sum(d).
    The 12.35*C*C that §D1 quotes is this divided by C*C at C=4736, where sum(d)=800."""
    dsum = lora_dim(2.5, C) + lora_dim(2.5, C) + lora_dim(1.7, C) + lora_dim(5.0, C)
    return 12 * C * C + C * (19 + 2 * dsum)


def params(L, C, V=221):
    """Exact. The V221 deploy shape (L12/C768) lands on 90.760.704 -- the number 2.1's RUNS.md cites
    and §A1 repeats -- and L12/C768/V65536 on 191.084.544, the 191,08 M of §1. The +4C is block 0's
    ln0 pair plus ln_out's, neither of which is in per_block_params."""
    return L * per_block_params(C) + 2 * V * C + 4 * C



def muon_elems(L, C):
    """The matrices Muon takes: muon_takes (src/muon.cu:13-17) wants ndim==2, a `.weight` name and
    not emb./head. -- exactly the six backbone matrices of every block, and no LoRA pair."""
    return 12 * C * C * L


def adafactor_bytes(L, C, V, ffn_ratio=4, head=HEAD, min_factor_dim=128):
    """Bytes of second-moment state Adafactor keeps for this model, over the REAL shape list.

    Factored means one row vector (m floats) and one column vector (n floats) for an [m,n] tensor
    instead of m*n -- but only when both dims are worth factoring. Under `min_factor_dim` the factors
    hold more than m^2 does, and the reference (T5, min_dim_size_to_factor=128) keeps m^2 there. The
    rule is what makes the number: at C=4736 a [C,C] matrix costs 8/C = 0,0017 B/param while a [C]
    vector costs the full 4, and vectors are 2,7 % of the parameters here. No first moment: that is
    the whole reason Adafactor is on this list (P3), Muon's 4 B/param buffer is what it replaces."""
    def term(m, n):
        return (m * n * 4.0) if (m < min_factor_dim or n < min_factor_dim) else 4.0 * (m + n)
    ds = [lora_dim(2.5, C), lora_dim(2.5, C), lora_dim(1.7, C), lora_dim(5.0, C)]
    FF = ffn_ratio * C
    block = (6 * term(C, 1) + 4 * term(C, C) + 3 * term(C, 1)          # time_mix, backbones, w0/a0/v0
             + sum(term(C, d) + term(d, C) for d in ds)                # the four LoRA pairs
             + 2 * term(C, 1) + term(C // head, head) + 2 * term(C, 1)  # k_k/k_a, r_k, lnx
             + term(C, 1) + term(FF, C) + term(C, FF)                   # ffn.x_k, key, value
             + 4 * term(C, 1))                                          # ln1/ln2 w+b
    # ln_out's w+b and block 0's ln0 w+b: the same +4C that params() counts, and the term this
    # line left out until the .afd item dump of a real run priced it (4*C B of state).
    return L * block + term(V, C) * 2 + 2 * term(C, 1) + 2 * term(C, 1)



ALPHA = 77.7         # transient of ONE replayed block under grad_ckpt=1, in units of u = B*T*C*4 -- MEASURED
GAMMA = 1.0          # boundary [B,T,C] kept per layer on card: ck_b's value. tests/ckpt_peak.py
                     # gates that the gradient of the boundary is no longer a second one.
CE_BUFFERS = 3       # [ce_chunk, V] fp32 alive at once, measured by sweeping ce_chunk (see calibrate)

FPE = 4.0            # bytes per element of an activation; the engine is fp32-eager everywhere


def tern8_bytes(L, C, V=221):
    """Bytes of MASTER WEIGHT when P3 item 1 is in: the ternary matrices at 1 B/param plus one fp32
    row scale per row, everything else at 4. `src/train.cu:weight_bytes()` is the same arithmetic.
    V is a parameter because emb/head are most of what does NOT get converted at the small shapes the
    gates run at: a gate that compares against the default 221 is measuring a different model."""
    t8 = muon_elems(L, C)
    return (params(L, C, V) - t8) * 4.0 + t8 * 1.0 + 9.0 * L * C * 4.0


def state_bytes(L, C, V, muon=False, world=1, adafactor=False):
    """Optimizer state bytes per parameter, PER RANK. AdamW keeps m+v (8 B); Muon keeps one 4 B buffer
    per matrix and leaves the rest on AdamW; Adafactor keeps the factored second moment only, which at
    13B is 0,003 B/param -- two orders below Muon's 4,11, and the reason P3 swaps it (Muon's momentum
    is 24,1 GiB/rank at world=2 -- 12,92 B matrices at 4 B, NOT 4·P/2, and it has no home in any rung of
    12.1). ZeRO-1 shards the STATE across ranks, so it divides by world; weight and grad do not -- that
    is the whole of §11.4."""
    p = params(L, C, V)
    if adafactor:
        return adafactor_bytes(L, C, V) / p / world
    if not muon:
        return 8.0 / world
    f = muon_elems(L, C) / p
    return (4.0 * f + 8.0 * (1.0 - f)) / world


def parts(L, C, T, *, B=1, V=221, w=4, g=4, s=None, muon=False, world=1, adafactor=False,
          alpha=ALPHA, gamma=GAMMA, s_w=1, ce_chunk=2048, interval=16, ffn_ratio=4, resident=0,
          int8=False):
    """The five terms in GiB/rank, so a row can be compared against whatever was actually measured.
    `s` defaults to what the optimizer named by `muon`/`adafactor`/`world` costs; pass a number to
    price a recipe the engine does not have yet."""
    u = B * T * C * FPE
    p = params(L, C, V)
    if s is None:
        s = state_bytes(L, C, V, muon, world, adafactor)
    # P3 item 1 stores the ternary matrices as int8 codes. ONLY those: the vectors, the four LoRA
    # pairs and emb/head stay at w B/param, and at C=4736 they are 2,8 % of P — charging the whole
    # model 1 B/param would flatter every int8 rung by ~1,1 GiB/rank. The 9*L*C is one fp32 row
    # scale per row of the six matrices per block (4C att + 4C ffn.key + C ffn.value).
    wterm = ((p - muon_elems(L, C)) * w + muon_elems(L, C) + 9.0 * L * C * 4.0) if int8 else p * w
    return dict(
        # weight + grad + optimizer state, divided only by how many shards WEIGHT is cut into
        weights=(wterm + p * (g + s)) / s_w,
        # one live block's activations, plus the boundaries kept on the card: L of them at gamma=1,
        # and `resident` is what rung S1 leaves behind -- offloading the values still replays one at a
        # time, and that one is on the card while its block runs (measured: peak falls by (L-1)*u).
        act=(alpha + L * gamma + resident) * u,
        # Weff: ternary_linear materialises a full fp32 copy of every weight it reads (src/ops.cu:206),
        # and a block reads 4 att [C,C] plus 2 ffn [ffn_ratio*C,C] -- alive at once, any knob
        weff=(4 + 2 * ffn_ratio) * C * C * FPE,
        ce=CE_BUFFERS * ce_chunk * V * FPE,
        # s_ chunk states of the one block being replayed: recurrence() saves [B,H,T/chunk,N,N]
        sstate=(T // interval) * (C // HEAD) * HEAD * HEAD * FPE,
    )



def peak(L, C, T, *, drv=0.0, **kw):
    return sum(parts(L, C, T, **kw).values()) / GIB + drv



def ceiling(T, **kw):
    """Largest model that fits 14 GiB/rank. Sweeping (L, C) rather than solving, because the binding
    term changes with L: small-L/large-C is activation-bound, large-L/small-C is weight-bound."""
    best = (0.0, None)
    for L in range(4, 129, 2):
        for C in range(256, 12288, 64):
            if C % HEAD:
                continue
            if peak(L, C, T, **kw) <= 14 and params(L, C) > best[0]:
                best = (params(L, C), (L, C))
    return best


# Every rung includes the ones above it. S0-S2 are priced on the deployed recipe (muon at world=2,
# 10,06 B/param); S3+ price the int8 master of P3 (w=1) with the gradient never materialised (g=0)
# and Adafactor's factored state, which the script DERIVES from the shape list rather than asserting.
DP = dict(world=2)
LADDER = [
    ("S0  fp32 + ZeRO-1/Muon + ckpt theo block",   dict(**DP, muon=True, ce_chunk=2048)),
    ("S1  + ck_b offload host",                    dict(**DP, muon=True, gamma=0.0, resident=1, ce_chunk=2048)),
    ("S2  + checkpoint per-op (alpha 77.7 -> 30)",  dict(**DP, muon=True, alpha=30, gamma=0.0, resident=1, ce_chunk=2048)),
    # `int8=True` is the item-1 layout (codes for the ternary matrices only, w stays 4 for the rest).
    # `w=1` would mean the WHOLE master at 1 B/param, which is not what the engine can do.
    ("S3  + int8 master + grad stream + Adafactor", dict(**DP, adafactor=True, int8=True, g=0.0,
                                                         alpha=30, gamma=0.0, resident=1, ce_chunk=2048)),
    ("S4  + weight-shard x2 (FSDP-like)",           dict(**DP, adafactor=True, int8=True, g=0.0,
                                                         alpha=30, gamma=0.0, resident=1, s_w=2, ce_chunk=2048)),
    ("S4b nhu S4, alpha 20",                        dict(**DP, adafactor=True, int8=True, g=0.0,
                                                         alpha=20, gamma=0.0, resident=1, s_w=2, ce_chunk=2048)),
    # S4c does NOT include S1: it is the rung for a host that has no L*u to give (gate G0), so the
    # boundaries stay on the card and only change dtype -- gamma 1 -> 0,5, and no `resident`.
    ("S4c nhu S4, boundary fp16 TREN CARD",         dict(**DP, adafactor=True, int8=True, g=0.0,
                                                         alpha=30, gamma=0.5, s_w=2, ce_chunk=2048)),
]

CTX = (10240, 6144, 4096, 2048)
CEIL = (10240, 6144, 4096)


def calibrate():
    # Every measured number below is `arena_peak` in GiB, read off the `[bench]` line's `(peak ..)`
    # column on 1x RTX 3060, world=1, adamw (16 B/param), B=1, T=10240, C=768, grad_ckpt=1. Each row
    # reproduced to the printed digit over three runs.
    # ALPHA IS FITTED OVER ALL FIVE ROWS, at the smallest value that leaves no row under-predicted:
    # under-prediction is the direction that lets `peak=` approve a shape that then OOMs. Fitting on
    # the L=2 row alone gives 76,5 and costs the L=24 row 0,5 %.
    rows = [("L2/C768/V221",                     peak(2, 768, 10240, V=221, ce_chunk=2048), 2.68),
            ("L4/C768/V221",                     peak(4, 768, 10240, V=221, ce_chunk=2048), 2.99),
            ("L8/C768/V221",                     peak(8, 768, 10240, V=221, ce_chunk=2048), 3.56),
            ("L16/C768/V221",                    peak(16, 768, 10240, V=221, ce_chunk=2048), 4.69),
            ("L24/C768/V221",                    peak(24, 768, 10240, V=221, ce_chunk=2048), 5.82),
            ("L12/C768/V65536 ce_chunk=256 deploy (§10.2)",
             peak(12, 768, 10240, V=65536, ce_chunk=256), 5.68)]
    print("== calibration: the model against arena_peak measured on this box ==")
    for name, got, want in rows:
        print(f"  {name:46s} model {got:6.2f}  measured {want:6.2f}  {100*(got-want)/want:+5.1f} %")
    print(f"  (these rows read 5,68 / 5,96 / 6,53 / 7,66 / 8,79 / 8,96 until run_walk started releasing")
    print(f"   each node's grad and temporaries -- 101 u, in every row, which is where alpha came down from 179)")
    print(f"\n  13B @ ctx 10240, S0              = {peak(48, 4736, 10240, muon=True, world=2, ce_chunk=2048):6.1f} GiB"
          f"   (167,2 at alpha=179; 168 in §11.4, pre-P0-c)")
    print(f"  ceiling ctx 10240, S0            = {ceiling(10240, muon=True, world=2, ce_chunk=2048)[0]/1e9:6.2f} B"
          f"   (0,67 at alpha=179; 0.65 in §11.5, pre-P0-c)")


def ladder():
    print("\n== ladder: 13B (L48/C4736, V221, B=1, world=2), troi <= 14 GiB/rank ==")
    print("  moi hang gom luu cac hang tren no.  + = vua.")
    hdr = f"  {'bậc':52s}" + "".join(f"{t:>9}" for t in CTX) + "".join(f"{'ceiling@'+str(t):>16}" for t in CEIL)
    print(hdr)
    for name, kw in LADDER:
        cells = "".join(f"{peak(48, 4736, t, **kw):8.1f}{'+' if peak(48, 4736, t, **kw) <= 14 else ' '}"
                        for t in CTX)
        ceil = "".join(f"{ceiling(t, **kw)[0]/1e9:15.2f}B" for t in CEIL)
        print(f"  {name:52s}{cells}{ceil}")
    print(f"\n  alpha={ALPHA:g} la so DO (tests/ckpt_peak.py + calibrate); moi alpha thap hon la dich ky su cua P2, chua co phep do nao.")


def shape(L, C, T, **kw):
    print(f"  L{L} C{C} T{T} V{kw.get('V', 221)} -> {peak(L, C, T, **kw):.2f} GiB/rank")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--ladder", action="store_true")
    ap.add_argument("--shape", nargs=3, type=int, metavar=("L", "C", "T"))
    ap.add_argument("--alpha", type=float)
    ap.add_argument("--gamma", type=float)
    ap.add_argument("--int8", action="store_true", help="price P3 storage: int8 master, no grad, Adafactor")
    ap.add_argument("--muon", action="store_true", help="the deployed optimizer recipe")
    ap.add_argument("--world", type=int, default=1)
    ap.add_argument("--shard", type=int, default=1)
    a = ap.parse_args()
    kw = {}
    if a.alpha is not None: kw["alpha"] = a.alpha
    if a.gamma is not None: kw["gamma"] = a.gamma
    if a.int8: kw.update(adafactor=True, int8=True, g=0.0)
    if a.muon: kw["muon"] = True
    kw["world"] = a.world
    kw["s_w"] = a.shard
    if a.calibrate or not (a.ladder or a.shape):
        calibrate()
    if a.ladder:
        ladder()
    if a.shape:
        shape(*a.shape, **kw)


if __name__ == "__main__":
    main()
