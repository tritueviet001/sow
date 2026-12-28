#!/usr/bin/env python3
########################################################################################################
# sow-math 2.2 -> Kaggle (2x Tesla T4, sm_75): generate the single-file script kernel and push it.
#
# Why a generator: a Kaggle *script* kernel is one text body <= 1 MB and cannot read siblings, so the
# whole C/C++/CUDA tree travels inside it as one tar+gzip+base64 blob (engine ~57 KB, plus the 2.1
# eval bundle ~534 KB when do_eval=1) and is materialised on the card before `make`. The repo tree
# stays the source of truth -- edit src/*.cu, re-run this. Same pattern as 2.1's scripts/embed_kernels.py
# and scripts/make_eval_kernel.py.
#
#   python3 scripts/kaggle_push.py --dry-run                          # only write the kernel, print size
#   python3 scripts/kaggle_push.py --slug sow-math-22-t4bench          # push (account 1 = tritueviet)
#   python3 scripts/kaggle_push.py --set train_steps=40 --set do_eval=0 --slug ...
#
# After the run:  python3 scripts/kg.py --account 1 watch  tritueviet/<slug>
#                 python3 scripts/kg.py --account 1 output tritueviet/<slug> -o kernel_out_22
#                 python3 scripts/kg.py --account 1 log    tritueviet/<slug>
########################################################################################################
import argparse, base64, datetime, gzip, io, json, os, re, subprocess, sys, tarfile, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                       # 2.2/sow-math
PARENT = os.path.dirname(os.path.dirname(ROOT))    # repo root
KG = os.path.join(PARENT, "2.1", "sow-math", "scripts", "kg.py")

def engine_files():
    """Everything the engine needs to compile and be scored, walked out of ROOT (cwd-independent)."""
    src = sorted(os.path.join("src", f) for f in os.listdir(os.path.join(ROOT, "src"))
                 if f.endswith((".cu", ".h")))
    return ["Makefile"] + src + ["tests/gradcheck.cu", "tests/ckpt_equiv.py",
                                 "tests/vocab_check.cu", "tests/vocab_map.py",
                                 "tools/sowc2pt.py", "scripts/kaggle_t4x2.sh",
                                 "scripts/dpcheck.py", "README.md"]

SOW21 = os.path.join(PARENT, "2.1", "sow-math")

# What 2.1's evaluator needs at run time, resolved from its imports -- NOT from 2.1's
# make_eval_kernel.py list, which is stale: sow_math_infer.py grew `from sow_math_vocab import
# resolve_vocab_map` and the first T4 run died with ModuleNotFoundError on exactly that file.
EVAL_REL = ["tokenizer/__init__.py", "tokenizer/sow_tokenizer.py", "tokenizer/sow_vocab.txt",
            "sow_math_quant.py", "sow_math_packed_io.py", "sow_math_infer.py",
            "sow_math_vocab.py", "sow_math_eval.py", "eval_data/ADD_base_test.jsonl"]

DEFAULT_CFG = dict(
    sm=75, data="", out_dir="/kaggle/working/run1",
    n_layer=12, n_embd=768, vocab_size=65536, chunk_len=16, head_size=64,
    ce_chunk=512, seed=42,
    do_plan=1, do_gradcheck=1, do_ckpt_equiv=1, do_vocab_map=1, do_dpcheck=1, do_bench=1, do_train=1, do_eval=1,
    bench_warm=5, bench_steps=15,
    # world=2 makes the train leg run both T4 (train_micro_bsz is then PER RANK)
    world=1, shm_mb=0,
    # data_warm: 0 = read the corpus through the mapping, 1 = prefault it once sequentially,
    # 2 = keep it in RAM. probe=1 adds the four control arms of the phase table (5b).
    # 1 is the default here and not in the engine because the cost is a property of Kaggle's dataset
    # mount: on the T4 box a cold sequential read of the 291 MB corpus runs at 1,9 MB/s (139 s) and
    # the per-window page faults it prevents cost 1,45 s of EVERY step at accum=3 -- 2,99 -> 4,2 kt/s
    # (runs/kaggle-datawarm-t4.log). On a local disk the prefault is ~0,6 s and warm=0 is fine.
    data_warm=1, probe=0, probe_steps=60,
    # ovl=1 adds leg 5c: the bucketed exchange measured on two REAL cards (src/ddp.cu overlap=1).
    # Locally both ranks share one GPU, so a copy competes with the compute it is meant to hide and
    # the timing says little; on 2xT4 the claim is testable. The arms (ovl_ring picks the depths):
    #   x0  overlap=0        -> lockstep: the same bytes, one window at a time
    #   x2 / x8  overlap=1   -> the ring at two depths. Run `sow-math-22-overlap-t4` (28/10) found
    #                            that depth alone is NOT the lever: the 32 MB staging budget is split
    #                            across the ring, so ring=8 gives 183 windows of 2 MB and still only
    #                            releases ~8 early -- the early FRACTION is ring-invariant. Write
    #                            "23@16" (ring x win_mb, MB per slot) to raise the budget instead:
    #                            that arm reaches N of N on a release point at 191 M params, and it is
    #                            in the default list because it is the ONLY arm that moves the number.
    #                            16 MB x 2 ranks x 23 slots = 736 MB pinned -- Kaggle's /dev/shm is 14 GB.
    #   w1  one rank         -> the shape at ONE rank with the same per-rank batch and no exchange at
    #                            all: the floor a 2-rank step time is measured against (2.963 ms /
    #                            2,07 kt/s on T4 at the default shape; 3,84 kt/s at world=2 = 1,85x).
    ovl=0, ovl_steps=40, ovl_ring="2,8,23@16",
    # mucut=1 adds leg 5e: `opt=muon` measured on two REAL cards. README §B closed the CORRECTNESS
    # half of that (align_cut never lets a matrix be cut) and left the throughput half open -- and the
    # reason it is still open is that the half nobody measured is the half that matters: the plain
    # ZeRO-1 midpoint at the deployed shape sits outside every Muon matrix (emb+head are the tail of
    # the checkpoint order and Muon does not take them), so align_cut never fires and rank 0 inherits
    # ALL 72 Newton-Schulz. `zero_cut=ns` moves the cut to the matrix boundary that balances that
    # ARITHMETIC instead of the bytes, and pays for it in bytes. Six arms, so the answer is a ratio
    # measured on ONE card pair: w1m/x0m/xns for the muon cut, xno for the SAME cut with the pipeline
    # on (nobody has run overlap=1 against a lopsided half), x0a/w1a for adamw as the control.
    mucut=0, mucut_steps=40,
    # pinab=1 adds leg 5f: `pin_h2d=0|1` -- the same ids and CE targets over the wire two ways: one
    # blocking pageable cudaMemcpy per micro-batch, or a pinned ring + cudaMemcpyAsync. The answer,
    # now measured on both machines (runs/local-h2dpin-3060.log, runs/kaggle-h2dpin-t4.log): the two
    # run the SAME step everywhere. On the 3060 `data` went 197,8 -> 0,6 ms host while `fwd` host went
    # 386 -> 586 against a `fwd` gpu of 388 -> 386 (the step 1556,6 -> 1565,2 ms); on 2x T4 `data`
    # 320,7 -> 0,4 with `fwd` host 634,9 -> 955,2 against a `fwd` gpu of 634,8 -> 634,0, and the step
    # got 0,7 % LONGER (2850,7 -> 2869,8 ms, 4,33 -> 4,20 kt/s). The hope that T4 would differ came
    # from a gpu column that had lost two of its three micro-batch windows -- the pre-`[slots]` bug,
    # which this leg's own binary no longer has: its gpu columns are 100,0 % of the step in every
    # window of both arms. The wait is the queue draining before the 4-byte loss readback, and a
    # column relabel is all this knob does. It stays in the CFG because it is how that was measured.
    pinab=0, pinab_steps=40,
    # dpres=1 adds leg 5d: `world=2` + `save_every` + `resume`, which no leg above ever combines
    # (leg 5 is one session, legs 5b/5c pass save_every=0). The pair `ckpt_last.pt` + `.r{0,1}.swod`
    # has therefore only ever been written on ONE shared card. dpres_split is where the session is
    # cut; dpres_steps is the absolute step both the reference and the resumed arm have to reach.
    dpres=0, dpres_steps=30, dpres_split=12,
    # resume_leg=1 adds leg 5g: take the checkpoint a FINISHED session left behind (mounted read-only
    # via --kernel-source) and walk ITS cosine to the end -- the cheapest way to answer "did the
    # truncated tail cost the quality run its two misses" (runs/kaggle-muon-qual-t4.log): only the steps
    # the first session did not eat, on the card pair that produced them. resume_steps=0 derives the
    # count from the checkpoint's own token counter. `exit_tokens` has to be the PLAN's horizon:
    # deriving it from this leg's steps would start a second cosine and the lr column would no longer
    # be the continuation of the first session's, which is the one thing the leg is measuring.
    resume_leg=0, resume_steps=0,
    train_micro_bsz=2, train_ctx_len=1024, train_accum=3, train_grad_ckpt=1,
    train_steps=120, save_every=0, lr_init=6e-4, lr_final=6e-5, warmup_steps=267,
    # train_opt=muon puts the whole 4B-7B question to the two-card case: does splitting the
    # Newton-Schulz matrices across ranks pay for the 15 fp32 GEMMs it moves off each card?
    # train_zero_cut is leg 5's cut point ("" = the element midpoint the engine defaults to). It has
    # to be reachable in a LONG run because a long run is the first thing that uses the deployed cut:
    # at this shape the whole midpoint falls outside every Muon matrix, so the plain cut leaves rank 0
    # all 72 Newton-Schulz, and `ns` was worth +8,7 % without the pipeline and +2,6 % with it
    # (runs/kaggle-muon-dp-t4.log, runs/kaggle-h2dpin-t4.log leg 5e). A quality number written at the
    # wrong cut measures the wrong model.
    train_opt="adamw", train_zero_cut="", muon_lr=30, phases=0,
    # exit_tokens is the LR schedule's finish line, and the schedule is keyed to TOKENS -- so a horizon
    # longer than the run does not "anneal slowly", it cuts the anneal short and prints nothing about
    # it. Baking 144953856 into leg 5 while train_steps=8800 ate 108134400 is exactly how the quality
    # run shipped at lr 1,42e-04 = 2,36x lr_final (runs/kaggle-muon-qual-t4.log), on the two questions
    # a complete cosine is known to fix. 0 now means "leg 5 derives the horizon from its own
    # train_steps"; set it explicitly only to plan a multi-session run (the engine keeps an explicit
    # horizon across a resume, which is what keeps the sessions on ONE cosine).
    # The measurement legs (probe/ovl/mucut/pinab) pass this value verbatim and that is correct: at 40
    # -60 steps they never finish the 267-step warmup, so they are PREFIXES of a plan, and a prefix has
    # no cosine to cut. Their lr column is the ramp, not lr_init -- the engine now prints which it is.
    exit_tokens=0, eval_limit=60, eval_gpu=1,
    # vocab_map: 2.1's `compact` renumbering (65536 -> 221) for every leg that reads the corpus.
    # "" keeps the ids as stored and keeps `vocab_size=` in the model line; anything else names a map and
    # the map then SETS V, so model_args() drops vocab_size= (the engine refuses a vocab_size a map
    # contradicts). "auto" takes the copy the blob carries (WORK/eval/data_pkg/vocab_map.npz, 3,6 KB) or
    # one mounted beside the corpus; a path names that file. The reason this is a CFG knob and not a
    # per-leg argument: emb+head are 2*V*C = 52,7 % of the deployed model, so V decides which model a
    # run measured, and a T4 session recorded as V221 that silently trained at 65536 cannot be told
    # apart afterwards by looking at the loss.
    vocab_map="",
    # hf_token: the corpus route for a Kaggle account that is NOT the dataset owner. Kaggle will not let
    # another account attach a private dataset, and account 3 (`vutuong123`) cannot create one either --
    # HTTP 403 on datasets.get/datasets.create (2.1 RUNS.md §17.2: needs phone verification). So the
    # corpus comes off the Hub instead: `tritueviet/sow-math` is private (HEAD with a token = 200,
    # without = 401) and carries the same 291 MB `.bin` the dataset holds. The token is a SECRET: it is
    # baked into the pushed kernel source (a private kernel) and _cfg_public() keeps it out of the run
    # log, because that log is downloaded and committed into runs/ as the evidence of the session.
    hf_token="", hf_repo="tritueviet/sow-math", hf_file="data_pkg/math_add8m.bin",
)

TEMPLATE = r'''#!/usr/bin/env python3
########################################################################################################
# GENERATED by 2.2/sow-math/scripts/kaggle_push.py -- do not edit by hand; the repo tree is the truth.
# sow-math 2.2 (native C/C++/CUDA engine) on Kaggle's 2x Tesla T4: build sm_75, run the unit gates,
# measure the throughput matrix that README.md could only project from a 3060, train a short run, then
# hand the weights to 2.1's evaluator on the SECOND card.
########################################################################################################
import base64, glob, gzip, io, json, os, re, shlex, subprocess, sys, tarfile, time

CFG = @@CFG@@

# SOW22_WORK lets the exact same kernel be rehearsed on a dev box before spending GPU quota.
WORK = os.environ.get("SOW22_WORK", "/kaggle/working/sow22")
BENCH_DIR = os.path.join(WORK, "bench")
BLOB = @@BLOB@@

# tag, micro_bsz, ctx_len, accum, grad_ckpt -- the arms README projects; token/mb = bsz*ctx.
BENCH = [
    ("512tok 1x512  ckpt1",   1,  512, 1, 1),
    ("1024tok 2x512  ckpt1",  2,  512, 1, 1),
    ("2048tok 2x1024 ckpt1",  2, 1024, 1, 1),
    ("2048tok 4x512  ckpt1",  4,  512, 1, 1),
    ("4096tok 2x2048 ckpt1",  2, 2048, 1, 1),
    ("6144tok 2x1024 accum3", 2, 1024, 3, 1),
    ("512tok 1x512  ckpt0",   1,  512, 1, 0),
    ("1024tok 2x512  ckpt0",  2,  512, 1, 0),
    ("2048tok 2x1024 ckpt0",  2, 1024, 1, 0),
]


def stamp():
    return time.strftime("%H:%M:%S")


def sh(cmd, cwd=WORK, env=None, check=True):
    print(f"[{stamp()}] $ {cmd}", flush=True)
    e = dict(os.environ)
    e.update(env or {})
    rc = subprocess.run(cmd, shell=True, cwd=cwd, env=e).returncode
    if check and rc:
        sys.exit(f"[fail] rc={rc}: {cmd}")
    return rc


def cap(cmd, cwd=WORK, env=None):
    """Run and return (rc, output) -- the bench arms may legitimately die (an OOM is a measurement)."""
    print(f"[{stamp()}] $ {cmd}", flush=True)
    e = dict(os.environ)
    e.update(env or {})
    p = subprocess.run(cmd, shell=True, cwd=cwd, env=e, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, text=True)
    sys.stdout.write(p.stdout)
    sys.stdout.flush()
    return p.returncode, p.stdout


def phase_blocks(lines):
    """The LAST [phase] report of EACH rank, whole. A report is four lines (the table, `accounted`,
    `barrier`, `counter wait`) and the two ranks write their blocks into one stdout NOT adjacent to
    the other's, so the cut has to walk back to the start of the block: a report sliced in half loses
    the `exchange+norm host time` number that the counter wait is read against, and that pairing is
    the whole point of a leg that prints phase tables."""
    keep, got = [], False
    for pfx in ("[phase]", "[phase r1]"):
        idx = [i for i, l in enumerate(lines) if l.startswith(pfx)]
        if not idx:
            continue
        s = idx[-1]
        while s > 0 and lines[s - 1].startswith(pfx):
            s -= 1
        keep += lines[s:idx[-1] + 1]
        got = True
    return keep, got


def model_args():
    # Under a map the engine sets V from the map and REFUSES a vocab_size it contradicts, so the
    # vocab_size= column has to go rather than be overruled quietly -- and the map belongs on every
    # command line for the same reason: it is part of the shape, not an I/O detail.
    vmap = find_vocab_map()
    if vmap:
        return (f"n_layer={CFG['n_layer']} n_embd={CFG['n_embd']} vocab_map={shlex.quote(vmap)} "
                f"chunk_len={CFG['chunk_len']} head_size={CFG['head_size']} "
                f"ce_chunk={CFG['ce_chunk']} seed={CFG['seed']}")
    return (f"n_layer={CFG['n_layer']} n_embd={CFG['n_embd']} vocab_size={CFG['vocab_size']} "
            f"chunk_len={CFG['chunk_len']} head_size={CFG['head_size']} "
            f"ce_chunk={CFG['ce_chunk']} seed={CFG['seed']}")


def plan_tokens(steps, world):
    """The tokens a run of `steps` consumes at the CFG's shape. lr_at() is keyed to GLOBAL tokens --
    micro x ctx x accum x world per step (the same product the engine prints as `tok/step`) -- so this
    is the horizon a single-process plan must hand it for the cosine to end on the last step."""
    return int(steps) * int(CFG["train_micro_bsz"]) * int(CFG["train_ctx_len"]) \
        * int(CFG["train_accum"]) * int(world)


def materialise():
    os.makedirs(WORK, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(gzip.decompress(base64.b64decode(BLOB))), mode="r") as tar:
        try:
            tar.extractall(WORK, filter="data")
        except TypeError:
            tar.extractall(WORK)
    n = sum(len(fs) for _r, _d, fs in os.walk(WORK))
    print(f"[setup] {n} files under {WORK}", flush=True)


_DATA = None             # the corpus path, once resolved (see find_data)


def find_data():
    # Resolved once and remembered: the not-found branch prints the mount, and a second asker
    # (find_vocab_map, checking that a mapped run really has a corpus) must not bill that listing again.
    global _DATA
    if _DATA is not None:
        return _DATA
    _DATA = _find_data()
    return _DATA


def mounted_corpus():
    """Every way the corpus is reachable WITHOUT the network: an explicit `data=`, then a mount. Silent
    by design -- the HF route has to ask this BEFORE anything prints a verdict about what the run will
    train on, and `[data] -> synthetic tokens` followed three lines later by a 291 MB fetch is a log
    that contradicts itself."""
    p = CFG.get("data") or ""
    if p and os.path.exists(p):
        return p
    hits = sorted(glob.glob("/kaggle/input/**/math_add8m.bin", recursive=True))
    return hits[0] if hits else ""


def _find_data():
    p = mounted_corpus()
    if p:
        return p
    print("[data] math_add8m.bin not under /kaggle/input. What IS there:", flush=True)
    n = 0
    for root, _dirs, files in os.walk("/kaggle/input"):
        for fn in files:
            print("   ", os.path.join(root, fn), flush=True)
            n += 1
            if n >= 40:
                break
        if n >= 40:
            break
    print("[data] -> synthetic tokens (plumbing/latency only)", flush=True)
    return ""


_VMAP = ["unset"]        # find_vocab_map() resolves once; model_args() asks on every command line


def find_vocab_map():
    """The `compact` map in effect, or "" for none (see the CFG note for why this is a CFG key).

    "auto" prefers the copy the blob carries -- that file is 2.1's deployed artifact, the one the
    quality runs are recorded against, and a map found under /kaggle/input is whatever whoever mounted
    it last built. The engine prints the identity (mode/sha1/V) for each run either way; what this
    function has to guarantee is that a run asked for a map AND GOT ONE, because a V=65536 session
    logged as V221 is not tellable afterwards.

    Refusing here rather than at the first leg: with `vocab_map=` set and no corpus the engine dies on
    every `data=` run (a map over synthetic ids is meaningless), and the legs that follow a plan run
    are worth hours.
    """
    if _VMAP[0] == "unset":
        spec = str(CFG.get("vocab_map") or "")
        if not spec:
            _VMAP[0] = ""
        else:
            bundled = os.path.join(WORK, "data_pkg", "vocab_map.npz")
            if spec in ("auto", "1"):
                hits = sorted(glob.glob("/kaggle/input/**/vocab_map.npz", recursive=True))
                _VMAP[0] = bundled if os.path.isfile(bundled) else (hits[0] if hits else "")
                if not _VMAP[0]:
                    sys.exit(f"[vocab] vocab_map=auto: the blob did not carry {bundled} and no "
                             f"vocab_map.npz is mounted under /kaggle/input")
            elif os.path.exists(spec):
                _VMAP[0] = spec
            else:
                sys.exit(f"[vocab] vocab_map={spec!r}: no such file (the engine would refuse the same "
                         f"way; saying it here costs no build time)")
            if not find_data():
                sys.exit(f"[vocab] vocab_map is set but there is no corpus (see [data] above): the map "
                         f"renumbers ids that synthetic tokens do not have, so every data= leg would"
                         f" die at the guard. Run this CFG with vocab_map=\"\".")
            import hashlib
            print(f"[vocab] map {_VMAP[0]} sha1="
                  f"{hashlib.sha1(open(_VMAP[0], 'rb').read()).hexdigest()} -- the engine sets V from"
                  f" it and drops vocab_size= from every model line", flush=True)
    return _VMAP[0]


def sowc2pt(src, dst):
    # A mapped checkpoint needs its map beside the .pth (sowc2pt.py refuses without it). The blob's own
    # copy is only right for the map the blob carried; a session that trained through a mounted one
    # writes its identity into <ckpt>.vmap, which the converter reads and sha1-checks on its own.
    vmap = find_vocab_map()
    arg = f" --vocab-map {shlex.quote(vmap)}" if vmap and os.path.exists(vmap) else ""
    sh(f"python3 tools/sowc2pt.py {shlex.quote(src)} {shlex.quote(dst)}{arg}")


def sowc_header(path):
    """(step, tokens) out of a SOWC header -- "SOWC" | i32 ver | i64 step | i64 tokens. The resume leg
    needs the TOKEN counter, because the LR schedule is keyed to tokens: the number of steps left is
    (horizon - tokens)/global-tokens-per-step, not something a second process can guess."""
    import struct
    with open(path, "rb") as f:
        if f.read(4) != b"SOWC":
            sys.exit(f"[resume] {path}: not a SOWC checkpoint")
        _ver, step, toks = struct.unpack("<iqq", f.read(20))
    return int(step), int(toks)


def find_checkpoint():
    """A checkpoint a FINISHED session left behind, mounted read-only under /kaggle/input by
    --kernel-source. world=2 resumes from a FAMILY, not a file: `.r{0,1}.swod` hold the two AdamW
    shards and, at opt=muon, `.mub.r{0,1}` hold the two Newton-Schulz buffer sets. `resume=` takes only
    the base path, so a missing sibling means one rank restarts its optimizer from zero while the loss
    curve still looks alive -- refuse here, in the log, instead of explaining that 3 h later."""
    p = f"{CFG['out_dir']}/ckpt_last.pt"
    if not os.path.exists(p):
        hits = sorted(glob.glob("/kaggle/input/**/ckpt_last.pt", recursive=True))
        if not hits:
            sys.exit("[resume] no ckpt_last.pt in out_dir and none mounted under /kaggle/input -- "
                     "attach the training kernel with --kernel-source owner/slug")
        p = hits[0]
    need = [f"{p}.r0.swod", f"{p}.r1.swod"]
    if CFG["train_opt"] == "muon":
        need += [f"{p}.mub.r0", f"{p}.mub.r1"]
    # A mapped session's identity lives BESIDE the checkpoint, not in it: cfg8 stores V and nothing about
    # which ids meant what, so with the record gone the engine refuses the resume at rc=2 -- after the
    # build, after the mount hunt, hours into a session whose whole point was the continuation.
    if str(CFG.get("vocab_map") or ""):
        need.append(f"{p}.vmap")
    print(f"[resume] checkpoint {p}", flush=True)
    missing = []
    for n in need:
        if not os.path.exists(n):
            missing.append(n)
        print(f"[resume]   {os.path.basename(n):16} {'present' if n not in missing else 'MISSING'}",
              flush=True)
    if missing:
        sys.exit(f"[resume] refusing to resume half a DP state: {os.path.basename(missing[0])} is not "
                 f"next to {p}")
    return p


def find_weights():
    """Path to a .pth the evaluator can read: this run's checkpoint, or one mounted from an
    attached kernel output (`kg.py push --kernel-source owner/slug`) -- a script kernel cannot read
    its own previous run, so the second option is how a scoring-only kernel gets the weights."""
    pth = f"{CFG['out_dir']}/sow-2.2.pth"
    pt = f"{CFG['out_dir']}/sow-final.pt"
    if os.path.exists(pth):
        return pth
    if os.path.exists(pt):
        sowc2pt(pt, pth)
        return pth
    for pat in ("sow-2.2.pth", "sow-final.pt", "ckpt_last.pt"):
        hits = sorted(glob.glob(f"/kaggle/input/**/{pat}", recursive=True))
        if hits:
            src = hits[0]
            print(f"[eval] weights mounted from a previous run: {src}", flush=True)
            if src.endswith(".pth"):
                return src
            out = "/kaggle/working/sow-2.2.pth"
            sowc2pt(src, out)
            return out
    return ""


_SECRET_KEYS = ("hf_token",)


def _cfg_public():
    """CFG as it may be printed. Leg 0 of every session writes `[cfg]` into the run log, and that log is
    downloaded and archived in `runs/` -- a token that rides along with it is a credential published to
    everyone who ever reads the measurement. The engine never sees this value either way: it only ever
    appears in the argv of `huggingface_hub`, not in any `sow_train` command line."""
    out = dict(CFG)
    for k in _SECRET_KEYS:
        if out.get(k):
            out[k] = f"<{len(str(out[k]))} chars, not printed>"
    return out


def hf_fetch():
    """The corpus, straight off the Hub, for a runner that has no dataset mount (see the CFG note).
    `hf_hub_download` returns its cache path, so nothing is copied -- and nothing is written into
    /kaggle/working, which is the directory that gets downloaded back to the dev box afterwards."""
    os.environ["HF_TOKEN"] = str(CFG["hf_token"])       # read by hf_hub_download; never echoed
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        print("[data] huggingface_hub missing -> pip install", flush=True)
        sh(f"{sys.executable} -m pip install -q huggingface_hub")
        from huggingface_hub import hf_hub_download
    print(f"[data] no corpus mounted: fetching {CFG['hf_repo']} : {CFG['hf_file']} from the Hub ...",
          flush=True)
    path = hf_hub_download(repo_id=CFG["hf_repo"], filename=CFG["hf_file"], repo_type="dataset")
    print(f"[data] {path} ({os.path.getsize(path):,} B)", flush=True)
    return path


def main():
    global _DATA
    t_start = time.time()
    print(f"[cfg] {json.dumps(_cfg_public(), sort_keys=True)}", flush=True)
    materialise()
    # A mounted corpus wins over the Hub route: the blob's map is 2.1's deployed artifact, and a runner
    # that attached the dataset has no reason to pull 291 MB off the network.
    if CFG.get("hf_token") and not mounted_corpus():
        CFG["data"] = hf_fetch()
        _DATA = CFG["data"]        # find_data() caches its answer; the map guard asks it right after

    print("\n########## 0. the card ##########", flush=True)
    sh("nvcc --version | tail -2")
    sh("nvidia-smi -L")
    sh("nvidia-smi --query-gpu=index,name,memory.total --format=csv")
    # The host side of world=2: how many CPUs do two ranks share while pushing 1.53 GB/rank/step
    # through pinned staging, and how big is /dev/shm. Without these three lines the DP step-time
    # gap in runs/kaggle-dp1-t4x2.log stays unattributed forever.
    sh("nproc; grep -c ^processor /proc/cpuinfo")
    sh("free -g | head -2")
    sh("df -h /dev/shm | tail -1")

    print("\n########## 1. build for sm_75 ##########", flush=True)
    sh(f"make SM={CFG['sm']} -j2 all")
    # `all` is gradcheck + the trainer; the vocab gate asks for a THIRD binary and skips quietly
    # without it. Leg 3c therefore printed "build/vocab_check missing" and did nothing on every
    # Kaggle session until this line existed -- the gate that has never been submitted is the gate
    # nothing built.
    sh(f"make SM={CFG['sm']} -j2 vocab_check")
    rc, out = cap("cuobjdump -lelf build/sow_train")
    sass = sorted(set(re.findall(r"sm_\d+", out)))
    print(f"[build] SASS arches present: {sass}", flush=True)
    if f"sm_{CFG['sm']}" not in sass:
        sys.exit("[build] no sm_75 SASS -- the card would JIT PTX at start-up")

    data = find_data()
    darg = f"data={shlex.quote(data)} " if data else ""

    print("\n########## 2. VRAM budget the engine is asking for ##########", flush=True)
    # {darg} here is not decoration: a mapped run HAS to name the corpus, because the engine checks the
    # map's `corpus_tokens` against the file it is about to renumber and rc=2 without one. Leg 2 without
    # it died on the first rehearsal of a V221 session -- the plan numbers are also the ones §D quotes.
    sh(f"./build/sow_train plan=1 {model_args()} {darg}ctx_len={CFG['train_ctx_len']} "
       f"micro_bsz={CFG['train_micro_bsz']} grad_ckpt={CFG['train_grad_ckpt']}")

    results = []
    if CFG["do_gradcheck"]:
        print("\n########## 3. unit gate ON T4 (finite difference, per kernel) ##########", flush=True)
        sh("./build/gradcheck", check=False)

    if CFG["do_ckpt_equiv"]:
        print("\n########## 3b. checkpoint/resume equivalence gate ON T4 ##########", flush=True)
        sh("python3 tests/ckpt_equiv.py", check=False)

    if CFG["do_vocab_map"]:
        # Gate 13, on the hardware the run trains on. The decoder half ([parse]) is pure host code and
        # would give the same answer anywhere; the half that needs a card is [remap] (the ids two paths
        # feed the model, byte for byte) and [v221] (10 real steps at the deployed shape, V=221). It
        # SKIPS with exit 0 when the corpus is not mounted, so a kernel without --dataset passes by not
        # claiming anything rather than by inventing a map to test the decoder against.
        print("\n########## 3c. vocab_map gate ON T4 (reader, remap, resume guard) ##########", flush=True)
        env = ""
        if data:
            env = (f"SOW_CORPUS={shlex.quote(data)} "
                   f"SOW_VMAP={shlex.quote(os.path.join(WORK, 'data_pkg', 'vocab_map.npz'))} ")
        sh(f"{env}python3 tests/vocab_map.py", check=False)

    if CFG["do_dpcheck"]:
        # The transport (shared memory + pinned staging + spin barriers) is the one part of the
        # engine that cannot be exercised on a single card: on Kaggle the two ranks really do own
        # two GPUs, and this gate says the 2-rank trajectory equals the 1-rank one on that hardware.
        # A tiny shape, so it costs seconds -- and it runs BEFORE anything worth hours.
        print("\n########## 3d. data-parallel equivalence gate ON T4 (world=2 vs world=1) ##########",
              flush=True)
        tiny = ("n_layer=2 n_embd=128 vocab_size=1024 chunk_len=16 head_size=64 ce_chunk=512 "
                "ctx_len=64 micro_bsz=1 accum=1 seed=7 dpcheck=1 steps=1")
        for d in ("dp_ref", "dp_ref2"):
            sh(f"./build/sow_train {tiny} world=1 out_dir={WORK}/{d}")
        # Both exchange modes, against the same reference: overlap=0 is the lockstep path the runs so
        # far used, overlap=1 is the pipelined one. On two real cards the pipeline gets to release a
        # window in the middle of a block's backward, which is the case the local gate can only
        # approximate -- and a wrong ring index shows up here as a gradient that is somebody else's.
        # Each mode runs TWICE: `--dp2` is the DP path's OWN floor, and pointing it at the same
        # directory would measure a difference of exactly zero and dress that up as a tolerance.
        for d, extra in (("dp_2rank", ""), ("dp_ovl", "overlap=1 win_mb=1 ring=4")):
            for s in ("", "b"):
                sh(f"./build/sow_train {tiny} world=2 {extra} out_dir={WORK}/{d}{s}")
            sh(f"python3 scripts/dpcheck.py {WORK}/dp_ref {WORK}/{d} --noise {WORK}/dp_ref2 "
               f"--dp2 {WORK}/{d}b")
        # The same question for the CUT, which is the half of README §B the two cards have never seen.
        # `zero_cut=ns` moves the one ZeRO-1 boundary to the matrix edge that halves the Newton-Schulz
        # arithmetic; every arm above runs the default midpoint, so the only evidence for `ns` has
        # been the dev-box `[cut]` gate and `x0m`/`xns` agreeing to the fourth digit at step 10 of
        # one log. Grads are dumped after the reduce and BEFORE the clip, so a moved cut is not
        # allowed to change them; weights only match a reference that ran the same OPTIMIZER, so the
        # muon arms get their own world=1 pair. Read the `[ddp] zero_cut=ns: cut at ...` line of the
        # run below: an arm that quietly kept the midpoint would be green and prove nothing.
        mu = tiny + " opt=muon"
        for d, extra in (("dp_mref", "world=1 "), ("dp_mrefb", "world=1 "),
                         ("dp_mns", "world=2 zero_cut=ns "), ("dp_mnsb", "world=2 zero_cut=ns ")):
            sh(f"./build/sow_train {mu} {extra}out_dir={WORK}/{d}")
        sh(f"python3 scripts/dpcheck.py {WORK}/dp_mref {WORK}/dp_mns --noise {WORK}/dp_mrefb "
           f"--dp2 {WORK}/dp_mnsb")

    if CFG["do_bench"]:
        print("\n########## 4. throughput matrix (this is what README could only project) ##########",
              flush=True)
        for tag, bsz, ctx, accum, ckpt in BENCH:
            cmd = (f"./build/sow_train {model_args()} ctx_len={ctx} micro_bsz={bsz} accum={accum} "
                   f"grad_ckpt={ckpt} {darg}out_dir={BENCH_DIR} "
                   f"bench=1 bench_warm={CFG['bench_warm']} steps={CFG['bench_steps']}")
            rc, out = cap(cmd)
            line = next((l for l in out.splitlines() if l.startswith("[bench]")),
                        next((l for l in out.splitlines() if "OOM" in l or "invalid" in l),
                             f"rc={rc} (no bench line)"))
            results.append((tag, ckpt, line.strip()))
            print(f"### {tag} -> {line.strip()}\n", flush=True)
        # every bench arm ends by writing sow-final.pt (764 MB) into the same reused dir; the
        # numbers are what we came for, and /kaggle/working is what kg.py output downloads.
        sh(f"rm -rf {BENCH_DIR}")

    if CFG["do_train"]:
        w = int(CFG["world"])
        shm = f"shm_mb={CFG['shm_mb']} " if int(CFG["shm_mb"]) > 0 else ""
        warm = f"data_warm={CFG['data_warm']} " if int(CFG["data_warm"]) > 0 else ""
        zc = f"zero_cut={CFG['train_zero_cut']} " if CFG["train_zero_cut"] else ""
        # 0 in the CFG means this run IS the plan, so its cosine has to end on this run's last step.
        exit_tok = int(CFG["exit_tokens"]) or plan_tokens(CFG["train_steps"], w)
        print(f"\n########## 5. short real training run ({'both T4, world=2' if w > 1 else 'one T4'}) ##########",
              flush=True)
        sh(f"./build/sow_train {model_args()} ctx_len={CFG['train_ctx_len']} "
           f"micro_bsz={CFG['train_micro_bsz']} accum={CFG['train_accum']} "
           f"grad_ckpt={CFG['train_grad_ckpt']} {shm}{warm}{zc}{'world=2 ' if w > 1 else ''}"
           f"opt={CFG['train_opt']} muon_lr={CFG['muon_lr']} "
           f"{'phases=1 ' if CFG['phases'] else ''}"
           f"{darg}out_dir={CFG['out_dir']} "
           f"steps={CFG['train_steps']} save_every={CFG['save_every']} log_every=10 "
           f"lr_init={CFG['lr_init']} lr_final={CFG['lr_final']} warmup_steps={CFG['warmup_steps']} "
           f"exit_tokens={exit_tok}")
        sh(f"tail -3 {CFG['out_dir']}/train_log.csv; ls -l {CFG['out_dir']}")

    if CFG["resume_leg"]:
        # Leg 5g: finish the cosine the mounted session could not reach. This IS the multi-session case
        # the engine's [lr] line calls legitimate -- an explicit horizon beyond this process's travel --
        # so the number is never derived from `steps` here, unlike leg 5.
        w = int(CFG["world"])
        if w <= 1:
            sys.exit("[resume] leg 5g resumes a world=2 DP family (the side-cars are per rank): pass "
                     "--set world=2")
        horizon = int(CFG["exit_tokens"])
        if horizon <= 0:
            sys.exit("[resume] exit_tokens must name the PLAN's horizon (the first session was handed "
                     "144953856). 0 means 'derive from my own steps' and that would start a SECOND "
                     "cosine here instead of finishing the first one")
        ck = find_checkpoint()
        step0, toks0 = sowc_header(ck)
        tok_step = plan_tokens(1, w)
        if toks0 >= horizon:
            sys.exit(f"[resume] {ck} already consumed {toks0} tokens >= exit_tokens={horizon}: that "
                     "plan is done, there is no cosine left to finish")
        steps = int(CFG["resume_steps"]) or -(-(horizon - toks0) // tok_step)   # ceil
        if steps <= 0:
            sys.exit(f"[resume] derived {steps} steps from ({horizon}-{toks0})/{tok_step}")
        shm = f"shm_mb={CFG['shm_mb']} " if int(CFG['shm_mb']) > 0 else ""
        warm = f"data_warm={CFG['data_warm']} " if int(CFG['data_warm']) > 0 else ""
        zc = f"zero_cut={CFG['train_zero_cut']} " if CFG["train_zero_cut"] else ""
        print(f"\n########## 5g. resume step {step0} ({toks0:,} tokens) and run {steps} steps to "
              f"exit_tokens={horizon:,} on {'both T4' if w > 1 else 'one T4'} ##########", flush=True)
        # The mounted family is ~2 GB read-only and this leg writes its own sow-final.pt; the df line
        # is what tells a disk-full death from a real failure when someone reads this log in a month.
        sh("df -h /kaggle/input /kaggle/working | tail -3")
        sh(f"./build/sow_train {model_args()} ctx_len={CFG['train_ctx_len']} "
           f"micro_bsz={CFG['train_micro_bsz']} accum={CFG['train_accum']} "
           f"grad_ckpt={CFG['train_grad_ckpt']} {shm}{warm}{zc}{darg}world=2 "
           f"opt={CFG['train_opt']} muon_lr={CFG['muon_lr']} "
           f"lr_init={CFG['lr_init']} lr_final={CFG['lr_final']} "
           f"warmup_steps={CFG['warmup_steps']} exit_tokens={horizon} "
           f"resume={shlex.quote(ck)} out_dir={CFG['out_dir']} "
           f"steps={steps} save_every={CFG['save_every']} log_every=10")
        sh(f"tail -3 {CFG['out_dir']}/train_log.csv; ls -l {CFG['out_dir']}")

    if CFG["probe"]:
        # Control arms for the phase table, at the same shape and the same world as leg 5.
        # runs/kaggle-phases-t4x2.log made `data` the biggest line in a T4 step (255-790 ms with
        # host==gpu: the card sits idle while the host works), and three stories fit that shape --
        # the dataset mount, the two ranks sharing 4 CPUs, or the exchange. Each arm kills one:
        #   syn  no corpus at all        -> if data collapses, the file was the cost
        #   pf   data_warm=1             -> one sequential prefault pass, no extra RAM
        #   ram  data_warm=2             -> the corpus lives in RAM, the mapping is gone
        #   w1   one rank                -> the floor `data` has to be measured against: this shape
        #        benches at 917 ms/step on ONE T4 with the same corpus on the same mount
        #        (runs/kaggle-t4x2-v2.log), and the phase table says fwd+bwd are already ~867 ms of
        #        GPU there -- so `data` at world=1 cannot be more than a few tens of ms. If the arm
        #        says otherwise, it is §Số đo that is wrong, not this comment.
        # RESULT of the first three (runs/kaggle-datawarm-t4.log, accum=3, 60 steps, world=2):
        #   leg5 2,99 kt/s   syn 4,25-4,51   pf 4,05-4,24   ram 4,16-4,27
        #   `data` host: 1.950 ms -> 311-320 ms. So the mount WAS the cost, and the ~320 ms that
        #   survives with no file at all is embed's blocking id upload (see [missing] in plan=1).
        #   Ordering trap: the arms share one page cache, so `ram` copied in 0,28 s only because `pf`
        #   had just read the whole corpus -- cold, warm=2 pays the same 139 s as warm=1, plus 291 MB
        #   of RAM. Run `ram` FIRST if the copy cost itself is the question.
        w = int(CFG["world"])
        shm = f"shm_mb={CFG['shm_mb']} " if int(CFG["shm_mb"]) > 0 else ""
        print("\n########## 5b. phase-table control arms ##########", flush=True)
        for tag, warm, d, one in (("syn", "", "", False), ("pf", "data_warm=1 ", darg, False),
                                  ("ram", "data_warm=2 ", darg, False), ("w1", "", darg, True)):
            od = f"{WORK}/probe_{tag}"
            sh(f"./build/sow_train {model_args()} ctx_len={CFG['train_ctx_len']} "
               f"micro_bsz={CFG['train_micro_bsz']} accum={CFG['train_accum']} "
               f"grad_ckpt={CFG['train_grad_ckpt']} {shm}{warm}{'' if one else ('world=2 ' if w > 1 else '')}"
               f"opt={CFG['train_opt']} muon_lr={CFG['muon_lr']} phases=1 "
               f"{d}out_dir={od} steps={CFG['probe_steps']} save_every=0 log_every=10 "
               f"lr_init={CFG['lr_init']} lr_final={CFG['lr_final']} "
               f"warmup_steps={CFG['warmup_steps']} exit_tokens={CFG['exit_tokens']}")

    if CFG["ovl"]:
        # The bucketed exchange on two REAL cards. What to read in the output:
        #   [phase] reduce/gather host ms and the `exchange+norm host time` line  -> the cost the
        #        pipeline is meant to move under backward;
        #   `N of M gradient window(s) per step left on a release point`          -> the structural
        #        claim: N>0 means a copy ran while the compute stream was still busy, and N==M means
        #        the ring was deep enough for every window of the step;
        #   `counter wait ... ms/step`                                            -> what is left after
        #        the hiding, i.e. the tail of the last window plus the peer being behind.
        # The last phase report of an arm is the one to compare: the first is warmup and includes the
        # cudaMalloc and the region's first touch.
        w = int(CFG["world"])
        shm = f"shm_mb={CFG['shm_mb']} " if int(CFG['shm_mb']) > 0 else ""
        warm = f"data_warm={CFG['data_warm']} " if int(CFG['data_warm']) > 0 else ""
        print("\n########## 5c. the bucketed exchange, arm by arm ##########", flush=True)
        arms = [("x0", "world=2 overlap=0 "),
                ("w1", "")]                      # one rank, no exchange: the floor
        # `ovl_ring` entries are `ring` or `ring@win_mb`: the budget, not the depth, is what caps how
        # many windows can leave early (see README "Exchange overlap"), so an arm that wants ring
        # windows in flight has to say what each window costs. "23@16" = 23 slots x 16 MB = 736 MB
        # pinned -- and 23 of 23 windows on a release point at 191 M params.
        for spec in str(CFG['ovl_ring']).split(","):
            spec = spec.strip()
            if not spec:
                continue
            ring, _, wmb = spec.partition("@")
            arms.append((f"x{spec.replace('@','w')}",
                         f"world=2 overlap=1 ring={ring} " + (f"win_mb={wmb} " if wmb else "")))
        if w <= 1:
            # No exchange to pipeline at world=1: every `overlap=1` arm would be the same arm run again.
            # Keep only the single-rank floor so the leg still says something true about time/step.
            print("[ovl] world=1 -> only the 'w1' arm runs (no cross-rank bytes to overlap)", flush=True)
            arms = [("w1", "")]
        for tag, extra in arms:
            od = f"{WORK}/ovl_{tag}"
            # `{darg}` is not decoration: a leg that measures the exchange without the corpus runs
            # the engine's synthetic sampler, and the printed `data` column then says "plumbing"
            # rather than what a real step pays. The first overlap run on T4 (28/10) omitted it.
            rc, out = cap(f"./build/sow_train {model_args()} ctx_len={CFG['train_ctx_len']} "
                          f"micro_bsz={CFG['train_micro_bsz']} accum={CFG['train_accum']} "
                          f"grad_ckpt={CFG['train_grad_ckpt']} {shm}{warm}{darg}{extra}"
                          f"opt={CFG['train_opt']} muon_lr={CFG['muon_lr']} phases=1 "
                          f"out_dir={od} steps={CFG['ovl_steps']} save_every=0 log_every=10 "
                          f"lr_init={CFG['lr_init']} lr_final={CFG['lr_final']} "
                          f"warmup_steps={CFG['warmup_steps']} exit_tokens={CFG['exit_tokens']}")
            lines = out.splitlines()
            keep = [l for l in lines if l.startswith(("[dp] overlap", "[ddp] rank 0"))]
            keep += phase_blocks(lines)[0]
            last = [l for l in lines if l.startswith("[step")]
            if last:
                keep.append(last[-1])
            if not phase_blocks(lines)[1]:
                # steps < log_every means no report was ever printed, and an arm that prints nothing
                # looks exactly like an arm that measured nothing.
                keep.append("[ovl] no [phase] report -- ovl_steps=%s is below log_every=10"
                            % CFG["ovl_steps"])
            print("\n===== arm %s (rc=%s) =====" % (tag, rc), flush=True)
            for l in keep:
                print("   " + l, flush=True)
        sh(f"rm -rf {WORK}/ovl_*")

    if CFG["mucut"]:
        # THE cell README §B leaves open: `opt=muon` at `world=2` on two REAL cards. Its correctness
        # half is gated (tests/muon_dp.py: align_cut never lets a matrix be cut, and a .mub written
        # under one cut is refused under another), and what has never been measured is the half that
        # decides whether the feature is worth anything: does sharing the Newton-Schulz ARITHMETIC
        # across two T4s pay for the bytes it moves?
        # The default cut is the element MIDPOINT -- a byte rule, mute about matrices. At the deployed
        # shape emb+head sit past it and Muon does not take them, so ALL 72 matrices land below the
        # cut: rank 0 pays the whole 15-GEMM cost and rank 1's `apply` is a no-op. Locally that reads
        # apply 312 ms GPU on rank 0 vs 17 ms on rank 1 -- world=2 buying nothing on the muon side.
        # `zero_cut=ns` moves the cut to the matrix boundary that halves min^2*max instead (36 of 72
        # matrices, 50.0% of the cost) and pays with a lopsided byte split: the two halves are 45,2 M
        # and 145,9 M params, so rank 0 pushes the LARGER half of every phase (145,876,992 elements
        # against 95,542,272 at the midpoint) and one phase grows from 23 to 35 window steps.
        # Whether the trade is net positive is a hardware question, so both muon arms run beside a
        # control pair on the SAME cards, shape, corpus and session:
        #   w1m  one rank, muon          -> the floor: nothing shared, no exchange
        #   x0m  world=2, midpoint       -> the engine's default, i.e. muon at world=1 PLUS an exchange
        #   xns  world=2, zero_cut=ns    -> NS halved, bytes lopsided
        #   x0a  world=2, adamw          -> the same shape without Muon: what the exchange alone costs
        #   w1a  one rank, adamw         -> ... and what one rank of it costs
        # Read the `apply` column per rank for the arithmetic split and the `reduce`/`gather` columns
        # for the price; `xns` beats `x0m` only if apply halves by MORE than gather+reduce grow.
        # `overlap=0` on x0m/xns on purpose, even though the engine default is now auto/ring=8: the
        # pipeline hides exchange time by choosing WHO waits, not by shrinking the total wait (leg 5c's
        # 23@16 arm found exactly that), and `zero_cut=ns` changes precisely who waits -- rank 0 pushes
        # a bigger half. Lockstep leaves the price raw in the `reduce`/`gather` columns, which is the
        # only way the x0m/xns diff is attributable. The shipped mode is the same for both arms and leg
        # 5c already measured what it buys (+1,5 % ring=2, +4,2 % ring=8 at 191 M params on T4).
        # `xno` is the cell that leaves lockstep: THE SAME CUT with the pipeline on. Nothing has ever
        # run `overlap=1` against a lopsided half (45,2 M vs 145,9 M, 35 window steps per phase rather
        # than 23), so nobody knows whether the release points stay correct when the two ranks' rings
        # are not the same size, nor what the mode buys on top of a cut that already moved the wait.
        # xno - xns is that answer with one variable changed.
        # `phases=1` because the whole point is WHICH line of the step moves. Each arm pins its own
        # `opt=`; CFG train_opt is not what is tested here.
        w = int(CFG["world"])
        shm = f"shm_mb={CFG['shm_mb']} " if int(CFG['shm_mb']) > 0 else ""
        warm = f"data_warm={CFG['data_warm']} " if int(CFG['data_warm']) > 0 else ""
        print("\n########## 5e. muon at world=2: who owns the Newton-Schulz ##########", flush=True)
        arms = [("w1m", "", "muon"), ("x0m", "world=2 overlap=0 ", "muon"),
                ("xns", "world=2 overlap=0 zero_cut=ns ", "muon"),
                ("xno", "world=2 overlap=1 ring=8 zero_cut=ns ", "muon"),
                ("x0a", "world=2 overlap=0 ", "adamw"), ("w1a", "", "adamw")]
        if w <= 1:
            print("[mucut] CFG world=1 -- the two-rank arms still fork (that IS the cell under test); "
                  "on a one-card box they share device 0 and the engine says so with its `!!` line",
                  flush=True)
        recap = []
        for tag, extra, opt in arms:
            od = f"{WORK}/mc_{tag}"
            mu = f"muon_lr={CFG['muon_lr']} " if opt == "muon" else ""
            rc, out = cap(f"./build/sow_train {model_args()} ctx_len={CFG['train_ctx_len']} "
                          f"micro_bsz={CFG['train_micro_bsz']} accum={CFG['train_accum']} "
                          f"grad_ckpt={CFG['train_grad_ckpt']} {shm}{warm}{darg}{extra}"
                          f"opt={opt} {mu}phases=1 "
                          f"out_dir={od} steps={CFG['mucut_steps']} save_every=0 log_every=10 "
                          f"lr_init={CFG['lr_init']} lr_final={CFG['lr_final']} "
                          f"warmup_steps={CFG['warmup_steps']} exit_tokens={CFG['exit_tokens']}")
            lines = out.splitlines()
            # Both ranks read the same argv and both print the plan, so keep the FIRST of each of
            # these lines; the per-rank phase table is kept whole by phase_blocks() instead.
            want, seen = ("[opt] Muon", "[dp] ZeRO-1", "[dp] world=2", "[ddp] zero_cut=ns",
                          "[ddp] rank 0"), set()
            keep = []
            for l in lines:
                if l.startswith(want):
                    if l in seen:
                        continue
                    seen.add(l)
                    keep.append(l)
            keep += phase_blocks(lines)[0]
            last = [l for l in lines if l.startswith("[step")]
            if last:
                keep.append(last[-1])
                recap.append((tag, last[-1]))
            if not phase_blocks(lines)[1]:
                keep.append("[mucut] no [phase] report -- mucut_steps=%s is below log_every=10"
                            % CFG["mucut_steps"])
            if rc != 0:
                keep.append("[mucut] rc=%s -- this arm did not finish; its numbers are not measurements" % rc)
            print("\n===== arm %s (rc=%s) =====" % (tag, rc), flush=True)
            for l in keep:
                print("   " + l, flush=True)
        # Six arms printing a table each is hard to compare by eye; the kt/s line is the one number
        # that answers the question, so repeat it next to the arm that produced it.
        print("\n===== 5e recap: last [step] of each arm =====", flush=True)
        for tag, l in recap:
            print("   %-4s %s" % (tag, l), flush=True)
        sh(f"rm -rf {WORK}/mc_*")

    if CFG["pinab"]:
        # The last `data`-phase question that is not the file. After `data_warm` paid for the mount,
        # ~285-320 ms of every world=2 step still sat in `data` with 0,1 ms of GPU work in it, and
        # the arm that had no corpus attached at all (`syn`) paid the same number -- so the wait
        # belongs to how the ids and CE targets are handed to the card, not to the dataset. They used
        # to cross by a blocking cudaMemcpy from pageable memory, which returns only once the DMA has
        # run and therefore waits for the whole queue ahead of it. `pin_h2d=1` sends them through a
        # pinned ring with cudaMemcpyAsync instead.
        # Locally that moved the column, not the step: `data` 197,8 -> 0,6 ms host while `fwd` host
        # went 386 -> 586 against a `fwd` gpu of 388 -> 386, i.e. the host simply waits at the NEXT
        # blocking sync of the micro-batch (the 4-byte loss readback) because the card never had a
        # gap to fill. The T4 pair read the same way once the column was fixed: `data` 320,7 -> 0,4,
        # `fwd` host 634,9 -> 955,2, `fwd` gpu 634,8 -> 634,0, step +0,7 %.
        # Two arms, same shape, same session, one flag -- the pair reads `data` for the mechanism and
        # kt/s for whether it paid:
        #   p0  pin_h2d=0   -> the blocking pageable copy (the path before this knob)
        #   p1  pin_h2d=1   -> the pinned ring + async copy (the engine default)
        # It paid nothing on either machine, which is how `plan=1` now states it. The readback is the
        # limiter, not the copy: the next leg, if that 4-byte D2H is worth chasing, is about losing
        # the per-step loss readback rather than about how the ids travel up.
        shm = f"shm_mb={CFG['shm_mb']} " if int(CFG['shm_mb']) > 0 else ""
        warm = f"data_warm={CFG['data_warm']} " if int(CFG['data_warm']) > 0 else ""
        print("\n########## 5f. pin_h2d: the copy vs the queue it waits on ##########", flush=True)
        recap = []
        for tag, extra in (("p0", "pin_h2d=0 "), ("p1", "pin_h2d=1 ")):
            od = f"{WORK}/h2_{tag}"
            rc, out = cap(f"./build/sow_train {model_args()} ctx_len={CFG['train_ctx_len']} "
                          f"micro_bsz={CFG['train_micro_bsz']} accum={CFG['train_accum']} "
                          f"grad_ckpt={CFG['train_grad_ckpt']} world=2 {shm}{warm}{darg}{extra}"
                          f"opt={CFG['train_opt']} phases=1 "
                          f"out_dir={od} steps={CFG['pinab_steps']} save_every=0 log_every=10 "
                          f"lr_init={CFG['lr_init']} lr_final={CFG['lr_final']} "
                          f"warmup_steps={CFG['warmup_steps']} exit_tokens={CFG['exit_tokens']}")
            lines = out.splitlines()
            keep = [l for l in lines
                    if l.startswith(("[h2d]", "[dp] world=2", "[dp] ZeRO-1", "[data] warm"))][:4]
            keep += phase_blocks(lines)[0]
            last = [l for l in lines if l.startswith("[step")]
            if last:
                keep.append(last[-1])
                recap.append((tag, last[-1]))
            if not phase_blocks(lines)[1]:
                keep.append("[pinab] no [phase] report -- pinab_steps=%s is below log_every=10"
                            % CFG["pinab_steps"])
            if rc != 0:
                keep.append("[pinab] rc=%s -- this arm did not finish; its numbers are not "
                            "measurements" % rc)
            print("\n===== arm %s (rc=%s) =====" % (tag, rc), flush=True)
            for l in keep:
                print("   " + l, flush=True)
        print("\n===== 5f recap: last [step] of each arm (read `data` above against these) =====",
              flush=True)
        for tag, l in recap:
            print("   %-4s %s" % (tag, l), flush=True)
        sh(f"rm -rf {WORK}/h2_*")

    if CFG["dpres"]:
        # The DP save/resume path on two REAL cards. No other leg combines `world=2` with
        # `save_every`: leg 5 is one uninterrupted session and legs 5b/5c pass `save_every=0`, so the
        # pair `ckpt_last.pt` + `.r{0,1}.swod` -- and the guard that makes the pair worth having
        # (`shard_step != step0` -> exit 2, see src/train.cu) -- have only ever been exercised on ONE
        # shared card (runs/local-dp-*.log, runs/local-dp-teardown-3060.log).
        # Three arms answer one question: is a session cut at step K and started again the same
        # trajectory as a session that was never cut?
        #   ref     steps=S, save_every=0                     -> the whole trajectory
        #   split   steps=K, save_every=K                     -> ckpt_last.pt + .r0.swod + .r1.swod
        #   resume  resume=<split>/ckpt_last.pt, steps=S-K    -> owes ref the loss at step S
        # `log_every=1` on purpose: the diff is the WHOLE trajectory, not one lucky endpoint. A
        # sampler that does not advance replays the first windows and a shard that is not read
        # brings Adam's moments back from zero -- both part the two series at step K+1, but in
        # opposite directions, and a single endpoint cannot tell those apart from float noise.
        # lr needs no help: lr_at() schedules on tokens_seen, which the checkpoint carries.
        # THE FOURTH ARM exists because the first submission of this leg (runs/kaggle-dpres-t4.log)
        # caught the instrument, not the code: it printed `max |dloss| = 0.0313` and `first step over
        # 2e-4: 18`, and BOTH ref and split had already left that threshold behind at step 5 -- before
        # any checkpoint existed. Two processes running the identical command do not produce the
        # identical trajectory at 191 M params on T4; that is the same fact dpcheck calls the
        # run-to-run floor (grads 1,192e-07 against a measured floor of 1,490e-07), never before
        # translated into loss. `ref2` measures it here in the unit this leg prints, so the resume's
        # cost is a RATIO against a floor instead of a distance from zero:
        #   ref2    identical to ref, different out_dir       -> the floor, over steps 1..S
        # and the shape of the answer is read off three numbers: pre-cut (ref vs split, 1..K) must sit
        # inside the floor, post-resume (K+1..S) is the resume's cost, and step K+1 alone is where a
        # lost state would JUMP rather than continue.
        # This leg always asks for two ranks -- that IS the thing under test -- so at CFG world=1 it
        # still forks rank 1, and on a one-card box it degrades to the plumbing test the local logs
        # are, with the engine's own `!!` line saying so.
        # SHAPE TRAP: `vocab_size` has to cover the corpus. Unmapped the engine reads the ids as stored
        # and this file reaches id 41693, so a rehearsal that lowers V to make the leg cheaper used to
        # train an embedding that gathered and SCATTERED outside its own table -- which shows up as a
        # huge gradient on an unrelated param and a session that "diverges" from itself. src/data.cu
        # now refuses such a file out loud, and there are two legitimate ways to be small: `vocab_map`
        # (the compact map sets V=221 for the REAL corpus, the deployed shape) or no `data=` at all —
        # `do_dpcheck`'s V=1024 shape is safe only because it runs on synthetic tokens.
        w = int(CFG["world"])
        shm = f"shm_mb={CFG['shm_mb']} " if int(CFG['shm_mb']) > 0 else ""
        warm = f"data_warm={CFG['data_warm']} " if int(CFG['data_warm']) > 0 else ""
        S, K = int(CFG["dpres_steps"]), int(CFG["dpres_split"])
        if K >= S:
            sys.exit(f"[dpres] dpres_split={K} must be < dpres_steps={S}: the resumed arm would have no steps left")
        print(f"\n########## 5d. world=2 save at step {K}, resume to step {S} "
              f"({'world=1 in cfg -> forced to 2 here' if w <= 1 else 'both T4'}) ##########", flush=True)
        base = (f"{model_args()} ctx_len={CFG['train_ctx_len']} "
                f"micro_bsz={CFG['train_micro_bsz']} accum={CFG['train_accum']} "
                f"grad_ckpt={CFG['train_grad_ckpt']} {shm}{warm}{darg}world=2 "
                f"opt={CFG['train_opt']} muon_lr={CFG['muon_lr']} "
                f"lr_init={CFG['lr_init']} lr_final={CFG['lr_final']} "
                # The horizon is the PLAN's (S steps), not any one arm's: ref runs S, split runs K and
                # resume runs S-K, and all three have to sit on one cosine for the parity check to say
                # anything. A shared explicit number is also the only legitimate way a run exceeds one
                # process's travel -- the engine labels it on the [lr] line.
                f"warmup_steps={CFG['warmup_steps']} "
                f"exit_tokens={int(CFG['exit_tokens']) or plan_tokens(S, 2)}")
        ref_od, sp_od, rs_od = (f"{WORK}/dpres_{t}" for t in ("ref", "split", "resume"))
        r2_od = f"{WORK}/dpres_ref2"
        rc_ref, out_ref = cap(f"./build/sow_train {base} out_dir={ref_od} "
                              f"steps={S} save_every=0 log_every=1")
        # Every arm ends by writing sow-final.pt (764 MB at the deployed shape) and the split arm
        # adds ckpt_last.pt plus two 764 MB shards: drop each arm's bytes as soon as its TEXT is in
        # hand, or the leg's own files are what fills /kaggle/working.
        sh(f"rm -rf {ref_od}")
        rc_r2, out_r2 = cap(f"./build/sow_train {base} out_dir={r2_od} "
                            f"steps={S} save_every=0 log_every=1")
        sh(f"rm -rf {r2_od}")
        rc_sp, out_sp = cap(f"./build/sow_train {base} out_dir={sp_od} "
                            f"steps={K} save_every={K} log_every=1")
        rc_rs, out_rs = cap(f"./build/sow_train {base} out_dir={rs_od} "
                            f"resume={shlex.quote(sp_od + '/ckpt_last.pt')} "
                            f"steps={S - K} save_every=0 log_every=1")

        def losses(out):
            d = {}
            for l in out.splitlines():
                m = re.match(r"\[step\s+(\d+)\] loss=([-+\d.eE]+)", l)
                if m:
                    d[int(m.group(1))] = float(m.group(2))
            return d

        def marks(out):
            keep = [l for l in out.splitlines() if l.startswith(
                ("[ckpt]", "[resume]", "[data] sampler", "[dp] overlap", "[ddp] rank 0",
                 "[dp] rank", "[train]", "[build]", "[fail]", "[dp] !!"))]
            last = [l for l in out.splitlines() if l.startswith("[step")]
            if last:
                keep.append(last[-1])
            return keep

        ref_l, sp_l, rs_l = losses(out_ref), losses(out_sp), losses(out_rs)
        r2_l = losses(out_r2)
        joined = dict(sp_l)
        joined.update(rs_l)                       # the two sessions, read as one trajectory
        both = sorted(set(ref_l) & set(joined))
        print("\n===== 5d: what each session wrote =====", flush=True)
        for tag, rc, out in (("ref", rc_ref, out_ref), ("ref2", rc_r2, out_r2),
                             ("split", rc_sp, out_sp), ("resume", rc_rs, out_rs)):
            print(f"\n----- arm {tag} (rc={rc}) -----", flush=True)
            for l in marks(out):
                print("   " + l, flush=True)
        print("\n----- the files the split arm left behind -----", flush=True)
        cap(f"ls -l {sp_od}")
        if not both:
            # Every arm died, or none reached a logged step -- say which, rather than printing a
            # diff over an empty set and looking like a pass.
            print("[dpres] NO comparable steps: ref has %d [step] lines, split %d, resume %d "
                  "(rc=%s/%s/%s)" % (len(ref_l), len(sp_l), len(rs_l), rc_ref, rc_sp, rc_rs), flush=True)
        else:
            floor_steps = sorted(set(ref_l) & set(r2_l))
            # The floor is the whole point of `ref2`: at the deployed shape two processes running the
            # SAME command part ways on their own (runs/kaggle-dpres-t4.log saw ±1e-4 from step 5 --
            # which is also the resolution the loss line is printed at), so "did the resume lose
            # something" only means something as a ratio against that measured spread.
            floor = max((abs(ref_l[s] - r2_l[s]) for s in floor_steps), default=float("nan"))
            pre = max((abs(joined[s] - ref_l[s]) for s in both if s <= K), default=0.0)
            post = max((abs(joined[s] - ref_l[s]) for s in both if s > K), default=0.0)
            jump = abs(joined[K + 1] - ref_l[K + 1]) if K + 1 in joined and K + 1 in ref_l else float("nan")
            print("[dpres] FLOOR ref vs ref2 (same command, 2 processes, %d steps): max |dloss| = %.6f"
                  % (len(floor_steps), floor), flush=True)
            print("[dpres] PRE-CUT ref vs split (1..%d): max |dloss| = %.6f  <- must sit inside the floor;"
                  " if it does not, the leg has no baseline to judge the resume by" % (K, pre), flush=True)
            print("[dpres] POST-RESUME ref vs split+resume (%d..%d): max |dloss| = %.6f = %s the floor"
                  % (K + 1, both[-1], post, ("%.1fx" % (post / floor)) if floor > 0 else "n/a"), flush=True)
            # One number carries more weight than the max: the FIRST resumed step. Every way the
            # restored state can be wrong (a shard not read -> moments back at zero; a sampler not
            # advanced -> the corpus replays) opens a step DISCONTINUITY exactly here. A `jump` at or
            # below the floor with a `post` that grows anyway is chaos, not lost state.
            print("[dpres] step %d (first after the cut): |dloss| = %.6f  <- a lost state JUMPS here;"
                  " growth after a clean K+1 is the trajectory amplifying fp32, not the resume"
                  % (K + 1, jump), flush=True)
            worst = max(both, key=lambda s: abs(joined[s] - ref_l[s]))
            print("[dpres] %d comparable steps (1..%d) | max |dloss| = %.6f at step %d "
                  "(ref %.4f vs split+resume %.4f) | step %d: ref %.4f vs %.4f"
                  % (len(both), both[-1], abs(joined[worst] - ref_l[worst]), worst,
                     ref_l[worst], joined[worst], both[-1], ref_l[both[-1]], joined[both[-1]]),
                  flush=True)
            # Which of the two failures it was, if any, is readable in where the series part:
            # a gap only from K+1 on is the resumed state; a gap that grows with the step number
            # after having been zero at K+1 is the replayed corpus (the windows repeat, the loss
            # keeps falling as if the data were seen twice).
            # The threshold is 4x the FLOOR, not a constant (dpcheck's idiom): the 2e-4 this leg used
            # to print came from a rehearsal at a shape where two processes agreed to the last printed
            # digit, and it is not a number the deployed shape has to respect for any reason. The
            # control is printed next to it on purpose -- `ref vs ref2` has no checkpoint anywhere, so
            # whatever it does at step N is what the machine does, and only the difference between the
            # two columns belongs to the resume.
            lim = max(4.0 * floor, 2e-4)
            first_bad = next((s for s in both if abs(joined[s] - ref_l[s]) > lim), 0)
            first_floor = next((s for s in floor_steps if abs(ref_l[s] - r2_l[s]) > lim), 0)
            # `pre` is printed with the words "must sit inside the floor", so it has to be checked
            # against the same limit as `post`: a rehearsal on this box put pre=0,0005 against a floor
            # of 0,0011 (inside, so nothing fires), but the verdict line used to scan only `joined`
            # vs `ref`, so a pre-cut gap would have read "none" all the same. A gap before the cut is
            # not the resume's fault -- it says the two sessions do not share a baseline.
            first_pre = next((s for s in both if s <= K and abs(joined[s] - ref_l[s]) > lim), 0)
            print("[dpres] limit = 4x floor = %.6f | first step over it: ref vs split+resume %s,"
                  " ref vs ref2 (CONTROL, no checkpoint) %s"
                  % (lim, first_bad or "none", first_floor or "none"), flush=True)
            if first_pre:
                print("[dpres] PRE-CUT is over the limit from step %d: the two sessions do not share a"
                      " baseline, so the POST-RESUME number below judges nothing" % first_pre, flush=True)
        sh(f"rm -rf {WORK}/dpres_*")

    if CFG["do_eval"]:
        print("\n########## 6. score it with 2.1's evaluator, on the SECOND T4 ##########", flush=True)
        pth = find_weights()
        if not pth:
            print("[eval] no weights: this run did not train and nothing is attached", flush=True)
        else:
            ev = os.path.join(WORK, "eval", "sow_math_eval.py")
            test = os.path.join(WORK, "eval", "eval_data", "ADD_base_test.jsonl")
            # both arms, exactly like 2.1's eval kernel: --bitnet is the deployed model, --fp32-eval
            # the raw master weights. 2.1's reference for this shape/epoch is 118/500 with --bitnet.
            for extra, tag in (("--bitnet", "bitnet"), ("--fp32-eval", "fp32")):
                outj = os.path.join(WORK, f"percase_{tag}.json")
                print(f"\n===== eval {extra} =====", flush=True)
                sh(f"CUDA_VISIBLE_DEVICES={CFG['eval_gpu']} {sys.executable} {ev} "
                   f"--weights {shlex.quote(pth)} --test {test} "
                   f"--limit {CFG['eval_limit']} {extra} --out {outj}", check=False)
                # a script kernel has exactly one channel home -- its log -- and a per-case json left
                # in /kaggle/working is only reachable by `kg.py output`. Echoing the rows as one
                # marked line is what lets a scoring-only kernel name the cases that flipped, instead
                # of leaving the gain as an inference from set arithmetic (116 -> 118).
                if os.path.exists(outj):
                    with open(outj) as f:
                        print("[percase] " + json.dumps(json.load(f), ensure_ascii=False,
                                                        separators=(",", ":")), flush=True)

    print("\n########## 7. summary (measured on Tesla T4) ##########", flush=True)
    for tag, ckpt, line in results:
        kt = re.search(r"([\d.]+) kt/s", line)
        ms = re.search(r"([\d.]+) ms/step", line)
        vr = re.search(r"vram ([\d.]+) GB.*?peak ([\d.]+)", line)
        print(f"  {tag:24s} {'%.2f kt/s' % float(kt.group(1)) if kt else line[:40]:>12s} "
              f"{('%7s ms/step' % ms.group(1)) if ms else '':>15s} "
              f"{('vram %s GB peak %s GB' % (vr.group(1), vr.group(2))) if vr else ''}", flush=True)
    print(f"[done] {time.time()-t_start:.0f} s on the card", flush=True)


main()
'''


def build_blob(include_eval):
    here = os.getcwd()
    os.chdir(ROOT)
    try:
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tar:
            for rel in engine_files():
                tar.add(rel, arcname=rel)
            # 2.1's deployed map travels unconditionally: 3,6 KB (an int32 table of 65536 entries that
            # holds 220 distinct values compresses to almost nothing), and `vocab_map=auto` has to be
            # resolvable even in a do_eval=0 kernel, where 2.1's tree is not shipped at all. It lands at
            # WORK/data_pkg/, the same layout the file has in 2.1.
            vmap = os.path.join(SOW21, "data_pkg", "vocab_map.npz")
            if not os.path.isfile(vmap):
                sys.exit(f"[gen] {vmap} is missing -- the blob has to carry 2.1's deployed map for "
                         f"vocab_map=auto to mean anything")
            tar.add(vmap, arcname=os.path.join("data_pkg", "vocab_map.npz"))
            if include_eval:
                for rel in EVAL_REL:
                    # lands as eval/<path under 2.1/sow-math>, so WORK/eval is 2.1's tree in miniature
                    tar.add(os.path.join(SOW21, rel), arcname=os.path.join("eval", rel))
        raw = buf.getvalue()
    finally:
        os.chdir(here)
    return base64.b64encode(gzip.compress(raw, 9)).decode(), len(raw)


def render(cfg):
    blob, raw = build_blob(bool(cfg.get("do_eval")))
    chunks = "\n".join(f'    "{blob[i:i+120]}"' for i in range(0, len(blob), 120))
    # repr, not json: json writes `true`/`null`, which is not Python
    cfg_src = "dict(\n" + "".join(f"    {k}={cfg[k]!r},\n" for k in sorted(cfg)) + ")"
    src = TEMPLATE.replace("@@CFG@@", cfg_src)
    src = src.replace("@@BLOB@@", "(\n" + chunks + "\n)")
    return src, len(blob), raw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--account", type=int, default=1)
    ap.add_argument("--slug", default="sow-math-22-t4bench")
    ap.add_argument("--owner", default="")
    ap.add_argument("--dataset", action="append", default=[])
    ap.add_argument("--kernel-source", action="append", default=[],
                    help="mount another kernel's output read-only under /kaggle/input -- this is how "
                         "a scoring-only kernel gets the weights of the run it is judging")
    ap.add_argument("--machine-shape", default="NvidiaTeslaT4")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override a CFG scalar (int/float/True/False/str)")
    ap.add_argument("--dry-run", action="store_true", help="write the kernel, do not push")
    ap.add_argument("-o", "--out", default="", help="keep the generated kernel here")
    ap.add_argument("--public", action="store_true")
    args = ap.parse_args()

    cfg = dict(DEFAULT_CFG)
    for kv in args.set:
        k, v = kv.split("=", 1)
        if k not in cfg:
            sys.exit(f"unknown CFG key {k!r} (known: {', '.join(sorted(cfg))})")
        if re.fullmatch(r"-?\d+", v):
            cfg[k] = int(v)
        elif re.fullmatch(r"-?\d+\.?\d*(e-?\d+)?", v):
            cfg[k] = float(v)
        elif v in ("True", "False"):
            cfg[k] = v == "True"
        else:
            cfg[k] = v

    src, blob_bytes, raw_bytes = render(cfg)
    size = len(src.encode())
    print(f"[gen] kernel {size/1e6:.3f} MB (blob {blob_bytes/1e6:.3f} B64 / {raw_bytes/1e6:.3f} MB tar, "
          f"eval {'on' if cfg.get('do_eval') else 'off'})")
    if size >= 1_000_000:
        sys.exit("[gen] >= 1 MB -- Kaggle rejects it. Push with --set do_eval=0 and score in a "
                 "second kernel (2.1/scripts/make_eval_kernel.py + kg.py --kernel-source).")

    path = args.out or os.path.join(tempfile.gettempdir(),
                                    f"sow22_kernel_{args.slug}_{datetime.datetime.now():%H%M%S}.py")
    with open(path, "w") as f:
        f.write(src)
    print(f"[gen] wrote {path}")
    for k in sorted(cfg):
        v = cfg[k]
        if k == "hf_token" and v:
            v = f"<{len(str(v))} chars, baked into the kernel source only>"
        print(f"    {k}={v}")
    if args.dry_run:
        return

    owner = args.owner or subprocess.check_output(
        [sys.executable, KG, "--account", str(args.account), "whoami"]).decode().strip()
    ref = f"{owner}/{args.slug}"
    cmd = [sys.executable, KG, "--account", str(args.account), "push", ref, path,
           "--title", args.slug]
    for d in args.dataset:
        cmd += ["--dataset", d]
    for k in args.kernel_source:
        cmd += ["--kernel-source", k]
    if args.machine_shape:
        cmd += ["--machine-shape", args.machine_shape]
    if args.public:
        cmd += ["--public"]
    try:
        subprocess.run(cmd, check=True)
        print(f"[push] {ref} -> https://www.kaggle.com/code/{ref}")
    finally:
        if not args.out and os.path.exists(path):
            os.unlink(path)


if __name__ == "__main__":
    main()
