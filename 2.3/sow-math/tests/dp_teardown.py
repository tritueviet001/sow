#!/usr/bin/env python3
"""dp_teardown — when one rank dies, BOTH ranks stop, and nothing keeps a GPU.

A world=2 run is two processes that meet in a spin barrier on /dev/shm several times a step. The
refusals in the resume block (an unusable .swod, a shard whose step does not match the weights, half
a .mub.rN pair) fire on the rank that owns the file -- which is one rank, not both. Before the peer
knew anything about it, that was the bug this gate closes:

    rank 1: "[dp] rank 1: shard ckpt_last.pt.r1.swod is not usable here"  -> exits
    rank 0: loads fine, builds, starts stepping, hits reduce_grads -> spins 300 s -> abort()

Five minutes of ONE busy GPU, no message, and an orphan that survives `timeout 300 ./sow_train`
because timeout only kills the process it started. nvidia-smi during that window says exactly what
was reported: "resume mà chỉ có 1 GPU chạy". The fix is a per-rank pid + alive word in the control
block, checked in the barrier spin and in the attach rendezvous, so the survivor stops within
milliseconds and says which rank went away.

Arms, each a different way for the peer to disappear:

  * [refuse0] [refuse1]  a resume that one rank refuses -- the refused file is per-rank, so BOTH
                         directions have to be tested: rank 0 refusing is a child dying on its
                         parent, rank 1 refusing is a PARENT dying on its child (and a zombie, which
                         kill(pid,0) reports as ALIVE -- that is why liveness reads /proc state).
  * [sigkill]  a SIGKILLed rank 1: no atexit hook runs, no goodbye flag is written. Only the
               kernel's answer to "is that pid still a task" ends the wait.
  * [clean]    a healthy resume finishes and releases the /dev/shm name. The teardown must not
               break the path it sits next to, and a leaked region is the failure mode that comes
               back later as "ftruncate failed" on a card that has plenty of room.

Run: python3 tests/dp_teardown.py
"""
import os
import re
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, "build", "sow_train")
if not os.path.exists(BIN):
    sys.exit("build/sow_train missing -- run `make train` first")

BASE = ["n_layer=2", "n_embd=128", "head_size=64", "vocab_size=1024", "ctx_len=64", "chunk_len=16",
        "micro_bsz=1", "accum=1", "seed=7", "grad_ckpt=1", "ce_chunk=512", "warmup_steps=0"]
DP = ["world=2"]
# BARRIER_TIMEOUT_S in src/ddp.cu is 300. A refusal that clears this still proves the old wait is
# gone: the point of the number is that a stalled rank is measured in milliseconds now.
DEADLINE = 30.0
fails = 0


def gate(ok, why):
    global fails
    if not ok:
        fails += 1
        print("FAIL: " + why)
    return ok


def shm_left():
    return sorted(f for f in os.listdir("/dev/shm") if f.startswith("sow22-"))


def strays():
    """Any sow_train process still on the machine -- the symptom this whole gate exists to kill.
    Zombies do not count: they hold no GPU memory and init reaps them within a moment."""
    out = []
    for pid in (d for d in os.listdir("/proc") if d.isdigit()):
        try:
            with open("/proc/%s/comm" % pid) as f:
                name = f.read().strip()
        except OSError:
            continue
        if name == "sow_train" and alive(int(pid)):
            out.append(int(pid))
    return out


def children(pid):
    """Direct children of `pid` -- rank 1 is forked by rank 0, so this is the whole list."""
    try:
        with open("/proc/%d/task/%d/children" % (pid, pid)) as f:
            return [int(x) for x in f.read().split()]
    except OSError:
        return []


def alive(pid):
    """A task that is not a zombie: a child that exited but was never reaped still answers kill()."""
    try:
        with open("/proc/%d/stat" % pid) as f:
            buf = f.read()
        return buf[buf.rfind(")") + 2] != "Z"
    except OSError:
        return False


def corrupt(path):
    """Break the SWOD header only -- load_shard must reject it, and the file must still be there so
    the refusal is 'unusable' and not 'missing' (which is a different, non-fatal branch)."""
    d = bytearray(open(path, "rb").read())
    d[0:4] = b"SWOX"
    open(path, "wb").write(bytes(d))


def spawn(args, out_dir, wipe=True):
    if wipe:
        shutil.rmtree(os.path.join(ROOT, out_dir), ignore_errors=True)
    p = subprocess.Popen([BIN] + BASE + args + ["out_dir=" + out_dir], cwd=ROOT,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         start_new_session=True)
    return p


def timed(args, out_dir, deadline=120.0, wipe=True):
    """Run to completion, or declare it stuck and take the whole process group down with the verdict.
    wipe=False for the arms that put a checkpoint in out_dir on purpose -- the directory IS the
    fixture, and clearing it would silently turn a resume test into a fresh run."""
    p = spawn(args, out_dir, wipe=wipe)
    t0 = time.time()
    try:
        txt = p.communicate(timeout=deadline)[0]
    except subprocess.TimeoutExpired:
        os.killpg(os.getpgid(p.pid), 9)
        txt = (p.communicate()[0] or "") + "\n[stuck] still running after %.0f s" % deadline
    return time.time() - t0, p.returncode, txt


def tail(txt, n=4, mark="   | "):
    return "\n".join(mark + l for l in txt.strip().splitlines()[-n:])


# --------------------------------------------------------------------------- seed: a real pair to break
el, rc, txt = timed(["steps=4", "save_every=4"] + DP, "out_dpt_seed")
if not gate(rc == 0, "the world=2 seed run did not finish (rc=%d, %.1f s):\n%s" % (rc, el, tail(txt))):
    sys.exit("==== DP TEARDOWN FAIL ====")
seed = os.path.join(ROOT, "out_dpt_seed")
for f in ("ckpt_last.pt", "ckpt_last.pt.r0.swod", "ckpt_last.pt.r1.swod"):
    gate(os.path.exists(os.path.join(seed, f)), "seed run left no %s" % f)

# --------------------------------------------------------------------- [refuse0] [refuse1] per rank
for r in (0, 1):
    out = "out_dpt_r%d" % r
    shutil.rmtree(os.path.join(ROOT, out), ignore_errors=True)
    shutil.copytree(seed, os.path.join(ROOT, out))
    corrupt(os.path.join(ROOT, out, "ckpt_last.pt.r%d.swod" % r))
    el, rc, txt = timed(["steps=2", "resume=%s/ckpt_last.pt" % out] + DP, out, deadline=DEADLINE,
                       wipe=False)
    print("[refuse%d] rank %d refused its shard: rc=%d in %.2f s (the code before this fix took 300 s)"
          % (r, r, rc, el))
    print(tail(txt))
    gate(rc == 2, "refusing rank %d did not exit with rc=2 (got %s)" % (r, rc))
    gate("is not usable here" in txt, "rank %d's shard refusal did not reach the log" % r)
    # The survivor is the OTHER rank, and what it says names the rank that got away: r, not 1 - r.
    gate("rank %d is gone" % r in txt,
         "the healthy rank kept waiting instead of reporting that rank %d exited: no 'is gone' line"
         % r)
    gate(el < DEADLINE, "the pair took %.1f s to die -- the barrier timeout is still being waited "
                        "out, so the survivor is a GPU nobody is using" % el)
    gate(not strays(), "sow_train processes survived a refused resume: %s" % strays())
    gate(not shm_left(), "/dev/shm still holds %s after a refused resume: the next attempt would "
                         "compete with a region nobody owns" % shm_left())

# ------------------------------------------------------------------------------- [sigkill] no goodbye
p = spawn(["steps=200", "log_every=1"] + DP, "out_dpt_kill")
kid, t0 = 0, time.time()
while time.time() - t0 < 60.0:
    kid = (children(p.pid) + [0])[0]
    if kid and alive(kid):
        break
    time.sleep(0.05)
if not gate(kid and alive(kid), "no rank-1 child appeared to kill (found pid=%r)" % kid):
    os.killpg(os.getpgid(p.pid), 9)
    sys.exit("==== DP TEARDOWN FAIL ====")
os.kill(kid, 9)                                # the Kaggle OOM recorder: no handler, no flag
t0 = time.time()
try:
    rc = p.wait(timeout=DEADLINE)
except subprocess.TimeoutExpired:
    rc = None
    os.killpg(os.getpgid(p.pid), 9)
txt = p.stdout.read()
print("[sigkill] rank 1 (pid %d) killed -9 while rank 0 was stepping: rc=%s in %.2f s"
      % (kid, rc, time.time() - t0))
print(tail(txt, 3))
gate(rc == 2, "a SIGKILLed peer left rank 0 with rc=%s, expected 2" % rc)
gate("rank 1 is gone" in txt, "rank 0 did not name the dead peer after a SIGKILL -- the alive flag "
                             "cannot cover this arm, so /proc liveness is the only thing that can")
gate(not strays(), "sow_train processes survived the SIGKILL arm: %s" % strays())

# ------------------------------------------------------------------------------- [clean] no regression
out = "out_dpt_ok"
shutil.rmtree(os.path.join(ROOT, out), ignore_errors=True)
shutil.copytree(seed, os.path.join(ROOT, out))
el, rc, txt = timed(["steps=8", "resume=%s/ckpt_last.pt" % out] + DP, out, wipe=False)
print("[clean] healthy world=2 resume: rc=%d in %.1f s" % (rc, el))
gate(rc == 0, "the teardown plumbing broke a normal resume (rc=%d):\n%s" % (rc, tail(txt, 8)))
gate(re.search(r"\[step\s+12\]", txt), "a resume from step 4 for 8 more steps never reached "
                                       "absolute step 12 -- the pair is not continuing, it is restarting")
gate(not shm_left(), "/dev/shm still holds %s after a run that finished on purpose" % shm_left())
gate(not strays(), "sow_train processes survived a clean run: %s" % strays())

print("==== DP TEARDOWN %s ====" % ("FAIL" if fails else "PASS"))
sys.exit(1 if fails else 0)
