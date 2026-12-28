"""Local CPU inference against a downloaded checkpoint, with a tokens/second figure.

Each of the three trainers ships its own RNN-mode inference module (`SowMatchRNN`,
`SowTernaryRNN`, `SowDeepEmbedRNN`). They are near-identical but not interchangeable —
DeepEmbed in particular carries an extra per-token table — so the right one is imported
by trainer name rather than reimplemented here.

Loading a model costs seconds and several GB of RAM, so exactly one stays resident and
is swapped only when a different checkpoint is asked for.
"""
import os
import sys
import threading
import time

from . import config

_lock = threading.Lock()
_loaded = {"key": None, "model": None, "tok": None, "sample": None, "meta": None}


def _engine_dir(trainer):
    spec = config.TRAINERS[trainer]
    return os.path.join(config.ENGINES_DIR, spec["dir"])


def _import_engine(trainer):
    """Import a trainer's inference module with its own directory on sys.path.

    The modules import their siblings by bare name (`from sow_ternary_quant import ...`)
    and look for `tokenizer/` next to themselves, which is how they run standalone in the
    original repo. Putting the directory first on sys.path keeps that working unchanged.
    """
    spec = config.TRAINERS[trainer]
    d = _engine_dir(trainer)
    if d not in sys.path:
        sys.path.insert(0, d)
    import importlib
    infer = importlib.import_module(spec["infer"])
    packed = importlib.import_module(spec["packed_io"])
    return infer, packed


def unload():
    with _lock:
        _loaded.update(key=None, model=None, tok=None, sample=None, meta=None)
    import gc
    gc.collect()


def load(trainer, weights_path, bitnet=None, device="cpu"):
    """Load (or reuse) a model. Returns the metadata dict describing what is resident."""
    if trainer not in config.TRAINERS:
        raise ValueError(f"unknown trainer {trainer!r}")
    if not os.path.exists(weights_path):
        raise FileNotFoundError(weights_path)
    spec = config.TRAINERS[trainer]
    if bitnet is None:
        bitnet = spec["bitnet"]
    key = (trainer, os.path.abspath(weights_path), bool(bitnet), device,
           os.path.getmtime(weights_path))

    with _lock:
        if _loaded["key"] == key:
            return _loaded["meta"]

        import torch
        infer, packed = _import_engine(trainer)
        t0 = time.time()
        sd, already_ternary = packed.load_any(weights_path)
        # A training checkpoint nests the weights under "model"; a *-final.pth is flat.
        if "model" in sd and "emb.weight" not in sd:
            sd = sd["model"]
        cls = getattr(infer, spec["infer_class"])
        kwargs = dict(bitnet=bitnet, verbose=False, already_ternary=already_ternary)
        try:
            model = cls(sd, device, **kwargs)
        except TypeError:
            # sow-match's dense RNN has no already_ternary parameter.
            kwargs.pop("already_ternary")
            model = cls(sd, device, **kwargs)
        tok = infer.get_tokenizer()
        meta = {
            "trainer": trainer,
            "weights": weights_path,
            "device": device,
            "bitnet": bool(bitnet),
            "n_layer": model.n_layer,
            "n_embd": model.n_embd,
            "vocab_size": model.vocab_size,
            "n_params": int(sum(v.numel() for v in sd.values())),
            "size_bytes": os.path.getsize(weights_path),
            "load_sec": round(time.time() - t0, 2),
        }
        _loaded.update(key=key, model=model, tok=tok, sample=infer.sample, meta=meta)
        del torch
        return meta


def loaded_meta():
    return _loaded["meta"]


def generate(prompt, *, max_tokens=200, temperature=1.0, top_p=0.9, raw=False,
             stop_on_eod=True):
    """Run one prompt. Returns the text plus separate prefill and decode rates.

    Prefill and decode are timed apart because they are different costs: prefill walks
    the prompt through the recurrence without sampling, decode does one forward plus a
    sample per token. Quoting a single blended number hides which one is slow.
    """
    with _lock:
        model, tok, sample = _loaded["model"], _loaded["tok"], _loaded["sample"]
        if model is None:
            raise RuntimeError("no model is loaded")

        import torch
        # The template the trainers were fed; raw mode feeds the text verbatim instead.
        text = prompt if raw else f"User: {prompt}\n\nAssistant:"
        ids = tok.encode(text)
        if not ids:
            raise ValueError("the prompt encoded to zero tokens")

        state = model.new_state()
        t0 = time.time()
        with torch.no_grad():
            for t in ids[:-1]:
                _, state = model.forward(t, state)
            logits, state = model.forward(ids[-1], state)
        t_prefill = time.time() - t0

        out, n = [], 0
        t1 = time.time()
        with torch.no_grad():
            for _ in range(max_tokens):
                nxt = sample(logits, temperature=temperature, top_p=top_p)
                # Token 0 is the end-of-document marker the training template appends.
                if stop_on_eod and nxt == 0:
                    break
                out.append(nxt)
                n += 1
                logits, state = model.forward(nxt, state)
        t_decode = time.time() - t1

        try:
            completion = tok.decode(out)
        except Exception:                                          # noqa: BLE001
            completion = tok.decode([t for t in out if t > 0])

        return {
            "prompt": prompt,
            "fed": text,
            "completion": completion,
            "prompt_tokens": len(ids),
            "generated_tokens": n,
            "prefill_sec": round(t_prefill, 3),
            "decode_sec": round(t_decode, 3),
            "prefill_tok_s": round(len(ids) / t_prefill, 2) if t_prefill > 0 else None,
            "decode_tok_s": round(n / t_decode, 2) if t_decode > 0 and n else None,
            "total_tok_s": round((len(ids) + n) / (t_prefill + t_decode), 2)
                           if (t_prefill + t_decode) > 0 else None,
        }
