#!/usr/bin/env python3
"""Alkaid LoRA SFT tenant prototype v0.1 — deterministic integer training.

What this is
------------
A local, bit-exact LoRA supervised-fine-tuning loop built for the Alkaid
training tenant. The frozen base is an activation-in / logits-out interface:
byte context -> frozen embedding mean -> frozen head, with a trainable
low-rank adapter (B @ A) on the head. Swapping the frozen encoder for shard
pipeline hidden states is the named next step; this file does not claim that
integration yet.

Integer spec (all training arithmetic, no float in the update path)
--------------------------------------------------------------------
- Fixed point scale S = 2**12. Parameters, activations, probabilities and
  gradients are int64 fixed-point values (real value = int / S).
- Every division truncates toward zero (sign-symmetric, defined).
- Softmax uses a deterministic integer exp table: table[0] = S,
  table[i+1] = table[i] * 255 // 256, i.e. exp(-i/256) approximated by a
  fixed integer recurrence — identical bytes on every machine.
- Data order is a defined LCG shuffle. No library RNG in the training path.
- LoRA init: A from a defined LCG in [-S/8, S/8], B = 0 (standard LoRA:
  adapter starts as the identity, delta = 0).
- Optimizer: SGD + momentum 9/10, rational learning rate.

Commitment / audit
------------------
A run commits to: data file SHA256, hyper-parameters, initial A/B hash,
trajectory checkpoint hashes, and final A/B hash. Audit re-runs training
from those inputs and compares the final hash byte-for-byte. Flipping one
bit in the checkpoint, changing the data, or skipping steps fails audit.

Float is used only to *report* loss/perplexity for humans. It never feeds
back into an update.
"""
import argparse
import hashlib
import json
import math
import os
import sys

import numpy as np

S = 1 << 12
VOCAB = 256          # byte-level: any UTF-8 text works, no tokenizer needed
DIM = 128             # frozen hidden size in this prototype
RANK = 16
ALPHA = 16           # LoRA alpha; delta scale = alpha / rank = 2
LR_NUM, LR_DEN = 1, 16
MOM_NUM, MOM_DEN = 9, 10
CONTEXT = 48         # bytes of context fed to the frozen encoder
CHECKPOINT_EVERY = 100

# Deterministic integer exp table: exp(-i/256) * S for i in [0, 4096].
_EXP = np.empty(4097, dtype=np.int64)
_EXP[0] = S
for _i in range(4096):
    _EXP[_i + 1] = _EXP[_i] * 255 // 256


def trunc_div(a, den):
    a = np.asarray(a, dtype=np.int64)
    q = np.abs(a) // den
    return np.where(a < 0, -q, q)


def lcg_stream(seed, n, lo, hi):
    """Defined LCG (Numerical Recipes constants) -> ints in [lo, hi]."""
    x = seed & 0xFFFFFFFF
    out = np.empty(n, dtype=np.int64)
    span = hi - lo + 1
    for i in range(n):
        x = (1664525 * x + 1013904223) & 0xFFFFFFFF
        out[i] = lo + (x % span)
    return out


def hash_arrays(*arrs):
    h = hashlib.sha256()
    for a in arrs:
        h.update(np.asarray(a, dtype="<i8").tobytes())
    return h.hexdigest()


class FrozenBase:
    """Seeded frozen embedding + head. Stands in for shard hidden states."""

    def __init__(self, seed=20270102, dim=DIM):
        self.dim = dim
        self.emb = lcg_stream(seed, VOCAB * dim, -S // 4, S // 4).reshape(VOCAB, dim)
        self.head = lcg_stream(seed ^ 0x9E3779B9, VOCAB * dim, -S // 8, S // 8).reshape(VOCAB, dim)

    def encode(self, context_bytes):
        ctx = context_bytes[-CONTEXT:] or b"\x00"
        # Position-weighted mean (later bytes heavier): order matters,
        # weights are defined integers, still bit-exact.
        w = np.arange(1, len(ctx) + 1, dtype=np.int64)
        return trunc_div((self.emb[list(ctx)] * w[:, None]).sum(axis=0), int(w.sum()))


class LoRA:
    def __init__(self, seed=7, dim=DIM, rank=RANK):
        self.rank = rank
        self.A = lcg_stream(seed, rank * dim, -S // 8, S // 8).reshape(rank, dim)
        self.B = np.zeros((VOCAB, rank), dtype=np.int64)

    def logits(self, base, x):
        frozen = trunc_div(base.head @ x, S)
        hidden = trunc_div(self.A @ x, S)                    # (rank,)
        delta = trunc_div((self.B @ hidden) * ALPHA, S * self.rank)
        return frozen + delta, hidden

    def hash(self):
        return hash_arrays(self.A, self.B)


def softmax_int(logits):
    shifted = logits - logits.max()
    idx = np.clip(trunc_div(-shifted * 256, S), 0, 4096)
    e = _EXP[idx]
    total = int(e.sum())
    return trunc_div(e * S, total)                            # probabilities * S


def load_sft(path):
    """JSONL: {"messages":[...]} or {"prompt":..., "completion":...}.

    Returns (samples, data_sha256). Each sample is (context_bytes, target_byte)
    with teacher forcing over the completion; prompt bytes are never targets
    (loss masking, same rule as River-style SFT recipes).
    """
    raw = open(path, "rb").read()
    samples = []
    for line in raw.decode("utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        if "messages" in row:
            prompt = ""
            completion = ""
            for m in row["messages"]:
                if m["role"] == "assistant":
                    completion += m["content"]
                else:
                    prompt += m["content"] + "\n"
        else:
            prompt, completion = row["prompt"], row["completion"]
        ctx = prompt.encode("utf-8")
        for b in completion.encode("utf-8"):
            samples.append((ctx, b))
            ctx = ctx + bytes([b])
    if not samples:
        raise ValueError("no training samples parsed from " + path)
    return samples, hashlib.sha256(raw).hexdigest()


def evaluate(base, lora, samples):
    total_loss, correct = 0.0, 0
    for ctx, target in samples:
        logits, _ = lora.logits(base, base.encode(ctx))
        p = softmax_int(logits)
        total_loss += -math.log(max(int(p[target]), 1) / S)
        correct += int(int(np.argmax(logits)) == target)
    n = len(samples)
    return {"loss": total_loss / n, "ppl": math.exp(total_loss / n),
            "byte_acc": correct / n, "samples": n}


def train(samples, steps=1800, seed=7, lr_num=LR_NUM, lr_den=LR_DEN,
          base_seed=20270102, rank=RANK, dim=DIM):
    base = FrozenBase(seed=base_seed, dim=dim)
    lora = LoRA(seed=seed, dim=dim, rank=rank)
    vel_a = np.zeros_like(lora.A)
    vel_b = np.zeros_like(lora.B)
    order = list(range(len(samples)))
    # Defined LCG Fisher-Yates, reshuffled each pass with a stepped seed.
    trajectory = []
    history = []
    step = 0
    epoch = 0
    while step < steps:
        rng_state = (seed * 2654435761 + epoch * 40503) & 0xFFFFFFFF
        idx = order[:]
        for i in range(len(idx) - 1, 0, -1):
            rng_state = (1664525 * rng_state + 1013904223) & 0xFFFFFFFF
            j = rng_state % (i + 1)
            idx[i], idx[j] = idx[j], idx[i]
        for k in idx:
            if step >= steps:
                break
            ctx, target = samples[k]
            x = base.encode(ctx)
            logits, hidden = lora.logits(base, x)
            probs = softmax_int(logits)
            dlogits = probs.copy()
            dlogits[target] -= S                              # p - onehot, * S
            grad_b = trunc_div(np.outer(dlogits, hidden) * ALPHA, S * rank)
            dhidden = trunc_div((lora.B.T @ dlogits) * ALPHA, S * rank)
            grad_a = trunc_div(np.outer(dhidden, x), S)
            vel_b = trunc_div(MOM_NUM * vel_b, MOM_DEN) + grad_b
            vel_a = trunc_div(MOM_NUM * vel_a, MOM_DEN) + grad_a
            lora.B = lora.B - trunc_div(lr_num * vel_b, lr_den)
            lora.A = lora.A - trunc_div(lr_num * vel_a, lr_den)
            step += 1
            if step % CHECKPOINT_EVERY == 0 or step == steps:
                trajectory.append({"step": step, "hash": lora.hash()})
                history.append({"step": step, **evaluate(base, lora, samples)})
        epoch += 1
    return base, lora, trajectory, history


def save_checkpoint(path, lora, meta):
    payload = {
        "format": "alkaid-lora-sft/v0.1",
        "rank": int(lora.rank), "dim": int(lora.A.shape[1]),
        "alpha": ALPHA, "scale": S, "vocab": VOCAB,
        "A": lora.A.tolist(), "B": lora.B.tolist(),
        "hash": lora.hash(), "meta": meta,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    return payload["hash"]


def load_checkpoint(path):
    payload = json.load(open(path, encoding="utf-8"))
    lora = LoRA.__new__(LoRA)
    lora.rank = payload["rank"]
    lora.A = np.array(payload["A"], dtype=np.int64)
    lora.B = np.array(payload["B"], dtype=np.int64)
    if lora.hash() != payload["hash"]:
        raise ValueError("checkpoint hash mismatch: file was modified")
    return lora, payload


def generate(base, lora, prompt, max_bytes=80):
    ctx = prompt.encode("utf-8")
    out = b""
    for _ in range(max_bytes):
        logits, _ = lora.logits(base, base.encode(ctx))
        nxt = int(np.argmax(logits))
        out += bytes([nxt])
        ctx += bytes([nxt])
        if nxt == 10 and len(out) > 4:
            break
    return out.decode("utf-8", errors="replace")


def cmd_train(args):
    samples, data_hash = load_sft(args.data)
    base = FrozenBase()
    before = evaluate(base, LoRA(seed=args.seed), samples)
    base, lora, trajectory, history = train(samples, steps=args.steps, seed=args.seed)
    after = evaluate(base, lora, samples)
    meta = {"data_sha256": data_hash, "steps": args.steps, "seed": args.seed,
            "samples": len(samples), "trajectory": trajectory,
            "loss_before": before["loss"], "loss_after": after["loss"]}
    ckpt_hash = save_checkpoint(args.out, lora, meta)
    print(json.dumps({"before": before, "after": after, "history": history,
                      "checkpoint": args.out, "hash": ckpt_hash,
                      "data_sha256": data_hash}, indent=2))


def cmd_audit(args):
    samples, data_hash = load_sft(args.data)
    lora, payload = load_checkpoint(args.ckpt)
    meta = payload["meta"]
    ok_data = data_hash == meta["data_sha256"]
    _, rerun, trajectory, _ = train(samples, steps=meta["steps"], seed=meta["seed"])
    ok_final = rerun.hash() == payload["hash"]
    ok_traj = trajectory == meta["trajectory"]
    print(json.dumps({"data_match": ok_data, "trajectory_match": ok_traj,
                      "final_hash_match": ok_final,
                      "audit": "PASS" if (ok_data and ok_traj and ok_final) else "FAIL"},
                     indent=2))
    return 0 if (ok_data and ok_traj and ok_final) else 1


def cmd_generate(args):
    lora, _ = load_checkpoint(args.ckpt)
    print(generate(FrozenBase(), lora, args.prompt, args.max_bytes))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="lora_sft", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train"); t.add_argument("--data", required=True)
    t.add_argument("--out", default="lora-checkpoint.json")
    t.add_argument("--steps", type=int, default=1800); t.add_argument("--seed", type=int, default=7)
    t.set_defaults(fn=cmd_train)
    a = sub.add_parser("audit"); a.add_argument("--data", required=True)
    a.add_argument("--ckpt", required=True); a.set_defaults(fn=cmd_audit)
    g = sub.add_parser("generate"); g.add_argument("--ckpt", required=True)
    g.add_argument("--prompt", required=True); g.add_argument("--max-bytes", type=int, default=80)
    g.set_defaults(fn=cmd_generate)
    args = ap.parse_args(argv)
    return args.fn(args) or 0


if __name__ == "__main__":
    sys.exit(main())
