#!/usr/bin/env python3
"""LoRA SFT on real MiniCPM5-1B shard hidden states.

Pipeline (all local):
1. Tokenize SFT examples with the model's tokenizer.
2. Run the integer shard pipeline (C engine, layers 0:24) to get the
   residual stream — the same bit-exact hidden states miners produce.
3. Final RMSNorm (integer spec) -> frozen features xf.
4. Train a LoRA adapter on the lm_head: logits = base + (alpha/r) B A xf,
   integer fixed-point updates (S=2^12), prompt tokens masked.
5. Commitment = data hash + feature hash + trajectory + final adapter hash.
   Audit re-runs training from cached features and compares hashes.

Base logits are computed from the dequantized lm_head in float64 and
rounded to fixed point once, at feature-extraction time; that rounding is
part of the committed feature file. Training itself is integer-only.
"""
import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.environ.get("ALKAID_REPO", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
from cin.shard import ShardWeights, Tokenizer, rmsnorm_int  # noqa: E402

S = 1 << 12
RANK = 16
ALPHA = 16
CACHE = os.environ.get("ALKAID_SHARD_CACHE", "shard-cache")
C_BIN = os.environ.get("ALKAID_SHARD_C_BIN", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "shard-c", "shard_c"))
TOKENIZER = os.environ.get("ALKAID_TOKENIZER", "tokenizer.json")

_EXP = np.empty(4097, dtype=np.int64)
_EXP[0] = S
for _i in range(4096):
    _EXP[_i + 1] = _EXP[_i] * 255 // 256


def trunc_div(a, den):
    a = np.asarray(a, dtype=np.int64)
    q = np.abs(a) // den
    return np.where(a < 0, -q, q)


def lcg_stream(seed, n, lo, hi):
    x = seed & 0xFFFFFFFF
    out = np.empty(n, dtype=np.int64)
    span = hi - lo + 1
    for i in range(n):
        x = (1664525 * x + 1013904223) & 0xFFFFFFFF
        out[i] = lo + (x % span)
    return out


def load_examples(path):
    rows = []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        if "messages" in row:
            prompt = "".join(m["content"] + "\n" for m in row["messages"]
                             if m["role"] != "assistant")
            completion = "".join(m["content"] for m in row["messages"]
                                 if m["role"] == "assistant")
        else:
            prompt, completion = row["prompt"], row["completion"]
        rows.append((prompt, completion))
    return rows


def extract(data_path, out_path):
    tok = Tokenizer(TOKENIZER)
    sw = ShardWeights(CACHE)
    lm = sw.mat("lm").astype(np.float64) * (2.0 ** -sw.fw["lm"])
    feats, base_logits, targets = [], [], []
    for prompt, completion in load_examples(data_path):
        p_ids = tok.encode(prompt)
        ids = p_ids + tok.encode(completion)
        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "resid.bin")
            r = subprocess.run(
                [C_BIN, "block", "--cache", CACHE, "--layers", "0:24",
                 "--bits", "32", "--tokens", ",".join(map(str, ids)),
                 "--output", out],
                capture_output=True, text=True, timeout=3600)
            if r.returncode != 0:
                raise RuntimeError(r.stderr)
            resid = np.fromfile(out, dtype="<i4").reshape(len(ids), -1)
        xf = rmsnorm_int(resid.astype(np.int64), sw.mat("fn"),
                         sw.fw["fn"], sw.cfg)          # scale 2^16
        xf_s = trunc_div(xf, 16)                        # -> scale S=2^12
        logits = (xf.astype(np.float64) / 65536.0) @ lm.T
        # predict token t+1 from position t; completion starts at len(p_ids)
        for pos in range(len(p_ids) - 1, len(ids) - 1):
            feats.append(xf_s[pos])
            base_logits.append(np.round(logits[pos] * S).astype(np.int32))
            targets.append(ids[pos + 1])
        print(f"example tokens={len(ids)} targets_so_far={len(targets)}",
              flush=True)
    feats = np.array(feats, dtype=np.int32)
    base_logits = np.array(base_logits, dtype=np.int32)
    targets = np.array(targets, dtype=np.int64)
    feat_hash = hashlib.sha256(feats.tobytes() + base_logits.tobytes()
                               + targets.tobytes()).hexdigest()
    np.savez_compressed(out_path, feats=feats, base_logits=base_logits,
                        targets=targets, feat_hash=feat_hash)
    print(json.dumps({"samples": len(targets), "feat_dim": feats.shape[1],
                      "vocab": base_logits.shape[1],
                      "feat_hash": feat_hash}))
    return feat_hash


def softmax_int(logits):
    shifted = logits - logits.max()
    idx = np.clip(trunc_div(-shifted * 256, S), 0, 4096)
    e = _EXP[idx]
    return trunc_div(e * S, int(e.sum()))


class Adapter:
    def __init__(self, dim, vocab, seed=7, rank=RANK):
        self.rank = rank
        self.A = lcg_stream(seed, rank * dim, -64, 64).reshape(rank, dim)
        self.B = np.zeros((vocab, rank), dtype=np.int64)

    def delta(self, x):
        hidden = trunc_div(self.A @ x, S)
        return trunc_div((self.B @ hidden) * ALPHA, S * self.rank), hidden

    def hash(self):
        h = hashlib.sha256()
        h.update(self.A.astype("<i8").tobytes())
        h.update(self.B.astype("<i8").tobytes())
        return h.hexdigest()


def evaluate(feats, base_logits, targets, adapter):
    feats = np.clip(feats, -8 * S, 8 * S)
    total, correct = 0.0, 0
    for i in range(len(targets)):
        delta, _ = adapter.delta(feats[i].astype(np.int64))
        logits = base_logits[i].astype(np.int64) + delta
        p = softmax_int(logits)
        total += -math.log(max(int(p[targets[i]]), 1) / S)
        correct += int(int(np.argmax(logits)) == targets[i])
    n = len(targets)
    return {"loss": total / n, "ppl": math.exp(total / n),
            "token_acc": correct / n, "samples": n}


def train(feats, base_logits, targets, steps=900, seed=7,
          lr_num=1, lr_den=16):
    feats = np.clip(feats, -8 * S, 8 * S)  # outlier dims clipped, spec-defined
    dim, vocab = feats.shape[1], base_logits.shape[1]
    adapter = Adapter(dim, vocab, seed=seed)
    vel_a = np.zeros_like(adapter.A)
    vel_b = np.zeros_like(adapter.B)
    trajectory, history = [], []
    step, epoch = 0, 0
    while step < steps:
        idx = list(range(len(targets)))
        state = (seed * 2654435761 + epoch * 40503) & 0xFFFFFFFF
        for i in range(len(idx) - 1, 0, -1):
            state = (1664525 * state + 1013904223) & 0xFFFFFFFF
            j = state % (i + 1)
            idx[i], idx[j] = idx[j], idx[i]
        for k in idx:
            if step >= steps:
                break
            x = feats[k].astype(np.int64)
            delta, hidden = adapter.delta(x)
            logits = base_logits[k].astype(np.int64) + delta
            probs = softmax_int(logits)
            dlogits = probs.copy()
            dlogits[targets[k]] -= S
            grad_b = np.clip(trunc_div(np.outer(dlogits, hidden) * ALPHA,
                               S * adapter.rank), -32, 32)
            dhidden = trunc_div((adapter.B.T @ dlogits) * ALPHA,
                                S * adapter.rank)
            grad_a = np.clip(trunc_div(np.outer(dhidden, x), S), -32, 32)
            vel_b = trunc_div(9 * vel_b, 10) + grad_b
            vel_a = trunc_div(9 * vel_a, 10) + grad_a
            adapter.B -= trunc_div(lr_num * vel_b, lr_den)
            adapter.A -= trunc_div(lr_num * vel_a, lr_den)
            step += 1
            if step % 150 == 0 or step == steps:
                trajectory.append({"step": step, "hash": adapter.hash()})
                history.append({"step": step,
                                **evaluate(feats, base_logits, targets,
                                           adapter)})
        epoch += 1
    return adapter, trajectory, history


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--data", required=True)
    e.add_argument("--out", default="features.npz")
    t = sub.add_parser("train")
    t.add_argument("--features", required=True)
    t.add_argument("--out", default="real-lora-adapter.npz")
    t.add_argument("--steps", type=int, default=900)
    t.add_argument("--lr-den", type=int, default=16)
    a = sub.add_parser("audit")
    a.add_argument("--features", required=True)
    a.add_argument("--adapter", required=True)
    args = ap.parse_args()

    if args.cmd == "extract":
        extract(args.data, args.out)
        return
    data = np.load(args.features)
    feats, base_logits, targets = data["feats"], data["base_logits"], data["targets"]
    if args.cmd == "train":
        before = evaluate(feats, base_logits, targets,
                          Adapter(feats.shape[1], base_logits.shape[1]))
        adapter, trajectory, history = train(
            feats, base_logits, targets, steps=args.steps,
            lr_den=args.lr_den)
        after = evaluate(feats, base_logits, targets, adapter)
        meta = {"feat_hash": str(data["feat_hash"]), "steps": args.steps,
                "lr_den": args.lr_den, "seed": 7, "rank": RANK,
                "trajectory": trajectory, "hash": adapter.hash(),
                "loss_before": before["loss"], "loss_after": after["loss"]}
        np.savez_compressed(args.out, A=adapter.A, B=adapter.B,
                            meta=json.dumps(meta))
        print(json.dumps({"before": before, "after": after,
                          "history": history, "hash": adapter.hash(),
                          "adapter": args.out}, indent=2))
    elif args.cmd == "audit":
        saved = np.load(args.adapter)
        meta = json.loads(str(saved["meta"]))
        ok_feat = str(data["feat_hash"]) == meta["feat_hash"]
        adapter, trajectory, _ = train(feats, base_logits, targets,
                                       steps=meta["steps"],
                                       lr_den=meta["lr_den"])
        ok_final = adapter.hash() == meta["hash"]
        ok_traj = trajectory == meta["trajectory"]
        print(json.dumps({"feat_match": ok_feat, "trajectory_match": ok_traj,
                          "final_hash_match": ok_final,
                          "audit": "PASS" if ok_feat and ok_traj and ok_final
                          else "FAIL"}, indent=2))


if __name__ == "__main__":
    main()
