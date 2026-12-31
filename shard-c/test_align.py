#!/usr/bin/env python3
"""Bit-exact alignment: C engine vs cin.shard Python reference.

Checks (all must be bit-identical, no tolerance):
 1. gen (KV cache) token sequence + per-step last-position logits
    SHA256 vs reference_generate + block_forward head.
 2. gen --no-kv == gen (KV cache).
 3. gen --batch B (paged KV fork/CoW) == single, per sequence.
 4. gen continuous batching (--prompts/--ns/--max-batch) == singles.
 5. block mode 3 segments (0:8 embed, 8:16, 16:24 head) hash chain
    vs reference_generate(blocks=[(0,8),(8,16),(16,24)]), bits 32 & 12.
 6. kernel backends scalar/hand/dnnl produce identical gen output.
Python reference is slow (~10-40 s/step here); --steps default 3.
"""
import argparse, hashlib, json, os, struct, subprocess, sys, tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cin import shard as S

HERE = os.path.dirname(os.path.abspath(__file__))
BIN = os.environ.get("CIN_SHARD_C_BIN", os.path.join(HERE, "shard_c"))
CACHE = os.path.join(HERE, "..", "shard-cache")
PROMPT = [9707, 25, 1234, 567, 89]


def run_c(args, env_extra=None):
    env = dict(os.environ)
    env.setdefault("CIN_PLANE_DIR", os.path.join(HERE, "planes"))
    if env_extra:
        env.update(env_extra)
    r = subprocess.run([BIN] + args, capture_output=True, text=True, env=env)
    if r.returncode != 0:
        raise SystemExit(f"C failed {args}\n{r.stdout}\n{r.stderr}")
    return r.stdout, r.stderr


def gen_lines(args, env_extra=None):
    out, _ = run_c(["gen", "--cache", CACHE] + args, env_extra)
    seqs = {}
    for line in out.strip().splitlines():
        sid, step, tok, h = line.split()
        seqs.setdefault(int(sid), []).append((int(step), int(tok), h))
    for v in seqs.values():
        v.sort()
    return seqs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--skip-python", action="store_true",
                    help="only C-vs-C checks (no slow Python reference)")
    args = ap.parse_args()
    n = args.steps
    toks_csv = ",".join(map(str, PROMPT))
    fails = []

    def check(name, ok, detail=""):
        print(f"{'PASS' if ok else 'FAIL'} {name} {detail}")
        if not ok:
            fails.append(name)

    # 1/2: KV vs no-KV, and vs Python
    kv = gen_lines(["--tokens", toks_csv, "--n", str(n)])[0]
    nokv = gen_lines(["--tokens", toks_csv, "--n", str(n), "--no-kv"])[0]
    check("kv==no-kv", kv == nokv)
    if not args.skip_python:
        sw = S.ShardWeights(CACHE)
        toks, heads = S.reference_generate(sw, PROMPT, n)
        py = []
        t = list(PROMPT)
        for step in range(n):
            x = S.block_forward(sw, 0, 24, None, embed_tokens=t)
            nxt, lb = S.block_forward(sw, 24, 24, x, head=True)
            import numpy as np
            lg = np.frombuffer(lb, dtype="<i8").reshape(len(t), -1)
            py.append((step, nxt, hashlib.sha256(
                lg[-1].astype("<i8").tobytes()).hexdigest()))
            t.append(nxt)
        check("gen tokens vs reference_generate",
              [x[1] for x in kv] == toks[len(PROMPT):],
              f"C={[x[1] for x in kv]} py={toks[len(PROMPT):]}")
        check("gen per-step logits hash vs Python", kv == py)

        # 5: 3-segment block hash chain, bits 32 and 12
        for bits in (32, 12):
            _, heads3 = S.reference_generate(
                sw, PROMPT, 1, blocks=[(0, 8), (8, 16), (16, 24)], bits=bits)
            with tempfile.TemporaryDirectory() as td:
                f1, f2 = os.path.join(td, "a.bin"), os.path.join(td, "b.bin")
                run_c(["block", "--cache", CACHE, "--layers", "0:8",
                       "--tokens", toks_csv, "--bits", str(bits),
                       "--output", f1])
                run_c(["block", "--cache", CACHE, "--layers", "8:16",
                       "--input", f1, "--T", str(len(PROMPT)),
                       "--bits", str(bits), "--output", f2])
                out, _ = run_c(["block", "--cache", CACHE, "--layers", "16:24",
                                "--input", f2, "--T", str(len(PROMPT)),
                                "--bits", str(bits), "--head"])
                head = json.loads(out)
                inp0 = json.dumps(PROMPT).encode()
                in1 = open(f1, "rb").read()
                in2 = open(f2, "rb").read()
                prev = S.block_hash("", 0, inp0, in1)
                prev = S.block_hash(prev, 1, in1, in2)
                prev = S.block_hash(prev, 2, in2, struct.pack("<q", head["next_token"])
                                    + bytes.fromhex(head["logits_hash"]))
            check(f"3-segment hash chain bits={bits}", prev == heads3[0],
                  f"C={prev[:16]} py={heads3[0][:16]}")

    # 3: batch fork/CoW
    batch = gen_lines(["--tokens", toks_csv, "--n", str(n), "--batch", "8"])
    check("batch8 == single", all(batch[i] == kv for i in range(8)))

    # 4: continuous batching, different prompts/lengths, max-batch 2
    prompts = [PROMPT, [1, 2, 3], [42, 43, 44, 45, 46, 47, 48]]
    ns = [n, n + 1, max(1, n - 1)]
    cont = gen_lines(["--prompts", ";".join(",".join(map(str, p)) for p in prompts),
                      "--ns", ",".join(map(str, ns)), "--max-batch", "2"])
    ok = True
    for i, (p, nn) in enumerate(zip(prompts, ns)):
        single = gen_lines(["--tokens", ",".join(map(str, p)), "--n", str(nn)])[0]
        ok &= cont[i] == single
    check("continuous batching == singles", ok)

    # 6: kernel backends
    for kern in ("scalar", "hand", "dnnl"):
        got = gen_lines(["--tokens", toks_csv, "--n", "2"],
                        {"CIN_KERNEL": kern})[0]
        check(f"kernel {kern} == kv", got == kv[:2])

    print("ALL PASS" if not fails else f"FAILURES: {fails}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
