#!/usr/bin/env python3
"""Benchmark driver: emits bench_results.json. Conditions (loadavg)
recorded per measurement; this VM has ~1.5-core quota and other
tenants, so absolute numbers are lower bounds on a quiet machine.
Decode measurements repeated, min taken."""
import json, os, re, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
BIN = os.path.join(HERE, "shard_c")
CACHE = os.path.join(HERE, "..", "shard-cache")
GGUF = os.path.expanduser("~/workspace/models/MiniCPM5-1B-Q4_K_M.gguf")
PROMPT5 = "9707,25,1234,567,89"
PROMPT128 = ",".join(str(1000 + i) for i in range(128))
results = {}


def load():
    return [round(x, 2) for x in os.getloadavg()]


def run(cmd, env_extra=None):
    env = dict(os.environ)
    env.setdefault("CIN_PLANE_DIR", os.path.join(HERE, "planes"))
    if env_extra:
        env.update(env_extra)
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    wall = time.time() - t0
    if r.returncode != 0:
        print("FAIL", cmd, r.stderr[-500:])
        return None, wall, r
    return r, wall, r


def gen(args, env_extra=None):
    r, wall, _ = run([BIN, "gen", "--cache", CACHE] + args, env_extra)
    if r is None:
        return None
    stats = json.loads(r.stderr.strip().splitlines()[-1])
    stats["wall"] = wall
    stats["load"] = load()
    return stats


def main():
    only = sys.argv[1] if len(sys.argv) > 1 else "all"
    if only in ("all", "kernels"):
        for th in (1, 2, 4):
            r, _, _ = run([os.path.join(HERE, "bench_kernels"), str(th)])
            results[f"kernels_t{th}"] = {"load": load(), "out": r.stdout if r else None}
            print(r.stdout if r else "kernel bench failed")
    if only in ("all", "gen"):
        for th in (1, 2, 4):
            best = None
            for _ in range(2):
                s = gen(["--tokens", PROMPT5, "--n", "17", "--threads", str(th)])
                if s and (best is None or s["decode_sec"] < best["decode_sec"]):
                    best = s
            results[f"gen_single_t{th}"] = best
            print(f"single t{th}: prefill {best['prefill_sec']:.3f}s "
                  f"decode {best['decode_sec']/best['decode_steps']*1000:.1f} ms/tok load={best['load']}")
        # prefill scaling
        for name, prompt in (("p5", PROMPT5), ("p128", PROMPT128)):
            s = gen(["--tokens", prompt, "--n", "2", "--threads", "2"])
            results[f"prefill_{name}"] = s
            print(f"prefill {name}: {s['prefill_sec']:.3f}s load={s['load']}")
        # batch decode throughput
        for b in (1, 8, 32, 64):
            best = None
            for _ in range(2 if b <= 8 else 1):
                s = gen(["--tokens", PROMPT5, "--n", "9", "--batch", str(b),
                         "--threads", "2"])
                if s and (best is None or s["decode_sec"] < best["decode_sec"]):
                    best = s
            results[f"batch{b}"] = best
            tps = best["decode_rows"] / best["decode_sec"]
            print(f"batch {b}: {best['decode_sec']/best['decode_steps']*1000:.1f} ms/step "
                  f"{tps:.2f} tok/s load={best['load']}")
        # kernel backends, single decode
        for kern in ("scalar", "hand", "dnnl"):
            s = gen(["--tokens", PROMPT5, "--n", "4", "--threads", "1"],
                    {"CIN_KERNEL": kern})
            results[f"gen_kernel_{kern}"] = s
            print(f"kernel {kern}: prefill {s['prefill_sec']:.3f}s "
                  f"decode {s['decode_sec']/max(s['decode_steps'],1)*1000:.1f} ms/tok")
        # KV cache vs no-KV at context 128
        s_kv = gen(["--tokens", PROMPT128, "--n", "6", "--threads", "2"])
        s_nokv = gen(["--tokens", PROMPT128, "--n", "6", "--threads", "2", "--no-kv"])
        results["kv_ctx128"] = s_kv
        results["nokv_ctx128"] = s_nokv
        print(f"ctx128 kv decode {s_kv['decode_sec']/s_kv['decode_steps']*1000:.1f} ms/tok; "
              f"no-kv step {s_nokv['decode_sec']/max(s_nokv['decode_steps'],1)*1000:.1f} ms/tok")
    if only in ("all", "llama"):
        lb = os.path.join(HERE, "third_party/llama.cpp/build/bin/llama-bench")
        if os.path.exists(lb) and os.path.exists(GGUF):
            for th in (1, 2, 4):
                r, wall, _ = run([lb, "-m", GGUF, "-p", "128", "-n", "64",
                                  "-t", str(th), "-r", "2"])
                results[f"llama_t{th}"] = {"load": load(),
                                           "out": (r.stdout + r.stderr) if r else None}
                print(f"llama-bench t{th} load={load()}")
                if r:
                    for line in r.stdout.splitlines():
                        if "pp128" in line or "tg64" in line:
                            print(" ", line)
        else:
            print("llama-bench or GGUF missing, skipped")
    with open(os.path.join(HERE, "bench_results.json"), "w") as f:
        json.dump(results, f, indent=1)
    print("wrote bench_results.json")


if __name__ == "__main__":
    main()
