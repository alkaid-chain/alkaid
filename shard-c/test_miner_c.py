#!/usr/bin/env python3
"""3-miner shard pipeline end-to-end via cin.miner.ShardMinerClient
with CIN_SHARD_C_BIN set (strict: no Python fallback), fake gateway
capturing /shard/complete bodies. Hash chain must match
cin.shard.reference_generate(blocks=[(0,8),(8,16),(16,24)]).
Also verifies default behavior (env unset) still runs Python path
on one block and matches the C output bit-for-bit."""
import base64, json, os, struct, sys, types

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cin import shard as S
from cin.miner import ShardMinerClient

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "..", "shard-cache")
BIN = os.path.join(HERE, "shard_c")
PROMPT = [9707, 25, 1234, 567, 89]
BLOCKS = [(0, 8), (8, 16), (16, 24)]


def make_miner(layers, captured):
    cfg = types.SimpleNamespace(
        shard_layers=layers, shard_cache=CACHE, shard_weights=None,
        owner="test", gateway="http://fake", token=None,
        shard_bond_contract=None, key_file=None)
    def fake_call(url, data=None, timeout=30, headers=None):
        captured.append(data)
        return {"ok": True}
    return ShardMinerClient(cfg, call_fn=fake_call, log=lambda *a: None)


def run_pipeline(miners, captured, steps=2):
    toks = list(PROMPT)
    heads = []
    for step in range(steps):
        prev = ""
        inp = json.dumps(toks).encode()
        nxt = None
        for bi, (a, b) in enumerate(BLOCKS):
            task = {"layers": [a, b], "job_id": "test", "step": step,
                    "block_idx": bi, "kind": "shard",
                    "embed": bi == 0, "head": bi == len(BLOCKS) - 1,
                    "T": len(toks), "bits": 32,
                    "input_b64": base64.b64encode(inp).decode()}
            captured.clear()
            miners[bi].run_task(task)
            body = captured[-1]
            if task["head"]:
                nxt = body["next_token"]
                prev = S.block_hash(prev, bi, inp, struct.pack("<q", nxt)
                                    + bytes.fromhex(body["logits_hash"]))
            else:
                out = base64.b64decode(body["output_b64"])
                prev = S.block_hash(prev, bi, inp, out)
                inp = out
        toks.append(nxt)
        heads.append(prev)
    return toks, heads


def main():
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    captured = []
    os.environ["CIN_SHARD_C_BIN"] = BIN
    os.environ["CIN_SHARD_C_STRICT"] = "1"
    os.environ.setdefault("CIN_PLANE_DIR", os.path.join(HERE, "planes"))
    miners = [make_miner(f"{a}:{b}", captured) for a, b in BLOCKS]
    toks_c, heads_c = run_pipeline(miners, captured, steps)
    print("C miners toks", toks_c)
    print("C miners heads", heads_c)

    # default Python path, one block, must match C bit-for-bit
    del os.environ["CIN_SHARD_C_BIN"]
    captured.clear()
    task = {"layers": [0, 8], "job_id": "test", "step": 0, "block_idx": 0,
            "kind": "shard", "embed": True, "head": False,
            "T": len(PROMPT), "bits": 32,
            "input_b64": base64.b64encode(json.dumps(PROMPT).encode()).decode()}
    miners[0].run_task(task)
    py_out = base64.b64decode(captured[-1]["output_b64"])
    os.environ["CIN_SHARD_C_BIN"] = BIN
    captured.clear()
    miners[0].run_task(task)
    c_out = base64.b64decode(captured[-1]["output_b64"])
    print("default-python block0 == C block0:", py_out == c_out)
    assert py_out == c_out

    if "--skip-python" in sys.argv:
        print("SKIP reference_generate comparison")
        return 0
    sw = S.ShardWeights(CACHE)
    toks_py, heads_py = S.reference_generate(sw, PROMPT, steps, blocks=BLOCKS)
    print("py toks", toks_py)
    print("py heads", heads_py)
    ok = toks_c == toks_py and heads_c == heads_py
    print("3-miner C pipeline == reference_generate:", ok)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
