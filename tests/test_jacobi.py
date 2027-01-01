"""Jacobi/Lookahead/Anderson exactness tests (impl-2).

Fake-oracle tests are weight-free and run anywhere: a deterministic
pseudo-model F(prefix) defines the greedy sequence; every parallel
method must reproduce serial decoding token-for-token, for any
window/block/init/refill, with passes <= n_new (lookahead) and
block passes <= block size (Jacobi prefix-lock bound).

Real-model test (skip without shard-cache + shard-c binary): serial
vs lookahead vs jacobi on the Paris prompt via the C oracle.
"""
import hashlib, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cin import jacobi as J

VOCAB = 97


class FakeOracle:
    """F(prefix): hash-based next token with local structure --
    depends on last 3 tokens, so n-gram guesses sometimes hit."""

    def __init__(self, seed=0):
        self.seed = seed

    def _next(self, prefix):
        ctx = tuple(prefix[-3:])
        h = hashlib.sha256(repr((self.seed, ctx)).encode()).digest()
        return int.from_bytes(h[:4], "little") % VOCAB

    def argmax_all(self, tokens):
        return [self._next(tokens[:i + 1]) for i in range(len(tokens))]

    # soft interface: embedding = one-hot-ish random projection;
    # soft forward mixes next-token distributions by nearest rows.
    # Only used to exercise Anderson plumbing + exact verification.
    def embed_float(self, tokens):
        rng = np.random.default_rng(1234)
        table = rng.normal(size=(VOCAB, 16))
        return table[list(tokens)]

    def soft_logits(self, prompt, X):
        # slot i distribution: peak at F(prompt + nearest tokens
        # of X[:i]) -- a soft relaxation of the discrete map
        table = self.embed_float(range(VOCAB))
        nearest = [int(np.argmin(((table - X[i]) ** 2).sum(axis=1)))
                   for i in range(X.shape[0])]
        m = X.shape[0]
        logits = np.zeros((m, VOCAB))
        for i in range(m):
            tok = self._next(list(prompt) + nearest[:i])
            logits[i, tok] = 8.0
            logits[i, nearest[i]] += 2.0
        return (logits * (1 << 16)).astype(np.int64)


def test_exact_vs_serial_fake():
    for seed in range(6):
        oracle = FakeOracle(seed)
        rng = np.random.default_rng(seed)
        prompt = [int(v) for v in rng.integers(0, VOCAB, size=7)]
        n = 24
        ref = J.serial_generate(oracle, prompt, n)["generated"]
        for block in (1, 2, 4, 8, 16):
            for init in ("repeat", "pool", "prompt-copy"):
                r = J.jacobi_generate(oracle, prompt, n, block=block,
                                      init=init)
                assert r["generated"] == ref, (seed, block, init)
                assert r["passes"] <= n + n // max(block, 1)
        for window in (1, 2, 4, 8, 16):
            for refill in ("jacobi", "pool", "pool-locked"):
                r = J.lookahead_generate(oracle, prompt, n,
                                         window=window, refill=refill)
                assert r["generated"] == ref, (seed, window, refill)
                assert r["passes"] <= n  # locks >= 1 per pass
                assert sum(h["locked"] for h in r["history"]) == n


def test_jacobi_block_bound():
    oracle = FakeOracle(3)
    prompt = [1, 2, 3, 4, 5]
    for m in (1, 3, 8, 12):
        r = J.jacobi_block(oracle, prompt, m, init="repeat")
        assert r["passes"] <= m
        ref = J.serial_generate(oracle, prompt, m)["generated"]
        assert r["generated"] == ref


def test_anderson_exact_fake():
    oracle = FakeOracle(1)
    prompt = [5, 9, 2, 7]
    n = 12
    ref = J.serial_generate(oracle, prompt, n)["generated"]
    for depth in (2, 5):
        for beta in (0.5, 1.0):
            r = J.anderson_generate(oracle, prompt, n, block=6,
                                    depth=depth, beta=beta, topk=8)
            assert r["generated"] == ref, (depth, beta)
            assert r["passes"] == r["soft_passes"] + len(r["history"])


def test_pool_lookup_backoff():
    pool = J.NGramPool(n=4)
    pool.harvest([1, 2, 3, 4, 5, 6])
    assert pool.lookup([9, 1, 2, 3], 3) == [4, 5, 6]
    assert pool.lookup([2, 3], 2) == [4, 5]
    assert pool.lookup([42], 2) == []


CACHE = os.path.join(os.path.dirname(__file__), "..", "shard-cache")
CBIN = os.path.join(os.path.dirname(__file__), "..", "shard-c",
                    "shard_c")


def test_real_model_exact():
    if not (os.path.exists(os.path.join(CACHE, "manifest.json"))
            and os.path.exists(CBIN)):
        print("skip: no shard-cache / shard_c")
        return
    oracle = J.COracle(CBIN, CACHE)
    prompt = [608, 4894, 304, 6918, 357]  # The capital of France is
    n = 8
    ref = J.serial_generate(oracle, prompt, n)
    assert ref["generated"][:2] == [8181, 33], ref["generated"]
    la = J.lookahead_generate(oracle, prompt, n, window=8)
    assert la["generated"] == ref["generated"]
    assert la["passes"] <= n
    jb = J.jacobi_generate(oracle, prompt, n, block=8)
    assert jb["generated"] == ref["generated"]
    print(f"real: serial {n} passes, lookahead {la['passes']}, "
          f"jacobi {jb['passes']}, tokens {ref['generated']}")




# ---------------------------------------------------------- gateway mode
def _gateway_book():
    from cin.shard_gateway import ShardBook
    b = ShardBook(reference_cache="/nonexistent")
    for i, rng in enumerate([[[0, 8]], [[8, 16]], [[16, 24]]]):
        b.register(f"m{i}", f"o{i}", rng, i == 0, i == 2,
                   jacobi=True)
    return b


def test_gateway_jacobi_exact_fake():
    import base64
    from cin import shard as S
    oracle = FakeOracle(5)
    prompt = [3, 1, 4, 1, 5, 9]
    n = 16
    ref = J.serial_generate(oracle, prompt, n)["generated"]
    for window in (4, 8):
        b = _gateway_book()
        job = b.submit(prompt, n, [[0, 8], [8, 16], [16, 24]],
                       audit_rate=0, jacobi_window=window)
        guard = 0
        while job.status == "running":
            guard += 1
            assert guard <= n * 3, "jacobi must lock >=1/pass"
            bi = job.block_idx
            mid = job.assigned[bi]
            task = b.poll(mid)
            assert task and task["jacobi_window"] == window
            dispatch = list(job.tokens) + list(job.guess)
            assert task["T"] == len(dispatch)
            if bi < 2:
                out = base64.b64encode(
                    b"\x01" * (task["T"] *
                               S.iface_bytes_per_token(32))).decode()
                r = b.complete(mid, job.id, job.step, bi,
                               output_b64=out)
            else:
                nts = oracle.argmax_all(dispatch)
                r = b.complete(mid, job.id, job.step, bi,
                               next_token=nts[-1],
                               logits_hash="ab" * 32,
                               next_tokens=nts)
            assert r["accepted"], r
        assert job.status == "done"
        assert job.tokens[len(prompt):] == ref, (window, job.tokens)
        iters = len(job.jacobi_history)
        assert iters <= n
        assert sum(h["locked"] for h in job.jacobi_history) == n
        pub = b.public_job(job)
        assert pub["jacobi_window"] == window
        assert pub["jacobi_iterations"] == iters
        print(f"gateway jacobi W={window}: {n} tokens in "
              f"{iters} iterations")


def test_gateway_jacobi_audit_and_tamper():
    from cin.shard_gateway import ShardBook
    oracle = FakeOracle(2)
    prompt = [7, 7, 7]
    # honest audit passes
    b = ShardBook(reference_cache="/nonexistent")
    b.register("m0", "o0", [[0, 24]], True, True, jacobi=True)
    b.register("m1", "o1", [[0, 24]], True, True, jacobi=True)
    job = b.submit(prompt, 4, [[0, 24]], audit_all=True,
                   jacobi_window=4)
    dispatch = list(job.tokens) + list(job.guess)
    nts = oracle.argmax_all(dispatch)
    mid = job.assigned[0]
    r = b.complete(mid, job.id, 0, 0, next_token=nts[-1],
                   logits_hash="cd" * 32, next_tokens=nts)
    assert r["accepted"] and r["audit"] == "pending", r
    auditor = job.pending_auditor
    task = b.poll(auditor)
    assert task["jacobi_window"] == 4
    r = b.complete(auditor, job.id, 0, 0, next_token=nts[-1],
                   logits_hash="cd" * 32, next_tokens=nts,
                   audit=True)
    assert r["accepted"] and r["audit_ok"], r
    # tampered next_tokens from the worker: auditor recompute
    # disagrees -> cheat flagged, job invalid
    b2 = ShardBook(reference_cache="/nonexistent")
    b2.register("m0", "o0", [[0, 24]], True, True, jacobi=True)
    b2.register("m1", "o1", [[0, 24]], True, True, jacobi=True)
    job2 = b2.submit(prompt, 4, [[0, 24]], audit_all=True,
                     jacobi_window=4)
    dispatch2 = list(job2.tokens) + list(job2.guess)
    nts2 = oracle.argmax_all(dispatch2)
    bad = [(t + 1) % VOCAB for t in nts2]
    mid2 = job2.assigned[0]
    r = b2.complete(mid2, job2.id, 0, 0, next_token=bad[-1],
                    logits_hash="cd" * 32, next_tokens=bad)
    assert r["accepted"], r  # optimistic delivery
    auditor2 = job2.pending_auditor
    r = b2.complete(auditor2, job2.id, 0, 0, next_token=nts2[-1],
                    logits_hash="cd" * 32, next_tokens=nts2,
                    audit=True)
    assert r["accepted"] and not r["audit_ok"], r
    assert not job2.valid and job2.cheat_events
    print("gateway jacobi audit + tamper ok")


def test_gateway_serial_unchanged_and_env_switch():
    b = _gateway_book()
    job = b.submit([1, 2, 3], 1, [[0, 8], [8, 16], [16, 24]],
                   audit_rate=0, jacobi_window=0)
    assert job.jacobi_window == 0 and job.guess == []
    os.environ["CIN_SHARD_JACOBI_WINDOW"] = "4"
    try:
        b2 = _gateway_book()
        job2 = b2.submit([1, 2, 3], 4, [[0, 8], [8, 16], [16, 24]],
                         audit_rate=0)
        assert job2.jacobi_window == 4 and len(job2.guess) == 4
        job3 = b2.submit([1, 2, 3], 4, [[0, 8], [8, 16], [16, 24]],
                         audit_rate=0, jacobi_window=0)
        assert job3.jacobi_window == 0  # explicit param wins
    finally:
        del os.environ["CIN_SHARD_JACOBI_WINDOW"]
    print("serial unchanged + env switch ok")
    # jacobi job with no jacobi-capable head miner fails closed
    from cin.shard_gateway import ShardBook as _SB
    b3 = _SB(reference_cache="/nonexistent")
    b3.register("old", "o", [[0, 24]], True, True)  # no jacobi
    try:
        b3.submit([1, 2, 3], 4, [[0, 24]], audit_rate=0,
                  jacobi_window=4)
        raise AssertionError("must fail closed")
    except ValueError as e:
        assert "jacobi-capable" in str(e), e
    print("jacobi fail-closed ok")



def test_real_gateway_c_miner_jacobi():
    """End-to-end: ShardBook jacobi job driven by a real C-engine
    miner (single block 0:24, embed+head).  Tokens must match
    serial C-oracle generation; iterations <= n."""
    if not (os.path.exists(os.path.join(CACHE, "manifest.json"))
            and os.path.exists(CBIN)):
        print("skip: no shard-cache / shard_c")
        return
    import base64, json, types
    from cin.shard_gateway import ShardBook
    from cin.miner import ShardMinerClient
    os.environ["CIN_SHARD_C_BIN"] = CBIN
    os.environ["CIN_SHARD_C_STRICT"] = "1"
    cfg = types.SimpleNamespace(
        shard_layers="0:24", shard_cache=CACHE, shard_weights=None,
        owner="test", gateway="http://fake", token=None,
        shard_bond_contract=None, key_file=None,
        shard_c_bin=CBIN, shard_endpoint=None)
    miner = ShardMinerClient(cfg, call_fn=lambda *a, **k: {"ok": True},
                             log=lambda *a: None)
    b = ShardBook(reference_cache="/nonexistent")
    b.register("m0", "test", [[0, 24]], True, True, jacobi=True)
    prompt = [608, 4894, 304, 6918, 357]
    n = 8
    job = b.submit(prompt, n, [[0, 24]], audit_rate=0,
                   jacobi_window=8)
    while job.status == "running":
        task = b.poll("m0")
        assert task and task["jacobi_window"] == 8
        inp = base64.b64decode(task["input_b64"])
        res = miner.compute_block(task, inp)
        assert res["engine"] == "c"
        assert len(res["next_tokens"]) == task["T"]
        r = b.complete("m0", job.id, task["step"], 0,
                       next_token=res["next_token"],
                       logits_hash=res["logits_hash"],
                       next_tokens=res["next_tokens"],
                       claimed_input_hash=task["input_hash"],
                       claimed_output_hash=res["output_hash"])
        assert r["accepted"], r
    oracle = J.COracle(CBIN, CACHE)
    ref = J.serial_generate(oracle, prompt, n)["generated"]
    assert job.tokens[len(prompt):] == ref, (job.tokens, ref)
    print(f"real gateway C miner jacobi: {n} tokens in "
          f"{len(job.jacobi_history)} iterations, tokens={ref}")



def test_client_jacobi_fake_peers():
    """Decentralized client direct path with jacobi_window: fake
    peers, head returns next_tokens from the fake oracle."""
    import base64, json, struct, threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from cin import shard as S
    from cin.client import Client, EXPECTED_SPEC_HASH
    oracle = FakeOracle(9)
    stash = {}

    def fake_peer(owner, ranges):
        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _json(self, obj):
                b = json.dumps(obj).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

            def do_GET(self):
                self._json({
                    "owner": owner,
                    "ranges": [list(r) for r in ranges],
                    "embed": any(a == 0 for a, _ in ranges),
                    "head": any(b == 24 for _, b in ranges),
                    "spec_hash": EXPECTED_SPEC_HASH,
                    "engine": "python", "jacobi": True})

            def do_POST(self):
                n = int(self.headers.get("Content-Length", 0))
                task = json.loads(self.rfile.read(n))
                inp = base64.b64decode(task["input_b64"])
                if task["embed"]:
                    stash["tokens"] = json.loads(inp.decode())
                if task["head"]:
                    nts = oracle.argmax_all(stash["tokens"])
                    lh = S.sha256_hex(b"logits")
                    if task.get("jacobi_window"):
                        out_bytes = (
                            struct.pack("<q", task["T"])
                            + struct.pack(f"<{task['T']}q", *nts)
                            + bytes.fromhex(lh))
                        res = {"next_token": nts[-1],
                               "logits_hash": lh,
                               "next_tokens": nts}
                    else:
                        out_bytes = struct.pack("<q", nts[-1]) + \
                            bytes.fromhex(lh)
                        res = {"next_token": nts[-1],
                               "logits_hash": lh}
                else:
                    size = task["T"] * S.iface_bytes_per_token(
                        task["bits"])
                    out = b"\x02" * size
                    out_bytes = out
                    res = {"output_b64":
                           base64.b64encode(out).decode()}
                h = S.block_hash(task["prev_hash"],
                                 task["block_idx"], inp, out_bytes)
                self._json({"owner": owner,
                            "layers": task["layers"],
                            "engine": "python", "elapsed_s": 0.01,
                            "output_hash": h, **res})
        srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=srv.serve_forever,
                         daemon=True).start()
        return srv, f"http://127.0.0.1:{srv.server_address[1]}"

    owners = ["aa" * 32, "bb" * 32, "cc" * 32]
    srvs, urls = [], []
    for owner, rng in zip(owners, [(0, 8), (8, 16), (16, 24)]):
        srv, url = fake_peer(owner, [rng])
        srvs.append(srv)
        urls.append(url)
    try:
        prompt = [11, 22, 33, 44]
        n = 12
        ref = J.serial_generate(oracle, prompt, n)["generated"]
        client = Client(peers=urls, rpc=None, settle=False,
                        allow_unpaid=True, log=lambda *a: None,
                        jacobi_window=8, audit_rate=0)
        result = client.generate(prompt, n)
        assert result["generated_tokens"] == ref, result
        assert result["jacobi_window"] == 8
        assert result["jacobi_iterations"] <= n
        assert sum(h["locked"]
                   for h in result["jacobi_history"]) == n
        print(f"client jacobi fake peers: {n} tokens in "
              f"{result['jacobi_iterations']} iterations")
    finally:
        [s.shutdown() for s in srvs]

if __name__ == "__main__":
    test_exact_vs_serial_fake()
    test_jacobi_block_bound()
    test_anderson_exact_fake()
    test_pool_lookup_backoff()
    test_gateway_jacobi_exact_fake()
    test_gateway_jacobi_audit_and_tamper()
    test_gateway_serial_unchanged_and_env_switch()
    test_client_jacobi_fake_peers()
    print("test_jacobi fake-oracle + gateway OK")
    if "--real" in sys.argv:
        test_real_model_exact()
        test_real_gateway_c_miner_jacobi()
        print("test_jacobi real OK")
