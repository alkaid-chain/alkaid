"""Microbatch lane: segmented attention invariance + gateway pool
e2e with real weights. The load-bearing claim: a job computed
inside a shard_batch task produces bit-identical records to the
same job run solo, so audit recompute (always solo) verifies it.
Weight-dependent tests skip when shard-cache/ is absent."""
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cin import shard as S
from cin.shard_gateway import ShardBook

CACHE = os.path.join(os.path.dirname(__file__), "..", "shard-cache")
BLOCKS = [[0, 8], [8, 16], [16, 24]]
PROMPTS = [[608, 4894, 304, 6918, 357], [1, 2, 3],
           [42, 43, 44, 45, 46, 47, 48]]


def test_segment_invariance():
    if not os.path.exists(os.path.join(CACHE, "manifest.json")):
        print("skip: no shard-cache"); return
    sw = S.ShardWeights(CACHE)
    segs = [len(p) for p in PROMPTS]
    cat = [t for p in PROMPTS for t in p]
    solo = [S.block_forward(sw, 0, 8, None, embed_tokens=p)
            for p in PROMPTS]
    bat = S.block_forward(sw, 0, 8, None, embed_tokens=cat,
                          segments=segs)
    off = 0
    for p, y in zip(PROMPTS, solo):
        assert (bat[off:off + len(p)] == y).all()
        off += len(p)
    xs = [S.iface_decode(S.iface_encode(y, 8), len(p), 8)
          for p, y in zip(PROMPTS, solo)]
    solo_h = [S.block_forward(sw, 16, 24, x, head=True) for x in xs]
    toks, logits = S.block_forward(
        sw, 16, 24, np.concatenate(xs), head=True, segments=segs)
    assert toks == [t for t, _ in solo_h]
    lg = np.frombuffer(logits, dtype="<i8").reshape(sum(segs), -1)
    off = 0
    for p, (_, lb) in zip(PROMPTS, solo_h):
        assert (lg[off:off + len(p)] ==
                np.frombuffer(lb, dtype="<i8").reshape(len(p), -1)).all()
        off += len(p)
    print("segment invariance ok", toks)


def _miner_client(mid, sw, book):
    from cin.miner import ShardMinerClient
    c = object.__new__(ShardMinerClient)
    c.mid, c.sw, c.S = mid, sw, S
    c.log = lambda *a: None
    class Cfg: gateway = "inproc"; owner = "o-" + mid
    c.cfg = Cfg()
    def gw(url, data=None, timeout=30):
        if url.endswith("/shard/reject"):
            return book.reject(data["miner_id"], data["job_id"],
                               data["step"], data["block_idx"],
                               data.get("reason", ""),
                               data.get("got_input_hash"))
        raise AssertionError(url)
    c._gw = gw
    return c


def test_batch_lane_e2e():
    if not os.path.exists(os.path.join(CACHE, "manifest.json")):
        print("skip: no shard-cache"); return
    sw = S.ShardWeights(CACHE)
    book = ShardBook(reference_cache="/nonexistent")
    book.batch_wait_s = 0.0  # flush on first poll
    clients = {}
    for i, rng in enumerate(BLOCKS):
        mid = f"bm{i}"
        book.register(mid, f"bo{i}", [rng], i == 0, i == 2,
                      batch=True)
        clients[mid] = _miner_client(mid, sw, book)
    jobs = [book.submit(p, 2, BLOCKS, bits=8, audit_rate=0,
                        batch=True) for p in PROMPTS]
    # latency-lane job must not pool: its task is queued at once
    lat = book.submit([9, 9], 1, BLOCKS, bits=8, audit_rate=0)
    assert any(t.get("kind") == "shard" and t["job_id"] == lat.id
               for t in book.miners[lat.assigned[0]].queue)
    # drive: poll miners, compute batch tasks, complete per item;
    # the latency job rides the same loop via compute_block
    import base64, hashlib
    deadline = time.time() + 300
    while time.time() < deadline and not all(
            j.status == "done" for j in jobs + [lat]):
        progressed = False
        for mid, client in clients.items():
            task = book.poll(mid)
            if not task:
                continue
            progressed = True
            if task["kind"] == "shard_batch":
                items = client.compute_batch(task)
                r = book.complete_batch(mid, items)
                assert r["accepted"], r
            elif task["kind"] == "shard":
                inp = base64.b64decode(task["input_b64"])
                res = client.compute_block(task, inp)
                r = book.complete(
                    mid, task["job_id"], task["step"],
                    task["block_idx"], res.get("output_b64"),
                    res.get("next_token"), res.get("logits_hash"),
                    claimed_input_hash=hashlib.sha256(inp).hexdigest(),
                    claimed_output_hash=res.get("output_hash"))
                assert r["accepted"], r
            else:
                raise AssertionError(task["kind"])
        if not progressed:
            time.sleep(0.05)
    for job, prompt in zip(jobs, PROMPTS):
        assert job.status == "done", (job.status, job.error)
        ref, _ = S.reference_generate(sw, prompt, 2,
                                      blocks=[tuple(b) for b in BLOCKS],
                                      bits=8)
        assert job.tokens == ref, (job.tokens, ref)
        assert job.batched_blocks == 6, job.batched_blocks
        assert all(r["batched"] for r in job.records)
    assert lat.status == "done" and lat.batched_blocks == 0
    print("batch lane e2e ok",
          [j.tokens[len(p):] for j, p in zip(jobs, PROMPTS)])


if __name__ == "__main__":
    test_segment_invariance()
    test_batch_lane_e2e()
    print("test_batch_lane OK")
