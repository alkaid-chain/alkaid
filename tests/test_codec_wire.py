"""ALC1 codec transport wiring (impl-3 merge): gateway/miner/client
negotiation, grey switch default off, hashes canonical."""
import base64, hashlib, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cin import shard as S
from cin.shard_gateway import ShardBook


def test_raw_frame_byte_preserving():
    rng = np.random.default_rng(7)
    for bits in (32, 12, 8):
        for T in (1, 8, 33):
            x = (rng.standard_normal((T, S.H)) * 65536).astype(np.int64)
            raw = S.iface_encode(x, bits)
            fr = S.comp_encode_raw(raw, T, bits)
            assert S.comp_decode_raw(fr, T, bits) == raw, (bits, T)
            assert len(fr) < len(raw) + 32
    print("raw frame byte-preserving ok")


def _book(comp=True):
    b = ShardBook(reference_cache="/nonexistent")
    for i, rng in enumerate([[[0, 8]], [[8, 16]], [[16, 24]]]):
        b.register(f"m{i}", f"o{i}", rng, i == 0, i == 2,
                   jacobi=True, comp=comp)
        b.register(f"a{i}", f"ao{i}", rng, i == 0, i == 2,
                   jacobi=True, comp=comp)
    return b


def _run_job(b, bits=8, audit_all=True):
    job = b.submit([10, 20, 30, 40], 2, [[0, 8], [8, 16], [16, 24]],
                   bits=bits, audit_rate=0, audit_all=audit_all)
    seen = {"in_comp": 0, "out_comp": 0, "wire": 0, "raw": 0}
    for _ in range(200):
        if job.status == "done" and not job.pending_audits:
            break
        progressed = False
        for mid in list(b.miners):
            task = b.poll(mid)
            if not task:
                continue
            progressed = True
            inp = base64.b64decode(task["input_b64"])
            seen["wire"] += len(inp)
            if task.get("input_comp"):
                seen["in_comp"] += 1
                inp = S.comp_decode_raw(inp, task["T"], task["bits"])
            seen["raw"] += len(inp)
            assert hashlib.sha256(inp).hexdigest() == task["input_hash"]
            audit = task["kind"] != "shard"
            if task["head"]:
                r = b.complete(mid, job.id, task["step"],
                               task["block_idx"], next_token=42,
                               logits_hash="ab" * 32, audit=audit,
                               claimed_input_hash=task["input_hash"])
            else:
                # deterministic compressible canonical output
                canon = bytes([task["block_idx"] + 1]) * (
                    task["T"] * S.iface_bytes_per_token(task["bits"]))
                out, oc = canon, False
                if task.get("output_comp"):
                    seen["out_comp"] += 1
                    out = S.comp_encode_raw(canon, task["T"],
                                            task["bits"])
                    oc = True
                r = b.complete(
                    mid, job.id, task["step"], task["block_idx"],
                    output_b64=base64.b64encode(out).decode(),
                    audit=audit, output_comp=oc,
                    claimed_input_hash=task["input_hash"],
                    claimed_output_hash=S.block_hash(
                        task["prev_hash"], task["block_idx"], inp, canon))
            assert r["accepted"], r
        assert progressed, "job stuck"
    assert job.status == "done" and job.valid, (job.status, job.error)
    assert all(a["ok"] for a in job.audits if a["ok"] is not None)
    return job, seen


def test_gateway_comp_on_and_off():
    os.environ.pop("CIN_SHARD_COMP", None)
    job, seen = _run_job(_book())
    assert seen["in_comp"] == 0 and seen["out_comp"] == 0, seen
    os.environ["CIN_SHARD_COMP"] = "1"
    try:
        job2, seen2 = _run_job(_book())
        assert seen2["in_comp"] >= 2 and seen2["out_comp"] >= 2, seen2
        # same canonical hash chain with and without compression
        assert [r["output_hash"] for r in job.records] == \
            [r["output_hash"] for r in job2.records]
        # old miner (no comp declared) never gets compressed tasks
        job3, seen3 = _run_job(_book(comp=False))
        assert seen3["in_comp"] == 0 and seen3["out_comp"] == 0
    finally:
        del os.environ["CIN_SHARD_COMP"]
    print("gateway comp on/off + hash invariance ok", seen2)


def test_client_peer_comp_flag():
    from cin.client import Peer, Client
    p = Peer("http://127.0.0.1:9", {"owner": "ab", "ranges": [[0, 8]],
             "comp": True}, "static")
    assert p.comp and p.public()["comp"]
    c = Client(peers=(), bootstrap=None, rpc=None, settle=False)
    assert c.comp is False  # grey switch default off
    c2 = Client(peers=(), bootstrap=None, rpc=None, settle=False,
                comp=True)
    assert c2.comp == S.comp_available()
    print("client comp flag ok")


if __name__ == "__main__":
    test_raw_frame_byte_preserving()
    test_gateway_comp_on_and_off()
    test_client_peer_comp_flag()
    print("ALL PASS (3 tests)")
