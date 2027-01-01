"""Async shard audit tests: optimistic delivery, hop hash-chain
verification, post-hoc slash + invalid marking. Fake outputs."""
import base64, hashlib, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cin.shard_gateway import ShardBook
from cin import shard as S
from cin.miner import verify_hop

LOGITS = "ab" * 32

def book(n=3, **kw):
    b = ShardBook(reference_cache="/nonexistent", **kw)
    for i in range(n):
        b.register(f"m{i}", f"owner{i}", [[0, 24]], True, True)
    return b

def fake_out(job):
    n = len(job.tokens) * S.iface_bytes_per_token(job.bits)
    return base64.b64encode(b"\x01" * n).decode()

def test_optimistic_delivery_settle_held():
    b = book(3)
    job = b.submit([1, 2], 2, [[0, 24]], audit_all=True)
    worker = job.assigned[0]
    for step in range(2):
        r = b.complete(worker, job.id, step, 0, next_token=42,
                       logits_hash=LOGITS)
        assert r["accepted"] and r["audit"] == "pending", r
    # delivered (both tokens) while both audits still pending
    assert job.status == "done" and job.tokens[2:] == [42, 42]
    assert len(job.pending_audits) == 2 and job.settle_held
    assert not job.settlements and job.valid
    pub = b.public_job(job)
    assert pub["valid"] and pub["audits_pending"] == 2
    for step in range(2):
        auditor = job.pending_audits[(step, 0)]["auditor"]
        r = b.complete(auditor, job.id, step, 0, next_token=42,
                       logits_hash=LOGITS, audit=True)
        assert r["accepted"] and r["audit_ok"], r
    assert not job.settle_held and job.settlements and job.valid
    print("optimistic delivery ok")

def test_pipeline_advances_while_audit_pending():
    # 3 blocks: block0 audit pending must not stall blocks 1,2
    b = ShardBook(reference_cache="/nonexistent")
    for i in range(6):
        b.register(f"m{i}", f"o{i}", [[0, 8], [8, 16], [16, 24]],
                   True, True)
    job = b.submit([1, 2, 3], 1, [[0, 8], [8, 16], [16, 24]],
                   audit_all=True)
    r = b.complete(job.assigned[0], job.id, 0, 0,
                   output_b64=fake_out(job))
    assert r["audit"] == "pending" and job.block_idx == 1, r
    r = b.complete(job.assigned[1], job.id, 0, 1,
                   output_b64=fake_out(job))
    assert r["accepted"] and job.block_idx == 2, r
    r = b.complete(job.assigned[2], job.id, 0, 2, next_token=7,
                   logits_hash=LOGITS)
    assert job.status == "done" and len(job.pending_audits) == 3
    print("pipeline advances ok")

def test_hop_tamper_rejected_by_next_miner():
    b = ShardBook(reference_cache="/nonexistent")
    for i in range(4):
        b.register(f"m{i}", f"o{i}", [[0, 8], [8, 16], [16, 24]],
                   True, True)
    job = b.submit([1, 2, 3], 1, [[0, 8], [8, 16], [16, 24]],
                   audit_all=False, audit_rate=0)
    b.complete(job.assigned[0], job.id, 0, 0, output_b64=fake_out(job))
    nxt = job.assigned[1]
    task = b.poll(nxt)
    assert task["block_idx"] == 1 and task["prev_hash"]
    inp = base64.b64decode(task["input_b64"])
    ok, _ = verify_hop(task, inp)
    assert ok
    tampered = bytes([inp[0] ^ 1]) + inp[1:]
    ok, reason = verify_hop(task, tampered)
    assert not ok and "input_hash" in reason, reason
    # tamperer also fixes input_hash: chain proof still catches it
    task2 = dict(task, input_hash=hashlib.sha256(tampered).hexdigest())
    ok, reason = verify_hop(task2, tampered)
    assert not ok and "chain" in reason, reason
    # miner rejects -> gateway records + redispatches the block
    r = b.reject(nxt, job.id, 0, 1, reason=reason,
                 got_input_hash=hashlib.sha256(tampered).hexdigest())
    assert r["accepted"] and "redispatched" in r["action"], r
    assert job.hop_rejects and b.miners[nxt].hop_rejects == 1
    task3 = b.poll(nxt)
    assert task3 and task3["block_idx"] == 1
    ok, _ = verify_hop(task3, base64.b64decode(task3["input_b64"]))
    assert ok
    # second reject from same miner -> reassigned to another miner
    r = b.reject(nxt, job.id, 0, 1, reason="again")
    assert "reassigned" in r["action"], r
    assert job.assigned[1] != nxt
    print("hop tamper rejected ok")

def test_claimed_input_hash_mismatch_rejected():
    b = book(3)
    job = b.submit([1, 2], 1, [[0, 24]], audit_all=False,
                   audit_rate=0)
    worker = job.assigned[0]
    r = b.complete(worker, job.id, 0, 0, next_token=42,
                   logits_hash=LOGITS,
                   claimed_input_hash="00" * 32)
    assert not r["accepted"] and "input_hash" in r["error"], r
    assert job.status == "running" and not job.records
    assert job.hop_rejects
    # correct completion afterwards still works
    inp = json.dumps([1, 2]).encode()
    r = b.complete(worker, job.id, 0, 0, next_token=42,
                   logits_hash=LOGITS,
                   claimed_input_hash=hashlib.sha256(inp).hexdigest())
    assert r["accepted"] and job.status == "done", r
    print("claimed input hash ok")

def test_audit_failure_slash_and_invalid():
    import cin.chain as chain
    calls = []
    orig_status, orig_action = chain.bond_status, chain.bond_action
    chain.bond_status = lambda cid: {"found": True,
                                     "amount_micro": 500000}
    chain.bond_action = lambda *a: calls.append(a)
    try:
        b = ShardBook(reference_cache="/nonexistent")
        b.register("bad", "badowner", [[0, 24]], True, True,
                   bond_contract_id=7)
        b.register("good", "goodowner", [[0, 24]], True, True)
        job = b.submit([1, 2], 1, [[0, 24]], audit_all=True)
        # force the bonded miner to be the worker
        if job.assigned[0] != "bad":
            job.assigned[0] = "bad"
        r = b.complete("bad", job.id, 0, 0, next_token=99,
                       logits_hash=LOGITS)
        assert r["accepted"] and job.status == "done"  # optimistic
        auditor = job.pending_auditor
        assert auditor == "good", auditor
        r = b.complete(auditor, job.id, 0, 0, next_token=42,
                       logits_hash=LOGITS, audit=True)
        assert r["accepted"] and not r["audit_ok"], r
        # post-hoc: slash + invalid + no settlement to cheater
        assert calls == [("slash", 7, 500000)], calls
        assert b.miners["bad"].cheats == 1
        assert not job.valid and "audit failed" in job.invalid_reason
        assert job.cheat_events[0]["slashed_micro"] == 500000
        assert not any(s["owner"] == "badowner"
                       for s in job.settlements)
        pub = b.public_job(job)
        assert pub["valid"] is False and pub["invalid_reason"]
    finally:
        chain.bond_status, chain.bond_action = orig_status, orig_action
    print("audit failure slash+invalid ok")

def test_audit_failure_mid_job_stops_invalid():
    b = book(4)
    job = b.submit([1, 2], 5, [[0, 24]], audit_all=True)
    worker = job.assigned[0]
    b.complete(worker, job.id, 0, 0, next_token=99, logits_hash=LOGITS)
    auditor = job.pending_auditor
    r = b.complete(auditor, job.id, 0, 0, next_token=42,
                   logits_hash=LOGITS, audit=True)
    assert not r["audit_ok"]
    assert job.status == "invalid" and not job.valid
    print("mid-job invalid ok")

def test_reference_audit_background():
    b = book(1)
    b._ref = object()  # pretend reference cache present
    b.reference = lambda: b._ref
    def slow_ok(job, rec, inp, out, tokens):
        time.sleep(0.4)
        return True
    b._reference_ok = slow_ok
    job = b.submit([1, 2], 1, [[0, 24]], audit_all=True)
    worker = job.assigned[0]
    t0 = time.time()
    r = b.complete(worker, job.id, 0, 0, next_token=42,
                   logits_hash=LOGITS)
    dt = time.time() - t0
    assert r["audit"] == "reference-async" and dt < 0.2, (r, dt)
    assert job.status == "done" and job.settle_held
    for _ in range(50):
        if not job.pending_audits:
            break
        time.sleep(0.1)
    assert not job.pending_audits and job.settlements and job.valid
    assert job.audits[0]["mode"] == "reference"
    print(f"reference background ok (complete {dt*1000:.0f}ms)")

def test_audit_timeout_reassigned():
    b = book(4, audit_timeout_s=10)
    job = b.submit([1, 2], 1, [[0, 24]], audit_all=True)
    worker = job.assigned[0]
    b.complete(worker, job.id, 0, 0, next_token=42, logits_hash=LOGITS)
    first = job.pending_auditor
    b._sweep(now=time.time() + 11)
    assert b.miners[first].audit_timeouts == 1
    info = job.pending_audits[(0, 0)]
    assert info["auditor"] not in (first, worker), info
    r = b.complete(info["auditor"], job.id, 0, 0, next_token=42,
                   logits_hash=LOGITS, audit=True)
    assert r["audit_ok"] and job.settlements
    print("audit timeout reassigned ok")

def test_block_timeout_reassigned():
    b = book(3, task_timeout_s=10)
    job = b.submit([1, 2], 1, [[0, 24]], audit_all=False,
                   audit_rate=0)
    first = job.assigned[0]
    b._sweep(now=time.time() + 11)  # miner dropped the task
    assert job.assigned[0] != first
    assert job.hop_rejects[-1]["reason"] == "block dispatch timeout"
    r = b.complete(job.assigned[0], job.id, 0, 0, next_token=42,
                   logits_hash=LOGITS)
    assert r["accepted"] and job.status == "done"
    print("block timeout reassigned ok")

def test_retro_cheat_invalid():
    b = book(1)
    job = b.submit([1, 2], 1, [[0, 24]], audit_all=True)
    worker = job.assigned[0]
    b.complete(worker, job.id, 0, 0, next_token=99, logits_hash=LOGITS)
    assert job.status == "done" and len(job.deferred_audits) == 1
    b.register("m9", "owner9", [[0, 24]], True, True)
    task = b.poll("m9")
    assert task["kind"] == "shard_retro_audit"
    r = b.complete("m9", job.id, 0, 0, next_token=42,
                   logits_hash=LOGITS, audit=True)
    assert not r["audit_ok"] and not job.valid
    assert b.miners[worker].cheats == 1
    assert not job.settlements
    print("retro cheat invalid ok")

if __name__ == "__main__":
    test_optimistic_delivery_settle_held()
    test_pipeline_advances_while_audit_pending()
    test_hop_tamper_rejected_by_next_miner()
    test_claimed_input_hash_mismatch_rejected()
    test_audit_failure_slash_and_invalid()
    test_audit_failure_mid_job_stops_invalid()
    test_reference_audit_background()
    test_audit_timeout_reassigned()
    test_block_timeout_reassigned()
    test_retro_cheat_invalid()
    print("ALL PASS (10 tests)")
