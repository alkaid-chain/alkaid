"""Regression: formal-model findings (settle overpay, identity) +
deferred audit coverage. No weights needed: fake block outputs."""
import base64, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cin.shard_gateway import ShardBook
from cin import shard as S

def fake_out(job):
    n = len(job.tokens) * S.iface_bytes_per_token(job.bits)
    return base64.b64encode(b"\x01" * n).decode()

def book_with(n_miners=1):
    b = ShardBook(reference_cache="/nonexistent")
    for i in range(n_miners):
        b.register(f"m{i}", f"owner{i}", [[0, 24]], True, True)
    return b

def run_job(b, audit_all=True):
    job = b.submit([1, 2, 3], 1, [[0, 24]], bits=32,
                   audit_all=audit_all)
    mid = job.assigned[0]
    r = b.complete(mid, job.id, 0, 0, next_token=42,
                   logits_hash="ab" * 32)
    return job, r

def test_identity_submit():
    b = book_with(2)
    job = b.submit([1, 2], 1, [[0, 24]], audit_all=False, audit_rate=0)
    other = "m1" if job.assigned[0] == "m0" else "m0"
    r = b.complete(other, job.id, 0, 0, next_token=1,
                   logits_hash="ab" * 32)
    assert not r["accepted"] and "assigned" in r["error"], r
    print("identity submit ok")

def test_identity_audit():
    b = book_with(3)
    job = b.submit([1, 2], 1, [[0, 24]], audit_all=True)
    mid = job.assigned[0]
    r = b.complete(mid, job.id, 0, 0, next_token=42,
                   logits_hash="ab" * 32)
    # async audit: delivery completes immediately, audit in parallel
    assert r["accepted"] and r["audit"] == "pending", r
    assert job.status == "done" and job.settle_held
    assert len(job.pending_audits) == 1
    wrong = [m for m in ("m0", "m1", "m2")
             if m not in (mid, job.pending_auditor)][0]
    r = b.complete(wrong, job.id, 0, 0, next_token=42,
                   logits_hash="ab" * 32, audit=True)
    assert not r["accepted"] and "auditor" in r["error"], r
    r = b.complete(job.pending_auditor, job.id, 0, 0, next_token=42,
                   logits_hash="ab" * 32, audit=True)
    assert r["accepted"] and r["audit_ok"], r
    assert not job.settle_held and job.settlements
    print("identity audit ok")

def test_deferred_audit_holds_settle_then_releases():
    b = book_with(1)
    job, r = run_job(b)
    assert job.status == "done" and job.settle_held, job.audits
    assert len(job.deferred_audits) == 1 and not job.settlements
    # second miner registers -> retro audit dispatched
    b.register("m9", "owner9", [[0, 24]], True, True)
    task = b.poll("m9")
    assert task and task["kind"] == "shard_retro_audit", task
    assert "expected_output_hash" not in task, task
    # wrong auditor rejected
    r = b.complete("m0", job.id, 0, 0, next_token=42,
                   logits_hash="ab" * 32, audit=True)
    assert not r["accepted"], r
    r = b.complete("m9", job.id, 0, 0, next_token=42,
                   logits_hash="ab" * 32, audit=True)
    assert r["accepted"] and r["audit_ok"], r
    assert not job.settle_held and job.settlements, job.settlements
    total = sum(s["payment_micro"] for s in job.settlements)
    assert total >= 2000
    print("deferred audit ok, settled", total)

def test_settle_sum_exact():
    # multi-owner split: sum must equal total quote exactly
    b = ShardBook(reference_cache="/nonexistent")
    for i, rng in enumerate([[[0, 8]], [[8, 16]], [[16, 24]]]):
        b.register(f"m{i}", f"o{i}", rng, i == 0, i == 2)
    job = b.submit([1, 2, 3], 2, [[0, 8], [8, 16], [16, 24]],
                   audit_all=False, audit_rate=0)
    for step in range(2):
        for bi in range(3):
            mid = job.assigned[bi]
            if bi < 2:
                r = b.complete(mid, job.id, step, bi,
                               output_b64=fake_out(job))
            else:
                r = b.complete(mid, job.id, step, bi, next_token=7,
                               logits_hash="cd" * 32)
            assert r["accepted"], r
    assert job.status == "done"
    from cin.chain import price_micro
    total_pay = max(price_micro(S.MODEL_NAME, 3, 2), 2000 * 3)
    got = sum(s["payment_micro"] for s in job.settlements)
    assert got == total_pay, (got, total_pay, job.settlements)
    print("settle sum exact", got)

if __name__ == "__main__":
    test_identity_submit(); test_identity_audit()
    test_deferred_audit_holds_settle_then_releases()
    test_settle_sum_exact()
    print("ALL PASS")
