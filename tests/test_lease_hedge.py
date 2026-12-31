import sys; sys.path.insert(0, ".")
from cin.core import Network, Miner

T0 = 1_000_000.0

def mk(net, mid="m1", owner="alice", watts=300, tok_s=50.0):
    m = net.register(Miner(mid, owner, "RTX 4090", 24, ["qwen3-32b-a3b"],
                           watts=watts, tok_s=tok_s))
    m.last_seen = T0
    return m

def test_lease_assigned_and_expires_back_to_pool():
    net = Network(audit_rate=0.0001); mk(net); mk(net, "m2", "carol")
    t = net.submit("bob", "qwen3-32b-a3b", "hello", max_tokens=100, now=T0)
    got = net.poll("m1", now=T0)
    assert got["id"] == t.id and got["lease_expires"] > T0 and not got["hedge"]
    # expected 100/50=2s, lease = max(5, 2*3)=6s; before expiry m2 gets a
    # hedge copy only after expected duration, not before
    assert net.poll("m2", now=T0 + 1) is None
    # after lease expiry the task is reclaimed; m1 went silent (offline),
    # so m2 can take it fresh
    got2 = net.poll("m2", now=T0 + 100)
    assert got2["id"] == t.id and not got2["hedge"]
    assert net.stats()["leases_reclaimed"] == 1
    # original miner's late completion is rejected, no pay
    r = net.complete("m1", t.id, "late", 1000, now=T0 + 100)
    assert not r["accepted"] and r["credits"] == 0
    assert net.ledger.balance("alice") == 0
    # new holder completes and is paid
    r2 = net.complete("m2", t.id, "hi", 1000, now=T0 + 101)
    assert r2["accepted"] and net.ledger.balance("carol") == 0.1

def test_hedge_copy_first_completion_wins_no_double_pay():
    net = Network(audit_rate=0.0001); mk(net); mk(net, "m2", "carol")
    t = net.submit("bob", "qwen3-32b-a3b", "hello", max_tokens=100, now=T0)
    first = net.poll("m1", now=T0)
    assert first["id"] == t.id
    # expected 2s; at +3s (past expected, inside 6s lease) m2 gets hedge copy
    net.miners["m1"].last_seen = T0 + 3
    hedge = net.poll("m2", now=T0 + 3)
    assert hedge["id"] == t.id and hedge["hedge"]
    assert net.stats()["hedge_copies"] == 1
    # no third copy beyond max_copies
    mk(net, "m3", "dave"); net.miners["m3"].last_seen = T0 + 3
    assert net.poll("m3", now=T0 + 3) is None
    # hedge miner finishes first and is paid; original is duplicate, unpaid
    r = net.complete("m2", t.id, "fast answer", 1000, now=T0 + 4)
    assert r["accepted"] and r["credits"] == 0.1
    r2 = net.complete("m1", t.id, "slow answer", 1000, now=T0 + 5)
    assert not r2["accepted"] and r2["duplicate"] and r2["credits"] == 0
    assert net.ledger.balance("carol") == 0.1 and net.ledger.balance("alice") == 0
    assert net.tasks[t.id].result == "fast answer"
    assert net.miners["m1"].queue == 0 and net.miners["m2"].queue == 0

def test_prefetch_returns_current_plus_next():
    net = Network(audit_rate=0.0001); mk(net)
    a = net.submit("bob", "qwen3-32b-a3b", "one", now=T0)
    b = net.submit("bob", "qwen3-32b-a3b", "two", now=T0)
    c = net.submit("bob", "qwen3-32b-a3b", "three", now=T0)
    got = net.poll("m1", prefetch=1, now=T0)
    assert [g["id"] for g in got] == [a.id, b.id]     # current + next, one RTT
    assert all(g["lease_expires"] > T0 for g in got)
    # default poll stays single-task dict for old miners
    got2 = net.poll("m1", now=T0)
    assert isinstance(got2, dict) and got2["id"] == c.id
    # pool empty: prefetch returns empty list, plain poll None
    assert net.poll("m1", prefetch=2, now=T0) == []
    assert net.poll("m1", now=T0) is None
    # prefetched tasks complete normally, paid once each
    for g in got + [got2]:
        assert net.complete("m1", g["id"], "ok", 1000, now=T0 + 1)["accepted"]
    assert round(net.ledger.balance("alice"), 6) == 0.3
