import sys; sys.path.insert(0, ".")
from cin.core import Network, Miner
from cin import verified_core as vc

def mk(net, mid="m1", owner="alice"):
    return net.register(Miner(mid, owner, "RTX 4090", 24, ["qwen3-32b-a3b"]))

def test_rust_backend_is_live():
    # the proved Rust code, not the Python fallback, decides settlement
    assert vc.BACKEND == "rust-ctypes", vc.BACKEND

def test_anti_wash_at_assign_and_settle():
    net = Network(audit_rate=0.0001); mk(net)
    net.submit("alice", "qwen3-32b-a3b", "mine")      # own task: never assigned
    assert net.poll("m1") is None
    # even if a self-dealing task is force-assigned, settlement rejects it
    t = net.submit("alice", "qwen3-32b-a3b", "mine2")
    t.miner_id = "m1"; t.status = "assigned"
    r = net.complete("m1", t.id, "hi", 1000)
    assert not r["accepted"] and r["credits"] == 0 and net.ledger.balance("alice") == 0

def test_no_double_pay():
    net = Network(audit_rate=0.0001); mk(net)
    net.submit("bob", "qwen3-32b-a3b", "hello")
    t = net.poll("m1")
    r1 = net.complete("m1", t["id"], "hi", 1000)
    bal = net.ledger.balance("alice")
    r2 = net.complete("m1", t["id"], "hi", 1000)      # replay
    assert r1["accepted"] and bal == 0.1
    assert not r2["accepted"] and r2["verdict"] == "duplicate" and r2["credits"] == 0
    assert net.ledger.balance("alice") == bal

def test_only_real_demand_pays():
    # canary/audit work pays nothing, however large the claimed output
    net = Network(audit_rate=1.0); mk(net)
    t = net.poll("m1")
    ans = t["prompt"].split("Repeat exactly: ")[-1]
    r = net.complete("m1", t["id"], ans, 10_000_000)
    assert r["accepted"] and r["credits"] == 0 and net.ledger.balance("alice") == 0
    # core level: real_demand=False -> Rejected, balance unchanged
    v, b = vc.adjudicate_reward(False, False, 500, 1000, 1000, 100_000)
    assert v == vc.REJECTED and b == 500

def test_balance_never_negative():
    net = Network(audit_rate=1.0); mk(net)
    net.ledger.credit("alice", 10, "seed")             # slash is 50 > balance 10
    t = net.poll("m1")
    r = net.complete("m1", t["id"], "wrong", 5)
    assert not r["accepted"] and net.ledger.balance("alice") == 0  # floored, not -40
    # repeated failures stay at zero
    t = net.poll("m1"); net.complete("m1", t["id"], "wrong", 5)
    assert net.ledger.balance("alice") == 0
    assert net.ledger.balance_micro("alice") >= 0

def test_reward_bounds_and_integer_ledger():
    # absurd claims rejected by the core, balance untouched
    for bad_tokens in (0, -5, 10_000_001):
        v, b = vc.adjudicate_reward(False, True, 123, bad_tokens, 1000, 100_000)
        assert v == vc.REJECTED and b == 123
    # balance is integer micro-credits; 1000 tok @ qw=1.0 == 0.1 exactly
    net = Network(audit_rate=0.0001); mk(net)
    net.submit("bob", "qwen3-32b-a3b", "hello")
    t = net.poll("m1"); net.complete("m1", t["id"], "hi", 1000)
    assert net.ledger.balance_micro("alice") == 100_000
    assert isinstance(net.ledger.balance_micro("alice"), int)

def test_reputation_floor_blocks_assign():
    net = Network(audit_rate=0.0001); m = mk(net); m.reputation = 0.29
    net.submit("bob", "qwen3-32b-a3b", "hello")
    assert net.poll("m1") is None
    assert vc.adjudicate_assign(False, True, 299) == vc.REJECTED
    assert vc.adjudicate_assign(False, True, 300) == vc.APPLIED
