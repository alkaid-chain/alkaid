import sys; sys.path.insert(0, ".")
from cin.core import Network, Miner

def mk(net, mid, owner, tok_s, watts=300):
    return net.register(Miner(mid, owner, "mock", 24, ["qwen3-32b-a3b"],
                              tok_s=tok_s, watts=watts))

def test_slow_miner_not_starved_fast_still_largest():
    # stride shares ~ proportional to weight (6:2:1): fast keeps the
    # largest share, but medium/slow get real work instead of ~0
    net = Network(audit_rate=0.0001)
    mk(net, "fast", "a", 3200); mk(net, "med", "b", 1067); mk(net, "slow", "c", 533)
    for i in range(100):
        net.submit(f"user-{i}", "qwen3-32b-a3b", f"q{i}", max_tokens=32)
    got = {"fast": 0, "med": 0, "slow": 0}
    while sum(got.values()) < 100:
        progressed = False
        for mid in ("fast", "med", "slow"):
            t = net.poll(mid)
            if t:
                got[mid] += 1; progressed = True
                assert net.complete(mid, t["id"], "ok", 32)["accepted"]
        assert progressed, f"scheduler stalled: {got}"
    assert got["slow"] > 5, got
    assert got["med"] > got["slow"], got
    assert got["fast"] > got["med"] and got["fast"] >= 50, got

def test_queue_depth_gate_yields_to_shallow_miner():
    # fast miner already holding a full queue yields to idle slow miner
    net = Network(audit_rate=0.0001)
    fast = mk(net, "fast", "a", 3200); mk(net, "slow", "c", 533)
    fast.queue = net.sched_queue_cap
    net.submit("bob", "qwen3-32b-a3b", "hello")
    t = net.poll("slow")
    assert t is not None

def test_absent_chosen_miner_does_not_block_work():
    # ghost miner registered then vanished; its low stride pass must not
    # starve present miners beyond the grace period
    import time
    net = Network(audit_rate=0.0001)
    ghost = mk(net, "ghost", "g", 3200); mk(net, "slow", "c", 533)
    ghost.last_seen = time.time() - 5      # absent, but inside online window
    net.submit("bob", "qwen3-32b-a3b", "hello")
    assert net.poll("slow") is not None

def test_low_reputation_miner_gets_no_canary():
    # below the 0.3 floor: already judged dead, audit rounds not wasted
    net = Network(audit_rate=1.0)
    m = mk(net, "m1", "alice", 50); m.reputation = 0.29
    assert net.poll("m1") is None
    assert not [t for t in net.tasks.values() if t.kind == "canary"]

def test_reputation_at_floor_still_gets_canary():
    net = Network(audit_rate=1.0)
    m = mk(net, "m1", "alice", 50); m.reputation = 0.3
    t = net.poll("m1")
    assert t is not None and "Repeat exactly: CANARY-" in t["prompt"]
