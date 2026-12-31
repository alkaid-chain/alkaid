import sys; sys.path.insert(0, ".")
from cin.core import Network, Miner

def mk(net, mid="m1", owner="alice", watts=300):
    return net.register(Miner(mid, owner, "RTX 4090", 24, ["qwen3-32b-a3b"], watts=watts))

def test_real_task_pays_quality_weighted():
    net = Network(audit_rate=0.0001); mk(net)
    net.submit("bob", "qwen3-32b-a3b", "hello")
    t = net.poll("m1"); r = net.complete("m1", t["id"], "hi there", 1000)
    assert r["accepted"] and r["credits"] == 0.1 and net.ledger.balance("alice") == 0.1

def test_anti_wash_own_task_not_served():
    net = Network(audit_rate=0.0001); mk(net)
    net.submit("alice", "qwen3-32b-a3b", "mine")   # requester == miner owner
    assert net.poll("m1") is None

def test_canary_catches_cheater_and_slashes():
    net = Network(audit_rate=1.0); m = mk(net); net.ledger.credit("alice", 100, "seed")
    t = net.poll("m1")                              # audit_rate=1 -> canary
    r = net.complete("m1", t["id"], "wrong answer", 5)
    assert not r["accepted"] and m.reputation == 0.5 and net.ledger.balance("alice") == 50

def test_canary_honest_passes():
    net = Network(audit_rate=1.0); mk(net)
    t = net.poll("m1"); ans = t["prompt"].split("Repeat exactly: ")[-1]
    assert net.complete("m1", t["id"], ans, 5)["accepted"]

def test_scheduler_prefers_tokens_per_joule():
    net = Network(audit_rate=0.0001)
    mk(net, "slow", "a", watts=600); mk(net, "fast", "b", watts=150)
    net.submit("bob", "qwen3-32b-a3b", "hello")
    assert net.poll("slow") is None and net.poll("fast") is not None
