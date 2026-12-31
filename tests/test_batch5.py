"""Batch5: H4 owner signature, H5 canary pool, M8/M11, re-register."""
import os, random, sys, time
os.environ.setdefault("CIN_ALLOW_ANON", "1")
sys.path.insert(0, ".")
import cin.gateway as gw
from cin.chain import Keypair
from cin.core import Network, Miner, make_canary_prompt, _norm
from cin.miner import _mock_solve

def test_owner_signature():
    kp = Keypair(b"\x07" * 32)
    owner = kp.account.hex()
    ts = int(time.time())
    msg = f"ALKAID-MINER-REGISTER-v1|{owner}|m1|{ts}".encode()
    d = {"id": "m1", "owner": owner, "owner_ts": ts,
         "owner_sig": kp.sign(msg).hex()}
    assert gw._check_owner_signature(d) is None
    bad = {**d, "owner_sig": Keypair(b"\x08" * 32).sign(msg).hex()}
    assert gw._check_owner_signature(bad) is not None
    stale = {**d, "owner_ts": ts - 10000}
    assert gw._check_owner_signature(stale) is not None
    print("PASS owner signature")

def test_canary_pool_realistic_and_solvable():
    rng = random.Random(42)
    seen = set()
    for _ in range(200):
        prompt, expected = make_canary_prompt(rng)
        assert "CANARY" not in prompt
        seen.add(prompt[:6])
        solved = _mock_solve(prompt)
        assert solved is not None and _norm(expected) in _norm(solved), \
            (prompt, expected, solved)
    assert len(seen) >= 6, seen
    print("PASS canary pool 200/200 mock-solvable, no CANARY marker")

def test_reregister_preserves_reputation():
    net = Network()
    m = Miner("m1", "alice", "g", 24, ["minicpm5-1b"])
    net.register(m)
    m.reputation = 0.4; m.done = 7; m.failed = 3
    net.register(Miner("m1", "alice", "g2", 24, ["minicpm5-1b"]))
    assert net.miners["m1"].reputation == 0.4
    assert net.miners["m1"].done == 7 and net.miners["m1"].failed == 3
    try:
        net.register(Miner("m1", "mallory", "g", 24, ["minicpm5-1b"]))
        assert False, "hijack accepted"
    except ValueError:
        pass
    print("PASS re-register preserves, hijack rejected")

def test_prefetch_cap_and_online_reward():
    net = Network(audit_rate=0.0, online_reward_interval_s=10)
    m = Miner("m1", "alice", "g", 24, ["minicpm5-1b"])
    net.register(m)
    for i in range(30):
        net.submit("bob", "minicpm5-1b", f"q{i}", 64)
    tasks = net.poll("m1", prefetch=100000)
    assert len(tasks) <= 9, len(tasks)
    # canary-only / no real work: no online reward
    net2 = Network(audit_rate=0.0, online_reward_interval_s=10)
    m2 = Miner("m2", "carol", "g", 24, ["minicpm5-1b"])
    m2.canary_pass = 5; m2.done = 0
    net2.register(m2)
    t0 = time.time()
    m2.last_seen = t0
    net2._online_reward(m2, t0 + 25)
    assert net2.online_rewards == 0
    print("PASS prefetch cap <=9, canary-only online reward = 0")

if __name__ == "__main__":
    test_owner_signature()
    test_canary_pool_realistic_and_solvable()
    test_reregister_preserves_reputation()
    test_prefetch_cap_and_online_reward()
    print("all batch5 tests pass")
