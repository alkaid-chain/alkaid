import sys; sys.path.insert(0, ".")
from cin.fingerprint import fingerprint, fingerprint_text, verify, challenge_segment
from cin.core import Network, Miner

def test_chain_segments_and_verify():
    toks = list(range(100))
    fp = fingerprint(toks, "qwen3-32b-a3b", seed=7, task_id="t1", prompt="hi")
    assert len(fp["chain"]) == 4 and fp["n_tokens"] == 100  # 32*3+4
    assert verify(fp, toks, task_id="t1", prompt="hi")
    assert challenge_segment(fp, toks, 2, task_id="t1", prompt="hi")

def test_tamper_detected_anywhere():
    toks = list(range(100))
    fp = fingerprint(toks, "m", task_id="t1", prompt="hi")
    bad = toks[:]; bad[70] ^= 1                      # tamper in segment 2
    assert not verify(fp, bad, task_id="t1", prompt="hi")
    assert challenge_segment(fp, bad, 0, task_id="t1", prompt="hi")   # earlier seg ok
    assert not challenge_segment(fp, bad, 2, task_id="t1", prompt="hi")
    assert not challenge_segment(fp, bad, 3, task_id="t1", prompt="hi")  # chain propagates
    assert not verify(fp, toks, task_id="OTHER", prompt="hi")  # no replay across tasks
    assert not verify(fp, toks + [1], task_id="t1", prompt="hi")  # length bound
    assert not challenge_segment(fp, toks, 99, task_id="t1", prompt="hi")

def test_text_fallback_roundtrip():
    fp = fingerprint_text("hello world " * 20, "m", task_id="t", prompt="p")
    assert verify(fp, list("hello world " * 20), task_id="t", prompt="p")
    assert not verify(fp, list("hello world " * 19 + "x"), task_id="t", prompt="p")

def test_network_audit_mismatch_slashes_like_canary():
    net = Network(audit_rate=0.0001)
    m = net.register(Miner("m1", "alice", "RTX 4090", 24, ["qwen3-32b-a3b"]))
    net.ledger.credit("alice", 100, "seed")
    t = net.submit("bob", "qwen3-32b-a3b", "hello")
    got = net.poll("m1")
    # miner commits fingerprint of a DIFFERENT text than submitted (cheat)
    fp = fingerprint_text("fake output", "qwen3-32b-a3b",
                          task_id=got["id"], prompt="hello")
    r = net.complete("m1", got["id"], "real submitted text", 100,
                     fingerprint=fp)
    assert r["accepted"]
    v = net.audit_fingerprint(got["id"], 0)
    assert not v["ok"] and m.reputation == 0.5
    assert net.tasks[got["id"]].status == "audited-fail"

def test_network_audit_honest_passes():
    net = Network(audit_rate=0.0001)
    m = net.register(Miner("m1", "alice", "RTX 4090", 24, ["qwen3-32b-a3b"]))
    t = net.submit("bob", "qwen3-32b-a3b", "hello")
    got = net.poll("m1")
    fp = fingerprint_text("honest answer", "qwen3-32b-a3b",
                          task_id=got["id"], prompt="hello")
    net.complete("m1", got["id"], "honest answer", 100, fingerprint=fp)
    assert net.audit_fingerprint(got["id"], 0)["ok"] and m.reputation == 1.0
