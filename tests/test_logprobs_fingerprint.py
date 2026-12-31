import sys; sys.path.insert(0, ".")
from cin.fingerprint import (fingerprint_logprobs, verify, challenge_segment,
                             audit_verdict, extract_logprobs, logprobs_match,
                             quantize_logprob)
from cin.core import Network, Miner
import types
from cin.miner import run_engine

PIECES = [f"tok{i} " for i in range(70)]
LPS = [-0.123 - i * 0.01 for i in range(70)]
TEXT = "".join(PIECES)

def test_logprobs_generate_verify():
    fp = fingerprint_logprobs(PIECES, LPS, "m", task_id="t1", prompt="hi")
    assert fp["kind"] == "logprobs" and len(fp["chain"]) == 3
    assert fp["qlps"][0] == quantize_logprob(-0.123) == -12
    assert verify(fp, PIECES, task_id="t1", prompt="hi", logprobs=LPS)
    # core-audit path: chars of result text + stored pieces/qlps
    assert verify(fp, list(TEXT), task_id="t1", prompt="hi")
    assert challenge_segment(fp, list(TEXT), 1, task_id="t1", prompt="hi")
    assert not verify(fp, PIECES, task_id="OTHER", prompt="hi", logprobs=LPS)

def test_logprobs_tamper_detected():
    fp = fingerprint_logprobs(PIECES, LPS, "m", task_id="t1", prompt="hi")
    bad = LPS[:]; bad[40] = -3.5          # wrong-model-ish logprob in seg 1
    assert not verify(fp, PIECES, task_id="t1", prompt="hi", logprobs=bad)
    assert challenge_segment(fp, PIECES, 0, task_id="t1", prompt="hi", logprobs=bad)
    assert not challenge_segment(fp, PIECES, 1, task_id="t1", prompt="hi", logprobs=bad)
    badp = PIECES[:]; badp[5] = "evil "
    assert not verify(fp, badp, task_id="t1", prompt="hi", logprobs=LPS)
    v = audit_verdict(fp, PIECES, 1, task_id="t1", prompt="hi", logprobs=bad)
    assert not v["ok"] and v["kind"] == "logprobs" \
        and v["reason"] == "logprobs-fingerprint-mismatch"

def test_tolerance_match():
    fp = fingerprint_logprobs(PIECES, LPS, "m", task_id="t", prompt="p")
    jitter = [x + 0.004 for x in LPS]     # sub-centi float noise
    assert logprobs_match(fp, jitter)
    wrong_model = [x - 0.8 for x in LPS]  # systematic divergence
    assert not logprobs_match(fp, wrong_model)
    assert not logprobs_match(fp, LPS[:-1])

def test_extract_and_downgrade():
    choice = {"logprobs": {"content": [
        {"token": "Hel", "logprob": -0.1}, {"token": "lo", "logprob": -0.2}]}}
    pieces, lps = extract_logprobs(choice)
    assert pieces == ["Hel", "lo"] and lps == [-0.1, -0.2]
    assert extract_logprobs({"message": {"content": "x"}}) == (None, None)
    assert extract_logprobs({"logprobs": None}) == (None, None)

def _cfg():
    return types.SimpleNamespace(mock=False, engine="http://eng")

TASK = {"id": "t9", "model": "m", "prompt": "hi", "max_tokens": 8}

def test_miner_logprobs_path():
    seen = {}
    def fake(url, data=None, timeout=30):
        seen.update(data)
        return {"choices": [{"message": {"content": "Hello"},
                              "logprobs": {"content": [
                                  {"token": "Hel", "logprob": -0.11},
                                  {"token": "lo", "logprob": -0.22}]}}],
                "usage": {"completion_tokens": 2}}
    text, n, fp, kind = run_engine(_cfg(), TASK, fake)
    assert seen["logprobs"] is True and seen["top_logprobs"] == 1
    assert kind == "logprobs" and fp["kind"] == "logprobs" and text == "Hello"

def test_miner_downgrade_no_logprobs():
    def fake(url, data=None, timeout=30):
        return {"choices": [{"message": {"content": "Hello"}}],
                "usage": {"completion_tokens": 2}}
    text, n, fp, kind = run_engine(_cfg(), TASK, fake)
    assert kind == "tokens" and fp["kind"] == "tokens"

def test_miner_downgrade_engine_rejects_logprobs():
    calls = []
    def fake(url, data=None, timeout=30):
        calls.append(data)
        if "logprobs" in data: raise RuntimeError("400 logprobs unsupported")
        return {"choices": [{"message": {"content": "Hello"}}],
                "usage": {"completion_tokens": 2}}
    text, n, fp, kind = run_engine(_cfg(), TASK, fake)
    assert kind == "tokens" and len(calls) == 2 and "logprobs" not in calls[1]

def test_network_audit_logprobs_mismatch_slashes():
    net = Network(audit_rate=0.0001)
    m = net.register(Miner("m1", "alice", "RTX 4090", 24, ["m"]))
    net.ledger.credit("alice", 100, "seed")
    t = net.submit("bob", "m", "hello")
    got = net.poll("m1")
    # fingerprint commits different text than submitted -> canary slash
    fp = fingerprint_logprobs(["fake "], [-0.5], "m",
                              task_id=got["id"], prompt="hello")
    net.complete("m1", got["id"], "real text", 10, fingerprint=fp)
    v = net.audit_fingerprint(got["id"], 0)
    assert not v["ok"] and m.reputation == 0.5

def test_network_audit_logprobs_honest_passes():
    net = Network(audit_rate=0.0001)
    m = net.register(Miner("m1", "alice", "RTX 4090", 24, ["m"]))
    t = net.submit("bob", "m", "hello")
    got = net.poll("m1")
    fp = fingerprint_logprobs(PIECES, LPS, "m", task_id=got["id"], prompt="hello")
    net.complete("m1", got["id"], TEXT, 70, fingerprint=fp)
    assert net.audit_fingerprint(got["id"], 0)["ok"] and m.reputation == 1.0
