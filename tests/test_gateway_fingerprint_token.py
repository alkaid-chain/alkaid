import argparse, json, sys, threading, urllib.error, urllib.request
sys.path.insert(0, ".")
import cin.gateway as gw
from cin.core import Network, Miner
from cin.fingerprint import fingerprint_text
from cin.miner import MinerClient, load_config

MODEL = "qwen3-32b-a3b"
REG = {"id": "m1", "owner": "alice", "gpu": "mock", "vram_gb": 24,
       "models": [MODEL]}

def _serve():
    srv = gw.Server(("127.0.0.1", 0), gw.H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"

def _call(base, path, data=None, headers=None):
    req = urllib.request.Request(
        base + path,
        data=json.dumps(data).encode() if data is not None else None,
        headers={"Content-Type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, json.load(e)

def _reset():
    gw._token_bindings = {}
    gw.configure(miner_tokens={}, require_token=False)

def test_fingerprint_full_chain_gateway_to_audit():
    gw.net = Network(audit_rate=0.0001)
    gw.configure(miner_tokens={}, require_token=False)
    srv, base = _serve()
    try:
        code, _ = _call(base, "/miner/register", REG)
        assert code == 200
        gw.net.submit("bob", MODEL, "hello world")
        code, r = _call(base, "/miner/poll?miner_id=m1")
        assert code == 200 and r["task"]
        task = r["task"]
        text = "the answer is forty-two, obviously"
        fp = fingerprint_text(text, MODEL, task_id=task["id"],
                              prompt=task["prompt"])
        code, r = _call(base, "/miner/complete",
                        {"miner_id": "m1", "task_id": task["id"],
                         "text": text, "out_tokens": 8,
                         "fingerprint": fp, "fingerprint_kind": "tokens"})
        assert code == 200 and r["accepted"], r
        assert r["fingerprint_kind"] == "tokens"
        assert r["fingerprint_stored"] is True
        # stored on the task, audit spot-check passes on segment 0
        assert gw.net.tasks[task["id"]].fingerprint == fp
        assert gw.net.audit_fingerprint(task["id"], 0)["ok"]
        # visible in /stats, globally and per miner
        code, s = _call(base, "/stats")
        assert code == 200
        assert s["fingerprints_stored"] == 1
        assert s["fingerprint_kinds"] == {"tokens": 1}
        assert s["miners"][0]["fingerprints"] == 1
    finally:
        srv.shutdown(); _reset()

def test_poll_complete_require_token_when_registry_enforced():
    gw.net = Network(audit_rate=0.0001)
    gw.configure(miner_tokens={"alice": "s3cret"})
    srv, base = _serve()
    try:
        code, _ = _call(base, "/miner/register", REG,
                        headers={"X-Miner-Token": "s3cret"})
        assert code == 200
        gw.net.submit("bob", MODEL, "hello")
        code, _ = _call(base, "/miner/poll?miner_id=m1")          # no token
        assert code == 401
        code, _ = _call(base, "/miner/poll?miner_id=m1",
                        headers={"X-Miner-Token": "wrong"})
        assert code == 401
        code, r = _call(base, "/miner/poll?miner_id=m1",
                        headers={"X-Miner-Token": "s3cret"})
        assert code == 200 and r["task"]
        body = {"miner_id": "m1", "task_id": r["task"]["id"],
                "text": "hi", "out_tokens": 2}
        code, _ = _call(base, "/miner/complete", body)             # no token
        assert code == 401
        code, _ = _call(base, "/miner/abandon",
                        {"miner_id": "m1", "task_id": body["task_id"]})
        assert code == 401
        code, r = _call(base, "/miner/complete", body,
                        headers={"X-Miner-Token": "s3cret"})
        assert code == 200 and r["accepted"]
    finally:
        srv.shutdown(); _reset()

def test_tofu_bound_owner_enforced_legacy_unbound_allowed():
    gw.net = Network(audit_rate=0.0001)
    gw.configure(miner_tokens={}, require_token=True)
    srv, base = _serve()
    try:
        # legacy miner registered before auth existed: no binding -> compat
        gw.net.register(Miner("legacy", "carol", "mock", 24, [MODEL]))
        gw.net.submit("bob", MODEL, "hello")
        code, r = _call(base, "/miner/poll?miner_id=legacy")
        assert code == 200 and r["task"]
        # TOFU: first register binds alice->token, then poll needs it
        code, _ = _call(base, "/miner/register", REG,
                        headers={"X-Miner-Token": "first"})
        assert code == 200
        gw.net.submit("bob", MODEL, "again")
        code, _ = _call(base, "/miner/poll?miner_id=m1")
        assert code == 401
        code, r = _call(base, "/miner/poll?miner_id=m1&prefetch=1",
                        headers={"X-Miner-Token": "first"})
        assert code == 200
    finally:
        srv.shutdown(); _reset()

def test_miner_client_sends_token_to_gateway_only():
    env = {"CIN_GATEWAY": "http://gw:8790", "CIN_OWNER": "alice",
           "CIN_MODELS": MODEL, "CIN_GPU": "mock", "CIN_VRAM": "24",
           "CIN_TOKEN": "s3cret", "CIN_MOCK": "1"}
    cfg = load_config([], env=env)
    assert cfg.token == "s3cret"
    cfg = load_config(["--token", "cli-token"], env=env)   # CLI beats env
    assert cfg.token == "cli-token"
    cfg.token = "s3cret"; cfg.once = True; cfg.prefetch = 0
    cfg.poll_interval = 0
    seen = []
    task = {"id": "t1", "model": MODEL, "prompt": "Repeat exactly: hi",
            "max_tokens": 8}
    def fake(url, data=None, timeout=30, headers=None):
        seen.append((url, headers))
        if "/miner/register" in url: return {"ok": True}
        if "/miner/poll" in url: return {"task": task}
        if "/miner/complete" in url:
            assert data["fingerprint"] and data["fingerprint_kind"] == "tokens"
            return {"accepted": True, "credits": 0.1}
        if "/miner/abandon" in url: return {"ok": True}
        raise AssertionError(url)
    mc = MinerClient(cfg, call_fn=fake, sleep=lambda s: None,
                     log=lambda *a: None)
    assert mc.run() == 0
    gw_calls = [(u, h) for u, h in seen if "/miner/" in u]
    assert {u.rsplit("/", 1)[-1].split("?")[0] for u, _ in gw_calls} >= \
        {"register", "poll", "complete"}
    assert all(h == {"X-Miner-Token": "s3cret"} for _, h in gw_calls)
