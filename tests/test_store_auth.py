import json, os, sys, tempfile, threading, urllib.error, urllib.request
sys.path.insert(0, ".")
import cin.gateway as gw
from cin.core import Network, Miner
from cin.store import Store

MODEL = "qwen3-32b-a3b"

def _fresh_net_with_work():
    net = Network(audit_rate=0.0001)
    net.register(Miner("m1", "alice", "RTX 4090", 24, [MODEL]))
    net.ledger.credit("alice", 5, "seed")
    net.submit("bob", MODEL, "hello")
    t = net.poll("m1")
    r = net.complete("m1", t["id"], "hi", 1000)
    assert r["accepted"]
    net.submit("bob", MODEL, "pending one")       # stays pending
    t2 = net.submit("bob", MODEL, "assigned one")
    net.poll("m1")                                 # assigned, lease live
    return net, t["id"]

def test_store_restart_recovers_ledger_miners_tasks():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "gw.db")
        net, done_id = _fresh_net_with_work()
        bal, rep = net.ledger.balance("alice"), net.miners["m1"].reputation
        Store(path).save(net, {"m1": {"completed": 1, "errors": 0,
                                      "latency_s": 1.0, "samples": 1}},
                         abandoned=2, token_bindings={"alice": "ab" * 32})
        net2 = Network(audit_rate=0.0001)
        red, abandoned, bindings = Store(path).load(net2)
        assert net2.ledger.balance("alice") == bal
        assert len(net2.ledger.log) == len(net.ledger.log)
        m = net2.miners["m1"]
        assert m.reputation == rep and m.done == 1 and m.queue == 0
        assert red["m1"]["completed"] == 1 and abandoned == 2
        assert bindings == {"alice": "ab" * 32}
        # done task kept paid; assigned task back to pending, lease void
        assert net2.tasks[done_id].paid and net2.tasks[done_id].status == "done"
        statuses = sorted(t.status for t in net2.tasks.values())
        assert statuses == ["done", "pending", "pending"], statuses
        # replayed completion after restart: duplicate, no double-pay
        r = net2.complete("m1", done_id, "hi", 1000)
        assert r["duplicate"] and net2.ledger.balance("alice") == bal
        # recovered pending work is servable again
        t = net2.poll("m1")
        assert t and net2.complete("m1", t["id"], "ok", 10)["accepted"]

def test_store_empty_is_fresh():
    with tempfile.TemporaryDirectory() as d:
        assert Store(os.path.join(d, "x.db")).load(Network()) is None

def _serve():
    srv = gw.Server(("127.0.0.1", 0), gw.H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"

def _call(base, path, data=None, headers=None, timeout=10):
    req = urllib.request.Request(
        base + path,
        data=json.dumps(data).encode() if data is not None else None,
        headers={"Content-Type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, json.load(e)

REG = {"id": "m1", "owner": "alice", "gpu": "mock", "vram_gb": 24,
       "models": [MODEL]}

def test_register_requires_bound_token():
    gw.net = Network(audit_rate=0.0001)
    gw.configure(miner_tokens={"alice": "s3cret"})
    srv, base = _serve()
    try:
        code, _ = _call(base, "/miner/register", REG)               # no token
        assert code == 401
        code, _ = _call(base, "/miner/register", {**REG, "token": "wrong"})
        assert code == 401
        code, _ = _call(base, "/miner/register",
                        {**REG, "owner": "mallory", "token": "s3cret"})
        assert code == 401                                          # owner-bound
        code, r = _call(base, "/miner/register", {**REG, "token": "s3cret"})
        assert code == 200 and r["ok"]
        code, r = _call(base, "/miner/register", REG,
                        headers={"X-Miner-Token": "s3cret"})
        assert code == 200                                          # header form
    finally:
        srv.shutdown(); gw.configure(miner_tokens={}, require_token=False)

def test_tofu_binding_persists():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "gw.db")
        gw.net = Network(audit_rate=0.0001)
        gw.configure(store_path=path, miner_tokens={}, require_token=True)
        srv, base = _serve()
        try:
            code, _ = _call(base, "/miner/register", REG)
            assert code == 401
            code, _ = _call(base, "/miner/register", {**REG, "token": "first"})
            assert code == 200
            code, _ = _call(base, "/miner/register", {**REG, "token": "other"})
            assert code == 401
        finally:
            srv.shutdown()
        # restart: binding + miner survive in sqlite
        gw.net = Network(audit_rate=0.0001)
        gw.configure(store_path=path, miner_tokens={}, require_token=True)
        assert "m1" in gw.net.miners
        srv, base = _serve()
        try:
            code, _ = _call(base, "/miner/register", {**REG, "token": "other"})
            assert code == 401
            code, _ = _call(base, "/miner/register", {**REG, "token": "first"})
            assert code == 200
        finally:
            srv.shutdown()
            gw._store.close(); gw._store = None
            gw.configure(miner_tokens={}, require_token=False)

def test_chat_requires_valid_x_user():
    gw.net = Network(audit_rate=0.0001)
    gw.configure(miner_tokens={}, require_token=False)
    srv, base = _serve()
    body = {"model": MODEL, "messages": [{"role": "user", "content": "hi"}]}
    try:
        code, _ = _call(base, "/v1/chat/completions", body)
        assert code == 401                                          # missing
        code, _ = _call(base, "/v1/chat/completions", body,
                        headers={"X-User": "__audit__"})
        assert code == 401                                          # impersonation
        code, _ = _call(base, "/v1/chat/completions", body,
                        headers={"X-User": "bad user!"})
        assert code == 401
        # valid user passes auth (503 = no miner, not an auth failure)
        code, _ = _call(base, "/v1/chat/completions", body,
                        headers={"X-User": "bob"}, timeout=70)  # gateway waits 60s for a miner
        assert code == 503
    finally:
        srv.shutdown()
