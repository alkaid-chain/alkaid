"""S-fix attack regressions (IMPROVEMENTS.md 1,5,6,7,8 + client 1).
Each test reproduces the original attack and asserts it is blocked.
"""
import json, os, sys, threading, urllib.error, urllib.request
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ.pop("CIN_ALLOW_PRIVATE_ENDPOINT", None)
os.environ.pop("CIN_ALLOW_LEGACY_MINER", None)
import cin.gateway as gw
from cin.core import Network, Miner
from cin.chain import count_tokens
from cin.netguard import validate_public_endpoint
from cin.shard_gateway import ShardBook
from cin.audit_params import P_AUDIT

MODEL = "qwen3-32b-a3b"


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


def test_1_submitter_cannot_lower_audit_or_pick_seed():
    # gateway boundary: rate 0 / chosen seed are overridden
    assert gw._server_audit_params({"audit_rate": 0}) == P_AUDIT
    assert gw._server_audit_params({"audit_rate": -5}) == P_AUDIT
    assert gw._server_audit_params({}) == P_AUDIT
    assert gw._server_audit_params({"audit_rate": 0.5}) == 0.5  # raise ok
    assert gw._server_audit_params({"audit_rate": 99}) == 1.0
    # client: paid settle floors rate, ignores predictable seed
    from cin.client import Client
    c1 = Client(peers=(), bootstrap=None, rpc=None, audit_rate=0,
                audit_seed=42, settle=True, log=lambda *a: None)
    c2 = Client(peers=(), bootstrap=None, rpc=None, audit_rate=0,
                audit_seed=42, settle=True, log=lambda *a: None)
    assert c1.audit_rate == P_AUDIT
    assert [c1.rng.random() for _ in range(3)] != \
        [c2.rng.random() for _ in range(3)]


def test_5_probe_completion_requires_assignment():
    gw.net = Network(audit_rate=0.0001)
    gw.configure(miner_tokens={}, require_token=False)
    srv, base = _serve()
    try:
        gw.net.register(Miner("owner-miner", "alice", "mock", 24, [MODEL]))
        gw.net.register(Miner("attacker", "mallory", "mock", 24, [MODEL]))
        t = gw.net.submit("bob", MODEL, "probe-prompt")
        t.kind = "probe"
        t.assignments = {"owner-miner": 9999999999}
        t.status = "assigned"
        code, r = _call(base, "/miner/complete",
                        {"miner_id": "attacker", "task_id": t.id,
                         "text": "seed-echo", "out_tokens": 1})
        assert code == 403, (code, r)
        assert t.status == "assigned"  # not passed by attacker
    finally:
        srv.shutdown()


def test_6_token_counting_not_chars():
    prompt = "hello world this is a fairly ordinary english prompt " * 10
    n = count_tokens(prompt)
    assert n < len(prompt) / 3, (n, len(prompt))  # was len(prompt)
    assert count_tokens("a" * 400) == 100
    assert 1 <= count_tokens("你好世界") <= 4
    assert count_tokens("") == 0


def test_7_public_interfaces_desensitized_and_legacy_off():
    gw.net = Network(audit_rate=0.0001)
    gw.configure(miner_tokens={}, require_token=True)
    srv, base = _serve()
    try:
        gw.net.register(Miner("legacy", "carol", "mock", 24, [MODEL]))
        gw.net.ledger.credit("carol", 123, "seed")
        # legacy unbound miner: knowing miner_id no longer polls
        code, _ = _call(base, "/miner/poll?miner_id=legacy")
        assert code == 401, code
        # stats: no balance leak
        code, s = _call(base, "/stats")
        assert code == 200
        assert all("balance" not in m for m in s["miners"]), s["miners"]
        assert all("bond_micro" not in m and "bond_contract_id" not in m
                   for m in s.get("shard_miners", []))
        # shard job: unauthenticated read refused
        code, _ = _call(base, "/shard/job?id=whatever")
        assert code == 401, code
    finally:
        srv.shutdown()
        gw.configure(miner_tokens={}, require_token=False)
    # public_job records carry no activation bytes / token lists
    b = ShardBook(reference_cache="/nonexistent")
    b.register("m0", "o0", [[0, 24]], True, True)
    job = b.submit([1, 2], 1, [[0, 24]], audit_rate=0)
    b.complete(job.assigned[0], job.id, 0, 0, next_token=7,
               logits_hash="ab" * 32)
    pub = b.public_job(job)
    assert pub["records"] and all(
        "input_b64" not in r and "tokens" not in r
        for r in pub["records"]), pub["records"]


def test_8_ssrf_endpoints_rejected():
    for bad in ("http://127.0.0.1:8792", "http://10.0.0.5/",
                "http://192.168.1.1/", "http://169.254.169.254/latest",
                "http://[::1]/", "http://localhost:8792",
                "http://172.16.0.1/", "ftp://example.com/",
                "http://user:pass@93.184.216.34/"):
        try:
            validate_public_endpoint(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"SSRF endpoint accepted: {bad}")
    assert validate_public_endpoint("http://93.184.216.34:8792") \
        == "http://93.184.216.34:8792"
    # registration path rejects too
    b = ShardBook(reference_cache="/nonexistent")
    try:
        b.register("evil", "o", [[0, 24]], True, True,
                   endpoint="http://169.254.169.254/")
    except ValueError:
        pass
    else:
        raise AssertionError("private endpoint registered")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn(); print("PASS", name)
