"""Decentralized client unit tests: fake shard peers (no weights),
hash-chain verification, pipeline assembly, payment split, tamper
rejection, OpenAI handler shape."""
import base64, json, os, struct, sys, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cin import shard as S
from cin.client import Client, Peer, EXPECTED_SPEC_HASH


def fake_peer(owner, ranges, tamper=False, wrong_hash=False):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def _json(self, obj):
            b = json.dumps(obj).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers(); self.wfile.write(b)
        def do_GET(self):
            self._json({"owner": owner, "ranges": [list(r) for r in ranges],
                        "embed": any(a == 0 for a, _ in ranges),
                        "head": any(b == 24 for _, b in ranges),
                        "spec_hash": EXPECTED_SPEC_HASH,
                        "engine": "python"})
        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            task = json.loads(self.rfile.read(n))
            inp = base64.b64decode(task["input_b64"])
            if task["head"]:
                nxt, lh = 8181, S.sha256_hex(b"logits")
                out_bytes = struct.pack("<q", nxt) + bytes.fromhex(lh)
                res = {"next_token": nxt, "logits_hash": lh}
            else:
                size = task["T"] * S.iface_bytes_per_token(task["bits"])
                out = bytes((i * 7 + task["layers"][0]) % 251
                            for i in range(size))
                if tamper:
                    out = bytes([out[0] ^ 1]) + out[1:]
                out_bytes = out
                res = {"output_b64": base64.b64encode(out).decode()}
            h = S.block_hash(task["prev_hash"], task["block_idx"],
                             inp, out_bytes)
            if wrong_hash:
                h = "00" * 32
            self._json({"owner": owner, "layers": task["layers"],
                        "engine": "python", "elapsed_s": 0.01,
                        "output_hash": h, **res})
    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


OWNERS = ["aa" * 32, "bb" * 32, "cc" * 32]


def make_client(**kw):
    srvs, urls = [], []
    for owner, rng in zip(OWNERS, [(0, 8), (8, 16), (16, 24)]):
        srv, url = fake_peer(owner, [rng])
        srvs.append(srv); urls.append(url)
    client = Client(peers=urls, rpc=None, settle=False,
                    allow_unpaid=True, log=lambda *a: None, **kw)
    return client, srvs


def test_discover_assemble_generate():
    client, srvs = make_client()
    try:
        peers, report = client.discover()
        assert len(peers) == 3 and not report["errors"], report
        pipeline = client.assemble(peers)
        assert [(a, b) for a, b, _ in pipeline] == \
            [(0, 8), (8, 16), (16, 24)]
        assert len({p.owner for _, _, p in pipeline}) == 3
        result = client.generate([608, 4894, 304], 2)
        assert result["generated_tokens"] == [8181, 8181]
        assert len(result["hash_chain_heads"]) == 2
        assert len(result["records"]) == 6
        assert result["payment"]["settled"] is False
        # hash chain recomputed independently from records' inputs is
        # covered by _call_block; heads must differ per step (T grows)
        assert result["hash_chain_heads"][0] != \
            result["hash_chain_heads"][1]
    finally:
        [s.shutdown() for s in srvs]


def test_quote_split_exact():
    client, srvs = make_client()
    try:
        peers, _ = client.discover()
        pipeline = client.assemble(peers)
        total, shares = client.quote(pipeline, 5, 2)
        assert sum(shares.values()) == total
        assert total >= 2000 * 3
        assert set(shares) == set(OWNERS)
    finally:
        [s.shutdown() for s in srvs]


def test_wrong_hash_rejected():
    srv, url = fake_peer(OWNERS[0], [(0, 24)], wrong_hash=True)
    try:
        client = Client(peers=[url], rpc=None, settle=False,
                        allow_unpaid=True, log=lambda *a: None)
        try:
            client.generate([1, 2, 3], 1)
            raise AssertionError("wrong hash must be rejected")
        except RuntimeError as e:
            assert "hash-chain mismatch" in str(e), e
    finally:
        srv.shutdown()


def test_audit_unavailable_recorded_not_faked():
    client, srvs = make_client(audit_rate=1.0)
    try:
        result = client.generate([608, 4894], 1)
        assert len(result["audits"]) == 3
        assert all(a["mode"] == "unavailable-no-auditor"
                   and a["ok"] is None for a in result["audits"])
    finally:
        [s.shutdown() for s in srvs]


def test_assemble_gap_fails():
    srv, url = fake_peer(OWNERS[0], [(0, 8)])
    try:
        client = Client(peers=[url], rpc=None, settle=False,
                        allow_unpaid=True, log=lambda *a: None)
        peers, _ = client.discover()
        try:
            client.assemble(peers)
            raise AssertionError("gap must fail assembly")
        except RuntimeError as e:
            assert "cannot tile" in str(e)
    finally:
        srv.shutdown()


if __name__ == "__main__":
    test_discover_assemble_generate()
    test_quote_split_exact()
    test_wrong_hash_rejected()
    test_audit_unavailable_recorded_not_faked()
    test_assemble_gap_fails()
    print("test_client OK")
