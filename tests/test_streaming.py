"""Streaming: SSE deltas in order, settle exactly once, disconnect continues.
Hand runner (no pytest): python3 tests/test_streaming.py"""
import argparse, json, os, sys, threading, time, urllib.request
os.environ.setdefault('CIN_ALLOW_ANON', '1')  # dev user-key bypass (C2)
sys.path.insert(0, ".")
import cin.gateway as gw
from cin.core import Network, Miner
from cin.miner import MinerClient, Backoff, run_engine_streaming
from cin.fingerprint import fingerprint_text

MODEL = "qwen3-32b-a3b"

def _serve():
    gw.net = Network(audit_rate=0.0001)
    gw._streams.clear(); gw._red.clear()
    gw.configure(miner_tokens={}, require_token=False)
    gw._store = None
    srv = gw.Server(("127.0.0.1", 0), gw.H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"

def _post(base, path, data, headers=None, timeout=15):
    req = urllib.request.Request(base + path, data=json.dumps(data).encode(),
        headers={"Content-Type": "application/json", **(headers or {})})
    return urllib.request.urlopen(req, timeout=timeout)

def _register(base, mid="m1", owner="alice"):
    _post(base, "/miner/register", {"id": mid, "owner": owner, "gpu": "g",
                                    "vram_gb": 24, "models": [MODEL]}).read()

def _read_sse(resp):
    chunks, done = [], False
    for raw in resp:
        line = raw.decode().strip()
        if not line.startswith("data:"): continue
        data = line[5:].strip()
        if data == "[DONE]": done = True; break
        chunks.append(json.loads(data))
    return chunks, done

def test_sse_partials_in_order_settle_once():
    srv, base = _serve()
    try:
        _register(base)
        result = {}
        def user():
            resp = _post(base, "/v1/chat/completions",
                         {"model": MODEL, "stream": True, "max_tokens": 64,
                          "messages": [{"role": "user", "content": "hi"}]},
                         {"X-User": "bob"})
            assert "text/event-stream" in resp.headers["Content-Type"]
            result["chunks"], result["done"] = _read_sse(resp)
        th = threading.Thread(target=user); th.start()
        # mock miner: poll (must carry stream flag), partial x3, complete
        task = None
        for _ in range(100):
            r = json.load(urllib.request.urlopen(
                f"{base}/miner/poll?miner_id=m1&prefetch=0"))
            task = r["task"]
            if task: break
            time.sleep(0.05)
        assert task and task.get("stream") is True, task
        for seq, piece in enumerate(["Hello", " brave", " world"]):
            r = json.load(_post(base, "/miner/partial",
                                {"miner_id": "m1", "task_id": task["id"],
                                 "seq": seq, "text": piece}))
            assert r["accepted"], r
            time.sleep(0.05)
        # out-of-order / duplicate partial rejected
        try:
            _post(base, "/miner/partial", {"miner_id": "m1",
                  "task_id": task["id"], "seq": 1, "text": "dup"})
            assert False, "duplicate seq accepted"
        except urllib.error.HTTPError as e:
            assert e.code == 409
        bal0 = gw.net.ledger.balance("alice")
        fp = fingerprint_text("Hello brave world!", MODEL,
                              task_id=task["id"], prompt=task["prompt"])
        r = json.load(_post(base, "/miner/complete",
                            {"miner_id": "m1", "task_id": task["id"],
                             "text": "Hello brave world!", "out_tokens": 10,
                             "fingerprint": fp, "fingerprint_kind": "tokens"}))
        assert r["accepted"] and r["credits"] > 0, r
        th.join(timeout=10); assert not th.is_alive()
        assert result["done"]
        deltas = [c["choices"][0]["delta"].get("content", "")
                  for c in result["chunks"] if "choices" in c]
        assert "".join(deltas) == "Hello brave world!", deltas  # suffix flushed
        assert deltas[1:4] == ["Hello", " brave", " world"], deltas
        fin = [c for c in result["chunks"]
               if c.get("choices") and c["choices"][0]["finish_reason"] == "stop"]
        assert len(fin) == 1 and fin[0]["usage"]["completion_tokens"] == 10
        # duplicate complete: no second settlement
        r2 = json.load(_post(base, "/miner/complete",
                             {"miner_id": "m1", "task_id": task["id"],
                              "text": "Hello brave world!", "out_tokens": 10,
                              "fingerprint": fp, "fingerprint_kind": "tokens"}))
        assert not r2["accepted"] and r2["credits"] == 0
        assert gw.net.ledger.balance("alice") == bal0 + r["credits"]
    finally:
        srv.shutdown()

def test_user_disconnect_task_continues_and_settles():
    srv, base = _serve()
    try:
        _register(base)
        resp = _post(base, "/v1/chat/completions",
                     {"model": MODEL, "stream": True, "max_tokens": 64,
                      "messages": [{"role": "user", "content": "hi"}]},
                     {"X-User": "bob"})
        resp.readline()          # role chunk
        resp.close()             # user disconnects mid-stream
        task = None
        for _ in range(100):
            r = json.load(urllib.request.urlopen(
                f"{base}/miner/poll?miner_id=m1&prefetch=0"))
            task = r["task"]
            if task: break
            time.sleep(0.05)
        assert task
        _post(base, "/miner/partial", {"miner_id": "m1", "task_id": task["id"],
                                       "seq": 0, "text": "partial"}).read()
        fp = fingerprint_text("partial done", MODEL,
                              task_id=task["id"], prompt=task["prompt"])
        r = json.load(_post(base, "/miner/complete",
                            {"miner_id": "m1", "task_id": task["id"],
                             "text": "partial done", "out_tokens": 5,
                             "fingerprint": fp, "fingerprint_kind": "tokens"}))
        assert r["accepted"] and r["credits"] > 0, r   # settled despite disconnect
        assert gw.net.tasks[task["id"]].status == "done"
    finally:
        srv.shutdown()

def test_miner_client_streams_mock_partials():
    srv, base = _serve()
    try:
        cfg = argparse.Namespace(
            gateway=base, owner="alice", engine="http://127.0.0.1:30000",
            gpu="g", vram=24.0, models=[MODEL], mock=True, once=False,
            poll_interval=0, prefetch=0)
        mc = MinerClient(cfg, sleep=lambda s: None, log=lambda *a: None,
                         backoff=Backoff(rng=lambda: 0.5))
        result = {}
        def user():
            resp = _post(base, "/v1/chat/completions",
                         {"model": MODEL, "stream": True, "max_tokens": 64,
                          "messages": [{"role": "user",
                                        "content": "Repeat exactly: one two three"}]},
                         {"X-User": "bob"})
            result["chunks"], result["done"] = _read_sse(resp)
            mc.request_stop()
        th = threading.Thread(target=user); th.start()
        assert mc.run() == 0
        th.join(timeout=10)
        deltas = [c["choices"][0]["delta"].get("content", "")
                  for c in result["chunks"] if "choices" in c]
        assert "".join(deltas) == "one two three", deltas
        assert len([d for d in deltas if d]) >= 3, deltas  # really chunked
        assert gw.net.ledger.balance("alice") > 0           # settled once
    finally:
        srv.shutdown()

def test_engine_stream_fallback_whole_response():
    cfg = argparse.Namespace(mock=False, engine="http://eng:1")
    task = {"id": "t9", "model": MODEL, "prompt": "hi", "max_tokens": 8}
    pieces = []
    def no_sse(cfg_, task_, on_partial): return None   # engine w/o SSE
    def fake_call(url, data=None, timeout=30):
        return {"choices": [{"message": {"content": "whole answer"}}],
                "usage": {"completion_tokens": 3}}
    text, n, fp, kind = run_engine_streaming(cfg, task, pieces.append,
                                             call_fn=fake_call,
                                             stream_fn=no_sse)
    assert text == "whole answer" and n == 3 and pieces == ["whole answer"]

if __name__ == "__main__":
    fns = [(k, v) for k, v in sorted(globals().items())
           if k.startswith("test_") and callable(v)]
    for name, fn in fns:
        fn(); print("PASS", name)
    print(f"{len(fns)}/{len(fns)} passed")
