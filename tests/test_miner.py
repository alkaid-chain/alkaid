import argparse, json, sys, urllib.error
sys.path.insert(0, ".")
from cin.miner import Backoff, CircuitBreaker, MinerClient, health_check, load_config

def cfg(**kw):
    base = dict(gateway="http://gw:8790", owner="alice", engine="http://127.0.0.1:30000",
                gpu="RTX 3090", vram=24.0, models=["m"], mock=True, once=False,
                poll_interval=0, prefetch=0)
    base.update(kw); return argparse.Namespace(**base)

TASK = {"id": "t1", "model": "m", "prompt": "Repeat exactly: hi", "max_tokens": 8}

class FakeCall:
    """Scripted gateway+engine. gateway_failures: register/poll raise N times.
    engine_failures: chat completions raise N times."""
    def __init__(self, tasks=(), gateway_failures=0, engine_failures=0):
        self.tasks = list(tasks); self.gw_fail = gateway_failures
        self.eng_fail = engine_failures; self.completed = []; self.abandoned = []
        self.registers = 0; self.polls = 0
    def __call__(self, url, data=None, timeout=30, headers=None):
        if "/miner/register" in url:
            if self.gw_fail: self.gw_fail -= 1; raise ConnectionError("gw down")
            self.registers += 1; return {"ok": True}
        if "/miner/poll" in url:
            self.polls += 1
            return {"task": self.tasks.pop(0) if self.tasks else None}
        if "/miner/complete" in url:
            self.completed.append(data); return {"accepted": True, "credits": 0.1}
        if "/miner/abandon" in url:
            self.abandoned.append(data); return {"ok": True}
        if url.endswith("/v1/models"):
            if self.eng_fail and self.eng_fail != 999: pass
            return {"data": [{"id": "m"}]}
        if url.endswith("/v1/chat/completions"):
            if self.eng_fail: self.eng_fail -= 1; raise ConnectionError("engine down")
            return {"choices": [{"message": {"content": "hi"}}],
                    "usage": {"completion_tokens": 1}}
        if url.endswith("/stats"): return {"miners_online": 1}
        raise AssertionError(url)

def client(fake, **kw):
    return MinerClient(cfg(**kw), call_fn=fake, sleep=lambda s: None,
                       log=lambda *a: None, backoff=Backoff(rng=lambda: 0.5))

def test_config_env_and_file_precedence(tmp_path=None):
    env = {"CIN_GATEWAY": "http://env:1", "CIN_OWNER": "env-owner",
           "CIN_MODELS": "a,b", "CIN_GPU": "RTX 4070", "CIN_VRAM": "12"}
    c = load_config([], env=env)
    assert c.gateway == "http://env:1" and c.owner == "env-owner"
    assert c.models == ["a", "b"] and c.vram == 12.0
    c = load_config(["--owner", "cli"], env=env)          # CLI beats env
    assert c.owner == "cli"

def test_config_file(tmp_path):
    p = tmp_path / "miner.json"
    p.write_text(json.dumps({"gateway": "http://f:2", "owner": "f",
                             "models": ["x"], "gpu": "g", "vram": 8}))
    c = load_config(["--config", str(p)], env={})
    assert c.gateway == "http://f:2" and c.models == ["x"] and c.vram == 8.0

def test_backoff_grows_and_resets():
    b = Backoff(base=1, cap=10, rng=lambda: 1.0)
    assert [b.next() for _ in range(5)] == [1, 2, 4, 8, 10]
    b.reset(); assert b.next() == 1

def test_gateway_reconnect_with_backoff():
    fake = FakeCall(tasks=[TASK], gateway_failures=3)
    mc = client(fake, once=False)
    orig_poll = fake.__call__
    def stop_after_complete(url, data=None, timeout=30, headers=None):
        r = orig_poll(url, data, timeout, headers=headers)
        if "/miner/complete" in url: mc.request_stop()
        return r
    mc.call = stop_after_complete
    assert mc.run() == 0
    assert fake.registers == 1 and len(fake.completed) == 1  # survived 3 failures

def test_circuit_breaker_opens_and_recovers():
    clock = [0.0]
    br = CircuitBreaker(threshold=2, cooldown=30, clock=lambda: clock[0])
    fake = FakeCall(tasks=[dict(TASK), dict(TASK, id="t2"), dict(TASK, id="t3")],
                    engine_failures=2)
    mc = MinerClient(cfg(mock=False), call_fn=fake, sleep=lambda s: clock.__setitem__(0, clock[0] + 31),
                     log=lambda *a: None, breaker=br)
    orig = fake.__call__
    def stop_after(url, data=None, timeout=30, headers=None):
        r = orig(url, data, timeout, headers=headers)
        if "/miner/complete" in url: mc.request_stop()
        return r
    mc.call = stop_after
    assert mc.run() == 0
    assert len(fake.abandoned) == 2          # both failed tasks handed back
    assert len(fake.completed) == 1          # after cooldown+probe, work resumed

def test_graceful_stop_abandons_current_task():
    fake = FakeCall(tasks=[TASK])
    mc = client(fake)
    orig = fake.__call__
    # mock engine path doesn't call out; simulate Ctrl+C arriving via poll hook:
    # stop is requested while task in hand -> complete must not be submitted.
    def hook(url, data=None, timeout=30, headers=None):
        r = orig(url, data, timeout, headers=headers)
        if "/miner/poll" in url and r["task"]: mc.request_stop()
        return r
    mc.call = hook
    assert mc.run() == 0
    assert fake.completed == [] and len(fake.abandoned) == 1

def test_health_check_reports():
    logs = []
    assert health_check(cfg(mock=False), call_fn=FakeCall(), log=logs.append)
    assert any("engine: up" in l for l in logs)
    def down(url, data=None, timeout=30): raise ConnectionError("refused")
    logs.clear()
    assert not health_check(cfg(mock=False), call_fn=down, log=logs.append)
    assert any("DOWN" in l for l in logs)
