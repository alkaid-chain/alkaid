"""End-to-end stress: gateway + 5 mock miners, 100 requests.

Miners: fast / medium / slow / flaky (random offline + abandons) /
cheater (answers canary tasks wrong). Reports success rate, p50/p95
client latency, settlement total, and checks anti-wash + no-double-pay
against gateway state. Repeatable: python3 tests/stress_e2e.py
Exit 0 = all invariants held."""
import json, random, sys, threading, time, urllib.request
sys.path.insert(0, ".")
from http.server import ThreadingHTTPServer
import cin.gateway as gw

MODEL = "qwen3-32b-a3b"
stop = threading.Event()

def call(base, path, data=None, headers=None, timeout=70):
    req = urllib.request.Request(base + path,
        data=json.dumps(data).encode() if data is not None else None,
        headers={"Content-Type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, json.load(e)

def miner(base, mid, owner, delay, tok_s, kind="honest", seed=0):
    rng = random.Random(seed)
    call(base, "/miner/register",
         {"id": mid, "owner": owner, "gpu": "mock", "vram_gb": 24,
          "models": [MODEL], "tok_s": tok_s, "watts": 300})
    n = 0
    while not stop.is_set():
        try:
            _, r = call(base, f"/miner/poll?miner_id={mid}&prefetch=1", timeout=10)
        except Exception:
            time.sleep(0.2); continue
        tasks = r.get("tasks") or []
        if not tasks:
            time.sleep(0.02); continue
        for t in tasks:
            if stop.is_set(): break
            n += 1
            if kind == "flaky" and n % 7 == 0:
                # hand one back via /miner/abandon, then go offline a bit
                call(base, "/miner/abandon", {"miner_id": mid, "task_id": t["id"]})
                time.sleep(rng.uniform(0.5, 1.5)); continue
            time.sleep(delay * rng.uniform(0.7, 1.6))
            p = t["prompt"]
            if "Repeat exactly: " in p:
                text = "WRONG" if kind == "cheater" else p.split("Repeat exactly: ")[-1]
            else:
                text = f"[mock {mid}] answer"
            try:
                call(base, "/miner/complete",
                     {"miner_id": mid, "task_id": t["id"], "text": text,
                      "out_tokens": 32}, timeout=10)
            except Exception:
                pass

def pct(xs, q):
    xs = sorted(xs); return xs[min(len(xs) - 1, int(q * len(xs)))]

def main():
    srv = gw.Server(("127.0.0.1", 0), gw.H)
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    # deterministic abandon probe before the fast miners starve everyone:
    # probe takes a task, hands it back, task must return to the pool
    call(base, "/miner/register",
         {"id": "m-probe", "owner": "probe", "gpu": "mock", "vram_gb": 24,
          "models": [MODEL], "tok_s": 100, "watts": 300})
    probe_result = []
    threading.Thread(target=lambda: probe_result.append(call(
        base, "/v1/chat/completions",
        {"model": MODEL, "max_tokens": 32,
         "messages": [{"role": "user", "content": "probe"}]},
        headers={"X-User": "probe-user"})), daemon=True).start()
    time.sleep(0.3)
    _, r = call(base, "/miner/poll?miner_id=m-probe")
    assert r["task"], "probe got no task"
    _, r = call(base, "/miner/abandon",
                {"miner_id": "m-probe", "task_id": r["task"]["id"]})
    assert r["returned"], "abandon did not return task to pool"
    specs = [("m-fast", "alice", 0.01, 3200, "honest"),
             ("m-med", "bob-miner", 0.03, 1067, "honest"),
             ("m-slow", "carol", 0.06, 533, "honest"),
             ("m-flaky", "dave", 0.02, 1600, "flaky"),
             ("m-cheat", "eve", 0.015, 2133, "cheater")]
    for i, (mid, owner, delay, tok_s, kind) in enumerate(specs):
        threading.Thread(target=miner, daemon=True,
                         args=(base, mid, owner, delay, tok_s, kind, 42 + i)).start()
    time.sleep(0.5)

    lat, codes = [], []
    def client(i):
        # 5 of 100 are self-dealing attempts by miner owner alice
        user = "alice" if i < 5 else f"user-{i}"
        t0 = time.time()
        try:
            code, _ = call(base, "/v1/chat/completions",
                           {"model": MODEL, "max_tokens": 32,
                            "messages": [{"role": "user", "content": f"q{i}"}]},
                           headers={"X-User": user})
        except Exception:
            code = 0
        lat.append(time.time() - t0); codes.append(code)
    t0 = time.time()
    threads = [threading.Thread(target=client, args=(i,)) for i in range(100)]
    for th in threads: th.start()
    for th in threads: th.join()
    wall = time.time() - t0
    time.sleep(1.0)  # let hedge losers / canaries land
    _, s = call(base, "/stats")
    stop.set(); srv.shutdown()

    ok = sum(c == 200 for c in codes)
    paid = [t for t in gw.net.tasks.values() if t.paid]
    wash = [t for t in paid
            if gw.net.miners[t.winner].owner == t.requester]
    # settlement total must equal sum over paid tasks exactly once each
    expect = round(sum(32 * 1.0 * 100 / 1e6 for _ in paid), 4)
    print(f"requests: {ok}/100 ok ({ok}%)  wall {wall:.1f}s")
    print(f"latency:  p50 {pct(lat, .5):.3f}s  p95 {pct(lat, .95):.3f}s  "
          f"max {max(lat):.3f}s")
    print(f"settled:  {s['credits_issued']} credits over {len(paid)} paid tasks "
          f"(expected {expect})")
    print(f"canary_fail {s['canary_fail']}  hedge_copies {s['hedge_copies']}  "
          f"duplicate_completions {s['duplicate_completions']}  "
          f"leases_reclaimed {s['leases_reclaimed']}  "
          f"tasks_abandoned {s['tasks_abandoned']}")
    print(f"anti-wash violations: {len(wash)}")
    for m in s["miners"]:
        print(f"  {m['id']:8s} done={m['completed']:3d} failed={m['failed']} "
              f"avg_lat={m['avg_latency_s']} rep={m['reputation']} "
              f"bal={m['balance']}")
    assert ok >= 95, f"success rate too low: {ok}/100"
    assert not wash, "anti-wash violated: miner paid for own request"
    assert abs(s["credits_issued"] - expect) < 1e-9, "double-pay or lost pay"
    assert s["tasks_abandoned"] > 0, "abandon endpoint never exercised"
    print("PASS: invariants held (anti-wash, no double-pay, abandon works)")

if __name__ == "__main__":
    main()
