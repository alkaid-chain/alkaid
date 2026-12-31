"""Miner client: polls gateway outbound, runs local engine, submits result.

Engine = any OpenAI-compatible local server (SGLang/vLLM), or --mock for testing.
Prefetch: holds current+next locally (--prefetch N, default 1), so finishing
one task starts the next immediately; the poll RTT hides behind compute.
Config precedence: CLI flags > environment > JSON config file > defaults.
Env: CIN_GATEWAY, CIN_OWNER, CIN_ENGINE, CIN_MODELS (comma list), CIN_GPU,
     CIN_VRAM, CIN_CONFIG, CIN_MOCK=1, CIN_PREFETCH, CIN_TOKEN (miner auth,
     sent as X-Miner-Token to the gateway only, never to the engine).
Config file (JSON): {"gateway": "...", "owner": "...", "engine": "...",
                     "models": ["..."], "gpu": "...", "vram": 24, "token": "..."}
Usage: python3 -m cin.miner --gateway http://host:8790 --owner alice \
       --models Qwen/Qwen2.5-7B-Instruct --engine http://127.0.0.1:30000
   or: CIN_GATEWAY=... CIN_OWNER=alice CIN_MODELS=... python3 -m cin.miner
See MINER-README.md."""
import argparse, collections, json, os, random, shutil, signal, subprocess, sys, time
import urllib.error, urllib.request, uuid
from .fingerprint import fingerprint_text, fingerprint_logprobs, extract_logprobs

def call(url, data=None, timeout=30, headers=None):
    req = urllib.request.Request(url, data=json.dumps(data).encode() if data else None,
                                 headers={"Content-Type": "application/json",
                                          **(headers or {})})
    return json.load(urllib.request.urlopen(req, timeout=timeout))

class Backoff:
    """Exponential backoff with full jitter. reset() after any success."""
    def __init__(self, base=1.0, cap=60.0, rng=random.random):
        self.base, self.cap, self.rng, self.n = base, cap, rng, 0
    def next(self):
        delay = self.rng() * min(self.cap, self.base * 2 ** self.n)
        self.n += 1
        return delay
    def reset(self): self.n = 0

class CircuitBreaker:
    """Engine breaker: `threshold` consecutive failures -> open for `cooldown`s,
    then one probe (half-open); probe success closes, failure re-opens."""
    def __init__(self, threshold=3, cooldown=30.0, clock=time.monotonic):
        self.threshold, self.cooldown, self.clock = threshold, cooldown, clock
        self.fails = 0; self.open_until = 0.0
    def allow(self): return self.clock() >= self.open_until
    def ok(self): self.fails = 0; self.open_until = 0.0
    def fail(self):
        self.fails += 1
        if self.fails >= self.threshold:
            self.open_until = self.clock() + self.cooldown
            self.fails = 0
            return True
        return False

def detect_gpu():
    """(name, vram_gb) from nvidia-smi, or (None, None) if unavailable."""
    if not shutil.which("nvidia-smi"): return None, None
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10).stdout.strip()
        name, mem = out.splitlines()[0].rsplit(",", 1)
        return name.strip(), round(float(mem) / 1024, 1)
    except Exception:
        return None, None

def load_config(argv=None, env=None):
    env = os.environ if env is None else env
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", default=env.get("CIN_CONFIG"))
    known, _ = pre.parse_known_args(argv)
    file_cfg = {}
    if known.config:
        with open(known.config) as f: file_cfg = json.load(f)
    def pick(cli, env_key, cfg_key, default=None):
        if cli is not None: return cli
        if env.get(env_key): return env[env_key]
        return file_cfg.get(cfg_key, default)
    a = argparse.ArgumentParser(description="TTB community inference miner")
    a.add_argument("--config", default=known.config, help="JSON config file")
    a.add_argument("--gateway"); a.add_argument("--owner")
    a.add_argument("--gpu"); a.add_argument("--vram", type=float)
    a.add_argument("--models", help="comma-separated model names")
    a.add_argument("--engine"); a.add_argument("--token")
    a.add_argument("--key-file", help="ed25519 seed hex file for owner signature")
    a.add_argument("--mock", action="store_true", default=None)
    a.add_argument("--once", action="store_true")
    a.add_argument("--prefetch", type=int, default=None,
                   help="extra tasks to hold locally beyond the current one")
    a.add_argument("--poll-interval", type=float, default=1.0)
    a.add_argument("--shard", action="store_true", default=None,
                   help="shard mode: run integer layer blocks, no engine")
    a.add_argument("--shard-layers",
                   help="layer range a:b (comma list for several), e.g. 0:8")
    a.add_argument("--shard-cache",
                   help="integer weight cache dir (built from --shard-weights if missing)")
    a.add_argument("--shard-weights",
                   help="HF safetensors path to build the cache from")
    a.add_argument("--shard-bond-contract", type=int, default=None,
                   help="on-chain bond contract_id locked for shard work")
    args = a.parse_args(argv)
    cfg = argparse.Namespace(
        gateway=pick(args.gateway, "CIN_GATEWAY", "gateway"),
        owner=pick(args.owner, "CIN_OWNER", "owner"),
        engine=pick(args.engine, "CIN_ENGINE", "engine", "http://127.0.0.1:30000"),
        gpu=pick(args.gpu, "CIN_GPU", "gpu"),
        vram=pick(args.vram, "CIN_VRAM", "vram"),
        prefetch=int(pick(args.prefetch, "CIN_PREFETCH", "prefetch", 1)),
        token=pick(args.token, "CIN_TOKEN", "token"),
        key_file=pick(args.key_file, "CIN_KEY_FILE", "key_file"),
        mock=bool(args.mock or env.get("CIN_MOCK") == "1" or file_cfg.get("mock")),
        once=args.once, poll_interval=args.poll_interval,
        shard=bool(args.shard or env.get("CIN_SHARD") == "1"
                   or file_cfg.get("shard")),
        shard_layers=pick(args.shard_layers, "CIN_SHARD_LAYERS",
                          "shard_layers"),
        shard_cache=pick(args.shard_cache, "CIN_SHARD_CACHE",
                         "shard_cache", "shard-cache"),
        shard_weights=pick(args.shard_weights, "CIN_SHARD_WEIGHTS",
                           "shard_weights"),
        shard_bond_contract=(args.shard_bond_contract
                             if args.shard_bond_contract is not None
                             else file_cfg.get("shard_bond_contract")))
    models = pick(args.models, "CIN_MODELS", "models")
    cfg.models = ([m.strip() for m in models.split(",") if m.strip()]
                  if isinstance(models, str) else list(models or []))
    if cfg.vram is not None: cfg.vram = float(cfg.vram)
    if cfg.shard and not cfg.models:
        cfg.models = ["minicpm5-1b-shard"]
    if not cfg.gateway or not cfg.owner or not cfg.models:
        a.error("need gateway, owner, models (CLI flags, CIN_* env, or --config file)")
    cfg.gateway = cfg.gateway.rstrip("/"); cfg.engine = cfg.engine.rstrip("/")
    if not cfg.gpu or cfg.vram is None:
        name, vram = detect_gpu()
        cfg.gpu = cfg.gpu or name or "unknown"
        cfg.vram = cfg.vram if cfg.vram is not None else (vram or 0)
    return cfg

def _mock_solve(p):
    """Mock miner answers simple known-answer prompts (canary shapes)."""
    import re as _re
    m = _re.search(r"卖出 (\d+) 件商品，下午卖出 (\d+) 箱、每箱 (\d+) 件", p)
    if m:
        a, b, c = map(int, m.groups()); return str(a + b * c)
    m = _re.search(r"What is (\d+) - (\d+) \+ (\d+)\?", p)
    if m:
        a, b, c = map(int, m.groups()); return str(a - b + c)
    m = _re.search(r"Sort these words alphabetically and join with commas: (.+)", p)
    if m:
        return ",".join(sorted(w.strip() for w in m.group(1).split(",")))
    m = _re.search(r"今年(\d+)岁", p)
    if m:
        return m.group(1)
    m = _re.search(r"(\d+) 公里等于多少米", p)
    if m:
        return str(int(m.group(1)) * 1000)
    m = _re.search(r"原价 (\d+) 元，打八折", p)
    if m:
        return str(int(m.group(1)) * 8 // 10)
    m = _re.search(r"sum\(range\((\d+)\)\)", p)
    if m:
        n = int(m.group(1)); return str(n * (n - 1) // 2)
    for zh, en in [("北京", "Beijing"), ("上海", "Shanghai"),
                   ("广州", "Guangzhou"), ("深圳", "Shenzhen"),
                   ("成都", "Chengdu"), ("杭州", "Hangzhou")]:
        if f"「{zh}」翻译成英文" in p:
            return en
    if "Repeat exactly:" in p:
        return p.split("Repeat exactly: ")[-1]
    return None

def run_engine(cfg, task, call_fn=call):
    """Returns (text, out_tokens, fingerprint, fingerprint_kind).
    Asks engine for logprobs (middle-tier fingerprint); engines that
    reject or omit logprobs downgrade to the token hash chain."""
    if cfg.mock:
        p = task["prompt"]
        text = _mock_solve(p) or f"[mock {task['model']}] {p[:80]}"
        fp = fingerprint_text(text, task["model"], task_id=task["id"],
                              prompt=task["prompt"])
        return text, max(1, len(text) // 4), fp, "tokens"
    body = {"model": task["model"],
            "messages": [{"role": "user", "content": task["prompt"]}],
            "max_tokens": task["max_tokens"], "temperature": 0}
    try:
        r = call_fn(cfg.engine + "/v1/chat/completions",
                    {**body, "logprobs": True, "top_logprobs": 1}, timeout=600)
    except Exception as e:
        # Downgrade only when engine rejects the logprobs parameter
        # (HTTP 400/422); real engine failures must propagate to breaker.
        if getattr(e, "code", None) not in (400, 422) \
                and "logprobs" not in str(e):
            raise
        r = call_fn(cfg.engine + "/v1/chat/completions", body, timeout=600)
    choice = r["choices"][0]
    text = choice["message"]["content"]
    n = r["usage"]["completion_tokens"]
    pieces, lps = extract_logprobs(choice)
    if pieces is not None and "".join(pieces) == text:
        fp = fingerprint_logprobs(pieces, lps, task["model"],
                                  task_id=task["id"], prompt=task["prompt"])
        return text, n, fp, "logprobs"
    fp = fingerprint_text(text, task["model"], task_id=task["id"],
                          prompt=task["prompt"])
    return text, n, fp, "tokens"

def _engine_stream(cfg, task, on_partial, timeout=600):
    """POST engine with stream=true, parse SSE deltas, forward each piece
    via on_partial(text). Returns (text, out_tokens, fingerprint, kind),
    or None if the engine does not speak SSE (caller falls back to the
    whole-response path). Real engine failures raise (breaker food)."""
    body = {"model": task["model"],
            "messages": [{"role": "user", "content": task["prompt"]}],
            "max_tokens": task["max_tokens"], "temperature": 0,
            "stream": True, "stream_options": {"include_usage": True},
            "logprobs": True, "top_logprobs": 1}
    req = urllib.request.Request(
        cfg.engine + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    try:
        resp = urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        if e.code in (400, 422): return None   # stream/logprobs rejected
        raise
    if "text/event-stream" not in resp.headers.get("Content-Type", ""):
        resp.close(); return None              # not SSE: fall back
    pieces, lps, text, n = [], [], "", 0
    for raw in resp:
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:"): continue
        data = line[5:].strip()
        if data == "[DONE]": break
        try: obj = json.loads(data)
        except ValueError: continue
        if obj.get("usage"):
            n = obj["usage"].get("completion_tokens", n)
        for ch in obj.get("choices") or []:
            piece = (ch.get("delta") or {}).get("content") or ""
            if piece:
                text += piece; on_partial(piece)
            lp = (ch.get("logprobs") or {}).get("content") or []
            for ent in lp:
                pieces.append(ent.get("token", ""))
                lps.append(ent.get("logprob", 0.0))
    if not n: n = max(1, len(text) // 4)
    if pieces and "".join(pieces) == text:
        fp = fingerprint_logprobs(pieces, lps, task["model"],
                                  task_id=task["id"], prompt=task["prompt"])
        return text, n, fp, "logprobs"
    fp = fingerprint_text(text, task["model"], task_id=task["id"],
                          prompt=task["prompt"])
    return text, n, fp, "tokens"

def run_engine_streaming(cfg, task, on_partial, call_fn=call, stream_fn=None):
    """Streaming variant of run_engine. on_partial(text) per delta piece.
    Mock: text split into word pieces. Engine without SSE: whole-response
    fallback, delivered as a single partial."""
    if cfg.mock:
        text, n, fp, kind = run_engine(cfg, task, call_fn)
        words = text.split(" ")
        for i, w in enumerate(words):
            on_partial(w if i == 0 else " " + w)
        return text, n, fp, kind
    r = (stream_fn or _engine_stream)(cfg, task, on_partial)
    if r is not None: return r
    text, n, fp, kind = run_engine(cfg, task, call_fn)
    if text: on_partial(text)
    return text, n, fp, kind

def health_check(cfg, call_fn=call, log=print):
    """Report engine/gateway/GPU state. Returns True if engine (or mock) usable."""
    log(f"gpu: {cfg.gpu} vram: {cfg.vram}GB models: {','.join(cfg.models)}")
    ok = True
    if cfg.mock:
        log("engine: mock mode (no local engine needed)")
    else:
        try:
            served = [m["id"] for m in call_fn(cfg.engine + "/v1/models", timeout=10)["data"]]
            log(f"engine: up at {cfg.engine}, serves {served}")
            missing = [m for m in cfg.models if m not in served]
            if missing:
                log(f"engine: WARNING configured models not served: {missing} "
                    f"(model name must match exactly what the engine serves)")
        except Exception as e:
            log(f"engine: DOWN at {cfg.engine} ({e}); will keep retrying, "
                f"start SGLang/vLLM or check --engine")
            ok = False
    try:
        call_fn(cfg.gateway + "/stats", timeout=10)
        log(f"gateway: reachable at {cfg.gateway}")
    except Exception as e:
        log(f"gateway: unreachable at {cfg.gateway} ({e}); will keep retrying")
    return ok

class MinerClient:
    def __init__(self, cfg, call_fn=call, sleep=time.sleep, log=print,
                 backoff=None, breaker=None):
        self.cfg, self.call, self.sleep, self.log = cfg, call_fn, sleep, log
        self.mid = uuid.uuid4().hex[:8]
        self.backoff = backoff or Backoff()
        self.breaker = breaker or CircuitBreaker()
        self.stop = False
        self.queue = collections.deque()   # prefetched tasks held locally
        self.current = None                # task in hand, for graceful abandon
        self.registered = False

    def request_stop(self, *_):
        if not self.stop: self.log("stopping: finishing/abandoning current task...")
        self.stop = True

    def _gw(self, url, data=None, timeout=30):
        """Gateway call with auth header. Token never goes to the engine.
        Only pass headers when a token is set, so plain call_fns keep
        their (url, data, timeout) signature."""
        token = getattr(self.cfg, "token", None)
        if token:
            return self.call(url, data, timeout=timeout,
                             headers={"X-Miner-Token": token})
        return self.call(url, data, timeout=timeout)

    def _register(self):
        body = {"id": self.mid, "owner": self.cfg.owner, "gpu": self.cfg.gpu,
                "vram_gb": self.cfg.vram, "models": self.cfg.models}
        # H4: sign registration with owner key when available.
        key_file = getattr(self.cfg, "key_file", None)
        if key_file:
            from .chain import Keypair
            seed = bytes.fromhex(open(key_file).read().strip().splitlines()[0])
            kp = Keypair(seed)
            if kp.account.hex() != self.cfg.owner.lower():
                self.log("warning: key file account != owner")
            ts = int(time.time())
            msg = (f"ALKAID-MINER-REGISTER-v1|{self.cfg.owner.lower()}|"
                   f"{self.mid}|{ts}").encode()
            body["owner_ts"] = ts
            body["owner_sig"] = kp.sign(msg).hex()
        self._gw(self.cfg.gateway + "/miner/register", body)
        self.registered = True
        self.log(f"miner {self.mid} registered for {self.cfg.owner}")

    def _abandon(self, task):
        """Best-effort hand-back. Gateways without /miner/abandon rely on
        lease expiry to return the task to the pool."""
        try:
            self._gw(self.cfg.gateway + "/miner/abandon",
                      {"miner_id": self.mid, "task_id": task["id"]}, timeout=5)
            self.log(f"task {task['id']} handed back")
        except Exception:
            self.log(f"task {task['id']} abandoned (lease will expire)")

    def _abandon_all(self):
        if self.current: self._abandon(self.current); self.current = None
        while self.queue: self._abandon(self.queue.popleft())

    def _engine_probe(self):
        if self.cfg.mock: return True
        try:
            self.call(self.cfg.engine + "/v1/models", timeout=10)
            self.breaker.ok(); self.log("engine: back up, resuming work")
            return True
        except Exception:
            self.breaker.fail(); return False

    def run(self):
        while not self.stop:
            if not self.queue:
                try:
                    if not self.registered: self._register()
                    if not self.breaker.allow():
                        self.sleep(min(5.0, self.breaker.cooldown))
                        if not self.stop: self._engine_probe()
                        continue
                    r = self._gw(f"{self.cfg.gateway}/miner/poll"
                                  f"?miner_id={self.mid}&prefetch={self.cfg.prefetch}")
                    self.queue.extend(r.get("tasks") or ([r["task"]] if r.get("task") else []))
                    self.backoff.reset()
                except Exception as e:  # gateway down / restarted / dropped us
                    self.registered = False
                    delay = self.backoff.next()
                    self.log(f"gateway error ({e}); retry in {delay:.1f}s")
                    if self.cfg.once: return 1
                    self.sleep(delay); continue
                if not self.queue:
                    if self.cfg.once: self.log("no task"); return 0
                    self.sleep(self.cfg.poll_interval); continue
            # probe/calibration batch: run ALL streams concurrently --
            # serial execution would fail simultaneous-capacity probes
            if self.queue and self.queue[0].get("kind") in ("probe", "calibration"):
                batch = [t for t in self.queue
                         if t.get("kind") in ("probe", "calibration")]
                self.queue = collections.deque(
                    t for t in self.queue if t not in batch)
                import threading as _th
                def _one(task):
                    try:
                        text, n, fp, fp_kind = run_engine(self.cfg, task, self.call)
                        self._gw(self.cfg.gateway + "/miner/complete",
                                 {"miner_id": self.mid, "task_id": task["id"],
                                  "text": text, "out_tokens": n,
                                  "fingerprint": fp,
                                  "fingerprint_kind": fp_kind})
                    except Exception as e:
                        self.log(f"probe task {task['id']} failed ({e})")
                        self._abandon(task)
                ths = [_th.Thread(target=_one, args=(t,)) for t in batch]
                for th in ths: th.start()
                for th in ths: th.join()
                self.log(f"probe batch of {len(batch)} done concurrently")
                if self.cfg.once:
                    self._abandon_all(); return 0
                continue
            task = self.queue.popleft()  # prefetched: no RTT before starting
            self.current = task
            try:
                if task.get("stream"):
                    seq = [0]
                    def on_partial(piece, _task=task, _seq=seq):
                        # best-effort: a lost partial never fails the task,
                        # final complete still delivers + settles
                        try:
                            self._gw(self.cfg.gateway + "/miner/partial",
                                      {"miner_id": self.mid,
                                       "task_id": _task["id"],
                                       "seq": _seq[0], "text": piece},
                                      timeout=10)
                        except Exception:
                            pass
                        _seq[0] += 1
                    text, n, fp, fp_kind = run_engine_streaming(
                        self.cfg, task, on_partial, self.call)
                else:
                    text, n, fp, fp_kind = run_engine(self.cfg, task, self.call)
            except Exception as e:      # engine died mid-task
                self.current = None
                if self.breaker.fail():
                    self.log(f"engine failing ({e}); circuit open, pausing "
                             f"{self.breaker.cooldown:.0f}s")
                    self._abandon(task); self._abandon_all()
                else:
                    self.log(f"engine error ({e}); handing task back")
                    self._abandon(task)
                if self.cfg.once: return 1
                continue
            self.breaker.ok()
            if self.stop:               # Ctrl+C during inference: don't submit
                self._abandon_all(); break
            try:
                r = self._gw(self.cfg.gateway + "/miner/complete",
                              {"miner_id": self.mid, "task_id": task["id"],
                               "text": text, "out_tokens": n, "fingerprint": fp,
                               "fingerprint_kind": fp_kind})
                self.log(f"task {task['id']} {r}")
            except Exception as e:      # result lost; lease expiry re-queues it
                self.registered = False
                self.log(f"submit failed ({e}); task will be re-queued by lease")
            self.current = None
            if self.cfg.once:
                self._abandon_all(); return 0
        self._abandon_all()
        self.log("miner stopped")
        return 0

class ShardMinerClient:
    """Shard mode: claim integer layer blocks, compute, submit output
    + hash. No engine, no GPU needed; weights are the int16 cache
    (mmap). CIN_SHARD_CHEAT=1 flips one output bit (test-only, for
    audit/slash simulation)."""

    def __init__(self, cfg, call_fn=call, sleep=time.sleep, log=print):
        self.cfg, self.call, self.sleep, self.log = cfg, call_fn, sleep, log
        self.mid = uuid.uuid4().hex[:8]
        self.stop = False
        self.registered = False
        self.backoff = Backoff()
        ranges = []
        for part in str(cfg.shard_layers or "0:24").split(","):
            a, b = part.split(":")
            ranges.append((int(a), int(b)))
        self.ranges = ranges
        self.embed = any(a == 0 for a, _ in ranges)
        self.head = any(b == 24 for _, b in ranges)
        from . import shard as S
        self.S = S
        self.sw = self._load_weights()

    def _load_weights(self):
        S = self.S
        cache = self.cfg.shard_cache
        sw = None
        if os.path.exists(os.path.join(cache, "manifest.json")):
            sw = S.ShardWeights(cache)
        need = [li for a, b in self.ranges for li in range(a, b)]
        ok = sw is not None and all(
            sw.has_block(a, b, embed=(a == 0), head=(b == 24))
            for a, b in self.ranges)
        if not ok:
            if not self.cfg.shard_weights:
                raise SystemExit(
                    f"shard cache {cache} missing layers {need}; "
                    "pass --shard-weights <safetensors> to build it")
            self.log(f"building integer weight cache in {cache} ...")
            S.build_cache(self.cfg.shard_weights, cache,
                          layers=sorted(set(need)),
                          embed_head=True, log=self.log)
            sw = S.ShardWeights(cache)
        self.log(f"shard weights ready: ranges={self.ranges} "
                 f"embed={self.embed} head={self.head}")
        return sw

    def request_stop(self, *_):
        self.stop = True

    def _gw(self, url, data=None, timeout=30):
        token = getattr(self.cfg, "token", None)
        if token:
            return self.call(url, data, timeout=timeout,
                             headers={"X-Miner-Token": token})
        return self.call(url, data, timeout=timeout)

    def _register(self):
        body = {"id": self.mid, "owner": self.cfg.owner,
                "ranges": [list(r) for r in self.ranges],
                "embed": self.embed, "head": self.head,
                "bond_contract_id": self.cfg.shard_bond_contract}
        key_file = getattr(self.cfg, "key_file", None)
        if key_file:
            from .chain import Keypair
            seed = bytes.fromhex(open(key_file).read().strip().splitlines()[0])
            kp = Keypair(seed)
            ts = int(time.time())
            msg = (f"ALKAID-MINER-REGISTER-v1|{self.cfg.owner.lower()}|"
                   f"{self.mid}|{ts}").encode()
            body["owner_ts"] = ts
            body["owner_sig"] = kp.sign(msg).hex()
        self._gw(self.cfg.gateway + "/shard/register", body)
        self.registered = True
        self.log(f"shard miner {self.mid} registered ranges={self.ranges}")

    def _run_task_c(self, task, inp):
        """C engine path (shard-c/shard_c block). Bit-identical to the
        Python path; returns (out_bytes_or_None, next_token, logits_hash).
        Raises on any failure so the caller can fall back to Python."""
        import json as _json, tempfile
        a, b = task["layers"]
        bin_path = os.environ["CIN_SHARD_C_BIN"]
        with tempfile.TemporaryDirectory() as td:
            out_path = os.path.join(td, "out.bin")
            cmd = [bin_path, "block", "--cache", self.cfg.shard_cache,
                   "--layers", f"{a}:{b}", "--bits", str(task["bits"]),
                   "--output", out_path]
            if task["embed"]:
                toks = _json.loads(inp.decode())
                cmd += ["--tokens", ",".join(str(t) for t in toks)]
            else:
                in_path = os.path.join(td, "in.bin")
                with open(in_path, "wb") as f:
                    f.write(inp)
                cmd += ["--input", in_path, "--T", str(task["T"])]
            if task["head"]:
                cmd += ["--head"]
            r = subprocess.run(cmd, capture_output=True, text=True,
                               timeout=3600)
            if r.returncode != 0:
                raise RuntimeError(
                    f"shard_c exit {r.returncode}: {r.stderr.strip()}")
            if task["head"]:
                head = _json.loads(r.stdout.strip().splitlines()[-1])
                return None, head["next_token"], head["logits_hash"]
            with open(out_path, "rb") as f:
                return f.read(), None, None

    def run_task(self, task):
        import base64 as _b64, json as _json
        S = self.S
        a, b = task["layers"]
        inp = _b64.b64decode(task["input_b64"])
        t0 = time.time()
        body = {"miner_id": self.mid, "job_id": task["job_id"],
                "step": task["step"], "block_idx": task["block_idx"],
                "audit": task.get("kind") == "shard_audit"}
        if os.environ.get("CIN_SHARD_C_BIN"):
            # Opt-in C engine; default (env unset) is the Python path
            # below, unchanged. On C failure fall back to Python (the
            # reference) unless CIN_SHARD_C_STRICT=1.
            try:
                out, nxt, logits_hash = self._run_task_c(task, inp)
                if task["head"]:
                    body["next_token"] = nxt
                    body["logits_hash"] = logits_hash
                    if os.environ.get("CIN_SHARD_CHEAT") == "1":
                        body["next_token"] = nxt + 1  # test-only cheat
                if out is not None:
                    if os.environ.get("CIN_SHARD_CHEAT") == "1":
                        out = bytes([out[0] ^ 1]) + out[1:]
                    body["output_b64"] = _b64.b64encode(out).decode()
                r = self._gw(self.cfg.gateway + "/shard/complete", body,
                             timeout=120)
                self.log(f"shard job {task['job_id']} step {task['step']} "
                         f"block {task['block_idx']} layers[{a},{b}) "
                         f"via C binary {time.time()-t0:.2f}s -> {r}")
                return r
            except Exception as e:
                if os.environ.get("CIN_SHARD_C_STRICT") == "1":
                    raise
                self.log(f"shard C binary failed ({e}); Python fallback")
        if task["embed"]:
            toks = _json.loads(inp.decode())
            x = S.block_forward(self.sw, a, b, None, embed_tokens=toks)
            out = S.iface_encode(x, task["bits"])
        elif task["head"]:
            x = S.iface_decode(inp, task["T"], task["bits"])
            nxt, logits_b = S.block_forward(self.sw, a, b, x, head=True)
            body["next_token"] = nxt
            body["logits_hash"] = S.sha256_hex(logits_b)
            if os.environ.get("CIN_SHARD_CHEAT") == "1":
                body["next_token"] = nxt + 1  # test-only cheat
            out = None
        else:
            x = S.iface_decode(inp, task["T"], task["bits"])
            y = S.block_forward(self.sw, a, b, x)
            out = S.iface_encode(y, task["bits"])
        if out is not None:
            if os.environ.get("CIN_SHARD_CHEAT") == "1":
                out = bytes([out[0] ^ 1]) + out[1:]  # test-only 1-bit flip
            body["output_b64"] = _b64.b64encode(out).decode()
        r = self._gw(self.cfg.gateway + "/shard/complete", body,
                     timeout=120)
        self.log(f"shard job {task['job_id']} step {task['step']} "
                 f"block {task['block_idx']} layers[{a},{b}) "
                 f"{time.time()-t0:.2f}s -> {r}")
        return r

    def run(self):
        while not self.stop:
            try:
                if not self.registered:
                    self._register()
                r = self._gw(f"{self.cfg.gateway}/shard/poll"
                             f"?miner_id={self.mid}")
                self.backoff.reset()
            except Exception as e:
                self.registered = False
                delay = self.backoff.next()
                self.log(f"gateway error ({e}); retry in {delay:.1f}s")
                if self.cfg.once:
                    return 1
                self.sleep(delay)
                continue
            task = r.get("task")
            if not task:
                if self.cfg.once:
                    self.log("no shard task")
                    return 0
                self.sleep(self.cfg.poll_interval)
                continue
            try:
                self.run_task(task)
            except Exception as e:
                self.log(f"shard task failed ({e})")
                if self.cfg.once:
                    return 1
            if self.cfg.once:
                return 0
        self.log("shard miner stopped")
        return 0


def main(argv=None):
    cfg = load_config(argv)
    if cfg.shard:
        client = ShardMinerClient(cfg)
        signal.signal(signal.SIGINT, client.request_stop)
        signal.signal(signal.SIGTERM, client.request_stop)
        return client.run()
    health_check(cfg)
    client = MinerClient(cfg)
    signal.signal(signal.SIGINT, client.request_stop)
    signal.signal(signal.SIGTERM, client.request_stop)
    return client.run()

if __name__ == "__main__": sys.exit(main())
