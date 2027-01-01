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
import argparse, collections, json, os, random, secrets, shutil, signal, subprocess, sys, time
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

def ensure_miner_token(cfg, log=print):
    """Gateway requires X-Miner-Token, TOFU-bound to the owner on
    first register. Manual shard runs used to 401 with no hint where
    a token comes from (external miner report 2027-01-01): generate
    one and persist it (600) so restarts keep the same binding.
    No token_file on cfg (tests/embedders) -> ephemeral only."""
    if getattr(cfg, "token", None):
        return cfg.token
    path = getattr(cfg, "token_file", None)
    if path and os.path.exists(path):
        tok = open(path).read().strip()
        if tok:
            cfg.token = tok
            return tok
    cfg.token = secrets.token_hex(24)
    if path:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(cfg.token + "\n")
        log(f"miner token generated and saved to {path} "
            f"(keep it: gateway binds it to your owner on first "
            f"register; losing it locks this owner out)")
    return cfg.token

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
    a.add_argument("--token-file", help="persist auto-generated miner token here (default .alkaid-miner-token)")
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
    a.add_argument("--shard-serve", type=int, default=None,
                   help="direct-serve shard blocks on this port for "
                        "decentralized clients (cin.client); no gateway "
                        "polling needed")
    a.add_argument("--shard-host", default=None,
                   help="bind host for --shard-serve (default 127.0.0.1)")
    a.add_argument("--shard-endpoint",
                   help="public base URL of this miner's shard endpoint, "
                        "announced to the gateway directory so clients "
                        "can discover and call it directly")
    a.add_argument("--shard-serve-token",
                   help="require this X-Shard-Token on direct block calls")
    a.add_argument("--shard-c-bin",
                   help="path to shard-c C engine binary "
                        "(default: CIN_SHARD_C_BIN env or miner.json)")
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
        token_file=pick(args.token_file, "CIN_TOKEN_FILE", "token_file",
                        ".alkaid-miner-token"),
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
                             else file_cfg.get("shard_bond_contract")),
        shard_serve=(args.shard_serve if args.shard_serve is not None
                     else file_cfg.get("shard_serve")),
        shard_host=pick(args.shard_host, "CIN_SHARD_HOST",
                        "shard_host", "127.0.0.1"),
        shard_endpoint=pick(args.shard_endpoint, "CIN_SHARD_ENDPOINT",
                            "shard_endpoint"),
        shard_serve_token=pick(args.shard_serve_token,
                               "CIN_SHARD_SERVE_TOKEN",
                               "shard_serve_token"),
        shard_c_bin=pick(args.shard_c_bin, "CIN_SHARD_C_BIN",
                         "shard_c_bin"))
    models = pick(args.models, "CIN_MODELS", "models")
    cfg.models = ([m.strip() for m in models.split(",") if m.strip()]
                  if isinstance(models, str) else list(models or []))
    if cfg.vram is not None: cfg.vram = float(cfg.vram)
    if cfg.shard_serve:
        cfg.shard = True
    if cfg.shard and not cfg.models:
        cfg.models = ["minicpm5-1b-shard"]
    if not cfg.owner or not cfg.models or (not cfg.gateway
                                           and not cfg.shard_serve):
        a.error("need gateway (unless --shard-serve), owner, models "
                "(CLI flags, CIN_* env, or --config file)")
    cfg.gateway = (cfg.gateway or "").rstrip("/")
    cfg.engine = cfg.engine.rstrip("/")
    if cfg.shard_endpoint:
        cfg.shard_endpoint = cfg.shard_endpoint.rstrip("/")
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
        ensure_miner_token(self.cfg, self.log)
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

def verify_hop(task, inp):
    """Verify a shard task's input against its hash-chain proof
    before computing. Returns (ok, reason): the input bytes must
    hash to input_hash, and for block_idx > 0 they must be exactly
    the previous block's output committed by prev_hash =
    block_hash(prev_prev_hash, block_idx-1, prev_input, input) --
    so an input altered (or swapped) in transit is refused, never
    computed on. Tasks without proof fields (old gateway) pass the
    checks that are present."""
    import hashlib as _hl, struct as _st
    ih = task.get("input_hash")
    if ih and _hl.sha256(inp).hexdigest() != ih:
        return False, "input_hash mismatch"
    bi = int(task.get("block_idx", 0))
    if bi > 0 and task.get("prev_hash"):
        prev_prev = task.get("prev_prev_hash") or ""
        prev_ih = task.get("prev_input_hash") or ""
        if not prev_ih:
            return False, "missing prev_input_hash chain proof"
        h = _hl.sha256()
        h.update(bytes.fromhex(prev_prev) if prev_prev
                 else b"\x00" * 32)
        h.update(_st.pack("<q", bi - 1))
        h.update(bytes.fromhex(prev_ih))
        h.update(inp)
        if h.hexdigest() != task["prev_hash"]:
            return False, "prev_hash chain mismatch"
    return True, ""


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
        server = getattr(self, "_server", None)
        if server is not None:
            import threading as _th
            _th.Thread(target=server.shutdown, daemon=True).start()

    def _gw(self, url, data=None, timeout=30):
        token = getattr(self.cfg, "token", None)
        if token:
            return self.call(url, data, timeout=timeout,
                             headers={"X-Miner-Token": token})
        return self.call(url, data, timeout=timeout)

    def _register(self):
        ensure_miner_token(self.cfg, self.log)
        body = {"id": self.mid, "owner": self.cfg.owner,
                "ranges": [list(r) for r in self.ranges],
                "embed": self.embed, "head": self.head,
                "jacobi": True, "comp": self.S.comp_available(),
                "batch": True,
                "bond_contract_id": self.cfg.shard_bond_contract,
                # Direct endpoint announcement: the gateway is only a
                # discovery directory here; decentralized clients call
                # this URL themselves and settle on-chain themselves.
                "endpoint": getattr(self.cfg, "shard_endpoint", None)}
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
        Python path; returns (out_bytes_or_None, next_token,
        logits_hash, next_tokens).  next_tokens (argmax at every
        position) only for Jacobi head tasks (impl-2), via
        --logits-output.  Raises on any failure so the caller can
        fall back to Python."""
        import json as _json, tempfile
        a, b = task["layers"]
        bin_path = (getattr(self.cfg, "shard_c_bin", None)
                    or os.environ["CIN_SHARD_C_BIN"])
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
            jacobi = bool(task.get("jacobi_window")) and task["head"]
            lg_path = os.path.join(td, "logits.bin")
            if task["head"]:
                cmd += ["--head"]
                if jacobi:
                    cmd += ["--logits-output", lg_path]
            r = subprocess.run(cmd, capture_output=True, text=True,
                               timeout=3600)
            if r.returncode != 0:
                raise RuntimeError(
                    f"shard_c exit {r.returncode}: {r.stderr.strip()}")
            if task["head"]:
                head = _json.loads(r.stdout.strip().splitlines()[-1])
                nts = None
                if jacobi:
                    import numpy as _np
                    lg = _np.fromfile(lg_path, dtype="<i8").reshape(
                        task["T"], -1)
                    nts = [int(v) for v in _np.argmax(lg, axis=1)]
                return None, head["next_token"], head["logits_hash"], nts
            with open(out_path, "rb") as f:
                return f.read(), None, None, None

    def compute_block(self, task, inp):
        """Compute one shard block. Returns dict with output_b64 (or
        next_token+logits_hash for head), output_hash (hash-chain head
        for this block, given task prev_hash/block_idx) and engine
        ("c" | "python"). Shared by gateway polling and direct serve;
        C engine when configured (install.sh sets CIN_SHARD_C_BIN /
        miner.json shard_c_bin), Python reference fallback on C
        failure unless CIN_SHARD_C_STRICT=1."""
        import base64 as _b64, json as _json, struct as _struct
        S = self.S
        a, b = task["layers"]
        t0 = time.time()
        out = nxt = logits_hash = next_tokens = None
        engine = "python"
        c_bin = (getattr(self.cfg, "shard_c_bin", None)
                 or os.environ.get("CIN_SHARD_C_BIN"))
        if c_bin:
            try:
                out, nxt, logits_hash, next_tokens = \
                    self._run_task_c(task, inp)
                engine = "c"
            except Exception as e:
                if os.environ.get("CIN_SHARD_C_STRICT") == "1":
                    raise
                self.log(f"shard C binary failed ({e}); Python fallback")
                out = nxt = logits_hash = next_tokens = None
        if engine == "python":
            if task["head"]:
                if task["embed"]:
                    toks = _json.loads(inp.decode())
                    nxt, logits_b = S.block_forward(
                        self.sw, a, b, None, embed_tokens=toks,
                        head=True)
                else:
                    x = S.iface_decode(inp, task["T"], task["bits"])
                    nxt, logits_b = S.block_forward(
                        self.sw, a, b, x, head=True)
                logits_hash = S.sha256_hex(logits_b)
                out = None
                if task.get("jacobi_window"):
                    import numpy as _np
                    lg = _np.frombuffer(logits_b, dtype="<i8").reshape(
                        task["T"], -1)
                    next_tokens = [int(v) for v in
                                   _np.argmax(lg, axis=1)]
            elif task["embed"]:
                toks = _json.loads(inp.decode())
                x = S.block_forward(self.sw, a, b, None,
                                    embed_tokens=toks)
                out = S.iface_encode(x, task["bits"])
            else:
                x = S.iface_decode(inp, task["T"], task["bits"])
                y = S.block_forward(self.sw, a, b, x)
                out = S.iface_encode(y, task["bits"])
        if os.environ.get("CIN_SHARD_CHEAT") == "1":
            # test-only: 1-bit flip / wrong token, for audit checks
            if out is not None:
                out = bytes([out[0] ^ 1]) + out[1:]
            if nxt is not None:
                nxt = nxt + 1
            if next_tokens is not None:
                next_tokens = next_tokens[:-1] + [next_tokens[-1] + 1]
        if task["head"] and task.get("jacobi_window"):
            # hash-chain commitment matches gateway _out_bytes
            out_bytes = (_struct.pack("<q", task["T"])
                         + _struct.pack(f"<{task['T']}q", *next_tokens)
                         + bytes.fromhex(logits_hash))
        elif task["head"]:
            out_bytes = (_struct.pack("<q", int(nxt))
                         + bytes.fromhex(logits_hash))
        else:
            out_bytes = out
        result = {"owner": self.cfg.owner, "miner_id": self.mid,
                  "layers": [a, b], "engine": engine,
                  "elapsed_s": round(time.time() - t0, 3),
                  "output_hash": S.block_hash(
                      task.get("prev_hash", ""),
                      int(task.get("block_idx", 0)), inp, out_bytes)}
        if task.get("output_comp") and out is not None:
            # ALC1 transport frame; output_hash above already
            # commits to canonical `out`
            result["output_b64"] = _b64.b64encode(
                S.comp_encode_raw(out, task["T"],
                                  task["bits"])).decode()
            result["output_comp"] = True
        if task["head"]:
            result["next_token"] = int(nxt)
            result["logits_hash"] = logits_hash
            if next_tokens is not None:
                result["next_tokens"] = next_tokens
        elif "output_b64" not in result:
            result["output_b64"] = _b64.b64encode(out).decode()
        return result

    def compute_batch(self, task):
        """Microbatch task: several jobs' same block, segmented
        attention. Each item is hop-verified against its own
        hash chain before compute; invalid items are rejected
        individually and the rest still compute (segment lengths
        of the survivors only -- batch invariance makes the
        result identical either way). Returns per-item completion
        dicts for /shard/complete {items: [...]}. Python engine
        only: the C engine has no segmented mode yet."""
        import base64 as _b64, hashlib as _hl, json as _json, \
            struct as _struct
        S = self.S
        a, b = task["layers"]
        raw = _b64.b64decode(task["input_b64"])
        items = task["items"]
        if task["embed"]:
            toks = _json.loads(raw.decode())
            slices, off = [], 0
            for it in items:
                seg = toks[off:off + it["T"]]; off += it["T"]
                slices.append((seg, _json.dumps(seg).encode()))
        else:
            row = S.iface_bytes_per_token(task["bits"])
            slices, off = [], 0
            for it in items:
                n = it["T"] * row
                slices.append((raw[off:off + n], raw[off:off + n]))
                off += n
        live = []
        for it, (seg, inp) in zip(items, slices):
            ok, reason = verify_hop(it, inp)
            if ok:
                live.append((it, seg, inp))
            else:
                self.log(f"shard batch hop reject {it['job_id']} "
                         f"step {it['step']} block "
                         f"{it['block_idx']}: {reason}")
                self._gw(self.cfg.gateway + "/shard/reject",
                         {"miner_id": self.mid,
                          "job_id": it["job_id"],
                          "step": it["step"],
                          "block_idx": it["block_idx"],
                          "reason": reason,
                          "got_input_hash":
                              _hl.sha256(inp).hexdigest()},
                         timeout=60)
        if not live:
            return []
        segments = [it["T"] for it, _, _ in live]
        if task["embed"]:
            cat = [t for _, seg, _ in live for t in seg]
            if task["head"]:
                nxts, logits_b = S.block_forward(
                    self.sw, a, b, None, embed_tokens=cat,
                    head=True, segments=segments)
                y = None
            else:
                y = S.block_forward(self.sw, a, b, None,
                                    embed_tokens=cat,
                                    segments=segments)
        else:
            x = S.iface_decode(b"".join(seg for _, seg, _ in live),
                               sum(segments), task["bits"])
            if task["head"]:
                nxts, logits_b = S.block_forward(
                    self.sw, a, b, x, head=True, segments=segments)
                y = None
            else:
                y = S.block_forward(self.sw, a, b, x,
                                    segments=segments)
        out = []
        if task["head"]:
            import numpy as _np
            lg = _np.frombuffer(logits_b, dtype="<i8").reshape(
                sum(segments), -1)
            off = 0
            for (it, _, inp), nxt in zip(live, nxts):
                seg_logits = lg[off:off + it["T"]].tobytes()
                off += it["T"]
                lh = S.sha256_hex(seg_logits)
                out_bytes = _struct.pack("<q", int(nxt)) + \
                    bytes.fromhex(lh)
                out.append({
                    "job_id": it["job_id"], "step": it["step"],
                    "block_idx": it["block_idx"],
                    "next_token": int(nxt), "logits_hash": lh,
                    "input_hash": _hl.sha256(inp).hexdigest(),
                    "output_hash": S.block_hash(
                        it.get("prev_hash", ""), it["block_idx"],
                        inp, out_bytes)})
        else:
            enc = S.iface_encode(y, task["bits"])
            row = S.iface_bytes_per_token(task["bits"])
            off = 0
            for it, _, inp in live:
                n = it["T"] * row
                seg_out = enc[off:off + n]; off += n
                out.append({
                    "job_id": it["job_id"], "step": it["step"],
                    "block_idx": it["block_idx"],
                    "output_b64": _b64.b64encode(seg_out).decode(),
                    "input_hash": _hl.sha256(inp).hexdigest(),
                    "output_hash": S.block_hash(
                        it.get("prev_hash", ""), it["block_idx"],
                        inp, seg_out)})
        return out

    def run_task(self, task):
        import base64 as _b64, hashlib as _hl
        a, b = task["layers"]
        if task.get("kind") == "shard_batch":
            t0 = time.time()
            items = self.compute_batch(task)
            if not items:
                return {"accepted": False,
                        "error": "all batch items rejected"}
            r = self._gw(self.cfg.gateway + "/shard/complete",
                         {"miner_id": self.mid, "items": items},
                         timeout=120)
            self.log(f"shard batch layers[{a},{b}) "
                     f"{len(items)} jobs T={task['T']} "
                     f"{time.time()-t0:.2f}s -> {r}")
            return r
        inp = _b64.b64decode(task["input_b64"])
        if task.get("input_comp"):
            try:
                inp = self.S.comp_decode_raw(inp, task["T"],
                                             task["bits"])
            except Exception as e:
                return {"accepted": False,
                        "error": f"input_comp undecodable: {e}"}
        ok, reason = verify_hop(task, inp)
        if not ok:
            # altered/swapped input: refuse, gateway redispatches
            self.log(f"shard hop reject {task['job_id']} step "
                     f"{task['step']} block {task['block_idx']}: "
                     f"{reason}")
            if task.get("kind") == "shard":
                return self._gw(
                    self.cfg.gateway + "/shard/reject",
                    {"miner_id": self.mid, "job_id": task["job_id"],
                     "step": task["step"],
                     "block_idx": task["block_idx"],
                     "reason": reason,
                     "got_input_hash": _hl.sha256(inp).hexdigest()},
                    timeout=60)
            return {"accepted": False, "error": reason}
        t0 = time.time()
        res = self.compute_block(task, inp)
        body = {"miner_id": self.mid, "job_id": task["job_id"],
                "step": task["step"], "block_idx": task["block_idx"],
                "audit": task.get("kind") in ("shard_audit",
                                              "shard_retro_audit"),
                "input_hash": _hl.sha256(inp).hexdigest(),
                "output_hash": res.get("output_hash")}
        for k in ("output_b64", "output_comp", "next_token",
                  "logits_hash", "next_tokens"):
            if k in res:
                body[k] = res[k]
        r = self._gw(self.cfg.gateway + "/shard/complete", body,
                     timeout=120)
        self.log(f"shard job {task['job_id']} step {task['step']} "
                 f"block {task['block_idx']} layers[{a},{b}) "
                 f"via {res['engine']} {time.time()-t0:.2f}s -> {r}")
        return r

    # -- direct serve (decentralized client calls this miner) --
    def shard_info(self):
        return {"owner": self.cfg.owner, "miner_id": self.mid,
                "ranges": [list(r) for r in self.ranges],
                "embed": self.embed, "head": self.head,
                "model": self.S.MODEL_NAME,
                "model_id": self.S.MODEL_ID,
                "model_version": self.S.MODEL_VERSION,
                "spec_hash": self.sw.man.get("spec_hash"),
                "engine": "c" if (getattr(self.cfg, "shard_c_bin", None)
                                  or os.environ.get("CIN_SHARD_C_BIN"))
                          else "python",
                "endpoint": getattr(self.cfg, "shard_endpoint", None),
                "jacobi": True, "comp": self.S.comp_available(),
                "batch": True,
                "bond_contract_id": self.cfg.shard_bond_contract}

    def serve(self):
        """HTTP direct-serve mode: GET /shard/info, POST /shard/block.
        If --gateway + --shard-endpoint are set, also announce to the
        gateway directory every 20s (discovery only; execution and
        settlement bypass the gateway). Serialize block compute with
        a lock: one CPU block at a time per miner process."""
        import base64 as _b64, hmac as _hmac, threading as _th
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        miner = self
        compute_lock = _th.Lock()
        token = getattr(self.cfg, "shard_serve_token", None)

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a): pass
            def _json(self, code, obj):
                body = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers(); self.wfile.write(body)
            def do_GET(self):
                if self.path.rstrip("/") in ("/shard/info", "/health", ""):
                    return self._json(200, miner.shard_info())
                return self._json(404, {"error": "not found"})
            def do_POST(self):
                if self.path.rstrip("/") != "/shard/block":
                    return self._json(404, {"error": "not found"})
                if token and not _hmac.compare_digest(
                        self.headers.get("X-Shard-Token", ""), token):
                    return self._json(401, {"error": "bad X-Shard-Token"})
                try:
                    n = int(self.headers.get("Content-Length", 0))
                    if n > 16 * 1024 * 1024:
                        return self._json(413, {"error": "body too large"})
                    task = json.loads(self.rfile.read(n) or b"{}")
                    a, b = [int(v) for v in task["layers"]]
                    if (a, b) not in miner.ranges:
                        return self._json(400, {
                            "error": f"miner does not hold layers "
                                     f"[{a},{b}); holds {miner.ranges}"})
                    if bool(task.get("embed")) != (a == 0):
                        return self._json(400, {
                            "error": "embed must be true iff layers start at 0"})
                    if bool(task.get("head")) != (b == miner.S.LAYERS):
                        return self._json(400, {
                            "error": "head must be true iff layers end at 24"})
                    if int(task.get("bits", 32)) not in (32, 12, 8):
                        return self._json(400, {"error": "bits 32/12/8"})
                    task = {**task, "layers": [a, b],
                            "embed": a == 0, "head": b == miner.S.LAYERS,
                            "bits": int(task.get("bits", 32)),
                            "T": int(task["T"])}
                    inp = _b64.b64decode(task["input_b64"])
                    if task.get("input_comp"):
                        inp = miner.S.comp_decode_raw(
                            inp, task["T"], task["bits"])
                    if task.get("input_hash") and \
                            miner.S.sha256_hex(inp) != task["input_hash"]:
                        return self._json(400, {"error": "input_hash mismatch"})
                    with compute_lock:
                        res = miner.compute_block(task, inp)
                    res.update({"job_id": task.get("job_id"),
                                "step": task.get("step"),
                                "block_idx": task.get("block_idx")})
                    miner.log(
                        f"direct block job {task.get('job_id')} step "
                        f"{task.get('step')} layers[{a},{b}) via "
                        f"{res['engine']} {res['elapsed_s']}s")
                    return self._json(200, res)
                except Exception as e:
                    return self._json(400, {"error": str(e)[:300]})

        host = getattr(self.cfg, "shard_host", "127.0.0.1")
        port = int(self.cfg.shard_serve)
        server = ThreadingHTTPServer((host, port), H)
        server.daemon_threads = True
        self._server = server
        if self.cfg.gateway and getattr(self.cfg, "shard_endpoint", None):
            def _announce():
                while not self.stop:
                    try:
                        self._register()
                    except Exception as e:
                        self.log(f"directory announce failed ({e})")
                    for _ in range(20):
                        if self.stop: return
                        time.sleep(1)
            _th.Thread(target=_announce, daemon=True).start()
        self.log(f"shard direct-serve on http://{host}:{port} "
                 f"ranges={self.ranges} owner={self.cfg.owner} "
                 f"engine={self.shard_info()['engine']}")
        try:
            server.serve_forever(poll_interval=0.5)
        except KeyboardInterrupt:
            pass
        return 0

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
        if cfg.shard_serve:
            return client.serve()
        return client.run()
    health_check(cfg)
    client = MinerClient(cfg)
    signal.signal(signal.SIGINT, client.request_stop)
    signal.signal(signal.SIGTERM, client.request_stop)
    return client.run()

if __name__ == "__main__": sys.exit(main())
