"""Gateway: OpenAI-compatible API over the shard network + shard
miner endpoints. Stdlib http.server. Run: python3 -m cin.gateway
(port 8790). Miners poll outbound; buyers POST /v1/chat/completions
and the job is assembled from integer shard blocks (bit-exact,
hash-chain audited). Whole-model float dispatch was removed
2027-01-01 -- every tenant must be bit-exact verifiable."""
import hashlib, hmac, json, os, re, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs
from .shard_gateway import ShardBook
from . import market as _market
from . import shard as _shard

shard_book = ShardBook()
SHARD_MODELS = ("minicpm5-1b", "minicpm5-1b-shard")
# M7: one lock around all gateway state mutations (ThreadingHTTPServer).
# Chat/shard wait loops run outside the lock so completions proceed.
_state_lock = threading.RLock()

def _user_keys():
    keys = {}
    for pair in os.environ.get("CIN_USER_KEYS", "").split(","):
        if ":" in pair:
            u, k = pair.split(":", 1); keys[u.strip()] = k.strip()
    return keys

def _check_user_key(user, headers):
    """C2: paid tasks need a provisioned API key. Registry from
    CIN_USER_KEYS="user:key,..."; unconfigured -> reject unless
    CIN_ALLOW_ANON=1 (dev only, buyer funds at risk)."""
    keys = _user_keys()
    if not keys:
        if os.environ.get("CIN_ALLOW_ANON") == "1":
            return None
        return "user API keys not configured (CIN_USER_KEYS); paid tasks disabled"
    presented = headers.get("X-Api-Key", "")
    auth = headers.get("Authorization", "")
    if auth.startswith("Bearer "):
        presented = auth[7:]
    expected = keys.get(user, "")
    if not expected or not hmac.compare_digest(presented, expected):
        return "valid API key required for this user"
    return None


# --- miner auth ----------------------------------------------------
# Registration requires a token bound to the owner account. Tokens
# are pre-provisioned via CIN_MINER_TOKENS="owner:token,..." (only
# SHA-256 hashes kept). Without a registry, first registration binds
# owner->token (TOFU, persisted to a small JSON file) and later
# registrations must match; binding happens only after the owner
# ed25519 signature proof. No token / wrong token -> 401.
# User requests require a well-formed X-User header plus provisioned
# API key (CIN_USER_KEYS); "__audit__" impersonation is rejected.
_bindings_path = None
_miner_token_hashes = {}   # owner -> sha256 hex, from registry env
_token_bindings = {}       # owner -> sha256 hex, TOFU, persisted
_require_token = False
_USER_RE = re.compile(r"^[A-Za-z0-9_.\-]{1,64}$")

def _thash(token): return hashlib.sha256(token.encode()).hexdigest()

def _ed25519_verify(pub_hex, msg, sig_hex):
    """Pure-python ed25519 verify (reuses cin.chain point math)."""
    try:
        from .chain import _q, _l, _d, _I, _B, _edwards, _scalarmult, _hint
        pub = bytes.fromhex(pub_hex); sig = bytes.fromhex(sig_hex)
        if len(pub) != 32 or len(sig) != 64:
            return False
        def decode_point(b):
            y = int.from_bytes(b, "little") & ((1 << 255) - 1)
            sign = (b[31] >> 7) & 1
            if y >= _q:
                return None
            xx = (y * y - 1) * pow(_d * y * y + 1, _q - 2, _q) % _q
            x = pow(xx, (_q + 3) // 8, _q)
            if (x * x - xx) % _q:
                x = x * _I % _q
            if (x * x - xx) % _q:
                return None
            if x & 1 != sign:
                x = _q - x
            return (x, y)
        A = decode_point(pub); R = decode_point(sig[:32])
        S = int.from_bytes(sig[32:], "little")
        if A is None or R is None or S >= _l:
            return False
        h = _hint(sig[:32] + pub + msg)
        return _scalarmult(_B, S) == _edwards(R, _scalarmult(A, h))
    except Exception:
        return False

def _check_owner_signature(d):
    """H4: owner account (64-hex) must sign registration; token TOFU
    binding only happens after this proof. Legacy non-account owners
    rejected when token auth is on (dev override env)."""
    owner = d.get("owner", "")
    if re.fullmatch(r"[0-9a-fA-F]{64}", owner or ""):
        try:
            ts = int(d.get("owner_ts", 0))
        except (TypeError, ValueError):
            return "owner_ts required"
        if abs(time.time() - ts) > 300:
            return "owner signature timestamp stale"
        msg = (f"ALKAID-MINER-REGISTER-v1|{owner.lower()}|"
               f"{d.get('id','')}|{ts}").encode()
        if not _ed25519_verify(owner.lower(), msg, d.get("owner_sig", "")):
            return "invalid owner signature"
        return None
    if _require_token and os.environ.get("CIN_ALLOW_LEGACY_OWNER") != "1":
        return "owner must be a 64-hex account with signature"
    return None


def configure(store_path=None, miner_tokens=None, require_token=None):
    """Wire token-binding persistence + auth. Called by __main__
    from env, and by tests. miner_tokens: {owner: plaintext token}.
    store_path: bindings JSON path (a legacy *.db path gets
    ".bindings.json" appended; the old sqlite store is gone with
    the whole-model lane)."""
    global _bindings_path, _miner_token_hashes, _token_bindings
    global _require_token
    if miner_tokens is not None:
        _miner_token_hashes = {o: _thash(t) for o, t in miner_tokens.items()}
    _require_token = (bool(_miner_token_hashes) if require_token is None
                      else bool(require_token))
    _bindings_path = None
    if store_path:
        _bindings_path = (store_path + ".bindings.json"
                          if store_path.endswith(".db") else store_path)
        try:
            with open(_bindings_path) as f:
                _token_bindings = {str(k): str(v)
                                   for k, v in json.load(f).items()}
        except (OSError, ValueError):
            _token_bindings = {}
    return _bindings_path

def _persist():
    """Persist TOFU token bindings (hashes only), atomic, mode 600."""
    if not _bindings_path:
        return
    tmp = _bindings_path + ".tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(_token_bindings, f)
    os.replace(tmp, _bindings_path)

def _check_miner_token(owner, token):
    """None if allowed, else error string."""
    if not _require_token:
        return None
    if not token:
        return "miner token required"
    h = _thash(token)
    expected = _miner_token_hashes.get(owner) or _token_bindings.get(owner)
    if expected is None:
        if _miner_token_hashes:
            return "unknown owner (no token provisioned)"
        _token_bindings[owner] = h      # TOFU bind, persisted by caller
        return None
    if not hmac.compare_digest(h, expected):
        return "invalid miner token for owner"
    return None

def _check_shard_session(miner_id, token):
    if not _require_token:
        return None
    m = shard_book.miners.get(miner_id)
    if m is None:
        return None
    expected = _miner_token_hashes.get(m.owner) or _token_bindings.get(m.owner)
    if expected is None:
        # S-fix #7: legacy unbound miner is NOT let through by
        # default (knowing miner_id must not suffice to poll/claim).
        # Explicit dev opt-in only.
        if os.environ.get("CIN_ALLOW_LEGACY_MINER") == "1":
            return None
        return "unknown owner (no token provisioned; legacy disabled)"
    if not token:
        return "miner token required"
    if not hmac.compare_digest(_thash(token), expected):
        return "invalid miner token for owner"
    return None

def _check_user(user):
    if not user or user == "__audit__" or not _USER_RE.match(user):
        return "valid X-User header required (v1 placeholder for TTB auth)"
    return None


def stats():
    s = shard_book.stats()
    now = time.time()
    s["miners_online"] = sum(1 for m in shard_book.miners.values()
                             if m.online(now))
    s["models"] = list(SHARD_MODELS)
    return s

def _server_audit_params(d):
    """S-fix #1: audit rate/seed are server policy. A submitter may
    only RAISE the rate (or audit_all); seed is never accepted."""
    from .audit_params import P_AUDIT
    try:
        rate = float(d["audit_rate"]) if "audit_rate" in d else P_AUDIT
    except (TypeError, ValueError):
        rate = P_AUDIT
    return max(P_AUDIT, min(1.0, rate))

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _json(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def _body(self):
        n = int(self.headers.get("Content-Length", 0))
        cap = int(os.environ.get("CIN_MAX_BODY_BYTES", "1048576"))
        if n > cap: raise ValueError("body too large")
        return json.loads(self.rfile.read(n) or b"{}")
    def do_GET(self):
        with _state_lock:
            return self._do_GET()
    def _do_GET(self):
        u = urlparse(self.path); q = parse_qs(u.query)
        if u.path == "/stats": return self._json(200, stats())
        if u.path in ("/chain-stats", "/chain-orders",
                      "/market/orderbook", "/market/trades"):
            # same-origin proxy so the HTTPS site can show live chain
            # state; order book/trades are normalized to price_micro
            # (legacy node fields converted at this boundary).
            try:
                from .chain import Chain, Keypair
                rpc = os.environ.get("ALKAID_RPC",
                                     "http://rpc.generalintelligence.top:25748/")
                c = Chain(rpc, Keypair(b"\x01" * 32))
                if u.path == "/chain-stats":
                    return self._json(200, c.call("alkaid_stats"))
                if u.path == "/market/trades":
                    try:
                        limit = max(1, min(1000,
                                           int(q.get("limit", ["50"])[-1])))
                    except ValueError:
                        limit = 50
                    try:
                        raw = c.call("alkaid_trades", {"limit": limit})
                    except Exception:
                        raw = {"trades": []}  # node predates trades RPC
                    return self._json(200, _market.normalize_trades(raw))
                raw = c.call("alkaid_orders")
                return self._json(200, _market.normalize_orderbook(raw))
            except Exception as e:
                return self._json(502, {"error": str(e)[:200]})
        if u.path == "/market/channels":
            return self._json(200, _market.channels_public())
        if u.path == "/shard/spec":
            man = None
            ref = shard_book.reference()
            if ref is not None:
                man = ref.man
            elif os.environ.get("CIN_SHARD_SPEC_HASH"):
                man = {"spec_hash": os.environ["CIN_SHARD_SPEC_HASH"]}
            spec = _shard.spec_announcement(man)
            spec["jacobi"] = {
                "window_env": "CIN_SHARD_JACOBI_WINDOW",
                "submit_param": "jacobi_window (0=serial, "
                                "default env or 0)",
                "head_returns": "next_tokens = argmax at every "
                                "position, hash-chain committed",
                "recommended_window": 4,
                "exact": "token-identical to serial greedy; "
                         "locks accepted prefix + bonus per pass"}
            return self._json(200, spec)
        if u.path == "/shard/poll":
            mid = q.get("miner_id", [""])[-1]
            err = _check_shard_session(mid,
                                       self.headers.get("X-Miner-Token", ""))
            if err: return self._json(401, {"error": err})
            try:
                return self._json(200, {"task": shard_book.poll(mid)})
            except KeyError:
                return self._json(404, {"error": "unknown shard miner"})
        if u.path == "/shard/job":
            user = self.headers.get("X-User", "")
            err = _check_user(user) or _check_user_key(user, self.headers)
            if err: return self._json(401, {"error": err})
            job = shard_book.jobs.get(q.get("id", [""])[-1])
            if job is None: return self._json(404, {"error": "unknown job"})
            return self._json(200, shard_book.public_job(job))
        self._json(404, {"error": "not found"})
    def do_POST(self):
        if self.path in ("/v1/chat/completions", "/shard/submit"):
            return self._do_POST()  # wait loop outside lock; submit locked inside
        with _state_lock:
            return self._do_POST()
    def _do_POST(self):
        d = self._body()
        if self.path == "/market/buy-intent":
            # Validation + payment instructions only: collects no
            # payment, submits no tx, marks nothing redeemable.
            try:
                from .chain import Chain, Keypair
                rpc = os.environ.get("ALKAID_RPC",
                                     "http://rpc.generalintelligence.top:25748/")
                c = Chain(rpc, Keypair(b"\x01" * 32))
                book = _market.normalize_orderbook(c.call("alkaid_orders"))
            except Exception as e:
                return self._json(502, {"error": str(e)[:200]})
            code, payload = _market.buy_intent(
                book, d.get("order_id"), d.get("buyer_account", ""),
                d.get("channel", "none"))
            return self._json(code, payload)
        if self.path == "/shard/register":
            token = d.get("token") or self.headers.get("X-Miner-Token", "")
            err = _check_owner_signature(d) or _check_miner_token(
                d.get("owner", ""), token)
            if err: return self._json(401, {"error": err})
            try:
                shard_book.register(
                    d["id"], d["owner"], d["ranges"],
                    d.get("embed", False), d.get("head", False),
                    d.get("bond_contract_id"), d.get("endpoint"),
                    declared=d.get("profile"),
                    jacobi=bool(d.get("jacobi", False)),
                    comp=bool(d.get("comp", False)),
                    batch=bool(d.get("batch", False)),
                    bond_micro=int(d.get("bond_micro", 0) or 0))
            except (KeyError, ValueError) as e:
                return self._json(400, {"error": str(e)})
            _persist()
            return self._json(200, {"ok": True,
                                    "spec": _shard.spec_announcement()})
        if self.path == "/shard/complete":
            err = _check_shard_session(d.get("miner_id", ""),
                                       self.headers.get("X-Miner-Token", ""))
            if err: return self._json(401, {"error": err})
            try:
                if d.get("items") is not None:
                    r = shard_book.complete_batch(
                        d["miner_id"], d["items"])
                    return self._json(200, r)
                r = shard_book.complete(
                    d["miner_id"], d["job_id"], int(d["step"]),
                    int(d["block_idx"]), d.get("output_b64"),
                    d.get("next_token"), d.get("logits_hash"),
                    audit=bool(d.get("audit")),
                    claimed_input_hash=d.get("input_hash"),
                    claimed_output_hash=d.get("output_hash"),
                    next_tokens=d.get("next_tokens"),
                    output_comp=bool(d.get("output_comp", False)))
            except KeyError as e:
                return self._json(404, {"error": str(e)})
            return self._json(200, r)
        if self.path == "/shard/reject":
            err = _check_shard_session(d.get("miner_id", ""),
                                       self.headers.get("X-Miner-Token", ""))
            if err: return self._json(401, {"error": err})
            try:
                r = shard_book.reject(
                    d["miner_id"], d["job_id"], int(d["step"]),
                    int(d["block_idx"]), d.get("reason", ""),
                    d.get("got_input_hash"))
            except KeyError as e:
                return self._json(404, {"error": str(e)})
            return self._json(200, r)
        if self.path == "/shard/submit":
            user = self.headers.get("X-User", "")
            err = _check_user(user) or _check_user_key(user, self.headers)
            if err: return self._json(401, {"error": err})
            tokens = d.get("tokens")
            if tokens is None:
                tok = shard_book.get_tokenizer()
                if tok is None:
                    return self._json(400, {
                        "error": "gateway has no tokenizer; send tokens"})
                tokens = tok.encode(d.get("prompt", ""))
            try:
                if d.get("auto"):
                    # Parallax two-stage profile scheduling
                    job = shard_book.submit_auto(
                        [int(t) for t in tokens],
                        max(1, min(int(d.get("max_tokens", 8)), 32)),
                        bits=int(d.get("bits", 32)),
                        audit_rate=_server_audit_params(d),
                        audit_all=bool(d.get("audit_all", False)),
                        seed=None,
                        slo_ms=d.get("slo_ms"),
                        jacobi_window=d.get("jacobi_window"),
                        batch=bool(d.get("batch", False)))
                else:
                    job = shard_book.submit(
                        [int(t) for t in tokens],
                        max(1, min(int(d.get("max_tokens", 8)), 32)),
                        d.get("blocks", [[0, 8], [8, 16], [16, 24]]),
                        bits=int(d.get("bits", 32)),
                        audit_rate=_server_audit_params(d),
                        audit_all=bool(d.get("audit_all", False)),
                        seed=None,
                        jacobi_window=d.get("jacobi_window"),
                        batch=bool(d.get("batch", False)))
            except (ValueError, KeyError) as e:
                return self._json(400, {"error": str(e)})
            if d.get("wait", True):
                shard_book.wait(job, timeout=float(
                    os.environ.get("CIN_SHARD_WAIT_S", "900")))
            return self._json(200, shard_book.public_job(job))
        if self.path == "/v1/chat/completions":
            model = d.get("model", "minicpm5-1b-shard")
            user = self.headers.get("X-User", "")
            err = _check_user(user) or _check_user_key(user, self.headers)
            if err: return self._json(401, {"error": err})
            if model not in SHARD_MODELS:
                return self._json(400, {"error":
                    f"model {model!r} not served; shard models: "
                    + ", ".join(SHARD_MODELS)})
            msgs = d.get("messages") or []
            prompt = "\n".join(str(m.get("content", ""))
                                for m in msgs if isinstance(m, dict))
            if len(prompt) > int(os.environ.get("CIN_MAX_PROMPT_CHARS", "200000")):
                return self._json(413, {"error": "prompt too large"})
            tok = shard_book.get_tokenizer()
            if tok is None:
                return self._json(503, {
                    "error": "gateway has no tokenizer configured"})
            tokens = tok.encode(prompt)
            # v1 shard cap: prompt+gen <= 64 tokens (body-size cap in
            # ShardBook.submit); say so instead of silently truncating.
            room = 64 - len(tokens)
            if room <= 0:
                return self._json(400, {"error":
                    f"prompt is {len(tokens)} tokens; v1 shard cap is "
                    "prompt+gen <= 64 tokens"})
            max_tokens = max(1, min(int(d.get("max_tokens", 16)), room))
            try:
                job = shard_book.submit_auto(
                    [int(t) for t in tokens], max_tokens,
                    bits=int(d.get("bits", 32)),
                    audit_rate=_server_audit_params(d),
                    audit_all=bool(d.get("audit_all", False)),
                    seed=None,
                    jacobi_window=d.get("jacobi_window"),
                    batch=bool(d.get("batch", False)))
            except (ValueError, KeyError) as e:
                return self._json(503, {"error": str(e)})
            shard_book.wait(job, timeout=float(
                os.environ.get("CIN_SHARD_WAIT_S", "900")))
            pub = shard_book.public_job(job)
            if job.status != "done":
                return self._json(503, {"error":
                    pub.get("error") or f"shard job {job.status}",
                    "job_id": job.id})
            text = pub.get("generated_text", "")
            usage = {"prompt_tokens": len(tokens),
                     "completion_tokens": len(pub.get("generated", [])),
                     "elapsed_s": pub.get("elapsed_s")}
            if d.get("stream"):
                # Shard jobs deliver whole; emit one SSE chunk + DONE
                # so OpenAI streaming clients keep working.
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("X-Accel-Buffering", "no")
                self.end_headers()
                def send(obj):
                    self.wfile.write(b"data: " + json.dumps(obj).encode()
                                     + b"\n\n"); self.wfile.flush()
                try:
                    send({"id": job.id, "object": "chat.completion.chunk",
                          "model": model, "choices": [{"index": 0,
                          "delta": {"role": "assistant", "content": text},
                          "finish_reason": None}]})
                    send({"id": job.id, "object": "chat.completion.chunk",
                          "model": model, "choices": [{"index": 0,
                          "delta": {}, "finish_reason": "stop"}],
                          "usage": usage})
                    self.wfile.write(b"data: [DONE]\n\n"); self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass
                return
            return self._json(200, {"id": job.id, "model": model,
                "choices": [{"message": {"role": "assistant",
                                         "content": text},
                             "finish_reason": "stop"}],
                "usage": usage})
        self._json(404, {"error": "not found"})

class Server(ThreadingHTTPServer):
    # default listen backlog is 5: 100 concurrent clients get RSTs
    request_queue_size = 128
    daemon_threads = True

if __name__ == "__main__":
    # CIN_STORE: token-bindings JSON path (default ./cin-gateway.db
    # -> ./cin-gateway.db.bindings.json; "off" disables persistence)
    # CIN_MINER_TOKENS: "owner:token,owner2:token2" registry
    # CIN_REQUIRE_MINER_TOKEN=1: enforce with TOFU binding
    # CIN_PORT: listen port (default 8790, localhost behind proxy)
    tokens = {}
    for pair in os.environ.get("CIN_MINER_TOKENS", "").split(","):
        if ":" in pair:
            o, t = pair.split(":", 1); tokens[o.strip()] = t.strip()
    store_path = os.environ.get("CIN_STORE", "cin-gateway.db")
    configure(store_path=None if store_path == "off" else store_path,
              miner_tokens=tokens or None,
              require_token=(os.environ.get(
                  "CIN_REQUIRE_MINER_TOKEN", "1") == "1"))
    port = int(os.environ.get("CIN_PORT", "8790"))
    host = os.environ.get("CIN_HOST", "127.0.0.1")
    print(f"gateway on {host}:{port} store={store_path} "
          f"auth={'on' if _require_token else 'OFF (dev)'}")
    Server((host, port), H).serve_forever()
