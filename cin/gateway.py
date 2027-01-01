"""Gateway: OpenAI-compatible API + miner endpoints. Stdlib http.server.
Run: python3 -m cin.gateway  (port 8790)
Miners poll outbound; users POST /v1/chat/completions and wait for a miner.
Poll supports ?prefetch=N: returns {"task": first, "tasks": [current, next...]}
so old miners keep working and new miners hide the RTT behind compute."""
import hashlib, hmac, json, os, re, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs
from .core import Network, Miner
from .lease import LeaseBook, PARAMS as LEASE_PARAMS
from .shard_gateway import ShardBook
from . import market as _market
from . import shard as _shard

shard_book = ShardBook()

net = Network(min_lease_s=float(os.environ.get("CIN_MIN_LEASE_S", "30")))
lease_book = LeaseBook(store_path=os.environ.get("CIN_LEASE_STORE") or None)
# M7: one lock around all gateway state mutations (ThreadingHTTPServer).
# Chat wait/SSE loops run outside the lock so completions can proceed.
_state_lock = threading.RLock()

def _admin_ok(headers):
    # H3 fail-closed: no admin token configured -> admin API disabled
    # (dev override CIN_ALLOW_ANON_ADMIN=1 only).
    tok = os.environ.get("CIN_ADMIN_TOKEN", "")
    if not tok:
        return os.environ.get("CIN_ALLOW_ANON_ADMIN") == "1"
    return hmac.compare_digest(headers.get("X-Admin-Token", ""), tok)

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

def _lease_poll_tasks(mid, prefetch):
    """Assigned probe/calibration tasks first (simultaneous batch must
    start together); returns task dicts or []."""
    lease_book.sweep_probe_timeouts(net)
    out = []
    for t in list(net.tasks.values()):
        if t.kind in ("probe", "calibration") and mid in t.assignments \
                and t.status == "assigned":
            out.append({"id": t.id, "model": t.model, "prompt": t.prompt,
                        "max_tokens": t.max_tokens, "kind": t.kind,
                        "lease_expires": t.assignments[mid]})
            if len(out) >= max(1, prefetch + 1):
                break
    return out

def _spot_gate(mid):
    """True if this spot miner should wait: an online leased miner can
    serve pending work and the task is younger than spot_grace_s."""
    now = time.time()
    if lease_book.active_contract_for_miner(mid, now):
        return False
    for t in net.tasks.values():
        if t.kind != "real" or t.status != "pending":
            continue
        if now - t.created >= LEASE_PARAMS["spot_grace_s"]:
            continue
        if lease_book.leased_miners_online(net, t.model, now):
            return True
    return False

# --- v1 auth placeholder -------------------------------------------------
# Miner registration requires a token bound to the owner account.
# Tokens are pre-provisioned via CIN_MINER_TOKENS="owner:token,..."
# (only SHA-256 hashes are kept/persisted). If CIN_REQUIRE_MINER_TOKEN=1
# without a registry, first registration binds owner->token (TOFU) and
# later registrations must match. No token / wrong token -> 401.
# This is a v1 placeholder: real deployment must issue tokens from TTB
# accounts (owner = TTB username) and the miner client must send
# CIN_TOKEN; enforcement is opt-in via env so local dev keeps working.
# Register, poll, complete and abandon are all token-checked when a
# registry entry or TOFU binding exists for the miner's owner; a legacy
# miner with no binding (TOFU mode, never bound) is let through for
# compatibility until it re-registers with a token.
# User requests require a well-formed X-User header (placeholder for
# TTB API-key auth); "__audit__" impersonation is rejected.
_store = None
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
    """Wire persistence + auth. Called by __main__ from env, and by tests.
    miner_tokens: {owner: plaintext token} registry."""
    global _store, _miner_token_hashes, _token_bindings, _require_token
    global _red, _abandoned
    if miner_tokens is not None:
        _miner_token_hashes = {o: _thash(t) for o, t in miner_tokens.items()}
    _require_token = (bool(_miner_token_hashes) if require_token is None
                      else bool(require_token))
    if store_path:
        from .store import Store
        _store = Store(store_path)
        loaded = _store.load(net)
        if loaded is not None:
            _red, _abandoned, _token_bindings = loaded
    return _store

def _persist():
    if _store is not None:
        _store.save(net, _red, _abandoned, _token_bindings)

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

def _check_miner_session(miner_id, token):
    """Token check for poll/complete/abandon, keyed by the miner's owner.
    None if allowed. Unknown miner -> None (handler 404s). No binding
    and no registry (legacy miner in TOFU mode) -> allowed for compat;
    registry present but owner unprovisioned -> rejected."""
    if not _require_token:
        return None
    m = net.miners.get(miner_id)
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

# Per-miner RED metrics tracked at the gateway layer (core has no latency
# accounting): completions, errors, latency sum/count. Public via /stats.
_red = {}          # miner_id -> {completed, errors, latency_s, samples}
_abandoned = 0

def _red_rec(mid, ok, latency_s=None):
    r = _red.setdefault(mid, {"completed": 0, "errors": 0,
                              "latency_s": 0.0, "samples": 0})
    r["completed" if ok else "errors"] += 1
    if latency_s is not None:
        r["latency_s"] += latency_s; r["samples"] += 1

def abandon(miner_id, task_id):
    """Hand a task back immediately instead of waiting for lease expiry.

    Implemented in the gateway layer on core's existing state (assignments
    dict + queue counters, mirroring Network._reclaim) so core.py is
    untouched. Idempotent: unknown/not-held -> returned False."""
    global _abandoned
    t = net.tasks.get(task_id); m = net.miners.get(miner_id)
    if t is None or m is None or miner_id not in t.assignments:
        return {"ok": True, "returned": False}
    del t.assignments[miner_id]
    m.queue = max(0, m.queue - 1); m.last_seen = time.time()
    _abandoned += 1
    if not t.assignments and t.status == "assigned":
        if t.kind == "canary":
            del net.tasks[task_id]      # audit tasks are disposable
        else:
            t.status = "pending"; t.miner_id = ""
            t.assigned_at = 0.0; t.expected_s = 0.0
    _persist()
    return {"ok": True, "returned": True}

# --- streaming (SSE) -----------------------------------------------------
# Partial chunks live in the gateway layer only (core.py untouched):
#   _streams[task_id] = {"cond": Condition, "owner": miner_id|None,
#                        "next_seq": int, "chunks": [text, ...]}
# Miner protocol: POST /miner/partial {miner_id, task_id, seq, text}
# with seq starting at 0 and strictly +1. The first miner to stream locks
# the stream (hedge copies' partials are ignored, so the user never sees
# two interleaved answers); final /miner/complete settles exactly as
# before, whoever wins. On completion the gateway flushes any suffix of
# the final text not yet streamed (prefix match), then finish + [DONE].
# User disconnect semantics: the task CONTINUES and settles normally --
# disconnecting must not be a way to burn miner compute for free, and
# the result stays in core for audit. The handler just stops writing.
# Heartbeat SSE comments every _HEARTBEAT_S keep the connection alive
# through EdgeOne's ~17s idle timeout even before the first token.
_streams = {}
_streams_lock = threading.Lock()
_HEARTBEAT_S = float(os.environ.get("CIN_SSE_HEARTBEAT_S", "10"))
_STREAM_TIMEOUT_S = float(os.environ.get("CIN_STREAM_TIMEOUT_S", "300"))

def _stream_state(task_id):
    with _streams_lock:
        st = _streams.get(task_id)
        if st is None:
            st = {"cond": threading.Condition(), "owner": None,
                  "next_seq": 0, "chunks": []}
            _streams[task_id] = st
        return st

def accept_partial(miner_id, task_id, seq, text):
    """Validate + store one partial chunk. Returns (http_code, obj)."""
    t = net.tasks.get(task_id)
    if t is None or miner_id not in net.miners:
        return 404, {"error": "unknown miner or task"}
    if miner_id not in t.assignments:
        return 409, {"accepted": False,
                     "error": "not assigned (lease expired or never held)"}
    if t.status in ("done", "audited-ok", "audited-fail", "rejected"):
        return 409, {"accepted": False, "error": "task already finished"}
    st = _stream_state(task_id)
    with st["cond"]:
        if st["owner"] is None:
            st["owner"] = miner_id
        elif st["owner"] != miner_id:
            return 200, {"accepted": False, "ignored": "hedge copy not streaming"}
        if seq != st["next_seq"]:
            return 409, {"accepted": False,
                         "error": f"out of order: expected seq {st['next_seq']}"}
        st["chunks"].append(text); st["next_seq"] += 1
        st["cond"].notify_all()
    return 200, {"accepted": True, "next_seq": st["next_seq"]}

def _wants_stream(task_id):
    with _streams_lock:
        return task_id in _streams

def stats():
    s = net.stats(); now = time.time()
    miners = []
    for m in net.miners.values():
        r = _red.get(m.id, {})
        miners.append({
            "id": m.id, "owner": m.owner, "gpu": m.gpu,
            "online": m.online(now), "queue": m.queue,
            "completed": m.done, "failed": m.failed,
            "gateway_errors": r.get("errors", 0),
            "avg_latency_s": (round(r["latency_s"] / r["samples"], 3)
                              if r.get("samples") else None),
            "fingerprints": sum(1 for t in net.tasks.values()
                                if t.winner == m.id and t.fingerprint),
            "reputation": round(m.reputation, 3),
            "last_seen_s_ago": round(now - m.last_seen, 1)})
    s["miners"] = sorted(miners, key=lambda x: -x["completed"])
    s["tasks_abandoned"] = _abandoned
    kinds = {}
    for t in net.tasks.values():
        if t.fingerprint:
            k = t.fingerprint.get("kind", "unknown")
            kinds[k] = kinds.get(k, 0) + 1
    s["fingerprints_stored"] = sum(kinds.values())
    s["fingerprint_kinds"] = kinds
    try:
        s.update(shard_book.stats())
    except Exception:
        pass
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
    def _sse(self, t, model):
        """stream=true: push partials as SSE deltas until the task settles.
        Headers go out immediately and heartbeat comments flow before the
        first token, so EO's ~17s idle timeout never fires. On user
        disconnect we stop writing; the task continues and settles."""
        st = _stream_state(t.id)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")   # nginx/EO: don't buffer
        self.end_headers()
        def send(obj):
            self.wfile.write(b"data: " + json.dumps(obj).encode() + b"\n\n")
            self.wfile.flush()
        def chunk(delta, finish=None, usage=None):
            o = {"id": t.id, "object": "chat.completion.chunk", "model": model,
                 "choices": [{"index": 0, "delta": delta,
                              "finish_reason": finish}]}
            if usage is not None: o["usage"] = usage
            return o
        sent = 0; streamed = ""
        deadline = time.time() + _STREAM_TIMEOUT_S
        try:
            send(chunk({"role": "assistant", "content": ""}))
            while True:
                with st["cond"]:
                    while sent >= len(st["chunks"]) and t.status not in (
                            "done", "audited-ok", "audited-fail", "rejected"):
                        remain = deadline - time.time()
                        if remain <= 0: break
                        st["cond"].wait(timeout=min(_HEARTBEAT_S, remain))
                        if sent >= len(st["chunks"]) and t.status not in (
                                "done", "audited-ok", "audited-fail", "rejected") \
                                and time.time() < deadline:
                            break   # heartbeat tick
                    new = st["chunks"][sent:]; sent = len(st["chunks"])
                    finished = t.status in ("done", "audited-ok",
                                            "audited-fail", "rejected")
                for piece in new:
                    streamed += piece
                    if piece: send(chunk({"content": piece}))
                if finished:
                    if t.status == "done":
                        # flush suffix the miner didn't stream (or streamed
                        # from a hedge loser whose text differs: prefix
                        # mismatch -> send nothing extra, never retract)
                        if t.result.startswith(streamed) and len(t.result) > len(streamed):
                            send(chunk({"content": t.result[len(streamed):]}))
                        send(chunk({}, finish="stop", usage={
                            "completion_tokens": t.out_tokens,
                            "est_s": round(t.est_s, 3),
                            "quote_credits": round(t.quote_credits, 6),
                            "tax_burned": round(t.tax_burned, 6)}))
                    else:
                        send({"id": t.id, "error": {
                            "message": f"task {t.status}",
                            "type": "miner_error"}})
                    self.wfile.write(b"data: [DONE]\n\n"); self.wfile.flush()
                    return
                if time.time() >= deadline:
                    send({"id": t.id, "error": {
                        "message": "no miner available, use fallback upstream",
                        "type": "timeout"}})
                    self.wfile.write(b"data: [DONE]\n\n"); self.wfile.flush()
                    return
                self.wfile.write(b": heartbeat\n\n"); self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            return   # user gone; task continues and settles (see header note)
        finally:
            with _streams_lock:
                _streams.pop(t.id, None)
    def _lease_post(self, d):
        now = time.time()
        try:
            if self.path == "/lease/offer":
                err = _check_miner_session(d.get("miner_id", ""),
                                           self.headers.get("X-Miner-Token", ""))
                if err: return self._json(401, {"error": err})
                m = net.miners.get(d.get("miner_id", ""))
                if m is None: return self._json(404, {"error": "unknown miner"})
                o = lease_book.publish_offer(
                    m.id, m.owner, d["model"], d["capacity_units"],
                    d["price_micro_per_hour"], d.get("bond_micro", 0),
                    d.get("window_start", now),
                    d.get("window_end", now + d.get("window_hours", 1) * 3600),
                    d.get("ctx_chars", 8000), now=now)
                return self._json(200, {"ok": True, "offer_id": o.id})
            if not _admin_ok(self.headers):
                return self._json(401, {"error": "admin token required"})
            if self.path == "/lease/accept":
                def _stake(owner):
                    from .chain import Chain, Keypair
                    rpc = os.environ.get("ALKAID_RPC",
                        "http://rpc.generalintelligence.top:25748/")
                    bal = Chain(rpc, Keypair(b"\x01" * 32)).call(
                        "alkaid_balance", {"account": owner})
                    return int(bal.get("stake", 0))
                def _bond(offer):
                    # C4: bond must be really locked on-chain for this
                    # offer (contract_id = int(offer_id,16)), beneficiary
                    # = gateway buyer account, amount >= bond.
                    from .chain import bond_status, buyer_account_hex
                    buyer = buyer_account_hex()
                    if not buyer:
                        return False
                    st = bond_status(int(offer.id, 16))
                    return bool(st.get("found")
                        and st.get("miner") == offer.owner.lower()
                        and st.get("beneficiary") == buyer
                        and int(st.get("amount_micro", 0)) >= offer.bond_micro)
                c = lease_book.accept_offer(d["offer_id"], now=now,
                                            stake_checker=_stake,
                                            bond_checker=_bond)
                return self._json(200, {"ok": True, "contract_id": c.id,
                    "chain_contract_id": int(c.offer_id, 16)})
            if self.path == "/lease/calibrate":
                c = lease_book.calibrate(d["contract_id"], d["unit_seconds"])
                return self._json(200, {"ok": True,
                                        "calibrated_unit_s": c.calibrated_unit_s})
            if self.path == "/lease/probe/run":
                made = lease_book.make_probe_round(
                    net, d.get("contract_ids"), now=now)
                return self._json(200, {"ok": True, "probe_tasks": made})
            if self.path == "/lease/stable-pool":
                lease_book.stable_pool_micro = int(d["stable_pool_micro"])
                return self._json(200, {"ok": True,
                    "stable_pool_micro": lease_book.stable_pool_micro})
            if self.path == "/lease/settle":
                out = lease_book.settle_window(d["contract_id"], now=now)
                # C4: execute bond slash/release on-chain (real money).
                try:
                    from .chain import bond_action
                    chain_cid = int(out["offer_id"], 16)
                    out["chain_contract_id"] = chain_cid
                    if out["bond_slashed_micro"] > 0:
                        out["bond_slash_onchain"] = bond_action(
                            "slash", chain_cid, out["bond_slashed_micro"])
                    out["bond_release_onchain"] = bond_action(
                        "release", chain_cid)
                except Exception as e:
                    out["bond_onchain_error"] = str(e)[:200]
                if out["pay_micro"] > 0:
                    try:
                        from .chain import maybe_settle_lease
                        out["chain_settle_queued"] = maybe_settle_lease(
                            out["owner"], out["model"], out["pay_micro"])
                    except Exception as e:
                        out["chain_settle_queued"] = False
                        out["chain_error"] = str(e)[:200]
                _persist()
                return self._json(200, {"ok": True, **out})
            return self._json(404, {"error": "not found"})
        except (KeyError, ValueError) as e:
            return self._json(400, {"error": str(e)})
    def do_GET(self):
        with _state_lock:
            return self._do_GET()
    def _do_GET(self):
        u = urlparse(self.path); q = parse_qs(u.query)
        if u.path == "/stats": return self._json(200, stats())
        if u.path == "/lease/offers":
            lease_book.sweep_probe_timeouts(net)
            return self._json(200, lease_book.public())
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
        if u.path == "/miner/poll":
            mid = q.get("miner_id", [""])[-1]
            err = _check_miner_session(mid, self.headers.get("X-Miner-Token", ""))
            if err: return self._json(401, {"error": err})
            try: prefetch = int(q.get("prefetch", ["0"])[-1])
            except ValueError: prefetch = 0
            prefetch = max(0, min(prefetch, 8))  # M8
            try:
                probe_tasks = _lease_poll_tasks(mid, prefetch)
                if probe_tasks:
                    m = net.miners.get(mid)
                    if m: m.last_seen = time.time()
                    return self._json(200, {"task": probe_tasks[0],
                                            "tasks": probe_tasks})
                if _spot_gate(mid):
                    return self._json(200, {"task": None, "tasks": []})
                if prefetch > 0:
                    tasks = net.poll(mid, prefetch=prefetch); _persist()
                    for tk in tasks:   # tell miner to stream partials back
                        if _wants_stream(tk["id"]): tk["stream"] = True
                    return self._json(200, {"task": tasks[0] if tasks else None,
                                            "tasks": tasks})
                task = net.poll(mid); _persist()
                if task and _wants_stream(task["id"]): task["stream"] = True
                return self._json(200, {"task": task})
            except KeyError:
                return self._json(404, {"error": "unknown miner"})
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
        if self.path == "/miner/register":
            token = d.get("token") or self.headers.get("X-Miner-Token", "")
            err = _check_owner_signature(d) or _check_miner_token(
                d.get("owner", ""), token)
            if err: return self._json(401, {"error": err})
            m = Miner(**{k: d[k] for k in ("id","owner","gpu","vram_gb","models")},
                      **{k: d[k] for k in ("tok_s","latency_ms","watts") if k in d})
            try:
                net.register(m)
            except ValueError as e:
                return self._json(409, {"error": str(e)})
            _persist()
            return self._json(200, {"ok": True})
        if self.path == "/miner/partial":
            err = _check_miner_session(d.get("miner_id", ""),
                                       self.headers.get("X-Miner-Token", ""))
            if err: return self._json(401, {"error": err})
            code, obj = accept_partial(d.get("miner_id", ""),
                                       d.get("task_id", ""),
                                       d.get("seq", -1), d.get("text", ""))
            return self._json(code, obj)
        if self.path == "/miner/abandon":
            err = _check_miner_session(d.get("miner_id", ""),
                                       self.headers.get("X-Miner-Token", ""))
            if err: return self._json(401, {"error": err})
            return self._json(200, abandon(d.get("miner_id", ""),
                                           d.get("task_id", "")))
        if self.path == "/miner/complete":
            err = _check_miner_session(d.get("miner_id", ""),
                                       self.headers.get("X-Miner-Token", ""))
            if err: return self._json(401, {"error": err})
            try:
                t = net.tasks.get(d["task_id"])
                if t is not None and t.kind in ("probe", "calibration"):
                    # S-fix #5: only an assigned miner may pass a probe.
                    if d.get("miner_id") not in t.assignments:
                        return self._json(403, {
                            "error": "probe not assigned to this miner"})
                    elapsed = max(0.0, time.time() - t.assigned_at)
                    r = lease_book.record_probe_result(t.id, True, elapsed, answer=d.get("text", ""))
                    m = net.miners.get(d["miner_id"])
                    if m:
                        m.queue = max(0, m.queue - 1); m.last_seen = time.time()
                    t.status = "done"; t.result = d.get("text", "")
                    t.out_tokens = d.get("out_tokens", 0)
                    _persist()
                    return self._json(200, {"accepted": True, "probe": r})
                started = t.assigned_at if t else 0.0
                fp = d.get("fingerprint") if isinstance(d.get("fingerprint"), dict) else None
                if (t is not None and t.kind == "real" and not fp
                        and os.environ.get("CIN_ALLOW_NO_FINGERPRINT") != "1"):
                    return self._json(400, {
                        "error": "fingerprint required (H5)"})
                fp_kind = d.get("fingerprint_kind") or (fp or {}).get("kind")
                if fp is not None and fp_kind:
                    fp = {**fp, "kind": fp_kind}
                # C2: miner-reported out_tokens capped by task max_tokens
                # and by actual text length (1 char >= ~0.5 token).
                reported = int(d.get("out_tokens", 0))
                cap = len(d.get("text", ""))
                if t is not None:
                    cap = min(cap, t.max_tokens)
                d = {**d, "out_tokens": max(0, min(reported, cap))}
                r = net.complete(d["miner_id"], d["task_id"],
                                 d["text"], d["out_tokens"], fingerprint=fp)
                r = {**r, "fingerprint_kind": fp_kind,
                     "fingerprint_stored": bool(fp) and bool(t) and t.fingerprint == fp}
                _red_rec(d["miner_id"], bool(r.get("accepted")),
                         max(0.0, time.time() - started) if started else None)
                if r.get("accepted") and t is not None and t.kind == "real":
                    try:
                        from .chain import maybe_settle
                        owner = net.miners[d["miner_id"]].owner
                        maybe_settle(t, owner)
                    except Exception:
                        pass  # settlement is async; never break completion
                _persist()
                st = _streams.get(d["task_id"])   # wake SSE waiter, if any
                if st is not None:
                    with st["cond"]: st["cond"].notify_all()
                return self._json(200, r)
            except KeyError:
                _red_rec(d.get("miner_id", ""), False)
                return self._json(404, {"error": "unknown miner or task"})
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
        if self.path.startswith("/lease/"):
            return self._lease_post(d)
        if self.path == "/v1/chat/completions":
            prompt = d["messages"][-1]["content"]; model = d.get("model", "qwen3-32b-a3b")
            user = self.headers.get("X-User", "")
            err = _check_user(user) or _check_user_key(user, self.headers)
            if err: return self._json(401, {"error": err})
            if len(prompt) > int(os.environ.get("CIN_MAX_PROMPT_CHARS", "200000")):
                return self._json(413, {"error": "prompt too large"})
            max_tokens = max(1, min(int(d.get("max_tokens", 512)),
                int(os.environ.get("CIN_MAX_TOKENS_CAP", "4096"))))
            with _state_lock:
                t = net.submit(user, model, prompt, max_tokens)
            if d.get("stream"):
                _stream_state(t.id)   # before any miner poll: sets stream flag
                _persist()
                return self._sse(t, model)
            _persist()
            for _ in range(600):  # wait up to 60s for a miner; production: stream + fallback upstream
                if t.status == "done": break
                time.sleep(0.1)
            if t.status != "done": return self._json(503, {"error": "no miner available, use fallback upstream"})
            return self._json(200, {"id": t.id, "model": model,
                "choices": [{"message": {"role": "assistant", "content": t.result}}],
                "usage": {"completion_tokens": t.out_tokens,
                          "est_s": round(t.est_s, 3),
                          "quote_credits": round(t.quote_credits, 6),
                          "tax_burned": round(t.tax_burned, 6)}})
        self._json(404, {"error": "not found"})

class Server(ThreadingHTTPServer):
    # default listen backlog is 5: 100 concurrent clients get RSTs
    request_queue_size = 128
    daemon_threads = True

if __name__ == "__main__":
    # CIN_STORE: sqlite path (default ./cin-gateway.db; "off" disables)
    # CIN_MINER_TOKENS: "owner:token,owner2:token2" registry (enforces auth)
    # CIN_REQUIRE_MINER_TOKEN=1: enforce with TOFU binding, no registry
    # CIN_PORT: listen port (default 8790, bind localhost behind reverse proxy)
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
