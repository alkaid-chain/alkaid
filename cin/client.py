"""Decentralized Alkaid client: light node + local OpenAI-compatible API.

No gateway in the execution path. This client

  1. discovers shard holders from any combination of
       --peer URL            static miner endpoints (repeatable)
       --bootstrap URL       a gateway directory (GET /stats); only
                             miners that announced a direct endpoint
                             are callable, poll-only miners are
                             reported as such, never silently used
       --rpc URL             chain light-node reads: alkaid_miners
                             (registered owners + stake), alkaid_models
                             (model 19 v3 weights_hash must equal the
                             integer-spec hash), height/balance/nonce
  2. assembles a layer pipeline [0,24) locally from discovered ranges,
  3. escrows payment on-chain per miner BEFORE dispatch (buyer key),
  4. calls each miner's POST /shard/block directly, verifying the
     SHA256 hash chain locally (H_i = sha256(H_{i-1}|block_id|
     sha256(input)|output)) and, with --audit-rate, recomputing blocks
     (local reference cache if --shard-cache, else a redundant miner
     holding the same range; if neither exists the audit is recorded
     as unavailable, not faked),
  5. settles on-chain per miner only after verification passes.
     Failed/aborted jobs leave escrows refundable after their
     deadline height (see `refund` subcommand); nothing here marks
     ACU redeemable and no price/redemption is promised -- payment
     is the buyer's own ACU, split by layers x steps.

Serves 127.0.0.1 OpenAI-compatible /v1/models + /v1/chat/completions
(greedy/deterministic integer spec; temperature is accepted and
ignored, stated in the response extension). Text prompts need
--tokenizer tokenizer.json; without one, send prompt token ids via
the "tokens" extension field. See CLIENT-README.md.

Usage:
  python3 -m cin.client serve --peer http://miner1:8792 \
      --peer http://miner2:8792 --peer http://miner3:8792 \
      --rpc http://rpc.generalintelligence.top:25748/ \
      --key-file buyer.key --tokenizer tokenizer.json --port 8791
  python3 -m cin.client discover --bootstrap https://host/gateway
  python3 -m cin.client generate --tokens 608,4894,304,6918,357 \
      --max-tokens 2 --peer ... --no-settle
"""
import argparse, base64, hashlib, hmac, json, os, random, struct
import sys, threading, time, urllib.error, urllib.request, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import shard as S
from . import jacobi as J
from .chain import Buyer, Chain, Keypair, MIN_TOKENS, price_micro

MODEL_NAME = S.MODEL_NAME                 # "minicpm5-1b"
MODEL_ID, MODEL_VERSION = S.MODEL_ID, S.MODEL_VERSION   # 19, 3
# Integer-spec hash registered on-chain as model 19 v3 weights_hash.
# Overridable (--spec-hash) for a future spec version; a mismatch
# against the chain registry refuses paid settlement.
EXPECTED_SPEC_HASH = (
    "4bfccffacf7ad56fbc544742dba1e2d1bd3a5339eb19cfeb09af916b14f325db")
DEFAULT_RPC = "http://rpc.generalintelligence.top:25748/"
DEFAULT_BOOTSTRAP = "https://generalintelligence.top/gateway"


class _NoCrossHostRedirect(urllib.request.HTTPRedirectHandler):
    """S-fix #8: redirects must stay on the same host."""
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        from urllib.parse import urlparse
        if urlparse(newurl).hostname != urlparse(req.full_url).hostname:
            raise urllib.error.HTTPError(
                newurl, code, "cross-host redirect refused", headers, fp)
        return super().redirect_request(req, fp, code, msg,
                                        headers, newurl)

_OPENER = urllib.request.build_opener(_NoCrossHostRedirect)

def _http_json(url, data=None, timeout=30, headers=None):
    req = urllib.request.Request(
        url, data=json.dumps(data).encode() if data is not None else None,
        headers={"Content-Type": "application/json", **(headers or {})})
    with _OPENER.open(req, timeout=timeout) as r:
        return json.load(r)


class LightNode:
    """Read-only chain access + registry checks (no validator, no
    block production; state is verified where it matters: model spec
    hash, miner registration/stake, balances, settlement inclusion
    via nonce advance in cin.chain.Buyer)."""

    def __init__(self, rpc):
        self.rpc = rpc
        self._chain = Chain(rpc, Keypair(b"\x01" * 32))

    def call(self, method, params=None):
        return self._chain.call(method, params)

    def height(self):
        return self.call("alkaid_height")["height"]

    def miners(self):
        return {m["account"].lower(): m
                for m in self.call("alkaid_miners").get("miners", [])}

    def model_spec(self, model_id=MODEL_ID, version=MODEL_VERSION):
        for m in self.call("alkaid_models").get("models", []):
            if m["model_id"] == model_id and m["version"] == version:
                return m
        return None

    def balance(self, account_hex):
        return self.call("alkaid_balance", {"account": account_hex})

    def stats(self):
        return self.call("alkaid_stats")


class Peer:
    def __init__(self, endpoint, info, source, stake=None,
                 registered=None):
        self.endpoint = endpoint.rstrip("/")
        self.owner = str(info.get("owner", "")).lower()
        self.ranges = [tuple(r) for r in info.get("ranges", [])]
        self.embed = bool(info.get("embed"))
        self.head = bool(info.get("head"))
        self.spec_hash = info.get("spec_hash")
        self.comp = bool(info.get("comp"))
        self.engine = info.get("engine")
        self.source = source
        self.stake = stake
        self.registered = registered

    def covers(self, a, b):
        cur = a
        for x, y in sorted(self.ranges):
            if x <= cur < y:
                cur = y
                if cur >= b:
                    break
        return cur >= b

    def public(self):
        return {"endpoint": self.endpoint, "owner": self.owner,
                "ranges": [list(r) for r in self.ranges],
                "embed": self.embed, "head": self.head,
                "spec_hash": self.spec_hash, "engine": self.engine,
                "comp": self.comp,
                "source": self.source, "registered": self.registered,
                "stake_micro": self.stake}


class Client:
    def __init__(self, peers=(), bootstrap=None, rpc=DEFAULT_RPC,
                 key_file=None, spec_hash=EXPECTED_SPEC_HASH,
                 bits=32, audit_rate=None, audit_seed=None,
                 shard_cache=None, peer_token=None, tokenizer=None,
                 pay_micro=None, escrow_deadline_blocks=600,
                 require_registered=True, settle=True,
                 allow_unpaid=False, block_timeout=900, log=print,
                 jacobi_window=None, comp=None):
        # Jacobi/Lookahead switch (impl-2): explicit arg wins, else
        # CIN_SHARD_JACOBI_WINDOW env, else 0 = serial protocol.
        if jacobi_window is None:
            jacobi_window = int(os.environ.get(
                "CIN_SHARD_JACOBI_WINDOW", "0") or 0)
        if not 0 <= int(jacobi_window) <= 32:
            raise ValueError("jacobi_window must be 0..32")
        self.jacobi_window = int(jacobi_window)
        # ALC1 wire compression grey switch (impl-3): explicit arg
        # > CIN_SHARD_COMP env > off. Only with comp peers.
        if comp is None:
            comp = os.environ.get("CIN_SHARD_COMP") == "1"
        self.comp = bool(comp) and S.comp_available()
        self.peer_urls = [p.rstrip("/") for p in peers]
        self.bootstrap = bootstrap.rstrip("/") if bootstrap else None
        self.rpc = rpc
        self.light = LightNode(rpc) if rpc else None
        self.key_file = key_file
        self.spec_hash = spec_hash
        self.bits = bits
        from .audit_params import P_AUDIT
        if audit_rate is None:
            audit_rate = P_AUDIT  # 指标三 p=0.5% (m=500 bonded)
        # S-fix #1: paid settlement never below policy audit floor;
        # audit coin is secret (predictable caller seed ignored).
        if settle:
            audit_rate = max(P_AUDIT, min(1.0, float(audit_rate)))
        self.audit_rate = audit_rate
        import secrets as _secrets
        self.rng = random.Random(_secrets.randbits(128))
        self.shard_cache = shard_cache
        self._ref = None
        self.peer_token = peer_token
        self.tokenizer = tokenizer
        self.pay_micro = pay_micro
        self.escrow_deadline_blocks = escrow_deadline_blocks
        self.require_registered = require_registered
        self.settle = settle
        self.allow_unpaid = allow_unpaid
        self.block_timeout = block_timeout
        self.log = log
        self._buyer = None
        self._gen_lock = threading.Lock()   # one pipeline job at a time
        self.last_discovery = None

    # -- discovery ----------------------------------------------------
    def _fetch_info(self, endpoint):
        return _http_json(endpoint.rstrip("/") + "/shard/info",
                          timeout=10)

    def discover(self):
        """Merge static peers + bootstrap directory, cross-check the
        chain registry. Returns (peers, report). A peer is usable
        only if its /shard/info spec_hash matches (or is absent and
        settlement is off) and, when settling with
        require_registered, its owner is registered on-chain."""
        candidates = {}   # endpoint -> (claimed_owner, source)
        poll_only = []
        errors = []
        for url in self.peer_urls:
            candidates[url] = (None, "static")
        if self.bootstrap:
            try:
                stats = _http_json(self.bootstrap + "/stats", timeout=15)
                for m in stats.get("shard_miners", []):
                    if not m.get("online", True):
                        continue
                    if m.get("endpoint"):
                        try:
                            from .netguard import \
                                validate_public_endpoint
                            ep = validate_public_endpoint(m["endpoint"])
                        except ValueError as e:
                            errors.append(
                                f"bootstrap endpoint rejected: {e}")
                            continue
                        candidates.setdefault(
                            ep,
                            (str(m.get("owner", "")).lower(), "bootstrap"))
                    else:
                        poll_only.append({
                            "miner_id": m.get("id"), "owner": m.get("owner"),
                            "ranges": m.get("ranges"),
                            "reason": "poll-only (no direct endpoint); "
                                      "reachable via gateway, not "
                                      "directly callable"})
            except Exception as e:
                errors.append(f"bootstrap {self.bootstrap}: {e}")
        registry = {}
        chain_height = None
        model_on_chain = None
        if self.light:
            try:
                chain_height = self.light.height()
                registry = self.light.miners()
                model_on_chain = self.light.model_spec()
            except Exception as e:
                errors.append(f"chain rpc {self.rpc}: {e}")
        peers = []
        for endpoint, (claimed_owner, source) in candidates.items():
            try:
                info = self._fetch_info(endpoint)
            except Exception as e:
                errors.append(f"peer {endpoint}: {e}")
                continue
            owner = str(info.get("owner", "")).lower()
            if claimed_owner and owner != claimed_owner:
                errors.append(
                    f"peer {endpoint}: directory claimed owner "
                    f"{claimed_owner} but /shard/info says {owner}; "
                    f"skipped")
                continue
            if info.get("spec_hash") and \
                    info["spec_hash"] != self.spec_hash:
                errors.append(
                    f"peer {endpoint}: spec_hash {info['spec_hash']} "
                    f"!= expected {self.spec_hash}; skipped")
                continue
            reg = registry.get(owner) if registry else None
            peers.append(Peer(endpoint, info, source,
                              stake=(reg or {}).get("stake"),
                              registered=(owner in registry)
                              if registry else None))
        report = {
            "chain_rpc": self.rpc, "chain_height": chain_height,
            "model": {"name": MODEL_NAME, "model_id": MODEL_ID,
                      "version": MODEL_VERSION,
                      "spec_hash_expected": self.spec_hash,
                      "on_chain_weights_hash":
                          (model_on_chain or {}).get("weights_hash"),
                      "spec_matches_chain":
                          bool(model_on_chain) and
                          model_on_chain.get("weights_hash")
                          == self.spec_hash},
            "peers": [p.public() for p in peers],
            "poll_only_miners": poll_only,
            "errors": errors,
        }
        self.last_discovery = report
        return peers, report

    def assemble(self, peers):
        """Tile [0,24) with exact ranges from discovered peers.
        Prefer distinct owners, then higher stake. Greedy by layer
        with backtracking over range choices at each position."""
        usable = [p for p in peers
                  if not (self.settle and self.require_registered
                          and p.registered is False)]
        by_start = {}
        for p in usable:
            for (a, b) in p.ranges:
                by_start.setdefault(a, []).append((b, p))

        def search(pos, chosen, used_owners):
            if pos == S.LAYERS:
                return chosen
            cands = sorted(
                by_start.get(pos, []),
                key=lambda bp: (bp[1].owner in used_owners,
                                -(bp[1].stake or 0), -(bp[0] - pos)))
            for b, p in cands:
                got = search(b, chosen + [(pos, b, p)],
                             used_owners | {p.owner})
                if got is not None:
                    return got
            return None

        pipeline = search(0, [], set())
        if pipeline is None:
            have = sorted({r for p in usable for r in p.ranges})
            raise RuntimeError(
                f"cannot tile layers [0,{S.LAYERS}) from discovered "
                f"ranges {have} ({len(usable)} usable peers; "
                f"settling={self.settle}, "
                f"require_registered={self.require_registered})")
        return pipeline

    # -- payment --------------------------------------------------------
    def buyer(self):
        if self._buyer is None:
            if not self.key_file:
                raise RuntimeError(
                    "no buyer key: pass --key-file to escrow/settle, "
                    "or --no-settle for unpaid dev peers")
            self._buyer = Buyer(self.rpc, key_path=self.key_file)
        return self._buyer

    def quote(self, pipeline, prompt_len, n_new):
        """Total + per-owner split (layers share, exact sum)."""
        per_owner_layers = {}
        for a, b, p in pipeline:
            per_owner_layers[p.owner] = \
                per_owner_layers.get(p.owner, 0) + (b - a)
        total = self.pay_micro
        if total is None:
            total = max(price_micro(MODEL_NAME, prompt_len, n_new),
                        2000 * len(per_owner_layers))
        total_layers = sum(per_owner_layers.values())
        owners = sorted(per_owner_layers.items(), key=lambda kv: -kv[1])
        shares = {o: total * l // total_layers for o, l in owners}
        shares[owners[0][0]] += total - sum(shares.values())
        assert sum(shares.values()) == total
        return total, shares

    # -- block execution + verification --------------------------------
    def _call_block(self, peer, task, inp):
        headers = ({"X-Shard-Token": self.peer_token}
                   if self.peer_token else None)
        use_comp = bool(self.comp and getattr(peer, "comp", False))
        wire, in_comp = inp, False
        if use_comp and not task["embed"]:
            wire = S.comp_encode_raw(inp, task["T"], task["bits"])
            in_comp = True
        body = {**task, "input_b64": base64.b64encode(wire).decode(),
                "input_comp": in_comp,
                "output_comp": bool(use_comp and not task["head"]),
                "input_hash": S.sha256_hex(inp)}
        r = _http_json(peer.endpoint + "/shard/block", body,
                       timeout=self.block_timeout, headers=headers)
        if str(r.get("owner", "")).lower() != peer.owner:
            raise RuntimeError(
                f"peer {peer.endpoint} answered as owner "
                f"{r.get('owner')}, expected {peer.owner}")
        if r.get("layers") != task["layers"]:
            raise RuntimeError(f"peer {peer.endpoint} layers mismatch")
        if task["head"]:
            nxt = r.get("next_token")
            lh = r.get("logits_hash") or ""
            if nxt is None or len(lh) != 64:
                raise RuntimeError("head block needs next_token+logits_hash")
            if task.get("jacobi_window"):
                nts = r.get("next_tokens")
                if (not isinstance(nts, list)
                        or len(nts) != task["T"]
                        or any(type(t) is not int
                               or not 0 <= t < 2 ** 31 for t in nts)
                        or nts[-1] != int(nxt)):
                    raise RuntimeError(
                        "jacobi head needs next_tokens[T] ending "
                        "in next_token")
                out_bytes = (struct.pack("<q", task["T"])
                             + struct.pack(f"<{task['T']}q", *nts)
                             + bytes.fromhex(lh))
                result = {"next_token": int(nxt), "logits_hash": lh,
                          "next_tokens": nts}
            else:
                out_bytes = struct.pack("<q", int(nxt)) + \
                    bytes.fromhex(lh)
                result = {"next_token": int(nxt), "logits_hash": lh}
        else:
            out_bytes = base64.b64decode(r.get("output_b64") or "")
            if r.get("output_comp"):
                out_bytes = S.comp_decode_raw(
                    out_bytes, task["T"], task["bits"])
            expect = task["T"] * S.iface_bytes_per_token(task["bits"])
            if len(out_bytes) != expect:
                raise RuntimeError(
                    f"block output {len(out_bytes)}B != expected {expect}B")
            result = {"output_bytes": out_bytes}
        expect_hash = S.block_hash(task.get("prev_hash", ""),
                                   int(task["block_idx"]), inp, out_bytes)
        if r.get("output_hash") != expect_hash:
            raise RuntimeError(
                f"hash-chain mismatch from {peer.endpoint}: miner "
                f"claimed {r.get('output_hash')}, locally computed "
                f"{expect_hash}")
        result.update({"output_hash": expect_hash,
                       "engine": r.get("engine"),
                       "elapsed_s": r.get("elapsed_s")})
        return result

    def _reference(self):
        if self._ref is None and self.shard_cache and os.path.exists(
                os.path.join(self.shard_cache, "manifest.json")):
            self._ref = S.ShardWeights(self.shard_cache)
        return self._ref

    def _audit(self, peers, peer, task, inp, result, tokens):
        """Recompute one block. Returns audit record; raises on
        mismatch. Mode: local reference cache > redundant miner >
        unavailable (recorded, never claimed as passed)."""
        a, b = task["layers"]
        ref = self._reference()
        if ref is not None:
            t0 = time.time()
            if task["head"]:
                if task["embed"]:
                    nxt, logits_b = S.block_forward(
                        ref, a, b, None, embed_tokens=tokens,
                        head=True)
                else:
                    nxt, logits_b = S.block_forward(
                        ref, a, b,
                        S.iface_decode(inp, task["T"], task["bits"]),
                        head=True)
                ok = (nxt == result["next_token"] and
                      S.sha256_hex(logits_b) == result["logits_hash"])
                if ok and task.get("jacobi_window"):
                    import numpy as _np
                    lg = _np.frombuffer(logits_b,
                                        dtype="<i8").reshape(
                                            task["T"], -1)
                    ok = [int(v) for v in _np.argmax(lg, axis=1)] \
                        == result["next_tokens"]
            elif task["embed"]:
                x = S.block_forward(ref, a, b, None, embed_tokens=tokens)
                exp = S.iface_encode(x, task["bits"])
                ok = exp == result["output_bytes"]
            else:
                x = S.block_forward(
                    ref, a, b, S.iface_decode(inp, task["T"], task["bits"]))
                ok = S.iface_encode(x, task["bits"]) == \
                    result["output_bytes"]
            rec = {"mode": "reference", "ok": ok,
                   "recompute_s": round(time.time() - t0, 3)}
            if not ok:
                raise RuntimeError(
                    f"audit mismatch (reference) layers[{a},{b}) "
                    f"miner {peer.owner}")
            return rec
        alt = next((p for p in peers
                    if p.owner != peer.owner and p.covers(a, b)), None)
        if alt is not None:
            r2 = self._call_block(alt, task, inp)
            ok = r2["output_hash"] == result["output_hash"]
            rec = {"mode": "redundant", "ok": ok,
                   "auditor": alt.owner, "auditor_endpoint": alt.endpoint}
            if not ok:
                raise RuntimeError(
                    f"audit mismatch (redundant miner {alt.owner}) "
                    f"layers[{a},{b}) miner {peer.owner}")
            return rec
        return {"mode": "unavailable-no-auditor", "ok": None}

    # -- generation ------------------------------------------------------
    def generate(self, tokens, n_new, on_token=None):
        """Full decentralized generation. Returns result dict with
        tokens, hash-chain heads, per-block records, audits,
        escrows and settlements."""
        with self._gen_lock:
            return self._generate(tokens, n_new, on_token)

    def _generate(self, tokens, n_new, on_token=None):
        tokens = [int(t) for t in tokens]
        if not tokens:
            raise ValueError("empty prompt tokens")
        if n_new < 1:
            raise ValueError("max_tokens must be >= 1")
        peers, discovery = self.discover()
        pipeline = self.assemble(peers)
        if self.settle and discovery["model"]["on_chain_weights_hash"] \
                and not discovery["model"]["spec_matches_chain"]:
            raise RuntimeError(
                "chain model 19 v3 weights_hash "
                f"{discovery['model']['on_chain_weights_hash']} != "
                f"expected spec hash {self.spec_hash}; refusing to "
                f"settle against a different spec")
        job_id = uuid.uuid4().hex[:12]
        total_pay, shares = self.quote(pipeline, len(tokens), n_new)
        escrows = {}
        settlements = []
        task_ids = {}
        if self.settle:
            buyer = self.buyer()
            bal = buyer.balance()
            if int(bal.get("balance", 0)) < total_pay:
                raise RuntimeError(
                    f"buyer balance {bal.get('balance')} micro-ACU < "
                    f"quote {total_pay}; not dispatching unpaid work")
            for owner, pay in shares.items():
                task_id = int(time.time() * 1000) % 10**15 + \
                    (int(hashlib.sha256(
                        (job_id + owner).encode()).hexdigest()[:6], 16)
                     % 100000)
                task_ids[owner] = task_id
                escrows[owner] = buyer.escrow(
                    task_id, pay,
                    deadline_blocks=self.escrow_deadline_blocks)
                self.log(f"escrow task {task_id} owner {owner[:12]}.. "
                         f"{pay} micro-ACU deadline height "
                         f"{escrows[owner]['deadline_height']}")
        elif not self.allow_unpaid:
            self.log("WARNING: --no-settle, miners are NOT being paid "
                     "for this job (dev/self-hosted peers only)")
        records, audits, heads = [], [], []
        prompt_len = len(tokens)
        t_start = time.time()
        jacobi_history = []
        pool = None
        guess = []
        if self.jacobi_window:
            pool = J.NGramPool()
            pool.harvest(tokens)
            guess = J._initial_guess(
                tokens, min(self.jacobi_window, n_new), pool, "pool")
        try:
            step = 0
            while len(tokens) - prompt_len < n_new:
                dispatch = list(tokens) + list(guess)
                prev_hash = ""
                inp = json.dumps(dispatch).encode()
                nxt = None
                next_tokens = None
                for bi, (a, b, peer) in enumerate(pipeline):
                    task = {"job_id": job_id, "step": step,
                            "block_idx": bi, "layers": [a, b],
                            "embed": bi == 0,
                            "head": bi == len(pipeline) - 1,
                            "bits": self.bits, "T": len(dispatch),
                            "jacobi_window": self.jacobi_window,
                            "prev_hash": prev_hash}
                    result = self._call_block(peer, task, inp)
                    rec = {"step": step, "block_idx": bi,
                           "layers": [a, b], "owner": peer.owner,
                           "endpoint": peer.endpoint,
                           "engine": result.get("engine"),
                           "elapsed_s": result.get("elapsed_s"),
                           "input_hash": S.sha256_hex(inp),
                           "output_hash": result["output_hash"]}
                    records.append(rec)
                    if self.audit_rate > 0 and \
                            self.rng.random() < self.audit_rate:
                        audit = self._audit(peers, peer, task, inp,
                                            result, dispatch)
                        if self.settle and audit.get("ok") is None:
                            raise RuntimeError(
                                "audit selected but unavailable "
                                "(no auditor); settlement held, "
                                "escrow refundable after deadline")
                        audits.append({"step": step, "block_idx": bi,
                                       "layers": [a, b],
                                       "owner": peer.owner, **audit})
                    prev_hash = result["output_hash"]
                    if task["head"]:
                        nxt = result["next_token"]
                        next_tokens = result.get("next_tokens")
                    else:
                        inp = result["output_bytes"]
                heads.append(prev_hash)
                if self.jacobi_window:
                    # lock accepted prefix + bonus (>= 1, exact)
                    locked_len = len(tokens)
                    p = list(next_tokens[locked_len - 1:
                                         locked_len + len(guess)])
                    acc = J._accepted(guess, p)
                    remaining = n_new - (locked_len - prompt_len)
                    new_locked = (guess[:acc] + [p[acc]])[:remaining]
                    jacobi_history.append({
                        "iteration": step, "guess": list(guess),
                        "accepted": acc,
                        "locked": len(new_locked),
                        "rows": len(dispatch)})
                    # pool-locked refill: harvest locked text only
                    tokens = tokens + new_locked
                    pool.harvest(tokens)
                    if on_token:
                        for t in new_locked:
                            on_token(t, step)
                    remaining = n_new - (len(tokens) - prompt_len)
                    if remaining > 0:
                        need = min(self.jacobi_window, remaining)
                        traj = list(p[acc + 1:])
                        cont = pool.lookup(tokens, need)
                        guess = (cont + traj
                                 + [tokens[-1]] * need)[:need] \
                            if cont else \
                            (traj + [tokens[-1]] * need)[:need]
                else:
                    tokens.append(nxt)
                    if on_token:
                        on_token(nxt, step)
                step += 1
        except Exception as e:
            # Escrows stay locked until deadline, then refundable via
            # `cin.client refund --task-id N`. Never settle a failed
            # or unverified job.
            raise RuntimeError(
                f"generation failed ({e}); escrows NOT settled, "
                f"refundable after deadline: "
                f"{ {o: escrows[o]['task_id'] for o in escrows} }"
            ) from e
        if self.settle:
            buyer = self.buyer()
            for owner, pay in shares.items():
                s = buyer.settle(task_ids[owner], owner, pay,
                                 prompt_len, n_new,
                                 model_id=MODEL_ID, version=MODEL_VERSION)
                settlements.append(s)
                self.log(f"settled task {task_ids[owner]} owner "
                         f"{owner[:12]}.. {pay} micro-ACU nonce "
                         f"{s['nonce']} height {s['height_after']}")
        return {
            "job_id": job_id, "model": MODEL_NAME,
            "prompt_tokens": tokens[:prompt_len],
            "generated_tokens": tokens[prompt_len:],
            "tokens": tokens, "hash_chain_heads": heads,
            "pipeline": [{"layers": [a, b], "owner": p.owner,
                          "endpoint": p.endpoint, "engine": p.engine}
                         for a, b, p in pipeline],
            "records": records, "audits": audits,
            "jacobi_window": self.jacobi_window,
            "jacobi_iterations": (len(jacobi_history)
                                  if self.jacobi_window else None),
            "jacobi_history": jacobi_history,
            "discovery": discovery,
            "payment": {"total_micro": total_pay if self.settle else 0,
                        "quote_micro": total_pay,
                        "shares_micro": shares, "settled": self.settle,
                        "escrows": escrows, "settlements": settlements},
            "elapsed_s": round(time.time() - t_start, 3),
        }


# --- OpenAI-compatible local API ---------------------------------------
def make_handler(client, api_key=None):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass

        def _json(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers(); self.wfile.write(body)

        def _auth_ok(self):
            if not api_key:
                return True
            presented = self.headers.get("Authorization", "")
            if presented.startswith("Bearer "):
                presented = presented[7:]
            return hmac.compare_digest(presented, api_key)

        def do_GET(self):
            path = self.path.split("?")[0].rstrip("/") or "/"
            if path == "/v1/models":
                return self._json(200, {"object": "list", "data": [{
                    "id": MODEL_NAME, "object": "model",
                    "owned_by": "alkaid",
                    "alkaid": {"model_id": MODEL_ID,
                               "version": MODEL_VERSION,
                               "spec_hash": client.spec_hash,
                               "decentralized": True}}]})
            if path in ("/health", "/alkaid/status"):
                try:
                    peers, report = client.discover()
                    pipeline = None
                    try:
                        pipeline = [{"layers": [a, b], "owner": p.owner,
                                     "endpoint": p.endpoint}
                                    for a, b, p in client.assemble(peers)]
                    except Exception as e:
                        report["pipeline_error"] = str(e)
                    return self._json(200, {"ok": pipeline is not None,
                                            "pipeline": pipeline,
                                            **report})
                except Exception as e:
                    return self._json(502, {"ok": False, "error": str(e)})
            return self._json(404, {"error": {"message": "not found",
                                              "type": "invalid_request"}})

        def do_POST(self):
            path = self.path.split("?")[0].rstrip("/")
            if path != "/v1/chat/completions":
                return self._json(404, {"error": {
                    "message": "not found", "type": "invalid_request"}})
            if not self._auth_ok():
                return self._json(401, {"error": {
                    "message": "valid API key required",
                    "type": "auth"}})
            try:
                n = int(self.headers.get("Content-Length", 0))
                if n > 1024 * 1024:
                    raise ValueError("body too large")
                d = json.loads(self.rfile.read(n) or b"{}")
                model = d.get("model", MODEL_NAME)
                if model not in (MODEL_NAME, MODEL_NAME + "-shard"):
                    raise ValueError(
                        f"unknown model {model}; this client serves "
                        f"{MODEL_NAME} (integer shard spec)")
                max_tokens = max(1, min(int(d.get("max_tokens", 16)), 128))
                tokens = d.get("tokens") or d.get("prompt_tokens")
                if tokens is None:
                    if client.tokenizer is None:
                        raise ValueError(
                            "no tokenizer configured on this client; "
                            "start with --tokenizer tokenizer.json or "
                            "send prompt token ids in \"tokens\"")
                    msgs = d.get("messages") or []
                    if len(msgs) == 1 and msgs[0].get("role") == "user":
                        prompt = msgs[0].get("content", "")
                    else:
                        prompt = "".join(
                            f"{m.get('role', 'user')}: "
                            f"{m.get('content', '')}\n" for m in msgs)
                        prompt += "assistant:"
                    tokens = client.tokenizer.encode(prompt)
                stream = bool(d.get("stream"))
                if stream:
                    return self._stream(d, tokens, max_tokens)
                result = client.generate(tokens, max_tokens)
                text = ""
                if client.tokenizer is not None:
                    text = client.tokenizer.decode(
                        result["generated_tokens"])
                return self._json(200, {
                    "id": "chatcmpl-" + result["job_id"],
                    "object": "chat.completion", "model": MODEL_NAME,
                    "choices": [{"index": 0, "finish_reason": "length",
                                 "message": {"role": "assistant",
                                             "content": text}}],
                    "usage": {
                        "prompt_tokens": len(result["prompt_tokens"]),
                        "completion_tokens":
                            len(result["generated_tokens"]),
                        "total_tokens": len(result["tokens"])},
                    "alkaid": {
                        "decentralized": True,
                        "temperature_ignored_greedy_spec": True,
                        "generated_tokens": result["generated_tokens"],
                        "hash_chain_heads": result["hash_chain_heads"],
                        "pipeline": result["pipeline"],
                        "audits": result["audits"],
                        "payment": result["payment"],
                        "elapsed_s": result["elapsed_s"]}})
            except Exception as e:
                return self._json(400, {"error": {
                    "message": str(e)[:500], "type": "alkaid_client"}})

        def _stream(self, d, tokens, max_tokens):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()

            def send(obj):
                self.wfile.write(b"data: " + json.dumps(obj).encode()
                                 + b"\n\n")
                self.wfile.flush()

            def chunk(delta, finish=None):
                return {"id": "chatcmpl-alkaid",
                        "object": "chat.completion.chunk",
                        "model": MODEL_NAME,
                        "choices": [{"index": 0, "delta": delta,
                                     "finish_reason": finish}]}
            try:
                send(chunk({"role": "assistant", "content": ""}))
                seen = []

                def on_token(tok, step):
                    seen.append(tok)
                    piece = ""
                    if client.tokenizer is not None:
                        piece = client.tokenizer.decode([tok])
                    send(chunk({"content": piece,
                                "alkaid_token": tok}))
                result = client.generate(tokens, max_tokens,
                                         on_token=on_token)
                send(chunk({}, finish="length"))
                self.wfile.write(b"data: [DONE]\n\n"); self.wfile.flush()
            except Exception as e:
                try:
                    send({"error": {"message": str(e)[:500],
                                    "type": "alkaid_client"}})
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except Exception:
                    pass
    return H


def serve(client, host="127.0.0.1", port=8791, api_key=None):
    if host not in ("127.0.0.1", "localhost", "::1") and not api_key:
        raise SystemExit(
            "refusing non-localhost bind without --api-key "
            "(this API spends buyer ACU)")
    server = ThreadingHTTPServer((host, port), make_handler(client, api_key))
    server.daemon_threads = True
    print(f"alkaid decentralized client on http://{host}:{port} "
          f"model={MODEL_NAME} settle={client.settle} "
          f"peers={client.peer_urls} bootstrap={client.bootstrap} "
          f"rpc={client.rpc}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


def _add_common(a):
    a.add_argument("--peer", action="append", default=[],
                   help="miner endpoint base URL (repeatable)")
    a.add_argument("--bootstrap",
                   help="gateway directory base URL for discovery")
    a.add_argument("--rpc", default=os.environ.get("ALKAID_RPC",
                                                   DEFAULT_RPC))
    a.add_argument("--key-file",
                   help="buyer ed25519 seed hex file (escrow/settle)")
    a.add_argument("--no-settle", action="store_true",
                   help="do not escrow/settle (dev/self-hosted peers; "
                        "miners are not paid)")
    a.add_argument("--spec-hash", default=EXPECTED_SPEC_HASH)
    a.add_argument("--bits", type=int, default=32, choices=(32, 12, 8))
    a.add_argument("--jacobi-window", type=int, default=None,
                   help="Jacobi/Lookahead guess window (0=serial; "
                        "default CIN_SHARD_JACOBI_WINDOW or 0)")
    a.add_argument("--audit-rate", type=float, default=None,
                   help="default: audit_params P_AUDIT=0.005")
    a.add_argument("--shard-cache",
                   help="local integer weight cache for reference audits")
    a.add_argument("--peer-token", help="X-Shard-Token for miners")
    a.add_argument("--pay-micro", type=int,
                   help="total payment override (micro-ACU)")
    a.add_argument("--escrow-deadline-blocks", type=int, default=600)
    a.add_argument("--allow-unregistered", action="store_true",
                   help="allow peers whose owner is not in the chain "
                        "miner registry (local dev chains)")
    a.add_argument("--config", help="JSON config file (peers, bootstrap,"
                                    " rpc, key_file, tokenizer, ...)")


def _client_from_args(args):
    cfg = {}
    if getattr(args, "config", None):
        cfg = json.load(open(args.config))
    peers = args.peer or cfg.get("peers", [])
    if os.environ.get("ALKAID_PEERS"):
        peers = peers + [p for p in
                         os.environ["ALKAID_PEERS"].split(",") if p]
    tokenizer = None
    tok_path = getattr(args, "tokenizer", None) or cfg.get("tokenizer")
    if tok_path:
        tokenizer = S.Tokenizer(tok_path)
    return Client(
        peers=peers,
        bootstrap=args.bootstrap or cfg.get("bootstrap"),
        rpc=args.rpc or cfg.get("rpc", DEFAULT_RPC),
        key_file=args.key_file or cfg.get("key_file"),
        spec_hash=args.spec_hash, bits=args.bits,
        audit_rate=args.audit_rate,
        shard_cache=args.shard_cache or cfg.get("shard_cache"),
        peer_token=args.peer_token or cfg.get("peer_token"),
        tokenizer=tokenizer,
        pay_micro=args.pay_micro if args.pay_micro is not None
        else cfg.get("pay_micro"),
        escrow_deadline_blocks=args.escrow_deadline_blocks,
        require_registered=not args.allow_unregistered,
        settle=not args.no_settle,
        jacobi_window=(args.jacobi_window
                       if getattr(args, "jacobi_window", None)
                       is not None else cfg.get("jacobi_window")))


def main(argv=None):
    a = argparse.ArgumentParser(
        description="Alkaid decentralized client (light node + "
                    "local OpenAI-compatible API)")
    sub = a.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve", help="serve 127.0.0.1 OpenAI API")
    _add_common(s)
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8791)
    s.add_argument("--api-key", help="require Bearer key on the local API")
    s.add_argument("--tokenizer", help="tokenizer.json for text prompts")
    d = sub.add_parser("discover", help="discover shard holders + pipeline")
    _add_common(d)
    g = sub.add_parser("generate", help="one-shot generation")
    _add_common(g)
    g.add_argument("--tokens", required=True,
                   help="comma-separated prompt token ids")
    g.add_argument("--max-tokens", type=int, default=8)
    g.add_argument("--tokenizer", help="tokenizer.json to decode output")
    r = sub.add_parser("refund", help="refund an escrow after deadline")
    r.add_argument("--rpc", default=os.environ.get("ALKAID_RPC",
                                                   DEFAULT_RPC))
    r.add_argument("--key-file", required=True)
    r.add_argument("--task-id", type=int, required=True)
    args = a.parse_args(argv)
    if args.cmd == "refund":
        print(json.dumps(Buyer(args.rpc, key_path=args.key_file)
                         .refund(args.task_id), indent=1))
        return 0
    client = _client_from_args(args)
    if args.cmd == "serve":
        return serve(client, host=args.host, port=args.port,
                     api_key=args.api_key)
    if args.cmd == "discover":
        peers, report = client.discover()
        try:
            report["pipeline"] = [
                {"layers": [x, y], "owner": p.owner,
                 "endpoint": p.endpoint}
                for x, y, p in client.assemble(peers)]
        except Exception as e:
            report["pipeline_error"] = str(e)
        print(json.dumps(report, indent=1, ensure_ascii=False))
        return 0 if "pipeline" in report else 1
    if args.cmd == "generate":
        tokens = [int(t) for t in args.tokens.split(",") if t.strip()]
        result = client.generate(tokens, args.max_tokens)
        if client.tokenizer is not None:
            result["generated_text"] = client.tokenizer.decode(
                result["generated_tokens"])
        print(json.dumps(result, indent=1, ensure_ascii=False))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
