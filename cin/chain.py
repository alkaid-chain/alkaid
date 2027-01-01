"""Alkaid chain auto-settlement for the gateway (pure stdlib).

When a real task is accepted, escrow + settle on-chain from the gateway's
buyer account. Buyer ACU source determines redeemability on-chain; this
module never marks anything redeemable.

Env:
  ALKAID_CHAIN_SETTLE=1        enable (default off)
  ALKAID_RPC                   default http://rpc.generalintelligence.top:25748/
  ALKAID_BUYER_KEY             file with 64-hex ed25519 seed (chmod 600)
  ALKAID_PRICE_JSON            JSON {model: micro-ACU per 1M tokens} override
  ALKAID_MIN_PAYMENT_MICRO     minimum charge per task (default 2000)
  ALKAID_SETTLE_LOG            append-only JSONL log path
Per-token pricing (see PRICING.md): payment = price * (in+out)/1M,
floored at the minimum charge. Escrow and settle use the same amount
(chain requires escrow == payment exactly).
"""
import hashlib, json, os, queue, re, struct, threading, time, urllib.request

# model name -> (model_id, version) on-chain registry
MODEL_IDS = {"minicpm5-1b": (19, 2), "minicpm5-2b": (20, 2),  # v2 = real HF weights_hash
             "minicpm4-0.5b": (15, 1), "minicpm4-8b": (16, 1),
             "qwen4-35b-a3b": (30, 1)}
MIN_TOKENS = 463  # W >= 1 micro-ACU floor for 1B-class models
# Reference quote table (NOT official pricing: price comes only from
# trades -- miner-set lease price, spot bidding, sell-order market.
# This table is a cost-estimate reference quote, miners may set their own.)
# micro-ACU per 1M tokens (in+out merged), PRICING.md
DEFAULT_PRICES = {"minicpm4-0.5b": 8000, "minicpm5-1b": 15000,
                  "minicpm5-2b": 30000, "minicpm4-8b": 80000,
                  "qwen4-35b-a3b": 60000}

_tok_cache = None
def count_tokens(text):
    """S-fix #6: real token count when ALKAID_TOKENIZER is set,
    else conservative BPE estimate -- never len(prompt) chars
    (~4x overpay on English). CJK char ~1 tok, alnum runs
    ~4 chars/tok, punctuation ~1 tok. <= char count."""
    global _tok_cache
    text = text or ""
    if not text:
        return 0
    path = os.environ.get("ALKAID_TOKENIZER")
    if path:
        try:
            if _tok_cache is None:
                from .shard import Tokenizer
                _tok_cache = Tokenizer(path)
            return max(1, len(_tok_cache.encode(text)))
        except Exception:
            pass
    n = 0
    for run in re.findall(r"[A-Za-z0-9]+|[^A-Za-z0-9\s]|\s+", text):
        if run.isspace():
            continue
        if run.isascii() and run.isalnum():
            n += -(-len(run) // 4)
        elif len(run) == 1 and ord(run) > 0x2E7F:
            n += 1
        else:
            n += max(1, -(-len(run.encode("utf-8")) // 4))
    return max(1, min(n, len(text)))

def price_micro(model, in_tok, out_tok, shard_bytes=None):
    """Buyer-paid total. shard_bytes (smallest shard granularity
    serving the job) applies the Hong-Kung surcharge: bytes/token
    propto 1/sqrt(M), shards <4MB pay sqrt(4MB/M) (cap 4x, see
    god_mech.hk_surcharge + PRICING.md). None / >=4MB = legacy
    price. Surcharge raises the escrow==settle total; mints
    nothing, redeemable unchanged."""
    table = dict(DEFAULT_PRICES)
    override = os.environ.get("ALKAID_PRICE_JSON")
    if override:
        table.update({k: int(v) for k, v in json.loads(override).items()})
    per_1m = table[model]
    amount = per_1m * (in_tok + out_tok) // 1_000_000
    if shard_bytes:
        from .god_mech import hk_surcharge
        amount = int(amount * hk_surcharge(shard_bytes))
    return max(amount, int(os.environ.get("ALKAID_MIN_PAYMENT_MICRO", "2000")))

# --- ed25519 (RFC 8032 reference math, sign only; slow but fine here) ---
_b, _q = 256, 2**255 - 19
_l = 2**252 + 27742317777372353535851937790883648493
_d = -121665 * pow(121666, _q - 2, _q) % _q
_I = pow(2, (_q - 1) // 4, _q)
_By = 4 * pow(5, _q - 2, _q) % _q
_Bx = pow((_By * _By - 1) * pow(_d * _By * _By + 1, _q - 2, _q) % _q,
          (_q + 3) // 8, _q)
if (_Bx * _Bx - (_By * _By - 1) * pow(_d * _By * _By + 1, _q - 2, _q)) % _q:
    _Bx = _Bx * _I % _q
if _Bx & 1:
    _Bx = _q - _Bx
_B = (_Bx % _q, _By)

def _edwards(P, Q):
    x1, y1 = P; x2, y2 = Q
    t = _d * x1 * x2 * y1 * y2 % _q
    return ((x1 * y2 + x2 * y1) * pow(1 + t, _q - 2, _q) % _q,
            (y1 * y2 + x1 * x2) * pow(1 - t, _q - 2, _q) % _q)

def _scalarmult(P, e):
    Q = (0, 1)
    while e:
        if e & 1:
            Q = _edwards(Q, P)
        P = _edwards(P, P)
        e >>= 1
    return Q

def _encode_point(P):
    x, y = P
    bits = [(y >> i) & 1 for i in range(_b - 1)] + [x & 1]
    return bytes(sum(bits[i * 8 + j] << j for j in range(8))
                 for i in range(_b // 8))

def _hint(m):
    h = hashlib.sha512(m).digest()
    return sum(2**i * ((h[i // 8] >> (i % 8)) & 1) for i in range(2 * _b))

class Keypair:
    def __init__(self, seed32):
        h = hashlib.sha512(seed32).digest()
        a = 2**(_b - 2) + sum(2**i * ((h[i // 8] >> (i % 8)) & 1)
                              for i in range(3, _b - 2))
        self._a, self._prefix = a, h[32:]
        self.account = _encode_point(_scalarmult(_B, a))

    def sign(self, msg):
        r = _hint(self._prefix + msg)
        R = _encode_point(_scalarmult(_B, r))
        S = (r + _hint(R + self.account + msg) * self._a) % _l
        return R + S.to_bytes(32, "little")

# --- tx codec (mirrors alkaid-chain/src/codec.rs) ---
CHAIN_ID = 25748
GENESIS_DOMAIN = b"alkaid-testnet-genesis-2026-12-27"

def _escrow_tx(task_id, payer, amount, deadline_height=0):
    return (b"\x07" + struct.pack("<Q", task_id) + payer
            + struct.pack("<qQ", amount, deadline_height))

def _slash_bond_tx(contract_id, beneficiary, amount):
    return (b"\x10" + struct.pack("<Q", contract_id) + beneficiary
            + struct.pack("<q", amount))

def _release_bond_tx(contract_id, caller):
    return b"\x11" + struct.pack("<Q", contract_id) + caller

def _refund_tx(task_id, payer):
    return b"\x08" + struct.pack("<Q", task_id) + payer

def _settle_tx(task_id, payer, miner, model_id, version, in_tok, out_tok,
               payment, rep=950):
    return (b"\x01" + struct.pack("<Q", task_id) + payer + miner + b"\x01"
            + struct.pack("<qQQqq", rep, model_id, version, in_tok, out_tok)
            + b"\x01" + struct.pack("<qqq", 1000, 1000, payment))

class Chain:
    def __init__(self, rpc, kp):
        self.rpc, self.kp = rpc, kp

    def call(self, method, params=None):
        body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": method,
                           "params": params or {}}).encode()
        req = urllib.request.Request(self.rpc, data=body,
                                     headers={"Content-Type": "application/json"})
        r = json.load(urllib.request.urlopen(req, timeout=15))
        if "error" in r:
            raise RuntimeError(f"{method}: {r['error']}")
        return r["result"]

    def height(self):
        return self.call("alkaid_height")["height"]

    def submit(self, tx_bytes):
        nonce = self.call("alkaid_nonce",
                          {"account": self.kp.account.hex()})["nonce"]
        # M3 v2 domain: chain id + genesis hash + expiry height.
        expiry = self.height() + 600
        msg = (b"ALKAID-TX-v2" + struct.pack("<Q", CHAIN_ID)
               + hashlib.sha256(GENESIS_DOMAIN).digest()
               + struct.pack("<QQ", expiry, nonce)
               + self.kp.account + tx_bytes)
        raw = (struct.pack("<Q", nonce) + self.kp.account + tx_bytes
               + self.kp.sign(msg) + struct.pack("<Q", expiry))
        self.call("alkaid_submitTx", {"tx_hex": raw.hex()})
        for _ in range(30):  # wait for inclusion (1s blocks)
            if self.call("alkaid_nonce",
                         {"account": self.kp.account.hex()})["nonce"] > nonce:
                return nonce
            time.sleep(0.5)
        raise RuntimeError("tx not included in 15s")

# --- async settlement worker ---
_jobs = queue.Queue()
_started = False

def _log(rec):
    path = os.environ.get("ALKAID_SETTLE_LOG", "alkaid-settle.log")
    try:
        with open(path, "a") as f:
            f.write(json.dumps({**rec, "ts": time.time()}) + "\n")
    except OSError:
        pass

def _worker(chain):
    while True:
        job = _jobs.get()
        task_id = job["chain_task_id"]
        payment = job["payment_micro"]
        escrowed = False
        for attempt in range(3):
            try:
                if not escrowed:
                    chain.submit(_escrow_tx(task_id, chain.kp.account,
                                            payment,
                                            chain.height() + 600))
                    escrowed = True
                chain.submit(_settle_tx(
                    task_id, chain.kp.account, bytes.fromhex(job["miner"]),
                    job["model_id"], job["version"], job["in_tokens"],
                    job["out_tokens"], payment))
                _log({**job, "status": "settled", "payment_micro": payment})
                break
            except Exception as e:
                _log({**job, "status": "retry", "attempt": attempt,
                      "error": str(e)[:200]})
                time.sleep(2 * (attempt + 1))
        else:
            if escrowed:  # settle failed: refund only after escrow
                # deadline (H2 miner protection, ~600 blocks); log for
                # operator/manual refund then.
                _log({**job, "status": "refund-deferred",
                      "note": "refundable after escrow deadline height"})

def maybe_settle(task, miner_owner):
    """Queue on-chain settlement for an accepted real task. No-op if off."""
    global _started
    if os.environ.get("ALKAID_CHAIN_SETTLE") != "1":
        return False
    model = MODEL_IDS.get(task.model)
    if not model or len(miner_owner) != 64:
        _log({"task": task.id, "status": "skipped",
              "reason": "unknown model or miner owner not an account"})
        return False
    if not _started:
        key_path = os.environ["ALKAID_BUYER_KEY"]
        seed = bytes.fromhex(open(key_path).read().strip())
        chain = Chain(os.environ.get(
            "ALKAID_RPC", "http://rpc.generalintelligence.top:25748/"),
            Keypair(seed))
        threading.Thread(target=_worker, args=(chain,),
                         daemon=True).start()
        _started = True
    in_tok = max(1, count_tokens(task.prompt))
    counted_out = count_tokens(task.result or "")
    out_tok = max(1, min(int(task.out_tokens), task.max_tokens,
                         max(1, int(counted_out * 1.5) + 1)))
    payment = min(price_micro(task.model, in_tok, out_tok),
                  int(os.environ.get("ALKAID_MAX_PAYMENT_MICRO", "1000000")))
    if in_tok + out_tok < MIN_TOKENS:  # W floor: pad in_tokens, declared,
        in_tok = MIN_TOKENS - out_tok  # padding itself is not charged
    _jobs.put({"task": task.id, "payment_micro": payment,
            "chain_task_id": int(time.time() * 1000) % 10**15,
            "miner": miner_owner, "model_id": model[0], "version": model[1],
            "in_tokens": in_tok, "out_tokens": out_tok})
    return True

def maybe_settle_lease(miner_owner, model, pay_micro):
    """Queue whole-rent window payment via same escrow/settle path.
    Rent is paid as one settlement; in_tokens padded to W floor.
    Buyer source determines redeemability; never marks redeemable."""
    global _started
    if os.environ.get("ALKAID_CHAIN_SETTLE") != "1":
        return False
    m = MODEL_IDS.get(model)
    if not m or len(miner_owner) != 64 or pay_micro <= 0:
        return False
    if not _started:
        seed = bytes.fromhex(open(os.environ["ALKAID_BUYER_KEY"]).read().strip())
        chain = Chain(os.environ.get(
            "ALKAID_RPC", "http://rpc.generalintelligence.top:25748/"),
            Keypair(seed))
        threading.Thread(target=_worker, args=(chain,), daemon=True).start()
        _started = True
    _jobs.put({"task": "lease-rent", "payment_micro": int(pay_micro),
               "chain_task_id": int(time.time() * 1000) % 10**15,
               "miner": miner_owner, "model_id": m[0], "version": m[1],
               "in_tokens": MIN_TOKENS, "out_tokens": 1})
    return True


SHARD_MODEL = (19, 3)  # v3 weights_hash = intspec hash (shard spec)

def _ensure_worker():
    global _started
    if not _started:
        seed = bytes.fromhex(open(os.environ["ALKAID_BUYER_KEY"]).read().strip())
        chain = Chain(os.environ.get(
            "ALKAID_RPC", "http://rpc.generalintelligence.top:25748/"),
            Keypair(seed))
        threading.Thread(target=_worker, args=(chain,),
                         daemon=True).start()
        _started = True

def queue_shard_settlement(miner_owner, pay_micro, in_tok, out_tok,
                           label="shard"):
    """Per-block-miner escrow/settle for a shard job (model 19 v3,
    intspec-registered). Same worker/path as whole-model settlement;
    buyer source decides redeemability, never marks redeemable."""
    if os.environ.get("ALKAID_CHAIN_SETTLE") != "1":
        return False
    if len(miner_owner) != 64 or pay_micro <= 0:
        return False
    _ensure_worker()
    in_tok = max(int(in_tok), MIN_TOKENS - max(1, int(out_tok)))
    _jobs.put({"task": label, "payment_micro": int(pay_micro),
               "chain_task_id": int(time.time() * 1000) % 10**15
               + (abs(hash((label, miner_owner))) % 100000),
               "miner": miner_owner, "model_id": SHARD_MODEL[0],
               "version": SHARD_MODEL[1],
               "in_tokens": in_tok, "out_tokens": max(1, int(out_tok))})
    return True


def buyer_account_hex():
    """Gateway buyer account (bond beneficiary), or None if unset."""
    path = os.environ.get("ALKAID_BUYER_KEY")
    if not path or not os.path.exists(path):
        return None
    seed = bytes.fromhex(open(path).read().strip())
    return Keypair(seed).account.hex()

def bond_action(action, contract_id, amount=0):
    """C4: slash/release a lease bond on-chain as beneficiary (buyer
    key). Synchronous; returns True on inclusion. No-op if settle off."""
    if os.environ.get("ALKAID_CHAIN_SETTLE") != "1":
        return False
    seed = bytes.fromhex(open(os.environ["ALKAID_BUYER_KEY"]).read().strip())
    chain = Chain(os.environ.get(
        "ALKAID_RPC", "http://rpc.generalintelligence.top:25748/"),
        Keypair(seed))
    if action == "slash":
        chain.submit(_slash_bond_tx(contract_id, chain.kp.account, amount))
    elif action == "release":
        chain.submit(_release_bond_tx(contract_id, chain.kp.account))
    else:
        raise ValueError(action)
    _log({"task": "lease-bond", "action": action,
          "contract_id": contract_id, "amount_micro": amount,
          "status": "done"})
    return True

def bond_status(contract_id):
    rpc = os.environ.get("ALKAID_RPC",
                         "http://rpc.generalintelligence.top:25748/")
    return Chain(rpc, Keypair(b"\x01" * 32)).call(
        "alkaid_bond", {"contract_id": contract_id})

# --- synchronous buyer helpers (decentralized client, cin/client.py) ---
# Same tx codec / signing as the async gateway worker above. These are
# explicit, caller-driven escrow/settle: the client escrows BEFORE
# dispatching shard work and settles only after hash-chain (and any
# audit) verification passes. Nothing here marks ACU redeemable; the
# source of the buyer's balance decides that on-chain.

def escrow_tx(task_id, payer, amount, deadline_height=0):
    return _escrow_tx(task_id, payer, amount, deadline_height)

def settle_tx(task_id, payer, miner, model_id, version, in_tok, out_tok,
              payment, rep=950):
    return _settle_tx(task_id, payer, miner, model_id, version,
                      in_tok, out_tok, payment, rep=rep)

def refund_tx(task_id, payer):
    return _refund_tx(task_id, payer)

def register_miner_tx(who, stake_micro=0, gpu_tier=1):
    return b"\x05" + who + struct.pack("<qQ", int(stake_micro),
                                       int(gpu_tier))

def register_model_tx(model_id, version, total_params,
                      moe_active_permille, attn_flops_per_token,
                      precision_tier, weights_hash_hex):
    return (b"\x06" + struct.pack("<Q", int(model_id))
            + struct.pack("<Q", int(version))
            + struct.pack("<qqq", int(total_params),
                          int(moe_active_permille),
                          int(attn_flops_per_token))
            + struct.pack("<Q", int(precision_tier))
            + bytes.fromhex(weights_hash_hex))

def load_keypair(key_path):
    seed = bytes.fromhex(
        open(key_path).read().strip().splitlines()[0].strip())
    if len(seed) != 32:
        raise ValueError("key file seed must be 32 bytes hex")
    return Keypair(seed)

class Buyer:
    """Synchronous escrow/settle/refund from one buyer key.

    One Buyer = one signer; submit() serializes on the chain nonce,
    so a single client process must not share a Buyer across threads
    without the internal lock (provided)."""

    def __init__(self, rpc, key_path=None, seed=None):
        kp = load_keypair(key_path) if key_path else Keypair(seed)
        self.chain = Chain(rpc, kp)
        self.account = kp.account
        self.account_hex = kp.account.hex()
        self._lock = threading.Lock()

    def _submit(self, tx_bytes):
        with self._lock:
            before = self.chain.height()
            nonce = self.chain.submit(tx_bytes)
            return {"nonce": nonce, "height_before": before,
                    "height_after": self.chain.height()}

    def balance(self):
        return self.chain.call(
            "alkaid_balance", {"account": self.account_hex})

    def escrow(self, task_id, amount_micro, deadline_blocks=600):
        deadline = self.chain.height() + int(deadline_blocks)
        info = self._submit(_escrow_tx(int(task_id), self.account,
                                       int(amount_micro), deadline))
        return {**info, "task_id": int(task_id),
                "amount_micro": int(amount_micro),
                "deadline_height": deadline}

    def settle(self, task_id, miner_owner_hex, payment_micro,
               in_tok, out_tok, model_id=19, version=3, rep=950):
        # W floor padding, same rule as the gateway worker: declared
        # in_tokens are padded so workload >= 1 micro-ACU; the padded
        # tokens are not charged (payment is fixed by escrow).
        out_tok = max(1, int(out_tok))
        in_tok = max(int(in_tok), MIN_TOKENS - out_tok)
        info = self._submit(_settle_tx(
            int(task_id), self.account,
            bytes.fromhex(miner_owner_hex), int(model_id), int(version),
            in_tok, out_tok, int(payment_micro), rep=rep))
        return {**info, "task_id": int(task_id),
                "miner": miner_owner_hex.lower(),
                "payment_micro": int(payment_micro),
                "in_tokens_declared": in_tok, "out_tokens": out_tok,
                "model_id": int(model_id), "model_version": int(version)}

    def refund(self, task_id):
        """Refund an escrow after its deadline height (chain enforces
        the deadline; calling early is rejected on-chain)."""
        info = self._submit(_refund_tx(int(task_id), self.account))
        return {**info, "task_id": int(task_id), "refunded": True}
