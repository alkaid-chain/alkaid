"""Alkaid shard mode: integer-exact block inference (batch 6).

Protocol: the model is defined by an integer spec (activations int32
fixed point 2^16, weights int16 per-matrix power-of-two scale, LUT
nonlinearities). A shard block is a layer range [a, b) of MiniCPM5-1B,
optionally including embedding (first block) or final norm + lm_head
(last block). Same input -> bit-identical output on any implementation;
verification = recompute one block, compare SHA256. No tolerance.

Weights: quantized once from the HF safetensors into a cache dir of
.npy int16 matrices (mmap-loaded, so a dev board only pages in its own
block). Spec hash covers FA + FW registry + LUTs; it is registered
on-chain as model 19 version 3 weights_hash.

Interface between blocks: exact int32 residual, or quantized
(bits=8/12: 8 outlier dims exact int32 + rest per-token power-of-two
scale). Quantization is part of the spec, so verification stays
bit-exact either way; bits only trade bytes vs model fidelity.
"""
import hashlib, json, math, os, struct
import numpy as np

H, INTER, LAYERS, NQ, NKV, HD = 1536, 4608, 24, 16, 2, 128
GROUP = NQ // NKV
FA = 16
ONE = 1 << FA
MODEL_NAME = "minicpm5-1b"
MODEL_ID, MODEL_VERSION = 19, 3   # v3 weights_hash = intspec hash
EXACT_DIMS = [288, 614, 1312, 745, 25, 1491, 323, 267]
LAYER_KEYS = ("q", "k", "v", "o", "gate", "up", "down", "ln1", "ln2")
_HF_NAMES = {"q": "self_attn.q_proj.weight", "k": "self_attn.k_proj.weight",
             "v": "self_attn.v_proj.weight", "o": "self_attn.o_proj.weight",
             "gate": "mlp.gate_proj.weight", "up": "mlp.up_proj.weight",
             "down": "mlp.down_proj.weight",
             "ln1": "input_layernorm.weight",
             "ln2": "post_attention_layernorm.weight"}


def rshift_round(acc, s):
    s_arr = np.asarray(s)
    half = np.where(s_arr > 0, 1 << np.maximum(s_arr - 1, 0), 0)
    return np.where(acc >= 0, (acc + half) >> s_arr,
                    -((-acc + half) >> s_arr))


def quant_weight(w):
    m = float(np.abs(w).max())
    FW = 14
    while m * (1 << FW) > 32767:
        FW -= 1
    while m * (1 << (FW + 1)) <= 32767:
        FW += 1
    wi = np.empty(w.shape, dtype=np.int16)
    step = max(1, int(2e7 // max(w.shape[-1], 1))) if w.ndim == 2 else w.shape[0]
    for i in range(0, w.shape[0], step):
        wi[i:i + step] = np.round(
            w[i:i + step].astype(np.float64) * (1 << FW)).clip(-32767, 32767)
    return wi, FW


def _row1(w_int):
    row1 = 0
    step = max(1, int(2e7 // max(w_int.shape[1], 1)))
    for i in range(0, w_int.shape[0], step):
        row1 = max(row1, int(np.abs(
            w_int[i:i + step].astype(np.int32)).sum(axis=1).max(initial=0)))
    return row1


def exact_matmul(x_int, w_int, row1=None):
    """x (T,in) int64, w (out,in) int -> acc (T,out) int64 exact.
    float64 BLAS only under a proven bound < 2^52 (integers exact
    below 2^53 regardless of summation order); else int64 chunks."""
    if row1 is None:
        row1 = _row1(w_int)
    bound = float(np.abs(x_int).max(initial=0)) * float(row1)
    if bound < 2 ** 52:
        xf = x_int.astype(np.float64)
        acc = np.empty((x_int.shape[0], w_int.shape[0]), dtype=np.int64)
        step = max(1, int(2e7 // max(w_int.shape[1], 1)))
        for i in range(0, w_int.shape[0], step):
            acc[:, i:i + step] = np.rint(
                xf @ w_int[i:i + step].astype(np.float64).T)
        return acc
    acc = np.zeros((x_int.shape[0], w_int.shape[0]), dtype=np.int64)
    for i in range(0, x_int.shape[1], 128):
        acc += x_int[:, i:i + 128] @ w_int[:, i:i + 128].astype(np.int64).T
    return acc


# ---- LUTs (spec constants, hashed) ----
def _silu_table():
    xs = np.arange(-4096, 4097) / 256.0
    return np.round(xs / (1 + np.exp(-xs)) * ONE).astype(np.int64)


SILU_TAB = _silu_table()


def _exp_table():
    xs = np.arange(-4096, 1) / 256.0
    return np.round(np.exp(xs) * ONE).astype(np.int64)


EXP_TAB = _exp_table()


def _rope_tables(max_pos=512):
    inv = 1.0 / (5000000.0 ** (np.arange(0, HD, 2) / HD))
    ang = np.arange(max_pos)[:, None] * inv[None, :]
    cos = np.concatenate([np.cos(ang)] * 2, axis=-1)
    sin = np.concatenate([np.sin(ang)] * 2, axis=-1)
    return (np.round(cos * (1 << 14)).astype(np.int64),
            np.round(sin * (1 << 14)).astype(np.int64))


ROPE_COS, ROPE_SIN = _rope_tables()
MAX_POS = ROPE_COS.shape[0]


def silu_int(g):
    gc = np.clip(g, -16 * ONE, 16 * ONE)
    pos = gc + 16 * ONE
    sh = FA - 8
    idx = np.minimum(pos >> sh, 8191)
    frac = pos & ((1 << sh) - 1)
    a, b = SILU_TAB[idx], SILU_TAB[idx + 1]
    out = a + rshift_round((b - a) * frac, sh)
    return np.where(g >= 16 * ONE, g, np.where(g <= -16 * ONE, 0, out))


def rmsnorm_int(x, lnw_int, FW_ln):
    eps = int(round(1e-6 * (1 << (2 * FA))))
    out = np.empty_like(x)
    lnw = [int(v) for v in lnw_int]
    sh = FA - FW_ln
    for t in range(x.shape[0]):
        row = [int(v) for v in x[t]]
        mean = sum(v * v for v in row) // H + eps
        rms_i = math.isqrt(mean)
        for i, v in enumerate(row):
            num = v * lnw[i]
            if sh >= 0:
                num <<= sh
                den = rms_i
            else:
                den = rms_i << (-sh)
            out[t, i] = ((num + den // 2) // den if num >= 0
                         else -((-num + den // 2) // den))
    return out


def rope_int(x, pos):
    cos = ROPE_COS[pos][:, None, :]
    sin = ROPE_SIN[pos][:, None, :]
    rot = np.concatenate([-x[..., HD // 2:], x[..., :HD // 2]], axis=-1)
    return rshift_round(x * cos + rot * sin, 14)


def softmax_int(scores):
    mx = scores.max(axis=-1, keepdims=True)
    d = np.clip(scores - mx, -16 * ONE, 0)
    e = EXP_TAB[(d >> (FA - 8)) + 4096]
    s = e.sum(axis=-1, keepdims=True)
    return (e * ONE + s // 2) // s


def spec_hash(fw_registry):
    h = hashlib.sha256()
    h.update(json.dumps({"FA": FA, "fw": fw_registry},
                        sort_keys=True).encode())
    for tab in (SILU_TAB, EXP_TAB, ROPE_COS, ROPE_SIN):
        h.update(tab.astype("<i8").tobytes())
    return h.hexdigest()


# ---- weight cache ---------------------------------------------------
class Safetensors:
    def __init__(self, path):
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            self.hdr = json.loads(f.read(n))
        self.base = 8 + n
        self.mm = np.memmap(path, dtype=np.uint8, mode="r")

    def bf16(self, name):
        e = self.hdr[name]
        s, t = e["data_offsets"]
        u = np.frombuffer(self.mm, dtype=np.uint16, count=(t - s) // 2,
                          offset=self.base + s)
        return (u.astype(np.uint32) << 16).view(np.float32).reshape(
            e["shape"]).copy()


def build_cache(safetensors_path, cache_dir, layers=range(LAYERS),
                embed_head=True, log=print):
    """Quantize fp weights -> int16 .npy cache + manifest.json.
    Idempotent: existing matrices are kept (spec is deterministic)."""
    os.makedirs(cache_dir, exist_ok=True)
    man_path = os.path.join(cache_dir, "manifest.json")
    man = {"model": MODEL_NAME, "fw": {}, "row1": {}}
    if os.path.exists(man_path):
        man = json.load(open(man_path))
    st = Safetensors(safetensors_path)

    def put(name, fp):
        path = os.path.join(cache_dir, name + ".npy")
        if name in man["fw"] and os.path.exists(path):
            return
        wi, FW = quant_weight(fp)
        np.save(path, wi)
        man["fw"][name] = FW
        man["row1"][name] = _row1(wi) if wi.ndim == 2 else 0
        log(f"cached {name} {wi.shape} FW={FW}")

    for li in layers:
        for k in LAYER_KEYS:
            put(f"L{li}.{k}",
                st.bf16(f"model.layers.{li}.{_HF_NAMES[k]}"))
        json.dump(man, open(man_path, "w"))
    if embed_head:
        put("lm", st.bf16("lm_head.weight"))
        put("fn", st.bf16("model.norm.weight"))
        # embedding rows are used unquantized (round(fp*2^16)); store
        # bf16 bits so any holder can reproduce embed_row exactly.
        epath = os.path.join(cache_dir, "embed_bf16.npy")
        if not os.path.exists(epath):
            e = st.hdr["model.embed_tokens.weight"]
            s, t = e["data_offsets"]
            u = np.frombuffer(st.mm, dtype=np.uint16,
                              count=(t - s) // 2, offset=st.base + s)
            np.save(epath, u.reshape(e["shape"]).copy())
            log(f"cached embed_bf16 {e['shape']}")
    if len(man["fw"]) >= LAYERS * len(LAYER_KEYS) + 2:
        man["spec_hash"] = spec_hash(man["fw"])
    json.dump(man, open(man_path, "w"))
    return man


class ShardWeights:
    """mmap-backed integer weights from a cache dir."""

    def __init__(self, cache_dir):
        self.dir = cache_dir
        self.man = json.load(open(os.path.join(cache_dir, "manifest.json")))
        self.fw = self.man["fw"]
        self._mmap = {}

    def mat(self, name):
        if name not in self._mmap:
            self._mmap[name] = np.load(
                os.path.join(self.dir, name + ".npy"), mmap_mode="r")
        return self._mmap[name]

    def lin(self, x, name):
        acc = exact_matmul(x, self.mat(name),
                           row1=self.man["row1"].get(name))
        return rshift_round(acc, self.fw[name]).astype(np.int64)

    def embed_row(self, tokens):
        rows = self.mat("embed_bf16")[list(tokens)]
        w = (rows.astype(np.uint32) << 16).view(np.float32)
        return np.round(w.astype(np.float64) * ONE).astype(np.int64)

    def has_block(self, a, b, embed=False, head=False):
        try:
            for li in range(a, b):
                for k in LAYER_KEYS:
                    if not os.path.exists(
                            os.path.join(self.dir, f"L{li}.{k}.npy")):
                        return False
            if embed and not os.path.exists(
                    os.path.join(self.dir, "embed_bf16.npy")):
                return False
            if head and not (os.path.exists(os.path.join(self.dir, "lm.npy"))
                             and os.path.exists(
                                 os.path.join(self.dir, "fn.npy"))):
                return False
            return True
        except Exception:
            return False


def block_forward(sw, a, b, x, embed_tokens=None, head=False):
    """Run layers [a,b). x: (T,H) int64 residual, or None with
    embed_tokens. Returns residual (T,H) int64, or (next_token,
    logits_bytes) when head=True (greedy argmax of last position)."""
    if embed_tokens is not None:
        x = sw.embed_row(embed_tokens)
    T = x.shape[0]
    if T > MAX_POS:
        raise ValueError(f"T={T} exceeds RoPE table {MAX_POS}")
    pos = np.arange(T)
    for li in range(a, b):
        h = rmsnorm_int(x, sw.mat(f"L{li}.ln1"), sw.fw[f"L{li}.ln1"])
        q = rope_int(sw.lin(h, f"L{li}.q").reshape(T, NQ, HD), pos)
        kk = rope_int(sw.lin(h, f"L{li}.k").reshape(T, NKV, HD), pos)
        v = sw.lin(h, f"L{li}.v").reshape(T, NKV, HD)
        att = np.empty((T, NQ, HD), dtype=np.int64)
        for i in range(NQ):
            acc = exact_matmul(q[:, i], kk[:, i // GROUP])
            scores = rshift_round(acc, FA)
            scores = rshift_round(scores * 46341, 19)
            scores = scores + np.triu(
                np.full((T, T), -10 ** 9, dtype=np.int64), 1)
            p = softmax_int(scores)
            att[:, i] = rshift_round(p @ v[:, i // GROUP], FA)
        x = x + sw.lin(att.reshape(T, NQ * HD), f"L{li}.o")
        h2 = rmsnorm_int(x, sw.mat(f"L{li}.ln2"), sw.fw[f"L{li}.ln2"])
        gate = sw.lin(h2, f"L{li}.gate")
        up = sw.lin(h2, f"L{li}.up")
        act = rshift_round(silu_int(gate) * up, FA)
        x = x + sw.lin(act, f"L{li}.down")
        if np.abs(x).max() >= 2 ** 31:
            raise ValueError("residual int32 overflow")
    if head:
        xf = rmsnorm_int(x, sw.mat("fn"), sw.fw["fn"])
        logits = sw.lin(xf, "lm")
        return int(np.argmax(logits[-1])), logits.astype("<i8").tobytes()
    return x


# ---- interface codec -------------------------------------------------
def iface_encode(x, bits=32):
    """Residual (T,H) int64 -> wire bytes. bits=32 exact int32;
    bits=8/12: exact outlier dims + per-token power-of-two scale."""
    if bits == 32:
        return x.astype("<i4").tobytes()
    qmax = (1 << (bits - 1)) - 1
    rest_mask = np.ones(H, bool)
    rest_mask[EXACT_DIMS] = False
    rest = x[:, rest_mask]
    mx = np.abs(rest).max(axis=1)
    e = np.maximum(0, np.ceil(np.log2(
        np.maximum(mx, 1) / qmax))).astype(np.int64)
    q = rshift_round(rest, e[:, None])
    assert np.abs(q).max() <= qmax
    dt = "<i1" if bits == 8 else "<i2"
    return (e.astype("<u1").tobytes()
            + x[:, EXACT_DIMS].astype("<i4").tobytes()
            + q.astype(dt).tobytes())


def iface_decode(buf, T, bits=32):
    if bits == 32:
        return np.frombuffer(buf, dtype="<i4").reshape(T, H).astype(np.int64)
    rest_n = H - len(EXACT_DIMS)
    e = np.frombuffer(buf[:T], dtype="<u1").astype(np.int64)
    off = T
    exact = np.frombuffer(buf[off:off + T * len(EXACT_DIMS) * 4],
                          dtype="<i4").reshape(T, len(EXACT_DIMS))
    off += T * len(EXACT_DIMS) * 4
    dt, sz = ("<i1", 1) if bits == 8 else ("<i2", 2)
    q = np.frombuffer(buf[off:off + T * rest_n * sz],
                      dtype=dt).reshape(T, rest_n).astype(np.int64)
    x = np.empty((T, H), dtype=np.int64)
    rest_mask = np.ones(H, bool)
    rest_mask[EXACT_DIMS] = False
    x[:, EXACT_DIMS] = exact
    x[:, rest_mask] = q << e[:, None]
    return x


def iface_bytes_per_token(bits):
    if bits == 32:
        return H * 4
    return 1 + len(EXACT_DIMS) * 4 + (H - len(EXACT_DIMS)) * (
        1 if bits == 8 else 2)


# ---- hash chain -------------------------------------------------------
def block_hash(prev_hex, block_id, input_bytes, output_bytes):
    h = hashlib.sha256()
    h.update(bytes.fromhex(prev_hex) if prev_hex else b"\x00" * 32)
    h.update(struct.pack("<q", block_id))
    h.update(hashlib.sha256(input_bytes).digest())
    h.update(output_bytes)
    return h.hexdigest()


def sha256_hex(b):
    return hashlib.sha256(b).hexdigest()


# ---- tokenizer (approx BPE, same as shard-exp2 common.py) -------------
def _bytes_to_unicode():
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


class Tokenizer:
    def __init__(self, path):
        tok = json.load(open(path))
        self.vocab = tok["model"]["vocab"]
        self.id2tok = {i: t for t, i in self.vocab.items()}
        self.maxlen = max(len(t) for t in self.vocab)
        self.b2u = _bytes_to_unicode()
        self.u2b = {v: k for k, v in self.b2u.items()}

    def encode(self, text):
        s = "".join(self.b2u[b] for b in text.encode("utf-8"))
        ids, i = [], 0
        while i < len(s):
            for L in range(min(self.maxlen, len(s) - i), 0, -1):
                t = s[i:i + L]
                if t in self.vocab:
                    ids.append(self.vocab[t])
                    i += L
                    break
            else:
                raise ValueError(f"no token at {i}")
        return ids

    def decode(self, ids):
        bs = bytes(self.u2b[c] for i in ids
                   for c in self.id2tok[i] if c in self.u2b)
        return bs.decode("utf-8", "replace")


def reference_generate(sw, tokens, n_new, blocks=None, bits=32):
    """In-process reference: greedy generation through block ranges.
    Returns (all_tokens, per-step hash chain heads)."""
    if blocks is None:
        blocks = [(0, LAYERS)]
    toks = list(tokens)
    heads = []
    for _step in range(n_new):
        prev = ""
        x = None
        nxt = None
        for bi, (a, b) in enumerate(blocks):
            inp = (json.dumps(toks).encode() if bi == 0
                   else iface_encode(x, bits))
            if bi == 0:
                x = block_forward(sw, a, b, None, embed_tokens=toks)
            elif bi == len(blocks) - 1:
                nxt, logits_b = block_forward(
                    sw, a, b, iface_decode(inp, len(toks), bits), head=True)
                prev = block_hash(
                    prev, bi, inp, struct.pack("<q", nxt)
                    + bytes.fromhex(sha256_hex(logits_b)))
                break
            else:
                x = block_forward(sw, a, b,
                                  iface_decode(inp, len(toks), bits))
            prev = block_hash(prev, bi, inp, iface_encode(x, bits))
        if len(blocks) == 1:
            # single block did embed+layers; head still needed
            nxt, logits_b = block_forward(sw, LAYERS, LAYERS, x, head=True)
            prev = block_hash(
                prev, 1, iface_encode(x, bits), struct.pack("<q", nxt)
                + bytes.fromhex(sha256_hex(logits_b)))
        toks.append(nxt)
        heads.append(prev)
    return toks, heads


def spec_announcement(man=None):
    return {
        "model": MODEL_NAME, "model_id": MODEL_ID,
        "model_version": MODEL_VERSION,
        "spec_hash": (man or {}).get("spec_hash"),
        "layers": LAYERS, "hidden": H, "fa": FA,
        "block_format": {
            "block_id": "index in pipeline",
            "layer_range": "[a,b) of 24",
            "embed": "first block takes token ids, embeds locally",
            "head": "last block returns greedy next_token + logits hash",
            "interface_bits": [32, 12, 8],
            "interface_bytes_per_token": {
                str(b): iface_bytes_per_token(b) for b in (32, 12, 8)},
            "input_hash": "sha256 of wire input bytes",
            "output_hash_chain": "H_i=sha256(H_{i-1}|block_id|"
                                 "sha256(input)|output_wire_bytes)",
            "verify": "recompute block, compare hash; 1-bit diff fails",
        },
    }
