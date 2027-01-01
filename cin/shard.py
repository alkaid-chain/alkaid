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

Precision tiers (manifest "weight_bits"):
- 16 (v3, registered): int16 weights, per-matrix power-of-two FW,
  embedding stored as bf16 bits, embed_row = round(fp * 2^16).
- 8 (new, unregistered): int8 weights. Matrices (incl. lm_head) use
  per-output-row power-of-two FW (fw registry value is a list, one
  exponent per row; requantization is rshift_round(acc, FW[row])),
  norm vectors per-vector FW, embedding per-row int8 with
  embed_row = w_i8 << (FA - FW[row]) (exact integer, no fp at run
  time). Activations are unchanged: int32 fixed point 2^16, same
  LUTs / rmsnorm / softmax / attention constants. Only the weight
  representation changes, so bit-exactness arguments carry over
  verbatim (integer accumulation is associative; per-row shift is a
  pure function of the row index). Per-row (vs per-matrix) scale is
  the one structural change: it stops one outlier row from setting
  the quantum for the whole matrix, at a cost of 1 byte/row of FW
  registry (~0.49 MB for this model).

Wire compression (iface_encode_comp): lossless byte-plane split of
the interface payload (BloomBee-style MSB/LSB lanes) + brotli entropy
coding per plane. Compression is transport-only: decode reproduces
the exact iface bytes, so hashes/verification are unaffected.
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
    """Round-half-away-from-zero acc / 2^s. s may be scalar or an
    array broadcastable against acc (per-row FW); s < 0 is an exact
    left shift (only possible if a weight row max exceeds qmax)."""
    s_arr = np.asarray(s)
    half = np.where(s_arr > 0, 1 << np.maximum(s_arr - 1, 0), 0)
    shifted = np.where(acc >= 0,
                       (acc + half) >> np.maximum(s_arr, 0),
                       -((-acc + half) >> np.maximum(s_arr, 0)))
    return np.where(s_arr < 0,
                    np.left_shift(acc, np.maximum(-s_arr, 0)), shifted)


def quant_weight(w, bits=16, per_row=False):
    """fp matrix/vector -> (int16|int8, FW). FW is an int (per-matrix /
    per-vector) or, with per_row=True on a 2-D matrix, a list of one
    power-of-two exponent per output row. |w_int| <= 2^(bits-1)-1,
    max resolution at that scale; round-half-even (np.round), as v3."""
    qmax = (1 << (bits - 1)) - 1
    dt = np.int16 if bits == 16 else np.int8
    if per_row and w.ndim == 2:
        m = np.abs(w).astype(np.float64).max(axis=1)
        FW = np.zeros(w.shape[0], dtype=np.int64)
        nz = m > 0
        # largest FW with m * 2^FW <= qmax, per row
        FW[nz] = np.floor(np.log2(qmax / m[nz])).astype(np.int64)
        while np.any(m * (2.0 ** FW) > qmax):
            FW[m * (2.0 ** FW) > qmax] -= 1
        while np.any(m * (2.0 ** (FW + 1)) <= qmax):
            FW[m * (2.0 ** (FW + 1)) <= qmax] += 1
        wi = np.empty(w.shape, dtype=dt)
        step = max(1, int(2e7 // max(w.shape[-1], 1)))
        for i in range(0, w.shape[0], step):
            wi[i:i + step] = np.round(
                w[i:i + step].astype(np.float64)
                * (2.0 ** FW[i:i + step])[:, None]).clip(-qmax, qmax)
        return wi, [int(v) for v in FW]
    m = float(np.abs(w).max())
    FW = 14 if bits == 16 else 6
    while m * (1 << FW) > qmax:
        FW -= 1
    while m * (1 << (FW + 1)) <= qmax:
        FW += 1
    wi = np.empty(w.shape, dtype=dt)
    step = max(1, int(2e7 // max(w.shape[-1], 1))) if w.ndim == 2 else w.shape[0]
    for i in range(0, w.shape[0], step):
        wi[i:i + step] = np.round(
            w[i:i + step].astype(np.float64) * (1 << FW)).clip(-qmax, qmax)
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


def spec_hash(fw_registry, weight_bits=16, per_row=False, embed_bits=16):
    h = hashlib.sha256()
    payload = {"FA": FA, "fw": fw_registry}
    if weight_bits != 16:  # keep the registered v3 hash byte-identical
        payload["tier"] = {"weight_bits": weight_bits,
                           "per_row": bool(per_row),
                           "embed_bits": embed_bits}
    h.update(json.dumps(payload, sort_keys=True).encode())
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
                embed_head=True, log=print, weight_bits=16,
                per_row=None, embed_bits=None):
    """Quantize fp weights -> .npy cache + manifest.json.
    weight_bits=16: v3 tier. weight_bits=8: int8 tier (per-row matrix
    scales + per-row int8 embedding by default; embed_bits=16 keeps
    the bf16 embedding for A/B). Idempotent per cache dir."""
    if per_row is None:
        per_row = weight_bits == 8
    if embed_bits is None:
        embed_bits = weight_bits
    os.makedirs(cache_dir, exist_ok=True)
    man_path = os.path.join(cache_dir, "manifest.json")
    man = {"model": MODEL_NAME, "fw": {}, "row1": {}}
    if os.path.exists(man_path):
        man = json.load(open(man_path))
        if man.get("weight_bits", 16) != weight_bits:
            raise ValueError("cache dir already holds another tier")
    man["weight_bits"] = weight_bits
    man["per_row"] = bool(per_row)
    man["embed_bits"] = embed_bits
    st = Safetensors(safetensors_path)

    def put(name, fp):
        path = os.path.join(cache_dir, name + ".npy")
        if name in man["fw"] and os.path.exists(path):
            return
        wi, FW = quant_weight(fp, bits=weight_bits, per_row=per_row)
        np.save(path, wi)
        man["fw"][name] = FW
        man["row1"][name] = _row1(wi) if wi.ndim == 2 else 0
        log(f"cached {name} {wi.shape} FW={FW if not isinstance(FW, list) else 'per-row'}")

    for li in layers:
        for k in LAYER_KEYS:
            put(f"L{li}.{k}",
                st.bf16(f"model.layers.{li}.{_HF_NAMES[k]}"))
        json.dump(man, open(man_path, "w"))
    if embed_head:
        put("lm", st.bf16("lm_head.weight"))
        put("fn", st.bf16("model.norm.weight"))
        # embedding: v3 stores bf16 bits (embed_row = round(fp*2^16));
        # int8 tier stores per-row int8 + FW list (exact integer row).
        # An int8 cache keeps both files so embed_bits can be A/B'd;
        # tier volume accounting counts only the int8 file.
        e = st.hdr["model.embed_tokens.weight"]
        s0, t0 = e["data_offsets"]
        vocab = e["shape"][0]
        epath = os.path.join(cache_dir, "embed_bf16.npy")
        if not os.path.exists(epath):
            u = np.frombuffer(st.mm, dtype=np.uint16,
                              count=(t0 - s0) // 2, offset=st.base + s0)
            np.save(epath, u.reshape(e["shape"]).copy())
            log(f"cached embed_bf16 {e['shape']}")
        if embed_bits == 8 and "embed_fw" not in man:
            wi = np.empty(e["shape"], dtype=np.int8)
            fw_all = []
            for i in range(0, vocab, 4096):  # chunk: fp32 copy is 800MB
                j = min(vocab, i + 4096)
                u = np.frombuffer(st.mm, dtype=np.uint16,
                                  count=(j - i) * H,
                                  offset=st.base + s0 + i * H * 2)
                fp = (u.astype(np.uint32) << 16).view(np.float32).reshape(j - i, H)
                chunk, fw = quant_weight(fp, bits=8, per_row=True)
                wi[i:j] = chunk
                fw_all += fw
            np.save(os.path.join(cache_dir, "embed_i8.npy"), wi)
            man["embed_fw"] = fw_all
            log(f"cached embed_i8 {wi.shape} FW=per-row")
    if len(man["fw"]) >= LAYERS * len(LAYER_KEYS) + 2:
        man["spec_hash"] = spec_hash(man["fw"], weight_bits, per_row,
                                     embed_bits)
    json.dump(man, open(man_path, "w"))
    return man


class ShardWeights:
    """mmap-backed integer weights from a cache dir."""

    def __init__(self, cache_dir, embed_bits=None):
        self.dir = cache_dir
        self.man = json.load(open(os.path.join(cache_dir, "manifest.json")))
        self.fw = self.man["fw"]
        self.weight_bits = self.man.get("weight_bits", 16)
        self.per_row = self.man.get("per_row", False)
        self.embed_bits = (self.man.get("embed_bits", 16)
                           if embed_bits is None else embed_bits)
        self._mmap = {}

    def mat(self, name):
        if name not in self._mmap:
            self._mmap[name] = np.load(
                os.path.join(self.dir, name + ".npy"), mmap_mode="r")
        return self._mmap[name]

    def lin(self, x, name):
        acc = exact_matmul(x, self.mat(name),
                           row1=self.man["row1"].get(name))
        fw = self.fw[name]  # int, or per-row list (broadcast over rows)
        return rshift_round(acc, np.asarray(fw)).astype(np.int64)

    def embed_row(self, tokens):
        if self.embed_bits == 8:
            rows = self.mat("embed_i8")[list(tokens)].astype(np.int64)
            fw = np.asarray(self.man["embed_fw"], dtype=np.int64)[list(tokens)]
            sh = FA - fw  # value = w_i8 * 2^(FA-FW), exact
            return np.where(sh[:, None] >= 0,
                            rows << np.maximum(sh, 0)[:, None],
                            rshift_round(rows, np.maximum(-sh, 0)[:, None]))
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
            embed_file = ("embed_i8.npy" if self.embed_bits == 8
                          else "embed_bf16.npy")
            if embed and not os.path.exists(
                    os.path.join(self.dir, embed_file)):
                return False
            if head and not (os.path.exists(os.path.join(self.dir, "lm.npy"))
                             and os.path.exists(
                                 os.path.join(self.dir, "fn.npy"))):
                return False
            return True
        except Exception:
            return False


def block_forward(sw, a, b, x, embed_tokens=None, head=False,
                  segments=None):
    """Run layers [a,b). x: (T,H) int64 residual, or None with
    embed_tokens. Returns residual (T,H) int64, or (next_token,
    logits_bytes) when head=True (greedy argmax of last position).

    segments (microbatch lane): list of per-sequence lengths
    summing to T. Rows of different sequences never attend to
    each other (block-diagonal causal mask) and RoPE positions
    restart per segment, so each segment's output rows are
    bit-identical to running that sequence alone -- the batch
    invariance the audit recompute relies on. With segments and
    head=True, returns (next_tokens list, logits_bytes) with one
    greedy token per segment (argmax of its last row)."""
    if embed_tokens is not None:
        x = sw.embed_row(embed_tokens)
    T = x.shape[0]
    if segments:
        segments = [int(s) for s in segments]
        if any(s <= 0 for s in segments) or sum(segments) != T:
            raise ValueError("segments must be positive, sum to T")
        if max(segments) > MAX_POS:
            raise ValueError(
                f"segment {max(segments)} exceeds RoPE {MAX_POS}")
        pos = np.concatenate([np.arange(s) for s in segments])
        seg_id = np.concatenate(
            [np.full(s, i) for i, s in enumerate(segments)])
        # allowed[i,j]: same segment and j <= i (causal in-segment)
        allowed = (seg_id[:, None] == seg_id[None, :]) & \
            (pos[None, :] <= pos[:, None])
        mask = np.where(allowed, 0, -10 ** 9).astype(np.int64)
    else:
        if T > MAX_POS:
            raise ValueError(f"T={T} exceeds RoPE table {MAX_POS}")
        pos = np.arange(T)
        mask = np.triu(np.full((T, T), -10 ** 9, dtype=np.int64), 1)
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
            scores = scores + mask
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
        if segments:
            ends = np.cumsum(segments) - 1
            return [int(np.argmax(logits[e])) for e in ends], \
                logits.astype("<i8").tobytes()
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


# ---- lossless wire compression: byte-plane split + entropy coding ----
# BloomBee-style: an int32 residual's little-endian byte planes have
# wildly different entropies (LSB ~8 bit/byte, MSB ~sign extension,
# <1 bit/byte). Splitting planes before entropy coding stops the
# random low bytes from polluting the compressible high bytes --
# plain brotli on the interleaved stream cannot separate them.
# brotli per plane = Huffman/ANS-class entropy coding + LZ within
# the plane. Transport-only: decode is byte-exact, hashes unchanged.
# Header: magic ALC1 | mode u8 | raw_len u32le | section lens u32le...
# Modes: 0 raw, 1 brotli(raw), 2 planes(raw), 3 planes(xor-delta over
# tokens), 4 planes(transposed by dim), 5 iface sections (bits 8/12:
# brotli(exponents) + planes(exact dims) + brotli(quantized rest)).
_COMP_MAGIC = b"ALC1"


def _brotli():
    try:
        import brotli
        return brotli
    except ImportError:
        return None


def plane_entropies(x):
    """Order-0 entropy (bit/byte) of each LE byte plane of int32 x."""
    a = np.ascontiguousarray(x, dtype="<i4").view(np.uint8).reshape(-1, 4)
    out = []
    for i in range(4):
        c = np.bincount(a[:, i], minlength=256).astype(np.float64)
        pr = c[c > 0] / c.sum()
        out.append(float(-(pr * np.log2(pr)).sum()))
    return out


def _planes_comp(arr_i32, brotli, quality):
    a = np.ascontiguousarray(arr_i32, dtype="<i4").view(np.uint8)
    a = a.reshape(-1, 4)
    parts = [brotli.compress(a[:, i].tobytes(), quality=quality)
             for i in range(4)]
    return parts


_BROTLI_DEC = None


def _brotli_decomp_capped(part, expected):
    """Decompress with a hard output cap: a hostile/corrupt frame
    must not expand beyond the exact section size the header
    implies (decompression-bomb guard). The python brotli binding
    has no output cap, so go through libbrotlidec with a fixed
    expected+1 buffer; fall back to length-check-after if the
    shared lib is unavailable."""
    global _BROTLI_DEC
    if _BROTLI_DEC is None:
        try:
            import ctypes
            lib = ctypes.CDLL("libbrotlidec.so.1")
            lib.BrotliDecoderDecompress.restype = ctypes.c_int
            _BROTLI_DEC = lib
        except OSError:
            _BROTLI_DEC = False
    if _BROTLI_DEC:
        import ctypes
        out = ctypes.create_string_buffer(expected + 1)
        out_len = ctypes.c_size_t(expected + 1)
        rc = _BROTLI_DEC.BrotliDecoderDecompress(
            len(part), part, ctypes.byref(out_len), out)
        if rc != 1 or out_len.value != expected:
            raise ValueError("compressed section size mismatch")
        return out.raw[:expected]
    brotli = _brotli()
    out = brotli.decompress(part)
    if len(out) != expected:
        raise ValueError("compressed section size mismatch")
    return out


def _planes_decomp(parts, count):
    a = np.empty((count, 4), dtype=np.uint8)
    for i, part in enumerate(parts):
        a[:, i] = np.frombuffer(
            _brotli_decomp_capped(part, count), dtype=np.uint8)
    return a.view("<i4").reshape(-1).astype(np.int64)


def iface_encode_comp(x, bits=32, quality=5, try_all=False):
    """Residual (T,H) -> compressed wire bytes (lossless).
    Default policy encodes ONE candidate (mode 2 for T==1, mode 4
    for T>1 -- chosen from measured boundary activations, see
    underlayer/impl-1-3.md) and falls back to raw if it does not
    shrink; try_all=True encodes every candidate and keeps the
    smallest (bench/offline use; encoder latency ~#candidates)."""
    brotli = _brotli()
    raw = iface_encode(x, bits)
    if brotli is None:
        return _COMP_MAGIC + bytes([0]) + struct.pack("<I", len(raw)) + raw
    T = x.shape[0]
    cands = []  # (mode, [section bytes])
    def add(mode):
        if mode == 1:
            cands.append((1, [brotli.compress(raw, quality=quality)]))
        elif mode == 2:
            cands.append((2, _planes_comp(x, brotli, quality)))
        elif mode == 3:
            d = x.copy()
            if T > 1:
                d[1:] = (x[1:].astype(np.int64)
                         ^ x[:-1].astype(np.int64))
            cands.append((3, _planes_comp(d, brotli, quality)))
        elif mode == 4:
            cands.append((4, _planes_comp(
                np.ascontiguousarray(x.T), brotli, quality)))
        elif mode == 5:
            rest_n = H - len(EXACT_DIMS)
            qsz = rest_n * (1 if bits == 8 else 2)
            head, exact_b, q_b = raw[:T], raw[T:T + T * 32], raw[T + T * 32:]
            assert len(q_b) == T * qsz
            exact = np.frombuffer(exact_b, dtype="<i4").astype(np.int64)
            parts = [brotli.compress(head, quality=quality)]
            parts += _planes_comp(exact, brotli, quality)
            parts.append(brotli.compress(q_b, quality=quality))
            cands.append((5, parts))
    if bits == 32:
        modes = [1, 2, 3, 4] if try_all else [2 if T == 1 else 4]
    else:
        # measured: T==1 section framing loses to plain brotli
        modes = [1, 5] if try_all else [1 if T == 1 else 5]
    for m in modes:
        add(m)
    def frame(mode, parts):
        hdr = _COMP_MAGIC + bytes([mode]) + struct.pack("<I", len(raw))
        hdr += b"".join(struct.pack("<I", len(p)) for p in parts)
        return hdr + b"".join(parts)
    best = min((frame(m, parts) for m, parts in cands), key=len)
    raw_frame = frame(0, [raw])
    return best if len(best) < len(raw_frame) else raw_frame


def iface_decode_comp(buf, T, bits=32):
    """Inverse of iface_encode_comp -> residual (T,H) int64, exact."""
    # Validate everything the peer controls before allocating:
    # magic, mode, T/bits consistency, raw_len, section lengths
    # summing exactly to the frame size.
    if len(buf) < 9 or buf[:4] != _COMP_MAGIC:
        raise ValueError("bad compression magic")
    if bits not in (8, 12, 32) or T <= 0:
        raise ValueError("bad T/bits for compressed frame")
    mode = buf[4]
    if mode not in (0, 1, 2, 3, 4, 5):
        raise ValueError(f"bad compression mode {mode}")
    raw_len = struct.unpack("<I", buf[5:9])[0]
    if raw_len != iface_bytes_per_token(bits) * T:
        raise ValueError("compressed frame raw_len mismatch")
    if (mode in (2, 3, 4) and bits != 32) or (mode == 5 and bits == 32):
        raise ValueError("compression mode/bits mismatch")
    nsec = {0: 1, 1: 1, 2: 4, 3: 4, 4: 4, 5: 6}[mode]
    if len(buf) < 9 + 4 * nsec:
        raise ValueError("truncated compression header")
    lens = [struct.unpack("<I", buf[9 + 4 * i:13 + 4 * i])[0]
            for i in range(nsec)]
    if 9 + 4 * nsec + sum(lens) != len(buf):
        raise ValueError("compressed frame length mismatch")
    if len(buf) > raw_len + 9 + 4 * nsec:
        raise ValueError("compressed frame larger than raw")
    off = 9 + 4 * nsec
    parts = []
    for ln in lens:
        parts.append(buf[off:off + ln])
        off += ln
    if mode == 0:
        return iface_decode(parts[0], T, bits)
    brotli = _brotli()
    if brotli is None:
        raise ValueError("brotli required to decode compressed frame")
    if mode == 1:
        return iface_decode(_brotli_decomp_capped(parts[0], raw_len),
                            T, bits)
    if mode in (2, 3, 4):
        flat = _planes_decomp(parts, T * H)
        if mode == 2:
            return flat.reshape(T, H)
        if mode == 4:
            return flat.reshape(H, T).T.copy()
        d = flat.reshape(T, H)
        x = np.empty_like(d)
        x[0] = d[0]
        for t in range(1, T):  # xor-delta inverse (int32 semantics)
            x[t] = (d[t].astype(np.int32)
                    ^ x[t - 1].astype(np.int32)).astype(np.int64)
        return x
    # mode 5: rebuild the exact iface payload, then decode it
    head = _brotli_decomp_capped(parts[0], T)
    exact = _planes_decomp(parts[1:5], T * len(EXACT_DIMS))
    q_b = _brotli_decomp_capped(parts[5], raw_len - T - T * 32)
    raw = head + exact.astype("<i4").tobytes() + q_b
    assert len(raw) == raw_len
    return iface_decode(raw, T, bits)


def comp_available():
    """True iff ALC1 frames can be encoded/decoded here (brotli)."""
    return _brotli() is not None


def comp_encode_raw(raw, T, bits=32, quality=5):
    """Canonical iface bytes -> ALC1 frame, byte-preserving.

    Transport wiring must use this, not iface_encode_comp(decode):
    for bits 8/12 decode->re-encode can pick a smaller exponent and
    change the canonical bytes the hash chain commits to. Here the
    frame sections are built from `raw` itself (mode 5 / mode 1),
    and comp_decode_raw returns `raw` exactly. bits=32 decode is
    identity, so the plane modes are safe there."""
    if bits not in (8, 12, 32) or T <= 0:
        raise ValueError("bad T/bits for compressed frame")
    if len(raw) != iface_bytes_per_token(bits) * T:
        raise ValueError("raw iface length mismatch")
    if bits == 32:
        return iface_encode_comp(iface_decode(raw, T, bits), bits,
                                 quality=quality)
    brotli = _brotli()
    def frame(mode, parts):
        hdr = _COMP_MAGIC + bytes([mode]) + struct.pack("<I", len(raw))
        hdr += b"".join(struct.pack("<I", len(x)) for x in parts)
        return hdr + b"".join(parts)
    if brotli is None:
        return frame(0, [raw])
    if T == 1:
        cand = frame(1, [brotli.compress(raw, quality=quality)])
    else:
        head, exact_b, q_b = raw[:T], raw[T:T + T * 32], raw[T + T * 32:]
        exact = np.frombuffer(exact_b, dtype="<i4").astype(np.int64)
        parts = [brotli.compress(head, quality=quality)]
        parts += _planes_comp(exact, brotli, quality)
        parts.append(brotli.compress(q_b, quality=quality))
        cand = frame(5, parts)
    raw_frame = frame(0, [raw])
    return cand if len(cand) < len(raw_frame) else raw_frame


def comp_decode_raw(buf, T, bits=32):
    """ALC1 frame -> canonical iface bytes exactly (inverse of
    comp_encode_raw; also accepts every iface_encode_comp frame).
    Same validation as iface_decode_comp."""
    x = iface_decode_comp(buf, T, bits)
    if bits == 32:
        return iface_encode(x, bits)
    # bits 8/12: rebuild raw from sections, never re-quantize
    mode = buf[4]
    nsec = {0: 1, 1: 1, 5: 6}[mode]
    lens = [struct.unpack("<I", buf[9 + 4 * i:13 + 4 * i])[0]
            for i in range(nsec)]
    off = 9 + 4 * nsec
    parts = []
    for ln in lens:
        parts.append(buf[off:off + ln]); off += ln
    if mode == 0:
        return parts[0]
    if mode == 1:
        return _brotli_decomp_capped(
            parts[0], iface_bytes_per_token(bits) * T)
    head = _brotli_decomp_capped(parts[0], T)
    exact = _planes_decomp(parts[1:5], T * len(EXACT_DIMS))
    q_b = _brotli_decomp_capped(
        parts[5], iface_bytes_per_token(bits) * T - T - T * 32)
    return head + exact.astype("<i4").tobytes() + q_b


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


def reference_generate(sw, tokens, n_new, blocks=None, bits=32,
                       comp=False):
    """In-process reference: greedy generation through block ranges.
    Returns (all_tokens, per-step hash chain heads). comp=True puts
    iface_encode_comp frames on the (simulated) wire between blocks;
    hashes are over the canonical decoded iface bytes either way, so
    heads are identical with and without compression -- compression
    is transport-only and cannot fork verification."""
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
                wire = iface_encode_comp(x, bits) if comp else inp
                x_in = (iface_decode_comp(wire, len(toks), bits) if comp
                        else iface_decode(inp, len(toks), bits))
                nxt, logits_b = block_forward(sw, a, b, x_in, head=True)
                prev = block_hash(
                    prev, bi, inp, struct.pack("<q", nxt)
                    + bytes.fromhex(sha256_hex(logits_b)))
                break
            else:
                wire = iface_encode_comp(x, bits) if comp else inp
                x_in = (iface_decode_comp(wire, len(toks), bits) if comp
                        else iface_decode(inp, len(toks), bits))
                x = block_forward(sw, a, b, x_in)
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
            "precision_tiers": {
                "16": "int16 weights, per-matrix FW, bf16 embedding (v3)",
                "8": "int8 weights, per-row FW, per-row int8 embedding; "
                     "activations int32 2^16 unchanged",
            },
            "wire_compression": "optional ALC1 byte-plane+brotli frame "
                                "(iface_encode_comp); lossless, hashes "
                                "over canonical decoded iface bytes",
            "interface_bytes_per_token": {
                str(b): iface_bytes_per_token(b) for b in (32, 12, 8)},
            "input_hash": "sha256 of wire input bytes",
            "output_hash_chain": "H_i=sha256(H_{i-1}|block_id|"
                                 "sha256(input)|output_wire_bytes)",
            "verify": "recompute block, compare hash; 1-bit diff fails",
        },
    }
