#!/usr/bin/env python3
"""Integer-exact shard spec (the protocol definition).

Everything is integer arithmetic with defined rounding; the same input always
produces bit-identical output on any implementation.

- Activations / residual: int32 fixed point, scale 2^FA (FA=12).
- Weights: int16, per-matrix power-of-two scale 2^-FW (FW in spec, hashed).
- Matmul: exact integer accumulation. Implemented here via float64 BLAS after
  asserting the accumulation bound < 2^52 (float64 integers are exact below
  2^53, so the result is the exact integer sum regardless of order), or via
  int64 / Python big-int for cross-checks. Output requantized by
  round-half-away-from-zero shift.
- RMSNorm: integer sumsq, integer sqrt, integer division (round half away).
- SiLU / exp / RoPE cos-sin: integer lookup tables (part of spec, hashed),
  linear interpolation in integers for SiLU.
- Softmax: exp LUT, integer division.
- Interface projection (optional): integerized basis U (int16, scale 2^-14),
  per-boundary mean mu (int32 FA), z transmitted as int16 with per-component
  power-of-two exponent.
"""
import hashlib, json, math
import numpy as np
from common import *

FA = 16
ONE = 1 << FA

def rshift_round(acc, s):
    """round half away from zero: acc / 2^s, acc int64 array or scalar."""
    s_arr = np.asarray(s)
    half = np.where(s_arr > 0, 1 << np.maximum(s_arr - 1, 0), 0)
    return np.where(acc >= 0, (acc + half) >> s_arr, -((-acc + half) >> s_arr))

def quant_weight(w):
    """fp32 matrix -> (int16, FW) with |w_int| <= 32767, max resolution."""
    m = float(np.abs(w).max())
    FW = 14
    while m * (1 << FW) > 32767:
        FW -= 1
    while m * (1 << (FW + 1)) <= 32767:
        FW += 1
    wi = np.empty(w.shape, dtype=np.int16)
    step = max(1, int(2e7 // max(w.shape[-1], 1))) if w.ndim == 2 else w.shape[0]
    for i in range(0, w.shape[0], step):
        wi[i:i+step] = np.round(w[i:i+step].astype(np.float64) * (1 << FW)).clip(-32767, 32767)
    return wi, FW

def exact_matmul(x_int, w_int):
    """x (T,in) int64, w (out,in) int16 -> acc (T,out) int64 exact.
    Uses float64 BLAS with a proven bound; falls back to chunked int64."""
    row1 = 0
    _step = max(1, int(2e7 // max(w_int.shape[1], 1)))
    for _i in range(0, w_int.shape[0], _step):
        row1 = max(row1, int(np.abs(w_int[_i:_i+_step].astype(np.int32)).sum(axis=1).max(initial=0)))
    bound = float(np.abs(x_int).max(initial=0)) * float(row1)
    if bound < 2**52:
        xf = x_int.astype(np.float64)
        acc = np.empty((x_int.shape[0], w_int.shape[0]), dtype=np.int64)
        step = max(1, int(2e7 // max(w_int.shape[1], 1)))
        for i in range(0, w_int.shape[0], step):
            acc[:, i:i+step] = np.rint(xf @ w_int[i:i+step].astype(np.float64).T)
        return acc, bound
    # chunk columns so each partial sum is exact, accumulate in int64
    acc = np.zeros((x_int.shape[0], w_int.shape[0]), dtype=np.int64)
    step = 128
    for i in range(0, x_int.shape[1], step):
        acc += x_int[:, i:i+step] @ w_int[:, i:i+step].astype(np.int64).T
    return acc, bound

def lin(x_int, w_int, FW):
    acc, bound = exact_matmul(x_int, w_int)
    return rshift_round(acc, FW).astype(np.int64), bound

# ---- LUTs (spec constants) ----
def _silu_table():
    # input range [-16,16], step 1/256, output FA fixed point
    xs = np.arange(-4096, 4097) / 256.0
    return np.round(xs / (1 + np.exp(-xs)) * ONE).astype(np.int64)
SILU_TAB = _silu_table()          # 8193 entries, index = clip(x,-16,16)*256+4096
def _exp_table():
    # input diff range [-16,0], step 1/256, output scale 2^12
    xs = np.arange(-4096, 1) / 256.0
    return np.round(np.exp(xs) * ONE).astype(np.int64)
EXP_TAB = _exp_table()
def rope_tables(max_pos=512):
    inv = 1.0 / (5000000.0 ** (np.arange(0, HD, 2) / HD))
    ang = np.arange(max_pos)[:, None] * inv[None, :]
    cos = np.concatenate([np.cos(ang)] * 2, axis=-1)
    sin = np.concatenate([np.sin(ang)] * 2, axis=-1)
    return (np.round(cos * (1 << 14)).astype(np.int64),
            np.round(sin * (1 << 14)).astype(np.int64))
ROPE_COS, ROPE_SIN = rope_tables()

def silu_int(g):
    """g int64 FA -> silu(g) FA, LUT + integer linear interpolation."""
    gc = np.clip(g, -16 * ONE, 16 * ONE)
    # outside table: silu(g)=g for g>=16 (err<2e-6 rel), 0 for g<=-16; exact spec
    pos = gc + 16 * ONE                 # 0..32*ONE
    sh = FA - 8                         # LUT step 1/256
    idx = pos >> sh
    frac = pos & ((1 << sh) - 1)
    idx = np.minimum(idx, 8191)
    a, b = SILU_TAB[idx], SILU_TAB[idx + 1]
    out = a + rshift_round((b - a) * frac, sh)
    return np.where(g >= 16 * ONE, g, np.where(g <= -16 * ONE, 0, out))

def rmsnorm_int(x, lnw_int, FW_ln):
    """x (T,H) int64 FA; ln weight int16 scale 2^-FW_ln. Exact integer math
    (Python big-int per element; T*H small). h_int = round(x*lnw*2^(FA-FW)/rms_i)
    with rms_i = isqrt(mean(x^2)+eps), all scales FA."""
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
                num <<= sh; den = rms_i
            else:
                den = rms_i << (-sh)
            out[t, i] = (num + den // 2) // den if num >= 0 else -((-num + den // 2) // den)
    return out

def rope_int(x, pos):
    """x (T,heads,HD) int64 FA."""
    cos = ROPE_COS[pos][:, None, :]; sin = ROPE_SIN[pos][:, None, :]
    rot = np.concatenate([-x[..., HD//2:], x[..., :HD//2]], axis=-1)
    return rshift_round(x * cos + rot * sin, 14)

def softmax_int(scores):
    """scores (T,T) int64 FA, causal mask already applied as very negative.
    Returns probs int64 scale 2^FA."""
    mx = scores.max(axis=-1, keepdims=True)
    d = np.clip(scores - mx, -16 * ONE, 0)
    e = EXP_TAB[(d >> (FA - 8)) + 4096]
    s = e.sum(axis=-1, keepdims=True)
    return (e * ONE + s // 2) // s

class IntWeights:
    """Quantized full model, loaded layer by layer on demand, FW registry."""
    def __init__(self):
        self.fw = {}
        self._cache = {}
    def layer(self, li):
        if li in self._cache:
            return self._cache[li]
        raw = raw_layer(li); out = {}
        for k, w in raw.items():
            wi, FW = quant_weight(w)
            out[k] = wi; self.fw[f'L{li}.{k}'] = FW
        for k in [k for k in self._cache if k != 'lm']:
            del self._cache[k]
        self._cache[li] = out
        return out
    def embed_row(self, tokens):
        e = HDR['model.embed_tokens.weight']; s, t = e['data_offsets']
        u = np.frombuffer(MM, dtype=np.uint16, count=(t - s) // 2, offset=BASE + s)
        rows = u.reshape(e['shape'])[tokens]
        w = (rows.astype(np.uint32) << 16).view(np.float32)
        return np.round(w.astype(np.float64) * ONE).astype(np.int64)
    def lm_head(self):
        if 'lm' not in self._cache:
            wi, FW = quant_weight(W('lm_head.weight'))
            self._cache['lm'] = wi; self.fw['lm'] = FW
        return self._cache['lm']
    def final_norm(self):
        wi, FW = quant_weight(W('model.norm.weight'))
        self.fw['fn'] = FW
        return wi

def spec_hash(iw):
    h = hashlib.sha256()
    h.update(json.dumps({'FA': FA, 'fw': iw.fw}, sort_keys=True).encode())
    h.update(SILU_TAB.astype('<i8').tobytes()); h.update(EXP_TAB.astype('<i8').tobytes())
    h.update(ROPE_COS.astype('<i8').tobytes()); h.update(ROPE_SIN.astype('<i8').tobytes())
    return h.hexdigest()

def int_forward(tokens, iw, iface=None, collect_blocks=False):
    """Full integer forward. iface: dict(U_int int16 (H,r), mu_int (48,H) int64,
    z_shift (r,) int) or None. Returns logits_int (T,vocab) FA int64,
    optionally block records [(block_id, input_bytes, output_int32)] for hash chain."""
    T = len(tokens); pos = np.arange(T)
    x = iw.embed_row(tokens)
    blocks = []
    max_bound = [0.0]
    def L(xin, w, name, li):
        y, b = lin(xin, w, iw.fw[f'L{li}.{name}'])
        max_bound[0] = max(max_bound[0], b)
        return y
    def boundary(x, bi):
        if collect_blocks:
            blocks.append((bi, x.astype('<i4').tobytes()))
        if iface is not None and iface.get('type') == 'quant8' and bi % 2 == 1:
            # exact outlier dims (int32) + rest int8 with per-token power-of-two
            # scale exponent (1 byte). Deterministic integer spec.
            exact = iface['exact_dims']
            rest_mask = np.ones(H, bool); rest_mask[exact] = False
            rest = x[:, rest_mask]
            mx = np.abs(rest).max(axis=1)
            qmax = (1 << (iface.get('bits', 8) - 1)) - 1
            e = np.maximum(0, np.ceil(np.log2(np.maximum(mx, 1) / qmax))).astype(np.int64)
            q = rshift_round(rest, e[:, None])
            assert np.abs(q).max() <= qmax
            x = x.copy(); x[:, rest_mask] = q << e[:, None]
            return x
        if iface is not None and iface.get('type') != 'quant8':
            U, mu, zs = iface['U_int'], iface['mu_int'][bi], iface['z_shift']
            z_acc, _ = exact_matmul(x - mu[None, :], U.T.copy())  # (T,r) scale FA+14
            z = rshift_round(z_acc, 14)                            # FA
            z16 = rshift_round(z, zs[None, :])                     # transmitted int16
            assert np.abs(z16).max() <= 32767, f'z overflow {np.abs(z16).max()}'
            z_rec = z16 << zs[None, :]
            rec_acc, _ = exact_matmul(z_rec, U)                    # (T,H) scale FA+14
            x = mu[None, :] + rshift_round(rec_acc, 14)
        return x
    for li in range(LAYERS):
        w = iw.layer(li)
        h = rmsnorm_int(x, w['ln1'], iw.fw[f'L{li}.ln1'])
        q = rope_int(L(h, w['q'], 'q', li).reshape(T, NQ, HD), pos)
        kk = rope_int(L(h, w['k'], 'k', li).reshape(T, NKV, HD), pos)
        v = L(h, w['v'], 'v', li).reshape(T, NKV, HD)
        att = np.empty((T, NQ, HD), dtype=np.int64)
        for i in range(NQ):
            acc, _ = exact_matmul(q[:, i], kk[:, i // GROUP])      # scale 2FA
            scores = rshift_round(acc, FA)                          # FA
            scores = rshift_round(scores * 46341, 19)               # /sqrt(128)
            scores = scores + np.triu(np.full((T, T), -10**9, dtype=np.int64), 1)
            p = softmax_int(scores)                                 # scale FA
            att[:, i] = rshift_round(p @ v[:, i // GROUP], FA)
        x = boundary(x + L(att.reshape(T, NQ * HD), w['o'], 'o', li), 2 * li)
        h2 = rmsnorm_int(x, w['ln2'], iw.fw[f'L{li}.ln2'])
        gate = L(h2, w['gate'], 'gate', li)
        up = L(h2, w['up'], 'up', li)
        act = rshift_round(silu_int(gate) * up, FA)
        x = boundary(x + L(act, w['down'], 'down', li), 2 * li + 1)
        assert np.abs(x).max() < 2**31, 'residual int32 overflow'
    xf = rmsnorm_int(x, iw.final_norm(), iw.fw['fn'])
    lm = iw.lm_head()
    logits_acc, b = exact_matmul(xf, lm)
    max_bound[0] = max(max_bound[0], b)
    logits = rshift_round(logits_acc, iw.fw['lm'])
    if collect_blocks:
        return logits, blocks, max_bound[0]
    return logits, max_bound[0]
