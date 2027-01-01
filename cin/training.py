"""Alkaid training-tenant MVP: deterministic integer DiLoCo-style training.

Spec (all arithmetic integer, bit-exact across machines):
- Parameters / pseudo-gradients / error-feedback state: int32 fixed point,
  scale S = 2**12 (value = int / S). Activations/data likewise int32.
- Inner optimizer: SGD + momentum, rational coefficients (lr = 1/2,
  momentum = 9/10), truncation-toward-zero division everywhere (defined,
  not floor, so sign-symmetric).
- DiLoCo outer: pseudo-gradient = start - end (descent amount), mean over
  miners by truncating division, Nesterov velocity in fixed point.
- Deterministic compressor (SparseLoCo-style): error feedback added first,
  top-k by |value| with tie-break = smaller index wins, selected values
  quantized to int8 or 2-bit codes with a power-of-two scale derived from
  max|selected| (scale exponent committed in the byte stream). Rounding is
  half-away-from-zero. No randomness anywhere: random quantization is banned
  by the spec (see underlayer/TRAINING-COMM-PAPERS.md).
- Commitment: SHA256 over start weights, data seed, inner steps, trajectory
  checkpoint hashes, pre-round error-feedback state, and the compressed
  pseudo-gradient bytes. Audit = recompute inner steps + compressor from the
  commitment inputs and compare bytes/hash. The verification object is the
  compressed pseudo-gradient, exactly as the literature report prescribes.

Demo task: linear regression (adapter-shaped: one trainable matrix flattened),
synthetic deterministic data per miner seed. This is an MVP of the
training/verification loop, not a real-model backward spec.
"""
import hashlib
import struct

import numpy as np

S = 1 << 12            # fixed-point scale 2**12
DIM = 128              # trainable parameters in the demo
BATCH = 32
INNER_LR_NUM, INNER_LR_DEN = 1, 32     # 1/32 (momentum amplifies ~10x)
MOM_NUM, MOM_DEN = 9, 10               # 0.9
OUTER_MU_NUM, OUTER_MU_DEN = 9, 10     # Nesterov mu 0.9
CHECKPOINT_EVERY = 10


def _trunc_div(a, den):
    """Integer division truncating toward zero (sign-symmetric, defined)."""
    a = np.asarray(a, dtype=np.int64)
    q = np.abs(a) // den
    return np.where(a < 0, -q, q)


def _round_half_away(num, den):
    """round(num/den), halves away from zero. den > 0."""
    num = np.asarray(num, dtype=np.int64)
    q = (np.abs(num) + den // 2) // den
    return np.where(num < 0, -q, q)


def hash_int32(arr):
    return hashlib.sha256(np.asarray(arr, dtype="<i4").tobytes()).hexdigest()


def true_weights(task_seed=7, dim=DIM):
    rng = np.random.RandomState(task_seed)
    return rng.randint(-S, S + 1, size=dim).astype(np.int32)


def make_batch(data_seed, step, w_true, batch=BATCH):
    """Deterministic batch: same (seed, step) -> same bytes on any machine."""
    rng = np.random.RandomState((data_seed * 1000003 + step) % (2 ** 31))
    x = rng.randint(-S, S + 1, size=(batch, len(w_true))).astype(np.int64)
    # y = x.w / S  (fixed point), plus small deterministic noise
    y = _trunc_div(x @ w_true.astype(np.int64), S)
    y = y + rng.randint(-S // 64, S // 64 + 1, size=batch)
    return x, y


def gradient(w, x, y):
    """MSE gradient, integer: g = 2 * X^T (Xw/S - y) / (batch * S)."""
    pred = _trunc_div(x @ w.astype(np.int64), S)
    resid = pred - y
    g = _trunc_div(2 * (x.T @ resid), len(y) * S)
    return g.astype(np.int64)


def inner_train(w_start, data_seed, steps, w_true):
    """H inner SGD+momentum steps. Returns (w_end, checkpoint_hashes)."""
    w = w_start.astype(np.int64).copy()
    vel = np.zeros_like(w)
    checkpoints = []
    for step in range(steps):
        x, y = make_batch(data_seed, step, w_true)
        g = gradient(w, x, y)
        vel = _trunc_div(MOM_NUM * vel, MOM_DEN) + g
        w = w - _trunc_div(INNER_LR_NUM * vel, INNER_LR_DEN)
        if (step + 1) % CHECKPOINT_EVERY == 0 or step == steps - 1:
            checkpoints.append(hash_int32(w.astype(np.int32)))
    return w.astype(np.int32), checkpoints


# ---------------------------------------------------------------- compressor
def compress(pseudo, ef_state, density=0.1, bits=8):
    """Deterministic top-k + power-of-two quantization + error feedback.

    Returns (blob_bytes, new_ef_state, decompressed_int32).
    Blob: header <I I b b (n, k, scale_exp, bits), k uint32 indices,
    then codes (int8, or 2-bit packed 4-per-byte).
    """
    pseudo = np.asarray(pseudo, dtype=np.int64)
    ef_state = np.asarray(ef_state, dtype=np.int64)
    total = pseudo + ef_state
    n = len(total)
    k = max(1, int(round(n * density)))
    # top-k by |value|, tie-break smaller index: lexsort keys (index, -|v|)
    order = np.lexsort((np.arange(n), -np.abs(total)))
    idx = np.sort(order[:k])
    sel = total[idx]
    max_code = (1 << (bits - 1)) - 1 if bits == 8 else 1  # 2-bit: codes -1..1 used +0
    peak = int(np.max(np.abs(sel))) if k else 0
    # scale = 2**scale_exp such that peak/scale <= max_code, minimal exp
    scale_exp = 0
    while peak > (max_code << scale_exp):
        scale_exp += 1
    codes = _round_half_away(sel, 1 << scale_exp)
    codes = np.clip(codes, -max_code - (1 if bits == 8 else 0), max_code)
    decomp = np.zeros(n, dtype=np.int64)
    decomp[idx] = codes << scale_exp
    new_ef = (total - decomp).astype(np.int32)
    header = struct.pack("<IIbb", n, k, scale_exp, bits)
    if bits == 8:
        code_bytes = codes.astype("<i1").tobytes()
    else:  # 2-bit: store code+1 in 2 bits, 4 per byte, low-first
        vals = (codes + 1).astype(np.uint8)
        pad = (-len(vals)) % 4
        vals = np.concatenate([vals, np.zeros(pad, dtype=np.uint8)])
        packed = (vals[0::4] | (vals[1::4] << 2) | (vals[2::4] << 4)
                  | (vals[3::4] << 6))
        code_bytes = packed.astype(np.uint8).tobytes()
    blob = header + idx.astype("<u4").tobytes() + code_bytes
    return blob, new_ef, decomp.astype(np.int32)


def decompress(blob):
    n, k, scale_exp, bits = struct.unpack("<IIbb", blob[:10])
    idx = np.frombuffer(blob[10:10 + 4 * k], dtype="<u4").astype(np.int64)
    rest = blob[10 + 4 * k:]
    if bits == 8:
        codes = np.frombuffer(rest[:k], dtype="<i1").astype(np.int64)
    else:
        packed = np.frombuffer(rest, dtype=np.uint8).astype(np.int64)
        vals = np.empty(len(packed) * 4, dtype=np.int64)
        vals[0::4] = packed & 3
        vals[1::4] = (packed >> 2) & 3
        vals[2::4] = (packed >> 4) & 3
        vals[3::4] = (packed >> 6) & 3
        codes = vals[:k] - 1
    out = np.zeros(n, dtype=np.int64)
    out[idx] = codes << scale_exp
    return out.astype(np.int32)


# ------------------------------------------------------------------- round
def miner_round(w_start, data_seed, steps, ef_state, w_true,
                density=0.1, bits=8):
    """One DiLoCo round for one miner. Returns (commitment, blob, new_ef)."""
    w_end, checkpoints = inner_train(w_start, data_seed, steps, w_true)
    pseudo = (w_start.astype(np.int64) - w_end.astype(np.int64)).astype(np.int32)
    blob, new_ef, _ = compress(pseudo, ef_state, density=density, bits=bits)
    commitment = {
        "start_hash": hash_int32(w_start),
        "data_seed": int(data_seed),
        "inner_steps": int(steps),
        "checkpoints": checkpoints,
        "ef_hash": hash_int32(ef_state),
        "blob_hash": hashlib.sha256(blob).hexdigest(),
        "density": density,
        "bits": bits,
    }
    return commitment, blob, new_ef


def audit(commitment, blob, w_start, ef_state, w_true):
    """Recompute inner steps + compressor; compare. Returns (ok, reason)."""
    if hash_int32(w_start) != commitment["start_hash"]:
        return False, "start weights hash mismatch"
    if hash_int32(ef_state) != commitment["ef_hash"]:
        return False, "error-feedback state hash mismatch"
    if hashlib.sha256(blob).hexdigest() != commitment["blob_hash"]:
        return False, "compressed pseudo-gradient hash mismatch"
    w_end, checkpoints = inner_train(
        w_start, commitment["data_seed"], commitment["inner_steps"], w_true)
    if checkpoints != commitment["checkpoints"]:
        return False, "trajectory checkpoint mismatch"
    pseudo = (w_start.astype(np.int64) - w_end.astype(np.int64)).astype(np.int32)
    blob2, _, _ = compress(pseudo, ef_state, density=commitment["density"],
                           bits=commitment["bits"])
    if blob2 != blob:
        return False, "recomputed compressed pseudo-gradient differs"
    return True, "ok"


def outer_step(w, velocity, blobs, use_momentum=True):
    """Aggregate decompressed pseudo-gradients, outer update (lr = 1/2).

    Uncompressed DiLoCo: Nesterov outer momentum. Compressed (SparseLoCo)
    mode: error feedback replaces outer momentum -- using both double-counts
    the residual and diverges (measured; matches SparseLoCo's design).
    """
    agg = np.zeros(len(w), dtype=np.int64)
    for blob in blobs:
        agg += decompress(blob).astype(np.int64)
    agg = _trunc_div(agg, len(blobs))
    if use_momentum:
        velocity = _trunc_div(OUTER_MU_NUM * velocity, OUTER_MU_DEN) + agg
        step = agg + _trunc_div(OUTER_MU_NUM * velocity, OUTER_MU_DEN)
    else:
        step = agg
    w_new = w.astype(np.int64) - _trunc_div(step, 2)
    return w_new.astype(np.int32), velocity


def eval_loss(w, w_true, seed=999, batches=8):
    """Float MSE for reporting only (not part of the spec)."""
    tot = 0.0
    for b in range(batches):
        x, y = make_batch(seed, b, w_true)
        pred = (x @ w.astype(np.int64)) / S
        tot += float(np.mean(((pred - y) / S) ** 2))
    return tot / batches


def run_demo(miners=3, rounds=20, inner_steps=50, density=0.1, bits=8):
    w_true = true_weights()
    w = np.zeros(DIM, dtype=np.int32)
    velocity = np.zeros(DIM, dtype=np.int64)
    ef = [np.zeros(DIM, dtype=np.int32) for _ in range(miners)]
    losses = [eval_loss(w, w_true)]
    comm = {"ddp": 0, "diloco": 0, "sparse": 0}
    audits_ok = 0
    for r in range(rounds):
        blobs = []
        for m in range(miners):
            ef_before = ef[m]
            commitment, blob, ef[m] = miner_round(
                w, data_seed=1000 + m, steps=inner_steps, ef_state=ef_before,
                w_true=w_true, density=density, bits=bits)
            ok, reason = audit(commitment, blob, w, ef_before, w_true)
            assert ok, reason
            audits_ok += 1
            blobs.append(blob)
            comm["sparse"] += len(blob)
            comm["diloco"] += DIM * 4
            comm["ddp"] += DIM * 4 * inner_steps
        w, velocity = outer_step(w, velocity, blobs,
                                 use_momentum=(density >= 1.0 and bits == 8))
        losses.append(eval_loss(w, w_true))
    return {"losses": losses, "comm_bytes": comm, "w": w, "w_true": w_true,
            "audits_ok": audits_ok}


if __name__ == "__main__":
    for bits, density in [(8, 1.0), (8, 0.1), (2, 0.1)]:
        r = run_demo(bits=bits, density=density)
        print(f"bits={bits} density={density} loss {r['losses'][0]:.4f} -> "
              f"{r['losses'][-1]:.6f} comm={r['comm_bytes']}")
    r = run_demo()
    print("loss curve:", [round(x, 4) for x in r["losses"]])
