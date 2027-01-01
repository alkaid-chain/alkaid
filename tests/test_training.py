"""Training-tenant MVP: honest miners pass audit, every cheat is caught,
loss decreases, sparse comm << DDP comm. All integer/deterministic."""
import hashlib
import sys

import numpy as np

sys.path.insert(0, ".")

from cin import training as T


def _setup():
    w_true = T.true_weights()
    w = np.zeros(T.DIM, dtype=np.int32)
    ef = np.zeros(T.DIM, dtype=np.int32)
    commitment, blob, new_ef = T.miner_round(
        w, data_seed=1000, steps=50, ef_state=ef, w_true=w_true)
    return w_true, w, ef, commitment, blob, new_ef


def test_honest_miner_passes_audit():
    w_true, w, ef, commitment, blob, _ = _setup()
    ok, reason = T.audit(commitment, blob, w, ef, w_true)
    assert ok, reason


def test_cheat_flip_one_bit_in_blob():
    w_true, w, ef, commitment, blob, _ = _setup()
    bad = bytearray(blob)
    bad[-1] ^= 0x01
    ok, _ = T.audit(commitment, bytes(bad), w, ef, w_true)
    assert not ok
    # even if the cheater also fixes the committed hash, recompute catches it
    commitment2 = dict(commitment)
    commitment2["blob_hash"] = hashlib.sha256(bytes(bad)).hexdigest()
    ok, _ = T.audit(commitment2, bytes(bad), w, ef, w_true)
    assert not ok


def test_cheat_forged_trajectory():
    w_true, w, ef, commitment, blob, _ = _setup()
    forged = dict(commitment)
    forged["checkpoints"] = ["0" * 64] * len(commitment["checkpoints"])
    ok, _ = T.audit(forged, blob, w, ef, w_true)
    assert not ok


def test_cheat_skipped_inner_steps():
    # miner actually ran 10 steps but commits to 50
    w_true = T.true_weights()
    w = np.zeros(T.DIM, dtype=np.int32)
    ef = np.zeros(T.DIM, dtype=np.int32)
    commitment, blob, _ = T.miner_round(
        w, data_seed=1000, steps=10, ef_state=ef, w_true=w_true)
    commitment["inner_steps"] = 50
    ok, _ = T.audit(commitment, blob, w, ef, w_true)
    assert not ok


def test_cheat_wrong_data_seed():
    w_true, w, ef, commitment, blob, _ = _setup()
    commitment2 = dict(commitment)
    commitment2["data_seed"] = 424242
    ok, _ = T.audit(commitment2, blob, w, ef, w_true)
    assert not ok


def test_cheat_wrong_ef_state():
    w_true, w, ef, commitment, blob, _ = _setup()
    bad_ef = ef.copy()
    bad_ef[0] += 1
    ok, _ = T.audit(commitment, blob, w, bad_ef, w_true)
    assert not ok


def test_compressor_deterministic_and_roundtrip():
    rng = np.random.RandomState(0)
    pseudo = rng.randint(-100000, 100000, size=T.DIM).astype(np.int32)
    ef = np.zeros(T.DIM, dtype=np.int32)
    for bits in (8, 2):
        blob1, ef1, dec1 = T.compress(pseudo, ef, density=0.1, bits=bits)
        blob2, ef2, dec2 = T.compress(pseudo, ef, density=0.1, bits=bits)
        assert blob1 == blob2
        assert np.array_equal(ef1, ef2)
        assert np.array_equal(T.decompress(blob1), dec1)
        # error feedback accounts for everything not transmitted
        assert np.array_equal(dec1.astype(np.int64) + ef1.astype(np.int64),
                              pseudo.astype(np.int64))


def test_demo_loss_decreases_and_comm():
    r = T.run_demo(rounds=20, inner_steps=50, density=0.1, bits=8)
    assert r["audits_ok"] == 3 * 20
    assert r["losses"][-1] < r["losses"][0] / 10
    c = r["comm_bytes"]
    assert c["sparse"] < c["diloco"] < c["ddp"]
    assert c["ddp"] // c["sparse"] > 100


def test_demo_uncompressed_diloco_converges_faster():
    r = T.run_demo(rounds=20, inner_steps=50, density=1.0, bits=8)
    assert r["losses"][-1] < 0.01
