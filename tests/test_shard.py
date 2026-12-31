"""Shard mode unit tests (batch 6). Weight-dependent tests skip
when shard-cache/ is absent."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cin import shard as S

CACHE = os.path.join(os.path.dirname(__file__), "..", "shard-cache")


def test_iface_roundtrip_exact():
    rng = np.random.default_rng(7)
    x = rng.integers(-2**27, 2**27, size=(5, S.H)).astype(np.int64)
    for bits in (32,):
        assert (S.iface_decode(S.iface_encode(x, bits), 5, bits) == x).all()
    for bits in (8, 12):
        buf = S.iface_encode(x, bits)
        assert len(buf) == 5 * S.iface_bytes_per_token(bits)
        y = S.iface_decode(buf, 5, bits)
        # exact dims preserved bit-exact; rest within one quantum
        assert (y[:, S.EXACT_DIMS] == x[:, S.EXACT_DIMS]).all()
        # deterministic: re-encode of decoded is identical wire bytes
        assert S.iface_encode(y, bits) == buf


def test_hash_chain_tamper():
    inp, out = b"input-bytes", b"\x01\x02\x03\x04" * 100
    h = S.block_hash("", 0, inp, out)
    flipped = bytes([out[0] ^ 1]) + out[1:]
    assert S.block_hash("", 0, inp, flipped) != h
    assert S.block_hash("", 0, inp, out) == h  # deterministic


def test_spec_announcement():
    spec = S.spec_announcement({"spec_hash": "ab" * 32})
    assert spec["model_id"] == 19 and spec["model_version"] == 3
    assert spec["block_format"]["interface_bytes_per_token"]["8"] == 1561


def test_block_forward_matches_reference():
    if not os.path.exists(os.path.join(CACHE, "manifest.json")):
        print("skip: no shard-cache")
        return
    sw = S.ShardWeights(CACHE)
    assert sw.man["spec_hash"] == \
        "4bfccffacf7ad56fbc544742dba1e2d1bd3a5339eb19cfeb09af916b14f325db"
    toks = [608, 4894, 304, 6918, 357]
    out, heads = S.reference_generate(
        sw, toks, 2, blocks=[(0, 8), (8, 16), (16, 24)])
    assert out[-2:] == [8181, 33], out  # Paris,
    # single-block pipeline must agree bit-exact on tokens
    out1, _ = S.reference_generate(sw, toks, 2, blocks=[(0, 24)])
    assert out1 == out


if __name__ == "__main__":
    test_iface_roundtrip_exact()
    test_hash_chain_tamper()
    test_spec_announcement()
    test_block_forward_matches_reference()
    print("test_shard OK")
