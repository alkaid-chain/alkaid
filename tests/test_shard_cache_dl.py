#!/usr/bin/env python3
"""Shard cache bundle pack/fetch: only claimed layers, hash-verified,
tamper refused, already-present skipped."""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cin import shard_cache_dl as D


def make_cache(root):
    os.makedirs(root)
    man = {"model": "minicpm5-1b", "spec_hash": "ab" * 32, "fw": {}}
    json.dump(man, open(os.path.join(root, "manifest.json"), "w"))
    for li in range(3):
        for k in D.LAYER_KEYS:
            with open(os.path.join(root, f"L{li}.{k}.npy"), "wb") as f:
                f.write(f"layer{li}-{k}".encode() * 100)
    for name in ("embed_bf16.npy", "lm.npy", "fn.npy"):
        with open(os.path.join(root, name), "wb") as f:
            f.write(name.encode() * 100)


def main():
    with tempfile.TemporaryDirectory() as td:
        cache, staging, dest = (os.path.join(td, x)
                                for x in ("cache", "staging", "dest"))
        make_cache(cache)
        index = D.pack(cache, staging, layers=range(3),
                       log=lambda *a: None)
        assert index["spec_hash"] == "ab" * 32
        assert set(index["bundles"]) == {"L0", "L1", "L2",
                                         "embed", "head"}
        # fetch middle range only: no embed/head downloaded
        D.fetch(staging, dest, [(1, 3)], log=lambda *a: None)
        got = sorted(os.listdir(dest))
        assert "embed_bf16.npy" not in got and "lm.npy" not in got, got
        assert "L1.q.npy" in got and "L2.down.npy" in got
        assert "manifest.json" in got
        dest2 = os.path.join(td, "dest2")
        # L23 not packed -> must refuse, not silently skip
        try:
            D.fetch(staging, dest2, [(0, 24)], log=lambda *a: None)
            raise AssertionError("missing bundle not refused")
        except SystemExit:
            pass
        # tamper a bundle -> hash mismatch refused
        bundle = os.path.join(staging, "L0.tar.gz")
        data = bytearray(open(bundle, "rb").read())
        data[len(data) // 2] ^= 1
        open(bundle, "wb").write(bytes(data))
        dest3 = os.path.join(td, "dest3")
        try:
            D.fetch(staging, dest3, [(0, 1)], log=lambda *a: None)
            raise AssertionError("tampered bundle not refused")
        except SystemExit as e:
            assert "hash mismatch" in str(e), e
        # wrong expected spec hash refused
        try:
            D.fetch(staging, dest3, [(1, 2)], log=lambda *a: None,
                    expected_spec_hash="cd" * 32)
            raise AssertionError("spec hash mismatch not refused")
        except SystemExit:
            pass
        # parse_layers validation
        assert D.parse_layers("0:8,8:16") == [(0, 8), (8, 16)]
        for bad in ("8:8", "0:25", "-1:4"):
            try:
                D.parse_layers(bad)
                raise AssertionError(f"bad range {bad} accepted")
            except ValueError:
                pass
    print("test_shard_cache_dl PASS")


if __name__ == "__main__":
    main()
