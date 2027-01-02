#!/usr/bin/env python3
"""Tests for lora_sft. Run: python3 test_lora_sft.py"""
import copy
import json
import os
import tempfile

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "training"))
import lora_sft as m

HERE = os.path.dirname(os.path.abspath(__file__))


def test_data_masking_and_hash():
    samples, h = m.load_sft(os.path.join(HERE, "..", "training", "sft.example.jsonl"))
    assert len(samples) > 100 and len(h) == 64
    # First target is the first completion byte, never a prompt byte.
    assert samples[0][1] == "摇".encode("utf-8")[0]


def test_loss_decreases_and_deterministic():
    samples, _ = m.load_sft(os.path.join(HERE, "..", "training", "sft.example.jsonl"))
    _, lora1, traj1, hist1 = m.train(samples, steps=600)
    _, lora2, traj2, _ = m.train(samples, steps=600)
    assert hist1[-1]["loss"] < 5.0, hist1
    assert lora1.hash() == lora2.hash() and traj1 == traj2


def test_checkpoint_roundtrip_and_tamper():
    samples, data_hash = m.load_sft(os.path.join(HERE, "..", "training", "sft.example.jsonl"))
    _, lora, traj, _ = m.train(samples, steps=200)
    meta = {"data_sha256": data_hash, "steps": 200, "seed": 7, "trajectory": traj}
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "ckpt.json")
        m.save_checkpoint(path, lora, meta)
        loaded, _ = m.load_checkpoint(path)
        assert loaded.hash() == lora.hash()
        payload = json.load(open(path))
        payload["B"][0][0] ^= 1  # flip one bit
        json.dump(payload, open(path, "w"))
        try:
            m.load_checkpoint(path)
            raise AssertionError("tampered checkpoint must be rejected")
        except ValueError:
            pass


def test_audit_rerun_matches():
    samples, _ = m.load_sft(os.path.join(HERE, "..", "training", "sft.example.jsonl"))
    _, lora, traj, _ = m.train(samples, steps=200)
    _, rerun, traj2, _ = m.train(samples, steps=200)
    assert rerun.hash() == lora.hash() and traj == traj2
    # Skipping steps (cheating by doing less work) changes the hash.
    _, lazy, _, _ = m.train(samples, steps=100)
    assert lazy.hash() != lora.hash()


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
    print("all tests passed")
