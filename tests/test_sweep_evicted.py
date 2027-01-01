"""Regression: phi-evicted assigned miner must not KeyError sweep.

Prod 2027-01-01: E2E miners stopped, phi evicted the assigned
miner of a running job, then _sweep timeout redispatch raised
KeyError in _dispatch, breaking /shard/job and silently dropping
the shard section of /stats.
"""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cin.shard_gateway import ShardBook


def test_sweep_with_evicted_assigned_miner():
    b = ShardBook(reference_cache="/nonexistent")
    for i, rng in enumerate([(0, 8), (8, 16), (16, 24)]):
        b.register(f"m{i}", f"o{i}", [rng], i == 0, i == 2)
    job = b.submit([608, 4894], 1, [(0, 8), (8, 16), (16, 24)],
                   bits=8)
    # Evict every miner (phi level 3 path deletes from registry),
    # age the dispatch past task timeout, then hit entry points.
    b.miners.clear()
    job.block_dispatched_at = time.time() - b.task_timeout_s - 10
    s = b.stats()
    assert "audit_params" in s and "hedge" in s
    pub = b.public_job(job)
    assert pub["status"] == "running"
    # No reject spam from repeated sweeps while waiting.
    n_rejects = len(job.hop_rejects)
    b._sweep()
    assert len(job.hop_rejects) == n_rejects


if __name__ == "__main__":
    test_sweep_with_evicted_assigned_miner()
    print("test_sweep_evicted OK")
