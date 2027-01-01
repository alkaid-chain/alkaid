"""Deterministic fixed-point scientific compute — Alkaid sci tenant prototype.

Two work-unit shapes, both pure integer so any hardware reproduces them
bit-for-bit:

1. Heat diffusion (stencil PDE): 1-D rod, state = int64 fixed point (scale
   2^32), explicit FTCS step with integer coefficients:
       u' = u + (k * (u[i-1] - 2u[i] + u[i+1])) >> SHIFT
   k = 2^SHIFT / 4 exactly (r = alpha*dt/dx^2 = 1/4, stability limit 1/2).
   Boundary: Dirichlet 0. Arithmetic shift on negatives is floor division —
   defined, identical everywhere (Python >> on int64 numpy is arithmetic).
   Work unit = a segment of T steps from a committed checkpoint state;
   checkpoint hash chain H_j = sha256(H_{j-1} || state_bytes). Auditor
   recomputes a segment from the previous checkpoint and compares hash.
   Note the physics: diffusion is contractive (errors decay), so this is the
   friendly end of simulation. Chaotic systems are the opposite — see
   underlayer/OTHER-TENANTS.md — but bit-exactness does not care: the spec
   defines the trajectory, chaos only means float implementations diverge
   from the spec, which is exactly what the audit catches.

2. Monte Carlo (seeded): pi estimation with xorshift64* integer RNG.
   Work unit = N samples from a committed seed; result = hit count (integer).
   Partial counts from many miners sum exactly (integer addition is
   associative — unlike float partial sums). Auditor recomputes the chunk
   from the seed and compares the count. Seed must be committed before work
   starts, otherwise a miner can grind seeds for a favourable count.
"""
import hashlib

import numpy as np

SHIFT = 16
K = (1 << SHIFT) // 4  # r = 1/4
SCALE = 1 << 32


def initial_state(n=256):
    """Triangular temperature profile, peak 1.0 at centre, fixed point."""
    u = np.zeros(n, dtype=np.int64)
    for i in range(n):
        u[i] = SCALE * (n - 1 - abs(2 * i - (n - 1))) // (n - 1)
    u[0] = 0
    u[-1] = 0
    return u


def heat_steps(u, steps):
    u = u.copy()
    for _ in range(steps):
        lap = np.empty_like(u)
        lap[1:-1] = u[:-2] - 2 * u[1:-1] + u[2:]
        lap[0] = 0
        lap[-1] = 0
        u = u + ((K * lap) >> SHIFT)
        u[0] = 0
        u[-1] = 0
    return u


def state_hash(prev_hash, u):
    return hashlib.sha256(prev_hash + u.astype("<i8").tobytes()).digest()


def run_segments(n=256, segments=4, steps_per_segment=250):
    """Returns (final_state, chain_head, [(checkpoint_state, hash), ...])."""
    u = initial_state(n)
    prev = b"\x00" * 32
    checkpoints = []
    for _ in range(segments):
        u = heat_steps(u, steps_per_segment)
        prev = state_hash(prev, u)
        checkpoints.append((u.copy(), prev))
    return u, prev, checkpoints


def audit_segment(prev_state, prev_hash, claimed_state, claimed_hash, steps):
    u = heat_steps(prev_state, steps)
    return np.array_equal(u, claimed_state) and state_hash(prev_hash, u) == claimed_hash


# --- Monte Carlo with committed seed ---------------------------------------

MASK64 = (1 << 64) - 1


def _xorshift64star(state):
    state ^= state >> 12
    state = (state ^ ((state << 25) & MASK64)) & MASK64
    state ^= state >> 27
    return state, (state * 0x2545F4914F6CDD1D) & MASK64


def mc_pi_chunk(seed, samples):
    """Hits of (x,y) in unit quarter circle. Coordinates are integers in
    [0, 2^32); hit iff x^2 + y^2 < 2^64, exact integer comparison."""
    state = seed & MASK64 or 0x9E3779B97F4A7C15
    hits = 0
    limit = 1 << 64
    for _ in range(samples):
        state, rx = _xorshift64star(state)
        state, ry = _xorshift64star(state)
        x = rx >> 32
        y = ry >> 32
        if x * x + y * y < limit:
            hits += 1
    return hits


if __name__ == "__main__":
    u, head, ckpts = run_segments()
    print(f"heat: peak {u.max() / SCALE:.6f} after 1000 steps, "
          f"chain head {head.hex()[:16]}…")
    prev_u = initial_state()
    ok = audit_segment(prev_u, b"\x00" * 32, ckpts[0][0], ckpts[0][1], 250)
    bad = ckpts[0][0].copy(); bad[128] += 1
    caught = not audit_segment(prev_u, b"\x00" * 32, bad, ckpts[0][1], 250)
    print(f"audit segment0 honest: {ok}; 1-LSB cheat detected: {caught}")
    hits = sum(mc_pi_chunk(12345 + i, 20000) for i in range(3))
    print(f"mc pi (3 miners x 20000): {4 * hits / 60000:.5f} "
          f"(exact-count audit: {mc_pi_chunk(12345, 20000)} recomputed)")
