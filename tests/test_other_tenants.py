"""Render-tile + sci-compute tenant prototypes: determinism and audit tests.
Run: python3 -m pytest tests/test_other_tenants.py  (or plain python3)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from cin import render_tile as R
from cin import sci_compute as SC


def test_render_tile_split_invariant():
    f3, _, _ = R.render_frame_tiled(n_miners=3)
    f1, _, _ = R.render_frame_tiled(n_miners=1)
    f7, _, _ = R.render_frame_tiled(n_miners=7)
    assert f3 == f1 == f7  # tile split never changes a pixel


def test_render_audit_honest_and_cheat():
    _, _, tiles = R.render_frame_tiled(n_miners=3)
    for y0, y1, tb, _ in tiles:
        assert R.audit_tile(y0, y1, tb)
    y0, y1, tb, _ = tiles[1]
    bad = bytearray(tb); bad[len(bad) // 2] ^= 1
    assert not R.audit_tile(y0, y1, bytes(bad))  # 1-bit pixel cheat caught
    # wrong tile claimed for another range also caught
    assert not R.audit_tile(tiles[0][0], tiles[0][1], tb)


def test_render_chain_binds_scene_and_order():
    _, head_a, _ = R.render_frame_tiled(n_miners=3)
    _, head_b, _ = R.render_frame_tiled(n_miners=3, scene=R.DEFAULT_SCENE[::-1])
    assert head_a != head_b


def test_heat_audit_honest_and_cheat():
    _, _, ckpts = SC.run_segments(segments=2, steps_per_segment=100)
    prev_u, prev_h = SC.initial_state(), b"\x00" * 32
    assert SC.audit_segment(prev_u, prev_h, ckpts[0][0], ckpts[0][1], 100)
    bad = ckpts[0][0].copy(); bad[10] += 1  # 1 LSB of 2^-32
    assert not SC.audit_segment(prev_u, prev_h, bad, ckpts[0][1], 100)
    # second segment audits from first checkpoint
    assert SC.audit_segment(ckpts[0][0], ckpts[0][1], ckpts[1][0], ckpts[1][1], 100)


def test_heat_physics_sanity():
    u0 = SC.initial_state()
    u1, _, _ = SC.run_segments(segments=4, steps_per_segment=250)
    assert u1.max() < u0.max()          # peak decays
    assert u1[0] == 0 and u1[-1] == 0   # Dirichlet boundaries held
    assert (u1 >= 0).all()              # no oscillation at r=1/4


def test_mc_seed_deterministic_and_sums():
    a = SC.mc_pi_chunk(42, 5000)
    assert a == SC.mc_pi_chunk(42, 5000)      # same seed, same count
    assert a != SC.mc_pi_chunk(43, 5000)      # seed actually matters
    hits = sum(SC.mc_pi_chunk(1000 + i, 20000) for i in range(3))
    assert abs(4 * hits / 60000 - 3.14159) < 0.03


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok {name}")
    print("all other-tenant tests passed")
