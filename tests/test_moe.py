"""MoE integer template: determinism, split invariance, cheat detection.
Run: python3 -m pytest tests/test_moe.py  (or plain python3)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from cin import moe as M


def _setup():
    cfg = M.MoEConfig()
    return cfg, M.gen_weights(cfg), M.gen_tokens(cfg)


def test_router_tiebreak_and_gate_sum():
    cfg, w, toks = _setup()
    # zero router -> all scores tie -> lowest indices win, every time
    zero = [[0] * cfg.hidden for _ in range(cfg.experts)]
    sel, gates, _ = M.route(zero, toks[0], cfg.topk)
    assert sel == list(range(cfg.topk))
    assert sum(gates) == M.S
    for lw in w:
        for x in toks:
            sel, gates, _ = M.route(lw["router"], x, cfg.topk)
            assert len(sel) == cfg.topk and sum(gates) == M.S
            sel2, gates2, _ = M.route(lw["router"], x, cfg.topk)
            assert (sel, gates) == (sel2, gates2)  # deterministic


def test_forward_deterministic_and_miner_split_invariant():
    cfg, w, toks = _setup()
    out1, _ = M.forward(cfg, w, toks)
    out2, _ = M.forward(cfg, w, [list(t) for t in toks])
    assert out1 == out2
    # 3 miners claim expert blocks round-robin; result must not change
    def runner_factory():
        def runner(lw, kind, idx, x):
            _miner = (idx % 3) if kind == "experts" else 0
            return M.expert_forward(lw[kind][idx], x)
        return runner
    out3, _ = M.forward(cfg, w, toks, expert_runner=runner_factory())
    assert M.tokens_hash(out1) == M.tokens_hash(out3)


def test_manifest_deterministic_and_weight_sensitive():
    cfg, w, _ = _setup()
    b1, mh1 = M.block_manifest(cfg, w)
    b2, mh2 = M.block_manifest(cfg, M.gen_weights(cfg))
    assert mh1 == mh2 and len(b1) == cfg.layers * (1 + cfg.experts + cfg.shared)
    w_bad = M.gen_weights(cfg)
    w_bad[0]["experts"][0]["gate"][0][0] += 1  # 1-unit weight change
    _, mh3 = M.block_manifest(cfg, w_bad)
    assert mh3 != mh1


def test_capacity_drop_rule():
    cfg = M.MoEConfig(cap_num=1, cap_den=4)  # tight capacity 0.25
    w = M.gen_weights(cfg)
    toks = M.gen_tokens(cfg, n=32)
    _, stats = M.forward(cfg, w, toks)
    for st in stats:
        assert all(l <= st["capacity"] for l in st["load"])
        assert st["dropped"] > 0  # tight cap must drop, and say so
    # generous capacity drops nothing
    cfg2 = M.MoEConfig(cap_num=100, cap_den=1)
    _, stats2 = M.forward(cfg2, M.gen_weights(cfg2), toks)
    assert all(st["dropped"] == 0 for st in stats2)


def test_cheats_detected():
    cfg, w, toks = _setup()
    lw, x = w[0], toks[0]
    sel, gates, _ = M.route(lw["router"], x, cfg.topk)
    assert M.audit_router(cfg, lw, x, sel, gates)
    # cheat 1: route to a cheaper (non-selected) expert
    other = [e for e in range(cfg.experts) if e not in sel][0]
    assert not M.audit_router(cfg, lw, x, [other] + sel[1:], gates)
    # cheat 2: tampered gate weights
    bad_gates = list(gates); bad_gates[0] += 1
    assert not M.audit_router(cfg, lw, x, sel, bad_gates)
    # cheat 3: swapped expert (compute A, claim B)
    out_a = M.expert_forward(lw["experts"][sel[0]], x)
    assert M.audit_expert(lw, "experts", sel[0], x, out_a)
    assert not M.audit_expert(lw, "experts", other, x, out_a)
    # cheat 4: 1-bit output flip
    bad = list(out_a); bad[0] ^= 1
    assert not M.audit_expert(lw, "experts", sel[0], x, bad)
    # cheat 5: skipped expert changes combine output
    full, _ = M.forward(cfg, w, toks)
    def skip_runner(lw_, kind, idx, x_):
        if kind == "experts" and idx == sel[1]:
            return [0] * cfg.hidden  # silently skip second expert
        return M.expert_forward(lw_[kind][idx], x_)
    skipped, _ = M.forward(cfg, w, toks, expert_runner=skip_runner)
    assert M.tokens_hash(full) != M.tokens_hash(skipped)


def test_load_stats_and_comm_report():
    cfg, w, toks = _setup()
    _, stats = M.forward(cfg, w, toks)
    for st in stats:
        assert sum(st["load"]) + st["dropped"] == len(toks) * cfg.topk
    rep = M.comm_report(cfg)
    assert rep["active_params"] < rep["total_params"]
    assert rep["moe_bytes_per_token"] > rep["dense_bytes_per_token"]


if __name__ == "__main__":
    for name, fn in sorted(list(globals().items())):
        if name.startswith("test_"):
            fn(); print(name, "ok")
