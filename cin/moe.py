"""Deterministic integer MoE template core — Alkaid inference subnet extension.

Spec (all integer, no float anywhere in the compute path):
  - Activations: int fixed point, scale S = 2^12. Weights: small integers
    (int8 range). Matvec: y = (sum_j w_ij * x_j) >> SHIFT with SHIFT = 7
    (weights are stored pre-scaled by 2^7, i.e. w/128 is the real weight);
    arithmetic shift floors toward -inf — defined here, same everywhere.
  - Expert MLP (SwiGLU-shaped, integer): h = relu(gate(x)) * up(x) >> 12,
    out = down(h). relu stands in for silu in this prototype; a production
    spec would pin an integer silu LUT (same shape, table in spec hash).
  - Router: scores_e = router_e . x >> SHIFT. Top-k by (-score, expert_id):
    ties broken by LOWER expert index, always. Gate weights: raw_e =
    score_e - min_selected + S (strictly positive), normalized to sum S by
    floor division, remainder assigned to the first selected expert.
    No softmax, no exp — pure integer, bit-exact on any hardware.
  - Capacity: per expert per layer, cap = ceil(tokens*topk/experts *
    cap_num/cap_den). Tokens claim expert slots in token-index order;
    overflow assignments are dropped (that expert contributes 0 for that
    token, residual + shared expert still apply). Drop count is part of
    the committed output stats, so a miner cannot silently drop more.
  - Shared expert(s): always active, weight 1, added before routed experts.
  - Combine order fixed: residual, then shared, then routed experts in
    ascending expert_id order, each term (gate_w * expert_out) >> 12.

Block split (the subnet template): one router block per layer (tiny),
one block per (layer, expert), one per (layer, shared expert). A miner
claims expert blocks; only activated experts do work for a token, so
audit sampling only needs router + activated expert blocks. The manifest
(block list with weight hashes) is a deterministic function of the
weights: same weights -> same manifest hash, anyone can recompute it.

Cheats this catches by recompute-and-compare-bytes (no tolerance):
  - swapped expert (compute expert A, claim B): output hash mismatch
  - skipped expert (claim top-k, compute top-1): combine mismatch
  - altered router (route to cheaper expert): router audit mismatch
  - altered weights: block weight hash != manifest
"""
import hashlib
import random
from dataclasses import dataclass, field

S = 1 << 12          # activation fixed-point scale
SHIFT = 7            # weight pre-scale 2^7
WMAX = 24            # synthetic weight range (int8-ish, keeps sums bounded)


@dataclass(frozen=True)
class MoEConfig:
    layers: int = 4
    hidden: int = 32
    inter: int = 64
    experts: int = 8
    topk: int = 2
    shared: int = 1
    cap_num: int = 5     # capacity factor 5/4 = 1.25
    cap_den: int = 4


def _mat(rng, rows, cols):
    return [[rng.randint(-WMAX, WMAX) for _ in range(cols)] for _ in range(rows)]


def gen_weights(cfg: MoEConfig, seed: int = 20270101):
    """Synthetic deterministic weights. Production: buyer-supplied, hash-committed."""
    rng = random.Random(seed)
    layers = []
    for _ in range(cfg.layers):
        layers.append({
            "router": _mat(rng, cfg.experts, cfg.hidden),
            "experts": [
                {"gate": _mat(rng, cfg.inter, cfg.hidden),
                 "up": _mat(rng, cfg.inter, cfg.hidden),
                 "down": _mat(rng, cfg.hidden, cfg.inter)}
                for _ in range(cfg.experts)],
            "shared": [
                {"gate": _mat(rng, cfg.inter, cfg.hidden),
                 "up": _mat(rng, cfg.inter, cfg.hidden),
                 "down": _mat(rng, cfg.hidden, cfg.inter)}
                for _ in range(cfg.shared)],
        })
    return layers


def _matvec(w, x):
    return [(sum(wi * xi for wi, xi in zip(row, x)) >> SHIFT) for row in w]


def expert_forward(exp, x):
    g = _matvec(exp["gate"], x)
    u = _matvec(exp["up"], x)
    h = [((gi if gi > 0 else 0) * ui) >> 12 for gi, ui in zip(g, u)]
    return _matvec(exp["down"], h)


def route(router_w, x, topk):
    """Returns (selected expert ids in rank order, gate weights summing to S)."""
    scores = _matvec(router_w, x)
    order = sorted(range(len(scores)), key=lambda e: (-scores[e], e))
    sel = order[:topk]
    lo = min(scores[e] for e in sel)
    raw = [scores[e] - lo + S for e in sel]
    tot = sum(raw)
    gates = [r * S // tot for r in raw]
    gates[0] += S - sum(gates)
    return sel, gates, scores


def capacity(cfg: MoEConfig, n_tokens: int) -> int:
    num = n_tokens * cfg.topk * cfg.cap_num
    den = cfg.experts * cfg.cap_den
    return -(-num // den)  # ceil


def forward_layer(cfg, layer_w, tokens, expert_runner=None):
    """tokens: list of hidden vectors. expert_runner(layer_w, kind, idx, x)
    may be supplied by a miner assignment; default computes locally.
    Returns (out_tokens, stats)."""
    if expert_runner is None:
        def expert_runner(lw, kind, idx, x):
            return expert_forward(lw[kind][idx], x)
    cap = capacity(cfg, len(tokens))
    routes = [route(layer_w["router"], x, cfg.topk) for x in tokens]
    # capacity claiming in token-index order
    load = [0] * cfg.experts
    kept = []
    dropped = 0
    for sel, gates, _ in routes:
        keep = []
        for e, g in zip(sel, gates):
            if load[e] < cap:
                load[e] += 1
                keep.append((e, g))
            else:
                dropped += 1
        kept.append(keep)
    out = []
    for x, keep in zip(tokens, kept):
        acc = list(x)
        for si in range(cfg.shared):
            y = expert_runner(layer_w, "shared", si, x)
            acc = [a + b for a, b in zip(acc, y)]
        for e, g in sorted(keep):  # ascending expert_id, fixed order
            y = expert_runner(layer_w, "experts", e, x)
            acc = [a + ((g * b) >> 12) for a, b in zip(acc, y)]
        out.append(acc)
    stats = {"load": load, "dropped": dropped, "capacity": cap,
             "routes": [(sel, gates) for sel, gates, _ in routes]}
    return out, stats


def forward(cfg, weights, tokens, expert_runner=None):
    all_stats = []
    for layer_w in weights:
        tokens, st = forward_layer(cfg, layer_w, tokens, expert_runner)
        all_stats.append(st)
    return tokens, all_stats


# ---- block manifest -------------------------------------------------------

def _hash_mat(h, m):
    for row in m:
        for v in row:
            h.update(v.to_bytes(2, "little", signed=True))


def block_manifest(cfg, weights):
    """Deterministic block list: router + expert + shared blocks per layer."""
    blocks = []
    for li, lw in enumerate(weights):
        h = hashlib.sha256(); _hash_mat(h, lw["router"])
        blocks.append({"id": f"L{li}.router", "kind": "router", "layer": li,
                       "idx": -1, "weight_hash": h.hexdigest(),
                       "params": cfg.experts * cfg.hidden})
        for ei, exp in enumerate(lw["experts"]):
            h = hashlib.sha256()
            for k in ("gate", "up", "down"):
                _hash_mat(h, exp[k])
            blocks.append({"id": f"L{li}.expert{ei}", "kind": "experts",
                           "layer": li, "idx": ei, "weight_hash": h.hexdigest(),
                           "params": 3 * cfg.inter * cfg.hidden})
        for si, exp in enumerate(lw["shared"]):
            h = hashlib.sha256()
            for k in ("gate", "up", "down"):
                _hash_mat(h, exp[k])
            blocks.append({"id": f"L{li}.shared{si}", "kind": "shared",
                           "layer": li, "idx": si, "weight_hash": h.hexdigest(),
                           "params": 3 * cfg.inter * cfg.hidden})
    mh = hashlib.sha256()
    for b in blocks:
        mh.update(f"{b['id']}:{b['weight_hash']};".encode())
    return blocks, mh.hexdigest()


def tokens_hash(tokens):
    h = hashlib.sha256()
    for t in tokens:
        for v in t:
            h.update(int(v).to_bytes(8, "little", signed=True))
    return h.hexdigest()


def gen_tokens(cfg, n=16, seed=7):
    rng = random.Random(seed)
    return [[rng.randint(-S, S) for _ in range(cfg.hidden)] for _ in range(n)]


# ---- audit ----------------------------------------------------------------

def audit_router(cfg, layer_w, x, claimed_sel, claimed_gates):
    sel, gates, _ = route(layer_w["router"], x, cfg.topk)
    return sel == list(claimed_sel) and gates == list(claimed_gates)


def audit_expert(layer_w, kind, idx, x, claimed_out):
    return expert_forward(layer_w[kind][idx], x) == list(claimed_out)


def comm_report(cfg, n_tokens=16):
    """Bytes moved per token, int32 activations, vs dense-equivalent split."""
    act = cfg.hidden * 4
    moe_bytes = act * (1 + 2 * cfg.topk + cfg.shared)   # x to router+experts, returns
    dense_bytes = act * 2                               # x to one dense block, return
    total_params = cfg.layers * (cfg.experts + cfg.shared) * 3 * cfg.inter * cfg.hidden
    active_params = cfg.layers * (cfg.topk + cfg.shared) * 3 * cfg.inter * cfg.hidden
    return {"moe_bytes_per_token": moe_bytes, "dense_bytes_per_token": dense_bytes,
            "total_params": total_params, "active_params": active_params,
            "sparsity": f"{active_params}/{total_params}"}


def demo():
    cfg = MoEConfig()
    w = gen_weights(cfg)
    toks = gen_tokens(cfg)
    out, stats = forward(cfg, w, toks)
    blocks, mh = block_manifest(cfg, w)
    print(f"cfg layers={cfg.layers} experts={cfg.experts} topk={cfg.topk} "
          f"hidden={cfg.hidden} inter={cfg.inter} shared={cfg.shared}")
    print(f"blocks={len(blocks)} manifest={mh[:16]}... out_hash={tokens_hash(out)[:16]}...")
    for li, st in enumerate(stats):
        print(f"L{li} load={st['load']} cap={st['capacity']} dropped={st['dropped']}")
    print(comm_report(cfg))
    return cfg, w, toks, out, stats


if __name__ == "__main__":
    demo()
