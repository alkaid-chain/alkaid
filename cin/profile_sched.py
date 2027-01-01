"""Miner-profile scheduling + fault tolerance + MoE/pricing helpers
(impl 6+7, see underlayer/impl-6-7.md). Stdlib only, pure functions
where possible so the simulator and the real gateway share one cost
model.

6. Profile scheduling (Parallax two-stage + HexGen asymmetric):
   - MinerProfile: declared (untrusted, capped) + measured EWMA
     compute (layers/s), RTT to gateway, bandwidth, stability.
     Declared values only seed the prior; observations dominate
     after a few samples, and claim-vs-measured deviation is
     reported so a lying declaration is detectable on the real path.
   - Stage 1 (choose model blocks): DP tiling of [0, L) using only
     ranges some online miner actually covers (real-path constraint:
     miners load exact ranges), cost = best predicted block time.
   - Stage 2 (choose miners): min-cost assignment of distinct
     miners to the chosen blocks (exact DP over subsets when the
     candidate set is small, greedy otherwise), including an
     inter-miner region-RTT term (activation hop) and stability.
   - HexGen placement advice: recommend_ranges() water-fills layer
     counts proportional to effective speed, so fast miners load
     bigger blocks instead of equal splits. Objective is predicted
     step latency / SLO request rate, not fairness.
7. Petals dual cache (minimal): PipelineCheckpoint keeps the
   gateway/client-side input activation of every dispatched block
   (hash-verified) plus server-side KV metadata (miner, T). On
   miner loss the pipeline resumes at the failed block from the
   cached input -- earlier blocks are never recomputed. Boundary:
   no KV transfer; a replacement miner recomputes its own block
   from the cached activation (it has no KV for this job, which is
   exact here because blocks are stateless per step: full T is in
   the activation). EPLB expert replication (minimal planner) and
   last-stage pricing weights (DynaPipe: sampling ~3.09x one layer)
   also live here.
"""
import hashlib, math, os, time
from dataclasses import dataclass, field

from . import god_mech as GM

# Region RTT matrix (ms, one-way-ish hop penalty between stages).
# Coarse public-internet magnitudes; replaced by measured RTT when
# observations exist. Gateway assumed CN unless profile says else.
REGION_RTT_MS = {
    ("cn", "cn"): 15, ("cn", "hk"): 35, ("cn", "sg"): 60,
    ("cn", "jp"): 55, ("cn", "eu"): 150, ("cn", "us"): 170,
    ("hk", "sg"): 30, ("hk", "jp"): 45, ("hk", "eu"): 140,
    ("hk", "us"): 160, ("sg", "jp"): 70, ("sg", "eu"): 160,
    ("sg", "us"): 190, ("jp", "eu"): 180, ("jp", "us"): 110,
    ("eu", "us"): 85,
}
def region_rtt(a, b):
    if not a or not b or a == b:
        return REGION_RTT_MS.get((a, a), 15) if a == b and a else 40
    return REGION_RTT_MS.get((a, b), REGION_RTT_MS.get((b, a), 120))

# Declared-profile caps: a miner cannot claim its way to the front.
CAPS = {"layers_per_sec": 2000.0, "bw_mbps": 10000.0,
        "rtt_ms": (1.0, 2000.0), "vram_gb": 1024.0}
DEFAULT_LPS = 60.0      # ~0.4s per 24-layer step, slow consumer GPU
DEFAULT_BW = 50.0       # Mbps uplink, home broadband
DEFAULT_RTT = 80.0      # ms to gateway


@dataclass
class MinerProfile:
    miner_id: str
    region: str = ""
    ranges: list = field(default_factory=list)   # [(a,b),...]
    embed: bool = False
    head: bool = False
    vram_gb: float = 0.0
    queue: int = 0
    online: bool = True
    # declared (prior) vs measured (EWMA); effective = blend
    decl_lps: float = 0.0
    decl_bw_mbps: float = 0.0
    decl_rtt_ms: float = 0.0
    meas_lps: float = 0.0
    meas_bw_mbps: float = 0.0
    meas_rtt_ms: float = 0.0
    stability: float = 0.95     # EWMA success prob, prior 0.95
    samples: int = 0
    failures: int = 0
    last_seen: float = field(default_factory=time.time)

    @classmethod
    def from_declared(cls, miner_id, ranges=(), embed=False, head=False,
                      declared=None, queue=0, online=True):
        d = declared or {}
        def cap(k, v):
            v = float(v or 0)
            if k == "rtt_ms":
                lo, hi = CAPS[k]
                return min(max(v, lo), hi) if v else 0.0
            return min(max(v, 0.0), CAPS[k])
        return cls(miner_id=miner_id,
                   region=str(d.get("region", ""))[:16].lower(),
                   ranges=[tuple(r) for r in ranges],
                   embed=bool(embed), head=bool(head),
                   vram_gb=cap("vram_gb", d.get("vram_gb", 0)),
                   queue=queue, online=online,
                   decl_lps=cap("layers_per_sec",
                                d.get("layers_per_sec", 0)),
                   decl_bw_mbps=cap("bw_mbps", d.get("bw_mbps", 0)),
                   decl_rtt_ms=cap("rtt_ms", d.get("rtt_ms", 0)))

    def _blend(self, decl, meas, default):
        # prior weight decays: after ~5 samples measured dominates
        if meas > 0:
            # declared prior is clamped to 4x measured: lying can
            # win at most a bounded head start, never the schedule
            prior = min(decl or default, meas * 4)
            w = self.samples / (self.samples + 1.0)
            return w * meas + (1 - w) * prior
        return decl or default

    @property
    def lps(self):
        return max(1.0, self._blend(self.decl_lps, self.meas_lps,
                                    DEFAULT_LPS))
    @property
    def bw_mbps(self):
        return max(1.0, self._blend(self.decl_bw_mbps,
                                    self.meas_bw_mbps, DEFAULT_BW))
    @property
    def rtt_ms(self):
        return self._blend(self.decl_rtt_ms, self.meas_rtt_ms,
                           DEFAULT_RTT)

    def observe(self, latency_s, layers, act_bytes=0, ok=True,
                rtt_ms=None, alpha=0.3):
        """Real-path feedback from a completed/failed block task.
        latency includes queue+poll, so measured lps is a lower
        bound on compute -- conservative for scheduling, and the
        same bias applies to every miner."""
        self.samples += 1
        self.last_seen = time.time()
        self.stability = (1 - alpha) * self.stability + \
            alpha * (1.0 if ok else 0.0)
        if not ok:
            self.failures += 1
            return
        if latency_s > 0 and layers > 0:
            inst = layers / latency_s
            self.meas_lps = inst if not self.meas_lps else \
                (1 - alpha) * self.meas_lps + alpha * inst
        if act_bytes > 0 and latency_s > 0:
            inst = act_bytes * 8 / latency_s / 1e6
            self.meas_bw_mbps = inst if not self.meas_bw_mbps else \
                (1 - alpha) * self.meas_bw_mbps + alpha * inst
        if rtt_ms:
            self.meas_rtt_ms = rtt_ms if not self.meas_rtt_ms else \
                (1 - alpha) * self.meas_rtt_ms + alpha * rtt_ms

    def claim_deviation(self):
        """Declared-vs-measured ratio (>1 = overclaimed speed).
        None until enough samples; gateway can flag >2x."""
        if self.samples < 3 or not self.decl_lps or not self.meas_lps:
            return None
        return round(self.decl_lps / self.meas_lps, 3)

    def covers(self, a, b, embed, head):
        cur = a
        for x, y in sorted(self.ranges):
            if x <= cur < y:
                cur = y
                if cur >= b:
                    break
        return (cur >= b and (not embed or self.embed)
                and (not head or self.head))

    def predict_ms(self, layers, act_bytes=0, prev_region=None,
                   head=False):
        """Expected block latency: queue wait (one block-time per
        queued task) + hop RTT + compute + activation transfer,
        divided by stability (expected retries). Head adds the
        sampling cost ~3.09 layer-equivalents (DynaPipe)."""
        eff_layers = layers + (HEAD_LAYER_EQUIV if head else 0.0)
        compute = eff_layers / self.lps * 1000.0
        xfer = act_bytes * 8 / (self.bw_mbps * 1e6) * 1000.0
        hop = region_rtt(prev_region, self.region) if prev_region \
            else self.rtt_ms / 2.0
        queue_wait = self.queue * compute
        return (queue_wait + hop + compute + xfer) / \
            max(self.stability, 0.2)

    def public(self):
        return {"miner_id": self.miner_id, "region": self.region,
                "layers_per_sec": round(self.lps, 1),
                "bw_mbps": round(self.bw_mbps, 1),
                "rtt_ms": round(self.rtt_ms, 1),
                "stability": round(self.stability, 3),
                "samples": self.samples, "failures": self.failures,
                "claim_deviation": self.claim_deviation(),
                "queue": self.queue, "vram_gb": self.vram_gb}


# --- pricing: last stage separately (DynaPipe) --------------------
# Sampling/LM-head ~3.09x a single layer; embed is a lookup +
# first-block extra, priced at 0.5 layer-equiv by default. Total
# job price is unchanged -- only the split across miners moves.
HEAD_LAYER_EQUIV = float(os.environ.get("ALKAID_HEAD_LAYER_EQUIV",
                                        "3.09"))
EMBED_LAYER_EQUIV = float(os.environ.get("ALKAID_EMBED_LAYER_EQUIV",
                                         "0.5"))

def block_weight(layers, embed=False, head=False):
    return layers + (EMBED_LAYER_EQUIV if embed else 0.0) + \
        (HEAD_LAYER_EQUIV if head else 0.0)

def split_payment(total_micro, weighted):
    """weighted: [(owner, weight)] -> {owner: micro}, exact sum.
    Floor shares + remainder to largest weight (formal invariant
    settle == escrow total preserved)."""
    agg = {}
    for owner, w in weighted:
        agg[owner] = agg.get(owner, 0.0) + w
    tot_w = sum(agg.values()) or 1.0
    shares = {o: int(total_micro * w // tot_w)
              for o, w in agg.items()}
    if shares:
        top = max(agg, key=lambda o: agg[o])
        shares[top] += total_micro - sum(shares.values())
    assert sum(shares.values()) == total_micro
    return shares


# --- stage 1+2: Parallax plan ------------------------------------
def plan_pipeline(profiles, layers=24, act_bytes=6144, slo_ms=None,
                  max_stages=8):
    """Two-stage plan. Stage 1: DP tiling using covered ranges,
    cost = best miner's predicted time for that block (+ per-stage
    hop already inside predict). Stage 2: distinct-miner assignment
    minimizing sum incl. inter-region hops. Returns dict or None
    if no tiling exists. slo_ms: if set, prefer fewest stages
    meeting SLO (HexGen: max request rate under SLO -> bottleneck
    stage time is the throughput limiter, reported either way)."""
    pool = [p for p in profiles if p.online]
    if not pool:
        return None
    # candidate ranges from what miners actually loaded
    cand = {}
    for p in pool:
        for (a, b) in p.ranges:
            if 0 <= a < b <= layers:
                cand.setdefault((a, b), []).append(p)
    # DP over (layer, stages): min predicted step latency
    INF = float("inf")
    dp = {(0, 0): (0.0, [])}          # (cost, blocks)
    for a in range(layers):
        for (pos, k), (cost, blocks) in list(dp.items()):
            if pos != a or k >= max_stages:
                continue
            for (x, y), miners in cand.items():
                if x != a:
                    continue
                embed, head = (x == 0), (y == layers)
                elig = [p for p in miners
                        if p.covers(x, y, embed, head)]
                if not elig:
                    continue
                best = min(p.predict_ms(y - x, act_bytes, head=head)
                           for p in elig)
                key = (y, k + 1)
                if cost + best < dp.get(key, (INF,))[0]:
                    dp[key] = (cost + best, blocks + [(x, y)])
    finals = [(k, v) for (pos, k), v in dp.items() if pos == layers]
    if not finals:
        return None
    # a 1-stage "pipeline" is just a whole-model miner: fastest
    # sometimes, but no shard/audit separation. Prefer >=2 stages
    # whenever a multi-stage tiling exists.
    multi = [(k, v) for k, v in finals if k >= 2]
    if multi:
        finals = multi
    # stage-2 assignment for each candidate tiling, keep best;
    # with SLO, among tilings meeting it pick min bottleneck
    plans = []
    for k, (cost1, blocks) in finals:
        assign = _assign(blocks, pool, act_bytes, layers)
        if assign is None:
            continue
        times = [t for _, t in assign]
        plans.append({"blocks": blocks,
                      "miners": [m for m, _ in assign],
                      "pred_step_ms": round(sum(times), 1),
                      "pred_block_ms": [round(t, 1) for t in times],
                      "bottleneck_ms": round(max(times), 1),
                      "stages": k})
    if not plans:
        return None
    if slo_ms:
        ok = [p for p in plans if p["pred_step_ms"] <= slo_ms]
        if ok:
            return min(ok, key=lambda p: (p["bottleneck_ms"],
                                          p["pred_step_ms"]))
    return min(plans, key=lambda p: p["pred_step_ms"])

def _assign(blocks, pool, act_bytes, layers):
    """Min-cost distinct-miner assignment. Exact subset DP when
    <=14 distinct candidates, else greedy by block order."""
    elig = []
    for bi, (a, b) in enumerate(blocks):
        e = [p for p in pool
             if p.covers(a, b, bi == 0, bi == len(blocks) - 1)]
        if not e:
            return None
        elig.append(e)
    cand = list({p.miner_id: p for e in elig for p in e}.values())
    if len(cand) <= 14 and len(blocks) <= 8:
        idx = {p.miner_id: i for i, p in enumerate(cand)}
        # dp[mask] = (cost, prev_region, chosen list) after popcount
        # blocks; region of last chosen needed for hop cost, keep in
        # state via chosen list (small).
        dp = {0: (0.0, [])}
        for bi, (a, b) in enumerate(blocks):
            ndp = {}
            head = bi == len(blocks) - 1
            for mask, (cost, chosen) in dp.items():
                prev_region = chosen[-1].region if chosen else None
                for p in elig[bi]:
                    bit = 1 << idx[p.miner_id]
                    if mask & bit and len(cand) >= len(blocks):
                        continue      # distinct when possible
                    c = cost + p.predict_ms(b - a, act_bytes,
                                            prev_region, head=head)
                    nm = mask | bit
                    if c < ndp.get(nm, (float("inf"),))[0]:
                        ndp[nm] = (c, chosen + [p])
            dp = ndp
            if not dp:
                return None
        cost, chosen = min(dp.values(), key=lambda v: v[0])
    else:
        chosen, used, prev_region = [], set(), None
        for bi, (a, b) in enumerate(blocks):
            head = bi == len(blocks) - 1
            e = [p for p in elig[bi] if p.miner_id not in used] \
                or elig[bi]
            p = min(e, key=lambda p: p.predict_ms(
                b - a, act_bytes, prev_region, head=head))
            chosen.append(p); used.add(p.miner_id)
            prev_region = p.region
    out, prev_region = [], None
    for bi, (a, b) in enumerate(blocks):
        p = chosen[bi]
        out.append((p.miner_id, p.predict_ms(
            b - a, act_bytes, prev_region,
            head=bi == len(blocks) - 1)))
        prev_region = p.region
    return out

def _eff_speed(p, act_bytes):
    """Layers/s net of fixed per-block hop/transfer overhead."""
    overhead_s = (p.rtt_ms / 2 + act_bytes * 8 /
                  (p.bw_mbps * 1e6) * 1000) / 1000.0
    return p.lps * p.stability / (1 + overhead_s * p.lps / 8)


def bucket_partition(profiles, layers=24, k=None, act_bytes=6144,
                     prev=None, kv_hysteresis=0.10):
    """Bucket Brigades placement (GOD-EXPERIMENTS #1): miners
    ordered slow->fast (reverse order collapses throughput to
    0.20x in sim; slow first also puts embed on the slowest and
    the 3.09-equiv head on the fastest), discrete layer counts
    proportional to measured effective speed with bottleneck
    descent (god_mech.bucket_counts). kv_hysteresis: if prev
    ([(miner_id,(a,b))], same miner set) predicts a bottleneck
    within kv_hysteresis of the new partition, keep prev --
    re-ranging invalidates loaded weights/KV, so a <10% predicted
    gain is not worth the churn. Returns dict or None."""
    pool = [p for p in profiles if p.online and p.stability >= 0.8]
    if not pool:
        return None
    pool.sort(key=lambda p: _eff_speed(p, act_bytes))  # slow->fast
    k = k or min(len(pool), 6)
    pool = pool[-k:] if k < len(pool) else pool
    # drop miners <15% of fastest if enough remain (relay-only)
    while len(pool) > 2 and _eff_speed(pool[0], act_bytes) < \
            0.15 * _eff_speed(pool[-1], act_bytes):
        pool.pop(0)
    if len(pool) > layers:
        pool = pool[-layers:]
    speeds = [_eff_speed(p, act_bytes) for p in pool]
    extras = [EMBED_LAYER_EQUIV] + [0.0] * (len(pool) - 2) + \
        [HEAD_LAYER_EQUIV] if len(pool) > 1 else \
        [EMBED_LAYER_EQUIV + HEAD_LAYER_EQUIV]
    counts = GM.bucket_counts(speeds, layers, extras)
    kept_prev = False
    if prev and [m for m, _ in prev] == [p.miner_id for p in pool]:
        prev_counts = [b - a for _, (a, b) in prev]
        if sum(prev_counts) == layers and min(prev_counts) >= 1 and \
                GM.bottleneck_time(speeds, prev_counts, extras) <= \
                GM.bottleneck_time(speeds, counts, extras) * \
                (1 + kv_hysteresis):
            counts, kept_prev = prev_counts, True
    out, a = [], 0
    for p, c in zip(pool, counts):
        out.append((p.miner_id, (a, a + c)))
        a += c
    equal = [layers // len(pool)] * len(pool)
    for i in range(layers - sum(equal)):
        equal[i] += 1
    return {"ranges": out, "counts": counts,
            "speeds": [round(s, 2) for s in speeds],
            "bottleneck_s": round(
                GM.bottleneck_time(speeds, counts, extras), 4),
            "equal_bottleneck_s": round(
                GM.bottleneck_time(speeds, equal, extras), 4),
            "kept_prev": kept_prev}


def recommend_ranges(profiles, layers=24, k=None, act_bytes=6144,
                     prev=None):
    """Placement advice = bucket_partition ranges (slow->fast,
    proportional discrete counts, KV hysteresis vs prev). Miners
    load these ranges; plan_pipeline takes over at request time."""
    plan = bucket_partition(profiles, layers, k, act_bytes,
                            prev=prev)
    return plan["ranges"] if plan else []


# --- Petals dual cache (minimal) ---------------------------------
class PipelineCheckpoint:
    """Client/gateway-side activation cache + server KV metadata.
    put() on every dispatch; resume() after miner loss returns the
    exact cached input for the failed block (hash-verified), so
    recovery recomputes only that block, never earlier ones.
    Bounded by bytes with oldest-first eviction."""
    def __init__(self, max_bytes=64 * 1024 * 1024):
        self.max_bytes = max_bytes
        self._act = {}      # (job,step,block) -> (bytes, sha256)
        self._kv = {}       # (job,block) -> {miner,T,step}
        self._bytes = 0
        self.resume_events = []

    def put(self, job_id, step, block_idx, inp, miner_id, T):
        key = (job_id, step, block_idx)
        old = self._act.get(key)
        if old:
            self._bytes -= len(old[0])
        self._act[key] = (bytes(inp),
                          hashlib.sha256(inp).hexdigest())
        self._bytes += len(inp)
        self._kv[(job_id, block_idx)] = {"miner": miner_id, "T": T,
                                          "step": step}
        while self._bytes > self.max_bytes and len(self._act) > 1:
            k0 = next(iter(self._act))
            self._bytes -= len(self._act.pop(k0)[0])

    def resume(self, job_id, step, block_idx):
        """Cached input for re-dispatch, or None. Verifies hash;
        a corrupted entry is dropped, never served."""
        ent = self._act.get((job_id, step, block_idx))
        if ent is None:
            return None
        data, h = ent
        if hashlib.sha256(data).hexdigest() != h:
            del self._act[(job_id, step, block_idx)]
            return None
        self.resume_events.append(
            {"job_id": job_id, "step": step, "block_idx": block_idx,
             "saved_blocks": block_idx, "bytes": len(data)})
        return data

    def kv_holder(self, job_id, block_idx):
        return self._kv.get((job_id, block_idx))

    def drop_job(self, job_id):
        for k in [k for k in self._act if k[0] == job_id]:
            self._bytes -= len(self._act.pop(k)[0])
        for k in [k for k in self._kv if k[0] == job_id]:
            del self._kv[k]


# --- EPLB expert replication (minimal planner) -------------------
def plan_expert_replicas(loads, slots, budget=None):
    """loads: {expert: token_count}; slots: {miner: replica_slots}.
    Greedy EPLB: replicate hottest experts first (each extra copy
    splits its load), then LPT-pack copies onto miners by load.
    budget caps total copies (default: total slots). Returns
    placement {miner: [expert,...]}, copies per expert, and
    balancedness = mean/max per-miner load before (1 copy each,
    LPT) vs after. Boundary: planner only -- the live shard model
    is dense; MoE routing/settlement hooks are route_expert() +
    per-token-FLOPs weights, no expert weights are moved here."""
    total_slots = sum(slots.values())
    budget = min(budget or total_slots, total_slots)
    experts = sorted(loads, key=lambda e: -loads[e])
    copies = {e: 1 for e in experts}
    if budget < len(experts):
        raise ValueError("budget < expert count: some expert "
                         "would have no copy")
    # replicate: each copy of e cuts its per-copy load by
    # load/c - load/(c+1); always split the current hottest copy
    while sum(copies.values()) < budget:
        e = max(experts, key=lambda e: loads[e] / copies[e])
        if loads[e] / copies[e] <= 0:
            break
        copies[e] += 1
    def pack(copies):
        items = sorted(((loads[e] / copies[e], e)
                        for e in experts
                        for _ in range(copies[e])), reverse=True)
        place = {m: [] for m in slots}
        load = {m: 0.0 for m in slots}
        cap = dict(slots)
        for w, e in items:
            cand = [m for m in slots if cap[m] > 0]
            m = min(cand, key=lambda m: load[m])
            place[m].append(e); load[m] += w; cap[m] -= 1
        return place, load
    place, load = pack(copies)
    _, load0 = pack({e: 1 for e in experts}) \
        if total_slots >= len(experts) else (None, load)
    def balancedness(l):
        vals = [v for v in l.values() if v > 0] or [0]
        return round((sum(vals) / len(vals)) / max(vals), 4) \
            if max(vals) else 1.0
    return {"placement": place, "copies": copies,
            "miner_load": {m: round(v, 1) for m, v in load.items()},
            "balancedness_before": balancedness(load0),
            "balancedness_after": balancedness(load)}

def route_expert(expert, placement, profiles=(), inflight=None):
    """Pick the replica miner for one token: least in-flight,
    tie-break by profile speed. Returns miner_id or None."""
    holders = [m for m, es in placement.items() if expert in es]
    if not holders:
        return None
    inflight = inflight or {}
    speed = {p.miner_id: p.lps for p in profiles}
    return min(holders, key=lambda m: (inflight.get(m, 0),
                                       -speed.get(m, 0)))
