"""God-mechanisms batch 1 (underlayer/GOD-EXPERIMENTS.md, params
fixed there): stage hedge, phi-accrual, bucket partition helpers,
Hong-Kung granularity pricing. Pure stdlib, no I/O, no issuance:
every mechanism here only re-routes work or re-splits a buyer-paid
total; redeemable stays 0 and nothing is minted.

Wiring: shard_gateway (hedge + phi), profile_sched (bucket),
chain.price_micro (HK surcharge). Next batch (CRT / assurance /
Dasgupta-Ghosh) is interface-only at the bottom -- NOT implemented.
"""
import math, os
from collections import deque

# --- 1. Hedge: stage p95 trigger, +5% budget cap -------------------
HEDGE_BUDGET_FRAC = float(os.environ.get("CIN_HEDGE_BUDGET_FRAC",
                                         "0.05"))
HEDGE_MIN_SAMPLES = int(os.environ.get("CIN_HEDGE_MIN_SAMPLES", "20"))
HEDGE_CREDIT_CAP = 5.0     # burst cap after idle; long-run <= frac


class HedgeBudget:
    """Token bucket: each primary dispatch earns `frac` credit, a
    hedge copy costs 1. Cold start earns nothing until 1/frac
    primaries ran, so hedges/primaries <= frac at every instant
    (not just on average) -- the +5% cap is a hard invariant."""

    def __init__(self, frac=HEDGE_BUDGET_FRAC):
        self.frac = frac
        self.credit = 0.0
        self.primaries = 0
        self.hedges = 0

    def on_primary(self):
        self.primaries += 1
        self.credit = min(HEDGE_CREDIT_CAP, self.credit + self.frac)

    def try_hedge(self):
        if self.credit < 1.0:
            return False
        self.credit -= 1.0
        self.hedges += 1
        return True

    def extra_rate(self):
        return self.hedges / self.primaries if self.primaries else 0.0


class StageLatency:
    """Per-stage (block range) latency history -> p95 trigger.
    Nearest-rank p95 over a bounded window; None until enough
    samples (no hedge on a cold stage: guessing the tail is how
    hedge budgets get burned on healthy stages)."""

    def __init__(self, min_samples=HEDGE_MIN_SAMPLES, window=512):
        self.min_samples = min_samples
        self.hist = {}          # key -> deque[float seconds]

    def observe(self, key, seconds):
        if seconds <= 0:
            return
        dq = self.hist.setdefault(key, deque(maxlen=512))
        dq.append(float(seconds))

    def p95(self, key):
        dq = self.hist.get(key)
        if not dq or len(dq) < self.min_samples:
            return None
        s = sorted(dq)
        return s[max(0, math.ceil(0.95 * len(s)) - 1)]

    def samples(self, key):
        return len(self.hist.get(key, ()))


# --- 2. Phi accrual: 8 stop-dispatch / 12 backup / 16 evict --------
PHI_STOP, PHI_BACKUP, PHI_EVICT = 8.0, 12.0, 16.0
PHI_MIN_SAMPLES = int(os.environ.get("CIN_PHI_MIN_SAMPLES", "10"))


class PhiAccrual:
    """Classic phi accrual (Hayashibara et al.) over contact
    inter-arrival times: phi = -log10(P(inter-arrival > elapsed))
    under a normal fit. sd is floored at max(0.25*mean, 0.5s):
    poll loops are near-periodic, and an unfloored tiny sd would
    make phi explode on ordinary jitter (false evictions). The
    floor is what makes thresholds 8/12/16 usable on a 1s poll.
    Unknown (<min samples) -> phi 0: legacy online() gate applies,
    a new miner is never phi-evicted before it has a history."""

    def __init__(self, min_samples=PHI_MIN_SAMPLES, window=200):
        self.min_samples = min_samples
        self.gaps = deque(maxlen=window)
        self.last = None

    def contact(self, now):
        if self.last is not None and now > self.last:
            self.gaps.append(now - self.last)
        self.last = now

    def phi(self, now):
        if self.last is None or len(self.gaps) < self.min_samples:
            return 0.0
        elapsed = now - self.last
        if elapsed <= 0:
            return 0.0
        mu = sum(self.gaps) / len(self.gaps)
        var = sum((g - mu) ** 2 for g in self.gaps) / len(self.gaps)
        sd = max(math.sqrt(var), 0.25 * mu, 0.5)
        z = (elapsed - mu) / (sd * math.sqrt(2.0))
        p = 0.5 * math.erfc(z)
        return -math.log10(max(p, 1e-300))

    def level(self, now):
        """0 ok / 1 stop-dispatch / 2 backup / 3 evict."""
        phi = self.phi(now)
        if phi > PHI_EVICT:
            return 3
        if phi > PHI_BACKUP:
            return 2
        if phi > PHI_STOP:
            return 1
        return 0


# --- 3. Bucket partition: slow->fast, proportional, discrete -------
def bucket_counts(speeds, layers, extras=None):
    """Discrete layer counts proportional to speed (Bucket
    Brigades partition), then local 1-layer moves while they cut
    the bottleneck stage time (count+extra)/speed. extras[i] =
    fixed layer-equivalents on stage i (embed/head). Every stage
    >= 1 layer; counts sum to layers. speeds must be slow->fast
    ordered by the caller (order is the mechanism: reverse order
    collapses throughput, GOD-EXPERIMENTS #1)."""
    n = len(speeds)
    if n == 0 or layers < n:
        return []
    extras = extras or [0.0] * n
    tot = sum(speeds)
    raw = [layers * s / tot for s in speeds]
    counts = [max(1, int(math.floor(r))) for r in raw]
    while sum(counts) > layers:
        i = max((i for i in range(n) if counts[i] > 1),
                key=lambda i: counts[i] - raw[i], default=None)
        if i is None:
            break
        counts[i] -= 1
    while sum(counts) < layers:
        i = max(range(n), key=lambda i: raw[i] - counts[i])
        counts[i] += 1

    def bottleneck(cs):
        return max((cs[i] + extras[i]) / speeds[i]
                   for i in range(n))

    improved = True
    while improved:            # discrete bottleneck descent
        improved = False
        cur = bottleneck(counts)
        for i in range(n):
            if counts[i] <= 1:
                continue
            for j in range(n):
                if i == j:
                    continue
                trial = list(counts)
                trial[i] -= 1
                trial[j] += 1
                if bottleneck(trial) < cur - 1e-12:
                    counts, improved = trial, True
                    break
            if improved:
                break
    return counts


def bottleneck_time(speeds, counts, extras=None):
    extras = extras or [0.0] * len(speeds)
    return max((counts[i] + extras[i]) / speeds[i]
               for i in range(len(speeds)))


# --- 4. Hong-Kung granularity pricing ------------------------------
# GEMM I/O lower bound: flops/byte ~ sqrt(M)/2 for a shard resident
# in M bytes (int8), so bytes/token = 2*params / (sqrt(M)/2)
# = 4*params/sqrt(M)  (propto 1/sqrt(M); GOD-EXPERIMENTS #2 ledger:
# 1B model, M=1MB -> 4MB/token, 64MB -> 0.5MB, 1GB -> 0.12MB).
HK_REF_BYTES = float(os.environ.get("ALKAID_HK_REF_MB", "4")) \
    * 1024 * 1024
HK_SURCHARGE_CAP = float(os.environ.get("ALKAID_HK_CAP", "4.0"))


def hk_bytes_per_token(shard_bytes, params=1e9):
    if shard_bytes <= 0:
        raise ValueError("shard_bytes > 0")
    return 4.0 * params / math.sqrt(shard_bytes)


def hk_surcharge(shard_bytes, ref_bytes=None):
    """Price multiplier for fine granularity: traffic per token
    relative to the reference shard size, sqrt(ref/M), floored at
    1 (coarse shards pay no discount -- the bound is a floor on
    cost, not a rebate schedule) and capped so a pathological
    micro-shard cannot price a job to infinity. Buyer-paid: the
    surcharge raises the job total that escrow/settle split; it
    mints nothing."""
    if not shard_bytes or shard_bytes <= 0:
        return 1.0
    ref = ref_bytes or HK_REF_BYTES
    if shard_bytes >= ref:
        return 1.0
    return min(HK_SURCHARGE_CAP, math.sqrt(ref / shard_bytes))


# --- Next batch: interface reservation only, NOT implemented -------
# TODO(god-batch-2) CRT/RNS channel sharding: split a GEMM across
#   residue channels (8x 8-bit moduli start, GOD-EXPERIMENTS #3);
#   channel count from the range bound |acc| < prod(moduli)/2 for
#   the actual k and bit widths; heterogeneous small hardware
#   holds single modulus channels. Needs a new shard dimension in
#   shard.py + wire format -- do not bolt onto layer blocks.
def crt_channels(k, a_bits, b_bits):
    raise NotImplementedError("CRT sharding: batch 2, interface only")


# TODO(god-batch-2) Assurance contract (cold-start pool): bonus ~=
#   participation cost, paid only on threshold success, funder's
#   contingent liability, zero-issuance closed (bonus escrowed by
#   funder up front, refunded on failure). Needs real market data
#   to calibrate bonus vs pivotal probability (GOD-EXPERIMENTS #7).
def assurance_pool(threshold, bonus_micro, funder):
    raise NotImplementedError("assurance contract: batch 2 only")


# TODO(god-batch-2) Dasgupta-Ghosh peer prediction: auditor reward
#   layer on top of spot-check audits; honest score 0.18 vs blind
#   ~0 in sim (#8). Needs auditor report channel + reference
#   distribution calibration before any reward attaches.
def dg_score(report, peer_report, peer_prediction):
    raise NotImplementedError("DG peer prediction: batch 2 only")
