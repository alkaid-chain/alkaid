"""Audit economics: single source of truth (impl 4, HARD-METRICS 指标三).

Model (underlayer/HARD-METRICS.md): cheating gains G per segment
(the compute saved, bounded by the segment's payment share). A
segment is spot-checked with probability p and, when checked, a
fraction f of its leaves is recomputed. Detection probability for
a cheat polluting k leaves: p_det = p * (1 - (1-f)^k). A detected
cheat is slashed m * G (bond must cover it). Then

    EV(cheat) / G = 1 - p_det * m,   audit cost fraction = p * f.

Worst case k=1, f=1: p_det = p = cost, so EV<0 with cost<1%
exists iff m > 100, and at a chosen p it needs m > 1/p.
Chosen operating point: p = 0.5%, f = 1, m = 500
=> cost 0.5% (<1%), EV = 1 - 0.005*500 = -1.5 G.
m is a bond-sizing rule, not a hope: required bond >= m * G_seg,
i.e. roughly 500 segments' worth of payment locked. Whole-bond
slash on a proven cheat (shard_gateway._penalize_cheat) is what
realises m; a bond smaller than m*G_seg silently lowers m.

Spot （活期） zero-stake tier: bond = 0 => m = 0 => EV(cheat) = +G
at ANY p < 1. No audit rate fixes this short of p=1 (cost 100%).
That is the tier's security ceiling, stated plainly: spot is NOT
cheat-proof by economics; it is loss-capped by (a) a per-job gain
ceiling (only low-price work), (b) settlement exclusion + flagging
when a check does catch a cheat, (c) the on-chain earnings funnel
that auto-tops stake up to MIN_MINER_STAKE, after which the miner
is bonded and m > 0 applies. Anything above the ceiling must go
to a bonded miner. Fraud proofs (cin/fraud_proof.py) are the
second layer: zero standing cost, bounty paid out of the slash;
they raise p_det toward 1 for bonded work whenever one honest
watcher exists, but they cannot slash a zero bond either.

Zero issuance: slashes/bounties only redistribute locked bond;
nothing here mints ACU or marks anything redeemable.
"""
import os


def _f(name, default):
    return float(os.environ.get(name, default))


def _i(name, default):
    return int(os.environ.get(name, default))


# --- operating point (env-overridable; defaults are the policy) ---
P_AUDIT = _f("ALKAID_AUDIT_P", 0.005)        # spot-check rate per segment
F_LEAF = _f("ALKAID_AUDIT_F", 1.0)           # leaf fraction recomputed
M_SLASH = _f("ALKAID_SLASH_MULTIPLE", 500.0)  # slash = m * segment gain
# Spot zero-stake ceiling: max payment share (micro-ACU) one
# unbonded miner may earn from a single job. Anchored to the
# chain's MIN_MINER_STAKE (10_000 micro): one job's cheat gain
# never exceeds the stake the earnings funnel builds anyway.
SPOT_MAX_JOB_GAIN_MICRO = _i("ALKAID_SPOT_MAX_JOB_GAIN_MICRO", 10_000)
# Fraud-proof economics (cin/fraud_proof.py): bounty is this
# fraction of the slash; the rest compensates the buyer. 0.5 is
# sized by watcher cost: finding a cheat means recomputing the
# whole trace (N segments ~ N*G at payment value), so bounty
# 0.5*m*G = 250G covers jobs up to N=250 segments (current cap
# 64 tokens x 3 blocks = 192). At 0.1 it would cover only N=50
# and no rational watcher would look. Larger N needs frac or m
# raised -- a stated boundary, not a silent assumption. The
# challenger bond (forfeited on a false challenge) is at least
# the floor and at least 2x the disputed segment's value, so it
# covers arbitration + defender response cost.
BOUNTY_FRAC = _f("ALKAID_BOUNTY_FRAC", 0.50)  # see below
CHALLENGE_BOND_MIN_MICRO = _i("ALKAID_CHALLENGE_BOND_MIN_MICRO", 1_000)
CHALLENGE_BOND_SEG_MULT = _f("ALKAID_CHALLENGE_BOND_SEG_MULT", 2.0)


def validate(p=P_AUDIT, f=F_LEAF, m=M_SLASH):
    """Fail loudly if env overrides break the 指标三 inequalities."""
    if not (0 < p <= 1 and 0 < f <= 1 and m >= 0):
        raise ValueError(f"audit params out of range p={p} f={f} m={m}")
    if p * f >= 0.01:
        raise ValueError(f"audit cost p*f={p*f:.4%} >= 1% (指标三)")
    if p * m <= 1:
        raise ValueError(
            f"p*m={p*m} <= 1: cheating EV positive at k=1; "
            f"need m > {1/p:.0f} at p={p} (and m>100 for cost<1%)")
    return True


validate()


def audit_cost_frac(p=P_AUDIT, f=F_LEAF):
    """Expected audit recompute as a fraction of total compute."""
    return p * f


def p_detect(p=P_AUDIT, f=F_LEAF, k=1):
    return p * (1 - (1 - f) ** k)


def ev_cheat_per_g(p=P_AUDIT, f=F_LEAF, m=M_SLASH, k=1):
    """EV of cheating one segment, in units of its gain G."""
    return 1 - p_detect(p, f, k) * m


def required_m(p=P_AUDIT, f=F_LEAF, k=1):
    """Minimum slash multiple for EV<0 (strictly greater)."""
    return 1 / p_detect(p, f, k)


def cumulative_detect(p_det, n_segments):
    """P(caught at least once) cheating n segments in a row."""
    return 1 - (1 - p_det) ** n_segments


def required_bond_micro(gain_seg_micro, m=M_SLASH):
    """Bond that realises slash multiple m for this segment gain."""
    return int(m * max(0, gain_seg_micro) + 0.999999)


def max_gain_seg_micro(bond_micro, m=M_SLASH):
    """Largest segment gain a bond covers at multiple m (0 if m=0)."""
    if m <= 0 or bond_micro <= 0:
        return 0
    return int(bond_micro // m)


def effective_m(bond_micro, gain_seg_micro):
    if gain_seg_micro <= 0:
        return float("inf")
    return max(0, bond_micro) / gain_seg_micro


def classify(bond_micro, gain_seg_micro, job_gain_micro):
    """Tier decision for one miner on one job.

    Returns (tier, reason): 'bonded' (bond covers m*G_seg),
    'spot' (zero/insufficient bond but job gain under the spot
    ceiling -- m<target, EV may be positive, loss capped), or
    'reject' (gain above what this bond/ceiling can secure).
    A bond that exists but is too small for m is treated as spot
    for ceiling purposes and its real (lower) m is reported --
    never silently rounded up to the target.
    """
    bond_micro = max(0, int(bond_micro or 0))
    if bond_micro >= required_bond_micro(gain_seg_micro) \
            and bond_micro > 0:
        return "bonded", (f"bond {bond_micro} >= m*G_seg "
                          f"{required_bond_micro(gain_seg_micro)} "
                          f"(m={M_SLASH:g}, p={P_AUDIT:g}, "
                          f"EV={ev_cheat_per_g():.2f}G)")
    if job_gain_micro <= SPOT_MAX_JOB_GAIN_MICRO:
        m_eff = effective_m(bond_micro, gain_seg_micro)
        return "spot", (f"spot zero/low-stake tier: m_eff={m_eff:.3g} "
                        f"(target {M_SLASH:g}); cheat EV "
                        f"{ev_cheat_per_g(m=m_eff):+.2f}G -- NOT "
                        f"economically cheat-proof; job gain "
                        f"{job_gain_micro} <= ceiling "
                        f"{SPOT_MAX_JOB_GAIN_MICRO} micro caps loss")
    return "reject", (f"job gain {job_gain_micro} micro exceeds spot "
                      f"ceiling {SPOT_MAX_JOB_GAIN_MICRO} and bond "
                      f"{bond_micro} < required "
                      f"{required_bond_micro(gain_seg_micro)} "
                      f"(m={M_SLASH:g} x G_seg {gain_seg_micro}); "
                      f"bonded miner required")


def slash_micro(bond_micro, gain_seg_micro, m=M_SLASH):
    """Slash on a proven cheat: m*G_seg, capped at the bond."""
    return min(max(0, int(bond_micro)),
               required_bond_micro(gain_seg_micro, m))


def bounty_micro(slash):
    return int(slash * BOUNTY_FRAC)


def challenge_bond_micro(gain_seg_micro):
    return max(CHALLENGE_BOND_MIN_MICRO,
               int(CHALLENGE_BOND_SEG_MULT * max(0, gain_seg_micro)))
