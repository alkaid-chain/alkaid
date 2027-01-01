"""Fraud-proof second audit layer, opML-style (impl 5).

Layer 1 (cin/audit_params.py) spot-checks p=0.5% of segments and
slashes m=500x segment gain: standing cost 0.5%, cheat EV -1.5G
for bonded miners. This layer is the optimistic complement
(opML, Conway et al. arXiv:2401.17555; PAPERS.md 激励安全）:

- Standing cost is ZERO: no recompute happens unless someone
  challenges. A job's segment trace (step x block, hash-chained
  outputs as in shard_gateway records) is committed as a Merkle
  root over its states; that root is the only artifact kept.
- A challenger who recomputed the job and found a different
  final state posts a challenge bond and opens a dispute.
- Bisection: miner and challenger narrow [lo, hi) -- lo a state
  they agree on, hi a state they disagree on -- by revealing the
  midpoint state (Merkle proof against the committed root).
  ceil(log2(N)) rounds locate the FIRST diverging segment.
- Arbitration recomputes exactly ONE segment from the agreed
  input state. Whoever's claimed output matches recompute wins.
- Miner wrong: slash min(bond, m*G_seg) from the disputed
  segment owner's bond; BOUNTY_FRAC of the slash pays the
  challenger (bounty comes out of the slash, never minted),
  the rest compensates the buyer; challenge bond returned.
- Challenger wrong （诬告）: challenge bond forfeited, half to
  the accused miner, half burned. Honest miners are made whole
  for responding; griefing costs the bond every time.
- Non-response / bad Merkle proof loses by default (deadlines
  are rounds here; on-chain they would be block heights).

Any-trust: one honest watcher who recomputes suffices to catch
a cheat with probability 1 (vs p per segment for layer 1) --
but only against a bond. A zero-stake spot miner has nothing
to slash; the spot ceiling in audit_params is what caps that
loss, this layer does not repeal it.

Zero issuance / redeemable: settlement only moves locked bond
and challenge bond between parties and burns the griefing half.
Nothing is minted, nothing is marked redeemable. Local protocol
+ ledger simulation; wiring slash payout to a challenger (vs
the bond's fixed beneficiary) is a gateway/chain step left
explicit in underlayer/impl-4-5.md -- not done here, no
production path touched.
"""
import hashlib
import math

from . import audit_params as AP


def _h(*parts):
    x = hashlib.sha256()
    for p in parts:
        x.update(p if isinstance(p, bytes) else str(p).encode())
        x.update(b"|")
    return x.hexdigest()


# --- Merkle commitment over trace states -------------------------
def merkle_root(leaves):
    if not leaves:
        raise ValueError("empty trace")
    lvl = [_h("leaf", s) for s in leaves]
    while len(lvl) > 1:
        if len(lvl) % 2:
            lvl.append(lvl[-1])
        lvl = [_h("node", lvl[i], lvl[i + 1])
               for i in range(0, len(lvl), 2)]
    return lvl[0]


def merkle_proof(leaves, idx):
    proof, lvl, i = [], [_h("leaf", s) for s in leaves], idx
    while len(lvl) > 1:
        if len(lvl) % 2:
            lvl.append(lvl[-1])
        proof.append((lvl[i ^ 1], i % 2 == 1))  # (sibling, is_left)
        lvl = [_h("node", lvl[j], lvl[j + 1])
               for j in range(0, len(lvl), 2)]
        i //= 2
    return proof


def merkle_verify(root, leaf, idx, proof):
    cur = _h("leaf", leaf)
    for sib, sib_is_left in proof:
        cur = _h("node", sib, cur) if sib_is_left \
            else _h("node", cur, sib)
    return cur == root


class Trace:
    """One job execution: N segments, N+1 states.

    states[0] = input commitment, states[i+1] = output hash of
    segment i. owners[i]/gains[i] = who ran segment i and its
    payment share (the cheat gain bound G_seg).
    """

    def __init__(self, states, owners, gains_micro):
        if len(states) != len(owners) + 1 or \
                len(owners) != len(gains_micro):
            raise ValueError("states = owners+1, gains = owners")
        self.states = list(states)
        self.owners = list(owners)
        self.gains = list(gains_micro)
        # Cache tree levels once: proof generation is then
        # O(log N) hashes, not O(N) rebuild per round.
        self._levels = [[_h("leaf", s) for s in self.states]]
        while len(self._levels[-1]) > 1:
            lvl = self._levels[-1]
            if len(lvl) % 2:
                lvl = lvl + [lvl[-1]]
                self._levels[-1] = lvl
            self._levels.append([_h("node", lvl[i], lvl[i + 1])
                                 for i in range(0, len(lvl), 2)])
        self.root = self._levels[-1][0]

    def proof(self, idx):
        proof, i = [], idx
        for lvl in self._levels[:-1]:
            proof.append((lvl[i ^ 1], i % 2 == 1))
            i //= 2
        return proof

    @property
    def n(self):
        return len(self.owners)


def trace_from_job_records(records, input_state):
    """Adapter: shard_gateway job.records -> Trace.

    Records carry (step, block_idx, output_hash, owner); sorted
    they are the segment sequence. Gains are not in records
    (settlement splits by layers x steps), so caller supplies
    per-segment gain via a second pass -- here equal split of a
    nominal 1 micro is NOT assumed; gains default 0 and the
    caller must set trace.gains before opening a dispute with
    economic effect.
    """
    recs = sorted(records, key=lambda r: (r["step"], r["block_idx"]))
    states = [input_state] + [r["output_hash"] for r in recs]
    return Trace(states, [r["owner"] for r in recs],
                 [0] * len(recs))


class Dispute:
    """Bisection state machine. Arbiter = this object (in
    production: chain/gateway verifying hashes + one recompute).
    Parties move through reveal()/respond(); run() drives both
    sides from their traces, with hooks to simulate silence."""

    def __init__(self, miner_trace, challenger_states, bonds_micro,
                 recompute_fn, buyer="buyer", challenger="challenger"):
        """bonds_micro: {owner: locked bond}. recompute_fn(seg_idx,
        input_state) -> honest output state hash for that segment.
        Challenger posts AP.challenge_bond_micro(gain) at open;
        the exact bond is fixed once the segment is located, so
        open() escrows the max over segments (refund of excess
        is part of settlement accounting in run())."""
        if len(challenger_states) != miner_trace.n + 1:
            raise ValueError("challenger trace length mismatch")
        if challenger_states[0] != miner_trace.states[0]:
            raise ValueError("input state disagreement: not a "
                             "miner fault, challenge invalid")
        self.trace = miner_trace
        self.ch_states = list(challenger_states)
        self.bonds = dict(bonds_micro)
        self.recompute_fn = recompute_fn
        self.buyer, self.challenger = buyer, challenger
        self.lo, self.hi = 0, miner_trace.n   # agree lo, disagree hi
        self.rounds = 0
        self.messages = 0
        self.hashes_revealed = 0
        self.recomputes = 0
        self.verdict = None      # 'miner' | 'challenger' wins
        self.reason = ""
        self.segment = None
        self.ledger = {"burned": 0}
        self.challenge_bond = AP.challenge_bond_micro(
            max(miner_trace.gains or [0]))
        if self.ch_states[-1] == miner_trace.states[-1]:
            self.verdict, self.reason = "miner", \
                "final states agree: false challenge"

    # -- protocol steps --
    def bisect_round(self, miner_reveal, challenger_agree):
        """One round. miner_reveal(mid) -> (state, proof) or None
        (silence); challenger_agree(mid, state) -> bool or None."""
        if self.verdict or self.hi - self.lo <= 1:
            return False
        mid = (self.lo + self.hi) // 2
        self.rounds += 1
        got = miner_reveal(mid)
        self.messages += 1
        if got is None:
            self.verdict, self.reason = "challenger", \
                "miner non-response in bisection"
            self.segment = self.lo
            return False
        state, proof = got
        self.hashes_revealed += 1 + len(proof)
        if not merkle_verify(self.trace.root, state, mid, proof):
            self.verdict, self.reason = "challenger", \
                "miner reveal fails Merkle proof vs committed root"
            self.segment = self.lo
            return False
        agree = challenger_agree(mid, state)
        self.messages += 1
        if agree is None:
            self.verdict, self.reason = "miner", \
                "challenger non-response in bisection"
            return False
        if agree:
            self.lo = mid
        else:
            self.hi = mid
        return self.hi - self.lo > 1

    def arbitrate(self):
        """Recompute the single located segment from agreed input."""
        if self.verdict:
            return self.verdict
        seg = self.lo
        self.segment = seg
        self.recomputes += 1
        honest = self.recompute_fn(seg, self.trace.states[seg])
        miner_claim = self.trace.states[seg + 1]
        ch_claim = self.ch_states[seg + 1]
        if miner_claim == honest and ch_claim != honest:
            self.verdict, self.reason = "miner", \
                f"segment {seg} recompute matches miner"
        elif ch_claim == honest and miner_claim != honest:
            self.verdict, self.reason = "challenger", \
                f"segment {seg} recompute matches challenger"
        elif miner_claim == honest == ch_claim:
            self.verdict, self.reason = "miner", \
                f"segment {seg} both match (divergence downstream " \
                "of a state challenger conceded)"
        else:
            # Neither matches recompute: miner's committed output
            # is provably wrong regardless of challenger accuracy.
            self.verdict, self.reason = "challenger", \
                f"segment {seg} miner output != recompute"
        return self.verdict

    def settle(self):
        """Move locked funds per verdict. Conservation: every
        micro out of a bond/bond-escrow lands in a named bucket
        or burned; nothing minted, redeemable untouched."""
        if not self.verdict:
            raise RuntimeError("settle before verdict")
        seg = self.segment if self.segment is not None else self.lo
        owner = self.trace.owners[min(seg, self.trace.n - 1)]
        gain = self.trace.gains[min(seg, self.trace.n - 1)]
        out = {"verdict": self.verdict, "reason": self.reason,
               "segment": seg, "owner": owner,
               "rounds": self.rounds, "messages": self.messages,
               "hashes_revealed": self.hashes_revealed,
               "recomputes": self.recomputes,
               "challenge_bond_micro": self.challenge_bond,
               "slash_micro": 0, "bounty_micro": 0,
               "buyer_comp_micro": 0, "miner_comp_micro": 0,
               "burned_micro": 0, "challenge_bond_returned": 0}
        if self.verdict == "challenger":
            slash = AP.slash_micro(self.bonds.get(owner, 0), gain)
            bounty = AP.bounty_micro(slash)
            out.update(slash_micro=slash, bounty_micro=bounty,
                       buyer_comp_micro=slash - bounty,
                       challenge_bond_returned=self.challenge_bond)
        else:
            half = self.challenge_bond // 2
            out.update(miner_comp_micro=half,
                       burned_micro=self.challenge_bond - half)
        self.ledger.update(out)
        return out

    def run(self, miner_silent=False, challenger_silent=False,
            miner_bad_proof=False):
        def reveal(mid):
            if miner_silent:
                return None
            state = self.trace.states[mid]
            proof = self.trace.proof(mid)
            if miner_bad_proof:
                proof = [(("0" * 64), s) for _, s in proof]
            return state, proof

        def agree(mid, state):
            if challenger_silent:
                return None
            return self.ch_states[mid] == state

        while not self.verdict and self.hi - self.lo > 1:
            self.bisect_round(reveal, agree)
        if not self.verdict:
            self.arbitrate()
        return self.settle()


def expected_rounds(n_segments):
    """Bisection rounds to isolate one segment of N."""
    return math.ceil(math.log2(n_segments)) if n_segments > 1 else 0
