"""整租/活期两档 + 防女巫并发校准 (see LEASE.md).

Core principle: rent verified concurrent capacity, not wallets.
- A capacity unit = 1 concurrent stream of a pinned model at a pinned
  context length, proven by simultaneous calibration/probe tasks.
- Whole-rent (整租) contracts bind to capacity units; one machine with
  N wallets must pass N units' worth of simultaneous probes or its SLA
  collapses and rent is deducted per the nonlinear curve.
- Spot (活期) is the default tier: per-task pay at a discount to the
  effective whole-rent rate, no SLA commitment either way.
- Whole-rent procurement is capped by buyer-purchased stable pool:
  no buyer, no lease (idle platform must not sign leases that Sybils
  can farm). Bond is charged per contract, not per person.
Stdlib only. State persists to a JSON file when configured.
"""
import json, os, random, threading, time, uuid
from dataclasses import dataclass, field, asdict

# --- tunable parameters (env override; final values pending HEXUXIU) ---
def _f(name, default):
    return float(os.environ.get(name, default))

PARAMS = {
    # spot pay = spot_discount x effective whole-rent rate.
    # Rationale: spot carries no SLA/bond and fills only leftover demand;
    # 0.6 keeps idle cards earning while making whole-rent clearly better
    # for miners who can commit. Range discussed 0.5-0.7.
    "spot_discount": _f("ALKAID_SPOT_DISCOUNT", 0.6),
    # SLA deduction curve thresholds (composite SLA score, 0..1)
    "sla_full": _f("ALKAID_SLA_FULL", 0.99),        # >= : full rent
    "sla_slope_floor": _f("ALKAID_SLA_SLOPE_FLOOR", 0.95),
    "sla_slope_per_pct": _f("ALKAID_SLA_SLOPE_PER_PCT", 0.05),  # -5% rent / -1% SLA
    "sla_spot_floor": _f("ALKAID_SLA_SPOT_FLOOR", 0.90),  # 0.90-0.95: spot rate
    # < sla_spot_floor or cheating: bond slashed + demoted to spot
    "bond_slash_frac": _f("ALKAID_BOND_SLASH_FRAC", 0.5),
    # Proven cheating slashes the WHOLE bond: with bond sized
    # m*G_seg (audit_params, m=500) a 50% slash would halve the
    # effective multiple to 250 (EV margin 2.5x -> 1.25x at
    # p=0.5%). SLA collapse keeps 50%; cheating is not SLA.
    "cheat_bond_slash_frac": _f("ALKAID_CHEAT_BOND_SLASH_FRAC", 1.0),
    # calibration / probe shape
    "probe_ctx_chars": int(_f("ALKAID_PROBE_CTX_CHARS", 8000)),
    "probe_max_tokens": int(_f("ALKAID_PROBE_MAX_TOKENS", 256)),
    "probe_timeout_s": _f("ALKAID_PROBE_TIMEOUT_S", 120),
    "probe_interval_s": _f("ALKAID_PROBE_INTERVAL_S", 1800),
    # a probe stream counts as passed if it finishes within this multiple
    # of the calibrated single-unit time (batching slows each stream some)
    "probe_time_factor": _f("ALKAID_PROBE_TIME_FACTOR", 2.5),
    # scheduling: spot miners wait this long before taking a task that an
    # online leased miner could serve (leased capacity gets first pick)
    "spot_grace_s": _f("ALKAID_SPOT_GRACE_S", 2.0),
}

def rent_factor(sla, cheating=False, p=PARAMS):
    """Fraction of contracted rent actually paid for a window.
    Returns (factor, bond_slash_frac, demote_to_spot)."""
    if cheating:
        return 0.0, p["cheat_bond_slash_frac"], True
    if sla < p["sla_spot_floor"]:
        return 0.0, p["bond_slash_frac"], True
    if sla >= p["sla_full"]:
        return 1.0, 0.0, False
    if sla >= p["sla_slope_floor"]:
        missing_pct = (p["sla_full"] - sla) * 100
        return max(0.0, 1.0 - missing_pct * p["sla_slope_per_pct"]), 0.0, False
    return p["spot_discount"], 0.0, False   # 0.90-0.95: paid at spot rate

@dataclass
class Offer:
    id: str; miner_id: str; owner: str; model: str
    capacity_units: int            # concurrent streams promised
    price_micro_per_hour: int      # miner-set whole-rent price
    bond_micro: int                # per-contract bond
    window_start: float; window_end: float
    ctx_chars: int = 8000
    status: str = "open"           # open | accepted | expired | cancelled
    created: float = field(default_factory=time.time)

@dataclass
class Contract:
    id: str; offer_id: str; miner_id: str; owner: str; model: str
    capacity_units: int; price_micro_per_hour: int; bond_micro: int
    window_start: float; window_end: float; ctx_chars: int = 8000
    status: str = "active"         # active | settled | demoted
    # SLA counters
    probes_sent: int = 0; probes_passed: int = 0
    tasks_done: int = 0; tasks_failed: int = 0
    online_s: float = 0.0; window_s: float = 0.0
    latencies_s: list = field(default_factory=list)   # TTFT+TPOT proxy: task s
    fingerprint_ok: int = 0; fingerprint_bad: int = 0
    cheating: bool = False
    calibrated_unit_s: float = 0.0  # seconds for one unit at calibration
    last_probe_at: float = 0.0
    settled_micro: int = 0; bond_slashed_micro: int = 0

    def sla(self):
        """Composite SLA 0..1. Components with no samples are neutral (1.0)
        but a contract with zero probes cannot claim full SLA at settle:
        caller must run at least one probe round (enforced in settle)."""
        parts = []
        if self.probes_sent:
            parts.append(self.probes_passed / self.probes_sent)
        if self.tasks_done + self.tasks_failed:
            parts.append(self.tasks_done / (self.tasks_done + self.tasks_failed))
        if self.window_s > 0 and self.online_s > 0:
            parts.append(min(1.0, self.online_s / self.window_s))
        if self.fingerprint_ok + self.fingerprint_bad:
            parts.append(self.fingerprint_ok /
                         (self.fingerprint_ok + self.fingerprint_bad))
        return min(parts) if parts else 1.0

    def p95_latency_s(self):
        if not self.latencies_s: return None
        s = sorted(self.latencies_s)
        return s[min(len(s) - 1, int(0.95 * len(s)))]

class LeaseBook:
    """Offers, contracts, stable-pool cap, probe scheduling, settlement."""
    def __init__(self, store_path=None, stable_pool_micro=None):
        self.offers = {}; self.contracts = {}
        self.store_path = store_path
        # buyer-purchased stable pool cap (micro-ACU of rent liability).
        # Env ALKAID_STABLE_POOL_MICRO; default 0 = no buyer, no lease.
        self.stable_pool_micro = (int(os.environ.get(
            "ALKAID_STABLE_POOL_MICRO", "0")) if stable_pool_micro is None
            else stable_pool_micro)
        self._lock = threading.Lock()
        self._probe_tasks = {}   # task_id -> {contract_id, sent_at, batch}
        if store_path and os.path.exists(store_path):
            try:
                d = json.load(open(store_path))
                self.offers = {k: Offer(**v) for k, v in d.get("offers", {}).items()}
                self.contracts = {k: Contract(**v)
                                  for k, v in d.get("contracts", {}).items()}
            except Exception:
                pass

    def _save(self):
        if not self.store_path: return
        tmp = f"{self.store_path}.tmp{threading.get_ident()}"
        with open(tmp, "w") as f:
            json.dump({"offers": {k: asdict(v) for k, v in self.offers.items()},
                       "contracts": {k: asdict(v)
                                     for k, v in self.contracts.items()}}, f)
        os.replace(tmp, self.store_path)

    # --- offers / acceptance -------------------------------------------
    def publish_offer(self, miner_id, owner, model, capacity_units,
                      price_micro_per_hour, bond_micro,
                      window_start, window_end, ctx_chars=8000, now=None):
        now = time.time() if now is None else now
        if capacity_units < 1: raise ValueError("capacity_units >= 1")
        if price_micro_per_hour <= 0: raise ValueError("price > 0")
        if bond_micro < 0: raise ValueError("bond >= 0")
        if window_end <= window_start: raise ValueError("window_end > start")
        o = Offer(uuid.uuid4().hex[:12], miner_id, owner, model,
                  int(capacity_units), int(price_micro_per_hour),
                  int(bond_micro), float(window_start), float(window_end),
                  int(ctx_chars), created=now)
        with self._lock:
            self.offers[o.id] = o; self._save()
        return o

    def rent_liability_micro(self):
        """Total rent owed if all active contracts run full window."""
        total = 0
        for c in self.contracts.values():
            if c.status == "active":
                hours = max(0.0, c.window_end - c.window_start) / 3600
                total += int(c.price_micro_per_hour * hours)
        return total

    def accept_offer(self, offer_id, now=None, stake_checker=None,
                     bond_checker=None):
        """Accept only within buyer-purchased stable pool. This is the
        anti-idle-farm gate: no purchased demand -> no lease signed."""
        now = time.time() if now is None else now
        with self._lock:
            o = self.offers.get(offer_id)
            if o is None: raise KeyError("unknown offer")
            if o.status != "open": raise ValueError(f"offer {o.status}")
            hours = max(0.0, o.window_end - o.window_start) / 3600
            liability = int(o.price_micro_per_hour * hours)
            if self.rent_liability_micro() + liability > self.stable_pool_micro:
                raise ValueError(
                    "stable pool cap: buyer-purchased pool "
                    f"{self.stable_pool_micro} micro, liability would be "
                    f"{self.rent_liability_micro() + liability}")
            # C4: bond must exist and be backed by miner's on-chain stake
            # (slashable), not just a number in the offer. stake_checker
            # (owner_account -> stake micro) injected by gateway; without
            # it, bond>0 offers are refused (fail-closed).
            if o.bond_micro <= 0:
                raise ValueError("bond_micro must be > 0 (C4)")
            if stake_checker is None:
                raise ValueError("bond stake verification unavailable (C4)")
            # C4: bond really locked on-chain is the strong form;
            # stake-backing is the fallback when no bond checker.
            if bond_checker is not None:
                if not bond_checker(o):
                    raise ValueError("bond not locked on-chain (C4)")
            elif stake_checker(o.owner) < o.bond_micro:
                raise ValueError("miner on-chain stake < bond (C4)")
            o.status = "accepted"
            c = Contract(uuid.uuid4().hex[:12], o.id, o.miner_id, o.owner,
                         o.model, o.capacity_units, o.price_micro_per_hour,
                         o.bond_micro, o.window_start, o.window_end,
                         o.ctx_chars, window_s=max(0.0, o.window_end - o.window_start))
            self.contracts[c.id] = c; self._save()
            return c

    def active_contract_for_miner(self, miner_id, now=None):
        now = time.time() if now is None else now
        for c in self.contracts.values():
            if (c.miner_id == miner_id and c.status == "active"
                    and c.window_start <= now <= c.window_end):
                return c
        return None

    def leased_miners_online(self, net, model, now=None):
        now = time.time() if now is None else now
        out = []
        for c in self.contracts.values():
            if c.status != "active" or c.model != model: continue
            if not (c.window_start <= now <= c.window_end): continue
            m = net.miners.get(c.miner_id)
            if m and m.online(now): out.append(c)
        return out

    # --- calibration / simultaneous probes ------------------------------
    def probe_prompt(self, batch, i, ctx_chars, seed=None):
        # distinct long-context prompt per stream: forces real KV/compute,
        # cannot be answered from a cached/shared single run
        seed = seed or f"{batch}-{i}-{random.random()}"
        filler = ("摇光算力蜂群并发校准 " * (ctx_chars // 12 + 1))[:ctx_chars]
        return (f"[probe {seed}] 阅读以下文本后，用一句话总结并复述编号 {seed}：\n"
                + filler)

    def make_probe_round(self, net, contract_ids=None, now=None):
        """Create ONE simultaneous batch: every active contract gets
        capacity_units probe tasks at the same instant. Staggered probes
        would let one GPU serve many wallets sequentially; simultaneous
        full-concurrency is the whole point. Returns list of task dicts
        pre-assigned to miners (delivered via /miner/poll)."""
        now = time.time() if now is None else now
        from .core import Task
        batch = uuid.uuid4().hex[:8]
        made = []
        with self._lock:
            contracts = [c for c in self.contracts.values()
                         if c.status == "active"
                         and (contract_ids is None or c.id in contract_ids)]
            for c in contracts:
                c.last_probe_at = now
                for i in range(c.capacity_units):
                    seed = f"{batch}-{i}-{random.random()}"
                    t = Task(uuid.uuid4().hex[:12], "__probe__", c.model,
                             self.probe_prompt(batch, i, c.ctx_chars, seed),
                             PARAMS["probe_max_tokens"], kind="probe",
                             created=now)
                    t.miner_id = c.miner_id
                    t.assignments = {c.miner_id: now + PARAMS["probe_timeout_s"]}
                    t.assigned_at = now; t.status = "assigned"
                    net.tasks[t.id] = t
                    m = net.miners.get(c.miner_id)
                    if m: m.queue += 1
                    self._probe_tasks[t.id] = {"contract_id": c.id,
                        "sent_at": now, "batch": batch, "seed": seed}
                    c.probes_sent += 1
                    made.append({"task_id": t.id, "contract_id": c.id,
                                 "miner_id": c.miner_id, "batch": batch})
            self._save()
        return made

    def record_probe_result(self, task_id, ok, elapsed_s, now=None, answer=None):
        rec = self._probe_tasks.pop(task_id, None)
        if rec is None: return None
        c = self.contracts.get(rec["contract_id"])
        if c is None: return None
        # pass = finished, and (if calibrated) within time factor of the
        # single-unit calibration time. Serial Sybil streams finish late.
        passed = bool(ok)
        # C5: answer must echo this stream's unique seed (anti-cache/relay).
        if passed and rec.get("seed") and answer is not None:
            passed = rec["seed"] in answer
        if passed and c.calibrated_unit_s > 0:
            passed = elapsed_s <= c.calibrated_unit_s * PARAMS["probe_time_factor"]
        if passed: c.probes_passed += 1
        c.latencies_s.append(elapsed_s)
        self._save()
        return {"contract_id": c.id, "passed": passed, "sla": round(c.sla(), 4)}

    def sweep_probe_timeouts(self, net, now=None):
        """Probes past timeout count as failed (SLA hit), tasks cleaned."""
        now = time.time() if now is None else now
        failed = []
        for tid, rec in list(self._probe_tasks.items()):
            if now - rec["sent_at"] > PARAMS["probe_timeout_s"]:
                self.record_probe_result(tid, False,
                                         now - rec["sent_at"], now=now)
                t = net.tasks.pop(tid, None)
                if t:
                    m = net.miners.get(t.miner_id)
                    if m: m.queue = max(0, m.queue - 1)
                failed.append(tid)
        return failed

    def calibrate(self, contract_id, unit_seconds):
        """Entry calibration result: seconds for ONE capacity unit alone.
        Probe streams must each finish within probe_time_factor x this."""
        c = self.contracts[contract_id]
        c.calibrated_unit_s = float(unit_seconds); self._save()
        return c

    # --- settlement ------------------------------------------------------
    def settle_window(self, contract_id, now=None):
        """Compute rent for the elapsed window. Returns dict; caller pays
        via existing escrow/settle path (amount may be 0)."""
        now = time.time() if now is None else now
        with self._lock:
            c = self.contracts[contract_id]
            if c.status != "active":
                raise ValueError(f"contract {c.status}")
            if c.probes_sent == 0:
                raise ValueError("no probe round yet: cannot settle full SLA")
            elapsed_h = max(0.0, min(now, c.window_end) - c.window_start) / 3600
            gross = int(c.price_micro_per_hour * elapsed_h)
            sla = c.sla()
            factor, slash_frac, demote = rent_factor(sla, c.cheating)
            pay = int(gross * factor)
            slash = int(c.bond_micro * slash_frac)
            c.settled_micro = pay; c.bond_slashed_micro = slash
            c.status = "demoted" if demote else "settled"
            # C6: paid rent consumes the buyer-purchased pool.
            self.stable_pool_micro = max(0, self.stable_pool_micro - pay)
            self._save()
            return {"contract_id": c.id, "offer_id": c.offer_id,
                    "miner_id": c.miner_id,
                    "owner": c.owner, "model": c.model,
                    "elapsed_hours": round(elapsed_h, 4),
                    "gross_micro": gross, "sla": round(sla, 4),
                    "rent_factor": round(factor, 4), "pay_micro": pay,
                    "bond_micro": c.bond_micro, "bond_slashed_micro": slash,
                    "demoted_to_spot": demote,
                    "probes": f"{c.probes_passed}/{c.probes_sent}",
                    "p95_latency_s": c.p95_latency_s()}

    def public(self):
        return {"params": PARAMS,
                "stable_pool_micro": self.stable_pool_micro,
                "rent_liability_micro": self.rent_liability_micro(),
                "offers": [asdict(o) for o in self.offers.values()],
                "contracts": [{**asdict(c), "sla": round(c.sla(), 4),
                               "p95_latency_s": c.p95_latency_s()}
                              for c in self.contracts.values()]}
