"""Core logic: scheduler, verification, ledger. Stdlib only.

Scheduling (DESIGN.md 路线 2): lease + prefetch + speculative/hedged copies.
- Lease: every assignment carries lease_expires; expired leases are reclaimed
  and the task returns to the pool for another miner.
- Prefetch: poll(prefetch=N) hands out current+next tasks in one RTT, so the
  miner starts the next task immediately instead of waiting on the network.
- Hedge: a real task running past its expected duration (max_tokens / tok_s)
  may be copied to a second miner; first completion wins, later completions
  are duplicates and never paid (no double-pay).
- Fair scheduling: stride scheduling (deterministic lottery, DESIGN.md
  公平调度) over speed/reputation weights, plus a queue-depth gate, so the
  fastest miner takes the largest share but slow miners are not starved.
  Canaries are not issued below the reputation floor (already judged dead).
"""
import hashlib, json, random, re, time, uuid
from dataclasses import dataclass, field
from . import verified_core as vc
from .fingerprint import audit_verdict

MICRO = 1_000_000          # ledger unit: integer micro-credits (F* core is i64)
REWARD_RATE = 100_000      # credits_micro = out_tokens*quality_permille*rate/1e6
                           # == old float formula out/1e6*qw*CREDIT_PER_MTOK, in micro
CANARY_SLASH = 50.0
# --- AI Horde economics (DESIGN.md 待修正 1) ---
# Pricing by estimated duration, not claimed tokens: quote = base fee
# (prompt processing) + estimated_s * price/s, estimated from a per-model
# reference speed. Settlement pays min(actual token value, quote), so
# farming long output past the quote earns nothing extra.
MODEL_REF_TOK_S = {"embeddinggemma-2": 200.0, "qwen3-32b-a3b": 25.0,
                   "deepseek-v4.1-flash": 20.0,
                   # MiniCPM 全系列 + Qwen4（2026-12-27 注册，速度为
                   # 按激活参数的初版估计、未实测标定，矿工实测后修正）
                   "minicpm-1b": 120.0, "minicpm-2b": 80.0,
                   "minicpm-moe-8x2b": 50.0, "minicpm-s-1b": 120.0,
                   "minicpm3-4b": 55.0, "minicpm4-0.5b": 200.0,
                   "minicpm4-8b": 35.0, "minicpm4.1-8b": 35.0,
                   "minicpm-sala": 30.0, "minicpm5-1b": 130.0,
                   "minicpm5-2b": 85.0, "minicpm5-15b-a2.5b": 70.0,
                   "minicpm-v-4.0": 45.0, "minicpm-v-4.5": 30.0,
                   "minicpm-v-4.6": 100.0, "minicpm-v-4.7-1b": 90.0,
                   "minicpm-v-4.7-35b-a3b": 45.0, "minicpm-o-4.5": 25.0,
                   "minicpm-ocr-1.0": 100.0,
                   "qwen4-35b-a3b": 50.0, "qwen4-35b-a3b-fp8": 60.0}
QUOTE_BASE_CREDITS = 0.1
PRICE_PER_EST_S = 0.005
ONLINE_REWARD_CREDITS = 0.01     # per interval, qualified miners only
REQUEST_TAX_FLAT = 0.001         # burned per request, requester pays
REQUEST_TAX_RATE = 0.05          # + fraction of quote; hedge copy burns again

def estimate_price(model, max_tokens):
    """(estimated_s, quote_credits) for a task, f(max_tokens, model)."""
    est_s = max_tokens / MODEL_REF_TOK_S.get(model, 50.0)
    return est_s, QUOTE_BASE_CREDITS + est_s * PRICE_PER_EST_S

def sha(s: str) -> str: return hashlib.sha256(s.encode()).hexdigest()

# quality weight per model: benchmark-normalized, prevents tiny-model farming
MODEL_QUALITY = {"embeddinggemma-2": 0.2, "qwen3-32b-a3b": 1.0, "deepseek-v4.1-flash": 1.4,
                 # 初版占位权重（按激活规模粗分），待基准标定后修正
                 "minicpm-1b": 0.35, "minicpm-2b": 0.5, "minicpm-moe-8x2b": 0.7,
                 "minicpm-s-1b": 0.35, "minicpm3-4b": 0.65, "minicpm4-0.5b": 0.2,
                 "minicpm4-8b": 0.9, "minicpm4.1-8b": 0.95, "minicpm-sala": 0.9,
                 "minicpm5-1b": 0.45, "minicpm5-2b": 0.65,
                 "minicpm5-15b-a2.5b": 0.85, "minicpm-v-4.0": 0.65,
                 "minicpm-v-4.5": 0.95, "minicpm-v-4.6": 0.45,
                 "minicpm-v-4.7-1b": 0.5, "minicpm-v-4.7-35b-a3b": 1.0,
                 "minicpm-o-4.5": 0.95, "minicpm-ocr-1.0": 0.4,
                 "qwen4-35b-a3b": 1.2, "qwen4-35b-a3b-fp8": 1.2}
# restricted credits per 1M quality-weighted tokens (non-withdrawable;
# gateway-internal credit ledger, not an ACU price anchor)
CREDIT_PER_MTOK = 100.0

@dataclass
class Miner:
    id: str; owner: str; gpu: str; vram_gb: float; models: list
    tok_s: float = 50.0; latency_ms: float = 100.0; watts: float = 300.0
    reputation: float = 1.0; stake: float = 100.0; queue: int = 0
    last_seen: float = field(default_factory=time.time); done: int = 0; failed: int = 0
    canary_pass: int = 0; online_accum_s: float = 0.0
    sched_pass: float = 0.0       # stride-scheduling virtual time
    def online(self, now=None): return (now or time.time()) - self.last_seen < 30
    def weight(self, model, now=None):
        """Scheduling weight: tokens/joule x reputation x latency factor.
        0 = ineligible (wrong model, offline, below reputation floor)."""
        if model not in self.models or not self.online(now) or self.reputation < 0.3: return 0.0
        tpj = self.tok_s / max(self.watts, 1)
        return tpj * self.reputation * 100 / (100 + self.latency_ms)
    def score(self, model, now=None):
        w = self.weight(model, now)
        if w <= 0: return -1
        # tokens per joule is the objective; latency and queue penalize
        return w * 1000 / (1 + self.queue)

@dataclass
class Task:
    id: str; requester: str; model: str; prompt: str; max_tokens: int = 512
    kind: str = "real"            # real | canary (canary = known-answer audit)
    expected_hash: str = ""       # canary only, never sent to miner
    expected_text: str = ""       # canary only, never sent to miner
    miner_id: str = ""; status: str = "pending"; result: str = ""
    out_tokens: int = 0; created: float = field(default_factory=time.time)
    paid: bool = False
    # lease/hedge state: assignments maps miner_id -> lease_expires (epoch s).
    # miner_id stays the first assignee (back-compat); winner set on complete.
    assignments: dict = field(default_factory=dict)
    assigned_at: float = 0.0      # first assignment time, hedge clock start
    expected_s: float = 0.0       # expected duration from first assignee tok_s
    winner: str = ""
    est_s: float = 0.0; quote_credits: float = 0.0; tax_burned: float = 0.0
    fingerprint: dict = field(default_factory=dict)  # TOPLOC-style commitment

    @property
    def lease_expires(self):
        """Earliest live lease expiry, 0 if unassigned."""
        return min(self.assignments.values()) if self.assignments else 0.0

def _norm(s):
    return re.sub(r"[^0-9a-z\u4e00-\u9fff.\-]", "", str(s).lower())

def _canary_ok(text, t):
    if t.expected_text:
        return _norm(t.expected_text) in _norm(text)
    return sha(text.strip()) == t.expected_hash

_CANARY_CITIES = [("北京", "Beijing"), ("上海", "Shanghai"),
                  ("广州", "Guangzhou"), ("深圳", "Shenzhen"),
                  ("成都", "Chengdu"), ("杭州", "Hangzhou")]
_CANARY_WORDS = ["apple", "river", "mountain", "window", "garden",
                 "silver", "bridge", "forest", "harbor", "meadow"]

def make_canary_prompt(rng=None):
    """Realistic known-answer task. Returns (prompt, expected)."""
    rng = rng or random
    kind = rng.randrange(8)
    if kind == 0:
        a, b, c = rng.randint(12, 98), rng.randint(3, 19), rng.randint(2, 9)
        return (f"一家小店上午卖出 {a} 件商品，下午卖出 {b} 箱、每箱 {c} 件，"
                f"一共卖出多少件？只回答数字。", str(a + b * c))
    if kind == 1:
        a, b = rng.randint(120, 980), rng.randint(15, 95)
        return (f"What is {a} - {b} + {b * 2}? Answer with just the number.",
                str(a + b))
    if kind == 2:
        zh, en = rng.choice(_CANARY_CITIES)
        return (f"把「{zh}」翻译成英文，只回答译文。", en)
    if kind == 3:
        words = rng.sample(_CANARY_WORDS, 5)
        return ("Sort these words alphabetically and join with commas: "
                + ", ".join(words), ",".join(sorted(words)))
    if kind == 4:
        name = rng.choice(["小明", "小红", "阿强", "小丽"])
        age = rng.randint(18, 60)
        return (f'从这句话提取年龄，只回答数字："{name}今年{age}岁，'
                f'住在城里。"', str(age))
    if kind == 5:
        km = rng.randint(3, 40)
        return (f"{km} 公里等于多少米？只回答数字。", str(km * 1000))
    if kind == 6:
        a = rng.randint(20, 90)
        return (f"一件衣服原价 {a * 10} 元，打八折后多少钱？只回答数字。",
                str(a * 8))
    n = rng.randint(4, 12)
    return (f"用 Python 计算 sum(range({n})) 的结果，只回答数字。",
            str(n * (n - 1) // 2))

class Ledger:
    """Restricted gateway credits, integer micro-credits internally.

    Balances only change through the F* adjudication core (reward/canary)
    or explicit seed credit(); the core guarantees never-negative."""
    def __init__(self): self.bal = {}; self.log = []   # bal: user -> micro int
    def credit(self, user, amount, why):
        self.bal[user] = self.bal.get(user, 0) + round(amount * MICRO)
        self.log.append((time.time(), user, amount, why))
    def balance_micro(self, user): return self.bal.get(user, 0)
    def set_balance_micro(self, user, micro, why):
        delta = micro - self.bal.get(user, 0)
        self.bal[user] = micro
        self.log.append((time.time(), user, delta / MICRO, why))
        return delta / MICRO
    def slash(self, user, amount, why):
        # routed through adjudicate_canary so slash bounds are the proved ones
        _, _, new_bal = vc.adjudicate_canary(False, 1000, self.balance_micro(user),
                                             round(amount * MICRO))
        return -self.set_balance_micro(user, new_bal, why)
    def burn(self, user, amount, why):
        """Burn up to amount from balance (never negative); returns burned."""
        take_micro = min(max(round(amount * MICRO), 0), max(self.bal.get(user, 0), 0))
        if take_micro:
            self.bal[user] -= take_micro
            self.log.append((time.time(), user, -take_micro / MICRO, why))
        return take_micro / MICRO
    def balance(self, user): return self.bal.get(user, 0) / MICRO

class Network:
    def __init__(self, audit_rate=0.02, lease_factor=3.0, hedge_factor=1.0,
                 min_lease_s=5.0, max_copies=2, now_fn=time.time,
                 online_reward_interval_s=600.0,
                 online_reward_credits=ONLINE_REWARD_CREDITS,
                 request_tax_flat=REQUEST_TAX_FLAT,
                 request_tax_rate=REQUEST_TAX_RATE):
        self.miners = {}; self.tasks = {}; self.ledger = Ledger()
        self.audit_rate = audit_rate; self._n = 0
        self.lease_factor = lease_factor    # lease = expected * factor (+ slack)
        self.hedge_factor = hedge_factor    # hedge copy after expected * factor
        self.min_lease_s = min_lease_s
        self.max_copies = max_copies        # speculative copies cap (incl. first)
        self.now_fn = now_fn
        self.reclaimed = 0; self.hedged = 0; self.duplicates = 0
        self.online_reward_interval_s = online_reward_interval_s
        self.online_reward_credits = online_reward_credits
        self.request_tax_flat = request_tax_flat
        self.request_tax_rate = request_tax_rate
        self.tax_assessed = 0.0; self.tax_burned = 0.0; self.hedge_tax_burned = 0.0
        self.online_rewards = 0; self.online_reward_credits_paid = 0.0
        self._owner_last_online_reward = {}   # anti-Sybil: 1 reward/owner/interval
        self._sched_vtime = 0.0      # stride virtual time (join/idle clamp)
        self.sched_queue_cap = 2     # queue-depth gate: deeper queues yield
        self.sched_grace_s = 0.5     # absent chosen miner yields to poller

    def _now(self, now): return self.now_fn() if now is None else now
    def register(self, m: Miner):
        # H4: re-registering same id keeps reputation/history (no
        # whitewash after canary failure); different owner is hijack.
        old = self.miners.get(m.id)
        if old is not None:
            if old.owner != m.owner:
                raise ValueError("miner id owned by another owner")
            m.reputation = old.reputation; m.done = old.done
            m.failed = old.failed; m.canary_pass = old.canary_pass
            m.stake = old.stake; m.queue = old.queue
            m.online_accum_s = old.online_accum_s
            m.sched_pass = old.sched_pass
        # join at current virtual time: no catch-up monopoly for newcomers
        m.sched_pass = max(m.sched_pass, self._sched_vtime)
        self.miners[m.id] = m; return m
    def _burn_tax(self, t, hedge=False):
        tax = self.request_tax_flat + self.request_tax_rate * t.quote_credits
        self.tax_assessed += tax
        burned = self.ledger.burn(t.requester, tax,
                                  f"request-tax{'hedge' if hedge else ''}:{t.id}")
        t.tax_burned += burned; self.tax_burned += burned
        if hedge: self.hedge_tax_burned += burned
        return burned
    def submit(self, requester, model, prompt, max_tokens=512, now=None):
        t = Task(uuid.uuid4().hex[:12], requester, model, prompt, max_tokens,
                 created=self._now(now))
        t.est_s, t.quote_credits = estimate_price(model, max_tokens)
        self.tasks[t.id] = t
        self._burn_tax(t)          # request tax: burned, anti-spam/anti-inflation
        return t
    def _canary(self, miner, now):
        # H5: canary drawn from realistic task distribution (math,
        # extraction, translation, formatting) with known answer;
        # indistinguishable in shape from real user prompts.
        prompt, expected = make_canary_prompt()
        t = Task(uuid.uuid4().hex[:12], "__audit__", miner.models[0], prompt,
                 128, kind="canary", expected_hash=sha(_norm(expected)),
                 expected_text=expected, created=now)
        self.tasks[t.id] = t; return t

    def _expected_s(self, miner, task):
        return task.max_tokens / max(miner.tok_s, 0.1)

    def _reclaim(self, now):
        """Drop expired leases; task with no live lease returns to the pool."""
        for t in self.tasks.values():
            if t.status != "assigned" or not t.assignments: continue
            expired = [mid for mid, exp in t.assignments.items() if exp <= now]
            for mid in expired:
                del t.assignments[mid]
                if mid in self.miners:
                    m = self.miners[mid]; m.queue = max(0, m.queue - 1)
            if expired and not t.assignments:
                t.status = "pending"; t.miner_id = ""; t.assigned_at = 0.0
                t.expected_s = 0.0; self.reclaimed += 1

    def _assign(self, miner, t, now):
        expected = self._expected_s(miner, t)
        lease = now + max(self.min_lease_s, expected * self.lease_factor)
        if not t.assignments:  # first copy starts the hedge clock
            t.assigned_at = now; t.expected_s = expected; t.miner_id = miner.id
        else:
            self.hedged += 1
            if t.kind == "real": self._burn_tax(t, hedge=True)  # copy burns again
        t.assignments[miner.id] = lease
        t.status = "assigned"; miner.queue += 1
        return {"id": t.id, "model": t.model, "prompt": t.prompt,
                "max_tokens": t.max_tokens, "lease_expires": lease,
                "est_s": round(t.est_s, 3), "quote_credits": round(t.quote_credits, 6),
                "hedge": len(t.assignments) > 1}

    def _choose(self, eligible, model, now):
        """Stride scheduling: pick the eligible miner with the smallest
        virtual pass (tie: highest weight). Each assignment advances the
        winner's pass by 1/weight, so shares are proportional to
        speed/reputation but every eligible miner gets an exploration
        share -- slow cards earn instead of starving and leaving.
        Queue-depth gate: miners already holding sched_queue_cap tasks
        yield to shallower queues. Idle/new miners are clamped to
        vtime-1 so they get at most ~one catch-up task, no monopoly."""
        # freshness gate: a miner not seen for 10s must not block work
        # while others are actively polling (it re-enters on its next poll)
        fresh = [x for x in eligible if now - x.last_seen < 10]
        pool = fresh or eligible
        shallow = [x for x in pool if x.queue < self.sched_queue_cap]
        pool = shallow or pool
        floor = self._sched_vtime - 1.0
        def eff(x): return max(x.sched_pass, floor)
        chosen = min(pool, key=lambda x: (eff(x), -x.weight(model, now)))
        return chosen, eff(chosen), pool

    def _poll_one(self, miner, now):
        self._n += 1
        # canary reputation gate: below the floor the miner is already
        # judged dead (score -1, no real work); auditing it again only
        # burns audit rounds. At/above the floor canaries still flow.
        # H5: random trigger (not every Nth poll, which was predictable)
        if (miner.models and miner.reputation >= 0.3
                and random.random() < self.audit_rate):
            return self._assign(miner, self._canary(miner, now), now)
        cands = []
        for t in self.tasks.values():
            if t.kind != "real" or miner.score(t.model, now) <= 0: continue
            if miner.owner == t.requester: continue          # anti-wash
            if miner.id in t.assignments: continue           # already holds a copy
            if t.status == "pending":
                cands.append(t)
            elif (t.status == "assigned" and len(t.assignments) < self.max_copies
                  and t.expected_s > 0
                  and now >= t.assigned_at + t.expected_s * self.hedge_factor):
                cands.append(t)                              # hedge copy due
        if not cands: return None
        # pending before hedge copies (speculative work must not block real
        # work), oldest first within each class; stride-chosen eligible
        # miner wins (not simply the fastest -- that starved slow miners).
        # Try candidates in order: not being chosen for one task must not
        # idle the poller when it is chosen for the next (head-of-line).
        cands.sort(key=lambda x: (x.status != "pending", x.created))
        for t in cands:
            eligible = [x for x in self.miners.values()
                        if x.id not in t.assignments and x.owner != t.requester
                        and x.score(t.model, now) > 0]
            if not eligible: continue
            chosen, eff_pass, pool = self._choose(eligible, t.model, now)
            if chosen.id != miner.id and miner in pool:
                # WFQ fairness window: under backlog, any poller whose pass
                # is within one stride unit of the minimum may take work --
                # strict single-chosen serializes assignment through one
                # miner at a time. Pass accounting still bounds unfairness.
                eff_miner = max(miner.sched_pass, self._sched_vtime - 1.0)
                backlog = sum(x.status == "pending" for x in cands)
                if backlog > len(eligible) and eff_miner <= eff_pass + 1.0:
                    chosen, eff_pass = miner, eff_miner
            if chosen.id != miner.id:
                # work-conserving: never idle a present poller waiting for
                # an absent chosen miner (busy/offline/vanished). The poller
                # takes the task and its pass advances; the absent miner
                # keeps its low pass and is chosen again when it next polls.
                if miner in pool and now - chosen.last_seen > self.sched_grace_s:
                    eff_pass = max(miner.sched_pass, self._sched_vtime - 1.0)
                else:
                    continue
            miner.sched_pass = eff_pass + 1.0 / max(miner.weight(t.model, now), 1e-9)
            self._sched_vtime = max(self._sched_vtime, eff_pass)
            return self._assign(miner, t, now)
        return None

    def poll(self, miner_id, prefetch=0, now=None):
        """Miner pulls work (outbound only, no open ports).

        Default: one task dict or None (back-compat).
        prefetch=N: list of up to 1+N tasks (current + next), one RTT.
        """
        now = self._now(now)
        m = self.miners[miner_id]
        self._online_reward(m, now)
        m.last_seen = now
        self._reclaim(now)
        if prefetch and prefetch > 0:
            prefetch = min(int(prefetch), 8)  # M8 cap
            out = []
            for _ in range(1 + prefetch):
                t = self._poll_one(m, now)
                if t is None: break
                out.append(t)
            return out
        return self._poll_one(m, now)

    def _online_reward(self, m, now):
        """Small reward per interval of proven online time (AI Horde style,
        keeps supply from flickering). Anti-farm: only miners with a real
        completion or canary pass qualify -- pure idle polling earns and
        banks nothing; gaps >30s reset accumulation; one reward per owner
        per interval (Sybil miners under one owner don't multiply it).
        Payout adjudicated by the F* core like any reward."""
        gap = now - m.last_seen
        if gap > 30: m.online_accum_s = 0.0; return
        if gap <= 0: return
        m.online_accum_s += gap
        while m.online_accum_s >= self.online_reward_interval_s:
            m.online_accum_s -= self.online_reward_interval_s
            # M11: online reward requires real completed work + stake;
            # canary-only Sybils earn nothing.
            qualified = m.done > 0 and m.stake > 0
            last = self._owner_last_online_reward.get(m.owner, -1e18)
            if not qualified or now - last < self.online_reward_interval_s:
                if not qualified: m.online_accum_s = 0.0
                continue
            units = round(self.online_reward_credits * MICRO * 1_000_000
                          / (1000 * REWARD_RATE))
            v, new_bal = vc.adjudicate_reward(False, qualified,
                                              self.ledger.balance_micro(m.owner),
                                              units, 1000, REWARD_RATE)
            if v != vc.APPLIED: continue
            paid = self.ledger.set_balance_micro(m.owner, new_bal,
                                                 f"online-reward:{m.id}")
            self._owner_last_online_reward[m.owner] = now
            self.online_rewards += 1; self.online_reward_credits_paid += paid

    def complete(self, miner_id, task_id, text, out_tokens, now=None, fingerprint=None):
        now = self._now(now)
        t = self.tasks[task_id]; m = self.miners[miner_id]
        m.last_seen = now
        commitment = sha(f"{t.model}|{t.prompt}|{text}")
        if t.paid or t.status in ("done", "audited-ok", "audited-fail"):
            # no double-pay: hedge loser / replay; proved core decides
            self.duplicates += 1
            v, _ = vc.adjudicate_reward(True, True, self.ledger.balance_micro(m.owner),
                                        out_tokens, 1000, REWARD_RATE)
            return {"accepted": False, "duplicate": True,
                    "verdict": "duplicate" if v == vc.DUPLICATE else "rejected",
                    "commitment": commitment, "credits": 0}
        if miner_id not in t.assignments:
            return {"accepted": False, "duplicate": False, "credits": 0,
                    "commitment": commitment,
                    "error": "not assigned (lease expired or never held)"}
        if t.assignments[miner_id] <= now:
            self._reclaim(now)
            return {"accepted": False, "duplicate": False, "credits": 0,
                    "commitment": commitment, "error": "lease expired"}
        # winner (first completion): release every copy's queue slot
        for mid in t.assignments:
            if mid in self.miners:
                mm = self.miners[mid]; mm.queue = max(0, mm.queue - 1)
        t.assignments = {}; t.winner = miner_id
        t.result = text; t.out_tokens = out_tokens
        if fingerprint: t.fingerprint = fingerprint
        if t.kind == "canary":
            ok = _canary_ok(text, t)
            v, rep, bal = vc.adjudicate_canary(ok, round(m.reputation * 1000),
                                               self.ledger.balance_micro(m.owner),
                                               round(CANARY_SLASH * MICRO))
            if v == vc.APPLIED:
                m.reputation = rep / 1000
                self.ledger.set_balance_micro(m.owner, bal,
                                              f"canary-{'pass' if ok else 'fail'}:{t.id}")
            if ok: m.done += 1; m.canary_pass += 1
            else: m.failed += 1
            t.status = "audited-ok" if ok else "audited-fail"
            return {"accepted": ok, "commitment": commitment, "credits": 0}
        # real task: settlement decided by the F* core, not hand-written math.
        # real_demand excludes canary/audit and self-dealing (anti-wash).
        real_demand = t.requester != m.owner and t.requester != "__audit__"
        qw = MODEL_QUALITY.get(t.model, 0.5)
        # cap payable tokens at the quote: credits = tok*qw*REWARD_RATE/1e9
        if not t.quote_credits: t.est_s, t.quote_credits = estimate_price(t.model, t.max_tokens)
        cap_tokens = int(t.quote_credits * 1_000_000_000 / (qw * REWARD_RATE))
        payable = min(int(out_tokens), cap_tokens)
        v, new_bal = vc.adjudicate_reward(t.paid, real_demand,
                                          self.ledger.balance_micro(m.owner),
                                          payable, round(qw * 1000), REWARD_RATE)
        if v != vc.APPLIED:
            t.status = "rejected"
            return {"accepted": False, "verdict": "duplicate" if v == vc.DUPLICATE else "rejected",
                    "commitment": commitment, "credits": 0}
        credits = self.ledger.set_balance_micro(m.owner, new_bal, f"task:{t.id}")
        t.paid = True; m.done += 1; t.status = "done"
        return {"accepted": True, "commitment": commitment, "credits": credits,
                "est_s": round(t.est_s, 3), "quote_credits": round(t.quote_credits, 6),
                "capped": payable < int(out_tokens)}
    def audit_fingerprint(self, task_id, segment, tokens=None):
        """Spot-check a completed task's fingerprint segment. Mismatch is a
        canary failure for the winner: F* adjudicate_canary slashes rep/balance.
        tokens defaults to list(result text) (text-fallback fingerprints)."""
        t = self.tasks[task_id]
        if not t.fingerprint or t.winner not in self.miners:
            return {"ok": False, "reason": "no-fingerprint-or-winner"}
        v = audit_verdict(t.fingerprint, list(t.result) if tokens is None else tokens,
                          segment, task_id=t.id, prompt=t.prompt)
        if not v["ok"]:
            m = self.miners[t.winner]
            verdict, rep, bal = vc.adjudicate_canary(
                False, round(m.reputation * 1000),
                self.ledger.balance_micro(m.owner), round(CANARY_SLASH * MICRO))
            if verdict == vc.APPLIED:
                m.reputation = rep / 1000; m.failed += 1
                self.ledger.set_balance_micro(m.owner, bal, f"fp-audit-fail:{t.id}")
            t.status = "audited-fail"
        return v
    def stats(self):
        return {"miners_online": sum(m.online() for m in self.miners.values()),
                "tasks_done": sum(t.status == "done" for t in self.tasks.values()),
                "canary_fail": sum(t.status == "audited-fail" for t in self.tasks.values()),
                "credits_issued": round(sum(a for _,_,a,_ in self.ledger.log if a > 0), 4),
                "leases_reclaimed": self.reclaimed, "hedge_copies": self.hedged,
                "duplicate_completions": self.duplicates,
                "tax_assessed": round(self.tax_assessed, 6),
                "tax_burned": round(self.tax_burned, 6),
                "hedge_tax_burned": round(self.hedge_tax_burned, 6),
                "online_rewards": self.online_rewards,
                "online_reward_credits": round(self.online_reward_credits_paid, 6)}
