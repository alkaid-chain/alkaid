"""Shard pipeline scheduling for the gateway (batch 6).

A shard job = greedy generation where each step flows through a
pipeline of blocks [a,b) of layers, each block run by a (different)
miner. First block embeds token ids, last block returns the greedy
next token. Gateway only routes activation bytes + hashes; it needs
no weights unless it audits by reference recompute
(CIN_SHARD_CACHE set). Without a reference cache, audits are
dispatched to a second miner covering the same range and hashes are
compared -- verification is recompute-and-compare either way, and a
1-bit deviation fails.

Async audit (optimistic delivery): a block result is accepted and
the pipeline advances immediately; audits run in parallel and never
block delivery -- redundant-miner audits are dispatched to another
miner, reference recompute runs in a background thread. Settlement
is held until every audit of the job passes. Audit failure is
post-hoc: miner flagged (cheats += 1), declared bond slashed
on-chain, the job result marked invalid (valid=False; a still
running job stops as status="invalid"), and the cheater's records
are excluded from settlement.

Hop integrity: every block task carries input_hash plus the hash
chain proof of the previous block (prev_hash, prev_prev_hash,
prev_input_hash); the receiving miner verifies the input bytes
against both before computing and rejects (POST /shard/reject) on
mismatch, so an input cannot be altered in transit. The gateway
redispatches on reject and reassigns after repeated rejects or a
dispatch timeout (CIN_SHARD_TASK_S, default 300s), so an input
cannot be silently dropped either. Completions must report the
input_hash actually used and the output_hash; the gateway rejects
a completion whose claimed hashes do not match.
Settlement: per-miner escrow/settle on-chain proportional to
layers x steps (existing chain worker), non-redeemable source only.

Jacobi/Lookahead mode (impl-2, cin/jacobi.py): with jacobi_window
W > 0 (submit param, or CIN_SHARD_JACOBI_WINDOW env default), each
step is one whole-block iteration: the pipeline input is
locked+guess (W guess rows travel together), the head block returns
next_tokens = argmax at EVERY position (committed in the hash
chain alongside logits_hash, so audits verify it bit-exactly), and
the gateway locks accepted-prefix + bonus token (>= 1 per pass,
exact greedy prefix) and refills the window from the Jacobi
trajectory / n-gram pool.  Output is token-identical to serial
mode; only the number of pipeline traversals changes.  W = 0 is
the original serial protocol, byte-identical on the wire.

God batch 1 (cin/god_mech.py): stage hedge -- a block running
past its stage p95 gets one copy to another miner covering the
range, hard-capped at +5% extra requests by token bucket;
first completion wins, loser is audit evidence, settlement pays
the winner once. Phi accrual on contact gaps replaces fixed
liveness timeouts for dispatch: phi>8 stop-dispatch, phi>12
backup copy, phi>16 evict (idle/stale only; busy miners are
never evicted mid-block). Hong-Kung granularity surcharge
(<4MB shards) enters price_micro via shard_bytes.
"""
import base64, json, os, random, struct, threading, time, uuid

from . import shard as S
from . import audit_params as AP
from . import profile_sched as PS
from . import jacobi as J
from . import god_mech as GM

# int8 bytes per layer (attn q/k/v/o + mlp gate/up/down), for the
# Hong-Kung granularity ledger: ~27MiB/layer, so layer blocks are
# far above the 4MB surcharge threshold today; sub-layer shards
# would price in automatically via price_micro(shard_bytes=...).
LAYER_BYTES_EST = S.H * (S.NQ * S.HD + 2 * S.NKV * S.HD
                         + S.NQ * S.HD) + 3 * S.H * S.INTER


class ShardMiner:
    def __init__(self, mid, owner, ranges, embed, head,
                 bond_contract_id=None, endpoint=None, profile=None,
                 bond_micro=0, jacobi=False, comp=False, batch=False):
        # jacobi: miner returns next_tokens for Jacobi head tasks
        # (impl-2).  Only the head block needs it; Jacobi jobs fail
        # closed at submit if no capable head miner is online.
        self.jacobi = bool(jacobi)
        # comp: miner speaks ALC1 wire compression (impl-3);
        # gateway only compresses when CIN_SHARD_COMP=1 too
        # (grey switch, default off; hashes stay canonical).
        self.comp = bool(comp)
        # batch: miner accepts shard_batch microbatch tasks
        # (segmented attention; per-job outputs bit-identical to
        # solo runs). Batch-lane jobs only pool onto batch miners;
        # everyone else keeps the serial protocol byte-identical.
        self.batch = bool(batch)
        self.id, self.owner = mid, owner
        self.profile = profile  # PS.MinerProfile or None
        self.ranges = [tuple(r) for r in ranges]
        self.embed, self.head = bool(embed), bool(head)
        self.bond_contract_id = bond_contract_id
        # Locked bond amount if known at register time; 0/unknown
        # means tier classification cannot credit m (see submit).
        self.bond_micro = int(bond_micro or 0)
        # Direct endpoint for decentralized clients (discovery only:
        # execution/settlement then bypass this gateway). None =
        # poll-only miner behind NAT, not directly callable.
        self.endpoint = endpoint
        self.last_seen = time.time()
        self.phi = GM.PhiAccrual()   # contact inter-arrival tracker
        self.queue = []          # pending block tasks (dicts)
        self.done = 0
        self.cheats = 0
        self.audit_timeouts = 0
        self.hop_rejects = 0

    def online(self, now=None):
        return (now or time.time()) - self.last_seen < 60

    def covers(self, a, b, embed, head):
        # Any sub-block of the registered ranges is claimable: a
        # 0:24 miner can take 0:8, and 0:8+8:16 can take 0:16.
        # Exact-match-only stranded whole-model miners (external
        # miner report 2027-01-01).
        cur = a
        for x, y in sorted(self.ranges):
            if x <= cur < y:
                cur = y
                if cur >= b:
                    break
        return (cur >= b
                and (not embed or self.embed)
                and (not head or self.head))


class ShardJob:
    def __init__(self, tokens, n_new, blocks, bits, audit_rate,
                 audit_all=False, seed=None, jacobi_window=0,
                 batch_lane=False):
        self.id = uuid.uuid4().hex[:12]
        self.tokens = list(tokens)
        self.prompt_len = len(tokens)
        self.n_new = n_new
        self.blocks = [tuple(b) for b in blocks]
        self.bits = bits
        self.audit_rate = audit_rate
        self.audit_all = audit_all
        self.rng = random.Random(seed)
        self.status = "running"   # running|done|failed
        self.error = ""
        self.step = 0
        self.block_idx = 0
        self.prev_hash = ""
        self.chain_head = ""
        self.cur_input = None     # wire bytes for current block
        self.assigned = {}        # block_idx -> miner_id
        self.records = []         # per block execution record
        self.audits = []          # audit outcomes
        self.cheat_events = []
        self.settlements = []
        self.pending_auditor = None  # compat: latest auditor
        self.pending_audits = {}   # (step, block_idx) -> audit info
        self.deferred_audits = []  # records awaiting retro-audit
        self.settle_held = False
        self.settled = False
        self.valid = True          # False once any audit fails
        self.invalid_reason = ""
        self.hop_rejects = []      # input hash-chain rejections
        self.block_dispatched_at = None
        self.checkpoint = PS.PipelineCheckpoint()  # Petals dual cache
        self.resume_events = []
        self.plan = None        # profile-sched plan if submit_auto
        # Jacobi/Lookahead (impl-2): tokens = locked prefix only;
        # guess = window ahead of it, dispatched together with it.
        self.jacobi_window = int(jacobi_window or 0)
        self.guess = []
        self.jacobi_pool = None
        self.jacobi_history = []  # per-iteration accepted/locked
        if self.jacobi_window > 0:
            self.jacobi_pool = J.NGramPool()
            self.jacobi_pool.harvest(self.tokens)
            self.guess = J._initial_guess(
                self.tokens, min(self.jacobi_window, n_new),
                self.jacobi_pool, "pool")
        # Microbatch lane (opt-in per job): blocks may wait in a
        # per-miner pool and merge with other batch-lane jobs into
        # one segmented task. Latency lane (default) never pools.
        self.batch_lane = bool(batch_lane)
        self.batched_blocks = 0
        self.block_rejects = 0     # rejects for current block
        self.hedge = None          # live hedge/backup copy info
        self.hedge_events = []     # dispatched copies + outcomes
        self.created = time.time()
        self.finished = None
        self.cond = threading.Condition()


class ShardBook:
    def __init__(self, reference_cache=None, tokenizer=None,
                 task_timeout_s=None, audit_timeout_s=None):
        self.miners = {}
        self.jobs = {}
        self.lock = threading.RLock()
        self.task_timeout_s = float(
            task_timeout_s if task_timeout_s is not None
            else os.environ.get("CIN_SHARD_TASK_S", "300"))
        self.audit_timeout_s = float(
            audit_timeout_s if audit_timeout_s is not None
            else os.environ.get("CIN_AUDIT_TIMEOUT_S", "600"))
        self._ref = None
        self._ref_cache = reference_cache or os.environ.get(
            "CIN_SHARD_CACHE")
        # god batch 1: stage hedge (p95 trigger, +5% hard budget)
        # + phi-accrual liveness (8 stop / 12 backup / 16 evict)
        self.hedge_budget = GM.HedgeBudget()
        self.stage_latency = GM.StageLatency()
        self.phi_backups = 0
        self.evictions = []
        self.tokenizer = tokenizer
        self._tok_path = os.environ.get("CIN_SHARD_TOKENIZER")
        # Microbatch pool: key (miner_id, a, b, embed, head, bits)
        # -> [{job, queued_at}]. Flush at MAX_ROWS total rows or
        # oldest entry older than WAIT_MS (checked on dispatch /
        # poll / sweep). CIN_SHARD_BATCH=0 disables pooling.
        self._batch_pool = {}
        self.batch_max_rows = int(os.environ.get(
            "CIN_SHARD_BATCH_MAX_ROWS", "128"))
        self.batch_wait_s = float(os.environ.get(
            "CIN_SHARD_BATCH_WAIT_MS", "50")) / 1000.0

    # -- reference (audit recompute) --
    def reference(self):
        if self._ref is None and self._ref_cache and os.path.exists(
                os.path.join(self._ref_cache, "manifest.json")):
            self._ref = S.ShardWeights(self._ref_cache)
            self._ref.release_each_layer = True  # RSS slimming
        return self._ref

    def get_tokenizer(self):
        if self.tokenizer is None and self._tok_path and os.path.exists(
                self._tok_path):
            self.tokenizer = S.Tokenizer(self._tok_path)
        return self.tokenizer

    # -- miner registry --
    def register(self, mid, owner, ranges, embed, head,
                 bond_contract_id=None, endpoint=None, declared=None,
                 bond_micro=0, jacobi=False, comp=False, batch=False):
        with self.lock:
            m = self.miners.get(mid)
            if m is not None and m.owner != owner:
                raise ValueError("miner id owned by another owner")
            if endpoint is not None:
                # S-fix #8: announced endpoint is untrusted; reject
                # private/loopback/link-local (SSRF via clients).
                from .netguard import validate_public_endpoint
                endpoint = validate_public_endpoint(endpoint)
            prof = PS.MinerProfile.from_declared(
                mid, ranges, embed, head, declared)
            m = ShardMiner(mid, owner, ranges, embed, head,
                           bond_contract_id,
                           endpoint.rstrip("/") if endpoint else None,
                           profile=prof, bond_micro=bond_micro,
                           jacobi=jacobi, comp=comp, batch=batch)
            if mid in self.miners:   # keep queue/stats across re-register
                old = self.miners[mid]
                m.queue, m.done, m.cheats = old.queue, old.done, old.cheats
                m.phi = old.phi
                m.audit_timeouts = old.audit_timeouts
                m.hop_rejects = old.hop_rejects
                if old.profile is not None:
                    # measured history survives re-register; only the
                    # declared prior / ranges refresh
                    keep = old.profile
                    keep.ranges, keep.embed, keep.head = \
                        prof.ranges, prof.embed, prof.head
                    keep.decl_lps = prof.decl_lps or keep.decl_lps
                    keep.decl_bw_mbps = prof.decl_bw_mbps or \
                        keep.decl_bw_mbps
                    keep.decl_rtt_ms = prof.decl_rtt_ms or \
                        keep.decl_rtt_ms
                    keep.region = prof.region or keep.region
                    m.profile = keep
            m.phi.contact(time.time())
            self.miners[mid] = m
            self._drain_deferred()
            return m

    def _drain_deferred(self):
        """Retro-audit deferred blocks when an auditor becomes
        available (reference cache or a second miner). Cheat found
        here slashes bond and cancels held settlement."""
        for job in list(self.jobs.values()):
            if not job.deferred_audits:
                continue
            still = []
            for rec in job.deferred_audits:
                bi = rec["block_idx"]; a, b = job.blocks[bi]
                head = bi == len(job.blocks) - 1
                cur = self.miners.get(rec.get("retro_auditor") or "")
                if cur is not None and cur.online():
                    still.append(rec); continue  # already dispatched
                excl = {rec["miner"]} | set(rec.get("audit_excluded",
                                                    []))
                alt = self._pick(a, b, bi == 0, head, exclude=excl,
                                 require_jacobi=bool(
                                     job.jacobi_window and head))
                if alt is None:
                    still.append(rec); continue
                alt.queue.append(
                    self._audit_task(job, rec, "shard_retro_audit", alt))
                rec["retro_auditor"] = alt.id
                rec["retro_dispatched_at"] = time.time()
                still.append(rec)
            job.deferred_audits = still

    def poll(self, mid):
        with self.lock:
            m = self.miners.get(mid)
            if m is None:
                raise KeyError(mid)
            m.last_seen = time.time()
            m.phi.contact(m.last_seen)
            self._sweep()
            m = self.miners.get(mid)
            if m is None:
                raise KeyError(mid)
            self._flush_batch(mid=mid)  # wait-expired pools first
            if m.queue:
                # delivery before audit: optimistic pipeline tasks
                # jump ahead of parallel audit recomputes
                for i, t in enumerate(m.queue):
                    if t.get("kind") in ("shard", "shard_batch"):
                        return m.queue.pop(i)
                return m.queue.pop(0)
            return None

    def _pick(self, a, b, embed, head, exclude=(), prefer_distinct=(),
              require_jacobi=False, prefer_batch=False):
        now = time.time()
        cands = [m for m in self.miners.values()
                 if m.online(now) and m.covers(a, b, embed, head)
                 and m.id not in exclude and m.cheats == 0
                 and (not require_jacobi
                      or getattr(m, "jacobi", False))
                 and m.phi.level(now) == 0]  # phi>8: stop-dispatch
        if not cands:
            return None
        fresh = [m for m in cands if m.id not in prefer_distinct]
        pool = fresh or cands
        if prefer_batch:
            # soft preference: batch-lane jobs pool only on
            # batch-capable miners, but never fail closed on it
            bp = [m for m in pool if getattr(m, "batch", False)]
            if bp:
                pool = bp
        # profile-aware: predicted block time (compute+RTT+bw+
        # stability+queue) when a profile exists; queue-only
        # fallback keeps legacy behaviour for unprofiled miners
        act = S.iface_bytes_per_token(32)
        def score(m):
            if m.profile is not None:
                m.profile.queue = len(m.queue)
                return m.profile.predict_ms(b - a, act, head=head)
            return len(m.queue) * 1000.0
        return min(pool, key=lambda m: (score(m), len(m.queue)))

    def profiles(self):
        now = time.time()
        out = []
        for m in self.miners.values():
            if m.profile is None or m.cheats \
                    or m.phi.level(now) >= 1:
                continue
            m.profile.queue = len(m.queue)
            m.profile.online = m.online(now)
            m.profile.ranges = list(m.ranges)
            m.profile.embed, m.profile.head = m.embed, m.head
            out.append(m.profile)
        return out

    def submit_auto(self, tokens, n_new, bits=32, audit_rate=None,
                    audit_all=False, seed=None, slo_ms=None,
                    jacobi_window=None, batch=False):
        """Parallax two-stage: stage 1 DP chooses blocks from
        covered ranges, stage 2 assigns distinct miners by
        predicted latency. Falls back to equal-split submit only
        if no tiling exists (error then surfaces from submit)."""
        act = len(tokens) * S.iface_bytes_per_token(bits)
        with self.lock:
            plan = PS.plan_pipeline(self.profiles(), S.LAYERS, act,
                                    slo_ms=slo_ms)
        if plan is None:
            raise ValueError("no profile plan: no online miner "
                             "ranges tile [0,%d)" % S.LAYERS)
        job = self.submit(tokens, n_new, plan["blocks"], bits=bits,
                          audit_rate=audit_rate,
                          audit_all=audit_all, seed=seed,
                          assigned_hint=plan["miners"],
                          jacobi_window=jacobi_window, batch=batch)
        job.plan = plan
        return job

    # -- job lifecycle --
    def submit(self, tokens, n_new, blocks, bits=32, audit_rate=None,
               audit_all=False, seed=None, assigned_hint=None,
               jacobi_window=None, batch=False):
        # Jacobi switch: explicit param wins; else env default
        # (CIN_SHARD_JACOBI_WINDOW, 0 = serial protocol).
        if jacobi_window is None:
            jacobi_window = int(os.environ.get(
                "CIN_SHARD_JACOBI_WINDOW", "0") or 0)
        jacobi_window = int(jacobi_window)
        if not 0 <= jacobi_window <= 32:
            raise ValueError("jacobi_window must be 0..32")
        # 指标三 operating point (cin/audit_params.py): p=0.5%,
        # f=1, m=500 => audit cost 0.5%, cheat EV -1.5G bonded.
        if audit_rate is None:
            audit_rate = AP.P_AUDIT
        # validate blocks tile [0,24)
        blocks = [tuple(b) for b in blocks]
        if (not blocks or blocks[0][0] != 0
                or blocks[-1][1] != S.LAYERS
                or any(blocks[i][1] != blocks[i + 1][0]
                       for i in range(len(blocks) - 1))):
            raise ValueError("blocks must tile [0,24) contiguously")
        if bits not in (32, 12, 8):
            raise ValueError("bits must be 32, 12 or 8")
        if len(tokens) + n_new + jacobi_window > 64:
            raise ValueError("prompt+gen+jacobi_window > 64 tokens "
                             "(v1 body-size cap)")
        job = ShardJob(tokens, n_new, blocks, bits, audit_rate,
                       audit_all, seed, jacobi_window=jacobi_window,
                       batch_lane=bool(batch) and not jacobi_window)
        with self.lock:
            used = []
            for bi, (a, b) in enumerate(blocks):
                m = None
                if assigned_hint and bi < len(assigned_hint):
                    hm = self.miners.get(assigned_hint[bi])
                    if hm is not None and hm.online() and \
                            hm.covers(a, b, bi == 0,
                                      bi == len(blocks) - 1) \
                            and hm.cheats == 0 and (
                                not jacobi_window
                                or bi != len(blocks) - 1
                                or getattr(hm, "jacobi", False)):
                        m = hm
                if m is None:
                    m = self._pick(
                        a, b, bi == 0, bi == len(blocks) - 1,
                        prefer_distinct=used,
                        require_jacobi=bool(
                            jacobi_window
                            and bi == len(blocks) - 1),
                        prefer_batch=job.batch_lane)
                if m is None:
                    raise ValueError(
                        f"no online shard miner covers layers [{a},{b})"
                        f"{' embed' if bi == 0 else ''}"
                        f"{' head' if bi == len(blocks) - 1 else ''}"
                        f"{' jacobi-capable' if jacobi_window and bi == len(blocks) - 1 else ''}")
                job.assigned[bi] = m.id
                used.append(m.id)
            self._check_tiers(job, tokens, n_new, blocks)
            self.jobs[job.id] = job
            self._dispatch(job)
        return job

    def _check_tiers(self, job, tokens, n_new, blocks):
        """Bond/spot tier gate (impl 4). Estimates each assigned
        miner's job gain share exactly as _settle splits it
        (layers x steps, payment floor included); segment gain
        G_seg = share / steps. Bonded requires bond >= m*G_seg;
        otherwise the miner is spot tier (m_eff < m, possibly 0:
        NOT economically cheat-proof) and the job share must fit
        the spot ceiling -- above it, a bonded miner is required.
        Raises ValueError before any dispatch on violation."""
        from .chain import price_micro
        owners = {self.miners[mid].owner
                  for mid in job.assigned.values()}
        total_pay = max(price_micro(
            S.MODEL_NAME, len(tokens), n_new,
            shard_bytes=min(b - a for a, b in blocks)
            * LAYER_BYTES_EST), 2000 * len(owners))
        job.est_pay_micro = total_pay
        job.tiers = {}
        per_owner_layers = {}
        for bi, (a, b) in enumerate(blocks):
            o = self.miners[job.assigned[bi]].owner
            per_owner_layers[o] = per_owner_layers.get(o, 0) + (b - a)
        for bi, (a, b) in enumerate(blocks):
            m = self.miners[job.assigned[bi]]
            share = total_pay * per_owner_layers[m.owner] // S.LAYERS
            # Jacobi: one iteration locks up to window+1 tokens, so
            # per-segment gain is share / min-iterations, not
            # share / tokens (impl-2 x audit-params interaction).
            segs = n_new
            if job.jacobi_window:
                segs = max(1, -(-n_new // (job.jacobi_window + 1)))
            gain_seg = share // max(1, segs)
            tier, reason = AP.classify(m.bond_micro, gain_seg, share)
            job.tiers[m.id] = {"tier": tier, "reason": reason,
                               "job_gain_micro": share,
                               "gain_seg_micro": gain_seg,
                               "bond_micro": m.bond_micro}
            if tier == "reject":
                raise ValueError(
                    f"miner {m.id} cannot take layers [{a},{b}): "
                    + reason)

    @staticmethod
    def _dispatch_tokens(job):
        """Rows in the current pipeline pass: locked prefix plus
        the Jacobi guess window (empty in serial mode)."""
        return list(job.tokens) + list(job.guess)

    def _block_input(self, job):
        if job.block_idx == 0:
            return json.dumps(self._dispatch_tokens(job)).encode()
        return job.cur_input

    def _chain_fields(self, job, bi, inp, prev_hash):
        """Hash-chain proof the receiving miner verifies before
        computing: input bytes must hash to input_hash, and (for
        bi > 0) must be exactly the previous block's output as
        committed by prev_hash = block_hash(prev_prev_hash, bi-1,
        prev_input, input)."""
        prev_rec = job.records[-1] if bi > 0 and job.records else None
        return {
            "input_hash": S.sha256_hex(inp),
            "prev_hash": prev_hash,
            "prev_prev_hash": prev_rec["prev_hash"] if prev_rec else "",
            "prev_input_hash": prev_rec["input_hash"]
                               if prev_rec else "",
        }

    @staticmethod
    def _comp_for(miner, embed, head):
        """ALC1 on this hop iff grey switch on AND miner declared
        comp. Embed input is token JSON and head output is a
        token+hash, so only iface payloads compress."""
        return bool(os.environ.get("CIN_SHARD_COMP") == "1"
                    and miner is not None
                    and getattr(miner, "comp", False)
                    and S.comp_available())

    def _wire(self, job, inp, bi, miner):
        """(input_b64, input_comp, output_comp) for a task to miner.
        input_hash/prev_hash in the task always commit to the
        canonical inp; compression is transport-only."""
        use = self._comp_for(miner, bi == 0,
                             bi == len(job.blocks) - 1)
        T = len(self._dispatch_tokens(job))
        if use and bi > 0:
            wire = S.comp_encode_raw(inp, T, job.bits)
            return base64.b64encode(wire).decode(), True, \
                bi != len(job.blocks) - 1
        return base64.b64encode(inp).decode(), False, \
            bool(use and bi != len(job.blocks) - 1)

    def _block_task(self, job, miner=None):
        bi = job.block_idx
        a, b = job.blocks[bi]
        inp = self._block_input(job)
        wire_b64, in_comp, out_comp = self._wire(job, inp, bi, miner)
        return {
            "kind": "shard",
            "job_id": job.id, "step": job.step, "block_idx": bi,
            "layers": [a, b], "embed": bi == 0,
            "head": bi == len(job.blocks) - 1,
            "bits": job.bits, "T": len(self._dispatch_tokens(job)),
            "jacobi_window": job.jacobi_window,
            "input_b64": wire_b64, "input_comp": in_comp,
            "output_comp": out_comp,
            **self._chain_fields(job, bi, inp, job.prev_hash),
        }

    def _dispatch(self, job, earn=True):
        """Queue current block to its assigned miner. earn=False
        for redispatches: only fresh primaries earn hedge credit,
        so retries cannot inflate the +5% hedge budget."""
        bi = job.block_idx
        miner = self.miners.get(job.assigned.get(bi) or "")
        if miner is None:
            # Assigned miner was phi-evicted / never registered:
            # job waits for _sweep to re-pick; never KeyError the
            # gateway entry point (prod 2027-01-01: evicted miner
            # broke /stats shard section and /shard/job).
            return False
        inp = self._block_input(job)
        job.block_dispatched_at = time.time()
        job.hedge = None
        if earn:
            self.hedge_budget.on_primary()
        # Petals dual cache: gateway-side activation copy so a
        # replacement miner resumes this block, not the pipeline
        job.checkpoint.put(job.id, job.step, bi, inp,
                           job.assigned[bi],
                           len(self._dispatch_tokens(job)))
        if job.batch_lane and getattr(miner, "batch", False) \
                and os.environ.get("CIN_SHARD_BATCH", "1") != "0":
            # microbatch lane: pool with other batch jobs headed
            # to the same miner/block; flush on rows or wait
            a, b = job.blocks[bi]
            key = (miner.id, a, b, bi == 0,
                   bi == len(job.blocks) - 1, job.bits)
            pool = self._batch_pool.setdefault(key, [])
            pool[:] = [e for e in pool if e["job"].id != job.id]
            pool.append({"job": job, "queued_at": time.time()})
            self._flush_batch(key=key)
            return True
        miner.queue.append(self._block_task(job, miner))
        return True

    def _flush_batch(self, key=None, mid=None, force=False):
        """Merge pooled batch-lane blocks into one shard_batch
        task per pool key. Flush when total rows reach
        batch_max_rows, the oldest entry waited batch_wait_s, or
        force. Stale entries (job advanced/finished/reassigned)
        are dropped, never merged. Returns tasks queued."""
        now = time.time()
        keys = [key] if key else list(self._batch_pool)
        queued = 0
        for k in keys:
            if mid is not None and k[0] != mid:
                continue
            pool = self._batch_pool.get(k) or []
            live = []
            for e in pool:
                j = e["job"]
                bi = j.block_idx
                a, b = j.blocks[bi]
                if j.status == "running" and j.batch_lane \
                        and j.assigned.get(bi) == k[0] \
                        and (a, b, bi == 0,
                             bi == len(j.blocks) - 1,
                             j.bits) == k[1:]:
                    live.append(e)
            if not live:
                self._batch_pool.pop(k, None)
                continue
            rows = sum(len(self._dispatch_tokens(e["job"]))
                       for e in live)
            oldest = min(e["queued_at"] for e in live)
            if not force and rows < self.batch_max_rows \
                    and now - oldest < self.batch_wait_s:
                self._batch_pool[k] = live
                continue
            miner = self.miners.get(k[0])
            if miner is None:
                self._batch_pool[k] = live
                continue
            self._batch_pool.pop(k, None)
            # split so no task exceeds max rows (one job may
            # itself exceed it; it then travels alone)
            groups, cur, cur_rows = [], [], 0
            for e in live:
                r = len(self._dispatch_tokens(e["job"]))
                if cur and cur_rows + r > self.batch_max_rows:
                    groups.append(cur); cur, cur_rows = [], 0
                cur.append(e); cur_rows += r
            if cur:
                groups.append(cur)
            for grp in groups:
                miner.queue.append(self._batch_task(k, grp))
                queued += 1
                for e in grp:
                    e["job"].batched_blocks += 1
        return queued

    def _batch_task(self, key, grp):
        """One segmented task carrying several jobs' same block.
        Per-item chain fields commit to each job's own input, so
        hop verification, records, audit and settlement stay
        per-job exactly as in the serial protocol."""
        mid, a, b, embed, head, bits = key
        items, segments, payload = [], [], []
        for e in grp:
            job = e["job"]
            bi = job.block_idx
            inp = self._block_input(job)
            T = len(self._dispatch_tokens(job))
            items.append({
                "job_id": job.id, "step": job.step,
                "block_idx": bi, "T": T,
                **self._chain_fields(job, bi, inp, job.prev_hash)})
            segments.append(T)
            payload.append(self._dispatch_tokens(job) if embed
                           else inp)
        if embed:
            raw = json.dumps(
                [t for toks in payload for t in toks]).encode()
        else:
            raw = b"".join(payload)
        return {
            "kind": "shard_batch", "layers": [a, b],
            "embed": embed, "head": head, "bits": bits,
            "T": sum(segments), "segments": segments,
            "items": items, "jacobi_window": 0,
            "input_b64": base64.b64encode(raw).decode(),
            "input_comp": False, "output_comp": False,
        }

    def complete_batch(self, mid, items):
        """Per-item completions from a shard_batch task; each
        item goes through the ordinary complete() path (records,
        audit, settlement unchanged)."""
        out = []
        for it in items or []:
            try:
                out.append(self.complete(
                    mid, it["job_id"], int(it["step"]),
                    int(it["block_idx"]), it.get("output_b64"),
                    it.get("next_token"), it.get("logits_hash"),
                    claimed_input_hash=it.get("input_hash"),
                    claimed_output_hash=it.get("output_hash"),
                    batched=True))
            except KeyError as e:
                out.append({"accepted": False, "error": str(e)})
        return {"accepted": any(r.get("accepted") for r in out),
                "items": out}

    def _dispatch_copy(self, job, reason):
        """Hedge/backup copy of the current block to another miner
        covering the same range. First completion wins; the loser
        is audit evidence, never a second settlement record (only
        the winner's rec enters job.records). Does not reset the
        stage clock or earn hedge credit. Returns miner id/None."""
        bi = job.block_idx
        a, b = job.blocks[bi]
        alt = self._pick(a, b, bi == 0,
                         bi == len(job.blocks) - 1,
                         exclude=(job.assigned.get(bi),),
                         require_jacobi=bool(
                             job.jacobi_window
                             and bi == len(job.blocks) - 1))
        if alt is None:
            return None
        task = self._block_task(job, alt)
        task["hedge"] = True
        task["hedge_reason"] = reason
        alt.queue.append(task)
        job.hedge = {"miner": alt.id, "reason": reason,
                     "primary": job.assigned.get(bi),
                     "step": job.step, "block_idx": bi,
                     "dispatched_at": time.time()}
        job.hedge_events.append(dict(job.hedge))
        return alt.id

    def _audit_task(self, job, rec, kind="shard_audit", miner=None):
        """Recompute task for an already-accepted block, built from
        its record (the job has optimistically moved on). No
        expected output hash is included."""
        bi = rec["block_idx"]; a, b = job.blocks[bi]
        head = bi == len(job.blocks) - 1
        inp = base64.b64decode(rec["input_b64"])
        # chain proof needs the record before this one in the step
        idx = job.records.index(rec) if rec in job.records else -1
        prev_rec = job.records[idx - 1] if idx > 0 else None
        use = self._comp_for(miner, bi == 0, head)
        wire_b64, in_comp = rec["input_b64"], False
        if use and bi > 0:
            wire_b64 = base64.b64encode(S.comp_encode_raw(
                inp, rec.get("T") or 0, job.bits)).decode()
            in_comp = True
        return {
            "kind": kind, "job_id": job.id, "step": rec["step"],
            "block_idx": bi, "layers": [a, b], "embed": bi == 0,
            "head": bi == len(job.blocks) - 1, "bits": job.bits,
            "jacobi_window": job.jacobi_window,
            "T": rec.get("T"), "input_b64": wire_b64,
            "input_comp": in_comp,
            "output_comp": bool(use and not head),
            "input_hash": S.sha256_hex(inp),
            "prev_hash": rec.get("prev_hash", ""),
            "prev_prev_hash": prev_rec["prev_hash"] if prev_rec else "",
            "prev_input_hash": prev_rec["input_hash"]
                               if prev_rec else "",
        }

    @staticmethod
    def _out_bytes(job, block_idx, output_b64, next_token,
                   logits_hash, T, next_tokens=None,
                   output_comp=False):
        """Decode a block output; returns (bytes, error).  Jacobi
        head output commits to next_tokens (argmax at every
        position, length T) in the hash chain; the auditor's
        recompute must reproduce the whole vector, not just the
        last token."""
        head = block_idx == len(job.blocks) - 1
        if head:
            if next_token is None or not logits_hash:
                return None, "head block needs next_token+logits_hash"
            try:
                if getattr(job, "jacobi_window", 0):
                    if (not isinstance(next_tokens, (list, tuple))
                            or len(next_tokens) != T
                            or any(type(t) is not int
                                   or not 0 <= t < 2 ** 31
                                   for t in next_tokens)
                            or int(next_token) != next_tokens[-1]):
                        return None, ("jacobi head needs next_tokens"
                                      f"[{T}] ending in next_token")
                    return struct.pack("<q", T) + struct.pack(
                        f"<{T}q", *next_tokens) + \
                        bytes.fromhex(logits_hash), None
                return struct.pack("<q", int(next_token)) + \
                    bytes.fromhex(logits_hash), None
            except Exception:
                return None, "bad next_token/logits_hash"
        if not output_b64:
            return None, "output required"
        try:
            out = base64.b64decode(output_b64, validate=True)
        except Exception:
            return None, "output_b64 undecodable"
        if output_comp:
            # ALC1 frame -> canonical iface bytes before any hash
            try:
                out = S.comp_decode_raw(out, T, job.bits)
            except Exception as e:
                return None, f"output_comp undecodable: {e}"
        expect = T * S.iface_bytes_per_token(job.bits)
        if len(out) != expect:
            return None, f"output {len(out)}B != expected {expect}B"
        return out, None

    def complete(self, mid, job_id, step, block_idx, output_b64=None,
                 next_token=None, logits_hash=None, audit=False,
                 claimed_input_hash=None, claimed_output_hash=None,
                 next_tokens=None, output_comp=False, batched=False):
        with self.lock:
            job = self.jobs.get(job_id)
            m = self.miners.get(mid)
            if job is None or m is None:
                raise KeyError("unknown job or miner")
            m.last_seen = time.time()
            m.phi.contact(m.last_seen)   # contact before sweep:
            self._sweep()                # returning miner is alive
            if audit:
                return self._audit_complete(
                    job, m, step, block_idx, output_b64, next_token,
                    logits_hash, claimed_input_hash,
                    next_tokens=next_tokens,
                    output_comp=output_comp)
            # hedge/backup loser arriving after the winner
            # advanced the pipeline: audit evidence, not a second
            # settlement record. Match = free redundant audit;
            # mismatch = someone cheated (unknown who), so force
            # a real audit of the winner's record if unsettled.
            if step != job.step or block_idx != job.block_idx or \
                    (job.status == "running" and mid not in (
                        job.assigned.get(block_idx),
                        (job.hedge or {}).get("miner"))):
                return self._hedge_loser(
                    job, m, step, block_idx, output_b64, next_token,
                    logits_hash, next_tokens,
                    output_comp=output_comp)
            if job.status != "running":
                return {"accepted": False, "error": "job finished"}
            a, b = job.blocks[block_idx]
            inp = self._block_input(job)
            # hop integrity, gateway side: the miner must have
            # computed on exactly the input that was dispatched
            if claimed_input_hash is not None and \
                    claimed_input_hash != S.sha256_hex(inp):
                job.hop_rejects.append({
                    "step": step, "block_idx": block_idx, "miner": mid,
                    "reason": "claimed input_hash mismatch",
                    "expected_input_hash": S.sha256_hex(inp),
                    "got_input_hash": claimed_input_hash})
                if mid == job.assigned.get(block_idx):
                    self._redispatch_block(
                        job, reason="input_hash mismatch")
                return {"accepted": False,
                        "error": "input_hash mismatch: computed on "
                                 "wrong/tampered input, block "
                                 "redispatched"}
            out_bytes, err = self._out_bytes(
                job, block_idx, output_b64, next_token, logits_hash,
                len(self._dispatch_tokens(job)),
                next_tokens=next_tokens, output_comp=output_comp)
            if err:
                return {"accepted": False, "error": err}
            out_hash = S.block_hash(job.prev_hash, block_idx, inp,
                                    out_bytes)
            if claimed_output_hash is not None and \
                    claimed_output_hash != out_hash:
                return {"accepted": False,
                        "error": "claimed output_hash mismatch"}
            rec = {"step": step, "block_idx": block_idx,
                   "layers": [a, b], "miner": mid, "owner": m.owner,
                   "input_hash": S.sha256_hex(inp),
                   "output_hash": out_hash,
                   "output_bytes": len(out_bytes),
                   "T": len(self._dispatch_tokens(job)),
                   "tokens": self._dispatch_tokens(job),
                   "input_b64": base64.b64encode(inp).decode(),
                   "prev_hash": job.prev_hash,
                   "batched": bool(batched),
                   "hedge_winner": bool(job.hedge and
                                        mid == job.hedge["miner"])}
            job.records.append(rec)
            if job.block_dispatched_at:
                self.stage_latency.observe(
                    (a, b), time.time() - job.block_dispatched_at)
            m.done += 1
            if m.profile is not None and job.block_dispatched_at:
                m.profile.observe(
                    time.time() - job.block_dispatched_at,
                    b - a, len(out_bytes), ok=True)
            job.block_rejects = 0
            # optimistic delivery: dispatch the audit in parallel,
            # then advance immediately -- never wait for the verdict
            audit_state = "none"
            if job.audit_all or job.rng.random() < job.audit_rate:
                audit_state = self._dispatch_audit(job, rec, inp,
                                                   out_bytes)
            self._advance(job, out_bytes, next_token, out_hash,
                          next_tokens=next_tokens)
            return {"accepted": True, "audit": audit_state,
                    "valid": job.valid}

    def _hedge_loser(self, job, m, step, block_idx, output_b64,
                     next_token, logits_hash, next_tokens,
                     output_comp=False):
        rec = next((r for r in job.records
                    if r["step"] == step
                    and r["block_idx"] == block_idx
                    and r["miner"] != m.id), None)
        involved = rec is not None and any(
            e["step"] == step and e["block_idx"] == block_idx
            and m.id in (e["miner"], e.get("primary"))
            for e in job.hedge_events)
        if not involved:
            if job.status != "running":
                return {"accepted": False, "error": "job finished"}
            if step != job.step or block_idx != job.block_idx:
                return {"accepted": False, "error": "stale block"}
            return {"accepted": False,
                    "error": "submitter is not the assigned miner"}
        inp = base64.b64decode(rec["input_b64"])
        out_bytes, err = self._out_bytes(
            job, block_idx, output_b64, next_token, logits_hash,
            rec.get("T") or 0, next_tokens=next_tokens,
            output_comp=output_comp)
        if err:
            return {"accepted": False, "error": err,
                    "hedge_copy": True}
        ok = S.block_hash(rec.get("prev_hash", ""), block_idx, inp,
                          out_bytes) == rec["output_hash"]
        job.audits.append({
            "step": step, "block_idx": block_idx,
            "miner": rec["miner"], "auditor": m.id,
            "mode": "hedge-copy", "ok": ok})
        for e in job.hedge_events:
            if e["step"] == step and e["block_idx"] == block_idx:
                e["loser"] = m.id
                e["loser_agrees"] = ok
        if not ok and not job.settled and \
                (step, block_idx) not in job.pending_audits and \
                not any(r["step"] == step
                        and r["block_idx"] == block_idx
                        for r in job.deferred_audits):
            # discrepancy: winner may be the cheat -- retro-audit
            # decides, settlement held meanwhile (async audit path)
            job.deferred_audits.append(dict(rec))
            job.settle_held = True
            self._drain_deferred()
        self._maybe_settle(job)
        return {"accepted": False, "hedge_copy": True,
                "hedge_copy_agrees": ok,
                "error": "hedge loser: recorded as audit evidence, "
                         "settlement pays the winner once"}

    def _dispatch_audit(self, job, rec, inp, out_bytes):
        """Start a parallel audit. Returns 'pending' (redundant
        miner), 'reference-async' (background recompute) or
        'deferred' (no auditor: settlement held for retro-audit)."""
        bi = rec["block_idx"]; a, b = job.blocks[bi]
        head = bi == len(job.blocks) - 1
        if self.reference() is not None:
            job.pending_audits[(rec["step"], bi)] = {
                "rec": rec, "auditor": None, "mode": "reference",
                "dispatched_at": time.time(), "excluded": set()}
            job.settle_held = True
            tokens = list(rec.get("tokens")
                          or job.tokens[:rec["T"]])
            threading.Thread(
                target=self._reference_audit_thread,
                args=(job, rec, inp, out_bytes, tokens),
                daemon=True).start()
            return "reference-async"
        alt = self._pick(a, b, bi == 0, head, exclude=(rec["miner"],),
                         require_jacobi=bool(
                             job.jacobi_window and head))
        if alt is None:
            job.audits.append({
                "step": rec["step"], "block_idx": bi,
                "miner": rec["miner"],
                "mode": "deferred-no-auditor", "ok": None})
            job.deferred_audits.append(dict(rec))
            job.settle_held = True
            return "deferred"
        alt.queue.append(self._audit_task(job, rec, miner=alt))
        job.pending_audits[(rec["step"], bi)] = {
            "rec": rec, "auditor": alt.id, "mode": "redundant",
            "dispatched_at": time.time(), "excluded": set()}
        job.pending_auditor = alt.id
        job.settle_held = True
        return "pending"

    def _reference_ok(self, job, rec, inp, out_bytes, tokens):
        """Reference recompute; True iff output matches bit-exactly.
        Runs in a background thread (seam for tests)."""
        ref = self.reference()
        bi = rec["block_idx"]; a, b = job.blocks[bi]
        head = bi == len(job.blocks) - 1
        if head:
            if bi == 0:
                nxt, logits_b = S.block_forward(
                    ref, a, b, None, embed_tokens=tokens, head=True)
            else:
                nxt, logits_b = S.block_forward(
                    ref, a, b, S.iface_decode(inp, rec["T"], job.bits),
                    head=True)
            if job.jacobi_window:
                import numpy as _np
                lg = _np.frombuffer(logits_b, dtype="<i8").reshape(
                    rec["T"], -1)
                nts = [int(v) for v in _np.argmax(lg, axis=1)]
                exp = struct.pack("<q", rec["T"]) + struct.pack(
                    f"<{rec['T']}q", *nts) + \
                    bytes.fromhex(S.sha256_hex(logits_b))
            else:
                exp = struct.pack("<q", nxt) + \
                    bytes.fromhex(S.sha256_hex(logits_b))
        elif bi == 0:
            x = S.block_forward(ref, a, b, None, embed_tokens=tokens)
            exp = S.iface_encode(x, job.bits)
        else:
            x = S.block_forward(
                ref, a, b, S.iface_decode(inp, rec["T"], job.bits))
            exp = S.iface_encode(x, job.bits)
        return exp == out_bytes

    def _reference_audit_thread(self, job, rec, inp, out_bytes,
                                tokens):
        t0 = time.time()
        try:
            ok = self._reference_ok(job, rec, inp, out_bytes, tokens)
            err = None
        except Exception as e:  # recompute failure != miner cheat
            ok, err = None, str(e)[:200]
        finally:
            # Audit touched a whole block of mmap weights; drop the
            # resident pages so gateway RSS stays bounded (<512MB
            # target) instead of pinning the full shard cache.
            try:
                ref = self._ref
                if ref is not None:
                    ref.release_pages()
            except Exception:
                pass
        with self.lock:
            info = job.pending_audits.pop((rec["step"],
                                           rec["block_idx"]), None)
            if info is None:
                return
            job.audits.append({
                "step": rec["step"], "block_idx": rec["block_idx"],
                "miner": rec["miner"], "mode": "reference", "ok": ok,
                "recompute_s": round(time.time() - t0, 3),
                **({"error": err} if err else {})})
            if ok is False:
                self._penalize_cheat(job, rec, "reference")
            elif ok is None:
                # could not verify: defer rather than pass
                job.deferred_audits.append(dict(rec))
            self._maybe_settle(job)

    def _audit_complete(self, job, auditor, step, block_idx,
                        output_b64, next_token, logits_hash,
                        claimed_input_hash=None, next_tokens=None,
                        output_comp=False):
        key = (step, block_idx)
        info = job.pending_audits.get(key)
        retro = None
        if info is not None:
            if auditor.id != info["auditor"]:
                return {"accepted": False,
                        "error": "auditor identity mismatch"}
            rec = info["rec"]
        else:
            retro = next((r for r in job.deferred_audits
                          if r["step"] == step
                          and r["block_idx"] == block_idx), None)
            if retro is None:
                return {"accepted": False,
                        "error": "no pending audit for this block"}
            if auditor.id != retro.get("retro_auditor"):
                return {"accepted": False,
                        "error": "retro auditor identity mismatch"}
            rec = retro
        inp = base64.b64decode(rec["input_b64"])
        if claimed_input_hash is not None and \
                claimed_input_hash != S.sha256_hex(inp):
            return {"accepted": False,
                    "error": "auditor input_hash mismatch"}
        out_bytes, err = self._out_bytes(job, block_idx, output_b64,
                                         next_token, logits_hash,
                                         rec.get("T") or 0,
                                         next_tokens=next_tokens,
                                         output_comp=output_comp)
        if err:
            return {"accepted": False, "error": err}
        ok = S.block_hash(rec.get("prev_hash", ""), block_idx, inp,
                          out_bytes) == rec["output_hash"]
        job.audits.append({
            "step": step, "block_idx": block_idx,
            "miner": rec["miner"], "auditor": auditor.id,
            "mode": "retro" if retro is not None else "redundant",
            "ok": ok})
        if info is not None:
            del job.pending_audits[key]
        if retro is not None:
            job.deferred_audits.remove(retro)
        if not ok:
            self._penalize_cheat(
                job, rec, "retro" if retro is not None else "redundant")
        self._maybe_settle(job)
        return {"accepted": True, "audit_ok": ok, "valid": job.valid}

    def _penalize_cheat(self, job, rec, mode):
        """Post-hoc audit failure: flag + slash declared bond, mark
        the delivered result invalid, exclude the cheater's records
        from settlement. A still-running job stops (downstream
        blocks were computed from a bad input)."""
        m = self.miners.get(rec["miner"])
        event = {"step": rec["step"], "block_idx": rec["block_idx"],
                 "miner": rec["miner"], "owner": rec["owner"],
                 "mode": mode, "slashed_micro": 0,
                 "slash_multiple_target": AP.M_SLASH,
                 "audit_p": AP.P_AUDIT}
        if m is not None:
            m.cheats += 1
            if m.bond_contract_id is not None:
                try:
                    from .chain import bond_action, bond_status
                    st = bond_status(int(m.bond_contract_id))
                    amt = int(st.get("amount_micro", 0)) \
                        if st.get("found") else 0
                    if amt > 0:
                        bond_action("slash", int(m.bond_contract_id),
                                    amt)
                        event["slashed_micro"] = amt
                        event["bond_contract_id"] = \
                            int(m.bond_contract_id)
                except Exception as e:
                    event["slash_error"] = str(e)[:200]
        job.cheat_events.append(event)
        job.valid = False
        job.invalid_reason = (
            f"audit failed at step {rec['step']} block "
            f"{rec['block_idx']} by miner {rec['miner']} ({mode})")
        job.records = [r for r in job.records
                       if r["owner"] != rec["owner"]]
        if job.status == "running":
            job.status = "invalid"
            job.error = job.invalid_reason
            job.finished = time.time()
            with job.cond:
                job.cond.notify_all()

    def _maybe_settle(self, job):
        """Settlement waits for every audit; delivery does not."""
        if job.status not in ("done", "invalid") or job.settled:
            return
        if job.pending_audits or job.deferred_audits:
            job.settle_held = True
            return
        job.settle_held = False
        if job.records:
            self._settle(job)
        job.settled = True

    # -- hop rejects / timeouts: input cannot be altered or dropped --
    def reject(self, mid, job_id, step, block_idx, reason="",
               got_input_hash=None):
        """Next-hop miner refused the input: hash chain did not
        verify. Gateway records it and redispatches the block."""
        with self.lock:
            job = self.jobs.get(job_id)
            m = self.miners.get(mid)
            if job is None or m is None:
                raise KeyError("unknown job or miner")
            m.last_seen = time.time()
            m.phi.contact(m.last_seen)
            if job.status != "running" or step != job.step \
                    or block_idx != job.block_idx \
                    or mid != job.assigned.get(block_idx):
                return {"accepted": False,
                        "error": "reject does not match current block"}
            m.hop_rejects += 1
            job.hop_rejects.append({
                "step": step, "block_idx": block_idx, "miner": mid,
                "reason": str(reason)[:200],
                "got_input_hash": got_input_hash,
                "expected_input_hash": S.sha256_hex(
                    self._block_input(job))})
            action = self._redispatch_block(job, reason="hop reject")
            return {"accepted": True, "action": action}

    def _redispatch_block(self, job, reason=""):
        """Re-send the current block. Repeated rejects from the same
        miner reassign it to another miner if one is available."""
        bi = job.block_idx
        job.block_rejects += 1
        cur = job.assigned.get(bi)
        if job.block_rejects >= 2:
            a, b = job.blocks[bi]
            alt = self._pick(a, b, bi == 0,
                             bi == len(job.blocks) - 1,
                             exclude=(cur,),
                             require_jacobi=bool(
                                 job.jacobi_window
                                 and bi == len(job.blocks) - 1))
            if alt is not None:
                job.assigned[bi] = alt.id
                job.block_rejects = 0
                self._dispatch(job, earn=False)
                return f"reassigned to {alt.id} ({reason})"
        self._dispatch(job, earn=False)
        return f"redispatched to {job.assigned.get(bi)} ({reason})"

    def _inflight_miners(self, now):
        """Miners holding live work younger than task timeout."""
        busy = set()
        for job in self.jobs.values():
            if job.status == "running" and \
                    job.block_dispatched_at and \
                    now - job.block_dispatched_at \
                    <= self.task_timeout_s:
                busy.add(job.assigned.get(job.block_idx))
                if job.hedge:
                    busy.add(job.hedge["miner"])
            for info in job.pending_audits.values():
                if now - info["dispatched_at"] \
                        <= self.audit_timeout_s:
                    busy.add(info["auditor"])
        return {b for b in busy if b}

    def _sweep_god(self, now):
        """Hedge (stage p95 elapsed + budget) and phi actions:
        phi>12 backup copy for a silent assigned miner, phi>16
        eviction of idle/stale miners. Lazy, on gateway entry
        points, like the timeout sweep. Backup copies bypass the
        hedge budget (fault recovery, counted separately) but
        share first-wins/audit/pay-once semantics."""
        for job in list(self.jobs.values()):
            if job.status != "running" or job.hedge or \
                    not job.block_dispatched_at:
                continue
            bi = job.block_idx
            a, b = job.blocks[bi]
            elapsed = now - job.block_dispatched_at
            p95 = self.stage_latency.p95((a, b))
            primary = self.miners.get(job.assigned.get(bi) or "")
            phi_level = primary.phi.level(now) if primary else 3
            if phi_level >= 2 and (p95 is None or elapsed > p95):
                if self._dispatch_copy(job, "phi-backup"):
                    self.phi_backups += 1
            elif p95 is not None and elapsed > p95 and \
                    self.hedge_budget.credit >= 1.0:
                # spend only if a copy actually dispatched
                if self._dispatch_copy(job, "hedge-p95"):
                    assert self.hedge_budget.try_hedge()
        busy = self._inflight_miners(now)
        for mid, m in list(self.miners.items()):
            if m.phi.level(now) >= 3 and mid not in busy:
                del self.miners[mid]
                self.evictions.append(
                    {"miner": mid, "at": now,
                     "phi": round(m.phi.phi(now), 2),
                     "reason": "phi>16 evict; re-register to return"})
                # its audits reassign on this sweep, not in 600s
                for job in self.jobs.values():
                    for info in job.pending_audits.values():
                        if info["auditor"] == mid:
                            info["dispatched_at"] = \
                                now - self.audit_timeout_s - 1
                    for rec in job.deferred_audits:
                        if rec.get("retro_auditor") == mid:
                            rec["retro_dispatched_at"] = \
                                now - self.audit_timeout_s - 1

    def _sweep(self, now=None):
        """Lazy timeout enforcement on gateway entry points: a block
        whose miner never completes is reassigned; an audit whose
        auditor never returns is reassigned or deferred. Nothing
        waits forever on a silent miner."""
        now = now or time.time()
        self._flush_batch()  # wait-expired microbatch pools
        self._sweep_god(now)
        for job in list(self.jobs.values()):
            if job.status == "running" \
                    and job.block_dispatched_at \
                    and now - job.block_dispatched_at \
                    > self.task_timeout_s:
                bi = job.block_idx; a, b = job.blocks[bi]
                cur = job.assigned.get(bi)
                alt = self._pick(a, b, bi == 0,
                                 bi == len(job.blocks) - 1,
                                 exclude=(cur,),
                                 require_jacobi=bool(
                                     job.jacobi_window
                                     and bi == len(job.blocks) - 1))
                if alt is None and cur not in self.miners:
                    # Assigned miner evicted and no replacement yet:
                    # wait, retry the pick in ~5s, no reject spam.
                    job.block_dispatched_at = \
                        now - self.task_timeout_s + 5
                else:
                    job.hop_rejects.append({
                      "step": job.step, "block_idx": bi, "miner": cur,
                      "reason": "block dispatch timeout"})
                    dead = self.miners.get(cur)
                    if dead is not None and dead.profile is not None:
                        dead.profile.observe(0, b - a, ok=False)
                    if alt is not None:
                        job.assigned[bi] = alt.id
                    # dual-cache resume: cached input of THIS block is
                    # re-dispatched; earlier blocks are not recomputed
                    cached = job.checkpoint.resume(job.id, job.step, bi)
                    if cached is not None and bi > 0:
                        job.cur_input = cached
                    job.resume_events.append({
                        "step": job.step, "block_idx": bi,
                        "from_miner": cur, "to_miner": job.assigned[bi],
                        "saved_blocks": bi,
                        "cached_bytes": len(cached) if cached else 0})
                    self._dispatch(job, earn=False)  # resets clock
            for key, info in list(job.pending_audits.items()):
                if info["mode"] != "redundant" or \
                        now - info["dispatched_at"] \
                        <= self.audit_timeout_s:
                    continue
                rec = info["rec"]; bi = rec["block_idx"]
                a, b = job.blocks[bi]
                old = self.miners.get(info["auditor"] or "")
                if old is not None:
                    old.audit_timeouts += 1
                info["excluded"].add(info["auditor"])
                alt = self._pick(a, b, bi == 0,
                                 bi == len(job.blocks) - 1,
                                 exclude={rec["miner"]}
                                 | info["excluded"],
                                 require_jacobi=bool(
                                     job.jacobi_window
                                     and bi == len(job.blocks) - 1))
                job.audits.append({
                    "step": rec["step"], "block_idx": bi,
                    "miner": rec["miner"], "auditor": info["auditor"],
                    "mode": "audit-timeout", "ok": None})
                if alt is not None:
                    alt.queue.append(self._audit_task(job, rec, miner=alt))
                    info["auditor"] = alt.id
                    info["dispatched_at"] = now
                    job.pending_auditor = alt.id
                else:
                    del job.pending_audits[key]
                    job.deferred_audits.append(dict(
                        rec, audit_excluded=sorted(info["excluded"])))
                    job.settle_held = True
            for rec in list(job.deferred_audits):
                at = rec.get("retro_dispatched_at")
                if not at or now - at <= self.audit_timeout_s:
                    continue
                old = self.miners.get(rec.get("retro_auditor") or "")
                if old is not None:
                    old.audit_timeouts += 1
                excl = set(rec.get("audit_excluded", []))
                excl.add(rec.get("retro_auditor"))
                rec["audit_excluded"] = sorted(x for x in excl if x)
                rec["retro_auditor"] = None
                rec["retro_dispatched_at"] = None
            if job.deferred_audits:
                self._drain_deferred()

    def _jacobi_lock(self, job, next_tokens):
        """One Jacobi/Lookahead iteration finished: next_tokens is
        argmax at every dispatched position.  Lock the accepted
        guess prefix + bonus token (exact greedy prefix, >= 1
        token), refill the guess window (pool-locked n-gram
        copy, trajectory tail as padding).  Mirrors
        cin.jacobi.lookahead_generate(refill='pool-locked')."""
        locked_len = len(job.tokens)
        guess = list(job.guess)
        p = list(next_tokens[locked_len - 1:
                              locked_len + len(guess)])
        a = J._accepted(guess, p)
        remaining = job.n_new - (locked_len - job.prompt_len)
        new_locked = (guess[:a] + [p[a]])[:remaining]
        job.jacobi_history.append({
            "iteration": job.step, "guess": guess, "accepted": a,
            "locked": len(new_locked),
            "rows": locked_len + len(guess)})
        pool = job.jacobi_pool
        # pool-locked refill (best measured): harvest only
        # prompt+locked text; trajectory continuations are
        # conditioned on wrong tokens and poison the refill.
        job.tokens = job.tokens + new_locked
        pool.harvest(job.tokens)
        remaining = job.n_new - (len(job.tokens) - job.prompt_len)
        if remaining <= 0:
            job.guess = []
            return
        need = min(job.jacobi_window, remaining)
        traj = list(p[a + 1:])
        cont = pool.lookup(job.tokens, need)
        job.guess = (cont + traj + [job.tokens[-1]] * need)[:need] \
            if cont else (traj + [job.tokens[-1]] * need)[:need]

    def _advance(self, job, out_bytes, next_token, out_hash,
                 next_tokens=None):
        job.prev_hash = out_hash
        job.chain_head = out_hash
        if job.block_idx == len(job.blocks) - 1:
            if job.jacobi_window:
                self._jacobi_lock(job, next_tokens)
            else:
                job.tokens.append(int(next_token))
            job.step += 1
            job.block_idx = 0
            job.prev_hash = ""   # hash chain is per generation step
            job.cur_input = None
            if len(job.tokens) - job.prompt_len >= job.n_new:
                # delivery is done now; audits may still be running
                # in parallel and only gate settlement
                job.status = "done"
                job.finished = time.time()
                self._maybe_settle(job)
                with job.cond:
                    job.cond.notify_all()
                return
        else:
            job.cur_input = out_bytes
            job.block_idx += 1
        self._dispatch(job)

    def _settle(self, job):
        """Per-miner payment proportional to layers x steps, via the
        existing escrow/settle worker. Buyer source decides
        redeemability; never marks redeemable."""
        try:
            from .chain import queue_shard_settlement
        except Exception:
            return
        # weight = layers + embed/head layer-equivalents: the
        # last stage (final norm + lm_head + sampling ~3.09x one
        # layer, DynaPipe) is priced separately instead of being
        # paid as plain layers. Total job price unchanged.
        per_owner = {}
        n_blocks = len(job.blocks)
        for rec in job.records:
            layers = rec["layers"][1] - rec["layers"][0]
            w = PS.block_weight(layers, embed=rec["block_idx"] == 0,
                                head=rec["block_idx"] == n_blocks - 1)
            per_owner.setdefault(rec["owner"], 0.0)
            per_owner[rec["owner"]] += w
        total_layers = sum(per_owner.values()) or 1
        # reference quote for the whole job, split by layer share
        from .chain import price_micro
        total_pay = price_micro(
            S.MODEL_NAME, job.prompt_len, job.n_new,
            shard_bytes=min(b - a for a, b in job.blocks)
            * LAYER_BYTES_EST)
        total_pay = max(total_pay, 2000 * len(per_owner))
        # exact split: floor shares + remainder to largest contributor;
        # sum(pay) == total_pay always (formal invariant: settle<=escrow)
        owners = sorted(per_owner.items(), key=lambda kv: -kv[1])
        shares = PS.split_payment(total_pay, owners)
        for owner, layers in owners:
            pay = shares[owner]
            ok = queue_shard_settlement(
                owner, pay, job.prompt_len, job.n_new,
                label=f"shard:{job.id}")
            job.settlements.append({"owner": owner, "weight": layers,
                                    "payment_micro": pay, "queued": ok})

    def wait(self, job, timeout=900):
        """Wait for delivery (done/invalid), not for audits."""
        deadline = time.time() + timeout
        while job.status == "running" and time.time() < deadline:
            with self.lock:
                self._sweep()
            with job.cond:
                job.cond.wait_for(lambda: job.status != "running",
                                  timeout=1.0)
        return job

    def public_job(self, job):
        with self.lock:
            self._sweep()
        tok = self.get_tokenizer()
        out = {
            "job_id": job.id, "status": job.status, "error": job.error,
            "tokens": job.tokens, "prompt_len": job.prompt_len,
            "generated": job.tokens[job.prompt_len:],
            "blocks": job.blocks, "bits": job.bits,
            "assigned": {str(k): v for k, v in job.assigned.items()},
            # S-fix #7: never expose activation bytes / token lists
            # of a job through the public view (input_b64 leak).
            "records": [{k: v for k, v in r.items()
                         if k not in ("input_b64", "tokens")}
                        for r in job.records],
            "audits": job.audits,
            "cheat_events": job.cheat_events,
            "settlements": job.settlements, "settle_held": job.settle_held,
            "valid": job.valid, "invalid_reason": job.invalid_reason,
            "audits_pending": len(job.pending_audits),
            "deferred_audits": len(job.deferred_audits),
            "hop_rejects": job.hop_rejects,
            "plan": job.plan, "resume_events": job.resume_events,
            "jacobi_window": job.jacobi_window,
            "jacobi_iterations": (len(job.jacobi_history)
                                  if job.jacobi_window else None),
            "jacobi_history": job.jacobi_history,
            "batch_lane": job.batch_lane,
            "batched_blocks": job.batched_blocks,
            "hedge_events": job.hedge_events,
            "hash_chain_head": job.chain_head,
            "elapsed_s": round((job.finished or time.time())
                               - job.created, 2),
        }
        if tok:
            out["text"] = tok.decode(job.tokens)
            out["generated_text"] = tok.decode(
                job.tokens[job.prompt_len:])
        return out

    def stats(self):
        with self.lock:
            self._sweep()
        now = time.time()
        return {
            "shard_miners": [
                {"id": m.id, "owner": m.owner, "ranges": m.ranges,
                 "embed": m.embed, "head": m.head,
                 "endpoint": m.endpoint,
                 "online": m.online(now), "queued": len(m.queue),
                 "done": m.done, "cheats": m.cheats,
                 "audit_timeouts": m.audit_timeouts,
                 "hop_rejects": m.hop_rejects,
                 "jacobi": getattr(m, "jacobi", False),
                 "comp": getattr(m, "comp", False),
                 "phi": round(m.phi.phi(now), 2),
                 "phi_level": m.phi.level(now),
                 "profile": (m.profile.public()
                             if m.profile else None)}
                for m in self.miners.values()],
            "shard_jobs": len(self.jobs),
            "shard_jobs_done": sum(1 for j in self.jobs.values()
                                   if j.status == "done"),
            "shard_jobs_invalid": sum(1 for j in self.jobs.values()
                                      if not j.valid),
            "audits_pending": sum(len(j.pending_audits)
                                  for j in self.jobs.values()),
            "hedge": {"primaries": self.hedge_budget.primaries,
                      "hedges": self.hedge_budget.hedges,
                      "extra_rate": round(
                          self.hedge_budget.extra_rate(), 4),
                      "budget_frac": self.hedge_budget.frac,
                      "phi_backups": self.phi_backups,
                      "evictions": self.evictions[-10:]},
            "audit_mode": "reference" if self.reference() else "redundant",
            "audit_async": True,
            "audit_params": {"p": AP.P_AUDIT, "f": AP.F_LEAF,
                             "m_slash": AP.M_SLASH,
                             "cost_frac": AP.audit_cost_frac(),
                             "ev_cheat_per_g": AP.ev_cheat_per_g(),
                             "spot_max_job_gain_micro":
                                 AP.SPOT_MAX_JOB_GAIN_MICRO},
        }
