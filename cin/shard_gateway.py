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
"""
import base64, json, os, random, struct, threading, time, uuid

from . import shard as S


class ShardMiner:
    def __init__(self, mid, owner, ranges, embed, head,
                 bond_contract_id=None, endpoint=None):
        self.id, self.owner = mid, owner
        self.ranges = [tuple(r) for r in ranges]
        self.embed, self.head = bool(embed), bool(head)
        self.bond_contract_id = bond_contract_id
        # Direct endpoint for decentralized clients (discovery only:
        # execution/settlement then bypass this gateway). None =
        # poll-only miner behind NAT, not directly callable.
        self.endpoint = endpoint
        self.last_seen = time.time()
        self.queue = []          # pending block tasks (dicts)
        self.done = 0
        self.cheats = 0
        self.audit_timeouts = 0
        self.hop_rejects = 0

    def online(self, now=None):
        return (now or time.time()) - self.last_seen < 60

    def covers(self, a, b, embed, head):
        return ((a, b) in self.ranges
                and (not embed or self.embed)
                and (not head or self.head))


class ShardJob:
    def __init__(self, tokens, n_new, blocks, bits, audit_rate,
                 audit_all=False, seed=None):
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
        self.block_rejects = 0     # rejects for current block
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
        self.tokenizer = tokenizer
        self._tok_path = os.environ.get("CIN_SHARD_TOKENIZER")

    # -- reference (audit recompute) --
    def reference(self):
        if self._ref is None and self._ref_cache and os.path.exists(
                os.path.join(self._ref_cache, "manifest.json")):
            self._ref = S.ShardWeights(self._ref_cache)
        return self._ref

    def get_tokenizer(self):
        if self.tokenizer is None and self._tok_path and os.path.exists(
                self._tok_path):
            self.tokenizer = S.Tokenizer(self._tok_path)
        return self.tokenizer

    # -- miner registry --
    def register(self, mid, owner, ranges, embed, head,
                 bond_contract_id=None, endpoint=None):
        with self.lock:
            m = self.miners.get(mid)
            if m is not None and m.owner != owner:
                raise ValueError("miner id owned by another owner")
            if endpoint is not None and not (
                    isinstance(endpoint, str)
                    and endpoint.startswith(("http://", "https://"))
                    and len(endpoint) <= 300):
                raise ValueError("endpoint must be an http(s) URL")
            m = ShardMiner(mid, owner, ranges, embed, head,
                           bond_contract_id,
                           endpoint.rstrip("/") if endpoint else None)
            if mid in self.miners:   # keep queue/stats across re-register
                old = self.miners[mid]
                m.queue, m.done, m.cheats = old.queue, old.done, old.cheats
                m.audit_timeouts = old.audit_timeouts
                m.hop_rejects = old.hop_rejects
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
                alt = self._pick(a, b, bi == 0, head, exclude=excl)
                if alt is None:
                    still.append(rec); continue
                alt.queue.append(
                    self._audit_task(job, rec, "shard_retro_audit"))
                rec["retro_auditor"] = alt.id
                rec["retro_dispatched_at"] = time.time()
                still.append(rec)
            job.deferred_audits = still

    def poll(self, mid):
        with self.lock:
            self._sweep()
            m = self.miners.get(mid)
            if m is None:
                raise KeyError(mid)
            m.last_seen = time.time()
            if m.queue:
                # delivery before audit: optimistic pipeline tasks
                # jump ahead of parallel audit recomputes
                for i, t in enumerate(m.queue):
                    if t.get("kind") == "shard":
                        return m.queue.pop(i)
                return m.queue.pop(0)
            return None

    def _pick(self, a, b, embed, head, exclude=(), prefer_distinct=()):
        now = time.time()
        cands = [m for m in self.miners.values()
                 if m.online(now) and m.covers(a, b, embed, head)
                 and m.id not in exclude and m.cheats == 0]
        if not cands:
            return None
        fresh = [m for m in cands if m.id not in prefer_distinct]
        pool = fresh or cands
        return min(pool, key=lambda m: len(m.queue))

    # -- job lifecycle --
    def submit(self, tokens, n_new, blocks, bits=32, audit_rate=0.25,
               audit_all=False, seed=None):
        # validate blocks tile [0,24)
        blocks = [tuple(b) for b in blocks]
        if (not blocks or blocks[0][0] != 0
                or blocks[-1][1] != S.LAYERS
                or any(blocks[i][1] != blocks[i + 1][0]
                       for i in range(len(blocks) - 1))):
            raise ValueError("blocks must tile [0,24) contiguously")
        if bits not in (32, 12, 8):
            raise ValueError("bits must be 32, 12 or 8")
        if len(tokens) + n_new > 64:
            raise ValueError("prompt+gen > 64 tokens (v1 body-size cap)")
        job = ShardJob(tokens, n_new, blocks, bits, audit_rate,
                       audit_all, seed)
        with self.lock:
            used = []
            for bi, (a, b) in enumerate(blocks):
                m = self._pick(a, b, bi == 0, bi == len(blocks) - 1,
                               prefer_distinct=used)
                if m is None:
                    raise ValueError(
                        f"no online shard miner covers layers [{a},{b})"
                        f"{' embed' if bi == 0 else ''}"
                        f"{' head' if bi == len(blocks) - 1 else ''}")
                job.assigned[bi] = m.id
                used.append(m.id)
            self.jobs[job.id] = job
            self._dispatch(job)
        return job

    def _block_input(self, job):
        if job.block_idx == 0:
            return json.dumps(job.tokens).encode()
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

    def _dispatch(self, job):
        """Queue current block to its assigned miner."""
        bi = job.block_idx
        a, b = job.blocks[bi]
        inp = self._block_input(job)
        task = {
            "kind": "shard",
            "job_id": job.id, "step": job.step, "block_idx": bi,
            "layers": [a, b], "embed": bi == 0,
            "head": bi == len(job.blocks) - 1,
            "bits": job.bits, "T": len(job.tokens),
            "input_b64": base64.b64encode(inp).decode(),
            **self._chain_fields(job, bi, inp, job.prev_hash),
        }
        self.miners[job.assigned[bi]].queue.append(task)
        job.block_dispatched_at = time.time()
        return task

    def _audit_task(self, job, rec, kind="shard_audit"):
        """Recompute task for an already-accepted block, built from
        its record (the job has optimistically moved on). No
        expected output hash is included."""
        bi = rec["block_idx"]; a, b = job.blocks[bi]
        inp = base64.b64decode(rec["input_b64"])
        # chain proof needs the record before this one in the step
        idx = job.records.index(rec) if rec in job.records else -1
        prev_rec = job.records[idx - 1] if idx > 0 else None
        return {
            "kind": kind, "job_id": job.id, "step": rec["step"],
            "block_idx": bi, "layers": [a, b], "embed": bi == 0,
            "head": bi == len(job.blocks) - 1, "bits": job.bits,
            "T": rec.get("T"), "input_b64": rec["input_b64"],
            "input_hash": S.sha256_hex(inp),
            "prev_hash": rec.get("prev_hash", ""),
            "prev_prev_hash": prev_rec["prev_hash"] if prev_rec else "",
            "prev_input_hash": prev_rec["input_hash"]
                               if prev_rec else "",
        }

    @staticmethod
    def _out_bytes(job, block_idx, output_b64, next_token,
                   logits_hash, T):
        """Decode a block output; returns (bytes, error)."""
        head = block_idx == len(job.blocks) - 1
        if head:
            if next_token is None or not logits_hash:
                return None, "head block needs next_token+logits_hash"
            try:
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
        expect = T * S.iface_bytes_per_token(job.bits)
        if len(out) != expect:
            return None, f"output {len(out)}B != expected {expect}B"
        return out, None

    def complete(self, mid, job_id, step, block_idx, output_b64=None,
                 next_token=None, logits_hash=None, audit=False,
                 claimed_input_hash=None, claimed_output_hash=None):
        with self.lock:
            self._sweep()
            job = self.jobs.get(job_id)
            m = self.miners.get(mid)
            if job is None or m is None:
                raise KeyError("unknown job or miner")
            m.last_seen = time.time()
            if audit:
                return self._audit_complete(
                    job, m, step, block_idx, output_b64, next_token,
                    logits_hash, claimed_input_hash)
            if job.status != "running":
                return {"accepted": False, "error": "job finished"}
            if step != job.step or block_idx != job.block_idx:
                return {"accepted": False, "error": "stale block"}
            if mid != job.assigned.get(block_idx):
                return {"accepted": False,
                        "error": "submitter is not the assigned miner"}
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
                self._redispatch_block(job, reason="input_hash mismatch")
                return {"accepted": False,
                        "error": "input_hash mismatch: computed on "
                                 "wrong/tampered input, block "
                                 "redispatched"}
            out_bytes, err = self._out_bytes(
                job, block_idx, output_b64, next_token, logits_hash,
                len(job.tokens))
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
                   "output_bytes": len(out_bytes), "T": len(job.tokens),
                   "input_b64": base64.b64encode(inp).decode(),
                   "prev_hash": job.prev_hash}
            job.records.append(rec)
            m.done += 1
            job.block_rejects = 0
            # optimistic delivery: dispatch the audit in parallel,
            # then advance immediately -- never wait for the verdict
            audit_state = "none"
            if job.audit_all or job.rng.random() < job.audit_rate:
                audit_state = self._dispatch_audit(job, rec, inp,
                                                   out_bytes)
            self._advance(job, out_bytes, next_token, out_hash)
            return {"accepted": True, "audit": audit_state,
                    "valid": job.valid}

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
            tokens = list(job.tokens[:rec["T"]])
            threading.Thread(
                target=self._reference_audit_thread,
                args=(job, rec, inp, out_bytes, tokens),
                daemon=True).start()
            return "reference-async"
        alt = self._pick(a, b, bi == 0, head, exclude=(rec["miner"],))
        if alt is None:
            job.audits.append({
                "step": rec["step"], "block_idx": bi,
                "miner": rec["miner"],
                "mode": "deferred-no-auditor", "ok": None})
            job.deferred_audits.append(dict(rec))
            job.settle_held = True
            return "deferred"
        alt.queue.append(self._audit_task(job, rec))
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
        if bi == 0:
            x = S.block_forward(ref, a, b, None, embed_tokens=tokens)
            exp = S.iface_encode(x, job.bits)
        elif head:
            nxt, logits_b = S.block_forward(
                ref, a, b, S.iface_decode(inp, rec["T"], job.bits),
                head=True)
            exp = struct.pack("<q", nxt) + \
                bytes.fromhex(S.sha256_hex(logits_b))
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
                        claimed_input_hash=None):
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
                                         rec.get("T") or 0)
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
                 "mode": mode, "slashed_micro": 0}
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
                             exclude=(cur,))
            if alt is not None:
                job.assigned[bi] = alt.id
                job.block_rejects = 0
                self._dispatch(job)
                return f"reassigned to {alt.id} ({reason})"
        self._dispatch(job)
        return f"redispatched to {job.assigned.get(bi)} ({reason})"

    def _sweep(self, now=None):
        """Lazy timeout enforcement on gateway entry points: a block
        whose miner never completes is reassigned; an audit whose
        auditor never returns is reassigned or deferred. Nothing
        waits forever on a silent miner."""
        now = now or time.time()
        for job in list(self.jobs.values()):
            if job.status == "running" \
                    and job.block_dispatched_at \
                    and now - job.block_dispatched_at \
                    > self.task_timeout_s:
                bi = job.block_idx; a, b = job.blocks[bi]
                cur = job.assigned.get(bi)
                alt = self._pick(a, b, bi == 0,
                                 bi == len(job.blocks) - 1,
                                 exclude=(cur,))
                job.hop_rejects.append({
                    "step": job.step, "block_idx": bi, "miner": cur,
                    "reason": "block dispatch timeout"})
                if alt is not None:
                    job.assigned[bi] = alt.id
                self._dispatch(job)  # resets the dispatch clock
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
                                 | info["excluded"])
                job.audits.append({
                    "step": rec["step"], "block_idx": bi,
                    "miner": rec["miner"], "auditor": info["auditor"],
                    "mode": "audit-timeout", "ok": None})
                if alt is not None:
                    alt.queue.append(self._audit_task(job, rec))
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

    def _advance(self, job, out_bytes, next_token, out_hash):
        job.prev_hash = out_hash
        job.chain_head = out_hash
        if job.block_idx == len(job.blocks) - 1:
            job.tokens.append(int(next_token))
            job.step += 1
            job.block_idx = 0
            job.prev_hash = ""   # hash chain is per generation step
            job.cur_input = None
            if job.step >= job.n_new:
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
        per_owner = {}
        for rec in job.records:
            layers = rec["layers"][1] - rec["layers"][0]
            per_owner.setdefault(rec["owner"], 0)
            per_owner[rec["owner"]] += layers
        total_layers = sum(per_owner.values()) or 1
        # reference quote for the whole job, split by layer share
        from .chain import price_micro
        total_pay = price_micro(S.MODEL_NAME, job.prompt_len, job.n_new)
        total_pay = max(total_pay, 2000 * len(per_owner))
        # exact split: floor shares + remainder to largest contributor;
        # sum(pay) == total_pay always (formal invariant: settle<=escrow)
        owners = sorted(per_owner.items(), key=lambda kv: -kv[1])
        shares = {o: total_pay * l // total_layers for o, l in owners}
        shares[owners[0][0]] += total_pay - sum(shares.values())
        assert sum(shares.values()) == total_pay
        for owner, layers in owners:
            pay = shares[owner]
            ok = queue_shard_settlement(
                owner, pay, job.prompt_len, job.n_new,
                label=f"shard:{job.id}")
            job.settlements.append({"owner": owner, "layers": layers,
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
            "records": job.records, "audits": job.audits,
            "cheat_events": job.cheat_events,
            "settlements": job.settlements, "settle_held": job.settle_held,
            "valid": job.valid, "invalid_reason": job.invalid_reason,
            "audits_pending": len(job.pending_audits),
            "deferred_audits": len(job.deferred_audits),
            "hop_rejects": job.hop_rejects,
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
                 "bond_contract_id": m.bond_contract_id,
                 "online": m.online(now), "queued": len(m.queue),
                 "done": m.done, "cheats": m.cheats,
                 "audit_timeouts": m.audit_timeouts,
                 "hop_rejects": m.hop_rejects}
                for m in self.miners.values()],
            "shard_jobs": len(self.jobs),
            "shard_jobs_done": sum(1 for j in self.jobs.values()
                                   if j.status == "done"),
            "shard_jobs_invalid": sum(1 for j in self.jobs.values()
                                      if not j.valid),
            "audits_pending": sum(len(j.pending_audits)
                                  for j in self.jobs.values()),
            "audit_mode": "reference" if self.reference() else "redundant",
            "audit_async": True,
        }
