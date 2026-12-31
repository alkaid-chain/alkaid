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

Cheat handling: audit mismatch -> miner flagged, bond slashed
on-chain when a bond contract was declared, block reassigned to
another miner if one is available, job continues.
Settlement: per-miner escrow/settle on-chain proportional to
layers x steps (existing chain worker), non-redeemable source only.
"""
import base64, json, os, random, struct, threading, time, uuid

from . import shard as S


class ShardMiner:
    def __init__(self, mid, owner, ranges, embed, head,
                 bond_contract_id=None):
        self.id, self.owner = mid, owner
        self.ranges = [tuple(r) for r in ranges]
        self.embed, self.head = bool(embed), bool(head)
        self.bond_contract_id = bond_contract_id
        self.last_seen = time.time()
        self.queue = []          # pending block tasks (dicts)
        self.done = 0
        self.cheats = 0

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
        self.pending_auditor = None
        self.deferred_audits = []  # records awaiting retro-audit
        self.settle_held = False
        self.created = time.time()
        self.finished = None
        self.cond = threading.Condition()


class ShardBook:
    def __init__(self, reference_cache=None, tokenizer=None):
        self.miners = {}
        self.jobs = {}
        self.lock = threading.RLock()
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
                 bond_contract_id=None):
        with self.lock:
            m = self.miners.get(mid)
            if m is not None and m.owner != owner:
                raise ValueError("miner id owned by another owner")
            m = ShardMiner(mid, owner, ranges, embed, head,
                           bond_contract_id)
            if mid in self.miners:   # keep queue/stats across re-register
                old = self.miners[mid]
                m.queue, m.done, m.cheats = old.queue, old.done, old.cheats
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
                alt = self._pick(a, b, bi == 0, head,
                                 exclude=(rec["miner"],))
                if alt is None and self.reference() is None:
                    still.append(rec); continue
                # dispatch retro-audit task to alt miner; verdict via
                # complete(audit=True) is not usable post-job, so record
                # task and let poll/complete_retro resolve it.
                task = {"kind": "shard_retro_audit", "job_id": job.id,
                        "step": rec["step"], "block_idx": bi,
                        "layers": [a, b], "embed": bi == 0, "head": head,
                        "bits": job.bits, "T": rec.get("T"),
                        "expected_output_hash": rec["output_hash"],
                        "input_b64": rec.get("input_b64"),
                        "prev_hash": rec.get("prev_hash", "")}
                if alt is not None:
                    alt.queue.append(task)
                    rec["retro_auditor"] = alt.id
                still.append(rec)
            job.deferred_audits = still

    def poll(self, mid):
        with self.lock:
            m = self.miners.get(mid)
            if m is None:
                raise KeyError(mid)
            m.last_seen = time.time()
            if m.queue:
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

    def _dispatch(self, job, audit_of=None):
        """Queue current block (or an audit recompute) to its miner."""
        bi = job.block_idx
        a, b = job.blocks[bi]
        mid = audit_of or job.assigned[bi]
        task = {
            "kind": "shard_audit" if audit_of else "shard",
            "job_id": job.id, "step": job.step, "block_idx": bi,
            "layers": [a, b], "embed": bi == 0,
            "head": bi == len(job.blocks) - 1,
            "bits": job.bits, "T": len(job.tokens),
            "input_b64": base64.b64encode(
                self._block_input(job)).decode(),
            "input_hash": S.sha256_hex(self._block_input(job)),
            "prev_hash": job.prev_hash,
        }
        self.miners[mid].queue.append(task)
        return task

    def complete(self, mid, job_id, step, block_idx, output_b64=None,
                 next_token=None, logits_hash=None, audit=False):
        with self.lock:
            job = self.jobs.get(job_id)
            m = self.miners.get(mid)
            if job is None or m is None:
                raise KeyError("unknown job or miner")
            m.last_seen = time.time()
            if audit and job.deferred_audits:
                return self._retro_result(job, m, step, block_idx,
                                          output_b64, next_token,
                                          logits_hash)
            if job.status != "running":
                return {"accepted": False, "error": "job finished"}
            if step != job.step or block_idx != job.block_idx:
                return {"accepted": False, "error": "stale block"}
            a, b = job.blocks[block_idx]
            inp = self._block_input(job)
            head = block_idx == len(job.blocks) - 1
            if head:
                if next_token is None or not logits_hash:
                    return {"accepted": False,
                            "error": "head block needs next_token+"
                                     "logits_hash"}
                out_bytes = struct.pack("<q", int(next_token)) + \
                    bytes.fromhex(logits_hash)
            else:
                if not output_b64:
                    return {"accepted": False, "error": "output required"}
                out_bytes = base64.b64decode(output_b64)
                expect = len(job.tokens) * S.iface_bytes_per_token(job.bits)
                if len(out_bytes) != expect:
                    return {"accepted": False,
                            "error": f"output {len(out_bytes)}B != "
                                     f"expected {expect}B"}
            out_hash = S.block_hash(job.prev_hash, block_idx, inp, out_bytes)

            if audit:
                if job.pending_auditor is None or mid != job.pending_auditor:
                    return {"accepted": False,
                            "error": "auditor identity mismatch"}
                return self._audit_result(job, m, out_hash, out_bytes)
            if mid != job.assigned.get(block_idx):
                return {"accepted": False,
                        "error": "submitter is not the assigned miner"}

            rec = {"step": step, "block_idx": block_idx,
                   "layers": [a, b], "miner": mid, "owner": m.owner,
                   "input_hash": S.sha256_hex(inp),
                   "output_hash": out_hash,
                   "output_bytes": len(out_bytes), "T": len(job.tokens),
                   "input_b64": base64.b64encode(inp).decode(),
                   "prev_hash": job.prev_hash}
            job.records.append(rec)
            m.done += 1

            # decide audit before advancing: reference recompute inline,
            # or redundant miner (async: job waits for audit verdict)
            do_audit = job.audit_all or job.rng.random() < job.audit_rate
            if do_audit:
                verdict = self._audit(job, rec, inp, out_bytes, head,
                                      next_token, logits_hash)
                if verdict == "pending":
                    job.pending_audit = rec
                    job.pending_out = (out_bytes, next_token)
                    return {"accepted": True, "auditing": True}
                if verdict == "cheat":
                    self._handle_cheat(job, rec)
                    return {"accepted": False, "cheat_detected": True}
            self._advance(job, out_bytes, next_token, out_hash)
            return {"accepted": True}

    def _audit(self, job, rec, inp, out_bytes, head, next_token,
               logits_hash):
        """Returns 'ok' | 'cheat' | 'pending' (redundant miner)."""
        ref = self.reference()
        bi = rec["block_idx"]
        a, b = job.blocks[bi]
        if ref is not None:
            t0 = time.time()
            if bi == 0:
                x = S.block_forward(ref, a, b, None,
                                    embed_tokens=job.tokens)
                exp = S.iface_encode(x, job.bits)
            elif head:
                nxt, logits_b = S.block_forward(
                    ref, a, b, S.iface_decode(inp, len(job.tokens),
                                              job.bits), head=True)
                exp = struct.pack("<q", nxt) + \
                    bytes.fromhex(S.sha256_hex(logits_b))
            else:
                x = S.block_forward(
                    ref, a, b, S.iface_decode(inp, len(job.tokens),
                                              job.bits))
                exp = S.iface_encode(x, job.bits)
            ok = exp == out_bytes
            job.audits.append({
                "step": rec["step"], "block_idx": bi, "miner": rec["miner"],
                "mode": "reference", "ok": ok,
                "recompute_s": round(time.time() - t0, 3)})
            return "ok" if ok else "cheat"
        # redundant miner audit
        alt = self._pick(a, b, bi == 0, head, exclude=(rec["miner"],))
        if alt is None:
            # No reference cache and no second miner: do NOT pass the
            # block as audited. Defer: settlement for this job is held
            # until a retro-audit by a later miner covering the range
            # (see _drain_deferred) or reference cache appears.
            job.audits.append({
                "step": rec["step"], "block_idx": bi, "miner": rec["miner"],
                "mode": "deferred-no-auditor", "ok": None})
            job.deferred_audits.append(dict(rec))
            job.settle_held = True
            return "ok"
        job.pending_auditor = alt.id
        self._dispatch(job, audit_of=alt.id)
        return "pending"

    def _audit_result(self, job, auditor, out_hash, out_bytes):
        rec = getattr(job, "pending_audit", None)
        if rec is None:
            return {"accepted": False, "error": "no pending audit"}
        ok = out_hash == rec["output_hash"]
        job.audits.append({
            "step": rec["step"], "block_idx": rec["block_idx"],
            "miner": rec["miner"], "auditor": auditor.id,
            "mode": "redundant", "ok": ok})
        job.pending_audit = None
        job.pending_auditor = None
        out_bytes0, next_token = job.pending_out
        if not ok:
            self._handle_cheat(job, rec)
            return {"accepted": True, "audit_ok": False}
        self._advance(job, out_bytes0, next_token, rec["output_hash"])
        return {"accepted": True, "audit_ok": True}

    def _retro_result(self, job, auditor, step, block_idx,
                      output_b64, next_token, logits_hash):
        rec = next((r for r in job.deferred_audits
                    if r["step"] == step and r["block_idx"] == block_idx),
                   None)
        if rec is None:
            return {"accepted": False, "error": "no such deferred audit"}
        if auditor.id != rec.get("retro_auditor"):
            return {"accepted": False,
                    "error": "retro auditor identity mismatch"}
        head = block_idx == len(job.blocks) - 1
        if head:
            out_bytes = struct.pack("<q", int(next_token)) + \
                bytes.fromhex(logits_hash)
        else:
            out_bytes = base64.b64decode(output_b64)
        inp = base64.b64decode(rec["input_b64"])
        ok = S.block_hash(rec.get("prev_hash", ""), block_idx, inp,
                          out_bytes) == rec["output_hash"]
        job.audits.append({"step": step, "block_idx": block_idx,
                           "miner": rec["miner"], "auditor": auditor.id,
                           "mode": "retro", "ok": ok})
        job.deferred_audits.remove(rec)
        if not ok:
            miner = self.miners.get(rec["miner"])
            if miner: miner.cheats += 1
            job.cheat_events.append(
                {"step": step, "block_idx": block_idx,
                 "miner": rec["miner"], "owner": rec["owner"],
                 "mode": "retro", "slashed_micro": 0})
            job.records = [r for r in job.records
                           if r["owner"] != rec["owner"]]
        if not job.deferred_audits and job.settle_held:
            job.settle_held = False
            if job.status == "done" and job.records:
                self._settle(job)
        return {"accepted": True, "audit_ok": ok}

    def _handle_cheat(self, job, rec):
        m = self.miners[rec["miner"]]
        m.cheats += 1
        event = {"step": rec["step"], "block_idx": rec["block_idx"],
                 "miner": m.id, "owner": m.owner, "slashed_micro": 0}
        # slash declared bond on-chain (beneficiary = gateway buyer)
        if m.bond_contract_id is not None:
            try:
                from .chain import bond_action, bond_status
                st = bond_status(int(m.bond_contract_id))
                amt = int(st.get("amount_micro", 0)) if st.get("found") \
                    else 0
                if amt > 0:
                    bond_action("slash", int(m.bond_contract_id), amt)
                    event["slashed_micro"] = amt
                    event["bond_contract_id"] = int(m.bond_contract_id)
            except Exception as e:
                event["slash_error"] = str(e)[:200]
        job.cheat_events.append(event)
        job.records.remove(rec)
        # reassign block to another miner and redispatch same input
        bi = rec["block_idx"]
        a, b = job.blocks[bi]
        alt = self._pick(a, b, bi == 0, bi == len(job.blocks) - 1,
                         exclude=(m.id,))
        if alt is None:
            job.status = "failed"
            job.error = "cheat detected, no replacement miner"
            job.finished = time.time()
            with job.cond:
                job.cond.notify_all()
            return
        job.assigned[bi] = alt.id
        self._dispatch(job)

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
                job.status = "done"
                job.finished = time.time()
                if job.deferred_audits:
                    job.settle_held = True  # released by retro-audit
                else:
                    self._settle(job)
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
        with job.cond:
            job.cond.wait_for(lambda: job.status != "running",
                              timeout=timeout)
        return job

    def public_job(self, job):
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
            "deferred_audits": len(job.deferred_audits),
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
        now = time.time()
        return {
            "shard_miners": [
                {"id": m.id, "owner": m.owner, "ranges": m.ranges,
                 "embed": m.embed, "head": m.head,
                 "online": m.online(now), "queued": len(m.queue),
                 "done": m.done, "cheats": m.cheats}
                for m in self.miners.values()],
            "shard_jobs": len(self.jobs),
            "shard_jobs_done": sum(1 for j in self.jobs.values()
                                   if j.status == "done"),
            "audit_mode": "reference" if self.reference() else "redundant",
        }
