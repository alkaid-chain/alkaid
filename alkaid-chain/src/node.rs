//! Node: append-only block log persistence, mempool, TCP gossip sync.
//!
//! Wire protocol (line-based, hex payloads):
//!   HELLO <height>            -> peer replies BLOCKS <from> or nothing
//!   GETBLOCKS <from_height>   -> BLOCK <hex> * n, then END
//!   BLOCK <hex>               -> gossip push, validated on receipt
//!   TX <hex>                  -> gossip push into mempool
use crate::bft::{decode_vote, encode_vote, BftError, FinalityCheckpoint,
    SignedVote, VoteKind};
use crate::codec::*;
use crate::crypto::{from_hex, sha256, to_hex, verify, Keypair};
use crate::{AccountId, AcuBalance, Chain, SignedBlock, SignedTx, TxError};
use serde_json::{json, Value};
use std::fs::OpenOptions;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
#[cfg(unix)]
use std::os::unix::net::{UnixListener, UnixStream};

/// P2P transport: TCP `host:port` or Unix socket `unix:/path`.
/// Unix sockets let co-located validators mesh on hosts where only
/// a few TCP ports may be bound (ct8 reserved ports); the wire
/// protocol is identical.
pub enum PeerStream {
    Tcp(TcpStream),
    #[cfg(unix)]
    Unix(UnixStream),
}

impl PeerStream {
    pub fn connect(addr: &str) -> std::io::Result<Self> {
        #[cfg(unix)]
        if let Some(path) = addr.strip_prefix("unix:") {
            return Ok(PeerStream::Unix(UnixStream::connect(path)?));
        }
        Ok(PeerStream::Tcp(TcpStream::connect(addr)?))
    }
    fn try_clone(&self) -> std::io::Result<Self> {
        match self {
            PeerStream::Tcp(s) => Ok(PeerStream::Tcp(s.try_clone()?)),
            #[cfg(unix)]
            PeerStream::Unix(s) => Ok(PeerStream::Unix(s.try_clone()?)),
        }
    }
    fn set_read_timeout(&self, t: Option<Duration>) -> std::io::Result<()> {
        match self {
            PeerStream::Tcp(s) => s.set_read_timeout(t),
            #[cfg(unix)]
            PeerStream::Unix(s) => s.set_read_timeout(t),
        }
    }
    fn set_write_timeout(&self, t: Option<Duration>) -> std::io::Result<()> {
        match self {
            PeerStream::Tcp(s) => s.set_write_timeout(t),
            #[cfg(unix)]
            PeerStream::Unix(s) => s.set_write_timeout(t),
        }
    }
}

impl Read for PeerStream {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        match self {
            PeerStream::Tcp(s) => s.read(buf),
            #[cfg(unix)]
            PeerStream::Unix(s) => s.read(buf),
        }
    }
}

impl Write for PeerStream {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        match self {
            PeerStream::Tcp(s) => s.write(buf),
            #[cfg(unix)]
            PeerStream::Unix(s) => s.write(buf),
        }
    }
    fn flush(&mut self) -> std::io::Result<()> {
        match self {
            PeerStream::Tcp(s) => s.flush(),
            #[cfg(unix)]
            PeerStream::Unix(s) => s.flush(),
        }
    }
}
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

pub struct Node {
    pub chain: Chain,
    pub allocations: Vec<(AccountId, AcuBalance)>,
    pub mempool: Vec<SignedTx>,
    pub data_dir: PathBuf,
    pub keypair: Option<Keypair>,
    /// BFT votes this node cast (prevote on produce/accept, precommit
    /// once a polka is seen) waiting to be gossiped by the caller /
    /// P2P handler. Drain with `take_outbox_votes`.
    outbox_votes: Vec<SignedVote>,
    /// Current BFT round for the tip height (timeout-driven).
    bft_round: u64,
    bft_round_height: u64,
    /// Fallback-proposer timing: when the tip last changed height.
    /// If the rotation proposer is offline, the next validator in
    /// rotation order may produce after ALKAID_FALLBACK_MS
    /// (default 3000) of tip staleness, staggered by rotation
    /// distance so live validators do not all fallback at once.
    tip_height_seen: u64,
    tip_since: std::time::Instant,
}

impl Node {
    pub fn open(
        data_dir: PathBuf,
        validators: Vec<AccountId>,
        allocations: Vec<(AccountId, AcuBalance)>,
        keypair: Option<Keypair>,
    ) -> std::io::Result<Self> {
        std::fs::create_dir_all(&data_dir)?;
        let snap_path = data_dir.join("snapshot.json");
        let mut rotated_from: Option<Vec<AccountId>> = None;
        let mut chain = if snap_path.exists() {
            let v: Value = serde_json::from_str(&std::fs::read_to_string(&snap_path)?)
                .expect("corrupt snapshot json");
            // Validator rotation: historical blocks were signed by the
            // snapshot's validator set, so replay under that set; the CLI
            // set takes over for new blocks after replay (below). This
            // makes --seed/--validators rotation lossless on one node.
            let snap_validators: Vec<AccountId> = v["validators"].as_array()
                .map(|a| a.iter().filter_map(|x| x.as_str())
                    .filter_map(|s| from_hex(s))
                    .filter_map(|b| <[u8; 32]>::try_from(b.as_slice()).ok())
                    .collect())
                .unwrap_or_default();
            if !snap_validators.is_empty() && snap_validators != validators {
                // S-fix #13: a snapshot whose validator set is
                // disjoint from the operator-configured set is not
                // a rotation, it is a foreign/tampered snapshot
                // (its signer would be self-appointed). Reject.
                if !snap_validators.iter().any(|v| validators.contains(v)) {
                    panic!("snapshot validator set disjoint from configured set");
                }
                rotated_from = Some(snap_validators.clone());
            }
            let replay_set = if snap_validators.is_empty() {
                validators.clone()
            } else { snap_validators };
            chain_from_snapshot(&v, replay_set)
                .expect("snapshot failed conservation/parse check")
        } else {
            Chain::genesis(validators.clone(), &allocations)
        };
        let snap_height = chain.state.height;
        let log = data_dir.join("blocks.log");
        if log.exists() {
            let content = std::fs::read_to_string(&log)?;
            for line in content.lines().filter(|l| !l.trim().is_empty()) {
                let bytes = from_hex(line.trim()).expect("corrupt block log hex");
                let sb = decode_signed_block(&bytes).expect("corrupt block log entry");
                if sb.block.height <= snap_height {
                    // already in snapshot; keep recent ones for queries
                    if sb.block.height + 1000 > snap_height {
                        chain.blocks.push(sb);
                    }
                } else {
                    chain.accept_block(sb).expect("block log replay failed");
                }
            }
        }
        chain.prune_blocks(10000);
        chain.validators = validators.clone(); // rotation point: new blocks, new set
        // BFT set follows the block-validator set. NOTE: rotating the
        // set restarts finality (old-set votes no longer verify);
        // epoch checkpoints for set changes are not implemented yet.
        chain.bft.validators = crate::bft::BftEngine::new(validators).validators;
        let tip_height_seen = chain.state.height;
        let mut node = Node { chain, allocations, mempool: Vec::new(),
            data_dir, keypair, outbox_votes: Vec::new(),
            bft_round: 0, bft_round_height: 0,
            tip_height_seen, tip_since: std::time::Instant::now() };
        node.replay_votes();
        if rotated_from.is_some() {
            // Persist the rotation immediately: snapshot now carries
            // the new set at the current tip, so a restart before the
            // next periodic snapshot does not replay new-set blocks
            // under the old snapshot set (which would fail/panic).
            // This also makes rollback (new set -> old set) symmetric.
            node.write_snapshot()?;
        }
        Ok(node)
    }

    fn persist(&mut self, sb: &SignedBlock) -> std::io::Result<()> {
        {
            let mut f = OpenOptions::new().create(true).append(true)
                .open(self.data_dir.join("blocks.log"))?;
            writeln!(f, "{}", to_hex(&encode_signed_block(sb)))?;
            f.sync_all()?;
        }
        self.chain.prune_blocks(10000);
        let every: u64 = std::env::var("ALKAID_SNAPSHOT_EVERY").ok()
            .and_then(|v| v.parse().ok()).unwrap_or(10000);
        if every > 0 && sb.block.height % every == 0 {
            self.write_snapshot()?;
        }
        Ok(())
    }

    /// Write state snapshot atomically, then rewrite blocks.log with
    /// only the most recent ALKAID_LOG_KEEP blocks (default 1000).
    pub fn write_snapshot(&self) -> std::io::Result<()> {
        let tmp = self.data_dir.join("snapshot.json.tmp");
        let dst = self.data_dir.join("snapshot.json");
        {
            let mut f = std::fs::File::create(&tmp)?;
            // Only sign if our key is in the current validator set;
            // chain_from_snapshot rejects a signer outside the set.
            let signer = self.keypair.as_ref()
                .filter(|kp| self.chain.validators.contains(&kp.account()));
            write!(f, "{}", snapshot_json_signed(&self.chain, signer))?;
            f.sync_all()?;
        }
        std::fs::rename(&tmp, &dst)?;
        let keep: usize = std::env::var("ALKAID_LOG_KEEP").ok()
            .and_then(|v| v.parse().ok()).unwrap_or(1000);
        let blocks = &self.chain.blocks;
        let start = blocks.len().saturating_sub(keep);
        let log_tmp = self.data_dir.join("blocks.log.tmp");
        {
            let mut f = std::fs::File::create(&log_tmp)?;
            for b in &blocks[start..] {
                writeln!(f, "{}", to_hex(&encode_signed_block(b)))?;
            }
            f.sync_all()?;
        }
        std::fs::rename(&log_tmp, self.data_dir.join("blocks.log"))?;
        // Bound votes.log the same way: keep only retained votes
        // (recent heights + checkpoint-forming precommits).
        let votes_tmp = self.data_dir.join("votes.log.tmp");
        {
            let mut f = std::fs::File::create(&votes_tmp)?;
            for sv in self.chain.bft.retained_votes() {
                writeln!(f, "{}", to_hex(&encode_vote(&sv)))?;
            }
            f.sync_all()?;
        }
        std::fs::rename(&votes_tmp, self.data_dir.join("votes.log"))?;
        Ok(())
    }

    pub fn submit_tx(&mut self, stx: SignedTx) -> Result<(), TxError> {
        if !stx.verify() { return Err(TxError::BadSignature); }
        // M1/M3: mempool cap + bounded expiry window on public submit
        // (legacy v1 txs decode with expiry 0 and are rejected here).
        if self.mempool.len() >= 1000 { return Err(TxError::BadBlock); }
        let h = self.chain.state.height;
        if stx.expiry_height <= h || stx.expiry_height > h + 100_000 {
            return Err(TxError::TxExpired);
        }
        // dry-run against tip state + mempool nonces
        let mut probe = self.chain.state.clone();
        for pending in &self.mempool {
            let _ = probe.apply_signed(pending, &self.chain.next_validator());
        }
        probe.apply_signed(&stx, &self.chain.next_validator())?;
        self.mempool.push(stx);
        Ok(())
    }

    /// Produce on our rotation turn, or as fallback proposer when
    /// the tip has been stale long enough that the rotation
    /// proposer is presumed offline (staggered by rotation
    /// distance: the next validator waits 1x ALKAID_FALLBACK_MS,
    /// the one after 2x, ...). Returns NotValidator when neither.
    fn note_tip(&mut self) {
        let h = self.chain.state.height;
        if h != self.tip_height_seen {
            self.tip_height_seen = h;
            self.tip_since = std::time::Instant::now();
        }
    }

    /// Age of the current tip (for block-interval pacing in main:
    /// with N validators ticking independently, unpaced rotation
    /// would produce ~N blocks per interval).
    pub fn tip_age(&mut self) -> Duration {
        self.note_tip();
        self.tip_since.elapsed()
    }

    pub fn produce(&mut self) -> Result<SignedBlock, TxError> {
        let kp = self.keypair.clone().ok_or(TxError::NotValidator)?;
        self.note_tip();
        let expected = self.chain.next_validator();
        if kp.account() != expected {
            let set = &self.chain.validators;
            let (Some(my_idx), Some(exp_idx)) = (
                set.iter().position(|v| *v == kp.account()),
                set.iter().position(|v| *v == expected),
            ) else { return Err(TxError::NotValidator) };
            let dist = (my_idx + set.len() - exp_idx) % set.len();
            let fallback_ms: u64 = std::env::var("ALKAID_FALLBACK_MS").ok()
                .and_then(|v| v.parse().ok()).unwrap_or(3000);
            if self.tip_since.elapsed()
                < Duration::from_millis(fallback_ms.saturating_mul(dist as u64)) {
                return Err(TxError::NotValidator);
            }
        }
        self.produce_any()
    }

    /// Produce regardless of rotation turn (fallback proposer;
    /// caller enforces timing). Still requires set membership.
    pub fn produce_any(&mut self) -> Result<SignedBlock, TxError> {
        let kp = self.keypair.clone().ok_or(TxError::NotValidator)?;
        // S-fix #14: trial-apply each mempool tx in order; evict
        // poison (expired / nonce-consumed / now-invalid) instead
        // of letting one bad tx block every future block.
        let pending = std::mem::take(&mut self.mempool);
        let mut probe = self.chain.state.clone();
        let mut txs = Vec::new();
        for stx in pending {
            if stx.expiry_height <= self.chain.state.height {
                continue;
            }
            let mut trial = probe.clone();
            if trial.apply_signed(&stx, &kp.account()).is_ok() {
                probe = trial;
                txs.push(stx);
            }
        }
        let txs = txs;
        match self.chain.produce_signed_block(&kp, txs.clone()) {
            Ok(sb) => {
                self.persist(&sb).map_err(|_| TxError::BadBlock)?;
                self.note_tip();
                self.maybe_vote();
                Ok(sb)
            }
            Err(e) => { self.mempool = txs; Err(e) }
        }
    }

    pub fn accept(&mut self, sb: SignedBlock) -> Result<(), TxError> {
        self.chain.accept_block(sb.clone())?;
        self.persist(&sb).map_err(|_| TxError::BadBlock)?;
        self.note_tip();
        // drop mempool txs now included / nonce-consumed
        let state = &self.chain.state;
        self.mempool.retain(|t| t.nonce >= state.nonce(&t.signer));
        self.maybe_vote();
        Ok(())
    }

    /// Fast-sync: install a peer's signed snapshot when the height
    /// gap exceeds what retained-block paging can serve (peer keeps
    /// only the last 10000 blocks; a fresh node at height 0 could
    /// never catch a 425k chain by GETBLOCKS -- it paged through
    /// blocks it could not accept, forever). Snapshot signature +
    /// state_hash + conservation are verified by chain_from_snapshot
    /// (signer must be in our configured validator set).
    pub fn install_snapshot(&mut self, v: &Value) -> bool {
        let validators = self.chain.validators.clone();
        let Some(chain) = chain_from_snapshot(v, validators) else {
            return false;
        };
        if chain.state.height <= self.chain.state.height {
            return false;
        }
        self.chain = chain;
        self.mempool.clear();
        self.outbox_votes.clear();
        self.note_tip();
        self.write_snapshot().is_ok()
    }

    // ---- BFT finality (see bft.rs) ----

    fn persist_vote(&self, sv: &SignedVote) {
        let path = self.data_dir.join("votes.log");
        // S-fix #3: bound votes.log (rotate at cap, default 16MB);
        // snapshot rewrite keeps only retained votes.
        let cap: u64 = std::env::var("ALKAID_VOTES_LOG_MAX_BYTES").ok()
            .and_then(|v| v.parse().ok()).unwrap_or(16 * 1024 * 1024);
        if std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0) > cap {
            let _ = std::fs::rename(&path,
                self.data_dir.join("votes.log.1"));
        }
        match OpenOptions::new().create(true).append(true).open(&path) {
            Ok(mut f) => {
                if writeln!(f, "{}", to_hex(&encode_vote(sv))).is_err()
                    || f.sync_all().is_err() {
                    eprintln!("warning: failed to persist BFT vote");
                }
            }
            Err(e) => eprintln!("warning: cannot open votes.log: {e}"),
        }
    }

    fn replay_votes(&mut self) {
        let log = self.data_dir.join("votes.log");
        if let Ok(content) = std::fs::read_to_string(&log) {
            for line in content.lines().filter(|l| !l.trim().is_empty()) {
                if let Some(sv) = from_hex(line.trim()).and_then(|b| decode_vote(&b)) {
                    // Errors ignored: duplicates/equivocations rebuild
                    // evidence; votes from a rotated-out set are dropped.
                    let _ = self.chain.add_vote(sv);
                }
            }
        }
    }

    /// If this node is a validator and the tip is not final yet:
    /// prevote the tip, and precommit once a polka is visible.
    /// Cast votes are persisted and queued in the outbox for gossip.
    fn maybe_vote(&mut self) {
        let Some(kp) = self.keypair.clone() else { return };
        if !self.chain.bft.is_validator(&kp.account()) { return; }
        let h = self.chain.state.height;
        if h == 0 || h <= self.chain.finalized_height() { return; }
        if self.bft_round_height != h {
            self.bft_round = 0;
            self.bft_round_height = h;
        }
        let round = self.bft_round;
        if !self.chain.bft.has_voted(&kp.account(), h, round, VoteKind::Prevote) {
            if let Ok(sv) = self.chain.cast_prevote_tip(&kp, round) {
                self.persist_vote(&sv);
                self.outbox_votes.push(sv);
            }
        }
        if !self.chain.bft.has_voted(&kp.account(), h, round, VoteKind::Precommit)
            && self.chain.bft.has_polka(h, round, &self.chain.last_hash) {
            if let Ok(sv) = self.chain.cast_precommit_tip(&kp, round) {
                self.persist_vote(&sv);
                self.outbox_votes.push(sv);
            }
        }
    }

    /// Record a peer's vote (persisted; equivocations kept as
    /// evidence). May trigger this node's precommit into the outbox.
    pub fn add_vote(&mut self, sv: SignedVote)
        -> Result<Option<FinalityCheckpoint>, BftError> {
        // S-fix #3: verify (validator membership + signature +
        // dedup) BEFORE persisting. Unauthenticated votes must
        // never reach disk/fsync.
        let v = &sv.vote;
        if !self.chain.bft.is_validator(&v.voter) {
            return Err(BftError::NotValidator);
        }
        if !sv.verify() {
            return Err(BftError::BadSignature);
        }
        let is_new = self.chain.bft.seen_hash(
            &v.voter, v.height, v.round, v.kind) != Some(v.block_hash);
        let out = self.chain.add_vote(sv.clone());
        // Persist only accepted votes, plus equivocation evidence
        // (validly signed conflicting vote).
        if is_new && (out.is_ok()
            || matches!(out, Err(BftError::Equivocation))) {
            self.persist_vote(&sv);
        }
        self.maybe_vote();
        out
    }

    /// Apply a peer's finality checkpoint certificate.
    pub fn apply_checkpoint(&mut self, cp: &FinalityCheckpoint)
        -> Result<Option<FinalityCheckpoint>, BftError> {
        // S-fix #3: verify the certificate first; persist only
        // after it applies (chain.apply_checkpoint verifies quorum
        // signatures before recording anything).
        let new_votes: Vec<SignedVote> = cp.precommits.iter()
            .filter(|sv| {
                let v = &sv.vote;
                self.chain.bft.seen_hash(&v.voter, v.height, v.round,
                    v.kind) != Some(v.block_hash)
            }).cloned().collect();
        let out = self.chain.apply_checkpoint(cp);
        if out.is_ok() {
            for sv in &new_votes { self.persist_vote(sv); }
        }
        self.maybe_vote();
        out
    }

    /// Timeout for the current tip: advance the BFT round and
    /// re-prevote (e.g. after syncing to a different fork, or when
    /// the previous round split without a polka).
    pub fn bft_timeout(&mut self) -> u64 {
        let h = self.chain.state.height;
        if h > 0 && h > self.chain.finalized_height() {
            if self.bft_round_height != h {
                self.bft_round = 0;
                self.bft_round_height = h;
            }
            self.bft_round += 1;
            self.maybe_vote();
        }
        self.bft_round
    }

    pub fn take_outbox_votes(&mut self) -> Vec<SignedVote> {
        std::mem::take(&mut self.outbox_votes)
    }

    /// Slash a double-signing validator using recorded evidence
    /// (block double-sign or BFT vote equivocation).
    /// Returns slash tx to include in a validator-signed block.
    pub fn double_sign_slash_tx(&self, validator: &AccountId, amount: AcuBalance) -> Option<crate::Tx> {
        if self.chain.evidence.iter().any(|(v, _, _, _)| v == validator)
            || self.chain.bft.equivocations.iter().any(|e| &e.voter == validator) {
            Some(crate::Tx::Slash { who: *validator, amount })
        } else { None }
    }
}

// ---- state snapshot (blocks.log pruning) ----
// Snapshot = full State as JSON + tip hash, written atomically
// (tmp + rename + fsync) every ALKAID_SNAPSHOT_EVERY blocks
// (default 10000). After a snapshot, blocks.log is rewritten with
// only the most recent ALKAID_LOG_KEEP blocks (default 1000) for
// alkaid_block queries; restart loads snapshot then replays only
// log blocks newer than the snapshot height. Crash between snapshot
// and log rewrite is safe: replay skips heights <= snapshot.

fn acct_map_json<V: Copy>(m: &std::collections::BTreeMap<AccountId, V>, f: impl Fn(V) -> i64) -> Value {
    Value::Object(m.iter().map(|(k, v)| (to_hex(k), json!(f(*v)))).collect())
}

pub fn snapshot_json(chain: &Chain) -> Value {
    snapshot_json_signed(chain, None)
}

/// M14: snapshot carries sha256 state_hash over canonical JSON and,
/// when the node holds a validator key, an ed25519 signature over it.
pub fn snapshot_json_signed(chain: &Chain, signer: Option<&Keypair>) -> Value {
    let st = &chain.state;
    let mut v = json!({
        "version": 2,
        "height": st.height,
        "last_hash": to_hex(&chain.last_hash),
        "validators": chain.validators.iter().map(|v| to_hex(v)).collect::<Vec<_>>(),
        "balances": acct_map_json(&st.balances, |v: AcuBalance| v.micro()),
        "redeemable": acct_map_json(&st.redeemable, |v: AcuBalance| v.micro()),
        "stakes": acct_map_json(&st.stakes, |v: AcuBalance| v.micro()),
        "stakes_redeemable": acct_map_json(&st.stakes_redeemable, |v: AcuBalance| v.micro()),
        "settled_tasks": st.settled_tasks.iter()
            .map(|(payer, id)| json!({"payer": to_hex(payer), "task_id": id}))
            .collect::<Vec<_>>(),
        "total_issued": st.total_issued.micro(),
        "total_burned": st.total_burned.micro(),
        "nonces": Value::Object(st.nonces.iter().map(|(k, v)| (to_hex(k), json!(v))).collect()),
        "miners": Value::Object(st.miners.iter().map(|(k, v)| (to_hex(k), json!(v))).collect()),
        "models": st.models.iter().map(|((id, ver), m)| json!({
            "model_id": id, "version": ver, "total_params": m.total_params,
            "moe_active_permille": m.moe_active_permille,
            "attn_flops_per_token": m.attn_flops_per_token,
            "precision_tier": m.precision_tier,
            "weights_hash": to_hex(&m.weights_hash) })).collect::<Vec<_>>(),
        "total_workload": st.total_workload.micro(),
        "miner_workload": acct_map_json(&st.miner_workload, |v: crate::AcuWorkload| v.micro()),
        "escrows": st.escrows.iter().map(|((payer, id), (amt, red, dl))| json!({
            "task_id": id, "payer": to_hex(payer),
            "amount": amt.micro(), "redeemable": red.micro(),
            "deadline_height": dl })).collect::<Vec<_>>(),
        "bonds": st.bonds.iter().map(|(id, (miner, ben, amt, red, exp))| json!({
            "contract_id": id, "miner": to_hex(miner),
            "beneficiary": to_hex(ben), "amount": amt.micro(),
            "redeemable": red.micro(), "expiry_height": exp }))
            .collect::<Vec<_>>(),
        "irreversible_fees": st.irreversible_fees.micro(),
        "subsidy_paid": st.subsidy_paid.micro(),
        "period_budget": st.period_budget.micro(),
        "issued_in_period": st.issued_in_period.micro(),
        // "price" kept alongside "price_micro" so an older binary
        // rolled back onto a new snapshot still reads order prices.
        "sell_orders": st.sell_orders.iter().map(|(id, (seller, amt, red, price))| json!({
            "order_id": id, "seller": to_hex(seller), "amount": amt.micro(),
            "redeemable": red.micro(), "price": price,
            "price_micro": price })).collect::<Vec<_>>(),
        "trade_history": st.trade_history.iter()
            .map(|(oid, seller, buyer, amt, price, h)| json!({
                "order_id": oid, "seller": to_hex(seller),
                "buyer": to_hex(buyer), "amount": amt.micro(),
                "price_micro": price, "height": h })).collect::<Vec<_>>(),
        "compute_credits": st.compute_credits.iter().map(|(id, (issuer, miner, holder, cap, expiry, coll, coll_red))| json!({
            "credit_id": id, "issuer": to_hex(issuer), "miner": to_hex(miner), "holder": to_hex(holder),
            "capacity": cap.micro(), "expiry_height": expiry,
            "collateral": coll.micro(), "collateral_redeemable": coll_red.micro() })).collect::<Vec<_>>(),
    });
    let canon = serde_json::to_string(&v).unwrap_or_default();
    let hash = sha256(canon.as_bytes());
    v["state_hash"] = json!(to_hex(&hash));
    if let Some(kp) = signer {
        let mut msg = b"ALKAID-SNAPSHOT-v2".to_vec();
        msg.extend_from_slice(&hash);
        v["signer"] = json!(to_hex(&kp.account()));
        v["signature"] = json!(to_hex(&kp.sign(&msg)));
    }
    v
}

fn parse_acct_hex(s: &str) -> Option<AccountId> {
    from_hex(s)?.try_into().ok()
}

fn acct_map_parse(v: &Value)
    -> Option<std::collections::BTreeMap<AccountId, AcuBalance>> {
    // S-fix #13: strict -- a malformed entry rejects the snapshot
    // instead of being silently dropped (balance deletion).
    let mut m = std::collections::BTreeMap::new();
    if v.is_null() { return Some(m); }
    for (k, val) in v.as_object()? {
        m.insert(parse_acct_hex(k)?,
                 AcuBalance::from_micro(val.as_i64()?));
    }
    Some(m)
}

pub fn chain_from_snapshot(v: &Value, validators: Vec<AccountId>) -> Option<Chain> {
    // S-fix #13: signature is MANDATORY (validator-set signer over
    // the state hash). Unsigned legacy snapshots load only under
    // explicit operator opt-in for one-time migration.
    let allow_unsigned =
        std::env::var("ALKAID_ALLOW_UNSIGNED_SNAPSHOT").as_deref() == Ok("1");
    if v["state_hash"].as_str().is_none() && !allow_unsigned {
        return None;
    }
    if let Some(h) = v["state_hash"].as_str() {
        let mut bare = v.clone();
        if let Some(obj) = bare.as_object_mut() {
            obj.remove("state_hash"); obj.remove("signer");
            obj.remove("signature");
        }
        let canon = serde_json::to_string(&bare).ok()?;
        if to_hex(&sha256(canon.as_bytes())) != h { return None; }
        if !allow_unsigned
            && (v["signer"].as_str().is_none()
                || v["signature"].as_str().is_none()) {
            return None;
        }
        if let (Some(signer), Some(sig)) =
            (v["signer"].as_str(), v["signature"].as_str()) {
            let signer_acct = parse_acct_hex(signer)?;
            if !validators.contains(&signer_acct) { return None; }
            let sig_bytes: [u8; 64] = from_hex(sig)?.try_into().ok()?;
            let mut msg = b"ALKAID-SNAPSHOT-v2".to_vec();
            msg.extend_from_slice(&from_hex(h)?);
            if !verify(&signer_acct, &msg, &sig_bytes) { return None; }
        }
    }
    let mut st = crate::State::default();
    st.height = v["height"].as_u64()?;
    st.balances = acct_map_parse(&v["balances"])?;
    st.redeemable = acct_map_parse(&v["redeemable"])?;
    st.stakes = acct_map_parse(&v["stakes"])?;
    st.stakes_redeemable = acct_map_parse(&v["stakes_redeemable"])?;
    if let Some(a) = v["settled_tasks"].as_array() {
        for x in a {
            if let Some(id) = x.as_u64() {
                // legacy: payer unknown, zero-account namespace guard
                st.settled_tasks.insert(([0u8; 32], id));
            } else if let (Some(payer), Some(id)) = (
                x["payer"].as_str().and_then(parse_acct_hex),
                x["task_id"].as_u64()) {
                st.settled_tasks.insert((payer, id));
            }
        }
    }
    st.total_issued = AcuBalance::from_micro(v["total_issued"].as_i64()?);
    st.total_burned = AcuBalance::from_micro(v["total_burned"].as_i64().unwrap_or(0));
    if let Some(obj) = v["nonces"].as_object() {
        for (k, val) in obj {
            if let (Some(a), Some(n)) = (parse_acct_hex(k), val.as_u64()) {
                st.nonces.insert(a, n);
            }
        }
    }
    if let Some(obj) = v["miners"].as_object() {
        for (k, val) in obj {
            if let (Some(a), Some(n)) = (parse_acct_hex(k), val.as_u64()) {
                st.miners.insert(a, n);
            }
        }
    }
    if let Some(a) = v["models"].as_array() {
        for m in a {
            let id = m["model_id"].as_u64()?;
            let ver = m["version"].as_u64()?;
            st.models.insert((id, ver), crate::vuc::ModelRef {
                version: ver,
                total_params: m["total_params"].as_i64()?,
                moe_active_permille: m["moe_active_permille"].as_i64()?,
                attn_flops_per_token: m["attn_flops_per_token"].as_i64().unwrap_or(0),
                precision_tier: m["precision_tier"].as_u64().unwrap_or(1),
                weights_hash: parse_acct_hex(m["weights_hash"].as_str()?)?,
            });
        }
    }
    st.total_workload = crate::AcuWorkload::from_micro(v["total_workload"].as_i64().unwrap_or(0));
    st.miner_workload = acct_map_parse(&v["miner_workload"])?.into_iter()
        .map(|(k, val)| (k, crate::AcuWorkload::from_micro(val.micro()))).collect();
    if let Some(a) = v["escrows"].as_array() {
        for e in a {
            st.escrows.insert(
                (parse_acct_hex(e["payer"].as_str()?)?, e["task_id"].as_u64()?),
                (AcuBalance::from_micro(e["amount"].as_i64()?),
                 AcuBalance::from_micro(e["redeemable"].as_i64().unwrap_or(0)),
                 e["deadline_height"].as_u64().unwrap_or(0)));
        }
    }
    if let Some(a) = v["bonds"].as_array() {
        for b in a {
            st.bonds.insert(b["contract_id"].as_u64()?,
                (parse_acct_hex(b["miner"].as_str()?)?,
                 parse_acct_hex(b["beneficiary"].as_str()?)?,
                 AcuBalance::from_micro(b["amount"].as_i64()?),
                 AcuBalance::from_micro(b["redeemable"].as_i64().unwrap_or(0)),
                 b["expiry_height"].as_u64().unwrap_or(0)));
        }
    }
    st.irreversible_fees = AcuBalance::from_micro(v["irreversible_fees"].as_i64().unwrap_or(0));
    st.subsidy_paid = AcuBalance::from_micro(v["subsidy_paid"].as_i64().unwrap_or(0));
    st.period_budget = AcuBalance::from_micro(v["period_budget"].as_i64().unwrap_or(0));
    st.issued_in_period = AcuBalance::from_micro(v["issued_in_period"].as_i64().unwrap_or(0));
    if let Some(a) = v["sell_orders"].as_array() {
        for o in a {
            // Compat: current "price_micro", older "price", and the
            // pre-rename legacy key all carry the raw i64 price.
            let price = o["price_micro"].as_i64()
                .or_else(|| o["price"].as_i64())
                .or_else(|| o["price_energy_milli"].as_i64())
                .unwrap_or(0);
            st.sell_orders.insert(o["order_id"].as_u64()?,
                (parse_acct_hex(o["seller"].as_str()?)?,
                 AcuBalance::from_micro(o["amount"].as_i64()?),
                 AcuBalance::from_micro(o["redeemable"].as_i64().unwrap_or(0)),
                 price));
        }
    }
    // Compat: snapshots written before trade history existed have no
    // "trade_history" key; they load with an empty history.
    if let Some(a) = v["trade_history"].as_array() {
        for t in a {
            if let (Some(oid), Some(seller), Some(buyer)) = (
                t["order_id"].as_u64(),
                t["seller"].as_str().and_then(parse_acct_hex),
                t["buyer"].as_str().and_then(parse_acct_hex)) {
                st.trade_history.push((oid, seller, buyer,
                    AcuBalance::from_micro(t["amount"].as_i64().unwrap_or(0)),
                    t["price_micro"].as_i64()
                        .or_else(|| t["price"].as_i64()).unwrap_or(0),
                    t["height"].as_u64().unwrap_or(0)));
            }
        }
    }
    if let Some(a) = v["compute_credits"].as_array() {
        for c in a {
            st.compute_credits.insert(c["credit_id"].as_u64()?,
                (parse_acct_hex(c["issuer"].as_str()?)?,
                 parse_acct_hex(c["miner"].as_str()?)?,
                 parse_acct_hex(c["holder"].as_str().unwrap_or(""))?,
                 crate::AcuWorkload::from_micro(c["capacity"].as_i64()?),
                 c["expiry_height"].as_u64()?,
                 AcuBalance::from_micro(c["collateral"].as_i64()?),
                 AcuBalance::from_micro(c["collateral_redeemable"].as_i64().unwrap_or(0))));
        }
    }
    let last_hash = parse_acct_hex(v["last_hash"].as_str()?)?;
    if !st.check_conservation() { return None; }
    // M14 invariants: no negative balances, redeemable never exceeds
    // its parent balance/stake/escrow/bond.
    for (acct, bal) in &st.balances {
        if *bal < 0 { return None; }
        if st.redeemable_balance(acct) > *bal { return None; }
        if st.redeemable_balance(acct) < 0 { return None; }
    }
    for (acct, stake) in &st.stakes {
        if *stake < 0 { return None; }
        let sr = st.stakes_redeemable.get(acct).copied().unwrap_or_default();
        if sr < 0 || sr > *stake { return None; }
    }
    for (amt, red, _) in st.escrows.values() {
        if *amt <= 0 || *red < 0 || *red > *amt { return None; }
    }
    for (_, _, amt, red, _) in st.bonds.values() {
        if *amt <= 0 || *red < 0 || *red > *amt { return None; }
    }
    if st.total_issued < 0 || st.total_burned < 0 { return None; }
    // S-fix #13: remaining invariants (orphan redeemable, orders,
    // credits, workload/fees non-negative).
    for (acct, red) in &st.redeemable {
        if *red < 0 || *red > st.balance(acct) { return None; }
    }
    for (acct, sr) in &st.stakes_redeemable {
        if *sr < 0 || *sr > st.stake(acct) { return None; }
    }
    for (_, amt, red, price) in st.sell_orders.values() {
        if *amt <= 0 || *red < 0 || *red > *amt || *price < 0 {
            return None;
        }
    }
    for (_, _, _, cap, _, coll, coll_red) in st.compute_credits.values() {
        if cap.micro() < 0 || *coll < 0 || *coll_red < 0
            || *coll_red > *coll { return None; }
    }
    if st.total_workload.micro() < 0
        || st.miner_workload.values().any(|w| w.micro() < 0)
        || st.irreversible_fees < 0 || st.subsidy_paid < 0
        || st.period_budget < 0 || st.issued_in_period < 0 {
        return None;
    }
    Some(Chain::from_snapshot(st, validators, last_hash))
}

pub type SharedNode = Arc<Mutex<Node>>;

/// M2: P2P line cap (block hex for a full block fits well under 1MB),
/// connection cap, GETBLOCKS page size.
pub const P2P_MAX_LINE: usize = 1_048_576;
pub const P2P_MAX_CONN: usize = 32;
/// Small page: a page of BLOCK lines plus the VOTE replies they
/// trigger must fit socket buffers even before interleaved draining
/// (prod 2027-01-01: page=100 over unix sockets deadlocked startup
/// sync when a validator restarted hundreds of blocks behind).
pub const P2P_PAGE: usize = 16;
/// Height gap above which sync uses a signed snapshot instead of
/// paging blocks 16 at a time (625+ round trips per 10k blocks).
pub const FAST_SYNC_GAP: u64 = 2000;

fn read_capped(reader: &mut BufReader<PeerStream>, line: &mut String) -> bool {
    line.clear();
    match reader.by_ref().take((P2P_MAX_LINE + 1) as u64).read_line(line) {
        Ok(0) | Err(_) => false,
        Ok(_) => line.len() <= P2P_MAX_LINE,
    }
}

fn handle_conn(stream: PeerStream, node: SharedNode) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    // Write timeout: a peer that stops reading must not pin this
    // thread in sendto forever (sync deadlock, prod 2027-01-01).
    let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));
    let mut reader = BufReader::new(match stream.try_clone() { Ok(s) => s, Err(_) => return });
    let mut writer = stream;
    let mut line = String::new();
    loop {
        if !read_capped(&mut reader, &mut line) { break; }
        let parts: Vec<&str> = line.trim().splitn(2, ' ').collect();
        match parts.as_slice() {
            ["HELLO", h] => {
                let peer_h: u64 = h.parse().unwrap_or(0);
                let my_h = node.lock().unwrap_or_else(|e| e.into_inner()).chain.state.height;
                if peer_h > my_h {
                    let _ = writeln!(writer, "GETBLOCKS {}", my_h + 1);
                } else {
                    let _ = writeln!(writer, "HEIGHT {my_h}");
                }
            }
            ["GETSNAPSHOT"] => {
                let snap = {
                    let n = node.lock().unwrap_or_else(|e| e.into_inner());
                    let signer = n.keypair.as_ref()
                        .filter(|kp| n.chain.validators.contains(&kp.account()));
                    snapshot_json_signed(&n.chain, signer)
                };
                let hex = to_hex(serde_json::to_string(&snap)
                    .unwrap_or_default().as_bytes());
                if writeln!(writer, "SNAPSHOT {hex}").is_err() { break; }
            }
            ["GETBLOCKS", from] => {
                let from: u64 = from.parse().unwrap_or(1);
                // Gap below retained window: block paging can never
                // serve this; tell the peer to fast-sync a snapshot.
                let gap = {
                    let n = node.lock().unwrap_or_else(|e| e.into_inner());
                    let oldest = n.chain.blocks.first()
                        .map(|b| b.block.height).unwrap_or(0);
                    if from < oldest && from <= n.chain.state.height {
                        Some(oldest)
                    } else { None }
                };
                if let Some(oldest) = gap {
                    if writeln!(writer, "SNAPSHOT_REQUIRED {oldest}")
                        .is_err() { break; }
                    continue;
                }
                let blocks: Vec<String> = {
                    let n = node.lock().unwrap_or_else(|e| e.into_inner());
                    n.chain.blocks.iter()
                        .filter(|b| b.block.height >= from)
                        .take(P2P_PAGE)
                        .map(|b| to_hex(&encode_signed_block(b)))
                        .collect()
                };
                let mut ok = true;
                for b in blocks {
                    if writeln!(writer, "BLOCK {b}").is_err() { ok = false; break; }
                }
                if !ok || writeln!(writer, "END").is_err() { break; }
            }
            ["BLOCK", hex] => {
                if let Some(sb) = from_hex(hex).and_then(|b| decode_signed_block(&b)) {
                    let mut n = node.lock().unwrap_or_else(|e| e.into_inner());
                    let _ = n.accept(sb);
                    // Reply with our prevote/precommit on this conn.
                    for sv in n.take_outbox_votes() {
                        let _ = writeln!(writer, "VOTE {}", to_hex(&encode_vote(&sv)));
                    }
                    let _ = writeln!(writer, "ENDVOTES");
                }
            }
            ["VOTE", hex] => {
                if let Some(sv) = from_hex(hex).and_then(|b| decode_vote(&b)) {
                    let mut n = node.lock().unwrap_or_else(|e| e.into_inner());
                    let _ = n.add_vote(sv);
                    for out in n.take_outbox_votes() {
                        let _ = writeln!(writer, "VOTE {}", to_hex(&encode_vote(&out)));
                    }
                    let _ = writeln!(writer, "ENDVOTES");
                }
            }
            ["TX", hex] => {
                if let Some(stx) = from_hex(hex).and_then(|b| decode_signed_tx(&b)) {
                    let _ = node.lock().unwrap_or_else(|e| e.into_inner()).submit_tx(stx);
                }
            }
            _ => {}
        }
    }
}

/// RAII connection counter (S-fix #2/#4): decrements even on panic.
struct ConnCount(Arc<AtomicUsize>);
impl Drop for ConnCount {
    fn drop(&mut self) { self.0.fetch_sub(1, Ordering::Relaxed); }
}

pub fn serve_p2p(addr: &str, node: SharedNode) -> std::io::Result<()> {
    #[cfg(unix)]
    if let Some(path) = addr.strip_prefix("unix:") {
        let _ = std::fs::remove_file(path); // stale socket from a dead process
        let listener = UnixListener::bind(path)?;
        let active = Arc::new(AtomicUsize::new(0));
        for stream in listener.incoming() {
            if let Ok(s) = stream {
                if active.load(Ordering::Relaxed) >= P2P_MAX_CONN { continue; }
                active.fetch_add(1, Ordering::Relaxed);
                let n = node.clone();
                let guard = ConnCount(active.clone());
                std::thread::spawn(move || {
                    let _guard = guard;
                    handle_conn(PeerStream::Unix(s), n);
                });
            }
        }
        return Ok(());
    }
    let listener = TcpListener::bind(addr)?;
    let active = Arc::new(AtomicUsize::new(0));
    // S-fix #4: per-IP connection cap so one host cannot occupy
    // every P2P slot (Slowloris / slot exhaustion).
    let per_ip: Arc<Mutex<std::collections::HashMap<std::net::IpAddr, usize>>> =
        Arc::new(Mutex::new(std::collections::HashMap::new()));
    let max_per_ip: usize = std::env::var("ALKAID_P2P_MAX_PER_IP").ok()
        .and_then(|v| v.parse().ok()).unwrap_or(4);
    for stream in listener.incoming() {
        if let Ok(s) = stream {
            if active.load(Ordering::Relaxed) >= P2P_MAX_CONN { continue; }
            let ip = s.peer_addr().map(|a| a.ip())
                .unwrap_or(std::net::IpAddr::from([0, 0, 0, 0]));
            {
                let mut map = per_ip.lock()
                    .unwrap_or_else(|e| e.into_inner());
                let c = map.entry(ip).or_insert(0);
                if *c >= max_per_ip { continue; }
                *c += 1;
            }
            active.fetch_add(1, Ordering::Relaxed);
            let n = node.clone();
            let guard = ConnCount(active.clone());
            let per_ip = per_ip.clone();
            std::thread::spawn(move || {
                let _guard = guard;
                handle_conn(PeerStream::Tcp(s), n);
                let mut map = per_ip.lock()
                    .unwrap_or_else(|e| e.into_inner());
                if let Some(c) = map.get_mut(&ip) {
                    *c = c.saturating_sub(1);
                    if *c == 0 { map.remove(&ip); }
                }
            });
        }
    }
    Ok(())
}

/// Connect to a peer, sync blocks (longer chain wins via tip extension;
/// full reorg uses Chain::sync_from when peer chain diverges), push ours.
pub fn sync_with_peer(addr: &str, node: &SharedNode) -> std::io::Result<()> {
    let mut stream = PeerStream::connect(addr)?;
    stream.set_read_timeout(Some(Duration::from_secs(30)))?;
    stream.set_write_timeout(Some(Duration::from_secs(30)))?;
    let my_h = node.lock().unwrap_or_else(|e| e.into_inner()).chain.state.height;
    writeln!(stream, "HELLO {my_h}")?;
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut line = String::new();
    let mut page_blocks = 0usize;
    let mut last_height = 0u64;
    // Votes we cast while receiving a BLOCK page are held until END:
    // writing them mid-page while the peer is still writing BLOCKs
    // fills both socket buffers and deadlocks (prod 2027-01-01).
    let mut deferred_votes: Vec<SignedVote> = Vec::new();
    // read replies until END or timeout-ish single response
    loop {
        if !read_capped(&mut reader, &mut line) { break; }
        let parts: Vec<&str> = line.trim().splitn(2, ' ').collect();
        match parts.as_slice() {
            ["GETBLOCKS", from] => {
                let from: u64 = from.parse().unwrap_or(1);
                // peer wants our blocks: but this conn is client side;
                // push them as BLOCK gossip instead.
                // Page the push like GETBLOCKS replies: writing an
                // unbounded block run while the peer replies VOTE
                // per block deadlocks on socket buffers when the
                // height gap is large (prod 2027-01-01: v2 lagging
                // 2093 blocks froze node0/v3 startup sync, RPC
                // never listened). Repeated stale-sync rounds push
                // subsequent pages until the peer catches up.
                let blocks: Vec<String> = {
                    let n = node.lock().unwrap_or_else(|e| e.into_inner());
                    n.chain.blocks.iter().filter(|b| b.block.height >= from)
                        .take(P2P_PAGE)
                        .map(|b| to_hex(&encode_signed_block(b))).collect()
                };
                // Interleaved drain: the peer replies VOTE..ENDVOTES
                // per BLOCK. Read each reply before writing the next
                // block so neither direction can fill its buffer
                // while the other side is blocked writing.
                for b in blocks {
                    writeln!(stream, "BLOCK {b}")?;
                    loop {
                        if !read_capped(&mut reader, &mut line) { break; }
                        let p: Vec<&str> = line.trim().splitn(2, ' ').collect();
                        match p.as_slice() {
                            ["VOTE", hex] => {
                                if let Some(sv) = from_hex(hex)
                                    .and_then(|x| decode_vote(&x)) {
                                    let mut n = node.lock()
                                        .unwrap_or_else(|e| e.into_inner());
                                    let _ = n.add_vote(sv);
                                    deferred_votes
                                        .extend(n.take_outbox_votes());
                                }
                            }
                            ["ENDVOTES"] => break,
                            _ => break,
                        }
                    }
                }
                for sv in deferred_votes.drain(..) {
                    let _ = writeln!(stream, "VOTE {}",
                        to_hex(&encode_vote(&sv)));
                }
                break;
            }
            ["HEIGHT", h] => {
                let peer_h: u64 = h.parse().unwrap_or(0);
                if peer_h > my_h {
                    if peer_h - my_h > FAST_SYNC_GAP {
                        writeln!(stream, "GETSNAPSHOT")?;
                    } else {
                        writeln!(stream, "GETBLOCKS {}", my_h + 1)?;
                    }
                    continue;
                }
                break;
            }
            ["SNAPSHOT_REQUIRED", _] => {
                writeln!(stream, "GETSNAPSHOT")?;
                continue;
            }
            ["SNAPSHOT", hex] => {
                let installed = from_hex(hex)
                    .and_then(|b| String::from_utf8(b).ok())
                    .and_then(|t| serde_json::from_str::<Value>(&t).ok())
                    .map(|v| node.lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .install_snapshot(&v))
                    .unwrap_or(false);
                if !installed { break; }
                let h = node.lock().unwrap_or_else(|e| e.into_inner())
                    .chain.state.height;
                writeln!(stream, "GETBLOCKS {}", h + 1)?;
                continue;
            }
            ["BLOCK", hex] => {
                if let Some(sb) = from_hex(hex).and_then(|b| decode_signed_block(&b)) {
                    last_height = sb.block.height;
                    page_blocks += 1;
                    let mut n = node.lock().unwrap_or_else(|e| e.into_inner());
                    let _ = n.accept(sb);
                    deferred_votes.extend(n.take_outbox_votes());
                }
            }
            ["VOTE", hex] => {
                if let Some(sv) = from_hex(hex).and_then(|b| decode_vote(&b)) {
                    let mut n = node.lock().unwrap_or_else(|e| e.into_inner());
                    let _ = n.add_vote(sv);
                    deferred_votes.extend(n.take_outbox_votes());
                }
            }
            ["ENDVOTES"] => continue,
            ["END"] => {
                // Page done: now it is safe to write our votes; the
                // peer's replies are read by this same loop.
                for sv in deferred_votes.drain(..) {
                    writeln!(stream, "VOTE {}", to_hex(&encode_vote(&sv)))?;
                }
                // M2 paging: full page -> request next page.
                if page_blocks >= P2P_PAGE && last_height > 0 {
                    page_blocks = 0;
                    writeln!(stream, "GETBLOCKS {}", last_height + 1)?;
                    continue;
                }
                break;
            }
            _ => break,
        }
    }
    Ok(())
}

/// Read VOTE replies until ENDVOTES/EOF/timeout. The peer replies
/// with votes it cast in response (prevote on block accept,
/// precommit on polka); the caller must feed them to its own node
/// and/or forward them, otherwise they are lost.
fn read_vote_replies(s: &PeerStream) -> Vec<SignedVote> {
    let _ = s.set_read_timeout(Some(Duration::from_secs(2)));
    let mut reader = BufReader::new(match s.try_clone() {
        Ok(c) => c, Err(_) => return Vec::new() });
    let mut out = Vec::new();
    let mut line = String::new();
    loop {
        if !read_capped(&mut reader, &mut line) { break; }
        let parts: Vec<&str> = line.trim().splitn(2, ' ').collect();
        match parts.as_slice() {
            ["VOTE", hex] => {
                if let Some(sv) = from_hex(hex).and_then(|b| decode_vote(&b)) {
                    out.push(sv);
                }
            }
            ["ENDVOTES"] => break,
            _ => break,
        }
    }
    out
}

pub fn gossip_block(addr: &str, sb: &SignedBlock) -> std::io::Result<Vec<SignedVote>> {
    let mut s = PeerStream::connect(addr)?;
    let _ = s.set_write_timeout(Some(Duration::from_secs(5)));
    writeln!(s, "BLOCK {}", to_hex(&encode_signed_block(sb)))?;
    Ok(read_vote_replies(&s))
}
pub fn gossip_tx(addr: &str, stx: &SignedTx) -> std::io::Result<()> {
    let mut s = PeerStream::connect(addr)?;
    let _ = s.set_write_timeout(Some(Duration::from_secs(5)));
    writeln!(s, "TX {}", to_hex(&encode_signed_tx(stx)))
}
pub fn gossip_vote(addr: &str, sv: &SignedVote) -> std::io::Result<Vec<SignedVote>> {
    let mut s = PeerStream::connect(addr)?;
    let _ = s.set_write_timeout(Some(Duration::from_secs(5)));
    writeln!(s, "VOTE {}", to_hex(&encode_vote(sv)))?;
    Ok(read_vote_replies(&s))
}

#[allow(dead_code)]
fn _unused(_: &dyn Read) {}
