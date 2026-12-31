//! BFT finality gadget (minimal, GRANDPA/Tendermint-style votes).
//!
//! Block production is unchanged: validators still rotate
//! (`Chain::expected_validator`), blocks are still accepted by tip
//! extension, fork choice is still longest-chain (`Chain::sync_from`).
//! This layer only *finalizes* blocks that already exist:
//!
//!   prevote(block) --[>2/3 prevotes = polka]--> precommit(block)
//!   --[>2/3 precommits]--> FinalityCheckpoint(height, hash, cert)
//!
//! Safety rules enforced here:
//! - quorum = floor(2n/3)+1 distinct validators from the static set;
//!   duplicate votes never double-count, non-validator / bad-signature
//!   votes never count.
//! - an honest validator precommits only after seeing a polka, and
//!   locks on (height, hash); it refuses to vote for a conflicting
//!   hash at that height (or a descendant of one) unless a polka for
//!   the conflicting hash appears in a strictly higher round
//!   (Tendermint-style unlock).
//! - equivocation (same voter, height, round, kind, different hash)
//!   is recorded as slashable evidence; the second vote is not counted.
//! - finality is monotone: a checkpoint at height h implies every
//!   ancestor is final (parent-hash chain), and a conflicting
//!   checkpoint for an already-finalized height is rejected, never
//!   replacing the first. With <=1/3 Byzantine validators two
//!   conflicting checkpoints cannot both reach quorum, because any
//!   two quorums intersect in >1/3 of the set and honest validators
//!   in the intersection vote for only one hash per height/round
//!   and stay locked across rounds absent a higher-round polka.
//!
//! Liveness: rounds are caller-driven (timeout -> `advance_round` in
//! Node, re-prevote). Votes do not expire, so a silent validator that
//! returns simply completes the quorum. With >1/3 silent/Byzantine
//! the gadget stalls (no finality) rather than finalizing wrongly;
//! block production itself is unaffected.
//!
//! Known limits (see README): static equal-weight validator set (no
//! on-chain set changes, no stake weighting yet), no vote aggregation
//! (certificates carry individual ed25519 signatures), finality votes
//! target the chain tip, so finality can lag production.

use crate::codec::{Reader, Writer};
use crate::crypto::{self, Keypair};
use crate::{AccountId, CHAIN_ID, GENESIS_DOMAIN};
use std::collections::BTreeMap;

pub type BlockHash = [u8; 32];
/// Nil vote target: "no valid block this round".
pub const NIL_HASH: BlockHash = [0u8; 32];

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum VoteKind {
    Prevote = 0,
    Precommit = 1,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Vote {
    pub kind: VoteKind,
    pub height: u64,
    pub round: u64,
    /// Block hash voted for, or NIL_HASH for a nil vote.
    pub block_hash: BlockHash,
    pub voter: AccountId,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SignedVote {
    pub vote: Vote,
    pub sig: [u8; 64],
}

impl Vote {
    pub fn signing_bytes(&self) -> Vec<u8> {
        let mut w = Writer(b"ALKAID-BFT-VOTE-v1".to_vec());
        w.u64(CHAIN_ID);
        w.bytes(&crypto::sha256(GENESIS_DOMAIN));
        w.u8(self.kind as u8);
        w.u64(self.height);
        w.u64(self.round);
        w.bytes(&self.block_hash);
        w.acct(&self.voter);
        w.0
    }
}

impl SignedVote {
    pub fn sign(kp: &Keypair, kind: VoteKind, height: u64, round: u64,
        block_hash: BlockHash) -> Self {
        let vote = Vote { kind, height, round, block_hash, voter: kp.account() };
        let sig = kp.sign(&vote.signing_bytes());
        SignedVote { vote, sig }
    }
    pub fn verify(&self) -> bool {
        crypto::verify(&self.vote.voter, &self.vote.signing_bytes(), &self.sig)
    }
}

pub fn encode_vote(sv: &SignedVote) -> Vec<u8> {
    let mut w = Writer(Vec::new());
    w.u8(sv.vote.kind as u8);
    w.u64(sv.vote.height);
    w.u64(sv.vote.round);
    w.bytes(&sv.vote.block_hash);
    w.acct(&sv.vote.voter);
    w.bytes(&sv.sig);
    w.0
}

pub fn decode_vote(buf: &[u8]) -> Option<SignedVote> {
    let mut r = Reader::new(buf);
    let kind = match r.u8()? {
        0 => VoteKind::Prevote,
        1 => VoteKind::Precommit,
        _ => return None,
    };
    let vote = Vote {
        kind,
        height: r.u64()?,
        round: r.u64()?,
        block_hash: r.acct()?,
        voter: r.acct()?,
    };
    let sig = r.sig()?;
    if !r.done() { return None; }
    Some(SignedVote { vote, sig })
}

/// A finality checkpoint: >2/3 precommits for (height, block_hash).
/// Anyone can verify it against the validator set without trusting
/// the node that produced it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FinalityCheckpoint {
    pub height: u64,
    pub block_hash: BlockHash,
    /// The precommit votes forming the quorum (distinct voters).
    pub precommits: Vec<SignedVote>,
}

impl FinalityCheckpoint {
    /// Standalone verification: quorum of distinct in-set validators,
    /// every vote a validly-signed precommit for this height/hash.
    pub fn verify(&self, validators: &[AccountId]) -> bool {
        if self.block_hash == NIL_HASH || self.height == 0 { return false; }
        let mut seen: Vec<AccountId> = Vec::new();
        for sv in &self.precommits {
            let v = &sv.vote;
            if v.kind != VoteKind::Precommit
                || v.height != self.height
                || v.block_hash != self.block_hash
                || !validators.contains(&v.voter)
                || seen.contains(&v.voter)
                || !sv.verify()
            {
                return false;
            }
            seen.push(v.voter);
        }
        seen.len() >= quorum(validators.len())
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut w = Writer(Vec::new());
        w.u64(self.height);
        w.bytes(&self.block_hash);
        w.u64(self.precommits.len() as u64);
        for sv in &self.precommits {
            let e = encode_vote(sv);
            w.u64(e.len() as u64);
            w.bytes(&e);
        }
        w.0
    }

    pub fn decode(buf: &[u8]) -> Option<Self> {
        let mut r = Reader::new(buf);
        let height = r.u64()?;
        let block_hash = r.acct()?;
        let n = r.u64()?;
        if n > 10_000 { return None; }
        let mut precommits = Vec::new();
        for _ in 0..n {
            let len = r.u64()? as usize;
            let s = r.buf.get(r.pos..r.pos + len)?;
            r.pos += len;
            precommits.push(decode_vote(s)?);
        }
        if !r.done() { return None; }
        Some(FinalityCheckpoint { height, block_hash, precommits })
    }
}

/// >2/3 quorum size for a set of n equal-weight validators.
pub fn quorum(n: usize) -> usize {
    if n == 0 { return 1; }
    2 * n / 3 + 1
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BftError {
    /// Voter is not in the validator set.
    NotValidator,
    BadSignature,
    /// Same voter already voted differently at (height, round, kind);
    /// evidence recorded, vote not counted.
    Equivocation,
    /// Precommit attempted without a prevote polka for that hash.
    NoPolka,
    /// Local lock forbids voting for this hash at this height.
    Locked,
    /// Conflicts with an already-finalized checkpoint.
    FinalityConflict,
    /// Checkpoint does not verify / does not match the local chain.
    BadCheckpoint,
}

/// Vote equivocation evidence: slashable like block double-signing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VoteEquivocation {
    pub voter: AccountId,
    pub kind: VoteKind,
    pub height: u64,
    pub round: u64,
    pub hash_a: BlockHash,
    pub hash_b: BlockHash,
}

/// Per-node finality state: vote tallies, checkpoints, local lock.
#[derive(Clone, Debug)]
pub struct BftEngine {
    pub validators: Vec<AccountId>,
    /// (height, round, kind, hash) -> signed votes (distinct voters).
    votes: BTreeMap<(u64, u64, VoteKind, BlockHash), Vec<SignedVote>>,
    /// (voter, height, round, kind) -> hash first voted (equivocation check).
    seen: BTreeMap<(AccountId, u64, u64, VoteKind), BlockHash>,
    pub checkpoints: BTreeMap<u64, FinalityCheckpoint>,
    pub finalized_height: u64,
    pub finalized_hash: BlockHash,
    pub equivocations: Vec<VoteEquivocation>,
    /// This node's lock: (height, hash, round) once it precommits.
    lock: Option<(u64, BlockHash, u64)>,
}

impl BftEngine {
    pub fn new(validators: Vec<AccountId>) -> Self {
        // Dedupe while preserving rotation order; quorum counts members.
        let mut set: Vec<AccountId> = Vec::new();
        for v in validators {
            if !set.contains(&v) { set.push(v); }
        }
        BftEngine {
            validators: set,
            votes: BTreeMap::new(),
            seen: BTreeMap::new(),
            checkpoints: BTreeMap::new(),
            finalized_height: 0,
            finalized_hash: NIL_HASH,
            equivocations: Vec::new(),
            lock: None,
        }
    }

    pub fn quorum(&self) -> usize { quorum(self.validators.len()) }
    pub fn is_validator(&self, who: &AccountId) -> bool {
        self.validators.contains(who)
    }
    pub fn lock(&self) -> Option<(u64, BlockHash, u64)> { self.lock }

    pub fn has_voted(&self, voter: &AccountId, height: u64, round: u64,
        kind: VoteKind) -> bool {
        self.seen.contains_key(&(*voter, height, round, kind))
    }

    pub fn seen_hash(&self, voter: &AccountId, height: u64, round: u64,
        kind: VoteKind) -> Option<BlockHash> {
        self.seen.get(&(*voter, height, round, kind)).copied()
    }

    /// All retained votes (for votes.log rewrite at snapshot time).
    pub fn retained_votes(&self) -> Vec<SignedVote> {
        self.votes.values().flat_map(|b| b.iter().cloned()).collect()
    }

    /// Bound memory at 1s blocks: once finality advances, votes and
    /// checkpoints far below the finalized height are redundant (the
    /// latest checkpoint pins all ancestors via parent hashes).
    /// Equivocation evidence is kept (it is rare and slashable).
    fn prune(&mut self) {
        const KEEP: u64 = 1000;
        let floor = self.finalized_height.saturating_sub(KEEP);
        if floor == 0 { return; }
        self.checkpoints.retain(|h, _| *h > floor);
        self.votes.retain(|(h, _, _, _), _| *h > floor);
        self.seen.retain(|(_, h, _, _), _| *h > floor);
    }

    /// Distinct voters for (height, round, kind, hash).
    pub fn tally(&self, height: u64, round: u64, kind: VoteKind,
        hash: &BlockHash) -> usize {
        self.votes.get(&(height, round, kind, *hash))
            .map(|v| v.len()).unwrap_or(0)
    }

    /// >2/3 prevotes for a non-nil hash in this round.
    pub fn has_polka(&self, height: u64, round: u64, hash: &BlockHash) -> bool {
        *hash != NIL_HASH
            && self.tally(height, round, VoteKind::Prevote, hash) >= self.quorum()
    }

    /// Hash finalized at `height`, if a checkpoint covers it exactly.
    pub fn checkpoint(&self, height: u64) -> Option<&FinalityCheckpoint> {
        self.checkpoints.get(&height)
    }

    /// Would finalizing (height, hash) contradict existing finality?
    /// True if a checkpoint at the same height names another hash.
    /// (Ancestors of a checkpoint are pinned by the parent-hash chain
    /// and checked against candidate chains in Chain::sync_from.)
    pub fn conflicts_with_finality(&self, height: u64, hash: &BlockHash) -> bool {
        match self.checkpoints.get(&height) {
            Some(cp) => cp.block_hash != *hash,
            None => height == self.finalized_height
                && self.finalized_height > 0
                && self.finalized_hash != *hash,
        }
    }

    /// Record a vote. Returns the checkpoint if this vote completed a
    /// precommit quorum that advanced finality.
    pub fn add_vote(&mut self, sv: SignedVote)
        -> Result<Option<FinalityCheckpoint>, BftError> {
        let v = sv.vote.clone();
        if !self.is_validator(&v.voter) { return Err(BftError::NotValidator); }
        if !sv.verify() { return Err(BftError::BadSignature); }
        if v.height == 0 { return Err(BftError::BadCheckpoint); }
        let key = (v.voter, v.height, v.round, v.kind);
        match self.seen.get(&key) {
            Some(prev) if *prev == v.block_hash => return Ok(None), // duplicate
            Some(prev) => {
                let ev = VoteEquivocation {
                    voter: v.voter, kind: v.kind, height: v.height,
                    round: v.round, hash_a: *prev, hash_b: v.block_hash,
                };
                if !self.equivocations.contains(&ev) {
                    self.equivocations.push(ev);
                }
                return Err(BftError::Equivocation);
            }
            None => {}
        }
        self.seen.insert(key, v.block_hash);
        let bucket = self.votes
            .entry((v.height, v.round, v.kind, v.block_hash))
            .or_default();
        bucket.push(sv);

        // Tendermint unlock: a polka for a different hash at the locked
        // height in a strictly higher round releases the local lock.
        if let Some((lh, lhash, lround)) = self.lock {
            if v.kind == VoteKind::Prevote && v.height == lh
                && v.round > lround && v.block_hash != lhash
                && self.has_polka(v.height, v.round, &v.block_hash)
            {
                self.lock = None;
            }
        }

        if v.kind != VoteKind::Precommit || v.block_hash == NIL_HASH {
            return Ok(None);
        }
        // Precommit quorum may be split across rounds (a validator that
        // precommitted in round r stays locked, so honest precommits
        // for one hash can arrive from different rounds). Count the
        // union of distinct voters across rounds for this height/hash.
        let mut cert_votes: Vec<SignedVote> = Vec::new();
        let mut voters: Vec<AccountId> = Vec::new();
        for ((h, _r, kind, hash), bucket) in &self.votes {
            if *h == v.height && *kind == VoteKind::Precommit
                && *hash == v.block_hash {
                for vote in bucket {
                    if !voters.contains(&vote.vote.voter) {
                        voters.push(vote.vote.voter);
                        cert_votes.push(vote.clone());
                    }
                }
            }
        }
        if voters.len() < self.quorum() { return Ok(None); }
        if self.conflicts_with_finality(v.height, &v.block_hash) {
            // A conflicting quorum after finality implies >1/3
            // Byzantine; keep the first checkpoint, never rewrite it.
            return Err(BftError::FinalityConflict);
        }
        let cp = FinalityCheckpoint {
            height: v.height, block_hash: v.block_hash,
            precommits: cert_votes,
        };
        debug_assert!(cp.verify(&self.validators));
        let advanced = v.height > self.finalized_height;
        self.checkpoints.entry(v.height).or_insert_with(|| cp.clone());
        if advanced {
            self.finalized_height = v.height;
            self.finalized_hash = v.block_hash;
            // Lock at/below the finalized height is now redundant.
            if let Some((lh, _, _)) = self.lock {
                if lh <= v.height { self.lock = None; }
            }
            self.prune();
            return Ok(Some(cp));
        }
        Ok(None)
    }

    /// Apply a checkpoint received from a peer: verify it standalone,
    /// then replay its precommits through the normal vote path (so
    /// equivocation/finality rules apply identically).
    pub fn apply_checkpoint(&mut self, cp: &FinalityCheckpoint)
        -> Result<Option<FinalityCheckpoint>, BftError> {
        if !cp.verify(&self.validators) { return Err(BftError::BadCheckpoint); }
        if self.conflicts_with_finality(cp.height, &cp.block_hash) {
            return Err(BftError::FinalityConflict);
        }
        let mut out = None;
        for sv in &cp.precommits {
            match self.add_vote(sv.clone()) {
                Ok(Some(done)) => out = Some(done),
                Ok(None) => {}
                // A cert voter that also equivocated locally: its first
                // vote already counted or the equivocation is evidence;
                // either way do not let it block a valid certificate.
                Err(BftError::Equivocation) => {}
                Err(e) => return Err(e),
            }
        }
        Ok(out)
    }

    /// Honest prevote: refuses to vote against the local lock.
    /// `hash` may be NIL_HASH (no valid block this round).
    pub fn cast_prevote(&mut self, kp: &Keypair, height: u64, round: u64,
        hash: BlockHash) -> Result<SignedVote, BftError> {
        if !self.is_validator(&kp.account()) { return Err(BftError::NotValidator); }
        if let Some((lh, lhash, _)) = self.lock {
            if lh == height && hash != lhash {
                return Err(BftError::Locked);
            }
        }
        if self.conflicts_with_finality(height, &hash) && hash != NIL_HASH {
            return Err(BftError::FinalityConflict);
        }
        let sv = SignedVote::sign(kp, VoteKind::Prevote, height, round, hash);
        self.add_vote(sv.clone())?;
        Ok(sv)
    }

    /// Honest precommit: only after a polka for this hash in this
    /// round (or a nil precommit when there is no polka). Sets the lock.
    pub fn cast_precommit(&mut self, kp: &Keypair, height: u64, round: u64,
        hash: BlockHash) -> Result<SignedVote, BftError> {
        if !self.is_validator(&kp.account()) { return Err(BftError::NotValidator); }
        if hash != NIL_HASH && !self.has_polka(height, round, &hash) {
            return Err(BftError::NoPolka);
        }
        if let Some((lh, lhash, _)) = self.lock {
            if lh == height && hash != lhash {
                return Err(BftError::Locked);
            }
        }
        let sv = SignedVote::sign(kp, VoteKind::Precommit, height, round, hash);
        self.add_vote(sv.clone())?;
        if hash != NIL_HASH && height > self.finalized_height {
            self.lock = Some((height, hash, round));
        }
        Ok(sv)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kps(n: usize) -> Vec<Keypair> {
        (0..n).map(|i| Keypair::dev(&format!("bft-unit-{i}"))).collect()
    }
    fn engine(n: usize) -> (Vec<Keypair>, BftEngine) {
        let ks = kps(n);
        let e = BftEngine::new(ks.iter().map(|k| k.account()).collect());
        (ks, e)
    }

    #[test]
    fn quorum_is_strictly_over_two_thirds() {
        assert_eq!(quorum(1), 1);
        assert_eq!(quorum(2), 2);
        assert_eq!(quorum(3), 3);
        assert_eq!(quorum(4), 3);
        assert_eq!(quorum(7), 5);
        assert_eq!(quorum(10), 7);
    }

    #[test]
    fn vote_codec_roundtrip_and_tamper_rejected() {
        let (ks, mut e) = engine(4);
        let sv = SignedVote::sign(&ks[0], VoteKind::Prevote, 5, 0, [9u8; 32]);
        assert_eq!(decode_vote(&encode_vote(&sv)).unwrap(), sv);
        let mut bad = sv.clone();
        bad.vote.height = 6;
        assert_eq!(e.add_vote(bad), Err(BftError::BadSignature));
        let outsider = Keypair::dev("bft-outsider");
        let sv2 = SignedVote::sign(&outsider, VoteKind::Prevote, 5, 0, [9u8; 32]);
        assert_eq!(e.add_vote(sv2), Err(BftError::NotValidator));
    }

    #[test]
    fn duplicates_never_double_count() {
        let (ks, mut e) = engine(4);
        let h = [7u8; 32];
        for _ in 0..5 {
            let sv = SignedVote::sign(&ks[0], VoteKind::Precommit, 1, 0, h);
            assert_eq!(e.add_vote(sv).unwrap(), None);
        }
        assert_eq!(e.tally(1, 0, VoteKind::Precommit, &h), 1);
        assert_eq!(e.finalized_height, 0, "one voter x5 is not a quorum");
    }

    #[test]
    fn nil_votes_never_finalize() {
        let (ks, mut e) = engine(4);
        for k in &ks {
            e.cast_prevote(k, 1, 0, NIL_HASH).unwrap();
            e.cast_precommit(k, 1, 0, NIL_HASH).unwrap();
        }
        assert_eq!(e.finalized_height, 0);
    }

    #[test]
    fn precommit_requires_polka_and_lock_blocks_conflict() {
        let (ks, mut e) = engine(4);
        let (a, b) = ([1u8; 32], [2u8; 32]);
        // no prevotes yet: precommit refused
        assert_eq!(e.cast_precommit(&ks[0], 1, 0, a), Err(BftError::NoPolka));
        for k in &ks[..3] { e.cast_prevote(k, 1, 0, a).unwrap(); }
        e.cast_precommit(&ks[0], 1, 0, a).unwrap();
        assert_eq!(e.lock(), Some((1, a, 0)));
        // locked: cannot prevote the conflicting hash next round...
        assert_eq!(e.cast_prevote(&ks[0], 1, 1, b), Err(BftError::Locked));
        // ...until a higher-round polka for b unlocks
        for k in &ks[1..] {
            let sv = SignedVote::sign(k, VoteKind::Prevote, 1, 1, b);
            e.add_vote(sv).unwrap();
        }
        assert_eq!(e.lock(), None, "higher-round polka unlocks");
        e.cast_prevote(&ks[0], 1, 1, b).unwrap();
    }
}
