//! Canonical binary encoding for txs/blocks. Signatures cover these bytes.
use crate::vuc::ModelRef;
use crate::{AccountId, AcuBalance, AcuWorkload, Block, SignedBlock, SignedTx, Tx,
    CHAIN_ID, GENESIS_DOMAIN};

pub struct Writer(pub Vec<u8>);
impl Writer {
    pub fn u8(&mut self, v: u8) { self.0.push(v); }
    pub fn u64(&mut self, v: u64) { self.0.extend_from_slice(&v.to_le_bytes()); }
    pub fn i64(&mut self, v: i64) { self.0.extend_from_slice(&v.to_le_bytes()); }
    pub fn acct(&mut self, a: &AccountId) { self.0.extend_from_slice(a); }
    pub fn bytes(&mut self, b: &[u8]) { self.0.extend_from_slice(b); }
}

pub struct Reader<'a> { pub buf: &'a [u8], pub pos: usize }
impl<'a> Reader<'a> {
    pub fn new(buf: &'a [u8]) -> Self { Reader { buf, pos: 0 } }
    pub fn u8(&mut self) -> Option<u8> { let v = *self.buf.get(self.pos)?; self.pos += 1; Some(v) }
    pub fn u64(&mut self) -> Option<u64> {
        let s = self.buf.get(self.pos..self.pos + 8)?; self.pos += 8;
        Some(u64::from_le_bytes(s.try_into().ok()?))
    }
    pub fn i64(&mut self) -> Option<i64> { Some(self.u64()? as i64) }
    pub fn acct(&mut self) -> Option<AccountId> {
        let s = self.buf.get(self.pos..self.pos + 32)?; self.pos += 32;
        s.try_into().ok()
    }
    pub fn sig(&mut self) -> Option<[u8; 64]> {
        let s = self.buf.get(self.pos..self.pos + 64)?; self.pos += 64;
        s.try_into().ok()
    }
    pub fn done(&self) -> bool { self.pos == self.buf.len() }
}

pub fn encode_tx(tx: &Tx, w: &mut Writer) {
    match tx {
        Tx::Transfer { from, to, amount } => { w.u8(0); w.acct(from); w.acct(to); w.i64(amount.micro()); }
        Tx::SettleInference { task_id, payer, miner, model_match, miner_rep_permille,
            model_id, model_version, in_tokens, out_tokens, verified,
            quality_permille, delivery_permille, payment } => {
            w.u8(1); w.u64(*task_id); w.acct(payer); w.acct(miner);
            w.u8(*model_match as u8); w.i64(*miner_rep_permille);
            w.u64(*model_id); w.u64(*model_version);
            w.i64(*in_tokens); w.i64(*out_tokens); w.u8(*verified as u8);
            w.i64(*quality_permille); w.i64(*delivery_permille); w.i64(payment.micro());
        }
        Tx::RegisterModel { model_id, params } => {
            w.u8(6); w.u64(*model_id); w.u64(params.version);
            w.i64(params.total_params); w.i64(params.moe_active_permille);
            w.i64(params.attn_flops_per_token); w.u64(params.precision_tier);
            w.bytes(&params.weights_hash);
        }
        Tx::Stake { who, amount } => { w.u8(2); w.acct(who); w.i64(amount.micro()); }
        Tx::Slash { who, amount } => { w.u8(3); w.acct(who); w.i64(amount.micro()); }
        Tx::IssueReward { to, amount } => { w.u8(4); w.acct(to); w.i64(amount.micro()); }
        Tx::RegisterMiner { who, stake_amount, gpu_tier } => { w.u8(5); w.acct(who); w.i64(stake_amount.micro()); w.u64(*gpu_tier); }
        Tx::EscrowTask { task_id, payer, amount, deadline_height } => {
            w.u8(7); w.u64(*task_id); w.acct(payer); w.i64(amount.micro());
            w.u64(*deadline_height); }
        Tx::LockBond { contract_id, miner, beneficiary, amount, expiry_height } => {
            w.u8(15); w.u64(*contract_id); w.acct(miner); w.acct(beneficiary);
            w.i64(amount.micro()); w.u64(*expiry_height); }
        Tx::SlashBond { contract_id, beneficiary, amount } => {
            w.u8(16); w.u64(*contract_id); w.acct(beneficiary);
            w.i64(amount.micro()); }
        Tx::ReleaseBond { contract_id, caller } => {
            w.u8(17); w.u64(*contract_id); w.acct(caller); }
        Tx::RefundEscrow { task_id, payer } => { w.u8(8); w.u64(*task_id); w.acct(payer); }
        Tx::IssueComputeCredit { credit_id, issuer, miner, holder, capacity, expiry_height, collateral } => {
            w.u8(9); w.u64(*credit_id); w.acct(issuer); w.acct(miner); w.acct(holder);
            w.i64(capacity.micro()); w.u64(*expiry_height); w.i64(collateral.micro());
        }
        Tx::RedeemComputeCredit { credit_id, holder } => { w.u8(10); w.u64(*credit_id); w.acct(holder); }
        Tx::MarkRedeemable { who, amount } => { w.u8(11); w.acct(who); w.i64(amount.micro()); }
        // Tag 12 wire layout is unchanged since introduction
        // (order_id, seller, amount, price i64): historical blocks
        // signed under the old field name decode/replay byte-identically;
        // only the field name/unit label changed to price_micro.
        Tx::PlaceSellOrder { order_id, seller, amount, price_micro } => {
            w.u8(12); w.u64(*order_id); w.acct(seller); w.i64(amount.micro()); w.i64(*price_micro); }
        Tx::CancelSellOrder { order_id, seller } => { w.u8(13); w.u64(*order_id); w.acct(seller); }
        Tx::FillSellOrder { order_id, buyer } => { w.u8(14); w.u64(*order_id); w.acct(buyer); }
    }
}

pub fn decode_tx(r: &mut Reader) -> Option<Tx> {
    Some(match r.u8()? {
        0 => Tx::Transfer { from: r.acct()?, to: r.acct()?, amount: AcuBalance::from_micro(r.i64()?) },
        1 => Tx::SettleInference {
            task_id: r.u64()?, payer: r.acct()?, miner: r.acct()?,
            model_match: r.u8()? != 0, miner_rep_permille: r.i64()?,
            model_id: r.u64()?, model_version: r.u64()?,
            in_tokens: r.i64()?, out_tokens: r.i64()?, verified: r.u8()? != 0,
            quality_permille: r.i64()?, delivery_permille: r.i64()?, payment: AcuBalance::from_micro(r.i64()?),
        },
        6 => Tx::RegisterModel { model_id: r.u64()?, params: ModelRef {
            version: r.u64()?, total_params: r.i64()?,
            moe_active_permille: r.i64()?, attn_flops_per_token: r.i64()?,
            precision_tier: r.u64()?, weights_hash: r.acct()?,
        } },
        2 => Tx::Stake { who: r.acct()?, amount: AcuBalance::from_micro(r.i64()?) },
        3 => Tx::Slash { who: r.acct()?, amount: AcuBalance::from_micro(r.i64()?) },
        4 => Tx::IssueReward { to: r.acct()?, amount: AcuBalance::from_micro(r.i64()?) },
        5 => Tx::RegisterMiner { who: r.acct()?, stake_amount: AcuBalance::from_micro(r.i64()?), gpu_tier: r.u64()? },
        7 => Tx::EscrowTask { task_id: r.u64()?, payer: r.acct()?,
            amount: AcuBalance::from_micro(r.i64()?), deadline_height: r.u64()? },
        15 => Tx::LockBond { contract_id: r.u64()?, miner: r.acct()?,
            beneficiary: r.acct()?, amount: AcuBalance::from_micro(r.i64()?),
            expiry_height: r.u64()? },
        16 => Tx::SlashBond { contract_id: r.u64()?, beneficiary: r.acct()?,
            amount: AcuBalance::from_micro(r.i64()?) },
        17 => Tx::ReleaseBond { contract_id: r.u64()?, caller: r.acct()? },
        8 => Tx::RefundEscrow { task_id: r.u64()?, payer: r.acct()? },
        9 => Tx::IssueComputeCredit { credit_id: r.u64()?, issuer: r.acct()?, miner: r.acct()?, holder: r.acct()?,
            capacity: AcuWorkload::from_micro(r.i64()?), expiry_height: r.u64()?, collateral: AcuBalance::from_micro(r.i64()?) },
        10 => Tx::RedeemComputeCredit { credit_id: r.u64()?, holder: r.acct()? },
        11 => Tx::MarkRedeemable { who: r.acct()?, amount: AcuBalance::from_micro(r.i64()?) },
        12 => Tx::PlaceSellOrder { order_id: r.u64()?, seller: r.acct()?,
            amount: AcuBalance::from_micro(r.i64()?), price_micro: r.i64()? },
        13 => Tx::CancelSellOrder { order_id: r.u64()?, seller: r.acct()? },
        14 => Tx::FillSellOrder { order_id: r.u64()?, buyer: r.acct()? },
        _ => return None,
    })
}

/// M3: bytes a tx signature covers: v2 domain + chain id + genesis
/// domain hash + expiry height + nonce + signer + tx. Old v1
/// signatures never verify under v2 (cross-chain/replay closed).
pub fn signed_tx_signing_bytes(nonce: u64, signer: &AccountId, tx: &Tx,
    expiry_height: u64) -> Vec<u8> {
    let mut w = Writer(b"ALKAID-TX-v2".to_vec());
    w.u64(CHAIN_ID);
    w.bytes(&crate::crypto::sha256(GENESIS_DOMAIN));
    w.u64(expiry_height);
    w.u64(nonce); w.acct(signer); encode_tx(tx, &mut w);
    w.0
}

pub fn encode_signed_tx(stx: &SignedTx) -> Vec<u8> {
    let mut w = Writer(Vec::new());
    w.u64(stx.nonce); w.acct(&stx.signer); encode_tx(&stx.tx, &mut w);
    w.bytes(&stx.sig); w.u64(stx.expiry_height);
    w.0
}
pub fn decode_signed_tx(buf: &[u8]) -> Option<SignedTx> {
    let mut r = Reader::new(buf);
    let nonce = r.u64()?; let signer = r.acct()?;
    // Legacy escrow tx (pre-H2) has no deadline field: after
    // tag+task+payer+amount exactly 64 sig bytes remain.
    let tx = if buf.get(r.pos) == Some(&7)
        && buf.len() - r.pos == 1 + 8 + 32 + 8 + 64 {
        r.u8()?;
        Tx::EscrowTask { task_id: r.u64()?, payer: r.acct()?,
            amount: AcuBalance::from_micro(r.i64()?), deadline_height: 0 }
    } else {
        decode_tx(&mut r)?
    };
    let sig = r.sig()?;
    // Legacy blocks (pre-v2) have no trailing expiry; they decode with
    // expiry 0 and never verify under v2, so they cannot be resubmitted.
    let expiry_height = if r.done() { 0 } else { r.u64()? };
    if !r.done() { return None; }
    Some(SignedTx { tx, nonce, signer, sig, expiry_height })
}

pub fn encode_block(b: &Block) -> Vec<u8> {
    let mut w = Writer(Vec::new());
    w.u64(b.height); w.bytes(&b.parent_hash); w.acct(&b.validator);
    w.u64(b.txs.len() as u64);
    for stx in &b.txs { let e = encode_signed_tx(stx); w.u64(e.len() as u64); w.bytes(&e); }
    w.0
}
pub fn decode_block(buf: &[u8]) -> Option<Block> {
    let mut r = Reader::new(buf);
    let height = r.u64()?;
    let parent_hash = r.acct()?;
    let validator = r.acct()?;
    let n = r.u64()?;
    if n > 100_000 { return None; }
    let mut txs = Vec::new();
    for _ in 0..n {
        let len = r.u64()? as usize;
        let s = r.buf.get(r.pos..r.pos + len)?; r.pos += len;
        txs.push(decode_signed_tx(s)?);
    }
    if !r.done() { return None; }
    Some(Block { height, parent_hash, validator, txs })
}

pub fn encode_signed_block(sb: &SignedBlock) -> Vec<u8> {
    let mut e = encode_block(&sb.block);
    e.extend_from_slice(&sb.sig);
    e
}
pub fn decode_signed_block(buf: &[u8]) -> Option<SignedBlock> {
    if buf.len() < 64 { return None; }
    let (body, sig) = buf.split_at(buf.len() - 64);
    Some(SignedBlock { block: decode_block(body)?, sig: sig.try_into().ok()? })
}

/// Legacy v1 signing bytes, ONLY for verifying historical blocks
/// during replay. Legacy txs decode with expiry 0 and submit_tx
/// rejects expiry 0, so they can never re-enter the mempool.
pub fn legacy_v1_signing_bytes(nonce: u64, signer: &AccountId, tx: &Tx) -> Vec<u8> {
    let mut w = Writer(b"ALKAID-TX-v1".to_vec());
    w.u64(nonce); w.acct(signer);
    match tx {
        Tx::EscrowTask { task_id, payer, amount, .. } => {
            w.u8(7); w.u64(*task_id); w.acct(payer); w.i64(amount.micro());
        }
        other => encode_tx(other, &mut w),
    }
    w.0
}
