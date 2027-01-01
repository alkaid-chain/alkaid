//! Alkaid 摇光 L1 core.
//!
//! Proof of Useful Work / VUC: miners earn ACU (the native coin,
//! Chinese: 算力单位) by verified useful
//! computation. Reward outcomes, not consumption: settlement metering
//! W = C_ref(T)/1e18 * V * Q * D (see vuc.rs), never actual FLOPs burned.
//! Settlement rules come from the F*-verified core (`inference_core`,
//! extracted from InferenceCore.fst via KaRaMeL) — this crate does not
//! re-implement those rules, it calls the proven code.
//!
//! Scope of this crate (v0.1): genesis, accounts, transfers, inference
//! settlement (user pays, miner earns, tax burned), staking/slashing,
//! issuance hard cap, block production with validator rotation.
//! Networking / BFT finality / Substrate pallet wrapping come next;
//! the state transition function here is the part that must not change.

pub mod bft;
pub mod codec;
pub mod crypto;
pub mod gateway;
pub mod models;
pub mod inference_core;
pub mod node;
pub mod rpc;
pub mod vuc;
pub mod wallet;

use inference_core::{adjudicate_assign, adjudicate_reward, verdict};
use std::collections::{BTreeMap, BTreeSet};

pub type AccountId = [u8; 32];

macro_rules! acu_amount_type {
    ($name:ident, $doc:literal) => {
        #[doc = $doc]
        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub struct $name(i64);
        impl $name {
            pub const ZERO: Self = Self(0);
            pub const fn from_micro(micro: i64) -> Self { Self(micro) }
            pub const fn micro(self) -> i64 { self.0 }
        }
        impl From<i64> for $name { fn from(micro: i64) -> Self { Self::from_micro(micro) } }
        impl PartialEq<i64> for $name { fn eq(&self, other: &i64) -> bool { self.0 == *other } }
        impl PartialOrd<i64> for $name {
            fn partial_cmp(&self, other: &i64) -> Option<std::cmp::Ordering> { self.0.partial_cmp(other) }
        }
        impl std::fmt::Display for $name {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { write!(f, "{}", self.0) }
        }
        impl std::ops::Add for $name {
            type Output = Self;
            fn add(self, rhs: Self) -> Self { Self(self.0 + rhs.0) }
        }
        impl std::ops::Add<&Self> for $name {
            type Output = Self;
            fn add(self, rhs: &Self) -> Self { Self(self.0 + rhs.0) }
        }
        impl std::ops::Add<i64> for $name {
            type Output = Self;
            fn add(self, rhs: i64) -> Self { Self(self.0 + rhs) }
        }
        impl std::ops::Sub for $name {
            type Output = Self;
            fn sub(self, rhs: Self) -> Self { Self(self.0 - rhs.0) }
        }
        impl std::ops::Sub<&Self> for $name {
            type Output = Self;
            fn sub(self, rhs: &Self) -> Self { Self(self.0 - rhs.0) }
        }
        impl std::ops::Sub<i64> for $name {
            type Output = Self;
            fn sub(self, rhs: i64) -> Self { Self(self.0 - rhs) }
        }
        impl std::ops::AddAssign for $name { fn add_assign(&mut self, rhs: Self) { self.0 += rhs.0; } }
        impl std::ops::AddAssign<&Self> for $name { fn add_assign(&mut self, rhs: &Self) { self.0 += rhs.0; } }
        impl std::ops::SubAssign for $name { fn sub_assign(&mut self, rhs: Self) { self.0 -= rhs.0; } }
        impl std::ops::Mul<i64> for $name {
            type Output = Self;
            fn mul(self, rhs: i64) -> Self { Self(self.0 * rhs) }
        }
        impl std::ops::Div<i64> for $name {
            type Output = Self;
            fn div(self, rhs: i64) -> Self { Self(self.0 / rhs) }
        }
        impl std::iter::Sum for $name {
            fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
                iter.fold(Self::ZERO, |acc, x| acc + x)
            }
        }
    };
}

acu_amount_type!(AcuBalance,
    "Native ACU coin balance/amount, stored as micro-ACU. This is money: payment, staking, escrow and issuance use this type.");
acu_amount_type!(AcuWorkload,
    "Verified standard workload measured in micro-ACU. This is metering only and is intentionally not interchangeable with AcuBalance.");

impl AcuWorkload {
    /// Explicit testnet collateral rule: 1 micro-ACU of committed future
    /// workload requires 1 micro-ACU of native ACU stake. Keeping this as
    /// a named conversion prevents silently treating workload as money.
    pub const fn collateral_required(self) -> AcuBalance {
        AcuBalance::from_micro(self.micro())
    }
    /// F* core boundary conversion (milli-ACU workload, at least 1).
    pub const fn milli_for_core(self) -> i64 {
        let milli = self.micro() / 1000;
        if milli < 1 { 1 } else { milli }
    }
}

/// ACU has no official price anchor and no guaranteed redemption:
/// price comes only from trades (sell orders / fills). The quote
/// unit of a sell order is agreed off-chain between buyer and
/// seller; the chain only escrows ACU and records the price.
/// Max filled-trade records kept in state for price history.
pub const MAX_TRADE_HISTORY: usize = 1000;

/// Hard cap on total issuance (micro-units). F* core cap is 2^62 per
/// balance; chain-wide cap is far below that.
pub const MAX_SUPPLY: AcuBalance = AcuBalance::from_micro(21_000_000_000_000); // 21M ACU * 1e6 micro (issuance cap, separate from VUC metering)
/// Request tax burned per inference settlement, permille of payment.
pub const TAX_PERMILLE: i64 = 0; // FLOP: no burn on fees; anti-wash via F* core + payment cost
/// Validator share of payment, permille.
pub const VALIDATOR_PERMILLE: i64 = 150;
/// M4: minimum miner registration stake (micro-ACU).
pub const MIN_MINER_STAKE: AcuBalance = AcuBalance::from_micro(10_000); // FLOP: fees 85% miner / 15% validator

/// Audit economics (impl 4, HARD-METRICS 指标三; mirror of
/// cin/audit_params.py -- keep in sync). Spot-check rate p and
/// slash multiple m: audit cost = p*f (f=1), cheat EV/G =
/// 1 - p*m at worst case k=1. Cost<1% with EV<0 needs m>100;
/// at p=0.5% it needs m>200. Operating point m=500: cost 0.5%,
/// EV=-1.5G. These are policy constants for bond sizing /
/// gateway enforcement; no tx semantics change, nothing minted,
/// redeemable untouched.
pub const AUDIT_P_BPS: i64 = 50; // p = 0.5% per segment
pub const SLASH_MULTIPLE: i64 = 500; // slash = m * segment gain
/// Spot （活期） zero-stake ceiling: bond=0 => m=0 => cheat EV=+G
/// at any p<1 (security ceiling, not fixable by audit rate).
/// Unbonded miners may only take jobs whose gain share is at
/// most this (anchored to MIN_MINER_STAKE); above it a bond of
/// SLASH_MULTIPLE * segment gain is required.
pub const SPOT_MAX_JOB_GAIN_MICRO: i64 = 10_000;
/// Fraud-proof bounty: permille of the slash paid to the
/// challenger (rest compensates buyer). Paid out of the slash,
/// never minted (cin/fraud_proof.py).
pub const BOUNTY_PERMILLE: i64 = 500;

/// Bond required to realise slash multiple m for a segment gain.
pub const fn required_bond_micro(gain_seg_micro: i64) -> i64 {
    if gain_seg_micro <= 0 { 0 } else { SLASH_MULTIPLE * gain_seg_micro }
}
/// Slash on a proven cheat: m*G_seg capped at the locked bond.
pub const fn slash_micro(bond_micro: i64, gain_seg_micro: i64) -> i64 {
    let want = required_bond_micro(gain_seg_micro);
    if bond_micro < want { if bond_micro < 0 { 0 } else { bond_micro } }
    else { want }
}
/// M3: signature domain binds chain id + genesis domain + tx expiry.
pub const CHAIN_ID: u64 = 25748;
pub const GENESIS_DOMAIN: &[u8] = b"alkaid-testnet-genesis-2026-12-27";

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Tx {
    Transfer { from: AccountId, to: AccountId, amount: AcuBalance },
    /// A completed inference job. `payer` is the user who bought the
    /// inference; `miner` ran it. Same owner => rejected by F* core.
    SettleInference {
        task_id: u64,
        payer: AccountId,
        miner: AccountId,
        model_match: bool,
        miner_rep_permille: i64,
        /// Registered model whose pinned reference params define C_ref.
        model_id: u64,
        model_version: u64,
        in_tokens: i64,
        out_tokens: i64,
        /// V: correctness verification passed (canary/TOPLOC/re-execution).
        verified: bool,
        /// Q: quality permille (1000 = reference quality).
        quality_permille: i64,
        /// D: delivery/SLA fulfilment permille.
        delivery_permille: i64,
        /// Market price paid by payer (native ACU balance). Metering W does
        /// not mint coin; payment is transferred, split 85/15.
        payment: AcuBalance,
    },
    Stake { who: AccountId, amount: AcuBalance },
    Slash { who: AccountId, amount: AcuBalance },
    /// Cold-start issuance: online/canary rewards, bounded by cap.
    IssueReward { to: AccountId, amount: AcuBalance },
    /// Miner registration + calibration stake (FLOP-style): stakes
    /// `stake_amount`, records gpu tier; required before earning.
    RegisterMiner { who: AccountId, stake_amount: AcuBalance, gpu_tier: u64 },
    /// Pin a model's VUC reference params (system tx, validator-signed
    /// in testnet; governance of the registry is an open problem).
    /// Same (model_id, version) can never be re-registered.
    RegisterModel { model_id: u64, params: vuc::ModelRef },
    /// 用户托管竞价款 P_bid（市场层）：结算前资金锁定，防虚假需求。
    /// H2/H6: escrow keyed by (payer, task_id); payer cannot refund
    /// before deadline_height (miner protection), refund open after.
    EscrowTask { task_id: u64, payer: AccountId, amount: AcuBalance, deadline_height: u64 },
    /// C4: lease bond really locked on-chain. Miner debits `amount`
    /// into the bond vault for `contract_id`; beneficiary (buyer/
    /// gateway account) may slash up to the locked amount, release
    /// returns the remainder to the miner. Miner may reclaim after
    /// expiry_height if beneficiary never acts.
    LockBond { contract_id: u64, miner: AccountId, beneficiary: AccountId,
        amount: AcuBalance, expiry_height: u64 },
    SlashBond { contract_id: u64, beneficiary: AccountId, amount: AcuBalance },
    ReleaseBond { contract_id: u64, caller: AccountId },
    /// 未结算托管全额退款（退款完备）。
    RefundEscrow { task_id: u64, payer: AccountId },
    /// Compute Credit：未来计算兑换凭证（容量承诺+担保+期限）。
    /// capacity 是 AcuWorkload（micro-ACU 工作量），issuer 以 AcuBalance 质押 collateral 背书；
    /// 同一矿工未兑付承诺总量不得超过其质押（容量不重复出售）。
    IssueComputeCredit { credit_id: u64, issuer: AccountId, miner: AccountId, holder: AccountId,
        capacity: AcuWorkload, expiry_height: u64, collateral: AcuBalance },
    /// 持有人兑付/到期违约：兑付释放担保，过期未兑付罚没担保给持有人。
    RedeemComputeCredit { credit_id: u64, holder: AccountId },
    /// 来源标记（系统 tx，验证者签）：把账户中 amount 的不可兑 ACU
    /// 转为可兑（redeemable）。用途：用户真金买入 ACU 后由运营方标记，
    /// 使其订单付款能让矿工赚到可兑 ACU。创世/水龙头/系统发放默认
    /// 不可赎回，未标记的免费 ACU 永远不可赎回。
    MarkRedeemable { who: AccountId, amount: AcuBalance },
    /// 卖单：卖家把可赎回 ACU 托管挂单。price_micro = 每 ACU 的
    /// 计价单位 x1e6（micro 计价单位/ACU）；计价单位由交易双方链下
    /// 约定（法币/USDT/其他），链上不锚定任何单位、无官方参考价。
    /// 买家链下付款，人工确认后验证者 Fill 放行 ACU。
    PlaceSellOrder { order_id: u64, seller: AccountId, amount: AcuBalance, price_micro: i64 },
    CancelSellOrder { order_id: u64, seller: AccountId },
    /// 系统 tx（验证者签）：链下付款已人工确认，托管 ACU 放给买家。
    FillSellOrder { order_id: u64, buyer: AccountId },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TxError {
    InsufficientAcuBalance,
    InvalidAmount,
    DuplicateTask,
    RejectedByCore,
    SupplyCapExceeded,
    InsufficientStake,
    BadSignature,
    BadNonce,
    SignerMismatch,
    NotValidator,
    BadBlock,
    DoubleSign,
    /// Chain/vote conflicts with a BFT finality checkpoint (or lock).
    FinalityConflict,
    UnknownModel,
    ModelExists,
    Unverified,
    NoEscrow,
    EscrowExists,
    SubsidyExceedsFees,
    IssuanceBudgetExceeded,
    CapacityExceeded,
    UnknownCredit,
    EscrowLocked,
    TxExpired,
    BondExists,
    NoBond,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SignedTx { pub tx: Tx, pub nonce: u64, pub signer: AccountId,
    pub sig: [u8; 64], pub expiry_height: u64 }

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SignedBlock { pub block: Block, pub sig: [u8; 64] }

impl Tx {
    /// Account that must sign. IssueReward/Slash are system txs: signer
    /// must be the block validator (checked in apply_signed).
    pub fn actor(&self) -> Option<AccountId> {
        match self {
            Tx::Transfer { from, .. } => Some(*from),
            Tx::SettleInference { payer, .. } => Some(*payer),
            Tx::EscrowTask { payer, .. } => Some(*payer),
            Tx::RefundEscrow { payer, .. } => Some(*payer),
            Tx::IssueComputeCredit { issuer, .. } => Some(*issuer),
            Tx::RedeemComputeCredit { holder, .. } => Some(*holder),
            Tx::Stake { who, .. } => Some(*who),
            Tx::Slash { .. } | Tx::IssueReward { .. } | Tx::RegisterModel { .. } | Tx::MarkRedeemable { .. } | Tx::FillSellOrder { .. } => None,
            Tx::RegisterMiner { who, .. } => Some(*who),
            Tx::PlaceSellOrder { seller, .. } | Tx::CancelSellOrder { seller, .. } => Some(*seller),
            Tx::LockBond { miner, .. } => Some(*miner),
            Tx::SlashBond { beneficiary, .. } => Some(*beneficiary),
            Tx::ReleaseBond { caller, .. } => Some(*caller),
        }
    }
}

impl SignedTx {
    pub fn sign(kp: &crypto::Keypair, nonce: u64, tx: Tx) -> Self {
        Self::sign_with_expiry(kp, nonce, tx, 100_000) // dev/test default; public paths set height+600
    }
    pub fn sign_with_expiry(kp: &crypto::Keypair, nonce: u64, tx: Tx,
        expiry_height: u64) -> Self {
        let signer = kp.account();
        let sig = kp.sign(&codec::signed_tx_signing_bytes(
            nonce, &signer, &tx, expiry_height));
        SignedTx { tx, nonce, signer, sig, expiry_height }
    }
    pub fn verify(&self) -> bool {
        if crypto::verify(&self.signer, &codec::signed_tx_signing_bytes(
            self.nonce, &self.signer, &self.tx, self.expiry_height), &self.sig) {
            return true;
        }
        // Historical replay only: legacy v1 txs have expiry 0 and are
        // rejected by submit_tx expiry window, never re-enter mempool.
        self.expiry_height == 0 && crypto::verify(&self.signer,
            &codec::legacy_v1_signing_bytes(self.nonce, &self.signer, &self.tx),
            &self.sig)
    }
}

#[derive(Clone, Debug, Default)]
pub struct State {
    pub balances: BTreeMap<AccountId, AcuBalance>,
    /// 可兑子余额（balances 的子集）：只有推理赚得、或真金买入经
    /// MarkRedeemable 标记的 ACU 为可赎回来源。创世分配、已关闭
    /// 的水龙头、IssueReward 发放均为不可兑，转账/托管/结算按来源
    /// 比例传递不可兑属性，免费 ACU 洗不成可兑。
    pub redeemable: BTreeMap<AccountId, AcuBalance>,
    /// 质押中的可兑部分（stakes 的子集），赎回时按来源返还。
    pub stakes_redeemable: BTreeMap<AccountId, AcuBalance>,
    pub stakes: BTreeMap<AccountId, AcuBalance>,
    /// H6: settled tasks namespaced by payer: (payer, task_id).
    pub settled_tasks: BTreeSet<(AccountId, u64)>,
    pub total_issued: AcuBalance,
    pub total_burned: AcuBalance,
    pub height: u64,
    pub nonces: BTreeMap<AccountId, u64>,
    pub miners: BTreeMap<AccountId, u64>, // account -> gpu tier
    /// VUC model registry: (model_id, version) -> pinned reference params.
    pub models: BTreeMap<(u64, u64), vuc::ModelRef>,
    /// Cumulative verified useful computation metered as workload.
    /// Metering only: settling never mints ACU coin.
    pub total_workload: AcuWorkload,
    pub miner_workload: BTreeMap<AccountId, AcuWorkload>,
    /// 托管：task_id -> (payer, P_bid)
    /// H6: (payer, task_id) -> (P_bid, redeemable part, deadline_height)
    pub escrows: BTreeMap<(AccountId, u64), (AcuBalance, AcuBalance, u64)>,
    /// C4: contract_id -> (miner, beneficiary, amount, redeemable, expiry)
    pub bonds: BTreeMap<u64, (AccountId, AccountId, AcuBalance, AcuBalance, u64)>,
    /// 不可回收费用累计（协议费销毁部分）与已付补贴累计：
    /// 不变量 R_subsidy <= F_irreversible，防自买自卖套增发。
    pub irreversible_fees: AcuBalance,
    pub subsidy_paid: AcuBalance,
    /// 发行预算（五层第 5 层）：周期增发 M_t <= B_t；测试网参数不固化。
    pub period_budget: AcuBalance,
    pub issued_in_period: AcuBalance,
    /// Compute Credit 注册表：credit_id -> (issuer, miner, capacity, expiry, collateral)
    /// 卖单：order_id -> (seller, amount, redeemable part, price_micro)
    pub sell_orders: BTreeMap<u64, (AccountId, AcuBalance, AcuBalance, i64)>,
    /// 成交历史（FillSellOrder 时记录，保留最近 MAX_TRADE_HISTORY 笔）：
    /// (order_id, seller, buyer, amount, price_micro, height)。
    /// 只记价格事实，不构成官方价格或兑换承诺。
    pub trade_history: Vec<(u64, AccountId, AccountId, AcuBalance, i64, u64)>,
    pub compute_credits: BTreeMap<u64, (AccountId, AccountId, AccountId, AcuWorkload, u64, AcuBalance, AcuBalance)>, // issuer,miner,holder,cap,expiry,collateral,coll_red (C3)
}

impl State {
    pub fn balance(&self, who: &AccountId) -> AcuBalance {
        self.balances.get(who).copied().unwrap_or_default()
    }
    pub fn nonce(&self, who: &AccountId) -> u64 {
        self.nonces.get(who).copied().unwrap_or(0)
    }
    pub fn apply_signed(&mut self, stx: &SignedTx, block_validator: &AccountId) -> Result<(), TxError> {
        if !stx.verify() { return Err(TxError::BadSignature); }
        match stx.tx.actor() {
            Some(actor) if actor != stx.signer => return Err(TxError::SignerMismatch),
            None if stx.signer != *block_validator => return Err(TxError::NotValidator),
            _ => {}
        }
        if stx.nonce != self.nonce(&stx.signer) { return Err(TxError::BadNonce); }
        // M3: expiry bound in signature; tx must land by expiry_height.
        // expiry 0 = legacy historical tx (replay only; submit_tx
        // rejects it, so it cannot enter a new block via mempool).
        if stx.expiry_height != 0 && stx.expiry_height <= self.height {
            return Err(TxError::TxExpired);
        }
        self.apply(&stx.tx, block_validator)?;
        self.nonces.insert(stx.signer, stx.nonce + 1);
        Ok(())
    }
    pub fn stake(&self, who: &AccountId) -> AcuBalance {
        self.stakes.get(who).copied().unwrap_or_default()
    }
    pub fn redeemable_balance(&self, who: &AccountId) -> AcuBalance {
        self.redeemable.get(who).copied().unwrap_or_default()
    }
    /// Credit non-redeemable ACU (genesis / system grants).
    fn credit(&mut self, who: AccountId, amount: AcuBalance) {
        self.credit_mixed(who, amount, AcuBalance::ZERO);
    }
    fn credit_mixed(&mut self, who: AccountId, amount: AcuBalance, redeemable_part: AcuBalance) {
        *self.balances.entry(who).or_default() += amount;
        if redeemable_part > 0 {
            *self.redeemable.entry(who).or_default() += redeemable_part;
        }
    }
    /// Debit, spending redeemable first (paid orders use bought/earned ACU;
    /// free ACU stays stuck non-redeemable); returns redeemable part taken
    /// so callers can pass provenance through (transfer/escrow/stake).
    fn debit(&mut self, who: &AccountId, amount: AcuBalance) -> Result<AcuBalance, TxError> {
        if amount <= 0 {
            return Err(TxError::InvalidAmount);
        }
        let bal = self.balance(who);
        if bal < amount {
            return Err(TxError::InsufficientAcuBalance);
        }
        let red = self.redeemable_balance(who);
        let take_red = red.min(amount);
        self.balances.insert(*who, bal - amount);
        if take_red > 0 {
            self.redeemable.insert(*who, red - take_red);
        }
        Ok(take_red)
    }

    /// Debit redeemable sub-balance only (sell orders list earned ACU only).
    fn debit_redeemable(&mut self, who: &AccountId, amount: AcuBalance) -> Result<(), TxError> {
        if amount <= 0 { return Err(TxError::InvalidAmount); }
        if self.redeemable_balance(who) < amount || self.balance(who) < amount {
            return Err(TxError::InsufficientAcuBalance);
        }
        self.balances.insert(*who, self.balance(who) - amount);
        self.redeemable.insert(*who, self.redeemable_balance(who) - amount);
        Ok(())
    }

    pub fn apply(&mut self, tx: &Tx, block_validator: &AccountId) -> Result<(), TxError> {
        match tx {
            Tx::Transfer { from, to, amount } => {
                let red = self.debit(from, *amount)?;
                self.credit_mixed(*to, *amount, red);
                Ok(())
            }
            Tx::MarkRedeemable { who, amount } => {
                if *amount <= 0 { return Err(TxError::InvalidAmount); }
                let non = self.balance(who) - self.redeemable_balance(who);
                if *amount > non { return Err(TxError::InsufficientAcuBalance); }
                *self.redeemable.entry(*who).or_default() += *amount;
                Ok(())
            }
            Tx::SettleInference {
                task_id, payer, miner, model_match, miner_rep_permille,
                model_id, model_version, in_tokens, out_tokens, verified,
                quality_permille, delivery_permille, payment,
            } => {
                if self.settled_tasks.contains(&(*payer, *task_id))
                    || self.settled_tasks.contains(&([0u8; 32], *task_id)) {
                    return Err(TxError::DuplicateTask);
                }
                // VUC: only verified work with real paid demand settles.
                if !verified {
                    return Err(TxError::Unverified);
                }
                if *payment <= 0 {
                    return Err(TxError::InvalidAmount);
                }
                // C1: Q/D permille hard range; paid <= escrow enforced below.
                if !(1..=1000).contains(quality_permille)
                    || !(1..=1000).contains(delivery_permille) {
                    return Err(TxError::InvalidAmount);
                }
                // C_ref from pinned registry params; miner cannot self-report.
                let params = self.models.get(&(*model_id, *model_version))
                    .ok_or(TxError::UnknownModel)?;
                let c_ref = params.c_ref(*in_tokens, *out_tokens)
                    .ok_or(TxError::InvalidAmount)?;
                let w = vuc::acu_workload(c_ref, *verified, *quality_permille, *delivery_permille)
                    .ok_or(TxError::InvalidAmount)?;
                if w <= 0 {
                    return Err(TxError::Unverified);
                }
                // F* core: assignment legality (no self-dealing, model
                // match, reputation floor).
                if adjudicate_assign(payer == miner, *model_match, *miner_rep_permille)
                    != verdict::Applied
                {
                    return Err(TxError::RejectedByCore);
                }
                // H1: only registered miners earn.
                if !self.miners.contains_key(miner) {
                    return Err(TxError::InsufficientStake);
                }
                // F* core reward gate (unchanged proved code): real-demand,
                // bounds, balance cap/no-wrap. W enters in milli-ACU workload so
                // core credits = W_milli; metering only, coin moves below
                // by market payment, never minted by W.
                let miner_bal = self.balance(miner);
                let r = adjudicate_reward(
                    false, true, miner_bal.micro(), w.milli_for_core(), 1000, 1000,
                );
                if r.fst != verdict::Applied {
                    return Err(TxError::RejectedByCore);
                }
                // 用户托管：P_bid 必须已锁定且与结算声明一致。
                let esc_red = match self.escrows.get(&(*payer, *task_id)) {
                    Some((amt, red, _dl)) if amt == payment => *red,
                    _ => return Err(TxError::NoEscrow),
                };
                self.escrows.remove(&(*payer, *task_id));
                // P_paid = P_bid * V * Q * L；矿工收入 = P_paid - 协议费。
                let paid = vuc::p_paid(*payment, *verified, *quality_permille, *delivery_permille);
                if paid > *payment { return Err(TxError::InvalidAmount); } // C1 conservation
                let protocol_fee = paid * VALIDATOR_PERMILLE / 1000;
                let miner_gets = paid - protocol_fee;
                // 协议费一半销毁 = 不可回收费用（补贴上限的来源）。
                let burned = protocol_fee / 2;
                // 来源传递：可兑部分按托管中可兑占比分配。托管是免费
                // （创世/水龙头）ACU 时矿工收入全不可兑，洗不出可兑；
                // 用户真金买入（已标记）付款，矿工赚得可兑 ACU。
                let prop = |part: AcuBalance| -> AcuBalance {
                    if esc_red <= 0 || *payment <= 0 { AcuBalance::ZERO }
                    else { AcuBalance::from_micro(
                        (part.micro() as i128 * esc_red.micro() as i128
                            / payment.micro() as i128) as i64) }
                };
                let miner_red = prop(miner_gets);
                let validator_red = prop(protocol_fee - burned);
                let burned_red = prop(burned);
                // Spot zero-stake funnel: earnings auto-top-up stake
                // until MIN_MINER_STAKE; remainder paid to balance.
                let stake_now = self.stake(miner);
                let topup = if stake_now < MIN_MINER_STAKE {
                    (MIN_MINER_STAKE - stake_now).min(miner_gets)
                } else { AcuBalance::ZERO };
                let topup_red = if miner_gets > 0 {
                    AcuBalance::from_micro((miner_red.micro() as i128
                        * topup.micro() as i128 / miner_gets.micro() as i128) as i64)
                } else { AcuBalance::ZERO };
                if topup > 0 {
                    *self.stakes.entry(*miner).or_default() += topup;
                    if topup_red > 0 {
                        *self.stakes_redeemable.entry(*miner).or_default() += topup_red;
                    }
                }
                self.credit_mixed(*miner, miner_gets - topup, miner_red - topup_red);
                self.credit_mixed(*block_validator, protocol_fee - burned, validator_red);
                self.total_burned += burned;
                self.irreversible_fees += burned;
                // 未履约部分全额退回用户（退款完备），可兑余量随退（尘埃销毁，保守）。
                if *payment - paid > 0 {
                    let refund = *payment - paid;
                    let refund_red = (esc_red - miner_red - validator_red - burned_red).min(refund);
                    let refund_red = if refund_red < 0 { AcuBalance::ZERO } else { refund_red };
                    self.credit_mixed(*payer, refund, refund_red);
                }
                self.total_workload += w;
                *self.miner_workload.entry(*miner).or_default() += w;
                self.settled_tasks.insert((*payer, *task_id));
                Ok(())
            }
            Tx::RegisterModel { model_id, params } => {
                if !params.validate() {
                    return Err(TxError::InvalidAmount);
                }
                let key = (*model_id, params.version);
                if self.models.contains_key(&key) {
                    return Err(TxError::ModelExists);
                }
                self.models.insert(key, params.clone());
                Ok(())
            }
            Tx::EscrowTask { task_id, payer, amount, deadline_height } => {
                let key = (*payer, *task_id);
                if self.escrows.contains_key(&key) || self.settled_tasks.contains(&key)
                    || self.settled_tasks.contains(&([0u8; 32], *task_id)) {
                    return Err(TxError::EscrowExists);
                }
                let red = self.debit(payer, *amount)?;
                self.escrows.insert(key, (*amount, red, *deadline_height));
                Ok(())
            }
            Tx::RefundEscrow { task_id, payer } => {
                // H2: no unilateral refund before deadline (miner may
                // already be working); after deadline refund is open.
                match self.escrows.get(&(*payer, *task_id)) {
                    Some((amt, red, deadline)) => {
                        if self.height < *deadline {
                            return Err(TxError::EscrowLocked);
                        }
                        let (amt, red) = (*amt, *red);
                        self.escrows.remove(&(*payer, *task_id));
                        self.credit_mixed(*payer, amt, red);
                        Ok(())
                    }
                    _ => Err(TxError::NoEscrow),
                }
            }
            Tx::LockBond { contract_id, miner, beneficiary, amount, expiry_height } => {
                if self.bonds.contains_key(contract_id) {
                    return Err(TxError::BondExists);
                }
                if *expiry_height <= self.height {
                    return Err(TxError::InvalidAmount);
                }
                let red = self.debit(miner, *amount)?;
                self.bonds.insert(*contract_id,
                    (*miner, *beneficiary, *amount, red, *expiry_height));
                Ok(())
            }
            Tx::SlashBond { contract_id, beneficiary, amount } => {
                if *amount <= 0 { return Err(TxError::InvalidAmount); }
                let (miner, ben, locked, red, expiry) =
                    self.bonds.get(contract_id).copied().ok_or(TxError::NoBond)?;
                if ben != *beneficiary { return Err(TxError::SignerMismatch); }
                if *amount > locked { return Err(TxError::InsufficientStake); }
                let slash_red = if locked > 0 {
                    AcuBalance::from_micro((red.micro() as i128
                        * amount.micro() as i128 / locked.micro() as i128) as i64)
                } else { AcuBalance::ZERO };
                let remain = locked - amount;
                if remain > 0 {
                    self.bonds.insert(*contract_id,
                        (miner, ben, remain, red - slash_red, expiry));
                } else {
                    self.bonds.remove(contract_id);
                }
                self.credit_mixed(*beneficiary, *amount, slash_red);
                Ok(())
            }
            Tx::ReleaseBond { contract_id, caller } => {
                let (miner, ben, locked, red, expiry) =
                    self.bonds.get(contract_id).copied().ok_or(TxError::NoBond)?;
                let allowed = *caller == ben
                    || (*caller == miner && self.height > expiry);
                if !allowed { return Err(TxError::SignerMismatch); }
                self.bonds.remove(contract_id);
                self.credit_mixed(miner, locked, red);
                Ok(())
            }
            Tx::IssueComputeCredit { credit_id, issuer, miner, holder, capacity, expiry_height, collateral } => {
                if *capacity <= 0 || *collateral <= 0 {
                    return Err(TxError::InvalidAmount);
                }
                if self.compute_credits.contains_key(credit_id) {
                    return Err(TxError::EscrowExists);
                }
                // 容量不重复出售：未兑付承诺总量 + 新增 <= 矿工质押。
                let committed: AcuWorkload = self.compute_credits.values()
                    .filter(|c| c.1 == *miner).map(|c| c.3).sum();
                if (committed + *capacity).collateral_required() > self.stake(miner) {
                    return Err(TxError::CapacityExceeded);
                }
                let red = self.debit(issuer, *collateral)?;
                *self.stakes.entry(*issuer).or_default() += *collateral;
                if red > 0 { *self.stakes_redeemable.entry(*issuer).or_default() += red; }
                self.compute_credits.insert(*credit_id,
                    (*issuer, *miner, *holder, *capacity, *expiry_height, *collateral, red));
                Ok(())
            }
            Tx::RedeemComputeCredit { credit_id, holder } => {
                // C3: only the recorded holder may redeem/claim collateral.
                match self.compute_credits.get(credit_id) {
                    Some(c) if c.2 == *holder => {}
                    Some(_) => return Err(TxError::SignerMismatch),
                    None => return Err(TxError::UnknownCredit),
                }
                let (issuer, _miner, _holder, _cap, expiry, collateral, coll_red) =
                    self.compute_credits.remove(credit_id).ok_or(TxError::UnknownCredit)?;
                // 期限内兑付：担保回 issuer；过期违约：担保赔 holder。
                let to = if self.height <= expiry { issuer } else { *holder };
                let st = self.stake(&issuer);
                let take = collateral.min(st);
                self.stakes.insert(issuer, st - take);
                let st_red = self.stakes_redeemable.get(&issuer).copied().unwrap_or_default();
                let take_red = coll_red.min(take).min(st_red);
                if take_red > 0 { self.stakes_redeemable.insert(issuer, st_red - take_red); }
                self.credit_mixed(to, take, take_red);
                Ok(())
            }
            Tx::Stake { who, amount } => {
                let red = self.debit(who, *amount)?;
                *self.stakes.entry(*who).or_default() += *amount;
                if red > 0 { *self.stakes_redeemable.entry(*who).or_default() += red; }
                Ok(())
            }
            Tx::Slash { who, amount } => {
                if *amount <= 0 {
                    return Err(TxError::InvalidAmount);
                }
                let st = self.stake(who);
                if st < *amount {
                    return Err(TxError::InsufficientStake);
                }
                self.stakes.insert(*who, st - amount);
                // 罚没先烧可兑质押（与 debit 顺序一致，保守）。
                let st_red = self.stakes_redeemable.get(who).copied().unwrap_or_default();
                let burn_red = st_red.min(*amount);
                if burn_red > 0 {
                    self.stakes_redeemable.insert(*who, st_red - burn_red);
                }
                self.total_burned += *amount;
                Ok(())
            }
            Tx::RegisterMiner { who, stake_amount, gpu_tier } => {
                // Spot funnel: zero-stake registration allowed; earnings
                // auto-top-up stake (settle path). Lease still needs bond.
                if *stake_amount < 0 { return Err(TxError::InvalidAmount); }
                let red = if *stake_amount > 0 {
                    self.debit(who, *stake_amount)?
                } else { AcuBalance::ZERO };
                *self.stakes.entry(*who).or_default() += *stake_amount;
                if red > 0 { *self.stakes_redeemable.entry(*who).or_default() += red; }
                self.miners.insert(*who, *gpu_tier);
                Ok(())
            }
            Tx::PlaceSellOrder { order_id, seller, amount, price_micro } => {
                if *price_micro <= 0 || *amount <= 0 { return Err(TxError::InvalidAmount); }
                if self.sell_orders.contains_key(order_id) { return Err(TxError::EscrowExists); }
                self.debit_redeemable(seller, *amount)?;
                self.sell_orders.insert(*order_id, (*seller, *amount, *amount, *price_micro));
                Ok(())
            }
            Tx::CancelSellOrder { order_id, seller } => {
                match self.sell_orders.get(order_id) {
                    Some((s0, amt, red, _)) if s0 == seller => {
                        let (amt, red) = (*amt, *red);
                        self.sell_orders.remove(order_id);
                        self.credit_mixed(*seller, amt, red);
                        Ok(())
                    }
                    _ => Err(TxError::NoEscrow),
                }
            }
            Tx::FillSellOrder { order_id, buyer } => {
                let (seller, amt, red, price_micro) =
                    self.sell_orders.remove(order_id).ok_or(TxError::NoEscrow)?;
                self.credit_mixed(*buyer, amt, red);
                self.trade_history.push(
                    (*order_id, seller, *buyer, amt, price_micro, self.height));
                if self.trade_history.len() > MAX_TRADE_HISTORY {
                    let excess = self.trade_history.len() - MAX_TRADE_HISTORY;
                    self.trade_history.drain(..excess);
                }
                Ok(())
            }
            Tx::IssueReward { to, amount } => {
                if *amount <= 0 {
                    return Err(TxError::InvalidAmount);
                }
                if self.total_issued + amount > MAX_SUPPLY {
                    return Err(TxError::SupplyCapExceeded);
                }
                if self.issued_in_period + *amount > self.period_budget {
                    return Err(TxError::IssuanceBudgetExceeded);
                }
                self.total_issued += *amount;
                self.issued_in_period += *amount;
                self.credit(*to, *amount);
                Ok(())
            }
        }
    }

    /// FLOP block-reward split: 75% miner / 10% validator / 10% agent /
    /// 5% stakers (here: validator as staker-pool proxy until delegation).
    /// Mints `amount` subject to MAX_SUPPLY. Returns amounts credited.
    pub fn distribute_block_reward(&mut self, amount: AcuBalance, miner: AccountId,
        validator: AccountId, agent: AccountId) -> Result<(AcuBalance, AcuBalance, AcuBalance, AcuBalance), TxError> {
        if amount <= 0 { return Err(TxError::InvalidAmount); }
        if self.total_issued + amount > MAX_SUPPLY { return Err(TxError::SupplyCapExceeded); }
        // 补贴 <= 不可回收费用：封闭串谋自买自卖不能净增联合余额。
        if self.subsidy_paid + amount > self.irreversible_fees {
            return Err(TxError::SubsidyExceedsFees);
        }
        if self.issued_in_period + amount > self.period_budget {
            return Err(TxError::IssuanceBudgetExceeded);
        }
        self.subsidy_paid += amount;
        self.issued_in_period += amount;
        let m = amount * 75 / 100;
        let v = amount * 10 / 100;
        let a = amount * 10 / 100;
        let st = amount - m - v - a; // 5% + rounding dust
        self.total_issued += amount;
        self.credit(miner, m); self.credit(validator, v); // M5: subsidy never redeemable
        self.credit(agent, a); self.credit(validator, st);
        Ok((m, v, a, st))
    }

    /// Conservation check: issued = balances + stakes + burned.
    pub fn check_conservation(&self) -> bool {
        // S-fix #13: i128 accumulation -- crafted snapshot values
        // near i64::MAX must not wrap/panic the conservation sum.
        let sum: i128 = self.balances.values().map(|v| v.micro() as i128).sum::<i128>()
            + self.stakes.values().map(|v| v.micro() as i128).sum::<i128>()
            + self.escrows.values().map(|e| e.0.micro() as i128).sum::<i128>()
            + self.bonds.values().map(|b| b.2.micro() as i128).sum::<i128>()
            + self.sell_orders.values().map(|o| o.1.micro() as i128).sum::<i128>()
            + self.total_burned.micro() as i128;
        sum == self.total_issued.micro() as i128
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Block {
    pub height: u64,
    pub parent_hash: [u8; 32],
    pub validator: AccountId,
    pub txs: Vec<SignedTx>,
}

impl Block {
    pub fn hash(&self) -> [u8; 32] {
        crypto::sha256(&codec::encode_block(self))
    }
    pub fn signing_bytes(&self) -> Vec<u8> {
        let mut v = b"ALKAID-BLOCK-v1".to_vec();
        v.extend_from_slice(&self.hash());
        v
    }
}

impl SignedBlock {
    pub fn sign(kp: &crypto::Keypair, block: Block) -> Self {
        let sig = kp.sign(&block.signing_bytes());
        SignedBlock { block, sig }
    }
    pub fn verify(&self) -> bool {
        crypto::verify(&self.block.validator, &self.block.signing_bytes(), &self.sig)
    }
}

pub struct Chain {
    pub state: State,
    pub validators: Vec<AccountId>,
    pub last_hash: [u8; 32],
    pub blocks: Vec<SignedBlock>,
    /// Double-sign evidence: (validator, height, hash_a, hash_b).
    pub evidence: Vec<(AccountId, u64, [u8; 32], [u8; 32])>,
    /// BFT finality gadget over `validators` (see bft.rs). Block
    /// production/fork choice are unchanged; this only finalizes
    /// existing blocks and forbids reorgs past a checkpoint.
    pub bft: bft::BftEngine,
}

impl Chain {
    pub fn genesis(validators: Vec<AccountId>, allocations: &[(AccountId, AcuBalance)]) -> Self {
        let mut state = State::default();
        for (who, amount) in allocations {
            state.total_issued += *amount;
            state.credit(*who, *amount);
        }
        state.period_budget = AcuBalance::ZERO; // 测试网发行预算 B_t=0：零区块奖励、零增发，矿工收入只来自真实订单
        let bft = bft::BftEngine::new(validators.clone());
        Chain { state, validators, last_hash: [0u8; 32], blocks: Vec::new(), evidence: Vec::new(), bft }
    }

    /// Restore from a state snapshot (blocks.log pruning): state and tip
    /// hash come from the snapshot; only newer blocks are replayed.
    pub fn from_snapshot(state: State, validators: Vec<AccountId>, last_hash: [u8; 32]) -> Self {
        let bft = bft::BftEngine::new(validators.clone());
        Chain { state, validators, last_hash, blocks: Vec::new(), evidence: Vec::new(), bft }
    }

    /// Hash of the local block at `height`, if known (tip or retained
    /// blocks; pruned heights return None).
    pub fn block_hash_at(&self, height: u64) -> Option<[u8; 32]> {
        if height == 0 { return None; }
        if height == self.state.height { return Some(self.last_hash); }
        self.blocks.iter().find(|b| b.block.height == height)
            .map(|b| b.block.hash())
    }

    pub fn finalized_height(&self) -> u64 { self.bft.finalized_height }

    /// Record a peer's finality vote; returns a checkpoint if this
    /// vote completed a >2/3 precommit quorum advancing finality.
    pub fn add_vote(&mut self, sv: bft::SignedVote)
        -> Result<Option<bft::FinalityCheckpoint>, bft::BftError> {
        self.bft.add_vote(sv)
    }

    /// Apply a peer's finality checkpoint certificate. The certificate
    /// is verified against the validator set; if it finalizes a fork
    /// this node is not on, finality still records it (that is the
    /// point of BFT) and `sync_from` will then only adopt chains
    /// matching the checkpoint.
    pub fn apply_checkpoint(&mut self, cp: &bft::FinalityCheckpoint)
        -> Result<Option<bft::FinalityCheckpoint>, bft::BftError> {
        self.bft.apply_checkpoint(cp)
    }

    fn check_lock_ancestry(&self) -> Result<(), bft::BftError> {
        // Refuse to vote for a tip that descends from a block
        // conflicting with our precommit lock.
        if let Some((lh, lhash, _)) = self.bft.lock() {
            if lh < self.state.height {
                match self.block_hash_at(lh) {
                    Some(h) if h == lhash => {}
                    _ => return Err(bft::BftError::Locked),
                }
            }
        }
        Ok(())
    }

    /// Honest prevote for the current tip.
    pub fn cast_prevote_tip(&mut self, kp: &crypto::Keypair, round: u64)
        -> Result<bft::SignedVote, bft::BftError> {
        if self.state.height == 0 { return Err(bft::BftError::BadCheckpoint); }
        self.check_lock_ancestry()?;
        let (h, hash) = (self.state.height, self.last_hash);
        self.bft.cast_prevote(kp, h, round, hash)
    }

    /// Honest precommit for the current tip (requires a polka).
    pub fn cast_precommit_tip(&mut self, kp: &crypto::Keypair, round: u64)
        -> Result<bft::SignedVote, bft::BftError> {
        if self.state.height == 0 { return Err(bft::BftError::BadCheckpoint); }
        self.check_lock_ancestry()?;
        let (h, hash) = (self.state.height, self.last_hash);
        self.bft.cast_precommit(kp, h, round, hash)
    }

    /// Keep only the most recent `keep` blocks in memory (older blocks
    /// are covered by the snapshot; alkaid_block for pruned heights
    /// returns not found).
    pub fn prune_blocks(&mut self, keep: usize) {
        if self.blocks.len() > keep {
            let drop = self.blocks.len() - keep;
            self.blocks.drain(..drop);
        }
    }

    pub fn next_validator(&self) -> AccountId {
        self.validators[(self.state.height as usize) % self.validators.len()]
    }

    pub fn expected_validator(&self, height: u64) -> AccountId {
        self.validators[((height - 1) as usize) % self.validators.len()]
    }

    /// Legacy unsigned path kept for v0.1 unit tests only; nodes use
    /// produce_signed_block / accept_block.
    pub fn produce_block(&mut self, txs: Vec<Tx>) -> Result<Block, TxError> {
        let validator = self.next_validator();
        let mut next = self.state.clone();
        for tx in &txs { next.apply(tx, &validator)?; }
        next.height += 1;
        let block = Block { height: next.height, parent_hash: self.last_hash, validator, txs: Vec::new() };
        self.last_hash = block.hash();
        self.state = next;
        Ok(block)
    }

    pub fn produce_signed_block(&mut self, kp: &crypto::Keypair, txs: Vec<SignedTx>) -> Result<SignedBlock, TxError> {
        let height = self.state.height + 1;
        // Rotation (`expected_validator`) is the production preference,
        // not a validity rule: any set member may produce, so one
        // offline validator cannot stall the chain at its turn
        // (fallback timing/stagger is enforced by Node::produce).
        // Safety rests on BFT quorum finality + double-sign evidence,
        // not on who proposed. Historical single-validator blocks
        // remain valid under any superset containing that validator.
        if !self.validators.contains(&kp.account()) { return Err(TxError::NotValidator); }
        let block = Block { height, parent_hash: self.last_hash, validator: kp.account(), txs };
        let sb = SignedBlock::sign(kp, block);
        self.accept_block(sb.clone())?;
        Ok(sb)
    }

    /// Fork choice: only extend the current tip (highest height wins;
    /// competing block at an existing height from same validator is
    /// double-sign evidence, recorded for slashing, never adopted
    /// unless a longer chain is synced from genesis via sync_from).
    pub fn accept_block(&mut self, sb: SignedBlock) -> Result<(), TxError> {
        let b = &sb.block;
        // Finality guard: once a checkpoint is known, never extend a
        // local chain that conflicts with it (node must sync the
        // certified chain instead). No-op before any checkpoint, and
        // during block-log replay (votes replay after blocks).
        if self.bft.finalized_height > 0
            && self.bft.finalized_height <= self.state.height {
            if let Some(h) = self.block_hash_at(self.bft.finalized_height) {
                if h != self.bft.finalized_hash {
                    return Err(TxError::FinalityConflict);
                }
            }
        }
        if !sb.verify() { return Err(TxError::BadSignature); }
        // Fallback proposer: any validator-set member (see
        // produce_signed_block); non-members never produce.
        if !self.validators.contains(&b.validator) { return Err(TxError::NotValidator); }
        if b.height <= self.state.height {
            if let Some(existing) = self.blocks.iter().find(|x| x.block.height == b.height) {
                if existing.block.validator == b.validator && existing.block.hash() != b.hash() {
                    self.evidence.push((b.validator, b.height, existing.block.hash(), b.hash()));
                    return Err(TxError::DoubleSign);
                }
            }
            return Err(TxError::BadBlock);
        }
        if b.height != self.state.height + 1 || b.parent_hash != self.last_hash {
            return Err(TxError::BadBlock);
        }
        let mut next = self.state.clone();
        for stx in &b.txs { next.apply_signed(stx, &b.validator)?; }
        next.height = b.height;
        self.last_hash = b.hash();
        self.state = next;
        self.blocks.push(sb);
        Ok(())
    }

    /// Adopt a longer chain (fork choice by height): replay from
    /// genesis allocations; only replaces local chain if strictly longer
    /// and fully valid.
    ///
    /// Finality overrides length: a candidate conflicting with any
    /// known checkpoint (or with this node's precommit lock) is
    /// rejected however long it is; conversely, if the local chain
    /// conflicts with a checkpoint, a candidate matching every
    /// checkpoint is adopted even if it is not longer, as long as it
    /// reaches the finalized height.
    pub fn sync_from(&mut self, allocations: &[(AccountId, AcuBalance)], blocks: Vec<SignedBlock>) -> Result<bool, TxError> {
        let candidate_height = blocks.len() as u64;
        let cand_hash = |height: u64| blocks.iter()
            .find(|b| b.block.height == height).map(|b| b.block.hash());
        for cp in self.bft.checkpoints.values() {
            match cand_hash(cp.height) {
                Some(h) if h == cp.block_hash => {}
                _ => return Err(TxError::FinalityConflict),
            }
        }
        if let Some((lh, lhash, _)) = self.bft.lock() {
            if lh <= candidate_height {
                match cand_hash(lh) {
                    Some(h) if h == lhash => {}
                    _ => return Err(TxError::FinalityConflict),
                }
            }
        }
        let local_conflicts = self.bft.checkpoints.values().any(|cp| {
            match self.block_hash_at(cp.height) {
                Some(h) => h != cp.block_hash,
                None => cp.height > self.state.height,
            }
        });
        if candidate_height <= self.state.height && !local_conflicts {
            return Ok(false);
        }
        if candidate_height < self.bft.finalized_height {
            return Err(TxError::FinalityConflict);
        }
        let mut fresh = Chain::genesis(self.validators.clone(), allocations);
        for sb in blocks { fresh.accept_block(sb)?; }
        let evidence = std::mem::take(&mut self.evidence);
        let bft = std::mem::replace(
            &mut self.bft, bft::BftEngine::new(self.validators.clone()));
        *self = fresh;
        self.evidence = evidence;
        self.bft = bft;
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn acct(n: u8) -> AccountId {
        [n; 32]
    }

    fn model7b() -> Tx {
        Tx::RegisterModel { model_id: 1, params: vuc::ModelRef {
            version: 1, total_params: 7_000_000_000, moe_active_permille: 1000,
            attn_flops_per_token: 0, precision_tier: 1, weights_hash: [7; 32] } }
    }
    fn settle(task_id: u64, payer: AccountId, miner: AccountId) -> Tx {
        Tx::SettleInference {
            task_id, payer, miner, model_match: true,
            miner_rep_permille: 900, model_id: 1, model_version: 1,
            in_tokens: 0, out_tokens: 1000, verified: true,
            quality_permille: 1000, delivery_permille: 1000, payment: AcuBalance::from_micro(2000),
        }
    }
    fn chain_with_model() -> Chain {
        let mut c = Chain::genesis(vec![acct(9)], &[(acct(1), AcuBalance::from_micro(10_000_000)),
            (acct(2), AcuBalance::from_micro(10_000))]);
        c.produce_block(vec![model7b(),
            Tx::RegisterMiner { who: acct(2), stake_amount: AcuBalance::from_micro(10_000), gpu_tier: 1 }]).unwrap();
        for id in [1u64, 2, 3, 7] {
            c.produce_block(vec![Tx::EscrowTask { task_id: id, payer: acct(1), amount: AcuBalance::from_micro(2000), deadline_height: 0 }]).unwrap();
        }
        c
    }

    #[test]
    fn genesis_and_transfer() {
        let mut c = Chain::genesis(vec![acct(9)], &[(acct(1), AcuBalance::from_micro(1_000_000))]);
        c.produce_block(vec![Tx::Transfer { from: acct(1), to: acct(2), amount: AcuBalance::from_micro(400_000) }])
            .unwrap();
        assert_eq!(c.state.balance(&acct(2)), 400_000);
        assert!(c.state.check_conservation());
    }

    #[test]
    fn vuc_settlement_meters_reference_work_not_consumption() {
        let mut c = chain_with_model();
        let issued_before = c.state.total_issued;
        c.produce_block(vec![settle(1, acct(1), acct(2))]).unwrap();
        // W = 0.000014 ACU workload metered (7B ref x 1000 tok = 14 micro-ACU); coin only moves:
        assert_eq!(c.state.total_workload, 14);
        assert_eq!(c.state.miner_workload[&acct(2)], 14);
        assert_eq!(c.state.total_issued, issued_before, "metering mints nothing");
        assert_eq!(c.state.balance(&acct(2)), 1700, "miner 85% of market payment");
        assert_eq!(c.state.balance(&acct(9)), 150, "protocol fee 15% half burned");
        assert_eq!(c.state.irreversible_fees, 150);
        assert!(c.state.check_conservation());
    }

    #[test]
    fn vuc_unverified_and_unknown_model_rejected() {
        let mut c = chain_with_model();
        let mut tx = settle(1, acct(1), acct(2));
        if let Tx::SettleInference { verified, .. } = &mut tx { *verified = false; }
        assert_eq!(c.produce_block(vec![tx]).unwrap_err(), TxError::Unverified);
        let mut tx = settle(2, acct(1), acct(2));
        if let Tx::SettleInference { model_id, .. } = &mut tx { *model_id = 99; }
        assert_eq!(c.produce_block(vec![tx]).unwrap_err(), TxError::UnknownModel);
        // no paid demand -> no settlement
        let mut tx = settle(3, acct(1), acct(2));
        if let Tx::SettleInference { payment, .. } = &mut tx { *payment = AcuBalance::ZERO; }
        assert_eq!(c.produce_block(vec![tx]).unwrap_err(), TxError::InvalidAmount);
    }

    #[test]
    fn vuc_quality_delivery_scale_metering() {
        let mut c = chain_with_model();
        let mut tx = settle(1, acct(1), acct(2));
        if let Tx::SettleInference { quality_permille, delivery_permille, .. } = &mut tx {
            *quality_permille = 500; *delivery_permille = 500;
        }
        c.produce_block(vec![tx]).unwrap();
        assert_eq!(c.state.total_workload, 3, "14 micro * 0.5 * 0.5, integer truncation");
    }

    #[test]
    fn model_registry_pinned_versioned() {
        let mut c = chain_with_model();
        assert_eq!(c.produce_block(vec![model7b()]).unwrap_err(), TxError::ModelExists);
    }

    #[test]
    fn self_dealing_rejected() {
        let mut c = chain_with_model();
        assert_eq!(c.produce_block(vec![settle(1, acct(1), acct(1))]).unwrap_err(),
            TxError::RejectedByCore);
    }

    #[test]
    fn duplicate_task_rejected() {
        let mut c = chain_with_model();
        c.produce_block(vec![settle(7, acct(1), acct(2))]).unwrap();
        assert_eq!(c.produce_block(vec![settle(7, acct(1), acct(2))]).unwrap_err(),
            TxError::DuplicateTask);
    }

    #[test]
    fn low_reputation_miner_rejected() {
        let mut c = chain_with_model();
        let mut tx = settle(1, acct(1), acct(2));
        if let Tx::SettleInference { miner_rep_permille, .. } = &mut tx {
            *miner_rep_permille = 100;
        }
        assert_eq!(c.produce_block(vec![tx]).unwrap_err(), TxError::RejectedByCore);
    }

    #[test]
    fn stake_and_slash() {
        let mut c = Chain::genesis(vec![acct(9)], &[(acct(1), AcuBalance::from_micro(1_000_000))]);
        c.produce_block(vec![Tx::Stake { who: acct(1), amount: AcuBalance::from_micro(500_000) }]).unwrap();
        c.produce_block(vec![Tx::Slash { who: acct(1), amount: AcuBalance::from_micro(200_000) }]).unwrap();
        assert_eq!(c.state.stake(&acct(1)), 300_000);
        assert!(c.state.check_conservation());
    }

    #[test]
    fn supply_cap_enforced() {
        let mut c = Chain::genesis(vec![acct(9)], &[]);
        let tx = Tx::IssueReward { to: acct(1), amount: MAX_SUPPLY + 1 };
        assert_eq!(c.produce_block(vec![tx]).unwrap_err(), TxError::SupplyCapExceeded);
    }

    #[test]
    fn block_atomicity() {
        let mut c = Chain::genesis(vec![acct(9)], &[(acct(1), AcuBalance::from_micro(100))]);
        let bad = vec![
            Tx::Transfer { from: acct(1), to: acct(2), amount: AcuBalance::from_micro(50) },
            Tx::Transfer { from: acct(1), to: acct(2), amount: AcuBalance::from_micro(999) },
        ];
        assert!(c.produce_block(bad).is_err());
        assert_eq!(c.state.balance(&acct(1)), 100, "failed block changed nothing");
        assert_eq!(c.state.height, 0);
    }

    #[test]
    fn subsidy_capped_by_irreversible_fees() {
        let mut c = chain_with_model();
        // no fees yet: any subsidy mint is rejected (anti wash-trading)
        assert_eq!(c.state.distribute_block_reward(AcuBalance::from_micro(1000), acct(2), acct(9), acct(1)).unwrap_err(),
            TxError::SubsidyExceedsFees);
        c.produce_block(vec![settle(1, acct(1), acct(2))]).unwrap(); // burns 150
        // testnet default: issuance budget B_t=0, block reward is zero
        assert_eq!(c.state.distribute_block_reward(AcuBalance::from_micro(150), acct(2), acct(9), acct(1)).unwrap_err(),
            TxError::IssuanceBudgetExceeded);
        assert_eq!(c.produce_block(vec![Tx::IssueReward { to: acct(2), amount: AcuBalance::from_micro(1) }]).unwrap_err(),
            TxError::IssuanceBudgetExceeded);
        // with an explicit budget, subsidy cap by irreversible fees applies
        c.state.period_budget = AcuBalance::from_micro(1_000_000);
        assert!(c.state.distribute_block_reward(AcuBalance::from_micro(150), acct(2), acct(9), acct(1)).is_ok());
        assert_eq!(c.state.distribute_block_reward(AcuBalance::from_micro(1), acct(2), acct(9), acct(1)).unwrap_err(),
            TxError::SubsidyExceedsFees);
        assert!(c.state.check_conservation());
    }

    #[test]
    fn escrow_refund_complete_and_unverified_no_pay() {
        let mut c = chain_with_model();
        let before = c.state.balance(&acct(1));
        c.produce_block(vec![Tx::RefundEscrow { task_id: 2, payer: acct(1) }]).unwrap();
        assert_eq!(c.state.balance(&acct(1)), before + 2000);
        assert!(c.state.check_conservation());
    }

    #[test]
    fn compute_credit_capacity_not_double_sold() {
        let mut c = Chain::genesis(vec![acct(9)],
            &[(acct(1), AcuBalance::from_micro(10_000_000)), (acct(2), AcuBalance::from_micro(10_000_000))]);
        c.produce_block(vec![Tx::Stake { who: acct(2), amount: AcuBalance::from_micro(1_000_000) }]).unwrap();
        let issue = |id: u64, cap: i64| Tx::IssueComputeCredit {
            credit_id: id, issuer: acct(1), miner: acct(2), holder: acct(1),
            capacity: AcuWorkload::from_micro(cap), expiry_height: 100, collateral: AcuBalance::from_micro(100_000) };
        c.produce_block(vec![issue(1, 600_000)]).unwrap();
        assert_eq!(c.produce_block(vec![issue(2, 600_000)]).unwrap_err(),
            TxError::CapacityExceeded);
        c.produce_block(vec![Tx::RedeemComputeCredit { credit_id: 1, holder: acct(1) }]).unwrap();
        c.produce_block(vec![issue(2, 600_000)]).unwrap();
        assert!(c.state.check_conservation());
    }

    #[test]
    fn free_acu_not_redeemable_and_cannot_be_washed() {
        // genesis (incl. old faucet funds) is non-redeemable
        let mut c = chain_with_model();
        assert_eq!(c.state.redeemable_balance(&acct(1)), 0);
        // wash attempt: free escrow settles to alt miner -> still non-redeemable
        c.produce_block(vec![settle(1, acct(1), acct(2))]).unwrap();
        assert_eq!(c.state.balance(&acct(2)), 1700);
        assert_eq!(c.state.redeemable_balance(&acct(2)), 0, "faucet/genesis ACU cannot become redeemable");
        // transfer keeps provenance
        c.produce_block(vec![Tx::Transfer { from: acct(2), to: acct(3), amount: AcuBalance::from_micro(1700) }]).unwrap();
        assert_eq!(c.state.redeemable_balance(&acct(3)), 0);
        // bought ACU marked redeemable -> order pays miner redeemable
        c.produce_block(vec![Tx::MarkRedeemable { who: acct(1), amount: AcuBalance::from_micro(2000) }]).unwrap();
        c.produce_block(vec![Tx::EscrowTask { task_id: 9, payer: acct(1), amount: AcuBalance::from_micro(2000), deadline_height: 0 }]).unwrap();
        c.produce_block(vec![settle(9, acct(1), acct(2))]).unwrap();
        assert_eq!(c.state.redeemable_balance(&acct(2)), 1700, "miner earns redeemable from paid order");
        // cannot mark more than non-redeemable held
        assert!(c.produce_block(vec![Tx::MarkRedeemable { who: acct(2), amount: AcuBalance::from_micro(1) }]).is_err());
        assert!(c.state.check_conservation());
    }

    #[test]
    fn sell_order_only_redeemable_and_fill_releases() {
        let mut c = chain_with_model();
        // non-redeemable cannot be listed
        assert!(c.produce_block(vec![Tx::PlaceSellOrder { order_id: 1, seller: acct(1),
            amount: AcuBalance::from_micro(100), price_micro: 10_000_000 }]).is_err());
        c.produce_block(vec![Tx::MarkRedeemable { who: acct(1), amount: AcuBalance::from_micro(5000) }]).unwrap();
        c.produce_block(vec![Tx::PlaceSellOrder { order_id: 1, seller: acct(1),
            amount: AcuBalance::from_micro(2000), price_micro: 10_000_000 }]).unwrap();
        assert_eq!(c.state.redeemable_balance(&acct(1)), 3000);
        c.produce_block(vec![Tx::FillSellOrder { order_id: 1, buyer: acct(3) }]).unwrap();
        assert_eq!(c.state.balance(&acct(3)), 2000);
        assert_eq!(c.state.redeemable_balance(&acct(3)), 2000);
        // cancel refunds with provenance
        c.produce_block(vec![Tx::PlaceSellOrder { order_id: 2, seller: acct(1),
            amount: AcuBalance::from_micro(1000), price_micro: 9_000_000 }]).unwrap();
        c.produce_block(vec![Tx::CancelSellOrder { order_id: 2, seller: acct(1) }]).unwrap();
        assert_eq!(c.state.redeemable_balance(&acct(1)), 3000);
        // filled trade recorded for price history; cancelled one is not
        assert_eq!(c.state.trade_history.len(), 1);
        let (oid, seller, buyer, amt, price, _h) = c.state.trade_history[0];
        assert_eq!((oid, seller, buyer, amt.micro(), price),
                   (1, acct(1), acct(3), 2000, 10_000_000));
        assert!(c.state.check_conservation());
    }

    #[test]
    fn c1_quality_over_1000_cannot_mint() {
        // Red team C1: escrow 10000, settle Q=10000 paid 100000 (mint 90000).
        let mut c = chain_with_model();
        c.produce_block(vec![Tx::EscrowTask { task_id: 42, payer: acct(1),
            amount: AcuBalance::from_micro(10_000), deadline_height: 0 }]).unwrap();
        let mut tx = settle(42, acct(1), acct(2));
        if let Tx::SettleInference { quality_permille, payment, .. } = &mut tx {
            *quality_permille = 10_000; *payment = AcuBalance::from_micro(10_000);
        }
        assert_eq!(c.produce_block(vec![tx]).unwrap_err(), TxError::InvalidAmount);
        assert!(c.state.check_conservation());
        // p_paid clamp itself
        assert_eq!(vuc::p_paid(AcuBalance::from_micro(10_000), true, 10_000, 1000), 10_000);
        assert_eq!(vuc::p_paid(AcuBalance::from_micro(10_000), true, 1000, 1000), 10_000);
    }

    #[test]
    fn c3_only_recorded_holder_redeems_credit() {
        let mut c = Chain::genesis(vec![acct(9)],
            &[(acct(1), AcuBalance::from_micro(10_000_000)), (acct(2), AcuBalance::from_micro(10_000_000))]);
        c.produce_block(vec![Tx::Stake { who: acct(2), amount: AcuBalance::from_micro(1_000_000) }]).unwrap();
        c.produce_block(vec![Tx::IssueComputeCredit { credit_id: 7, issuer: acct(1),
            miner: acct(2), holder: acct(3), capacity: AcuWorkload::from_micro(100_000),
            expiry_height: 1, collateral: AcuBalance::from_micro(100_000) }]).unwrap();
        c.produce_block(vec![]).unwrap(); // past expiry
        // thief acct(4) cannot claim collateral
        assert_eq!(c.produce_block(vec![Tx::RedeemComputeCredit { credit_id: 7, holder: acct(4) }]).unwrap_err(),
            TxError::SignerMismatch);
        c.produce_block(vec![Tx::RedeemComputeCredit { credit_id: 7, holder: acct(3) }]).unwrap();
        assert_eq!(c.state.balance(&acct(3)), 100_000);
        assert!(c.state.check_conservation());
    }

    #[test]
    fn h1_unregistered_miner_cannot_earn() {
        let mut c = chain_with_model();
        c.produce_block(vec![Tx::EscrowTask { task_id: 43, payer: acct(1),
            amount: AcuBalance::from_micro(2000), deadline_height: 0 }]).unwrap();
        assert_eq!(c.produce_block(vec![settle(43, acct(1), acct(7))]).unwrap_err(),
            TxError::InsufficientStake);
        assert!(c.state.check_conservation());
    }

    #[test]
    fn validator_rotation() {
        let mut c = Chain::genesis(vec![acct(8), acct(9)], &[(acct(1), AcuBalance::from_micro(1000))]);
        let b1 = c.produce_block(vec![]).unwrap();
        let b2 = c.produce_block(vec![]).unwrap();
        assert_ne!(b1.validator, b2.validator);
        assert_eq!(b2.parent_hash, b1.hash());
    }

    #[test]
    fn c4_bond_lock_slash_release_real_money() {
        let mut c = Chain::genesis(vec![acct(9)],
            &[(acct(2), AcuBalance::from_micro(100_000))]);
        c.produce_block(vec![Tx::LockBond { contract_id: 5, miner: acct(2),
            beneficiary: acct(1), amount: AcuBalance::from_micro(40_000),
            expiry_height: 1000 }]).unwrap();
        assert_eq!(c.state.balance(&acct(2)), 60_000, "bond debited");
        // stranger cannot slash; beneficiary slashes half
        assert_eq!(c.produce_block(vec![Tx::SlashBond { contract_id: 5,
            beneficiary: acct(3), amount: AcuBalance::from_micro(1) }]).unwrap_err(),
            TxError::SignerMismatch);
        c.produce_block(vec![Tx::SlashBond { contract_id: 5,
            beneficiary: acct(1), amount: AcuBalance::from_micro(20_000) }]).unwrap();
        assert_eq!(c.state.balance(&acct(1)), 20_000, "slash paid beneficiary");
        // miner cannot reclaim before expiry; beneficiary releases rest
        assert_eq!(c.produce_block(vec![Tx::ReleaseBond { contract_id: 5,
            caller: acct(2) }]).unwrap_err(), TxError::SignerMismatch);
        c.produce_block(vec![Tx::ReleaseBond { contract_id: 5,
            caller: acct(1) }]).unwrap();
        assert_eq!(c.state.balance(&acct(2)), 80_000);
        assert!(c.state.bonds.is_empty());
        assert!(c.state.check_conservation());
    }

    #[test]
    fn h2_escrow_deadline_and_h6_payer_namespace() {
        let mut c = Chain::genesis(vec![acct(9)],
            &[(acct(1), AcuBalance::from_micro(100_000)),
              (acct(3), AcuBalance::from_micro(100_000))]);
        // same task_id under two payers: no squatting collision
        c.produce_block(vec![
            Tx::EscrowTask { task_id: 7, payer: acct(1),
                amount: AcuBalance::from_micro(2000), deadline_height: 100 },
            Tx::EscrowTask { task_id: 7, payer: acct(3),
                amount: AcuBalance::from_micro(3000), deadline_height: 0 },
        ]).unwrap();
        // H2: refund before deadline rejected, after deadline open
        assert_eq!(c.produce_block(vec![Tx::RefundEscrow {
            task_id: 7, payer: acct(1) }]).unwrap_err(), TxError::EscrowLocked);
        c.produce_block(vec![Tx::RefundEscrow { task_id: 7, payer: acct(3) }]).unwrap();
        assert_eq!(c.state.balance(&acct(3)), 100_000);
        for _ in 0..100 { c.produce_block(vec![]).unwrap(); }
        c.produce_block(vec![Tx::RefundEscrow { task_id: 7, payer: acct(1) }]).unwrap();
        assert_eq!(c.state.balance(&acct(1)), 100_000);
        assert!(c.state.check_conservation());
    }

    #[test]
    fn spot_zero_stake_earnings_auto_topup() {
        let mut c = Chain::genesis(vec![acct(9)],
            &[(acct(1), AcuBalance::from_micro(10_000_000))]);
        c.produce_block(vec![model7b(),
            Tx::RegisterMiner { who: acct(2), stake_amount: AcuBalance::ZERO,
                gpu_tier: 1 }]).unwrap();
        assert_eq!(c.state.stake(&acct(2)), 0);
        c.produce_block(vec![Tx::EscrowTask { task_id: 1, payer: acct(1),
            amount: AcuBalance::from_micro(2000), deadline_height: 0 }]).unwrap();
        c.produce_block(vec![settle(1, acct(1), acct(2))]).unwrap();
        // miner_gets 1700 all diverted to stake until MIN_MINER_STAKE
        assert_eq!(c.state.stake(&acct(2)), 1700);
        assert_eq!(c.state.balance(&acct(2)), 0);
        assert!(c.state.check_conservation());
    }

    #[test]
    fn m3_tx_expiry_and_v1_signature_rejected() {
        let kp = crypto::Keypair::dev("batch5-expiry");
        let mut c = Chain::genesis(vec![acct(9)],
            &[(kp.account(), AcuBalance::from_micro(100_000))]);
        let tx = Tx::Transfer { from: kp.account(), to: acct(2),
            amount: AcuBalance::from_micro(100) };
        // expired tx rejected at apply_signed
        c.produce_block(vec![]).unwrap(); c.produce_block(vec![]).unwrap();
        let expired = SignedTx::sign_with_expiry(&kp, 0, tx.clone(), 1);
        assert_eq!(c.state.clone().apply_signed(&expired, &acct(9)).unwrap_err(),
            TxError::TxExpired);
        // v1-domain signature never verifies under v2
        let mut msg = b"ALKAID-TX-v1".to_vec();
        msg.extend_from_slice(&0u64.to_le_bytes());
        msg.extend_from_slice(&kp.account());
        let mut w = codec::Writer(Vec::new());
        codec::encode_tx(&tx, &mut w); msg.extend_from_slice(&w.0);
        let forged = SignedTx { tx: tx.clone(), nonce: 0,
            signer: kp.account(), sig: kp.sign(&msg), expiry_height: 1000 };
        assert!(!forged.verify());
        assert_eq!(c.state.clone().apply_signed(&forged, &acct(9)).unwrap_err(),
            TxError::BadSignature);
        // valid v2 tx applies
        let ok = SignedTx::sign_with_expiry(&kp, 0, tx, 1000);
        c.state.apply_signed(&ok, &acct(9)).unwrap();
        assert_eq!(c.state.balance(&acct(2)), 100);
    }

    #[test]
    fn audit_params_metric3() {
        // p=0.5%, m=500: cost 0.5% < 1%, p*m=2.5 > 1 (EV=-1.5G)
        assert!(AUDIT_P_BPS < 100);
        assert!(AUDIT_P_BPS * SLASH_MULTIPLE > 10_000);
        assert_eq!(required_bond_micro(100), 50_000);
        assert_eq!(slash_micro(50_000, 100), 50_000);
        assert_eq!(slash_micro(10_000, 100), 10_000); // capped at bond
        assert_eq!(slash_micro(0, 100), 0); // spot: m=0 ceiling
        assert_eq!(SPOT_MAX_JOB_GAIN_MICRO, MIN_MINER_STAKE.micro());
    }
}
