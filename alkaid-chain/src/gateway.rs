//! Inference-gateway settlement client (VUC).
//!
//! Maps a completed cin task to an on-chain SettleInference tx signed
//! by the payer. Metering is VUC: W = C_ref(T)/1e18 * V * Q * D, where
//! C_ref comes from the on-chain model registry's pinned reference
//! params — never from the miner's actual FLOPs consumption. A miner
//! who optimizes actual cost 10x keeps the same W; the saving is
//! innovation profit. Native ACU coin paid is the market `payment`, split 85/15;
//! W itself mints nothing.
use crate::codec::encode_signed_tx;
use crate::crypto::{sha256, to_hex, Keypair};
use crate::rpc::rpc_call;
use crate::{AccountId, SignedTx, Tx};
use serde_json::{json, Value};

/// Registered model ids (must match on-chain RegisterModel entries).
pub fn model_id(model: &str) -> Option<u64> {
    match model {
        "qwen2.5-7b" => Some(1),
        "qwen3-32b-a3b" => Some(2),
        "deepseek-v4.1-flash" => Some(3),
        "embeddinggemma-2" => Some(4),
        // MiniCPM 全系列 + Qwen4：目录见 models.rs（id>=10）
        other => crate::models::by_name(other).map(|c| c.id),
    }
}

/// Stable numeric task id from cin string id (first 8 bytes of sha256).
pub fn task_id_u64(cin_task_id: &str) -> u64 {
    u64::from_le_bytes(sha256(cin_task_id.as_bytes())[..8].try_into().unwrap())
}

pub struct CompletedTask {
    pub cin_task_id: String,
    pub model: String,
    pub model_version: u64,
    pub miner_account: AccountId,
    pub miner_reputation: f64,
    pub in_tokens: i64,
    pub out_tokens: i64,
    pub model_match: bool,
    /// V: canary/TOPLOC/re-execution verification passed.
    pub verified: bool,
    /// Q: quality permille from gateway scoring (1000 = reference).
    pub quality_permille: i64,
    /// D: delivery/SLA permille.
    pub delivery_permille: i64,
    /// Market payment in native ACU balance escrowed by payer.
    pub payment: crate::AcuBalance,
}

pub fn build_settle_tx(payer: &Keypair, nonce: u64, t: &CompletedTask) -> SignedTx {
    let tx = Tx::SettleInference {
        task_id: task_id_u64(&t.cin_task_id),
        payer: payer.account(),
        miner: t.miner_account,
        model_match: t.model_match,
        miner_rep_permille: (t.miner_reputation * 1000.0) as i64,
        model_id: model_id(&t.model).unwrap_or(0),
        model_version: t.model_version,
        in_tokens: t.in_tokens,
        out_tokens: t.out_tokens,
        verified: t.verified,
        quality_permille: t.quality_permille,
        delivery_permille: t.delivery_permille,
        payment: t.payment,
    };
    SignedTx::sign(payer, nonce, tx)
}

pub fn submit_settlement(rpc_addr: &str, payer: &Keypair, t: &CompletedTask) -> std::io::Result<Value> {
    let nonce_resp = rpc_call(rpc_addr, "alkaid_nonce", json!({ "account": to_hex(&payer.account()) }))?;
    let nonce = nonce_resp["result"]["nonce"].as_u64().unwrap_or(0);
    // 先托管 P_bid，再结算（P_paid = P_bid*V*Q*L，余款自动退回）
    let height = rpc_call(rpc_addr, "alkaid_height", json!({}))
        .map(|r| r["result"]["height"].as_u64().unwrap_or(0)).unwrap_or(0);
    let escrow = SignedTx::sign_with_expiry(payer, nonce, Tx::EscrowTask {
        task_id: task_id_u64(&t.cin_task_id), payer: payer.account(),
        amount: t.payment, deadline_height: height + 600 }, height + 600);
    rpc_call(rpc_addr, "alkaid_submitTx", json!({ "tx_hex": to_hex(&encode_signed_tx(&escrow)) }))?;
    let stx = SignedTx::sign_with_expiry(payer, nonce + 1,
        build_settle_tx(payer, nonce + 1, t).tx, height + 600);
    rpc_call(rpc_addr, "alkaid_submitTx", json!({ "tx_hex": to_hex(&encode_signed_tx(&stx)) }))
}
