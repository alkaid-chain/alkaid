//! VUC / ACU — Verified Useful Computation 计量层（五层模型第 2 层）。
//!
//! 核心原则：奖励计算成果，而非计算消耗。
//!
//! 结算计量 W = C_ref(T) / 1e18 * V * Q * D
//! - C_ref(T)：任务 T 在公开、确定、版本化参考实现下的标准计算量
//!   （参考 FLOPs），由链上模型注册表参数确定性算出，与矿工实际
//!   消耗的 FLOPs / 精度 / 硬件无关。矿工用数学等价变换、模型
//!   预编译、算子融合、量化把实际成本降 100 倍，W 不变，节省的
//!   成本就是创新利润。
//! - V ∈ {0,1}：正确性验证（canary / TOPLOC 指纹 / 随机重执行）。
//! - Q：质量系数（permille，1000 = 参考质量）。
//! - D：交付履约系数（permille，时限/SLA 达成度）。
//!
//! 1 ACU（算力单位）= 参考计算模型下等价 1e18 次标准浮点运算的
//! 有效计算工作量。ACU 同时是原生货币名，但工作量类型
//! `AcuWorkload` 与余额类型 `AcuBalance` 在类型系统分离；
//! 计量不是铸币指令，计量、发行、定价三分离。只有 V=1 且有真实付费需求（payer 实付 payment>0、
//! payer≠miner）的任务进入结算；币价由市场定，不由公式定。
//!
//! 参考工作量标准（初版，未完全解决）：模型注册时钉死参数
//! （总参数量、MoE 激活比、注意力参考量、精度档、权重哈希、
//! 版本号），链按同一公式对所有矿工算 C_ref，矿工无法自报。
//! 异构任务（多模态/工具调用/长上下文注意力二次项）如何公平
//! 跨硬件计量仍是开放问题，见 TESTNET.md 未决项。

use crate::{AcuBalance, AcuWorkload};

/// 1 ACU 工作量 = 1e18 参考 FLOPs；链上以 micro-ACU 工作量记
/// （1 ACU = 1e6 micro）。原生货币也叫 ACU，但余额是 AcuBalance。
pub const FLOPS_PER_ACU: i128 = 1_000_000_000_000_000_000;
pub const MICRO_PER_ACU: i128 = 1_000_000;
/// 单任务 W 上限（micro-ACU）：与 F* 核心 out_tokens ≤ 1e7 的
/// 裁决界对齐（W 以 milli-ACU 工作量送入核心，见 lib.rs）。超限任务拆分结算。
pub const MAX_WORKLOAD: AcuWorkload = AcuWorkload::from_micro(10_000_000_000); // 10,000 ACU workload

/// 模型参考参数：注册时钉死、版本化。精度档只记录不缩放 C_ref：
/// 参考实现按标准精度定义，用低精度跑是矿工的优化收益。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelRef {
    pub version: u64,
    /// 总参数量（个）。
    pub total_params: i64,
    /// MoE 激活比 permille（稠密模型 = 1000）。
    pub moe_active_permille: i64,
    /// 注意力等非参数项的参考 FLOPs/token（注册时按架构钉死）。
    pub attn_flops_per_token: i64,
    /// 精度档（0=FP32 参考,1=FP16/BF16,2=FP8,3=INT4…）仅记录。
    pub precision_tier: u64,
    pub weights_hash: [u8; 32],
}

impl ModelRef {
    pub fn validate(&self) -> bool {
        self.total_params > 0
            && (1..=1000).contains(&self.moe_active_permille)
            && self.attn_flops_per_token >= 0
    }
    /// 每 token 参考 FLOPs = 2 × 激活参数量 + 注意力参考量。
    /// 确定性整数运算，所有节点结果一致。
    pub fn ref_flops_per_token(&self) -> i128 {
        let active = self.total_params as i128 * self.moe_active_permille as i128 / 1000;
        2 * active + self.attn_flops_per_token as i128
    }
    /// C_ref(T)：prefill + decode 均按参考实现计。
    pub fn c_ref(&self, in_tokens: i64, out_tokens: i64) -> Option<i128> {
        if in_tokens < 0 || out_tokens <= 0 {
            return None;
        }
        Some((in_tokens as i128 + out_tokens as i128) * self.ref_flops_per_token())
    }
}

/// W（micro-ACU）= C_ref/1e18 × V × Q/1000 × D/1000 × 1e6。
/// V=0 ⇒ W=0（未验证不结算）。Q/D 超界返回 None。
pub fn acu_workload(c_ref: i128, verified: bool, quality_permille: i64, delivery_permille: i64) -> Option<AcuWorkload> {
    if !verified {
        return Some(AcuWorkload::ZERO);
    }
    if !(1..=1000).contains(&quality_permille) || !(1..=1000).contains(&delivery_permille) { // C1: Q/D capped at 1000, paid can never exceed escrow
        return None;
    }
    if c_ref <= 0 {
        return None;
    }
    // W_micro = C_ref * Q * D / (1e18 * 1e6 / 1e6 / 1e6) 化简：
    //  = C_ref * Q * D / 1e18  （micro-ACU，整数截断，确定性）
    let w = c_ref * quality_permille as i128 * delivery_permille as i128 / FLOPS_PER_ACU;
    if w <= 0 || w > MAX_WORKLOAD.micro() as i128 {
        return None;
    }
    Some(AcuWorkload::from_micro(w as i64))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dense7b() -> ModelRef {
        ModelRef { version: 1, total_params: 7_000_000_000, moe_active_permille: 1000,
            attn_flops_per_token: 0, precision_tier: 1, weights_hash: [7; 32] }
    }

    #[test]
    fn reference_work_acu_anchor() {
        // 7B × 1M token：C_ref = 2*7e9*1e6 = 1.4e16 = 0.014 ACU
        // （成本约 ¥0.47，故 1 ACU 成本约 ¥34）。
        let c = dense7b().c_ref(0, 1_000_000).unwrap();
        assert_eq!(c, 14_000_000_000_000_000);
        assert_eq!(acu_workload(c, true, 1000, 1000), Some(AcuWorkload::from_micro(14_000)));
        // 7B × 1000 token = 0.000014 ACU = 14 micro-ACU。
        let c = dense7b().c_ref(0, 1000).unwrap();
        assert_eq!(acu_workload(c, true, 1000, 1000), Some(AcuWorkload::from_micro(14)));
    }

    #[test]
    fn unverified_is_zero() {
        assert_eq!(acu_workload(14_000_000_000_000, false, 1000, 1000), Some(AcuWorkload::ZERO));
    }

    #[test]
    fn quality_and_delivery_scale() {
        let c = 14_000_000_000_000i128;
        assert_eq!(acu_workload(c, true, 500, 1000), Some(AcuWorkload::from_micro(7)));
        assert_eq!(acu_workload(c, true, 1000, 500), Some(AcuWorkload::from_micro(7)));
        assert_eq!(acu_workload(c, true, 0, 1000), None);
        assert_eq!(acu_workload(c, true, 1000, 1001), None);
    }

    #[test]
    fn moe_active_ratio() {
        // 32B 总参、激活比 1/8（A3B 级）：每 token 参考量按激活参算
        let m = ModelRef { version: 1, total_params: 32_000_000_000,
            moe_active_permille: 125, attn_flops_per_token: 0,
            precision_tier: 2, weights_hash: [3; 32] };
        assert_eq!(m.ref_flops_per_token(), 2 * 4_000_000_000);
    }

    #[test]
    fn precision_tier_does_not_scale_reference() {
        // 同模型 INT4 跑：参考量不变，省下的成本是矿工利润
        let mut m = dense7b();
        let before = m.c_ref(0, 1000);
        m.precision_tier = 3;
        assert_eq!(m.c_ref(0, 1000), before);
    }
}

/// 五层模型第 1 层：物理资源向量 R。只用于成本分析与调度，
/// 永远不决定奖励——实际消耗降一百万倍，结算不变（设计公理）。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ResourceVector {
    pub actual_flops: i64,
    pub mem_bytes: i64,
    pub energy_mj: i64,
    pub latency_ms: i64,
}

/// 市场定价结算：P_paid = P_bid * V * Q * L（Q/L 为 permille）。
/// V=0 ⇒ 0（验证失败不领酬，用户全额退款）。
pub fn p_paid(p_bid: AcuBalance, verified: bool, quality_permille: i64, delivery_permille: i64) -> AcuBalance {
    if !verified || p_bid <= 0 { return AcuBalance::ZERO; }
    // C1 hard clamp: paid <= escrowed bid, always (defense in depth
    // even if a caller passes out-of-range permille).
    let q = quality_permille.clamp(0, 1000) as i128;
    let d = delivery_permille.clamp(0, 1000) as i128;
    let paid = p_bid.micro() as i128 * q * d / 1_000_000;
    AcuBalance::from_micro(paid.min(p_bid.micro() as i128) as i64)
}
