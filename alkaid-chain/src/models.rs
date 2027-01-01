//! 模型注册表目录（catalog）：MiniCPM 全系列 + Qwen4 系列。
//!
//! 参数来源（2026-12-27 查证）：
//! - MiniCPM：OpenBMB 官方文档产品目录 openbmb.cn/docs/guides/product
//!   与显存速查 openbmb.cn/docs/guides/vram-and-performance；
//!   历史代际参数经 HF model card 汇总（aiwiki.ai/wiki/minicpm）。
//!   MiniCPM5-1B/2B 为 HF safetensors 精确值；早期 1B/2B/MoE 为
//!   非 embedding 参数（厂商口径，含 embedding 总量更高，未逐个核）。
//! - Qwen4：2026-12-04 开源 Qwen4-35B-A3B（Apache-2.0）模型卡：
//!   主干 35B、激活约 3B（HF 博客约 3.8B，口径差未官方说明）、
//!   +20B N-gram PLE +2B MTP，HF safetensors 总计 56,823,261,843。
//!   Qwen4-Max 为闭源 API（2.4T/激活 71B），无权重可钉哈希，
//!   矿工跑不了，不进注册表；其余 Qwen4 开源尺寸尚未发布。
//!
//! 口径：total_params = 权重总参数；moe_active_permille =
//! 激活参数/总参数×1000（稠密=1000）。C_ref 按激活参数算，
//! N-gram 查表/视觉编码器等非矩阵乘部分不计 FLOPs（初版近似）。
//! attn_flops_per_token 初版统一 0：注意力二次项随上下文变，
//! 未钉参考上下文前不假装精确（与既有 qwen2.5-7b 条目一致）。
//! weights_hash v1 为 sha256(模型名) 占位；minicpm5-1b/2b 已注册 v2
//! 真实 HF safetensors LFS sha256（1B 7ab8fd86… rev ac83f813，
//! 2B 14fb8e7f… rev d51d4c66，2026-12-31 查证），网关结算走 v2。
//! 其余模型仍占位，靠 canary/指纹抽查兜底，明说。

use crate::crypto::sha256;
use crate::vuc::ModelRef;

pub struct CatalogEntry {
    pub id: u64,
    pub name: &'static str,
    pub family: &'static str,
    pub total_params: i64,
    pub active_permille: i64,
    pub precision_tier: u64, // 1=BF16 参考, 2=FP8
    pub note: &'static str,
}

impl CatalogEntry {
    pub fn model_ref(&self) -> ModelRef {
        ModelRef {
            version: 1,
            total_params: self.total_params,
            moe_active_permille: self.active_permille,
            attn_flops_per_token: 0,
            precision_tier: self.precision_tier,
            weights_hash: sha256(self.name.as_bytes()),
        }
    }
    /// 每 1M token 参考工作量（micro-ACU），Q=L=1。
    pub fn micro_acu_per_mtok(&self) -> i128 {
        let c = self.model_ref().c_ref(0, 1_000_000).unwrap();
        crate::vuc::acu_workload(c, true, 1000, 1000).unwrap().micro() as i128
    }
}

const fn e(id: u64, name: &'static str, family: &'static str, total: i64,
           active: i64, tier: u64, note: &'static str) -> CatalogEntry {
    CatalogEntry { id, name, family, total_params: total,
                   active_permille: active, precision_tier: tier, note }
}

/// id 1..=4 为既有条目（qwen2.5-7b 等，见 gateway.rs），新条目从 10 起。
pub const CATALOG: &[CatalogEntry] = &[
    // ---- MiniCPM 文本系列 ----
    e(10, "minicpm-1b", "MiniCPM", 1_200_000_000, 1000, 1, "1.2B 非 embedding，稠密，4K"),
    e(11, "minicpm-2b", "MiniCPM", 2_400_000_000, 1000, 1, "2.4B 非 embedding，稠密，4K"),
    e(12, "minicpm-moe-8x2b", "MiniCPM", 13_600_000_000, 294, 1, "13.6B 非 embedding，激活约 4B，8 专家选 2"),
    e(13, "minicpm-s-1b", "MiniCPM", 1_360_000_000, 1000, 1, "1.36B，ProSparse 激活稀疏（参考量未扣稀疏，初版）"),
    e(14, "minicpm3-4b", "MiniCPM", 4_000_000_000, 1000, 1, "4B 稠密，MLA 低秩注意力，32K"),
    e(15, "minicpm4-0.5b", "MiniCPM", 430_000_000, 1000, 1, "0.43B 稠密，InfLLM v2 稀疏注意力，32K"),
    e(16, "minicpm4-8b", "MiniCPM", 8_190_000_000, 1000, 1, "8.19B 稠密，InfLLM v2，32K/128K"),
    e(17, "minicpm4.1-8b", "MiniCPM", 8_190_000_000, 1000, 1, "8.19B 稠密，混合推理，64K/128K"),
    e(18, "minicpm-sala", "MiniCPM", 9_480_000_000, 1000, 1, "9.48B，25% 稀疏+75% 线性注意力，512K/1M"),
    e(19, "minicpm5-1b", "MiniCPM", 1_080_632_832, 1000, 1, "1.08B 稠密 Llama 架构，128K，HF 精确值"),
    e(20, "minicpm5-2b", "MiniCPM", 2_516_756_480, 1000, 1, "2.52B 稠密 Llama 架构，128K，HF 精确值"),
    e(21, "minicpm5-15b-a2.5b", "MiniCPM", 15_000_000_000, 167, 1, "15B MoE 激活 2.5B，160 专家选 16+共享，512K"),
    // ---- MiniCPM 多模态 / 全模态 / OCR ----
    e(22, "minicpm-v-4.0", "MiniCPM-V", 4_060_000_000, 1000, 1, "4.06B，SigLIP2+MiniCPM4-3B，图/视频/文"),
    e(23, "minicpm-v-4.5", "MiniCPM-V", 8_700_000_000, 1000, 1, "8.70B，SigLIP2+Qwen3-8B，图/视频/文"),
    e(24, "minicpm-v-4.6", "MiniCPM-V", 1_300_000_000, 1000, 1, "1.3B，Qwen3.5-0.8B+SigLIP2，端侧"),
    e(25, "minicpm-v-4.7-1b", "MiniCPM-V", 1_550_000_000, 1000, 1, "1.55B 稠密多模态，端侧"),
    e(26, "minicpm-v-4.7-35b-a3b", "MiniCPM-V", 35_200_000_000, 99, 1, "35.2B MoE 激活约 3.5B（官方目录口径，另有约 3B 说法）"),
    e(27, "minicpm-o-4.5", "MiniCPM-o", 9_370_000_000, 1000, 1, "9.37B 全模态，文/图/视频/音频双工"),
    e(28, "minicpm-ocr-1.0", "MiniCPM-OCR", 1_300_000_000, 1000, 1, "1.3B 文档解析（V4.6 派生）"),
    // ---- Qwen4 系列（开源目前仅此一档 + FP8 版）----
    e(30, "qwen4-35b-a3b", "Qwen4", 56_823_261_843, 53, 1,
      "主干 35B 激活约 3B +20B N-gram PLE +2B MTP，HF 总计 56.8B，1M 上下文，256 专家选 8+共享"),
    e(31, "qwen4-35b-a3b-fp8", "Qwen4", 56_823_261_843, 53, 2,
      "同上 FP8 权重版；精度档只记录，C_ref 不缩放"),
    // ---- 2027-01-01 新增：开源旗舰（元数据注册，权重切分规范后续；
    // weights_hash 为 sha256(名) 占位，待真实 checkpoint 哈希）----
    e(40, "deepseek-v4.1-flash", "DeepSeek", 552_000_000_000, 29, 1,
      "552B 骨干 MoE，生成激活 16B（读入 8B），MIT 开源，1M 上下文；Engram 196B 查表不计 FLOPs"),
    e(41, "glm-5.4", "GLM", 754_000_000_000, 53, 1,
      "754B Loop Transformer MoE，激活约 40B，2026-12-23 开源权重，1M 上下文"),
    e(42, "kimi-k3.1-pro", "Kimi", 2_800_000_000_000, 37, 1,
      "2.8T MoE，激活 104B，开源权重，1M 上下文"),
];

pub fn by_name(name: &str) -> Option<&'static CatalogEntry> {
    CATALOG.iter().find(|c| c.name == name)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalog_ids_unique_and_valid() {
        let mut ids: Vec<u64> = CATALOG.iter().map(|c| c.id).collect();
        ids.sort(); ids.dedup();
        assert_eq!(ids.len(), CATALOG.len());
        for c in CATALOG {
            assert!(c.model_ref().validate(), "{}", c.name);
            assert!(c.id >= 10);
        }
    }

    #[test]
    fn known_workloads() {
        // MiniCPM5-1B 1M token: 2*1.0806e9*1e6/1e18 ACU = 2161 micro
        assert_eq!(by_name("minicpm5-1b").unwrap().micro_acu_per_mtok(), 2161);
        // Qwen4-35B-A3B: 激活约 3.01B => 约 6022 micro-ACU/Mtok
        let q = by_name("qwen4-35b-a3b").unwrap().micro_acu_per_mtok();
        assert!((5900..=6150).contains(&q), "{q}");
        // FP8 版参考量与 BF16 版相同（精度不缩放）
        assert_eq!(by_name("qwen4-35b-a3b-fp8").unwrap().micro_acu_per_mtok(), q);
        // MiniCPM5-15B-A2.5B 激活 2.5B 级
        let m = by_name("minicpm5-15b-a2.5b").unwrap().micro_acu_per_mtok();
        assert!((4900..=5100).contains(&m), "{m}");
    }
}
