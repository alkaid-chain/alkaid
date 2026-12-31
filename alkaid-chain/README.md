# 摇光 Alkaid L1

独立推理链，VUC 可验证有效计算：矿工推理赚原生货币 **ACU**
（中文称算力单位），奖励计算成果而非计算消耗
（W=C_ref/1e18×V×Q×L，工作量也以 ACU 计）。ACU 既是计量单位
也是币，但代码中 `AcuWorkload`（工作量）与 `AcuBalance`（余额）
是不可混用的不同类型。1 ACU = 1e18 参考 FLOPs（7B 模型 1M token
= 0.014 ACU，成本约 ¥0.47，即 1 ACU 成本约 ¥34）。初期价值锚
NodeLoc 社区能量：**1 ACU = 10 NodeLoc 能量**，官网可申请兑换，
由 HEXUXIU 个人钱包转能量托底（限额待定，真实转账暂人工处理）；
测试网 ACU 因此有价值。TTB 只是市场买家之一，别人也可以买。
全开源。
设计借鉴 FLOP / Engy SN53 / Chutes SN64 / AI Horde（见 TESTNET.md），
结算核心是 F/* 已证明的 InferenceCore（提取 Rust 原样调用，不重写）。

## 跑节点

```sh
export PATH=$HOME/.cargo/bin:$PATH
cargo run --release -- demo          # 本地演示
cargo run --release -- node \
  --data ./alkaid-data \
  --seed validator-1 \
  --validators validator-1,validator-2 \
  --fund user-1:100000000 --fund validator-1:10000000000 \
  --p2p 127.0.0.1:9101 --rpc 127.0.0.1:9102 \
  --block-ms 1000                    # 1 秒块（FLOP 式）
# 第二节点同步：加 --peer 127.0.0.1:9101，seed/validators 保持一致
```

密钥：dev 模式由 label 派生（sha256），仅测试网，勿承载价值。
账户 = ed25519 公钥 64 位 hex。

## 发交易 / RPC（JSON-RPC，HTTP POST 或 TCP 行）

| 方法 | 参数 | 说明 |
|---|---|---|
| alkaid_height | — | 当前高度 |
| alkaid_balance | account | 余额+质押 |
| alkaid_nonce | account | 下一个 nonce |
| alkaid_block | height | 区块信息+hex |
| alkaid_submitTx | tx_hex | 提交签名交易（codec 编码） |
| alkaid_produceBlock | — | 本节点出块（须轮到本验证者） |
| alkaid_faucet | — | 已禁用（无免费 ACU，矿工推理赚、用户买） |
| alkaid_stats | — | 高度/模型数/矿工数/总发行/最近结算 |
| alkaid_orders | — | ACU 卖单列表与地板价（参考 1 ACU=10 能量） |
| alkaid_miners | — | 已注册矿工+质押 |
| alkaid_evidence | — | 双签证据列表 |

交易类型：Transfer / EscrowTask（用户托管 P_bid）/ RefundEscrow /
SettleInference（VUC 结算：P_paid=P_bid×V×Q×L，F* 核心裁决，
计量 W 进 AcuWorkload 账本不铸币）/ RegisterModel（钉 C_ref 参考参数）/
IssueComputeCredit / RedeemComputeCredit（容量凭证）/
Stake / Slash（系统）/ IssueReward（系统，受发行预算约束）/
RegisterMiner。补贴 ≤ 不可回收费用，防自买自卖套增发。
签名覆盖 domain+nonce+signer+全部字段；nonce 防重放；
signer 必须等于交易 actor。

网关对接：`src/gateway.rs` 把 cin 任务字段
（id/model/winner/out_tokens/reputation）映射成 SettleInference
并经 RPC 提交；先托管后结算；模型 id 对应链上注册表。

## 共识与安全边界（明说）

已保证（有测试）：
- 交易/区块 ed25519 签名验签，篡改拒绝；nonce 重放拒绝
- 结算规则由 F*-证明核心裁决：防自刷、模型匹配、信誉下限、
  不重复付款、余额不溢出
- 总量硬顶 21M ACU、守恒（发行=余额+质押+销毁）每块可查
- 验证者轮换出块+块签名；分叉选择=最长链（sync_from 全量重放校验）
- 双签检测：同验证者同高度异块记录证据，Slash 罚没入口
- 持久化：append-only blocks.log，重启重放恢复
- P2P：TCP gossip 区块/交易 + 高度同步（本机多进程已验）

未保证 / 未做：
- **BFT 最终性未做**：轮换出块+最长链，验证者作恶可短暂分叉，
  靠双签证据事后罚没；不是 Substrate GRANDPA 级最终性
- F* ChainRules.fst（发行/分配/罚没/守恒规格）已写**未机器验证**
  （环境无 fstar）；已证明的只有 InferenceCore.fst
- RPC 无鉴权无限流：produceBlock 默认禁用、faucet 已关闭；其余 RPC 无鉴权无限流
- dev 种子密钥、单机 mempool、无交易费市场、无状态快照
  （重启全量重放，长链后需快照）
- TOPLOC 真激活指纹在网关侧（cin），链上只验结算规则，
  不证明推理本身——靠 canary/指纹/随机重执行

## FreeBSD / ct8

已验证交叉编译 `x86_64-unknown-freebsd`（FreeBSD 14.4 ELF），
构建与部署步骤见 TESTNET.md；公开测试网已部署 ct8。

## 测试

`cargo test`：单元 20 + 集成 9 = 29（VUC 计量/未验证拒绝/
补贴上限/托管退款/容量不重复出售、重放、篡改、重启恢复、
双签罚没、分叉选择、双节点同步+RPC+网关结算、水龙头已禁用、零区块奖励、来源区分）。
