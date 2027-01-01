# 摇光 Alkaid L1

独立推理链，VUC 可验证有效计算：矿工推理赚原生货币 **ACU**
（中文称算力单位），奖励计算成果而非计算消耗
（W=C_ref/1e18×V×Q×L，工作量也以 ACU 计）。ACU 既是计量单位
也是币，但代码中 `AcuWorkload`（工作量）与 `AcuBalance`（余额）
是不可混用的不同类型。1 ACU = 1e18 参考 FLOPs（7B 模型 1M token
= 0.014 ACU，成本约 ¥0.47，即 1 ACU 成本约 ¥34）。ACU 独立
计价：**没有官方参考价、没有价格锚、不承诺兑换**，价格只由
卖单市场（PlaceSellOrder/FillSellOrder）与成交历史产生，
计价单位由买卖双方链下约定。买入流程见 ../BUY-ACU.md。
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
| alkaid_orders | — | ACU 卖单订单簿（price_micro_per_acu，地板价） |
| alkaid_trades | limit? | 成交价历史（最近成交价） |
| alkaid_miners | — | 已注册矿工+质押 |
| alkaid_evidence | — | 双签证据列表（区块双签+投票双签） |
| alkaid_finality | — | 已最终化高度/哈希、验证者数、quorum |
| alkaid_checkpoint | height? | 最终性检查点证书（hex，可独立验签） |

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
- BFT 最终性（src/bft.rs，2027-01-01）：prevote→>2/3 polka→precommit
  →>2/3 最终性检查点（证书可独立验签）；诚实验证者 precommit 后锁定，
  高轮次 polka 才解锁；投票双签记证据可罚没；sync_from 不得越过检查点
  重组，本地链与检查点冲突时改采被认证链。4 验证者本机 TCP gossip
  已验：1 沉默/1 双签仍最终化，>1/3 故障只停滞不错误最终化
- 持久化：append-only blocks.log + votes.log，重启重放恢复（含最终性）
- P2P：TCP gossip 区块/交易/投票 + 高度同步（本机多进程已验）

未保证 / 未做：
- **BFT 最终性是最小层**：验证者集合静态等权（无链上集合变更/质押
  加权，轮换集合会重置最终性）、证书带逐个 ed25519 签名（无聚合签名）、
  投票只针对链尖（最终性可滞后出块）、超时轮次靠调用方驱动。
  生产（ct8，2027-01-01 起）为 4 验证者 quorum=3，但四个进程同机
  （node0 公开 TCP，v2–v4 走 Unix socket mesh，因 ct8 只能绑预留
  TCP 端口）：进程级容错（1 个进程掉线仍出块+最终化，fallback
  proposer 按轮换距离错峰接替），**不是**独立机器/独立运营者的
  拜占庭容错——同机同运营者下最终性主要是机制验证与证书可审计。
  出块轮换是偏好非有效性规则：集合内任一验证者可出块（fallback），
  安全靠 BFT quorum + 双签证据罚没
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

`cargo test`：单元 37 + 集成 13 + BFT 9（VUC 计量/未验证拒绝/
补贴上限/托管退款/容量不重复出售、重放、篡改、重启恢复、
双签罚没、分叉选择、双节点同步+RPC+网关结算、水龙头已禁用、零区块奖励、
来源区分、BFT 四验证者最终化/沉默/双签/>1/3 故障/检查点抗重组/
四节点 TCP gossip+重启恢复、验证者集合轮换重启+回滚、fallback proposer）。
