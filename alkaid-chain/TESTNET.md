# 摇光 Alkaid 测试网

定位：测试网 ACU 可按 1 ACU = 10 NodeLoc 能量申请兑换（HEXUXIU
个人托底、限额待定），因此有价值；先跑通「矿工注册校准 → 推理 →
链上结算」，
积累矿工与空投凭证记账（可选，链上 settled_tasks 即凭证）。
设计借鉴（他批准全抄/都借鉴）：

| 来源 | 取法 |
|---|---|
| FLOP Network（黄皮书 CC BY，核心代码私有抄不了） | 链本身、TOPLOC 激活指纹、随机重执行抽查、费用 85% 矿工/15% 验证者、区块奖励 75/10/10/5（测试网发行预算 B_t=0，实际零奖励）、1 秒块、测试网先行+矿工校准、agent 直连矿工 |
| Engy SN53 | 矿工拨号出站（NAT 友好，矿工不需公网 IP）、权重哈希钉死（模型权重 hash 注册，换小模型即指纹不一致）、只按验证通过的付费任务结算（VUC） |
| Chutes SN64 | 无服务器推理 API 体验（用户只调 API 不管矿工）、验证者多维打分（延迟/质量/在线率进派活权重） |
| AI Horde | 在线奖励、请求税（网关层已有；链上费用改 FLOP 85/15 不烧）、信任怀疑（新矿工低信誉起步，canary 通过才涨） |
| 我们自己的 | 名字摇光 Alkaid、F/* 结算核心（InferenceCore.fst 已证明，链上原样调用）、全开源 |


## 计量与经济：VUC / ACU 五层模型（2026-12-27 定版）

**核心原则：奖励计算成果，而非计算消耗。** 原生货币直接叫 **ACU**（中文称算力单位）。
禁止按实际消耗 FLOPs / 参数量 / token 直接增发——那会奖励低效率
和垃圾推理，惩罚算法创新（优化 10 倍的矿工少赚 90%）。

五层独立：

| 层 | 内容 | 决定什么 |
|---|---|---|
| 1 物理资源向量 R | 实际 FLOPs、访存、能耗、延迟 | 只做成本分析/调度，**不决定奖励** |
| 2 标准工作量 ACU | 1 ACU = 版本化参考实现下 1e18 基准浮点等价 | 计量；矿工不能自选参考实现；失败/重试/填充不计 |
| 3 服务履约 | 质量 Q、时限/SLA L | 结算系数 |
| 4 市场定价 | 矿工竞价、用户托管 P_bid | P_paid = P_bid × V × Q × L |
| 5 货币发行 | 与计算服务脱钩 | 周期 M_t ≤ B_t、总预算硬顶，S_{t+1}=S_t+M_t−D_t |

计量公式：**W = C_ref(T)/1e18 × V × Q × L**（单位 ACU）。
C_ref 由链上模型注册表钉死参数确定性算出（总参数、MoE 激活比、
注意力参考量、精度档只记录不缩放、权重哈希、版本号），矿工无法
自报。例：7B 参考模型 1M token，C_ref=1.4e16，W=0.014 ACU
（成本约 ¥0.47，故 1 ACU 成本约 ¥34）；1000 token 则 W=0.000014
ACU = 14 micro-ACU。矿工实际消耗优化 10 倍，W 不变，省下的是
创新利润。micro 单位保持 1 ACU = 1e6 micro-ACU。

同名但类型分离：ACU 既是标准工作量计量单位，也是原生货币；
代码中工作量是 `AcuWorkload`，余额/支付/质押是 `AcuBalance`，
两者不可直接相加、赋值或混用，跨界必须走显式转换（如容量担保
规则 `AcuWorkload::collateral_required`）。**Compute Credit** 是
未来计算兑换凭证（容量承诺+担保+期限+违约罚没，承诺容量经显式
担保换算后 ≤ 矿工质押，容量不重复出售）。

初期价值锚定版：**1 ACU = 10 NodeLoc 社区能量**。官网提供兑换
入口/申请流程，能量从 HEXUXIU 个人钱包转出、由他个人托底；
测试网 ACU 因此有价值。限额（单人/总量/周期）待定，真实转账
对接 NodeLoc 支付接口待确认，现阶段人工审核转账，不自动动钱包。
TTB 只是市场买家之一，其他人也可以成为买家。代码参数
`NODELOC_ENERGY_PER_ACU = Some((10, 1))`。

关键约束（链代码已落地）：
- 只有 V=1（canary/TOPLOC/随机重执行通过）且真实付费托管的任务
  进结算；V=0 不领酬、托管全额退款
- 矿工收入 = P_paid − 协议费（15%，一半销毁=不可回收费用）
- **补贴 ≤ 不可回收费用**（R_subsidy ≤ F_irreversible）：
  自买自卖套增发在数学上净亏
- 计量 ≠ 发行：结算只转移用户托管的币，W 本身不铸币
- 设计公理：推理成本降一百万倍，经济系统仍正常运行

参考工作量标准（初版，未完全解决）：注册表钉参数解决同模型
跨矿工公平；异构任务（多模态/工具调用/长上下文注意力二次项）
的跨硬件公平计量、注册表治理（测试网暂验证者签 RegisterModel）
仍是开放问题，不假装解决。主网发行参数不固化，测试网先行。

## 模型注册表（2026-12-27 加入 MiniCPM 全系列 + Qwen4）

目录在 `src/models.rs`，id 10–28 MiniCPM、30–31 Qwen4，
`alkaid-chain models` 打印全表，RPC `alkaid_models` 查链上注册，
`alkaid-chain register-models --rpc <addr>` 幂等注册。
C_ref 按激活参数算（2×激活参/token），注意力二次项初版不计
（attn=0，未钉参考上下文），weights_hash 初版 sha256(模型名)
占位、主网前换真实 checkpoint 哈希。参数来源：OpenBMB 官方
产品目录/显存速查 + HF model card（MiniCPM5-1B/2B 精确值，
早期代际为非 embedding 厂商口径）；Qwen4-35B-A3B 2026-12-04
开源模型卡（主干 35B 激活约 3B，HF 博客约 3.8B 口径未统一，
+20B N-gram PLE +2B MTP，HF 总计 56.8B）。Qwen4-Max 闭源
无权重，不进注册表；其余 Qwen4 开源尺寸未发布，发布后补。
网关定价（cin/core.py 参考速度/质量权重）为初版估计未标定。

| id | 模型 | 总参 | 激活 | micro-ACU/1M token |
|---|---|---|---|---|
| 15 | minicpm4-0.5b | 0.43B | 0.43B | 860 |
| 19 | minicpm5-1b | 1.08B | 1.08B | 2161 |
| 20 | minicpm5-2b | 2.52B | 2.52B | 5033 |
| 21 | minicpm5-15b-a2.5b | 15B | 2.5B | 5010 |
| 16/17 | minicpm4/4.1-8b | 8.19B | 8.19B | 16380 |
| 26 | minicpm-v-4.7-35b-a3b | 35.2B | 约 3.5B | 6969 |
| 30/31 | qwen4-35b-a3b(-fp8) | 56.8B | 约 3B | 6023 |

（全表 21 条见 `alkaid-chain models`。）

## 硬指标：质量 / 价格低 / 速度最快

- **质量**：权重哈希钉死 + TOPLOC 指纹（cin/fingerprint.py 已有
  token 链+logprobs 容差）+ canary 暗题 + 随机重执行抽查；
  质量分进结算（Q 与履约 L 进 P_paid 与 W，见上五层模型）。
- **价格低**：矿工直连省中间商，费用 85% 给矿工。
  定价目标：DeepSeek 官方价以下。参考价表只用人民币作服务价格
  标尺；ACU 兑换锚为 1 ACU = 10 NodeLoc 能量，不另预设法币价格：

  | 模型档 | DeepSeek 官方（¥/1M token，入/出） | 摇光目标价 | 依据 |
  |---|---|---|---|
  | DeepSeek-V4-Flash 级 | 以官方现价为准（上线前复核） | 官方价 × 0.5 | 闲置卡边际成本≈电费 |
  | Qwen3-32B 级 | —（开源自部署） | ¥0.5 / 1M 输出 token 起 | 3090 实测 ~33 tok/s 单流、批量更高 |
  | Embedding | — | ¥0.05 / 1M token | 小模型高吞吐 |

  注：官方价随时间变，TESTNET 上线前须复核并更新此表，不许拿旧价宣传。
- **速度最快**：就近调度+延迟打分进派活（cin stride 调度已有
  延迟因子）、流式首 token（SSE 已有）、预取+对冲请求（已有）、
  1 秒块结算不阻塞推理（结算异步上链，推理先返回）。

### 可测验收指标

| 指标 | 测法 | 目标 |
|---|---|---|
| 首 token 延迟 p50/p95 | 网关流式请求计时 | 就近矿工 p50 < 1s（不含排队） |
| tok/s | 单矿工单流 + 批量 | 3090 级 ≥33 单流（已实测基线） |
| 抽查通过率 | canary + 随机重执行 | 诚实矿工 ≥99%，作弊检出率单测 |
| 价格对比 | 上表 vs 官方现价 | ≤ 官方价 50% |
| 结算延迟 | 任务完成→上链确认 | ≤2 个块（~2s） |

## 创世参数（与 FLOP 的差异及理由）

| 参数 | FLOP | 摇光测试网 | 理由 |
|---|---|---|---|
| 总量 | 大额发行 | 21M ACU 硬顶（micro-ACU 计 2.1e13） | 小规模先行，F* 证明不超发 |
| 块时间 | 1s | 1s（--block-ms 1000） | 全抄 |
| 费用分 | 85/15 | 85/15 | 全抄 |
| 区块奖励 | 75/10/10/5 | 75/10/10/5（5% 暂归验证者池） | 无委托质押前简化 |
| 验证者门槛 | 高质押 | 测试网 1 台起步轮换，质押任意 | 先跑通，万人矿工是 FLOP 规模不是我们的 |
| 矿工质押 | 有 | RegisterMiner 质押+GPU 档位登记 | 校准/防女巫，金额测试网低门槛 |
| 共识 | Substrate BFT | 自研轮换出块+块签名+最长链 | 本机编不动 Substrate；BFT 最终性未做（明说） |

创世分配（测试网）：验证者/运营账户大额（不可兑，见下）。
启动命令见 README。创世参数改动 = 新测试网，旧链数据作废重来。

## 无水龙头、零区块奖励、来源区分（2026-12-27 紧急修复）

- **水龙头已关闭**：`alkaid_faucet` 公网直接拒绝。免费 ACU 可被
  批量建账户刷走再兑 NodeLoc 能量，故不给。矿工推理赚 ACU，
  用户买 ACU 下单。
- **区块奖励为零**：测试网发行预算 B_t=0，`IssueReward` 与区块
  奖励分配一律拒绝增发；1 秒一块只记账，矿工收入只来自真实订单。
- **来源区分**：账本分可兑（redeemable）/不可兑子余额。创世分配、
  历史水龙头、系统发放均为不可兑；只有真实付费订单结算赚得的
  ACU、或真金买入后经验证者 `MarkRedeemable` 标记的 ACU 可兑
  NodeLoc 能量。转账/托管/结算按来源传递，免费 ACU 洗不成可兑
  （免费托管结算给小号矿工，收入仍不可兑）。兑换审核只认
  `alkaid_balance` 的 `redeemable` 字段。
- **卖单市场**：`PlaceSellOrder` 只许挂可兑 ACU（托管上链），
  买家链下付 NodeLoc 能量、人工确认后验证者 `FillSellOrder`
  放行；`CancelSellOrder` 撤单退款。RPC `alkaid_orders` 查挂单
  与地板价，`alkaid_stats` 查高度/模型/矿工/总量/最近结算。
  参考价 1 ACU = 10 能量，不自动动钱包。

## 矿工接入步骤

1. 生成 ed25519 密钥（账户=公钥 hex）。
2. 备少量 ACU 质押登记（买入或赚得后登记均可；无免费币）。
3. 注册校准：签 `RegisterMiner{who, stake_amount, gpu_tier}` 交易，
   经 RPC `alkaid_submitTx` 提交；权重哈希钉死在网关侧登记
   （模型名+权重 hash），与链上 gpu_tier 对应。
4. 矿工拨号出站连网关（NAT 友好，不需公网 IP），跑统一权重模型，
   完成任务附 TOPLOC 指纹。
5. 网关验收（canary/指纹/随机重执行）后，用户先 EscrowTask 托管 P_bid，验收后签 SettleInference 上链，
   P_paid=P_bid×V×Q×L，矿工得 P_paid−协议费，余款退回用户。
6. 查收益：RPC `alkaid_balance` / `alkaid_miners`。

## 公开节点（ct8.pl）已部署 2026-12-27

- RPC：`http://rpc.generalintelligence.top:25748/ （备用 http://s1.ct8.pl:25748/）`（JSON-RPC POST），P2P：`node.generalintelligence.top:53330 （备用 s1.ct8.pl:53330）`
- 验证者/运营账户：`7cb783fe8b931640249bda74cdbcd01a0fcae31df2180477d3082335c43aeb4c`
  （dev 种子派生，仅测试网；测试 ACU 可按上兑换 NodeLoc 能量）
- 部署：`~/alkaid/`（二进制+data+run.sh+node.log），cron `*/5` 保活，
  日志 1MB 轮转，RSS ~3.2MB
- RPC 保护：produceBlock 默认禁用（`ALKAID_ALLOW_PRODUCE=1` 才开），
  请求体 64KB 上限，水龙头已禁用、发行预算 B_t=0
- 实测：公网 height/balance 通，faucet 拒绝，重启后高度与余额恢复

约束：FreeBSD 共享主机 512MB RAM / 3G 盘 / 20 进程，可预留端口。
二进制已验证可交叉编译：`x86_64-unknown-freebsd`，917KB，
FreeBSD 14.4 ELF，动态链接系统 libc（ct8 原生提供）。
构建命令（本机）：

```sh
rustup target add x86_64-unknown-freebsd
# 需 FreeBSD sysroot 作链接（base.txz 解出 lib/usr/lib/usr/include）
CARGO_TARGET_X86_64_UNKNOWN_FREEBSD_LINKER=<clang --target=x86_64-unknown-freebsd --sysroot=...> \
RUSTFLAGS="-L native=<sysroot>/lib -L native=<sysroot>/usr/lib" \
cargo build --release --target x86_64-unknown-freebsd
```

部署（确认后执行）：scp 二进制到 ct8 → 预留端口（p2p+rpc 各一）
→ `alkaid-chain node --data ~/alkaid-data --seed <种子> --validators <名单>
--p2p 0.0.0.0:<预留> --rpc 0.0.0.0:<预留> --block-ms 1000
--fund <运营label>:<金额>` → 后台常驻（nohup/daemon，单进程，
内存占用目标 <100MB，勿超共享主机配额防封）。
注意：dev 种子派生密钥仅测试网；RPC 公开前须加限流/只读白名单
（produceBlock 已默认禁用、faucet 已关闭）。

## 设计追加（2026-12-27，HEXUXIU）

原生货币与计量单位同名 **ACU（Alkaid Compute Unit，算力单位）**，
但类型系统分离：`AcuWorkload` 只记标准工作量，`AcuBalance` 才是
支付/结算/质押资产，Compute Credit 是未来计算兑换凭证。初期价值
锚 NodeLoc 社区能量：1 ACU = 10 能量，官网申请、HEXUXIU 个人
钱包转能量托底（限额待定，暂人工转账），TTB 只是买家之一。

### 帕累托前沿竞争
矿工在价格/延迟/质量/可靠性/隐私多目标上竞争，协议维护帕累托前沿，
不把多目标加权求和成单一分数增发奖励——加权求和可被单维度刷分攻破，
且权重即治理争议。前沿上的报价由用户策略选择。

### 用户调度策略
Auto / Economy（最低价）/ Fast（最低延迟）/ Quality（最高质量分）/
Reliable（最高履约率）/ Private（隐私档优先）/ Exact（严格等价验证）/
Custom（用户自定义权重与约束）。策略只在满足硬约束的报价中选择。

### 硬约束不可抵消
模型权重哈希、验证等级、延迟上限、隐私档、精度要求是硬约束：
不满足即出局，不能用低价或高分抵消。软目标才进帕累托比较。

### Alkaid Research Fund 创新奖励
奖励可验证的成本下降：R = min(B, α·ΔC_verified)，B 为基金周期预算，
ΔC_verified 为经验证的单位成本下降（如等价变换/预编译/算子融合
带来的实测节省），α 为分成系数。奖励来自独立预算，不增发无锚补贴；
仍受补贴 ≤ 不可回收费用约束的审计。

### 两种市场分离
- 指定模型市场：用户指定模型权重哈希，矿工按 ACU 计量竞价，Exact 验证。
- 结果导向市场：用户只给任务与质量标准，矿工自选模型/算法，
  按结果验证与质量履约结算。两市场计量与验证规则分开，不混算。

### 优先级
- P0：BFT 最终性、ChainRules.fst 机器验证、F* 提取边界划清
  （哪些规则在证明内、哪些在证明外）、资金一致性（守恒/托管/退款全路径）
- P1：多目标调度（帕累托前沿+策略）、质量验证强化、性能基准
  （首 token p50/p95、tok/s、抽查通过率公开可复测）
- P2：创新基金上线、无感接入（钱包付费即用、矿工一键包）

### 部署状态（2026-12-27 更新）
VUC 五层新版已部署 ct8 替换旧测试网（旧链作废，备份在 ct8
~/alkaid-backup-20261227-091405）。ACU 原生货币定名版二进制与官网同步状态见 PROGRESS.md。
注意：官网 Web IP 为 136.243.156.120，根域名 A 记录须指向 .120
（.104 是 SSH 主机，端口 80 返回 SSH banner）。
