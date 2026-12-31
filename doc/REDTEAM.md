# 摇光 Alkaid 红队报告（2026-12-31，第五批修复状态）

状态图例：✅本批已修并部署公网验证 / 🟡部分修 / ⏳下一批。

## Critical
- C1 铸币（quality 上限 10000，paid 可超 escrow 10 倍）✅ Q/D 上限 1000、paid<=payment 硬断言、守恒检查、回归测试 `c1_quality_over_1000_cannot_mint`；公网正常结算仍通（settled 至 357908+）。
- C2 网关掏 buyer（无付费鉴权 + 矿工自报 out_tokens 不封顶）✅ 最小版：CIN_USER_KEYS API key 注册表（未配置拒绝付费任务，dev 需 CIN_ALLOW_ANON=1 明示）、prompt 上限 200k 字符、max_tokens 上限 4096、out_tokens 按文本长度+max_tokens 封顶、in_tokens 按 prompt 字符计、单任务支付上限 ALKAID_MAX_PAYMENT_MICRO=1,000,000。公网验证：无 key chat 401。用户 key 存运营方服务器（600 权限）。
- C3 RedeemComputeCredit 盗担保（holder 未记录）✅ Tx/codec/state/snapshot 记录 holder，redeem 校验 signer，测试 `c3_only_recorded_holder_redeems_credit`。
- C4 整租保证金未收取 ✅ 链上 LockBond/SlashBond/ReleaseBond 真金锁定（contract_id=int(offer_id,16)，beneficiary=网关 buyer）；accept 校验锁定金额/矿工/受益人；settle 真实罚没+释放。公网验证：锁 10000、探针 0/1 SLA=0、罚没 5000 到 buyer（30022->35022）、释放 5000 回矿工（20000->25000），bond 记录消失。
- C5 探针不验答案 🟡 探针 prompt 带随机 seed 要求复述，record_probe_result 校验答案含 seed，网关 complete 已传答案。未做：语义/质量探针（seed 复述只证明真跑了生成路径，不证明模型身份）。
- C6 稳定池不扣减 ✅ settle_window 按支付额扣减 stable_pool_micro（下限 0）。

## High
- H1 结算不查矿工注册 ✅ settle 要求已注册矿工（F* assign 裁决之后查，self-dealing 仍 RejectedByCore），测试 `h1_unregistered_miner_cannot_earn`。
- H2 escrow 随时退款 ✅ EscrowTask 加 deadline_height，截止前退款 EscrowLocked，截止后开放；网关/钱包默认 height+600。本地验证早退被拒。
- H3 admin fail-open ✅ CIN_ADMIN_TOKEN 未设时 fail-closed（dev 需 CIN_ALLOW_ANON_ADMIN=1），常量时间比较；公网无 token 401。
- H4 身份劫持 ✅ owner 64-hex 账户必须 ed25519 签名注册（时间戳 300s 窗口），token TOFU 只在签名证明后绑定；同 id 重注册保留信誉/历史，异 owner 拒绝。公网坏签名 401。
- H5 canary 可识别 🟡 改真实流量题库（数学/翻译/提取/排序/单位/折扣/代码 8 类随机参数，无 CANARY 标记）+随机触发（非每 N 次）；指纹强制提交（无指纹 400）。模型身份证明仍未成立（logprobs/TOPLOC 待立项）。
- H6 task_id 抢注 ✅ escrow/settled 按 (payer,task_id) 命名空间；旧快照 settled 以零账户守卫兼容。

## Medium
- M1 mempool DoS ✅ 上述限流 + mempool 容量上限 1000 + 公开 submit 过期窗口上限。
- M2 P2P 无防护 ✅ 行长上限 1MB、连接上限 32、GETBLOCKS 分页 100（同步端自动翻页）。
- M3 签名无 chain-id ✅ v2 签名域：chain-id 25748+创世域哈希+tx 过期高度；旧 v1 签名 mempool 拒绝（仅历史区块回放容忍，expiry=0 进不了 mempool）。本地验证 v1 BadSignature。
- M4 质押 1 micro ✅ MIN_MINER_STAKE=10,000 micro。
- M5 补贴铸可兑 ✅ distribute_block_reward 改记不可兑。
- M6 溢出 🟡 C1 路径已钳制；全仓 checked 审计未做。
- M7 网关竞态 ✅ 网关状态变更全局 RLock（chat 等待/SSE 在锁外）。
- M8 prefetch 无上限 ✅ 网关+core 双层上限 8。
- M9 body 无上限 ✅ 网关 _body 上限 CIN_MAX_BODY_BYTES=1MB；RPC body 64KB 已有。
- M10 partial 无校验 ✅ /miner/partial 同 complete 做 session token 校验，矿工客户端带 token。
- M11 在线奖励女巫 ✅ 资格改为真实完成任务>0 且有质押，canary-only 不发；owner 单份上限保留。
- M12 SLA 未接线 🟡 lease 探针/SLA/扣款在网关层已接（第三批），未上链裁决。
- M13 单验证者信任 🟡 验证者已换 256-bit 随机种子（2026-12-31 无损轮换，旧余额全转新账户，启动脚本与 seed 文件收紧权限）；仍单验证者、无 BFT，结构问题待拍板。
- M14 快照无签名 ✅ 快照 v2 带 sha256 state_hash + 验证者 ed25519 签名，加载验哈希/签名（签名者须在验证者集）+不变量（余额非负、redeemable<=父余额/质押/托管/保证金）；旧快照无签名容忍一次迁移。篡改测试拒绝。

## 验证现状量化（2026-12-31 模拟）
- canary echo bot：50/50 通过（检出率 0%）。
- 指纹：缓存文本自算指纹 verify=True（只证一致性/不可抵赖，不证模型身份）；篡改文本 verify=False。
- 小模型冒充：complete 路径无模型身份校验，20/20 接受。
- 结论：当前验证=记账一致性+探针真跑证明；模型身份证明需 logprobs 指纹 teacher-forcing 或真 TOPLOC，下一批立项。
