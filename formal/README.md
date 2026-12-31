# 摇光分片网关形式化验证（F*）

`ShardGateway.fst` 是 `cin/shard_gateway.py`（ShardBook 分片流水线网关）核心状态机的
F* 模型 + 机器证明。只建模、只证明，不改生产代码。

## 怎么跑

```bash
cd ~/workspace/community-inference/formal
~/workspace/fstar/fstar/bin/fstar.exe ShardGateway.fst
# 期望输出:
#   Verified module: ShardGateway
#   All verification conditions discharged successfully

# 看公理报告和统计:
~/workspace/fstar/fstar/bin/fstar.exe --report_assumes warn --stats true ShardGateway.fst
```

实测（F* 2026.12.20）：**91 个 SMT 查询全部 discharged，墙钟约 20–45 秒**
（随机器负载浮动，CPU 时间约 7 秒）。文件 915 行，
35 个 lemma/theorem，其中 20 个是 headline theorem。
`grep assume/admit` 只有两条公理（见下），无 `admit`、无其它 `assume`。

## 模型是什么

一个分片任务：`n_steps` 个生成步，每步依次流过 `n_blocks` 个层块，
每块分配给一个矿工（作弊后可重分配）。矿工提交当前块的输出字节和声称的哈希，
哈希链 `H_i = sha256(H_{i-1} | block_idx | sha256(input) | output)`
（每步重置到 genesis，对应 Python `prev_hash = ""`）。
提交后网关二选一：不抽查直接推进（`skip_audit`），或重算审计（`audit`：
重算输出的链哈希与提交哈希比对）。不一致 = 作弊：从该矿工保证金里罚
`min(约定罚没额 slash_amt, 锁定额)` 给买家，记录丢弃，游标不动，
块重分配给替代矿工用同一输入重做。一致 = 接受并推进流水线。
全部步完成（Done）后按权重（每块层数，聚合即层数×步数）比例分 escrow：
每条已接受执行结算 `floor(escrow * weight / total_weight)`，至多一次；
全部结算后除法尘埃退回买家。任务失败则剩余 escrow 全额退款。

两口钱，守恒不变量 `wf` 在每个转移下保持（逐转移 lemma + 任意事件序列
`run` 的归纳证明）：

- escrow 口：`paid（给矿工）+ refunded（给买家，含尘埃）+ remaining == escrow`
- 保证金口：`slashed（给买家）+ Σ锁定保证金 == 初始锁定总额`

没有销毁项：钱的去向只有矿工和买家。

### 公理（仅两条，都关于哈希，文件内标 AXIOM）

- **A0** `sha256` 是不透明函数 `bytes -> hash`（`assume val`）。
- **A1** `sha256` 抗碰撞，理想化为单射：哈希相等 ⇒ 字节相等。
  真实 SHA-256 只给计算意义上的这个性质；这是模型里唯一的安全假设。
  链哈希的编码用 list 位置固定 prev/block/input-hash，与 Python
  `block_hash` 的定宽字段拼接（prev 32B | block `<q` | sha256(in) 32B | out）
  作用相同：prev/block/input 固定时，链哈希相等 ⇒ 输出相等
  （`lemma_chain_hash_inj_out`，经 A1 证明）。

## 证明了什么（任务要求的六条）

| 要求 | 定理 |
|---|---|
| 结算总额 ≤ escrow（不超付） | `theorem_conservation`（任意可达状态 `paid ≤ escrow`）、`theorem_run_conservation`（任意事件序列）、`theorem_shares_le_escrow`（比例份额之和 ≤ escrow，除法引理 `lemma_sum_shares_le`）、`theorem_settle_amount_bounded` |
| 作弊检出必罚没且金额 = 约定额 | `theorem_cheat_slashed_exact`（保证金够时恰好罚 `slash_amt`，该矿工保证金同步减少，记录不接受、游标不动、不付款）；保证金不够时 `theorem_cheat_slashed_capped`（全额罚光、不多罚）；`theorem_cheat_other_bonds_untouched`（不误伤他人保证金） |
| 诚实矿工不被罚 | `theorem_honest_not_slashed`（重算输出 = 提交输出 ⇒ 审计通过、保证金与罚没总额不变、块被接受）；`theorem_audit_match_implies_same_output` + `theorem_deviation_caught`（经 A1：哈希一致 ⇔ 输出逐字节一致，1 bit 偏差被抽查必检出） |
| 哈希链不一致必拒付 | `theorem_bad_prev_rejected`（prev 不接链头）、`theorem_bad_hash_rejected`（声称哈希与输出不符）、`theorem_wrong_miner_rejected`（非分配矿工）：一律 `(原状态, Rejected)`，不留记录；`theorem_unaccepted_never_paid`（未接受的 (step,block) 永远结算不了）、`theorem_no_pay_before_done` |
| 无双重结算 | `theorem_no_double_settle`（同一 (step,block) 第二次结算是 no-op、不付款）、`theorem_settled_keys_unique`、`theorem_accepted_once`（同一块至多接受一次，作弊重做不重复计权重） |
| 退款+结算+罚没守恒 | `theorem_conservation` / `theorem_run_conservation`（两口钱各自守恒）、`theorem_terminal_exact`（Settled/Refunded 终态 `remaining = 0` 且 `paid + refunded = escrow`，不留尾巴） |

另有 `theorem_cheat_then_reassign`（重分配到不同矿工后块确实离开作弊者）。

## 与 Python 实现的对应（逐函数）

| 模型 | `cin/shard_gateway.py` / 相关 |
|---|---|
| `create` | `ShardBook.submit` 的块平铺校验 + `_pick` 分配（抽象为传入 `layers`/`assigned`）；escrow 存入与 LockBond 是链上动作（`cin/chain.py` escrow tx / bond 合约），模型抽象为初始 `escrow`/`bonds` |
| `submit` | `complete()` 的守卫：任务 running、(step, block_idx) 与游标一致（模型里提交天然针对当前游标，过期提交无从表达）、输出入 `pending`（`job.pending_audit/pending_out`）；`claimed_prev` 对应 `_dispatch` 任务里的 `prev_hash`，`claimed_hash` 对应 head 块 `logits_hash` / 审计矿工回报的哈希（普通块 Python 由网关自己算哈希，见分歧 6） |
| `skip_audit` | `complete()` 中 `do_audit = False` 直接 `_advance`；也覆盖 `_audit` 无可用审计矿工时 `skipped-no-auditor` 返回 ok 的路径（见分歧 4） |
| `audit` | `_audit`（reference 重算）/ `_audit_result`（冗余矿工哈希比对）；不一致走 `_handle_cheat` |
| `accept_pending` | `_advance`：记录入账、游标推进、步末重置哈希链、最后一步置 done 并触发结算 |
| `reassign` | `_handle_cheat` 里 `_pick(exclude=作弊者)` + `_dispatch` 重派同一输入 |
| `fail` | `_handle_cheat` 无替代矿工时 `status = "failed"` |
| `refund` | 链上 escrow 到期退款（`cin/chain.py` worker 的 refund 路径），抽象为一步转移 |
| `settle_one` / `finish_settlement` | `_settle` + `queue_shard_settlement`（逐 owner escrow/settle）；模型逐条执行结算以显式化防双结检查，owner 总额 = 其各条执行之和（粒度差异见分歧 7） |
| `chain_hash` / `genesis` | `cin/shard.py` `block_hash`；`prev_hash = ""` 时喂 32 零字节 |
| `bond_of` / `set_bond` / `slashed` | `bond_status` / `bond_action("slash", ...)`，受益人 = 网关买家 |
| `share_of` / `sum_shares` | `_settle` 的层数比例分账（去掉 2000 地板，见分歧 2） |
| `wf` 及各定理 | Python 无对应物，是要证明的性质 |
| 未建模 | `register` / `poll` / `online` / `covers`（矿工注册表与在线性）、`wait` / `public_job` / `stats`（IO 与展示）、`reference()` / tokenizer 加载 |

## 与 Python 的分歧（建模时发现，模型按意图建、此处明说）

1. **Python 没有任务级预存 escrow。** `_settle` 在任务完成后才用
   `price_micro` 报价，逐 owner 走链上 escrow/settle。模型假设 escrow
   在 `create` 时按报价存入。若报价口径变化，模型结论对应的是
   “实际存入额”而非事后报价。
2. **⚠️ `_settle` 的每人 2000 地板可使结算总额超过报价。**
   `pay = max(2000, total_pay * layers // total_layers)`，
   且 `total_pay = max(price, 2000 * n_owners)` 挡不住：
   例一步任务两块 1+23 层、两 owner、`total_pay = 4000` →
   付 `max(2000,166) + max(2000,3833) = 5833 > 4000`。链上逐 owner escrow==payment
   仍成立，但买家总支出超报价。模型的比例分（无地板）已证
   `Σ份额 ≤ escrow`；Python 现状不满足这一条。按红线未改生产代码，
   修法供参考：地板改从总额内扣（如先按比例分、地板缺口从大份额
   比例扣），或把 `total_pay` 抬到覆盖地板后再分。
3. **罚没额语义。** Python 罚的是声明的 bond 合约全额
   （`amount_micro`），无 `bond_contract_id` 时罚 0，链上调用抛错时
   `slash_error` 被吞、罚 0 且任务继续。模型：约定额 `slash_amt`、
   上限为锁定额；部署配置下 `slash_amt = 合约全额` 时
   `theorem_cheat_slashed_exact` 恰好对应；无保证金矿工对应
   capped 定理罚 0。**链上 slash 失败路径未建模**——模型假设罚没成功执行。
4. **无审计矿工时审计静默通过。** `_audit` 找不到冗余矿工返回 ok
   （`skipped-no-auditor`）。模型里这等同 `skip_audit`；
   “诚实不被罚 / 偏差被检出”只在审计真跑时成立。
5. **审计比对方式。** reference 模式比字节（`exp == out_bytes`，更强），
   冗余模式比哈希。模型统一为哈希比对，依赖 A1。
6. **矿工不声称哈希。** Python 由网关从输出字节算 `out_hash`，
   `complete()` 不校验矿工回显的 `prev_hash`——链一致性靠网关
   自有状态构造保证。模型的 `claimed_prev/claimed_hash` 校验是
   等价或更强的显式版（覆盖 head `logits_hash` 与审计回报哈希）。
7. **结算粒度与尘埃。** Python 先按 owner 聚合层数再一次整除
   （+地板），尘埃 = 报价 − Σ付款，隐含留在买家侧（从未 escrow）；
   模型逐条执行整除、尘埃显式退款。两者金额可差尘埃量级（及地板差）。
8. **失败任务退款。** Python 分片任务本身没预存 escrow，失败即无结算、
   无退款动作；模型的 `refund` 是 escrow 口抽象（对应链上 escrow
   到期退款语义）。
9. **重分配选择。** Python `_pick` 要求替代者覆盖层段、在线、
   `cheats == 0`、排除作弊者、偏好不同矿工。模型由调用方传入 `alt`，
   只证 `alt ≠ 作弊者 ⇒ 块离开作弊者`；覆盖/在线/信誉是调用方义务。
10. **⚠️ `complete()` 不校验提交者是分配矿工。** `shard_gateway.py`
    内 `complete(mid, ...)` 只查任务/矿工存在、running、(step,block)
    新鲜，不查 `mid == job.assigned[block_idx]`；审计回报
    （`audit=True`）也不查回报者是不是被派的审计矿工。模型要求
    提交者 = 分配矿工（`theorem_wrong_miner_rejected`）。
    若外层 gateway 没把 `mid` 绑到已认证连接，任何已注册矿工可
    抢答当前块（记录记在抢答者名下、按其 owner 结算）或伪造审计
    结论。是否已有外层绑定不在本文件范围，需另行确认。
11. **细节等价项。** `accepted` 模型用 cons（逆序）vs Python append，
    不影响求和与唯一性；模型 `chain_head` = 下一块的 prev（步首
    genesis），Python `chain_head` 保留末块哈希供展示、`prev_hash`
    单独重置，验证语义等价；权重只算层数，embed/head 不额外计权，
    与 Python 一致。
12. **单任务视角。** 模型一个任务一份保证金快照。同一 bond 合约被
    多个并发任务共用/重复罚、矿工 `cheats` 全局标记跨任务排除
    （Python `_pick` 查 `cheats == 0`）未建模。矿工与 owner 在模型
    里是同一人（结算给矿工、罚矿工保证金），Python 结算给 owner、
    bond 挂矿工。

## 覆盖边界（没覆盖的，明说）

- **网络与并发**：`threading` 锁、poll 队列、超时、重复/乱序响应
  （除游标守卫外）、矿工掉线与任务挂死。只证安全性，不证活性
  （任务最终完成不在证明内）。
- **链上合约本身**：LockBond/SlashBond/escrow/settle 交易语义、
  到期高度、打包确认、链重组。模型假设这些动作原子成功
  （分歧 3 的失败路径除外，已明说）。
- **随机抽查的概率性**：`audit_rate`、`rng` 种子、抽查不可预测性、
  期望罚没 ≥ 作弊收益的威慑不等式——模型只证“抽到且不一致必罚、
  一致必不罚”，抽查概率与经济威慑不在内
  （`verified/InferenceCore.fst` 有一条 deterrence 不等式，是另一模型）。
- **哈希抗碰撞假设**：A1 是理想化单射；真实 SHA-256 是计算假设。
  编码等价性（list 编码 vs 定宽字节拼接）靠人工论证，未机器证明
  Python 字节编码的单射性。
- **推理本身**：`block_forward` 确定性、权重/量化正确性、reference
  缓存可信度。审计重算的输出在模型里是真值；**冗余审计矿工说谎/
  与作弊者合谋不在模型内**——审计者谎报不一致会罚诚实矿工，
  模型不防（Python 同样不防，靠 reference 模式或审计者信誉）。
- **其它**：`price_micro` 定价、bits/输出尺寸校验、tokenizer、
  收益可兑换性来源（non-redeemable）、身份/Sybil（一个机器多钱包）、
  链上金额位宽溢出（模型 nat 无界，Python int 亦无界，链上 micro
  上限未建模）。
