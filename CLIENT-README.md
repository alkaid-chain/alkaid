# 摇光 Alkaid 去中心化客户端（cin.client）

不用网关也能用分片网络：客户端自己当轻节点——发现分片持有者、
本地组装分片流水线、直连矿工算块、本地验哈希链、自己在链上
escrow/settle。网关退化为可选的「发现目录」，不在执行与结算路径里。

```
你的应用 ──OpenAI API──▶ cin.client (127.0.0.1:8791)
                            │ 发现: --peer 静态列表 / --bootstrap 目录 / 链 RPC 注册表
                            │ escrow（先托管，后派活）
                            ├─▶ 矿工 A (层 0:8,   POST /shard/block)
                            ├─▶ 矿工 B (层 8:16,  POST /shard/block)
                            └─▶ 矿工 C (层 16:24, POST /shard/block)
                            │ 哈希链验证 (+可选审计重算)
                            └─▶ 链上 settle（按层数分账）
```

## 快速开始

矿工包里就有（`cin/` + 本文件）。依赖 Python 3.10+；客户端本体
只用标准库，`--shard-cache` 参考审计时才需要 numpy。

```bash
# 1. 买家钱包（已有矿工钱包可复用；余额需够支付订单）
./alkaid-wallet keygen --out buyer.key
./alkaid-wallet balance --key buyer.key

# 2. 先看能发现谁、能不能拼出完整流水线（不花钱）
python3 -m cin.client discover \
  --bootstrap https://generalintelligence.top/gateway \
  --rpc http://rpc.generalintelligence.top:25748/

# 3. 起本地 OpenAI 兼容 API
python3 -m cin.client serve \
  --bootstrap https://generalintelligence.top/gateway \
  --rpc http://rpc.generalintelligence.top:25748/ \
  --key-file buyer.key \
  --tokenizer tokenizer.json \
  --port 8791

# 4. 调用（任何 OpenAI 兼容 SDK 把 base_url 指到 http://127.0.0.1:8791/v1）
curl http://127.0.0.1:8791/v1/models
curl -X POST http://127.0.0.1:8791/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"minicpm5-1b",
       "messages":[{"role":"user","content":"The capital of France is"}],
       "max_tokens":8}'
```

没有 tokenizer.json 时可以传 prompt 的 token id（扩展字段）：

```bash
curl -X POST http://127.0.0.1:8791/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"minicpm5-1b","tokens":[608,4894,304,6918,357],"max_tokens":2}'
# 或一次性命令行：
python3 -m cin.client generate --tokens 608,4894,304,6918,357 \
  --max-tokens 2 --bootstrap https://generalintelligence.top/gateway \
  --key-file buyer.key
```

响应在标准 OpenAI 字段之外带 `alkaid` 扩展：生成的 token id、
每步哈希链头、流水线（每块矿工 owner/endpoint/引擎）、审计记录、
escrow 与 settle 的链上 nonce/高度。`stream: true` 走 SSE 逐 token 推。

## 发现：三种来源，可叠加

| 来源 | 参数 | 说明 |
|---|---|---|
| 静态 peer | `--peer http://host:port`（可重复） | 你自己知道的矿工端点，最去中心化 |
| 引导目录 | `--bootstrap <网关地址>` | 读网关 `/stats` 里矿工公布的直连 endpoint。目录只负责发现：客户端会逐个调矿工 `/shard/info` 核对 owner 与规范哈希，目录说谎会被识破并跳过 |
| 链注册表 | `--rpc <节点 RPC>` | 轻节点读 `alkaid_miners`（owner 是否注册、质押多少）与 `alkaid_models`（模型 19 v3 的 weights_hash 必须等于整数规范哈希，对不上拒绝结算） |

注意：NAT 后面的矿工如果没有可达的直连 endpoint，只能走网关轮询，
客户端直连不到——`discover` 会把这类矿工列在 `poll_only_miners`
里明说，不会假装能用。矿工想被直连发现，启动时加：

```bash
python3 -m cin.miner --shard --shard-layers 0:8 \
  --shard-cache shard-cache \
  --shard-serve 8792 \
  --shard-endpoint http://<你的公网地址>:8792 \
  --gateway https://generalintelligence.top/gateway \
  --owner <账户hex> --key-file miner.key
# --shard-serve: 直连服务模式（GET /shard/info, POST /shard/block）
# --gateway+--shard-endpoint: 周期向目录公布 endpoint（仅发现用）
# 可选 --shard-serve-token <token> 给直连口加共享密钥，
# 客户端对应 --peer-token <token>。公网暴露直连口务必加 token
# 或防火墙白名单——escrow 是客户端先托管的顺序保证，
# 矿工侧暂不能凭链上 escrow 自动验单（链 RPC 还没有 escrow 查询）。
```

## 验证与审计

- **哈希链**：每块输出都按 `H_i = sha256(H_{i-1} | block_id |
  sha256(input) | output)` 在本地重算，与矿工自报的 `output_hash`
  对比；对不上整单失败、不结算。整数规范是确定函数，同输入任何
  实现（Python / C 引擎）逐比特一致。
- **审计重算**（`--audit-rate 0.25`）：按概率抽块重算。本地有
  `--shard-cache` 就本地参考重算；没有就找另一个持有同层范围的
  矿工冗余重算比哈希；两者都没有时审计记录写
  `unavailable-no-auditor`——明说没审，不假装审过。
- 审计或哈希失败：不 settle。已托管的 escrow 锁到 deadline 高度
  后可退：`python3 -m cin.client refund --key-file buyer.key
  --task-id <escrow 的 task_id>`。

## 付费与结算（说清）

- 顺序是 **先 escrow 后派活、验完才 settle**：矿工不用担心白算，
  买家不用担心算错还付钱（escrow 到期可退）。
- 总价默认按参考报价（minicpm5-1b 15,000 micro-ACU/1M token，
  每单最低 2,000×矿工数），按各矿工层数占比分账、精确求和；
  `--pay-micro N` 可自定总价。价格最终由买卖双方决定，这里只是
  默认出价。
- 结算走链上 `EscrowTask`/`SettleInference`（模型 19 v3），
  矿工实得比例、协议费与销毁按链规则；收入自动补质押。
- **ACU 独立计价、无锚定**：不承诺兑换、不承诺价格。客户端只用
  你钱包里已有的 ACU 付款，不铸币、不把任何 ACU 标记为可兑——
  来源标记由链按资金来源判定。
- `--no-settle`：不托管不结算，只适合自托管/开发 peer；日志会
  明说矿工没拿到钱。正式用别开。
- `--allow-unregistered`：允许 owner 不在链注册表的 peer
  （本地开发链用）；默认结算时要求已注册。

## 配置文件

`--config client.json`（CLI 参数优先）：

```json
{"peers": ["http://miner1:8792", "http://miner2:8792"],
 "bootstrap": "https://generalintelligence.top/gateway",
 "rpc": "http://rpc.generalintelligence.top:25748/",
 "key_file": "buyer.key", "tokenizer": "tokenizer.json",
 "shard_cache": "shard-cache", "pay_micro": null}
```

## 安全边界（明说）

- 本地 API 默认只绑 127.0.0.1；绑非本地地址必须 `--api-key`
  （这个 API 会花买家 ACU）。
- prompt 会经过流水线矿工的机器（第一块见 token id，中间块只见
  激活数字，最后一块出 token）；不上链，链上只有结算记录。
- 解码是贪心确定性的（整数规范定义），`temperature` 被接受但
  忽略，响应扩展里明说。
- 轻节点是「读 RPC + 核对规范哈希/注册表/结算上链」，不跑共识、
  不验证区块签名链；RPC 节点说谎的残余风险靠多源发现与哈希链
  审计兜底，完全无信任的轻客户端验证是后续工作。
- 一次一个生成任务串行执行（流水线本身是串行的）；并发需求在
  客户端外排队，或起多个客户端实例配不同买家钱包（同一钱包
  并发发交易会 nonce 冲突）。

## Jacobi/Lookahead 整块并行解码（可选，impl-2）

`--jacobi-window 4`（或环境变量 `CIN_SHARD_JACOBI_WINDOW=4`，配置
文件 `"jacobi_window": 4`；0 = 原串行协议，默认关）：每轮把已锁
前缀 + W 个猜测 token 整块过流水线，head 矿工返回全位置 argmax
（`next_tokens`，进哈希链承诺，审计逐比特复算），客户端锁死被
接受的前缀 + bonus token（每轮至少锁 1 个），输出与串行贪心
逐 token 一致——只是流水线往返次数变少，跨洲高 RTT 时收益最大。
网关侧同名开关：`POST /shard/submit` 传 `"jacobi_window": 4`，
或网关环境变量 `CIN_SHARD_JACOBI_WINDOW`。实测数字与判定见
`underlayer/impl-2.md`。

## ALC1 激活压缩（可选，impl-3）

环境变量 `CIN_SHARD_COMP=1`（默认关）：只对宣告 `"comp": true`
的矿工启用字节平面+brotli 无损压缩（bits32 实测约 0.63× 字节）；
哈希链仍对 canonical 字节验证，输出逐比特不变。网关侧同名
环境变量控制网关→矿工方向。
