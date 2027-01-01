# 摇光 Alkaid 矿工指南：闲置显卡跑推理赚 ACU

摇光 Alkaid 是独立的推理算力网：你的显卡接网关派的推理任务，在本地跑，
结果交回，买家付款经链上托管结算，你赚原生币 **ACU**。
矿工主动拨号连网关，不用公网 IP、不用开端口，NAT 后面也能跑。

开源仓：https://github.com/alkaid-chain/alkaid （链、网关、矿工客户端、
分片 C 引擎都在里面；矿工包只是预打包的快照，源码以仓为准）。

链浏览器式查询走公开 RPC：`http://rpc.generalintelligence.top:25748/`
（JSON-RPC POST，方法 `alkaid_stats` / `alkaid_balance` / `alkaid_miners` /
`alkaid_models` / `alkaid_orders`）。

## 先说清收益（不画饼）

- **零发行**：没有区块奖励、没有水龙头。矿工收入只来自真实付费订单，
  没订单就没收入，挂机不产生币。
- 结算分账：订单款 85% 给矿工、15% 协议费（其中一半销毁）。
- **ACU 独立计价、无锚定**：租金、订单价、保证金全部以 ACU 计。
  ACU 不锚定能量、也不锚定法币——没有官方兑换率、没有托底价；
  价格只能由交易产生：买家订单出价、整租矿工自设价、ACU 买卖单
  成交价。买入/兑换渠道尚未定版，未定前不承诺兑换或任何价格。
- **金额符号 ∀**：ACU 的金额符号定为 **∀**（∀100 = 100 ACU；∀ 后跟数字
  是金额，跟变量 ∀x 才是量词）。**初期金额先写 ACU**，符号随用户熟悉度
  逐步切换。代码、API、链上字段里用 ACU / micro-ACU。
- **来源标记**：只有真实付费订单赚得的 ACU、或真金买入经标记的 ACU
  是「可兑」来源；创世/系统发放的 ACU 是「不可兑」的，转账、托管、
  结算都洗不成可兑——用免费 ACU 自买自卖赚不到可兑币，链上来源标记防着。
- 这不是挖矿暴富：定位是**闲置显卡换真实收入**，量级取决于订单量和你的
  显卡能跑的模型。测试网阶段订单量小，先跑通流程再谈收益。
- 审计覆盖三层（细节见下「审计与防作弊」）：已知答案校验任务
  （canary）混入派单、输出指纹参考重算、结算后延迟审计抽查；
  用小模型冒充、抄缓存、乱答会被扣信誉、罚质押/保证金，
  延迟审计不过的已结算收入会被扣回。
- 任务内容（prompt）会经过你的机器，这是推理网络的固有属性；
  介意的人不要参加。prompt 不上链，链上只有结算记录。

## 参考报价（按 token，非官方定价）

价格只能由交易产生：平台不官方定价，价表只是成本估算的参考报价；整租矿工自设价、活期竞价、ACU 卖单市场成交价才是真价格，成交价以市场为准。

订单按实际 token 计价（入+出合并），每单最低 2,000 micro-ACU：

| 模型 | micro-ACU / 1M token | 矿工实得（85%） |
|---|---|---|
| minicpm4-0.5b | 8,000 | 6,800 |
| minicpm5-1b | 15,000 | 12,750 |
| minicpm5-2b | 30,000 | 25,500 |
| minicpm4-8b | 80,000 | 68,000 |
| qwen4-35b-a3b | 60,000 | 51,000 |

说清量级：单流满载 3090 跑 8B 约 100 tok/s，一小时约 28,800 micro
（0.029 ACU）；批量并发（vLLM/SGLang 多请求）吞吐可达单流数倍到十余倍，
收入同比例放大——这正是整租档的经济意义。

## 整租 / 活期（已上线，参数可调）

矿工侧分两档，类似银行定期/活期。机制全文见 LEASE.md。

- **整租**：你自己挂 offer（模型、并发容量单位、窗口、整租价
  micro-ACU/小时、保证金），平台只整租整份容量，且只在买家已购
  稳定池额度内签约——没买家就不整租。窗口内保证 SLA，租金按曲线折算：
  SLA ≥99% 全额；95–99% 每缺 1% 扣 5% 租金；90–95% 按活期价；
  <90% 或作弊不付租金、扣 50% 保证金并降活期。
- **活期**：默认档，随时上线随时下线，有单才赚，单价为整租有效价的
  0.6 倍（建议值，待定版）。调度上整租优先，活期补位。适合闲置卡。

防女巫：整租按「可验证的并发容量」计租，不按钱包数计租。入驻校准
定单单位耗时，整租期间随机同时探针——所有合约同一时刻满并发发
长上下文探针任务。一台机器开多个钱包冒充多份容量，会在同时探针时
串行排队超时、SLA 崩塌；保证金按合约收，多钱包多保证金。
真把大卡切成多份真实并发容量合法，按总验证吞吐付租。

挂 offer（矿工已注册后）：
`POST https://generalintelligence.top/gateway/lease/offer`
带 X-Miner-Token，body 含 miner_id/model/capacity_units/
price_micro_per_hour/bond_micro/window_hours。
查 offers 与合约 SLA：`GET .../gateway/lease/offers`。

## 分片矿工（已上线，与整模型活期并存）

不用整卡跑整模型：模型按层切成块，你领一块算。MiniCPM5-1B 共 24 层，
块大小自选——1 层一块整数权重约 56MB，8 层一块约 445MB（磁盘，
mmap 加载，内存只页入用到的部分）。核显、CPU、开发板都能来，
算多算少按块分账（层数 × 步数比例，订单款 85% 给矿工侧再按块分）。

验证是比特精确的：模型由整数规范定义（激活 int32 定点、权重 int16、
查表非线性，规范哈希已上链为模型 19 版本 3 的 weights_hash），
同一输入任何实现输出逐比特一致。网关随机抽查重算一块比 SHA256
哈希链，改 1 bit 必检出；检出作弊罚没你声明的链上保证金
（LockBond），块转给别的矿工。第一块矿工做 embedding（只接触
token id），最后一块出下一个 token，中间矿工只见激活数字。

启动（以领 0–8 层为例；首次需 HF 权重建整数缓存，之后只用缓存）：

```bash
python3 -m cin.miner --shard \
  --gateway https://generalintelligence.top/gateway \
  --owner <你的账户hex> --key-file miner.key \
  --shard-layers 0:8 \
  --shard-cache shard-cache \
  --shard-weights /path/to/MiniCPM5-1B/model-00000-of-00001.safetensors
```

- `--shard-layers a:b` 自选块大小，可逗号多段；含 0 层自动做
  embedding，含 24 层自动做 lm_head。注册范围的子块也能领：
  注册 `0:24` 可以接 `0:8` 的活，注册 `0:8,8:16` 可以接 `0:16`。
- **矿工 token 不用自己找**：网关要求 `X-Miner-Token` 并在首次
  注册时绑定到你的 owner（TOFU）。没配 token 时矿工会自动生成
  并存到当前目录 `.alkaid-miner-token`（600 权限，`--token-file`
  可改路径），之后重启自动复用。**这个文件别丢**——丢了同一
  owner 会被网关拒（token 对不上绑定）。已经手动绑过 token 的
  用 `--token <你的token>` 或写进 miner.json。
- **C 引擎（install.sh 默认构建并启用）**：矿工包带 `shard-c/`
  源码，`sh install.sh` 默认尝试构建纯手写 kernel 版
  （`shard_c_nodnnl`，无第三方依赖），成功就自动设置
  `CIN_SHARD_C_BIN` 并写进 `miner.json` 的 `shard_c_bin`，
  分片矿工启动即走 C 子进程，与 Python 参考逐比特一致。
  无编译器、构建失败或 CPU 不支持 AVX512-VNNI 时，install
  会明说回退 Python 参考实现——功能不受影响，只是慢；
  装好编译器重跑 install 即可启用。`ALKAID_C_BUILD=0` 跳过
  构建。运行时 C 失败也自动回退 Python 并打日志，
  `CIN_SHARD_C_STRICT=1` 则不回退直接报错。手动指定：
  `CIN_SHARD_C_BIN=/path/to/shard_c` 或 `--shard-c-bin`。
- 依赖只有 Python 3.10+ 和 numpy，不需要推理引擎、不需要显卡。
- 收益仍只来自真实付费订单，零发行；分片订单按块结算上链。
- 定位批量任务：流水线单流延迟 = 块数 ×（块计算 + 网络），
  不适合实时聊天；多订单并发时各块并行满载。
- 规范与任务格式：`GET https://generalintelligence.top/gateway/shard/spec`。
- **直连模式（去中心化客户端直连你）**：有公网可达地址时可加
  `--shard-serve 8792 --shard-endpoint http://<公网地址>:8792`，
  矿工会向网关目录公布 endpoint，去中心化客户端（见
  CLIENT-README.md）发现后直连你的 `/shard/block` 算块、
  自己 escrow/settle，网关不在执行路径里。公网暴露务必加
  `--shard-serve-token` 或防火墙白名单。NAT 后无公网地址就
  继续用网关轮询模式，客户端直连不到你（会在发现结果里明说）。


## 审计与防作弊

- **Canary 校验任务**：网关把已知答案的任务混在真实订单里派，
  答错扣信誉并罚余额；信誉决定派单优先级，长期乱答等于没单。
- **输出指纹 + 参考重算**：整模型矿工交结果时附带指纹承诺
  （token 哈希链，或引擎 logprobs 指纹）。审计时网关按承诺
  随机抽一段重算比对（logprobs 走 teacher-forcing 复算）；
  对不上按 canary 失败处理：扣信誉、罚余额。
- **延迟审计（结算后抽查）**：审计不只在交单当下。已结算的
  任务之后仍可能被抽中复核，指纹/重算不过的，结算收入
  扣回并记失败——先交假结果拿钱、事后跑不掉。
- **分片比特精确审计**：分片块输出是整数规范的确定函数，
  网关随机抽块参考重算（或派第二个矿工算同一块）比 SHA256
  哈希链，改 1 bit 必检出。审计当时没人可派的块进延迟审计
  队列，等审计矿工上线后补审；补审不过则取消暂扣结算、
  罚没声明的链上保证金（LockBond）、块转给别的矿工。
- **防女巫**：整租按可验证并发容量计租 + 同时探针（见整租节）；
  一机多钱包冒充多份容量会在探针时暴露。活期零质押入门，
  但收入自动补质押、信誉从零攒，多开钱包没有收益放大。

## 硬件要求

- 显卡显存 ≥8GB 可跑 MiniCPM5-1B/2B 级小模型；≥16GB 可跑 8B 级；
  24GB 以上可跑更大的模型，任务更多。
- Linux / Windows 均可，能出网即可。
- Python 3.10+；本地推理引擎任一 OpenAI 兼容接口即可：Ollama、
  llama.cpp、vLLM、SGLang 都行，协议只认接口不认引擎。
- 磁盘预留模型权重空间（1B 级约 2GB，8B 级约 16GB，量化版更小）。

链上已注册模型以 `alkaid_models` 为准（当前含 MiniCPM 全系列与
Qwen4-35B-A3B 等，2027-01-01 实测 24 个）。网关实际派单的模型以网关公告为准，
矿工配置里的模型名必须和本地引擎实际服务的名字**完全一致**。

## 第一步：下载矿工包

下载：http://generalintelligence.top/downloads/alkaid-miner-pack.tar.gz

```bash
curl -O http://generalintelligence.top/downloads/alkaid-miner-pack.tar.gz
```

矿工包 `alkaid-miner-pack.tar.gz` 内含：

- `cin/` 矿工客户端 + 网关 + 去中心化客户端 `cin.client`
  （纯 Python 标准库；分片计算需要 numpy）
- `shard-c/` 分片 C 引擎源码（install.sh 默认构建启用，
  失败回退 Python 并明说）
- `alkaid-wallet` 钱包 CLI 二进制（Linux x86_64；其他平台见包内
  `BUILD-WALLET.md` 自行 `cargo build --release`）
- `miner.example.json` / `client.example.json` 示例配置
- 本文件 + `CLIENT-README.md`（去中心化客户端用法）

```bash
tar xzf alkaid-miner-pack.tar.gz && cd alkaid-miner-pack
sh install.sh        # 一键：构建 C 引擎（失败回退 Python）/检测引擎/生成钱包/零质押注册/连网关
# 或 sh install.sh --mock 先自测全流程（不需显卡/引擎，默认跳过链上注册；
#   ALKAID_REGISTER=1 可强制 mock 下也注册）。注意在矿工包目录里运行，
#   脚本需要同目录的 alkaid-wallet 与 cin/。
```

## 第二步：生成钱包并注册矿工（链上）

```bash
# 生成密钥（文件权限自动 600，私钥绝不外传、绝不截图发人）
./alkaid-wallet keygen --out miner.key
# 记下打印的 account 地址

# 查余额
./alkaid-wallet balance --key miner.key

# 注册矿工：活期零质押入门（--stake-micro 可省，默认 0），
# 收入会自动扣一部分补质押到 10000 micro 为止；整租档另需保证金
# 真金锁定上链（lock-bond），见 LEASE.md。
./alkaid-wallet register-miner --key miner.key --gpu-tier 1
```

`gpu-tier` 是显卡档位登记（1=小卡起步），与网关侧登记对应。
命令会等交易上链确认（约 1 秒一块）再返回成功。

钱包其他命令：`transfer`（转账）、`escrow`（买家托管）、`settle`
（买家结算）、`nonce`。`./alkaid-wallet` 不带参数看完整用法。
默认 RPC 是公开节点，也可用 `--rpc URL` 指定自己的节点。

## 第三步：起本地引擎（二选一）

以 MiniCPM5-1B 为例（模型名以网关招募为准）：

SGLang：

```bash
pip install "sglang[all]"
python3 -m sglang.launch_server --model-path openbmb/MiniCPM5-1B \
    --host 127.0.0.1 --port 30000
```

vLLM：

```bash
pip install vllm
vllm serve openbmb/MiniCPM5-1B --host 127.0.0.1 --port 8000
```

Ollama（普通人最熟；注意模型名要与网关派单名完全一致，
可用 Modelfile 把本地模型别名为派单名）：

```bash
ollama serve   # OpenAI 兼容接口在 http://127.0.0.1:11434/v1
ollama pull <模型>
```

llama.cpp（轻量、量化模型、闲置小卡/核显适合）：

```bash
llama-server -m model.gguf --host 127.0.0.1 --port 8080 --alias minicpm5-1b
```

引擎只绑本机回环即可，不需要对公网开放。

## 第四步：连网关开始接单

> 网关地址 `http://generalintelligence.top/gateway`（测试网，HTTP；
> 矿工 token 首次注册自动绑定，之后必须用同一 token）。
> 也可用矿工包自带 mock 模式本地自测（见文末）。

```bash
CIN_GATEWAY=http://generalintelligence.top/gateway \
CIN_OWNER=<你的矿工 account 地址> \
CIN_MODELS=minicpm5-1b \
CIN_ENGINE=http://127.0.0.1:30000 \
CIN_TOKEN=<网关发放的矿工 token> \
CIN_KEY_FILE=miner.key \
python3 -m cin.miner
```

也可以用配置文件：复制 `miner.example.json` 改成自己的值，
`python3 -m cin.miner --config miner.json`。

显卡型号/显存自动从 `nvidia-smi` 读，没有就用 `--gpu/--vram` 手填。
启动自检会打印显卡、引擎在线状态及实际服务的模型、网关可达性；
出现 `registered` 就在接活了。

## 查收益

```bash
./alkaid-wallet balance --key miner.key
# balance 总额 / redeemable 可兑 / non_redeemable 不可兑 / stake 质押中
```

ACU 独立计价、不锚定能量或法币，价格由交易产生；买入/兑换渠道
尚未定版，未定前不承诺兑换或任何价格。「可兑」只是来源标记
（真实付费订单赚得、或真金买入经标记），不等于有官方兑换价。
不可兑 ACU 不能挂卖单（卖单只收可兑来源 ACU，`alkaid_orders` 可查挂单）。

## 运行行为

- **断线重连**：网关断了自动指数退避重试，恢复后自动重新注册。
- **引擎熔断**：本地引擎连续失败 3 次暂停领活，30 秒后探测恢复；
  引擎重启不用管矿工进程。
- **优雅退出**：Ctrl+C 时手头任务交回网关，不留僵尸任务。
- 没任务时基本闲置；推理是间歇负载，不是挖矿满载。

## 本地自测（无网关时）

```bash
# 终端 1：本地网关
CIN_PORT=8790 CIN_STORE=off python3 -m cin.gateway
# 终端 2：mock 矿工（不需显卡和引擎）
python3 -m cin.miner --gateway http://127.0.0.1:8790 \
    --owner <你的 account> --models minicpm5-1b --gpu mock --vram 8 --mock
# 终端 3：发一个请求
curl -X POST http://127.0.0.1:8790/v1/chat/completions \
  -H 'Content-Type: application/json' -H 'X-User: tester' \
  -d '{"model":"minicpm5-1b","messages":[{"role":"user","content":"你好"}],"max_tokens":64}'
```

## Jacobi 整块任务（impl-2，自动支持）

网关/客户端开启 Jacobi/Lookahead 后，分片任务会带
`jacobi_window` 字段、T 行数包含猜测窗口；head 矿工需额外返回
`next_tokens`（全位置 argmax）。当前矿工（Python 与 C 引擎路径）
自动处理，无需配置；`/shard/info` 以 `"jacobi": true` 宣告。
旧矿工收到 Jacobi 任务会因缺 `next_tokens` 被网关拒绝该块并
重派——升级矿工即可。原理与实测见 `underlayer/impl-2.md`。

## 常见错误

- `engine: DOWN`：引擎没起或端口不对，检查第三步和 `CIN_ENGINE`。
- `WARNING configured models not served`：配置模型名与引擎服务名不一致。
- `gateway unreachable`：网关地址错或网络问题，矿工会自动重试。
- 钱包 `InsufficientAcuBalance`：余额不够质押/转账，先 `balance` 确认；
  注册质押和订单托管都从余额扣。
- 钱包交易 30 秒未确认：多半是 nonce 冲突（同一钱包并发发交易）或
  余额不足被区块拒绝；查 `nonce` 后重试，不要并发用同一钱包。
- 长时间没任务：该模型当前需求低，或信誉/排名靠后；换招募中的模型，
  或挂整租 offer 锁定窗口收入。

## ALC1 激活压缩（impl-3，自动宣告、默认关）

矿工在注册与 `/shard/info` 以 `"comp": true` 宣告支持 ALC1
字节平面+brotli 无损激活压缩（需 python brotli）。是否启用由
网关/客户端的灰度开关 `CIN_SHARD_COMP=1` 决定（默认关）；开启后
任务带 `input_comp`/`output_comp` 字段，矿工自动解压/压缩。
哈希链始终对 canonical 解码后字节，压缩不改变任何承诺。
