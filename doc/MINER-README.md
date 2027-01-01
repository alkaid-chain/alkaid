# 摇光 Alkaid 矿工指南：闲置硬件领分片赚 ACU

摇光 Alkaid 是独立的超算网：模型按层切成整数分片，你的机器领一块算，
结果交回网关逐比特审计，买家付款经链上托管结算，你赚原生币 **ACU**。
矿工主动拨号连网关，不用公网 IP、不用开端口，NAT 后面也能跑。
核显、CPU、开发板都能来——算多算少按块分账。

开源仓：https://github.com/alkaid-chain/alkaid （链、网关、矿工客户端、
分片 C 引擎都在里面；矿工包只是预打包的快照，源码以仓为准）。

链浏览器式查询走公开 RPC：`http://rpc.generalintelligence.top:25748/`
（JSON-RPC POST，方法 `alkaid_stats` / `alkaid_balance` / `alkaid_miners` /
`alkaid_models` / `alkaid_orders`）。

## 先说清收益（不画饼）

- **零发行**：没有区块奖励、没有水龙头。矿工收入只来自真实付费订单，
  没订单就没收入，挂机不产生币。
- 结算分账：订单款 85% 给矿工侧（分片按层数 × 步数比例再分）、
  15% 协议费（其中一半销毁）。
- **ACU 独立计价、无锚定**：订单价、保证金全部以 ACU 计。ACU 不锚定
  能量、也不锚定法币——没有官方兑换率、没有托底价；价格只能由交易
  产生。买入/兑换渠道尚未定版，未定前不承诺兑换或任何价格。
- **金额符号 ∀**：ACU 的金额符号定为 **∀**（∀100 = 100 ACU）。
  **初期金额先写 ACU**，符号随用户熟悉度逐步切换。代码、API、链上
  字段里用 ACU / micro-ACU。
- **来源标记**：只有真实付费订单赚得的 ACU、或真金买入经标记的 ACU
  是「可兑」来源；创世/系统发放的 ACU 是「不可兑」的，转账、托管、
  结算都洗不成可兑。
- 这不是挖矿暴富：定位是**闲置硬件换真实收入**，量级取决于订单量和
  你领的块。测试网阶段订单量小，先跑通流程再谈收益。
- 任务激活值会经过你的机器（中间块只见激活数字，第一块只接触
  token id）；介意的人不要参加。prompt 不上链，链上只有结算记录。

## 分片矿工（唯一模式）

模型按层切成块，你领一块算。领满 0:24 就是整模型——整数引擎逐比特可验证，这是全网唯一形态（整模型浮点引擎模式已于 2027-01-01 砍除）。MiniCPM5-1B 共 24 层，
块大小自选——1 层一块整数权重约 56MB，8 层一块约 445MB（磁盘，
mmap 加载，内存只页入用到的部分）。核显、CPU、开发板都能来，
算多算少按块分账（层数 × 步数比例，订单款 85% 给矿工侧再按块分）。

验证是比特精确的：模型由整数规范定义（激活 int32 定点、权重 int16、
查表非线性，规范哈希已上链为模型 19 版本 3 的 weights_hash），
同一输入任何实现输出逐比特一致。网关随机抽查重算一块比 SHA256
哈希链，改 1 bit 必检出；检出作弊罚没你声明的链上保证金
（LockBond），块转给别的矿工。第一块矿工做 embedding（只接触
token id），最后一块出下一个 token，中间矿工只见激活数字。

启动（一条命令，推荐）：

```bash
sh install.sh --shard              # 测机器选层数→钱包→零质押注册
                                   # →下载权重块(验哈希)→启动挂机
sh install.sh --shard --layers 8:16  # 自选层范围
sh install.sh --shard --mock       # 只自测，不注册不上链不下载
```

权重块只下载你领的层（1 层约 45MB 压缩包；含 0 层另下 embed
约 322MB，含 24 层另下 head 约 322MB），逐文件 SHA256 验过才
安装，镜像不可信也没关系。源可用 `ALKAID_SHARD_CACHE_URL`
换镜像/本地目录。挂机后日志每分钟报一次状态（在线/范围/已接
单数）；registered 后长时间无单是市场暂无订单或缺搭档块，
不是配错。

手动启动（已有整数缓存时）：

```bash
python3 -m cin.miner --shard \
  --gateway https://generalintelligence.top/gateway \
  --owner <你的账户hex> --key-file miner.key \
  --shard-layers 0:8 \
  --shard-cache shard-cache
# 没有缓存、只有 HF 权重时加：
#   --shard-weights /path/to/MiniCPM5-1B/model-00000-of-00001.safetensors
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
  按 CPU 自动选核：AVX512-VNNI 快核、AVX2 核、标量兜底，
  三条路径输出逐比特相同。无编译器或构建失败时，install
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

- **分片比特精确审计**：分片块输出是整数规范的确定函数，网关随机
  抽块参考重算（或派第二个矿工算同一块）比 SHA256 哈希链，改 1 bit
  必检出。审计当时没人可派的块进延迟审计队列，等审计矿工上线后
  补审；补审不过则取消暂扣结算、罚没声明的链上保证金（LockBond）、
  块转给别的矿工。
- **防女巫**：零质押入门，但收入自动补质押、信誉从零攒，多开钱包
  没有收益放大；保证金按声明收，多钱包多保证金。

## 硬件要求

- 任何能跑 Python 3.10+ 和 numpy 的机器：CPU、核显、开发板都行，
  不需要显卡、不需要推理引擎。
- 内存/磁盘按领的块：1 层整数权重约 56MB（mmap，内存只页入用到的
  部分），含 embed/head 的块另加约 400MB。install.sh 按可用内存
  自动选层数（默认上限 0:8），`--layers` 可改。
- 有 C 编译器时 install.sh 默认构建分片 C 引擎（AVX512-VNNI /
  AVX2 / 标量自动选核）；没有就回退 Python 参考实现，逐比特一致，
  只是慢。
- Linux / Windows 均可，能出网即可。

## 第一步：下载矿工包并一键安装

下载：http://generalintelligence.top/downloads/alkaid-miner-pack.tar.gz

```bash
curl -O http://generalintelligence.top/downloads/alkaid-miner-pack.tar.gz
tar xzf alkaid-miner-pack.tar.gz && cd alkaid-miner-pack
sh install.sh            # 测机器选层→钱包→零质押注册→下载权重块→挂机
sh install.sh --mock     # 只自测，不注册不上链不下载
sh install.sh --layers 8:16   # 自选层范围（--shard 是兼容别名）
```

矿工包内含：`cin/` 矿工客户端 + 网关 + 去中心化客户端 `cin.client`、
`shard-c/` 分片 C 引擎源码、`alkaid-wallet` 钱包 CLI 二进制
（Linux x86_64；其他平台见包内 `BUILD-WALLET.md`）、
`miner.example.json` / `client.example.json` 示例配置、本文件 +
`CLIENT-README.md`。

## 第二步：钱包（install.sh 已自动做，手动时看这里）

```bash
./alkaid-wallet keygen --out miner.key     # 权限自动 600，私钥绝不外传
./alkaid-wallet balance --key miner.key
./alkaid-wallet register-miner --key miner.key --gpu-tier 1   # 零质押入门
```

钱包其他命令：`transfer`、`escrow`、`settle`、`nonce`。
`./alkaid-wallet` 不带参数看完整用法。默认 RPC 是公开节点，
也可用 `--rpc URL` 指定自己的节点。

## 查收益

```bash
./alkaid-wallet balance --key miner.key
# balance 总额 / redeemable 可兑 / non_redeemable 不可兑 / stake 质押中
```

「可兑」只是来源标记（真实付费订单赚得、或真金买入经标记），
不等于有官方兑换价。不可兑 ACU 不能挂卖单。

## 运行行为

- **断线重连**：网关断了自动指数退避重试，恢复后自动重新注册。
- **状态反馈**：挂机后日志每分钟报一次（在线/范围/已接单数）；
  registered 后长时间无单是市场暂无订单或缺搭档块，不是配错。
- **优雅退出**：Ctrl+C 退出。
- 没任务时基本闲置；推理是间歇负载，不是挖矿满载。

## 本地自测（无网关时）

```bash
sh install.sh --mock     # 构建 C 引擎 + 本地缓存真算一块冒烟
# 或起本地网关看接口：
CIN_PORT=8790 CIN_STORE=off python3 -m cin.gateway
curl http://127.0.0.1:8790/stats
curl http://127.0.0.1:8790/shard/spec
```

## Jacobi 整块任务（impl-2，自动支持）

网关/客户端开启 Jacobi/Lookahead 后，分片任务会带
`jacobi_window` 字段、T 行数包含猜测窗口；head 矿工需额外返回
`next_tokens`（全位置 argmax）。当前矿工（Python 与 C 引擎路径）
自动处理，无需配置；`/shard/info` 以 `"jacobi": true` 宣告。
旧矿工收到 Jacobi 任务会因缺 `next_tokens` 被网关拒绝该块并
重派——升级矿工即可。原理与实测见 `underlayer/impl-2.md`。

## 常见错误

- `gateway unreachable`：网关地址错或网络问题，矿工会自动重试。
- 权重块下载/验哈希失败：检查网络，或设 `ALKAID_SHARD_CACHE_URL`
  指向可用镜像后重跑；已有 HF 权重也可手动建缓存（`--shard-weights`）。
- token 对不上绑定：`.alkaid-miner-token` 丢了或换了机器——用回
  原 token 文件，或 `--token` 传原 token；实在找不回只能换 owner。
- 钱包 `InsufficientAcuBalance`：余额不够质押/转账，先 `balance` 确认。
- 钱包交易 30 秒未确认：多半是 nonce 冲突或余额不足被区块拒绝；
  查 `nonce` 后重试，不要并发用同一钱包。
- 长时间没任务：市场暂无订单或缺搭档块，看日志状态行确认已
  registered；收益只来自真实付费订单。

## ALC1 激活压缩（impl-3，自动宣告、默认关）

矿工在注册与 `/shard/info` 以 `"comp": true` 宣告支持 ALC1
字节平面+brotli 无损激活压缩（需 python brotli）。是否启用由
网关/客户端的灰度开关 `CIN_SHARD_COMP=1` 决定（默认关）；开启后
任务带 `input_comp`/`output_comp` 字段，矿工自动解压/压缩。
哈希链始终对 canonical 解码后字节，压缩不改变任何承诺。
